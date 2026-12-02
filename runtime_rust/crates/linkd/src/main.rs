//! `linkd` — Web Demo WebSocket + CLI/Agent Gateway to `robotd`.
//!
//! Bridges browser WebSocket JSON commands (`{"vx":0.3,"vy":0,"wz":0,"mode":"walk"}` or
//! full JSON-RPC `robot.set_command`) to `robotd`, and streams live `robot.telemetry` back.

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use proto::{
    ActionResult, Call, Endpoint, Id, Notification, Request, Response, RpcError, SetCommandParams,
    code, transport::connect,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc};
use tokio_tungstenite::tungstenite::Message;

#[derive(Parser, Debug)]
#[command(name = "linkd", about = "WebSocket / Agent Gateway to robotd")]
struct Args {
    /// Upstream robotd endpoint
    #[arg(long, default_value = "127.0.0.1:9101")]
    robot_addr: String,

    /// WebSocket listen address for Web Demo / Browser UI
    #[arg(long, default_value = "127.0.0.1:9103")]
    ws_listen: String,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let robot_ep = match Endpoint::parse(&args.robot_addr) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Invalid robot_addr: {e}");
            return ExitCode::from(1);
        }
    };

    let ws_listener = match TcpListener::bind(&args.ws_listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed binding ws_listen {}: {e}", args.ws_listen);
            return ExitCode::from(1);
        }
    };

    let (cmd_tx, cmd_rx) = mpsc::channel::<SetCommandParams>(64);
    let (telemetry_tx, _) = broadcast::channel::<String>(128);

    // Upstream writer + telemetry subscriber to robotd
    {
        let tel_tx = telemetry_tx.clone();
        let ep = robot_ep.clone();
        tokio::spawn(async move {
            upstream_bridge(ep, cmd_rx, tel_tx).await;
        });
    }

    tracing::info!(ws_listen = %args.ws_listen, robot_addr = %args.robot_addr, "linkd gateway ready");
    let shared_tx = Arc::new(cmd_tx);

    loop {
        match ws_listener.accept().await {
            Ok((stream, peer)) => {
                let c_tx = shared_tx.clone();
                let t_rx = telemetry_tx.subscribe();
                tokio::spawn(async move {
                    if let Ok(ws) = tokio_tungstenite::accept_async(stream).await {
                        tracing::debug!(%peer, "WebSocket client connected");
                        handle_ws_client(ws, c_tx, t_rx).await;
                    }
                });
            }
            Err(e) => {
                tracing::warn!(error = %e, "ws accept error");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

async fn upstream_bridge(
    robot_ep: Endpoint,
    mut cmd_rx: mpsc::Receiver<SetCommandParams>,
    telemetry_tx: broadcast::Sender<String>,
) {
    // Telemetry subscriber task
    let tel_ep = robot_ep.clone();
    tokio::spawn(async move {
        loop {
            if let Ok(stream) = connect(&tel_ep).await {
                let (r, mut w) = tokio::io::split(stream);
                let sub = Request::call(Id::Number(1), &Call::Subscribe);
                if let Ok(s) = serde_json::to_string(&sub) {
                    let _ = w.write_all(format!("{s}\n").as_bytes()).await;
                }
                let mut reader = BufReader::new(r);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if let Ok(req) = serde_json::from_str::<Request>(line.trim()) {
                                if let Ok(Notification::Telemetry(_)) = req.as_notification() {
                                    let _ = telemetry_tx.send(line.trim().to_owned());
                                }
                            }
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });

    // Command forwarder loop
    let mut cmd_stream: Option<proto::transport::IpcStream> = None;
    while let Some(cmd) = cmd_rx.recv().await {
        if cmd_stream.is_none() {
            cmd_stream = connect(&robot_ep).await.ok();
        }
        if let Some(stream) = &mut cmd_stream {
            let req = Request::notify_call(&Call::SetCommand(cmd));
            let line = format!("{}\n", serde_json::to_string(&req).unwrap());
            if stream.write_all(line.as_bytes()).await.is_err() {
                cmd_stream = None;
            }
        }
    }
}

fn parse_ws_command(raw: &str) -> Result<(SetCommandParams, Option<Response>), Response> {
    let val: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| Response::err(None, RpcError::new(code::PARSE_ERROR, e.to_string())))?;

    let obj = match val.as_object() {
        Some(o) => o,
        None => {
            return Err(Response::err(
                None,
                RpcError::new(code::INVALID_REQUEST, "expected JSON object payload"),
            ));
        }
    };

    if obj.contains_key("jsonrpc") || obj.contains_key("method") {
        let extracted_id: Option<Id> = obj
            .get("id")
            .and_then(|v| serde_json::from_value::<Id>(v.clone()).ok());
        let req: Request = serde_json::from_value(val).map_err(|e| {
            Response::err(
                extracted_id.clone(),
                RpcError::new(code::INVALID_REQUEST, format!("invalid JSON-RPC request: {e}")),
            )
        })?;
        let id = req.id.clone();
        match req.as_call() {
            Ok(Call::SetCommand(params)) => {
                if !params.vx.is_finite() || !params.vy.is_finite() || !params.wz.is_finite() {
                    return Err(Response::err(
                        id,
                        RpcError::new(code::INVALID_PARAMS, "non-finite velocity field"),
                    ));
                }
                let ack = id.map(|req_id| {
                    Response::ok(
                        Some(req_id),
                        &ActionResult {
                            accepted: true,
                            message: "command updated".into(),
                        },
                    )
                });
                Ok((params, ack))
            }
            Ok(_) => Err(Response::err(
                id,
                RpcError::new(
                    code::METHOD_NOT_FOUND,
                    "linkd WebSocket only accepts robot.set_command",
                ),
            )),
            Err(rpc_err) => Err(Response::err(id, rpc_err)),
        }
    } else {
        let params: SetCommandParams = serde_json::from_value(val).map_err(|e| {
            Response::err(
                None,
                RpcError::new(code::INVALID_PARAMS, format!("invalid command params: {e}")),
            )
        })?;
        if !params.vx.is_finite() || !params.vy.is_finite() || !params.wz.is_finite() {
            return Err(Response::err(
                None,
                RpcError::new(code::INVALID_PARAMS, "non-finite velocity field"),
            ));
        }
        Ok((params, None))
    }
}

async fn handle_ws_client(
    ws: tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    cmd_tx: Arc<mpsc::Sender<SetCommandParams>>,
    mut tel_rx: broadcast::Receiver<String>,
) {
    let (mut ws_write, mut ws_read) = ws.split();
    loop {
        tokio::select! {
            msg = ws_read.next() => match msg {
                Some(Ok(Message::Text(txt))) => {
                    match parse_ws_command(txt.as_ref()) {
                        Ok((params, maybe_ack)) => {
                            let _ = cmd_tx.send(params).await;
                            if let Some(ack) = maybe_ack {
                                let payload = serde_json::to_string(&ack).unwrap();
                                if ws_write.send(Message::Text(payload.into())).await.is_err() {
                                    return;
                                }
                            }
                        }
                        Err(err_resp) => {
                            let payload = serde_json::to_string(&err_resp).unwrap();
                            if ws_write.send(Message::Text(payload.into())).await.is_err() {
                                return;
                            }
                        }
                    }
                }
                Some(Ok(Message::Binary(_))) => {
                    let err_resp = Response::err(
                        None,
                        RpcError::new(code::PARSE_ERROR, "binary WebSocket payloads not supported; send JSON text"),
                    );
                    let payload = serde_json::to_string(&err_resp).unwrap();
                    if ws_write.send(Message::Text(payload.into())).await.is_err() {
                        return;
                    }
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                _ => {}
            },
            tel = tel_rx.recv() => match tel {
                Ok(json_line) => {
                    if ws_write.send(Message::Text(json_line.into())).await.is_err() {
                        return;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::ControlMode;

    #[test]
    fn ws_parser_rejects_invalid_json_and_unknown_fields() {
        let err_parse = parse_ws_command("{not valid json").unwrap_err();
        assert_eq!(err_parse.error.unwrap().code, code::PARSE_ERROR);

        let err_unknown_short =
            parse_ws_command(r#"{"vx":0.2,"vy":0.0,"wz":0.0,"mode":"walk","typo":1}"#).unwrap_err();
        assert_eq!(err_unknown_short.error.unwrap().code, code::INVALID_PARAMS);

        let err_unknown_rpc = parse_ws_command(
            r#"{"jsonrpc":"2.0","id":7,"method":"robot.set_command","params":{"vx":0.2,"vy":0.0,"wz":0.0,"mode":"walk","typo":1}}"#,
        )
        .unwrap_err();
        assert_eq!(err_unknown_rpc.id, Some(Id::Number(7)));
        assert_eq!(err_unknown_rpc.error.unwrap().code, code::INVALID_PARAMS);

        let (ok_short, ack_short) =
            parse_ws_command(r#"{"vx":0.3,"vy":0.0,"wz":0.1,"mode":"prowl"}"#).unwrap();
        assert_eq!(ok_short.mode, ControlMode::Prowl);
        assert!(ack_short.is_none());

        let (ok_rpc, ack_rpc) = parse_ws_command(
            r#"{"jsonrpc":"2.0","id":9,"method":"robot.set_command","params":{"vx":0.1,"vy":0.0,"wz":0.0,"mode":"stand"}}"#,
        )
        .unwrap();
        assert_eq!(ok_rpc.mode, ControlMode::Stand);
        assert!(ack_rpc.unwrap().error.is_none());
    }

    #[tokio::test]
    async fn ws_client_receives_fail_closed_error_responses() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SetCommandParams>(16);
        let (tel_tx, _) = broadcast::channel::<String>(16);
        let shared_tx = Arc::new(cmd_tx);
        let tel_rx = tel_tx.subscribe();

        let srv = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            handle_ws_client(ws, shared_tx, tel_rx).await;
        });

        let (mut ws_client, _) = tokio_tungstenite::connect_async(format!("ws://{addr}"))
            .await
            .unwrap();

        // 1. Invalid JSON -> PARSE_ERROR
        ws_client
            .send(Message::Text("{bad".into()))
            .await
            .unwrap();
        let msg1 = ws_client.next().await.unwrap().unwrap();
        let resp1: Response = serde_json::from_str(msg1.to_text().unwrap()).unwrap();
        assert_eq!(resp1.error.unwrap().code, code::PARSE_ERROR);

        // 2. Unknown field -> INVALID_PARAMS
        ws_client
            .send(Message::Text(r#"{"vx":0.2,"vy":0.0,"wz":0.0,"extra":9}"#.into()))
            .await
            .unwrap();
        let msg2 = ws_client.next().await.unwrap().unwrap();
        let resp2: Response = serde_json::from_str(msg2.to_text().unwrap()).unwrap();
        assert_eq!(resp2.error.unwrap().code, code::INVALID_PARAMS);

        // 3. Valid shorthand forwards command
        ws_client
            .send(Message::Text(r#"{"vx":0.25,"vy":0.0,"wz":0.0,"mode":"walk"}"#.into()))
            .await
            .unwrap();
        let forwarded = tokio::time::timeout(Duration::from_secs(1), cmd_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!((forwarded.vx - 0.25).abs() < 1e-9);

        let _ = ws_client.close(None).await;
        let _ = srv.await;
    }
}

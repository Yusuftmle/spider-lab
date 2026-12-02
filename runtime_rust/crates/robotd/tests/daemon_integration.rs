//! Integration test for the 3-daemon Microduck-style stack:
//! `sensord` -> `robotd` (BootGate + SafetyGuard + MockSimBus) <- `linkd` / `robotctl`.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use proto::{
    Call, ControlMode, Endpoint, HealthResult, Id, Request, Response, SetCommandParams, code,
    transport::connect,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio_tungstenite::tungstenite::Message;

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn hexapod_bundle_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .join("../../..")
        .join("robots/bundles/hexapod_compact/release")
}

#[test]
fn boot_gate_refuses_missing_or_tampered_bundle() {
    let tmp = tempfile::tempdir().unwrap();
    let robotd_bin = env!("CARGO_BIN_EXE_robotd");
    let out = Command::new(robotd_bin)
        .args(["--bundle", tmp.path().to_str().unwrap(), "--bus", "sim"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "robotd must refuse to boot without bundle.seal.json");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("BOOT_GATE_REFUSED"), "stderr={stderr}");
}

#[tokio::test]
async fn three_daemon_loop_and_sensord_isolation() {
    let bundle_dir = hexapod_bundle_dir();
    if !bundle_dir.join("bundle.seal.json").exists() {
        return;
    }

    let sensor_port = free_port();
    let robot_port = free_port();
    let ws_port = free_port();

    let sensor_addr = format!("127.0.0.1:{sensor_port}");
    let robot_addr = format!("127.0.0.1:{robot_port}");
    let ws_addr = format!("127.0.0.1:{ws_port}");

    let sensord_bin = PathBuf::from(env!("CARGO_BIN_EXE_robotd"))
        .with_file_name(if cfg!(windows) { "sensord.exe" } else { "sensord" });
    let linkd_bin = PathBuf::from(env!("CARGO_BIN_EXE_robotd"))
        .with_file_name(if cfg!(windows) { "linkd.exe" } else { "linkd" });

    let mut sensord = ChildGuard(
        Command::new(&sensord_bin)
            .args(["--fake", "--hz", "50", "--listen", &sensor_addr])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sensord"),
    );

    let _robotd = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_robotd"))
            .args([
                "--bundle",
                bundle_dir.to_str().unwrap(),
                "--bus",
                "sim",
                "--listen",
                &robot_addr,
                "--sensor-addr",
                &sensor_addr,
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn robotd"),
    );

    let _linkd = ChildGuard(
        Command::new(&linkd_bin)
            .args(["--robot-addr", &robot_addr, "--ws-listen", &ws_addr])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn linkd"),
    );

    // Wait for robotd to come up and subscribe to sensord
    let ep = Endpoint::parse(&robot_addr).unwrap();
    let mut connected = None;
    for _ in 0..30 {
        if let Ok(s) = connect(&ep).await {
            connected = Some(s);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let stream = connected.expect("robotd reachable");
    let (r, mut w) = tokio::io::split(stream);
    let mut reader = BufReader::new(r);

    // Wait briefly so sensord frames arrive
    tokio::time::sleep(Duration::from_millis(250)).await;

    let req = Request::call(
        Id::Number(1),
        &Call::SetCommand(SetCommandParams {
            vx: 0.25,
            vy: 0.0,
            wz: 0.1,
            mode: ControlMode::Walk,
        }),
    );
    w.write_all(format!("{}\n", serde_json::to_string(&req).unwrap()).as_bytes())
        .await
        .unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).await.unwrap();
    let resp: Response = serde_json::from_str(line.trim()).unwrap();
    assert!(resp.error.is_none());

    // Verify health reports sensor_stale == false while sensord is alive
    line.clear();
    let h_req = Request::call(Id::Number(2), &Call::GetHealth);
    w.write_all(format!("{}\n", serde_json::to_string(&h_req).unwrap()).as_bytes())
        .await
        .unwrap();
    reader.read_line(&mut line).await.unwrap();
    let h_resp: Response = serde_json::from_str(line.trim()).unwrap();
    let health: HealthResult = serde_json::from_value(h_resp.result.unwrap()).unwrap();
    assert!(health.healthy);
    assert!(!health.sensor_stale, "sensord should be live");

    // Kill sensord: robotd MUST stay alive and switch to sensor_stale == true!
    let _ = sensord.0.kill();
    let _ = sensord.0.wait();
    tokio::time::sleep(Duration::from_millis(400)).await;

    line.clear();
    let h_req2 = Request::call(Id::Number(3), &Call::GetHealth);
    w.write_all(format!("{}\n", serde_json::to_string(&h_req2).unwrap()).as_bytes())
        .await
        .unwrap();
    reader.read_line(&mut line).await.unwrap();
    let h_resp2: Response = serde_json::from_str(line.trim()).unwrap();
    let health2: HealthResult = serde_json::from_value(h_resp2.result.unwrap()).unwrap();
    assert!(health2.healthy, "robotd loop must not crash when sensord dies");
    assert!(health2.sensor_stale, "robotd must flag sensor_stale=true after sensord stops");

    // Verify linkd WebSocket gateway returns fail-closed JSON-RPC errors on invalid payloads
    let mut ws_conn = None;
    for _ in 0..20 {
        if let Ok((ws, _)) = tokio_tungstenite::connect_async(format!("ws://{ws_addr}")).await {
            ws_conn = Some(ws);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mut ws = ws_conn.expect("linkd ws reachable");
    ws.send(Message::Text("{bad_json".into())).await.unwrap();
    let mut saw_parse_err = false;
    for _ in 0..100 {
        let msg = tokio::time::timeout(Duration::from_secs(1), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(txt) = msg.to_text() {
            if let Ok(r) = serde_json::from_str::<Response>(txt) {
                if let Some(err) = r.error {
                    assert_eq!(err.code, code::PARSE_ERROR);
                    saw_parse_err = true;
                    break;
                }
            }
        }
    }
    assert!(saw_parse_err, "linkd must return PARSE_ERROR over WebSocket");

    ws.send(Message::Text(r#"{"vx":0.1,"vy":0.0,"wz":0.0,"typo":1}"#.into()))
        .await
        .unwrap();
    let mut saw_invalid_params = false;
    for _ in 0..100 {
        let msg = tokio::time::timeout(Duration::from_secs(1), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(txt) = msg.to_text() {
            if let Ok(r) = serde_json::from_str::<Response>(txt) {
                if let Some(err) = r.error {
                    assert_eq!(err.code, code::INVALID_PARAMS);
                    saw_invalid_params = true;
                    break;
                }
            }
        }
    }
    assert!(saw_invalid_params, "linkd must return INVALID_PARAMS on unknown WS field");
}

//! IPC contracts between `robotd`, `sensord`, `linkd`, and `robotctl`.
//!
//! Wire format: JSON-RPC 2.0 NDJSON (one object per line).
//! All incoming parameter structs use `#[serde(deny_unknown_fields)]` so mismatched or stale
//! clients fail closed with [`code::INVALID_PARAMS`] instead of silently dropping fields.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JSONRPC_VERSION: &str = "2.0";
pub const API_VERSION: u32 = 1;

pub mod method {
    pub const HELLO: &str = "hello";
    pub const ROBOT_SET_COMMAND: &str = "robot.set_command";
    pub const ROBOT_GET_HEALTH: &str = "robot.get_health";
    pub const ROBOT_LOAD_POLICY: &str = "robot.load_policy";
    pub const ROBOT_RELAX: &str = "robot.relax";
    pub const ROBOT_INIT_SERVOS: &str = "robot.init_servos";
    pub const ROBOT_GET_STATE: &str = "robot.get_state";
    pub const ROBOT_SUBSCRIBE: &str = "robot.subscribe";
    pub const SENSOR_FRAME: &str = "sensor.frame";
    pub const ROBOT_TELEMETRY: &str = "robot.telemetry";
}

pub mod code {
    pub const PARSE_ERROR: i32 = -32700;
    pub const INVALID_REQUEST: i32 = -32600;
    pub const METHOD_NOT_FOUND: i32 = -32601;
    pub const INVALID_PARAMS: i32 = -32602;
    pub const INTERNAL_ERROR: i32 = -32603;
    pub const BOOT_GATE_REFUSED: i32 = -32001;
    pub const SAFETY_REFUSED: i32 = -32002;
}

pub fn monotonic_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Id {
    Number(i64),
    String(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ControlMode {
    #[default]
    Walk,
    Prowl,
    Threat,
    Climb,
    Stand,
    Relax,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelloParams {
    pub client: String,
    #[serde(default)]
    pub api_version: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetCommandParams {
    pub vx: f64,
    pub vy: f64,
    pub wz: f64,
    #[serde(default)]
    pub mode: ControlMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadPolicyParams {
    pub slot: String,
    pub path: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmptyParams {}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorFrame {
    pub seq: u64,
    pub t_ns: u64,
    pub imu_quat: [f64; 4],
    pub imu_gyro: [f64; 3],
    pub projected_gravity: [f64; 3],
    #[serde(default)]
    pub tof_grid_mm: Option<Vec<i16>>,
    #[serde(default)]
    pub thermal_max_c: Option<f64>,
    pub stale: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryFrame {
    pub seq: u64,
    pub t_ns: u64,
    pub robot_id: String,
    pub robot_hash: String,
    pub mode: ControlMode,
    pub healthy: bool,
    pub bus_voltage_v: f64,
    pub joint_pos: Vec<f64>,
    pub joint_targets: Vec<f64>,
    pub sensor_stale: bool,
    pub safety_limits: Vec<String>,
    pub loop_hz: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelloResult {
    pub service: String,
    pub api_version: u32,
    pub robot_id: String,
    pub robot_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealthResult {
    pub healthy: bool,
    pub degraded: bool,
    pub robot_id: String,
    pub robot_hash: String,
    pub bus_backend: String,
    pub loop_hz: f64,
    pub sensor_stale: bool,
    pub bus_voltage_v: f64,
    pub policy_slot: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionResult {
    pub accepted: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    Hello(HelloParams),
    SetCommand(SetCommandParams),
    GetHealth,
    LoadPolicy(LoadPolicyParams),
    Relax,
    InitServos,
    GetState,
    Subscribe,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Notification {
    SensorFrame(SensorFrame),
    Telemetry(TelemetryFrame),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Id>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

impl Request {
    pub fn call(id: Id, call: &Call) -> Self {
        let (method, params) = match call {
            Call::Hello(p) => (method::HELLO, Some(serde_json::to_value(p).unwrap())),
            Call::SetCommand(p) => (method::ROBOT_SET_COMMAND, Some(serde_json::to_value(p).unwrap())),
            Call::GetHealth => (method::ROBOT_GET_HEALTH, None),
            Call::LoadPolicy(p) => (method::ROBOT_LOAD_POLICY, Some(serde_json::to_value(p).unwrap())),
            Call::Relax => (method::ROBOT_RELAX, None),
            Call::InitServos => (method::ROBOT_INIT_SERVOS, None),
            Call::GetState => (method::ROBOT_GET_STATE, None),
            Call::Subscribe => (method::ROBOT_SUBSCRIBE, None),
        };
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(id),
            method: method.to_owned(),
            params,
        }
    }

    pub fn notify_call(call: &Call) -> Self {
        let mut req = Self::call(Id::Number(0), call);
        req.id = None;
        req
    }

    pub fn notify(note: &Notification) -> Self {
        let (method, params) = match note {
            Notification::SensorFrame(f) => (method::SENSOR_FRAME, serde_json::to_value(f).unwrap()),
            Notification::Telemetry(t) => (method::ROBOT_TELEMETRY, serde_json::to_value(t).unwrap()),
        };
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: None,
            method: method.to_owned(),
            params: Some(params),
        }
    }

    pub fn as_call(&self) -> Result<Call, RpcError> {
        if self.jsonrpc != JSONRPC_VERSION {
            return Err(RpcError::new(
                code::INVALID_REQUEST,
                format!("unsupported jsonrpc version: {}", self.jsonrpc),
            ));
        }
        let val = self
            .params
            .clone()
            .unwrap_or_else(|| Value::Object(Default::default()));

        match self.method.as_str() {
            method::HELLO => serde_json::from_value::<HelloParams>(val)
                .map(Call::Hello)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_SET_COMMAND => serde_json::from_value::<SetCommandParams>(val)
                .map(Call::SetCommand)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_GET_HEALTH => serde_json::from_value::<EmptyParams>(val)
                .map(|_| Call::GetHealth)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_LOAD_POLICY => serde_json::from_value::<LoadPolicyParams>(val)
                .map(Call::LoadPolicy)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_RELAX => serde_json::from_value::<EmptyParams>(val)
                .map(|_| Call::Relax)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_INIT_SERVOS => serde_json::from_value::<EmptyParams>(val)
                .map(|_| Call::InitServos)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_GET_STATE => serde_json::from_value::<EmptyParams>(val)
                .map(|_| Call::GetState)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            method::ROBOT_SUBSCRIBE => serde_json::from_value::<EmptyParams>(val)
                .map(|_| Call::Subscribe)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid params: {e}"))),
            other => Err(RpcError::new(
                code::METHOD_NOT_FOUND,
                format!("unknown method: {other}"),
            )),
        }
    }

    pub fn as_notification(&self) -> Result<Notification, RpcError> {
        if self.jsonrpc != JSONRPC_VERSION {
            return Err(RpcError::new(
                code::INVALID_REQUEST,
                format!("unsupported jsonrpc version: {}", self.jsonrpc),
            ));
        }
        let val = self
            .params
            .clone()
            .unwrap_or_else(|| Value::Object(Default::default()));
        match self.method.as_str() {
            method::SENSOR_FRAME => serde_json::from_value::<SensorFrame>(val)
                .map(Notification::SensorFrame)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid sensor.frame: {e}"))),
            method::ROBOT_TELEMETRY => serde_json::from_value::<TelemetryFrame>(val)
                .map(Notification::Telemetry)
                .map_err(|e| RpcError::new(code::INVALID_PARAMS, format!("invalid robot.telemetry: {e}"))),
            other => Err(RpcError::new(
                code::METHOD_NOT_FOUND,
                format!("unknown notification: {other}"),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

impl RpcError {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Id>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl Response {
    pub fn ok<T: Serialize>(id: Option<Id>, value: &T) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(serde_json::to_value(value).unwrap()),
            error: None,
        }
    }

    pub fn err(id: Option<Id>, error: RpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Cross-platform IPC endpoint: Unix Domain Socket (Linux/Pi5) or TCP loopback (Windows/dev).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    Tcp(SocketAddr),
    #[cfg(unix)]
    Unix(PathBuf),
}

impl Endpoint {
    pub fn parse(raw: &str) -> Result<Self, TransportError> {
        if let Some(addr_str) = raw.strip_prefix("tcp://") {
            let addr: SocketAddr = addr_str
                .parse()
                .map_err(|e| TransportError::InvalidEndpoint(format!("{raw}: {e}")))?;
            return Ok(Self::Tcp(addr));
        }
        if let Some(path_str) = raw.strip_prefix("unix://") {
            #[cfg(unix)]
            {
                return Ok(Self::Unix(PathBuf::from(path_str)));
            }
            #[cfg(not(unix))]
            {
                let _ = path_str;
                return Err(TransportError::Unsupported(
                    "Unix domain sockets require Unix/Linux; use tcp://127.0.0.1:<port> on Windows".into(),
                ));
            }
        }
        if let Ok(addr) = raw.parse::<SocketAddr>() {
            return Ok(Self::Tcp(addr));
        }
        #[cfg(unix)]
        {
            return Ok(Self::Unix(PathBuf::from(raw)));
        }
        #[cfg(not(unix))]
        {
            let _ = PathBuf::from(raw);
            Err(TransportError::InvalidEndpoint(format!(
                "expected host:port or tcp://host:port on Windows, got '{raw}'"
            )))
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("invalid endpoint: {0}")]
    InvalidEndpoint(String),
    #[error("unsupported transport: {0}")]
    Unsupported(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub mod transport {
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
    use tokio::net::{TcpListener, TcpStream};

    use super::{Endpoint, TransportError};

    pub enum IpcStream {
        Tcp(TcpStream),
        #[cfg(unix)]
        Unix(tokio::net::UnixStream),
    }

    impl AsyncRead for IpcStream {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            match &mut *self {
                IpcStream::Tcp(s) => Pin::new(s).poll_read(cx, buf),
                #[cfg(unix)]
                IpcStream::Unix(s) => Pin::new(s).poll_read(cx, buf),
            }
        }
    }

    impl AsyncWrite for IpcStream {
        fn poll_write(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            match &mut *self {
                IpcStream::Tcp(s) => Pin::new(s).poll_write(cx, buf),
                #[cfg(unix)]
                IpcStream::Unix(s) => Pin::new(s).poll_write(cx, buf),
            }
        }

        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            match &mut *self {
                IpcStream::Tcp(s) => Pin::new(s).poll_flush(cx),
                #[cfg(unix)]
                IpcStream::Unix(s) => Pin::new(s).poll_flush(cx),
            }
        }

        fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            match &mut *self {
                IpcStream::Tcp(s) => Pin::new(s).poll_shutdown(cx),
                #[cfg(unix)]
                IpcStream::Unix(s) => Pin::new(s).poll_shutdown(cx),
            }
        }
    }

    pub enum IpcListener {
        Tcp(TcpListener),
        #[cfg(unix)]
        Unix(tokio::net::UnixListener),
    }

    impl IpcListener {
        pub async fn bind(endpoint: &Endpoint) -> Result<Self, TransportError> {
            match endpoint {
                Endpoint::Tcp(addr) => {
                    let listener = TcpListener::bind(addr).await?;
                    Ok(Self::Tcp(listener))
                }
                #[cfg(unix)]
                Endpoint::Unix(path) => {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if path.exists() {
                        let _ = std::fs::remove_file(path);
                    }
                    let listener = tokio::net::UnixListener::bind(path)?;
                    Ok(Self::Unix(listener))
                }
            }
        }

        pub fn local_tcp_addr(&self) -> Option<std::net::SocketAddr> {
            match self {
                Self::Tcp(l) => l.local_addr().ok(),
                #[cfg(unix)]
                Self::Unix(_) => None,
            }
        }

        pub async fn accept(&self) -> std::io::Result<IpcStream> {
            match self {
                Self::Tcp(l) => {
                    let (stream, _) = l.accept().await?;
                    let _ = stream.set_nodelay(true);
                    Ok(IpcStream::Tcp(stream))
                }
                #[cfg(unix)]
                Self::Unix(l) => {
                    let (stream, _) = l.accept().await?;
                    Ok(IpcStream::Unix(stream))
                }
            }
        }
    }

    pub async fn connect(endpoint: &Endpoint) -> Result<IpcStream, TransportError> {
        match endpoint {
            Endpoint::Tcp(addr) => {
                let stream = TcpStream::connect(addr).await?;
                let _ = stream.set_nodelay(true);
                Ok(IpcStream::Tcp(stream))
            }
            #[cfg(unix)]
            Endpoint::Unix(path) => {
                let stream = tokio::net::UnixStream::connect(path).await?;
                Ok(IpcStream::Unix(stream))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_fields_fail_closed_with_invalid_params() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"robot.set_command","params":{"vx":0.2,"vy":0.0,"wz":0.0,"mode":"walk","typo":123}}"#;
        let req: Request = serde_json::from_str(raw).unwrap();
        let err = req.as_call().unwrap_err();
        assert_eq!(err.code, code::INVALID_PARAMS);
        assert!(err.message.contains("unknown field"));
    }

    #[test]
    fn unknown_method_returns_method_not_found() {
        let raw = r#"{"jsonrpc":"2.0","id":2,"method":"robot.fly"}"#;
        let req: Request = serde_json::from_str(raw).unwrap();
        let err = req.as_call().unwrap_err();
        assert_eq!(err.code, code::METHOD_NOT_FOUND);
    }

    #[test]
    fn set_command_round_trip() {
        let req = Request::call(
            Id::Number(7),
            &Call::SetCommand(SetCommandParams {
                vx: 0.35,
                vy: -0.1,
                wz: 0.4,
                mode: ControlMode::Prowl,
            }),
        );
        let serialized = serde_json::to_string(&req).unwrap();
        let parsed: Request = serde_json::from_str(&serialized).unwrap();
        assert_eq!(
            parsed.as_call().unwrap(),
            Call::SetCommand(SetCommandParams {
                vx: 0.35,
                vy: -0.1,
                wz: 0.4,
                mode: ControlMode::Prowl
            })
        );
    }

    #[tokio::test]
    async fn tcp_loopback_ndjson_round_trip() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let ep = Endpoint::parse("127.0.0.1:0").unwrap();
        let listener = transport::IpcListener::bind(&ep).await.unwrap();
        let addr = listener.local_tcp_addr().unwrap();

        let srv = tokio::spawn(async move {
            let stream = listener.accept().await.unwrap();
            let (r, mut w) = tokio::io::split(stream);
            let mut reader = BufReader::new(r);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let req: Request = serde_json::from_str(line.trim()).unwrap();
            assert_eq!(req.as_call().unwrap(), Call::GetHealth);
            let resp = Response::ok(req.id, &ActionResult { accepted: true, message: "ok".into() });
            w.write_all(format!("{}\n", serde_json::to_string(&resp).unwrap()).as_bytes())
                .await
                .unwrap();
        });

        let client = transport::connect(&Endpoint::Tcp(addr)).await.unwrap();
        let (r, mut w) = tokio::io::split(client);
        let req = Request::call(Id::Number(1), &Call::GetHealth);
        w.write_all(format!("{}\n", serde_json::to_string(&req).unwrap()).as_bytes())
            .await
            .unwrap();
        let mut reader = BufReader::new(r);
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).await.unwrap();
        let resp: Response = serde_json::from_str(resp_line.trim()).unwrap();
        assert!(resp.error.is_none());
        srv.await.unwrap();
    }
}

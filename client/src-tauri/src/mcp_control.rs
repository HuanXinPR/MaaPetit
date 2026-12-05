//! 本地鉴权 MCP 控制桥（`mcp/v1`）
//!
//! 独立于内置 WebUI HTTP 服务（保持 `webServerEnabled: false` 不变），仅监听 `127.0.0.1:0`，
//! 使用每次启动随机生成的 256-bit CSPRNG Bearer Token、仅当前用户 SID 与 SYSTEM 可读的
//! `<data_dir>/config/.mcp-control.json` 发现文件，并强制拒绝跨源 `Origin` 与非法 `Host`。
//! 严禁在任何日志、错误信息或 HTTP 响应中输出 `token`。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::{AUTHORIZATION, HOST, ORIGIN};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::Emitter;

use crate::commands::app_config::{parse_jsonc, AppConfigState};
use crate::commands::maa_agent::{
    parse_goto_params, resolve_goto_target, start_tasks_impl, FLOW_GOTO_ENTRY,
};
use crate::commands::maa_core::{
    connect_controller_impl, find_win32_windows_impl, load_resource_impl, stop_task_impl,
};
use crate::commands::types::{
    AgentConfig, ControllerConfig, ControllerInfo, InstanceRuntime, LoopConfig, MaaState,
    TaskConfig,
};
use crate::commands::utils::{emit_callback_event, emit_config_changed, emit_state_changed};

const CONTROL_FILE_NAME: &str = ".mcp-control.json";
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_TASKS_PER_REQUEST: usize = 20;
const RESOURCE_LOAD_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_WAIT_SECONDS: f64 = 8.0;
const MIN_WAIT_SECONDS: f64 = 0.5;
const MAX_WAIT_SECONDS: f64 = 20.0;
const ROUTE_TEST_ENTRY: &str = "MaaPetit_RouteTest";
const HIDDEN_GROUPS: &[&str] = &["developer", "developer_zhaoxi", "developer_xinghai"];
const ALLOWED_DEV_TASKS: &[&str] = &["inspect_daily_ui"];

struct ControlHandle {
    control_file: PathBuf,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

static CONTROL_HANDLE: OnceLock<Mutex<Option<ControlHandle>>> = OnceLock::new();
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
static RUN_PLAN_SEQ: AtomicU64 = AtomicU64::new(0);

fn control_slot() -> &'static Mutex<Option<ControlHandle>> {
    CONTROL_HANDLE.get_or_init(|| Mutex::new(None))
}

#[derive(Clone)]
struct AuthConfig {
    token: Arc<String>,
    expected_host: Arc<String>,
}

#[derive(Clone)]
struct McpState {
    app_handle: tauri::AppHandle,
    maa_state: Arc<MaaState>,
    app_config: Arc<AppConfigState>,
    auth: AuthConfig,
    op_lock: Arc<tokio::sync::Mutex<()>>,
}

#[derive(Serialize)]
struct DiscoveryFile {
    version: u32,
    pid: u32,
    host: &'static str,
    port: u16,
    token: String,
    started_at: String,
    app_version: &'static str,
}

#[derive(Deserialize)]
struct PutConfigBody {
    config: Value,
}

#[derive(Deserialize)]
struct McpTaskInput {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    entry: String,
    #[serde(default)]
    pipeline_override: Option<Value>,
}

#[derive(Deserialize)]
struct StartTasksBody {
    #[serde(default)]
    instance_id: Option<String>,
    #[serde(default)]
    page_name: Option<String>,
    tasks: Vec<McpTaskInput>,
    #[serde(default)]
    reload_resources: Option<bool>,
    #[serde(default)]
    auto_connect: Option<bool>,
    #[serde(default)]
    wait_seconds: Option<f64>,
    #[serde(default, alias = "loopConfig")]
    loop_config: Option<LoopConfig>,
    #[serde(default, alias = "startFromIndex")]
    start_from_index: Option<usize>,
    // 显式捕获并在校验阶段拒绝，防止调用方注入任意 Agent 可执行文件或工作目录
    #[serde(default)]
    agent_configs: Option<Value>,
    #[serde(default)]
    cwd: Option<Value>,
}

#[derive(Deserialize, Default)]
struct StopTasksBody {
    #[serde(default)]
    instance_id: Option<String>,
    #[serde(default)]
    page_name: Option<String>,
    #[serde(default)]
    all: Option<bool>,
    #[serde(default)]
    wait_seconds: Option<f64>,
}

struct PreparedStart {
    instance_id: String,
    page_name: String,
    controller_name: Option<String>,
    resource_name: Option<String>,
    tasks: Vec<TaskConfig>,
    entries: Vec<String>,
    reload_resources: bool,
    auto_connect: bool,
    wait_seconds: f64,
    loop_config: Option<LoopConfig>,
    start_from_index: usize,
    interface: Value,
    base_path: String,
    dev_mode: bool,
    route_telemetry: bool,
    tcp_compat_mode: bool,
}

struct StopOutcome {
    was_running: bool,
    still_running: bool,
}

/// 在后台 tokio 任务中启动本地鉴权 MCP 控制桥（独立于 WebUI 12701 服务）。
pub fn start(
    app_handle: tauri::AppHandle,
    maa_state: Arc<MaaState>,
    app_config: Arc<AppConfigState>,
) {
    SHUTTING_DOWN.store(false, Ordering::SeqCst);
    tauri::async_runtime::spawn(async move {
        if let Err(err) = run_server(app_handle, maa_state, app_config).await {
            log::error!("[mcp_control] 启动失败: {}", err);
        }
    });
}

/// 停止控制桥并在 PID 匹配当前进程时清理 `.mcp-control.json`。
pub fn shutdown() {
    SHUTTING_DOWN.store(true, Ordering::SeqCst);
    let handle = control_slot().lock().ok().and_then(|mut slot| slot.take());
    if let Some(mut handle) = handle {
        if let Some(tx) = handle.shutdown_tx.take() {
            let _ = tx.send(());
        }
        cleanup_control_file_if_owned(&handle.control_file, std::process::id());
    }
}

async fn run_server(
    app_handle: tauri::AppHandle,
    maa_state: Arc<MaaState>,
    app_config: Arc<AppConfigState>,
) -> Result<(), String> {
    if SHUTTING_DOWN.load(Ordering::SeqCst) {
        return Ok(());
    }

    let data_path = app_config
        .data_path
        .lock()
        .map_err(|e| e.to_string())?
        .clone();
    if data_path.is_empty() {
        return Err("data_path 未初始化".to_string());
    }

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|e| format!("绑定 127.0.0.1:0 失败: {}", e))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("读取监听端口失败: {}", e))?
        .port();

    let token = generate_token()?;
    let pid = std::process::id();
    let control_file = Path::new(&data_path).join("config").join(CONTROL_FILE_NAME);
    let discovery = DiscoveryFile {
        version: 1,
        pid,
        host: "127.0.0.1",
        port,
        token: token.clone(),
        started_at: chrono::Utc::now().to_rfc3339(),
        app_version: env!("CARGO_PKG_VERSION"),
    };
    let payload = serde_json::to_vec_pretty(&discovery)
        .map_err(|e| format!("序列化发现文件失败: {}", e))?;

    if SHUTTING_DOWN.load(Ordering::SeqCst) {
        return Ok(());
    }
    write_restricted_atomic(&control_file, &payload)?;

    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    {
        let mut slot = control_slot().lock().map_err(|e| e.to_string())?;
        if SHUTTING_DOWN.load(Ordering::SeqCst) {
            cleanup_control_file_if_owned(&control_file, pid);
            return Ok(());
        }
        *slot = Some(ControlHandle {
            control_file: control_file.clone(),
            shutdown_tx: Some(shutdown_tx),
        });
    }

    log::info!(
        "[mcp_control] 本地鉴权控制桥已监听 127.0.0.1:{} (pid={})",
        port,
        pid
    );

    let state = McpState {
        app_handle,
        maa_state,
        app_config,
        auth: AuthConfig {
            token: Arc::new(token),
            expected_host: Arc::new(format!("127.0.0.1:{}", port)),
        },
        op_lock: Arc::new(tokio::sync::Mutex::new(())),
    };
    let router = build_router(state);

    let serve_result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        })
        .await;

    cleanup_control_file_if_owned(&control_file, pid);
    serve_result.map_err(|e| format!("服务异常退出: {}", e))
}

/// 挂载统一兜底、请求体上限与 Origin/Host/Bearer 鉴权层（绝不挂载 CORS 层）。
/// 与 `tauri::AppHandle` 解耦，供生产 `build_router` 与 `--lib` 单元测试共用同一套安全中间件。
fn apply_security_layers(router: Router, auth: AuthConfig) -> Router {
    router
        .fallback(|| async { err_resp(StatusCode::NOT_FOUND, "not found") })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(auth, auth_middleware))
}

/// 构建控制桥路由（不挂载任何 CORS 层，全部请求强制过 Origin/Host/Bearer 中间件）。
fn build_router(state: McpState) -> Router {
    let auth = state.auth.clone();
    let router = Router::new()
        .route("/mcp/v1/status", get(handle_status))
        .route("/mcp/v1/config", get(handle_get_config).put(handle_put_config))
        .route("/mcp/v1/tasks/start", post(handle_start_tasks))
        .route("/mcp/v1/tasks/stop", post(handle_stop_tasks))
        .route("/mcp/v1/tasks/restart", post(handle_restart_tasks))
        .route("/mcp/v1/resources/reload", post(handle_reload_resources))
        .with_state(state);
    apply_security_layers(router, auth)
}

async fn auth_middleware(State(auth): State<AuthConfig>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    if headers.contains_key(ORIGIN) {
        return err_resp(StatusCode::FORBIDDEN, "cross-origin request rejected");
    }

    let mut host_iter = headers.get_all(HOST).iter();
    let host_ok = match (host_iter.next(), host_iter.next()) {
        (Some(val), None) => val.to_str().ok() == Some(auth.expected_host.as_str()),
        _ => false,
    };
    if !host_ok {
        return err_resp(StatusCode::FORBIDDEN, "invalid host header");
    }

    let mut auth_iter = headers.get_all(AUTHORIZATION).iter();
    let auth_ok = match (auth_iter.next(), auth_iter.next()) {
        (Some(val), None) => val
            .to_str()
            .ok()
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|provided| constant_time_eq(provided.as_bytes(), auth.token.as_bytes())),
        _ => false,
    };
    if !auth_ok {
        return err_resp(StatusCode::UNAUTHORIZED, "unauthorized");
    }

    next.run(req).await
}

fn ok_resp(data: Value) -> Response {
    (StatusCode::OK, Json(json!({ "ok": true, "data": data }))).into_response()
}

fn err_resp(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "ok": false, "error": message.into() })),
    )
        .into_response()
}

fn parse_json_body<T: for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, Response> {
    serde_json::from_slice::<T>(body)
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, format!("invalid JSON body: {}", e)))
}

fn parse_optional_json_body<T: for<'de> Deserialize<'de> + Default>(
    body: &Bytes,
) -> Result<T, Response> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(T::default());
    }
    parse_json_body(body)
}

/// 常时字节比对：长度不同亦不提前返回，全字节 XOR 累加避免时序侧信道。
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let lhs = a.get(i).copied().unwrap_or(0);
        let rhs = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(lhs ^ rhs);
    }
    std::hint::black_box(diff) == 0
}

fn clamp_wait_seconds(raw: Option<f64>) -> f64 {
    match raw {
        Some(v) if v.is_finite() => v.clamp(MIN_WAIT_SECONDS, MAX_WAIT_SECONDS),
        _ => DEFAULT_WAIT_SECONDS,
    }
}

fn collect_alive_agent_pids(instance: &mut InstanceRuntime) -> Vec<u32> {
    instance
        .agent_children
        .iter_mut()
        .filter_map(|child| match child.try_wait() {
            Ok(None) => Some(child.id()),
            _ => None,
        })
        .collect()
}

// ============================================================================
// HTTP 路由处理器
// ============================================================================

async fn handle_status(State(state): State<McpState>) -> Response {
    build_status_response(&state.app_config, &state.maa_state)
}

fn build_status_response(app_config: &AppConfigState, maa_state: &MaaState) -> Response {
    let interface_version = app_config
        .project_interface
        .lock()
        .ok()
        .and_then(|pi| {
            pi.as_ref()
                .and_then(|v| v.get("version"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    let base_path = app_config
        .base_path
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let data_path = app_config
        .data_path
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let configured: Vec<(String, String)> = app_config
        .config
        .lock()
        .ok()
        .and_then(|cfg| {
            cfg.get("instances").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let id = item.get("id").and_then(|v| v.as_str())?.to_string();
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&id)
                            .to_string();
                        Some((id, name))
                    })
                    .collect()
            })
        })
        .unwrap_or_default();

    let mut runtime_map: HashMap<String, Value> = HashMap::new();
    {
        let mut instances = match maa_state.instances.lock() {
            Ok(g) => g,
            Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
        for (id, inst) in instances.iter_mut() {
            let is_running = inst.is_busy();
            if !is_running && inst.stop_in_progress {
                inst.stop_in_progress = false;
                inst.stop_started_at = None;
            }
            let connected = inst.controller.as_ref().is_some_and(|c| c.connected());
            let resource_loaded = inst.resource.as_ref().is_some_and(|r| r.loaded());
            let agent_pids = collect_alive_agent_pids(inst);
            runtime_map.insert(
                id.clone(),
                json!({
                    "is_running": is_running,
                    "connected": connected,
                    "resource_loaded": resource_loaded,
                    "agent_pids": agent_pids,
                    "overall_status": inst.task_run_state.overall_status,
                    "current_task_index": inst.task_run_state.current_task_index,
                    "pending_task_ids": inst.task_run_state.pending_task_ids,
                    "statuses": inst.task_run_state.statuses,
                    "loop_count": inst.task_run_state.loop_count,
                    "max_loops": inst.task_run_state.max_loops,
                }),
            );
        }
    }

    let mut seen = HashSet::new();
    let mut ordered_instances = Vec::with_capacity(configured.len());
    let mut ordered_running = Vec::new();
    for (id, name) in configured {
        seen.insert(id.clone());
        let rt = runtime_map.remove(&id);
        let is_running = rt
            .as_ref()
            .and_then(|v| v.get("is_running"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if is_running {
            ordered_running.push(id.clone());
        }
        ordered_instances.push(build_instance_status_json(&id, &name, rt.as_ref()));
    }
    let mut extras: Vec<String> = runtime_map.keys().cloned().collect();
    extras.sort();
    for id in extras {
        if seen.contains(&id) {
            continue;
        }
        let rt = runtime_map.remove(&id);
        if rt
            .as_ref()
            .and_then(|v| v.get("is_running"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            ordered_running.push(id.clone());
        }
        ordered_instances.push(build_instance_status_json(&id, &id, rt.as_ref()));
    }

    ok_resp(json!({
        "pid": std::process::id(),
        "app_version": env!("CARGO_PKG_VERSION"),
        "interface_version": interface_version,
        "base_path": base_path,
        "data_path": data_path,
        "active_running_instances": ordered_running,
        "instances": ordered_instances,
    }))
}

fn build_instance_status_json(id: &str, name: &str, rt: Option<&Value>) -> Value {
    json!({
        "id": id,
        "name": name,
        "is_running": rt.and_then(|v| v.get("is_running")).and_then(|v| v.as_bool()).unwrap_or(false),
        "connected": rt.and_then(|v| v.get("connected")).and_then(|v| v.as_bool()).unwrap_or(false),
        "resource_loaded": rt.and_then(|v| v.get("resource_loaded")).and_then(|v| v.as_bool()).unwrap_or(false),
        "agent_pids": rt.and_then(|v| v.get("agent_pids")).cloned().unwrap_or_else(|| json!([])),
        "overall_status": rt.and_then(|v| v.get("overall_status")).cloned().unwrap_or(Value::Null),
        "current_task_index": rt.and_then(|v| v.get("current_task_index")).and_then(|v| v.as_u64()).unwrap_or(0),
        "pending_task_ids": rt.and_then(|v| v.get("pending_task_ids")).cloned().unwrap_or_else(|| json!([])),
        "statuses": rt.and_then(|v| v.get("statuses")).cloned().unwrap_or_else(|| json!({})),
        "loop_count": rt.and_then(|v| v.get("loop_count")).and_then(|v| v.as_u64()).unwrap_or(0),
        "max_loops": rt.and_then(|v| v.get("max_loops")).cloned().unwrap_or(Value::Null),
    })
}

async fn handle_get_config(State(state): State<McpState>) -> Response {
    match state.app_config.config.lock() {
        Ok(cfg) => ok_resp(json!({ "config": cfg.clone() })),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_put_config(State(state): State<McpState>, body: Bytes) -> Response {
    let req: PutConfigBody = match parse_json_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = req.config.as_object() else {
        return err_resp(StatusCode::BAD_REQUEST, "config must be a JSON object");
    };
    let Some(instances) = obj.get("instances").and_then(|v| v.as_array()) else {
        return err_resp(StatusCode::BAD_REQUEST, "config.instances must be an array");
    };
    if obj.get("settings").and_then(|v| v.as_object()).is_none() {
        return err_resp(StatusCode::BAD_REQUEST, "config.settings must be an object");
    }
    let instance_count = instances.len();

    if let Err(err) = state.app_config.save_config(req.config) {
        let status = if err.contains("拒绝用空实例列表") {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        return err_resp(status, err);
    }

    emit_config_changed(&state.app_handle);
    ok_resp(json!({ "saved": true, "instance_count": instance_count }))
}

async fn handle_start_tasks(State(state): State<McpState>, body: Bytes) -> Response {
    let req: StartTasksBody = match parse_json_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let _op_guard = state.op_lock.lock().await;
    let prepared = match prepare_start(&state.app_config, req) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let already_running = match state.maa_state.instances.lock() {
        Ok(instances) => instances
            .get(&prepared.instance_id)
            .is_some_and(InstanceRuntime::is_busy),
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if already_running {
        return err_resp(
            StatusCode::CONFLICT,
            format!("实例「{}」正在运行中", prepared.page_name),
        );
    }

    match execute_start(&state.app_handle, &state.maa_state, prepared).await {
        Ok(data) => ok_resp(data),
        Err(resp) => resp,
    }
}

async fn handle_stop_tasks(State(state): State<McpState>, body: Bytes) -> Response {
    let req: StopTasksBody = match parse_optional_json_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let wait_timeout = Duration::from_secs_f64(clamp_wait_seconds(req.wait_seconds));

    let _op_guard = state.op_lock.lock().await;
    let stop_all = req.all.unwrap_or(false)
        || (is_blank(req.instance_id.as_deref()) && is_blank(req.page_name.as_deref()));

    let target_ids: Vec<String> = if stop_all {
        match state.maa_state.instances.lock() {
            Ok(mut instances) => instances
                .iter_mut()
                .filter_map(|(id, inst)| {
                    let running = inst.is_busy()
                        || !inst.agent_clients.is_empty()
                        || !collect_alive_agent_pids(inst).is_empty();
                    running.then(|| id.clone())
                })
                .collect(),
            Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        let cfg = match state.app_config.config.lock() {
            Ok(g) => g.clone(),
            Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
        match resolve_instance_meta(&cfg, req.instance_id.as_deref(), req.page_name.as_deref()) {
            Ok((id, _, _, _)) => vec![id],
            Err(msg) => return err_resp(StatusCode::NOT_FOUND, msg),
        }
    };

    let mut stopped_instances = Vec::new();
    let mut still_running = Vec::new();
    let mut any_was_running = false;
    for id in target_ids {
        match stop_instance_sync(&state.app_handle, &state.maa_state, &id, wait_timeout).await {
            Ok(outcome) => {
                if outcome.was_running {
                    any_was_running = true;
                    stopped_instances.push(id.clone());
                }
                if outcome.still_running {
                    still_running.push(id);
                }
            }
            Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
        }
    }

    ok_resp(json!({
        "stopped_instances": stopped_instances,
        "was_running": any_was_running,
        "still_running": still_running,
    }))
}

async fn handle_restart_tasks(State(state): State<McpState>, body: Bytes) -> Response {
    let req: StartTasksBody = match parse_json_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let _op_guard = state.op_lock.lock().await;
    // 在停止旧任务前完成全部参数、任务白名单与 pipeline 预校验，避免非法请求中断运行中任务
    let prepared = match prepare_start(&state.app_config, req) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if prepared.reload_resources {
        if let Err(err) = validate_pipeline_dir(Path::new(&prepared.base_path)) {
            return err_resp(StatusCode::BAD_REQUEST, err);
        }
    }

    let wait_timeout = Duration::from_secs_f64(prepared.wait_seconds);
    let stop_outcome = match stop_instance_sync(
        &state.app_handle,
        &state.maa_state,
        &prepared.instance_id,
        wait_timeout,
    )
    .await
    {
        Ok(o) => o,
        Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    if stop_outcome.still_running {
        return err_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("实例「{}」在超时内未完全停止，已中止重启", prepared.page_name),
        );
    }

    match execute_start(&state.app_handle, &state.maa_state, prepared).await {
        Ok(mut data) => {
            if let Some(obj) = data.as_object_mut() {
                obj.insert(
                    "stopped_previous".to_string(),
                    Value::Bool(stop_outcome.was_running),
                );
            }
            ok_resp(data)
        }
        Err(resp) => resp,
    }
}

async fn handle_reload_resources(State(state): State<McpState>, body: Bytes) -> Response {
    if let Err(resp) = parse_optional_json_body::<Value>(&body) {
        return resp;
    }

    let _op_guard = state.op_lock.lock().await;

    let (running_ids, loaded_ids): (Vec<String>, Vec<String>) = match state.maa_state.instances.lock()
    {
        Ok(mut instances) => {
            let mut running = Vec::new();
            let mut loaded = Vec::new();
            for (id, inst) in instances.iter_mut() {
                let busy = inst.is_busy()
                    || !inst.agent_clients.is_empty()
                    || !collect_alive_agent_pids(inst).is_empty();
                if busy {
                    running.push(id.clone());
                }
                if inst.resource.is_some() {
                    loaded.push(id.clone());
                }
            }
            (running, loaded)
        }
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if !running_ids.is_empty() {
        return err_resp(
            StatusCode::CONFLICT,
            format!("存在运行中的任务实例，无法重载资源: {}", running_ids.join(", ")),
        );
    }

    let base_path = match state.app_config.base_path.lock() {
        Ok(g) if !g.is_empty() => g.clone(),
        Ok(_) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "base_path 未初始化"),
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if let Err(err) = validate_pipeline_dir(Path::new(&base_path)) {
        return err_resp(StatusCode::BAD_REQUEST, err);
    }

    let interface_version = match state.app_config.reload_interface(Path::new(&base_path)) {
        Ok(v) => v,
        Err(err) => return err_resp(StatusCode::BAD_REQUEST, err),
    };
    let interface = match state.app_config.project_interface.lock() {
        Ok(g) => match g.clone() {
            Some(v) => v,
            None => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "interface 未加载"),
        },
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let config = match state.app_config.config.lock() {
        Ok(g) => g.clone(),
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let mut reloaded_instances = Vec::new();
    for id in loaded_ids {
        let resource_name = find_instance_resource_name(&config, &id);
        let paths = match resolve_resource_paths(&interface, &base_path, resource_name.as_deref()) {
            Ok(p) => p,
            Err(err) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err),
        };
        if let Err(err) =
            load_and_wait_resource(&state.app_handle, &state.maa_state, &id, &paths).await
        {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, err);
        }
        reloaded_instances.push(id);
    }

    if let Err(err) = state.app_handle.emit("interface-reloaded-external", ()) {
        log::warn!("[mcp_control] emit interface-reloaded-external failed: {}", err);
    }

    ok_resp(json!({
        "interface_version": interface_version,
        "reloaded_instances": reloaded_instances,
    }))
}

// ============================================================================
// 任务校验、连接、资源加载与启停编排
// ============================================================================

fn is_blank(s: Option<&str>) -> bool {
    s.map(|v| v.trim().is_empty()).unwrap_or(true)
}

fn prepare_start(app_config: &AppConfigState, req: StartTasksBody) -> Result<PreparedStart, Response> {
    if req.agent_configs.is_some() || req.cwd.is_some() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "agent_configs and cwd are not allowed",
        ));
    }
    if req.tasks.is_empty() || req.tasks.len() > MAX_TASKS_PER_REQUEST {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            format!("tasks must contain 1..={} items", MAX_TASKS_PER_REQUEST),
        ));
    }

    let interface = app_config
        .project_interface
        .lock()
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .clone()
        .ok_or_else(|| err_resp(StatusCode::INTERNAL_SERVER_ERROR, "interface.json 未加载"))?;
    let base_path = app_config
        .base_path
        .lock()
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .clone();
    if base_path.is_empty() {
        return Err(err_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            "base_path 未初始化",
        ));
    }
    let config = app_config
        .config
        .lock()
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .clone();

    let (instance_id, page_name, controller_name, resource_name) =
        resolve_instance_meta(&config, req.instance_id.as_deref(), req.page_name.as_deref())
            .map_err(|msg| err_resp(StatusCode::NOT_FOUND, msg))?;

    let mut tasks = Vec::with_capacity(req.tasks.len());
    let mut entries = Vec::with_capacity(req.tasks.len());
    for item in req.tasks {
        let entry = item.entry.trim().to_string();
        let req_name = item
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let matched_name = validate_task_entry(&interface, &entry, req_name)
            .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, msg))?;
        let pipeline_override = if entry == FLOW_GOTO_ENTRY {
            normalize_goto_override(item.pipeline_override)
                .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, msg))?
        } else {
            normalize_pipeline_override(item.pipeline_override)
                .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, msg))?
        };
        let selected_task_id = item
            .id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        entries.push(entry.clone());
        tasks.push(TaskConfig {
            entry,
            pipeline_override,
            selected_task_id,
            task_name: req_name.map(str::to_string).or(matched_name),
            options: None,
        });
    }

    let start_from_index = req.start_from_index.unwrap_or(0);
    if start_from_index >= tasks.len() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            format!(
                "start_from_index {} 越界（tasks 共 {} 项）",
                start_from_index,
                tasks.len()
            ),
        ));
    }

    // 校验所有虚拟 Goto 节点参数范围、目标越界与自跳
    for (idx, task) in tasks.iter().enumerate() {
        if task.entry == FLOW_GOTO_ENTRY {
            let params = parse_goto_params(&task.pipeline_override)
                .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, format!("第 #{} 项跳转节点无效: {msg}", idx + 1)))?;
            resolve_goto_target(&params, &tasks, idx)
                .map_err(|msg| err_resp(StatusCode::BAD_REQUEST, msg))?;
        }
    }

    // 未显式传入 loop_config 时，自动继承目标实例已保存且启用的 loopSettings
    let loop_config = match req.loop_config {
        Some(cfg) => Some(cfg.sanitized()),
        None => find_instance_saved_loop_config(&config, &instance_id),
    };

    let settings = config.get("settings");
    let dev_mode = settings
        .and_then(|s| s.get("devMode"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let help_improve = settings
        .and_then(|s| s.get("helpImproveSoftware"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let route_tel = settings
        .and_then(|s| s.get("helpImproveRouteTelemetry"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let tcp_compat_mode = settings
        .and_then(|s| s.get("tcpCompatMode"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Ok(PreparedStart {
        instance_id,
        page_name,
        controller_name,
        resource_name,
        tasks,
        entries,
        reload_resources: req.reload_resources.unwrap_or(false),
        auto_connect: req.auto_connect.unwrap_or(true),
        wait_seconds: clamp_wait_seconds(req.wait_seconds),
        loop_config,
        start_from_index,
        interface,
        base_path,
        dev_mode,
        route_telemetry: help_improve && route_tel,
        tcp_compat_mode,
    })
}

async fn execute_start(
    app_handle: &tauri::AppHandle,
    maa_state: &Arc<MaaState>,
    prepared: PreparedStart,
) -> Result<Value, Response> {
    crate::commands::maa_library::ensure_loaded(maa_state)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    {
        let mut instances = maa_state
            .instances
            .lock()
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        instances
            .entry(prepared.instance_id.clone())
            .or_insert_with(InstanceRuntime::default);
    }

    let (is_connected, is_resource_loaded) = {
        let instances = maa_state
            .instances
            .lock()
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let inst = instances.get(&prepared.instance_id);
        (
            inst.and_then(|i| i.controller.as_ref())
                .is_some_and(|c| c.connected()),
            inst.and_then(|i| i.resource.as_ref())
                .is_some_and(|r| r.loaded()),
        )
    };

    let ctrl_def = select_controller_def(&prepared.interface, prepared.controller_name.as_deref());
    if !is_connected {
        if !prepared.auto_connect {
            return Err(err_resp(
                StatusCode::CONFLICT,
                "实例未连接控制器，且 auto_connect=false",
            ));
        }
        let ctrl_obj = ctrl_def.ok_or_else(|| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "interface.json 缺少 Win32 控制器定义",
            )
        })?;
        let win32 = ctrl_obj.get("win32").ok_or_else(|| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "控制器定义缺少 win32 配置",
            )
        })?;
        let class_regex = win32
            .get("class_regex")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let window_regex = win32
            .get("window_regex")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        let windows = find_win32_windows_impl(maa_state.clone(), class_regex, window_regex)
            .await
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        let target = windows.first().ok_or_else(|| {
            err_resp(
                StatusCode::CONFLICT,
                "未找到匹配的《星布谷地》游戏窗口，请先启动游戏",
            )
        })?;

        let ctrl_cfg = build_win32_controller_config(ctrl_obj, target.handle);
        let app_clone = app_handle.clone();
        let on_event = Arc::new(move |msg: &str, detail: &str| {
            emit_callback_event(&app_clone, msg, detail);
        });
        connect_controller_impl(
            maa_state.clone(),
            prepared.instance_id.clone(),
            ctrl_cfg,
            on_event,
        )
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        emit_state_changed(app_handle, &prepared.instance_id, "connected");
    }

    let need_resource_load = !is_resource_loaded || prepared.reload_resources;
    if need_resource_load {
        validate_pipeline_dir(Path::new(&prepared.base_path))
            .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e))?;
        let paths = resolve_resource_paths(
            &prepared.interface,
            &prepared.base_path,
            prepared.resource_name.as_deref(),
        )
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        load_and_wait_resource(app_handle, maa_state, &prepared.instance_id, &paths)
            .await
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    }

    let agent_configs = extract_agent_configs(&prepared.interface);
    let pi_envs = build_pi_envs(&prepared, ctrl_def);
    let controller_info = ctrl_def.map(|c| ControllerInfo {
        name: c.get("name").and_then(|v| v.as_str()).map(str::to_string),
        type_name: c.get("type").and_then(|v| v.as_str()).map(str::to_string),
    });

    let max_loops = prepared
        .loop_config
        .as_ref()
        .filter(|c| c.enabled)
        .map(|c| c.count);
    let task_ids = start_tasks_impl(
        app_handle.clone(),
        maa_state,
        prepared.instance_id.clone(),
        prepared.tasks,
        agent_configs,
        prepared.base_path,
        prepared.tcp_compat_mode,
        Some(pi_envs),
        true,
        controller_info,
        prepared.loop_config,
        Some(prepared.start_from_index),
    )
    .await
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let (agent_pids, loop_count, runtime_max_loops) = maa_state
        .instances
        .lock()
        .ok()
        .and_then(|mut map| {
            map.get_mut(&prepared.instance_id).map(|inst| {
                (
                    collect_alive_agent_pids(inst),
                    inst.task_run_state.loop_count,
                    inst.task_run_state.max_loops,
                )
            })
        })
        .unwrap_or_else(|| (Vec::new(), 1, max_loops));

    Ok(json!({
        "instance_id": prepared.instance_id,
        "page_name": prepared.page_name,
        "task_ids": task_ids,
        "agent_pids": agent_pids,
        "entries": prepared.entries,
        "reloaded_resources": prepared.reload_resources,
        "loop_count": loop_count,
        "max_loops": runtime_max_loops,
    }))
}

/// 同步停止单个实例并等待 tasker 与 `mxu-agent` 子进程彻底退出（超时强杀兜底）。
async fn stop_instance_sync(
    app_handle: &tauri::AppHandle,
    maa_state: &Arc<MaaState>,
    instance_id: &str,
    timeout: Duration,
) -> Result<StopOutcome, String> {
    let deadline = Instant::now() + timeout;
    let (exists, was_running) = {
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        match instances.get_mut(instance_id) {
            Some(inst) => {
                let running = inst.is_busy()
                    || !inst.agent_clients.is_empty()
                    || !collect_alive_agent_pids(inst).is_empty();
                (true, running)
            }
            None => (false, false),
        }
    };
    if !exists {
        return Ok(StopOutcome {
            was_running: false,
            still_running: false,
        });
    }

    if let Err(err) = stop_task_impl(maa_state, instance_id) {
        if err != "Instance not found" {
            return Err(err);
        }
    }

    // 1. 等待后台 `pc` 调度器与 MaaTasker 退出运行态（给后续 agent 优雅退出留出余量）
    let tasker_deadline = Instant::now() + timeout.mul_f64(0.6).max(Duration::from_millis(250));
    while Instant::now() < tasker_deadline.min(deadline) {
        let running = {
            let instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
            instances
                .get(instance_id)
                .is_some_and(InstanceRuntime::is_busy)
        };
        if !running {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 2. 取出 agent clients/children 并在阻塞线程同步断开 + 等待退出（超时 kill + wait）
    let (clients, children) = {
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        if let Some(inst) = instances.get_mut(instance_id) {
            inst.start_generation = inst.start_generation.wrapping_add(1);
            if let Some(cancel) = inst.scheduler_cancel.as_ref() {
                cancel.notify_waiters();
            }
            (
                std::mem::take(&mut inst.agent_clients),
                std::mem::take(&mut inst.agent_children),
            )
        } else {
            (Vec::new(), Vec::new())
        }
    };

    if !clients.is_empty() || !children.is_empty() {
        let drain_state = Arc::clone(maa_state);
        let drain_id = instance_id.to_string();
        tokio::task::spawn_blocking(move || {
            let tasker_still_running = || {
                drain_state
                    .instances
                    .lock()
                    .ok()
                    .and_then(|g| g.get(&drain_id).and_then(|i| i.tasker.as_ref().map(|t| t.running())))
                    .unwrap_or(false)
            };

            // 若 Tasker 仍卡在反向 RPC（例如 FocusLost 暂停态），先终止子进程让管道自然 EOF 退出 Tasker，
            // 再 disconnect + drop AgentClient，避免在 handle_tasker_stopping 活跃时触发 MaaFW C++ abort (0xc0000409)。
            if tasker_still_running() {
                for mut child in children {
                    if let Err(err) = child.kill() {
                        log::warn!("[mcp_control] kill child pid={} 失败: {}", child.id(), err);
                    }
                    if let Err(err) = child.wait() {
                        log::warn!("[mcp_control] wait child pid={} 失败: {}", child.id(), err);
                    }
                }
                let wait_end = Instant::now() + Duration::from_secs(4);
                while Instant::now() < wait_end && tasker_still_running() {
                    std::thread::sleep(Duration::from_millis(40));
                }
                if tasker_still_running() {
                    log::error!(
                        "[mcp_control] 实例 {} 强杀 agent 后 Tasker 仍处于运行态，跳过 AgentClient drop 以避免 0xc0000409 闪退",
                        drain_id
                    );
                    std::mem::forget(clients);
                    return;
                }
                std::thread::sleep(Duration::from_millis(120));
                for client in &clients {
                    let _ = client.disconnect();
                }
                drop(clients);
                return;
            }

            std::thread::sleep(std::time::Duration::from_millis(120));
            for client in &clients {
                let _ = client.disconnect();
            }
            drop(clients);

            for mut child in children {
                let child_deadline = deadline.max(Instant::now() + Duration::from_millis(150));
                let mut exited = false;
                while Instant::now() < child_deadline {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            exited = true;
                            break;
                        }
                        Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                        Err(_) => break,
                    }
                }
                if !exited {
                    log::warn!(
                        "[mcp_control] agent child pid={} 未在超时内退出，执行强杀",
                        child.id()
                    );
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        })
        .await
        .map_err(|e| format!("等待 agent 退出任务异常: {}", e))?;
    }

    // 3. 若 tasker / 调度器刚因 agent 断开而停止，再短暂确认到总 deadline
    while Instant::now() < deadline {
        let running = {
            let instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
            instances
                .get(instance_id)
                .is_some_and(InstanceRuntime::is_busy)
        };
        if !running {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let still_running = {
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        if let Some(inst) = instances.get_mut(instance_id) {
            let running = inst.is_busy();
            if !running {
                inst.stop_in_progress = false;
                inst.stop_started_at = None;
                inst.task_ids.clear();
                for status in inst.task_run_state.statuses.values_mut() {
                    if status == "pending" || status == "running" {
                        *status = "failed".to_string();
                    }
                }
                if inst.task_run_state.overall_status.as_deref() == Some("Running") {
                    inst.task_run_state.overall_status = Some("Failed".to_string());
                }
            }
            running
        } else {
            false
        }
    };

    if was_running {
        emit_state_changed(app_handle, instance_id, "task-stopped");
    }

    Ok(StopOutcome {
        was_running,
        still_running,
    })
}

async fn load_and_wait_resource(
    app_handle: &tauri::AppHandle,
    maa_state: &Arc<MaaState>,
    instance_id: &str,
    paths: &[String],
) -> Result<(), String> {
    let app_clone = app_handle.clone();
    let on_event: Arc<dyn Fn(&str, &str) + Send + Sync + 'static> =
        Arc::new(move |msg: &str, detail: &str| {
            emit_callback_event(&app_clone, msg, detail);
        });
    load_resource_impl(maa_state, instance_id, paths, on_event, Some(app_handle))?;
    emit_state_changed(app_handle, instance_id, "resource-loading");

    let start = Instant::now();
    while start.elapsed() < RESOURCE_LOAD_TIMEOUT {
        let loaded = {
            let instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
            instances
                .get(instance_id)
                .and_then(|i| i.resource.as_ref())
                .is_some_and(|r| r.loaded())
        };
        if loaded {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    Err(format!(
        "实例 {} 加载资源超时（>{}s）",
        instance_id,
        RESOURCE_LOAD_TIMEOUT.as_secs()
    ))
}

fn resolve_instance_meta(
    config: &Value,
    instance_id: Option<&str>,
    page_name: Option<&str>,
) -> Result<(String, String, Option<String>, Option<String>), String> {
    let arr = config
        .get("instances")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "配置中没有可用实例".to_string())?;

    let target = if let Some(id) = instance_id.map(str::trim).filter(|s| !s.is_empty()) {
        arr.iter()
            .find(|item| item.get("id").and_then(|v| v.as_str()) == Some(id))
            .ok_or_else(|| format!("未找到 instance_id 为「{}」的实例", id))?
    } else if let Some(name) = page_name.map(str::trim).filter(|s| !s.is_empty()) {
        arr.iter()
            .find(|item| item.get("name").and_then(|v| v.as_str()) == Some(name))
            .ok_or_else(|| format!("未找到 page_name 为「{}」的实例", name))?
    } else {
        &arr[0]
    };

    let id = target
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "目标实例缺少 id 字段".to_string())?
        .to_string();
    let name = target
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(&id)
        .to_string();
    let ctrl_name = target
        .get("controllerName")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let res_name = target
        .get("resourceName")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok((id, name, ctrl_name, res_name))
}

fn find_instance_resource_name(config: &Value, instance_id: &str) -> Option<String> {
    config
        .get("instances")
        .and_then(|v| v.as_array())?
        .iter()
        .find(|item| item.get("id").and_then(|v| v.as_str()) == Some(instance_id))
        .and_then(|item| item.get("resourceName"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn is_task_definition_allowed(task: &Value) -> bool {
    if let Some(name) = task.get("name").and_then(|v| v.as_str()) {
        if ALLOWED_DEV_TASKS.contains(&name) {
            return true;
        }
    }
    if task.get("entry").and_then(|v| v.as_str()) == Some(ROUTE_TEST_ENTRY) {
        return false;
    }
    if task
        .get("developer_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return false;
    }
    match task.get("group") {
        Some(Value::Array(groups)) => !groups
            .iter()
            .filter_map(|g| g.as_str())
            .any(|g| HIDDEN_GROUPS.contains(&g)),
        Some(Value::String(group)) => !HIDDEN_GROUPS.contains(&group.as_str()),
        _ => true,
    }
}

/// 读取目标实例在配置文件中持久化的 `loopSettings`（仅当 `enabled == true` 时生效）。
fn find_instance_saved_loop_config(config: &Value, instance_id: &str) -> Option<LoopConfig> {
    let raw = config
        .get("instances")
        .and_then(|v| v.as_array())?
        .iter()
        .find(|item| item.get("id").and_then(|v| v.as_str()) == Some(instance_id))?
        .get("loopSettings")?;
    let parsed: LoopConfig = serde_json::from_value(raw.clone()).ok()?;
    parsed.enabled.then(|| parsed.sanitized())
}

/// 校验任务 `entry` 是否属于 `interface.json` 允许执行的任务（拒绝 `developer_only` 与隐藏组，
/// 特例放行 `inspect_daily_ui` 以及内置虚拟流程跳转 `__MXU_FLOW_GOTO__`）。
fn validate_task_entry(
    interface: &Value,
    entry: &str,
    requested_name: Option<&str>,
) -> Result<Option<String>, String> {
    if entry.is_empty() {
        return Err("task.entry 不能为空".to_string());
    }
    if entry == FLOW_GOTO_ENTRY {
        return Ok(Some("__MXU_GOTO__".to_string()));
    }
    // ProjectInterface V2 标准键名为 `task`；兼容单测或旧结构中的 `tasks`
    let task_list = interface
        .get("task")
        .and_then(|v| v.as_array())
        .or_else(|| interface.get("tasks").and_then(|v| v.as_array()))
        .ok_or_else(|| "interface.json 缺少 task 列表".to_string())?;

    let matched = task_list.iter().find(|item| {
        let same_entry = item.get("entry").and_then(|v| v.as_str()) == Some(entry);
        if !same_entry {
            return false;
        }
        if let Some(req_name) = requested_name {
            if item.get("name").and_then(|v| v.as_str()) != Some(req_name) {
                return false;
            }
        }
        is_task_definition_allowed(item)
    });

    match matched {
        Some(item) => Ok(item
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::to_string)),
        None => Err(format!("任务 entry「{}」未登记或禁止通过 MCP 执行", entry)),
    }
}

fn normalize_goto_override(raw: Option<Value>) -> Result<String, String> {
    let serialized = match raw {
        Some(Value::Object(map)) => serde_json::to_string(&Value::Object(map))
            .map_err(|e| format!("序列化跳转参数失败: {}", e))?,
        Some(Value::Array(arr)) if arr.len() == 1 && arr[0].is_object() => {
            serde_json::to_string(&Value::Array(arr))
                .map_err(|e| format!("序列化跳转参数失败: {}", e))?
        }
        Some(Value::String(s)) => s.trim().to_string(),
        _ => return Err("跳转节点 pipeline_override 必须为 JSON 对象或单元素数组".to_string()),
    };
    parse_goto_params(&serialized)?;
    Ok(serialized)
}

fn normalize_pipeline_override(raw: Option<Value>) -> Result<String, String> {
    match raw {
        None | Some(Value::Null) => Ok("{}".to_string()),
        Some(Value::Object(map)) => serde_json::to_string(&Value::Object(map))
            .map_err(|e| format!("序列化 pipeline_override 失败: {}", e)),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok("{}".to_string());
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("pipeline_override JSON 无效: {}", e))?;
            if !parsed.is_object() {
                return Err("pipeline_override 必须为 JSON 对象".to_string());
            }
            Ok(trimmed.to_string())
        }
        _ => Err("pipeline_override 必须为 JSON 对象或 JSON 对象字符串".to_string()),
    }
}

fn validate_pipeline_dir(base_path: &Path) -> Result<(), String> {
    let pipeline_dir = base_path.join("resource").join("pipeline");
    if !pipeline_dir.is_dir() {
        return Err(format!(
            "pipeline 目录不存在: {}",
            pipeline_dir.display()
        ));
    }
    let mut stack = vec![pipeline_dir.clone()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("读取 pipeline 目录失败 [{}]: {}", dir.display(), e))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("遍历 pipeline 目录失败: {}", e))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let is_json = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json") || e.eq_ignore_ascii_case("jsonc"));
            if !is_json {
                continue;
            }
            let content = std::fs::read_to_string(&path)
                .map_err(|e| format!("读取 pipeline 文件失败 [{}]: {}", path.display(), e))?;
            parse_jsonc(&content)
                .map_err(|e| format!("pipeline JSON 校验失败 [{}]: {}", path.display(), e))?;
        }
    }
    Ok(())
}

fn select_controller_def<'a>(interface: &'a Value, preferred: Option<&str>) -> Option<&'a Value> {
    let list = interface.get("controller")?.as_array()?;
    if let Some(name) = preferred {
        if let Some(found) = list
            .iter()
            .find(|c| c.get("name").and_then(|v| v.as_str()) == Some(name))
        {
            return Some(found);
        }
    }
    list.first()
}

fn resolve_resource_paths(
    interface: &Value,
    base_path: &str,
    preferred: Option<&str>,
) -> Result<Vec<String>, String> {
    let list = interface
        .get("resource")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "interface.json 缺少 resource 配置".to_string())?;
    let selected = preferred
        .and_then(|name| {
            list.iter()
                .find(|r| r.get("name").and_then(|v| v.as_str()) == Some(name))
        })
        .unwrap_or(&list[0]);

    let raw_paths = selected
        .get("path")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "resource 缺少 path 数组".to_string())?;
    let base = Path::new(base_path);
    let mut resolved = Vec::with_capacity(raw_paths.len());
    for item in raw_paths {
        let Some(p) = item.as_str() else { continue };
        let cleaned = p
            .strip_prefix("./")
            .or_else(|| p.strip_prefix(".\\"))
            .unwrap_or(p);
        let full = if Path::new(cleaned).is_absolute() {
            PathBuf::from(cleaned)
        } else {
            base.join(cleaned)
        };
        resolved.push(full.to_string_lossy().to_string());
    }
    if resolved.is_empty() {
        return Err("resource.path 为空".to_string());
    }
    Ok(resolved)
}

fn extract_agent_configs(interface: &Value) -> Option<Vec<AgentConfig>> {
    let raw = interface.get("agent")?;
    let parse_one = |v: &Value| -> Option<AgentConfig> {
        let child_exec = v.get("child_exec")?.as_str()?.to_string();
        let child_args = v.get("child_args").and_then(|a| a.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        });
        let identifier = v
            .get("identifier")
            .and_then(|s| s.as_str())
            .map(str::to_string);
        let timeout = v.get("timeout").and_then(|t| t.as_i64());
        Some(AgentConfig {
            child_exec,
            child_args,
            identifier,
            timeout,
        })
    };
    let configs: Vec<AgentConfig> = match raw {
        Value::Array(arr) => arr.iter().filter_map(parse_one).collect(),
        Value::Object(_) => parse_one(raw).into_iter().collect(),
        _ => Vec::new(),
    };
    (!configs.is_empty()).then_some(configs)
}

fn build_pi_envs(prepared: &PreparedStart, ctrl_def: Option<&Value>) -> HashMap<String, String> {
    let mut envs = HashMap::new();
    envs.insert("PI_INTERFACE_VERSION".to_string(), "v2.10.1".to_string());
    envs.insert("PI_CLIENT_NAME".to_string(), "MXU".to_string());
    envs.insert(
        "PI_CLIENT_VERSION".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    );
    if let Some(ver) = prepared.interface.get("version").and_then(|v| v.as_str()) {
        envs.insert("PI_VERSION".to_string(), ver.to_string());
    }
    if let Some(ctrl) = ctrl_def {
        if let Ok(s) = serde_json::to_string(ctrl) {
            envs.insert("PI_CONTROLLER".to_string(), s);
        }
    }
    if let Some(res_list) = prepared.interface.get("resource").and_then(|v| v.as_array()) {
        let res = prepared
            .resource_name
            .as_deref()
            .and_then(|name| {
                res_list
                    .iter()
                    .find(|r| r.get("name").and_then(|v| v.as_str()) == Some(name))
            })
            .or_else(|| res_list.first());
        if let Some(r) = res {
            if let Ok(s) = serde_json::to_string(r) {
                envs.insert("PI_RESOURCE".to_string(), s);
            }
        }
    }
    envs.insert(
        "PI_MAAPETIT_DEV_MODE".to_string(),
        if prepared.dev_mode { "1" } else { "0" }.to_string(),
    );
    envs.insert(
        "PI_MAAPETIT_ROUTE_TELEMETRY".to_string(),
        if prepared.route_telemetry { "1" } else { "0" }.to_string(),
    );
    let plan_seq = RUN_PLAN_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let run_plan = json!({
        "schema_version": 1,
        "id": format!("mcp-{}-{}", std::process::id(), plan_seq),
        "instance": prepared.instance_id,
        "entries": prepared.entries,
    });
    envs.insert("PI_MAAPETIT_RUN_PLAN".to_string(), run_plan.to_string());
    envs
}

fn parse_win32_screencap_name(name: &str) -> Option<u64> {
    match name {
        "GDI" => Some(1),
        "FramePool" => Some(1 << 1),
        "DXGI_DesktopDup" => Some(1 << 2),
        "DXGI_DesktopDup_Window" => Some(1 << 3),
        "PrintWindow" => Some(1 << 4),
        "ScreenDC" => Some(1 << 5),
        "Foreground" => Some((1 << 3) | (1 << 5)),
        "Background" => Some((1 << 1) | (1 << 4)),
        _ => None,
    }
}

fn parse_win32_screencap(val: Option<&Value>) -> u64 {
    const DEFAULT_FRAME_POOL: u64 = 1 << 1;
    match val {
        Some(Value::String(s)) => parse_win32_screencap_name(s).unwrap_or(DEFAULT_FRAME_POOL),
        Some(Value::Array(arr)) => {
            let bits = arr
                .iter()
                .filter_map(|v| v.as_str().and_then(parse_win32_screencap_name))
                .fold(0u64, |acc, m| acc | m);
            if bits != 0 { bits } else { DEFAULT_FRAME_POOL }
        }
        _ => DEFAULT_FRAME_POOL,
    }
}

fn parse_win32_input(val: Option<&Value>) -> u64 {
    match val.and_then(|v| v.as_str()) {
        Some("Seize") => 1,
        Some("SendMessage") => 1 << 1,
        Some("PostMessage") => 1 << 2,
        Some("LegacyEvent") => 1 << 3,
        Some("PostThreadMessage") => 1 << 4,
        Some("SendMessageWithCursorPos") => 1 << 5,
        Some("PostMessageWithCursorPos") => 1 << 6,
        Some("SendMessageWithWindowPos") => 1 << 7,
        Some("PostMessageWithWindowPos") => 1 << 8,
        Some("Interception") => 1 << 9,
        _ => 1,
    }
}

fn build_win32_controller_config(ctrl_obj: &Value, handle: u64) -> ControllerConfig {
    let win32 = ctrl_obj.get("win32");
    let screencap_method = parse_win32_screencap(win32.and_then(|w| w.get("screencap")));
    let screencap_fallbacks = win32
        .and_then(|w| w.get("screencap_fallbacks"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|item| parse_win32_screencap(Some(item)))
                .collect()
        })
        .unwrap_or_default();
    let mouse_method = parse_win32_input(win32.and_then(|w| w.get("mouse")));
    let keyboard_method = parse_win32_input(win32.and_then(|w| w.get("keyboard")));
    let display_short_side = ctrl_obj
        .get("display_short_side")
        .and_then(|v| v.as_i64())
        .and_then(|v| i32::try_from(v).ok());

    ControllerConfig::Win32 {
        handle,
        screencap_method,
        screencap_fallbacks,
        mouse_method,
        keyboard_method,
        display_short_side,
    }
}

// ============================================================================
// CSPRNG Token、受限 ACL 原子写盘与安全清理
// ============================================================================

fn generate_token() -> Result<String, String> {
    let mut buf = [0u8; 32];
    fill_csprng(&mut buf)?;
    let mut hex = String::with_capacity(64);
    for byte in buf {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", byte);
    }
    Ok(hex)
}

#[cfg(windows)]
fn fill_csprng(buf: &mut [u8]) -> Result<(), String> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let len = u32::try_from(buf.len()).map_err(|_| "buffer too large".to_string())?;
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status != 0 {
        return Err(format!("BCryptGenRandom failed: status=0x{:08x}", status));
    }
    Ok(())
}

#[cfg(not(windows))]
fn fill_csprng(buf: &mut [u8]) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("open /dev/urandom failed: {}", e))?;
    file.read_exact(buf)
        .map_err(|e| format!("read /dev/urandom failed: {}", e))
}

fn cleanup_control_file_if_owned(path: &Path, expected_pid: u32) {
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&content) else {
        return;
    };
    if parsed.get("pid").and_then(|v| v.as_u64()) == Some(u64::from(expected_pid)) {
        if let Err(err) = std::fs::remove_file(path) {
            log::warn!("[mcp_control] 清理发现文件失败: {}", err);
        }
    }
}

/// 在 Windows 上以 Protected DACL `D:P(A;;GA;;;SY)(A;;GA;;;<USER_SID>)` 创建唯一临时文件并原子替换目标，
/// 保证创建瞬间即受 ACL 保护，且同用户非提权 MCP 进程可读、其他 OS 账户不可读。
#[cfg(windows)]
fn write_restricted_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::ffi::c_void;
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }
    #[repr(C)]
    struct SidAndAttributes {
        sid: *mut c_void,
        attributes: u32,
    }
    #[repr(C)]
    struct TokenUser {
        user: SidAndAttributes,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const SecurityAttributes,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: u32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string_sid: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
    }

    struct HandleGuard(*mut c_void);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }
    struct LocalMemGuard(*mut c_void);
    impl Drop for LocalMemGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const CREATE_NEW: u32 = 1;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    let invalid_handle: *mut c_void = -1isize as *mut c_void;

    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建配置目录失败: {}", e))?;
    }

    let mut token_handle: *mut c_void = std::ptr::null_mut();
    let ok = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token_handle) };
    if ok == 0 || token_handle.is_null() {
        return Err(format!(
            "OpenProcessToken 失败: {}",
            std::io::Error::last_os_error()
        ));
    }
    let _token_guard = HandleGuard(token_handle);

    let mut needed: u32 = 0;
    unsafe {
        GetTokenInformation(
            token_handle,
            TOKEN_USER_CLASS,
            std::ptr::null_mut(),
            0,
            &mut needed,
        );
    }
    if (needed as usize) < std::mem::size_of::<TokenUser>() {
        return Err(format!(
            "GetTokenInformation 长度查询失败: {}",
            std::io::Error::last_os_error()
        ));
    }
    let words = (needed as usize).div_ceil(std::mem::size_of::<usize>());
    let mut aligned_buf = vec![0usize; words];
    let ok = unsafe {
        GetTokenInformation(
            token_handle,
            TOKEN_USER_CLASS,
            aligned_buf.as_mut_ptr().cast::<c_void>(),
            needed,
            &mut needed,
        )
    };
    if ok == 0 {
        return Err(format!(
            "GetTokenInformation 读取 TokenUser 失败: {}",
            std::io::Error::last_os_error()
        ));
    }

    let sid = unsafe { (&*aligned_buf.as_ptr().cast::<TokenUser>()).user.sid };
    let mut sid_w_ptr: *mut u16 = std::ptr::null_mut();
    let ok = unsafe { ConvertSidToStringSidW(sid, &mut sid_w_ptr) };
    if ok == 0 || sid_w_ptr.is_null() {
        return Err(format!(
            "ConvertSidToStringSidW 失败: {}",
            std::io::Error::last_os_error()
        ));
    }
    let _sid_guard = LocalMemGuard(sid_w_ptr.cast::<c_void>());

    let mut len = 0usize;
    unsafe {
        while *sid_w_ptr.add(len) != 0 {
            len += 1;
        }
    }
    let sid_slice = unsafe { std::slice::from_raw_parts(sid_w_ptr, len) };
    let user_sid = String::from_utf16(sid_slice).map_err(|e| format!("解析 SID 失败: {}", e))?;
    if !user_sid.starts_with("S-")
        || !user_sid
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'S' || b == b'-')
    {
        return Err("获取到的用户 SID 格式异常".to_string());
    }

    let sddl = format!("D:P(A;;GA;;;SY)(A;;GA;;;{})", user_sid);
    let sddl_w: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
    let mut sd_ptr: *mut c_void = std::ptr::null_mut();
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl_w.as_ptr(),
            SDDL_REVISION_1,
            &mut sd_ptr,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 || sd_ptr.is_null() {
        return Err(format!(
            "构造 SecurityDescriptor 失败: {}",
            std::io::Error::last_os_error()
        ));
    }
    let _sd_guard = LocalMemGuard(sd_ptr);

    let sa = SecurityAttributes {
        n_length: std::mem::size_of::<SecurityAttributes>() as u32,
        lp_security_descriptor: sd_ptr,
        b_inherit_handle: 0,
    };

    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.{}.tmp",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(CONTROL_FILE_NAME),
        std::process::id(),
        seq
    );
    let tmp_path = target.with_file_name(tmp_name);
    let tmp_w: Vec<u16> = tmp_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dst_w: Vec<u16> = target
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let raw_handle = unsafe {
        CreateFileW(
            tmp_w.as_ptr(),
            GENERIC_WRITE,
            0,
            &sa,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        )
    };
    if raw_handle == invalid_handle || raw_handle.is_null() {
        return Err(format!(
            "CreateFileW 创建受限临时文件失败: {}",
            std::io::Error::last_os_error()
        ));
    }

    let write_res = (|| -> Result<(), String> {
        let mut file = unsafe { std::fs::File::from_raw_handle(raw_handle) };
        file.write_all(bytes)
            .map_err(|e| format!("写入发现文件失败: {}", e))?;
        file.sync_all()
            .map_err(|e| format!("同步发现文件失败: {}", e))?;
        drop(file);

        let moved = unsafe {
            MoveFileExW(
                tmp_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if moved == 0 {
            return Err(format!(
                "MoveFileExW 替换发现文件失败: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(not(windows))]
fn write_restricted_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建配置目录失败: {}", e))?;
    }
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = target.with_file_name(format!(
        "{}.{}.{}.tmp",
        CONTROL_FILE_NAME,
        std::process::id(),
        seq
    ));
    let write_res = (|| -> Result<(), String> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| format!("创建受限临时文件失败: {}", e))?;
        file.write_all(bytes)
            .map_err(|e| format!("写入发现文件失败: {}", e))?;
        file.sync_all()
            .map_err(|e| format!("同步发现文件失败: {}", e))?;
        drop(file);
        std::fs::rename(&tmp_path, target).map_err(|e| format!("替换发现文件失败: {}", e))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn constant_time_eq_behaves_correctly() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"abcdef012345", b"abcdef012345"));
        assert!(!constant_time_eq(b"abcdef012345", b"xbcdef012345"));
        assert!(!constant_time_eq(b"abcdef012345", b"abcxef012345"));
        assert!(!constant_time_eq(b"abcdef012345", b"abcdef012346"));
        assert!(!constant_time_eq(b"short", b"longer"));
        assert!(!constant_time_eq(b"longer", b"short"));
    }

    #[test]
    fn generate_token_produces_unique_64_char_lowercase_hex() {
        let t1 = generate_token().expect("token 1");
        let t2 = generate_token().expect("token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert!(t2
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_ne!(t1, t2);
    }

    #[test]
    fn validate_task_entry_enforces_whitelist_and_inspect_exception() {
        let iface = json!({
            "task": [
                { "name": "fishing_spot", "entry": "MaaPetit_Fishing", "group": ["periodic"] },
                { "name": "dev_flag", "entry": "MaaPetit_DevFlag", "group": ["routine"], "developer_only": true },
                { "name": "dev_grp", "entry": "MaaPetit_DevGrp", "group": ["developer"] },
                { "name": "dev_zhaoxi", "entry": "MaaPetit_Zhaoxi", "group": ["developer_zhaoxi"] },
                { "name": "dev_xinghai", "entry": "MaaPetit_Xinghai", "group": ["developer_xinghai"] },
                { "name": "route_test", "entry": "MaaPetit_RouteTest", "group": ["routine"] },
                { "name": "inspect_daily_ui", "entry": "MaaPetit_InspectUI", "group": ["developer"], "developer_only": true }
            ]
        });

        assert_eq!(
            validate_task_entry(&iface, "MaaPetit_Fishing", None).unwrap(),
            Some("fishing_spot".to_string())
        );
        assert_eq!(
            validate_task_entry(&iface, "MaaPetit_InspectUI", None).unwrap(),
            Some("inspect_daily_ui".to_string())
        );
        assert_eq!(
            validate_task_entry(&iface, "MaaPetit_InspectUI", Some("inspect_daily_ui")).unwrap(),
            Some("inspect_daily_ui".to_string())
        );

        for blocked in [
            "MaaPetit_DevFlag",
            "MaaPetit_DevGrp",
            "MaaPetit_Zhaoxi",
            "MaaPetit_Xinghai",
            "MaaPetit_RouteTest",
            "MaaPetit_Unknown",
            "",
        ] {
            assert!(
                validate_task_entry(&iface, blocked, None).is_err(),
                "expected blocked entry: {blocked}"
            );
        }
    }

    #[test]
    fn restricted_control_file_write_and_pid_guarded_cleanup() {
        let dir = std::env::temp_dir().join(format!(
            "mxu-mcp-control-test-{}",
            std::process::id()
        ));
        let path = dir.join(CONTROL_FILE_NAME);
        let payload = br#"{"version":1,"pid":999999,"host":"127.0.0.1","port":12345}"#;
        write_restricted_atomic(&path, payload).expect("write restricted file");
        assert!(path.exists());

        // PID 不匹配时绝不误删
        cleanup_control_file_if_owned(&path, 111111);
        assert!(path.exists());

        // PID 匹配时正确删除
        cleanup_control_file_if_owned(&path, 999999);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn send_raw_http(port: u16, raw_request: &str) -> (u16, String) {
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect test server");
        stream
            .write_all(raw_request.as_bytes())
            .await
            .expect("write request");
        let mut resp_bytes = Vec::new();
        stream
            .read_to_end(&mut resp_bytes)
            .await
            .expect("read response");
        let resp = String::from_utf8_lossy(&resp_bytes).to_string();
        let status = resp
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .expect("parse HTTP status");
        let body = resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    #[test]
    fn prepare_start_rejects_injected_agent_configs_and_cwd() {
        let app_config = AppConfigState::default();
        *app_config.base_path.lock().unwrap() = ".".to_string();
        *app_config.project_interface.lock().unwrap() = Some(json!({
            "task": [{ "name": "fishing_spot", "entry": "MaaPetit_Fishing", "group": ["periodic"] }]
        }));
        *app_config.config.lock().unwrap() = json!({
            "version": "1.0",
            "instances": [{ "id": "inst-1", "name": "默认配置" }],
            "settings": {}
        });

        let with_agent: StartTasksBody = serde_json::from_value(json!({
            "tasks": [{ "entry": "MaaPetit_Fishing" }],
            "agent_configs": [{ "child_exec": "cmd.exe" }]
        }))
        .unwrap();
        assert_eq!(
            prepare_start(&app_config, with_agent)
                .err()
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );

        let with_cwd: StartTasksBody = serde_json::from_value(json!({
            "tasks": [{ "entry": "MaaPetit_Fishing" }],
            "cwd": "C:\\evil"
        }))
        .unwrap();
        assert_eq!(
            prepare_start(&app_config, with_cwd).err().unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn auth_middleware_enforces_origin_host_bearer_and_allows_valid_status() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let port = listener.local_addr().unwrap().port();
        let token = generate_token().unwrap();
        let app_config = Arc::new(AppConfigState::default());
        *app_config.project_interface.lock().unwrap() = Some(json!({ "version": "0.1.8" }));
        *app_config.config.lock().unwrap() = json!({
            "version": "1.0",
            "instances": [{ "id": "inst-1", "name": "默认配置" }],
            "settings": { "webServerEnabled": false }
        });
        let maa_state = Arc::new(MaaState::default());

        let auth = AuthConfig {
            token: Arc::new(token.clone()),
            expected_host: Arc::new(format!("127.0.0.1:{}", port)),
        };
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        // 复用与生产 `build_router` 相同的安全中间件与状态响应构造，避免 `--lib` 测试 harness
        // 因链接 `tauri::AppHandle` 触发 Windows 无 ComCtl32 v6 manifest 导致的 0xc0000139
        let base_router = Router::new().route(
            "/mcp/v1/status",
            get({
                let app_config = app_config.clone();
                let maa_state = maa_state.clone();
                move || async move { build_status_response(&app_config, &maa_state) }
            }),
        );
        let router = apply_security_layers(base_router, auth);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });

        // 1. 缺失 Bearer -> 401
        let (st, body) = send_raw_http(
            port,
            &format!("GET /mcp/v1/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 401, "body={body}");

        // 2. 错误 Bearer -> 401
        let (st, body) = send_raw_http(
            port,
            &format!("GET /mcp/v1/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer deadbeef\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 401, "body={body}");

        // 3. 携带 Origin -> 403
        let (st, body) = send_raw_http(
            port,
            &format!("GET /mcp/v1/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://evil.example\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 403, "body={body}");
        assert!(body.contains("cross-origin request rejected"));

        // 4. 错误 Host -> 403
        let (st, body) = send_raw_http(
            port,
            &format!("GET /mcp/v1/status HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 403, "body={body}");
        assert!(body.contains("invalid host header"));

        // 5. 合法 GET /mcp/v1/status -> 200 且响应不泄漏 token
        let (st, body) = send_raw_http(
            port,
            &format!("GET /mcp/v1/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 200, "body={body}");
        assert!(!body.contains(&token), "token leaked in response body");
        let parsed: Value = serde_json::from_str(&body).expect("valid json");
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["data"]["interface_version"], "0.1.8");
        assert_eq!(parsed["data"]["instances"][0]["id"], "inst-1");
        assert_eq!(parsed["data"]["instances"][0]["name"], "默认配置");

        let _ = tx.send(());
        let _ = server.await;
    }

    #[test]
    fn goto_params_parsing_whitelist_and_target_validation() {
        let iface = json!({
            "task": [
                { "name": "fishing_spot", "entry": "MaaPetit_Fishing", "group": ["periodic"] },
                { "name": "coastal_pickup", "entry": "MaaPetit_CoastalPickup", "group": ["periodic"] }
            ]
        });
        assert_eq!(
            validate_task_entry(&iface, FLOW_GOTO_ENTRY, None).unwrap(),
            Some("__MXU_GOTO__".to_string())
        );

        // 兼容直接对象、单元素数组与 __MXU_FLOW_GOTO__ 包裹格式
        let p1 = parse_goto_params(
            r#"{"target_step":2,"target_task_id":"t-2","max_jumps":3,"wait_seconds":1.5}"#,
        )
        .unwrap();
        assert_eq!(p1.target_step, 2);
        assert_eq!(p1.target_task_id.as_deref(), Some("t-2"));
        assert_eq!(p1.max_jumps, 3);
        assert!((p1.wait_seconds - 1.5).abs() < 1e-6);

        let p2 = parse_goto_params(
            r#"[{"__MXU_FLOW_GOTO__":{"custom_action_param":{"target_step":"1","max_jumps":"0","wait_seconds":"2"}}}]"#,
        )
        .unwrap();
        assert_eq!(p2.target_step, 1);
        assert_eq!(p2.max_jumps, 0);
        assert!((p2.wait_seconds - 2.0).abs() < 1e-6);

        let p3 = parse_goto_params(r#"[{"target_step":1}]"#).unwrap();
        assert_eq!(p3.target_step, 1);
        assert!((p3.wait_seconds - 2.0).abs() < 1e-6);

        // 越界 / 非法参数拦截
        for bad in [
            r#"{}"#,
            r#"{"target_step":0}"#,
            r#"{"target_step":51}"#,
            r#"{"target_step":1,"max_jumps":1000}"#,
            r#"{"target_step":1,"wait_seconds":-0.1}"#,
            r#"{"target_step":1,"wait_seconds":3601}"#,
        ] {
            assert!(parse_goto_params(bad).is_err(), "expected invalid: {bad}");
        }

        let tasks = vec![
            TaskConfig {
                entry: "MaaPetit_Fishing".into(),
                pipeline_override: "{}".into(),
                selected_task_id: Some("t-1".into()),
                task_name: Some("fishing_spot".into()),
                options: None,
            },
            TaskConfig {
                entry: "MaaPetit_CoastalPickup".into(),
                pipeline_override: "{}".into(),
                selected_task_id: Some("t-2".into()),
                task_name: Some("coastal_pickup".into()),
                options: None,
            },
            TaskConfig {
                entry: FLOW_GOTO_ENTRY.into(),
                pipeline_override: r#"{"target_step":1}"#.into(),
                selected_task_id: Some("t-3".into()),
                task_name: Some("__MXU_GOTO__".into()),
                options: None,
            },
        ];
        // 优先匹配 target_task_id
        let by_id = parse_goto_params(r#"{"target_step":1,"target_task_id":"t-2"}"#).unwrap();
        assert_eq!(resolve_goto_target(&by_id, &tasks, 2).unwrap(), 1);
        // target_task_id 不存在时回退 target_step
        let fallback = parse_goto_params(r#"{"target_step":1,"target_task_id":"missing"}"#).unwrap();
        assert_eq!(resolve_goto_target(&fallback, &tasks, 2).unwrap(), 0);
        // 禁止自跳
        let self_jump = parse_goto_params(r#"{"target_step":3}"#).unwrap();
        assert!(resolve_goto_target(&self_jump, &tasks, 2).is_err());
        // 禁止越界
        let oob = parse_goto_params(r#"{"target_step":4}"#).unwrap();
        assert!(resolve_goto_target(&oob, &tasks, 2).is_err());
    }

    #[test]
    fn loop_config_deserializes_camel_and_snake_case_and_inherits_saved_settings() {
        let snake: LoopConfig = serde_json::from_value(json!({
            "enabled": true,
            "count": 5,
            "interval_secs": 30,
            "stop_on_error": true
        }))
        .unwrap();
        let camel: LoopConfig = serde_json::from_value(json!({
            "enabled": true,
            "count": 5,
            "intervalSecs": 30,
            "stopOnError": true
        }))
        .unwrap();
        assert_eq!(snake, camel);

        let clamped = serde_json::from_value::<LoopConfig>(json!({
            "enabled": true,
            "count": 5000,
            "intervalSecs": 999999,
            "stopOnError": false,
            "loopStartIndex": 2
        }))
        .unwrap()
        .sanitized();
        assert_eq!(clamped.count, 999);
        assert_eq!(clamped.interval_secs, 86_400);
        assert_eq!(clamped.loop_start_index, 2);
        assert_eq!(snake.loop_start_index, 0);
        assert_eq!(clamped.next_loop_pc(5), 2);
        assert_eq!(clamped.next_loop_pc(2), 1);
        assert_eq!(clamped.next_loop_pc(0), 0);

        let snake_offset: LoopConfig = serde_json::from_value(json!({
            "enabled": true,
            "loop_start_index": 1
        }))
        .unwrap();
        assert_eq!(snake_offset.loop_start_index, 1);
        assert_eq!(snake_offset.next_loop_pc(3), 1);

        // prepare_start 自动继承目标实例已保存且启用的 loopSettings
        let app_config = AppConfigState::default();
        *app_config.base_path.lock().unwrap() = ".".to_string();
        *app_config.project_interface.lock().unwrap() = Some(json!({
            "task": [{ "name": "fishing_spot", "entry": "MaaPetit_Fishing", "group": ["periodic"] }]
        }));
        *app_config.config.lock().unwrap() = json!({
            "version": "1.0",
            "instances": [{
                "id": "inst-1",
                "name": "默认配置",
                "loopSettings": { "enabled": true, "count": 0, "intervalSecs": 12, "stopOnError": true }
            }],
            "settings": {}
        });
        let req: StartTasksBody = serde_json::from_value(json!({
            "tasks": [{ "entry": "MaaPetit_Fishing" }]
        }))
        .unwrap();
        let prepared = prepare_start(&app_config, req).ok().unwrap();
        let inherited = prepared.loop_config.expect("inherited loopSettings");
        assert!(inherited.enabled);
        assert_eq!(inherited.count, 0);
        assert_eq!(inherited.interval_secs, 12);
        assert!(inherited.stop_on_error);
    }
}

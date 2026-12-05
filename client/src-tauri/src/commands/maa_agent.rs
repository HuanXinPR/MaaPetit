//! Agent 相关命令
//!
//! 提供 MaaFramework Agent 启动和管理功能

use log::{debug, error, info, warn};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

use chrono::Local;
use tauri::{Emitter, Manager, State};

use maa_framework::agent_client::AgentClient;
use maa_framework::controller::Controller;
use maa_framework::resource::Resource;
use maa_framework::tasker::Tasker;

use super::types::{AgentConfig, ControllerInfo, LoopConfig, MaaState, TaskConfig};

/// 队列内虚拟流程跳转任务的保留 `entry`（由 Rust `pc` 调度器拦截执行，不进入 C++ Tasker）
pub const FLOW_GOTO_ENTRY: &str = "__MXU_FLOW_GOTO__";
const MAX_GOTO_STEP: usize = 50;
const MAX_GOTO_JUMPS: u32 = 999;
const MAX_GOTO_WAIT_SECS: f64 = 3600.0;
const DEFAULT_GOTO_WAIT_SECS: f64 = 2.0;
/// 自上次执行真实任务起允许的连续纯虚拟跳转上限（防全虚拟环路 CPU 空转）
const MAX_CONSECUTIVE_VIRTUAL_JUMPS: u32 = 8;

/// 解析后的 `__MXU_FLOW_GOTO__` 跳转参数
#[derive(Debug, Clone, PartialEq)]
pub struct GotoParams {
    pub target_step: usize,
    pub target_task_id: Option<String>,
    pub max_jumps: u32,
    pub wait_seconds: f64,
}

fn parse_usize_field(val: &serde_json::Value, field: &str) -> Result<usize, String> {
    match val {
        serde_json::Value::Number(n) => n
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| format!("{field} 必须为非负整数")),
        serde_json::Value::String(s) => s
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("{field} 必须为非负整数")),
        _ => Err(format!("{field} 必须为非负整数")),
    }
}

fn parse_u32_field(val: &serde_json::Value, field: &str) -> Result<u32, String> {
    match val {
        serde_json::Value::Number(n) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("{field} 必须为非负整数")),
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(0);
            }
            trimmed
                .parse::<u32>()
                .map_err(|_| format!("{field} 必须为非负整数"))
        }
        _ => Err(format!("{field} 必须为非负整数")),
    }
}

fn parse_f64_field(val: &serde_json::Value, field: &str) -> Result<f64, String> {
    let parsed = match val {
        serde_json::Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| format!("{field} 必须为有效数字"))?,
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(DEFAULT_GOTO_WAIT_SECS);
            }
            trimmed
                .parse::<f64>()
                .map_err(|_| format!("{field} 必须为有效数字"))?
        }
        _ => return Err(format!("{field} 必须为有效数字")),
    };
    if !parsed.is_finite() {
        return Err(format!("{field} 必须为有限数值"));
    }
    Ok(parsed)
}

/// 解析 `__MXU_FLOW_GOTO__` 的 `pipeline_override`，兼容直接 JSON 对象、单元素数组、
/// 以及 `{"__MXU_FLOW_GOTO__": {...}}` / `custom_action_param` 包裹格式。
pub fn parse_goto_params(raw_override: &str) -> Result<GotoParams, String> {
    let trimmed = raw_override.trim();
    if trimmed.is_empty() {
        return Err("跳转节点缺少参数".to_string());
    }
    let root: serde_json::Value =
        serde_json::from_str(trimmed).map_err(|e| format!("跳转节点参数 JSON 无效: {e}"))?;

    let top_obj = match &root {
        serde_json::Value::Object(map) => map,
        serde_json::Value::Array(arr) if arr.len() == 1 => arr[0]
            .as_object()
            .ok_or_else(|| "跳转节点参数数组元素必须为对象".to_string())?,
        _ => return Err("跳转节点参数必须为 JSON 对象或单元素数组".to_string()),
    };

    let node_obj = top_obj
        .get(FLOW_GOTO_ENTRY)
        .and_then(|v| v.as_object())
        .unwrap_or(top_obj);
    let params_obj = node_obj
        .get("custom_action_param")
        .and_then(|v| v.as_object())
        .unwrap_or(node_obj);

    let target_task_id = params_obj
        .get("target_task_id")
        .or_else(|| params_obj.get("targetTaskId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let target_step = match params_obj
        .get("target_step")
        .or_else(|| params_obj.get("targetStep"))
        .filter(|v| !v.is_null())
    {
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => {
            if target_task_id.is_some() {
                1
            } else {
                return Err("跳转节点缺少 target_step".to_string());
            }
        }
        Some(v) => {
            let step = parse_usize_field(v, "target_step")?;
            if !(1..=MAX_GOTO_STEP).contains(&step) {
                return Err(format!(
                    "target_step 必须在 1..={MAX_GOTO_STEP} 范围内（实际: {step}）"
                ));
            }
            step
        }
        None if target_task_id.is_some() => 1,
        None => return Err("跳转节点缺少 target_step 或 target_task_id".to_string()),
    };

    let max_jumps = match params_obj
        .get("max_jumps")
        .or_else(|| params_obj.get("maxJumps"))
        .filter(|v| !v.is_null())
    {
        Some(v) => {
            let jumps = parse_u32_field(v, "max_jumps")?;
            if jumps > MAX_GOTO_JUMPS {
                return Err(format!(
                    "max_jumps 必须在 0..={MAX_GOTO_JUMPS} 范围内（实际: {jumps}）"
                ));
            }
            jumps
        }
        None => 0,
    };

    let wait_seconds = match params_obj
        .get("wait_seconds")
        .or_else(|| params_obj.get("waitSeconds"))
        .filter(|v| !v.is_null())
    {
        Some(v) => {
            let secs = parse_f64_field(v, "wait_seconds")?;
            if !(0.0..=MAX_GOTO_WAIT_SECS).contains(&secs) {
                return Err(format!(
                    "wait_seconds 必须在 0..={MAX_GOTO_WAIT_SECS} 范围内（实际: {secs}）"
                ));
            }
            secs
        }
        None => DEFAULT_GOTO_WAIT_SECS,
    };

    Ok(GotoParams {
        target_step,
        target_task_id,
        max_jumps,
        wait_seconds,
    })
}

/// 将 `GotoParams` 解析为本次运行队列的 0-based 下标（优先匹配稳定的 `selected_task_id`）。
pub fn resolve_goto_target(
    params: &GotoParams,
    tasks: &[TaskConfig],
    current_pc: usize,
) -> Result<usize, String> {
    let target_pc = if let Some(ref tid) = params.target_task_id {
        if let Some(pos) = tasks
            .iter()
            .position(|t| t.selected_task_id.as_deref() == Some(tid.as_str()))
        {
            pos
        } else {
            let step_idx = params
                .target_step
                .checked_sub(1)
                .ok_or_else(|| "target_step 必须 >= 1".to_string())?;
            if step_idx >= tasks.len() {
                return Err(format!(
                    "跳转目标任务已不在本次运行队列中，且回退序号 #{} 越界（共 {} 项）",
                    params.target_step,
                    tasks.len()
                ));
            }
            step_idx
        }
    } else {
        let step_idx = params
            .target_step
            .checked_sub(1)
            .ok_or_else(|| "target_step 必须 >= 1".to_string())?;
        if step_idx >= tasks.len() {
            return Err(format!(
                "跳转目标序号 #{} 越界（本次运行队列共 {} 项）",
                params.target_step,
                tasks.len()
            ));
        }
        step_idx
    };

    if target_pc == current_pc {
        return Err(format!(
            "跳转节点 #{} 不能跳转到自身",
            current_pc + 1
        ));
    }
    Ok(target_pc)
}
use super::utils::{emit_callback_event, get_logs_dir, handle_task_callback, normalize_path};
use regex::Regex;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// Agent 输出事件载荷
#[derive(Clone, serde::Serialize)]
pub struct AgentOutputEvent {
    pub instance_id: String,
    pub stream: String,
    pub line: String,
}

struct AgentOutputBatchState {
    lines: Vec<String>,
    first_stream: Option<String>,
    has_mixed_streams: bool,
    flush_deadline: Option<Instant>,
    flush_running: bool,
}

pub(crate) struct AgentOutputBatcher {
    app: tauri::AppHandle,
    instance_id: String,
    state: Mutex<AgentOutputBatchState>,
}

impl AgentOutputBatcher {
    pub(crate) fn new(app: tauri::AppHandle, instance_id: String) -> Arc<Self> {
        Arc::new(Self {
            app,
            instance_id,
            state: Mutex::new(AgentOutputBatchState {
                lines: Vec::new(),
                first_stream: None,
                has_mixed_streams: false,
                flush_deadline: None,
                flush_running: false,
            }),
        })
    }

    pub(crate) fn enqueue(self: &Arc<Self>, stream: &str, line: &str) {
        let should_spawn = {
            let mut state = self.state.lock().unwrap();
            state.lines.push(line.to_string());
            match state.first_stream.as_ref() {
                None => state.first_stream = Some(stream.to_string()),
                Some(existing) if existing != stream => state.has_mixed_streams = true,
                _ => {}
            }
            state.flush_deadline = Some(Instant::now() + Duration::from_millis(1));

            if state.flush_running {
                false
            } else {
                state.flush_running = true;
                true
            }
        };

        if should_spawn {
            let batcher = Arc::clone(self);
            thread::spawn(move || batcher.flush_loop());
        }
    }

    fn flush_loop(self: Arc<Self>) {
        loop {
            let deadline = {
                let state = self.state.lock().unwrap();
                match state.flush_deadline {
                    Some(deadline) => deadline,
                    None => {
                        drop(state);
                        self.finish_flush_loop();
                        return;
                    }
                }
            };

            let now = Instant::now();
            if deadline > now {
                thread::sleep(deadline.duration_since(now));
                continue;
            }

            let payload = {
                let mut state = self.state.lock().unwrap();
                match state.flush_deadline {
                    Some(current_deadline) if Instant::now() >= current_deadline => {
                        if state.lines.is_empty() {
                            state.flush_deadline = None;
                            state.flush_running = false;
                            None
                        } else {
                            let merged_line = state.lines.join("\n");
                            state.lines.clear();
                            let stream = if state.has_mixed_streams {
                                "mixed".to_string()
                            } else {
                                state
                                    .first_stream
                                    .take()
                                    .unwrap_or_else(|| "stdout".to_string())
                            };
                            state.has_mixed_streams = false;
                            state.flush_deadline = None;
                            Some((stream, merged_line))
                        }
                    }
                    Some(_) => continue,
                    None => {
                        state.flush_running = false;
                        None
                    }
                }
            };

            match payload {
                Some((stream, merged_line)) => {
                    emit_agent_output(&self.app, &self.instance_id, &stream, &merged_line);
                }
                None => {
                    let should_exit = {
                        let state = self.state.lock().unwrap();
                        !state.flush_running
                    };
                    if should_exit {
                        return;
                    }
                }
            }
        }
    }

    fn finish_flush_loop(&self) {
        let mut state = self.state.lock().unwrap();
        state.flush_running = false;
    }
}

/// 发送 Agent 输出事件（Tauri WebView + WebSocket 浏览器客户端）
fn emit_agent_output(app: &tauri::AppHandle, instance_id: &str, stream: &str, line: &str) {
    let clean_line = strip_ansi_escapes(line);

    // 广播到所有 WebSocket 客户端
    if let Some(ws) = app.try_state::<Arc<crate::ws_broadcast::WsBroadcast>>() {
        ws.send(crate::ws_broadcast::WsEvent::AgentOutput {
            instance_id: instance_id.to_string(),
            stream: stream.to_string(),
            line: clean_line.clone(),
        });
    }

    // 发送到 Tauri WebView
    let event = AgentOutputEvent {
        instance_id: instance_id.to_string(),
        stream: stream.to_string(),
        line: clean_line,
    };
    if let Err(e) = app.emit("maa-agent-output", event) {
        log::error!("[agent_output] Failed to emit event: {}", e);
    }
}

/// 移除 ANSI 转义序列
static ANSI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07?").unwrap());

fn strip_ansi_escapes(s: &str) -> String {
    ANSI_RE.replace_all(s, "").into_owned()
}

/// 判断给定 child_exec 是否是“裸命令名”（仅包含单个普通组件且不含路径分隔符）。
///
/// 例如 `python` / `node` / `git` 返回 true，`./agent.py` / `subdir/tool` 返回 false。
fn is_bare_command(child_exec: &str, path: &Path) -> bool {
    // `python/`、`python\` 这类带分隔符输入应视为路径而非裸命令。
    if child_exec.contains('/') || child_exec.contains('\\') {
        return false;
    }

    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

/// child_exec 的解析类别。
enum ChildExecKind {
    Empty,
    BareCommand,
    RelativePath,
    AbsoluteOrPrefixedPath,
}

/// 对 child_exec 做一次统一分类，供后续路径解析逻辑复用。
fn classify_child_exec(child_exec: &str) -> ChildExecKind {
    if child_exec.is_empty() {
        return ChildExecKind::Empty;
    }

    let path = Path::new(child_exec);
    let first = path.components().next();

    if is_bare_command(child_exec, path) {
        return ChildExecKind::BareCommand;
    }

    // 根目录路径（如 /usr/bin/python 或 \Windows\System32）不拼接 cwd。
    if matches!(first, Some(Component::RootDir)) {
        return ChildExecKind::AbsoluteOrPrefixedPath;
    }

    // Windows 盘符前缀（如 C:python.exe / C:\Python\python.exe）不拼接 cwd
    if matches!(first, Some(Component::Prefix(_))) {
        return ChildExecKind::AbsoluteOrPrefixedPath;
    }

    // 其余都视作相对路径（如 ./x、../x、subdir/x）。
    ChildExecKind::RelativePath
}

/// 解析 agent 可执行入口路径：
/// - 空字符串 child_exec -> 原样返回（不拼接 cwd、不做规范化）
/// - 裸命令名（如 `python` / `node`）-> 原样返回，由系统 PATH 解析
/// - 相对路径型 child_exec -> 先基于 cwd 拼接，再通过 `normalize_path` 规范化
/// - 绝对路径 / 带盘符前缀路径 -> 不拼接 cwd，但会通过 `normalize_path` 规范化
///
/// 供 Agent 启动与 pretask 执行共用，确保相对入口的解析行为一致：Windows 下相对
/// 可执行路径会相对“父进程当前目录”而非子进程 `current_dir` 解析，因此必须在拼好
/// 绝对路径后再交给 `Command`，否则会出现“系统找不到指定的路径 (os error 3)”。
pub(crate) fn resolve_child_exec_path(child_exec: &str, cwd: &str) -> PathBuf {
    match classify_child_exec(child_exec) {
        // 空字符串由上层提前校验；这里保守返回原值，避免误拼 cwd。
        ChildExecKind::Empty => PathBuf::from(child_exec),
        // 裸命令名（例如 python / node）直接走 PATH，不做路径规范化。
        ChildExecKind::BareCommand => PathBuf::from(child_exec),
        ChildExecKind::RelativePath => {
            let joined = Path::new(cwd).join(child_exec);
            normalize_path(&joined.to_string_lossy())
        }
        ChildExecKind::AbsoluteOrPrefixedPath => normalize_path(child_exec),
    }
}

/// Windows Application Control policy rejection (Smart App Control).
///
/// `CreateProcess` returns this when an executable is blocked as untrusted.
/// Typical message: "An Application Control policy has blocked this file."
#[cfg(windows)]
const WINDOWS_ERROR_APPLICATION_CONTROL_BLOCKED: i32 = 4551;

fn agent_spawn_hint_tag(error: &std::io::Error) -> Option<&'static str> {
    if error.kind() == std::io::ErrorKind::NotFound {
        return Some(" [[hint:spawn_file_not_found]]");
    }
    #[cfg(windows)]
    if error.raw_os_error() == Some(WINDOWS_ERROR_APPLICATION_CONTROL_BLOCKED) {
        return Some(" [[hint:spawn_app_control]]");
    }
    None
}

/// 启动单个 Agent 子进程并完成连接
async fn start_single_agent(
    app: tauri::AppHandle,
    agent: AgentConfig,
    agent_index: usize,
    instance_id: String,
    cwd: String,
    tcp_compat_mode: bool,
    resource: Resource,
    controller: Controller,
    tasker: Tasker,
    pi_envs: Arc<HashMap<String, String>>,
) -> Result<(AgentClient, std::process::Child), String> {
    info!("[agent#{}] Starting agent: {:?}", agent_index, agent);

    // 将整个启动过程移入 spawn_blocking，避免阻塞 async runtime 线程
    tauri::async_runtime::spawn_blocking(move || {
        let mut client = if tcp_compat_mode {
            debug!("[agent#{}] Creating TCP agent client...", agent_index);
            AgentClient::create_tcp(0).or_else(|e| {
                warn!(
                    "[agent#{}] TCP compat mode requested but failed: {}, falling back to default (IPC)",
                    agent_index, e
                );
                AgentClient::new(None)
            }).map_err(|e| e.to_string())?
        } else {
            debug!("[agent#{}] Creating default agent client...", agent_index);
            AgentClient::new(None).map_err(|e| e.to_string())?
        };

        if let Err(e) = client.bind(resource.clone()) {
            warn!("[agent#{}] Failed to bind resource: {}", agent_index, e);
            return Err(e.to_string());
        }

        let socket_id = client
            .identifier()
            .ok_or_else(|| format!("Failed to get identifier for agent #{}", agent_index))?;
        info!("[agent#{}] Agent socket_id: {}", agent_index, socket_id);

        // 启动子进程
        let mut args = agent.child_args.clone().unwrap_or_default();
        args.push(socket_id.clone());

        let child_exec = agent.child_exec.trim();
        if child_exec.is_empty() {
            return Err(format!(
                "Failed to spawn agent #{}: child_exec is empty",
                agent_index
            ));
        }

        let exec_path = resolve_child_exec_path(child_exec, &cwd);

        info!(
            "[agent#{}] Spawning process: {:?} {:?} in {}",
            agent_index, exec_path, args, cwd
        );

        #[cfg(windows)]
        let mut cmd = {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            let mut c = Command::new(&exec_path);
            c.creation_flags(CREATE_NO_WINDOW);
            c
        };

        #[cfg(not(windows))]
        let mut cmd = Command::new(&exec_path);

        cmd.args(&args)
            .current_dir(&cwd)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(guard_channel) = crate::mouse_guard::ensure_server_channel() {
            cmd.env("MAAPETIT_MOUSE_GUARD_CHANNEL", guard_channel);
        }

        // PI v2.5.0: 仅允许注入 PI_* 环境变量，避免覆盖宿主进程关键环境。
        let mut injected_count = 0usize;
        for (key, value) in pi_envs.iter() {
            if !key.starts_with("PI_") {
                warn!(
                    "[agent#{}] Skipping non-PI_ env key from pi_envs: {}",
                    agent_index, key
                );
                continue;
            }

            cmd.env(key, value);
            injected_count += 1;
        }
        if injected_count > 0 {
            info!(
                "[agent#{}] Injected {} PI_* env vars (requested: {})",
                agent_index,
                injected_count,
                pi_envs.len()
            );
        } else if !pi_envs.is_empty() {
            warn!(
                "[agent#{}] No PI_* env vars were injected ({} entries provided)",
                agent_index,
                pi_envs.len()
            );
        }

        let mut child = cmd.spawn().map_err(|e| {
            let mut msg = format!(
                "Failed to spawn agent #{}: {} (path: {:?})",
                agent_index, e, exec_path
            );
            if let Some(tag) = agent_spawn_hint_tag(&e) {
                msg.push_str(tag);
            }
            msg
        })?;

        // agent 日志文件路径（延迟创建：仅在有实际输出时才打开文件）
        let pid = child.id();
        let log_filename = format!("mxu-agent-{}-{}.log", agent_index, pid);
        let agent_log_path = Arc::new(get_logs_dir().join(&log_filename));
        let log_file: Arc<Mutex<Option<std::fs::File>>> = Arc::new(Mutex::new(None));
        let output_batcher = AgentOutputBatcher::new(app.clone(), instance_id.clone());

        // 在单独线程中读取 stdout
        if let Some(stdout) = child.stdout.take() {
            let lf = log_file.clone();
            let lf_path = agent_log_path.clone();
            let batcher = output_batcher.clone();
            thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buffer = Vec::new();
                loop {
                    buffer.clear();
                    match reader.read_until(b'\n', &mut buffer) {
                        Ok(0) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buffer);
                            let clean_line = line.trim_end();
                            if let Ok(mut guard) = lf.lock() {
                                if guard.is_none() {
                                    *guard = OpenOptions::new()
                                        .create(true)
                                        .append(true)
                                        .open(lf_path.as_ref())
                                        .ok();
                                }
                                if let Some(file) = guard.as_mut() {
                                    let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S");
                                    let _ = writeln!(file, "{} [stdout] {}", timestamp, clean_line);
                                }
                            }
                            info!(target: "agent", "[agent#{}][stdout] {}", agent_index, clean_line);
                            batcher.enqueue("stdout", clean_line);
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        // Stderr thread
        if let Some(stderr) = child.stderr.take() {
            let lf = log_file.clone();
            let lf_path = agent_log_path.clone();
            let batcher = output_batcher.clone();
            thread::spawn(move || {
                let mut reader = BufReader::new(stderr);
                let mut buffer = Vec::new();
                loop {
                    buffer.clear();
                    match reader.read_until(b'\n', &mut buffer) {
                        Ok(0) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buffer);
                            let clean_line = line.trim_end();
                            if let Ok(mut guard) = lf.lock() {
                                if guard.is_none() {
                                    *guard = OpenOptions::new()
                                        .create(true)
                                        .append(true)
                                        .open(lf_path.as_ref())
                                        .ok();
                                }
                                if let Some(file) = guard.as_mut() {
                                    let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S");
                                    let _ = writeln!(file, "{} [stderr] {}", timestamp, clean_line);
                                }
                            }
                            warn!(target: "agent", "[agent#{}][stderr] {}", agent_index, clean_line);
                            batcher.enqueue("stderr", clean_line);
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        // 设置连接超时
        let timeout = agent.timeout.unwrap_or(-1);
        if let Err(e) = client.set_timeout(timeout) {
            warn!("Failed to set timeout for agent #{}: {}", agent_index, e);
        }

        info!("[agent#{}] Connecting to agent...", agent_index);

        if let Err(e) = client.connect() {
             error!("[agent#{}] Connection failed: {}", agent_index, e);
             let _ = child.kill();
             let _ = child.wait();
             return Err(e.to_string());
        }

        info!("[agent#{}] Connected successfully!", agent_index);

        // 注册 Agent sink
        if let Err(e) = client.register_sinks(resource, controller, tasker) {
            error!("[agent#{}] Failed to register sinks: {}", agent_index, e);
            let _ = child.kill();
            let _ = child.wait();
            return Err(e.to_string());
        }

        Ok((client, child))
    }).await.map_err(|e| e.to_string())?
}

/// 启动任务的核心实现（Tauri invoke、HTTP Web 服务与 MCP 控制桥共享）
#[allow(clippy::too_many_arguments)]
pub async fn start_tasks_impl(
    app: tauri::AppHandle,
    maa_state: &Arc<MaaState>,
    instance_id: String,
    tasks: Vec<TaskConfig>,
    agent_configs: Option<Vec<AgentConfig>>,
    cwd: String,
    tcp_compat_mode: bool,
    pi_envs: Option<HashMap<String, String>>,
    reset_state: bool,
    controller_info: Option<ControllerInfo>,
    loop_config: Option<LoopConfig>,
    start_from_index: Option<usize>,
) -> Result<Vec<i64>, String> {
    info!("start_tasks_impl called");

    if tasks.is_empty() {
        return Err("任务列表不能为空".to_string());
    }
    let initial_pc = start_from_index.unwrap_or(0);
    if initial_pc >= tasks.len() {
        return Err(format!(
            "起始任务下标 {} 越界（共 {} 项任务）",
            initial_pc,
            tasks.len()
        ));
    }
    let loop_cfg = loop_config.unwrap_or_default().sanitized();

    // 在启动 Agent 前完成全部 Goto 节点参数与目标合法性预校验，避免非法配置白起子进程
    for (idx, task) in tasks.iter().enumerate() {
        if task.entry == FLOW_GOTO_ENTRY {
            let params = parse_goto_params(&task.pipeline_override)
                .map_err(|e| format!("第 #{} 项跳转节点配置无效: {e}", idx + 1))?;
            resolve_goto_target(&params, &tasks, idx)?;
        }
    }

    info!("instance_id: {}", instance_id);
    info!("tasks: {:?}", tasks);
    info!("agent_configs: {:?}", agent_configs);
    info!(
        "cwd: {}, tcp_compat_mode: {}, start_from_index: {}, loop: {:?}",
        cwd, tcp_compat_mode, initial_pc, loop_cfg
    );

    let (resource, controller, tasker, start_generation, stale_clients, stale_children) = {
        debug!("[start_tasks] Acquiring instances lock...");
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        debug!("[start_tasks] Instances lock acquired");
        let instance = instances
            .get_mut(&instance_id)
            .ok_or("Instance not found")?;
        debug!("[start_tasks] Instance found: {}", instance_id);

        let res = instance
            .resource
            .as_ref()
            .ok_or("Resource not loaded")?
            .clone();
        debug!("[start_tasks] Resource acquired");

        let ctrl = instance
            .controller
            .as_ref()
            .ok_or("Controller not connected")?
            .clone();
        debug!("[start_tasks] Controller acquired");

        instance.stop_in_progress = false;
        instance.stop_started_at = None;
        instance.start_generation = instance.start_generation.wrapping_add(1);
        let start_generation = instance.start_generation;
        let (stale_clients, stale_children) = if reset_state {
            if let Some(prev_cancel) = instance.scheduler_cancel.take() {
                prev_cancel.notify_waiters();
            }
            instance.scheduler_running = false;
            (
                std::mem::take(&mut instance.agent_clients),
                std::mem::take(&mut instance.agent_children),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // 创建或获取 tasker（若已有 tasker 但未初始化则自动丢弃并重建）
        let needs_new_tasker = match instance.tasker.as_ref() {
            None => true,
            Some(t) => !t.inited(),
        };
        if needs_new_tasker {
            if instance.tasker.is_some() {
                warn!("[start_tasks] Existing tasker is not initialized, discarding and rebuilding...");
                instance.tasker = None;
            }

            debug!("[start_tasks] Creating new tasker...");
            let t = Tasker::new().map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker created");

            // 添加回调 Sink，用于接收任务状态通知并更新后端 TaskRunState
            debug!("[start_tasks] Adding tasker sink...");
            let app_handle = app.clone();
            let maa_state_for_sink = Arc::clone(maa_state);
            let inst_id_for_sink = instance_id.clone();
            t.add_sink(move |msg, detail| {
                // 先更新后端 TaskRunState（单一真相来源）
                handle_task_callback(
                    &maa_state_for_sink,
                    &app_handle,
                    &inst_id_for_sink,
                    msg,
                    detail,
                );
                // 再转发原始回调到前端
                emit_callback_event(&app_handle, msg, detail);
            })
            .map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker sink added");

            // 添加 Context Sink，用于接收 Node 级别的通知（包含 focus 消息）
            debug!("[start_tasks] Adding tasker context sink...");
            let app_handle = app.clone();
            let inst_id_for_ctx_sink = instance_id.clone();
            t.add_context_sink(move |msg, detail| {
                // 遥测：把失败节点挂到任务 Span 下，形成失败链路
                super::telemetry::on_node_event(&inst_id_for_ctx_sink, msg, detail);
                emit_callback_event(&app_handle, msg, detail);
            })
            .map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker context sink added");

            debug!("[start_tasks] Binding resource and controller...");
            t.bind(&res, &ctrl).map_err(|e| e.to_string())?;
            debug!("[start_tasks] Resource and controller bound");

            instance.tasker = Some(t);
            debug!("[start_tasks] Tasker created and stored");
        } else {
            debug!("[start_tasks] Using existing initialized tasker");
        }

        let t = instance.tasker.as_ref().unwrap().clone();
        (
            res,
            ctrl,
            t,
            start_generation,
            stale_clients,
            stale_children,
        )
    };
    debug!("[start_tasks] Resource, controller and tasker acquired, proceeding...");

    if !stale_clients.is_empty() || !stale_children.is_empty() {
        info!(
            "[start_tasks] Cleaning up {} leftover agent client(s) and {} child process(es) before start...",
            stale_clients.len(),
            stale_children.len()
        );
        let cleanup_state = Arc::clone(maa_state);
        let cleanup_id = instance_id.clone();
        if let Err(err) = tokio::task::spawn_blocking(move || {
            cleanup_taken_agents(&cleanup_state, &cleanup_id, stale_clients, stale_children);
        })
        .await
        {
            warn!("[start_tasks] Stale agent cleanup join error: {}", err);
        }
    }

    // 检查 Tasker 初始化状态
    if !tasker.inited() {
        error!("[start_tasks] Tasker not properly initialized");
        return Err("Tasker not properly initialized".to_string());
    }

    // 启动所有 Agent（如果配置了）
    debug!("[start_tasks] Checking agent configs...");
    let pi_envs = Arc::new(pi_envs.unwrap_or_default());
    if let Some(configs) = agent_configs {
        if configs.is_empty() {
            debug!("[start_tasks] Agent configs list is empty, skipping agent setup");
        } else {
            info!("[start_tasks] Starting {} agent(s)...", configs.len());

            // 用于收集所有成功启动的 agent，失败时需要回滚清理
            let mut new_clients: Vec<AgentClient> = Vec::new();
            let mut new_children: Vec<std::process::Child> = Vec::new();

            for (idx, config) in configs.iter().enumerate() {
                let cancelled = {
                    let instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
                    !matches!(
                        instances.get(&instance_id),
                        Some(instance)
                            if instance.start_generation == start_generation
                                && !instance.stop_in_progress
                    )
                };
                if cancelled {
                    info!(
                        "[start_tasks] Start cancelled before agent #{} for instance {}, cleaning up...",
                        idx, instance_id
                    );
                    for client in &new_clients {
                        let _ = client.disconnect();
                    }
                    drop(new_clients);
                    for mut child in new_children {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                    return Err("MXU_PRE_ACTION_CANCELLED".to_string());
                }

                let res_clone = resource.clone();
                let ctrl_clone = controller.clone();
                let tasker_clone = tasker.clone();
                let app_handle = app.clone();
                let inst_id = instance_id.clone();
                let cwd_clone = cwd.clone();
                let pi_envs_clone = Arc::clone(&pi_envs);

                match start_single_agent(
                    app_handle,
                    config.clone(),
                    idx,
                    inst_id,
                    cwd_clone,
                    tcp_compat_mode,
                    res_clone,
                    ctrl_clone,
                    tasker_clone,
                    pi_envs_clone,
                )
                .await
                {
                    Ok((client, child)) => {
                        new_clients.push(client);
                        new_children.push(child);
                    }
                    Err(e) => {
                        error!(
                            "[start_tasks] Agent #{} failed to start: {}, cleaning up previously started agents...",
                            idx, e
                        );

                        // 回滚：清理已启动的 agent
                        for client in &new_clients {
                            let _ = client.disconnect();
                        }
                        for mut child in new_children {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                        return Err(format!("Agent start failed: {}", e));
                    }
                }
            }

            // 保存所有 agent 状态到 instance（若启动期间收到 stop/新启动请求则回滚）
            let cancelled = {
                let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
                match instances.get_mut(&instance_id) {
                    Some(instance)
                        if instance.start_generation == start_generation
                            && !instance.stop_in_progress =>
                    {
                        instance
                            .agent_clients
                            .extend(std::mem::take(&mut new_clients));
                        instance
                            .agent_children
                            .extend(std::mem::take(&mut new_children));
                        false
                    }
                    _ => true,
                }
            };
            if cancelled {
                info!(
                    "[start_tasks] Start cancelled during agent startup for instance {}, cleaning up new agent(s)...",
                    instance_id
                );
                for client in &new_clients {
                    let _ = client.disconnect();
                }
                drop(new_clients);
                for mut child in new_children {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return Err("MXU_PRE_ACTION_CANCELLED".to_string());
            }

            info!(
                "[start_tasks] All {} agent(s) started successfully",
                configs.len()
            );

            info!("[start_tasks] Tasks started with agent(s)");
        }
    } else {
        debug!("[start_tasks] No agent configs, skipping agent setup");
    };

    // 提交前再次确认未被取消，避免向已停止的实例创建遥测事务或提交任务
    {
        let instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        let valid = matches!(
            instances.get(&instance_id),
            Some(instance)
                if instance.start_generation == start_generation && !instance.stop_in_progress
        );
        if !valid {
            drop(instances);
            let _ = stop_agent_impl(maa_state, &instance_id);
            return Err("MXU_PRE_ACTION_CANCELLED".to_string());
        }
    }

    // 兼容非重置追加批次（不涉及 Goto/循环时直接顺序 post_task）
    if !reset_state {
        let mut task_ids_ret = Vec::new();
        {
            let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
            let instance = instances
                .get_mut(&instance_id)
                .ok_or("Instance not found")?;
            let mut telemetry_posting = super::telemetry::begin_posting(&instance_id);
            for task in &tasks {
                if task.entry == FLOW_GOTO_ENTRY {
                    return Err("运行中追加批次不支持跳转节点".to_string());
                }
                match tasker.post_task(&task.entry, &task.pipeline_override) {
                    Ok(job) => {
                        task_ids_ret.push(job.id);
                        let state = &mut instance.task_run_state;
                        state.pending_task_ids.push(job.id);
                        if let Some(sel_id) = &task.selected_task_id {
                            state.mappings.insert(job.id, sel_id.clone());
                            state.statuses.insert(sel_id.clone(), "pending".to_string());
                        }
                        if let Some(posting) = telemetry_posting.as_mut() {
                            posting.register(
                                job.id,
                                super::telemetry::TaskMeta {
                                    name: task
                                        .task_name
                                        .clone()
                                        .unwrap_or_else(|| task.entry.clone()),
                                    options: task.options.clone().unwrap_or_default(),
                                },
                            );
                        }
                    }
                    Err(_) => {
                        warn!("[start_tasks] Failed to post appended task: {}", task.entry);
                    }
                }
            }
            instance.task_run_state.overall_status = Some("Running".to_string());
            instance.task_ids.extend(task_ids_ret.iter().copied());
        }
        super::utils::emit_state_changed(&app, &instance_id, "task-started");
        return Ok(task_ids_ret);
    }

    let task_names_for_telemetry: Vec<String> = tasks
        .iter()
        .map(|task| task.task_name.clone().unwrap_or_else(|| task.entry.clone()))
        .collect();
    // 遥测：整批运行开始，必须在首个 post_task 之前创建 Transaction
    super::telemetry::on_run_start(
        &instance_id,
        &task_names_for_telemetry,
        controller_info.as_ref(),
    );

    let cancel = Arc::new(tokio::sync::Notify::new());
    let max_loops = if loop_cfg.enabled {
        Some(loop_cfg.count)
    } else {
        None
    };

    // 若首步是真实任务，在返回前同步提交以立即拿到 job.id（兼容 fishingService 等依赖首步 task_id 的调用方）；
    // 若首步是虚拟 `__MXU_FLOW_GOTO__`，则返回空 Vec，由后台 `pc` 调度器立即推进。
    let mut initial_job: Option<(
        usize,
        maa_framework::job::TaskJob<'static, maa_framework::common::TaskDetail>,
    )> = None;
    let mut task_ids_ret: Vec<i64> = Vec::new();
    {
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances
            .get_mut(&instance_id)
            .ok_or("Instance not found")?;
        if instance.start_generation != start_generation || instance.stop_in_progress {
            drop(instances);
            let _ = stop_agent_impl(maa_state, &instance_id);
            return Err("MXU_PRE_ACTION_CANCELLED".to_string());
        }

        instance.scheduler_running = true;
        instance.scheduler_cancel = Some(cancel.clone());
        instance.task_ids.clear();

        let state = &mut instance.task_run_state;
        state.statuses.clear();
        state.mappings.clear();
        state.pending_task_ids.clear();
        state.current_task_index = initial_pc;
        state.overall_status = Some("Running".to_string());
        state.loop_count = 1;
        state.max_loops = max_loops;
        for (idx, task) in tasks.iter().enumerate() {
            if let Some(sel_id) = &task.selected_task_id {
                let status = if idx < initial_pc { "idle" } else { "pending" };
                state.statuses.insert(sel_id.clone(), status.to_string());
            }
        }

        let first_task = &tasks[initial_pc];
        if first_task.entry != FLOW_GOTO_ENTRY {
            let mut telemetry_posting = super::telemetry::begin_posting(&instance_id);
            info!(
                "[start_tasks] Posting initial task #{}: entry={}, override_len={}",
                initial_pc + 1,
                first_task.entry,
                first_task.pipeline_override.len()
            );
            match tasker.post_task(&first_task.entry, &first_task.pipeline_override) {
                Ok(job) => {
                    let job_id = job.id;
                    task_ids_ret.push(job_id);
                    instance.task_ids.push(job_id);
                    let st = &mut instance.task_run_state;
                    st.pending_task_ids.push(job_id);
                    if let Some(sel_id) = &first_task.selected_task_id {
                        st.mappings.insert(job_id, sel_id.clone());
                        st.statuses.insert(sel_id.clone(), "running".to_string());
                    }
                    if let Some(posting) = telemetry_posting.as_mut() {
                        posting.register(
                            job_id,
                            super::telemetry::TaskMeta {
                                name: first_task
                                    .task_name
                                    .clone()
                                    .unwrap_or_else(|| first_task.entry.clone()),
                                options: first_task.options.clone().unwrap_or_default(),
                            },
                        );
                    }
                    initial_job = Some((initial_pc, job));
                }
                Err(err) => {
                    warn!(
                        "[start_tasks] Failed to post initial task {}: {}",
                        first_task.entry, err
                    );
                    if let Some(sel_id) = &first_task.selected_task_id {
                        instance
                            .task_run_state
                            .statuses
                            .insert(sel_id.clone(), "failed".to_string());
                    }
                }
            }
        }
    }

    super::utils::emit_state_changed(&app, &instance_id, "task-started");

    let initial_failed = tasks[initial_pc].entry != FLOW_GOTO_ENTRY && initial_job.is_none();
    let scheduler_app = app.clone();
    let scheduler_state = maa_state.clone();
    let scheduler_instance_id = instance_id.clone();
    tokio::spawn(async move {
        run_task_scheduler(SchedulerContext {
            app: scheduler_app,
            maa_state: scheduler_state,
            instance_id: scheduler_instance_id,
            tasker,
            tasks,
            initial_pc,
            initial_job,
            initial_failed,
            loop_cfg,
            start_generation,
            cancel,
            task_names_for_telemetry,
            controller_info,
        })
        .await;
    });

    info!(
        "[start_tasks] pc scheduler launched for instance {}, initial task_ids={:?}",
        instance_id, task_ids_ret
    );
    Ok(task_ids_ret)
}

struct SchedulerContext {
    app: tauri::AppHandle,
    maa_state: Arc<MaaState>,
    instance_id: String,
    tasker: Tasker,
    tasks: Vec<TaskConfig>,
    initial_pc: usize,
    initial_job: Option<(
        usize,
        maa_framework::job::TaskJob<'static, maa_framework::common::TaskDetail>,
    )>,
    initial_failed: bool,
    loop_cfg: LoopConfig,
    start_generation: u64,
    cancel: Arc<tokio::sync::Notify>,
    task_names_for_telemetry: Vec<String>,
    controller_info: Option<ControllerInfo>,
}

fn is_scheduler_cancelled(maa_state: &MaaState, instance_id: &str, generation: u64) -> bool {
    let Ok(instances) = maa_state.instances.lock() else {
        return true;
    };
    match instances.get(instance_id) {
        Some(inst) => inst.start_generation != generation || inst.stop_in_progress,
        None => true,
    }
}

/// 可毫秒级中断的异步等待：先注册 `Notify` 再检查取消标记，消除 lost-wakeup 竞态。
async fn sleep_cancellable(
    duration: std::time::Duration,
    cancel: &tokio::sync::Notify,
    maa_state: &MaaState,
    instance_id: &str,
    generation: u64,
) -> bool {
    if duration.is_zero() {
        return is_scheduler_cancelled(maa_state, instance_id, generation);
    }
    let notified = cancel.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if is_scheduler_cancelled(maa_state, instance_id, generation) {
        return true;
    }
    tokio::select! {
        biased;
        _ = &mut notified => true,
        _ = tokio::time::sleep(duration) => is_scheduler_cancelled(maa_state, instance_id, generation),
    }
}

/// 后台 `pc` 步进调度器：保持同一个 `Tasker` / `Controller` / `mxu-agent` 常驻，
/// 逐项提交并等待任务完成，原生支持 `__MXU_FLOW_GOTO__` 跳转与外层队列循环。
async fn run_task_scheduler(mut ctx: SchedulerContext) {
    let mut pc = ctx.initial_pc;
    let mut loop_iteration: u32 = 1;
    let mut goto_counts = vec![0u32; ctx.tasks.len()];
    let mut consecutive_virtual_jumps: u32 = 0;
    let mut executed_real_task_in_round = false;
    let mut any_failed = false;
    let mut cancelled = false;
    let mut fatal_error = false;

    if ctx.initial_failed {
        executed_real_task_in_round = true;
        any_failed = true;
        super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
        if ctx.loop_cfg.stop_on_error {
            emit_agent_output(
                &ctx.app,
                &ctx.instance_id,
                "stdout",
                "[调度] 首个任务提交失败且已开启遇错停止，终止队列。",
            );
            pc = ctx.tasks.len();
        } else {
            pc = ctx.initial_pc + 1;
        }
    }

    loop {
        if is_scheduler_cancelled(&ctx.maa_state, &ctx.instance_id, ctx.start_generation) {
            cancelled = true;
            break;
        }

        // 到达队尾：检查是否进入下一轮外层循环
        if pc >= ctx.tasks.len() {
            if ctx.initial_failed && ctx.loop_cfg.stop_on_error {
                break;
            }
            let should_continue_loop = ctx.loop_cfg.enabled
                && (ctx.loop_cfg.count == 0 || loop_iteration < ctx.loop_cfg.count);
            if !should_continue_loop {
                break;
            }
            if !executed_real_task_in_round {
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stdout",
                    "[调度] 本轮未执行任何实际任务，已停止循环以防空转。",
                );
                break;
            }
            if ctx.loop_cfg.interval_secs > 0 {
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stdout",
                    &format!(
                        "[循环] 第 {} 轮已完成，等待 {} 秒后开始下一轮...",
                        loop_iteration, ctx.loop_cfg.interval_secs
                    ),
                );
                if sleep_cancellable(
                    std::time::Duration::from_secs(ctx.loop_cfg.interval_secs),
                    &ctx.cancel,
                    &ctx.maa_state,
                    &ctx.instance_id,
                    ctx.start_generation,
                )
                .await
                {
                    cancelled = true;
                    break;
                }
            }

            loop_iteration = loop_iteration.saturating_add(1);
            goto_counts.fill(0);
            consecutive_virtual_jumps = 0;
            executed_real_task_in_round = false;

            // 按轮次重建遥测 Transaction，避免无限/长循环累积 Span 占用内存
            super::telemetry::on_run_finished(&ctx.instance_id);
            super::telemetry::on_run_start(
                &ctx.instance_id,
                &ctx.task_names_for_telemetry,
                ctx.controller_info.as_ref(),
            );

            let next_pc = ctx.loop_cfg.next_loop_pc(ctx.tasks.len());
            {
                let Ok(mut instances) = ctx.maa_state.instances.lock() else {
                    break;
                };
                let Some(inst) = instances.get_mut(&ctx.instance_id) else {
                    break;
                };
                if inst.start_generation != ctx.start_generation || inst.stop_in_progress {
                    cancelled = true;
                    break;
                }
                let st = &mut inst.task_run_state;
                st.loop_count = loop_iteration;
                st.current_task_index = next_pc;
                st.overall_status = Some("Running".to_string());
                // 仅重置本轮将重新执行的 [next_pc..len) 状态，保留前置任务首轮完成状态
                for task in &ctx.tasks[next_pc..] {
                    if let Some(sel_id) = &task.selected_task_id {
                        st.statuses.insert(sel_id.clone(), "pending".to_string());
                    }
                }
            }

            let total_label = if ctx.loop_cfg.count == 0 {
                "/∞".to_string()
            } else {
                format!("/{}", ctx.loop_cfg.count)
            };
            emit_agent_output(
                &ctx.app,
                &ctx.instance_id,
                "stdout",
                &format!("[循环] 开始第 {}{} 轮任务队列。", loop_iteration, total_label),
            );
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
            pc = next_pc;
            continue;
        }

        let task = &ctx.tasks[pc];

        // 分支 A：虚拟跳转节点（不进入 C++ Tasker）
        if task.entry == FLOW_GOTO_ENTRY {
            let parsed = parse_goto_params(&task.pipeline_override)
                .and_then(|p| resolve_goto_target(&p, &ctx.tasks, pc).map(|target| (p, target)));
            let (params, target_pc) = match parsed {
                Ok(pair) => pair,
                Err(err) => {
                    warn!("[scheduler] invalid goto at #{}: {}", pc + 1, err);
                    if let Ok(mut instances) = ctx.maa_state.instances.lock() {
                        if let Some(inst) = instances.get_mut(&ctx.instance_id) {
                            if let Some(sel_id) = &task.selected_task_id {
                                inst.task_run_state
                                    .statuses
                                    .insert(sel_id.clone(), "failed".to_string());
                            }
                        }
                    }
                    emit_agent_output(
                        &ctx.app,
                        &ctx.instance_id,
                        "stderr",
                        &format!("[跳转] 节点 #{} 参数无效，已终止: {}", pc + 1, err),
                    );
                    super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
                    any_failed = true;
                    fatal_error = true;
                    break;
                }
            };

            if params.max_jumps > 0 && goto_counts[pc] >= params.max_jumps {
                goto_counts[pc] = 0;
                if let Ok(mut instances) = ctx.maa_state.instances.lock() {
                    if let Some(inst) = instances.get_mut(&ctx.instance_id) {
                        inst.task_run_state.current_task_index = pc;
                        if let Some(sel_id) = &task.selected_task_id {
                            inst.task_run_state
                                .statuses
                                .insert(sel_id.clone(), "succeeded".to_string());
                        }
                    }
                }
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stdout",
                    &format!(
                        "[跳转] 节点 #{} 已达到最大跳转次数 ({})，继续执行后续任务。",
                        pc + 1,
                        params.max_jumps
                    ),
                );
                super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
                pc += 1;
                continue;
            }

            if consecutive_virtual_jumps >= MAX_CONSECUTIVE_VIRTUAL_JUMPS {
                if let Ok(mut instances) = ctx.maa_state.instances.lock() {
                    if let Some(inst) = instances.get_mut(&ctx.instance_id) {
                        if let Some(sel_id) = &task.selected_task_id {
                            inst.task_run_state
                                .statuses
                                .insert(sel_id.clone(), "failed".to_string());
                        }
                    }
                }
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stderr",
                    &format!(
                        "[跳转] 连续纯虚拟跳转已达 {} 次（目标区间无实际任务），已中止以防空转。",
                        MAX_CONSECUTIVE_VIRTUAL_JUMPS
                    ),
                );
                super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
                any_failed = true;
                fatal_error = true;
                break;
            }

            consecutive_virtual_jumps += 1;
            goto_counts[pc] += 1;
            let count_now = goto_counts[pc];

            if let Ok(mut instances) = ctx.maa_state.instances.lock() {
                if let Some(inst) = instances.get_mut(&ctx.instance_id) {
                    inst.task_run_state.current_task_index = pc;
                    if let Some(sel_id) = &task.selected_task_id {
                        inst.task_run_state
                            .statuses
                            .insert(sel_id.clone(), "running".to_string());
                    }
                }
            }
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");

            let limit_text = if params.max_jumps == 0 {
                "/∞".to_string()
            } else {
                format!("/{}", params.max_jumps)
            };
            let wait_text = if params.wait_seconds > 0.0 {
                format!("，等待 {:.1} 秒", params.wait_seconds)
            } else {
                String::new()
            };
            emit_agent_output(
                &ctx.app,
                &ctx.instance_id,
                "stdout",
                &format!(
                    "[跳转] #{} → 跳转到第 #{} 项任务（第 {}{} 次{}）",
                    pc + 1,
                    target_pc + 1,
                    count_now,
                    limit_text,
                    wait_text
                ),
            );

            if params.wait_seconds > 0.0
                && sleep_cancellable(
                    std::time::Duration::from_secs_f64(params.wait_seconds),
                    &ctx.cancel,
                    &ctx.maa_state,
                    &ctx.instance_id,
                    ctx.start_generation,
                )
                .await
            {
                cancelled = true;
                break;
            }

            {
                let Ok(mut instances) = ctx.maa_state.instances.lock() else {
                    break;
                };
                let Some(inst) = instances.get_mut(&ctx.instance_id) else {
                    break;
                };
                if inst.start_generation != ctx.start_generation || inst.stop_in_progress {
                    cancelled = true;
                    break;
                }
                let st = &mut inst.task_run_state;
                if target_pc < pc {
                    // 回跳循环：重置 [target_pc ..= pc] 状态，并清零更内层跳转节点的计数
                    for i in target_pc..=pc {
                        if let Some(sel_id) = &ctx.tasks[i].selected_task_id {
                            st.statuses.insert(sel_id.clone(), "pending".to_string());
                        }
                        if i < pc {
                            goto_counts[i] = 0;
                        }
                    }
                } else {
                    // 向前跳转：当前节点标成功，跳过区间标 idle，目标节点标 pending
                    if let Some(sel_id) = &ctx.tasks[pc].selected_task_id {
                        st.statuses.insert(sel_id.clone(), "succeeded".to_string());
                    }
                    for i in (pc + 1)..target_pc {
                        if let Some(sel_id) = &ctx.tasks[i].selected_task_id {
                            st.statuses.insert(sel_id.clone(), "idle".to_string());
                        }
                    }
                    if let Some(sel_id) = &ctx.tasks[target_pc].selected_task_id {
                        st.statuses.insert(sel_id.clone(), "pending".to_string());
                    }
                }
                st.current_task_index = target_pc;
            }
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
            pc = target_pc;
            continue;
        }

        // 分支 B：真实 MaaFramework 任务
        consecutive_virtual_jumps = 0;
        executed_real_task_in_round = true;

        let job = if ctx
            .initial_job
            .as_ref()
            .is_some_and(|(job_pc, _)| *job_pc == pc)
        {
            ctx.initial_job.take().map(|(_, j)| j)
        } else {
            let posted = {
                let Ok(mut instances) = ctx.maa_state.instances.lock() else {
                    break;
                };
                let Some(inst) = instances.get_mut(&ctx.instance_id) else {
                    break;
                };
                if inst.start_generation != ctx.start_generation || inst.stop_in_progress {
                    cancelled = true;
                    break;
                }
                let mut telemetry_posting = super::telemetry::begin_posting(&ctx.instance_id);
                inst.task_run_state.current_task_index = pc;
                info!(
                    "[scheduler] Posting task #{}: entry={}, override_len={}",
                    pc + 1,
                    task.entry,
                    task.pipeline_override.len()
                );
                match ctx.tasker.post_task(&task.entry, &task.pipeline_override) {
                    Ok(job) => {
                        let job_id = job.id;
                        inst.task_ids.push(job_id);
                        let st = &mut inst.task_run_state;
                        st.pending_task_ids.push(job_id);
                        if let Some(sel_id) = &task.selected_task_id {
                            st.mappings.insert(job_id, sel_id.clone());
                            st.statuses.insert(sel_id.clone(), "running".to_string());
                        }
                        if let Some(posting) = telemetry_posting.as_mut() {
                            posting.register(
                                job_id,
                                super::telemetry::TaskMeta {
                                    name: task
                                        .task_name
                                        .clone()
                                        .unwrap_or_else(|| task.entry.clone()),
                                    options: task.options.clone().unwrap_or_default(),
                                },
                            );
                        }
                        Some(job)
                    }
                    Err(err) => {
                        warn!("[scheduler] Failed to post task {}: {}", task.entry, err);
                        if let Some(sel_id) = &task.selected_task_id {
                            inst.task_run_state
                                .statuses
                                .insert(sel_id.clone(), "failed".to_string());
                        }
                        None
                    }
                }
            };
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");
            posted
        };

        let Some(job) = job else {
            any_failed = true;
            if ctx.loop_cfg.stop_on_error {
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stdout",
                    "[调度] 任务提交失败且已开启遇错停止，终止队列。",
                );
                break;
            }
            pc += 1;
            continue;
        };

        let succeeded = tokio::task::spawn_blocking(move || job.wait().succeeded())
            .await
            .unwrap_or(false);

        if is_scheduler_cancelled(&ctx.maa_state, &ctx.instance_id, ctx.start_generation) {
            cancelled = true;
            break;
        }

        if let Ok(mut instances) = ctx.maa_state.instances.lock() {
            if let Some(inst) = instances.get_mut(&ctx.instance_id) {
                if inst.start_generation == ctx.start_generation {
                    if let Some(sel_id) = &task.selected_task_id {
                        inst.task_run_state.statuses.insert(
                            sel_id.clone(),
                            if succeeded { "succeeded" } else { "failed" }.to_string(),
                        );
                    }
                }
            }
        }
        super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-progress");

        if !succeeded {
            any_failed = true;
            if ctx.loop_cfg.stop_on_error {
                emit_agent_output(
                    &ctx.app,
                    &ctx.instance_id,
                    "stdout",
                    &format!(
                        "[调度] 第 #{} 项任务失败且已开启遇错停止，终止队列。",
                        pc + 1
                    ),
                );
                break;
            }
        }

        pc += 1;
    }

    // 统一收口：使用 `Arc::ptr_eq` 判定是否仍归属本调度器（防止 `stop_task_impl` 递增
    // `start_generation` 后遗漏清零 `scheduler_running`，同时避免误清后续新启动的调度器）。
    let owned_cleanup = {
        let Ok(mut instances) = ctx.maa_state.instances.lock() else {
            return;
        };
        if let Some(inst) = instances.get_mut(&ctx.instance_id) {
            let is_owner = inst
                .scheduler_cancel
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &ctx.cancel));
            if is_owner {
                inst.scheduler_running = false;
                inst.scheduler_cancel = None;
                inst.task_ids.clear();
                let tasker_running = inst.tasker.as_ref().is_some_and(|t| t.running());
                if !tasker_running {
                    inst.stop_in_progress = false;
                    inst.stop_started_at = None;
                }
                let final_status = if cancelled || any_failed || fatal_error {
                    "Failed"
                } else {
                    "Succeeded"
                };
                inst.task_run_state.overall_status = Some(final_status.to_string());
                // 在同一把实例锁内当场认领本轮自己的 Agent 句柄，避免延迟清理时误递增/抢占新一轮任务。
                let owned_clients = std::mem::take(&mut inst.agent_clients);
                let owned_children = std::mem::take(&mut inst.agent_children);
                Some((owned_clients, owned_children))
            } else {
                None
            }
        } else {
            None
        }
    };

    if let Some((clients, children)) = owned_cleanup {
        if cancelled {
            super::telemetry::on_run_cancelled(&ctx.instance_id);
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "task-stopped");
        } else {
            super::telemetry::on_run_finished(&ctx.instance_id);
            super::utils::emit_state_changed(&ctx.app, &ctx.instance_id, "tasks-completed");
        }
        if !clients.is_empty() || !children.is_empty() {
            let cleanup_state = Arc::clone(&ctx.maa_state);
            let cleanup_id = ctx.instance_id.clone();
            if let Err(e) = tokio::task::spawn_blocking(move || {
                cleanup_taken_agents(&cleanup_state, &cleanup_id, clients, children);
            })
            .await
            {
                warn!("[scheduler] Agent cleanup join error: {}", e);
            }
        }
    }
}

/// 启动任务（支持多个 Agent）— Tauri invoke 入口，委托给 start_tasks_impl
#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn maa_start_tasks(
    app: tauri::AppHandle,
    state: State<'_, Arc<MaaState>>,
    instance_id: String,
    tasks: Vec<TaskConfig>,
    agent_configs: Option<Vec<AgentConfig>>,
    cwd: String,
    tcp_compat_mode: bool,
    pi_envs: Option<HashMap<String, String>>,
    reset_state: Option<bool>,
    controller_info: Option<ControllerInfo>,
    loop_config: Option<LoopConfig>,
    start_from_index: Option<usize>,
) -> Result<Vec<i64>, String> {
    start_tasks_impl(
        app,
        &state,
        instance_id,
        tasks,
        agent_configs,
        cwd,
        tcp_compat_mode,
        pi_envs,
        reset_state.unwrap_or(true),
        controller_info,
        loop_config,
        start_from_index,
    )
    .await
}

fn is_instance_tasker_running(maa_state: &Arc<MaaState>, instance_id: &str) -> bool {
    maa_state
        .instances
        .lock()
        .ok()
        .and_then(|g| {
            g.get(instance_id)
                .and_then(|i| i.tasker.as_ref().map(|t| t.running()))
        })
        .unwrap_or(false)
}

fn cleanup_taken_agents(
    maa_state: &Arc<MaaState>,
    instance_id: &str,
    clients: Vec<maa_framework::agent_client::AgentClient>,
    children: Vec<std::process::Child>,
) {
    let drain_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while std::time::Instant::now() < drain_deadline
        && is_instance_tasker_running(maa_state, instance_id)
    {
        thread::sleep(std::time::Duration::from_millis(40));
    }

    if is_instance_tasker_running(maa_state, instance_id) {
        for mut child in children {
            if let Err(err) = child.kill() {
                warn!("[stop_agent] kill child pid={} failed: {}", child.id(), err);
            }
            if let Err(err) = child.wait() {
                warn!("[stop_agent] wait child pid={} failed: {}", child.id(), err);
            }
        }
        let wait_end = std::time::Instant::now() + std::time::Duration::from_secs(4);
        while std::time::Instant::now() < wait_end
            && is_instance_tasker_running(maa_state, instance_id)
        {
            thread::sleep(std::time::Duration::from_millis(40));
        }
        if is_instance_tasker_running(maa_state, instance_id) {
            error!(
                "[stop_agent] Tasker for {} still running after killing agent; skipping AgentClient drop to prevent ucrtbase 0xc0000409 abort",
                instance_id
            );
            std::mem::forget(clients);
            return;
        }
        thread::sleep(std::time::Duration::from_millis(120));
        for client in &clients {
            let _ = client.disconnect();
        }
        drop(clients);
        return;
    }

    thread::sleep(std::time::Duration::from_millis(120));
    for client in &clients {
        let _ = client.disconnect();
    }
    drop(clients);

    thread::spawn(move || {
        for (i, mut child) in children.into_iter().enumerate() {
            debug!("Waiting for agent process #{} to exit...", i);
            let start = std::time::Instant::now();
            let timeout = std::time::Duration::from_secs(5);
            let mut exited = false;
            while start.elapsed() < timeout {
                match child.try_wait() {
                    Ok(Some(_)) => {
                        exited = true;
                        break;
                    }
                    Ok(None) => thread::sleep(std::time::Duration::from_millis(100)),
                    Err(e) => {
                        error!("Error waiting for agent #{}: {}", i, e);
                        break;
                    }
                }
            }
            if !exited {
                warn!("Agent process #{} did not exit in time, killing it...", i);
                if let Err(err) = child.kill() {
                    warn!("Failed to kill agent #{}: {}", i, err);
                }
                let _ = child.wait();
            } else {
                info!("Background: Agent #{} child process exited", i);
            }
        }
    });
}

/// 停止所有 Agent 的核心实现（Tauri invoke 和 HTTP handler 共享）
pub fn stop_agent_impl(maa_state: &Arc<MaaState>, instance_id: &str) -> Result<(), String> {
    info!("stop_agent_impl called for instance: {}", instance_id);

    let (clients, children) = {
        let mut instances = maa_state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;
        instance.start_generation = instance.start_generation.wrapping_add(1);
        (
            std::mem::take(&mut instance.agent_clients),
            std::mem::take(&mut instance.agent_children),
        )
    };

    if clients.is_empty() && children.is_empty() {
        debug!("[stop_agent] No agents to stop");
        return Ok(());
    }

    info!(
        "[stop_agent] Stopping {} agent client(s) and {} child process(es)...",
        clients.len(),
        children.len()
    );
    cleanup_taken_agents(maa_state, instance_id, clients, children);
    Ok(())
}

/// 停止所有 Agent 并断开连接 — Tauri invoke 入口，委托给 stop_agent_impl
#[tauri::command]
pub fn maa_stop_agent(state: State<'_, Arc<MaaState>>, instance_id: String) -> Result<(), String> {
    stop_agent_impl(&state, &instance_id)
}

//! 下载相关命令
//!
//! 自动更新下载与镜像测速已彻底移除；仅保留受严格 URL 白名单约束的流式下载（供 VC++ 运行库安装引导使用）及取消命令。

use log::{error, info};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tauri::Emitter;

use super::types::{DownloadProgressEvent, DownloadResult};
use super::update::move_to_old_folder;
use super::utils::{build_user_agent, get_app_data_dir};

const DOWNLOAD_DISABLED_ERROR: &str = "自动更新下载已禁用";
const VCREDIST_ALLOWED_HOST: &str = "aka.ms";
const VCREDIST_PATH_PREFIX: &str = "/vs/17/release/vc_redist.";

/// 进度上报任务的守卫，在函数任意返回路径上都能确保发送停止信号
struct ProgressEmitterGuard(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for ProgressEmitterGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

/// 临时文件清理守卫，在函数异常退出时自动删除 .downloading 半成品。
/// 成功重命名后需调用 `disarm()`，避免 drop 时冗余的 `remove_file`。
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// 成功重命名后调用，使 drop 时不再尝试删除（文件已移至目标路径）。
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            // 必须同步删除，避免竞态条件：
            // 如果异步删除，可能在下一次下载创建同名临时文件后才执行，导致误删。
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// 全局下载取消标志
static DOWNLOAD_CANCELLED: AtomicBool = AtomicBool::new(false);
/// 当前下载的 session ID，用于区分不同的下载任务
static CURRENT_DOWNLOAD_SESSION: AtomicU64 = AtomicU64::new(0);

/// 校验下载 URL 是否命中微软 VC++ 运行库官方白名单。
///
/// 在 `Url::parse` 规范化路径前先拦截 `..`、`\` 与百分号编码的路径分隔/穿越序列，
/// 防止利用 URL 归一化绕过前缀校验。
fn validate_download_url(raw_url: &str) -> Result<reqwest::Url, String> {
    let lower = raw_url.to_ascii_lowercase();
    if lower.contains("..")
        || lower.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
    {
        return Err(DOWNLOAD_DISABLED_ERROR.into());
    }

    let parsed = reqwest::Url::parse(raw_url).map_err(|_| DOWNLOAD_DISABLED_ERROR.to_string())?;
    if parsed.scheme() != "https"
        || parsed.host_str() != Some(VCREDIST_ALLOWED_HOST)
        || parsed.port().is_some()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err(DOWNLOAD_DISABLED_ERROR.into());
    }

    let Some(suffix) = parsed.path().strip_prefix(VCREDIST_PATH_PREFIX) else {
        return Err(DOWNLOAD_DISABLED_ERROR.into());
    };
    if suffix.is_empty()
        || suffix.starts_with('.')
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(DOWNLOAD_DISABLED_ERROR.into());
    }

    Ok(parsed)
}

fn is_allowed_redirect_url(url: &reqwest::Url) -> bool {
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port().is_some()
    {
        return false;
    }
    let Some(host) = url.host_str().map(|h| h.to_ascii_lowercase()) else {
        return false;
    };
    host == "aka.ms"
        || host == "microsoft.com"
        || host.ends_with(".microsoft.com")
        || host.ends_with(".msecnd.net")
}

fn validate_save_path_in_cache(
    save_path: &str,
    cache_root: &std::path::Path,
) -> Result<PathBuf, String> {
    use std::path::Component;

    let raw = std::path::Path::new(save_path);
    if save_path.trim().is_empty()
        || raw.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err("下载保存路径非法，必须位于应用 cache 目录内".into());
    }
    let file_name = raw
        .file_name()
        .filter(|n| !n.is_empty() && *n != "." && *n != "..")
        .ok_or_else(|| "下载保存路径缺少有效文件名".to_string())?
        .to_os_string();
    let parent = raw
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| "下载保存路径必须位于应用 cache 目录内".to_string())?;

    std::fs::create_dir_all(cache_root).map_err(|e| format!("无法创建缓存目录: {}", e))?;
    let canon_cache =
        std::fs::canonicalize(cache_root).map_err(|e| format!("无法解析缓存目录: {}", e))?;

    // 在创建任何子目录前，先确认最近已存在的祖先目录已在 cache_root 之内
    let mut probe = parent;
    while !probe.exists() {
        probe = probe
            .parent()
            .ok_or_else(|| "下载保存路径必须位于应用 cache 目录内".to_string())?;
    }
    let canon_probe =
        std::fs::canonicalize(probe).map_err(|e| format!("无法解析保存目录: {}", e))?;
    if !canon_probe.starts_with(&canon_cache) {
        return Err("下载保存路径越界，仅允许写入应用 cache 目录".into());
    }
    std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {}", e))?;
    let canon_parent =
        std::fs::canonicalize(parent).map_err(|e| format!("无法解析保存目录: {}", e))?;
    if !canon_parent.starts_with(&canon_cache) {
        return Err("下载保存路径越界，仅允许写入应用 cache 目录".into());
    }
    Ok(canon_parent.join(file_name))
}

fn build_http_client(
    proxy_url: Option<&str>,
    connect_timeout: std::time::Duration,
    timeout: std::time::Duration,
    read_timeout: Option<std::time::Duration>,
) -> Result<reqwest::Client, String> {
    let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            attempt.error("重定向次数过多")
        } else if is_allowed_redirect_url(attempt.url()) {
            attempt.follow()
        } else {
            attempt.error("拒绝重定向到非官方 HTTPS 地址")
        }
    });
    let mut builder = reqwest::Client::builder()
        .user_agent(build_user_agent())
        .connect_timeout(connect_timeout)
        .timeout(timeout)
        .redirect(redirect_policy)
        .no_proxy();
    if let Some(rt) = read_timeout {
        builder = builder.read_timeout(rt);
    }
    if let Some(proxy) = proxy_url.filter(|s| !s.is_empty()) {
        let reqwest_proxy = reqwest::Proxy::all(proxy).map_err(|e| {
            error!("代理配置失败: {} (代理地址: {})", e, proxy);
            format!(
                "代理配置失败: {}。请检查代理格式是否正确（支持 http:// 或 socks5://）",
                e
            )
        })?;
        builder = builder.proxy(reqwest_proxy);
    }
    builder
        .build()
        .map_err(|e| format!("创建 HTTP 客户端失败: {}", e))
}

/// 流式下载文件（仅放行白名单内的微软 VC++ 运行库 URL，忽略任何自定义镜像参数）。
#[tauri::command]
pub async fn download_file(
    app: tauri::AppHandle,
    url: String,
    save_path: String,
    total_size: Option<u64>,
    proxy_url: Option<String>,
    expected_sha256: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<DownloadResult, String> {
    // 先校验白名单与保存目录边界，防止未授权请求修改全局下载会话或写入 cache 之外的路径
    let validated_url = validate_download_url(&url)?;
    let _ = (custom_mirrors, custom_mirrors_only);
    let cache_root = get_app_data_dir()?.join("cache");
    let validated_save_path = validate_save_path_in_cache(&save_path, &cache_root)?;
    let validated_save_str = validated_save_path
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();

    let normalized_sha256 = expected_sha256
        .map(|hash| {
            if hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err("下载校验值无效".to_string());
            }
            Ok(hash.to_ascii_lowercase())
        })
        .transpose()?;

    let session_id = CURRENT_DOWNLOAD_SESSION.fetch_add(1, Ordering::SeqCst) + 1;
    DOWNLOAD_CANCELLED.store(false, Ordering::SeqCst);

    info!("[下载] 开始下载白名单文件: {}", validated_url.as_str());
    download_file_attempt(
        app,
        validated_url.to_string(),
        validated_save_str,
        total_size,
        proxy_url,
        session_id,
        normalized_sha256,
    )
    .await
}

fn is_download_cancelled(session_id: u64) -> bool {
    DOWNLOAD_CANCELLED.load(Ordering::SeqCst)
        || CURRENT_DOWNLOAD_SESSION.load(Ordering::SeqCst) != session_id
}

async fn download_cancelled(session_id: u64) {
    while !is_download_cancelled(session_id) {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

async fn download_file_attempt(
    app: tauri::AppHandle,
    url: String,
    save_path: String,
    total_size: Option<u64>,
    proxy_url: Option<String>,
    session_id: u64,
    expected_sha256: Option<String>,
) -> Result<DownloadResult, String> {
    use futures_util::StreamExt;
    use std::io::Write;
    use tokio::time::{sleep, Duration};

    let save_path_obj = std::path::Path::new(&save_path);

    if let Some(parent) = save_path_obj.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {}", e))?;
    }

    if let Some(proxy) = proxy_url.as_deref().filter(|s| !s.is_empty()) {
        info!("[下载] 使用代理: {}", proxy);
    } else {
        info!("[下载] 直连（无代理）");
    }
    let client = build_http_client(
        proxy_url.as_deref(),
        std::time::Duration::from_secs(5),
        std::time::Duration::from_secs(1800), // 30 分钟超时，足够下载大文件但防止无限挂起
        Some(std::time::Duration::from_secs(20)),
    )?;

    let response = tokio::select! {
        _ = download_cancelled(session_id) => return Err("下载已取消".into()),
        response = tokio::time::timeout(Duration::from_secs(15), client.get(&url).send()) => {
            response.map_err(|_| "连接线路超时".to_string())?
                .map_err(|e| format!("请求失败: {}", e.without_url()))?
        }
    };

    if !response.status().is_success() {
        return Err(format!("HTTP 错误: {}", response.status()));
    }

    let detected_filename = extract_filename_from_response(&response);
    if let Some(ref name) = detected_filename {
        info!("[下载] 检测到文件名: {}", name);
    }

    let actual_save_path = if let Some(ref filename) = detected_filename {
        if let Some(parent) = save_path_obj.parent() {
            parent.join(filename).to_string_lossy().to_string()
        } else {
            filename.clone()
        }
    } else {
        save_path.clone()
    };

    let actual_save_path_obj = std::path::Path::new(&actual_save_path);

    // 使用包含 session_id 的临时文件名，避免取消后立即重试时新旧任务竞争同一临时文件
    let temp_path = format!("{}.{}.downloading", actual_save_path, session_id);
    let mut temp_guard = TempFileGuard::new(PathBuf::from(&temp_path));

    let content_length = response.content_length();
    let total = total_size.or(content_length).unwrap_or(0);

    // 有界通道将网络读取与磁盘写入解耦：
    // - 下载循环纯异步，不阻塞 runtime，可全速消费 TCP 流
    // - 写入线程用同步 BufWriter，单线程从头跑到尾，避免 tokio::fs 逐次 spawn_blocking 的调度开销
    let (write_tx, write_rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);

    let temp_path_for_writer = temp_path.clone();
    let write_handle = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let file = std::fs::File::create(&temp_path_for_writer)
            .map_err(|e| format!("无法创建文件: {}", e))?;
        let mut writer = std::io::BufWriter::with_capacity(512 * 1024, file);
        let mut write_rx = write_rx;
        while let Some(chunk) = write_rx.blocking_recv() {
            writer
                .write_all(&chunk)
                .map_err(|e| format!("写入文件失败: {}", e))?;
        }
        writer
            .flush()
            .map_err(|e| format!("刷新写入缓冲区失败: {}", e))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|e| format!("同步文件失败: {}", e))?;
        Ok(())
    });

    // 共享下载字节计数，用于独立的进度上报任务（UI 采样允许最终一致，使用 Relaxed 避免热路径全序栅栏）
    let downloaded_shared = Arc::new(AtomicU64::new(0));
    let downloaded_for_emitter = downloaded_shared.clone();

    let app_for_emitter = app.clone();
    let source_name = VCREDIST_ALLOWED_HOST.to_string();
    let source_for_emitter = source_name.clone();
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
    let progress_guard = ProgressEmitterGuard(Some(stop_tx));
    tokio::spawn(async move {
        let mut last_downloaded = 0u64;
        let mut last_instant = tokio::time::Instant::now();
        let mut smoothed_speed: f64 = 0.0;
        const EMA_ALPHA: f64 = 0.3;
        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    break;
                }
                _ = sleep(Duration::from_millis(100)) => {
                    let downloaded = downloaded_for_emitter.load(Ordering::Relaxed);
                    let now = tokio::time::Instant::now();
                    let elapsed = now.duration_since(last_instant);
                    if elapsed.as_millis() == 0 {
                        continue;
                    }

                    let bytes_in_interval = downloaded.saturating_sub(last_downloaded);
                    let instant_speed = if elapsed.as_secs_f64() > 0.0 {
                        bytes_in_interval as f64 / elapsed.as_secs_f64()
                    } else {
                        0.0
                    };

                    smoothed_speed = if smoothed_speed == 0.0 {
                        instant_speed
                    } else {
                        EMA_ALPHA * instant_speed + (1.0 - EMA_ALPHA) * smoothed_speed
                    };

                    let progress = if total > 0 {
                        ((downloaded as f64 / total as f64) * 100.0).min(100.0)
                    } else {
                        0.0
                    };

                    let _ = app_for_emitter.emit(
                        "download-progress",
                        DownloadProgressEvent {
                            session_id,
                            source_name: source_for_emitter.clone(),
                            downloaded_size: downloaded,
                            total_size: total,
                            speed: smoothed_speed as u64,
                            progress,
                        },
                    );

                    last_downloaded = downloaded;
                    last_instant = now;
                }
            }
        }
    });

    let mut stream = response.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut download_err: Option<String> = None;

    loop {
        let next = tokio::select! {
            _ = download_cancelled(session_id) => {
                download_err = Some("下载已取消".into());
                break;
            }
            chunk = stream.next() => chunk
        };
        let Some(chunk) = next else { break };
        if is_download_cancelled(session_id) {
            info!("download_file cancelled (session {})", session_id);
            download_err = Some("下载已取消".to_string());
            break;
        }

        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                download_err = Some(format!("下载数据失败: {}", e.without_url()));
                break;
            }
        };

        let len = chunk.len() as u64;
        if write_tx.send(chunk).await.is_err() {
            download_err = Some("磁盘写入线程异常退出".to_string());
            break;
        }
        downloaded += len;
        downloaded_shared.store(downloaded, Ordering::Relaxed);
    }

    if download_err.is_none() && is_download_cancelled(session_id) {
        info!(
            "download_file cancelled before finalization (session {})",
            session_id
        );
        download_err = Some("下载已取消".to_string());
    }

    drop(write_tx);

    let write_thread_result = write_handle
        .await
        .map_err(|e| format!("写入任务异常: {}", e))?;

    if let Some(err) = download_err {
        if let Err(write_err) = write_thread_result {
            return Err(write_err);
        }
        return Err(err);
    }
    write_thread_result?;

    if total > 0 && downloaded != total {
        return Err(format!("下载大小不符: 预期 {total}，实际 {downloaded}"));
    }
    if let Some(expected_hash) = expected_sha256 {
        let path = temp_path.clone();
        let actual = tokio::task::spawn_blocking(move || -> Result<String, String> {
            use sha2::{Digest, Sha256};
            use std::io::Read;
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("无法创建校验读取: {e}"))?;
            let mut hasher = Sha256::new();
            let mut buffer = vec![0u8; 512 * 1024];
            loop {
                let read = file
                    .read(&mut buffer)
                    .map_err(|e| format!("磁盘读取失败: {e}"))?;
                if read == 0 {
                    break;
                }
                hasher.update(&buffer[..read]);
            }
            Ok(format!("{:x}", hasher.finalize()))
        })
        .await
        .map_err(|e| format!("磁盘校验任务失败: {e}"))??;
        if actual != expected_hash {
            return Err("下载包 SHA-256 不符".into());
        }
        info!("[下载] SHA-256 校验通过");
    }
    if is_download_cancelled(session_id) {
        return Err("下载已取消".into());
    }

    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            session_id,
            source_name,
            downloaded_size: downloaded,
            total_size: if total > 0 { total } else { downloaded },
            speed: 0,
            progress: 100.0,
        },
    );

    if actual_save_path_obj.exists() {
        let _ = move_to_old_folder(actual_save_path_obj);
    }

    tokio::fs::rename(&temp_path, &actual_save_path)
        .await
        .map_err(|e| format!("重命名文件失败: {}", e))?;
    temp_guard.disarm();

    info!(
        "download_file completed: {} bytes -> {} (session {})",
        downloaded, actual_save_path, session_id
    );

    drop(progress_guard);

    Ok(DownloadResult {
        session_id,
        actual_save_path,
        detected_filename,
    })
}

/// 取消下载（仅置位取消标志，由活跃会话的 `TempFileGuard` 负责清理带 `session_id` 的临时文件）
#[tauri::command]
pub fn cancel_download(save_path: String) -> Result<(), String> {
    info!("cancel_download called for: {}", save_path);
    DOWNLOAD_CANCELLED.store(true, Ordering::SeqCst);
    Ok(())
}

/// 从 HTTP 响应中提取文件名（优先 Content-Disposition，其次重定向后最终 URL 路径）
fn extract_filename_from_response(response: &reqwest::Response) -> Option<String> {
    if let Some(cd) = response.headers().get("content-disposition") {
        if let Ok(cd_str) = cd.to_str() {
            if let Some(filename) = parse_content_disposition(cd_str) {
                if let Some(safe) = sanitize_filename(&filename) {
                    return Some(safe);
                }
            }
        }
    }

    let final_url = response.url();
    let path = final_url.path();

    if let Some(last_segment) = path.rsplit('/').next() {
        if !last_segment.is_empty() {
            if let Ok(decoded) = urlencoding::decode(last_segment) {
                let filename = decoded.to_string();
                if filename.contains('.') {
                    if let Some(safe) = sanitize_filename(&filename) {
                        return Some(safe);
                    }
                }
            }
        }
    }

    None
}

/// 清理文件名，防止目录遍历攻击
fn sanitize_filename(filename: &str) -> Option<String> {
    let name = filename
        .rsplit(|c| c == '/' || c == '\\')
        .next()
        .unwrap_or(filename);

    if name.is_empty() || name == "." || name == ".." || name.starts_with("..") {
        return None;
    }

    if !name.contains('.') {
        return None;
    }

    Some(name.to_string())
}

/// 解析 Content-Disposition header 提取文件名（大小写不敏感）
fn parse_content_disposition(header: &str) -> Option<String> {
    let header_lower = header.to_lowercase();

    if let Some(start) = header_lower.find("filename*=") {
        let rest = &header[start + 10..];
        if let Some(quote_pos) = rest.find("''") {
            let encoded = rest[quote_pos + 2..].split(';').next().unwrap_or("").trim();
            if let Ok(decoded) = urlencoding::decode(encoded) {
                let filename = decoded.trim_matches('"').to_string();
                if !filename.is_empty() {
                    return Some(filename);
                }
            }
        }
    }

    let mut search_start = 0;
    while let Some(pos) = header_lower[search_start..].find("filename=") {
        let absolute_pos = search_start + pos;
        if absolute_pos > 0 && header.as_bytes().get(absolute_pos - 1) == Some(&b'*') {
            search_start = absolute_pos + 9;
            continue;
        }

        let rest = &header[absolute_pos + 9..];
        let filename = rest
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"')
            .to_string();
        if !filename.is_empty() {
            return Some(filename);
        }
        break;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::{
        is_allowed_redirect_url, validate_download_url, validate_save_path_in_cache,
        DOWNLOAD_DISABLED_ERROR,
    };

    #[test]
    fn download_url_whitelist_allows_official_vcredist_and_rejects_others() {
        for allowed in [
            "https://aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://aka.ms/vs/17/release/vc_redist.x86.exe",
            "https://aka.ms/vs/17/release/vc_redist.arm64.exe",
        ] {
            assert!(
                validate_download_url(allowed).is_ok(),
                "expected allowed URL: {allowed}"
            );
        }

        for rejected in [
            "https://github.com/MaaPetit/MaaPetit/releases/download/v0.1.8/MaaPetit.zip",
            "https://ghproxy.net/https://aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://aka.ms.evil.example/vs/17/release/vc_redist.x64.exe",
            "http://aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://user@aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://:pass@aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://aka.ms:8443/vs/17/release/vc_redist.x64.exe",
            "https://aka.ms/vs/17/release/vc_redist.x64.exe/../../evil.exe",
            "https://aka.ms/vs/17/release/sub/../vc_redist.x64.exe",
            "https://aka.ms/vs/17/release/vc_redist.%2e%2e/evil.exe",
            "https://aka.ms/vs/17/release/vc_redist.x64.exe%2f..%2fevil.exe",
            "https://aka.ms/vs/17/release/vc_redist.x64.exe\\..\\evil.exe",
            "https://aka.ms/vs/17/release/vc_redist.x64.exe/extra",
            "https://aka.ms/vs/17/release/vc_redist.",
            "https://aka.ms/vs/17/release/vc_redist.x64.exe?next=https://evil.example",
            "https://aka.ms/other/path",
            "not-a-url",
            "",
        ] {
            let err = validate_download_url(rejected).expect_err(&format!(
                "expected rejected URL: {rejected}"
            ));
            assert_eq!(err, DOWNLOAD_DISABLED_ERROR, "URL: {rejected}");
        }
    }

    #[test]
    fn redirect_policy_allows_only_microsoft_https_and_save_path_stays_in_cache() {
        for ok in [
            "https://aka.ms/vs/17/release/vc_redist.x64.exe",
            "https://download.visualstudio.microsoft.com/download/pr/vc_redist.x64.exe",
            "https://download.microsoft.com/download/vc_redist.x64.exe",
            "https://az764295.vo.msecnd.net/vc_redist.x64.exe",
        ] {
            let u = reqwest::Url::parse(ok).unwrap();
            assert!(is_allowed_redirect_url(&u), "expected allowed redirect: {ok}");
        }
        for bad in [
            "http://download.visualstudio.microsoft.com/vc_redist.x64.exe",
            "https://evilmicrosoft.com/vc_redist.x64.exe",
            "https://github.com/architect9331/MaaPetit/releases/latest",
            "https://download.microsoft.com:8443/vc_redist.x64.exe",
            "https://user@download.microsoft.com/vc_redist.x64.exe",
        ] {
            let u = reqwest::Url::parse(bad).unwrap();
            assert!(!is_allowed_redirect_url(&u), "expected blocked redirect: {bad}");
        }

        let base = std::env::temp_dir().join(format!(
            "maapetit_dl_test_{}",
            std::process::id()
        ));
        let cache = base.join("cache");
        let outside = base.join("MaaPetit.exe");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&cache).unwrap();

        let inside = cache.join("vc_redist.x64.exe");
        assert!(validate_save_path_in_cache(&inside.to_string_lossy(), &cache).is_ok());
        assert!(validate_save_path_in_cache(&outside.to_string_lossy(), &cache).is_err());
        let traversal = cache.join("..").join("MaaPetit.exe");
        assert!(validate_save_path_in_cache(&traversal.to_string_lossy(), &cache).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}

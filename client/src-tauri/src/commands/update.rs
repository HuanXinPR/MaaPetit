//! `cache/old` 残留清理辅助模块
//!
//! 自动更新与自替换命令已彻底移除，仅保留启动清理旧缓存目录及下载覆盖旧文件所需的内部工具。

use log::info;

use super::file_ops::get_exe_dir;

/// 递归清理目录内容，逐个删除文件和空目录，返回 (成功数, 失败数)
pub fn cleanup_dir_contents(dir: &std::path::Path) -> (usize, usize) {
    let mut deleted = 0;
    let mut failed = 0;

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let (d, f) = cleanup_dir_contents(&path);
                deleted += d;
                failed += f;
                if std::fs::remove_dir(&path).is_ok() {
                    deleted += 1;
                }
            } else {
                match std::fs::remove_file(&path) {
                    Ok(()) => deleted += 1,
                    Err(_) => failed += 1,
                }
            }
        }
    }

    let _ = std::fs::remove_dir(dir);

    (deleted, failed)
}

/// 将文件或目录移动到程序目录下的 cache/old 文件夹，处理重名冲突（仅供内部复用）
pub(crate) fn move_to_old_folder(source: &std::path::Path) -> Result<(), String> {
    if !source.exists() {
        return Ok(());
    }

    let exe_dir = get_exe_dir()?;
    let old_dir = std::path::Path::new(&exe_dir).join("cache").join("old");

    if old_dir.exists() {
        if std::fs::remove_dir_all(&old_dir).is_err() {
            let (deleted, failed) = cleanup_dir_contents(&old_dir);
            if deleted > 0 || failed > 0 {
                info!(
                    "Cleanup cache/old before move: {} deleted, {} failed",
                    deleted, failed
                );
            }
        }
    }

    std::fs::create_dir_all(&old_dir)
        .map_err(|e| format!("无法创建 old 目录 [{}]: {}", old_dir.display(), e))?;

    let file_name = source
        .file_name()
        .ok_or_else(|| format!("无法获取文件名: {}", source.display()))?;

    let mut dest = old_dir.join(file_name);

    if dest.exists() {
        let base_name = file_name.to_string_lossy();
        for i in 1..=999 {
            let new_name = format!("{}.bak{:03}", base_name, i);
            dest = old_dir.join(&new_name);
            if !dest.exists() {
                break;
            }
        }
    }

    std::fs::rename(source, &dest).map_err(|e| {
        format!(
            "无法移动 [{}] -> [{}]: {}",
            source.display(),
            dest.display(),
            e
        )
    })?;

    info!("Moved to old: {} -> {}", source.display(), dest.display());
    Ok(())
}

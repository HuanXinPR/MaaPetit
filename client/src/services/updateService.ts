// 自动更新机制已移除；此模块仅保留仍被外部复用的版本判定与应用重启辅助函数。

import { loggers } from '@/utils/logger';
import * as semver from 'semver';

const log = loggers.app;

/**
 * 判断是否为非正式调试版本。
 * 非正式版本定义：
 * - 版本号为 "DEBUG_VERSION"
 * - 版本号包含预发布标签，且不是 beta 或 rc（如 v2.0.2-ci.123、v1.0.0-alpha.1）
 */
export function isDebugVersion(version: string | undefined): boolean {
  if (!version) return false;
  if (version === 'DEBUG_VERSION') return true;

  const normalized = version.replace(/^v/i, '');

  // 优先尝试完整解析（保留预发布标签如 -ci.123、-beta.1）
  const parsed = semver.parse(normalized);
  if (parsed) {
    if (parsed.prerelease.length > 0) {
      const RELEASE_CHANNEL_TAGS = ['beta', 'rc'];
      const isReleaseChannel = parsed.prerelease.some(
        (tag) => typeof tag === 'string' && RELEASE_CHANNEL_TAGS.includes(tag),
      );
      return !isReleaseChannel;
    }
    return false;
  }

  return false;
}

/**
 * 重启应用（使用 Tauri 的 relaunch API）。
 */
export async function restartApp(): Promise<void> {
  try {
    const { relaunch } = await import('@tauri-apps/plugin-process');
    await relaunch();
  } catch (error) {
    log.error('重启应用失败:', error);
    throw error;
  }
}

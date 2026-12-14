export const DEFAULT_LOG_RETENTION_DAYS = 7;
export const VALID_LOG_RETENTION_DAYS = [0, 7, 14, 30, 90] as const;

/**
 * 解析并平滑迁移日志保留策略：
 * - 新配置或从未显式设置过的老配置（旧默认 0 / undefined）平滑迁移为默认 7 天；
 * - 曾经手动选过 7/14/30/90 天的老配置直接沿用并标记为已配置；
 * - 只要 `logRetentionConfigured === true`，无论用户选了 0（保留全部）还是任意天数都完全尊重。
 */
export function resolveLogRetentionPolicy(
  days: number | undefined,
  configured: boolean | undefined,
): { logRetentionDays: number; logRetentionConfigured: boolean } {
  const isValid =
    typeof days === 'number' &&
    (VALID_LOG_RETENTION_DAYS as readonly number[]).includes(days);

  if (configured === true) {
    return {
      logRetentionDays: isValid ? days : DEFAULT_LOG_RETENTION_DAYS,
      logRetentionConfigured: true,
    };
  }

  if (isValid && days > 0) {
    return { logRetentionDays: days, logRetentionConfigured: true };
  }

  return {
    logRetentionDays: DEFAULT_LOG_RETENTION_DAYS,
    logRetentionConfigured: true,
  };
}

/** 格式化磁盘字节数为易读字符串（B / KB / MB / GB）。 */
export function formatStorageBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb >= 100 ? 0 : 1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
  const gb = mb / 1024;
  return `${gb.toFixed(2)} GB`;
}

/**
 * 串行批量文件日志写入器。
 *
 * 设计要点：
 * - 单飞（同一时间至多一个 `writeTextFile` 在途）+ 批量合并，降低 IPC / syscall 次数；
 * - 初始化预热队列，初始化完成前产生的日志不会丢失；
 * - 有界队列 + 严重级别优先淘汰，高频日志下保护 warn / error；
 * - 瞬时错误有限指数退避重试，永久错误立即降级为“仅控制台”；
 * - 诊断输出走注入回调（默认模块加载时捕获的原生 `console.warn`），严禁回流日志队列；
 * - `flush()` 带超时保护，退出/重启/导出流程不会被磁盘阻塞。
 *
 * 本模块刻意不导入 `logger.ts` / `loglevel`，避免写入失败时形成递归。
 */

import { formatLocalDateTime } from './logFormatter';

export type FileLogSeverity = 'trace' | 'debug' | 'info' | 'warn' | 'error';
export type FileLoggerState = 'disabled' | 'idle' | 'initializing' | 'ready' | 'degraded';
export type FileLogPhase = 'init' | 'append' | 'flush';
export type WriteErrorKind = 'transient' | 'permanent';

export interface FileLogDiagnostic {
  phase: FileLogPhase;
  kind: WriteErrorKind;
  message: string;
  attempt?: number;
  error: unknown;
}

export interface FileLoggerStatus {
  state: FileLoggerState;
  logsDir: string | null;
  logFileName: string | null;
  queuedCount: number;
  droppedCount: number;
  writtenLines: number;
  writtenBatches: number;
  retryCount: number;
  lastDiagnostic: FileLogDiagnostic | null;
}

export interface FlushFileLogsResult {
  flushed: boolean;
  timedOut: boolean;
  remaining: number;
  state: FileLoggerState;
}

export interface FileLogFsAdapter {
  getDebugDir(): Promise<string>;
  exists(path: string): Promise<boolean>;
  mkdir(path: string, options?: { recursive?: boolean }): Promise<void>;
  readDir(path: string): Promise<Array<{ isFile?: boolean; name?: string }>>;
  writeTextFile(path: string, content: string, options?: { append?: boolean }): Promise<void>;
}

export interface FileLogWriterOptions {
  /** false 时保持 `disabled` 状态，不触碰文件系统（浏览器 / 普通 Node 环境） */
  enabled?: boolean;
  fs?: FileLogFsAdapter;
  flushIntervalMs?: number;
  maxBatchSize?: number;
  maxBatchBytes?: number;
  maxQueueSize?: number;
  maxQueueBytes?: number;
  maxRetries?: number;
  retryBackoffMs?: number[];
  defaultFlushTimeoutMs?: number;
  onDiagnostic?: (diagnostic: FileLogDiagnostic) => void;
}

interface QueueEntry {
  severity: FileLogSeverity;
  line: string;
  bytes: number;
}

interface ResolvedFileLogWriterOptions {
  fs: FileLogFsAdapter | null;
  flushIntervalMs: number;
  maxBatchSize: number;
  maxBatchBytes: number;
  maxQueueSize: number;
  maxQueueBytes: number;
  maxRetries: number;
  retryBackoffMs: number[];
  defaultFlushTimeoutMs: number;
  onDiagnostic: (diagnostic: FileLogDiagnostic) => void;
}

const SEVERITY_WEIGHT: Record<FileLogSeverity, number> = {
  trace: 0,
  debug: 1,
  info: 2,
  warn: 3,
  error: 4,
};

const PERMANENT_ERROR_PATTERNS = [
  'eacces',
  'eperm',
  'erofs',
  'einval',
  'enametoolong',
  'eisdir',
  'enospc',
  'permission denied',
  'access is denied',
  'forbidden path',
  'not allowed',
  'read-only',
  'no space left',
];

const capturedWarn: (...data: unknown[]) => void =
  typeof console !== 'undefined' && typeof console.warn === 'function'
    ? console.warn.bind(console)
    : () => {};

function errorDescription(error: unknown): string {
  const parts: string[] = [];
  try {
    if (error && typeof error === 'object') {
      if ('code' in error && typeof error.code === 'string') parts.push(error.code);
      if ('message' in error && typeof error.message === 'string') parts.push(error.message);
    }
  } catch {
    /* ignore */
  }
  try {
    parts.push(String(error));
  } catch {
    /* ignore */
  }
  return parts.join(' ');
}

/**
 * 分类写入错误：权限 / 只读 / 磁盘满等属于永久错误，重试没有意义。
 * 其余（含未归类的临时异常）按瞬时错误做有限退避重试。
 */
export function classifyWriteError(error: unknown): WriteErrorKind {
  const text = errorDescription(error).toLowerCase();
  return PERMANENT_ERROR_PATTERNS.some((pattern) => text.includes(pattern))
    ? 'permanent'
    : 'transient';
}

function isNotFoundError(error: unknown): boolean {
  return errorDescription(error).toLowerCase().includes('enoent');
}

function errorMessage(error: unknown): string {
  try {
    if (error && typeof error === 'object' && 'message' in error) {
      const message = error.message;
      if (typeof message === 'string' && message) return message;
    }
    return String(error);
  } catch {
    return 'unknown error';
  }
}

function positiveInteger(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? Math.floor(value)
    : fallback;
}

export class FileLogWriter {
  private readonly options: ResolvedFileLogWriterOptions;
  private state: FileLoggerState;
  private logsDir: string | null = null;
  private logFileName: string | null = null;

  private readonly queue: QueueEntry[] = [];
  private queueBytes = 0;
  private droppedCount = 0;
  private pendingDroppedNotice = 0;
  private writtenLines = 0;
  private writtenBatches = 0;
  private retryCount = 0;
  private lastDiagnostic: FileLogDiagnostic | null = null;

  private initPromise: Promise<void> | null = null;
  private activeDrain: Promise<void> | null = null;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private retryResolve: (() => void) | null = null;
  private retryAttempt = 0;
  private inFlightLines = 0;
  private flushWaiters = 0;
  private inDiagnostic = false;

  constructor(options: FileLogWriterOptions = {}) {
    this.options = {
      fs: options.fs ?? null,
      flushIntervalMs: positiveInteger(options.flushIntervalMs, 50),
      maxBatchSize: positiveInteger(options.maxBatchSize, 100),
      maxBatchBytes: positiveInteger(options.maxBatchBytes, 64 * 1024),
      maxQueueSize: positiveInteger(options.maxQueueSize, 1000),
      maxQueueBytes: positiveInteger(options.maxQueueBytes, 2 * 1024 * 1024),
      maxRetries:
        typeof options.maxRetries === 'number' && Number.isFinite(options.maxRetries)
          ? Math.max(0, Math.floor(options.maxRetries))
          : 3,
      retryBackoffMs:
        options.retryBackoffMs && options.retryBackoffMs.length > 0
          ? options.retryBackoffMs
          : [100, 300, 900],
      defaultFlushTimeoutMs: positiveInteger(options.defaultFlushTimeoutMs, 1500),
      onDiagnostic:
        options.onDiagnostic ??
        ((diagnostic) => {
          capturedWarn(
            '[Logger] File log write failed:',
            diagnostic.phase,
            diagnostic.kind,
            diagnostic.message,
            diagnostic.error,
          );
        }),
    };
    this.state = options.enabled === false ? 'disabled' : 'idle';
  }

  canAcceptLogs(): boolean {
    return this.state === 'initializing' || this.state === 'ready';
  }

  /**
   * 启动初始化（幂等）。仅 `idle` 状态生效；`disabled` / 已初始化时直接返回。
   */
  startInit(): Promise<void> {
    if (this.state === 'disabled') return Promise.resolve();
    if (this.initPromise) return this.initPromise;
    if (this.state !== 'idle') return Promise.resolve();

    this.state = 'initializing';
    this.initPromise = this.initialize();
    return this.initPromise;
  }

  enqueue(severity: FileLogSeverity, line: string): void {
    if (this.state !== 'initializing' && this.state !== 'ready') return;

    const entry: QueueEntry = { severity, line, bytes: line.length + 1 };
    const wouldOverflow =
      this.queue.length + 1 > this.options.maxQueueSize ||
      this.queueBytes + entry.bytes > this.options.maxQueueBytes;

    if (wouldOverflow) {
      const lowestExisting = this.lowestQueueWeight();
      if (lowestExisting !== null && lowestExisting > SEVERITY_WEIGHT[severity]) {
        // 队列中全是更高优先级的日志：直接丢弃新日志。
        this.droppedCount += 1;
        this.pendingDroppedNotice += 1;
        return;
      }
    }

    this.queue.push(entry);
    this.queueBytes += entry.bytes;
    this.trimQueue();

    if (this.state === 'ready') this.scheduleDrain();
  }

  getStatus(): FileLoggerStatus {
    return {
      state: this.state,
      logsDir: this.logsDir,
      logFileName: this.logFileName,
      queuedCount: this.queue.length,
      droppedCount: this.droppedCount,
      writtenLines: this.writtenLines,
      writtenBatches: this.writtenBatches,
      retryCount: this.retryCount,
      lastDiagnostic: this.lastDiagnostic,
    };
  }

  /**
   * 立即刷盘，受 `timeoutMs` 保护；任何情况下都不抛错、不挂死退出流程。
   */
  async flush(timeoutMs = this.options.defaultFlushTimeoutMs): Promise<FlushFileLogsResult> {
    this.cancelFlushTimer();

    const initialState = this.state;
    if (
      initialState === 'disabled' ||
      initialState === 'degraded' ||
      initialState === 'idle'
    ) {
      return {
        flushed: this.pendingRemaining() === 0,
        timedOut: false,
        remaining: this.pendingRemaining(),
        state: initialState,
      };
    }

    this.flushWaiters += 1;
    // 退出前不长等退避：立即唤醒在途重试。
    this.cancelRetryWait();

    const work = this.runFlush();
    try {
      return await this.raceFlush(work, timeoutMs);
    } finally {
      this.flushWaiters -= 1;
    }
  }

  /** 队列 + 正在写盘的批次，避免超时结果中 remaining 自相矛盾。 */
  private pendingRemaining(): number {
    return this.queue.length + this.inFlightLines;
  }

  private async initialize(): Promise<void> {
    const fs = this.options.fs;
    if (!fs) {
      this.degrade({
        phase: 'init',
        kind: 'permanent',
        message: 'No filesystem adapter configured',
        error: new Error('missing fs adapter'),
      });
      return;
    }

    try {
      const dir = await fs.getDebugDir();
      if (!(await fs.exists(dir))) {
        await fs.mkdir(dir, { recursive: true });
      }

      const today = formatLocalDateTime(new Date(), 'date');
      let maxIndex = 0;
      try {
        const prefix = `${today}-`;
        for (const entry of await fs.readDir(dir)) {
          if (!entry.isFile) continue;
          const name = entry.name ?? '';
          if (!name.startsWith(prefix) || !name.endsWith('.log')) continue;
          const index = Number.parseInt(name.slice(prefix.length, -'.log'.length), 10);
          if (Number.isFinite(index) && index > maxIndex) maxIndex = index;
        }
      } catch {
        // 扫描失败不应阻塞日志：从当日 1 号文件重新开始。
      }

      this.logsDir = dir;
      this.logFileName = `${today}-${maxIndex + 1}.log`;
      this.state = 'ready';

      if (this.queue.length > 0) void this.drain();
    } catch (error) {
      this.degrade({
        phase: 'init',
        kind: classifyWriteError(error),
        message: `File logger init failed: ${errorMessage(error)}`,
        error,
      });
    }
  }

  private lowestQueueWeight(): number | null {
    if (this.queue.length === 0) return null;
    let lowest = Number.POSITIVE_INFINITY;
    for (const entry of this.queue) {
      const weight = SEVERITY_WEIGHT[entry.severity];
      if (weight < lowest) lowest = weight;
    }
    return lowest;
  }

  /** 超出容量时移除“最低优先级且最早入队”的条目。 */
  private trimQueue(): void {
    // 即使单条日志本身超过字节上限也至少保留它，避免把整队（含刚入队的一条）清空。
    while (
      (this.queue.length > this.options.maxQueueSize ||
        this.queueBytes > this.options.maxQueueBytes) &&
      this.queue.length > 1
    ) {
      let evictIndex = -1;
      let evictWeight = Number.POSITIVE_INFINITY;
      for (let index = 0; index < this.queue.length; index += 1) {
        const weight = SEVERITY_WEIGHT[this.queue[index].severity];
        if (weight < evictWeight) {
          evictWeight = weight;
          evictIndex = index;
        }
      }
      if (evictIndex < 0) break;
      const [removed] = this.queue.splice(evictIndex, 1);
      this.queueBytes -= removed.bytes;
      this.droppedCount += 1;
      this.pendingDroppedNotice += 1;
    }
  }

  private scheduleDrain(): void {
    if (this.state !== 'ready' || this.retryTimer !== null || this.activeDrain) return;
    if (this.queue.length === 0) return;

    const batchFull =
      this.queue.length >= this.options.maxBatchSize ||
      this.queueBytes >= this.options.maxBatchBytes;
    if (batchFull) {
      this.cancelFlushTimer();
      void this.drain();
      return;
    }

    if (this.flushTimer !== null) return;
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      void this.drain();
    }, this.options.flushIntervalMs);
  }

  private cancelFlushTimer(): void {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
  }

  private drain(): Promise<void> {
    if (this.activeDrain) return this.activeDrain;

    const tracked = this.runDrain().finally(() => {
      if (this.activeDrain === tracked) this.activeDrain = null;
      if (this.state === 'ready' && this.queue.length > 0 && this.retryTimer === null) {
        this.scheduleDrain();
      }
    });
    this.activeDrain = tracked;
    return tracked;
  }

  private async runDrain(): Promise<void> {
    const fs = this.options.fs;
    if (!fs) return;

    while (this.state === 'ready' && this.queue.length > 0) {
      if (!this.logsDir || !this.logFileName) break;
      const filePath = `${this.logsDir}/${this.logFileName}`;

      const batch: QueueEntry[] = [];
      let batchBytes = 0;
      while (
        this.queue.length > 0 &&
        batch.length < this.options.maxBatchSize &&
        (batch.length === 0 || batchBytes + this.queue[0].bytes <= this.options.maxBatchBytes)
      ) {
        const entry = this.queue.shift();
        if (!entry) break;
        batch.push(entry);
        batchBytes += entry.bytes;
      }
      if (batch.length === 0) break;

      this.queueBytes -= batchBytes;
      this.inFlightLines += batch.length;

      const dropped = this.pendingDroppedNotice;
      const lines: string[] =
        dropped > 0
          ? [
              `${formatLocalDateTime(new Date())} WARN  [Logger] Dropped ${dropped} log entries due to queue backpressure`,
            ]
          : [];
      for (const entry of batch) lines.push(entry.line);

      let ok = false;
      try {
        ok = await this.writeBatch(filePath, `${lines.join('\n')}\n`);
      } finally {
        this.inFlightLines -= batch.length;
      }
      if (!ok) return;

      this.writtenLines += batch.length;
      this.writtenBatches += 1;
      if (dropped > 0) {
        // 写入期间可能又发生背压丢弃，只冲销本批已报告的数量。
        this.pendingDroppedNotice = Math.max(0, this.pendingDroppedNotice - dropped);
      }
      this.retryAttempt = 0;
    }
  }

  private async writeBatch(filePath: string, payload: string): Promise<boolean> {
    const fs = this.options.fs;
    if (!fs) return false;

    for (;;) {
      try {
        await fs.writeTextFile(filePath, payload, { append: true });
        return true;
      } catch (error) {
        const kind = classifyWriteError(error);
        if (kind === 'transient' && this.retryAttempt < this.options.maxRetries) {
          this.retryAttempt += 1;
          this.retryCount += 1;
          if (isNotFoundError(error) && this.logsDir) {
            try {
              await fs.mkdir(this.logsDir, { recursive: true });
            } catch {
              // 自愈失败也继续按原路径重试，让最终错误如实上报。
            }
          }
          await this.waitRetryDelay(this.retryAttempt);
          if (this.state !== 'ready') return false;
          continue;
        }

        this.degrade({
          phase: this.flushWaiters > 0 ? 'flush' : 'append',
          kind,
          message: `File log write failed: ${errorMessage(error)}`,
          attempt: this.retryAttempt,
          error,
        });
        return false;
      }
    }
  }

  private waitRetryDelay(attempt: number): Promise<void> {
    if (this.flushWaiters > 0) return Promise.resolve();
    this.cancelRetryWait();

    const backoff = this.options.retryBackoffMs;
    const delay = backoff[Math.min(attempt - 1, backoff.length - 1)] ?? 100;
    return new Promise<void>((resolve) => {
      this.retryResolve = () => {
        this.retryResolve = null;
        resolve();
      };
      this.retryTimer = setTimeout(() => {
        this.retryTimer = null;
        const finish = this.retryResolve;
        this.retryResolve = null;
        finish?.();
      }, delay);
    });
  }

  private cancelRetryWait(): void {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    const finish = this.retryResolve;
    this.retryResolve = null;
    finish?.();
  }

  private reportDiagnostic(diagnostic: FileLogDiagnostic): void {
    this.lastDiagnostic = diagnostic;
    if (this.inDiagnostic) return;
    this.inDiagnostic = true;
    try {
      this.options.onDiagnostic(diagnostic);
    } catch {
      // 诊断回调自身异常绝不影响写入流程，更不能递归。
    } finally {
      this.inDiagnostic = false;
    }
  }

  private degrade(diagnostic: FileLogDiagnostic): void {
    // 先完成状态切换与清理，再通知回调：回调里读状态或误入队都不能复活队列。
    this.cancelFlushTimer();
    this.cancelRetryWait();
    this.queue.length = 0;
    this.queueBytes = 0;
    this.pendingDroppedNotice = 0;
    this.retryAttempt = 0;
    this.state = 'degraded';
    this.reportDiagnostic(diagnostic);
  }

  private async runFlush(): Promise<void> {
    if (this.state === 'initializing' && this.initPromise) {
      await this.initPromise;
    }
    if (this.state !== 'ready') return;

    while (this.state === 'ready' && (this.queue.length > 0 || this.activeDrain)) {
      await this.drain();
      if (this.state !== 'ready') return;
      if (this.queue.length === 0) return;
    }
  }

  private raceFlush(work: Promise<void>, timeoutMs: number): Promise<FlushFileLogsResult> {
    const waitMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? Math.floor(timeoutMs) : 0;
    return new Promise<FlushFileLogsResult>((resolve) => {
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | null = null;

      const finish = (result: FlushFileLogsResult) => {
        if (settled) return;
        settled = true;
        if (timer !== null) clearTimeout(timer);
        resolve(result);
      };

      timer = setTimeout(() => {
        finish({
          flushed: this.pendingRemaining() === 0,
          timedOut: true,
          remaining: this.pendingRemaining(),
          state: this.state,
        });
      }, waitMs);

      const settle = () =>
        finish({
          flushed: this.pendingRemaining() === 0,
          timedOut: false,
          remaining: this.pendingRemaining(),
          state: this.state,
        });
      work.then(settle, settle);
    });
  }
}

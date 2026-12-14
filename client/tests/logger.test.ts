import { beforeEach, describe, expect, it, vi } from 'vitest';

import { formatLocalDateTime } from '../src/utils/logFormatter';

const fsMock = vi.hoisted(() => ({
  dir: '/debug',
  files: new Map<string, string>(),
  existing: new Set<string>(),
  writes: 0,
  exists: vi.fn(),
  mkdir: vi.fn(),
  readDir: vi.fn(),
  writeTextFile: vi.fn(),
}));

vi.mock('@tauri-apps/plugin-fs', () => ({
  exists: fsMock.exists,
  mkdir: fsMock.mkdir,
  readDir: fsMock.readDir,
  writeTextFile: fsMock.writeTextFile,
}));

const pathsMock = vi.hoisted(() => ({ tauri: false }));

vi.mock('@/utils/paths', () => ({
  isTauri: () => pathsMock.tauri,
  getDebugDir: async () => fsMock.dir,
}));

function todayFile(index: number): string {
  return `${fsMock.dir}/${formatLocalDateTime(new Date(), 'date')}-${index}.log`;
}

beforeEach(() => {
  vi.resetModules();
  fsMock.files.clear();
  fsMock.existing.clear();
  fsMock.writes = 0;
  pathsMock.tauri = false;
  fsMock.exists.mockReset();
  fsMock.mkdir.mockReset();
  fsMock.readDir.mockReset();
  fsMock.writeTextFile.mockReset();

  fsMock.exists.mockImplementation(async (path: string) => fsMock.existing.has(path));
  fsMock.mkdir.mockImplementation(async (path: string) => {
    fsMock.existing.add(path);
  });
  fsMock.readDir.mockImplementation(async (path: string) =>
    [...fsMock.files.keys()]
      .filter((file) => file.startsWith(`${path}/`))
      .map((file) => ({ isFile: true, name: file.slice(path.length + 1) })),
  );
  fsMock.writeTextFile.mockImplementation(async (path: string, content: string) => {
    fsMock.writes += 1;
    fsMock.files.set(path, (fsMock.files.get(path) ?? '') + content);
  });
});

describe('non-Tauri environment', () => {
  it('logs to the console only and never touches the filesystem', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    const logger = await import('../src/utils/logger');

    logger.loggers.app.info('hello', { nested: true });

    expect(info).toHaveBeenCalledTimes(1);
    expect(info.mock.calls[0][0]).toMatch(/^\[\d{2}:\d{2}:\d{2}\]\[App\]$/);
    expect(info.mock.calls[0][1]).toBe('hello');

    expect(logger.getFileLoggerStatus().state).toBe('disabled');
    expect(logger.getCurrentLogFileName()).toBeNull();
    expect(await logger.flushFileLogs(10)).toEqual({
      flushed: true,
      timedOut: false,
      remaining: 0,
      state: 'disabled',
    });
    expect(fsMock.writeTextFile).not.toHaveBeenCalled();
    expect(fsMock.exists).not.toHaveBeenCalled();
  });
});

describe('Tauri environment', () => {
  it('buffers pre-init logs, keeps the YYYY-MM-DD-<n>.log naming and flushes safely', async () => {
    pathsMock.tauri = true;
    fsMock.existing.add(fsMock.dir);
    fsMock.files.set(todayFile(1), 'old\n');
    fsMock.files.set(todayFile(2), 'old\n');
    vi.spyOn(console, 'log').mockImplementation(() => {});

    const logger = await import('../src/utils/logger');
    const circular: Record<string, unknown> = { name: 'loop' };
    circular.self = circular;

    logger.loggers.app.info('before init', { nested: true });
    logger.loggers.app.error('failed', new Error('kaboom'), circular);
    logger.default.info('root line');

    const result = await logger.flushFileLogs(2000);
    const content = fsMock.files.get(todayFile(3)) ?? '';

    expect(result).toMatchObject({ flushed: true, timedOut: false, remaining: 0 });
    expect(logger.getCurrentLogFileName()).toBe(
      `${formatLocalDateTime(new Date(), 'date')}-3.log`,
    );
    expect(content).toContain('before init');
    expect(content).toContain('Error: kaboom');
    expect(content).toContain('[Circular]');
    expect(content).toContain('root line');
    expect(content).toContain('Session started:');
    expect(logger.getFileLoggerStatus().state).toBe('ready');
    expect(logger.getFileLoggerStatus().writtenLines).toBeGreaterThanOrEqual(4);
    expect(fsMock.writes).toBeGreaterThan(0);
  });

  it('degrades to console-only when a file write fails permanently', async () => {
    pathsMock.tauri = true;
    fsMock.existing.add(fsMock.dir);
    fsMock.writeTextFile.mockRejectedValue(
      Object.assign(new Error('permission denied'), { code: 'EACCES' }),
    );
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

    const logger = await import('../src/utils/logger');
    logger.loggers.app.info('still visible');
    await logger.flushFileLogs(2000);

    expect(logger.getFileLoggerStatus().state).toBe('degraded');
    expect(warn).toHaveBeenCalled();
  });
});

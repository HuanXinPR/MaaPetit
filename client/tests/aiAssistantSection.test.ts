import { describe, expect, it } from 'vitest';

import { buildAiAssistantPaths } from '@/components/settings/AiAssistantSection';

describe('buildAiAssistantPaths (Issue #209)', () => {
  it('generates Windows paths for Windows basePath', () => {
    const res = buildAiAssistantPaths('D:/Apps/MaaPetit/', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)');
    expect(res.isPosix).toBe(false);
    expect(res.python).toBe('D:\\Apps\\MaaPetit\\python\\python.exe');
    expect(res.skillPath).toBe('D:\\Apps\\MaaPetit\\ai\\skills\\maapetit-setup');
  });

  it('generates POSIX paths for Linux basePath', () => {
    const res = buildAiAssistantPaths('/home/user/MaaPetit/', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(res.isPosix).toBe(true);
    expect(res.python).toBe('/home/user/MaaPetit/python/bin/python3');
    expect(res.skillPath).toBe('/home/user/MaaPetit/ai/skills/maapetit-setup');
  });

  it('preserves valid backslashes in POSIX directory names', () => {
    const res = buildAiAssistantPaths('/home/u/Maa\\Petit/', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(res.isPosix).toBe(true);
    expect(res.python).toBe('/home/u/Maa\\Petit/python/bin/python3');
    expect(res.skillPath).toBe('/home/u/Maa\\Petit/ai/skills/maapetit-setup');

    const trailing = buildAiAssistantPaths('/home/u/dir\\', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(trailing.python).toBe('/home/u/dir\\/python/bin/python3');
  });
});

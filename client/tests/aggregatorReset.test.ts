import { afterEach, describe, expect, it, vi } from 'vitest';
import { scheduleResetReload } from '../src/components/aggregator/resetScheduler';
import { aggregatorWindowJitter } from '../src/services/aggregatorService';

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });
describe('F-04 reset jitter uses one precise deadline', () => {
  it.each([0, 0.99999])('keeps random=%s within 3–12s despite asynchronous clearing', async random => {
    vi.useFakeTimers(); vi.setSystemTime(1_000_000);
    vi.stubGlobal('window', { setTimeout, clearTimeout }); vi.spyOn(Math, 'random').mockReturnValue(random);
    const detectedAt = Date.now(), delay = aggregatorWindowJitter();
    let clear!: () => void; const cleared = new Promise<void>(resolve => { clear = resolve; });
    const times: number[] = [];
    scheduleResetReload(detectedAt + delay, cleared, () => times.push(Date.now()));
    await vi.advanceTimersByTimeAsync(250); clear(); await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(delay - 251); expect(times).toEqual([]);
    await vi.advanceTimersByTimeAsync(1); expect(times).toEqual([detectedAt + delay]);
    expect(times[0] - detectedAt).toBeGreaterThanOrEqual(3000); expect(times[0] - detectedAt).toBeLessThanOrEqual(12000);
    await vi.advanceTimersByTimeAsync(15_000); expect(times).toHaveLength(1);
  });
  it('does not add jitter again if clearing finishes after the chosen target', async () => {
    vi.useFakeTimers(); vi.setSystemTime(0); vi.stubGlobal('window', { setTimeout, clearTimeout });
    let clear!: () => void; const cleared = new Promise<void>(resolve => { clear = resolve; });
    const reload = vi.fn(); scheduleResetReload(3000, cleared, reload);
    await vi.advanceTimersByTimeAsync(5000); expect(reload).not.toHaveBeenCalled(); clear(); await vi.advanceTimersByTimeAsync(1);
    expect(reload).toHaveBeenCalledTimes(1); expect(Date.now()).toBeLessThan(12000);
  });
  it.each([false, true])('cancels on unmount, channel change or hidden before/after clear=%s', async alreadyCleared => {
    vi.useFakeTimers(); vi.setSystemTime(0); vi.stubGlobal('window', { setTimeout, clearTimeout });
    let clear!: () => void; const cleared = new Promise<void>(resolve => { clear = resolve; });
    const reload = vi.fn(); const cancel = scheduleResetReload(9000, cleared, reload);
    if (alreadyCleared) { clear(); await vi.advanceTimersByTimeAsync(0); }
    cancel(); clear(); await vi.advanceTimersByTimeAsync(20_000); expect(reload).not.toHaveBeenCalled();
  });
});

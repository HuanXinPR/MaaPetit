/** Keep cache-clear latency and the one-second clock sampler out of the jitter. */
export function scheduleResetReload(targetAt: number, cleared: Promise<unknown>, reload: () => void): () => void {
  let cancelled = false;
  let timeout: number | undefined;
  void cleared.then(() => {
    if (cancelled) return;
    timeout = window.setTimeout(() => { if (!cancelled) reload(); }, Math.max(0, targetAt - Date.now()));
  });
  return () => { cancelled = true; if (timeout !== undefined) window.clearTimeout(timeout); };
}

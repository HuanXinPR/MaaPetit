import { useEffect, useRef, useState } from 'react';

function serializeProgress(progress: unknown): string {
  return JSON.stringify(progress instanceof Set ? [...progress] : progress);
}

export function useSaveWorkbenchProgress<T>(
  key: string,
  progress: T,
  open: boolean,
  serialize: (value: T) => string = serializeProgress,
) {
  const saved = useRef(progress);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!open || Object.is(saved.current, progress)) return;
    try {
      localStorage.setItem(key, serialize(progress));
      saved.current = progress;
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, [key, progress, open, serialize]);

  return failed;
}

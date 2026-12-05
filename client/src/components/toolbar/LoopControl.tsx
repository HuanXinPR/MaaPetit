import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { Repeat, X } from 'lucide-react';
import clsx from 'clsx';
import type { LoopSettings } from '@/types/interface';

const DEFAULT_LOOP_SETTINGS: LoopSettings = {
  enabled: false,
  count: 0,
  intervalSecs: 0,
  stopOnError: false,
};

interface LoopControlProps {
  settings?: LoopSettings;
  isRunning: boolean;
  runtimeLoop?: { loopCount: number; maxLoops: number | null };
  showPanel: boolean;
  onTogglePanel: () => void;
  onClosePanel: () => void;
  onChange: (next: LoopSettings) => void;
}

/**
 * Toolbar 右侧「循环执行」按钮、运行中轮次徽标与弹出设置面板。
 */
export function LoopControl({
  settings,
  isRunning,
  runtimeLoop,
  showPanel,
  onTogglePanel,
  onClosePanel,
  onChange,
}: LoopControlProps) {
  const { t } = useTranslation();
  const containerRef = useRef<HTMLDivElement>(null);
  const current: LoopSettings = {
    ...DEFAULT_LOOP_SETTINGS,
    ...settings,
  };

  useEffect(() => {
    if (!showPanel) return;
    const handlePointerDown = (evt: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(evt.target as Node)) {
        onClosePanel();
      }
    };
    const handleKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === 'Escape') onClosePanel();
    };
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [showPanel, onClosePanel]);

  const showRunningBadge =
    isRunning &&
    ((runtimeLoop?.maxLoops !== null && runtimeLoop?.maxLoops !== undefined) ||
      (runtimeLoop?.loopCount ?? 0) > 1 ||
      current.enabled);
  const displayRound = Math.max(1, runtimeLoop?.loopCount ?? 1);
  const displayMax =
    runtimeLoop?.maxLoops !== undefined && runtimeLoop?.maxLoops !== null
      ? runtimeLoop.maxLoops
      : current.enabled
        ? current.count
        : null;
  const maxLabel = displayMax === 0 ? '∞' : displayMax ? String(displayMax) : '∞';

  const badgeText = current.count === 0 ? '∞' : t('loop.timesShort', { count: current.count });

  const update = (patch: Partial<LoopSettings>) => {
    const merged: LoopSettings = { ...current, ...patch };
    onChange({
      enabled: Boolean(merged.enabled),
      count: Math.max(0, Math.min(999, Math.trunc(merged.count || 0))),
      intervalSecs: Math.max(0, Math.min(86400, Math.trunc(merged.intervalSecs || 0))),
      stopOnError: Boolean(merged.stopOnError),
    });
  };

  return (
    <div ref={containerRef} className="relative flex items-center gap-1.5">
      {showRunningBadge && (
        <span
          className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-accent/15 text-accent text-xs font-medium tabular-nums whitespace-nowrap"
          title={t('loop.title')}
        >
          <Repeat className="w-3 h-3 animate-spin" style={{ animationDuration: '4s' }} />
          {t('loop.runningBadge', { current: displayRound, total: maxLabel })}
        </span>
      )}

      <button
        type="button"
        onClick={onTogglePanel}
        className={clsx(
          'flex items-center gap-1.5 px-3 py-2 rounded-lg text-sm transition-colors relative',
          showPanel
            ? 'bg-accent text-on-accent'
            : current.enabled
              ? 'bg-accent/12 text-accent hover:bg-accent/20'
              : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
        )}
        title={t('loop.title')}
      >
        <Repeat className="w-4 h-4" />
        <span className="hidden sm:inline">{t('loop.button')}</span>
        {current.enabled && !showPanel && (
          <span className="absolute -top-1 -right-1 min-w-[18px] h-[18px] px-1 flex items-center justify-center bg-accent text-on-accent text-[10px] font-semibold rounded-full tabular-nums">
            {badgeText}
          </span>
        )}
      </button>

      {showPanel && (
        <div
          className={clsx(
            'absolute bottom-full right-0 mb-2 z-50 w-72 max-w-[calc(100vw-2rem)]',
            'rounded-xl border border-border bg-bg-secondary shadow-xl p-3.5 space-y-3 text-xs',
          )}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-sm font-semibold text-text-primary">
              <Repeat className="w-4 h-4 text-accent" />
              <span>{t('loop.title')}</span>
            </div>
            <button
              type="button"
              onClick={onClosePanel}
              className="p-1 rounded-lg text-text-muted hover:bg-bg-hover hover:text-text-primary"
              aria-label={t('common.close')}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* 启用开关 */}
          <label className="flex items-center justify-between gap-2 py-1 cursor-pointer">
            <span className="text-text-primary font-medium">{t('loop.enableLabel')}</span>
            <input
              type="checkbox"
              disabled={isRunning}
              checked={current.enabled}
              onChange={(e) => update({ enabled: e.target.checked })}
              className="w-4 h-4 rounded accent-accent cursor-pointer disabled:cursor-not-allowed"
            />
          </label>

          {/* 循环次数：无限 / 指定轮数 */}
          <div className={clsx('space-y-1.5', !current.enabled && 'opacity-55')}>
            <span className="block text-text-secondary font-medium">{t('loop.countLabel')}</span>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={isRunning || !current.enabled}
                onClick={() => update({ count: 0 })}
                className={clsx(
                  'px-2.5 py-1.5 rounded-lg border transition-colors disabled:cursor-not-allowed',
                  current.count === 0
                    ? 'bg-accent/15 border-accent text-accent font-medium'
                    : 'bg-bg-primary border-border text-text-secondary hover:bg-bg-hover',
                )}
              >
                {t('loop.infinite')}
              </button>
              <button
                type="button"
                disabled={isRunning || !current.enabled}
                onClick={() => update({ count: current.count > 0 ? current.count : 3 })}
                className={clsx(
                  'px-2.5 py-1.5 rounded-lg border transition-colors disabled:cursor-not-allowed',
                  current.count > 0
                    ? 'bg-accent/15 border-accent text-accent font-medium'
                    : 'bg-bg-primary border-border text-text-secondary hover:bg-bg-hover',
                )}
              >
                {t('loop.fixedCount')}
              </button>
            </div>
            {current.count > 0 && (
              <input
                type="number"
                min={1}
                max={999}
                step={1}
                disabled={isRunning || !current.enabled}
                value={current.count}
                onChange={(e) => {
                  const parsed = Number.parseInt(e.target.value, 10);
                  update({ count: Number.isFinite(parsed) ? Math.max(1, Math.min(999, parsed)) : 1 });
                }}
                className="w-full px-2.5 py-1.5 rounded-lg bg-bg-primary border border-border text-text-primary tabular-nums focus:outline-none focus:border-accent disabled:cursor-not-allowed"
              />
            )}
          </div>

          {/* 轮间间隔（秒） */}
          <label className={clsx('flex flex-col gap-1', !current.enabled && 'opacity-55')}>
            <span className="text-text-secondary font-medium">{t('loop.intervalLabel')}</span>
            <input
              type="number"
              min={0}
              max={86400}
              step={1}
              disabled={isRunning || !current.enabled}
              value={current.intervalSecs}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                update({
                  intervalSecs: Number.isFinite(parsed)
                    ? Math.max(0, Math.min(86400, parsed))
                    : 0,
                });
              }}
              className="w-full px-2.5 py-1.5 rounded-lg bg-bg-primary border border-border text-text-primary tabular-nums focus:outline-none focus:border-accent disabled:cursor-not-allowed"
            />
          </label>

          {/* 遇错停止 */}
          <label
            className={clsx(
              'flex items-center justify-between gap-2 py-1 cursor-pointer',
              !current.enabled && 'opacity-55',
            )}
          >
            <span className="text-text-secondary">{t('loop.stopOnErrorLabel')}</span>
            <input
              type="checkbox"
              disabled={isRunning || !current.enabled}
              checked={current.stopOnError}
              onChange={(e) => update({ stopOnError: e.target.checked })}
              className="w-4 h-4 rounded accent-accent cursor-pointer disabled:cursor-not-allowed"
            />
          </label>

          {isRunning && (
            <p className="text-[11px] text-text-muted">{t('loop.runningReadonlyHint')}</p>
          )}
        </div>
      )}
    </div>
  );
}

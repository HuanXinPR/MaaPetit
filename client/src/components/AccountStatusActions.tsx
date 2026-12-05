import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import clsx from 'clsx';
import {
  Bug,
  ChefHat,
  ChevronDown,
  ChevronsUp,
  Clock,
  CookingPot,
  Fish,
  Flower2,
  Hand,
  MessageSquareMore,
  Music,
  Shell,
  SlidersHorizontal,
  Sparkles,
  Sprout,
  Store,
  Utensils,
  X,
  type LucideIcon,
} from 'lucide-react';
import {
  cropMarketWindowInfo,
  nextDailyResetCountdown,
  petitServerDayKey,
} from '@/stores/accountStateStore';
import { useAppStore } from '@/stores/appStore';
import {
  explorationStatusLabels,
  setExplorationEnabled,
  useExplorationStore,
} from '@/services/explorationService';
import { explorationFeatures, type ExplorationFeature } from '@/types/exploration';
import { isTauri } from '@/utils/paths';
import type { FlowerColorId, FlowerFamilyId } from '@/utils/flowerHybrid';
import { CookingWorkbenchModal } from './CookingWorkbenchModal';
import { CropWorkbenchModal, type CropWorkbenchTab } from './CropWorkbenchModal';
import { FlowerWorkbenchModal } from './FlowerWorkbenchModal';
import { SwitchTrack } from './ui/SwitchTrack';

export interface AccountStatusActionsProps {
  compact?: boolean;
}

interface AssistItemMeta {
  key: ExplorationFeature;
  label: string;
  shortLabel: string;
  hint: string;
  icon: LucideIcon;
}

const ASSIST_ITEMS: readonly AssistItemMeta[] = [
  {
    key: 'AssistDialogue',
    label: '自动对话',
    shortLabel: '对话',
    hint: '对白中自动加速推进，按设置处理选项',
    icon: MessageSquareMore,
  },
  {
    key: 'AssistPickup',
    label: '自动拾取',
    shortLabel: '拾取',
    hint: '识别「[F] 拾取 / 采集 / 收获」自动按 F，不误触 NPC',
    icon: Hand,
  },
  {
    key: 'AssistFishing',
    label: '自动提竿',
    shortLabel: '提竿',
    hint: '手动抛竿后咬钩自动收线，支持后台与红线防断线',
    icon: Fish,
  },
  {
    key: 'AssistAutoEat',
    label: '自动吃食物',
    shortLabel: '吃食',
    hint: '饥饿值为 0 且已配食物时自动按 Z，空槽位自动跳过',
    icon: Utensils,
  },
  {
    key: 'AssistAutoJump',
    label: '自动跳跃',
    shortLabel: '跳跃',
    hint: '遇到右侧黄色跳跃提示自动按空格翻越障碍',
    icon: ChevronsUp,
  },
  {
    key: 'AssistAutoCatch',
    label: '自动赶海',
    shortLabel: '赶海',
    hint: '手持赶海钳且出现黄色捕捉提示时自动按左键',
    icon: Shell,
  },
  {
    key: 'AssistAutoBug',
    label: '自动捕虫',
    shortLabel: '捕虫',
    hint: '手持捕虫网且出现黄色蝴蝶提示时自动按左键',
    icon: Bug,
  },
  {
    key: 'AssistRhythm',
    label: '自动节奏挑战',
    shortLabel: '节奏',
    hint: '阿莱舞台节奏挑战中纯视觉识别动作并按拍回放 A/W/D',
    icon: Music,
  },
  {
    key: 'AssistCooking',
    label: '辅助做菜',
    shortLabel: '做菜',
    hint: '做菜时自动按 Esc 跳过过场并关闭获得物品页，不抢鼠标',
    icon: CookingPot,
  },
];

export function AccountStatusActions({ compact = false }: AccountStatusActionsProps) {
  const rawDialogueHotkey = useAppStore((state) => state.hotkeys?.toggleDialogue || 'F9');
  const explorationSettings = useAppStore((state) => state.explorationSettings);
  const dialogueHotkey =
    rawDialogueHotkey === 'MouseX1'
      ? '侧键1'
      : rawDialogueHotkey === 'MouseX2'
        ? '侧键2'
        : rawDialogueHotkey === 'MouseMiddle'
          ? '中键'
          : rawDialogueHotkey;
  const { enabled: assistEnabled, status: assistStatus, error: assistError } = useExplorationStore();
  const [now, setNow] = useState(() => Date.now());
  const [menuOpen, setMenuOpen] = useState(false);
  const [flowerOpen, setFlowerOpen] = useState(false);
  const [flowerJumpTarget, setFlowerJumpTarget] = useState<{
    family: FlowerFamilyId;
    color: FlowerColorId;
  } | null>(null);
  const [cropOpen, setCropOpen] = useState(false);
  const [cropInitialTab, setCropInitialTab] = useState<CropWorkbenchTab>('radiant');
  const [cookingOpen, setCookingOpen] = useState(false);

  const openCropWorkbench = (tab: CropWorkbenchTab = 'radiant') => {
    setCropInitialTab(tab);
    setCropOpen(true);
  };

  const handleJumpToFlower = (family: FlowerFamilyId, color: FlowerColorId) => {
    setCropOpen(false);
    setFlowerJumpTarget({ family, color });
    setFlowerOpen(true);
  };
  const [compactPopoverPos, setCompactPopoverPos] = useState<{ top: number; right: number } | null>(null);
  const configBtnRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(timer);
  }, []);

  // 紧凑模式二级浮层点击外部或 Esc 关闭
  useEffect(() => {
    if (!compact || !menuOpen) return;
    const onMouseDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (
        popoverRef.current?.contains(target) ||
        configBtnRef.current?.contains(target)
      ) {
        return;
      }
      setMenuOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenuOpen(false);
    };
    document.addEventListener('mousedown', onMouseDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onMouseDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [compact, menuOpen]);

  const dayKey = petitServerDayKey(now);
  const resetCountdown = nextDailyResetCountdown(now);
  const market = cropMarketWindowInfo(now);

  const enabledItems = useMemo(
    () => ASSIST_ITEMS.filter((item) => !!explorationSettings[item.key]),
    [explorationSettings],
  );
  const selectedCount = enabledItems.length;
  const totalCount = ASSIST_ITEMS.length;

  const openCompactMenu = () => {
    if (menuOpen) {
      setMenuOpen(false);
      return;
    }
    const rect = configBtnRef.current?.getBoundingClientRect();
    if (rect) {
      setCompactPopoverPos({
        top: rect.bottom + 6,
        right: Math.max(8, window.innerWidth - rect.right),
      });
    }
    setMenuOpen(true);
  };

  // 总开关：一键启停所有已勾选的常驻辅助项（保留子项配置）
  const handleToggleMaster = (next: boolean) => {
    if (!next) {
      setExplorationEnabled(false);
      return;
    }
    const store = useAppStore.getState();
    const hasAny = explorationFeatures.some(({ key }) => !!store.explorationSettings[key]);
    if (!hasAny) {
      // 未勾选任何项目时展开二级菜单引导勾选
      if (compact) {
        openCompactMenu();
      } else {
        setMenuOpen(true);
      }
      return;
    }
    setExplorationEnabled(true);
  };

  // 二级菜单子项开关：仅维护配置；若总开关已开，则实时生效，全部取消时自动关总开关
  const handleToggleFeature = (feature: ExplorationFeature, next: boolean) => {
    const store = useAppStore.getState();
    store.setExplorationFeature(feature, next);
    if (!next && useExplorationStore.getState().enabled) {
      const stillAny = explorationFeatures.some(
        ({ key }) => key !== feature && !!store.explorationSettings[key],
      );
      if (!stillAny) {
        setExplorationEnabled(false);
      }
    }
  };

  const renderFeatureChecklist = () => (
    <div className="space-y-1">
      {ASSIST_ITEMS.map((item) => {
        const Icon = item.icon;
        const checked = !!explorationSettings[item.key];
        const isLive = assistEnabled && checked;
        return (
          <label
            key={item.key}
            title={item.hint}
            className={clsx(
              'flex cursor-pointer items-center justify-between gap-2 rounded-md border px-2 py-1.5 transition-colors',
              checked
                ? isLive && assistStatus === 'error'
                  ? 'border-warning/40 bg-warning/10'
                  : 'border-accent/35 bg-accent/8'
                : 'border-transparent bg-bg-primary/60 hover:bg-bg-hover/70',
            )}
          >
            <div className="min-w-0 flex items-center gap-2">
              <Icon
                className={clsx(
                  'h-3.5 w-3.5 shrink-0',
                  checked
                    ? isLive && assistStatus === 'error'
                      ? 'text-warning'
                      : 'text-accent'
                    : 'text-text-muted',
                )}
              />
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="text-[13px] font-medium text-text-primary">{item.label}</span>
                </div>
                <p className="truncate text-xs text-text-muted">{item.hint}</p>
              </div>
            </div>
            <input
              type="checkbox"
              role="switch"
              className="peer sr-only"
              checked={checked}
              onChange={(event) => handleToggleFeature(item.key, event.target.checked)}
            />
            <SwitchTrack checked={checked} />
          </label>
        );
      })}
    </div>
  );

  if (compact) {
    return (
      <div className="flex items-center gap-1.5 px-1">
        <span
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs text-text-secondary tabular-nums"
          title={`游戏日 ${dayKey}（06:00 重置），距下次日切 ${resetCountdown}`}
        >
          <Clock className="h-3.5 w-3.5 text-accent" />
          日切 {resetCountdown}
        </span>
        <button
          type="button"
          onClick={() => {
            setFlowerJumpTarget(null);
            setFlowerOpen(true);
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title="打开花朵杂交工作台：全花系多代配方反查、空间+数量双约束排阵与收集进度"
        >
          <Flower2 className="h-3.5 w-3.5 text-accent" />
          花朵工作台
        </button>
        <button
          type="button"
          onClick={() => openCropWorkbench('radiant')}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title="打开农作物与堆肥工作台：68 种焕彩果王诱变速查、肥料桶 N-P-K 精准配比、格连菜市收益与 153 种作物图鉴"
        >
          <Sprout className="h-3.5 w-3.5 text-accent" />
          作物/堆肥
        </button>
        <button
          type="button"
          onClick={() => setCookingOpen(true)}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title="打开料理食谱工作台：全 165 道料理体力与 Buff 速查、手头食材反查与图鉴收集进度"
        >
          <ChefHat className="h-3.5 w-3.5 text-accent" />
          料理工作台
        </button>
        {isTauri() && (
          <>
            <button
              type="button"
              onClick={() => handleToggleMaster(!assistEnabled)}
              className={clsx(
                'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors',
                assistEnabled
                  ? assistStatus === 'error'
                    ? 'border-warning/50 bg-warning/15 text-warning hover:bg-warning/25'
                    : 'border-accent/50 bg-accent/15 text-accent hover:bg-accent/25'
                  : 'border-border bg-bg-secondary text-text-primary hover:bg-bg-hover',
              )}
              title={
                assistError ||
                (selectedCount > 0
                  ? `常驻辅助（${explorationStatusLabels[assistStatus]}，快捷键 ${dialogueHotkey}）：${enabledItems.map((i) => i.label).join('、')}`
                  : `常驻辅助（快捷键 ${dialogueHotkey}，点击右侧配置按钮勾选需要启用的功能）`)
              }
            >
              <Sparkles className="h-3.5 w-3.5" />
              {assistEnabled
                ? `常驻辅助·开 (${selectedCount})`
                : selectedCount > 0
                  ? `常驻辅助 (${selectedCount})`
                  : '常驻辅助'}
            </button>
            <button
              ref={configBtnRef}
              type="button"
              onClick={openCompactMenu}
              className={clsx(
                'inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs font-medium transition-colors',
                menuOpen
                  ? 'border-accent/50 bg-accent/15 text-accent'
                  : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
              )}
              title="配置常驻辅助启用项"
              aria-expanded={menuOpen}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
            </button>
            {menuOpen &&
              compactPopoverPos &&
              createPortal(
                <div
                  ref={popoverRef}
                  style={{ top: compactPopoverPos.top, right: compactPopoverPos.right }}
                  className="fixed z-[120] w-80 max-h-[calc(100vh-80px)] overflow-y-auto rounded-xl border border-border bg-bg-secondary p-3.5 shadow-lg space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <SlidersHorizontal className="h-4 w-4 text-accent" />
                      <span className="text-[13px] font-semibold text-text-primary">
                        常驻辅助配置（{selectedCount}/{totalCount}）
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setMenuOpen(false)}
                      className="rounded p-1 text-text-muted hover:bg-bg-hover hover:text-text-primary"
                      aria-label="关闭配置"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                  {renderFeatureChecklist()}
                  <p className="text-xs text-text-muted">
                    勾选后自动保存配置，点击总开关一键启停所选项。
                  </p>
                </div>,
                document.body,
              )}
          </>
        )}
        <FlowerWorkbenchModal
          open={flowerOpen}
          onClose={() => setFlowerOpen(false)}
          initialTarget={flowerJumpTarget}
        />
        <CropWorkbenchModal
          open={cropOpen}
          onClose={() => setCropOpen(false)}
          initialTab={cropInitialTab}
          onJumpToFlower={handleJumpToFlower}
        />
        <CookingWorkbenchModal open={cookingOpen} onClose={() => setCookingOpen(false)} />
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-border bg-bg-secondary p-3.5 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-[13px] font-semibold text-text-primary">星布谷地 · 快捷辅助</span>
            <span className="rounded bg-accent/12 px-1.5 py-0.5 text-xs font-medium text-accent tabular-nums">
              {dayKey}
            </span>
          </div>
          <p className="mt-1 text-xs text-text-secondary tabular-nums">
            距下次 06:00 日切 {resetCountdown}
          </p>
        </div>
      </div>

      <button
        type="button"
        onClick={() => openCropWorkbench('market')}
        className="flex w-full flex-wrap items-center justify-between gap-x-2 gap-y-1 rounded-lg border border-border/60 bg-bg-primary/60 px-3 py-2 text-left text-xs transition-colors hover:border-accent/45 hover:bg-accent/10 group"
        title="点击打开格连菜市行情与出货收益计算器"
      >
        <span className="inline-flex items-center gap-1.5 text-text-secondary">
          <Store className="h-4 w-4 text-accent shrink-0" />
          <span className="text-[13px] font-semibold text-text-primary group-hover:text-accent transition-colors">
            格连菜市
          </span>
          <span className="rounded bg-bg-tertiary px-1.5 py-0.5 text-xs font-medium text-text-primary">
            {market.label}
          </span>
        </span>
        <span className="text-xs text-text-secondary tabular-nums">
          距 {market.nextLabel} {market.countdown}
        </span>
      </button>

      <button
        type="button"
        onClick={() => {
          setFlowerJumpTarget(null);
          setFlowerOpen(true);
        }}
        className="flex w-full items-center justify-between gap-2 rounded-lg border border-border/60 bg-bg-primary/60 px-3 py-2.5 text-left transition-colors hover:border-accent/45 hover:bg-accent/10 group"
        title="打开花朵杂交工作台：全花系多代配方反查、空间+数量双约束排阵与收集进度"
      >
        <span className="inline-flex items-center gap-2 min-w-0">
          <Flower2 className="h-4 w-4 shrink-0 text-accent" />
          <span className="truncate text-[13px] font-semibold text-text-primary group-hover:text-accent transition-colors">
            花朵杂交工作台
          </span>
        </span>
        <span className="shrink-0 text-xs text-text-secondary group-hover:text-accent transition-colors">
          配方 · 双约束 · 收集
        </span>
      </button>

      <button
        type="button"
        onClick={() => openCropWorkbench('radiant')}
        className="flex w-full items-center justify-between gap-2 rounded-lg border border-border/60 bg-bg-primary/60 px-3 py-2.5 text-left transition-colors hover:border-accent/45 hover:bg-accent/10 group"
        title="打开农作物与堆肥工作台：68 种焕彩果王诱变速查、肥料桶 N-P-K 精准配比、格连菜市收益与 153 种作物图鉴"
      >
        <span className="inline-flex items-center gap-2 min-w-0">
          <Sprout className="h-4 w-4 shrink-0 text-accent" />
          <span className="truncate text-[13px] font-semibold text-text-primary group-hover:text-accent transition-colors">
            农作物与堆肥工作台
          </span>
        </span>
        <span className="shrink-0 text-xs text-text-secondary group-hover:text-accent transition-colors">
          焕彩 · 配肥 · 菜市
        </span>
      </button>

      <button
        type="button"
        onClick={() => setCookingOpen(true)}
        className="flex w-full items-center justify-between gap-2 rounded-lg border border-border/60 bg-bg-primary/60 px-3 py-2.5 text-left transition-colors hover:border-accent/45 hover:bg-accent/10 group"
        title="打开料理食谱工作台：全 165 道料理体力与 Buff 速查、手头食材反查与图鉴收集进度"
      >
        <span className="inline-flex items-center gap-2 min-w-0">
          <ChefHat className="h-4 w-4 shrink-0 text-accent" />
          <span className="truncate text-[13px] font-semibold text-text-primary group-hover:text-accent transition-colors">
            料理食谱工作台
          </span>
        </span>
        <span className="shrink-0 text-xs text-text-secondary group-hover:text-accent transition-colors">
          食谱 · 反查 · 图鉴
        </span>
      </button>

      {isTauri() && (
        <div
          className={clsx(
            'rounded-lg border transition-colors',
            assistEnabled
              ? assistStatus === 'error'
                ? 'border-warning/50 bg-warning/10'
                : 'border-accent/40 bg-accent/8'
              : 'border-border bg-bg-primary',
          )}
        >
          {/* 统一总开关行 */}
          <label
            className="flex cursor-pointer items-center justify-between gap-2 px-3 py-2.5"
            title={
              assistError ||
              '一键启停所有已勾选的常驻辅助功能，点击下方「配置项」展开二级菜单勾选子项'
            }
          >
            <div className="min-w-0 flex items-center gap-2">
              <Sparkles
                className={clsx(
                  'h-4 w-4 shrink-0',
                  assistEnabled
                    ? assistStatus === 'error'
                      ? 'text-warning'
                      : 'text-accent'
                    : 'text-text-secondary',
                )}
              />
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[13px] font-semibold text-text-primary">常驻辅助</span>
                  <span className="rounded bg-bg-tertiary px-1.5 py-0.5 text-xs font-mono text-text-secondary">
                    {dialogueHotkey}
                  </span>
                  {assistEnabled && (
                    <span
                      className={clsx(
                        'rounded px-1.5 py-0.5 text-xs font-medium',
                        assistStatus === 'running'
                          ? 'bg-accent/15 text-accent'
                          : assistStatus === 'error'
                            ? 'bg-warning/15 text-warning'
                            : 'bg-bg-secondary text-text-muted',
                      )}
                    >
                      {explorationStatusLabels[assistStatus]}
                    </span>
                  )}
                </div>
                <p className="mt-0.5 truncate text-xs text-text-muted">
                  {assistError ||
                    (selectedCount > 0
                      ? `已选 ${selectedCount}/${totalCount} 项，总开关一键启停`
                      : '尚未勾选子项，请先在下方配置')}
                </p>
              </div>
            </div>
            <input
              type="checkbox"
              role="switch"
              className="peer sr-only"
              checked={assistEnabled}
              onChange={(event) => handleToggleMaster(event.target.checked)}
            />
            <SwitchTrack checked={assistEnabled} />
          </label>

          {/* 已选功能摘要 + 二级菜单展开栏 */}
          <button
            type="button"
            onClick={() => setMenuOpen((prev) => !prev)}
            className="flex w-full items-center justify-between gap-2 border-t border-border/60 px-3 py-2 text-left transition-colors hover:bg-bg-hover/50"
            aria-expanded={menuOpen}
          >
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              {selectedCount > 0 ? (
                enabledItems.map((item) => (
                  <span
                    key={item.key}
                    className={clsx(
                      'inline-flex items-center rounded px-2 py-0.5 text-xs font-medium',
                      assistEnabled
                        ? 'bg-accent/15 text-accent'
                        : 'bg-bg-tertiary text-text-secondary',
                    )}
                  >
                    {item.shortLabel}
                  </span>
                ))
              ) : (
                <span className="text-xs text-text-muted">点击配置常驻功能项</span>
              )}
            </div>
            <span className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-text-secondary">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>{menuOpen ? '收起' : '配置'}</span>
              <ChevronDown
                className={clsx('h-3.5 w-3.5 transition-transform', menuOpen && 'rotate-180')}
              />
            </span>
          </button>

          {/* 二级配置菜单（默认折叠，展开后勾选各项） */}
          {menuOpen && (
            <div className="border-t border-border/60 bg-bg-secondary/70 p-2.5 space-y-2 rounded-b-lg">
              {renderFeatureChecklist()}
              <p className="px-1 text-xs text-text-muted">
                勾选即时保存；常驻总开关开启时实时生效，关闭后保留所选配置。
              </p>
            </div>
          )}
        </div>
      )}

      <FlowerWorkbenchModal
        open={flowerOpen}
        onClose={() => setFlowerOpen(false)}
        initialTarget={flowerJumpTarget}
      />
      <CropWorkbenchModal
        open={cropOpen}
        onClose={() => setCropOpen(false)}
        initialTab={cropInitialTab}
        onJumpToFlower={handleJumpToFlower}
      />
      <CookingWorkbenchModal open={cookingOpen} onClose={() => setCookingOpen(false)} />
    </div>
  );
}

import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import clsx from 'clsx';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Check,
  Droplets,
  Eraser,
  Flower2,
  Grid3X3,
  RotateCcw,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import {
  COLOR_SWATCHES,
  FLOWER_CATEGORIES,
  FLOWER_FAMILIES,
  WATER_BONUS_INFO,
  buildBreedingTree,
  evaluateGarden,
  flowerKey,
  generateOptimalLayout,
  getAllBaseFlowerKeys,
  getColorName,
  getFamilyColorTiers,
  getFamilyDef,
  getFamilyRecipes,
  getFlowerDisplayName,
  getNextUnlockableRecipes,
  type BreedingTreeNode,
  type FlowerCategoryId,
  type FlowerColorId,
  type FlowerFamilyId,
  type FlowerPlantCell,
  type FlowerRecipe,
} from '@/utils/flowerHybrid';

const OWNED_STORAGE_KEY = 'maapetit-flower-owned-v1';
const GARDEN_SIZE_PRESETS = [
  { rows: 3, cols: 3, label: '3×3' },
  { rows: 5, cols: 5, label: '5×5' },
  { rows: 6, cols: 6, label: '6×6' },
  { rows: 7, cols: 7, label: '7×7' },
] as const;

type WorkbenchTab = 'recipes' | 'simulator' | 'collection';

interface FlowerWorkbenchModalProps {
  open: boolean;
  onClose: () => void;
}

function loadOwnedSet(): Set<string> {
  try {
    const raw = localStorage.getItem(OWNED_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return new Set(parsed.filter((item): item is string => typeof item === 'string'));
      }
    }
  } catch {
    // 忽略损坏的本地存储
  }
  return new Set(getAllBaseFlowerKeys());
}

function ColorChip({
  family,
  color,
  size = 'md',
  showFamily = false,
}: {
  family: FlowerFamilyId;
  color: FlowerColorId;
  size?: 'sm' | 'md';
  showFamily?: boolean;
}) {
  const sw = COLOR_SWATCHES[color];
  const label = showFamily ? getFlowerDisplayName(family, color) : getColorName(family, color);
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full border border-black/15 font-semibold whitespace-nowrap shadow-xs',
        size === 'sm' ? 'px-2.5 py-0.5 text-xs' : 'px-3 py-1 text-sm',
      )}
      style={{
        background: sw.accent
          ? `linear-gradient(135deg, ${sw.bg} 55%, ${sw.accent} 100%)`
          : sw.bg,
        color: sw.fg,
      }}
    >
      {label}
    </span>
  );
}

function BreedingTreeView({
  node,
  owned,
  onSimulateRecipe,
  depth = 0,
}: {
  node: BreedingTreeNode;
  owned: ReadonlySet<string>;
  onSimulateRecipe: (recipe: FlowerRecipe) => void;
  depth?: number;
}) {
  const isOwned = owned.has(flowerKey(node.family, node.color));
  return (
    <div className={clsx('space-y-2.5', depth > 0 && 'ml-4 pl-4 border-l-2 border-accent/25')}>
      <div className="flex flex-wrap items-center gap-2">
        <ColorChip
          family={node.family}
          color={node.color}
          size={depth === 0 ? 'md' : 'sm'}
          showFamily={depth === 0}
        />
        <span className="rounded-md bg-bg-tertiary px-2 py-0.5 text-xs font-medium text-text-secondary">
          {node.isBase ? '基础花种' : '杂交花色'}
        </span>
        {isOwned && (
          <span className="inline-flex items-center gap-1 rounded-md bg-success/15 px-2 py-0.5 text-xs font-semibold text-success">
            <Check className="h-3.5 w-3.5" />
            已拥有
          </span>
        )}
      </div>
      {node.recipes.map(({ recipe, parentA, parentB }) => (
        <div
          key={recipe.id}
          className="rounded-xl border border-border/80 bg-bg-secondary/75 p-3.5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
              <span className="text-text-muted font-bold">+</span>
              <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
              <ArrowRight className="h-4 w-4 text-text-muted" />
              <ColorChip family={recipe.family} color={recipe.result} size="sm" />
            </div>
            <button
              type="button"
              onClick={() => onSimulateRecipe(recipe)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-accent/45 bg-accent/12 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
            >
              <Wand2 className="h-3.5 w-3.5" />
              一键摆最优阵
            </button>
          </div>
          {(!parentA.isBase || !parentB.isBase) && (
            <div className="space-y-2.5 pt-1">
              {!parentA.isBase && (
                <BreedingTreeView
                  node={parentA}
                  owned={owned}
                  onSimulateRecipe={onSimulateRecipe}
                  depth={depth + 1}
                />
              )}
              {!parentB.isBase && parentB.color !== parentA.color && (
                <BreedingTreeView
                  node={parentB}
                  owned={owned}
                  onSimulateRecipe={onSimulateRecipe}
                  depth={depth + 1}
                />
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

export function FlowerWorkbenchModal({ open, onClose }: FlowerWorkbenchModalProps) {
  const [tab, setTab] = useState<WorkbenchTab>('recipes');
  const [category, setCategory] = useState<FlowerCategoryId | 'all'>('all');
  const [collectionCategory, setCollectionCategory] = useState<FlowerCategoryId | 'all'>('all');
  const [selectedFamily, setSelectedFamily] = useState<FlowerFamilyId>('moon_rose');
  const [selectedTargetColor, setSelectedTargetColor] = useState<FlowerColorId>('black_velvet');

  // 收集进度（本地持久化）
  const [owned, setOwned] = useState<Set<string>>(() => loadOwnedSet());

  // 模拟器状态
  const [rows, setRows] = useState(5);
  const [cols, setCols] = useState(5);
  const [simFamily, setSimFamily] = useState<FlowerFamilyId>('moon_rose');
  const [brushColor, setBrushColor] = useState<FlowerColorId | null>('pink');
  const [cells, setCells] = useState<Array<FlowerPlantCell | null>>(() =>
    generateOptimalLayout(5, 5, 'moon_rose', 'pink', 'blue'),
  );
  const [isPainting, setIsPainting] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem(OWNED_STORAGE_KEY, JSON.stringify(Array.from(owned)));
    } catch {
      // 忽略存储限制
    }
  }, [owned]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    const onMouseUp = () => setIsPainting(false);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('mouseup', onMouseUp);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('mouseup', onMouseUp);
    };
  }, [open, onClose]);

  const filteredFamilies = useMemo(
    () =>
      category === 'all'
        ? FLOWER_FAMILIES
        : FLOWER_FAMILIES.filter((f) => f.category === category),
    [category],
  );

  const collectionFamilies = useMemo(
    () =>
      collectionCategory === 'all'
        ? FLOWER_FAMILIES
        : FLOWER_FAMILIES.filter((f) => f.category === collectionCategory),
    [collectionCategory],
  );

  const familyTiers = useMemo(() => getFamilyColorTiers(selectedFamily), [selectedFamily]);
  const familyRecipes = useMemo(() => getFamilyRecipes(selectedFamily), [selectedFamily]);

  // 切换花系时自动选中该花系最高代的稀有色作为默认反查目标
  const handleSelectFamily = (fam: FlowerFamilyId) => {
    setSelectedFamily(fam);
    const tiers = getFamilyColorTiers(fam);
    const rarest = tiers[tiers.length - 1];
    if (rarest) setSelectedTargetColor(rarest.color);
  };

  const breedingTree = useMemo(
    () => buildBreedingTree(selectedFamily, selectedTargetColor),
    [selectedFamily, selectedTargetColor],
  );

  const simTiers = useMemo(() => getFamilyColorTiers(simFamily), [simFamily]);
  const simRecipes = useMemo(() => getFamilyRecipes(simFamily), [simFamily]);
  const evaluation = useMemo(() => evaluateGarden(rows, cols, cells), [rows, cols, cells]);

  const handleResizeGarden = (nextRows: number, nextCols: number) => {
    const r = Math.max(3, Math.min(9, nextRows));
    const c = Math.max(3, Math.min(9, nextCols));
    setRows(r);
    setCols(c);
    setCells((prev) => {
      const next = new Array<FlowerPlantCell | null>(r * c).fill(null);
      for (let y = 0; y < Math.min(r, rows); y++) {
        for (let x = 0; x < Math.min(c, cols); x++) {
          next[y * c + x] = prev[y * cols + x] ?? null;
        }
      }
      return next;
    });
  };

  const applyBrushAt = (index: number, forceErase = false) => {
    setCells((prev) => {
      const nextVal: FlowerPlantCell | null =
        forceErase || brushColor === null ? null : { family: simFamily, color: brushColor };
      const curr = prev[index];
      if (
        (curr === null && nextVal === null) ||
        (curr !== null &&
          nextVal !== null &&
          curr.family === nextVal.family &&
          curr.color === nextVal.color)
      ) {
        return prev;
      }
      const copy = [...prev];
      copy[index] = nextVal;
      return copy;
    });
  };

  const handleSimulateRecipe = (recipe: FlowerRecipe) => {
    setSimFamily(recipe.family);
    setBrushColor(recipe.parentA);
    setCells(generateOptimalLayout(rows, cols, recipe.family, recipe.parentA, recipe.parentB));
    setTab('simulator');
  };

  const toggleOwned = (family: FlowerFamilyId, color: FlowerColorId) => {
    const key = flowerKey(family, color);
    setOwned((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const setFamilyOwnedAll = (family: FlowerFamilyId, selectAll: boolean) => {
    const tiers = getFamilyColorTiers(family);
    setOwned((prev) => {
      const next = new Set(prev);
      for (const tier of tiers) {
        const key = flowerKey(family, tier.color);
        if (selectAll || tier.generation === 0) next.add(key);
        else next.delete(key);
      }
      return next;
    });
  };

  const totalCatalogColors = useMemo(
    () => FLOWER_FAMILIES.reduce((sum, fam) => sum + getFamilyColorTiers(fam.id).length, 0),
    [],
  );
  const ownedPercent = Math.round((owned.size / Math.max(1, totalCatalogColors)) * 100);
  const nextUnlockables = useMemo(() => getNextUnlockableRecipes(owned), [owned]);
  const selectedTargetOwned = owned.has(flowerKey(selectedFamily, selectedTargetColor));

  if (!open) return null;

  return createPortal(
    <div
      className="fixed inset-0 z-[130] flex items-center justify-center bg-black/60 backdrop-blur-[3px] p-4 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-border bg-bg-secondary shadow-2xl">
        {/* 顶部标题栏与页签切换 */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border bg-bg-secondary px-6 py-4">
          <div className="flex items-center gap-3.5 min-w-0">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent/15 text-accent shrink-0 border border-accent/25">
              <Flower2 className="h-6 w-6" />
            </div>
            <div className="min-w-0">
              <h2 className="text-lg font-bold tracking-tight text-text-primary">
                花朵杂交工作台
              </h2>
              <p className="mt-0.5 text-xs text-text-secondary truncate">
                全花系多代配方反查 · 十字空位与九宫格判定模拟 · 收集图鉴追踪
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="flex items-center gap-1 rounded-xl border border-border/80 bg-bg-tertiary/70 p-1">
              {(
                [
                  { id: 'recipes', label: '配方与反查', icon: BookOpen },
                  { id: 'simulator', label: '花田模拟器', icon: Grid3X3 },
                  {
                    id: 'collection',
                    label: '收集进度',
                    badge: `${owned.size}/${totalCatalogColors}`,
                    icon: Sparkles,
                  },
                ] as const
              ).map((item) => {
                const Icon = item.icon;
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setTab(item.id)}
                    className={clsx(
                      'inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition-all',
                      active
                        ? 'bg-accent text-on-accent shadow-xs'
                        : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                    )}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{item.label}</span>
                    {'badge' in item && (
                      <span
                        className={clsx(
                          'rounded-full px-2 py-0.5 text-xs font-semibold tabular-nums',
                          active
                            ? 'bg-white/20 text-on-accent'
                            : 'bg-bg-primary text-text-secondary',
                        )}
                      >
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-transparent p-2 text-text-muted hover:border-border hover:bg-bg-hover hover:text-text-primary transition-colors"
              aria-label="关闭花朵杂交工作台"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* 主体滚动区 */}
        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {/* ── Tab 1: 配方与目标反查 ── */}
          {tab === 'recipes' && (
            <div className="space-y-5">
              {/* 花系筛选卡片 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3.5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {FLOWER_CATEGORIES.map((cat) => (
                      <button
                        key={cat.id}
                        type="button"
                        onClick={() => {
                          setCategory(cat.id);
                          const list =
                            cat.id === 'all'
                              ? FLOWER_FAMILIES
                              : FLOWER_FAMILIES.filter((f) => f.category === cat.id);
                          if (list.length > 0 && !list.some((f) => f.id === selectedFamily)) {
                            handleSelectFamily(list[0].id);
                          }
                        }}
                        className={clsx(
                          'rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors border',
                          category === cat.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {cat.label}
                      </button>
                    ))}
                  </div>
                  <span className="text-xs text-text-secondary">
                    共 {filteredFamilies.length} 个花系 · 点击花系查看配方与繁育路线
                  </span>
                </div>

                <div className="flex flex-wrap gap-2">
                  {filteredFamilies.map((fam) => {
                    const active = fam.id === selectedFamily;
                    const tiers = getFamilyColorTiers(fam.id);
                    const famOwned = tiers.filter((t) => owned.has(flowerKey(fam.id, t.color))).length;
                    return (
                      <button
                        key={fam.id}
                        type="button"
                        onClick={() => handleSelectFamily(fam.id)}
                        className={clsx(
                          'inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-semibold transition-all',
                          active
                            ? 'border-accent bg-accent text-on-accent shadow-xs'
                            : 'border-border bg-bg-secondary text-text-primary hover:border-accent/45 hover:bg-bg-hover',
                        )}
                      >
                        <span>{fam.name}</span>
                        <span
                          className={clsx(
                            'rounded-full px-2 py-0.5 text-xs font-medium tabular-nums',
                            active
                              ? 'bg-white/20 text-on-accent'
                              : famOwned === tiers.length
                                ? 'bg-success/15 text-success'
                                : 'bg-bg-tertiary text-text-secondary',
                          )}
                        >
                          {famOwned}/{tiers.length}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* 左侧：目标花色与该花系全部配方 */}
                <div className="lg:col-span-5 space-y-5">
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-base font-semibold text-text-primary">
                        {getFamilyDef(selectedFamily).name} · 选择目标花色
                      </h3>
                      <span className="rounded-full bg-bg-tertiary px-2.5 py-0.5 text-xs font-medium text-text-secondary">
                        共 {familyTiers.length} 色
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2.5">
                      {familyTiers.map(({ color, generation }) => {
                        const isTarget = selectedTargetColor === color;
                        const isColorOwned = owned.has(flowerKey(selectedFamily, color));
                        return (
                          <button
                            key={color}
                            type="button"
                            onClick={() => setSelectedTargetColor(color)}
                            className={clsx(
                              'flex items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-left transition-all',
                              isTarget
                                ? 'border-accent ring-2 ring-accent/30 bg-accent/10'
                                : 'border-border bg-bg-secondary hover:border-accent/40 hover:bg-bg-hover',
                            )}
                          >
                            <ColorChip family={selectedFamily} color={color} size="sm" />
                            <div className="flex items-center gap-1.5 shrink-0">
                              <span className="text-xs font-medium text-text-secondary">
                                {generation === 0 ? '基础' : `${generation}代`}
                              </span>
                              {isColorOwned && <Check className="h-3.5 w-3.5 text-success" />}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                    <div className="flex items-center justify-between">
                      <h3 className="text-base font-semibold text-text-primary">该花系全部配方</h3>
                      <span className="text-xs text-text-secondary">
                        {familyRecipes.length} 条公式
                      </span>
                    </div>
                    <div className="space-y-2.5">
                      {familyRecipes.map((recipe) => (
                        <div
                          key={recipe.id}
                          className="flex items-center justify-between gap-2.5 rounded-xl border border-border/70 bg-bg-secondary/80 px-3.5 py-2.5"
                        >
                          <div className="flex flex-wrap items-center gap-1.5 text-sm">
                            <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                            <span className="text-text-muted font-bold">+</span>
                            <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                            <ArrowRight className="h-4 w-4 text-text-muted" />
                            <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                          </div>
                          <button
                            type="button"
                            onClick={() => handleSimulateRecipe(recipe)}
                            className="shrink-0 rounded-lg border border-accent/35 bg-accent/10 px-2.5 py-1 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                          >
                            排阵
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* 右侧：递归多代反查路线树 + 浇水速查 */}
                <div className="lg:col-span-7 space-y-5">
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border/70 pb-3.5">
                      <div className="flex items-center gap-2.5">
                        <h3 className="text-base font-bold text-text-primary">多代繁育路线树</h3>
                        <span className="text-text-muted">·</span>
                        <span className="text-base font-semibold text-accent">
                          {getFlowerDisplayName(selectedFamily, selectedTargetColor)}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => toggleOwned(selectedFamily, selectedTargetColor)}
                        className={clsx(
                          'inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors',
                          selectedTargetOwned
                            ? 'border-success/50 bg-success/15 text-success hover:bg-success/20'
                            : 'border-border bg-bg-secondary text-text-secondary hover:border-accent/40 hover:text-text-primary',
                        )}
                      >
                        <Check className="h-3.5 w-3.5" />
                        {selectedTargetOwned ? '已标记拥有' : '标记为已拥有'}
                      </button>
                    </div>

                    <BreedingTreeView
                      node={breedingTree}
                      owned={owned}
                      onSimulateRecipe={handleSimulateRecipe}
                    />
                  </div>

                  {/* 官方浇水杂交加成速查 */}
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                    <div className="flex items-center gap-2">
                      <Droplets className="h-4.5 w-4.5 text-accent" />
                      <h3 className="text-base font-semibold text-text-primary">
                        浇水杂交加成速查
                      </h3>
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="rounded-xl border border-border/70 bg-bg-secondary/75 p-3.5 space-y-2">
                        <p className="text-sm font-semibold text-text-primary">好友帮浇水</p>
                        <div className="grid grid-cols-4 gap-1.5">
                          {WATER_BONUS_INFO.guest.map((g) => (
                            <div
                              key={g.count}
                              className="rounded-lg bg-bg-primary px-2 py-1.5 text-center border border-border/60"
                            >
                              <div className="text-xs text-text-secondary">{g.count}次</div>
                              <div className="text-sm font-bold text-accent tabular-nums">
                                +{g.percent}%
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="rounded-xl border border-border/70 bg-bg-secondary/75 p-3.5 space-y-2">
                        <p className="text-sm font-semibold text-text-primary">友邻 (NPC) 帮浇水</p>
                        <div className="grid grid-cols-4 gap-1.5">
                          {WATER_BONUS_INFO.npc.map((n) => (
                            <div
                              key={n.count}
                              className="rounded-lg bg-bg-primary px-2 py-1.5 text-center border border-border/60"
                            >
                              <div className="text-xs text-text-secondary">{n.count}次</div>
                              <div className="text-sm font-bold text-accent tabular-nums">
                                +{n.percent}%
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ── Tab 2: 花田模拟 & 一键最优阵型 ── */}
          {tab === 'simulator' && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              {/* 左侧画布与统计 */}
              <div className="lg:col-span-7 space-y-4">
                {/* 尺寸快捷预设与自定义 */}
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-border bg-bg-primary px-4 py-3">
                  <div className="flex flex-wrap items-center gap-2.5 text-sm">
                    <span className="font-semibold text-text-primary">花田尺寸</span>
                    <div className="flex items-center gap-1">
                      {GARDEN_SIZE_PRESETS.map((preset) => {
                        const active = rows === preset.rows && cols === preset.cols;
                        return (
                          <button
                            key={preset.label}
                            type="button"
                            onClick={() => handleResizeGarden(preset.rows, preset.cols)}
                            className={clsx(
                              'rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors border',
                              active
                                ? 'border-accent bg-accent text-on-accent'
                                : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                            )}
                          >
                            {preset.label}
                          </button>
                        );
                      })}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <select
                        value={rows}
                        onChange={(e) => handleResizeGarden(Number(e.target.value), cols)}
                        className="rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-sm text-text-primary"
                      >
                        {[3, 4, 5, 6, 7, 8, 9].map((n) => (
                          <option key={n} value={n}>
                            {n} 行
                          </option>
                        ))}
                      </select>
                      <span className="text-text-muted font-semibold">×</span>
                      <select
                        value={cols}
                        onChange={(e) => handleResizeGarden(rows, Number(e.target.value))}
                        className="rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-sm text-text-primary"
                      >
                        {[3, 4, 5, 6, 7, 8, 9].map((n) => (
                          <option key={n} value={n}>
                            {n} 列
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setCells(new Array(rows * cols).fill(null))}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-sm font-medium text-text-secondary hover:border-error/40 hover:bg-error/10 hover:text-error transition-colors"
                  >
                    <Trash2 className="h-4 w-4" />
                    清空花田
                  </button>
                </div>

                {/* 交互式花田网格 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-5 select-none">
                  <div
                    className="mx-auto grid gap-2"
                    style={{
                      gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
                      maxWidth: `${Math.min(cols * 80, 620)}px`,
                    }}
                  >
                    {cells.map((cell, idx) => {
                      const info = evaluation.perCell[idx];
                      const sw = cell ? COLOR_SWATCHES[cell.color] : null;
                      return (
                        <button
                          key={idx}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            setIsPainting(true);
                            applyBrushAt(idx, e.button === 2);
                          }}
                          onMouseEnter={(e) => {
                            if (isPainting) applyBrushAt(idx, (e.buttons & 2) !== 0);
                          }}
                          onContextMenu={(e) => {
                            e.preventDefault();
                            applyBrushAt(idx, true);
                          }}
                          title={
                            cell
                              ? `${getFlowerDisplayName(cell.family, cell.color)}：${
                                  info?.blocked
                                    ? '十字 4 格无空位，无法参与杂交判定！'
                                    : `有效杂交判定 ${info?.judgments ?? 0} 次`
                                }`
                              : '空地（可为周围十字花朵提供杂交生长位，点击种植）'
                          }
                          className={clsx(
                            'relative aspect-square rounded-xl border-2 transition-all flex flex-col items-center justify-center p-1.5 text-center',
                            cell
                              ? info?.blocked
                                ? 'border-error ring-2 ring-error/45'
                                : 'border-black/15 shadow-xs hover:scale-[1.03]'
                              : 'border-dashed border-border bg-bg-secondary/55 hover:border-accent/45 hover:bg-bg-hover/70',
                          )}
                          style={
                            sw
                              ? {
                                  background: sw.accent
                                    ? `linear-gradient(135deg, ${sw.bg} 55%, ${sw.accent} 100%)`
                                    : sw.bg,
                                  color: sw.fg,
                                }
                              : undefined
                          }
                        >
                          {cell ? (
                            <>
                              <span
                                className={clsx(
                                  'font-bold leading-tight truncate max-w-full',
                                  cols >= 7 ? 'text-xs' : 'text-sm',
                                )}
                              >
                                {getColorName(cell.family, cell.color)}
                              </span>
                              {info?.blocked ? (
                                <span className="mt-1 rounded-md bg-error px-1.5 py-0.5 text-xs font-semibold text-white leading-none">
                                  受阻
                                </span>
                              ) : (
                                <span className="mt-1 rounded-md bg-black/22 px-1.5 py-0.5 text-xs font-mono font-semibold leading-none">
                                  ×{info?.judgments ?? 0}
                                </span>
                              )}
                            </>
                          ) : (
                            <span className="text-xs font-medium text-text-muted/75">空位</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <p className="mt-4 text-center text-xs text-text-secondary">
                    左键点击或拖动种植当前画笔花色 · 右键直接擦除为空位
                  </p>
                </div>

                {/* 实时统计摘要 */}
                <div className="grid grid-cols-3 gap-3">
                  <div className="rounded-2xl border border-border bg-bg-primary px-4 py-3.5">
                    <p className="text-xs font-medium text-text-secondary">总杂交判定次数</p>
                    <p className="mt-1 text-2xl font-bold text-accent tabular-nums">
                      {evaluation.totalJudgments}
                    </p>
                  </div>
                  <div className="rounded-2xl border border-border bg-bg-primary px-4 py-3.5">
                    <p className="text-xs font-medium text-text-secondary">已种株数 / 空位</p>
                    <p className="mt-1 text-2xl font-bold text-text-primary tabular-nums">
                      {evaluation.plantedCount}{' '}
                      <span className="text-sm font-medium text-text-muted">
                        / {rows * cols - evaluation.plantedCount}
                      </span>
                    </p>
                  </div>
                  <div className="rounded-2xl border border-border bg-bg-primary px-4 py-3.5">
                    <p className="text-xs font-medium text-text-secondary">无十字空位受阻</p>
                    <p
                      className={clsx(
                        'mt-1 text-2xl font-bold tabular-nums',
                        evaluation.blockedCount > 0 ? 'text-error' : 'text-success',
                      )}
                    >
                      {evaluation.blockedCount}
                    </p>
                  </div>
                </div>

                {evaluation.outcomeCounts.length > 0 && (
                  <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3">
                    <h3 className="text-base font-semibold text-text-primary">
                      本阵型可触发杂交产出分布
                    </h3>
                    <div className="flex flex-wrap gap-2.5">
                      {evaluation.outcomeCounts.map((item) => (
                        <div
                          key={flowerKey(item.family, item.color)}
                          className="inline-flex items-center gap-2 rounded-xl border border-border bg-bg-secondary px-3 py-1.5 text-sm"
                        >
                          <ColorChip family={item.family} color={item.color} size="sm" showFamily />
                          <span className="font-mono font-bold text-accent tabular-nums">
                            {item.judgments} 次判定
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* 右侧：画笔与一键最优阵型 */}
              <div className="lg:col-span-5 space-y-4">
                <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-base font-semibold text-text-primary">种植花系与画笔</h3>
                    <select
                      value={simFamily}
                      onChange={(e) => {
                        const fam = e.target.value as FlowerFamilyId;
                        setSimFamily(fam);
                        const first = getFamilyColorTiers(fam)[0];
                        if (first) setBrushColor(first.color);
                      }}
                      className="rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-sm font-medium text-text-primary"
                    >
                      {FLOWER_FAMILIES.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => setBrushColor(null)}
                      className={clsx(
                        'inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-sm font-semibold transition-colors',
                        brushColor === null
                          ? 'border-accent bg-accent text-on-accent'
                          : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      <Eraser className="h-4 w-4" />
                      空位橡皮
                    </button>
                    {simTiers.map(({ color }) => (
                      <button
                        key={color}
                        type="button"
                        onClick={() => setBrushColor(color)}
                        className={clsx(
                          'rounded-full border-2 p-0.5 transition-all',
                          brushColor === color
                            ? 'border-accent ring-2 ring-accent/35 scale-[1.03]'
                            : 'border-transparent hover:border-border',
                        )}
                      >
                        <ColorChip family={simFamily} color={color} size="md" />
                      </button>
                    ))}
                  </div>
                </div>

                {/* 一键生成最优阵型 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                  <div className="flex items-center gap-2">
                    <Wand2 className="h-4.5 w-4.5 text-accent" />
                    <h3 className="text-base font-semibold text-text-primary">
                      一键生成 {rows}×{cols} 最优高判定阵型
                    </h3>
                  </div>
                  <p className="text-xs text-text-secondary leading-relaxed">
                    自动采用稀疏十字空位晶格 + 局部搜索，兼顾「每株保留十字空位」与「最大化九宫格配对数」，比传统棋盘摆法判定次数更高。
                  </p>
                  <div className="space-y-2.5">
                    {simRecipes.map((recipe) => (
                      <button
                        key={recipe.id}
                        type="button"
                        onClick={() =>
                          setCells(
                            generateOptimalLayout(
                              rows,
                              cols,
                              recipe.family,
                              recipe.parentA,
                              recipe.parentB,
                            ),
                          )
                        }
                        className="flex w-full items-center justify-between gap-2.5 rounded-xl border border-border bg-bg-secondary/80 px-3.5 py-2.5 text-left hover:border-accent/55 hover:bg-accent/10 transition-colors"
                      >
                        <div className="flex flex-wrap items-center gap-1.5 text-sm">
                          <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                          <span className="text-text-muted font-bold">+</span>
                          <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                          <ArrowRight className="h-4 w-4 text-text-muted" />
                          <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                        </div>
                        <span className="shrink-0 rounded-lg bg-accent/12 px-2.5 py-1 text-xs font-semibold text-accent">
                          生成
                        </span>
                      </button>
                    ))}
                  </div>
                  {evaluation.blockedCount > 0 && (
                    <div className="flex items-start gap-2 rounded-xl border border-error/35 bg-error/10 p-3 text-xs text-error leading-relaxed">
                      <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
                      <span>
                        当前有 {evaluation.blockedCount} 株花四周（上下左右）没有空位，它们当天不会参与杂交判定。
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ── Tab 3: 收集进度 & 下一步推荐 ── */}
          {tab === 'collection' && (
            <div className="space-y-5">
              {/* 总进度横幅 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-bold text-text-primary">全花系图鉴收集进度</h3>
                    <p className="mt-0.5 text-xs text-text-secondary">
                      勾选你已拥有的花色，下方会自动推荐当前可直接杂交出的新花色。
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-lg font-bold text-accent tabular-nums">
                      {owned.size} / {totalCatalogColors}
                      <span className="ml-1.5 text-sm font-semibold text-text-secondary">
                        ({ownedPercent}%)
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={() => setOwned(new Set(getAllBaseFlowerKeys()))}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      重置为仅基础色
                    </button>
                  </div>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                  <div
                    className="h-full rounded-full bg-accent transition-all duration-300"
                    style={{ width: `${ownedPercent}%` }}
                  />
                </div>
              </div>

              {/* 下一步可直接杂交出的新花 */}
              <div className="rounded-2xl border border-accent/35 bg-accent/8 p-5 space-y-3.5">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4.5 w-4.5 text-accent" />
                  <h3 className="text-base font-semibold text-text-primary">
                    当前可直接一步杂交出的未解锁新花（{nextUnlockables.length} 种）
                  </h3>
                </div>
                {nextUnlockables.length > 0 ? (
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {nextUnlockables.map((recipe) => (
                      <div
                        key={recipe.id}
                        className="flex items-center justify-between gap-3 rounded-xl border border-border bg-bg-primary px-4 py-3"
                      >
                        <div className="flex flex-wrap items-center gap-1.5 text-sm">
                          <span className="font-semibold text-text-primary mr-1">
                            {getFamilyDef(recipe.family).name}
                          </span>
                          <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                          <span className="text-text-muted font-bold">+</span>
                          <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                          <ArrowRight className="h-4 w-4 text-text-muted" />
                          <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                        </div>
                        <button
                          type="button"
                          onClick={() => handleSimulateRecipe(recipe)}
                          className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-accent/15 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/25 transition-colors"
                        >
                          <Wand2 className="h-3.5 w-3.5" />
                          去排阵
                        </button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-text-secondary">
                    当前暂无可直接一步解锁的新花色（请先勾选你已拥有的基础花色，或你已全图鉴毕业！）。
                  </p>
                )}
              </div>

              {/* 分类筛选 + 全花系收集勾选表 */}
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  {FLOWER_CATEGORIES.map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setCollectionCategory(cat.id)}
                      className={clsx(
                        'rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors border',
                        collectionCategory === cat.id
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-primary text-text-secondary border-border hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {collectionFamilies.map((fam) => {
                    const tiers = getFamilyColorTiers(fam.id);
                    const famOwned = tiers.filter((t) => owned.has(flowerKey(fam.id, t.color))).length;
                    const allOwned = famOwned === tiers.length;
                    const famPct = Math.round((famOwned / Math.max(1, tiers.length)) * 100);
                    return (
                      <div
                        key={fam.id}
                        className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2.5">
                            <span className="text-base font-semibold text-text-primary">
                              {fam.name}
                            </span>
                            <span
                              className={clsx(
                                'rounded-full px-2.5 py-0.5 text-xs font-semibold tabular-nums',
                                allOwned
                                  ? 'bg-success/15 text-success'
                                  : 'bg-bg-tertiary text-text-secondary',
                              )}
                            >
                              {famOwned} / {tiers.length}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setFamilyOwnedAll(fam.id, !allOwned)}
                            className="text-xs font-semibold text-accent hover:underline"
                          >
                            {allOwned ? '仅保留基础' : '全选本花系'}
                          </button>
                        </div>

                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                          <div
                            className={clsx(
                              'h-full rounded-full transition-all duration-200',
                              allOwned ? 'bg-success' : 'bg-accent',
                            )}
                            style={{ width: `${famPct}%` }}
                          />
                        </div>

                        <div className="flex flex-wrap gap-2">
                          {tiers.map(({ color }) => {
                            const checked = owned.has(flowerKey(fam.id, color));
                            return (
                              <button
                                key={color}
                                type="button"
                                onClick={() => toggleOwned(fam.id, color)}
                                className={clsx(
                                  'inline-flex items-center gap-1.5 rounded-xl border px-2 py-1 transition-all',
                                  checked
                                    ? 'border-success/55 bg-success/12 opacity-100'
                                    : 'border-border bg-bg-secondary opacity-55 hover:opacity-90',
                                )}
                              >
                                <ColorChip family={fam.id} color={color} size="sm" />
                                {checked && <Check className="h-3.5 w-3.5 text-success" />}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

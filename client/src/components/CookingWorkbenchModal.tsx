import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import clsx from 'clsx';
import {
  BookOpen,
  Check,
  ChefHat,
  Flame,
  RotateCcw,
  Search,
  Sparkles,
  UtensilsCrossed,
  X,
  Zap,
} from 'lucide-react';
import {
  BUFF_FAMILIES,
  COOKING_APPLIANCES,
  CUISINE_RECIPES,
  DISH_CATEGORIES,
  DISH_QUALITIES,
  PANTRY_GROUPS,
  PANTRY_OPTIONS,
  QUICK_PANTRY_PRESETS,
  filterRecipes,
  findCraftableRecipes,
  getApplianceLabel,
  getCategoryLabel,
  getQualityLabel,
  getStaminaPerIngredient,
  isZeroRareRecipe,
  type BuffFamilyId,
  type CookingApplianceId,
  type CuisineRecipe,
  type DishCategoryId,
  type DishQuality,
  type IngredientId,
  type IngredientSlot,
  type PantryQualityMode,
  type RecipeSortMode,
} from '@/utils/cuisineRecipes';

const OWNED_STORAGE_KEY = 'maapetit-cuisine-owned-v1';

const VALID_RECIPE_IDS = new Set(CUISINE_RECIPES.map((r) => r.id));

function loadOwnedRecipes(): Set<string> {
  try {
    const raw = localStorage.getItem(OWNED_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return new Set(
        parsed.filter((v): v is string => typeof v === 'string' && VALID_RECIPE_IDS.has(v)),
      );
    }
  } catch {
    // 忽略本地存储读取异常，回退为空进度
  }
  return new Set();
}

function saveOwnedRecipes(owned: Set<string>): void {
  try {
    localStorage.setItem(OWNED_STORAGE_KEY, JSON.stringify([...owned]));
  } catch {
    // 忽略持久化异常
  }
}

function QualityBadge({ quality }: { quality: DishQuality }) {
  return (
    <span
      className={clsx(
        'inline-flex items-center rounded-md border px-1.5 py-0.5 text-[11px] font-semibold leading-none',
        quality === 'gold' &&
          'border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300',
        quality === 'purple' &&
          'border-purple-500/35 bg-purple-500/14 text-purple-700 dark:text-purple-300',
        quality === 'normal' &&
          'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
      )}
    >
      {getQualityLabel(quality)}
    </span>
  );
}

function BuffBadge({ recipe }: { recipe: CuisineRecipe }) {
  if (recipe.buffFamily === 'none') {
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-border/70 bg-bg-tertiary/70 px-2 py-0.5 text-xs text-text-muted">
        纯回体 · 无附加词条
      </span>
    );
  }
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-semibold',
        recipe.buffFamily === 'fishing' &&
          'border-sky-500/35 bg-sky-500/12 text-sky-700 dark:text-sky-300',
        recipe.buffFamily === 'stealth' &&
          'border-indigo-500/35 bg-indigo-500/12 text-indigo-700 dark:text-indigo-300',
        recipe.buffFamily === 'chop' &&
          'border-orange-500/35 bg-orange-500/12 text-orange-700 dark:text-orange-300',
        recipe.buffFamily === 'sow' &&
          'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300',
        recipe.buffFamily === 'till' &&
          'border-teal-500/35 bg-teal-500/12 text-teal-700 dark:text-teal-300',
        recipe.buffFamily === 'random' &&
          'border-accent/35 bg-accent/10 text-accent',
      )}
    >
      <Sparkles className="h-3 w-3 shrink-0" />
      {recipe.buffLabel}
    </span>
  );
}

function IngredientChip({
  slot,
  missing = false,
}: {
  slot: IngredientSlot;
  missing?: boolean;
}) {
  const isUnknown = slot.accepts.includes('unknown');
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-xs font-medium',
        missing
          ? 'border-warning/55 bg-warning/15 text-warning font-semibold'
          : isUnknown
            ? 'border-dashed border-border bg-bg-tertiary/50 text-text-muted'
            : slot.quality === 'gold'
              ? 'border-amber-500/40 bg-amber-500/10 text-text-primary'
              : slot.quality === 'purple'
                ? 'border-purple-500/35 bg-purple-500/10 text-text-primary'
                : 'border-border/80 bg-bg-secondary text-text-primary',
      )}
    >
      <span>{slot.label}</span>
      {slot.quality === 'purple' && (
        <span className="rounded bg-purple-500/20 px-1 py-0.5 text-[10px] font-bold leading-none text-purple-700 dark:text-purple-300">
          紫
        </span>
      )}
      {slot.quality === 'gold' && (
        <span className="rounded bg-amber-500/25 px-1 py-0.5 text-[10px] font-bold leading-none text-amber-700 dark:text-amber-300">
          金
        </span>
      )}
    </span>
  );
}

function RecipeCard({
  recipe,
  isOwned,
  onToggleOwned,
  missingSlots,
}: {
  recipe: CuisineRecipe;
  isOwned: boolean;
  onToggleOwned: (id: string) => void;
  missingSlots?: IngredientSlot[];
}) {
  const ratio = getStaminaPerIngredient(recipe);
  const missingSet = useMemo(() => new Set(missingSlots ?? []), [missingSlots]);

  return (
    <div className="flex flex-col justify-between gap-3 rounded-2xl border border-border bg-bg-primary p-4 transition-colors hover:border-accent/40">
      <div className="space-y-2.5">
        {/* 顶行：菜名、品质、厨具、回复力气 */}
        <div className="flex items-start justify-between gap-2.5">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <h4 className="text-[15px] font-bold text-text-primary leading-snug">
                {recipe.name}
              </h4>
              <QualityBadge quality={recipe.quality} />
            </div>
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-text-secondary">
              <span className="inline-flex items-center gap-1 rounded-md bg-bg-tertiary px-2 py-0.5 font-medium text-text-primary">
                <Flame className="h-3 w-3 text-accent" />
                {getApplianceLabel(recipe.appliance)}
              </span>
              <span className="rounded-md bg-bg-secondary px-2 py-0.5 border border-border/60">
                {getCategoryLabel(recipe.category)}
              </span>
              {recipe.tags.map((tag) => (
                <span key={tag} className="text-text-muted">
                  #{tag}
                </span>
              ))}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <div className="text-right">
              {recipe.stamina !== null ? (
                <>
                  <div className="inline-flex items-center gap-1 rounded-lg bg-accent/12 px-2.5 py-1 text-sm font-bold text-accent tabular-nums">
                    <Zap className="h-3.5 w-3.5 shrink-0" />
                    +{recipe.stamina}
                  </div>
                  {ratio !== null && (
                    <div className="mt-0.5 text-[11px] text-text-muted tabular-nums">
                      {ratio} 力气/材
                    </div>
                  )}
                </>
              ) : (
                <span className="inline-flex items-center rounded-lg border border-dashed border-border px-2 py-1 text-xs text-text-muted">
                  体力待补充
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => onToggleOwned(recipe.id)}
              className={clsx(
                'flex h-8 w-8 items-center justify-center rounded-lg border transition-colors',
                isOwned
                  ? 'border-success/50 bg-success/15 text-success hover:bg-success/25'
                  : 'border-border bg-bg-secondary text-text-muted hover:border-accent/40 hover:text-text-primary',
              )}
              title={isOwned ? '已记录为已解锁食谱（点击取消）' : '标记为已解锁食谱'}
              aria-label={isOwned ? `取消标记 ${recipe.name}` : `标记 ${recipe.name} 为已解锁`}
            >
              <Check className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* 食材行 */}
        <div className="flex flex-wrap items-center gap-1.5">
          {recipe.ingredients.map((slot, idx) => (
            <div key={`${recipe.id}-slot-${idx}`} className="inline-flex items-center gap-1.5">
              {idx > 0 && <span className="text-xs font-bold text-text-muted">+</span>}
              <IngredientChip slot={slot} missing={missingSet.has(slot)} />
            </div>
          ))}
        </div>
      </div>

      {/* 底行：Buff 词条与来源备注 */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2.5">
        <BuffBadge recipe={recipe} />
        {recipe.note && (
          <span className="text-xs text-text-secondary leading-relaxed">{recipe.note}</span>
        )}
      </div>
    </div>
  );
}

interface CookingWorkbenchModalProps {
  open: boolean;
  onClose: () => void;
}

export function CookingWorkbenchModal({ open, onClose }: CookingWorkbenchModalProps) {
  const [tab, setTab] = useState<'catalog' | 'pantry' | 'collection'>('catalog');

  // Tab 1: 食谱与 Buff 速查状态
  const [query, setQuery] = useState('');
  const [appliance, setAppliance] = useState<CookingApplianceId | 'all'>('all');
  const [category, setCategory] = useState<DishCategoryId | 'all'>('all');
  const [buffFamily, setBuffFamily] = useState<BuffFamilyId | 'all'>('all');
  const [quality, setQuality] = useState<DishQuality | 'all'>('all');
  const [zeroRareOnly, setZeroRareOnly] = useState(false);
  const [sortBy, setSortBy] = useState<RecipeSortMode>('default');

  // Tab 2: 手头食材反查状态
  const [selectedPantry, setSelectedPantry] = useState<Set<IngredientId>>(
    () => new Set<IngredientId>(['any_fish', 'freshwater_fish', 'sea_fish']),
  );
  const [pantryQualityMode, setPantryQualityMode] = useState<PantryQualityMode>('normal_only');
  const [pantryAppliance, setPantryAppliance] = useState<CookingApplianceId | 'all'>('all');
  const [pantrySort, setPantrySort] = useState<RecipeSortMode>('stamina_desc');
  const [showAllAlmostReady, setShowAllAlmostReady] = useState(false);

  // Tab 3: 图鉴收集进度状态
  const [owned, setOwned] = useState<Set<string>>(() => loadOwnedRecipes());
  const [collectionCategory, setCollectionCategory] = useState<DishCategoryId | 'all'>('all');
  const [collectionUnownedOnly, setCollectionUnownedOnly] = useState(false);

  useEffect(() => {
    saveOwnedRecipes(owned);
  }, [owned]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  const filteredRecipes = useMemo(
    () =>
      filterRecipes({
        query,
        appliance,
        category,
        buffFamily,
        quality,
        zeroRareOnly,
        sortBy,
      }),
    [query, appliance, category, buffFamily, quality, zeroRareOnly, sortBy],
  );

  const hasActiveCatalogFilter =
    query.trim().length > 0 ||
    appliance !== 'all' ||
    category !== 'all' ||
    buffFamily !== 'all' ||
    quality !== 'all' ||
    zeroRareOnly ||
    sortBy !== 'default';

  const resetCatalogFilters = () => {
    setQuery('');
    setAppliance('all');
    setCategory('all');
    setBuffFamily('all');
    setQuality('all');
    setZeroRareOnly(false);
    setSortBy('default');
  };

  const selectedBuffDef = useMemo(
    () => (buffFamily === 'all' ? null : BUFF_FAMILIES.find((b) => b.id === buffFamily) ?? null),
    [buffFamily],
  );

  const pantryResult = useMemo(
    () => findCraftableRecipes(selectedPantry, pantryQualityMode, pantrySort, pantryAppliance),
    [selectedPantry, pantryQualityMode, pantrySort, pantryAppliance],
  );

  const togglePantryItem = (id: IngredientId) => {
    setSelectedPantry((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const applyPantryPreset = (presetId: string) => {
    const preset = QUICK_PANTRY_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setSelectedPantry(new Set(preset.ingredients));
    setPantryQualityMode(preset.qualityMode);
    setShowAllAlmostReady(false);
  };

  const toggleOwned = (id: string) => {
    setOwned((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const setCategoryOwnedAll = (catId: DishCategoryId, selectAll: boolean) => {
    const ids = CUISINE_RECIPES.filter((r) => r.category === catId).map((r) => r.id);
    setOwned((prev) => {
      const next = new Set(prev);
      for (const id of ids) {
        if (selectAll) next.add(id);
        else next.delete(id);
      }
      return next;
    });
  };

  const markZeroRareOwned = () => {
    setOwned((prev) => {
      const next = new Set(prev);
      for (const recipe of CUISINE_RECIPES) {
        if (isZeroRareRecipe(recipe)) next.add(recipe.id);
      }
      return next;
    });
  };

  const totalRecipes = CUISINE_RECIPES.length;
  const ownedPercent = Math.round((owned.size / Math.max(1, totalRecipes)) * 100);

  const applianceStats = useMemo(
    () =>
      COOKING_APPLIANCES.map((app) => {
        const list = CUISINE_RECIPES.filter((r) => r.appliance === app.id);
        const count = list.filter((r) => owned.has(r.id)).length;
        return {
          ...app,
          owned: count,
          total: list.length,
          percent: Math.round((count / Math.max(1, list.length)) * 100),
        };
      }),
    [owned],
  );

  const collectionCategories = useMemo(
    () =>
      collectionCategory === 'all'
        ? DISH_CATEGORIES
        : DISH_CATEGORIES.filter((c) => c.id === collectionCategory),
    [collectionCategory],
  );

  const visibleAlmostReady = showAllAlmostReady
    ? pantryResult.almostReady
    : pantryResult.almostReady.slice(0, 8);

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
              <ChefHat className="h-6 w-6" />
            </div>
            <div className="min-w-0">
              <h2 className="text-lg font-bold tracking-tight text-text-primary">
                料理食谱工作台
              </h2>
              <p className="mt-0.5 text-xs text-text-secondary truncate">
                全 {totalRecipes} 道料理体力与 Buff 速查 · 手头食材反查 · 图鉴收集追踪
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="flex items-center gap-1 rounded-xl border border-border/80 bg-bg-tertiary/70 p-1">
              {(
                [
                  { id: 'catalog', label: '食谱与 Buff 速查', icon: BookOpen },
                  {
                    id: 'pantry',
                    label: '食材反查',
                    badge: selectedPantry.size > 0 ? `${selectedPantry.size}` : undefined,
                    icon: UtensilsCrossed,
                  },
                  {
                    id: 'collection',
                    label: '图鉴收集',
                    badge: `${owned.size}/${totalRecipes}`,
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
                    {'badge' in item && item.badge && (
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
              aria-label="关闭料理食谱工作台"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* 主体滚动区 */}
        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {/* ── Tab 1: 食谱与 Buff 速查 ── */}
          {tab === 'catalog' && (
            <div className="space-y-5">
              {/* 筛选条件卡片 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3.5">
                {/* 搜索框 + 排序 + 零稀有材料开关 */}
                <div className="flex flex-wrap items-center gap-2.5">
                  <div className="relative flex-1 min-w-[220px]">
                    <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-text-muted" />
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="搜索菜名、食材、Buff、词条或友邻来源（如：时鱼汤、鱼类、钓鱼之力、云果）"
                      className="w-full rounded-xl border border-border bg-bg-secondary py-2 pl-9 pr-8 text-sm text-text-primary placeholder:text-text-muted focus:border-accent focus:outline-none"
                    />
                    {query && (
                      <button
                        type="button"
                        onClick={() => setQuery('')}
                        className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-text-muted hover:text-text-primary"
                        aria-label="清空搜索"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-1 rounded-xl border border-border/80 bg-bg-secondary p-1">
                    {(
                      [
                        { id: 'default', label: '默认顺序' },
                        { id: 'stamina_desc', label: '力气降序' },
                        { id: 'efficiency_desc', label: '性价比降序' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setSortBy(opt.id)}
                        className={clsx(
                          'rounded-lg px-2.5 py-1 text-xs font-medium transition-colors',
                          sortBy === opt.id
                            ? 'bg-accent text-on-accent font-semibold'
                            : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    onClick={() => setZeroRareOnly((v) => !v)}
                    className={clsx(
                      'rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors',
                      zeroRareOnly
                        ? 'border-accent/50 bg-accent/15 text-accent font-semibold'
                        : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                    )}
                    title="仅保留全部使用普通品质食材即可制作的菜谱（适合日常挂机自动吃食物）"
                  >
                    仅零稀有材料
                  </button>

                  {hasActiveCatalogFilter && (
                    <button
                      type="button"
                      onClick={resetCatalogFilters}
                      className="inline-flex items-center gap-1 rounded-xl border border-border bg-bg-secondary px-2.5 py-1.5 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      重置
                    </button>
                  )}
                </div>

                {/* 厨具 + 分类 + 品质 */}
                <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-medium text-text-muted mr-1">厨具</span>
                    <button
                      type="button"
                      onClick={() => setAppliance('all')}
                      className={clsx(
                        'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                        appliance === 'all'
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      全部
                    </button>
                    {COOKING_APPLIANCES.map((app) => (
                      <button
                        key={app.id}
                        type="button"
                        onClick={() => setAppliance(app.id)}
                        className={clsx(
                          'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                          appliance === app.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {app.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-medium text-text-muted mr-1">分类</span>
                    <button
                      type="button"
                      onClick={() => setCategory('all')}
                      className={clsx(
                        'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                        category === 'all'
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      全部
                    </button>
                    {DISH_CATEGORIES.map((cat) => (
                      <button
                        key={cat.id}
                        type="button"
                        onClick={() => setCategory(cat.id)}
                        title={cat.hint}
                        className={clsx(
                          'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                          category === cat.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {cat.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-medium text-text-muted mr-1">品质</span>
                    <button
                      type="button"
                      onClick={() => setQuality('all')}
                      className={clsx(
                        'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                        quality === 'all'
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      全部
                    </button>
                    {DISH_QUALITIES.map((q) => (
                      <button
                        key={q.id}
                        type="button"
                        onClick={() => setQuality(q.id)}
                        className={clsx(
                          'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                          quality === q.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {q.short}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Buff 词条筛选 */}
                <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-3">
                  <span className="text-xs font-medium text-text-muted mr-1">增益效果</span>
                  <button
                    type="button"
                    onClick={() => setBuffFamily('all')}
                    className={clsx(
                      'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                      buffFamily === 'all'
                        ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                        : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                    )}
                  >
                    全部效果
                  </button>
                  {BUFF_FAMILIES.map((b) => (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => setBuffFamily(b.id)}
                      title={b.summary}
                      className={clsx(
                        'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                        buffFamily === b.id
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      {b.label}
                    </button>
                  ))}
                </div>

                {selectedBuffDef && (
                  <p className="rounded-xl border border-accent/25 bg-accent/8 px-3 py-2 text-xs text-text-secondary">
                    <span className="font-semibold text-accent">{selectedBuffDef.label}：</span>
                    {selectedBuffDef.summary}
                  </p>
                )}
              </div>

              {/* 结果统计栏 */}
              <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-text-secondary">
                <span className="tabular-nums">
                  共匹配 <strong className="text-text-primary">{filteredRecipes.length}</strong> /{' '}
                  {totalRecipes} 道料理
                </span>
                <span>
                  提示：点击卡片右上角 <Check className="inline h-3.5 w-3.5 text-success" /> 可同步记录图鉴收集进度
                </span>
              </div>

              {/* 菜谱网格 */}
              {filteredRecipes.length > 0 ? (
                <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
                  {filteredRecipes.map((recipe) => (
                    <RecipeCard
                      key={recipe.id}
                      recipe={recipe}
                      isOwned={owned.has(recipe.id)}
                      onToggleOwned={toggleOwned}
                    />
                  ))}
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-border bg-bg-primary py-12 text-center">
                  <p className="text-sm font-medium text-text-secondary">
                    当前筛选条件下没有匹配的料理食谱
                  </p>
                  <button
                    type="button"
                    onClick={resetCatalogFilters}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-1.5 text-xs font-semibold text-on-accent hover:opacity-90 transition-opacity"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    清空筛选条件
                  </button>
                </div>
              )}
            </div>
          )}

          {/* ── Tab 2: 手头食材反查 ── */}
          {tab === 'pantry' && (
            <div className="space-y-5">
              <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h3 className="text-base font-bold text-text-primary">
                      手头食材反查（现在能做什么？）
                    </h3>
                    <p className="mt-0.5 text-xs text-text-secondary">
                      勾选背包里现有的食材或类目，自动按父类推导匹配（例如勾选「海鱼」自动满足「鱼类」与「荤菜」，「小麦」自动满足「谷物类」与「素菜」）。
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedPantry(new Set())}
                    disabled={selectedPantry.size === 0}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary disabled:opacity-40 transition-colors"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    清空已选 ({selectedPantry.size})
                  </button>
                </div>

                {/* 一键场景预设 */}
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-medium text-text-muted">快捷场景：</span>
                  {QUICK_PANTRY_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => applyPantryPreset(preset.id)}
                      title={preset.description}
                      className="rounded-lg border border-accent/35 bg-accent/10 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>

                {/* 品质模式 + 厨具 + 排序 */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border/60 py-3">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-medium text-text-muted mr-1">材料品质</span>
                    {(
                      [
                        { id: 'normal_only', label: '仅普通材料（零紫/金）' },
                        { id: 'up_to_purple', label: '含特优(紫)材料' },
                        { id: 'ignore', label: '不限品质' },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setPantryQualityMode(m.id)}
                        className={clsx(
                          'rounded-lg px-2.5 py-1 text-xs font-medium border transition-colors',
                          pantryQualityMode === m.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => setPantryAppliance('all')}
                        className={clsx(
                          'rounded-lg px-2 py-1 text-xs font-medium border transition-colors',
                          pantryAppliance === 'all'
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover',
                        )}
                      >
                        全厨具
                      </button>
                      {COOKING_APPLIANCES.map((app) => (
                        <button
                          key={app.id}
                          type="button"
                          onClick={() => setPantryAppliance(app.id)}
                          className={clsx(
                            'rounded-lg px-2 py-1 text-xs font-medium border transition-colors',
                            pantryAppliance === app.id
                              ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                              : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover',
                          )}
                        >
                          {app.label}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1 rounded-lg border border-border/70 bg-bg-secondary p-0.5">
                      {(
                        [
                          { id: 'stamina_desc', label: '力气优先' },
                          { id: 'efficiency_desc', label: '性价比优先' },
                        ] as const
                      ).map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => setPantrySort(s.id)}
                          className={clsx(
                            'rounded-md px-2 py-1 text-xs font-medium transition-colors',
                            pantrySort === s.id
                              ? 'bg-accent text-on-accent font-semibold'
                              : 'text-text-secondary hover:text-text-primary',
                          )}
                        >
                          {s.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* 食材分组勾选 */}
                <div className="space-y-3">
                  {PANTRY_GROUPS.map((group) => {
                    const opts = PANTRY_OPTIONS.filter((o) => o.group === group.id);
                    return (
                      <div key={group.id} className="space-y-1.5">
                        <div className="text-xs font-semibold text-text-secondary">
                          {group.label}
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {opts.map((opt) => {
                            const active = selectedPantry.has(opt.id);
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                onClick={() => togglePantryItem(opt.id)}
                                className={clsx(
                                  'inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors',
                                  active
                                    ? 'border-accent bg-accent text-on-accent font-semibold'
                                    : opt.isCategory
                                      ? 'border-dashed border-border bg-bg-secondary text-text-primary hover:border-accent/45 hover:bg-bg-hover'
                                      : 'border-border/70 bg-bg-secondary text-text-secondary hover:border-accent/45 hover:bg-bg-hover hover:text-text-primary',
                                )}
                              >
                                {active && <Check className="h-3 w-3 shrink-0" />}
                                <span>{opt.label}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* 立即可做结果 */}
              <div className="rounded-2xl border border-accent/35 bg-accent/8 p-5 space-y-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <UtensilsCrossed className="h-4.5 w-4.5 text-accent" />
                    <h3 className="text-base font-bold text-text-primary">
                      立即可做的料理（{pantryResult.craftable.length} 道）
                    </h3>
                  </div>
                  {pantryQualityMode === 'normal_only' && pantryResult.craftable.length > 0 && (
                    <span className="text-xs text-text-secondary">
                      全部无需紫/金稀有材料，可直接用于日常挂机补给
                    </span>
                  )}
                </div>

                {selectedPantry.size === 0 ? (
                  <p className="text-sm text-text-secondary">
                    请先勾选手头拥有的食材，或点击上方「钓鱼巡逻自给 / 赶海巡逻自给」一键预设查看可做食谱。
                  </p>
                ) : pantryResult.craftable.length > 0 ? (
                  <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
                    {pantryResult.craftable.map((recipe) => (
                      <RecipeCard
                        key={recipe.id}
                        recipe={recipe}
                        isOwned={owned.has(recipe.id)}
                        onToggleOwned={toggleOwned}
                      />
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-text-secondary">
                    当前勾选项与品质限制下暂无完全匹配的菜谱，可尝试切换为「含特优(紫)材料」或再补充 1 种基础食材。
                  </p>
                )}
              </div>

              {/* 只差 1 种食材即可制作 */}
              {selectedPantry.size > 0 && pantryResult.almostReady.length > 0 && (
                <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-base font-bold text-text-primary">
                        只差 1 种食材即可制作（{pantryResult.almostReady.length} 道）
                      </h3>
                      <p className="mt-0.5 text-xs text-text-secondary">
                        高亮橙色标签为缺少的那一项食材，补齐即可解锁对应回体或 Buff 菜品。
                      </p>
                    </div>
                    {pantryResult.almostReady.length > 8 && (
                      <button
                        type="button"
                        onClick={() => setShowAllAlmostReady((v) => !v)}
                        className="text-xs font-semibold text-accent hover:underline"
                      >
                        {showAllAlmostReady
                          ? '收起部分结果'
                          : `展开全部 ${pantryResult.almostReady.length} 道`}
                      </button>
                    )}
                  </div>

                  <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
                    {visibleAlmostReady.map(({ recipe, missingSlots }) => (
                      <RecipeCard
                        key={recipe.id}
                        recipe={recipe}
                        isOwned={owned.has(recipe.id)}
                        onToggleOwned={toggleOwned}
                        missingSlots={missingSlots}
                      />
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ── Tab 3: 图鉴收集进度 ── */}
          {tab === 'collection' && (
            <div className="space-y-5">
              {/* 总进度横幅 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-bold text-text-primary">全料理图鉴收集进度</h3>
                    <p className="mt-0.5 text-xs text-text-secondary">
                      勾选你已在游戏内解锁的食谱，记录自动保存在本地，软件更新不会清空。
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-lg font-bold text-accent tabular-nums">
                      {owned.size} / {totalRecipes}
                      <span className="ml-1.5 text-sm font-semibold text-text-secondary">
                        ({ownedPercent}%)
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={markZeroRareOwned}
                      className="rounded-lg border border-accent/35 bg-accent/10 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                    >
                      全选零稀有基础菜
                    </button>
                    <button
                      type="button"
                      onClick={() => setOwned(new Set())}
                      disabled={owned.size === 0}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary disabled:opacity-40 transition-colors"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      清空进度
                    </button>
                  </div>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                  <div
                    className="h-full rounded-full bg-accent transition-all duration-300"
                    style={{ width: `${ownedPercent}%` }}
                  />
                </div>

                {/* 按厨具汇总 */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 pt-1">
                  {applianceStats.map((stat) => (
                    <div
                      key={stat.id}
                      className="rounded-xl border border-border/70 bg-bg-secondary/70 p-3 space-y-2"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-text-primary">{stat.label}</span>
                        <span className="tabular-nums text-text-secondary">
                          {stat.owned} / {stat.total} ({stat.percent}%)
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                        <div
                          className={clsx(
                            'h-full rounded-full transition-all duration-200',
                            stat.owned === stat.total ? 'bg-success' : 'bg-accent',
                          )}
                          style={{ width: `${stat.percent}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* 分类筛选 + 仅看未收集 */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setCollectionCategory('all')}
                    className={clsx(
                      'rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors border',
                      collectionCategory === 'all'
                        ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                        : 'bg-bg-primary text-text-secondary border-border hover:bg-bg-hover hover:text-text-primary',
                    )}
                  >
                    全部分类
                  </button>
                  {DISH_CATEGORIES.map((cat) => (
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

                <button
                  type="button"
                  onClick={() => setCollectionUnownedOnly((v) => !v)}
                  className={clsx(
                    'rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors',
                    collectionUnownedOnly
                      ? 'border-accent/50 bg-accent/15 text-accent font-semibold'
                      : 'border-border bg-bg-primary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                  )}
                >
                  仅看未解锁
                </button>
              </div>

              {/* 分组勾选表 */}
              <div className="space-y-4">
                {collectionCategories.map((cat) => {
                  const list = CUISINE_RECIPES.filter((r) => r.category === cat.id);
                  const catOwned = list.filter((r) => owned.has(r.id)).length;
                  const allOwned = catOwned === list.length;
                  const pct = Math.round((catOwned / Math.max(1, list.length)) * 100);
                  const visibleList = collectionUnownedOnly
                    ? list.filter((r) => !owned.has(r.id))
                    : list;

                  return (
                    <div
                      key={cat.id}
                      className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5">
                          <span className="text-base font-semibold text-text-primary">
                            {cat.label}
                          </span>
                          <span
                            className={clsx(
                              'rounded-full px-2.5 py-0.5 text-xs font-semibold tabular-nums',
                              allOwned
                                ? 'bg-success/15 text-success'
                                : 'bg-bg-tertiary text-text-secondary',
                            )}
                          >
                            {catOwned} / {list.length}
                          </span>
                          <span className="text-xs text-text-muted hidden sm:inline">
                            {cat.hint}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => setCategoryOwnedAll(cat.id, !allOwned)}
                          className="text-xs font-semibold text-accent hover:underline"
                        >
                          {allOwned ? '取消全选' : '全选本分类'}
                        </button>
                      </div>

                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                        <div
                          className={clsx(
                            'h-full rounded-full transition-all duration-200',
                            allOwned ? 'bg-success' : 'bg-accent',
                          )}
                          style={{ width: `${pct}%` }}
                        />
                      </div>

                      {visibleList.length > 0 ? (
                        <div className="flex flex-wrap gap-2">
                          {visibleList.map((recipe) => {
                            const checked = owned.has(recipe.id);
                            return (
                              <button
                                key={recipe.id}
                                type="button"
                                onClick={() => toggleOwned(recipe.id)}
                                title={`${getApplianceLabel(recipe.appliance)} · ${
                                  recipe.stamina !== null ? `+${recipe.stamina} 力气` : '体力待补充'
                                } · ${recipe.ingredients.map((s) => s.label).join(' + ')}${
                                  recipe.note ? `（${recipe.note}）` : ''
                                }`}
                                className={clsx(
                                  'inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs transition-all',
                                  checked
                                    ? 'border-success/55 bg-success/12 text-text-primary font-semibold'
                                    : 'border-border bg-bg-secondary text-text-secondary hover:border-accent/40 hover:text-text-primary',
                                )}
                              >
                                <span
                                  className={clsx(
                                    'h-2 w-2 rounded-full shrink-0',
                                    recipe.quality === 'gold' && 'bg-amber-400',
                                    recipe.quality === 'purple' && 'bg-purple-400',
                                    recipe.quality === 'normal' && 'bg-emerald-400',
                                  )}
                                />
                                <span>{recipe.name}</span>
                                <span className="text-[11px] text-text-muted">
                                  {getApplianceLabel(recipe.appliance)}
                                </span>
                                {checked && <Check className="h-3.5 w-3.5 text-success shrink-0" />}
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="text-xs text-success font-medium">
                          本分类已全部解锁完成！
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

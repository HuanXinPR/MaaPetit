/**
 * 《星布谷地》（Petit Planet）花朵杂交数据、路线反查、网格判定与最优阵型计算引擎。
 *
 * 杂交规则：
 * - 花朵十字 4 邻域至少存在 1 个空位时，才会参与当天杂交判定；
 * - 满足空位条件的花朵会与其九宫格 8 邻域内所有可配对的同花系花朵各产生 1 次判定；
 * - 浇水加成（核验自客户端官方配置表 BFlowerGuestWaterParticipCfg / BFlowerNpcWaterParticipCfg）：
 *   好友帮浇水 1~4 次：+10% / +25% / +35% / +45%
 *   友邻(NPC)帮浇水 1~4 次：+15% / +25% / +35% / +50%
 */

export type FlowerCategoryId = 'permanent' | 'starsea' | 'seasonal';

export type FlowerFamilyId =
  | 'daisy'
  | 'moon_rose'
  | 'lily'
  | 'sunflower'
  | 'king_protea'
  | 'amaryllis'
  | 'dahlia'
  | 'bellflower'
  | 'violet'
  | 'canna'
  | 'portulaca'
  | 'agapanthus'
  | 'winter_adonis';

export type FlowerColorId =
  | 'white'
  | 'yellow'
  | 'teal'
  | 'champagne'
  | 'lime'
  | 'deep_violet'
  | 'pink'
  | 'blue'
  | 'mauve'
  | 'cream'
  | 'black_velvet'
  | 'golden_yellow'
  | 'red'
  | 'tangerine'
  | 'green'
  | 'pastel_pink'
  | 'purple'
  | 'blush'
  | 'russet'
  | 'sunset'
  | 'orange'
  | 'canary'
  | 'amethyst'
  | 'coral'
  | 'sky_blue'
  | 'rose_pink'
  | 'starlace'
  | 'fuchsia'
  | 'primrose'
  | 'twilight'
  | 'night_star'
  | 'saffron'
  | 'blue_and_white'
  | 'baby_blue'
  | 'frostwhite'
  | 'jade_gold'
  | 'pink_sunset';

export interface FlowerFamilyDef {
  id: FlowerFamilyId;
  name: string;
  category: FlowerCategoryId;
}

export interface FlowerRecipe {
  id: string;
  family: FlowerFamilyId;
  parentA: FlowerColorId;
  parentB: FlowerColorId;
  result: FlowerColorId;
}

export interface FlowerPlantCell {
  family: FlowerFamilyId;
  color: FlowerColorId;
}

export interface CellEvalResult {
  judgments: number;
  blocked: boolean;
  producedColors: FlowerColorId[];
}

export interface GardenEvaluation {
  totalJudgments: number;
  plantedCount: number;
  blockedCount: number;
  perCell: CellEvalResult[];
  outcomeCounts: Array<{ family: FlowerFamilyId; color: FlowerColorId; judgments: number }>;
}

export interface BreedingTreeNode {
  family: FlowerFamilyId;
  color: FlowerColorId;
  isBase: boolean;
  recipes: Array<{
    recipe: FlowerRecipe;
    parentA: BreedingTreeNode;
    parentB: BreedingTreeNode;
  }>;
}

export const FLOWER_CATEGORIES: ReadonlyArray<{ id: FlowerCategoryId | 'all'; label: string }> = [
  { id: 'all', label: '全部花系' },
  { id: 'permanent', label: '常驻花卉' },
  { id: 'starsea', label: '星海花种' },
  { id: 'seasonal', label: '赛季限定' },
];

export const FLOWER_FAMILIES: readonly FlowerFamilyDef[] = [
  { id: 'daisy', name: '雏菊', category: 'permanent' },
  { id: 'moon_rose', name: '月季', category: 'permanent' },
  { id: 'lily', name: '百合', category: 'permanent' },
  { id: 'sunflower', name: '向日葵', category: 'permanent' },
  { id: 'king_protea', name: '帝王花', category: 'permanent' },
  { id: 'amaryllis', name: '朱顶红', category: 'permanent' },
  { id: 'dahlia', name: '小丽花', category: 'starsea' },
  { id: 'bellflower', name: '风铃草', category: 'starsea' },
  { id: 'violet', name: '紫罗兰', category: 'starsea' },
  { id: 'canna', name: '美人蕉', category: 'starsea' },
  { id: 'portulaca', name: '马齿苋', category: 'starsea' },
  { id: 'agapanthus', name: '百子莲', category: 'starsea' },
  { id: 'winter_adonis', name: '冰凌花', category: 'seasonal' },
];

export const WATER_BONUS_INFO = {
  guest: [
    { count: 1, percent: 10 },
    { count: 2, percent: 25 },
    { count: 3, percent: 35 },
    { count: 4, percent: 45 },
  ],
  npc: [
    { count: 1, percent: 15 },
    { count: 2, percent: 25 },
    { count: 3, percent: 35 },
    { count: 4, percent: 50 },
  ],
} as const;

const FAMILY_COLOR_NAMES: Partial<Record<FlowerFamilyId, Partial<Record<FlowerColorId, string>>>> = {
  bellflower: { coral: '浅粉', sky_blue: '淡蓝', rose_pink: '绯粉', starlace: '星漫' },
  amaryllis: { orange: '橘' },
  winter_adonis: { sky_blue: '浅蓝' },
  agapanthus: { baby_blue: '摇篮' },
  violet: { fuchsia: '嫣红', primrose: '鹅黄', twilight: '嫣夜' },
};

const COLOR_NAMES: Record<FlowerColorId, string> = {
  white: '白',
  yellow: '黄',
  teal: '青',
  champagne: '香槟',
  lime: '青夏',
  deep_violet: '堇紫',
  pink: '粉',
  blue: '蓝',
  mauve: '紫霞',
  cream: '奶黄',
  black_velvet: '黑绒',
  golden_yellow: '灿黄',
  red: '红',
  tangerine: '炽橙',
  green: '绿',
  pastel_pink: '淡粉',
  purple: '紫',
  blush: '奶桃',
  russet: '瑰茶',
  sunset: '炽霞',
  orange: '橙',
  canary: '雀黄',
  amethyst: '嫣紫',
  coral: '浅粉',
  sky_blue: '淡蓝',
  rose_pink: '绯粉',
  starlace: '星漫',
  fuchsia: '嫣红',
  primrose: '鹅黄',
  twilight: '嫣夜',
  night_star: '星什',
  saffron: '炽金',
  blue_and_white: '蓝白',
  baby_blue: '宝蓝',
  frostwhite: '寒霜',
  jade_gold: '玉金',
  pink_sunset: '霞粉',
};

export const COLOR_SWATCHES: Record<FlowerColorId, { bg: string; fg: string; accent?: string }> = {
  white: { bg: '#f4f6f9', fg: '#2b3340' },
  yellow: { bg: '#f5d24e', fg: '#3d2d06' },
  teal: { bg: '#3cb8a8', fg: '#ffffff' },
  champagne: { bg: '#ead2a8', fg: '#443012' },
  lime: { bg: '#9ad85c', fg: '#1f360a' },
  deep_violet: { bg: '#5a3f9c', fg: '#ffffff' },
  pink: { bg: '#f398b8', fg: '#4a1428' },
  blue: { bg: '#4b8be8', fg: '#ffffff' },
  mauve: { bg: '#a478c4', fg: '#ffffff' },
  cream: { bg: '#f7e7a8', fg: '#47360d' },
  black_velvet: { bg: '#2b2633', fg: '#f4e6ff', accent: '#7c4d94' },
  golden_yellow: { bg: '#f4b728', fg: '#3e2902' },
  red: { bg: '#dc4545', fg: '#ffffff' },
  tangerine: { bg: '#f27830', fg: '#ffffff' },
  green: { bg: '#4aa865', fg: '#ffffff' },
  pastel_pink: { bg: '#f8bdd0', fg: '#4c1b2c' },
  purple: { bg: '#8458c9', fg: '#ffffff' },
  blush: { bg: '#f7b6a8', fg: '#4e2018' },
  russet: { bg: '#a84d3a', fg: '#ffffff' },
  sunset: { bg: '#e86652', fg: '#ffffff', accent: '#f5b74c' },
  orange: { bg: '#ee8833', fg: '#ffffff' },
  canary: { bg: '#f7df65', fg: '#3f3205' },
  amethyst: { bg: '#a855c9', fg: '#ffffff' },
  coral: { bg: '#f49a96', fg: '#4d1917' },
  sky_blue: { bg: '#88c9f9', fg: '#14334d' },
  rose_pink: { bg: '#e35d8a', fg: '#ffffff' },
  starlace: { bg: '#7aa7f5', fg: '#ffffff', accent: '#f6d687' },
  fuchsia: { bg: '#d63e78', fg: '#ffffff' },
  primrose: { bg: '#f4e684', fg: '#3d3408' },
  twilight: { bg: '#504282', fg: '#ffffff', accent: '#e089b8' },
  night_star: { bg: '#2f3d73', fg: '#f8e6a2', accent: '#80b6ff' },
  saffron: { bg: '#e89d22', fg: '#3c2503' },
  blue_and_white: { bg: '#7cb5f2', fg: '#162d47', accent: '#ffffff' },
  baby_blue: { bg: '#4c96e6', fg: '#ffffff' },
  frostwhite: { bg: '#dceeff', fg: '#1e3954' },
  jade_gold: { bg: '#b4c964', fg: '#2b340c', accent: '#f0c659' },
  pink_sunset: { bg: '#f07fa4', fg: '#ffffff', accent: '#f7bc6c' },
};

const RAW_RECIPES: ReadonlyArray<[FlowerFamilyId, FlowerColorId, FlowerColorId, FlowerColorId]> = [
  ['daisy', 'white', 'yellow', 'champagne'],
  ['daisy', 'teal', 'teal', 'lime'],
  ['daisy', 'champagne', 'lime', 'deep_violet'],

  ['moon_rose', 'pink', 'blue', 'mauve'],
  ['moon_rose', 'teal', 'teal', 'cream'],
  ['moon_rose', 'mauve', 'mauve', 'black_velvet'],

  ['lily', 'yellow', 'white', 'golden_yellow'],
  ['lily', 'teal', 'teal', 'mauve'],
  ['lily', 'mauve', 'mauve', 'black_velvet'],

  ['sunflower', 'yellow', 'red', 'tangerine'],
  ['sunflower', 'green', 'green', 'cream'],
  ['sunflower', 'tangerine', 'cream', 'pastel_pink'],

  ['king_protea', 'purple', 'white', 'blush'],
  ['king_protea', 'red', 'red', 'russet'],
  ['king_protea', 'russet', 'russet', 'sunset'],

  ['amaryllis', 'red', 'white', 'blush'],
  ['amaryllis', 'orange', 'orange', 'canary'],
  ['amaryllis', 'canary', 'canary', 'lime'],

  ['dahlia', 'yellow', 'teal', 'cream'],
  ['dahlia', 'yellow', 'orange', 'pastel_pink'],
  ['dahlia', 'cream', 'pastel_pink', 'blush'],
  ['dahlia', 'pastel_pink', 'pastel_pink', 'amethyst'],

  ['bellflower', 'white', 'white', 'coral'],
  ['bellflower', 'yellow', 'teal', 'sky_blue'],
  ['bellflower', 'yellow', 'coral', 'rose_pink'],
  ['bellflower', 'rose_pink', 'sky_blue', 'starlace'],

  ['violet', 'purple', 'pink', 'fuchsia'],
  ['violet', 'pink', 'teal', 'primrose'],
  ['violet', 'purple', 'fuchsia', 'twilight'],
  ['violet', 'twilight', 'twilight', 'black_velvet'],
  ['violet', 'primrose', 'twilight', 'night_star'],

  ['canna', 'red', 'orange', 'blush'],
  ['canna', 'yellow', 'yellow', 'saffron'],
  ['canna', 'saffron', 'saffron', 'jade_gold'],
  ['canna', 'blush', 'jade_gold', 'champagne'],

  ['portulaca', 'purple', 'white', 'fuchsia'],
  ['portulaca', 'purple', 'yellow', 'tangerine'],
  ['portulaca', 'white', 'fuchsia', 'blush'],
  ['portulaca', 'yellow', 'blush', 'sunset'],
  ['portulaca', 'blush', 'blush', 'pink_sunset'],

  ['agapanthus', 'blue', 'white', 'blue_and_white'],
  ['agapanthus', 'purple', 'white', 'blush'],
  ['agapanthus', 'white', 'blue_and_white', 'baby_blue'],
  ['agapanthus', 'purple', 'blush', 'black_velvet'],

  ['winter_adonis', 'orange', 'white', 'cream'],
  ['winter_adonis', 'red', 'white', 'blush'],
  ['winter_adonis', 'white', 'cream', 'sky_blue'],
  ['winter_adonis', 'white', 'sky_blue', 'frostwhite'],
];

export const FLOWER_RECIPES: readonly FlowerRecipe[] = RAW_RECIPES.map(
  ([family, parentA, parentB, result], idx) => ({
    id: `${family}:${parentA}+${parentB}->${result}#${idx}`,
    family,
    parentA,
    parentB,
    result,
  }),
);

export function flowerKey(family: FlowerFamilyId, color: FlowerColorId): string {
  return `${family}:${color}`;
}

export function getFamilyDef(family: FlowerFamilyId): FlowerFamilyDef {
  return FLOWER_FAMILIES.find((f) => f.id === family) ?? FLOWER_FAMILIES[0];
}

export function getColorName(family: FlowerFamilyId, color: FlowerColorId): string {
  return FAMILY_COLOR_NAMES[family]?.[color] ?? COLOR_NAMES[color];
}

export function getFlowerDisplayName(family: FlowerFamilyId, color: FlowerColorId): string {
  return `${getColorName(family, color)}${getFamilyDef(family).name}`;
}

export function getFamilyRecipes(family: FlowerFamilyId): FlowerRecipe[] {
  return FLOWER_RECIPES.filter((r) => r.family === family);
}

/** 获取某花系的全部颜色及其杂交代数（0=基础色，1=一代，2=二代…） */
export function getFamilyColorTiers(
  family: FlowerFamilyId,
): Array<{ color: FlowerColorId; generation: number }> {
  const recipes = getFamilyRecipes(family);
  const allColors = new Set<FlowerColorId>();
  const resultColors = new Set<FlowerColorId>();
  for (const r of recipes) {
    allColors.add(r.parentA);
    allColors.add(r.parentB);
    allColors.add(r.result);
    resultColors.add(r.result);
  }
  const gen = new Map<FlowerColorId, number>();
  for (const c of allColors) {
    if (!resultColors.has(c)) gen.set(c, 0);
  }
  for (let pass = 0; pass < 6; pass++) {
    for (const r of recipes) {
      const ga = gen.get(r.parentA);
      const gb = gen.get(r.parentB);
      if (ga !== undefined && gb !== undefined) {
        const next = Math.max(ga, gb) + 1;
        const prev = gen.get(r.result);
        if (prev === undefined || next < prev) {
          gen.set(r.result, next);
        }
      }
    }
  }
  return Array.from(allColors)
    .map((color) => ({ color, generation: gen.get(color) ?? 1 }))
    .sort((a, b) => a.generation - b.generation);
}

/** 递归构建目标花色的多代繁育路径树 */
export function buildBreedingTree(
  family: FlowerFamilyId,
  color: FlowerColorId,
  visited: Set<FlowerColorId> = new Set(),
): BreedingTreeNode {
  const recipes = getFamilyRecipes(family).filter((r) => r.result === color);
  if (recipes.length === 0 || visited.has(color)) {
    return { family, color, isBase: recipes.length === 0, recipes: [] };
  }
  const nextVisited = new Set(visited);
  nextVisited.add(color);
  return {
    family,
    color,
    isBase: false,
    recipes: recipes.map((recipe) => ({
      recipe,
      parentA: buildBreedingTree(family, recipe.parentA, nextVisited),
      parentB: buildBreedingTree(family, recipe.parentB, nextVisited),
    })),
  };
}

function findMatchingRecipes(
  a: FlowerPlantCell,
  b: FlowerPlantCell,
): FlowerRecipe[] {
  if (a.family !== b.family) return [];
  return FLOWER_RECIPES.filter(
    (r) =>
      r.family === a.family &&
      ((r.parentA === a.color && r.parentB === b.color) ||
        (r.parentA === b.color && r.parentB === a.color)),
  );
}

/** 按游戏真实规则计算整块花田的杂交判定次数与产出分布 */
export function evaluateGarden(
  rows: number,
  cols: number,
  cells: ReadonlyArray<FlowerPlantCell | null>,
): GardenEvaluation {
  const total = rows * cols;
  const perCell: CellEvalResult[] = new Array(total);
  let totalJudgments = 0;
  let plantedCount = 0;
  let blockedCount = 0;
  const outcomeMap = new Map<string, { family: FlowerFamilyId; color: FlowerColorId; judgments: number }>();

  const isEmpty = (r: number, c: number) =>
    r >= 0 && r < rows && c >= 0 && c < cols && cells[r * cols + c] === null;

  for (let i = 0; i < total; i++) {
    const plant = cells[i];
    if (!plant) {
      perCell[i] = { judgments: 0, blocked: false, producedColors: [] };
      continue;
    }
    plantedCount++;
    const r = Math.floor(i / cols);
    const c = i % cols;
    const hasOpenCross =
      isEmpty(r - 1, c) || isEmpty(r + 1, c) || isEmpty(r, c - 1) || isEmpty(r, c + 1);
    if (!hasOpenCross) {
      blockedCount++;
      perCell[i] = { judgments: 0, blocked: true, producedColors: [] };
      continue;
    }
    let count = 0;
    const produced = new Set<FlowerColorId>();
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
        const neighbor = cells[nr * cols + nc];
        if (!neighbor) continue;
        const matches = findMatchingRecipes(plant, neighbor);
        if (matches.length === 0) continue;
        count++;
        totalJudgments++;
        for (const m of matches) {
          produced.add(m.result);
          const key = flowerKey(m.family, m.result);
          const existing = outcomeMap.get(key);
          if (existing) {
            existing.judgments++;
          } else {
            outcomeMap.set(key, { family: m.family, color: m.result, judgments: 1 });
          }
        }
      }
    }
    perCell[i] = { judgments: count, blocked: false, producedColors: Array.from(produced) };
  }

  const outcomeCounts = Array.from(outcomeMap.values()).sort((a, b) => b.judgments - a.judgments);
  return { totalJudgments, plantedCount, blockedCount, perCell, outcomeCounts };
}

/** 快速评估只含目标配对（parentA + parentB）的网格分数，用于一键最优阵型求解 */
function scorePairLayout(
  rows: number,
  cols: number,
  grid: Int8Array, // 0=empty, 1=A, 2=B (when selfCross, only 0 and 1)
  selfCross: boolean,
): { judgments: number; planted: number } {
  let judgments = 0;
  let planted = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = grid[r * cols + c];
      if (v === 0) continue;
      planted++;
      const openCross =
        (r > 0 && grid[(r - 1) * cols + c] === 0) ||
        (r + 1 < rows && grid[(r + 1) * cols + c] === 0) ||
        (c > 0 && grid[r * cols + (c - 1)] === 0) ||
        (c + 1 < cols && grid[r * cols + (c + 1)] === 0);
      if (!openCross) continue;
      const want = selfCross ? 1 : v === 1 ? 2 : 1;
      for (let dr = -1; dr <= 1; dr++) {
        const nr = r + dr;
        if (nr < 0 || nr >= rows) continue;
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const nc = c + dc;
          if (nc < 0 || nc >= cols) continue;
          if (grid[nr * cols + nc] === want) judgments++;
        }
      }
    }
  }
  return { judgments, planted };
}

/**
 * 一键为指定花田尺寸和目标配方生成高判定次数的最优阵型。
 *
 * 结合 6 种经典密铺空位晶格（含稀疏骑士晶格 (r+2c)%5==k）作为多起点，
 * 再执行确定性局部坐标上升优化，在 <5ms 内逼近或达到数学最优判定数。
 */
export function generateOptimalLayout(
  rows: number,
  cols: number,
  family: FlowerFamilyId,
  parentA: FlowerColorId,
  parentB: FlowerColorId,
): Array<FlowerPlantCell | null> {
  const total = rows * cols;
  const selfCross = parentA === parentB;
  const candidates: Int8Array[] = [];

  const makeSeed = (isEmptyFn: (r: number, c: number) => boolean, colorFn: (r: number, c: number) => number) => {
    const g = new Int8Array(total);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        g[r * cols + c] = isEmptyFn(r, c) ? 0 : selfCross ? 1 : colorFn(r, c);
      }
    }
    candidates.push(g);
  };

  // 1. 骑士覆盖稀疏空位晶格（每 5 格仅留 1 空位即可覆盖所有十字邻域！）
  for (let shift = 0; shift < 5; shift++) {
    makeSeed((r, c) => (r + 2 * c) % 5 === shift, (r, c) => ((r + c) % 2 === 0 ? 1 : 2));
    makeSeed((r, c) => (r + 2 * c) % 5 === shift, (r) => (r % 2 === 0 ? 1 : 2));
    makeSeed((r, c) => (r + 2 * c) % 5 === shift, (_, c) => (c % 2 === 0 ? 1 : 2));
  }
  // 2. 每 3 行/列一条空位通道（高密度条带阵）
  for (let shift = 0; shift < 3; shift++) {
    makeSeed((r) => r % 3 === shift, (r, c) => ((r + c) % 2 === 0 ? 1 : 2));
    makeSeed((_, c) => c % 3 === shift, (r, c) => ((r + c) % 2 === 0 ? 1 : 2));
    makeSeed((r) => r % 3 === shift, (_, c) => (c % 2 === 0 ? 1 : 2));
    makeSeed((_, c) => c % 3 === shift, (r) => (r % 2 === 0 ? 1 : 2));
  }
  // 3. 棋盘格基准阵
  makeSeed((r, c) => (r + c) % 2 === 0, (r) => (r % 2 === 0 ? 1 : 2));

  const values: number[] = selfCross ? [0, 1] : [0, 1, 2];
  let bestGrid = candidates[0];
  let bestScore = scorePairLayout(rows, cols, bestGrid, selfCross);

  for (const seed of candidates) {
    const cur = new Int8Array(seed);
    let curScore = scorePairLayout(rows, cols, cur, selfCross);
    // 局部坐标上升微调（最多 3 轮，快速收口边界格子）
    for (let pass = 0; pass < 3; pass++) {
      let improved = false;
      for (let i = 0; i < total; i++) {
        const orig = cur[i];
        let bestVal = orig;
        let localBest = curScore;
        for (const v of values) {
          if (v === orig) continue;
          cur[i] = v;
          const sc = scorePairLayout(rows, cols, cur, selfCross);
          if (
            sc.judgments > localBest.judgments ||
            (sc.judgments === localBest.judgments && sc.planted < localBest.planted)
          ) {
            localBest = sc;
            bestVal = v;
          }
        }
        cur[i] = bestVal;
        if (bestVal !== orig) {
          curScore = localBest;
          improved = true;
        }
      }
      if (!improved) break;
    }
    if (
      curScore.judgments > bestScore.judgments ||
      (curScore.judgments === bestScore.judgments && curScore.planted < bestScore.planted)
    ) {
      bestScore = curScore;
      bestGrid = cur;
    }
  }

  return Array.from(bestGrid, (v) =>
    v === 0 ? null : { family, color: v === 1 ? parentA : parentB },
  );
}

/** 找出当前已解锁花色中「可直接一步杂交出、但尚未解锁」的新花配方 */
export function getNextUnlockableRecipes(ownedKeys: ReadonlySet<string>): FlowerRecipe[] {
  return FLOWER_RECIPES.filter(
    (r) =>
      ownedKeys.has(flowerKey(r.family, r.parentA)) &&
      ownedKeys.has(flowerKey(r.family, r.parentB)) &&
      !ownedKeys.has(flowerKey(r.family, r.result)),
  );
}

/** 返回全部花系的默认基础色（商店/野外可直接获得的初代花） */
export function getAllBaseFlowerKeys(): string[] {
  const keys: string[] = [];
  for (const fam of FLOWER_FAMILIES) {
    for (const tier of getFamilyColorTiers(fam.id)) {
      if (tier.generation === 0) {
        keys.push(flowerKey(fam.id, tier.color));
      }
    }
  }
  return keys;
}

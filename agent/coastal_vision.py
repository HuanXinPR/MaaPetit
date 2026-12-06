"""Registration-free OpenCV vision helpers for top-down coastal patrol fishing.

Provides four geometry- and optics-based detectors normalized to 1280x720:
1. `segment_open_ocean`: Segments deep fish-bearing ocean (strongly red-absorbed
   high-saturation cyan-blue water) while rejecting shallow green coral flats,
   dry/wet beach sand, rocks, and wooden piers.
2. `analyze_coastline`: Tracks the shoreline drop-off boundary on either side
   (`"left"` or `"right"`) and computes a pure-pursuit lookahead steering error
   so the character walks smoothly along curved coasts and shoals.
3. `detect_fish_shadows`: Finds dark single-fish silhouettes and fish schools
   inside the open ocean via local green-channel background subtraction.
4. `detect_cast_reticle`: Locates the held-LMB cast target indicator using
   high-pass bobber template matching + elliptical ring continuity to classify
   `"hit"` (solid glowing ring locked onto fish), `"miss"` (dashed ring on open
   water), or `"red"` (invalid hollow red ring on land).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from daily.runtime import RESOURCE


COAST_RED_LINE_ROI = (80, 100, 1120, 480)
PLAYER_SCREEN_CENTER = (640.0, 420.0)

_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_MATCH_THRESHOLD = 0.56
_ELLIPSE_THETAS = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
_ELLIPSE_COS = np.cos(_ELLIPSE_THETAS)
_ELLIPSE_SIN = np.sin(_ELLIPSE_THETAS)
_RED_THETAS = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
_RED_COS = np.cos(_RED_THETAS)
_RED_SIN = np.sin(_RED_THETAS)
_BEACON_THETAS = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
_BEACON_COS = np.cos(_BEACON_THETAS)
_BEACON_SIN = np.sin(_BEACON_THETAS)

_MICRO_SWEEP_OFFSETS: tuple[tuple[int, int], ...] = (
    (42, 0),      # 东（右）
    (28, -32),    # 东北（右上斜向鱼头）
    (-28, -32),   # 西北（左上斜向鱼头）
    (-42, 0),     # 西（左）
    (-28, 32),    # 西南（左下斜向鱼头）
    (28, 32),     # 东南（右下斜向鱼头）
)

# Relative water-scan sweep for stationary fishing when no fish shadow is pre-localized.
# In Petit Planet, ~3.5-4.5 relative mouse counts move the reticle ~1 px on 1280x720, so
# ~280 counts steps ~70 px (~1 reticle radius) without skipping over a fish.
_STATIONARY_SWEEP_DELTAS: tuple[tuple[int, int], ...] = (
    (-280, 0),
    (-280, 0),
    (0, -210),
    (280, 0),
    (280, 0),
    (280, 0),
    (280, 0),
    (0, 210),
    (-280, 0),
    (-280, 0),
    (0, 200),
    (-280, 0),
    (520, 0),
)


@dataclass(frozen=True)
class CoastlineState:
    ocean_side: str  # "left" | "right"
    ocean_ratio: float
    ahead_x: float | None
    side_x: float | None
    steer_err_x: float | None  # >0: steer right, <0: steer left
    ahead_rows: int
    side_rows: int
    has_ahead_coast: bool


@dataclass(frozen=True)
class BeachEdgeState:
    """内陆（雪地/草地）↔ 干沙滩分界线状态。"""

    land_side: str  # "left" | "right"
    land_ratio: float
    ahead_x: float | None
    side_x: float | None
    steer_err_x: float | None  # >0: steer right, <0: steer left
    ahead_rows: int
    side_rows: int
    has_ahead_edge: bool


@dataclass(frozen=True)
class BeachCollectible:
    """干沙滩上通过全天候 CIE LAB 局部显著度检出的贝壳 / 扇贝 / 海螺 / 珊瑚枝候选。"""

    cx: float
    cy: float
    area_px: int
    box: tuple[int, int, int, int]
    dist_to_player: float
    saliency: float


@dataclass(frozen=True)
class FishShadow:
    cx: float
    cy: float
    area_px: int
    peak_contrast: float
    box: tuple[int, int, int, int]
    dist_to_player: float
    is_gold: bool = False


FISH_TARGET_QUALITIES = ("all", "gold_priority", "gold_only")


def normalize_fish_target_quality(raw: object) -> str:
    """Normalize fish quality policy to `"all" | "gold_priority" | "gold_only"`."""
    val = str(raw or "all").strip().lower()
    return val if val in FISH_TARGET_QUALITIES else "all"


def select_fish_shadows(
    fishes: list[FishShadow],
    target_quality: str = "all",
) -> list[FishShadow]:
    """Filter and prioritize detected fish shadows according to `target_quality`.

    - `"all"`: keep original distance/size ranking.
    - `"gold_priority"`: place gold-rimmed high-quality fish shadows ahead of ordinary
      ones while preserving relative ordering within each tier.
    - `"gold_only"`: keep only gold-rimmed high-quality fish shadows.
    """
    policy = normalize_fish_target_quality(target_quality)
    if not fishes or policy == "all":
        return list(fishes)
    if policy == "gold_only":
        return [f for f in fishes if f.is_gold]
    gold = [f for f in fishes if f.is_gold]
    normal = [f for f in fishes if not f.is_gold]
    return gold + normal


@dataclass(frozen=True)
class ShoreFeatures:
    """Rotation- and translation-invariant ORB features on static shore scenery."""

    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None


_SHORE_ORB = cv2.ORB_create(nfeatures=500)
_SHORE_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


@dataclass(frozen=True)
class CastReticle:
    state: str  # "hit" | "miss" | "red"
    cx: int
    cy: int
    score: float
    coverage: float
    transitions: int
    inner_bright: int


@dataclass(frozen=True)
class AimResult:
    status: str  # "hit_cast" | "fallback_cast" | "cancelled" | "stamina" | "stopped"
    frame: object
    drop_xy: tuple[int, int] | None = None
    reason: str = ""  # "" | "hit" | "fallback" | "clamped" | "not_fish" | "timeout" | "no_reticle" | "stamina" | "stopped"


_HUD_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}
_SCALED_HUD_MASK_CACHE: dict[tuple[int, int, int, int], np.ndarray] = {}
_FISH_ONNX_MISSING: bool = False


def _cached_scaled_hud_mask(orig_h: int, orig_w: int, dst_h: int, dst_w: int) -> np.ndarray:
    """Return cached read-only HUD mask resized from `(orig_h, orig_w)` to `(dst_h, dst_w)`."""
    if orig_h == dst_h and orig_w == dst_w:
        return _cached_hud_mask(orig_h, orig_w)
    key = (int(orig_h), int(orig_w), int(dst_h), int(dst_w))
    cached = _SCALED_HUD_MASK_CACHE.get(key)
    if cached is None:
        base = _cached_hud_mask(orig_h, orig_w)
        resized = cv2.resize(base, (int(dst_w), int(dst_h)), interpolation=cv2.INTER_NEAREST)
        resized.setflags(write=False)
        _SCALED_HUD_MASK_CACHE[key] = resized
        return resized
    return cached


def _cached_hud_mask(h: int, w: int) -> np.ndarray:
    """Return cached read-only static HUD mask to avoid per-frame reallocations."""
    key = (int(h), int(w))
    cached = _HUD_MASK_CACHE.get(key)
    if cached is None:
        hud = np.zeros(key, dtype=np.uint8)
        hud[:90, :] = 255
        # 覆盖左上角完整任务追踪区（含星海岛长提示「该备忘事项需在返回星球后继续」，实测延伸至 x≈308）。
        hud[:245, :335] = 255
        hud[615:, :215] = 255
        hud[520:, 960:] = 255
        hud.setflags(write=False)
        _HUD_MASK_CACHE[key] = hud
        return hud
    return cached


def _build_top_safe_hud_mask(h: int, w: int, min_y: int) -> np.ndarray:
    """当 `min_y < 90` 时放开顶部中央纯水带 `[min_y:90, 210:960]`，仍遮蔽左上 Esc 与右上图标栏。"""
    hud = _cached_hud_mask(h, w).copy()
    if min_y < 90 and h >= 360 and w >= 640:
        hud[max(0, int(min_y)) : 90, 210:960] = 0
    return hud


def _fast_median(vals: np.ndarray, *, max_samples: int = 32768) -> float:
    """对大面积掩膜按等步长抽样求中位数（`<=32768` 时精确计算），避免单帧多次全图排序。"""
    n = int(vals.size)
    if n == 0:
        return 0.0
    if n > max_samples:
        vals = vals[:: max(1, n // max_samples)]
    return float(np.median(vals))


def build_hud_mask(h: int, w: int) -> np.ndarray:
    """Mask static HUD corners in 1280x720 (Esc/top bar, quest tracker, Q/C/Enter, Z/Tab)."""
    return _cached_hud_mask(h, w).copy()


def whiteness_highpass(bgr: np.ndarray, *, hsv: np.ndarray | None = None) -> np.ndarray:
    """Extract sharp white outlines invariant to cyan surf waves and deep-water gradients."""
    hsv_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    v = hsv_arr[:, :, 2].astype(np.float32)
    s = hsv_arr[:, :, 1].astype(np.float32)
    wmap = np.clip(v - 0.45 * s, 0.0, 255.0)
    h, w = wmap.shape[:2]
    # 0.5x 下采样高斯模糊近似 sigma=5.0（误差 <1 灰阶，提速 ~4x，源自 cbb3c92）。
    small = cv2.resize(wmap, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap - bg, 0.0, 255.0).astype(np.uint8)


def _fast_morph_close(mask: np.ndarray, ksize: int) -> np.ndarray:
    """Run large elliptical MORPH_CLOSE at 0.5x resolution (~8x faster on 720p, cbb3c92)."""
    h, w = mask.shape[:2]
    if h < 120 or w < 120 or ksize < 15:
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
    hk = max(3, (ksize // 2) | 1)
    small = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    closed = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
    )
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST)


def _fast_gaussian_sigma(arr: np.ndarray, sigma: float = 30.0, scale: int = 4) -> np.ndarray:
    """用 4× 下采样近似大半径低频背景高斯模糊，保持背景包络一致并将单帧耗时压低 ~10×。"""
    h, w = arr.shape[:2]
    sw, sh = max(16, w // scale), max(16, h // scale)
    if sw >= w or sh >= h:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    sub_sigma = sigma / float(scale)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=sub_sigma, sigmaY=sub_sigma)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _split_reticle_move(dx: int, dy: int, *, max_dy_chunk: int = 260) -> list[tuple[int, int]]:
    """当纵向落点位移超过 `relative_camera` 的 `±300` 上限时，等分为最多 2 段合法位移。"""
    if dx == 0 and dy == 0:
        return []
    if abs(dy) <= max_dy_chunk:
        return [(dx, dy)]
    dx1 = int(round(dx * 0.5))
    dy1 = int(round(dy * 0.5))
    return [(dx1, dy1), (dx - dx1, dy - dy1)]


def segment_open_ocean(bgr: np.ndarray) -> np.ndarray:
    """Return binary uint8 mask (0/255) of deep fish-bearing ocean water across lighting modes.

    Uses lighting-adaptive red suppression (`R / B <= 0.27`), blue-over-green dominance
    (`B - G >= 12`), and an adaptive per-frame brightness floor (`0.65 * median_ocean_V`,
    clamped to `[32, 95]`) so deep ocean segments cleanly from bright noon and warm sunset
    through twilight and dark night, while excluding shallow green coral shoals, wet/dry
    beach sand, boulders, and piers. Interior holes (fish shadows, cast reticles, moonlight
    reflections) are filled without bridging onto sand.
    """
    orig_h, orig_w = bgr.shape[:2]
    # 720p+ 在 0.5x 下执行大连通域深海分割（面积阈值按 0.25 缩放、核尺寸按 0.5 取奇数），提速 ~3.4x 且导航掩膜精度保持在 ±1px。
    if orig_w >= 960 and orig_h >= 540:
        small = cv2.resize(bgr, (orig_w // 2, orig_h // 2), interpolation=cv2.INTER_AREA)
        out_s = _segment_open_ocean_impl(
            small, scale=0.5, hud_orig_shape=(orig_h, orig_w), orig_bgr=bgr
        )
        return cv2.resize(out_s, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return _segment_open_ocean_impl(bgr, scale=1.0, hud_orig_shape=(orig_h, orig_w), orig_bgr=bgr)


def _segment_open_ocean_impl(
    bgr: np.ndarray,
    *,
    scale: float = 1.0,
    hud_orig_shape: tuple[int, int] | None = None,
    orig_bgr: np.ndarray | None = None,
) -> np.ndarray:
    s2 = float(scale * scale)

    def _a(px: int) -> int:
        return max(1, int(round(px * s2)))

    def _k(sz: int) -> int:
        # 0.5x 下取最接近目标直径的核尺寸（7->4 等效 8×8，避免 3 过松放行内陆雪塘或 5 过紧侵蚀薄岸带）。
        if scale >= 1.0:
            return int(sz)
        if sz == 7:
            return 4
        return max(3, int(sz * scale) | 1)

    def _close(mask: np.ndarray, ksize: int) -> np.ndarray:
        if scale < 1.0:
            kk = _k(ksize)
            return cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
            )
        return _fast_morph_close(mask, ksize)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    r_ratio = r / np.maximum(b, 1.0)
    bg_diff = b - g
    fh, fw = bgr.shape[:2]
    oh, ow = (fh, fw) if hud_orig_shape is None else hud_orig_shape
    hud_cached = _cached_scaled_hud_mask(oh, ow, fh, fw)
    edge_px = max(1, int(round(4 * scale)))
    top_bar_y = min(max(1, int(round(90 * scale))), fh)

    def _extract_ocean(seed_mask: np.ndarray, s_min_v: int, r_cap_v: float) -> np.ndarray:
        seed_vs = vv[seed_mask]
        seed_bgs = bg_diff[seed_mask]
        if seed_vs.size >= _a(3000):
            med_v = _fast_median(seed_vs)
            med_bg = _fast_median(seed_bgs)
            v_floor = max(32.0, min(95.0, med_v * 0.65))
            # 排除夜海异常高亮荧光蓝浪花带，防止浪网暗孔被闭运算/填孔误吞为鱼影。
            glow_surf = (
                (hh >= 95)
                & (hh <= 118)
                & (ss >= 140)
                & (vv >= med_v + 38.0)
                & (bg_diff >= med_bg + 16.0)
            )
        else:
            v_floor = 48.0
            glow_surf = np.zeros((fh, fw), dtype=bool)

        if int(np.count_nonzero(glow_surf)) >= _a(400):
            # 3783099：先 5×5 开运算 + 剔除 <250px 孤立星光/亮边鱼高亮，再膨胀连续浪花带。
            k5 = _k(5)
            surf_clean = cv2.morphologyEx(
                glow_surf.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5, k5)),
            )
            n_sf, lbl_sf, st_sf, _ = cv2.connectedComponentsWithStats(surf_clean)
            surf_bands = np.zeros_like(surf_clean)
            min_sf = _a(250)
            for s_lbl in range(1, n_sf):
                if st_sf[s_lbl, cv2.CC_STAT_AREA] >= min_sf:
                    surf_bands[lbl_sf == s_lbl] = 255
            if np.any(surf_bands):
                k15 = _k(15)
                surf_u8 = cv2.dilate(
                    surf_bands,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k15, k15)),
                )
                not_surf = surf_u8 == 0
            else:
                not_surf = np.ones((fh, fw), dtype=bool)
        else:
            not_surf = np.ones((fh, fw), dtype=bool)

        # 收紧 hh >= 93 与 B - G >= 12，排除浅滩绿色珊瑚（H=92, B-G=8）。
        core = (
            (hh >= 93)
            & (hh <= 122)
            & (ss >= s_min_v)
            & (vv >= v_floor)
            & (r_ratio <= r_cap_v)
            & (bg_diff >= 12.0)
            & not_surf
        ).astype(np.uint8) * 255
        k7 = _k(7)
        core = cv2.morphologyEx(
            core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k7, k7))
        )
        num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        out_oc = np.zeros_like(core)
        min_core = _a(8000)
        for lbl in range(1, num):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_core:
                out_oc[labels == lbl] = 255
        if not np.any(out_oc):
            return out_oc

        out_oc = _close(out_oc, 31)
        out_oc[~not_surf] = 0

        # 填充封闭内孔（鱼影/落点/小泡沫），不吞并荧光浪花网围出的暗洞。
        inv = cv2.bitwise_not(out_oc)
        num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
        max_hole = _a(28000)
        for lbl in range(1, num_h):
            if st_h[lbl, cv2.CC_STAT_AREA] <= max_hole:
                x, y, bw, bh, _ = st_h[lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_surf[lbl_h == lbl])) < 0.25:
                        out_oc[lbl_h == lbl] = 255

        # 13bd855 + d82aff3 成对门控：冷夜无暖地上下文下踢出高纹理月光青蓝内陆草地，
        # 同时严格要求 median(S) < 230.0 以保留水下高饱和夜海草（S>=235）。
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(out_oc)
        suspicious: list[int] = []
        for c_lbl in range(1, num_c):
            if st_c[c_lbl, cv2.CC_STAT_AREA] < min_core:
                continue
            cm = lbl_c == c_lbl
            if (
                _fast_median(hh[cm]) < 98.0
                and _fast_median(bg_diff[cm]) <= 20.0
                and _fast_median(ss[cm]) < 230.0
            ):
                suspicious.append(c_lbl)
        if suspicious:
            non_oc = (out_oc == 0) & (hud_cached == 0)
            non_oc_n = int(np.count_nonzero(non_oc))
            if non_oc_n >= _a(120000):
                day_land = non_oc & (
                    ((r > b + 15.0) & (vv >= 70.0)) | ((g > b + 15.0) & (vv >= 70.0))
                )
                if (float(np.count_nonzero(day_land)) / float(non_oc_n)) < 0.25:
                    # 在原始分辨率计算高频纹理 Laplacian，防止 0.5x INTER_AREA 抹平细粒/棋盘草地纹理。
                    full_v = (
                        np.max(orig_bgr, axis=2)
                        if (scale < 1.0 and orig_bgr is not None)
                        else vv
                    )
                    lap_v = np.abs(cv2.Laplacian(full_v, cv2.CV_32F, ksize=3))
                    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    for c_lbl in suspicious:
                        cm_u8 = (lbl_c == c_lbl).astype(np.uint8) * 255
                        if scale < 1.0 and orig_bgr is not None:
                            cm_u8 = cv2.resize(
                                cm_u8, (ow, oh), interpolation=cv2.INTER_NEAREST
                            )
                        er = cv2.erode(cm_u8, er_k) > 0
                        if int(np.count_nonzero(er)) >= 500 and _fast_median(lap_v[er]) >= 2.5:
                            out_oc[lbl_c == c_lbl] = 0
        return out_oc

    # 晴天/夜晚深海蓝度高（保留本地 r_ratio <= 0.27 覆盖暗夜 BGR=[79,48,19] R/B=0.2405）。
    strict_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 165)
        & (vv >= 32)
        & (r_ratio <= 0.27)
        & (bg_diff >= 14.0)
    )
    ocean = (
        _extract_ocean(strict_seed, 165, 0.27)
        if int(np.count_nonzero(strict_seed)) >= _a(3000)
        else np.zeros((fh, fw), dtype=np.uint8)
    )
    def _apply_warm_cyan_ext(base_oc: np.ndarray) -> np.ndarray:
        """日出/斜阳暖光上下文（warm_ctx >= 0.10 且非绿草河岸）下补回翡翠青绿海面（H∈[78,96]），严格单调不减。"""
        hud_wc = hud_cached
        valid_wc = hud_wc == 0
        warm_ctx = float(np.mean(((r - b) >= 18.0) & (r >= 70.0) & valid_wc))
        if warm_ctx < 0.10:
            return base_oc
        day_grass_r = float(
            np.mean(
                valid_wc
                & (hh >= 35)
                & (hh <= 62)
                & (ss >= 105)
                & (vv >= 50)
                & ((g - r) >= 18.0)
            )
        )
        true_sand_r = float(
            np.mean(
                valid_wc
                & ((r - g) >= 15.0)
                & ((r - b) >= 45.0)
                & (ss >= 70)
                & (vv >= 70)
            )
        )
        if day_grass_r >= 0.05 and not (
            true_sand_r >= 0.08 and warm_ctx >= 0.28 and warm_ctx > day_grass_r
        ):
            return base_oc
        rg_ratio = r / np.maximum(g, 1.0)
        # 严格单调不减：保留 Round 5 H∈[87,96] 暖光青蓝海（覆盖傍晚偏暗 B-R≈46 海水），
        # 并补充无雪清晨翡翠青绿海 H∈[78,96]（强要求 B-R>=48.0 防低色相绿影误入）。
        wc_cyan = (
            (hh >= 87)
            & (ss >= 158)
            & (r_ratio <= 0.40)
            & (rg_ratio <= 0.38)
            & (bg_diff >= -12.0)
        )
        wc_emerald = (
            (hh >= 78)
            & (ss >= 140)
            & (r_ratio <= 0.45)
            & (rg_ratio <= 0.40)
            & ((b - r) >= 48.0)
        )
        wc = (
            valid_wc & (hh <= 96) & (vv >= 52) & (wc_cyan | wc_emerald)
        ).astype(np.uint8) * 255
        if not np.any(wc):
            return base_oc
        k7_wc = _k(7)
        wc_open = cv2.morphologyEx(
            wc,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k7_wc, k7_wc)),
        )
        n_wc, lbl_wc, st_wc, _ = cv2.connectedComponentsWithStats(wc_open)
        keep = np.zeros_like(wc_open)
        min_wc = _a(12000)
        for w_lbl in range(1, n_wc):
            if st_wc[w_lbl, cv2.CC_STAT_AREA] >= min_wc:
                keep[lbl_wc == w_lbl] = 255
        if not np.any(keep):
            return base_oc
        keep_closed = _close(keep, 25)
        # 与 _extract_ocean 一致填充 <=28000 px 内部封闭孔洞，避免深色大鱼影变为孔洞导致 dist_from_shore < 12。
        inv_wc = cv2.bitwise_not(keep_closed)
        n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv_wc)
        max_wc_hole = _a(28000)
        for h_lbl in range(1, n_h):
            if st_h[h_lbl, cv2.CC_STAT_AREA] <= max_wc_hole:
                hx, hy, hbw, hbh, _ = st_h[h_lbl]
                if hx > 0 and hy > 0 and hx + hbw < fw and hy + hbh < fh:
                    keep_closed[lbl_h == h_lbl] = 255
        keep_closed[hud_wc > 0] = 0
        return cv2.bitwise_or(base_oc, keep_closed)

    strict_area = int(np.count_nonzero(ocean))
    # 1723980：明亮晴海（med_v > 125）早退；暗夜/阴天（<= 125）允许 muted_seed 找回远海雾霾深水。
    strict_med_v = _fast_median(vv[strict_seed]) if strict_area >= _a(20000) else 0.0
    if strict_area >= _a(20000) and strict_med_v > 125.0:
        if strict_area >= _a(40000) and strict_med_v >= 145.0:
            # 晴天高亮海滩天光反射外海补回：仅保留 3×3 开运算去噪后与 strict 深海 5×5 膨胀 8-连通相接的亮青蓝连通域。
            hud_m = hud_cached
            sunny_ext = (
                (ocean == 0)
                & (hh >= 95)
                & (hh <= 112)
                & (ss >= 148)
                & (vv >= 145)
                & (bg_diff >= 35.0)
                & (r_ratio <= 0.36)
                & (hud_m == 0)
            ).astype(np.uint8) * 255
            if np.any(sunny_ext):
                sunny_clean = cv2.morphologyEx(
                    sunny_ext,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                )
                if np.any(sunny_clean):
                    k5_s = _k(5)
                    touch_zone = cv2.dilate(
                        ocean,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (k5_s, k5_s)),
                    ) > 0
                    n_se, lbl_se, _st_se, _ = cv2.connectedComponentsWithStats(sunny_clean, connectivity=8)
                    touch_lbls = np.unique(lbl_se[touch_zone & (lbl_se > 0)])
                    if touch_lbls.size > 0:
                        lut = np.zeros(n_se, dtype=np.uint8)
                        lut[touch_lbls] = 255
                        return _apply_warm_cyan_ext(cv2.bitwise_or(ocean, lut[lbl_se]))
        return _apply_warm_cyan_ext(ocean)

    muted_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 140)
        & (vv >= 32)
        & (r_ratio <= 0.42)
        & (bg_diff >= 14.0)
    )
    if int(np.count_nonzero(muted_seed)) >= max(_a(3000), int(strict_area * 1.6)):
        s_min_m = max(135, int(np.percentile(ss[muted_seed], 10)) - 10)
        r_cap_m = min(0.44, _fast_median(r_ratio[muted_seed]) + 0.09)
        muted_ocean = _extract_ocean(muted_seed, s_min_m, r_cap_m)
        if int(np.count_nonzero(muted_ocean)) >= max(_a(20000), strict_area * 2):
            return _apply_warm_cyan_ext(cv2.bitwise_or(ocean, muted_ocean))
        if strict_area == 0:
            ocean = muted_ocean
            strict_area = int(np.count_nonzero(ocean))

    # a1e62dd：暗夜/阴天外海部分雾霾（R/B 0.27..0.34）补回，严格限定 H∈[100,122], S>=165, B-G>=20。
    if strict_area >= _a(20000) and strict_med_v <= 125.0:
        dark_haze_ext = (
            (ocean == 0)
            & (hh >= 100)
            & (hh <= 122)
            & (ss >= 165)
            & (vv >= 32)
            & (vv <= min(105.0, strict_med_v + 10.0))
            & (r_ratio <= 0.34)
            & (bg_diff >= 20.0)
        )
        if int(np.count_nonzero(dark_haze_ext)) >= _a(25000):
            merged_seed = strict_seed | dark_haze_ext
            r_cap_dh = min(0.36, max(0.30, _fast_median(r_ratio[merged_seed]) + 0.08))
            dh_ocean = _extract_ocean(merged_seed, 165, r_cap_dh)
            if int(np.count_nonzero(dh_ocean)) >= max(strict_area + _a(25000), int(strict_area * 1.25)):
                return _apply_warm_cyan_ext(cv2.bitwise_or(ocean, dh_ocean))

    # 上游 b91601d + 5692c3a：黄昏/极晚霞海面回退（dusk_core / bright_dusk_core / plum_core）。
    # 物理门控：必须存在 >=5% 的暖红/晚霞光照上下文（R - B >= 22, R >= 75），防止纯冷色夜晚干沙滩
    # （BGR≈(95,89,88), S≈22）、暗色广场（52,42,34）或月光雪地河流被误分割为黄昏海面。
    has_warm_sunset_ctx = (
        strict_area < _a(20000)
        and float(np.mean(((r - b) >= 22.0) & (r >= 75.0))) >= 0.05
    )
    if has_warm_sunset_ctx:
        k5_d = _k(5)
        k9_d = _k(9)
        dusk_core = (
            (hh >= 95)
            & (ss >= 38)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 108.0)
            & (bg_diff >= 8.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        dusk_foam = ((vv >= 106.0) & (ss <= 135) & (bg_diff >= 0.0)).astype(np.uint8) * 255
        dusk_foam = cv2.morphologyEx(
            dusk_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5_d, k5_d))
        )
        if int(np.count_nonzero(dusk_foam)) >= _a(200):
            dusk_foam = cv2.dilate(
                dusk_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
            )
            dusk_core[dusk_foam > 0] = 0
        dusk_core = cv2.morphologyEx(
            dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
        )
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dusk_core)
        dusk_ocean = np.zeros_like(dusk_core)
        for lbl in range(1, num_d):
            if st_d[lbl, cv2.CC_STAT_AREA] >= _a(12000):
                cm = lbl_d == lbl
                if _fast_median(bg_diff[cm]) >= 7.5:
                    dusk_ocean[cm] = 255
        if int(np.count_nonzero(dusk_ocean)) >= max(_a(20000), strict_area * 2):
            dusk_ocean = _close(dusk_ocean, 25)
            dusk_ocean[dusk_foam > 0] = 0
            inv_d = cv2.bitwise_not(dusk_ocean)
            nh_d, lh_d, sh_d, _ = cv2.connectedComponentsWithStats(inv_d)
            for lbl in range(1, nh_d):
                if sh_d[lbl, cv2.CC_STAT_AREA] <= _a(20000):
                    x, y, bw, bh, _ = sh_d[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(dusk_foam[lh_d == lbl] > 0)) < 0.25:
                            dusk_ocean[lh_d == lbl] = 255
            return _apply_warm_cyan_ext(dusk_ocean)

        bright_dusk_core = (
            (hh >= 95)
            & (ss >= 38)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 128.0)
            & (bg_diff >= 8.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        bright_foam = ((vv >= 132.0) & (ss <= 125) & (bg_diff >= -4.0)).astype(np.uint8) * 255
        bright_foam = cv2.morphologyEx(
            bright_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5_d, k5_d))
        )
        if int(np.count_nonzero(bright_foam)) >= _a(200):
            bright_foam = cv2.dilate(
                bright_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
            )
            bright_dusk_core[bright_foam > 0] = 0
        bright_dusk_core = cv2.morphologyEx(
            bright_dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
        )
        num_bd, lbl_bd, st_bd, _ = cv2.connectedComponentsWithStats(bright_dusk_core)
        bright_dusk_ocean = np.zeros_like(bright_dusk_core)
        for lbl in range(1, num_bd):
            x, y, bw, bh, area = st_bd[lbl]
            if area >= _a(20000) and (x <= edge_px or y <= edge_px or x + bw >= fw - edge_px or y + bh >= fh - edge_px):
                cm = lbl_bd == lbl
                if _fast_median(bg_diff[cm]) >= 7.5:
                    bright_dusk_ocean[cm] = 255
        if int(np.count_nonzero(bright_dusk_ocean)) >= max(_a(25000), strict_area * 2):
            bright_dusk_ocean = _close(bright_dusk_ocean, 25)
            bright_dusk_ocean[bright_foam > 0] = 0
            return _apply_warm_cyan_ext(bright_dusk_ocean)

        plum_core = (
            (ss >= 18)
            & (ss <= 105)
            & (vv >= 40.0)
            & (vv <= 122.0)
            & ((g - b) <= 10.0)
            & (bg_diff >= -10.0)
            & ((r - b) >= -5.0)
            & ((r - b) <= 38.0)
            & ((r - g) >= 8.0)
            & ((r - g) <= 35.0)
        ).astype(np.uint8) * 255
        plum_foam = ((vv >= 125.0) & (ss <= 120)).astype(np.uint8) * 255
        plum_foam = cv2.morphologyEx(
            plum_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5_d, k5_d))
        )
        if int(np.count_nonzero(plum_foam)) >= _a(200):
            plum_foam = cv2.dilate(
                plum_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
            )
            plum_core[plum_foam > 0] = 0
        plum_core = cv2.morphologyEx(
            plum_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_d, k9_d))
        )
        num_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plum_core)
        plum_ocean = np.zeros_like(plum_core)
        for lbl in range(1, num_p):
            x, y, bw, bh, area = st_p[lbl]
            if area >= _a(25000) and (x <= edge_px or y <= edge_px or x + bw >= fw - edge_px or y + bh >= fh - edge_px):
                sub_mask = lbl_p == lbl
                if float(np.std(vv[sub_mask])) <= 22.0:
                    plum_ocean[sub_mask] = 255
        if int(np.count_nonzero(plum_ocean)) >= max(_a(30000), strict_area * 2):
            plum_ocean = _close(plum_ocean, 25)
            plum_ocean[plum_foam > 0] = 0
            inv_p = cv2.bitwise_not(plum_ocean)
            nh_p, lh_p, sh_p, _ = cv2.connectedComponentsWithStats(inv_p)
            for lbl in range(1, nh_p):
                if sh_p[lbl, cv2.CC_STAT_AREA] <= _a(20000):
                    x, y, bw, bh, _ = sh_p[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(plum_foam[lh_p == lbl] > 0)) < 0.25:
                            plum_ocean[lh_p == lbl] = 255
            return _apply_warm_cyan_ext(plum_ocean)

    if not np.any(ocean):
        # 强橘红日落 / 朝霞色温自适应回退（实测 16:56 日落大海原图呈暗棕红 H≈8，
        # Gray-World 归一化后还原为冷蓝 H≈107..114，而日落沙滩留在紫红 R>B 区域）。
        from illuminant import estimate_scene_illuminant, normalize_gray_world_bgr

        est = estimate_scene_illuminant(bgr)
        if est.is_strong_sunset:
            wb, _, _ = normalize_gray_world_bgr(bgr, estimate=est, max_gain=2.8)
            wb_hsv = cv2.cvtColor(wb, cv2.COLOR_BGR2HSV)
            wb_b = wb[:, :, 0].astype(np.float32)
            wb_g = wb[:, :, 1].astype(np.float32)
            wb_r = wb[:, :, 2].astype(np.float32)
            wb_h = wb_hsv[:, :, 0].astype(np.float32)
            wb_s = wb_hsv[:, :, 1].astype(np.float32)
            wb_v = wb_hsv[:, :, 2].astype(np.float32)
            sun_core = (
                (wb_h >= 88.0)
                & (wb_h <= 128.0)
                & (wb_s >= 45.0)
                & (wb_v >= 32.0)
                & (wb_v <= 200.0)
                & ((wb_b - wb_g) >= 3.0)
                & ((wb_b - wb_r) >= 12.0)
            ).astype(np.uint8) * 255
            sun_core[:top_bar_y, :] = 0
            k7_sn = _k(7)
            sun_core = cv2.morphologyEx(
                sun_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k7_sn, k7_sn))
            )
            s_num, s_lbl, s_st, _ = cv2.connectedComponentsWithStats(sun_core)
            min_sun = _a(12000)
            for lbl in range(1, s_num):
                if s_st[lbl, cv2.CC_STAT_AREA] >= min_sun:
                    ocean[s_lbl == lbl] = 255
            if np.any(ocean):
                ocean = _close(ocean, 31)
        # 优先执行 R5–R8 实机验证的 _apply_warm_cyan_ext；仅当仍为 0 像素时才由 teal_seed 兜底，
        # 防止无雪晴海（0723/0809/午后海滩）被 teal_seed 抢先吞入浅滩偏移巡逻边界。
        ocean = _apply_warm_cyan_ext(ocean)
        if not np.any(ocean):
            # v0.1.13 (5282224 + e777b5c)：热带浅蓝海/晴晨青绿海兜底（要求光学平滑且紧贴暖沙与白浪花）。
            teal_seed = (
                (hh >= 75.0)
                & (hh <= 96.0)
                & (ss >= 140.0)
                & (vv >= 85.0)
                & (vv <= 235.0)
                & (r_ratio <= 0.48)
                & ((r / np.maximum(g, 1.0)) <= 0.43)
                & (bg_diff >= -38.0)
                & (bg_diff <= 18.0)
            ).astype(np.uint8) * 255
            k7_t = _k(7)
            teal_seed = cv2.morphologyEx(
                teal_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k7_t, k7_t))
            )
            num_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(teal_seed)
            if num_t > 1:
                teal_ocean = np.zeros_like(teal_seed)
                vv_hf: np.ndarray | None = None
                wet_sand_all: np.ndarray | None = None
                white_foam_all: np.ndarray | None = None
                hud_t: np.ndarray | None = None
                min_teal = _a(18000)
                k31_t = _k(31)
                for lbl in range(1, num_t):
                    if st_t[lbl, cv2.CC_STAT_AREA] < min_teal:
                        continue
                    cm = lbl_t == lbl
                    cm_v = vv[cm]
                    med_v = _fast_median(cm_v)
                    p90_v = float(np.percentile(cm_v, 90))
                    if med_v < 100.0 or p90_v < 110.0:
                        continue
                    if vv_hf is None:
                        vv_f_t = vv.astype(np.float32)
                        vv_hf = np.abs(vv_f_t - cv2.GaussianBlur(vv_f_t, (0, 0), max(0.8, 2.0 * scale)))
                    med_hf = _fast_median(vv_hf[cm])
                    if wet_sand_all is None:
                        wet_sand_all = (hh >= 6.0) & (hh <= 35.0) & (vv >= 55.0) & ((r - b) >= 15.0)
                        white_foam_all = (ss <= 55.0) & (vv >= 160.0)
                        hud_t = hud_cached
                    cm_u8 = cm.astype(np.uint8) * 255
                    border_raw = (
                        cv2.dilate(cm_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k31_t, k31_t))) > 0
                    ) & (~cm)
                    if not np.any(border_raw):
                        continue
                    if med_v < 120.0 or p90_v < 134.0:
                        border_clean = border_raw & (hud_t == 0)
                        if int(np.count_nonzero(border_clean)) < _a(400):
                            continue
                        sand_r = float(np.mean(wet_sand_all[border_clean]))
                        foam_r = float(np.mean(white_foam_all[border_clean]))
                        if sand_r < 0.09 or foam_r < 0.08 or med_hf > 0.70:
                            continue
                    else:
                        sand_r = float(np.mean(wet_sand_all[border_raw]))
                        foam_r = float(np.mean(white_foam_all[border_raw]))
                        if sand_r < 0.06 or foam_r < 0.04:
                            continue
                        hf_cap = 1.05 if (sand_r >= 0.12 and foam_r >= 0.08) else 0.78
                        if med_hf > hf_cap:
                            continue
                    teal_ocean[cm] = 255
                if int(np.count_nonzero(teal_ocean)) >= min_teal:
                    teal_ocean = _close(teal_ocean, 31)
                    inv_t = cv2.bitwise_not(teal_ocean)
                    nh_t, lh_t, sh_t, _ = cv2.connectedComponentsWithStats(inv_t)
                    max_t_hole = _a(28000)
                    for lbl in range(1, nh_t):
                        if sh_t[lbl, cv2.CC_STAT_AREA] <= max_t_hole:
                            tx, ty, tbw, tbh, _ = sh_t[lbl]
                            if tx > 0 and ty > 0 and tx + tbw < fw and ty + tbh < fh:
                                teal_ocean[lh_t == lbl] = 255
                    ocean = teal_ocean
        if not np.any(ocean) and oh >= 120 and ow >= 160:
            # 黄昏咖啡棕镜面海面兜底：当岸边大片绿草拉低全局 R/B 导致 is_strong_sunset=False 时，
            # 仅在强暖光上下文下补回靠屏幕边界、大面积且光学极平滑的暗红褐海面（严守不碰干沙/草地/负样本）。
            rb_c = r - b
            warm_ctx_c = float(np.mean((rb_c >= 22.0) & (r >= 75.0)))
            strong_warm_c = float(np.mean((rb_c >= 40.0) & (r >= 90.0)))
            if warm_ctx_c >= 0.45 and strong_warm_c >= 0.25:
                rg_c = r - g
                gb_c = g - b
                coffee_core = (
                    ((hh <= 14) | (hh >= 170))
                    & (ss >= 65)
                    & (ss <= 155)
                    & (vv >= 48)
                    & (vv <= 118)
                    & (rb_c >= 18.0)
                    & (rb_c <= 62.0)
                    & (rg_c >= 14.0)
                    & (rg_c <= 52.0)
                    & (gb_c >= -6.0)
                    & (gb_c <= 18.0)
                ).astype(np.uint8) * 255
                coffee_core[:top_bar_y, :] = 0
                min_coffee = _a(22000)
                if int(np.count_nonzero(coffee_core)) >= min_coffee:
                    k9_c = _k(9)
                    coffee_core = cv2.morphologyEx(
                        coffee_core,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9_c, k9_c)),
                    )
                    nc, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(coffee_core)
                    if nc > 1:
                        lap_src = orig_bgr if (scale < 1.0 and orig_bgr is not None) else bgr
                        gray_c = cv2.cvtColor(lap_src, cv2.COLOR_BGR2GRAY)
                        lap_c = np.abs(cv2.Laplacian(gray_c, cv2.CV_16S))
                        er_kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                        coffee_ocean = np.zeros_like(coffee_core)
                        top_edge_y = top_bar_y + edge_px
                        for c_lbl in range(1, nc):
                            cx0, cy0, cbw, cbh, c_area = st_c[c_lbl]
                            if c_area < min_coffee:
                                continue
                            touches_border = (
                                cx0 <= edge_px
                                or cy0 <= top_edge_y
                                or cx0 + cbw >= fw - edge_px
                                or cy0 + cbh >= fh - edge_px
                            )
                            if not touches_border:
                                continue
                            cm = lbl_c == c_lbl
                            if float(np.std(vv[cm])) > 24.0:
                                continue
                            cm_u8_c = cm.astype(np.uint8) * 255
                            if scale < 1.0 and orig_bgr is not None:
                                cm_u8_c = cv2.resize(
                                    cm_u8_c, (ow, oh), interpolation=cv2.INTER_NEAREST
                                )
                            er = cv2.erode(cm_u8_c, er_kc) > 0
                            if int(np.count_nonzero(er)) >= 500 and _fast_median(lap_c[er]) <= 1.2:
                                coffee_ocean[cm] = 255
                        if int(np.count_nonzero(coffee_ocean)) >= min_coffee:
                            ocean = _close(coffee_ocean, 25)
        return ocean
    return _apply_warm_cyan_ext(ocean)


def segment_fish_water_candidates(
    bgr: np.ndarray,
    *,
    base_ocean: np.ndarray | None = None,
    _half_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """在 320×180 尺度快速生成鱼影检测专用双掩膜（深海 ∪ 平滑青绿/翡翠浅水），不污染导航 `segment_open_ocean`。

    通过连通域边界/深海邻接约束与腐蚀后 Laplacian 纹理门控拒绝内陆高纹理夜草，
    并填充小尺寸封闭内孔，避免大型深色鱼影被挖成岸边空洞。
    """
    fh, fw = bgr.shape[:2]
    base = segment_open_ocean(bgr) if base_ocean is None else base_ocean
    if fh < 64 or fw < 64:
        return base.copy()
    sw, sh = min(320, fw), min(180, fh)
    src_small = bgr if _half_bgr is None else _half_bgr
    small = cv2.resize(src_small, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b = small[:, :, 0].astype(np.float32)
    g = small[:, :, 1].astype(np.float32)
    r = small[:, :, 2].astype(np.float32)
    r_mx = r / np.maximum(np.maximum(b, g), 1.0)
    bg_diff = b - g
    hud_s = cv2.resize(
        _build_top_safe_hud_mask(fh, fw, 32), (sw, sh), interpolation=cv2.INTER_NEAREST
    )
    valid_s = hud_s == 0
    # 区分暖光日间/清晨翡翠浅海（092824 warm=0.551, 100657 warm=0.281）与冷夜青绿萤火草坪/海葵滩（warm≈0.02）。
    warm_ctx = float(np.mean(((r - b) >= 18.0) & (r >= 70.0) & valid_s))
    has_warm_emerald_ctx = warm_ctx >= 0.10

    # 全时段蓝绿浅海：严格要求 H>=91 且 B-G>=1.0，彻底拒判冷夜偏绿草坪/管状海葵滩（H=83..89, B-G=-16..-1）。
    raw_teal = (
        (hh >= 91)
        & (hh <= 125)
        & (ss >= 145)
        & (vv >= 38)
        & (r_mx <= 0.36)
        & (bg_diff >= 1.0)
        & ((b - r) >= 40.0)
    )
    if has_warm_emerald_ctx:
        raw_emerald = (
            (hh >= 80)
            & (hh <= 92)
            & (ss >= 140)
            & (vv >= 110)
            & (r_mx <= 0.41)
            & ((b - r) >= 42.0)
            & ((g - r) >= 48.0)
        )
        raw = (raw_teal | raw_emerald).astype(np.uint8) * 255
    else:
        raw = raw_teal.astype(np.uint8) * 255
    if not np.any(raw):
        return base.copy()
    raw[hud_s > 0] = 0
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )

    n, lab, st, _ = cv2.connectedComponentsWithStats(raw)
    if n <= 1:
        return base.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_16S))
    base_dil: np.ndarray | None = None
    if np.any(base):
        base_s = cv2.resize(base, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        base_dil = (
            cv2.dilate(
                base_s.astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            > 0
        )
    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = np.zeros((sh, sw), dtype=np.uint8)
    scale_area = (sw * sh) / (320.0 * 180.0)
    min_a = max(60, int(450 * scale_area))
    min_standalone_a = max(120, int(900 * scale_area))
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < min_a:
            continue
        x, y, bw, bh, _ = st[i]
        cm = lab == i
        touches_edge = x <= 2 or y <= 2 or x + bw >= sw - 2 or y + bh >= sh - 2
        touches_base = bool(base_dil is not None and np.any(cm & base_dil))
        if not touches_edge and not touches_base:
            continue
        er = cv2.erode(cm.astype(np.uint8) * 255, er_k) > 0
        med_lap = (
            float(np.median(lap[er]))
            if int(np.count_nonzero(er)) >= 80
            else float(np.median(lap[cm]))
        )
        if not touches_base:
            # 无深海锚点时收紧面积/纹理/饱和度/色相，防止内陆高纹理夜草被误纳入。
            if (
                area < min_standalone_a
                or med_lap > 4.5
                or float(np.median(ss[cm])) < 170.0
                or float(np.median(hh[cm])) < 91.0
            ):
                continue
        elif med_lap > 6.5:
            continue
        elif (not has_warm_emerald_ctx) and base_dil is not None:
            # 冷夜邻接深海的外扩区单独复核色相与蓝绿差，防止岸边青绿草坪借贴近深海混入鱼区。
            ext_cm = cm & (~base_s)
            if int(np.count_nonzero(ext_cm)) >= 120:
                if float(np.median(hh[ext_cm])) < 91.0 or float(np.median(bg_diff[ext_cm])) < 2.0:
                    continue
        keep[cm] = 255
    if not np.any(keep):
        return base.copy()
    inv = cv2.bitwise_not(keep)
    nh, lh, sh_st, _ = cv2.connectedComponentsWithStats(inv)
    max_hole = max(100, int(2800 * scale_area))
    for j in range(1, nh):
        if int(sh_st[j, cv2.CC_STAT_AREA]) <= max_hole:
            hx, hy, hbw, hbh, _ = sh_st[j]
            if hx > 0 and hy > 0 and hx + hbw < sw and hy + hbh < sh:
                keep[lh == j] = 255
    ext = cv2.resize(keep, (fw, fh), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_or(base, ext)


def segment_coastal_shore_water(
    bgr: np.ndarray,
    *,
    deep_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return binary uint8 mask (0/255) of ocean water including bright sunlit shallow surf.

    Dedicated to `coastal_pickup` shoreline patrolling without relaxing `segment_open_ocean`
    (which fishing relies on for deep fish-bearing water). Under bright midday top-down beach
    views, close-up tidewater over golden sand reflects as a smooth, low-saturation pale
    ivory/sage sheet (`H=20..45, S~25..45, V>=135, Laplacian~3`) while deep blue ocean lies
    outside the camera frustum. Unioning `deep | shallow` keeps the tracked sand-to-water
    tide line continuous when deep water enters or leaves the far edge of the frame.
    """
    deep = segment_open_ocean(bgr) if deep_mask is None else deep_mask
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0].astype(np.int16)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hud = build_hud_mask(h, w)

    # 纳入与 deep_ocean 直接连通的夜间发光青绿浅海/海草带（实测 r6_s1_cp2: medBGR=[140,134,17], HSV=[92,226,142]），
    # 防止巡滩角色涉入发光浅海；严格要求与 deep_ocean 连通，不误吞干沙滩、冬雪或内陆草地。
    base_water = deep
    if int(np.count_nonzero(deep)) >= 8000:
        b_i = bgr[:, :, 0].astype(np.int16)
        g_i = bgr[:, :, 1].astype(np.int16)
        r_i = bgr[:, :, 2].astype(np.int16)
        glow_sea = (
            (hh >= 72)
            & (hh <= 110)
            & (ss >= 115.0)
            & (r_i <= 58)
            & ((np.maximum(b_i, g_i) - r_i) >= 55)
        )
        if int(np.count_nonzero(glow_sea)) >= 4000:
            glow_u8 = cv2.morphologyEx(
                glow_sea.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            glow_near = cv2.dilate(glow_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            foam_bridge = (
                glow_near
                & (hh >= 90)
                & (hh <= 118)
                & (ss >= 35.0)
                & (vv >= 180.0)
                & ((b_i - r_i) >= 28)
            )
            union_u8 = (((deep > 0) | (glow_u8 > 0) | foam_bridge).astype(np.uint8)) * 255
            union_u8 = cv2.morphologyEx(
                union_u8,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            )
            deep_dil = cv2.dilate(deep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
            n_u, lbl_u, _, _ = cv2.connectedComponentsWithStats(union_u8)
            connected = deep.copy()
            for lbl in range(1, n_u):
                comp = lbl_u == lbl
                if np.any(deep_dil & comp):
                    connected[comp] = 255
            base_water = connected

    # 金色干沙门控：正午沙滩实测 med_S≈134, med(R-B)≈103；城镇广场砖仅 med_S≈81, med(R-B)≈51..54。
    sand = (
        (hud == 0)
        & (hh >= 12)
        & (hh <= 25)
        & (ss >= 85.0)
        & (ss <= 195.0)
        & (vv >= 95.0)
        & ((r - b) >= 52.0)
        & ((r - g) >= 5.0)
        & ((g - b) >= 18.0)
    )
    if int(np.count_nonzero(sand)) < 120000:
        return base_water
    med_sand_s = float(np.median(ss[sand]))
    med_sand_rb = float(np.median((r - b)[sand]))
    if med_sand_s < 96.0 or med_sand_rb < 64.0:
        return base_water

    # 浅滩浪水表面极平滑（实测 p50=2.99, p90=3.83），与高纹理广场/人行道（>=11.2）清晰分离。
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth_tex = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), (15, 15))

    pale_surf = (
        (hh >= 18)
        & (hh <= 115)
        & (ss <= min(62.0, med_sand_s - 42.0))
        & (vv >= 115.0)
        & ((r - b) <= min(46.0, med_sand_rb - 34.0))
        & (g >= r - 18.0)
        & (smooth_tex <= 8.5)
    )
    shallow_shoal = (
        (hh >= 72)
        & (hh <= 122)
        & (ss >= 45.0)
        & (vv >= 55.0)
        & ((b - r) >= 8.0)
        & ((g - r) >= 12.0)
    )
    raw = ((pale_surf | shallow_shoal) & (hud == 0)).astype(np.uint8) * 255
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )

    sand_dil = cv2.dilate(
        sand.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    shallow = np.zeros_like(raw)
    has_shallow = False
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 22000 or bh < 180:
            continue
        # 必须贴合左/右画面边缘，彻底排除手机界面、居中弹窗等内部浅色块。
        if x > 5 and (x + bw) < (w - 5):
            continue
        comp = labels == lbl
        if int(np.count_nonzero(comp & (sand_dil > 0))) < 1800:
            continue
        is_shoal = float(np.mean(shallow_shoal[comp])) >= 0.5
        tex_cap = 10.5 if is_shoal else 6.5
        if float(np.median(smooth_tex[comp])) > tex_cap:
            continue
        shallow[comp] = 255
        has_shallow = True

    if not has_shallow:
        return base_water

    # 填充浅水内部的微小气泡/光圈/光标空洞。
    inv = cv2.bitwise_not(shallow)
    num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
    for lbl in range(1, num_h):
        if st_h[lbl, cv2.CC_STAT_AREA] <= 12000:
            hx, hy, hbw, hbh, _ = st_h[lbl]
            if hx > 0 and hy > 0 and hx + hbw < w and hy + hbh < h:
                shallow[lbl_h == lbl] = 255
    return cv2.bitwise_or(base_water, shallow)


def detect_ocean_side(bgr: np.ndarray, ocean_mask: np.ndarray | None = None) -> str | None:
    """Infer whether deep ocean lies on the `"left"` or `"right"` half of the screen."""
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    band = ocean[110:600, :]
    mid = band.shape[1] // 2
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0))
    if max(left_ratio, right_ratio) < 0.04:
        return None
    if abs(left_ratio - right_ratio) < 0.02:
        return "left" if left_ratio >= right_ratio else "right"
    return "left" if left_ratio > right_ratio else "right"


def analyze_coastline(
    bgr: np.ndarray,
    ocean_side: str,
    *,
    desired_offset_px: float = 140.0,
    ocean_mask: np.ndarray | None = None,
) -> CoastlineState:
    """Measure the shoreline drop-off boundary and compute pure-pursuit steering error.

    When `ocean_side == "left"`, we trace the rightmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 - desired_offset_px`.
    When `ocean_side == "right"`, we trace the leftmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 + desired_offset_px`.
    In both orientations, `steer_err_x > 0` means yaw right (`dx > 0`) and
    `steer_err_x < 0` means yaw left (`dx < 0`).
    """
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    fh, fw = ocean.shape[:2]
    ocean_ratio = float(np.mean(ocean[110:600, :] > 0))

    # Select connected ocean component(s) belonging to the active coast side.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ocean)
    side_ocean = np.zeros_like(ocean)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 8000:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if ocean_side == "left" and x0 < fw // 2:
            side_ocean[labels == lbl] = 255
        elif ocean_side == "right" and x1 > fw // 2:
            side_ocean[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    for y in range(140, 500, 10):
        row = side_ocean[y, :]
        xs = np.nonzero(row)[0]
        if xs.size < 25:
            continue
        edge_x = float(xs[-1]) if ocean_side == "left" else float(xs[0])
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    side_sign = 1.0 if ocean_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        blended_x = 0.72 * ahead_x + 0.28 * side_x
        steer_err_x = blended_x - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return CoastlineState(
        ocean_side=ocean_side,
        ocean_ratio=ocean_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_coast=len(ahead_xs) >= 4,
    )


def _is_full_16_9_frame(w: int, h: int) -> bool:
    return w >= 960 and h >= 540 and 1.55 <= (w / float(max(1, h))) <= 1.95


def _scaled_hud_mask(h: int, w: int) -> np.ndarray:
    if h == 720 and w == 1280:
        return build_hud_mask(720, 1280)
    return cv2.resize(build_hud_mask(720, 1280), (w, h), interpolation=cv2.INTER_NEAREST)


def _scaled_beach_hud_mask(h: int, w: int) -> np.ndarray:
    """沙滩拾取专用 HUD 掩码：开放顶部中段 `x=335..820, y=42..90` 以免截断正前方 `cy>=65` 的贝壳/扇贝。"""
    hud = np.zeros((720, 1280), dtype=np.uint8)
    hud[:42, :] = 255
    hud[:245, :335] = 255
    hud[:90, 820:] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    if h == 720 and w == 1280:
        return hud
    return cv2.resize(hud, (w, h), interpolation=cv2.INTER_NEAREST)


def _fill_interior_holes(mask_u8: np.ndarray, max_hole_area: int) -> np.ndarray:
    """填充二值掩码内部不贴边的封闭小孔（保留干沙滩上的孤立贝壳/海螺/珊瑚枝区域）。"""
    inv = (mask_u8 == 0).astype(np.uint8)
    h, w = mask_u8.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num <= 1:
        return mask_u8
    out = mask_u8.copy()
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > max_hole_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h:
            continue
        out[labels == lbl] = 255
    return out


def _has_wooden_deck_planks(
    gray_1280: np.ndarray,
    dark_wood: np.ndarray,
    *,
    min_lines: int = 30,
    min_all_edge: float = 0.016,
    min_bot_edge: float | None = None,
) -> bool:
    """校验暗色区域是否具备木栈桥甲板接缝纹理，排除夜间平滑干沙（如 `s10b_cp1` BGR≈[97,88,91]）。

    对 `Canny(gray_1280, 35, 100)` 屏蔽 HUD 后，分别统计主区 `160:710, 40:1240`
    （及可选底部 `500:710, 120:1160`）暗木掩码内边缘密度，并在 `dilate(dark_wood, 5×5)`
    上运行 `HoughLinesP(1, pi/180, 45, minLineLength=60, maxLineGap=12)` 统计直线木板接缝数。
    """
    hud = build_hud_mask(720, 1280) > 0
    dw = dark_wood.astype(bool, copy=False)
    valid_all = dw[160:710, 40:1240] & (~hud[160:710, 40:1240])
    if not np.any(valid_all):
        return False
    edges = cv2.Canny(gray_1280, 35, 100)
    edges[hud] = 0
    edge_bool = edges > 0
    all_edge = float(np.mean(edge_bool[160:710, 40:1240][valid_all]))
    if all_edge < min_all_edge:
        return False
    if min_bot_edge is not None:
        valid_bot = dw[500:710, 120:1160] & (~hud[500:710, 120:1160])
        if not np.any(valid_bot):
            return False
        bot_edge = float(np.mean(edge_bool[500:710, 120:1160][valid_bot]))
        if bot_edge < min_bot_edge:
            return False
    dw_dil = cv2.dilate(dw.astype(np.uint8) * 255, np.ones((5, 5), np.uint8), iterations=1)
    edge_masked = cv2.bitwise_and(edges, dw_dil)
    lines = cv2.HoughLinesP(edge_masked, 1, np.pi / 180.0, 45, minLineLength=60, maxLineGap=12)
    return lines is not None and len(lines) >= min_lines


def detect_pier_umbrella_canopy(bgr: np.ndarray | None) -> tuple[bool, float]:
    """检测角色是否已钻入艾莎莎尼木栈桥大遮阳伞下，返回 `(in_canopy, mid_ratio)`。

    实测 1280×720 归一化下：
    - 遮阳伞下 `bd47df4a.jpg`：中心 ROI `y=140..580, x=220..1060` 占比 `0.665`，
      头顶中心 `y=200..520, x=420..860` 占比 `0.900`；
    - 11 张正常冬雪/沙滩/海面/桥头/坡道负例（含 `0a4bac7e`, `f0bb1add`, `r6_cp1`, `185000`）：
      最高仅 `mid=0.171, head=0.185`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return (False, 0.0)
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return (False, 0.0)
    img = bgr if (w == 1280 and h == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = img[:, :, 0].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    canopy = (
        (hh >= 98)
        & (hh <= 116)
        & (ss >= 60)
        & (ss <= 150)
        & (vv >= 195)
        & ((b - r) >= 55)
    )
    mid_ratio = float(np.mean(canopy[140:580, 220:1060]))
    head_ratio = float(np.mean(canopy[200:520, 420:860]))
    if not (mid_ratio >= 0.42 and head_ratio >= 0.55):
        return (False, mid_ratio)
    # 暗棕木板甲板门控 + 木板接缝纹理校验：冬雪误报 bot_w=0.001；
    # 夜间平滑干沙 s10b_cp1 虽 bot_w=0.524，但 all_edge=0.0072, bot_edge=0.0052, lines=6；
    # 真遮阳伞 bd47df4a 为 bot_w=0.618, out_w=0.381, all_edge=0.0391, bot_edge=0.0419, lines=61。
    dark_wood = (vv >= 40) & (vv <= 140) & (ss <= 58)
    bot_w = float(np.mean(dark_wood[500:710, 120:1160]))
    out_w = float(np.mean(dark_wood[160:710, 40:1240]))
    if not (bot_w >= 0.24 and out_w >= 0.22):
        return (False, mid_ratio)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    has_planks = _has_wooden_deck_planks(
        gray, dark_wood, min_lines=30, min_all_edge=0.016, min_bot_edge=0.012
    )
    return (has_planks, mid_ratio)


def _detect_upper_pier_umbrella_mask(
    img_1280: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray, int]:
    """提取 1280×720 上部（`y=0..320`）平滑浅蓝白遮阳伞大连通域（严格区分冬雪 `S≈122..136, lap≈4.8..5.8`）。

    实测正例：`r7_cp1` `78709px (S=75,V=255,lap=3.1)`、`bdb419a4` `35117px (S=72,V=255,lap=1.7)`、
    `0a4bac7e` `25861px (S=105,V=254,lap=3.8)`、`bridge_stuck_1951` `28908px`、`bd47df4a` `132262px`。
    """
    hh = hsv[:, :, 0].astype(np.int16)
    ss = hsv[:, :, 1].astype(np.int16)
    vv = hsv[:, :, 2].astype(np.int16)
    b = img_1280[:, :, 0].astype(np.int16)
    g = img_1280[:, :, 1].astype(np.int16)
    r = img_1280[:, :, 2].astype(np.int16)

    out = np.zeros((720, 1280), dtype=np.uint8)
    grass = (hh >= 35) & (hh <= 78) & (ss >= 55) & ((g - r) >= 12) & ((g - b) >= 8)
    if float(np.mean(grass)) >= 0.15:
        return (out, 0)
    # 暗棕木板甲板门控：排除纯冬雪/暗崖影亮蓝白反光（out_w<=0.025；真栈桥 0.381..0.805）。
    dark_wood = (vv >= 40) & (vv <= 140) & (ss <= 58)
    if float(np.mean(dark_wood[160:710, 40:1240])) < 0.20:
        return (out, 0)

    umb = (
        (hh[:320, :] >= 96)
        & (hh[:320, :] <= 116)
        & (ss[:320, :] >= 50)
        & (ss[:320, :] <= 150)
        & (vv[:320, :] >= 205)
        & ((b[:320, :] - r[:320, :]) >= 48)
    )
    if int(np.count_nonzero(umb)) < 18000:
        return (out, 0)
    # 木板接缝纹理校验：排除夜间平滑干沙/无接缝暗地面（真栈桥 6/6 all_edge>=0.0201, lines>=38）。
    if not _has_wooden_deck_planks(gray, dark_wood, min_lines=30, min_all_edge=0.016):
        return (out, 0)

    umb_top = umb.astype(np.uint8) * 255
    umb_top = cv2.morphologyEx(umb_top, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    umb_top = cv2.morphologyEx(umb_top, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    nu, lu, su, _ = cv2.connectedComponentsWithStats(umb_top)
    lap_top = cv2.blur(np.abs(cv2.Laplacian(gray[:320, :].astype(np.float32), cv2.CV_32F, ksize=3)), (9, 9))
    max_area = 0
    for lbl in range(1, nu):
        area = int(su[lbl, cv2.CC_STAT_AREA])
        if area < 18000:
            continue
        sy = int(su[lbl, cv2.CC_STAT_TOP])
        sh = int(su[lbl, cv2.CC_STAT_HEIGHT])
        # 上部/边角遮阳伞贴近画幅顶部且止于上半区（r7_cp1 y=0..242, bdb419 y=0..167, 0a4bac y=0..110），
        # 绝不误杀沿左右侧贯穿 y=320 向下延伸的冬雪海岸线（中心巨伞 bd47df4a 已由 detect_pier_umbrella_canopy 命中）。
        if sy > 25 or (sy + sh) > 308:
            continue
        comp = lu == lbl
        s_med = float(np.median(ss[:320, :][comp]))
        v_med = float(np.median(vv[:320, :][comp]))
        l_med = float(np.median(lap_top[comp]))
        if s_med <= 114.0 and v_med >= 248.0 and l_med <= 4.3:
            out[:320, :][comp] = 255
            if area > max_area:
                max_area = area
    return (out, max_area)


def detect_pier_ramp_or_dock(bgr: np.ndarray | None) -> tuple[bool, float]:
    """检测画面是否正面对/贴靠艾莎莎尼木栈桥、坡道或遮阳伞，返回 `(is_pier, score)`。

    三路强特征（均严格避让正常冬雪/沙滩/礁石/浅海/鱼影/小图裁剪）：
    (a) 中心大遮阳伞 `detect_pier_umbrella_canopy(bgr)`（`bd47df4a`）；
    (b) 上部平滑浅蓝白遮阳伞大连通域（`y=0..320, area>=18000, S<=114, V>=242, lap<=4.3`）；
    (c) HUD 屏蔽走廊（`y=95..545, x=90..1190`）`HoughLinesP` 长直平行木板缝
        （`>=4` 条间距 `>=14px`、夹角 `<=4.5°`、跨度 `>=40px`、总长 `>=950px`、低饱和灰棕木色 `S<=78, V∈[38,175]`）。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return (False, 0.0)
    oh, ow = bgr.shape[:2]
    if oh < 120 or ow < 160:
        return (False, 0.0)

    img = bgr if (ow == 1280 and oh == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    can_hit, can_r = detect_pier_umbrella_canopy(img)
    if can_hit:
        return (True, float(can_r))
    if ow < 640 or oh < 360:
        return (False, float(can_r))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, umb_area = _detect_upper_pier_umbrella_mask(img, hsv, gray)
    if umb_area >= 18000:
        return (True, float(min(1.0, umb_area / 60000.0)))

    hud = build_hud_mask(720, 1280)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 38, 115)
    edges[hud > 0] = 0
    roi_e = edges[95:545, 90:1190]
    lines = cv2.HoughLinesP(roi_e, 1, np.pi / 180.0, threshold=60, minLineLength=120, maxLineGap=14)
    if lines is None or len(lines) < 3:
        return (False, float(can_r))

    segs: list[tuple[float, float, int, int]] = []
    for x1, y1, x2, y2 in lines[:, 0, :]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        ln = float(np.hypot(dx, dy))
        ang = float(np.degrees(np.arctan2(dy, dx))) % 180.0
        mx = int((x1 + x2) * 0.5) + 90
        my = int((y1 + y2) * 0.5) + 95
        segs.append((ln, ang, mx, my))

    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    best_b = 0
    best_sp = 0.0
    best_len = 0.0
    best_s = 999.0
    best_v = 999.0
    best_h = 0.0
    for a0 in range(0, 180, 3):
        grp = [s for s in segs if min(abs(s[1] - a0), 180.0 - abs(s[1] - a0)) <= 4.5]
        if len(grp) < 3:
            continue
        rad = float(np.radians(a0))
        sin_a = float(np.sin(rad))
        cos_a = float(np.cos(rad))
        proj = sorted(-(s[2] * sin_a) + s[3] * cos_a for s in grp)
        bands = [proj[0]]
        for pv in proj[1:]:
            if pv - bands[-1] >= 14.0:
                bands.append(pv)
        tlen = sum(s[0] for s in grp)
        if len(bands) > best_b or (len(bands) == best_b and tlen > best_len):
            best_b = len(bands)
            best_sp = proj[-1] - proj[0]
            best_len = tlen
            best_s = float(np.median([ss[s[3], s[2]] for s in grp]))
            best_v = float(np.median([vv[s[3], s[2]] for s in grp]))
            best_h = float(np.median([hh[s[3], s[2]] for s in grp]))

    is_green_grass = (35.0 <= best_h <= 80.0) and (best_s >= 45.0)
    warm_wood_ok = (
        (8.0 <= best_h <= 30.0)
        and (best_s <= 155.0)
        and (42.0 <= best_v <= 205.0)
        and (best_len >= 1400.0)
    )
    long_plank_ok = (
        (best_b >= 4)
        and (best_len >= 3200.0)
        and (best_s <= 85.0)
        and (38.0 <= best_v <= 185.0)
    )
    # 强日落色温下红棕色木栈桥饱和度抬升至 S≈169..206、H≈5..8，短路校验避免无木板帧额外估算光照。
    sunset_wood_ok = (
        (best_b >= 4)
        and (best_sp >= 40.0)
        and (4.0 <= best_h <= 26.0)
        and (best_s <= 210.0)
        and (42.0 <= best_v <= 220.0)
        and (best_len >= 1350.0)
    )
    if sunset_wood_ok:
        from illuminant import estimate_scene_illuminant

        sunset_wood_ok = bool(estimate_scene_illuminant(img).is_strong_sunset)
    plank_hit = (
        best_b >= 4
        and best_sp >= 40.0
        and best_len >= 950.0
        and (
            ((best_s <= 78.0) and (38.0 <= best_v <= 175.0) and (not is_green_grass))
            or warm_wood_ok
            or long_plank_ok
            or sunset_wood_ok
        )
    )
    score = max(float(can_r), min(1.0, best_b / 6.0))
    return (bool(plank_hit), score)


def segment_inland_edge_mask(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    use_hud_mask: bool = True,
) -> np.ndarray:
    """提取内陆边缘掩码（冬季白雪/夜晚亮蓝白雪、春夏/夜晚绿草、秋季黄草），排除大海、HUD 与孤立小物件。"""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return np.zeros((0, 0), dtype=np.uint8)
    h, w = bgr.shape[:2]
    # 若中心被栈桥大遮阳伞覆盖，禁止把伞面当成雪地分界线引导贴靠。
    if detect_pier_umbrella_canopy(bgr)[0]:
        return np.zeros((h, w), dtype=np.uint8)
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ll, aa, bb = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    b_ch = bgr[:, :, 0].astype(np.int16)
    g_ch = bgr[:, :, 1].astype(np.int16)
    r_ch = bgr[:, :, 2].astype(np.int16)

    # 冬季夜晚亮蓝白雪（HSV≈[104,132,174..243], LAB_b<=114, a<=128, S>=52）与白天中性纯白雪；
    # 严格排除月光紫粉灰干沙滩（LAB≈[140..151,130..135,118..119], S≈30）与暖白珊瑚（b>=131）。
    snow_cool = (ll >= 130) & (bb <= 114) & (aa <= 128) & (ss >= 52) & (ss <= 155) & (vv >= 140)
    snow_white = (ll >= 218) & (ss <= 20) & (bb <= 129) & (np.abs(aa.astype(np.int16) - 128) <= 6)
    # 春夏/夜晚绿草（H<=85 避免吞入近岸青绿浅海）。
    grass_green = (hh >= 30) & (hh <= 85) & ((g_ch - r_ch) >= 10) & (ss >= 55) & (vv >= 28)
    # 秋季黄草（高饱和且偏绿于蓝，区分低饱和金黄沙滩）。
    grass_autumn = (hh >= 20) & (hh <= 32) & (ss >= 115) & (vv >= 65) & (vv <= 190) & ((g_ch - b_ch) >= 50)

    raw = (snow_cool | snow_white | grass_green | grass_autumn) & (ocean == 0)
    if w >= 640 and h >= 360:
        img_u = bgr if (w == 1280 and h == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        hsv_u = hsv if (w == 1280 and h == 720) else cv2.cvtColor(img_u, cv2.COLOR_BGR2HSV)
        umb_m, umb_a = _detect_upper_pier_umbrella_mask(img_u, hsv_u, cv2.cvtColor(img_u, cv2.COLOR_BGR2GRAY))
        if umb_a >= 18000:
            if (w, h) != (1280, 720):
                umb_m = cv2.resize(umb_m, (w, h), interpolation=cv2.INTER_NEAREST)
            raw &= umb_m == 0
    if use_hud_mask and _is_full_16_9_frame(w, h):
        raw &= _scaled_hud_mask(h, w) == 0

    mask = raw.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))

    # 仅保留大片连续内陆（>= max(4500, 1.8% 面积)），绝不把单个蓝白海螺/珊瑚/人物白衣并入陆地边。
    min_cc = max(4500, int(h * w * 0.018))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for lbl in range(1, num):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_cc:
            out[labels == lbl] = 255
    return out


def segment_dry_sand_mask(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    use_hud_mask: bool = True,
) -> np.ndarray:
    """提取平滑干沙滩掩码（覆盖日间金沙、傍晚暖沙与夜晚灰褐沙），排除深海/大片浅海、陆地、HUD 与暗礁阴影。"""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return np.zeros((0, 0), dtype=np.uint8)
    h, w = bgr.shape[:2]
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    land = segment_inland_edge_mask(bgr, ocean_mask=ocean, use_hud_mask=use_hud_mask) if land_mask is None else land_mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ll = lab[:, :, 0]

    non_dark = (vv >= 60) & (ll >= 62)
    # 仅剔除大片近岸青绿浅海连通域（>=6000px），避免把干沙滩上孤立的亮蓝海螺抠出孔洞。
    shallow = ((hh >= 80) & (hh <= 116) & (ss >= 85) & (vv <= 210)).astype(np.uint8) * 255
    sh_num, sh_lbl, sh_st, _ = cv2.connectedComponentsWithStats(shallow)
    big_shallow = np.zeros_like(shallow)
    for lbl in range(1, sh_num):
        if int(sh_st[lbl, cv2.CC_STAT_AREA]) >= 6000:
            big_shallow[sh_lbl == lbl] = 255

    apply_hud = use_hud_mask and _is_full_16_9_frame(w, h)
    hud = _scaled_beach_hud_mask(h, w) if apply_hud else None
    valid = (ocean == 0) & (land == 0) & non_dark & (big_shallow == 0)
    if hud is not None:
        valid &= hud == 0

    mask = valid.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask = _fill_interior_holes(mask, max_hole_area=6500)
    mask[ocean > 0] = 0
    mask[land > 0] = 0
    if hud is not None:
        mask[hud > 0] = 0
    return mask


def detect_inland_edge_side(
    bgr: np.ndarray,
    *,
    land_mask: np.ndarray | None = None,
) -> str | None:
    """判断内陆（雪地/草地）边缘位于画面哪一侧；仅当占比 >= 0.05 且单侧明显占优时返回 `"left" | "right"`。"""
    land = segment_inland_edge_mask(bgr) if land_mask is None else land_mask
    if land.size == 0:
        return None
    fh, fw = land.shape[:2]
    y0, y1 = int(fh * 0.15), max(int(fh * 0.15) + 1, int(fh * 0.85))
    band = land[y0:y1, :] > 0
    total = float(np.mean(band))
    if total < 0.05:
        return None
    left_r = float(np.mean(band[:, : fw // 2]))
    right_r = float(np.mean(band[:, fw // 2 :]))
    dom, sub = (left_r, right_r) if left_r >= right_r else (right_r, left_r)
    if dom < 0.05 or (dom - sub) < 0.03 or dom < sub * 1.25:
        return None
    return "left" if left_r > right_r else "right"


def analyze_beach_land_edge(
    bgr: np.ndarray,
    land_side: str,
    *,
    desired_offset_px: float = 210.0,
    land_mask: np.ndarray | None = None,
) -> BeachEdgeState:
    """测量「雪地/草地 ↔ 干沙滩」分界线并计算纯追踪偏航误差（`>0` 右转，`<0` 左转）。

    - `land_side == "left"`：取各行最右侧陆地边界 `x`，目标走线 `x + desired_offset_px`（即边界位于 `mid_x - offset`）。
    - `land_side == "right"`：取各行最左侧陆地边界 `x`，目标走线 `x - desired_offset_px`（即边界位于 `mid_x + offset`）。
    """
    land = segment_inland_edge_mask(bgr) if land_mask is None else land_mask
    if land.size == 0:
        return BeachEdgeState(land_side, 0.0, None, None, None, 0, 0, False)
    fh, fw = land.shape[:2]
    y0_b, y1_b = int(fh * 0.15), max(int(fh * 0.15) + 1, int(fh * 0.85))
    land_ratio = float(np.mean(land[y0_b:y1_b, :] > 0))

    min_cc = max(4500, int(fh * fw * 0.015))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(land)
    side_land = np.zeros_like(land)
    for lbl in range(1, num):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < min_cc:
            continue
        lx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        lx1 = lx0 + int(stats[lbl, cv2.CC_STAT_WIDTH])
        if land_side == "left" and lx0 < fw // 2:
            side_land[labels == lbl] = 255
        elif land_side == "right" and lx1 > fw // 2:
            side_land[labels == lbl] = 255

    y_start = int(round(fh * (140.0 / 720.0)))
    y_end = int(round(fh * (500.0 / 720.0)))
    y_ahead = int(round(fh * (330.0 / 720.0)))
    y_side = int(round(fh * (360.0 / 720.0)))
    y_step = max(6, int(round(fh * (10.0 / 720.0))))
    min_run = max(16, int(round(fw * (25.0 / 1280.0))))

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    for y in range(y_start, max(y_start + 1, y_end), y_step):
        xs = np.nonzero(side_land[y, :])[0]
        if xs.size < min_run:
            continue
        # 剔除整行横贯全屏顶部/底部的远景雪带（避免 `edge_x == fw-1` 畸变）。
        if land_side == "left" and int(xs[-1]) >= fw - 4 and int(xs[0]) < fw // 2:
            continue
        if land_side == "right" and int(xs[0]) <= 3 and int(xs[-1]) > fw // 2:
            continue
        edge_x = float(xs[-1]) if land_side == "left" else float(xs[0])
        if y <= y_ahead:
            ahead_xs.append(edge_x)
        elif y >= y_side:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    mid_x = fw * 0.5
    scaled_offset = desired_offset_px * (fw / 1280.0)
    side_sign = 1.0 if land_side == "left" else -1.0
    target_edge_x = mid_x - side_sign * scaled_offset

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        steer_err_x = (0.72 * ahead_x + 0.28 * side_x) - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return BeachEdgeState(
        land_side=land_side,
        land_ratio=land_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_edge=len(ahead_xs) >= 4,
    )


def detect_beach_collectibles(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    sand_mask: np.ndarray | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_player: bool = True,
    use_hud_mask: bool = True,
) -> list[BeachCollectible]:
    """全天候 CIE LAB 局部背景显著度检测干沙滩上的贝壳 / 扇贝 / 海螺 / 珊瑚枝（100% 拒判暗脚印与沙坑）。"""
    if bgr is None or getattr(bgr, "ndim", 0) != 3:
        return []
    h, w = bgr.shape[:2]
    if h < 48 or w < 48:
        return []
    # 木栈桥/坡道/遮阳伞区域不刷新贝壳，直接屏蔽以杜绝桥墩、伞柱与系船木桩误检。
    if w >= 640 and h >= 360 and detect_pier_ramp_or_dock(bgr)[0]:
        return []

    full_169 = _is_full_16_9_frame(w, h)
    if sand_mask is None:
        ocean = segment_coastal_shore_water(bgr) if ocean_mask is None else ocean_mask
        land = (
            segment_inland_edge_mask(bgr, ocean_mask=ocean, use_hud_mask=use_hud_mask)
            if land_mask is None
            else land_mask
        )
        sand_raw = segment_dry_sand_mask(bgr, ocean_mask=ocean, land_mask=land, use_hud_mask=use_hud_mask)
    else:
        sand_raw = sand_mask

    min_sand_cc = 12000 if full_169 else max(1500, int(h * w * 0.08))
    s_num, s_lbl, s_st, _ = cv2.connectedComponentsWithStats(sand_raw)
    sand = np.zeros_like(sand_raw)
    for lbl in range(1, s_num):
        if int(s_st[lbl, cv2.CC_STAT_AREA]) >= min_sand_cc:
            sand[s_lbl == lbl] = 255
    if int(np.count_nonzero(sand)) < min_sand_cc:
        return []

    # 在 4× 下采样归一化掩码高斯模糊上估计干沙滩局部平滑背景 (bg_L, bg_A, bg_B)。
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    s_wt = (sand > 0).astype(np.float32)
    den = _fast_gaussian_sigma(s_wt, sigma=28.0, scale=4)
    safe = np.maximum(den, 1e-4)
    bg_l = _fast_gaussian_sigma(lab[:, :, 0] * s_wt, sigma=28.0, scale=4) / safe
    bg_a = _fast_gaussian_sigma(lab[:, :, 1] * s_wt, sigma=28.0, scale=4) / safe
    bg_b = _fast_gaussian_sigma(lab[:, :, 2] * s_wt, sigma=28.0, scale=4) / safe

    dl = lab[:, :, 0] - bg_l
    dab = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
    saliency_map = np.maximum(dl, 0.0) + 0.9 * dab
    # 剔除暗脚印、沙坑与人物暗影（dL < -4 且低色差）。
    fg = (
        ((dl >= 16.0) | ((dab >= 18.0) & (dl >= -4.0)))
        & (saliency_map >= 26.0)
        & (sand > 0)
        & (den >= 0.45)
    )

    if full_169:
        px, py = (
            player_xy
            if (w == 1280 and h == 720)
            else (player_xy[0] * w / 1280.0, player_xy[1] * h / 720.0)
        )
        if use_hud_mask:
            fg &= _scaled_beach_hud_mask(h, w) == 0
        if exclude_player:
            sc_f = min(w / 1280.0, h / 720.0)
            yy, xx = np.ogrid[:h, :w]
            # 覆盖角色本体 + 左右手斜向伸出的持竿白色浮标位（实测 r5_cp5 竿尖浮标位于 (734.8, 310.2)）。
            rx_p, ry_p = 112.0 * sc_f, 132.0 * sc_f
            fg &= (((xx - px) / rx_p) ** 2 + ((yy - py) / ry_p) ** 2) > 1.0
            rod_r2 = (46.0 * sc_f) ** 2
            rod_dx, rod_dy = 96.0 * sc_f, -110.0 * sc_f
            fg &= ((xx - (px + rod_dx)) ** 2 + (yy - (py + rod_dy)) ** 2) > rod_r2
            fg &= ((xx - (px - rod_dx)) ** 2 + (yy - (py + rod_dy)) ** 2) > rod_r2
    else:
        px, py = (w * 0.5, h * 0.5)
        # 非 16:9 完整窗口截图（如 1024x711 / 4:3）左上角极边仍含 Esc 圆形按钮，仅排除极角防误检。
        if use_hud_mask and w >= 960 and h >= 540:
            fg[: int(round(95.0 * h / 720.0)), : int(round(80.0 * w / 1280.0))] = False

    fg_u8 = fg.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

    # 仅计算到非沙滩真实边界（海水/雪地/礁石/HUD）的距离，避免误把小裁剪图四边当非沙滩。
    padded = cv2.copyMakeBorder((sand > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    dist_t = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]

    # 16:9 完整帧按分辨率缩放；1:1 局部裁剪图保持物理像素尺度 (>=1.0)。
    scale = min(w / 1280.0, h / 720.0) if full_169 else max(1.0, min(w / 1280.0, h / 720.0))
    min_area = max(60, int(round(90.0 * scale * scale)))
    min_tiny_bright_area = max(28, int(round(32.0 * scale * scale)))
    max_area = int(round(5800.0 * scale * scale))
    max_side = int(round(150.0 * scale))
    min_cy_169 = 65.0 * (h / 720.0) if full_169 else 0.0

    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8)
    found: list[BeachCollectible] = []
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < min_tiny_bright_area or area > max_area or max(bw, bh) > max_side:
            continue
        is_tiny_cand = area < min_area
        if x <= 2 or y <= 2 or (x + bw) >= (w - 2) or (y + bh) >= (h - 2):
            continue
        if (max(bw, bh) / float(max(1, min(bw, bh)))) >= 2.85:
            continue
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])
        if full_169 and cy < min_cy_169:
            continue
        d_edge = float(dist_t[int(round(cy)), int(round(cx))])

        rad_x = bw * 0.58 + 12.0 * scale
        rad_y = bh * 0.58 + 12.0 * scale
        rx = np.round(cx + rad_x * cos_a).astype(int)
        ry = np.round(cy + rad_y * sin_a).astype(int)
        inb = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
        if int(np.count_nonzero(inb)) < 14:
            continue
        rx, ry = rx[inb], ry[inb]
        ring_sand = float(np.mean(sand[ry, rx] > 0))
        if d_edge < 8.0 * scale or ring_sand < (0.85 if is_tiny_cand else 0.72):
            continue
        # 外环必须为平滑均匀干沙滩（pad=12 避开物体接触阴影/光晕，双判 std 与 p85-p15 彻底剔除礁石/雪边伪目标）。
        ring_l = lab[ry, rx, 0]
        ring_std = float(np.std(ring_l))
        ring_iqr = float(np.percentile(ring_l, 85) - np.percentile(ring_l, 15))
        if ring_std > (12.0 if is_tiny_cand else 16.5) or ring_iqr > (18.0 if is_tiny_cand else 20.0):
            continue

        obj_mask = labels == lbl
        obj_pixels = lab[obj_mask]
        peak_sal = float(np.percentile(saliency_map[obj_mask], 85))
        if peak_sal < (58.0 if is_tiny_cand else 34.0):
            continue
        sub_mask = obj_mask[y : y + bh, x : x + bw]
        patch_bgr = bgr[y : y + bh, x : x + bw]
        obj_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)[sub_mask]
        if obj_hsv.size > 0:
            obj_bgr = patch_bgr[sub_mask]
            h_med, s_med, v_med = np.median(obj_hsv, axis=0)
            b_med, g_med, r_med = np.median(obj_bgr, axis=0)
            # 剔除亮青色地图追踪 UI 信标 ◎（实测 s10_cp4: (231.1,276.8), area=448, ar=1.00, H_med=90, min(B,G)-R=+94）；
            # 不按暖黄色过滤，零误杀暖橙扇贝 00b38c07、珊瑚 s9_cp5、扇贝 r5_cp5 与高饱和蓝海螺 (H≈110, cy_r=0.00)。
            ar_obj = max(bw, bh) / float(max(1, min(bw, bh)))
            if area <= int(round(2200.0 * scale * scale)) and ar_obj <= 2.0:
                ob_i = obj_bgr.astype(np.int16)
                cyan_ui_px = (
                    (obj_hsv[:, 0] >= 76)
                    & (obj_hsv[:, 0] <= 98)
                    & (obj_hsv[:, 1] >= 105)
                    & (obj_hsv[:, 2] >= 180)
                    & ((ob_i[:, 0] - ob_i[:, 1]) <= 30)
                    & ((np.minimum(ob_i[:, 0], ob_i[:, 1]) - ob_i[:, 2]) >= 45)
                )
                med_cyan_ui = (
                    76.0 <= h_med <= 98.0
                    and s_med >= 105.0
                    and v_med >= 180.0
                    and (b_med - g_med) <= 30.0
                    and (min(b_med, g_med) - r_med) >= 45.0
                )
                if med_cyan_ui or float(np.mean(cyan_ui_px)) >= 0.35:
                    continue
            # 剔除冷蓝白退潮浪花反光条（实测 r6_s1_cp1: HSV=[110,56,234], B-R=+67）；
            # 不影响高饱和蓝海螺（S≈156）与粉白/暖色贝壳（r5_cp5: H=120, V=198, B-R=17, R>G）。
            if (
                95.0 <= h_med <= 118.0
                and s_med <= 95.0
                and v_med >= 200.0
                and (b_med - r_med) >= 40.0
                and b_med > g_med > r_med
            ):
                continue
            # 剔除浅水边缘小面积偏暗青蓝杂点/亮蓝浪沫/栈桥蓝色铆钉（真蓝海螺 V≈249 且面积 >>300px）。
            if area < int(round(300.0 * scale * scale)):
                if 95.0 <= h_med <= 118.0 and s_med >= 90.0 and v_med <= 228.0:
                    continue
        obj_med = np.median(obj_pixels, axis=0)
        ring_med = np.median(lab[ry, rx], axis=0)
        rdl = float(obj_med[0] - ring_med[0])
        rdab = float(np.hypot(obj_med[1] - ring_med[1], obj_med[2] - ring_med[2]))
        rel_sal = max(rdl, 0.0) + 0.9 * rdab
        if rel_sal < (46.0 if is_tiny_cand else 28.0):
            continue
        dist_p = float(math.hypot(cx - px, cy - py))
        found.append(
            BeachCollectible(
                cx=cx,
                cy=cy,
                area_px=area,
                box=(x, y, bw, bh),
                dist_to_player=dist_p,
                saliency=rel_sal,
            )
        )

    found.sort(key=lambda item: item.dist_to_player - item.saliency * 1.5)
    return found


def has_ahead_boulder_wall(
    bgr: np.ndarray | None,
    *,
    ocean_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    sand_mask: np.ndarray | None = None,
    deep_ocean_mask: np.ndarray | None = None,
    near_coast_end: bool = False,
) -> tuple[bool, float]:
    """色调无关「正前方巨型礁石横墙」预判，返回 `(is_wall, blocked_ratio)`。

    - 正面横墙：前方走廊 `y∈[0.30, 0.54], x∈[0.36, 0.64]` 中干沙、海水、雪/草陆地占比皆低，
      且非可通行阻挡占比 `blocked_ah >= 0.62`。
    - 水岸夹逼横墙：一侧紧贴夜间发光浅海（`oc_ah <= 0.60, od_ah <= 0.15`）、另一侧被礁石封死
      （`blocked_ah >= 0.36, oc_ah + blocked_ah >= 0.80`），且背海内陆侧走廊
      （`[mid_x, 0.78*w]` 或 `[0.22*w, mid_x]`）阻挡率 `inland_blk >= 0.68`，无干沙/陆地通路可绕
      （此时 `blocked_ratio` 取 `max(blocked_ah, inland_blk)`）；若内陆侧仍有干沙（如涉水 `r6_s1_cp2`）则拒判。
    - 尽头暖棕巨石预判（仅 `near_coast_end=True`）：暖黄昏下干沙掩膜易吞并棕褐色层状巨石，
      在严格排除绿/黄绿草地（`H_med >= 20`）与平滑干沙滩（`V_med >= 176` 或 `g45 < 0.08`）后，
      捕获高纹理层状岩墙（`g45 >= 0.215, g80 >= 0.112`）或暗面巨石团块（`V_med <= 125, rock >= 0.50, blocked_ah >= 0.26`）。
    - 木栈桥豁免：`detect_pier_ramp_or_dock(bgr)` 命中时直接返回 `(False, 0.0)`，绝不把木桥/坡道/遮阳伞误判为尽头巨石墙。
    - 跨水木桥防误杀：若画面左右两侧边缘带（各 `18%` 宽）深海占比同时 `>= 0.35`，返回 `False`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return (False, 0.0)
    h, w = bgr.shape[:2]
    if h < 64 or w < 64:
        return (False, 0.0)
    if w >= 640 and h >= 360 and detect_pier_ramp_or_dock(bgr)[0]:
        return (False, 0.0)

    oc = segment_coastal_shore_water(bgr) if ocean_mask is None else ocean_mask
    lm = segment_inland_edge_mask(bgr, ocean_mask=oc) if land_mask is None else land_mask
    sm = segment_dry_sand_mask(bgr, ocean_mask=oc, land_mask=lm) if sand_mask is None else sand_mask

    y0, y1 = int(round(h * 0.30)), max(int(round(h * 0.30)) + 1, int(round(h * 0.54)))
    x0, x1 = int(round(w * 0.36)), max(int(round(w * 0.36)) + 1, int(round(w * 0.64)))
    sm_c = sm[y0:y1, x0:x1] > 0
    oc_c = oc[y0:y1, x0:x1] > 0
    lm_c = lm[y0:y1, x0:x1] > 0
    sand_ah = float(np.mean(sm_c))
    oc_ah = float(np.mean(oc_c))
    lm_ah = float(np.mean(lm_c))
    blocked_ah = float(max(0.0, 1.0 - float(np.mean(sm_c | oc_c | lm_c))))

    direct = sand_ah <= 0.14 and oc_ah <= 0.25 and lm_ah <= 0.15 and blocked_ah >= 0.62
    pinched_candidate = (
        not direct
        and sand_ah <= 0.14
        and lm_ah <= 0.15
        and blocked_ah >= 0.36
        and oc_ah <= 0.60
        and (oc_ah + blocked_ah) >= 0.80
    )
    warm_end_wall = False
    warm_end_score = blocked_ah
    if not direct and not pinched_candidate:
        if near_coast_end and oc_ah <= 0.15:
            crop = bgr[y0:y1, x0:x1]
            chsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            ch, cs, cv_ = chsv[:, :, 0], chsv[:, :, 1], chsv[:, :, 2]
            h_med = float(np.median(ch))
            s_med = float(np.median(cs))
            v_med = float(np.median(cv_))
            is_warm_hue = (h_med <= 19.0) or (h_med >= 170.0)
            if is_warm_hue and (40.0 <= s_med <= 158.0) and (40.0 <= v_med < 176.0):
                b_med = float(np.median(crop[:, :, 0]))
                r_med = float(np.median(crop[:, :, 2]))
                if (r_med - b_med) >= 12.0:
                    cgray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    gx_c = cv2.Sobel(cgray, cv2.CV_32F, 1, 0, ksize=3)
                    gy_c = cv2.Sobel(cgray, cv2.CV_32F, 0, 1, ksize=3)
                    gmag_c = np.hypot(gx_c, gy_c)
                    g45 = float(np.mean(gmag_c > 45.0))
                    g80 = float(np.mean(gmag_c > 80.0))
                    high_tex_rock = lm_ah <= 0.30 and g45 >= 0.215 and g80 >= 0.112
                    dark_mass_rock = False
                    if (not high_tex_rock) and lm_ah <= 0.25 and v_med <= 125.0 and g45 >= 0.08 and blocked_ah >= 0.26:
                        rock_px = float(
                            np.mean(
                                ((ch <= 16) | (ch >= 172))
                                & (cs >= 60)
                                & (cs <= 155)
                                & (cv_ >= 45)
                                & (cv_ <= 165)
                            )
                        )
                        bright_sand = float(np.mean(cv_ >= 175))
                        dark_mass_rock = rock_px >= 0.50 and bright_sand <= 0.15
                    if high_tex_rock or dark_mass_rock:
                        warm_end_wall = True
                        warm_end_score = min(1.0, max(0.72, blocked_ah, 0.50 + g45))
        if not warm_end_wall:
            return (False, blocked_ah)

    od = segment_open_ocean(bgr) if deep_ocean_mask is None else deep_ocean_mask
    effective_blk = warm_end_score if warm_end_wall else blocked_ah
    if pinched_candidate:
        od_ah = float(np.mean(od[y0:y1, x0:x1] > 0))
        side = detect_ocean_side(bgr, ocean_mask=od)
        if od_ah > 0.15 or side is None:
            return (False, blocked_ah)
        mid_x = (x0 + x1) // 2
        if side == "left":
            ix0, ix1 = mid_x, max(mid_x + 1, int(round(w * 0.78)))
        else:
            ix0, ix1 = int(round(w * 0.22)), max(int(round(w * 0.22)) + 1, mid_x)
        inland_blk = float(
            max(
                0.0,
                1.0
                - float(
                    np.mean(
                        (sm[y0:y1, ix0:ix1] > 0)
                        | (oc[y0:y1, ix0:ix1] > 0)
                        | (lm[y0:y1, ix0:ix1] > 0)
                    )
                ),
            )
        )
        if inland_blk < 0.68:
            return (False, blocked_ah)
        effective_blk = max(blocked_ah, inland_blk)

    ew = max(1, int(round(w * 0.18)))
    left_deep = float(np.mean(od[y0:y1, :ew] > 0))
    right_deep = float(np.mean(od[y0:y1, w - ew :] > 0))
    if left_deep >= 0.35 and right_deep >= 0.35:
        return (False, blocked_ah)
    return (True, effective_blk)


def _has_nearby_bullseye_beacon(
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    cx: float,
    cy: float,
    *,
    search_radius: int = 68,
    min_max_dist: float = 36.0,
    dist_scale: float = 2.45,
) -> bool:
    """Detect whether (cx, cy) sits next to a floating 「寻找友邻」 cyan bullseye beacon (`◎`).

    `◎` has a unique scale-invariant 3-layer concentric profile (white center dot ->
    dark charcoal ring -> vivid bright cyan outer ring) that natural water/fish never match.
    Used to reject the attached solid yellow off-screen arrow (`▸`) in the gold-fish branch
    without masking real dark fish swimming nearby (verified TP=40/40, FN=0 on 108 live frames).
    """
    h, w = vv.shape[:2]
    x0 = max(0, int(round(cx)) - search_radius)
    x1 = min(w, int(round(cx)) + search_radius + 1)
    y0 = max(0, int(round(cy)) - search_radius)
    y1 = min(h, int(round(cy)) + search_radius + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    ph = hh[y0:y1, x0:x1]
    ps = ss[y0:y1, x0:x1]
    pv = vv[y0:y1, x0:x1]
    dk = ((pv <= 105.0) & (ps <= 95.0)).astype(np.uint8)
    if int(np.count_nonzero(dk)) < 25:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(dk)
    pw, ph_h = pv.shape[1], pv.shape[0]
    for lbl in range(1, n):
        bx, by, bw, bh, area = stats[lbl]
        if area < 35 or area > 480 or bw < 8 or bh < 8 or bw > 28 or bh > 28:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 1.45:
            continue
        pcx = bx + bw * 0.5
        pcy = by + bh * 0.5
        pr = max(bw, bh) * 0.5
        beacon_r = pr * 1.85
        if math.hypot((x0 + pcx) - cx, (y0 + pcy) - cy) > max(min_max_dist, beacon_r * dist_scale):
            continue
        cx_i, cy_i = int(round(pcx)), int(round(pcy))
        center_v = float(
            np.max(pv[max(0, cy_i - 2) : min(ph_h, cy_i + 3), max(0, cx_i - 2) : min(pw, cx_i + 3)])
        )
        if center_v < 155.0:
            continue
        rd = max(3.0, pr * 0.68)
        rxd = np.round(pcx + rd * _BEACON_COS).astype(int)
        ryd = np.round(pcy + rd * _BEACON_SIN).astype(int)
        okd = (rxd >= 0) & (rxd < pw) & (ryd >= 0) & (ryd < ph_h)
        if int(okd.sum()) < 14:
            continue
        if float(np.mean((pv[ryd[okd], rxd[okd]] <= 115.0) & (ps[ryd[okd], rxd[okd]] <= 105.0))) < 0.75:
            continue
        for sc in (1.32, 1.50):
            rc = max(6.5, pr * sc)
            rxc = np.round(pcx + rc * _BEACON_COS).astype(int)
            ryc = np.round(pcy + rc * _BEACON_SIN).astype(int)
            okc = (rxc >= 0) & (rxc < pw) & (ryc >= 0) & (ryc < ph_h)
            if int(okc.sum()) < 14:
                continue
            frac = float(
                np.mean(
                    (ph[ryc[okc], rxc[okc]] >= 80.0)
                    & (ph[ryc[okc], rxc[okc]] <= 108.0)
                    & (ps[ryc[okc], rxc[okc]] >= 90.0)
                    & (pv[ryc[okc], rxc[okc]] >= 195.0)
                )
            )
            if frac >= 0.80:
                return True
    return False


def _detect_fish_branch_e_halfres(
    bgr: np.ndarray,
    *,
    water: np.ndarray,
    base_ocean: np.ndarray,
    existing: list[FishShadow],
    player_xy: tuple[float, float],
    min_y: int,
    max_y: int,
    margin_x: int = 55,
    sm_bgr_pre: np.ndarray | None = None,
    sm_hsv_pre: np.ndarray | None = None,
    oc_s_pre: np.ndarray | None = None,
    dfs_oc_pre: np.ndarray | None = None,
    dfd_oc_pre: np.ndarray | None = None,
) -> list[FishShadow]:
    """轻量 0.5× 轮廓/局部对比互补分支（Branch E），严格守卫平滑水面与色相方差。

    覆盖四类主/辅分支漏检且不放开主分支 `hh >= 99 / r >= 2` 防浪门控：
    - `ET`：顶部中央无 HUD 图标水带 `[min_y, 108)` 的清晰边缘鱼影；
    - `EC`：双掩膜扩展的青绿/翡翠浅水鱼群与强对比单鱼（以 `ring_H_std` 拒判杂色珊瑚礁与亮浪槽）；
    - `ES`：`bg_r <= 2.5` 镜面纯蓝低对比鱼（仅 `lap_med <= 1.0` 超平整深海，利用鱼影红通道微抬 + 绿跌 + 色相右移）；
    - `EB`：水面占比 `>= 72%` 的局部放大裁切巨型单鱼。
    """
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return []
    sw, sh = max(8, w // 2), max(8, h // 2)
    same_as_base = water is base_ocean
    w_s = (
        oc_s_pre
        if (same_as_base and oc_s_pre is not None)
        else cv2.resize(water, (sw, sh), interpolation=cv2.INTER_NEAREST)
    )
    if int(np.count_nonzero(w_s)) < 1200:
        return []
    sm_bgr = (
        cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        if sm_bgr_pre is None
        else sm_bgr_pre
    )
    sm_hsv = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2HSV) if sm_hsv_pre is None else sm_hsv_pre
    b_s = sm_bgr[:, :, 0].astype(np.float32)
    g_s = sm_bgr[:, :, 1].astype(np.float32)
    r_s = sm_bgr[:, :, 2].astype(np.float32)
    h_s = sm_hsv[:, :, 0].astype(np.float32)
    s_s = sm_hsv[:, :, 1].astype(np.float32)
    v_s = sm_hsv[:, :, 2].astype(np.float32)

    wb = w_s > 0
    oc_s_u8 = (
        cv2.resize(base_ocean, (sw, sh), interpolation=cv2.INTER_NEAREST)
        if oc_s_pre is None
        else oc_s_pre
    )
    bo_s = oc_s_u8 > 0
    base_px_s = int(np.count_nonzero(bo_s))
    has_base = base_px_s >= 2000
    if (
        dfs_oc_pre is not None
        and dfd_oc_pre is not None
        and (same_as_base or np.array_equal(w_s, oc_s_u8))
    ):
        dfs_s = dfs_oc_pre
        dfd_s = dfd_oc_pre
    else:
        sand_s = ((w_s == 0) & (s_s <= 85) & (v_s <= 220)).astype(np.uint8) * 255
        sand_s = cv2.morphologyEx(
            sand_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        # 限幅 2000.0 再乘 2.0，防止全白掩膜时 OpenCV distanceTransform 返回 FLT_MAX 触发 float32 溢出告警。
        dfs_s = np.minimum(cv2.distanceTransform(w_s, cv2.DIST_L2, 5), 2000.0) * 2.0
        dfd_s = np.minimum(cv2.distanceTransform(cv2.bitwise_not(sand_s), cv2.DIST_L2, 5), 2000.0) * 2.0

    max_bg_s = np.maximum(np.maximum(b_s, g_s), 1.0)
    wf = (
        wb
        & (v_s >= 28.0)
        & (v_s <= 225.0)
        & (r_s <= 0.44 * max_bg_s)
        & (h_s >= 76.0)
        & (h_s <= 122.0)
    ).astype(np.float32)
    if int(np.count_nonzero(wf)) < 500:
        wf = wb.astype(np.float32)
    qw, qh = max(8, sw // 2), max(8, sh // 2)
    # 合并 4 通道至单次 0.25x resize + GaussianBlur，并在低分辨率完成除法减少内存带宽。
    stack_s = np.dstack((wf, g_s * wf, v_s * wf, h_s * wf, r_s * wf))
    stack_q = cv2.GaussianBlur(
        cv2.resize(stack_s, (qw, qh), interpolation=cv2.INTER_AREA), (0, 0), 7.5
    )
    den_q = stack_q[:, :, 0]
    dm_q = np.maximum(den_q, 1e-4)
    inv_q = np.where(den_q > 0.05, 1.0 / dm_q, 0.0).astype(np.float32)
    bg_q = stack_q[:, :, 1:] * inv_q[:, :, None]
    bg_up = cv2.resize(bg_q, (sw, sh), interpolation=cv2.INTER_LINEAR)
    valid_bg = cv2.resize((den_q > 0.05).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    bg_g = np.where(valid_bg, bg_up[:, :, 0], g_s)
    bg_v = np.where(valid_bg, bg_up[:, :, 1], v_s)
    bg_h = np.where(valid_bg, bg_up[:, :, 2], h_s)
    bg_r = np.where(valid_bg, bg_up[:, :, 3], r_s)
    gd = bg_g - g_s
    vd = bg_v - v_s
    hs = h_s - bg_h
    r_mx = r_s / max_bg_s
    gr = gd / np.maximum(bg_g, 1.0)
    vr = vd / np.maximum(bg_v, 1.0)
    gray_s = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2GRAY)
    lap_s = np.abs(cv2.Laplacian(gray_s, cv2.CV_16S))

    hud_std_s = cv2.resize(_cached_hud_mask(h, w), (sw, sh), interpolation=cv2.INTER_NEAREST)
    hud_top_s = (
        cv2.resize(_build_top_safe_hud_mask(h, w, min_y), (sw, sh), interpolation=cv2.INTER_NEAREST)
        if min_y < 90
        else hud_std_s
    )
    mx_s = max(1, margin_x // 2)
    y_std_top = max(0, max(105, int(min_y)) // 2)
    y_bot = min(sh, max(y_std_top, int(max_y) // 2))
    med_v_b = _fast_median(v_s[bo_s]) if has_base else _fast_median(v_s[wb])

    m_subtle = (
        bo_s
        & (dfs_s >= 28.0)
        & (dfd_s >= 64.0)
        & (hud_std_s == 0)
        & (bg_r <= 2.5)
        & (s_s >= 200.0)
        & (h_s >= 98.0)
        & (h_s <= 122.0)
        & (r_s >= 6.0)
        & (r_s <= 26.0)
        & (hs >= 1.5)
        & (gd >= 6.0)
        & (gr >= 0.07)
        & (vd >= 2.0)
    )
    m_subtle[:y_std_top, :] = False
    m_subtle[y_bot:, :] = False
    if sw > mx_s * 2:
        m_subtle[:, :mx_s] = False
        m_subtle[:, sw - mx_s :] = False

    ext_only = wb & (~bo_s)
    min_dfs_ec = 20.0 if has_base else 14.0
    min_dfd_ec = 56.0 if has_base else 24.0
    very_strong_ec = (
        wb
        & (dfs_s >= 2.0)
        & (dfd_s >= 32.0)
        & (hud_std_s == 0)
        & (h_s >= 84.0)
        & (h_s <= 122.0)
        & (r_mx <= 0.42)
        & ((b_s - r_s) >= 24.0)
        & (gd >= 48.0)
        & (vd >= 42.0)
        & (gr >= 0.34)
        & (hs >= 7.0)
    )
    m_teal = (
        ext_only
        & (dfs_s >= min_dfs_ec)
        & (dfd_s >= min_dfd_ec)
        & (hud_std_s == 0)
        & (h_s >= 82.0)
        & (h_s <= 124.0)
        & (r_mx <= 0.42)
        & ((b_s - r_s) >= 24.0)
        & (v_s <= med_v_b + 15.0)
        & (
            ((gd >= 16.0) & (gr >= 0.22) & (hs >= 4.0))
            | ((vd >= 26.0) & (vr >= 0.25) & (gd >= 22.0) & (gr >= 0.24))
        )
    ) | very_strong_ec
    m_teal[:y_std_top, :] = False
    m_teal[y_bot:, :] = False
    if sw > mx_s * 2:
        m_teal[:, :mx_s] = False
        m_teal[:, sw - mx_s :] = False

    m_top = np.zeros((sh, sw), dtype=bool)
    if min_y < 105:
        m_top = (
            wb
            & (dfs_s >= 6.0)
            & (dfd_s >= 32.0)
            & (hud_top_s == 0)
            & (h_s >= 84.0)
            & (h_s <= 126.0)
            & (r_mx <= 0.42)
            & ((b_s - r_s) >= 24.0)
            & (
                ((gd >= 12.0) & (gr >= 0.14) & (vd >= 14.0) & (hs >= 2.2))
                | ((gd >= 30.0) & (vd >= 34.0) & (vr >= 0.24))
            )
        )
        m_top[: max(0, int(min_y) // 2), :] = False
        m_top[min(sh, min(int(max_y), 108) // 2) :, :] = False
        if sw > mx_s * 2:
            m_top[:, :mx_s] = False
            m_top[:, sw - mx_s :] = False

    m_big = np.zeros((sh, sw), dtype=bool)
    if float(base_px_s) / float(sw * sh) >= 0.72:
        m_big = (
            bo_s
            & (dfs_s >= 14.0)
            & (dfd_s >= 46.0)
            & (hud_std_s == 0)
            & (vd >= 28.0)
            & (vr >= 0.22)
            & (gd >= 22.0)
            & (gr >= 0.20)
            & (h_s >= 82.0)
            & (h_s <= 128.0)
            & ((b_s - r_s) >= 24.0)
        )
        m_big[:y_std_top, :] = False
        m_big[y_bot:, :] = False

    px0, py0 = player_xy
    ex_pts = [(c.cx, c.cy) for c in existing]
    out: list[FishShadow] = []
    for tag, mask in (("ET", m_top), ("EC", m_teal), ("ES", m_subtle), ("EB", m_big)):
        if int(np.count_nonzero(mask)) < 8:
            continue
        k = np.ones((3, 3), np.uint8) if tag == "EB" else np.ones((2, 2), np.uint8)
        u8 = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
        if tag == "EB":
            u8 = cv2.dilate(u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if tag == "EB":
                if area < 1200.0 or area > 14000.0:
                    continue
            else:
                min_a = 8.0 if tag == "ES" else (18.0 if tag == "ET" else 14.0)
                if area < min_a or area > 2600.0:
                    continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if tag != "EB" and max(bw, bh) > 95:
                continue
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            solidity = area / hull_a
            min_sol = 0.45 if tag == "EB" else (0.46 if tag == "EC" else 0.50)
            if solidity < min_sol:
                continue
            if (max(bw, bh) / max(1.0, float(min(bw, bh)))) > 4.2:
                continue
            cx, cy = (x + bw * 0.5) * 2.0, (y + bh * 0.5) * 2.0
            dedup_ex = 80.0 if tag == "EB" else 48.0
            if any(math.hypot(cx - ex, cy - ey) <= dedup_ex for ex, ey in ex_pts):
                continue
            # 鱼群内紧邻小鱼允许 26px 间距，避免合并漏报同群多条鱼。
            dedup_self = max(26.0, min(52.0, max(bw, bh) * 1.15))
            if any(math.hypot(cx - c.cx, cy - c.cy) <= dedup_self for c in out):
                continue
            pad = max(8, int(max(bw, bh) * 0.45) + 5)
            rx0, ry0 = max(0, x - pad), max(0, y - pad)
            rx1, ry1 = min(sw, x + bw + pad), min(sh, y + bh + pad)
            rm = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
            rm[y - ry0 : y - ry0 + bh, x - rx0 : x - rx0 + bw] = False
            if tag == "ET":
                rm &= hud_top_s[ry0:ry1, rx0:rx1] == 0
            rw_all = w_s[ry0:ry1, rx0:rx1][rm] > 0
            max_gd = float(np.max(gd[y : y + bh, x : x + bw]))
            min_rw = (
                0.72
                if tag == "ET"
                else (0.94 if tag == "ES" else (0.75 if tag == "EB" else 0.78))
            )
            if rw_all.size < 16 or float(np.mean(rw_all)) < min_rw:
                if not (tag == "EC" and max_gd >= 55.0 and float(np.mean(rw_all)) >= 0.48):
                    continue
            rl = lap_s[ry0:ry1, rx0:rx1][rm][rw_all]
            lap_med = float(np.median(rl))
            lap_p75 = float(np.percentile(rl, 75))
            body_m = u8[y : y + bh, x : x + bw] > 0
            if not np.any(body_m):
                continue
            contrast = max_gd
            if tag == "ES":
                ring_r = r_s[ry0:ry1, rx0:rx1][rm][rw_all]
                if float(np.percentile(ring_r, 60)) > 1.5:
                    continue
                b_gd = float(np.percentile(gd[y : y + bh, x : x + bw][body_m], 80))
                b_hs = float(np.median(hs[y : y + bh, x : x + bw][body_m]))
                b_r = float(np.median(r_s[y : y + bh, x : x + bw][body_m]))
                if lap_med > 1.0 or (
                    lap_p75 > 2.5 and not (b_gd >= 10.0 and lap_p75 <= 4.5)
                ):
                    continue
                if b_gd < 7.0 or b_hs < 2.2 or b_r < 9.0 or area > 450.0:
                    continue
                contrast = b_gd
            elif tag == "EC":
                ring_h_vals = h_s[ry0:ry1, rx0:rx1][rm][rw_all]
                ring_s_vals = s_s[ry0:ry1, rx0:rx1][rm][rw_all]
                ring_g_vals = g_s[ry0:ry1, rx0:rx1][rm][rw_all]
                ring_v_vals = v_s[ry0:ry1, rx0:rx1][rm][rw_all]
                ring_h_med = float(np.median(ring_h_vals))
                ring_h_std = float(np.std(ring_h_vals))
                ring_s_med = float(np.median(ring_s_vals))
                ring_v_med = float(np.median(ring_v_vals))
                ring_v_std = float(np.std(ring_v_vals))
                # 拒判亮浪槽与深水暗缘投影。
                if has_base and (
                    ring_v_med > med_v_b + 22.0
                    or ring_v_std > 32.0
                    or ring_v_med < med_v_b - 58.0
                ):
                    continue
                body_h = float(np.percentile(h_s[y : y + bh, x : x + bw][body_m], 80))
                body_g = float(np.median(g_s[y : y + bh, x : x + bw][body_m]))
                body_v = float(np.median(v_s[y : y + bh, x : x + bw][body_m]))
                dh_body = float(np.median(hs[y : y + bh, x : x + bw][body_m]))
                ring_g_med = float(np.median(ring_g_vals))
                dg_ring = ring_g_med - body_g
                dv_ring = ring_v_med - body_v
                # 极高对比度翡翠单鱼（如浮漂紧邻鱼身上方略抬高环 H 标准差至 ~10、弯尾略降 solidity 至 ~0.49）单独放行。
                ok_em_extreme = (
                    ring_h_std <= 11.5
                    and solidity >= 0.46
                    and area >= 36.0
                    and lap_med <= 6.5
                    and max_gd >= 72.0
                    and dg_ring >= 78.0
                    and dv_ring >= 62.0
                    and dh_body >= 8.0
                )
                if not ok_em_extreme:
                    if solidity < 0.50:
                        continue
                    # 非极高对比分支仍严格限制在 base_ocean 外侧扩展水区，避免扰动主分支深海防浪门控。
                    if float(np.mean(bo_s[y : y + bh, x : x + bw][body_m])) > 0.40:
                        continue
                    # 杂色浅滩珊瑚/水草环色相方差普遍 >= 10，用 ring_H_std 统一拦截。
                    h_std_cap = 7.0 if ring_h_med < 90.0 else 9.0
                    if ring_h_std > h_std_cap:
                        continue
                    ok_school = (
                        ring_s_med >= 182.0
                        and body_h >= 98.0
                        and lap_med <= 4.0
                        and dg_ring >= 18.0
                        and (dg_ring / max(1.0, ring_g_med)) >= 0.22
                        and dh_body >= 4.2
                        and (ring_v_std <= 20.0 or (not has_base) or base_px_s < 8000)
                    )
                    ok_dark = (
                        ring_s_med >= 185.0
                        and lap_med <= 1.5
                        and lap_p75 <= 4.0
                        and dv_ring >= 26.0
                        and dg_ring >= 22.0
                        and (dv_ring / max(1.0, ring_v_med)) >= 0.25
                    )
                    ok_cyan_strong = (
                        ring_s_med >= 225.0
                        and body_h >= 100.0
                        and dg_ring >= 36.0
                        and dv_ring >= 20.0
                        and dh_body >= 5.5
                        and lap_med <= 6.5
                    )
                    ok_em_strong = (
                        ring_h_std <= 6.5
                        and max_gd >= 55.0
                        and dg_ring >= 48.0
                        and dv_ring >= 44.0
                        and dh_body >= 6.0
                        and lap_med <= 5.0
                        and area >= 36.0
                    )
                    if not (ok_school or ok_dark or ok_cyan_strong or ok_em_strong):
                        continue
                contrast = max(dg_ring, dv_ring)
            elif tag == "ET":
                if lap_med > 2.5 or lap_p75 > 6.0:
                    continue
                ring_v = v_s[ry0:ry1, rx0:rx1][rm][rw_all]
                ring_g = g_s[ry0:ry1, rx0:rx1][rm][rw_all]
                dv_r = float(np.percentile(ring_v, 35)) - float(
                    np.median(v_s[y : y + bh, x : x + bw][body_m])
                )
                dg_r = float(np.percentile(ring_g, 35)) - float(
                    np.median(g_s[y : y + bh, x : x + bw][body_m])
                )
                if dv_r < 16.0 or dg_r < 12.0:
                    continue
                contrast = max(dv_r, dg_r)
            elif tag == "EB":
                if lap_med > 2.0:
                    continue
                contrast = float(np.percentile(vd[y : y + bh, x : x + bw][body_m], 85))
            out.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=max(1, int(round(area * 4.0))),
                    peak_contrast=contrast,
                    box=(int(x * 2), int(y * 2), int(bw * 2), int(bh * 2)),
                    dist_to_player=float(math.hypot(cx - px0, cy - py0)),
                )
            )
    return out


def _maybe_merge_fish_onnx(
    bgr: np.ndarray,
    candidates: list[FishShadow],
    *,
    water_mask: np.ndarray,
    min_y: int,
    max_y: int,
    player_xy: tuple[float, float],
    exclude_xy: tuple[float, float] | None,
) -> list[FishShadow]:
    """可选互补分支 4：在宽松鱼区水掩膜（>=8000 px）内运行 `fish_n_640.onnx`，保留 `exclude_xy`/`hud`/`is_gold` 守卫。"""
    global _FISH_ONNX_MISSING
    if _FISH_ONNX_MISSING or int(np.count_nonzero(water_mask)) < 8000:
        return candidates
    try:
        from fish_onnx import detect_fish_onnx, merge_fish_shadows
    except ImportError:
        _FISH_ONNX_MISSING = True
        return candidates
    from illuminant import estimate_scene_illuminant, normalize_gray_world_bgr

    yolo_input = bgr
    est = estimate_scene_illuminant(bgr)
    if est.is_strong_sunset:
        yolo_input, _, _ = normalize_gray_world_bgr(bgr, estimate=est, max_gain=2.8)
    yolo_hits = detect_fish_onnx(
        yolo_input,
        water_mask=water_mask,
        conf=0.40,
        min_y=max(92, int(min_y)),
        max_y=max_y,
        margin_x=55,
        water_pad_px=15,
        min_box_water_ratio=0.30,
        player_xy=player_xy,
    )
    if exclude_xy is not None and yolo_hits:
        # 先于 merge_fish_shadows 过滤落点光晕内的假 ONNX 框，避免去重时吞掉邻近合法鱼影。
        ex0, ey0 = float(exclude_xy[0]), float(exclude_xy[1])
        yolo_hits = [
            c
            for c in yolo_hits
            if ((c.cx - ex0) / 78.0) ** 2 + ((c.cy - ey0) / 54.0) ** 2 > 1.0
        ]
    return merge_fish_shadows(candidates, yolo_hits, dist_px=42.0)


def detect_fish_shadows(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    fish_water_mask: np.ndarray | None = None,
    min_y: int = 44,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    use_yolo: bool = True,
    use_dual_mask: bool = True,
    exclude_xy: tuple[float, float] | None = None,
) -> list[FishShadow]:
    """Detect dark navy-indigo fish silhouettes & schools across varying time-of-day lighting.

    Lighting-adaptive invariants that work from bright noon and warm sunset to dark night
    while rejecting shore/wave/coral shadows and moonlight reflections:
    1. Primary/secondary branches run strictly on `ocean_mask` (keeping `hh >= 99.0` & `r >= 2.0`
       wave guards intact) with relative local green-channel contrast (`dG / bg_G >= 0.18`),
       luminance drop (`V <= bg_V - 7`), and navy-indigo hue shift (`dH >= +3.2`).
    2. Optional dual-mask (`segment_fish_water_candidates`) + lightweight 0.5x Branch E recovers
       shallow teal/emerald fish schools, mirror-flat pure-blue subtle fish, clean top-band
       edge fish (`y >= min_y`), and close-up zoomed silhouettes without polluting navigation masks.
    """
    h, w = bgr.shape[:2]
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    has_base_ocean = bool(np.any(ocean))
    use_half = w >= 160 and h >= 120
    sm_bgr_shared = (
        cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if use_half else None
    )
    fish_water: np.ndarray | None = None
    if fish_water_mask is not None:
        fish_water = fish_water_mask
    elif use_dual_mask:
        fish_water = segment_fish_water_candidates(
            bgr, base_ocean=ocean, _half_bgr=sm_bgr_shared
        )

    candidates: list[FishShadow] = []
    yolo_water = ocean if fish_water is None else fish_water
    if not has_base_ocean:
        if fish_water is not None and int(np.count_nonzero(fish_water)) >= 4000:
            candidates = _detect_fish_branch_e_halfres(
                bgr,
                water=fish_water,
                base_ocean=ocean,
                existing=[],
                player_xy=player_xy,
                min_y=min_y,
                max_y=max_y,
                sm_bgr_pre=sm_bgr_shared,
            )
            if use_yolo:
                candidates = _maybe_merge_fish_onnx(
                    bgr,
                    candidates,
                    water_mask=yolo_water,
                    min_y=min_y,
                    max_y=max_y,
                    player_xy=player_xy,
                    exclude_xy=exclude_xy,
                )
            if exclude_xy is not None and candidates:
                ex0, ey0 = float(exclude_xy[0]), float(exclude_xy[1])
                candidates = [
                    c
                    for c in candidates
                    if ((c.cx - ex0) / 78.0) ** 2 + ((c.cy - ey0) / 54.0) ** 2 > 1.0
                ]
            candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
        return candidates

    hud = _cached_hud_mask(h, w)
    if exclude_xy is not None:
        hud = hud.copy()
        # 8611a7e：瞄准期间屏蔽活跃抛竿落点及其发光光晕，防止暗夜海面自追假鱼影。
        cv2.ellipse(
            hud,
            (int(round(exclude_xy[0])), int(round(exclude_xy[1]))),
            (78, 54),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)

    # 0.5x distanceTransform 提速 ~4x，并复用 sm_bgr/sm_hsv/oc_s/dfs_s/dfd_s 给 Branch E 与低频背景模糊。
    sm_hsv_shared: np.ndarray | None = None
    oc_s_shared: np.ndarray | None = None
    dfs_s_shared: np.ndarray | None = None
    dfd_s_shared: np.ndarray | None = None
    if use_half and sm_bgr_shared is not None:
        dsw, dsh = w // 2, h // 2
        sm_hsv_shared = cv2.cvtColor(sm_bgr_shared, cv2.COLOR_BGR2HSV)
        oc_s_shared = cv2.resize(ocean, (dsw, dsh), interpolation=cv2.INTER_NEAREST)
        sand_s = (
            (oc_s_shared == 0) & (sm_hsv_shared[:, :, 1] <= 85) & (sm_hsv_shared[:, :, 2] <= 220)
        ).astype(np.uint8) * 255
        sand_s = cv2.morphologyEx(
            sand_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        dfs_s_shared = np.minimum(cv2.distanceTransform(oc_s_shared, cv2.DIST_L2, 5), 2000.0) * 2.0
        dfd_s_shared = (
            np.minimum(cv2.distanceTransform(cv2.bitwise_not(sand_s), cv2.DIST_L2, 5), 2000.0) * 2.0
        )
        dist_from_shore = cv2.resize(dfs_s_shared, (w, h), interpolation=cv2.INTER_LINEAR)
        dist_from_sand = cv2.resize(dfd_s_shared, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        sand_like = ((ocean == 0) & (ss <= 85.0) & (vv <= 220.0)).astype(np.uint8) * 255
        sand_like = cv2.morphologyEx(
            sand_like, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        dist_from_shore = np.minimum(cv2.distanceTransform(ocean, cv2.DIST_L2, 5), 4000.0)
        dist_from_sand = np.minimum(
            cv2.distanceTransform(cv2.bitwise_not(sand_like), cv2.DIST_L2, 5), 4000.0
        )

    std_min_y = max(105, int(min_y))
    edge_margin_x = 55 if w > 110 else 0
    search = (dist_from_shore >= 8.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search[:std_min_y, :] = False
    if max_y < h:
        search[max_y:, :] = False
    if edge_margin_x > 0:
        search[:, :edge_margin_x] = False
        search[:, w - edge_margin_x :] = False

    # Adaptive local water baseline covering dark night through bright sunlit/moonlit/overcast water.
    bg_diff = b - g
    b_safe = np.maximum(b, 1.0)
    r_ratio = r / b_safe
    ocean_px = ocean > 0
    ocean_px_count = int(np.count_nonzero(ocean_px))
    ocean_r_med = _fast_median(r_ratio[ocean_px]) if ocean_px_count else 0.12
    ocean_v_med = _fast_median(vv[ocean_px]) if ocean_px_count else 120.0
    w_r_cap = max(0.20, min(0.46, ocean_r_med + 0.08))
    if use_half and sm_bgr_shared is not None and sm_hsv_shared is not None and oc_s_shared is not None:
        # 在 0.5x -> 0.25x 打包单次高斯模糊并在 0.25x 完成除法，节省 5 组全分辨率浮点乘法与除法。
        bs_f = sm_bgr_shared[:, :, 0].astype(np.float32)
        gs_f = sm_bgr_shared[:, :, 1].astype(np.float32)
        rs_f = sm_bgr_shared[:, :, 2].astype(np.float32)
        hs_f = sm_hsv_shared[:, :, 0].astype(np.float32)
        vs_f = sm_hsv_shared[:, :, 2].astype(np.float32)
        oc_sb = oc_s_shared > 0
        wf_s = (
            oc_sb
            & (vs_f >= 28.0)
            & (vs_f <= 220.0)
            & (rs_f <= w_r_cap * np.maximum(bs_f, 1.0))
            & (hs_f >= 78.0)
            & (hs_f <= 118.0)
        ).astype(np.float32)
        wf_count_approx = int(np.count_nonzero(wf_s)) * 4
        if wf_count_approx < 2000 and ocean_px_count > 0:
            wf_s = oc_sb.astype(np.float32)
            wf_count_approx = ocean_px_count
        qw, qh = max(16, w // 4), max(16, h // 4)
        stk_s = np.dstack((wf_s, gs_f * wf_s, vs_f * wf_s, hs_f * wf_s, bs_f * wf_s))
        stk_q = cv2.GaussianBlur(
            cv2.resize(stk_s, (qw, qh), interpolation=cv2.INTER_AREA), (0, 0), 7.5
        )
        den_q = stk_q[:, :, 0]
        inv_q = np.where(den_q > 0.05, 1.0 / np.maximum(den_q, 1e-4), 0.0).astype(np.float32)
        bg_q = stk_q[:, :, 1:] * inv_q[:, :, None]
        bg_up = cv2.resize(bg_q, (w, h), interpolation=cv2.INTER_LINEAR)
        den_ok = (
            cv2.resize((den_q > 0.05).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )
        bg_g = np.where(den_ok, bg_up[:, :, 0], g)
        bg_v = np.where(den_ok, bg_up[:, :, 1], vv)
        bg_h = np.where(den_ok, bg_up[:, :, 2], 98.0)
        bg_b = np.where(den_ok, bg_up[:, :, 3], b)
    else:
        w_f = (
            ocean_px
            & (vv >= 28.0)
            & (vv <= 220.0)
            & (r_ratio <= w_r_cap)
            & (hh >= 78.0)
            & (hh <= 118.0)
        ).astype(np.float32)
        wf_count_approx = int(np.count_nonzero(w_f))
        if wf_count_approx < 2000 and ocean_px_count > 0:
            w_f = ocean_px.astype(np.float32)
            wf_count_approx = ocean_px_count
        den = _fast_gaussian_sigma(w_f, sigma=30.0)
        denom = np.maximum(den, 1e-4)
        bg_g = np.where(den > 0.05, _fast_gaussian_sigma(g * w_f, sigma=30.0) / denom, g)
        bg_v = np.where(den > 0.05, _fast_gaussian_sigma(vv * w_f, sigma=30.0) / denom, vv)
        bg_h = np.where(den > 0.05, _fast_gaussian_sigma(hh * w_f, sigma=30.0) / denom, 98.0)
        bg_b = np.where(den > 0.05, _fast_gaussian_sigma(b * w_f, sigma=30.0) / denom, b)

    g_drop = bg_g - g
    v_drop = bg_v - vv
    h_shift = hh - bg_h
    dark_scale = float(np.clip(ocean_v_med / 110.0, 0.55, 1.0))
    min_bg_diff = np.maximum(10.0 * dark_scale, 0.17 * bg_v)

    fish_px = (
        search
        & (g_drop >= 8.5 * dark_scale)
        & (g_drop >= 0.17 * np.maximum(bg_g, 1.0))
        & (v_drop >= 7.0 * dark_scale)
        & (h_shift >= 2.2)
        & (hh >= 99.0)
        & (hh <= 130.0)
        & (bg_diff >= min_bg_diff)
        & (r >= 2.0)
        & (r <= 0.44 * b_safe)
    ).astype(np.uint8) * 255

    fish_px = cv2.morphologyEx(
        fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    # 77ec3f1：16 灰阶跌落 + 按候选自身像素 raw_mask 懒加载查询，无候选帧跳过全图连通域计算。
    dark_labels_cache: list[np.ndarray | None] = [None]
    shore_edge_mask = dist_from_shore <= 3.0
    shore_touch_cache: dict[int, bool] = {}

    def _is_shore_attached_shadow(
        bx: int,
        by: int,
        bbw: int,
        bbh: int,
        raw_mask: np.ndarray | None = None,
    ) -> bool:
        dark_labels = dark_labels_cache[0]
        if dark_labels is None:
            unclipped_dark = ocean_px & ((v_drop >= 16.0) | (g_drop >= 16.0))
            _, dark_labels, _, _ = cv2.connectedComponentsWithStats(unclipped_dark.astype(np.uint8))
            dark_labels_cache[0] = dark_labels
        patch = dark_labels[by : by + bbh, bx : bx + bbw]
        nonzero = patch[raw_mask & (patch > 0)] if raw_mask is not None else patch[patch > 0]
        if nonzero.size == 0:
            return False
        u_lbls, counts = np.unique(nonzero, return_counts=True)
        dom = int(u_lbls[int(np.argmax(counts))])
        cached = shore_touch_cache.get(dom)
        if cached is not None:
            return cached
        attached = int(np.count_nonzero((dark_labels == dom) & shore_edge_mask)) >= 12
        shore_touch_cache[dom] = attached
        return attached

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    if int(np.count_nonzero(fish_px)) >= 75:
        grouped = cv2.dilate(
            fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        )
        num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    else:
        num = 1
        labels = fish_px
        stats = np.empty((0, 5), dtype=np.int32)
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 200:
            continue
        sub_lbl = labels[y : y + bh, x : x + bw] == lbl
        sub_raw = (fish_px[y : y + bh, x : x + bw] > 0) & sub_lbl
        raw_px = int(np.sum(sub_raw))
        if raw_px < 75 or raw_px > 4500:
            continue
        if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
            continue
        ys, xs = np.nonzero(sub_raw)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
        peak_rel = float(
            np.percentile(
                g_drop[y + ys, x + xs] / np.maximum(bg_g[y + ys, x + xs], 1.0), 90
            )
        )
        med_dh = float(np.median(h_shift[y + ys, x + xs]))
        # a1e62dd：剔除落入发光亮浪兜（远亮于开阔深海中位亮度 +25）的伪暗影。
        if float(np.median(vv[y + ys, x + xs])) > ocean_v_med + 25.0:
            continue
        shore_d = float(dist_from_shore[int(round(cy)), int(round(cx))])
        pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
        rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
        ocean_ring = float(np.mean(ocean[rys, rxs] > 0))
        if ocean_ring < 0.50:
            continue
        # 开阔纯深海（距岸 >= 18px、海洋环 >= 0.72）的强绿通道跌落中/大鱼影（如夜海旗鱼/大背鳍鱼），
        # 色相偏移 `med_dh` 实测约 2.6..3.0，放宽至 >= 1.8；弱候选与近岸仍维持严格色相门限防礁石误报。
        strong_open_ocean = (
            raw_px >= 110
            and peak_dg >= 14.5
            and peak_rel >= 0.19
            and ocean_ring >= 0.72
            and shore_d >= 18.0
        )
        min_rel = 0.19 if strong_open_ocean else 0.22
        min_dh = 1.8 if strong_open_ocean else 3.2
        if peak_dg < 11.0 * dark_scale or peak_rel < min_rel or med_dh < min_dh:
            continue
        if shore_d < 18.0 and med_dh < 4.2:
            continue
        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dg,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
            )
        )

    # Secondary branch A: neutral-hue / daytime dark aquatic silhouettes surrounded 360deg
    # by brighter open ocean (sunlit turquoise water drops V/G while keeping dH ~ -2..+2).
    search_day = (dist_from_shore >= 12.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search_day[:std_min_y, :] = False
    if max_y < h:
        search_day[max_y:, :] = False
    if edge_margin_x > 0:
        search_day[:, :edge_margin_x] = False
        search_day[:, w - edge_margin_x :] = False
    min_day_bg = np.minimum(2.0, (bg_b - bg_g) + 5.0)
    day_px = (
        search_day
        & (v_drop >= 16.0 * dark_scale)
        & (v_drop >= 0.15 * np.maximum(bg_v, 1.0))
        & (g_drop >= 10.0 * dark_scale)
        & (g_drop >= 0.14 * np.maximum(bg_g, 1.0))
        & (hh >= 78.0)
        & (hh <= 130.0)
        & (bg_diff >= min_day_bg)
        & ((b - r) >= 18.0)
        & (r <= 0.48 * b_safe)
    ).astype(np.uint8) * 255
    day_px = cv2.morphologyEx(
        day_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    if int(np.count_nonzero(day_px)) >= 80:
        day_grouped = cv2.dilate(
            day_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        d_num, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(day_grouped)
        for lbl in range(1, d_num):
            x, y, bw, bh, _ = d_stats[lbl]
            if max(bw, bh) > 220:
                continue
            sub_lbl = d_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (day_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 80 or raw_px > 5000:
                continue
            if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            body_v = float(np.median(vv[y + ys, x + xs]))
            body_g = float(np.median(g[y + ys, x + xs]))
            pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.58:
                continue
            ring_v_p25 = float(np.percentile(vv[rys, rxs], 25))
            ring_g_p25 = float(np.percentile(g[rys, rxs], 25))
            dv25 = ring_v_p25 - body_v
            dg25 = ring_g_p25 - body_g
            min_dg25 = min(20.0 * dark_scale, max(8.0, 0.17 * ring_g_p25))
            if (
                dv25 < 22.0 * dark_scale
                or dg25 < min_dg25
                or (dv25 / max(ring_v_p25, 1.0)) < 0.19
                or (dg25 / max(ring_g_p25, 1.0)) < 0.17
            ):
                continue
            if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                continue
            dist = float(np.hypot(cx - px0, cy - py0))
            candidates.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=raw_px,
                    peak_contrast=dv25,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=dist,
                )
            )

    # Secondary branch B: gold-rimmed high-quality fish silhouettes inside cool deep ocean.
    # Open ocean has B > G >> R (r - b << 0), while an emissive golden/pale-gold rim creates a
    # bright warm yellow/chartreuse-gold outline (H in [10, 56], S >= 22, V >= max(bg_V + 28, 115),
    # R > B + 8, G > B + 12) completely surrounded by cool blue ocean water.
    search_gold = (dist_from_shore >= 10.0) & (dist_from_sand >= 50.0) & (hud == 0)
    search_gold[:105, :] = False
    if max_y < h:
        search_gold[max_y:, :] = False
    # d82aff3：涉水浅海草时挖除角色自身与头顶黄色名牌/称号矩形，防误检为金边鱼。
    px_i, py_i = int(round(px0)), int(round(py0))
    search_gold[
        max(0, py_i - 145) : min(h, py_i + 45),
        max(0, px_i - 48) : min(w, px_i + 48),
    ] = False
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search_gold
        & (hh >= 10.0)
        & (hh <= 56.0)
        & (ss >= 22.0)
        & (vv >= np.maximum(bg_v + 28.0, 115.0))
        & (rb_diff >= 8.0)
        & (gb_diff >= 12.0)
    ).astype(np.uint8) * 255

    if int(np.count_nonzero(gold_px)) >= 36:
        gold_grouped = cv2.dilate(
            gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_lbl = g_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 36 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            if peak_gold < 22.0 or peak_gb < 28.0:
                continue
            # 过滤悬浮「寻找友邻」青色信标 `◎` 旁附带的实心黄色指向箭头 `▸`（含白芯微连时原始跨度 <= 38px，距心 <= 36px）。
            raw_span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            if raw_px <= 280 and raw_span <= 38 and _has_nearby_bullseye_beacon(hh, ss, vv, cx, cy):
                continue
            pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            # 18f2711：中位数抗离群亮点，合并半径放宽至 55px（保留本地 hh>=10 暖日落金边）。
            if float(np.median(rb_diff[rys, rxs])) > -18.0:
                continue

            # Merge with an overlapping dark-body fish shadow if both interior and gold rim matched.
            merged = False
            for idx, existing in enumerate(candidates):
                if float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 55.0:
                    ex0, ey0, ebw, ebh = existing.box
                    nx0 = min(ex0, int(x))
                    ny0 = min(ey0, int(y))
                    nx1 = max(ex0 + ebw, int(x + bw))
                    ny1 = max(ey0 + ebh, int(y + bh))
                    candidates[idx] = FishShadow(
                        cx=existing.cx,
                        cy=existing.cy,
                        area_px=existing.area_px + raw_px,
                        peak_contrast=max(existing.peak_contrast, peak_gold),
                        box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                        dist_to_player=existing.dist_to_player,
                        is_gold=True,
                    )
                    merged = True
                    break
            if not merged:
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_gold,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        is_gold=True,
                    )
                )

    # Secondary branch C（上游 b91601d + 5692c3a）：黄昏/晚霞暖反光海面中的冷色度与紫梅暗对比鱼影。
    if ocean_r_med >= 0.48 and int(np.count_nonzero(ocean_px)) >= 15000:
        br = b - r
        w_dusk = (ocean_px & (vv >= 30.0) & (vv <= 125.0)).astype(np.float32)
        den_d = _fast_gaussian_sigma(w_dusk, sigma=30.0)
        denom_d = np.maximum(den_d, 1e-4)
        bg_s_d = np.where(den_d > 0.05, _fast_gaussian_sigma(ss * w_dusk, sigma=30.0) / denom_d, ss)
        bg_br_d = np.where(den_d > 0.05, _fast_gaussian_sigma(br * w_dusk, sigma=30.0) / denom_d, br)
        s_boost = ss - bg_s_d
        br_boost = br - bg_br_d

        search_dusk = (dist_from_shore >= 10.0) & (hud == 0)
        search_dusk[:95, :] = False
        if max_y < h:
            search_dusk[max_y:, :] = False
        dusk_cool_px = (
            search_dusk
            & (hh >= 97.0)
            & (hh <= 118.0)
            & (ss >= 58.0)
            & (vv >= 40.0)
            & (vv <= 105.0)
            & (s_boost >= 16.0)
            & (br_boost >= 7.0)
            & ((b - g) >= 11.0)
        )
        dusk_dark_px = (
            search_dusk
            & (ocean_r_med >= 0.68)
            & (v_drop >= 10.0)
            & ((br_boost >= 10.0) | (v_drop >= 16.0))
            & (vv >= 30.0)
            & (vv <= 95.0)
            & ((r - b) <= 18.0)
        )
        dusk_px = (dusk_cool_px | dusk_dark_px).astype(np.uint8) * 255
        dusk_px = cv2.morphologyEx(
            dusk_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(dusk_px)) >= 75:
            dusk_grouped = cv2.dilate(
                dusk_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            )
            dk_num, dk_labels, dk_stats, _ = cv2.connectedComponentsWithStats(dusk_grouped)
            for lbl in range(1, dk_num):
                x, y, bw, bh, _ = dk_stats[lbl]
                if max(bw, bh) > 200:
                    continue
                sub_raw = (dusk_px[y : y + bh, x : x + bw] > 0) & (
                    dk_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 75 or raw_px > 4500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                peak_s = float(np.percentile(s_boost[y + ys, x + xs], 90))
                peak_br = float(np.percentile(br_boost[y + ys, x + xs], 90))
                peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
                if not (
                    (peak_s >= 24.0 and peak_br >= 10.0)
                    or (ocean_r_med >= 0.90 and peak_br >= 14.0 and peak_dv >= 12.0)
                    or (ocean_r_med >= 0.68 and peak_dv >= 18.0)
                ):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.70:
                    continue
                body_s = float(np.median(ss[y + ys, x + xs]))
                body_br = float(np.median(br[y + ys, x + xs]))
                body_v = float(np.median(vv[y + ys, x + xs]))
                ring_s_p75 = float(np.percentile(ss[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_br_p75 = float(np.percentile(br[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_v_p25 = float(np.percentile(vv[rys[oc_ring_mask], rxs[oc_ring_mask]], 25))
                ok_cool = (body_s - ring_s_p75) >= 14.0 and (body_br - ring_br_p75) >= 6.0
                ok_plum = (
                    ocean_r_med >= 0.90
                    and (body_br - ring_br_p75) >= 10.0
                    and (ring_v_p25 - body_v) >= 8.0
                )
                ok_slate_dark = ocean_r_med >= 0.68 and (
                    ((ring_v_p25 - body_v) >= 15.0 and (body_br - ring_br_p75) >= 2.0)
                    or (ring_v_p25 - body_v) >= 20.0
                )
                if not (ok_cool or ok_plum or ok_slate_dark):
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=max(peak_s, peak_br),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                    )
                )

    # Secondary branch D（上游 5692c3a）：深蓝夜海/蓝调时刻亮边鱼影 `night_rim`（Sobel 梯度 >= 26 过滤光滑波浪）。
    if ocean_v_med <= 88.0 and ocean_r_med < 0.72 and ocean_px_count >= 15000:
        if wf_count_approx < ocean_px_count // 2:
            w_rim = ocean_px.astype(np.float32)
            den_r = _fast_gaussian_sigma(w_rim, sigma=30.0)
            denom_r = np.maximum(den_r, 1e-4)
            bg_v_rim = np.where(den_r > 0.05, _fast_gaussian_sigma(vv * w_rim, sigma=30.0) / denom_r, vv)
            bg_b_rim = np.where(den_r > 0.05, _fast_gaussian_sigma(b * w_rim, sigma=30.0) / denom_r, b)
            bg_h_rim = np.where(den_r > 0.05, _fast_gaussian_sigma(hh * w_rim, sigma=30.0) / denom_r, hh)
        else:
            bg_v_rim, bg_b_rim, bg_h_rim = bg_v, bg_b, bg_h
        v_boost = vv - bg_v_rim
        b_boost = b - bg_b_rim
        h_shift_rim = hh - bg_h_rim
        gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
        v_grad = np.hypot(gx, gy)
        rim_r_cap = max(0.48, ocean_r_med + 0.08)
        search_rim = (dist_from_shore >= 20.0) & (dist_from_sand >= 46.0) & (hud == 0)
        search_rim[:95, :] = False
        if max_y < h:
            search_rim[max_y:, :] = False
        search_rim[:, :65] = False
        search_rim[:, max(65, w - 65) :] = False
        rim_px = (
            search_rim
            & (v_boost >= 6.0)
            & (b_boost >= 6.0)
            & (v_boost <= 42.0)
            & (vv <= 124.0)
            & (h_shift_rim <= 1.2)
            & (h_shift_rim >= -4.5)
            & (hh >= 95.0)
            & (hh <= 112.0)
            & (ss >= 95.0)
            & (ss <= 215.0)
            & ((b - g) >= 8.0)
            & (r_ratio <= rim_r_cap)
        ).astype(np.uint8) * 255
        rim_px = cv2.morphologyEx(
            rim_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(rim_px)) >= 65:
            rim_grouped = cv2.dilate(
                rim_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
            rm_num, rm_labels, rm_stats, _ = cv2.connectedComponentsWithStats(rim_grouped)
            for lbl in range(1, rm_num):
                x, y, bw, bh, _ = rm_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (rim_px[y : y + bh, x : x + bw] > 0) & (
                    rm_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 65 or raw_px > 3800:
                    continue
                ys, xs = np.nonzero(sub_raw)
                span_x = float(xs.max() - xs.min() + 1)
                span_y = float(ys.max() - ys.min() + 1)
                aspect = max(span_x, span_y) / max(min(span_x, span_y), 1.0)
                if aspect > 4.0:
                    continue
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                if cx < 40.0 or cx > w - 40.0:
                    continue
                peak_dv = float(np.percentile(v_boost[y + ys, x + xs], 90))
                peak_db = float(np.percentile(b_boost[y + ys, x + xs], 90))
                if peak_dv < 10.0 or peak_db < 10.0:
                    continue
                grad_p90 = float(np.percentile(v_grad[y + ys, x + xs], 90))
                if grad_p90 < 26.0:
                    continue
                # d82aff3：低填充细波纹（<6%）需更高菲涅尔边缘梯度（>=56）。
                if (raw_px / max(float(bw * bh), 1.0)) < 0.06 and grad_p90 < 56.0:
                    continue
                # 77ec3f1：真水下鱼影亮边偏青/中性（<=+0.05），月光水面波纹偏靛蓝（>=+0.07）。
                if float(np.median(h_shift_rim[y + ys, x + xs])) > 0.05:
                    continue
                if float(np.median(ss[y + ys, x + xs])) < 105.0:
                    continue
                # 77ec3f1 + v0.1.13 5282224：较亮月光夜海（ocean_v_med >= 70）分层过滤细小波纹斑点、追加梯度 p95 与高通 p98；
                # 65..109 px 的高对比紧凑真小鱼影（vg_p95>=45, vhp_p98>=10, fill>=0.08, aspect<=4.5）予以保留，避免硬阈值误杀。
                if ocean_v_med >= 70.0:
                    if ocean_v_med > 72.0 and raw_px < 65:
                        continue
                    sub_vg_box = v_grad[y : y + bh, x : x + bw]
                    vg_p95 = float(np.percentile(sub_vg_box, 95))
                    if vg_p95 < 35.0:
                        continue
                    py0_b, py1_b = max(0, y - 8), min(h, y + bh + 8)
                    px0_b, px1_b = max(0, x - 8), min(w, x + bw + 8)
                    v_blur = cv2.GaussianBlur(vv[py0_b:py1_b, px0_b:px1_b], (0, 0), 3.0)
                    v_hp = vv[y : y + bh, x : x + bw] - v_blur[y - py0_b : y - py0_b + bh, x - px0_b : x - px0_b + bw]
                    vhp_p98 = float(np.percentile(v_hp, 98))
                    if vhp_p98 < 7.0:
                        continue
                    if ocean_v_med > 72.0 and raw_px < 110:
                        fill_r = raw_px / max(float(bw * bh), 1.0)
                        aspect_r = max(bw, bh) / max(float(min(bw, bh)), 1.0)
                        if vg_p95 < 45.0 or vhp_p98 < 10.0 or fill_r < 0.08 or aspect_r > 4.5:
                            continue
                # 拒绝高红抬升白沫/浪花（如 ΔR>=14），保留真夜海亮青/中性菲涅尔边。
                if float(np.median(r_ratio[y + ys, x + xs])) > (ocean_r_med + 0.042):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.80:
                    continue
                ring_v = vv[rys[oc_ring_mask], rxs[oc_ring_mask]]
                ring_v_p75 = float(np.percentile(ring_v, 75))
                body_v_p90 = float(np.percentile(vv[y + ys, x + xs], 90))
                body_v_p50 = float(np.percentile(vv[y + ys, x + xs], 50))
                if ring_v_p75 > ocean_v_med + 16.0:
                    continue
                if (body_v_p90 - ring_v_p75) < 8.5 or (body_v_p50 - float(np.median(ring_v))) < 4.5:
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_dv,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                    )
                )

    # 分支 3：暗夜亮青鱼影（仅在深海面积 >= 8000 且海面中位亮度 <= 105 时启用，白天零影响）。
    # 暗夜深海 BGR≈[79~87,48~51,19~20] 时，实机鱼影比周围海面更亮偏青且 R 几乎不变。
    ocean_bool = ocean_px
    if ocean_px_count >= 8000:
        med_v = ocean_v_med
        if med_v <= 105.0:
            search_night = (dist_from_shore >= 20.0) & (dist_from_sand >= 50.0) & (hud == 0)
            search_night[:105, :] = False
            if max_y < h:
                search_night[max_y:, :] = False
            # 裁掉左右各 65px，过滤屏幕边缘亮波纹误报。
            search_night[:, :65] = False
            search_night[:, max(65, w - 65) :] = False

            if use_half and sm_bgr_shared is not None and sm_hsv_shared is not None and oc_s_shared is not None:
                wf_ns = (
                    (oc_s_shared > 0)
                    & (vs_f >= max(24.0, med_v - 18.0))
                    & (vs_f <= min(130.0, med_v + 18.0))
                    & (rs_f <= 0.28 * np.maximum(bs_f, 1.0))
                    & (hs_f >= 94.0)
                    & (hs_f <= 118.0)
                ).astype(np.float32)
                stkn_s = np.dstack((wf_ns, bs_f * wf_ns, gs_f * wf_ns, rs_f * wf_ns))
                stkn_q = cv2.GaussianBlur(
                    cv2.resize(stkn_s, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA),
                    (0, 0),
                    7.5,
                )
                den_nq = stkn_q[:, :, 0]
                inv_nq = np.where(den_nq > 0.08, 1.0 / np.maximum(den_nq, 1e-4), 0.0).astype(np.float32)
                bgn_up = cv2.resize(stkn_q[:, :, 1:] * inv_nq[:, :, None], (w, h), interpolation=cv2.INTER_LINEAR)
                den_nok = (
                    cv2.resize((den_nq > 0.08).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                )
                bg_b_n = np.where(den_nok, bgn_up[:, :, 0], b)
                bg_g_n = np.where(den_nok, bgn_up[:, :, 1], g)
                bg_r_n = np.where(den_nok, bgn_up[:, :, 2], r)
            else:
                wf_n = (
                    ocean_bool
                    & (vv >= max(24.0, med_v - 18.0))
                    & (vv <= min(130.0, med_v + 18.0))
                    & (r_ratio <= 0.28)
                    & (hh >= 94.0)
                    & (hh <= 118.0)
                ).astype(np.float32)
                den_n = _fast_gaussian_sigma(wf_n, sigma=30.0)
                denom_n = np.maximum(den_n, 1e-4)
                bg_b_n = np.where(den_n > 0.08, _fast_gaussian_sigma(b * wf_n, sigma=30.0) / denom_n, b)
                bg_g_n = np.where(den_n > 0.08, _fast_gaussian_sigma(g * wf_n, sigma=30.0) / denom_n, g)
                bg_r_n = np.where(den_n > 0.08, _fast_gaussian_sigma(r * wf_n, sigma=30.0) / denom_n, r)
            b_rise = b - bg_b_n
            g_rise = g - bg_g_n
            r_rise = r - bg_r_n

            night_px = (
                search_night
                & (bg_b_n <= 110.0)
                & (g_rise >= 8.5)
                & (b_rise >= 10.5)
                & ((b_rise + g_rise) >= 22.0)
                & (r <= 36.0)
                & (r_rise <= 12.0)
                & (hh >= 98.0)
                & (hh <= 112.0)
                & (ss >= 155.0)
                & ((b - g) >= 22.0)
                & ((b - r) >= 42.0)
            ).astype(np.uint8) * 255
            night_px = cv2.morphologyEx(
                night_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            if int(np.count_nonzero(night_px)) >= 90:
                night_grouped = cv2.dilate(
                    night_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
                )
                n_num, n_labels, n_stats, _ = cv2.connectedComponentsWithStats(night_grouped)
                for lbl in range(1, n_num):
                    x, y, bw, bh, _ = n_stats[lbl]
                    if max(bw, bh) > 190:
                        continue
                    sub_lbl = n_labels[y : y + bh, x : x + bw] == lbl
                    sub_raw = (night_px[y : y + bh, x : x + bw] > 0) & sub_lbl
                    raw_px = int(np.sum(sub_raw))
                    if raw_px < 90 or raw_px > 3500:
                        continue
                    ys, xs = np.nonzero(sub_raw)
                    cx = x + float(np.mean(xs))
                    cy = y + float(np.mean(ys))
                    peak_gr = float(np.percentile(g_rise[y + ys, x + xs], 90))
                    peak_br = float(np.percentile(b_rise[y + ys, x + xs], 90))
                    med_rr = float(np.median(r_rise[y + ys, x + xs]))
                    # 真鱼亮青而红通道几乎不抬升，借此区分白沫、边缘浪花与浅滩珊瑚。
                    if peak_gr < 14.0 or peak_br < 18.0 or not (-1.0 <= med_rr <= 5.5):
                        continue
                    pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
                    rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                    rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                    if float(np.mean(ocean[rys, rxs] > 0)) < 0.80:
                        continue
                    if any(float(np.hypot(c.cx - cx, c.cy - cy)) <= 45.0 for c in candidates):
                        continue
                    dist = float(np.hypot(cx - px0, cy - py0))
                    candidates.append(
                        FishShadow(
                            cx=cx,
                            cy=cy,
                            area_px=raw_px,
                            peak_contrast=max(peak_br, peak_gr),
                            box=(int(x), int(y), int(bw), int(bh)),
                            dist_to_player=dist,
                        )
                    )

    # 互补分支 E：轻量 0.5× 双掩膜青绿鱼群 / 镜面纯蓝低对比鱼 / 顶部无 HUD 边缘鱼 / 局部放大单鱼。
    if fish_water is not None or min_y < 105:
        extra_e = _detect_fish_branch_e_halfres(
            bgr,
            water=ocean if fish_water is None else fish_water,
            base_ocean=ocean,
            existing=candidates,
            player_xy=player_xy,
            min_y=min_y,
            max_y=max_y,
            sm_bgr_pre=sm_bgr_shared,
            sm_hsv_pre=sm_hsv_shared,
            oc_s_pre=oc_s_shared,
            dfs_oc_pre=dfs_s_shared,
            dfd_oc_pre=dfd_s_shared,
        )
        if extra_e:
            candidates.extend(extra_e)

    # 抑制最左/最右极边（x < 55 或 x > w - 55）栈桥立柱/边缘暗影误报（如 007108@(50,283)）。
    if edge_margin_x > 0 and candidates:
        candidates = [c for c in candidates if edge_margin_x <= c.cx <= (w - edge_margin_x)]

    # 可选互补分支 4：松绑至宽松鱼区水掩膜 yolo_water（>=8000 px），保留 exclude_xy / hud / gold_px 守卫。
    if use_yolo:
        candidates = _maybe_merge_fish_onnx(
            bgr,
            candidates,
            water_mask=yolo_water,
            min_y=min_y,
            max_y=max_y,
            player_xy=player_xy,
            exclude_xy=exclude_xy,
        )

    if exclude_xy is not None and candidates:
        # 兜底过滤各分支中与活跃落点光晕重叠的候选，避免自追。
        ex0, ey0 = float(exclude_xy[0]), float(exclude_xy[1])
        candidates = [
            c
            for c in candidates
            if ((c.cx - ex0) / 78.0) ** 2 + ((c.cy - ey0) / 54.0) ** 2 > 1.0
        ]

    # Prefer closer, well-positioned targets within castable range.
    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates


def coastal_scene_motion(
    prev: np.ndarray | None,
    curr: np.ndarray,
    *,
    ocean_side: str | None = None,
    ocean_mask: np.ndarray | None = None,
) -> float:
    """Measure static-shore scrolling speed in top-down view (immune to surf caustics).

    Restricts sampling to the inland/shore half opposite `ocean_side` and filters to dry/solid
    scenery (`S <= 95`: sand, wooden piers, boulders, grass, coral tips) so shimmering shallow
    water and breaking surf waves beside a pier corner never mask a genuine movement stall.
    Falls back to Hann-windowed phase correlation on pure underwater shoals.
    """
    if prev is None or prev.shape != curr.shape:
        return 99.0

    hud = build_hud_mask(curr.shape[0], curr.shape[1])
    ocean = segment_open_ocean(curr) if ocean_mask is None else ocean_mask
    if ocean_side == "left":
        ys, xs = slice(130, 580), slice(700, 1180)
    elif ocean_side == "right":
        ys, xs = slice(130, 580), slice(100, 580)
    else:
        ys, xs = slice(130, 580), slice(180, 1100)

    p_roi = prev[ys, xs]
    c_roi = curr[ys, xs]
    h_roi = hud[ys, xs]
    o_roi = ocean[ys, xs]

    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    g_c = c_roi[:, :, 1].astype(np.int16)
    r_c = c_roi[:, :, 2].astype(np.int16)
    # 覆盖干沙/雪地/栈桥/暗礁（低饱和）与高饱和绿草，同时屏蔽静态 HUD、深海与亮白浪花，确保左右对称。
    v_ok = (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 238)
    low_sat = (hsv[:, :, 1] <= 105) & v_ok
    grass = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 86) & ((g_c - r_c) > 8) & v_ok
    valid_land = (h_roi == 0) & (o_roi == 0)
    solid = valid_land & (low_sat | grass)
    if ocean_side is None:
        solid[200:380, 380:540] = False

    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(solid)) >= 3000:
        return float(np.mean(diff[solid]))

    # Pure underwater coral flat fallback: coherent translation via phase correlation.
    pg = cv2.cvtColor(p_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(c_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hann = cv2.createHanningWindow((pg.shape[1], pg.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(pg, cg, hann)
    shift_mag = float(math.hypot(sx, sy))
    if resp >= 0.22 and shift_mag <= 2.5:
        return 0.0
    if int(np.count_nonzero(valid_land)) >= 3000:
        return float(np.mean(diff[valid_land]))
    non_ocean = o_roi == 0
    if int(np.count_nonzero(non_ocean)) >= 3000:
        return float(np.mean(diff[non_ocean]))
    return float(np.mean(diff))


def extract_shore_features(
    frame: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
) -> ShoreFeatures:
    """Extract ORB landmarks from static shore scenery (masking HUD, ocean, and player/shadow)."""
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ocean = segment_open_ocean(frame) if ocean_mask is None else ocean_mask
    ocean_s = cv2.resize(ocean, (640, 360), interpolation=cv2.INTER_NEAREST)
    hud_s = cv2.resize(
        build_hud_mask(frame.shape[0], frame.shape[1]),
        (640, 360),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = np.full((360, 640), 255, dtype=np.uint8)
    mask[ocean_s > 0] = 0
    mask[hud_s > 0] = 0
    # Generous exclusion margins for top/bottom HUD, right Tab icon, and player+shadow.
    # 左上角任务追踪区已由 `build_hud_mask`（[:245,:335] -> 缩放后 [:123,:168]）覆盖，避免重复裁剪导致左右不对称。
    mask[:65, :] = 0
    mask[300:, :] = 0
    mask[235:, 555:] = 0
    cv2.circle(mask, (320, 205), 75, 0, -1)
    kps, desc = _SHORE_ORB.detectAndCompute(gray, mask)
    return ShoreFeatures(keypoints=tuple(kps or ()), descriptors=desc)


def match_shore_progress(
    old: ShoreFeatures,
    curr: ShoreFeatures,
) -> tuple[bool, int, float, float, float]:
    """Estimate rigid 2D shore displacement at player feet between an older keyframe and `curr`.

    Uses ORB + RANSAC 4-DOF similarity (`estimateAffinePartial2D`), making it invariant to
    camera yaw rotation and wide lateral sliding (`+-450 px`) along diagonal boulders/cliffs
    while accurately measuring true forward walking progress (`dy_1280 > 0`) on textured shores.

    Returns `(matched, inliers, dy_1280, dx_1280, angle_deg)`.
    """
    if (
        old.descriptors is None
        or curr.descriptors is None
        or len(old.keypoints) < 12
        or len(curr.keypoints) < 12
    ):
        return (False, 0, 0.0, 0.0, 0.0)
    raw_matches = _SHORE_BF.knnMatch(old.descriptors, curr.descriptors, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 10:
        return (False, 0, 0.0, 0.0, 0.0)
    pts1 = np.float32([old.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([curr.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=500,
    )
    if M is None or inliers is None:
        return (False, 0, 0.0, 0.0, 0.0)
    n_in = int(np.sum(inliers))
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if n_in < 14 or not (0.85 <= scale <= 1.18):
        return (False, n_in, 0.0, 0.0, angle_deg)
    # Measure ground displacement directly under the player's feet (640, 420) -> (320, 210) in 640x360.
    px2 = float(M[0, 0] * 320.0 + M[0, 1] * 210.0 + M[0, 2])
    py2 = float(M[1, 0] * 320.0 + M[1, 1] * 210.0 + M[1, 2])
    dx_1280 = (px2 - 320.0) * 2.0
    dy_1280 = (py2 - 210.0) * 2.0
    return (True, n_in, dy_1280, dx_1280, angle_deg)


def sky_visible_ratio(frame: np.ndarray) -> float:
    """Return sky pixel fraction in the top band (should be ~0 in full top-down view)."""
    hsv = cv2.cvtColor(frame[60:220, 140:1140], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    # Exclude deep ocean (S >= 210) so looking at distant ocean isn't mistaken for sky.
    sky = sky & (hsv[:, :, 1] < 210)
    return float(np.mean(sky))


class CoastalVision:
    """Stateful template-backed detector for coastal cast reticles and coastline cues."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing"):
        self._image_root = image_root
        self._bobber_templates: list[tuple[str, float, np.ndarray]] = []
        self._bobber_templates_half: list[tuple[str, float, np.ndarray]] = []
        self._last_bobber_scale: float | None = None
        self._load_templates()

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self) -> None:
        for name, filename in (
            ("miss", "cast_bobber_miss.png"),
            ("hit", "cast_bobber_hit.png"),
        ):
            base = self._load_gray(filename)
            if base is None:
                continue
            th, tw = base.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, int(round(tw * scale)))
                sh = max(8, int(round(th * scale)))
                if abs(scale - 1.0) < 1e-6:
                    scaled = base
                else:
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                    scaled = cv2.resize(base, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bobber_templates.append((name, scale, scaled_c))
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bobber_templates_half.append((name, scale, np.ascontiguousarray(half)))

    @property
    def reticle_ready(self) -> bool:
        return bool(self._bobber_templates)

    def _match_bobber_in_crop(
        self,
        hp_crop: np.ndarray,
        ox: int,
        oy: int,
        best: tuple[float, float, int, int] | None = None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[float, float, int, int] | None:
        ch, cw = hp_crop.shape[:2]
        templates = self._bobber_templates
        if fast_scale is not None:
            near = [t for t in templates if abs(t[1] - fast_scale) <= 0.14]
            rest = [t for t in templates if abs(t[1] - fast_scale) > 0.14]
            for _, scale, tpl in near:
                th, tw = tpl.shape[:2]
                if ch < th or cw < tw:
                    continue
                res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                score = float(mv)
                if best is None or score > best[0]:
                    best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
            if best is not None and best[0] >= max(_BOBBER_MATCH_THRESHOLD + 0.12, 0.72):
                return best
            templates = rest
        for _, scale, tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            score = float(mv)
            if best is None or score > best[0]:
                best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
        return best

    def _classify_bobber_ring(
        self,
        hsv_roi: np.ndarray,
        ox: int,
        oy: int,
        score: float,
        scale: float,
        cx: int,
        cy: int,
    ) -> CastReticle | None:
        """向量化椭圆环连续性判定（cbb3c92）；严守 vals >= 145.0 & cov >= 0.82 防虚线假命中。"""
        rh, rw = hsv_roi.shape[:2]
        lx = cx - ox
        ly = cy - oy
        ry_center_l = ly + int(round(8.0 * scale))
        v = hsv_roi[:, :, 2].astype(np.float32)
        s = hsv_roi[:, :, 1].astype(np.float32)
        ring_map = np.clip(v - 0.35 * s, 0.0, 255.0)
        best_ring: dict[str, float | int] | None = None
        rx_lo = max(36, int(round(48.0 * scale)))
        rx_hi = min(92, int(round(72.0 * scale)))
        dr_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
        cos_row = _ELLIPSE_COS[None, :]
        sin_row = _ELLIPSE_SIN[None, :]
        for rx in range(rx_lo, rx_hi, 2):
            x2 = np.clip(np.round(lx + (rx + dr_vec) * cos_row).astype(np.intp), 0, rw - 1)
            xi = np.clip(np.round(lx + rx * 0.72 * _ELLIPSE_COS).astype(np.intp), 0, rw - 1)
            for aspect in (0.48, 0.56, 0.64, 0.72, 0.80):
                ry = rx * aspect
                y2 = np.clip(
                    np.round(ry_center_l + (ry + dr_vec * aspect) * sin_row).astype(np.intp),
                    0,
                    rh - 1,
                )
                vals = ring_map[y2, x2].max(axis=0)
                yi = np.clip(np.round(ry_center_l + ry * 0.72 * _ELLIPSE_SIN).astype(np.intp), 0, rh - 1)
                contrast = vals - ring_map[yi, xi]
                mean_c = float(np.mean(contrast))
                if best_ring is None or mean_c > best_ring["mean_c"]:
                    on = (contrast >= 32.0) & (vals >= 145.0)
                    cov72 = float(np.mean(on))
                    tr = int(np.sum(on != np.roll(on, 1)))
                    best_ring = {
                        "mean_c": mean_c,
                        "cov72": cov72,
                        "tr": tr,
                        "p50": float(np.percentile(contrast, 50)),
                    }
        if best_ring is not None and best_ring["cov72"] >= 0.30 and best_ring["mean_c"] >= 22.0:
            p_v = v[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            p_s = s[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            ib = int(np.sum((p_v >= 200.0) & (p_s <= 130.0)))
            tr = int(best_ring["tr"])
            cov = float(best_ring["cov72"])
            p50 = float(best_ring["p50"])
            is_hit = (cov >= 0.82 and tr <= 10) or (tr <= 10 and ib >= 170 and p50 >= 65.0)
            self._last_bobber_scale = scale
            return CastReticle(
                state="hit" if is_hit else "miss",
                cx=cx,
                cy=cy + int(round(8.0 * scale)),
                score=score,
                coverage=cov,
                transitions=tr,
                inner_bright=ib,
            )
        return None

    def detect_cast_reticle(
        self,
        bgr: np.ndarray,
        *,
        hint_xy: tuple[float, float] | None = None,
    ) -> CastReticle | None:
        """Locate the held-LMB fishing cast reticle and classify `"hit"`, `"miss"`, or `"red"`.

        Uses local crop fast-path (`hint_xy`) and full-frame 0.5x coarse-to-fine matching (`cbb3c92`)
        while preserving strict `vals >= 145.0` & `cov >= 0.82` ring classification.
        """
        h, w = bgr.shape[:2]
        hud = build_hud_mask(h, w)

        # 快速路径 A：已知上一帧落点时仅在局部 380×300 裁剪区做 HSV + 高通 + 尺度优先匹配。
        if self._bobber_templates and hint_xy is not None:
            hx, hy = int(round(hint_xy[0])), int(round(hint_xy[1]))
            x0, y0 = max(0, hx - 190), max(0, hy - 150)
            x1, y1 = min(w, hx + 190), min(h, hy + 150)
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                sub_bgr = bgr[y0:y1, x0:x1]
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                sub_hp = whiteness_highpass(sub_bgr, hsv=sub_hsv)
                sub_hp[hud[y0:y1, x0:x1] > 0] = 0
                local_best = self._match_bobber_in_crop(
                    sub_hp, x0, y0, fast_scale=self._last_bobber_scale
                )
                if local_best is not None and local_best[0] >= _BOBBER_MATCH_THRESHOLD:
                    score, scale, cx, cy = local_best
                    if (cx - x0) >= 95 and (x1 - cx) >= 95 and (cy - y0) >= 95 and (y1 - cy) >= 95:
                        hit_ret = self._classify_bobber_ring(sub_hsv, x0, y0, score, scale, cx, cy)
                    else:
                        rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                        rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                        ring_hsv = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                        hit_ret = self._classify_bobber_ring(ring_hsv, rx0, ry0, score, scale, cx, cy)
                    if hit_ret is not None:
                        return hit_ret

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. 全帧 0.5x 由粗到精高通浮漂模板匹配 + 向量化椭圆环连续性判定。
        if self._bobber_templates:
            hp = whiteness_highpass(bgr, hsv=hsv)
            hp[hud > 0] = 0
            best: tuple[float, float, int, int] | None = None
            if self._bobber_templates_half and h >= 120 and w >= 120:
                hp_half = cv2.resize(hp, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                hh_img, hw_img = hp_half.shape[:2]
                sx = w / float(hw_img)
                sy = h / float(hh_img)
                peaks: list[tuple[float, int, int]] = []
                coarse_floor = _BOBBER_MATCH_THRESHOLD - 0.16
                for idx_t, (_, _, tpl_h) in enumerate(self._bobber_templates_half):
                    if len(self._bobber_templates_half) >= 12 and (idx_t % 2 == 1):
                        continue
                    th, tw = tpl_h.shape[:2]
                    if hh_img < th or hw_img < tw:
                        continue
                    res_h = cv2.matchTemplate(hp_half, tpl_h, cv2.TM_CCOEFF_NORMED)
                    _, mv, _, ml = cv2.minMaxLoc(res_h)
                    if float(mv) >= coarse_floor:
                        peaks.append(
                            (
                                float(mv),
                                int(round((int(ml[0]) + tw * 0.5) * sx)),
                                int(round((int(ml[1]) + th * 0.5) * sy)),
                            )
                        )
                peaks.sort(key=lambda item: item[0], reverse=True)
                chosen: list[tuple[int, int]] = []
                for _, px, py in peaks:
                    if all(abs(px - ox) > 28 or abs(py - oy) > 28 for ox, oy in chosen):
                        chosen.append((px, py))
                        if len(chosen) >= 4:
                            break
                for px, py in chosen:
                    x0, y0 = max(0, px - 52), max(0, py - 52)
                    x1, y1 = min(w, px + 52), min(h, py + 52)
                    best = self._match_bobber_in_crop(hp[y0:y1, x0:x1], x0, y0, best)
                if best is None or best[0] < _BOBBER_MATCH_THRESHOLD:
                    best = self._match_bobber_in_crop(hp, 0, 0)
            else:
                best = self._match_bobber_in_crop(hp, 0, 0)

            if best is not None and best[0] >= _BOBBER_MATCH_THRESHOLD:
                score, scale, cx, cy = best
                rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                hit_ret = self._classify_bobber_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                if hit_ret is not None:
                    return hit_ret

        # 2. Hollow red invalid cast indicator on dry land (rejects solid red lanterns/props).
        red = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 150)
        ).astype(np.uint8) * 255
        red[hud > 0] = 0
        dil_r = cv2.dilate(red, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        num_r, _, stats_r, _ = cv2.connectedComponentsWithStats(dil_r)
        for lbl in range(1, num_r):
            x, y, bw, bh, _ = stats_r[lbl]
            if not (42 <= bw <= 130 and 32 <= bh <= 115):
                continue
            aspect = bw / max(1, bh)
            if not (0.85 <= aspect <= 1.55):
                continue
            sub = red[y : y + bh, x : x + bw]
            px = int(cv2.countNonZero(sub))
            fill_ratio = px / float(bw * bh)
            if not (180 <= px <= 2200 and 0.08 <= fill_ratio <= 0.42):
                continue
            rcx = x + bw / 2.0
            rcy = y + bh / 2.0
            rx_e = bw * 0.40
            ry_e = bh * 0.40
            ring_hits = 0
            mid_hits = 0
            for c_th, s_th in zip(_RED_COS, _RED_SIN):
                px1 = int(round(rcx + rx_e * float(c_th)))
                py1 = int(round(rcy + ry_e * float(s_th)))
                if 0 <= px1 < w and 0 <= py1 < h and np.any(red[max(0, py1 - 2) : py1 + 3, max(0, px1 - 2) : px1 + 3] > 0):
                    ring_hits += 1
                px2 = int(round(rcx + rx_e * 0.52 * float(c_th)))
                py2 = int(round(rcy + ry_e * 0.52 * float(s_th)))
                if 0 <= px2 < w and 0 <= py2 < h and red[py2, px2] > 0:
                    mid_hits += 1
            if ring_hits >= 16 and mid_hits <= 6:
                return CastReticle(
                    state="red",
                    cx=int(round(rcx)),
                    cy=int(round(rcy)),
                    score=fill_ratio,
                    coverage=ring_hits / 36.0,
                    transitions=mid_hits,
                    inner_bright=px,
                )
        return None


def aim_and_cast_reticle(
    runtime,
    adapter,
    coastal: CoastalVision,
    fishing_vision,
    *,
    mode: str = "stationary",
    initial_target: FishShadow | None = None,
    ocean_side: str | None = None,
    fallback_hold_s: float = 0.35,
    timeout_s: float = 4.5,
    target_quality: str = "all",
    water_segmenter=None,
    fish_detector=None,
    cancel_direction: str | None = None,
    abort_check=None,
) -> AimResult:
    """Hold Left Mouse Button and closed-loop steer the cast reticle onto a fish until solid HIT.

    Shared by both fixed-spot fishing (`mode="stationary"`) and coastal patrol fishing
    (`mode="strict"`):
    - While holding LMB, the camera locks in place and mouse deltas move the 2D cast reticle.
    - Tracks live fish velocity `(vx, vy)` on the frozen camera and applies a bounded predictive
      lead (`~0.55s` flight time, capped at `55 px`) so moving fish are intercepted ahead of
      their nose rather than behind their tail.
    - When `hit` (solid glowing ring) triggers on a swimming fish while the reticle is trailing
      behind its movement vector, applies one fast lead nudge before releasing.
    - `mode="strict"`: Servos onto `initial_target` (or live deep-water fish); fast-fails if
      the reticle covers the candidate without turning solid (proving it is not a real fish)
      or hits max cast radius, then drags onto dry land (`red`) before release to cancel cleanly.
    - `mode="stationary"`: Releases immediately if already solid; otherwise servos onto any
      detected fish shadow, and if none is detected (or target wasn't locked), sweeps across
      castable water watching for solid `hit` on every frame. If no fish is in range after the
      sweep, returns off dry land (`red`) onto valid water before releasing as a safe fallback.
    """
    from fishing_vision import CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS, retract_cast_and_wait, set_left_hold
    from navigation.controller import relative_camera
    from task_control import task_time

    strict = mode == "strict"
    quality_policy = normalize_fish_target_quality(target_quality)
    adapter.release()
    adapter.check()

    target_x = initial_target.cx if initial_target is not None else None
    target_y = initial_target.cy if initial_target is not None else None
    target_area = int(getattr(initial_target, "area_px", 0)) if initial_target is not None else 0
    target_is_gold = bool(initial_target.is_gold) if initial_target is not None else False
    fish_vx = 0.0
    fish_vy = 0.0
    vel_samples = 0
    last_fish_at = task_time.monotonic()
    # Verified from live SeizeInput telemetry: ~3.5-4.5 mouse counts per 1280x720 reticle px.
    # Start slightly conservative (3.2) and self-calibrate on observed displacement.
    gain_x = 3.2
    gain_y = 3.2
    prev_ret: CastReticle | None = None
    last_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None
    last_water_ret: tuple[int, int] | None = None
    drop_xy: tuple[int, int] | None = None
    cached_ocean: np.ndarray | None = None
    best_ring_diag: tuple[float, int, int] = (0.0, 99, 0)
    clamped_streak = 0
    probe_stuck_steps = 0
    reticle_ever_moved = False
    missing_ret_streak = 0
    on_target_miss_steps = 0
    micro_probe_active = False
    probe_anchor: tuple[float, float] | None = None
    lead_nudges_done = 0
    sweep_step = 0
    sweeping = (not strict) and (target_x is None)
    hit_cast = False
    abort_triggered = False
    abort_logged = False
    cancel_reason = "timeout"
    aim_ticks = 0
    last_frame = runtime.capture()

    def _detect_ret(img: np.ndarray, hint: tuple[float, float] | None = None) -> CastReticle | None:
        if hint is not None and isinstance(coastal, CoastalVision):
            return coastal.detect_cast_reticle(img, hint_xy=hint)
        return coastal.detect_cast_reticle(img)

    allow_bg = bool(getattr(runtime, "allow_background", False))
    set_left_hold(adapter, True, allow_background=allow_bg)
    try:
        runtime.sleep(max(0.18, min(0.25, fallback_hold_s)))
        aim_deadline = task_time.monotonic() + timeout_s

        while task_time.monotonic() < aim_deadline and not runtime.stopped:
            adapter.check()
            frame = runtime.capture()
            now_t = task_time.monotonic()
            last_frame = frame
            aim_ticks += 1

            hint_xy: tuple[float, float] | None = None
            if prev_ret is not None and prev_ret.state != "red" and missing_ret_streak == 0:
                if prev_move is not None:
                    hint_xy = (
                        prev_ret.cx + prev_move[0] / max(0.5, gain_x),
                        prev_ret.cy + prev_move[1] / max(0.5, gain_y),
                    )
                else:
                    hint_xy = (float(prev_ret.cx), float(prev_ret.cy))

            ret = _detect_ret(frame, hint_xy)
            last_ret = ret
            if abort_check is not None:
                abort_reason = abort_check(frame, ret)
                if abort_reason:
                    cancel_reason = str(abort_reason)
                    abort_triggered = True
                    abort_logged = True
                    break
            if ret is None:
                missing_ret_streak += 1
                # Only run OCR for zero-stamina toast when reticle failed to appear
                # (keeps the active aiming loop running fast instead of stalling on OCR).
                if missing_ret_streak == 2:
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        return AimResult("stamina", frame, None, reason="stamina")
                max_missing = 9 if strict else 3
                if missing_ret_streak >= max_missing:
                    if strict:
                        runtime.log("按住抛竿后未识别到抛竿落点指示器，取消本次瞄准。", detail=True)
                        abort_logged = True
                        cancel_reason = "no_reticle"
                    else:
                        runtime.log("未识别到抛竿落点指示器，直接按常规抛竿松手。", detail=True)
                    break
                runtime.sleep(0.07)
                continue
            missing_ret_streak = 0

            if ret.state in ("hit", "miss"):
                last_water_ret = (ret.cx, ret.cy)
                drop_xy = (ret.cx, ret.cy)
                if ret.coverage > best_ring_diag[0] or (
                    abs(ret.coverage - best_ring_diag[0]) < 0.02 and ret.transitions < best_ring_diag[1]
                ):
                    best_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)

            # 8611a7e + 18f2711：实线命中前置秒放（早于鱼影检测省 ~200ms 防漂离）。
            # strict 模式下实线环即权威锁定，直接松手不做 post-hit lead_nudge；
            # stationary 模式保留受限 lead_nudge + 失手一步回退。
            hit_allowed = True
            if (
                strict
                and quality_policy == "gold_only"
                and target_x is not None
                and target_y is not None
                and math.hypot(ret.cx - target_x, ret.cy - target_y) > 95.0
            ):
                hit_allowed = False

            if ret.state == "hit" and hit_allowed:
                fish_speed_now = math.hypot(fish_vx, fish_vy)
                should_lead_nudge = False
                if (
                    not strict
                    and lead_nudges_done == 0
                    and vel_samples >= 2
                    and (now_t - last_fish_at) <= 0.60
                    and fish_speed_now >= 32.0
                    and target_x is not None
                    and target_y is not None
                ):
                    rel_x = ret.cx - target_x
                    rel_y = ret.cy - target_y
                    along_v = (rel_x * fish_vx + rel_y * fish_vy) / fish_speed_now
                    if along_v < 8.0:
                        should_lead_nudge = True

                if should_lead_nudge and target_x is not None and target_y is not None:
                    lead_nudges_done += 1
                    lead_d = min(32.0, fish_speed_now * 0.45)
                    aim_tx = target_x + (fish_vx / fish_speed_now) * lead_d
                    aim_ty = target_y + (fish_vy / fish_speed_now) * lead_d
                    ndx = int(max(-110, min(110, round((aim_tx - ret.cx) * gain_x * 0.75))))
                    ndy = int(max(-85, min(85, round((aim_ty - ret.cy) * gain_y * 0.75))))
                    if abs(ndx) >= 16 or abs(ndy) >= 16:
                        prev_ret = ret
                        prev_move = (ndx, ndy)
                        relative_camera(runtime.controller, ndx, ndy)
                        runtime.sleep(0.065)
                        post = runtime.capture()
                        last_frame = post
                        post_hint = (
                            ret.cx + ndx / max(gain_x, 1.0),
                            ret.cy + ndy / max(gain_y, 1.0),
                        )
                        post_ret = _detect_ret(post, post_hint)
                        if post_ret is not None and post_ret.state == "hit":
                            drop_xy = (post_ret.cx, post_ret.cy)
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点已带提前量实线命中游动鱼影（v={fish_speed_now:.0f}px/s），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        # 提前量微调失手滑出实线环时立即退回已确认的实线位置。
                        relative_camera(runtime.controller, -ndx, -ndy)
                        runtime.sleep(0.065)
                        back = runtime.capture()
                        last_frame = back
                        back_ret = _detect_ret(back, (float(ret.cx), float(ret.cy)))
                        if back_ret is not None and back_ret.state == "hit":
                            drop_xy = (back_ret.cx, back_ret.cy)
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点实线命中鱼影（cov={back_ret.coverage:.2f}, tr={back_ret.transitions}），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        prev_move = None
                        prev_ret = back_ret
                        last_ret = back_ret
                        if back_ret is not None and back_ret.state in ("hit", "miss"):
                            last_water_ret = (back_ret.cx, back_ret.cy)
                            drop_xy = (back_ret.cx, back_ret.cy)
                        continue

                hit_cast = True
                drop_xy = (ret.cx, ret.cy)
                runtime.log(
                    f"抛竿落点实线命中鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），立即松手抛竿。",
                    detail=True,
                )
                break

            # Refresh visible open-water fish shadows & estimate 2D swimming velocity on static camera.
            # 8611a7e：自定义 water_segmenter 每帧调用不冻结；内置 segment_open_ocean 仅缓存非空掩膜。
            if not sweeping:
                ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
                if fish_detector is None:
                    if water_segmenter is not None:
                        ocean = water_segmenter(frame)
                    else:
                        if cached_ocean is None:
                            seg = segment_open_ocean(frame)
                            if int(np.count_nonzero(seg)) > 0:
                                cached_ocean = seg
                            ocean = seg
                        else:
                            ocean = cached_ocean
                    all_fishes = detect_fish_shadows(frame, ocean_mask=ocean, exclude_xy=ret_exclude)
                elif water_segmenter is not None:
                    ocean = water_segmenter(frame)
                    raw_det = fish_detector(frame, ocean_mask=ocean)
                    all_fishes = (
                        [f for f in raw_det if abs(f.cx - ret_exclude[0]) > 72.0 or abs(f.cy - ret_exclude[1]) > 50.0]
                        if (ret_exclude is not None and aim_ticks > 1)
                        else raw_det
                    )
                else:
                    raw_det = fish_detector(frame)
                    all_fishes = (
                        [f for f in raw_det if abs(f.cx - ret_exclude[0]) > 72.0 or abs(f.cy - ret_exclude[1]) > 50.0]
                        if (ret_exclude is not None and aim_ticks > 1)
                        else raw_det
                    )
                fishes = select_fish_shadows(all_fishes, quality_policy)
                if fishes:
                    if target_x is not None and target_y is not None:
                        if quality_policy == "gold_priority" and not target_is_gold and fishes[0].is_gold:
                            target_x, target_y = fishes[0].cx, fishes[0].cy
                            target_area = int(getattr(fishes[0], "area_px", 0))
                            target_is_gold = True
                            micro_probe_active = False
                            on_target_miss_steps = 0
                            probe_anchor = None
                            fish_vx, fish_vy = 0.0, 0.0
                            vel_samples = 0
                            last_fish_at = now_t
                        else:
                            nearest = min(
                                fishes,
                                key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                            )
                            if math.hypot(nearest.cx - target_x, nearest.cy - target_y) <= 180.0:
                                dt_f = now_t - last_fish_at
                                if 0.04 <= dt_f <= 0.60:
                                    inst_vx = (nearest.cx - target_x) / dt_f
                                    inst_vy = (nearest.cy - target_y) / dt_f
                                    if math.hypot(inst_vx, inst_vy) <= 220.0:
                                        fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                        fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                        vel_samples += 1
                                target_x, target_y = nearest.cx, nearest.cy
                                target_area = max(target_area, int(getattr(nearest, "area_px", 0)))
                                target_is_gold = target_is_gold or nearest.is_gold
                                last_fish_at = now_t
                                if (
                                    probe_anchor is not None
                                    and math.hypot(target_x - probe_anchor[0], target_y - probe_anchor[1]) > 48.0
                                ):
                                    # 鱼影游出 exclude_xy 遮挡区并明显位移：退出原地微扫重新伺服追鱼。
                                    micro_probe_active = False
                                    on_target_miss_steps = 0
                                    probe_anchor = None
                            elif ret.state == "red" or not strict:
                                target_x, target_y = fishes[0].cx, fishes[0].cy
                                target_area = int(getattr(fishes[0], "area_px", 0))
                                target_is_gold = fishes[0].is_gold
                                micro_probe_active = False
                                on_target_miss_steps = 0
                                probe_anchor = None
                                fish_vx, fish_vy = 0.0, 0.0
                                vel_samples = 0
                                last_fish_at = now_t
                    else:
                        target_x, target_y = fishes[0].cx, fishes[0].cy
                        target_area = int(getattr(fishes[0], "area_px", 0))
                        target_is_gold = fishes[0].is_gold
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                elif (
                    quality_policy == "gold_only"
                    and target_x is not None
                    and target_y is not None
                    and all_fishes
                ):
                    # 金边单帧闪烁时在 75px 内续跟已锁定目标，避免跳到远处普通鱼影。
                    nearest_any = min(
                        all_fishes,
                        key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                    )
                    if math.hypot(nearest_any.cx - target_x, nearest_any.cy - target_y) <= 75.0:
                        dt_f = now_t - last_fish_at
                        if 0.04 <= dt_f <= 0.60:
                            inst_vx = (nearest_any.cx - target_x) / dt_f
                            inst_vy = (nearest_any.cy - target_y) / dt_f
                            if math.hypot(inst_vx, inst_vy) <= 220.0:
                                fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                vel_samples += 1
                        target_x, target_y = nearest_any.cx, nearest_any.cy
                        last_fish_at = now_t
                elif (not strict) and target_x is None:
                    sweeping = True

                # 8611a7e：超过 0.60s 未刷新有效鱼影时衰减陈旧速度，防止惯性漂向空水。
                if (now_t - last_fish_at) > 0.60:
                    fish_vx *= 0.4
                    fish_vy *= 0.4
                    if math.hypot(fish_vx, fish_vy) < 15.0:
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0

            fish_speed = math.hypot(fish_vx, fish_vy)
            lead_x = 0.0
            lead_y = 0.0
            if vel_samples >= 2 and fish_speed >= 26.0 and target_x is not None and target_y is not None:
                lead_dist = min(42.0, fish_speed * 0.45)
                lead_x = (fish_vx / fish_speed) * lead_dist
                lead_y = (fish_vy / fish_speed) * lead_dist

            # Self-calibrate mouse-delta -> screen-pixel gain and detect max cast-radius clamping.
            if prev_ret is not None and prev_move is not None:
                sent_dx, sent_dy = prev_move
                drx = ret.cx - prev_ret.cx
                dry = ret.cy - prev_ret.cy
                if abs(sent_dx) >= 40 and abs(drx) >= 6:
                    obs_gx = float(sent_dx) / float(drx)
                    if 0.35 <= obs_gx <= 12.0:
                        gain_x = 0.55 * gain_x + 0.45 * obs_gx
                if abs(sent_dy) >= 40 and abs(dry) >= 6:
                    obs_gy = float(sent_dy) / float(dry)
                    if 0.35 <= obs_gy <= 12.0:
                        gain_y = 0.55 * gain_y + 0.45 * obs_gy

                if math.hypot(drx, dry) >= 6.0:
                    reticle_ever_moved = True
                sent_stuck = math.hypot(sent_dx, sent_dy) >= 90.0 and math.hypot(drx, dry) < 6.0
                if micro_probe_active:
                    clamped_streak = 0
                    # 仅在瞄准阶段浮漂确实移动过后再卡死时才判 clamped，避免起手已在目标上（含静止单测桩）误报。
                    probe_stuck_steps = (probe_stuck_steps + 1) if (sent_stuck and reticle_ever_moved) else 0
                else:
                    probe_stuck_steps = 0
                    clamped_streak = (clamped_streak + 1) if sent_stuck else 0

                if strict and (clamped_streak >= 3 or probe_stuck_steps >= 3):
                    runtime.log("抛竿落点已达最大抛竿半径仍未命中目标鱼影，放弃该目标继续巡逻。", detail=True)
                    abort_logged = True
                    cancel_reason = "clamped"
                    break
                if (not strict) and (not sweeping) and (clamped_streak >= 3 or probe_stuck_steps >= 3):
                    sweeping = True
                    target_x = None
                    target_y = None
                    clamped_streak = 0
                    probe_stuck_steps = 0
                    micro_probe_active = False
                    on_target_miss_steps = 0
                    probe_anchor = None

            if sweeping:
                if sweep_step >= len(_STATIONARY_SWEEP_DELTAS):
                    break
                if ret.state == "red" and last_water_ret is not None:
                    ex = last_water_ret[0] - ret.cx
                    ey = last_water_ret[1] - ret.cy
                    dx = int(max(-520, min(520, round(ex * gain_x * 0.95))))
                    dy = int(max(-260, min(260, round(ey * gain_y * 0.95))))
                    sweep_step += 1
                else:
                    base_dx, base_dy = _STATIONARY_SWEEP_DELTAS[sweep_step]
                    sweep_step += 1
                    scale = max(0.5, min(1.8, gain_x / 3.5))
                    dx = int(max(-520, min(520, round(base_dx * scale))))
                    dy = int(max(-260, min(260, round(base_dy * scale))))
            else:
                assert target_x is not None and target_y is not None
                aim_x = target_x + lead_x
                aim_y = target_y + lead_y
                ex = aim_x - ret.cx
                ey = aim_y - ret.cy
                dist = math.hypot(target_x - ret.cx, target_y - ret.cy)

                if (dist <= 34.0 and ret.state == "miss") or (
                    micro_probe_active and ret.state in ("miss", "red")
                ):
                    # 落点到达鱼影质心后仍为虚线：沿绝对坐标 6 方向 360° 六边形环绕微扫鱼头/游动偏移，
                    # 避免旧版 on_target_miss_steps>=3 仅试右/上两向且反复拉回质心而误弃大鱼。
                    if not micro_probe_active:
                        micro_probe_active = True
                        probe_anchor = (float(target_x), float(target_y))
                    on_target_miss_steps += 1
                    if on_target_miss_steps > len(_MICRO_SWEEP_OFFSETS):
                        if strict:
                            b_cov, b_tr, b_ib = best_ring_diag
                            runtime.log(
                                f"抛竿落点已环绕目标 6 向微扫但虚线未变实线"
                                f"（最佳 cov={b_cov:.2f}, tr={b_tr}, ib={b_ib}, 面积={target_area}），"
                                "判定并非真鱼影，取消抛竿继续巡逻。",
                                detail=True,
                            )
                            abort_logged = True
                            cancel_reason = "not_fish"
                            break
                        sweeping = True
                        target_x = None
                        target_y = None
                        target_area = 0
                        on_target_miss_steps = 0
                        micro_probe_active = False
                        probe_anchor = None
                        continue
                    off_x, off_y = _MICRO_SWEEP_OFFSETS[on_target_miss_steps - 1]
                    probe_scale = 1.35 if target_area >= 450 else 1.0
                    ax, ay = probe_anchor if probe_anchor is not None else (target_x, target_y)
                    probe_tx = ax + off_x * probe_scale
                    probe_ty = ay + off_y * probe_scale
                    dx = int(max(-320, min(320, round((probe_tx - ret.cx) * gain_x * 0.90))))
                    dy = int(max(-240, min(240, round((probe_ty - ret.cy) * gain_y * 0.90))))
                else:
                    # 8611a7e：水面单步限幅（<=~85px，小于 ~115px 实线锁定直径）防跨帧跳过鱼影；红圈陆地仍快跨。
                    scale_boost = 1.05 if ret.state == "red" else 0.85
                    max_dx = 560 if ret.state == "red" else 320
                    max_dy = 520 if ret.state == "red" else 210
                    dx = int(max(-max_dx, min(max_dx, round(ex * gain_x * scale_boost))))
                    dy = int(max(-max_dy, min(max_dy, round(ey * gain_y * scale_boost))))
                    if dx == 0 and abs(ex) >= 5.0:
                        dx = 24 if ex > 0 else -24
                    if dy == 0 and abs(ey) >= 5.0:
                        dy = 24 if ey > 0 else -24

            prev_ret = ret
            prev_move = (dx, dy)
            for cdx, cdy in _split_reticle_move(dx, dy, max_dy_chunk=260):
                relative_camera(runtime.controller, cdx, cdy)
            runtime.sleep(0.055)

        if runtime.stopped:
            return AimResult("stopped", last_frame, drop_xy, reason="stopped")

        cancelled_on_red = False
        if not hit_cast:
            if strict or abort_triggered:
                if not abort_logged:
                    runtime.log(
                        f"闭环瞄准超时（{timeout_s:.1f}s，共 {aim_ticks} 帧，最佳 cov={best_ring_diag[0]:.2f}, "
                        f"tr={best_ring_diag[1]}, ib={best_ring_diag[2]}）仍未实线命中，取消抛竿继续巡逻。",
                        detail=True,
                    )
                if abort_triggered and last_ret is not None and last_ret.state == "red":
                    cancelled_on_red = True
                elif cancel_direction == "down":
                    # 星空街市拱桥等单侧石沿场景：垂直向下拉回桥面取消抛竿。
                    for _ in range(5):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy, reason="stopped")
                        relative_camera(runtime.controller, 0, 240)
                        runtime.sleep(0.07)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = coastal.detect_cast_reticle(chk)
                        if r_chk is not None and r_chk.state == "red":
                            cancelled_on_red = True
                            break
                else:
                    # 保留本地动态斜向拉回内陆脚边干沙（`red`）再松手取消（2d93e99 仅移植 cancelled_on_red）。
                    land_dir = 1 if ocean_side == "left" else -1
                    land_tx = 640 + land_dir * 420
                    land_ty = 630
                    # 仅采信当前帧未丢帧时的 red，防止丢帧后凭过期 prev_ret=red 跳过干沙拉回导致松手空抛。
                    r_chk = last_ret if (last_ret is not None and missing_ret_streak == 0) else None
                    for _ in range(7):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy, reason="stopped")
                        if r_chk is not None and r_chk.state == "red":
                            cancelled_on_red = True
                            break
                        if r_chk is not None:
                            ex_l = land_tx - r_chk.cx
                            ey_l = land_ty - r_chk.cy
                            drag_dx = int(max(-560, min(560, round(ex_l * gain_x * 1.15))))
                            drag_dy = int(max(-360, min(480, round(ey_l * gain_y * 1.15))))
                            if abs(drag_dx) < 120 and abs(drag_dy) < 80:
                                drag_dx, drag_dy = land_dir * 420, 240
                        else:
                            drag_dx, drag_dy = land_dir * 420, 240
                        for cdx, cdy in _split_reticle_move(drag_dx, drag_dy, max_dy_chunk=260):
                            relative_camera(runtime.controller, cdx, cdy)
                        runtime.sleep(0.065)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = coastal.detect_cast_reticle(chk)
                        if r_chk is not None and r_chk.state == "red":
                            cancelled_on_red = True
                            break
            else:
                # Stationary fallback: if sweep ended on dry land (`red`), nudge back onto water before release.
                chk = runtime.capture()
                last_frame = chk
                r_chk = coastal.detect_cast_reticle(chk)
                if r_chk is not None and r_chk.state == "hit":
                    hit_cast = True
                    drop_xy = (r_chk.cx, r_chk.cy)
                elif r_chk is not None and r_chk.state == "red" and last_water_ret is not None:
                    for _ in range(4):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy, reason="stopped")
                        ex = last_water_ret[0] - r_chk.cx
                        ey = last_water_ret[1] - r_chk.cy
                        dx = int(max(-520, min(520, round(ex * gain_x))))
                        dy = int(max(-260, min(260, round(ey * gain_y))))
                        relative_camera(runtime.controller, dx, dy)
                        runtime.sleep(0.07)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = coastal.detect_cast_reticle(chk)
                        if r_chk is None or r_chk.state in ("hit", "miss"):
                            if r_chk is not None:
                                drop_xy = (r_chk.cx, r_chk.cy)
                                if r_chk.state == "hit":
                                    hit_cast = True
                            break
    finally:
        set_left_hold(adapter, False, allow_background=allow_bg)

    if runtime.stopped:
        return AimResult("stopped", last_frame, drop_xy, reason="stopped")

    if not hit_cast and (strict or abort_triggered):
        # 统一等待 1.05s（红圈快恢复时下方 is_tool_visible 会早退），避免 Tab 慢恢复时误点左键二次抛竿。
        chk = last_frame
        if fishing_vision.tool_tab_ready:
            settle_wait = 1.05
            settle_end = task_time.monotonic() + settle_wait
            tab_back = False
            while task_time.monotonic() < settle_end and not runtime.stopped:
                runtime.sleep(0.15)
                chk = runtime.capture()
                if chk is not None and fishing_vision.is_tool_visible(chk):
                    tab_back = True
                    break
            if runtime.stopped:
                return AimResult("stopped", chk, drop_xy, reason="stopped")
            rod_eq_fn = getattr(fishing_vision, "is_fishing_rod_equipped", None)
            if not tab_back and (chk is None or not (callable(rod_eq_fn) and rod_eq_fn(chk))):
                retracted = retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=2.6, retries=2)
                if not retracted:
                    runtime.log("取消抛竿后收竿等待超时，Tab 工具栏仍未恢复。", detail=True)
                chk = runtime.capture()
        else:
            runtime.sleep(0.45)
            chk = runtime.capture()
        return AimResult("cancelled", chk, drop_xy, reason=cancel_reason)

    return AimResult(
        "hit_cast" if hit_cast else "fallback_cast",
        last_frame,
        drop_xy,
        reason="hit" if hit_cast else "fallback",
    )


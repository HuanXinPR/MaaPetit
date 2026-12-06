"""Inland river / lake water segmentation, bank pure-pursuit steering, and fish detection.

Separates freshwater emerald/teal rivers from bright warm-green grass in daylight,
and cool blue-cyan night rivers from low-(B-G) night grass (`H≈92, B-G≈+6`), without
disturbing `coastal_vision.py`'s deep-ocean heuristics.
"""
from __future__ import annotations

import cv2
import numpy as np

from coastal_vision import (
    CoastlineState,
    FishShadow,
    PLAYER_SCREEN_CENTER,
    _fast_gaussian_sigma,
    build_hud_mask,
    segment_open_ocean,
)
from illuminant import estimate_scene_illuminant, normalize_illuminant_bgr


def is_map_overlay_frame(bgr: np.ndarray) -> bool:
    """判断画面是否为打开的大地图（M）界面，避免把大地图底图或外海误当 3D 河面。

    除低饱和深灰占比（`dark_flat >= 0.68`）外，还要求底栏主色紧贴游戏大地图纯深灰 UI 条
    （`BGR≈(59, 64, 65) ± 8` 且 `R >= B`，兼容合成单测 `(52,56,60)` 与 JPEG 压缩，
    同时彻底排除冷偏蓝的平滑夜晚干沙滩如 `185000_loop_anomaly_map_stuck.png` `med=(66,65,60)`），
    且 `near_ui` 占比 `>= 0.72`、区域内 V 通道标准差 `<= 3.5`、4 邻域拉普拉斯平滑占比 `>= 0.85`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    y0, y1 = int(fh * 0.91), max(int(fh * 0.91) + 1, int(fh * 0.98))
    x0, x1 = int(fw * 0.08), max(int(fw * 0.08) + 1, int(fw * 0.85))
    bar = bgr[y0:y1, x0:x1]
    if bar.size == 0:
        return False
    hsv_b = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    dark_flat = (hsv_b[:, :, 1] <= 55) & (hsv_b[:, :, 2] >= 25) & (hsv_b[:, :, 2] <= 88)
    if float(np.mean(dark_flat)) < 0.68:
        return False
    bb = bar[:, :, 0].astype(np.int16)
    bg = bar[:, :, 1].astype(np.int16)
    br = bar[:, :, 2].astype(np.int16)
    near_ui = (
        (np.abs(bb - 59) <= 8)
        & (np.abs(bg - 64) <= 8)
        & (np.abs(br - 65) <= 8)
        & (br >= bb)
    )
    if float(np.mean(near_ui)) < 0.72:
        return False
    # 仅在 near_ui 像素内统计方差与平滑度，避免底栏白字/图标拉高整条 stdV（真图整条 stdV≈40.2，near_ui 内 <=0.7）。
    if float(np.std(hsv_b[:, :, 2][near_ui])) > 3.5:
        return False
    gray_b = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    # 使用 4 邻域 ksize=1 拉普拉斯（避免 ksize=3 对角核对 1px 棋盘格纹理失明）。
    lap_b = np.abs(cv2.Laplacian(gray_b, cv2.CV_32F, ksize=1))
    return float(np.mean(lap_b[near_ui] <= 2.5)) >= 0.85


def _build_popup_only_mask(
    bgr: np.ndarray,
    L: np.ndarray,
    chroma: np.ndarray,
    lap: np.ndarray,
) -> np.ndarray:
    """仅提取平坦高亮 UI 气泡/输入弹窗/手机菜单掩膜（不含四角 HUD），用于排除河面填洞与统计误报。"""
    fh, fw = bgr.shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)
    flat_bright = ((L >= 224.0) & (chroma <= 24.0)).astype(np.uint8) * 255
    if int(np.count_nonzero(flat_bright)) < 12_000:
        return mask
    closed = cv2.morphologyEx(flat_bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        if area < 12_000 or bw > int(fw * 0.78) or bh > int(fh * 0.76):
            continue
        fill = area / max(1.0, float(bw * bh))
        if fill < 0.62:
            continue
        cm = labels == lbl
        if float(np.mean(lap[cm] <= 2.2)) >= 0.68:
            mask[cm] = 255
    return mask


def _build_ui_popup_mask(
    bgr: np.ndarray,
    L: np.ndarray,
    chroma: np.ndarray,
    lap: np.ndarray,
) -> np.ndarray:
    """遮挡四角 HUD 及平坦高亮 UI 气泡/输入弹窗/手机菜单（绝不误伤真实雪地与合成单测雪地）。"""
    fh, fw = bgr.shape[:2]
    return cv2.bitwise_or(build_hud_mask(fh, fw), _build_popup_only_mask(bgr, L, chroma, lap))


def _compute_surface_stats(bgr: np.ndarray) -> dict:
    """提取全季节（春夏绿草 / 冬季白雪 / 冬季月光冷雪 / 秋季暖黄 / 金色海滩）共享色彩与掩膜特征。"""
    fh, fw = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)
    L = lab[:, :, 0]
    A = lab[:, :, 1] - 128.0
    B = lab[:, :, 2] - 128.0
    chroma = np.hypot(A, B)

    popup = _build_popup_only_mask(bgr, L, chroma, lap)
    ui = cv2.bitwise_or(build_hud_mask(fh, fw), popup)
    valid = ui == 0
    gy0 = int(fh * 0.14)
    gy1 = max(gy0 + 1, int(fh * 0.92))
    bv = valid[gy0:gy1, :]
    bv_cnt = max(1, int(np.count_nonzero(bv)))

    # 真·金色沙滩干沙：暖橙黄（R 显著高于 G >= 15 且高于 B >= 45、S >= 70、LAB_b >= 20），绝不命中暖白雪地。
    true_sand = (
        (hh >= 11.0) & (hh <= 26.0)
        & (ss >= 70.0) & (vv >= 120.0)
        & ((r - g) >= 15.0) & ((r - b) >= 45.0)
        & (B >= 20.0)
    )
    # 冬季日间/黄昏雪地（含暖光微黄白雪与阴影浅蓝灰雪）：明亮低色度。
    snow_day = (L >= 135.0) & (chroma <= 26.0) & (ss <= 76.0) & (vv >= 120.0)
    # 若 snow_day 整体属于平坦刺眼对话气泡/弹窗（L_med >= 226 且 flat >= 0.72），拒绝视为雪地。
    snow_day_valid = snow_day[gy0:gy1, :] & bv
    snow_cnt = int(np.count_nonzero(snow_day_valid))
    if snow_cnt >= 20_000:
        s_L_med = float(np.median(L[gy0:gy1, :][snow_day_valid]))
        s_flat = float(np.mean(lap[gy0:gy1, :][snow_day_valid] <= 2.0))
        if s_L_med >= 226.0 and s_flat >= 0.72:
            snow_ratio = 0.0
        else:
            snow_ratio = float(snow_cnt) / bv_cnt
    else:
        snow_ratio = float(snow_cnt) / bv_cnt

    # 冬季月光夜晚冷雪：中等亮度、低色度偏冷蓝灰。
    snow_night = (L >= 88.0) & (L <= 168.0) & (chroma <= 24.0) & (B <= 6.0) & (ss <= 78.0)
    snow_night_ratio = float(np.count_nonzero(snow_night[gy0:gy1, :] & bv)) / bv_cnt

    grass_day = (
        (hh >= 35.0) & (hh <= 52.0) & (ss >= 145.0) & (vv >= 65.0)
        & ((g - r) >= 25.0) & ((r - b) >= 18.0)
    )
    grass_bright = grass_day & (vv >= 132.0)
    grass_ratio = float(np.count_nonzero(grass_day[gy0:gy1, :] & bv)) / bv_cnt
    grass_bright_ratio = float(np.count_nonzero(grass_bright[gy0:gy1, :] & bv)) / bv_cnt

    night_grass = (
        (hh >= 58.0) & (hh <= 95.0)
        & (ss >= 65.0) & (vv >= 24.0) & (vv <= 115.0)
        & ((g - r) >= 12.0) & ((b - g) <= 12.0)
    )
    night_grass_ratio = float(np.count_nonzero(night_grass[gy0:gy1, :] & bv)) / bv_cnt

    sand_ratio = float(np.count_nonzero(true_sand[gy0:gy1, :] & bv)) / bv_cnt
    autumn_land = (
        (hh >= 15.0) & (hh <= 34.0)
        & (ss >= 75.0) & (ss <= 195.0)
        & (vv >= 65.0) & (vv <= 215.0)
        & (B >= 20.0) & (~true_sand)
    )
    autumn_ratio = float(np.count_nonzero(autumn_land[gy0:gy1, :] & bv)) / bv_cnt

    return {
        "b": b, "g": g, "r": r,
        "hh": hh, "ss": ss, "vv": vv,
        "L": L, "A": A, "B": B, "lap": lap,
        "valid": valid,
        "popup": popup,
        "true_sand": true_sand,
        "snow_day": snow_day,
        "snow_night": snow_night,
        "snow_ratio": snow_ratio,
        "snow_night_ratio": snow_night_ratio,
        "grass_ratio": grass_ratio,
        "grass_bright_ratio": grass_bright_ratio,
        "night_grass_ratio": night_grass_ratio,
        "sand_ratio": sand_ratio,
        "autumn_ratio": autumn_ratio,
    }


def _is_coastal_beach_scene_from_stats(
    bgr: np.ndarray,
    st: dict,
    *,
    ocean_mask: np.ndarray | None = None,
    ref_bgr: tuple[float, float, float] | None = None,
) -> bool:
    valid = st["valid"]
    v_cnt = max(1, int(np.count_nonzero(valid)))
    sand_px = int(np.count_nonzero(valid & st["true_sand"]))
    snow_px = int(np.count_nonzero(valid & st["snow_day"]))
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    ocean_px = int(np.count_nonzero(ocean > 0))

    if sand_px >= int(v_cnt * 0.16) and sand_px > snow_px * 0.85:
        if ocean_px < 60_000:
            ui_ex = (~valid).astype(np.uint8) * 255
            est = estimate_scene_illuminant(bgr, exclude_mask=ui_ex)
            if est.cast_strength >= 0.22:
                wb_bgr, applied, _ = normalize_illuminant_bgr(
                    bgr, estimate=est, ref_bgr=ref_bgr, min_cast_strength=0.22
                )
                if applied:
                    wb_water, wb_mode, _ = _segment_river_single(wb_bgr)
                    if wb_mode in ("winter", "summer", "autumn") and float(np.mean(wb_water > 0)) >= 0.08:
                        return False
        return True

    # 正午暖金沙退潮海草/珊瑚浅滩：可见连片海水 + >=8% 真金沙 + 低积雪 + 强暖光上下文直接判海滩。
    if (
        ocean_px >= 25_000
        and sand_px >= int(v_cnt * 0.08)
        and snow_px < int(v_cnt * 0.04)
    ):
        warm_ctx_b = float(
            np.mean(((st["r"] - st["b"]) >= 18.0) & (st["r"] >= 70.0) & valid)
        )
        if warm_ctx_b >= 0.32:
            return True

    if ocean_px < 60_000:
        return False

    near_ocean = cv2.dilate(ocean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    non_ocean = valid & (~near_ocean)
    hh, ss, vv = st["hh"], st["ss"], st["vv"]
    b, g, r = st["b"], st["g"], st["r"]
    # 识别与深海直接连通的夜间发光青绿浅海/海草带（实测 r6_s1_cp2: BGR=[140,134,17], HSV=[92,226,142]），
    # 不得将连通于大海的高饱和低红青绿浅海海草误算为内陆夜草。
    glow_shallow_raw = (
        (hh >= 72.0)
        & (hh <= 110.0)
        & (ss >= 130.0)
        & (r <= 58.0)
        & (b >= 65.0)
        & ((np.maximum(b, g) - r) >= 42.0)
    )
    conn_glow_shallow = np.zeros(ocean.shape[:2], dtype=bool)
    if int(np.count_nonzero(glow_shallow_raw)) >= 4000:
        # 允许近岸亮青白浪花线桥接深海与浪线内侧浅海（如日出暖光青绿海滩 0626_dawn_beach），不扩充 glow_shallow_raw 本身。
        surf_bridge = (
            (hh >= 75.0)
            & (hh <= 112.0)
            & (vv >= 120.0)
            & (b >= 90.0)
            & ((np.maximum(b, g) - r) >= 28.0)
        )
        gu8 = (((ocean > 0) | glow_shallow_raw | surf_bridge).astype(np.uint8)) * 255
        gu8 = cv2.morphologyEx(gu8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        ng, lg, _, _ = cv2.connectedComponentsWithStats(gu8)
        for lbl in range(1, ng):
            comp = lg == lbl
            if np.any(near_ocean & comp):
                conn_glow_shallow |= comp & glow_shallow_raw

    non_sea_land = non_ocean & (~conn_glow_shallow)
    day_grass = non_sea_land & (hh >= 35.0) & (hh <= 56.0) & (ss >= 115.0) & (vv >= 55.0) & ((g - r) >= 20.0)
    # 严格限定真陆地夜草（H∈[62,85] 且 G - B >= 4），排除夜晚近岸青绿浅海与发光海草带。
    night_grass = (
        non_sea_land & (hh >= 62.0) & (hh <= 85.0)
        & (ss >= 65.0) & (vv >= 24.0) & (vv <= 115.0)
        & ((g - r) >= 12.0) & ((g - b) >= 4.0)
    )
    day_grass_px = int(np.count_nonzero(day_grass))
    grass_px = int(np.count_nonzero(day_grass | night_grass))
    snow_bank_px = int(np.count_nonzero(non_ocean & st["snow_day"]))
    total_px = bgr.shape[0] * bgr.shape[1]
    # 实测夜晚开阔深海为高饱和纯深蓝青（S>=240, R<=6），区别于内陆夜河（R≈19..32, S≈180..194）。
    pure_sea_ratio = float(np.count_nonzero((ocean > 0) & (ss >= 240.0) & (r <= 6.0))) / float(ocean_px)
    bright_shallow_px = (
        int(
            np.count_nonzero(
                non_ocean & (hh >= 86.0) & (hh <= 97.0)
                & (ss >= 65.0) & (vv >= 55.0) & (vv <= 125.0)
                & ((g - r) >= 12.0) & ((b - g) <= 18.0)
            )
        )
        if pure_sea_ratio >= 0.70
        else 0
    )
    glow_shallow_px = int(np.count_nonzero(conn_glow_shallow & non_ocean))
    # 半屏以上深蓝大海（或深海 + 连通发光青绿浅海/海草带 >= 45%）且无日间绿草/雪地河岸，直接判定为大海。
    if (
        (
            ocean_px >= int(total_px * 0.50)
            or (ocean_px >= int(total_px * 0.30) and (ocean_px + bright_shallow_px) >= int(total_px * 0.50))
            or (
                ocean_px >= int(total_px * 0.16)
                and glow_shallow_px >= 60_000
                and (ocean_px + glow_shallow_px) >= int(total_px * 0.45)
            )
        )
        and day_grass_px < 18_000
        and snow_bank_px < 45_000
    ):
        return True
    if grass_px >= max(18_000, int(ocean_px * 0.24)):
        return False
    # 兼容 hexi_night 类暗冷青夜草（H∈[86,95], V<=75, B-G<=10）：仅在非高饱和纯深海且大片草地占优时放行。
    if pure_sea_ratio < 0.50:
        cool_night_grass_px = int(
            np.count_nonzero(
                non_sea_land & (hh >= 86.0) & (hh <= 95.0)
                & (ss >= 65.0) & (vv >= 24.0) & (vv <= 75.0)
                & ((g - r) >= 12.0) & ((b - g) <= 10.0)
            )
        )
        if cool_night_grass_px >= max(int(v_cnt * 0.35), ocean_px):
            return False
    if st["snow_ratio"] >= 0.16 and snow_bank_px >= max(45_000, int(ocean_px * 0.28)):
        return False
    # 非纯深海冬雪河（屋顶/树冠局部遮雪，如 s10e_cp2: pure_sea_ratio=0.000, snow_ratio=0.121,
    # snow_bank_px=76,783 > opx=67,765）；夜间真海滩 pure_sea_ratio=0.701..0.950，黄昏真海滩 185000 snow_ratio=0.060。
    if pure_sea_ratio < 0.10 and st["snow_ratio"] >= 0.10 and snow_bank_px >= max(55_000, int(ocean_px * 0.65)):
        return False
    return True


def is_coastal_beach_scene(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    ref_bgr: tuple[float, float, float] | None = None,
) -> bool:
    """判断画面是否为海边沙滩/大海场景，避免河流钓鱼把大海误判为内陆河流。

    修复：
    1. 用真·金色沙滩判据（`R-G>=15, R-B>=45, S>=70, LAB_b>=20`）且要求 `sand > snow * 0.85`，
       彻底杜绝冬季阳光下的暖白雪地被误判为海滩干沙。
    2. 在金色黄昏 / 重度日落色温下，白雪可能被夕阳染成暖橙色；若 Bright-Patch Von Kries
       白平衡后出现大片高置信内陆绿/青绿河水（`>= 8%`）且无开阔深海，识别为夕阳雪地河岸而非海滩
       （真白天金沙白平衡后 `0.0%`，真 16:56 日落海滩 `1.1%`，均仍准确判为海滩）。
    3. 统计深海旁陆地河岸（绿草/夜草/雪地）时扣除 `dilate(ocean, 15x15)` 内部与浪花边缘，
       收紧 `night_grass` 为真陆地夜草（`H∈[62,85], G-B>=4`）并排除夜晚近岸亮青浅海误判，
       同时在非纯深海且大片暗冷青夜草（`>=35%`）占优时保留 `hexi_night` 内陆夜河兼容。
    """
    if is_map_overlay_frame(bgr):
        return False
    return _is_coastal_beach_scene_from_stats(
        bgr, _compute_surface_stats(bgr), ocean_mask=ocean_mask, ref_bgr=ref_bgr
    )


def _segment_river_single(bgr: np.ndarray) -> tuple[np.ndarray, str, dict]:
    fh, fw = bgr.shape[:2]
    if is_map_overlay_frame(bgr):
        return (np.zeros((fh, fw), dtype=np.uint8), "map", {})

    st = _compute_surface_stats(bgr)
    b, g, r = st["b"], st["g"], st["r"]
    hh, ss, vv = st["hh"], st["ss"], st["vv"]
    L, A, lap = st["L"], st["A"], st["lap"]
    valid = st["valid"]
    rr_b = r / np.maximum(b, 1.0)
    rr_g = r / np.maximum(g, 1.0)

    # 分支 A：冷色蓝青河水（夜间 / 深水 / 阴凉河道），严格 hh >= 97 且 B - G >= 18 排除夜草（H≈92, B-G≈+6）。
    cool_seed = (
        (hh >= 97.0) & (hh <= 122.0) & (ss >= 145.0) & (vv >= 28.0)
        & (rr_b <= 0.29) & ((b - g) >= 18.0)
    )
    seed_vs = vv[cool_seed]
    v_floor = max(28.0, min(95.0, float(np.median(seed_vs)) * 0.62)) if seed_vs.size >= 1500 else 40.0
    cool_core = (
        (hh >= 97.0) & (hh <= 122.0) & (ss >= 140.0) & (vv >= v_floor)
        & (rr_b <= 0.30) & ((b - g) >= 18.0)
    )

    snow_ratio = st["snow_ratio"]
    snow_night_ratio = st["snow_night_ratio"]
    grass_ratio = st["grass_ratio"]
    grass_bright_ratio = st["grass_bright_ratio"]
    night_grass_ratio = st["night_grass_ratio"]
    sand_ratio = st["sand_ratio"]
    autumn_ratio = st["autumn_ratio"]

    # 分支 C（冬季雪地全时段）：允许下午暖光把绿河偏移至 H≈42..52（此时 grass_ratio 会短暂涨到 ~0.10，
    # 但雪地占比显著占优且无亮黄绿草地 grass_bright_ratio < 0.08）。
    is_winter = (
        (snow_ratio >= 0.24 or (snow_night_ratio >= 0.30 and night_grass_ratio < 0.22))
        and grass_bright_ratio < 0.08
        and (snow_ratio >= 0.24 and snow_ratio > grass_ratio * 1.8 or snow_night_ratio >= 0.30)
        and sand_ratio < 0.16
        and night_grass_ratio < 0.25
    )

    mode = "cool"
    core_bool = cool_core
    if is_winter:
        mode = "winter"
        snow_mask = (st["snow_day"] if snow_ratio >= 0.24 else st["snow_night"]) & valid
        w_raw = (
            (hh >= 38.0) & (hh <= 96.0)
            & (ss >= 55.0) & (ss <= 185.0)
            & (vv >= 38.0) & (vv <= 195.0)
            & (A <= -9.5) & ((g - r) >= 14.0) & ((g - b) >= -12.0)
            & (rr_g <= 0.80)
        )
        w_open = cv2.morphologyEx(
            w_raw.astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        snow_med_L = float(np.median(L[snow_mask])) if np.any(snow_mask) else 180.0
        snow_near = cv2.dilate(
            snow_mask.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)),
        ) > 0
        num_w, lbl_w, st_w, _ = cv2.connectedComponentsWithStats(w_open)
        w_kept = np.zeros_like(w_open)
        for lbl in range(1, num_w):
            area = int(st_w[lbl, cv2.CC_STAT_AREA])
            if area < 4000:
                continue
            cm = lbl_w == lbl
            c_L = float(np.median(L[cm]))
            c_lap = float(np.mean(lap[cm]))
            border_touch = float(np.count_nonzero(cm & snow_near)) / float(area)
            # 实测冬季绿河卵石纹理 lap≈10~13，碎叶/UI 图标 lap≈51；上限 28 兼顾水波与滤噪。
            if c_L <= snow_med_L - 22.0 and border_touch >= 0.08 and c_lap <= 28.0:
                w_kept[cm] = 255
        if np.any(w_kept):
            near_w = cv2.dilate(
                w_kept,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
            ) > 0
            # 并入贴岸暗色鱼影与深水阴影，防止贴岸大鱼（如 V≈39..58）被裁出掩膜。
            w_fish = (
                (hh >= 38.0) & (hh <= 118.0)
                & (ss >= 45.0) & (vv >= 20.0) & (vv <= 95.0)
                & ((g - r) >= 6.0) & (rr_g <= 0.84)
            )
            core_bool = cool_core | (w_kept > 0) | (w_fish & near_w)
    elif grass_ratio >= 0.04:
        # 分支 B：春夏绿草地白天翡翠 / 青绿淡水河，并入紧贴河水的深藏青水下鱼影。
        mode = "summer"
        b_over_g = b / np.maximum(g, 1.0)
        day_teal = (
            (hh >= 54.0) & (hh <= 92.0) & (ss >= 72.0) & (ss <= 170.0)
            & (vv >= 70.0) & (vv <= 220.0) & ((g - r) >= 28.0)
            & ((b - r) >= -14.0) & (b_over_g >= 0.44)
        )
        fish_touch = (
            (hh >= 80.0) & (hh <= 118.0) & (ss >= 110.0)
            & (vv >= 30.0) & (vv <= 115.0) & (rr_b <= 0.28)
        )
        near_teal = cv2.dilate(
            day_teal.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        ) > 0
        core_bool = cool_core | day_teal | (fish_touch & near_teal)
    elif autumn_ratio >= 0.22 and sand_ratio < 0.16 and night_grass_ratio < 0.25:
        # 分支 D：秋季暖黄/枯草地青绿淡水河。
        mode = "autumn"
        au_teal = (
            (hh >= 52.0) & (hh <= 96.0)
            & (ss >= 65.0) & (ss <= 185.0)
            & (vv >= 45.0) & (vv <= 205.0)
            & (A <= -12.0) & ((g - r) >= 22.0)
        )
        core_bool = cool_core | au_teal

    core = cv2.morphologyEx(
        core_bool.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    water = np.zeros_like(core)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] >= 3200:
            water[labels == lbl] = 255

    # 冬季夜河青绿水体连通补回（实测 s9_cp6_river / s9_cp7：河道正中 H∈[86,95], S=185..208, V=87..104, R=17..27，
    # 介于 cool_core(H>=97, B-G>=18) 与 is_winter(S<=185) 盲区之间）。严格要求画面含大片冬季蓝白夜雪
    # （wn_snow >= 0.22，排除海边礁石 bed1238a=0.097 / 干沙 r5_cp5=0.146 / 暗夜草 hexi_night）且与已确认
    # >=3200px 的河道核心直接 8-连通，避免误吞陆地夜草或海滩碎块（海滩帧由上层 is_coastal_beach_scene 置零）。
    if mode in ("cool", "winter") and np.any(water):
        valid_cnt = max(1, int(np.count_nonzero(valid)))
        wn_snow_ratio = float(
            np.count_nonzero(
                valid
                & (hh >= 96.0) & (hh <= 118.0)
                & (ss >= 48.0) & (ss <= 160.0)
                & (vv >= 175.0) & ((b - r) >= 42.0)
            )
        ) / float(valid_cnt)
        if wn_snow_ratio >= 0.22:
            cyan_river = (
                valid
                & (hh >= 82.0) & (hh <= 102.0)
                & (ss >= 145.0)
                & (vv >= 50.0) & (vv <= 155.0)
                & (r <= 42.0)
                & ((np.minimum(b, g) - r) >= 42.0)
            )
            if int(np.count_nonzero(cyan_river)) >= 2000:
                cg_open = cv2.morphologyEx(
                    cyan_river.astype(np.uint8) * 255,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                )
                union_cw = cv2.morphologyEx(
                    cv2.bitwise_or(water, cg_open),
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                )
                seed_dil = cv2.dilate(
                    water, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                ) > 0
                nc_w, lc_w, sc_w, _ = cv2.connectedComponentsWithStats(union_cw, connectivity=8)
                for lbl in range(1, nc_w):
                    if sc_w[lbl, cv2.CC_STAT_AREA] < 3200:
                        continue
                    cm = lc_w == lbl
                    if np.any(cm & seed_dil):
                        water[cm] = 255

    water = cv2.morphologyEx(
        water, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    inv = cv2.bitwise_not(water)
    num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
    for lbl in range(1, num_h):
        if st_h[lbl, cv2.CC_STAT_AREA] <= 16000:
            x, y, bw, bh, _ = st_h[lbl]
            if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                water[lbl_h == lbl] = 255
    popup = st.get("popup")
    if popup is not None:
        water[popup > 0] = 0
    if mode in ("winter", "cool") and np.any(water):
        # 剔除冬季积雪深青绿松树/针叶植被高纹理连通域（实测 s10c_cp2: lap_mean=10.0..17.4, hi12=0.234..0.293；
        # 真冬雪河 winter_river_diag/s9_cp6_river/s9_cp7: lap_mean=2.79..4.25, hi12=0.025..0.085）。
        gray_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_tex = np.abs(cv2.Laplacian(gray_raw, cv2.CV_32F))
        nt_w, lt_w, st_w, _ = cv2.connectedComponentsWithStats(water, connectivity=8)
        for lbl in range(1, nt_w):
            if int(st_w[lbl, cv2.CC_STAT_AREA]) <= 0:
                continue
            cm = lt_w == lbl
            vals = lap_tex[cm]
            if float(np.mean(vals)) >= 7.5 and float(np.mean(vals >= 12.0)) >= 0.16:
                water[cm] = 0
    return (water, mode, st)


def _segment_river_with_mode(
    bgr: np.ndarray,
    *,
    ref_bgr: tuple[float, float, float] | None = None,
    ocean_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, dict, bool, np.ndarray, object]:
    """Run raw 4-branch segmentation first, falling back to Bright-Patch Von Kries WB under strong time-of-day casts."""
    water, mode, st = _segment_river_single(bgr)
    if mode == "map":
        return (water, "map", st, False, bgr, None)
    oc_ref = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    if _is_coastal_beach_scene_from_stats(bgr, st, ocean_mask=oc_ref, ref_bgr=ref_bgr):
        return (np.zeros_like(water), "beach", st, False, bgr, None)

    oc_px_ref = int(np.count_nonzero(oc_ref > 0))

    def _suppress_open_ocean(wmask: np.ndarray) -> np.ndarray:
        """草坡悬崖/冬季栈桥等非沙滩视角（beach=False）下，若河水掩膜主体(>=50%)与 >=90k 明亮开阔深海（p90V>=125）重叠则清零，保留暗夜蓝河（p90V<=108）。"""
        if oc_px_ref < 90_000:
            return wmask
        w_n = int(np.count_nonzero(wmask > 0))
        if w_n <= 0:
            return wmask
        if (float(np.count_nonzero((wmask > 0) & (oc_ref > 0))) / float(w_n)) < 0.50:
            return wmask
        if float(np.percentile(st["vv"][oc_ref > 0], 90)) >= 125.0:
            return np.zeros_like(wmask)
        return wmask

    valid = st.get("valid")
    ui_ex = ((~valid).astype(np.uint8) * 255) if valid is not None else None
    est = estimate_scene_illuminant(bgr, exclude_mask=ui_ex)
    raw_ratio = float(np.mean(water > 0))
    # 普朗克光源护栏：自然昼夜光源（正午/黄昏/日落/粉紫暮色/蓝紫黄昏/月光）绝不会是纯绿光；
    # 若亮面参考色呈明显纯绿（G 远高于 R 与 B）且画面为高占比绿草地，拒绝把绿草地洗白为假雪地。
    pb, pg, pr = est.bright_bgr
    green_dominated_land = (
        st.get("grass_ratio", 0.0) >= 0.22
        and pg > max(pb, pr) * 1.18
    )
    if raw_ratio >= 0.025 or est.cast_strength < 0.14 or green_dominated_land:
        return (_suppress_open_ocean(water), mode, st, False, bgr, est)

    # 黄昏 / 重度日落 / 粉紫暮色 / 蓝紫黄昏 / 深夜月光自适应回退：
    # 用未过曝亮面 Von Kries 归一化将整体色温拉回 D65，再用 >= 2.5% 面积门限过滤日落海面(1.1%)/广场(1.4%)碎块。
    wb_bgr, applied, _ = normalize_illuminant_bgr(
        bgr, estimate=est, ref_bgr=ref_bgr, max_gain=2.8, min_cast_strength=0.14
    )
    if not applied:
        return (_suppress_open_ocean(water), mode, st, False, bgr, est)
    wb_water, wb_mode, wb_st = _segment_river_single(wb_bgr)
    wb_ratio = float(np.mean(wb_water > 0))
    if wb_ratio >= 0.025 and wb_ratio > raw_ratio * 1.5:
        return (_suppress_open_ocean(wb_water), f"{wb_mode}_wb", wb_st, True, wb_bgr, est)
    return (_suppress_open_ocean(water), mode, st, False, bgr, est)


def segment_river_water(
    bgr: np.ndarray,
    *,
    ref_bgr: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Return binary uint8 mask (0/255) of inland river/lake water across seasons and time-of-day casts."""
    water, _, _, _, _, _ = _segment_river_with_mode(bgr, ref_bgr=ref_bgr)
    return water


def describe_river_scene(
    bgr: np.ndarray,
    *,
    ref_bgr: tuple[float, float, float] | None = None,
) -> dict[str, object]:
    """Return compact diagnostic ratios explaining how `river_vision` classifies `bgr`."""
    if is_map_overlay_frame(bgr):
        return {"mode": "map", "is_map": True, "is_beach": False, "water_ratio": 0.0, "wb_applied": False}
    ocean = segment_open_ocean(bgr)
    water, mode, st, wb_applied, _, est = _segment_river_with_mode(
        bgr, ref_bgr=ref_bgr, ocean_mask=ocean
    )
    return {
        "mode": mode,
        "wb_applied": wb_applied,
        "cast_type": getattr(est, "cast_type", "neutral"),
        "cast_strength": getattr(est, "cast_strength", 0.0),
        "is_map": False,
        "is_beach": mode == "beach",
        "water_ratio": round(float(np.mean(water > 0)), 4),
        "ocean_ratio": round(float(np.mean(ocean > 0)), 4),
        "snow_ratio": round(float(st.get("snow_ratio", 0.0)), 4),
        "grass_ratio": round(float(st.get("grass_ratio", 0.0)), 4),
        "night_grass_ratio": round(float(st.get("night_grass_ratio", 0.0)), 4),
        "sand_ratio": round(float(st.get("sand_ratio", 0.0)), 4),
    }


def detect_river_side(bgr: np.ndarray, water_mask: np.ndarray | None = None) -> str | None:
    """Infer whether river water lies mainly on the `"left"` or `"right"` side of screen."""
    water = segment_river_water(bgr) if water_mask is None else water_mask
    fh, fw = water.shape[:2]
    y0 = min(110, fh // 6)
    y1 = max(y0 + 1, min(600, fh))
    mid = max(1, fw // 2)
    band = water[y0:y1, :]
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0)) if mid < fw else 0.0
    if max(left_ratio, right_ratio) < 0.025:
        return None
    return "left" if left_ratio >= right_ratio else "right"


def analyze_river_bank(
    bgr: np.ndarray,
    water_side: str,
    *,
    desired_offset_px: float = 120.0,
    water_mask: np.ndarray | None = None,
) -> CoastlineState:
    """Measure the near riverbank edge and compute pure-pursuit yaw error."""
    water = segment_river_water(bgr) if water_mask is None else water_mask
    fh, fw = water.shape[:2]
    y0 = min(110, fh // 6)
    y1 = max(y0 + 1, min(600, fh))
    water_ratio = float(np.mean(water[y0:y1, :] > 0))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(water)
    side_water = np.zeros_like(water)
    left_lim = int(fw * 0.62)
    right_lim = int(fw * 0.38)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 3200:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if water_side == "left" and x0 < left_lim:
            side_water[labels == lbl] = 255
        elif water_side == "right" and x1 > right_lim:
            side_water[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    for y in range(140, min(500, fh), 10):
        xs = np.nonzero(side_water[y, :])[0]
        if xs.size < 16:
            continue
        edge_x = float(xs[-1]) if water_side == "left" else float(xs[0])
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    side_sign = 1.0 if water_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        steer_err_x = (0.72 * ahead_x + 0.28 * side_x) - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return CoastlineState(
        ocean_side=water_side,
        ocean_ratio=water_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_coast=len(ahead_xs) >= 4,
    )


def river_scene_motion(
    prev: np.ndarray | None,
    curr: np.ndarray,
    *,
    water_side: str | None = None,
    water_mask: np.ndarray | None = None,
) -> float:
    """Measure non-water riverbank motion (supports high-saturation grass, cliff, and wood bridges)."""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    water = segment_river_water(curr) if water_mask is None else water_mask
    fh, fw = curr.shape[:2]
    y0, y1 = min(130, fh - 1), min(580, fh)
    if water_side == "left":
        x0, x1 = min(700, fw - 1), min(1180, fw)
    elif water_side == "right":
        x0, x1 = min(100, fw - 1), min(580, fw)
    else:
        x0, x1 = min(180, fw - 1), min(1100, fw)
    if y1 <= y0 or x1 <= x0:
        return 0.0

    prev_g = cv2.cvtColor(prev[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    curr_g = cv2.cvtColor(curr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_g, curr_g)
    land = water[y0:y1, x0:x1] == 0
    if int(np.count_nonzero(land)) >= 2500:
        return float(np.mean(diff[land]))
    return float(np.mean(diff))


def _ring_coords(
    cx: float, cy: float, pad_r: int, ring_cos: np.ndarray, ring_sin: np.ndarray, w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
    rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
    return rxs, rys


def detect_river_fish_shadows(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    max_y: int = 585,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    use_yolo: bool = True,
    ref_bgr: tuple[float, float, float] | None = None,
) -> list[FishShadow]:
    """Detect dark, gold-rimmed, night-cyan, and optional YOLO fish inside inland river/lake water."""
    h, w = bgr.shape[:2]
    work_bgr = bgr
    if water_mask is None:
        water, _, _, wb_applied, wb_bgr, _ = _segment_river_with_mode(bgr, ref_bgr=ref_bgr)
        if wb_applied:
            work_bgr = wb_bgr
    else:
        water = water_mask
        wb_tmp = water > 0
        if int(np.count_nonzero(wb_tmp)) >= 3200:
            # 仅当传入掩膜内的水体本身已被黄昏/日落/暮色染偏（非正常绿/青/蓝水）时才切到白平衡帧，
            # 避免对原图已直接命中的正常白天翡翠河/夜间蓝河多余洗色。
            med_b = float(np.median(bgr[:, :, 0][wb_tmp]))
            med_g = float(np.median(bgr[:, :, 1][wb_tmp]))
            med_r = float(np.median(bgr[:, :, 2][wb_tmp]))
            water_looks_natural = ((med_g - med_r) >= 12.0) or ((med_b - med_g) >= 14.0 and med_r <= med_b * 0.45)
            if not water_looks_natural:
                est = estimate_scene_illuminant(bgr)
                if est.cast_strength >= 0.14:
                    wb_bgr, applied, _ = normalize_illuminant_bgr(
                        bgr, estimate=est, ref_bgr=ref_bgr, max_gain=2.8, min_cast_strength=0.14
                    )
                    if applied:
                        work_bgr = wb_bgr
    wb = water > 0
    if int(np.count_nonzero(wb)) < 3200:
        return []

    hud = build_hud_mask(h, w)
    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    b = work_bgr[:, :, 0].astype(np.float32)
    g = work_bgr[:, :, 1].astype(np.float32)
    r = work_bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)
    rr_b = r / np.maximum(b, 1.0)
    b_over_g = b / np.maximum(g, 1.0)
    ds = cv2.distanceTransform(water, cv2.DIST_L2, 5)

    med_v = float(np.median(vv[wb]))
    med_h = float(np.median(hh[wb]))

    wf = (
        wb
        & (vv >= max(28.0, med_v - 25.0))
        & (vv <= min(215.0, med_v + 30.0))
        & (np.abs(hh - med_h) <= 12.0)
    ).astype(np.float32)
    den = _fast_gaussian_sigma(wf, sigma=28.0)
    denom = np.maximum(den, 1e-4)
    bg_g = np.where(den > 0.05, _fast_gaussian_sigma(g * wf, sigma=28.0) / denom, g)
    bg_v = np.where(den > 0.05, _fast_gaussian_sigma(vv * wf, sigma=28.0) / denom, vv)
    bg_h = np.where(den > 0.05, _fast_gaussian_sigma(hh * wf, sigma=28.0) / denom, med_h)

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    upper_ring_idx = ring_sin < -0.15
    candidates: list[FishShadow] = []

    # 分支 1：白天 / 黄昏 / 冬季绿水 / 月光暗色河鱼（相对局部水面压暗且色相向冷青/藏青偏移）。
    # 冬季/暖光绿水（med_h < 68）中，若可选 YOLO 模型已就绪，优先由 YOLO 承担暗色河鱼检出
    # （实测 12/12 真鱼命中且彻底排除河堤/踏脚石暗绿倒影误抛竿）；无模型或 use_yolo=False 时回退纯 OpenCV。
    is_green_river = med_h < 68.0
    yolo_ready = False
    if use_yolo:
        try:
            from fish_onnx import is_fish_onnx_available

            yolo_ready = bool(is_fish_onnx_available())
        except ImportError:
            yolo_ready = False

    min_ds = 12.0 if is_green_river else 6.0
    search1 = (ds >= min_ds) & (hud == 0)
    search1[:95, :] = False
    if max_y < h:
        search1[max_y:, :] = False
    search1[:, :45] = False
    search1[:, max(45, w - 45) :] = False

    g_drop = bg_g - g
    g_rel = g_drop / np.maximum(bg_g, 1.0)
    h_shift = hh - bg_h
    run_cv_green_dark = is_green_river and not yolo_ready
    if run_cv_green_dark:
        # 无 ONNX 模型降级路径：冬季翠绿/暖光橄榄绿河水要求强压暗与冷青偏移，配合上半环校验排除倒影。
        dark_px = (
            search1
            & (g_drop >= 28.0)
            & (g_rel >= 0.34)
            & (vv <= bg_v - 24.0)
            & (h_shift >= 8.0)
            & (hh >= 58.0)
            & (hh <= 128.0)
            & (ss >= 55.0)
            & (b_over_g >= 0.56)
        ).astype(np.uint8) * 255
    else:
        # 高纯度深藏青暗色河鱼（冬季暗绿河堤/踏脚石阴影 H≈61, R/B≈0.85 绝不命中；春夏藏青河鱼全保留）。
        dark_px = (
            search1
            & (g_drop >= 14.0)
            & (g_rel >= 0.22)
            & (vv <= bg_v - 12.0)
            & (h_shift >= 4.0)
            & (hh >= 78.0)
            & (hh <= 128.0)
            & (ss >= 100.0)
            & (rr_b <= 0.42)
        ).astype(np.uint8) * 255
    dark_px = cv2.morphologyEx(dark_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if int(np.count_nonzero(dark_px)) >= 55:
        grouped = cv2.dilate(dark_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
        for lbl in range(1, num):
            x, y, bw, bh, _ = stats[lbl]
            if max(bw, bh) > 190:
                continue
            sub_raw = (dark_px[y : y + bh, x : x + bw] > 0) & (labels[y : y + bh, x : x + bw] == lbl)
            raw_px = int(np.sum(sub_raw))
            if raw_px < 55 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx, cy = x + float(np.mean(xs)), y + float(np.mean(ys))
            peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
            med_dh = float(np.median(h_shift[y + ys, x + xs]))
            if peak_dg < (32.0 if run_cv_green_dark else 18.0) or med_dh < (10.0 if run_cv_green_dark else 5.0):
                continue
            pad_r = max(20, min(42, int(max(bw, bh) * 0.45) + 10))
            rxs, rys = _ring_coords(cx, cy, pad_r, ring_cos, ring_sin, w, h)
            ring_w = water[rys, rxs] > 0
            if float(np.mean(ring_w)) < (0.72 if run_cv_green_dark else 0.45):
                continue
            if run_cv_green_dark and float(np.mean(ring_w[upper_ring_idx])) < 0.70:
                continue
            candidates.append(
                FishShadow(
                    cx=cx, cy=cy, area_px=raw_px, peak_contrast=peak_dg,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=float(np.hypot(cx - px0, cy - py0)),
                )
            )

    # 分支 2：金边高品质河鱼（收紧暖金色相 [12, 34] + 3×3 开运算去细鱼竿/UI 边线，防绿水与黄绿草误报）。
    rb_diff = r - b
    cool_excess = r - np.maximum(b, g)
    gold_px = (
        search1
        & (hh >= 12.0) & (hh <= 34.0) & (ss >= 115.0)
        & (rb_diff >= 35.0) & ((g - b) >= 16.0) & (r >= g - 15.0)
        & (vv >= np.maximum(bg_v + 16.0, 110.0))
    ).astype(np.uint8) * 255
    gold_px = cv2.morphologyEx(gold_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if int(np.count_nonzero(gold_px)) >= 90:
        g_grp = cv2.dilate(gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(g_grp)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & (g_labels[y : y + bh, x : x + bw] == lbl)
            raw_px = int(np.sum(sub_raw))
            if raw_px < 90 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx, cy = x + float(np.mean(xs)), y + float(np.mean(ys))
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            # 绿水场景排除主角鱼竿暖色浮漂（peak≈91）与发酵桶倒计时黄色文字（peak≈115~131 / 扁长横条）。
            min_peak_gold = 140.0 if is_green_river else 45.0
            if peak_gold < min_peak_gold or (is_green_river and bw > max(1, bh) * 4.0):
                continue
            pad_r = max(24, min(48, int(max(bw, bh) * 0.52) + 12))
            rxs, rys = _ring_coords(cx, cy, pad_r, ring_cos, ring_sin, w, h)
            if float(np.mean(water[rys, rxs] > 0)) < 0.65:
                continue
            if float(np.mean(cool_excess[rys, rxs])) > -20.0:
                continue
            merged = False
            for idx, ex in enumerate(candidates):
                if float(np.hypot(ex.cx - cx, ex.cy - cy)) <= 45.0:
                    ex0, ey0, ebw, ebh = ex.box
                    nx0, ny0 = min(ex0, int(x)), min(ey0, int(y))
                    nx1, ny1 = max(ex0 + ebw, int(x + bw)), max(ey0 + ebh, int(y + bh))
                    candidates[idx] = FishShadow(
                        cx=ex.cx, cy=ex.cy, area_px=ex.area_px + raw_px,
                        peak_contrast=max(ex.peak_contrast, peak_gold),
                        box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                        dist_to_player=ex.dist_to_player, is_gold=True,
                    )
                    merged = True
                    break
            if not merged:
                candidates.append(
                    FishShadow(
                        cx=cx, cy=cy, area_px=raw_px, peak_contrast=peak_gold,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=float(np.hypot(cx - px0, cy - py0)), is_gold=True,
                    )
                )

    # 分支 3：暗夜亮青河鱼（仅暗夜蓝青河水 med_v <= 105 且 med_h >= 95 时启用）。
    if med_v <= 105.0 and med_h >= 95.0:
        search3 = (ds >= 12.0) & (hud == 0)
        search3[:95, :] = False
        if max_y < h:
            search3[max_y:, :] = False
        search3[:, :60] = False
        search3[:, max(60, w - 60) :] = False

        wf_n = (
            wb
            & (vv >= max(24.0, med_v - 18.0)) & (vv <= min(130.0, med_v + 18.0))
            & (rr_b <= 0.28) & (hh >= 94.0) & (hh <= 118.0)
        ).astype(np.float32)
        den_n = _fast_gaussian_sigma(wf_n, sigma=30.0)
        denom_n = np.maximum(den_n, 1e-4)
        bg_b = np.where(den_n > 0.08, _fast_gaussian_sigma(b * wf_n, sigma=30.0) / denom_n, b)
        bg_gn = np.where(den_n > 0.08, _fast_gaussian_sigma(g * wf_n, sigma=30.0) / denom_n, g)
        bg_rn = np.where(den_n > 0.08, _fast_gaussian_sigma(r * wf_n, sigma=30.0) / denom_n, r)
        b_rise, g_rise, r_rise = b - bg_b, g - bg_gn, r - bg_rn

        night_px = (
            search3
            & (bg_b <= 110.0) & (g_rise >= 8.5) & (b_rise >= 10.5) & ((b_rise + g_rise) >= 22.0)
            & (r <= 36.0) & (r_rise <= 12.0) & (hh >= 98.0) & (hh <= 112.0)
            & (ss >= 155.0) & ((b - g) >= 22.0) & ((b - r) >= 42.0)
        ).astype(np.uint8) * 255
        night_px = cv2.morphologyEx(night_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if int(np.count_nonzero(night_px)) >= 65:
            n_grp = cv2.dilate(night_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            n_num, n_labels, n_stats, _ = cv2.connectedComponentsWithStats(n_grp)
            for lbl in range(1, n_num):
                x, y, bw, bh, _ = n_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (night_px[y : y + bh, x : x + bw] > 0) & (n_labels[y : y + bh, x : x + bw] == lbl)
                raw_px = int(np.sum(sub_raw))
                if raw_px < 65 or raw_px > 3500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx, cy = x + float(np.mean(xs)), y + float(np.mean(ys))
                peak_gr = float(np.percentile(g_rise[y + ys, x + xs], 90))
                peak_br = float(np.percentile(b_rise[y + ys, x + xs], 90))
                med_rr = float(np.median(r_rise[y + ys, x + xs]))
                if peak_gr < 14.0 or peak_br < 18.0 or not (-1.0 <= med_rr <= 5.5):
                    continue
                pad_r = max(24, min(48, int(max(bw, bh) * 0.55) + 12))
                rxs, rys = _ring_coords(cx, cy, pad_r, ring_cos, ring_sin, w, h)
                if float(np.mean(water[rys, rxs] > 0)) < 0.60:
                    continue
                if any(float(np.hypot(c.cx - cx, c.cy - cy)) <= 45.0 for c in candidates):
                    continue
                candidates.append(
                    FishShadow(
                        cx=cx, cy=cy, area_px=raw_px, peak_contrast=max(peak_br, peak_gr),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=float(np.hypot(cx - px0, cy - py0)),
                    )
                )

    # 分支 4（可选互补）：内置 cv2.dnn 推理鱼影 ONNX（模型缺失时零开销返回 []），
    # 显著提升冬季绿河/暖光黄昏/鱼群/贴岸大鱼召回率并抑制踏脚石阴影误报。
    if use_yolo:
        try:
            from fish_onnx import detect_fish_onnx, merge_fish_shadows
        except ImportError:
            detect_fish_onnx = None
            merge_fish_shadows = None
        if detect_fish_onnx is not None and merge_fish_shadows is not None:
            yolo_hits = detect_fish_onnx(
                work_bgr,
                water_mask=water,
                conf=0.38,
                min_y=95,
                max_y=max_y,
                margin_x=32,
                water_pad_px=15,
                min_box_water_ratio=0.22,
                player_xy=player_xy,
            )
            candidates = merge_fish_shadows(candidates, yolo_hits, dist_px=42.0)

    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates

"""In-game planet Map (`M`) inland-river topology extractor and nearest-anchor navigator.

Replaces blind forward-walking when `river_fishing` starts away from water (e.g. after
completing coastal fishing / beachcombing):
1. Opens the fixed-north planet Map (`M`) and zooms out (`-`) so the island's real-time
   river network (including player-edited terrain & winter snow themes) is visible.
2. Segments all water pixels in a season-adaptive way (green grass / winter snow / autumn)
   and removes outer open-ocean borders via morphological opening + edge-touching topology.
3. Scans populated `房屋` (fixed locations first) and `友邻` slots (excluding coastal pier
   `艾莎莎尼`), measures each selected target bubble's exact Euclidean distance to the
   nearest inland river pixel, tracks the closest one (`◎` beacon), and drives
   `BeaconNavigator` there without pressing `F` to interact.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from task_control import TaskStopped

# Calibrated from real 1280x720 《星布谷地》 planet Map screenshots.
MAP_ZOOM_OUT_PT = (47, 439)
MAP_VIEWPORT_ROI = (96, 30, 899, 485)  # x=96..995, y=30..515 (excludes zoom bar, bottom bar, right card)
MAP_VIEW_CENTER = (555.0, 295.0)
_COASTAL_SKIP_NAMES = ("艾莎莎尼",)
_TRACK_START_LABELS = ("寻找房屋", "寻找友邻", "寻找设施", "寻找", "追踪")
_TRACK_ACTIVE_LABELS = ("取消寻找", "取消追踪")
_TRACK_CONFIRM_ROI = (400, 360, 480, 200)
_TRACK_CONFIRM_LABELS = ("确认", "确定", "替换")
_COMPASS_8 = ("东", "东南", "南", "西南", "西", "西北", "北", "东北")


@dataclass(frozen=True)
class RiverAnchorCandidate:
    category: str
    slot_x: int
    name: str
    dist_px: float
    river_px: int
    delta_xy: tuple[float, float]
    direction_cn: str


@dataclass(frozen=True)
class RiverAnchorNavResult:
    candidate: RiverAnchorCandidate
    arrived: bool


def vector_to_compass_cn(dx: float, dy: float) -> str:
    """Convert map-space delta `(dx, dy)` (north = `-y`, east = `+x`) to Chinese 8-way direction."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return "附近"
    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    idx = int(np.floor((angle_deg + 22.5) / 45.0)) % 8
    return _COMPASS_8[idx]


def _segment_map_inland_river_single(bgr: np.ndarray) -> np.ndarray:
    fh, fw = bgr.shape[:2]
    rx0 = int(fw * (MAP_VIEWPORT_ROI[0] / 1280.0))
    ry0 = int(fh * (MAP_VIEWPORT_ROI[1] / 720.0))
    rx1 = int(fw * ((MAP_VIEWPORT_ROI[0] + MAP_VIEWPORT_ROI[2]) / 1280.0))
    ry1 = int(fh * ((MAP_VIEWPORT_ROI[1] + MAP_VIEWPORT_ROI[3]) / 720.0))
    roi = np.zeros((fh, fw), dtype=bool)
    roi[ry0:ry1, rx0:rx1] = True

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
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

    roi_px = max(1, int(np.count_nonzero(roi)))
    snow_ratio = float(np.count_nonzero(roi & (L >= 145.0) & (chroma <= 26.0) & (ss <= 72.0))) / roi_px
    grass_ratio = float(
        np.count_nonzero(roi & (hh >= 32.0) & (hh <= 58.0) & (ss >= 100.0) & (vv >= 105.0) & ((g - r) >= 20.0))
    ) / roi_px

    if snow_ratio >= 0.22 and snow_ratio > grass_ratio * 1.4:
        # 冬季雪地大地图：白雪低饱和，所有深绿/翠绿/青绿/蓝青连续水体均可提取。
        all_w = (
            (ss >= 58.0)
            & (vv >= 28.0)
            & (vv <= 205.0)
            & ((A <= -9.5) | ((b - r) >= 24.0))
            & (r <= np.maximum(g, b) * 0.80)
        )
    else:
        # 春夏绿草 / 秋季暖黄大地图：排除亮黄绿草地（H < 66），保留深青绿/蓝青河道与外海。
        all_w = (
            (hh >= 66.0)
            & (hh <= 124.0)
            & (ss >= 72.0)
            & (vv >= 26.0)
            & (vv <= 205.0)
            & (r <= np.maximum(g, b) * 0.65)
        )

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    all_u8 = cv2.morphologyEx(all_w.astype(np.uint8) * 255, cv2.MORPH_OPEN, k5)

    # 拓扑剥离外圈开阔海域：宽阔水域核（~57px）+ 贴边大海连通域，保留伸入内陆的窄河道。
    scale = min(fw / 1280.0, fh / 720.0)
    wide_k = max(15, int(round(57 * scale)) | 1)
    buf_k = max(9, int(round(23 * scale)) | 1)
    wide = cv2.morphologyEx(all_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide_k, wide_k)))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(all_u8)
    sea = np.zeros_like(all_u8)
    min_sea_area = max(1500, int(18000 * scale * scale))
    edge_pad = max(4, int(round(6 * scale)))
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        touches_outer = (
            x <= edge_pad
            or y <= edge_pad
            or (x + bw) >= (fw - edge_pad - 1)
            or (x + bw) >= (rx1 - edge_pad)
            or (y + bh) >= int(fh * 0.89)
        )
        if not touches_outer or area < min_sea_area:
            continue
        comp = labels == lbl
        if np.any(wide[comp] > 0):
            sea_core = (comp & (wide > 0)).astype(np.uint8) * 255
            sea |= cv2.dilate(sea_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buf_k, buf_k)))
        else:
            sea[comp] = 255

    inland = ((all_u8 > 0) & (sea == 0) & roi).astype(np.uint8) * 255
    inland = cv2.morphologyEx(inland, cv2.MORPH_OPEN, k5)
    min_river_area = max(300, int(1200 * scale * scale))
    num2, labels2, stats2, _ = cv2.connectedComponentsWithStats(inland)
    river = np.zeros_like(inland)
    for lbl in range(1, num2):
        if stats2[lbl, cv2.CC_STAT_AREA] >= min_river_area:
            river[labels2 == lbl] = 255
    return river


def segment_map_inland_river(bgr: np.ndarray) -> np.ndarray:
    """Return binary uint8 mask (0/255) of inland rivers on an open 2.5D planet Map frame.

    Adapts across bright-green summer maps, white winter snow maps, warm autumn maps, and
    strong sunset/dusk/moonlight color casts via Bright-Patch Von Kries fallback.
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    river = _segment_map_inland_river_single(bgr)
    scale = min(bgr.shape[1] / 1280.0, bgr.shape[0] / 720.0)
    min_px = max(300, int(1200 * scale * scale))
    if int(np.count_nonzero(river > 0)) >= min_px:
        return river

    from illuminant import estimate_scene_illuminant, normalize_illuminant_bgr

    est = estimate_scene_illuminant(bgr)
    pb, pg, pr = est.bright_bgr
    # 普朗克光源护栏：自然昼夜光源绝不会是纯绿光，避免把纯绿草大地图洗白成假雪地。
    if pg > max(pb, pr) * 1.18:
        return river
    wb_bgr, applied, _ = normalize_illuminant_bgr(bgr, estimate=est, max_gain=2.8, min_cast_strength=0.16)
    if not applied:
        return river
    wb_river = _segment_map_inland_river_single(wb_bgr)
    return wb_river if int(np.count_nonzero(wb_river > 0)) > int(np.count_nonzero(river > 0)) else river


def detect_map_label_bubbles(bgr: np.ndarray) -> list[tuple[float, float, int]]:
    """Detect cream/white rounded name-tag bubbles inside the Map viewport `(cx, foot_y, area)`."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return []
    fh, fw = bgr.shape[:2]
    rx, ry, rw, rh = MAP_VIEWPORT_ROI
    x0 = int(fw * rx / 1280.0)
    y0 = int(fh * ry / 720.0)
    x1 = min(fw, int(fw * (rx + rw) / 1280.0))
    y1 = min(fh, int(fh * (ry + rh) / 720.0))
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return []

    b = crop[:, :, 0].astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    r = crop[:, :, 2].astype(np.float32)
    # 实测大地图选中名称气泡为亮奶白 (G≈239, R≈238, B≈207)，高于广场浅灰地砖 (G≤218, R≤227)；
    # 先闭运算填平深色文字，再用 19×19 开运算剥离广场外圈细白石边（宽 ~6px），保留实心气泡（高 ~36px）。
    cream = (r >= 230.0) & (g >= 230.0) & (b >= 198.0) & (np.abs(r - g) <= 14.0) & ((r - b) <= 45.0)
    closed = cv2.morphologyEx(cream.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((19, 19), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(opened)
    out: list[tuple[float, float, int]] = []
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        if not (62 <= bw <= 250 and 24 <= bh <= 64):
            continue
        fill = area / max(1.0, float(bw * bh))
        if fill < 0.72:
            continue
        cx = x0 + x + bw * 0.5
        foot_y = min(float(fh - 1), y0 + y + bh + 22.0)
        out.append((cx, foot_y, int(area)))
    return out


def locate_selected_map_target(prev_bgr: np.ndarray | None, curr_bgr: np.ndarray) -> tuple[float, float] | None:
    """Locate the currently selected target on the planet Map using frame diff + name bubble.

    Returns `None` when neither a reliable change/bubble nor a map auto-center pan occurred,
    preventing unlocated targets from being falsely ranked at map center (`0px` on a river).
    """
    fh, fw = curr_bgr.shape[:2]
    center = (fw * (MAP_VIEW_CENTER[0] / 1280.0), fh * (MAP_VIEW_CENTER[1] / 720.0))
    bubbles = detect_map_label_bubbles(curr_bgr)
    panned = False

    if prev_bgr is not None and prev_bgr.shape == curr_bgr.shape:
        rx, ry, rw, rh = MAP_VIEWPORT_ROI
        x0 = int(fw * rx / 1280.0)
        y0 = int(fh * ry / 720.0)
        x1 = min(fw, int(fw * (rx + rw) / 1280.0))
        y1 = min(fh, int(fh * (ry + rh) / 720.0))
        diff = cv2.absdiff(prev_bgr[y0:y1, x0:x1], curr_bgr[y0:y1, x0:x1]).mean(axis=2)
        global_shift = float(np.mean(diff))
        panned = global_shift >= 9.5
        if not panned:
            # 地图未发生大幅平移：优先取像素变化最显著的新弹出标签气泡。
            if bubbles:
                best_b = None
                best_score = 0.0
                for cx, foot_y, _ in bubbles:
                    by = int(np.clip(foot_y - 38.0 - y0, 0, diff.shape[0] - 1))
                    bx = int(np.clip(cx - x0, 0, diff.shape[1] - 1))
                    patch = diff[max(0, by - 16) : by + 16, max(0, bx - 38) : bx + 38]
                    sc = float(np.mean(patch)) if patch.size else 0.0
                    if sc > best_score:
                        best_score = sc
                        best_b = (cx, foot_y)
                if best_b is not None and best_score >= 16.0:
                    return best_b
            # 即使在冬季纯白雪地背景上难以分割白气泡，差分高亮团仍可精准定位选中文字。
            hot = (diff >= 28.0).astype(np.uint8) * 255
            hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            num, _, stats, _ = cv2.connectedComponentsWithStats(hot)
            best_c = None
            best_area = 0
            for lbl in range(1, num):
                x, y, bw, bh, area = stats[lbl]
                if 28 <= bw <= 260 and 14 <= bh <= 85 and area > best_area and area >= 450:
                    best_area = int(area)
                    best_c = (x0 + x + bw * 0.5, min(float(fh - 1), y0 + y + bh + 18.0))
            if best_c is not None:
                return best_c

    if bubbles:
        nearest = min(bubbles, key=lambda b: float(np.hypot(b[0] - center[0], b[1] - center[1])))
        if float(np.hypot(nearest[0] - center[0], nearest[1] - center[1])) <= fw * 0.30:
            return (nearest[0], nearest[1])
    return center if panned else None


def score_map_target_to_river(
    river_mask: np.ndarray,
    target_xy: tuple[float, float],
) -> tuple[float, tuple[float, float], str] | None:
    """Measure Euclidean distance `(dist_px, (dx, dy), compass_cn)` from `target_xy` to nearest river pixel."""
    ys, xs = np.nonzero(river_mask > 0)
    if xs.size == 0:
        return None
    tx, ty = float(target_xy[0]), float(target_xy[1])
    dx_arr = xs.astype(np.float32) - tx
    dy_arr = ys.astype(np.float32) - ty
    d2 = dx_arr * dx_arr + dy_arr * dy_arr
    idx = int(np.argmin(d2))
    dx = float(dx_arr[idx])
    dy = float(dy_arr[idx])
    dist = float(np.hypot(dx, dy))
    return (dist, (dx, dy), vector_to_compass_cn(dx, dy))


def _read_selected_slot_name(runtime, frame: np.ndarray, fallback: str) -> str:
    from navigation.beacon_nav import MAP_SELECTED_NAME_ROI

    hits = runtime.ocr(roi=MAP_SELECTED_NAME_ROI, frame=frame)
    for hit in hits:
        txt = "".join(str(getattr(hit, "text", "")).split())
        if txt and not any(k in txt for k in ("亲密度", "每日", "寻找", "取消", "等级")):
            return txt
    return fallback


def _close_map_with_verify(runtime) -> bool:
    from navigation.beacon_nav import MAP_CLOSE_PT, _is_map_open

    for _ in range(3):
        if runtime.stopped:
            return False
        if not _is_map_open(runtime, runtime.capture()):
            return True
        runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.55)
    return not _is_map_open(runtime, runtime.capture())


def _click_track_and_close(runtime, category: str) -> bool:
    from navigation.beacon_nav import MAP_TRACK_BTN_ROI

    btn_f = runtime.capture()
    if runtime.find_text(_TRACK_ACTIVE_LABELS, roi=MAP_TRACK_BTN_ROI, frame=btn_f) is not None:
        return _close_map_with_verify(runtime)
    labels = tuple(dict.fromkeys((f"寻找{category}", *_TRACK_START_LABELS)))
    if runtime.click_text(labels, roi=MAP_TRACK_BTN_ROI, post_delay=0.85, frame=btn_f) is None:
        # 严禁盲点空白 fallback 坐标，避免保留旧海边追踪横幅把寻路拉回大海。
        runtime.log("【河流巡逻钓鱼】大地图当前槽位未检测到追踪按钮，取消盲点并关闭地图。", detail=True)
        _close_map_with_verify(runtime)
        return False
    if not runtime.stopped:
        # 兜底处理替换旧追踪目标时可能弹出的中央二次确认框（无弹窗时零操作）。
        conf_f = runtime.capture()
        runtime.click_text(_TRACK_CONFIRM_LABELS, roi=_TRACK_CONFIRM_ROI, post_delay=0.5, frame=conf_f)
    return _close_map_with_verify(runtime)


def select_and_track_nearest_river_anchor(
    runtime,
    *,
    categories: tuple[str, ...] = ("友邻", "设施", "房屋"),
    max_slots_per_tab: int = 7,
    close_enough_px: float = 95.0,
) -> tuple[RiverAnchorCandidate | None, int]:
    """Open planet Map, pick the house/resident/facility closest to the real inland river, and activate tracking.

    Returns `(selected_candidate_or_None, max_observed_map_river_px)`.
    """
    from navigation.beacon_nav import (
        MAP_PORTRAIT_XS,
        MAP_PORTRAIT_Y,
        MAP_TABS_ROI,
        MAP_TRACK_BTN_ROI,
        _slot_has_portrait,
        open_map,
    )

    if not open_map(runtime):
        runtime.log("【河流巡逻钓鱼】未能打开大地图（M），跳过大地图选点寻河。")
        return (None, 0)

    map_closed = False
    raised = False
    try:
        # 拉远大地图视野（最多点 2 次 '-'），覆盖更多岛屿河道。
        for _ in range(2):
            if runtime.stopped:
                return (None, 0)
            runtime.click(MAP_ZOOM_OUT_PT[0], MAP_ZOOM_OUT_PT[1], post_delay=0.35)

        best: RiverAnchorCandidate | None = None
        max_river_px = 0
        current_tab: str | None = None
        current_slot_x: int | None = None

        for cat in categories:
            if runtime.stopped:
                return (None, max_river_px)
            tab_frame = runtime.capture()
            if runtime.click_text(cat, roi=MAP_TABS_ROI, post_delay=0.45, frame=tab_frame) is None:
                continue
            current_tab = cat
            current_slot_x = None
            base_frame = runtime.capture()
            slots = [sx for sx in MAP_PORTRAIT_XS if _slot_has_portrait(base_frame, sx)][:max_slots_per_tab]
            prev_frame = base_frame

            for idx, sx in enumerate(slots):
                if runtime.stopped:
                    return (None, max_river_px)
                runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.42)
                current_slot_x = sx
                curr_frame = runtime.capture()
                name = _read_selected_slot_name(runtime, curr_frame, f"{cat}#{idx + 1}")
                if any(skip in name for skip in _COASTAL_SKIP_NAMES):
                    prev_frame = curr_frame
                    continue
                # 校验槽位确实存在「寻找/追踪」或「取消寻找/取消追踪」按钮，跳过自家房屋等无按钮槽位（如 OCR 仅 "i"）。
                if runtime.find_text(_TRACK_START_LABELS + _TRACK_ACTIVE_LABELS, roi=MAP_TRACK_BTN_ROI, frame=curr_frame) is None:
                    runtime.log(f"【河流巡逻钓鱼】跳过无追踪按钮的大地图槽位：{cat}#{idx + 1}。", detail=True)
                    prev_frame = curr_frame
                    continue

                rmask = segment_map_inland_river(curr_frame)
                rpx = int(np.count_nonzero(rmask > 0))
                max_river_px = max(max_river_px, rpx)
                if rpx >= 1200:
                    txy = locate_selected_map_target(prev_frame, curr_frame)
                    scored = score_map_target_to_river(rmask, txy) if txy is not None else None
                    if scored is not None:
                        dist_px, delta_xy, dir_cn = scored
                        cand = RiverAnchorCandidate(
                            category=cat,
                            slot_x=sx,
                            name=name,
                            dist_px=dist_px,
                            river_px=rpx,
                            delta_xy=delta_xy,
                            direction_cn=dir_cn,
                        )
                        if best is None or cand.dist_px < best.dist_px:
                            best = cand
                        if cand.dist_px <= close_enough_px and rpx >= 2500:
                            break
                prev_frame = curr_frame

            if best is not None and best.dist_px <= close_enough_px and best.river_px >= 2500:
                break

        if best is None:
            map_closed = _close_map_with_verify(runtime)
            return (None, max_river_px)

        if runtime.stopped:
            return (None, max_river_px)
        if current_tab != best.category:
            if runtime.click_text(best.category, roi=MAP_TABS_ROI, post_delay=0.45) is None:
                map_closed = _close_map_with_verify(runtime)
                return (None, max_river_px)
        if runtime.stopped:
            return (None, max_river_px)
        if current_tab != best.category or current_slot_x != best.slot_x:
            runtime.click(best.slot_x, MAP_PORTRAIT_Y, post_delay=0.45)
        if runtime.stopped:
            return (None, max_river_px)

        runtime.log(
            f"【河流巡逻钓鱼】大地图定位到最近河岸锚点：{best.category}「{best.name}」"
            f"（距内陆河 {best.dist_px:.0f}px，河在{best.direction_cn}侧，河道像素 {best.river_px}）。"
        )
        ok_track = _click_track_and_close(runtime, best.category)
        map_closed = True
        if not ok_track:
            return (None, max_river_px)
        return (best, max_river_px)
    except BaseException:
        raised = True
        raise
    finally:
        if not map_closed and not runtime.stopped:
            try:
                _close_map_with_verify(runtime)
            except Exception:
                if not raised:
                    raise


def navigate_to_nearest_river_anchor(
    runtime,
    *,
    timeout_s: float = 75.0,
) -> tuple[RiverAnchorNavResult | None, int]:
    """Select the map house/resident/facility closest to the real inland river and run `BeaconNavigator`."""
    from navigation.beacon_nav import BeaconNavigator, _is_already_tracking_on_hud
    from navigation.models import GameWindowClosed, NavigationError

    try:
        cand, max_river_px = select_and_track_nearest_river_anchor(runtime)
        if cand is None or runtime.stopped:
            return (None, max_river_px)
        hud_f = runtime.capture()
        for skip in _COASTAL_SKIP_NAMES:
            if _is_already_tracking_on_hud(runtime, hud_f, skip):
                runtime.log(
                    f"【河流巡逻钓鱼】追踪未成功切换，仍停留在海边目标「{skip}」，取消信标寻路。"
                )
                return (None, max_river_px)
        arrived = bool(BeaconNavigator(runtime).navigate_to(cand.name, timeout_s=timeout_s))
        return (RiverAnchorNavResult(candidate=cand, arrived=arrived), max_river_px)
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【河流巡逻钓鱼】大地图寻河导航异常（{err}）。")
        return (None, 0)

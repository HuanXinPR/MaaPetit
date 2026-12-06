"""Fixed north-up `M` map coordinate registration and dead-end/ping-pong memory.

纯确定性 2D 地图配准与海岸死胡同记忆（零随机抖动、零遥测）：
- `is_star_sea_island(bgr)`：检测右上角 F2 左侧橙黄门形「回家」按钮，识别星海航行岛并自动降级。
- `estimate_map_translation(ref_bgr, curr_bgr)`：双路配准（ORB+RANSAC 限幅旋转/缩放，失配回退
  Hann 窗 `phaseCorrelate`；地图滚到边缘静止时补充检测紧凑 3D 小人连通块差分位移）。
- `MapPositionTracker`：仅在卡阻/绕障触发时按节流（默认 8.5s）打开 `M` 地图采帧，并在
  `finally` 中必定关闭地图恢复主画面；维护死胡同坐标记忆（TTL 240s）与双礁石乒乓判定。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from task_control import TaskStopped

# 1280x720 归一化参考坐标：右上角 F2 左侧橙黄门形「回家」按钮与外圈背景对比环。
HOME_BTN_ROI_1280: tuple[int, int, int, int] = (847, 17, 43, 46)
HOME_BTN_RING_1280: tuple[int, int, int, int] = (820, 5, 95, 80)

# 与 `navigation/map_river_nav.py` 对齐的 `M` 地图主视口（1280x720: x=96..995, y=30..515）。
MAP_VIEWPORT_ROI: tuple[int, int, int, int] = (96, 30, 899, 485)
# `M` 地图全宽 OCR 视口（覆盖最西/最东边缘 `x=0..80` 玩家昵称）。
MAP_OCR_ROI: tuple[int, int, int, int] = (0, 55, 1280, 500)
# `5a6e2fbb.jpg` 实测：`M` 地图玩家白色昵称浮在 3D 小人/橙色箭头上方约 32px，计算滩位时下移至脚底。
MAP_NAME_TO_FEET_DY: float = 32.0
# `M` 地图左侧缩远按钮坐标（1280x720 参考）。
MAP_ZOOM_OUT_PT: tuple[int, int] = (47, 439)
# 3D 主画面角色头顶昵称 OCR 区域（1280x720: x=540..740, y=240..390）。
OVERHEAD_NAME_ROI: tuple[int, int, int, int] = (540, 240, 200, 150)
# 南海岸全景拼接裁切视口（1280x720: 避开左上星球名、右上负荷/关闭、左侧缩放条、底部友邻头像栏）。
PANO_VIEWPORT_ROI: tuple[int, int, int, int] = (90, 72, 1120, 398)
PANO_SCHEMA_VERSION: int = 1

_MAP_UI_EXCLUDE_TOKENS: tuple[str, ...] = (
    "星海星", "区域负荷", "区域", "负荷", "友邻", "设施", "房屋", "返回", "主页",
    "地图", "追踪", "传送", "定位", "筛选", "图例", "缩放", "关闭", "视角",
    "UID", "CN", "Tab", "Esc", "Shift", "Alt", "Ctrl",
)

# `M` 地图固定内陆/海岸地标后缀或词，严禁被误缓存为玩家昵称。
_MAP_LANDMARK_EXCLUDE_TOKENS: tuple[str, ...] = (
    "的家", "驿站", "广场", "码头", "沙滩", "海湾", "商店", "工坊", "营地",
)

_OVERHEAD_EXCLUDE_TOKENS: tuple[str, ...] = (
    "拾取", "对话", "交谈", "钓鱼", "抛竿", "收竿", "跳跃", "奔跑", "地图", "背包",
    "确认", "取消", "跳过", "继续", "正在", "区域", "负荷", "友邻", "设施", "房屋",
    "贝壳", "珊瑚", "海螺", "扇贝", "蛤蜊", "杂草", "碎木", "碎石", "雪球", "体力",
    "力气", "已满", "距离", "回家", "提示", "设置", "UID", "CN", "Tab", "Esc", "Shift",
)

_MAP_ORB = cv2.ORB_create(nfeatures=600)
_MAP_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _ocr_hit_center(hit) -> tuple[float, float] | None:
    """从 `OCRHit` 或 tuple 中提取屏幕中心坐标 `(cx, cy)`。"""
    if hit is None:
        return None
    center = getattr(hit, "center", None)
    if isinstance(center, (tuple, list)) and len(center) == 2:
        return (float(center[0]), float(center[1]))
    box = getattr(hit, "box", None)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return (float(box[0]) + float(box[2]) * 0.5, float(box[1]) + float(box[3]) * 0.5)
    cx = getattr(hit, "cx", None)
    cy = getattr(hit, "cy", None)
    if cx is not None and cy is not None:
        return (float(cx), float(cy))
    if isinstance(hit, (tuple, list)) and len(hit) == 2:
        return (float(hit[0]), float(hit[1]))
    return None


def _extract_overhead_player_name(runtime, frame: np.ndarray) -> str | None:
    """从 3D 主画面角色头顶 ROI 读取 2..8 字符的短昵称（过滤单字 OCR 噪声、常见 UI/提示词与纯数字）。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        hits = ocr_fn(roi=OVERHEAD_NAME_ROI, frame=frame) or ()
    except Exception:
        return None
    for hit in hits:
        raw = "".join(str(getattr(hit, "text", "") or "").split())
        token = raw.strip("[]()【】<>《》·•:：,，.。!！?？-_+/\\|")
        if not (2 <= len(token) <= 8):
            continue
        if token.isdigit() or not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in token):
            continue
        low = token.lower()
        if any(ex.lower() in low for ex in _OVERHEAD_EXCLUDE_TOKENS):
            continue
        return token
    return None


def _estimate_raw_bg_shift(
    ref_g: np.ndarray,
    curr_g: np.ndarray,
) -> tuple[bool, float, float, float]:
    """仅估计两帧地图视口灰度图的背景平移 `(ok, bg_dx, bg_dy, conf)`。"""
    gh, gw = ref_g.shape[:2]
    kp1, des1 = _MAP_ORB.detectAndCompute(ref_g, None)
    kp2, des2 = _MAP_ORB.detectAndCompute(curr_g, None)
    if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
        raw_matches = _MAP_BF.knnMatch(des1, des2, k=2)
        good = [m for pair in raw_matches if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
        if len(good) >= 12:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            mat, inliers = cv2.estimateAffinePartial2D(
                src_pts,
                dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.5,
                maxIters=1500,
                confidence=0.99,
            )
            if mat is not None and inliers is not None:
                n_in = int(np.count_nonzero(inliers))
                in_ratio = n_in / float(len(good))
                scale = float(math.hypot(mat[0, 0], mat[1, 0]))
                angle_deg = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
                if n_in >= 12 and in_ratio >= 0.25 and abs(angle_deg) <= 4.0 and 0.94 <= scale <= 1.06:
                    cx, cy = gw * 0.5, gh * 0.5
                    tx = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2] - cx)
                    ty = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2] - cy)
                    if math.isfinite(tx) and math.isfinite(ty):
                        return (True, tx, ty, min(1.0, in_ratio))

    hann = cv2.createHanningWindow((gw, gh), cv2.CV_32F)
    (shift_x, shift_y), resp = cv2.phaseCorrelate(
        ref_g.astype(np.float32),
        curr_g.astype(np.float32),
        hann,
    )
    if math.isfinite(shift_x) and math.isfinite(shift_y) and resp >= 0.22:
        return (True, float(shift_x), float(shift_y), float(min(1.0, max(0.0, resp))))
    return (False, 0.0, 0.0, 0.0)


def _max_interior_diff_blob_area(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    margin: int = 8,
) -> int:
    """检查去边后对齐地图视口内 `absdiff > 28` 的最大去噪连通块面积（识别固定镜头下的未配对移动）。"""
    gh, gw = ref_gray.shape[:2]
    m = min(margin, max(0, min(gh, gw) // 6))
    r_in = ref_gray[m : gh - m, m : gw - m] if m > 0 else ref_gray
    c_in = curr_gray[m : gh - m, m : gw - m] if m > 0 else curr_gray
    if r_in.size == 0:
        return 0
    diff = cv2.absdiff(r_in, c_in)
    binary = (diff > 28).astype(np.uint8) * 255
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if n_cc <= 1:
        return 0
    return int(stats[1:, cv2.CC_STAT_AREA].max())


def _scale_roi(roi: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(w - 1, int(round(rx * w / 1280.0))))
    y0 = max(0, min(h - 1, int(round(ry * h / 720.0))))
    x1 = max(x0 + 1, min(w, int(round((rx + rw) * w / 1280.0))))
    y1 = max(y0 + 1, min(h, int(round((ry + rh) * h / 720.0))))
    return (x0, y0, x1, y1)


def is_star_sea_island(bgr: np.ndarray | None) -> bool:
    """检测右上角 F2 左侧橙黄门形「回家」按钮，区分星海航行岛与主星球（支持任意分辨率）。

    实测 1280x720 星海岛核心色 `med_HSV=(20,133,247)`、占比 `0.448`、最大连通块占比 `0.281`、
    外圈环占比 `0.000`；主星球（含冬季夕阳/雪地/夜晚）占比 `0.000..0.024`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3:
        return False
    h, w = bgr.shape[:2]
    if h < 180 or w < 320:
        return False

    x0, y0, x1, y1 = _scale_roi(HOME_BTN_ROI_1280, w, h)
    bx0, by0, bx1, by1 = _scale_roi(HOME_BTN_RING_1280, w, h)
    roi = bgr[y0:y1, x0:x1]
    area = int(roi.shape[0] * roi.shape[1])
    if area <= 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 11)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 175)
    )
    ratio = float(np.mean(mask))
    if ratio < 0.22:
        return False

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
    if (max_cc / float(area)) < 0.14:
        return False

    # 外圈背景环必须显著低于按钮内部，排除满屏夕阳/暖光天空误判。
    ring_bgr = bgr[by0:by1, bx0:bx1]
    ring_hsv = cv2.cvtColor(ring_bgr, cv2.COLOR_BGR2HSV)
    ring_hit = (
        (ring_hsv[:, :, 0] >= 11)
        & (ring_hsv[:, :, 0] <= 28)
        & (ring_hsv[:, :, 1] >= 85)
        & (ring_hsv[:, :, 2] >= 175)
    )
    ring_valid = np.ones(ring_hit.shape, dtype=bool)
    iy0, iy1 = max(0, y0 - by0), min(ring_hit.shape[0], y1 - by0)
    ix0, ix1 = max(0, x0 - bx0), min(ring_hit.shape[1], x1 - bx0)
    ring_valid[iy0:iy1, ix0:ix1] = False
    if not np.any(ring_valid):
        return False
    ring_ratio = float(np.mean(ring_hit[ring_valid]))
    return ring_ratio <= 0.12 and (ratio - ring_ratio) >= 0.18


@dataclass(frozen=True)
class MapCoastInfo:
    """`M` 地图南海岸黄沙带几何信息与玩家归一化滩位（归一化 1280×720 坐标）。"""

    is_south_coast_visible: bool
    sea_south_px: int
    sand_px: int
    x_west: int | None = None
    x_east: int | None = None
    y_north: int | None = None
    y_south: int | None = None
    t_beach: float | None = None
    dx_west: float | None = None
    dx_east: float | None = None
    near_west_end: bool = False
    near_east_end: bool = False
    pier_x_range: tuple[int, int] | None = None
    is_near_pier: bool = False


def analyze_south_coast_map(
    map_bgr: np.ndarray | None,
    player_xy: tuple[float, float] | None = None,
) -> MapCoastInfo:
    """提取 `M` 地图南海岸黄沙带（分界线 `y_north` / 浪线 `y_south` / 左右尽头）并计算玩家滩位 `t_beach`。

    实测 1280×720 归一化下：
    - 默认上半部（`r4_cp2` 10k/51k、`3154683a` 9.5k/52k）→ `is_south_coast_visible = False`；
    - 下拉南海岸（`loop_cp2` 161k/95k、`5a6e2fbb` 94k/105k）→ `is_south_coast_visible = True`。
    - `t_beach = (py - y_north) / max(1, y_south - y_north)`：`<=0.32` 贴分界线，`>=0.55` 偏海侧，`>1.0` 已涉水。
    """
    if map_bgr is None or getattr(map_bgr, "ndim", 0) != 3 or map_bgr.size == 0 or map_bgr.shape[2] < 3:
        return MapCoastInfo(False, 0, 0)
    h, w = map_bgr.shape[:2]
    if h < 120 or w < 160:
        return MapCoastInfo(False, 0, 0)

    img = map_bgr if (w == 1280 and h == 720) else cv2.resize(map_bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = img[:, :, 0].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    sand = (hh >= 14) & (hh <= 32) & (ss >= 65) & (vv >= 120) & ((r - b) > 30)
    sand[:60, :] = False
    sand[500:, :] = False
    sand_px = int(np.count_nonzero(sand))

    sea = (hh >= 70) & (hh <= 105) & (ss >= 110) & (vv >= 90)
    sea_south_px = int(np.count_nonzero(sea[250:500, :]))
    visible = sea_south_px >= 45_000 and sand_px >= 70_000
    if not visible:
        return MapCoastInfo(False, sea_south_px, sand_px)

    # 排除左上金色星球名与左下黄色胶囊按钮后再取主黄沙带范围。
    sand_clean = sand.copy()
    sand_clean[:95, :240] = False
    sand_clean[480:, :490] = False
    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(sand_clean.astype(np.uint8), connectivity=8)
    main_sand = sand_clean
    if n_cc > 1:
        # 优先保留面积 >= 8000 的连续主海岸沙带，过滤北方孤立黄色屋顶。
        big = np.zeros_like(sand_clean)
        for i in range(1, n_cc):
            if int(st_cc[i, cv2.CC_STAT_AREA]) >= 8000:
                big |= lbl_cc == i
        if np.any(big):
            main_sand = big

    # 暗角感知全宽主沙带：保留 M 地图左右两侧 3D 暗角真实沙滩（西 x≈72..140、东 x≈1060..1205，V≈45..110），
    # 仅保留与亮黄主沙带 `main_sand` 直接 8-连通的连通域，剔除离岸孤立黄岩礁与北方屋顶。
    sand_ext = (hh >= 14) & (hh <= 32) & (ss >= 65) & (vv >= 45) & ((r - b) > 12)
    sand_ext[:60, :] = False
    sand_ext[500:, :] = False
    sand_ext[:, :72] = False
    sand_ext[:, 1220:] = False
    sand_ext[:95, :240] = False
    sand_ext[480:, :490] = False
    n_ext, lbl_ext, _, _ = cv2.connectedComponentsWithStats(sand_ext.astype(np.uint8), connectivity=8)
    main_sand_ext = np.zeros_like(sand_ext)
    for i in range(1, n_ext):
        comp_e = lbl_ext == i
        if np.any(comp_e & main_sand):
            main_sand_ext |= comp_e
    if not np.any(main_sand_ext):
        main_sand_ext = main_sand

    xs = np.where(main_sand_ext.sum(axis=0) >= 8)[0]
    if xs.size == 0:
        xs = np.where(main_sand.sum(axis=0) >= 8)[0]
    if xs.size == 0:
        xs = np.where(sand_clean.sum(axis=0) >= 8)[0]
    x_west = int(xs[0]) if xs.size else None
    x_east = int(xs[-1]) if xs.size else None

    # 自动检测向南伸入海面的艾莎莎尼木栈桥凸起（排除左右弯曲尽头角，取宽 >=18px 且 <=35% 总宽的最宽凸起）。
    pier_x_range: tuple[int, int] | None = None
    if x_west is not None and x_east is not None and (x_east - x_west) >= 220:
        ys_col = np.full(1280, -1, dtype=np.int32)
        for cx in range(x_west, x_east + 1):
            col_ys = np.where(main_sand_ext[:, cx])[0]
            if col_ys.size > 0:
                ys_col[cx] = int(col_ys[-1])
        scan_lo = x_west + 55
        scan_hi = x_east - 80
        inner_ys = ys_col[scan_lo:scan_hi]
        inner_valid = inner_ys[inner_ys >= 0]
        if inner_valid.size >= 40:
            med_ys = float(np.median(inner_valid))
            max_pier_w = max(40, int((x_east - x_west) * 0.35))
            best_run: tuple[int, int] | None = None
            best_w = 0
            run_start: int | None = None
            for cx in range(scan_lo, scan_hi):
                yv = int(ys_col[cx])
                is_protruding = False
                if yv >= 0:
                    nb_l = ys_col[max(x_west, cx - 220) : max(x_west, cx - 60)]
                    nb_r = ys_col[min(x_east + 1, cx + 60) : min(x_east + 1, cx + 220)]
                    nb_all = np.concatenate((nb_l[nb_l >= 0], nb_r[nb_r >= 0]))
                    local_base = float(np.median(nb_all)) if nb_all.size >= 20 else med_ys
                    is_protruding = float(yv) >= (max(med_ys, local_base) + 55.0)
                if is_protruding:
                    if run_start is None:
                        run_start = cx
                elif run_start is not None:
                    rw = cx - run_start
                    if 18 <= rw <= max_pier_w and rw > best_w:
                        best_w = rw
                        best_run = (run_start, cx - 1)
                    run_start = None
            if run_start is not None:
                rw = scan_hi - run_start
                if 18 <= rw <= max_pier_w and rw > best_w:
                    best_run = (run_start, scan_hi - 1)
            pier_x_range = best_run

    y_north: int | None = None
    y_south: int | None = None
    t_beach: float | None = None
    dx_west: float | None = None
    dx_east: float | None = None
    is_near_pier = False
    near_west_end = False
    near_east_end = False
    if player_xy is not None and x_west is not None and x_east is not None:
        px, py = float(player_xy[0]), float(player_xy[1])
        px_i = max(0, min(1279, int(round(px))))
        ys = np.array([], dtype=np.intp)
        for half_w in (12, 36, 90):
            band = main_sand_ext[:, max(0, px_i - half_w) : min(1280, px_i + half_w + 1)]
            ys = np.where(band.any(axis=1))[0]
            if ys.size >= 2:
                break
        if ys.size >= 1:
            y_north = int(ys[0])
            y_south = int(ys[-1])
            t_beach = (py - float(y_north)) / float(max(1, y_south - y_north))
        dx_west = px - float(x_west)
        dx_east = float(x_east) - px
        is_near_pier = (
            pier_x_range is not None
            and (float(pier_x_range[0]) - 55.0) <= px <= (float(pier_x_range[1]) + 55.0)
            and (t_beach is None or t_beach >= 0.10)
        )
        near_west_end = (px <= (float(x_west) + 55.0)) and (not is_near_pier)
        near_east_end = (px >= (float(x_east) - 85.0)) and (not is_near_pier)

    return MapCoastInfo(
        is_south_coast_visible=True,
        sea_south_px=sea_south_px,
        sand_px=sand_px,
        x_west=x_west,
        x_east=x_east,
        y_north=y_north,
        y_south=y_south,
        t_beach=t_beach,
        dx_west=dx_west,
        dx_east=dx_east,
        near_west_end=near_west_end,
        near_east_end=near_east_end,
        pier_x_range=pier_x_range,
        is_near_pier=is_near_pier,
    )


def detect_map_player_arrow(bgr: np.ndarray | None) -> tuple[float, float] | None:
    """在 `M` 地图主视口内检测紧贴玩家 3D 小人的亮橙色三角朝向箭头，返回归一化 1280×720 `(cx, cy)`。

    - ROI 限于 `MAP_VIEWPORT_ROI = (96, 30, 899, 485)`，并排除左下「友邻」黄色胶囊
      (`x < 490, y > 480`) 与左上金色星球名 (`x < 240, y < 95`)。
    - 结合 HSV (`H∈[6,21], S>=160, V>=175`) 与 CIE LAB (`a>=139, b>=162`) 区分真亮橙三角箭头
      （实测 `med_HSV=(16,201,220), med_LAB_ab=(151,188), area≈156, solidity≈0.93, vtx=3`）与
      浅金黄屋顶/细黄条（`LAB_a<=129, S<=154`）。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3:
        return None
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return None

    img = bgr if (w == 1280 and h == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    aa, bb_l = lab[:, :, 1], lab[:, :, 2]

    rx, ry, rw, rh = MAP_VIEWPORT_ROI
    mask = np.zeros((720, 1280), dtype=bool)
    mask[ry : ry + rh, rx : rx + rw] = True
    mask[480:, :490] = False
    mask[:95, :240] = False

    orange_mask = (
        mask
        & (hh >= 6)
        & (hh <= 21)
        & (ss >= 160)
        & (vv >= 175)
        & (aa >= 139)
        & (bb_l >= 162)
    ).astype(np.uint8) * 255

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(orange_mask, connectivity=8)
    cands: list[tuple[float, float, float]] = []
    for idx in range(1, n_cc):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if not (35 <= area <= 650):
            continue
        if not (6 <= bw <= 42 and 6 <= bh <= 42):
            continue
        if max(bw, bh) / float(min(bw, bh)) > 2.1:
            continue
        fill = area / float(bw * bh)
        if not (0.34 <= fill <= 0.86):
            continue
        sub = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = float(cv2.contourArea(cnt)) / max(hull_area, 1.0)
        if solidity < 0.72:
            continue
        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.09 * peri, True)
        if not (3 <= len(approx) <= 6):
            continue
        ys, xs = np.nonzero(sub)
        med_s = float(np.median(ss[y + ys, x + xs]))
        med_v = float(np.median(vv[y + ys, x + xs]))
        med_a = float(np.median(aa[y + ys, x + xs]))
        med_b = float(np.median(bb_l[y + ys, x + xs]))
        if med_s < 175.0 or med_v < 185.0 or med_a < 142.0 or med_b < 168.0:
            continue
        score = (med_a - 128.0) * med_s * min(float(area), 240.0)
        cands.append((score, x + float(xs.mean()), y + float(ys.mean())))

    if not cands or len(cands) > 3:
        return None
    cands.sort(key=lambda item: item[0], reverse=True)
    _, cx, cy = cands[0]
    return (float(cx), float(cy))


def _crop_viewport_gray(bgr: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    if bgr is None or getattr(bgr, "ndim", 0) < 2:
        return None
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return None
    x0, y0, x1, y1 = _scale_roi(MAP_VIEWPORT_ROI, w, h)
    crop = bgr[y0:y1, x0:x1]
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return (gray, 1280.0 / float(w), 720.0 / float(h))


def _estimate_avatar_diff_shift(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    sx: float,
    sy: float,
) -> tuple[float, float] | None:
    """地图滚到边缘或固定全岛镜头不再平移时，检测紧凑 3D 小人连通块（55..4500px）的前后质心位移。"""
    diff = cv2.absdiff(ref_gray, curr_gray)
    binary = (diff > 28).astype(np.uint8) * 255
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    blobs: list[tuple[int, float, float, int, int, int, int]] = []
    for idx in range(1, n_cc):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if not (55 <= area <= 4500):
            continue
        if bw < 5 or bh < 5 or bw > 110 or bh > 110:
            continue
        if (area / float(bw * bh)) < 0.22:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        blobs.append((area, float(centroids[idx, 0]), float(centroids[idx, 1]), x, y, bw, bh))
    # 排除大片水波/动态噪点，仅在恰好存在 2 个主紧凑小人块（旧位/新位）时估计位移。
    if len(blobs) != 2:
        return None
    blobs.sort(key=lambda b: b[0], reverse=True)
    _, cx0, cy0, x0, y0, w0, h0 = blobs[0]
    _, cx1, cy1, x1, y1, w1, h1 = blobs[1]
    dist = math.hypot(cx1 - cx0, cy1 - cy0)
    if not (6.0 <= dist <= 180.0):
        return None

    gh, gw = ref_gray.shape[:2]

    def _contrast(img: np.ndarray, x: int, y: int, bw: int, bh: int) -> float:
        px0, py0 = max(0, x - 6), max(0, y - 6)
        px1, py1 = min(gw, x + bw + 6), min(gh, y + bh + 6)
        outer = img[py0:py1, px0:px1]
        inner = img[y : y + bh, x : x + bw]
        if outer.size == 0 or inner.size == 0:
            return 0.0
        border_mask = np.ones(outer.shape, dtype=bool)
        border_mask[y - py0 : y - py0 + bh, x - px0 : x - px0 + bw] = False
        bg_samples = outer[border_mask] if np.any(border_mask) else outer
        bg_med = float(np.median(bg_samples))
        return float(np.mean(np.abs(inner.astype(np.float32) - bg_med)))

    # 相对周边背景反差更强的一帧持有小人本体（另一帧为露出的平坦底图）。
    s0_curr = _contrast(curr_gray, x0, y0, w0, h0) - _contrast(ref_gray, x0, y0, w0, h0)
    s1_curr = _contrast(curr_gray, x1, y1, w1, h1) - _contrast(ref_gray, x1, y1, w1, h1)
    if abs(s1_curr - s0_curr) < 1.5:
        return None
    if s1_curr > s0_curr:
        return ((cx1 - cx0) * sx, (cy1 - cy0) * sy)
    return ((cx0 - cx1) * sx, (cy0 - cy1) * sy)


def estimate_map_translation(
    ref_bgr: np.ndarray,
    curr_bgr: np.ndarray,
) -> tuple[bool, float, float, float]:
    """配准两帧固定正北 `M` 地图主视口，返回 `(ok, player_dx, player_dy, confidence)`。

    - 坐标系归一化到 1280×720 像素：`player_dx > 0` 表示玩家向东（背景向左平移），
      `player_dy > 0` 表示玩家向南（背景向上平移）。
    - 主路：ORB + RANSAC 4-DOF 相似变换（约束 `|angle| <= 4°`, `0.94 <= scale <= 1.06`）。
    - 回退：Hann 窗 `cv2.phaseCorrelate`（要求响应 `>= 0.22`）。
    - 边缘静止补充：背景位移 `< 2.5px` 时检查对齐后紧凑 3D 小人连通块（`>= 180px`）差分位移。
    """
    ref_pack = _crop_viewport_gray(ref_bgr)
    curr_pack = _crop_viewport_gray(curr_bgr)
    if ref_pack is None or curr_pack is None:
        return (False, 0.0, 0.0, 0.0)
    ref_g, sx, sy = ref_pack
    curr_g, _, _ = curr_pack
    if ref_g.shape != curr_g.shape:
        curr_g = cv2.resize(curr_g, (ref_g.shape[1], ref_g.shape[0]), interpolation=cv2.INTER_AREA)

    gh, gw = ref_g.shape[:2]
    ok, bg_dx, bg_dy, conf = _estimate_raw_bg_shift(ref_g, curr_g)
    if not ok:
        return (False, 0.0, 0.0, 0.0)

    # 背景向左移 `bg_dx < 0` => 玩家向东移 `player_dx = -bg_dx > 0`。
    player_dx = -bg_dx * sx
    player_dy = -bg_dy * sy

    # 3. 若背景几乎零平移（全岛固定镜头或滚到边缘不再居中），检测对齐后的紧凑 3D 小人位移；
    # 若未成对检出小人位移，仅当去边内最大差分块 <= 45px（确无移动变化）才返回 (True, 0, 0)，
    # 否则返回 (False, 0, 0, 0)（宁缺毋滥，绝不把长距离行走误报为原地 (0, 0) 触发假乒乓）。
    if math.hypot(player_dx, player_dy) < 2.5:
        if math.hypot(bg_dx, bg_dy) >= 0.35:
            shift_mat = np.float32([[1.0, 0.0, bg_dx], [0.0, 1.0, bg_dy]])
            aligned_ref = cv2.warpAffine(ref_g, shift_mat, (gw, gh), borderMode=cv2.BORDER_REPLICATE)
        else:
            aligned_ref = ref_g
        av_shift = _estimate_avatar_diff_shift(aligned_ref, curr_g, sx, sy)
        if av_shift is not None:
            player_dx, player_dy = av_shift
        else:
            if _max_interior_diff_blob_area(aligned_ref, curr_g) > 45:
                return (False, 0.0, 0.0, 0.0)
            player_dx, player_dy = 0.0, 0.0

    return (True, float(player_dx), float(player_dy), float(conf))


@dataclass
class MapPositionTracker:
    """基于 `M` 地图固定正北配准的玩家相对坐标、死胡同记忆与乒乓检测器。"""

    min_interval_s: float = 8.5
    dead_end_ttl_s: float = 240.0
    star_sea_cooldown_s: float = 60.0
    ref_frame: np.ndarray | None = None
    last_frame: np.ndarray | None = None
    last_xy: tuple[float, float] | None = None
    last_probe_at: float = -1e9
    dead_ends: list[tuple[float, float, str, float]] = field(default_factory=list)
    last_turn_xy: tuple[float, float] | None = None
    disabled_star_sea: bool = False
    disabled_until: float = 0.0
    player_name: str | None = None
    player_name_probed: bool = False
    prefer_south_coast: bool = True
    last_coast_info: MapCoastInfo | None = None
    visited_west_end: bool = False
    visited_east_end: bool = False
    _coord_mode: str = ""  # "name" | "arrow" | "translation"

    def _compensate_bg_shift(
        self,
        map_frame: np.ndarray,
        abs_x: float,
        abs_y: float,
    ) -> tuple[float, float]:
        """将当前帧 1280×720 绝对像素坐标按相对 `ref_frame` 的背景平移补偿到同一坐标系。"""
        if self.ref_frame is not None:
            rp = _crop_viewport_gray(self.ref_frame)
            cp = _crop_viewport_gray(map_frame)
            if rp is not None and cp is not None:
                rg, rsx, rsy = rp
                cg, _, _ = cp
                if rg.shape != cg.shape:
                    cg = cv2.resize(cg, (rg.shape[1], rg.shape[0]), interpolation=cv2.INTER_AREA)
                ok_bg, bg_dx, bg_dy, _ = _estimate_raw_bg_shift(rg, cg)
                if ok_bg:
                    abs_x -= bg_dx * rsx
                    abs_y -= bg_dy * rsy
        return (float(abs_x), float(abs_y))

    def _find_player_name_raw(
        self,
        runtime,
        map_frame: np.ndarray,
        *,
        coast_info: MapCoastInfo | None = None,
    ) -> tuple[float, float] | None:
        """在 `M` 地图全宽 OCR 视口内查找缓存的玩家昵称（长度 >= 2），返回未做背景补偿的 1280×720 坐标。"""
        target = (self.player_name or "").strip()
        if len(target) < 2 or map_frame is None or getattr(map_frame, "size", 0) == 0:
            return None
        h, w = map_frame.shape[:2]
        sx = 1280.0 / float(max(1, w))
        sy = 720.0 / float(max(1, h))

        ci = coast_info
        if ci is None:
            try:
                ci = analyze_south_coast_map(map_frame)
            except Exception:
                ci = None
        south_visible = bool(ci is not None and ci.is_south_coast_visible)

        def _accept_hit(hit_obj) -> tuple[float, float] | None:
            pt = _ocr_hit_center(hit_obj)
            if pt is None:
                return None
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            # 与 _discover_player_name_on_map 对齐：屏蔽左上星球名、左下友邻胶囊（(26, 533)）与左侧固定图标栏（(26, 145)/(25, 125)）。
            if (cx < 240.0 and cy < 68.0) or (cx < 490.0 and cy > 480.0) or (cx < 58.0 and cy >= 112.0):
                return None
            # 未滑出南海岸时额外屏蔽左侧栏全高，滑图后完整保留真西尽头 (18, 91)/(39, 92)/(81, 91)。
            if (not south_visible) and cx < 58.0:
                return None
            return (cx, cy)

        # 优先使用 runtime.ocr 遍历全部候选，避免 find_text 命中首个被 UI 屏蔽的误词后漏掉真昵称。
        target_compact = "".join(target.split())
        ocr_fn = getattr(runtime, "ocr", None)
        ocr_hits = None
        if callable(ocr_fn):
            try:
                ocr_hits = ocr_fn(roi=MAP_OCR_ROI, frame=map_frame) or ()
            except Exception:
                ocr_hits = None
        if ocr_hits:
            saw_geom = False
            for hit in ocr_hits:
                if _ocr_hit_center(hit) is not None:
                    saw_geom = True
                raw_txt = str(getattr(hit, "text", "") or "")
                compact_txt = "".join(raw_txt.split())
                if target in raw_txt or (target_compact and target_compact in compact_txt):
                    pt_ok = _accept_hit(hit)
                    if pt_ok is not None:
                        return pt_ok
            if saw_geom:
                return None

        find_fn = getattr(runtime, "find_text", None)
        if not callable(find_fn):
            return None
        try:
            hit = find_fn(self.player_name, roi=MAP_OCR_ROI, frame=map_frame)
        except Exception:
            return None
        return _accept_hit(hit)

    def _discover_player_name_on_map(
        self,
        runtime,
        map_frame: np.ndarray,
        *,
        coast_info: MapCoastInfo | None,
        arrow_xy: tuple[float, float] | None,
    ) -> tuple[str, tuple[float, float]] | None:
        """当 `player_name` 未缓存时，直接在 `M` 地图全宽视口 `(0,55,1280,500)` 做 OCR 发现玩家昵称。

        剔除固定 UI 词与纯数字/符号，优先匹配靠近橙色朝向箭头或南海岸黄沙带的 2..10 字短标签；
        严禁调用方将返回昵称原文写入任何日志。
        """
        ocr_fn = getattr(runtime, "ocr", None)
        if not callable(ocr_fn) or map_frame is None or getattr(map_frame, "size", 0) == 0:
            return None
        try:
            hits = ocr_fn(roi=MAP_OCR_ROI, frame=map_frame) or ()
        except Exception:
            return None
        h, w = map_frame.shape[:2]
        sx = 1280.0 / float(max(1, w))
        sy = 720.0 / float(max(1, h))
        cands: list[tuple[str, float, float]] = []
        for hit in hits:
            raw = "".join(str(getattr(hit, "text", "") or "").split())
            token = raw.strip("[]()【】<>《》·•:：,，.。!！?？-_+/\\|")
            if not (2 <= len(token) <= 10):
                continue
            if token.isdigit() or not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in token):
                continue
            low = token.lower()
            if (
                any(ex.lower() in low for ex in _MAP_UI_EXCLUDE_TOKENS)
                or any(ex.lower() in low for ex in _OVERHEAD_EXCLUDE_TOKENS)
                or any(ex in token for ex in _MAP_LANDMARK_EXCLUDE_TOKENS)
            ):
                continue
            pt = _ocr_hit_center(hit)
            if pt is None:
                continue
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            # 排除左上星球名（实测 y=31..49 / <68，保留 3× 上滑后真实西尽头玩家昵称 (81, 91)）、左下友邻胶囊与左侧固定缩放/图例栏。
            if (cx < 240.0 and cy < 68.0) or (cx < 490.0 and cy > 480.0) or (cx < 58.0 and cy >= 112.0):
                continue
            cands.append((token, cx, cy))
        if not cands:
            return None
        if arrow_xy is not None:
            near_arr = [c for c in cands if math.hypot(c[1] - arrow_xy[0], c[2] - arrow_xy[1]) <= 125.0]
            if near_arr:
                best = min(near_arr, key=lambda c: math.hypot(c[1] - arrow_xy[0], c[2] - arrow_xy[1]))
                return (best[0], (best[1], best[2]))
        if coast_info is not None and coast_info.is_south_coast_visible and coast_info.x_west is not None and coast_info.x_east is not None:
            # 覆盖 3× 上滑后真实北分界线与东西尽头昵称（y=91/92，如 (81,91) / (1170,91)）。
            near_sand = [
                c for c in cands
                if (coast_info.x_west - 45.0) <= c[1] <= (coast_info.x_east + 45.0) and 70.0 <= c[2] <= 470.0
            ]
            if len(near_sand) == 1:
                b = near_sand[0]
                return (b[0], (b[1], b[2]))
        # prefer_south_coast=True 且尚未滑到南海岸且无箭头时禁止裸单候选兜底，防误缓存内陆固定地标。
        if len(cands) == 1 and (
            arrow_xy is not None
            or (not self.prefer_south_coast)
            or (coast_info is not None and coast_info.is_south_coast_visible)
        ):
            b = cands[0]
            return (b[0], (b[1], b[2]))
        return None

    def _locate_by_player_name(self, runtime, map_frame: np.ndarray) -> tuple[float, float] | None:
        """在 `M` 地图主视口内 OCR 定位缓存的玩家昵称，并补偿相对 `ref_frame` 的背景平移。"""
        raw = self._find_player_name_raw(runtime, map_frame)
        if raw is None:
            return None
        return self._compensate_bg_shift(map_frame, raw[0], raw[1])

    def check_star_sea(self, frame: np.ndarray | None) -> bool:
        """检查当前画面是否位于星海航行岛；命中则标记自动降级跳过 `M` 地图探测。"""
        if is_star_sea_island(frame):
            self.disabled_star_sea = True
        return self.disabled_star_sea

    def update_from_map_frame(
        self,
        map_frame: np.ndarray,
        *,
        now: float,
    ) -> tuple[bool, tuple[float, float] | None]:
        """根据已采集的 `M` 地图帧更新相对坐标（先增量、高置信时用全局锚定消除漂移）。"""
        self.last_probe_at = now
        if self.ref_frame is None or self.last_xy is None:
            self.ref_frame = map_frame.copy()
            self.last_frame = map_frame.copy()
            self.last_xy = (0.0, 0.0)
            return (True, self.last_xy)

        inc_ok = False
        inc_xy = self.last_xy
        if self.last_frame is not None:
            ok_i, dx_i, dy_i, _ = estimate_map_translation(self.last_frame, map_frame)
            if ok_i:
                inc_ok = True
                inc_xy = (self.last_xy[0] + dx_i, self.last_xy[1] + dy_i)

        ok_g, gx, gy, conf_g = estimate_map_translation(self.ref_frame, map_frame)
        if ok_g and math.hypot(gx, gy) <= 320.0:
            if (not inc_ok) or (conf_g >= 0.40 and math.hypot(gx - inc_xy[0], gy - inc_xy[1]) <= 35.0):
                self.last_xy = (gx, gy)
                self.last_frame = map_frame.copy()
                return (True, self.last_xy)

        if inc_ok:
            self.last_xy = inc_xy
            self.last_frame = map_frame.copy()
            return (True, self.last_xy)

        self.last_frame = map_frame.copy()
        return (False, self.last_xy)

    def probe(
        self,
        runtime,
        adapter,
        *,
        now: float,
        force: bool = False,
    ) -> tuple[bool, tuple[float, float] | None]:
        """按节流停步打开 `M` 地图采帧配准，并在 `finally` 中必定关闭地图恢复主画面。"""
        if self.disabled_star_sea or now < self.disabled_until or runtime.stopped:
            return (False, self.last_xy)
        if (not force) and (now - self.last_probe_at) < self.min_interval_s:
            return (False, self.last_xy)

        from navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open
        from navigation.models import GameWindowClosed
        from river_vision import is_map_overlay_frame

        def _map_visible(img: np.ndarray) -> bool:
            if _is_map_open(runtime, img):
                return True
            try:
                return bool(is_map_overlay_frame(img))
            except Exception:
                return False

        adapter.release()
        need_close = False
        try:
            pre_frame = runtime.capture()
            if is_star_sea_island(pre_frame):
                self.disabled_star_sea = True
                self.last_probe_at = now
                runtime.log("检测到右上角「回家」按钮（星海航行岛），自动降级跳过 M 地图定位。", detail=True)
                return (False, self.last_xy)

            map_frame = pre_frame
            # 打开前若疑似已在地图界面，必须经 OCR 明确确认后才置 need_close，避免极端主画面帧误按 M。
            if _is_map_open(runtime, pre_frame):
                need_close = True
            else:
                if not self.player_name_probed:
                    self.player_name_probed = True
                    self.player_name = _extract_overhead_player_name(runtime, pre_frame)
                    if self.player_name:
                        runtime.log(f"已缓存角色头顶昵称用于 M 地图绝对定位（长度 {len(self.player_name)}）。", detail=True)
                # 3D 大地图拉远动画实测约 0.9s~1.2s，轮询最长 1.72s 并结合底栏像素秒检，
                # 避免动画未完提前判失败导致地图滞留屏幕、光标解锁。
                runtime.press_key(VK_M, post_delay=0.60)
                if runtime.stopped:
                    return (False, self.last_xy)
                map_frame = runtime.capture()
                is_open = _map_visible(map_frame)
                for _ in range(4):
                    if is_open or runtime.stopped:
                        break
                    runtime.sleep(0.28)
                    if runtime.stopped:
                        return (False, self.last_xy)
                    map_frame = runtime.capture()
                    is_open = _map_visible(map_frame)
                if not is_open:
                    self.last_probe_at = now
                    self.disabled_until = now + self.star_sea_cooldown_s
                    runtime.log("M 地图未能打开，已暂停地图定位 60s（纯视觉兜底继续运行）。", detail=True)
                    return (False, self.last_xy)
                # 等 3D 视口缩放/镜头完全落稳再采帧配准，并对纯像素命中做 OCR 复核。
                pre_has_bar = bool(is_map_overlay_frame(pre_frame))
                runtime.sleep(0.20)
                if not runtime.stopped:
                    settled = runtime.capture()
                    if _map_visible(settled):
                        map_frame = settled
                ocr_open = _is_map_open(runtime, map_frame)
                if not ocr_open and not runtime.stopped and not pre_has_bar and bool(is_map_overlay_frame(map_frame)):
                    # 若按 M 后新出现了严格纯灰底栏但文字淡入稍慢，再复查一次 OCR；
                    # 若仍未出字也置 need_close 仅走 VK_M 尝试退图（绝不点 1222,40）。
                    runtime.sleep(0.28)
                    if not runtime.stopped:
                        retry_f = runtime.capture()
                        if _map_visible(retry_f):
                            map_frame = retry_f
                        ocr_open = _is_map_open(runtime, map_frame)
                    if not ocr_open and bool(is_map_overlay_frame(map_frame)):
                        need_close = True
                        self.last_probe_at = now
                        self.disabled_until = now + self.star_sea_cooldown_s
                        runtime.log("M 地图底栏出现但 OCR 未复核，按 M 退图并暂停地图定位 60s。", detail=True)
                        return (False, self.last_xy)
                if not ocr_open:
                    self.last_probe_at = now
                    self.disabled_until = now + self.star_sea_cooldown_s
                    runtime.log("M 地图底栏未通过 OCR 复核，已暂停地图定位 60s（避免误关主画面）。", detail=True)
                    return (False, self.last_xy)
                need_close = True

            orig_map_frame = map_frame

            def _scan_map_frame(fr: np.ndarray) -> tuple[MapCoastInfo, tuple[float, float] | None, tuple[float, float] | None, str | None]:
                ci = analyze_south_coast_map(fr)
                n_raw = self._find_player_name_raw(runtime, fr, coast_info=ci)
                a_raw = detect_map_player_arrow(fr)
                disc_name: str | None = None
                if n_raw is None and (not self.player_name or len(self.player_name.strip()) < 2):
                    disc = self._discover_player_name_on_map(runtime, fr, coast_info=ci, arrow_xy=a_raw)
                    if disc is not None:
                        disc_name, n_raw = disc
                return (ci, n_raw, a_raw, disc_name)

            coast_info, name_raw, arrow_raw, discovered_name = _scan_map_frame(map_frame)

            # 海岸巡逻默认下拉南海岸：若尚未同时看到南海岸且检出玩家，最多连续上滑 3 次
            # `swipe(640, 480, 640, 110, duration_ms=340, post_delay=0.30)`；单次后视口 MAD < 1.5 立即停止防空滑。
            if self.prefer_south_coast and not runtime.stopped:
                swipe_fn = getattr(runtime, "swipe", None)
                if callable(swipe_fn):
                    prev_sw = map_frame
                    for _ in range(3):
                        has_player = (name_raw is not None) or (arrow_raw is not None)
                        has_map_palette = (coast_info.sea_south_px >= 2000) or (coast_info.sand_px >= 10_000)
                        if has_player and (coast_info.is_south_coast_visible or not has_map_palette):
                            break
                        swipe_fn(640, 480, 640, 110, duration_ms=340, post_delay=0.30)
                        if runtime.stopped:
                            break
                        cand_f = runtime.capture()
                        if not _map_visible(cand_f):
                            break
                        rp_p = _crop_viewport_gray(prev_sw)
                        rp_c = _crop_viewport_gray(cand_f)
                        mad = 99.0
                        if rp_p is not None and rp_c is not None and rp_p[0].shape == rp_c[0].shape:
                            mad = float(np.mean(cv2.absdiff(rp_p[0], rp_c[0])))
                        s_ci, s_name, s_arrow, s_disc = _scan_map_frame(cand_f)
                        prev_sw = cand_f
                        s_has_player = (s_name is not None) or (s_arrow is not None)
                        if s_has_player or (s_ci.is_south_coast_visible and not has_player):
                            map_frame = cand_f
                            coast_info = s_ci
                            name_raw = s_name
                            arrow_raw = s_arrow
                            discovered_name = s_disc
                        if s_ci.is_south_coast_visible and s_has_player:
                            break
                        if mad < 1.5:
                            break

            if (
                discovered_name
                and (not self.player_name or len(self.player_name.strip()) < 2)
                and (arrow_raw is not None or (not self.prefer_south_coast) or coast_info.is_south_coast_visible)
            ):
                self.player_name = discovered_name
                self.player_name_probed = True
                runtime.log(f"已从 M 地图直接 OCR 缓存玩家昵称（长度 {len(discovered_name)}）。", detail=True)

            def _record_coast_and_log(mode_tag: str, raw_pt: tuple[float, float], out_pt: tuple[float, float]) -> None:
                coast_pt = (
                    (float(raw_pt[0]), float(raw_pt[1]) + MAP_NAME_TO_FEET_DY)
                    if mode_tag == "name"
                    else raw_pt
                )
                ci_full = analyze_south_coast_map(map_frame, player_xy=coast_pt)
                self.last_coast_info = ci_full
                if ci_full.near_west_end and not ci_full.is_near_pier:
                    self.visited_west_end = True
                if ci_full.near_east_end and not ci_full.is_near_pier:
                    self.visited_east_end = True
                if ci_full.is_south_coast_visible and ci_full.t_beach is not None and ci_full.dx_west is not None and ci_full.dx_east is not None:
                    end_tag = ""
                    if ci_full.is_near_pier:
                        end_tag = "（位于木栈桥区域，非尽头）"
                    elif ci_full.near_west_end:
                        end_tag = "（地图确认已达西尽头）"
                    elif ci_full.near_east_end:
                        end_tag = "（地图确认已达东尽头）"
                    runtime.log(
                        f"M 地图 OCR 定位(mode={mode_tag}): ({out_pt[0]:.0f},{out_pt[1]:.0f})px"
                        f" | 滩位 t={ci_full.t_beach:.2f} | 距西端 {ci_full.dx_west:.0f} / 东端 {ci_full.dx_east:.0f}{end_tag}",
                        detail=True,
                    )
                else:
                    runtime.log(f"M 地图定位成功(mode={mode_tag}): ({out_pt[0]:.0f}, {out_pt[1]:.0f})px。", detail=True)

            # 定位优先级：① 玩家头顶/地图昵称 OCR -> ② 亮橙三角朝向箭头 -> ③ 背景/小人差分配准。
            if name_raw is not None:
                self.last_probe_at = now
                if self.ref_frame is None or self._coord_mode != "name":
                    if self._coord_mode in ("translation", "arrow"):
                        self.dead_ends.clear()
                        self.last_turn_xy = None
                    self.ref_frame = map_frame.copy()
                    name_xy = name_raw
                else:
                    name_xy = self._compensate_bg_shift(map_frame, name_raw[0], name_raw[1])
                self._coord_mode = "name"
                self.last_frame = map_frame.copy()
                self.last_xy = name_xy
                _record_coast_and_log("name", name_raw, name_xy)
                return (True, name_xy)

            if arrow_raw is not None and self._coord_mode != "name":
                self.last_probe_at = now
                if self.ref_frame is None or self._coord_mode != "arrow":
                    if self._coord_mode == "translation":
                        self.dead_ends.clear()
                        self.last_turn_xy = None
                    self.ref_frame = map_frame.copy()
                    arrow_xy = arrow_raw
                else:
                    arrow_xy = self._compensate_bg_shift(map_frame, arrow_raw[0], arrow_raw[1])
                self._coord_mode = "arrow"
                self.last_frame = map_frame.copy()
                self.last_xy = arrow_xy
                _record_coast_and_log("arrow", arrow_raw, arrow_xy)
                return (True, arrow_xy)

            self.last_coast_info = coast_info
            if self._coord_mode in ("name", "arrow"):
                # 已建立绝对像素坐标系但本次漏检：不混用相对 (0,0) 平移系，安全返回未定位。
                self.last_probe_at = now
                self.last_frame = map_frame.copy()
                return (False, self.last_xy)

            self._coord_mode = "translation"
            ok, xy = self.update_from_map_frame(orig_map_frame, now=now)
            if ok and xy is not None:
                runtime.log(f"M 地图定位成功(mode=translation): ({xy[0]:+.0f}, {xy[1]:+.0f})px。", detail=True)
            return (ok, xy)
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception as err:
            self.last_probe_at = now
            self.disabled_until = now + self.star_sea_cooldown_s
            runtime.log(f"M 地图定位探测异常已安全降级（{err}）。", detail=True)
            return (False, self.last_xy)
        finally:
            if need_close and not runtime.stopped:
                try:
                    # 优先按 VK_M 关闭地图，杜绝误点仅差 5px 的主画面右上角 E 背包 (1227, 39)。
                    runtime.press_key(VK_M, post_delay=0.38)
                    chk = runtime.capture() if not runtime.stopped else None
                    if chk is not None and _map_visible(chk):
                        for _ in range(2):
                            if runtime.stopped:
                                break
                            # 仅当 OCR 明确确认仍在地图界面时，才点击 MAP_CLOSE_PT=(1222, 40)。
                            if not _is_map_open(runtime, chk):
                                break
                            runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
                            if runtime.stopped:
                                break
                            chk = runtime.capture()
                            if not _map_visible(chk):
                                break
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass

    def _prune_dead_ends(self, now: float) -> None:
        cutoff = now - self.dead_end_ttl_s
        self.dead_ends = [entry for entry in self.dead_ends if entry[3] >= cutoff]

    def record_dead_end(
        self,
        xy: tuple[float, float] | None,
        ocean_side: str,
        *,
        now: float,
    ) -> None:
        """记录指定 `ocean_side` 巡逻方向抵达的海岸尽头地图坐标（自动清理过期项）。"""
        if xy is None:
            return
        self._prune_dead_ends(now)
        self.dead_ends.append((float(xy[0]), float(xy[1]), str(ocean_side), float(now)))

    def is_near_dead_end(
        self,
        xy: tuple[float, float] | None,
        ocean_side: str,
        *,
        radius_px: float = 28.0,
        now: float | None = None,
    ) -> bool:
        """判断当前地图坐标是否落入同侧 `ocean_side` 的已知死胡同半径内。"""
        if xy is None:
            return False
        if now is not None:
            self._prune_dead_ends(now)
        cx, cy = float(xy[0]), float(xy[1])
        r2 = float(radius_px) ** 2
        for dx, dy, side, _ in self.dead_ends:
            if side == ocean_side and ((cx - dx) ** 2 + (cy - dy) ** 2) <= r2:
                return True
        return False

    @staticmethod
    def is_stalled_since(
        anchor_xy: tuple[float, float] | None,
        curr_xy: tuple[float, float] | None,
        *,
        min_move_px: float = 16.0,
    ) -> bool:
        """判断当前地图坐标相对绕障前锚点位移是否不足 `min_move_px`。"""
        if anchor_xy is None or curr_xy is None:
            return False
        return math.hypot(curr_xy[0] - anchor_xy[0], curr_xy[1] - anchor_xy[1]) < float(min_move_px)

    def is_ping_pong_turn(
        self,
        curr_xy: tuple[float, float] | None,
        *,
        radius_px: float = 45.0,
    ) -> bool:
        """判断当前掉头点与上一次掉头点在地图上是否相距 `< radius_px`（双礁石凹湾乒乓）。"""
        if curr_xy is None or self.last_turn_xy is None:
            return False
        return math.hypot(curr_xy[0] - self.last_turn_xy[0], curr_xy[1] - self.last_turn_xy[1]) < float(radius_px)

    def record_turn(self, curr_xy: tuple[float, float] | None) -> None:
        """更新最近一次真正掉头的地图坐标。"""
        if curr_xy is not None:
            self.last_turn_xy = (float(curr_xy[0]), float(curr_xy[1]))

    def probe_key_moment(
        self,
        runtime,
        adapter,
        *,
        now: float,
        pano_cache: "SouthCoastPanoramaCache | None" = None,
        target_t: float | None = None,
        reason: str = "",
        build_pano_if_missing: bool = True,
    ) -> tuple[bool, float | None, tuple[float, float] | None]:
        """关键时刻低开销开图定位：优先匹配本地南海岸全景缓存，玩家离屏时最多执行 1 次定向拖拽。

        返回 ``(ok, t_beach, last_xy)``；``finally`` 中必定按先 ``VK_M`` 后 OCR 复核关闭按钮的安全路径退图。
        """
        if self.disabled_star_sea or now < self.disabled_until or runtime.stopped:
            return (False, None, self.last_xy)

        from navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open
        from navigation.models import GameWindowClosed
        from river_vision import is_map_overlay_frame

        def _map_visible(img: np.ndarray) -> bool:
            if _is_map_open(runtime, img):
                return True
            try:
                return bool(is_map_overlay_frame(img))
            except Exception:
                return False

        cache = pano_cache if pano_cache is not None else getattr(self, "_pano_cache", None)
        if cache is None:
            cache = SouthCoastPanoramaCache()
            cache.load()
            self._pano_cache = cache

        adapter.release()
        need_close = False
        try:
            pre_frame = runtime.capture()
            if is_star_sea_island(pre_frame):
                self.disabled_star_sea = True
                self.last_probe_at = now
                return (False, None, self.last_xy)

            map_frame = pre_frame
            if _is_map_open(runtime, pre_frame):
                need_close = True
            else:
                if not self.player_name_probed:
                    self.player_name_probed = True
                    self.player_name = _extract_overhead_player_name(runtime, pre_frame)
                runtime.press_key(VK_M, post_delay=0.60)
                if runtime.stopped:
                    return (False, None, self.last_xy)
                map_frame = runtime.capture()
                is_open = _map_visible(map_frame)
                for _ in range(4):
                    if is_open or runtime.stopped:
                        break
                    runtime.sleep(0.28)
                    if runtime.stopped:
                        return (False, None, self.last_xy)
                    map_frame = runtime.capture()
                    is_open = _map_visible(map_frame)
                if not is_open:
                    self.last_probe_at = now
                    self.disabled_until = now + self.star_sea_cooldown_s
                    return (False, None, self.last_xy)
                runtime.sleep(0.20)
                if not runtime.stopped:
                    settled = runtime.capture()
                    if _map_visible(settled):
                        map_frame = settled
                if not _is_map_open(runtime, map_frame):
                    if bool(is_map_overlay_frame(map_frame)):
                        need_close = True
                    self.last_probe_at = now
                    self.disabled_until = now + self.star_sea_cooldown_s
                    return (False, None, self.last_xy)
                need_close = True

            # M 地图以固定默认中心打开：若本地尚无南海岸全景缓存，一次性拖扫拼接并落盘。
            if build_pano_if_missing and (not cache.ready) and not runtime.stopped:
                cache.build_from_open_map(runtime, map_frame, is_map_visible_fn=_map_visible)
                if not runtime.stopped:
                    latest = runtime.capture()
                    if _map_visible(latest):
                        map_frame = latest

            def _eval_frame(fr: np.ndarray) -> tuple[MapCoastInfo, tuple[float, float] | None, str | None, float | None, float | None]:
                ci = analyze_south_coast_map(fr)
                n_raw = self._find_player_name_raw(runtime, fr, coast_info=ci)
                a_raw = detect_map_player_arrow(fr)
                mode: str | None = None
                pt_raw: tuple[float, float] | None = None
                if n_raw is None and (not self.player_name or len(self.player_name.strip()) < 2):
                    disc = self._discover_player_name_on_map(runtime, fr, coast_info=ci, arrow_xy=a_raw)
                    if disc is not None:
                        self.player_name, n_raw = disc
                        self.player_name_probed = True
                if n_raw is not None:
                    mode, pt_raw = "name", n_raw
                elif a_raw is not None:
                    mode, pt_raw = "arrow", a_raw

                vp_x: float | None = None
                t_val: float | None = None
                if cache.ready:
                    m_ok, mx, _my, _conf = cache.match_viewport(fr)
                    if m_ok:
                        vp_x = mx
                        if pt_raw is not None:
                            t_val = cache.frame_x_to_t(pt_raw[0], mx)
                if pt_raw is not None:
                    feet_pt = (
                        (pt_raw[0], pt_raw[1] + MAP_NAME_TO_FEET_DY) if mode == "name" else pt_raw
                    )
                    ci = analyze_south_coast_map(fr, player_xy=feet_pt)
                    if t_val is None and ci.is_south_coast_visible and ci.t_beach is not None:
                        t_val = float(ci.t_beach)
                return (ci, pt_raw, mode, vp_x, t_val)

            ci, pt_raw, mode, vp_x, t_val = _eval_frame(map_frame)

            # 单帧未命中玩家或未下移到南海岸：最多执行 1 次定向拖拽。
            swipe_fn = getattr(runtime, "swipe", None)
            if pt_raw is None and callable(swipe_fn) and not runtime.stopped:
                drag_coords: tuple[int, int, int, int] | None = None
                off_side = cache.detect_offscreen_player_side(runtime, map_frame, player_name=self.player_name)
                if off_side == "west":
                    drag_coords = (260, 290, 980, 290)
                elif off_side == "east":
                    drag_coords = (980, 290, 260, 290)
                elif cache.ready and vp_x is not None and target_t is not None:
                    drag_coords = cache.suggested_single_drag_for_t(vp_x, target_t)
                elif not ci.is_south_coast_visible:
                    drag_coords = (640, 480, 640, 110)
                if drag_coords is not None:
                    x1, y1, x2, y2 = drag_coords
                    swipe_fn(x1, y1, x2, y2, duration_ms=340, post_delay=0.30)
                    if not runtime.stopped:
                        after_f = runtime.capture()
                        if _map_visible(after_f):
                            ci2, pt2, mode2, _vp2, t2 = _eval_frame(after_f)
                            if pt2 is not None or (t2 is not None and t_val is None):
                                map_frame, ci, pt_raw, mode, t_val = after_f, ci2, pt2, mode2, t2

            self.last_probe_at = now
            self.last_coast_info = ci
            self.last_frame = map_frame.copy()
            if pt_raw is not None:
                if self.ref_frame is None or self._coord_mode != (mode or "name"):
                    self.ref_frame = map_frame.copy()
                    out_xy = pt_raw
                else:
                    out_xy = self._compensate_bg_shift(map_frame, pt_raw[0], pt_raw[1])
                self._coord_mode = mode or "name"
                self.last_xy = out_xy
                if ci.near_west_end and not ci.is_near_pier:
                    self.visited_west_end = True
                if ci.near_east_end and not ci.is_near_pier:
                    self.visited_east_end = True
                tag = f"[{reason}]" if reason else ""
                if t_val is not None:
                    runtime.log(
                        f"M 地图关键点定位{tag}(mode={mode}): 滩位 t={t_val:.2f} | ({out_xy[0]:.0f},{out_xy[1]:.0f})px。",
                        detail=True,
                    )
                return (True, t_val, out_xy)
            return (False, t_val, self.last_xy)
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception as err:
            self.last_probe_at = now
            self.disabled_until = now + self.star_sea_cooldown_s
            runtime.log(f"M 地图关键点定位异常已降级（{err}）。", detail=True)
            return (False, None, self.last_xy)
        finally:
            if need_close and not runtime.stopped:
                try:
                    runtime.press_key(VK_M, post_delay=0.38)
                    chk = runtime.capture() if not runtime.stopped else None
                    if chk is not None and _map_visible(chk):
                        for _ in range(2):
                            if runtime.stopped or (not _is_map_open(runtime, chk)):
                                break
                            runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
                            if runtime.stopped:
                                break
                            chk = runtime.capture()
                            if not _map_visible(chk):
                                break
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass


def _default_pano_cache_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "cache"


def _detect_pano_coast_bounds(pano_bgr: np.ndarray) -> tuple[float, float, float | None]:
    """从拼接后的南海岸全景图中估算沙滩西端、东端及木栈桥中心 X 坐标。"""
    ph, pw = pano_bgr.shape[:2]
    if ph <= 0 or pw <= 0:
        return (0.0, 1.0, None)
    hsv = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 覆盖晴天/黄昏暖黄沙滩（H∈[10,36], S>=70, V>=125）与冷夜蓝灰沙滩（高亮度低绿）
    sand = (hh >= 10) & (hh <= 38) & (ss >= 65) & (vv >= 120)
    col_counts = np.sum(sand, axis=0)
    min_col = max(3, int(round(ph * 0.06)))
    xs = np.flatnonzero(col_counts >= min_col)
    if xs.size < max(10, int(round(pw * 0.12))):
        return (float(pw) * 0.08, float(pw) * 0.92, None)
    west_x = float(xs[0])
    east_x = float(xs[-1])
    if (east_x - west_x) < max(20.0, float(pw) * 0.15):
        return (float(pw) * 0.08, float(pw) * 0.92, None)
    # 尝试识别南海岸中段红棕木栈桥（H∈[0,16], S>=90, V∈[50,175] 的窄垂直/伸海柱）
    mid0 = int(west_x + (east_x - west_x) * 0.22)
    mid1 = int(west_x + (east_x - west_x) * 0.78)
    pier_x: float | None = None
    if mid1 > mid0 + 8:
        wood = (
            ((hh[:, mid0:mid1] <= 16) | (hh[:, mid0:mid1] >= 170))
            & (ss[:, mid0:mid1] >= 90)
            & (vv[:, mid0:mid1] >= 45)
            & (vv[:, mid0:mid1] <= 170)
        )
        w_cols = np.sum(wood, axis=0)
        pk = int(np.argmax(w_cols))
        if int(w_cols[pk]) >= max(4, int(round(ph * 0.05))):
            pier_x = float(mid0 + pk)
    return (west_x, east_x, pier_x)


class SouthCoastPanoramaCache:
    """固定默认中心 `M` 地图的南海岸一次性拼接全景缓存与毫秒级单帧定位器。"""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        viewport_roi: tuple[int, int, int, int] = PANO_VIEWPORT_ROI,
        scale: float = 0.5,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _default_pano_cache_dir()
        self.png_path = self.cache_dir / "south_coast_pano.png"
        self.meta_path = self.cache_dir / "south_coast_pano.json"
        self.viewport_roi = tuple(int(v) for v in viewport_roi)
        self.scale = float(max(0.2, min(1.0, scale)))
        self.pano_bgr: np.ndarray | None = None
        self.pano_gray: np.ndarray | None = None
        self.meta: dict = {}

    @property
    def ready(self) -> bool:
        return (
            self.pano_gray is not None
            and self.pano_gray.size > 0
            and float(self.meta.get("east_x", 0.0)) > float(self.meta.get("west_x", 0.0)) + 10.0
        )

    def crop_map_strip(self, bgr: np.ndarray) -> np.ndarray:
        """归一化至 1280×720 并裁出避开固定 UI 的纯地图视口。"""
        h, w = bgr.shape[:2]
        img = bgr if (w == 1280 and h == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        rx, ry, rw, rh = self.viewport_roi
        x0 = max(0, min(1279, rx))
        y0 = max(0, min(719, ry))
        x1 = max(x0 + 1, min(1280, x0 + rw))
        y1 = max(y0 + 1, min(720, y0 + rh))
        return img[y0:y1, x0:x1]

    @staticmethod
    def estimate_tile_shift(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
    ) -> tuple[bool, float, float, float]:
        """估算 ``curr_gray`` 相对 ``prev_gray`` 的背景平移量 ``(dx, dy)``。

        当镜头向右平移 ``+S`` 像素时，同一地图景物在 ``curr`` 中向左移动 ``dx = -S``。
        先复用 ``_estimate_raw_bg_shift``，失配时退回中央块 ``matchTemplate``。
        """
        ok, dx, dy, conf = _estimate_raw_bg_shift(prev_gray, curr_gray)
        if ok:
            return (True, float(dx), float(dy), float(conf))
        ph, pw = prev_gray.shape[:2]
        ch, cw = curr_gray.shape[:2]
        if min(ph, pw, ch, cw) < 40:
            return (False, 0.0, 0.0, 0.0)
        # 裁取 curr 中央 48%×64% 作为模板在 prev 上匹配，可容忍高达 ~50% 视口宽度的横向拖拽。
        tx0, tx1 = int(cw * 0.26), int(cw * 0.74)
        ty0, ty1 = int(ch * 0.18), int(ch * 0.82)
        tpl = curr_gray[ty0:ty1, tx0:tx1]
        if tpl.shape[0] >= ph or tpl.shape[1] >= pw or tpl.size == 0:
            return (False, 0.0, 0.0, 0.0)
        res = cv2.matchTemplate(prev_gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < 0.48:
            return (False, 0.0, 0.0, float(max_val))
        # tpl 在 curr 中位于 (tx0, ty0)，在 prev 中匹配到 max_loc=(px, py) -> bg_dx = tx0 - px
        return (True, float(tx0 - max_loc[0]), float(ty0 - max_loc[1]), float(max_val))

    def stitch_tiles(
        self,
        frames: Sequence[np.ndarray],
        *,
        shifts: Sequence[tuple[float, float]] | None = None,
        zoom: str = "default",
    ) -> tuple[np.ndarray, dict]:
        """将多张有序地图截图按实际背景位移拼接为南海岸全景图并生成元数据。"""
        if not frames:
            raise ValueError("frames must be non-empty")
        strips: list[np.ndarray] = []
        grays: list[np.ndarray] = []
        for fr in frames:
            st = self.crop_map_strip(fr)
            tw = max(16, int(round(st.shape[1] * self.scale)))
            th = max(16, int(round(st.shape[0] * self.scale)))
            st_s = cv2.resize(st, (tw, th), interpolation=cv2.INTER_AREA) if self.scale < 0.999 else st.copy()
            strips.append(st_s)
            grays.append(cv2.cvtColor(st_s, cv2.COLOR_BGR2GRAY))

        positions: list[tuple[float, float]] = [(0.0, 0.0)]
        used_indices: list[int] = [0]
        cur_x, cur_y = 0.0, 0.0
        for idx in range(1, len(strips)):
            if shifts is not None and (idx - 1) < len(shifts):
                bg_dx, bg_dy = float(shifts[idx - 1][0]) * self.scale, float(shifts[idx - 1][1]) * self.scale
                ok_s = True
            else:
                ok_s, bg_dx, bg_dy, _ = self.estimate_tile_shift(grays[used_indices[-1]], grays[idx])
            if not ok_s:
                continue
            step_x = -bg_dx
            step_y = -bg_dy
            if math.hypot(step_x, step_y) < 2.0:
                continue
            cur_x += step_x
            cur_y += step_y
            # 防极端异常位移撑爆画布
            if abs(cur_x) > 3600.0 or abs(cur_y) > 900.0:
                continue
            positions.append((cur_x, cur_y))
            used_indices.append(idx)

        tw, th = strips[0].shape[1], strips[0].shape[0]
        min_x = min(px for px, _ in positions)
        min_y = min(py for _, py in positions)
        max_x = max(px for px, _ in positions) + tw
        max_y = max(py for _, py in positions) + th
        cw = max(tw, min(4096, int(math.ceil(max_x - min_x))))
        ch = max(th, min(1400, int(math.ceil(max_y - min_y))))

        acc = np.zeros((ch, cw, 3), dtype=np.float32)
        wt = np.zeros((ch, cw, 1), dtype=np.float32)
        # 中心优先平滑权重，减轻拼接接缝与边缘暗角
        wy = np.hanning(th + 2)[1:-1].astype(np.float32)
        wx = np.hanning(tw + 2)[1:-1].astype(np.float32)
        tile_w = np.maximum(0.08, np.outer(wy, wx))[:, :, None]

        for s_idx, (px, py) in zip(used_indices, positions):
            ox = int(round(px - min_x))
            oy = int(round(py - min_y))
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(cw, ox + tw), min(ch, oy + th)
            if x1 <= x0 or y1 <= y0:
                continue
            sx0, sy0 = x0 - ox, y0 - oy
            sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
            patch = strips[s_idx][sy0:sy1, sx0:sx1].astype(np.float32)
            pw_m = tile_w[sy0:sy1, sx0:sx1]
            acc[y0:y1, x0:x1] += patch * pw_m
            wt[y0:y1, x0:x1] += pw_m

        pano = np.where(wt > 1e-4, acc / np.maximum(wt, 1e-4), 0.0).clip(0, 255).astype(np.uint8)
        west_x, east_x, pier_x = _detect_pano_coast_bounds(pano)
        meta = {
            "version": PANO_SCHEMA_VERSION,
            "coord_frame": "north_up_pano_px",
            "origin_px": [round(float(-min_x), 2), round(float(-min_y), 2)],
            "viewport_roi": list(self.viewport_roi),
            "scale": self.scale,
            "tile_w": int(tw),
            "tile_h": int(th),
            "canvas_w": int(cw),
            "canvas_h": int(ch),
            "west_x": round(float(west_x), 2),
            "east_x": round(float(east_x), 2),
            "pier_x": round(float(pier_x), 2) if pier_x is not None else None,
            "walkable_bounds": [round(float(west_x), 2), 0.0, round(float(east_x), 2), float(ch)],
            "landmarks": {
                "west_end": [round(float(west_x), 2), round(float(ch) * 0.5, 2)],
                "east_end": [round(float(east_x), 2), round(float(ch) * 0.5, 2)],
                **(
                    {"south_pier": [round(float(pier_x), 2), round(float(ch) * 0.5, 2)]}
                    if pier_x is not None
                    else {}
                ),
            },
            # 预留给后续方案 3（M 地图 2D 可行走栅格 + A* 全局路点规划）复用同一全景坐标系。
            "traversable_grid_path": None,
            "grid_resolution_px": None,
            "zoom": str(zoom),
            "tile_count": len(used_indices),
            "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        self.pano_bgr = pano
        self.pano_gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
        self.meta = meta
        return (pano, meta)

    def save(self, pano: np.ndarray | None = None, meta: dict | None = None) -> bool:
        """持久化全景 PNG 与 JSON 元数据（UTF-8 无 BOM，兼容中文路径）。"""
        img = self.pano_bgr if pano is None else pano
        md = self.meta if meta is None else meta
        if img is None or getattr(img, "size", 0) == 0 or not md:
            return False
        try:
            ok, enc = cv2.imencode(".png", img)
            if not ok or enc is None:
                return False
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.png_path.write_bytes(enc.tobytes())
            self.meta_path.write_text(json.dumps(md, ensure_ascii=False, indent=2), encoding="utf-8")
            self.pano_bgr = img
            self.pano_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
            self.meta = dict(md)
            return True
        except (OSError, cv2.error, ValueError):
            return False

    def load(self) -> bool:
        """从本地磁盘加载已缓存的南海岸全景图与元数据。"""
        if not self.png_path.is_file() or not self.meta_path.is_file():
            return False
        try:
            md = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if int(md.get("version", 0)) != PANO_SCHEMA_VERSION:
                return False
            raw = np.frombuffer(self.png_path.read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return False
            roi = md.get("viewport_roi")
            if isinstance(roi, list) and len(roi) == 4:
                self.viewport_roi = tuple(int(v) for v in roi)
            self.scale = float(md.get("scale", self.scale))
            self.pano_bgr = img
            self.pano_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.meta = md
            return self.ready
        except (OSError, cv2.error, ValueError, TypeError):
            return False

    def match_viewport(
        self,
        frame: np.ndarray,
        *,
        min_conf: float = 0.45,
    ) -> tuple[bool, float, float, float]:
        """在缓存全景图中单帧匹配当前地图视口，返回 ``(matched, vp_x, vp_y, confidence)``。"""
        if not self.ready or self.pano_gray is None or frame is None or getattr(frame, "size", 0) == 0:
            return (False, 0.0, 0.0, 0.0)
        strip = self.crop_map_strip(frame)
        tw = max(16, int(round(strip.shape[1] * self.scale)))
        th = max(16, int(round(strip.shape[0] * self.scale)))
        gray = cv2.cvtColor(
            cv2.resize(strip, (tw, th), interpolation=cv2.INTER_AREA) if self.scale < 0.999 else strip,
            cv2.COLOR_BGR2GRAY,
        )
        ph, pw = self.pano_gray.shape[:2]
        # 若单帧裁切略大于全景高/宽，取中央子块匹配并反推左上角
        ox, oy = 0, 0
        tpl = gray
        if gray.shape[0] > ph or gray.shape[1] > pw:
            sub_h = min(ph, max(16, int(gray.shape[0] * 0.72)))
            sub_w = min(pw, max(16, int(gray.shape[1] * 0.72)))
            oy = (gray.shape[0] - sub_h) // 2
            ox = (gray.shape[1] - sub_w) // 2
            tpl = gray[oy : oy + sub_h, ox : ox + sub_w]
        if tpl.shape[0] > ph or tpl.shape[1] > pw:
            return (False, 0.0, 0.0, 0.0)
        res = cv2.matchTemplate(self.pano_gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        conf = float(max_val)
        if not math.isfinite(conf) or conf < float(min_conf):
            return (False, 0.0, 0.0, conf if math.isfinite(conf) else 0.0)
        return (True, float(max_loc[0] - ox), float(max_loc[1] - oy), conf)

    def frame_xy_to_pano_xy(
        self,
        frame_x: float,
        frame_y: float,
        vp_x: float,
        vp_y: float = 0.0,
    ) -> tuple[float, float]:
        """将 1280×720 地图帧内 2D 像素坐标换算到通用正北全景坐标系（供方案 1 与后续方案 3 A* 复用）。"""
        px = float(vp_x) + (float(frame_x) - float(self.viewport_roi[0])) * self.scale
        py = float(vp_y) + (float(frame_y) - float(self.viewport_roi[1])) * self.scale
        return (px, py)

    def pano_xy_to_frame_xy(
        self,
        pano_x: float,
        pano_y: float,
        vp_x: float,
        vp_y: float = 0.0,
    ) -> tuple[float, float]:
        """将通用正北全景 2D 坐标反算为当前 1280×720 地图视口像素坐标。"""
        inv_s = 1.0 / max(1e-4, self.scale)
        fx = float(self.viewport_roi[0]) + (float(pano_x) - float(vp_x)) * inv_s
        fy = float(self.viewport_roi[1]) + (float(pano_y) - float(vp_y)) * inv_s
        return (fx, fy)

    def pano_x_to_t(self, pano_x: float) -> float | None:
        """将全景 X 坐标投影到南海岸归一化滩位 ``t ∈ [0.0, 1.0]``（0=西端，1=东端）。"""
        if not self.ready:
            return None
        west_x = float(self.meta["west_x"])
        east_x = float(self.meta["east_x"])
        span = east_x - west_x
        if span <= 10.0:
            return None
        return float(max(0.0, min(1.0, (float(pano_x) - west_x) / span)))

    def t_to_pano_x(self, t: float) -> float | None:
        """将归一化滩位 ``t ∈ [0.0, 1.0]`` 反算为全景 X 坐标。"""
        if not self.ready:
            return None
        west_x = float(self.meta["west_x"])
        east_x = float(self.meta["east_x"])
        if east_x <= west_x + 10.0:
            return None
        tc = max(0.0, min(1.0, float(t)))
        return float(west_x + tc * (east_x - west_x))

    def frame_x_to_t(self, frame_x: float, vp_x: float) -> float | None:
        """将 1280×720 地图帧内 X 坐标映射为归一化南海岸滩位 ``t ∈ [0.0, 1.0]``（0=西端，1=东端）。"""
        pano_x, _ = self.frame_xy_to_pano_xy(frame_x, 0.0, vp_x, 0.0)
        return self.pano_x_to_t(pano_x)

    @property
    def pier_t(self) -> float | None:
        if not self.ready or self.meta.get("pier_x") is None:
            return None
        west_x = float(self.meta["west_x"])
        east_x = float(self.meta["east_x"])
        span = east_x - west_x
        if span <= 10.0:
            return None
        return float(max(0.0, min(1.0, (float(self.meta["pier_x"]) - west_x) / span)))

    def suggested_single_drag_for_t(
        self,
        vp_x: float,
        target_t: float,
    ) -> tuple[int, int, int, int] | None:
        """若目标滩位 ``target_t`` 落在当前视口安全区外，返回单次水平拖拽 ``(x1, y1, x2, y2)``。"""
        if not self.ready:
            return None
        west_x = float(self.meta["west_x"])
        east_x = float(self.meta["east_x"])
        tile_w = float(self.meta.get("tile_w", self.viewport_roi[2] * self.scale))
        t_clamped = max(0.0, min(1.0, float(target_t)))
        target_px = west_x + t_clamped * (east_x - west_x)
        vp_center = float(vp_x) + tile_w * 0.5
        delta_pano = target_px - vp_center
        if abs(delta_pano) <= tile_w * 0.34:
            return None
        # 目标在右侧（delta_pano > 0）-> 鼠标向左拖（x2 < x1）；目标在左侧 -> 向右拖。
        delta_screen = int(max(-760, min(760, round(delta_pano / max(0.2, self.scale)))))
        if delta_screen > 0:
            return (1020, 290, max(220, 1020 - delta_screen), 290)
        return (260, 290, min(1060, 260 - delta_screen), 290)

    @staticmethod
    def detect_offscreen_player_side(
        runtime,
        map_frame: np.ndarray,
        *,
        player_name: str | None = None,
    ) -> str | None:
        """检测 `M` 地图左右边缘的离屏玩家方向指示标签（如左边缘 ``◀ 幻``），返回 ``'west'``/``'east'``。"""
        target = "".join(str(player_name or "").split())
        ocr_fn = getattr(runtime, "ocr", None)
        if len(target) < 1 or not callable(ocr_fn) or map_frame is None or getattr(map_frame, "size", 0) == 0:
            return None
        lead = target[0]
        h, w = map_frame.shape[:2]
        sx = 1280.0 / float(max(1, w))
        try:
            hits = ocr_fn(roi=(0, 80, 1280, 410), frame=map_frame) or ()
        except Exception:
            return None
        for hit in hits:
            txt = "".join(str(getattr(hit, "text", "") or "").split())
            if not txt or (lead not in txt and target not in txt):
                continue
            pt = _ocr_hit_center(hit)
            if pt is None:
                continue
            cx = float(pt[0] * sx)
            if cx <= 72.0:
                return "west"
            if cx >= 1208.0:
                return "east"
        return None

    def build_from_open_map(
        self,
        runtime,
        initial_frame: np.ndarray,
        *,
        is_map_visible_fn=None,
        normalize_zoom: bool = False,
    ) -> bool:
        """在已打开的 `M` 地图上执行一次性下拉南海岸 + 西→东步进扫图，拼接并缓存到本地。"""
        swipe_fn = getattr(runtime, "swipe", None)
        if not callable(swipe_fn) or initial_frame is None or runtime.stopped:
            return False

        def _still_open(fr: np.ndarray) -> bool:
            return True if is_map_visible_fn is None else bool(is_map_visible_fn(fr))

        def _strip_mad(a: np.ndarray, b: np.ndarray) -> float:
            ga = cv2.cvtColor(self.crop_map_strip(a), cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(self.crop_map_strip(b), cv2.COLOR_BGR2GRAY)
            return float(np.mean(cv2.absdiff(ga, gb)))

        cur = initial_frame
        if normalize_zoom:
            click_fn = getattr(runtime, "click", None)
            if callable(click_fn):
                for _ in range(2):
                    if runtime.stopped:
                        return False
                    click_fn(MAP_ZOOM_OUT_PT[0], MAP_ZOOM_OUT_PT[1], post_delay=0.22)
                nxt = runtime.capture()
                if _still_open(nxt):
                    cur = nxt

        # 1. 从默认中心下移至南海岸（最多 2 次上滑）
        for _ in range(2):
            if runtime.stopped:
                return False
            swipe_fn(640, 480, 640, 110, duration_ms=320, post_delay=0.28)
            nxt = runtime.capture()
            if not _still_open(nxt):
                return False
            if _strip_mad(cur, nxt) < 1.5:
                cur = nxt
                break
            cur = nxt

        # 2. 向右拖拽到达西尽头（最多 3 次）
        for _ in range(3):
            if runtime.stopped:
                return False
            swipe_fn(260, 290, 980, 290, duration_ms=320, post_delay=0.28)
            nxt = runtime.capture()
            if not _still_open(nxt):
                return False
            if _strip_mad(cur, nxt) < 1.5:
                cur = nxt
                break
            cur = nxt

        # 3. 从西尽头步进向左拖扫至东尽头（最多 5 步，保留重叠区）
        tiles: list[np.ndarray] = [cur]
        for _ in range(5):
            if runtime.stopped:
                break
            swipe_fn(960, 290, 380, 290, duration_ms=320, post_delay=0.28)
            nxt = runtime.capture()
            if not _still_open(nxt):
                break
            if _strip_mad(cur, nxt) < 1.5:
                break
            tiles.append(nxt)
            cur = nxt

        if not tiles:
            return False
        pano, meta = self.stitch_tiles(tiles, zoom="min" if normalize_zoom else "default")
        return self.save(pano, meta)


@dataclass
class CoastDeadReckoner:
    """南海岸 1D 航位推算器（``t ∈ [0.0, 1.0]``，0=西尽头，1=东尽头）与关键时刻开图调度器。

    方向约定与 ``coastal_patrol.is_heading_into_coast_end`` 完全一致：
    - ``ocean_side == 'left'``：面朝西走（``t`` 减小，目标西尽头 ``0.0``）；
    - ``ocean_side == 'right'``：面朝东走（``t`` 增大，目标东尽头 ``1.0``）。
    """

    walk_speed_t_per_s: float = 1.0 / 95.0
    sprint_speed_t_per_s: float = 1.0 / 56.0
    pier_t: float = 0.45
    max_drift_s: float = 75.0
    min_key_interval_s: float = 14.0
    pre_landmark_interval_s: float = 18.0
    lookahead_s: float = 8.0
    t: float | None = None
    last_anchor_at: float | None = None
    last_anchor_t: float | None = None
    last_probe_attempt_at: float = -1e9
    _seg_dir: int = 0
    _seg_walk_s: float = 0.0
    _seg_sprint_s: float = 0.0
    _seg_turned: bool = False
    _pending_reason: str | None = None
    _pre_fired: set[str] = field(default_factory=set)

    @staticmethod
    def direction_for_side(ocean_side: str | None) -> int:
        if ocean_side == "left":
            return -1
        if ocean_side == "right":
            return 1
        return 0

    def active_speed(self, *, sprinting: bool = False) -> float:
        return float(self.sprint_speed_t_per_s if sprinting else self.walk_speed_t_per_s)

    def step(
        self,
        dt_s: float,
        ocean_side: str | None,
        *,
        walking: bool,
        sprinting: bool = False,
    ) -> float | None:
        """按本帧行走/疾跑时长推进归一化滩位 ``t``。"""
        dt = max(0.0, min(5.0, float(dt_s)))
        if (not walking) or dt <= 0.0:
            return self.t
        d = self.direction_for_side(ocean_side)
        if d == 0:
            return self.t
        if self._seg_dir == 0:
            self._seg_dir = d
        elif self._seg_dir != d:
            self._seg_turned = True
        if sprinting:
            self._seg_sprint_s += dt
        else:
            self._seg_walk_s += dt
        if self.t is not None:
            self.t = float(max(0.0, min(1.0, self.t + d * dt * self.active_speed(sprinting=sprinting))))
        return self.t

    def on_turn_around(self, now: float) -> None:
        """记录 180° 掉头：重置地标预检去重并排入 ``post_turn`` 关键时刻校验。"""
        self._seg_turned = True
        self._pre_fired.clear()
        self._pending_reason = "post_turn"

    def on_pier_bypassed(self, now: float, ocean_side: str | None = None) -> None:
        """记录绕过木栈桥：推进约 0.04 跨桥偏移并排入 ``post_pier`` 关键时刻校验。"""
        d = self.direction_for_side(ocean_side)
        if self.t is not None and d != 0:
            self.t = float(max(0.0, min(1.0, self.t + d * 0.04)))
        self._seg_turned = True
        self._pre_fired.discard("pre_pier")
        self._pending_reason = "post_pier"

    def mark_probe_attempted(self, now: float, *, reason: str = "") -> None:
        """记录开图尝试时间戳（即使本次未定位成功也遵守节流，避免频繁开关地图）。"""
        self.last_probe_attempt_at = float(now)
        if reason in ("pre_end", "pre_pier"):
            self._pre_fired.add(reason)
        if reason in ("post_turn", "post_pier") and self._pending_reason == reason:
            self._pending_reason = None

    def sync_anchor(
        self,
        t_measured: float,
        now: float,
        *,
        pier_t: float | None = None,
        ocean_side: str | None = None,
    ) -> None:
        """用真实 `M` 地图滩位锚定 ``t``，并在同向无折返净行 >= 6s 时 EMA 自校准步速/疾跑速。"""
        tm = float(max(0.0, min(1.0, t_measured)))
        if pier_t is not None and 0.15 <= float(pier_t) <= 0.85:
            self.pier_t = float(pier_t)
        if self.last_anchor_t is not None and (not self._seg_turned) and self._seg_dir != 0:
            total_s = self._seg_walk_s + self._seg_sprint_s
            delta_t = (tm - self.last_anchor_t) * self._seg_dir
            if total_s >= 6.0 and 0.03 <= delta_t <= 0.95:
                obs_spd = delta_t / total_s
                if 0.004 <= obs_spd <= 0.035:
                    if self._seg_sprint_s >= total_s * 0.75:
                        self.sprint_speed_t_per_s = float(
                            max(0.008, min(0.035, 0.70 * self.sprint_speed_t_per_s + 0.30 * obs_spd))
                        )
                    elif self._seg_walk_s >= total_s * 0.75:
                        self.walk_speed_t_per_s = float(
                            max(0.004, min(0.025, 0.70 * self.walk_speed_t_per_s + 0.30 * obs_spd))
                        )
        self.t = tm
        self.last_anchor_t = tm
        self.last_anchor_at = float(now)
        self.last_probe_attempt_at = float(now)
        self._seg_dir = self.direction_for_side(ocean_side)
        self._seg_walk_s = 0.0
        self._seg_sprint_s = 0.0
        self._seg_turned = False
        self._pending_reason = None
        if 0.18 <= tm <= 0.82:
            self._pre_fired.discard("pre_end")
        if abs(tm - self.pier_t) >= 0.16:
            self._pre_fired.discard("pre_pier")

    def time_to_ahead_end(self, ocean_side: str | None, *, sprinting: bool = False) -> float | None:
        if self.t is None:
            return None
        d = self.direction_for_side(ocean_side)
        if d == 0:
            return None
        dist_t = self.t if d < 0 else (1.0 - self.t)
        return max(0.0, dist_t) / max(1e-4, self.active_speed(sprinting=sprinting))

    def time_to_pier(self, ocean_side: str | None, *, sprinting: bool = False) -> float | None:
        if self.t is None:
            return None
        d = self.direction_for_side(ocean_side)
        if d == 0:
            return None
        signed = (self.pier_t - self.t) * d
        if signed < 0.0:
            return None
        return signed / max(1e-4, self.active_speed(sprinting=sprinting))

    def is_near_ahead_end(
        self,
        ocean_side: str | None,
        *,
        sprinting: bool = False,
        horizon_s: float | None = None,
        margin_t: float = 0.14,
    ) -> bool:
        """判断是否接近前方海岸尽头（用于降速退出疾跑及启用提前巨石掉头）。"""
        if self.t is None:
            return False
        d = self.direction_for_side(ocean_side)
        if d == 0:
            return False
        dist_t = self.t if d < 0 else (1.0 - self.t)
        if dist_t <= float(margin_t):
            return True
        hz = self.lookahead_s if horizon_s is None else float(horizon_s)
        eta = self.time_to_ahead_end(ocean_side, sprinting=sprinting)
        return eta is not None and eta <= hz

    def is_near_pier(
        self,
        ocean_side: str | None,
        *,
        sprinting: bool = False,
        horizon_s: float | None = None,
        margin_t: float = 0.09,
    ) -> bool:
        """判断是否即将抵达前方木栈桥（用于提前退出疾跑）。"""
        if self.t is None:
            return False
        if abs(self.t - self.pier_t) <= float(margin_t):
            return True
        hz = self.lookahead_s if horizon_s is None else float(horizon_s)
        eta = self.time_to_pier(ocean_side, sprinting=sprinting)
        return eta is not None and eta <= hz

    def should_probe_map(
        self,
        now: float,
        ocean_side: str | None,
        *,
        sprinting: bool = False,
    ) -> tuple[bool, str]:
        """仅在关键时刻允许打开 `M` 地图：起步、绕桥/掉头后、地标前 ~8s、或最大漂移 75s。"""
        now_f = float(now)
        since_attempt = now_f - self.last_probe_attempt_at
        if self.last_anchor_at is None:
            if since_attempt >= self.min_key_interval_s:
                return (True, "start")
            return (False, "")
        if self._pending_reason in ("post_pier", "post_turn"):
            if since_attempt >= self.min_key_interval_s:
                return (True, self._pending_reason)
            return (False, "")
        if since_attempt >= self.pre_landmark_interval_s:
            eta_end = self.time_to_ahead_end(ocean_side, sprinting=sprinting)
            if eta_end is not None and 0.5 <= eta_end <= self.lookahead_s and "pre_end" not in self._pre_fired:
                return (True, "pre_end")
            eta_pier = self.time_to_pier(ocean_side, sprinting=sprinting)
            if eta_pier is not None and 0.5 <= eta_pier <= self.lookahead_s and "pre_pier" not in self._pre_fired:
                return (True, "pre_pier")
        if (now_f - self.last_anchor_at) >= self.max_drift_s and since_attempt >= self.min_key_interval_s:
            return (True, "max_drift")
        return (False, "")

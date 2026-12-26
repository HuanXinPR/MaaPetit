"""二阶段 M 图定位、16×16 加载网格开关差分、27° 高台视差补偿与无箭头地形环投票。

移植并整合 BetterPetitPlanet V2 定位核心：
1. `MapZoomReader`：左侧黄色滑块平顶边映射到 `[0, 1]`，连续 2 帧确认 Min (`<=0.05`) / Max (`>=0.95`)；
2. `MapPanOdometry`：追踪 Min/Max 缩放居中 WASD 平移累计，构造带中轴重叠缓冲带的 `MapSearchBounds`
   物理剪除对称反象限；
3. `AtlasRegistration`：单尺度三级配准（均值遮蔽名牌 RGB -> `0.55*RGB + 0.45*SobelGradMag` 抗昼夜 ->
   16×16 加载网格开关帧差分锁死亚块偏移并在稀疏 16 格周期候选 chunk 上枚举打分、惩罚不可站立海洋格 `-0.18`、
   先验窗口施加 `-0.08 * distRatio^2` 距离偏好）；
4. 27° 斜视角高台视差补偿（`ELEVATION_PARALLAX_CELLS_PER_LAYER = 0.765` 格/层）；
5. `estimate_avatar_motion_from_ring`：角色外围 `10*sx` 环采样 12 个 `5*sx` 地形块模板匹配中位数投票，
   无箭头或被遮挡时保底反算绝对移动方向与位移；
6. `GridDiffCalibrator`：实现 `PlayerPositionCalibrator` 协议并接入 `positioning.py` 校准器注册表。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from maapetit.agent.game_view import horizontal_scale_of
from maapetit.agent.img_types import Frame
from maapetit.agent.task_control import TaskStopped

from .coordinates import IslandCoordinateMapper
from .island_cache import IslandCacheStore, load_player_name
from .map_player_locator import (
    MapPlayerLocateState,
    angle_to_cardinal8,
    locate_map_player,
    locate_player_on_map_closed_loop,
)
from .map_session import close_map_safe, is_map_visible, open_map as open_map_session
from .models import GameWindowClosed, PlayerPosition3D
from .action_guard import ReversibleActionGuard
from .terrain_cost import TERRAIN_WATER_DEEP

Uv = tuple[float, float]
UvRect = tuple[float, float, float, float]  # (left, top, right, bottom) in [0, 1]

# 27° 斜视角高台视差系数：高台在北向 M 图全景中相对正交地面网格向北偏移约 0.765 格/层。
ELEVATION_PARALLAX_CELLS_PER_LAYER: float = 0.765


class LocalizationError(ValueError):
    """定位配准失败异常（携带结构化原因码便于上层分级回退）。"""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = str(reason)


@dataclass(frozen=True, slots=True)
class GridPoint:
    """连续岛屿网格坐标 `(col, row)`（col 向东增，row 向南增）。"""

    col: float
    row: float


@dataclass(frozen=True, slots=True)
class AtlasMeta:
    """底图全景尺度元信息（用于单尺度投影与格坐标换算）。"""

    pixels_per_cell: float
    grid_at_pixel_zero: GridPoint = GridPoint(0.0, 0.0)
    width_cells: float | None = None
    height_cells: float | None = None


@dataclass(frozen=True, slots=True)
class MaxZoomProjection:
    """面向特定视口分辨率的单尺度最大缩放投影参数（绝不枚举多尺度盲搜）。"""

    viewport_width: int
    viewport_height: int
    projection_id: str
    atlas_pixels_per_screen_width: float
    atlas_pixels_per_screen_height: float
    scale_y_ratio: float = 1.0

    def matches_viewport(self, width: int, height: int) -> bool:
        return (
            self.viewport_width == int(width)
            and self.viewport_height == int(height)
            and math.isfinite(self.atlas_pixels_per_screen_width)
            and self.atlas_pixels_per_screen_width > 0.0
            and math.isfinite(self.atlas_pixels_per_screen_height)
            and self.atlas_pixels_per_screen_height > 0.0
        )


@dataclass(frozen=True, slots=True)
class MapSearchBounds:
    """由平移里程计推导的物理象限搜索约束（保留中轴重叠缓冲带防误剪）。"""

    min_col: float
    max_col: float
    min_row: float
    max_row: float
    coarse_center: GridPoint | None = None
    quadrant_label: str | None = None

    @property
    def is_valid(self) -> bool:
        return (
            math.isfinite(self.min_col)
            and math.isfinite(self.max_col)
            and math.isfinite(self.min_row)
            and math.isfinite(self.max_row)
            and self.max_col > self.min_col
            and self.max_row > self.min_row
        )

    def is_constrained(self, width_cells: float, height_cells: float) -> bool:
        return self.is_valid and (
            self.min_col > 0.5
            or self.max_col < width_cells - 0.5
            or self.min_row > 0.5
            or self.max_row < height_cells - 0.5
        )

    def contains(self, col: float, row: float) -> bool:
        return self.min_col <= col <= self.max_col and self.min_row <= row <= self.max_row


@dataclass(frozen=True, slots=True)
class PerspectiveGridFit:
    """由同视点加载网格开关帧差拟合的 16×16 区块局部透视模型。"""

    col0: float
    col_span: float
    x0_intercept_norm: float
    x0_slope_per_y_norm: float
    x1_intercept_norm: float
    x1_slope_per_y_norm: float
    row0: float
    row1: float
    y0_norm: float
    y1_norm: float

    def project(self, anchor_uv: Uv) -> GridPoint:
        ax, ay = float(anchor_uv[0]), float(anchor_uv[1])
        x0 = self.x0_intercept_norm + self.x0_slope_per_y_norm * ay
        x1 = self.x1_intercept_norm + self.x1_slope_per_y_norm * ay
        p_at_y = (x1 - x0) / self.col_span
        x0_y1 = self.x0_intercept_norm + self.x0_slope_per_y_norm * self.y1_norm
        x1_y1 = self.x1_intercept_norm + self.x1_slope_per_y_norm * self.y1_norm
        p_at_y1 = (x1_y1 - x0_y1) / self.col_span
        if (
            not math.isfinite(p_at_y)
            or abs(p_at_y) < 1e-9
            or abs(self.y1_norm - self.y0_norm) < 1e-9
        ):
            raise LocalizationError("projection_missing", "Degenerate perspective grid fit.")
        col = self.col0 + (ax - x0) / p_at_y
        row = self.row0 + (self.row1 - self.row0) * ((ay - self.y0_norm) / (self.y1_norm - self.y0_norm)) * (
            p_at_y1 / p_at_y
        )
        return GridPoint(col=float(col), row=float(row))


@dataclass(frozen=True, slots=True)
class GridDiffLines:
    """从 `(plain, grid)` 帧差中提取的相邻 16 格绿色区块线几何参数（归一化坐标）。"""

    x0_intercept_norm: float
    x0_slope_per_y_norm: float
    x1_intercept_norm: float
    x1_slope_per_y_norm: float
    y0_norm: float
    y1_norm: float


@dataclass(frozen=True, slots=True)
class RegistrationResult:
    """单尺度底图配准输出。"""

    point: GridPoint
    score: float
    second_peak_margin: float
    error_cells: float
    used_perspective_grid: bool
    stage: Literal["rgb", "rgb_grad_fused", "grid_diff"] = "rgb"


def _try_pixel_rect(width: int, height: int, roi: UvRect) -> tuple[int, int, int, int] | None:
    if width <= 0 or height <= 0:
        return None
    left_n, top_n, right_n, bottom_n = roi
    if not all(math.isfinite(v) for v in (left_n, top_n, right_n, bottom_n)):
        return None
    if left_n >= right_n or top_n >= bottom_n:
        return None
    x0 = int(math.floor(max(0.0, min(1.0, left_n)) * width))
    y0 = int(math.floor(max(0.0, min(1.0, top_n)) * height))
    x1 = int(math.ceil(max(0.0, min(1.0, right_n)) * width))
    y1 = int(math.ceil(max(0.0, min(1.0, bottom_n)) * height))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


# ---------------------------------------------------------------------------
# 1. 27° 斜视角高台视差补偿
# ---------------------------------------------------------------------------


def elevation_tier_to_parallax_layer(tier: int | None) -> int | None:
    """将 `coordinates.py` 1-based 陆地 `elevation_tier`（海面=0, 平地=1, 一层高台=2+）转为 0-based 视差层号。"""
    if tier is None:
        return None
    return max(0, int(tier) - 1)


def apply_elevation_parallax(col: float, row: float, layer: int | float) -> GridPoint:
    """将正交地面先验投影到 27° 斜视角 M 图全景坐标：高台向北（row 减小）偏移 `0.765 * layer` 格。"""
    eff_layer = max(0.0, float(layer))
    return GridPoint(col=float(col), row=float(row) - eff_layer * ELEVATION_PARALLAX_CELLS_PER_LAYER)


def remove_elevation_parallax(col: float, row: float, layer: int | float) -> GridPoint:
    """将 27° 斜视角 M 图配准结果还原为正交地面网格坐标：向南（row 增大）补偿 `0.765 * layer` 格。"""
    eff_layer = max(0.0, float(layer))
    return GridPoint(col=float(col), row=float(row) + eff_layer * ELEVATION_PARALLAX_CELLS_PER_LAYER)


def resolve_with_elevation_parallax(
    raw_point: GridPoint,
    *,
    layer_at: Callable[[int, int], int | None] | None = None,
    used_perspective_grid: bool = False,
    prior: GridPoint | None = None,
    grid_height: int | None = None,
    is_cliff_at: Callable[[int, int], bool] | None = None,
) -> tuple[GridPoint, int | None]:
    """根据配准点所在地形高度层执行 27° 斜视角高台视差南移还原（含北崖缘自动抬升）。"""
    if layer_at is None:
        return (raw_point, None)
    raw_col = int(round(raw_point.col))
    raw_row = int(round(raw_point.row))
    raw_layer = layer_at(raw_col, raw_row)
    if used_perspective_grid or raw_layer is None:
        return (raw_point, raw_layer)

    # 若高台北缘因斜视投影落入紧邻的不可站立崖壁格，尝试向南抬升回对应可站立高台层。
    if is_cliff_at is not None and is_cliff_at(raw_col, raw_row):
        for cand_layer in (3, 2, 1):
            lifted = remove_elevation_parallax(raw_point.col, raw_point.row, cand_layer)
            l_row = int(round(lifted.row))
            if grid_height is not None and not (0 <= l_row < grid_height):
                continue
            if layer_at(raw_col, l_row) == cand_layer and not is_cliff_at(raw_col, l_row):
                return (lifted, cand_layer)

    # 先验已位于高台且配准落点被向北推到崖下 0 层时，按先验所在层数做南移抬升校验。
    if raw_layer == 0 and prior is not None and prior.row > raw_point.row + 0.8:
        p_layer = layer_at(int(round(prior.col)), int(round(prior.row)))
        if p_layer is not None and p_layer > 0:
            lifted = remove_elevation_parallax(raw_point.col, raw_point.row, p_layer)
            l_row = int(round(lifted.row))
            if (grid_height is None or 0 <= l_row < grid_height) and layer_at(raw_col, l_row) == p_layer:
                return (lifted, p_layer)

    if raw_layer <= 0:
        return (raw_point, raw_layer)

    shifted = remove_elevation_parallax(raw_point.col, raw_point.row, raw_layer)
    s_row = int(round(shifted.row))
    if grid_height is not None and not (0 <= s_row < grid_height):
        return (raw_point, raw_layer)
    shifted_layer = layer_at(raw_col, s_row)
    if shifted_layer is not None and shifted_layer >= raw_layer:
        return (shifted, shifted_layer)
    return (raw_point, raw_layer)


# ---------------------------------------------------------------------------
# 2. MapZoomReader：左侧缩放滑块读取与连续 2 帧 Min/Max 确认
# ---------------------------------------------------------------------------


class MapZoomEndpoint(StrEnum):
    """M 地图左侧缩放滑块端点分类。"""

    UNKNOWN = "unknown"
    MIN = "min"
    MID = "mid"
    MAX = "max"


@dataclass(frozen=True, slots=True)
class MapZoomReading:
    """单帧 M 地图缩放滑块读数。"""

    fraction: float | None
    endpoint: MapZoomEndpoint
    bottom_bar_detected: bool


class MapZoomReader:
    """从 M 地图左侧滑块 ROI 读取黄色滑块平顶边并映射到 `[0, 1]`（0=Min, 1=Max）。"""

    SLIDER_ROI: UvRect = (0.020, 0.335, 0.055, 0.585)
    MAP_BOTTOM_BAR_ROI: UvRect = (0.060, 0.706, 0.346, 0.769)
    MAP_CENTER_SCROLL_POINT: Uv = (0.500, 0.500)
    LOAD_GRID_TOGGLE_POINT: Uv = (0.892, 0.056)

    MIN_ZOOM_MAX_FRACTION: float = 0.05
    MAX_ZOOM_MIN_FRACTION: float = 0.95
    TRACK_TOP_NORM_Y: float = 0.3514
    TRACK_BOTTOM_NORM_Y: float = 0.5202
    BOTTOM_BAR_TEMPLATE_THRESHOLD: float = 0.75

    def __init__(self, bottom_bar_template: Frame | None = None) -> None:
        self._bottom_bar_template = bottom_bar_template

    @classmethod
    def estimate_zoom_fraction(cls, frame_bgr: Frame | None) -> float | None:
        """读取左侧黄色滑块平顶边并线性映射至 `[0.0, 1.0]`；未检测到滑块返回 `None`。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
            return None
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        rect = _try_pixel_rect(fw, fh, cls.SLIDER_ROI)
        if rect is None:
            return None
        rx, ry, rw, rh = rect
        sub = frame_bgr[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([15, 90, 75], dtype=np.uint8), np.array([34, 255, 255], dtype=np.uint8))

        min_flat_run = max(4, int(round(fw * 0.012)))
        top_row = -1
        sub_i16 = sub.astype(np.int16)
        row_yellow_counts = np.count_nonzero(mask, axis=1)

        for r in range(rh):
            if int(row_yellow_counts[r]) < min_flat_run:
                continue
            row_px = sub_i16[r]
            row_mask = mask[r]
            run_start = 0
            for c in range(1, rw + 1):
                if c < rw:
                    diff0 = abs(int(row_px[c, 0]) - int(row_px[run_start, 0]))
                    diff1 = abs(int(row_px[c, 1]) - int(row_px[run_start, 1]))
                    diff2 = abs(int(row_px[c, 2]) - int(row_px[run_start, 2]))
                    if diff0 <= 2 and diff1 <= 2 and diff2 <= 2:
                        continue
                # 要求平滑黄段位于 ROI 内部（run_start > 0 且 c < rw），排除贴边非滑块伪影。
                if run_start > 0 and c < rw and (c - run_start) >= min_flat_run and row_mask[run_start] != 0:
                    if int(np.count_nonzero(row_mask[run_start:c])) >= min_flat_run:
                        top_row = r
                        break
                run_start = c
            if top_row >= 0:
                break

        if top_row < 0:
            return None
        ny = (ry + top_row) / float(fh)
        frac = (cls.TRACK_BOTTOM_NORM_Y - ny) / (cls.TRACK_BOTTOM_NORM_Y - cls.TRACK_TOP_NORM_Y)
        return max(0.0, min(1.0, float(frac)))

    @classmethod
    def classify(cls, fraction: float | None) -> MapZoomEndpoint:
        if fraction is None or not math.isfinite(fraction):
            return MapZoomEndpoint.UNKNOWN
        if fraction <= cls.MIN_ZOOM_MAX_FRACTION:
            return MapZoomEndpoint.MIN
        if fraction >= cls.MAX_ZOOM_MIN_FRACTION:
            return MapZoomEndpoint.MAX
        return MapZoomEndpoint.MID

    @classmethod
    def is_two_frame_min_confirmed(cls, f1: float | None, f2: float | None) -> bool:
        return (
            f1 is not None
            and f2 is not None
            and math.isfinite(f1)
            and math.isfinite(f2)
            and f1 <= cls.MIN_ZOOM_MAX_FRACTION
            and f2 <= cls.MIN_ZOOM_MAX_FRACTION
        )

    @classmethod
    def is_two_frame_max_confirmed(cls, f1: float | None, f2: float | None) -> bool:
        return (
            f1 is not None
            and f2 is not None
            and math.isfinite(f1)
            and math.isfinite(f2)
            and f1 >= cls.MAX_ZOOM_MIN_FRACTION
            and f2 >= cls.MAX_ZOOM_MIN_FRACTION
        )

    def _detect_bottom_bar(self, frame_bgr: Frame | None, has_slider: bool) -> bool:
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
            return False
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        rect = _try_pixel_rect(fw, fh, self.MAP_BOTTOM_BAR_ROI)
        if rect is None:
            return False
        rx, ry, rw, rh = rect
        sub = frame_bgr[ry : ry + rh, rx : rx + rw]
        if self._bottom_bar_template is not None and self._bottom_bar_template.size > 0:
            tpl = cv2.resize(self._bottom_bar_template, (rw, rh), interpolation=cv2.INTER_AREA)
            score = float(cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            return math.isfinite(score) and score >= self.BOTTOM_BAR_TEMPLATE_THRESHOLD
        if not has_slider:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        light = cv2.inRange(hsv, np.array([0, 0, 140], dtype=np.uint8), np.array([180, 95, 255], dtype=np.uint8))
        return float(np.count_nonzero(light)) / float(max(1, rw * rh)) >= 0.035

    def read(self, frame_bgr: Frame | None) -> MapZoomReading:
        fraction = self.estimate_zoom_fraction(frame_bgr)
        bottom_bar = self._detect_bottom_bar(frame_bgr, fraction is not None)
        return MapZoomReading(
            fraction=fraction,
            endpoint=self.classify(fraction),
            bottom_bar_detected=bottom_bar,
        )


# ---------------------------------------------------------------------------
# 3. MapPanOdometry：Min/Max 平移累计与对称象限物理剪枝
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MapPanStep:
    """单次 M 地图 WASD 平移记录。"""

    keys: str
    hold_ms: int
    is_max_zoom: bool


class MapPanOdometry:
    """追踪 M 地图默认居中后 Min/Max 缩放阶段的 WASD 平移累计并生成象限搜索边界。"""

    MIN_ZOOM_CELLS_PER_MS_X: float = 0.48
    MIN_ZOOM_CELLS_PER_MS_Y: float = 0.40
    MAX_ZOOM_CELLS_PER_MS_X: float = 0.28
    MAX_ZOOM_CELLS_PER_MS_Y: float = 0.26
    MIN_ZOOM_VIEWPORT_CELLS_X: float = 148.0
    MIN_ZOOM_VIEWPORT_CELLS_Y: float = 92.0
    MAX_ZOOM_VIEWPORT_CELLS_X: float = 79.0
    MAX_ZOOM_VIEWPORT_CELLS_Y: float = 49.5

    def __init__(self, width_cells: float = 208.0, height_cells: float = 144.0) -> None:
        if width_cells <= 0.0 or height_cells <= 0.0:
            raise ValueError("MapPanOdometry 网格宽高必须为正。")
        self.width_cells = float(width_cells)
        self.height_cells = float(height_cells)
        self._cam_col: float = self.width_cells * 0.5
        self._cam_row: float = self.height_cells * 0.5
        self._steps: list[MapPanStep] = []
        self.net_hold_x_ms: int = 0
        self.net_hold_y_ms: int = 0

    @property
    def steps(self) -> tuple[MapPanStep, ...]:
        return tuple(self._steps)

    @property
    def estimated_camera_center(self) -> GridPoint:
        return GridPoint(col=self._cam_col, row=self._cam_row)

    @staticmethod
    def _parse_key_axes(keys: str | Sequence[str]) -> tuple[int, int, str]:
        tokens: list[str]
        if isinstance(keys, str):
            low = keys.strip().lower()
            if low in ("north", "south", "west", "east"):
                tokens = [low]
            else:
                tokens = [ch for ch in low if ch in "wasd"]
        else:
            tokens = [str(k).strip().lower() for k in keys if str(k).strip()]
        sx = 0
        sy = 0
        norm_letters: list[str] = []
        for tok in tokens:
            if tok in ("d", "east"):
                sx += 1
                norm_letters.append("D")
            elif tok in ("a", "west"):
                sx -= 1
                norm_letters.append("A")
            elif tok in ("s", "south"):
                sy += 1
                norm_letters.append("S")
            elif tok in ("w", "north"):
                sy -= 1
                norm_letters.append("W")
        sx = max(-1, min(1, sx))
        sy = max(-1, min(1, sy))
        return (sx, sy, "".join(dict.fromkeys(norm_letters)))

    def record_pan(self, keys: str | Sequence[str], hold_ms: float, *, is_max_zoom: bool) -> None:
        ms = int(round(float(hold_ms)))
        if ms <= 0:
            return
        sx, sy, label = self._parse_key_axes(keys)
        if sx == 0 and sy == 0:
            return

        self._steps.append(MapPanStep(keys=label, hold_ms=ms, is_max_zoom=bool(is_max_zoom)))
        self.net_hold_x_ms += sx * ms
        self.net_hold_y_ms += sy * ms

        diag_scale = 0.78 if (sx != 0 and sy != 0) else 1.0
        rate_x = self.MAX_ZOOM_CELLS_PER_MS_X if is_max_zoom else self.MIN_ZOOM_CELLS_PER_MS_X
        rate_y = self.MAX_ZOOM_CELLS_PER_MS_Y if is_max_zoom else self.MIN_ZOOM_CELLS_PER_MS_Y

        margin_x = min(self.width_cells * 0.12, 18.0)
        margin_y = min(self.height_cells * 0.12, 18.0)
        self._cam_col = max(
            margin_x,
            min(max(margin_x, self.width_cells - margin_x), self._cam_col + sx * ms * rate_x * diag_scale),
        )
        self._cam_row = max(
            margin_y,
            min(max(margin_y, self.height_cells - margin_y), self._cam_row + sy * ms * rate_y * diag_scale),
        )

    def estimate_player_cell(
        self,
        anchor_uv: Uv,
        *,
        is_max_zoom: bool,
        target_center: Uv = (0.50, 0.43),
    ) -> GridPoint:
        view_w = self.MAX_ZOOM_VIEWPORT_CELLS_X if is_max_zoom else self.MIN_ZOOM_VIEWPORT_CELLS_X
        view_h = self.MAX_ZOOM_VIEWPORT_CELLS_Y if is_max_zoom else self.MIN_ZOOM_VIEWPORT_CELLS_Y
        col = max(0.0, min(max(0.0, self.width_cells - 1.0), self._cam_col + (anchor_uv[0] - target_center[0]) * view_w))
        row = max(0.0, min(max(0.0, self.height_cells - 1.0), self._cam_row + (anchor_uv[1] - target_center[1]) * view_h))
        return GridPoint(col=col, row=row)

    def build_search_bounds(
        self,
        anchor_uv: Uv,
        *,
        is_max_zoom: bool,
        target_center: Uv = (0.50, 0.43),
    ) -> MapSearchBounds:
        center_col = self.width_cells * 0.5
        center_row = self.height_cells * 0.5
        est = self.estimate_player_cell(anchor_uv, is_max_zoom=is_max_zoom, target_center=target_center)
        dx = est.col - center_col
        dy = est.row - center_row

        # 中轴触发阈值与重叠缓冲带：确保靠近中轴的角色不被误剪，同时物理剪除对称反象限。
        commit_x = max(8.0, min(15.0, self.width_cells * 0.07))
        commit_y = max(8.0, min(15.0, self.height_cells * 0.07))
        buffer_x = max(10.0, min(24.0, self.width_cells * 0.12))
        buffer_y = max(10.0, min(24.0, self.height_cells * 0.12))

        min_col, max_col = 0.0, self.width_cells
        min_row, max_row = 0.0, self.height_cells
        h_tag = ""
        v_tag = ""

        if dx <= -commit_x:
            max_col = min(self.width_cells, center_col + buffer_x)
            h_tag = "W"
        elif dx >= commit_x:
            min_col = max(0.0, center_col - buffer_x)
            h_tag = "E"

        if dy <= -commit_y:
            max_row = min(self.height_cells, center_row + buffer_y)
            v_tag = "N"
        elif dy >= commit_y:
            min_row = max(0.0, center_row - buffer_y)
            v_tag = "S"

        label = (v_tag + h_tag) or "Center"
        return MapSearchBounds(
            min_col=min_col,
            max_col=max_col,
            min_row=min_row,
            max_row=max_row,
            coarse_center=est,
            quadrant_label=label,
        )


# ---------------------------------------------------------------------------
# 4. AtlasRegistration：单尺度三级配准 + 16×16 加载网格开关差分
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _GridChunkCandidate:
    kx: int
    ky: int
    col: float
    row: float
    rgb: float
    grad: float
    fused: float
    rank: float
    dist_to_prior: float


class AtlasRegistration:
    """单尺度底图配准引擎：RGB -> RGB+Sobel 梯度融合 -> 16×16 加载网格开关差分。"""

    REGISTRATION_VIEW_ROI: UvRect = (0.200, 0.120, 0.800, 0.675)
    DEFAULT_MIN_SCORE: float = 0.65
    DEFAULT_MIN_PEAK_MARGIN: float = 0.04
    DEFAULT_MIN_TEXTURE_STDDEV: float = 8.0
    DEFAULT_MIN_GRADIENT_MEAN: float = 3.0
    CHUNK_CELLS: int = 16
    CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM: float = 0.0225
    CN_PERSPECTIVE_ASPECT_Y_OVER_X: float = 0.895
    ATLAS_DOWNSAMPLE: float = 0.25
    OCEAN_IMPLAUSIBLE_PENALTY: float = 0.18
    PRIOR_DISTANCE_PENALTY_WEIGHT: float = 0.08

    def __init__(self, *, atlas_downsample: float = ATLAS_DOWNSAMPLE) -> None:
        if not math.isfinite(atlas_downsample) or not (0.05 <= atlas_downsample <= 1.0):
            raise ValueError("atlas_downsample 必须在 [0.05, 1.0] 范围内。")
        self.atlas_downsample = float(atlas_downsample)

    @classmethod
    def build_aspect_normalized_default_projection(
        cls,
        viewport_width: int,
        viewport_height: int,
        atlas_meta: AtlasMeta,
    ) -> MaxZoomProjection:
        """按视口宽高比和底图 `pixels_per_cell` 构建分辨率无关的单尺度最大缩放投影。"""
        if (
            viewport_width <= 0
            or viewport_height <= 0
            or not math.isfinite(atlas_meta.pixels_per_cell)
            or atlas_meta.pixels_per_cell <= 0.0
        ):
            raise LocalizationError("projection_missing", "Invalid viewport or atlas scale.")
        aspect = float(viewport_width) / float(viewport_height)
        atlas_px_per_w = (aspect / cls.CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM) * atlas_meta.pixels_per_cell
        atlas_px_per_h = (
            1.0 / (cls.CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM * cls.CN_PERSPECTIVE_ASPECT_Y_OVER_X)
        ) * atlas_meta.pixels_per_cell
        return MaxZoomProjection(
            viewport_width=int(viewport_width),
            viewport_height=int(viewport_height),
            projection_id="cn-aspect-default",
            atlas_pixels_per_screen_width=atlas_px_per_w,
            atlas_pixels_per_screen_height=atlas_px_per_h,
            scale_y_ratio=1.01,
        )

    @classmethod
    def try_extract_grid_diff_lines(
        cls,
        no_grid_bgr: Frame | None,
        grid_bgr: Frame | None,
        *,
        expected_delta_x_norm: float | None = None,
        expected_delta_y_norm: float | None = None,
    ) -> GridDiffLines | None:
        """从同视点 `(plain, grid)` 开关帧差中提取相邻 16 格绿色区块网格线。"""
        if (
            no_grid_bgr is None
            or grid_bgr is None
            or no_grid_bgr.size == 0
            or grid_bgr.size == 0
            or no_grid_bgr.shape != grid_bgr.shape
            or no_grid_bgr.ndim != 3
        ):
            return None
        h, w = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        abs_diff = cv2.absdiff(grid_bgr, no_grid_bgr).astype(np.float32)
        mean_diff = np.clip(abs_diff.mean(axis=2) - 7.0, 0.0, 50.0)

        y_rect = _try_pixel_rect(w, h, (0.165, 0.119, 0.849, 0.731))
        if y_rect is None:
            return None
        yx, yy, yw, yh = y_rect
        y_profile = mean_diff[yy : yy + yh, yx : yx + yw].mean(axis=1).astype(np.float64)
        y_peaks = [
            p
            for p in cls._find_peaks(y_profile, 5, max(4, int(round(h * 0.10))))
            if p[1] > 2.5
        ]
        y_peaks.sort(key=lambda p: p[0])
        if len(y_peaks) < 2:
            return None

        y_rad = max(2, int(round(h * 0.009)))
        row_lines = [cls._refine_centroid(y_profile, idx, y_rad) + yy for idx, _ in y_peaks]
        row0_px, row1_px = cls._select_best_adjacent_pair(
            row_lines,
            expected_delta_y_norm * h if expected_delta_y_norm is not None else None,
        )

        x_rect = _try_pixel_rect(w, h, (0.285, 0.125, 0.730, 0.674))
        if x_rect is None:
            return None
        xx, xy, xw, xh = x_rect
        x_field = mean_diff[xy : xy + xh, xx : xx + xw].copy()
        band = max(2, int(round(h * 0.011)))
        for ry in row_lines:
            r0 = max(0, min(xh, int(round(ry - xy - band))))
            r1 = max(0, min(xh, int(round(ry - xy + band))))
            if r1 > r0:
                x_field[r0:r1, :] = 0.0

        x_profile = x_field.mean(axis=0).astype(np.float64)
        all_x_peaks = [
            p
            for p in cls._find_peaks(x_profile, 5, max(4, int(round(w * 0.088))))
            if p[1] > 1.0
        ]
        all_x_peaks.sort(key=lambda p: p[0])
        if len(all_x_peaks) < 2:
            return None

        x_peaks = cls._select_best_peak_pair(
            all_x_peaks,
            expected_delta_x_norm * w if expected_delta_x_norm is not None else None,
        )
        seg_h = max(4, int(round(h * 0.052)))
        step_h = max(4, int(round(h * 0.046)))
        rad = max(3, int(round(w * 0.014)))

        fitted_cols: list[tuple[float, float]] = []
        for xp_idx, _ in x_peaks:
            pts: list[tuple[float, float]] = []
            for k in range(0, xh - seg_h + 1, step_h):
                seg_prof = x_field[k : k + seg_h, :].mean(axis=0).astype(np.float64)
                lo = max(0, xp_idx - rad)
                hi = min(len(seg_prof) - 1, xp_idx + rad)
                local_max = float(np.max(seg_prof[lo : hi + 1])) if hi >= lo else 0.0
                if local_max > 2.0:
                    x_pos = cls._refine_centroid(seg_prof, xp_idx, rad) + xx
                    y_pos = xy + k + seg_h * 0.5
                    pts.append((y_pos / float(h), x_pos / float(w)))
            if len(pts) < 2:
                return None
            fitted_cols.append(cls._fit_line(pts))

        return GridDiffLines(
            x0_intercept_norm=fitted_cols[0][0],
            x0_slope_per_y_norm=fitted_cols[0][1],
            x1_intercept_norm=fitted_cols[1][0],
            x1_slope_per_y_norm=fitted_cols[1][1],
            y0_norm=row0_px / float(h),
            y1_norm=row1_px / float(h),
        )

    @classmethod
    def try_calibrate_projection_from_grid_diff(
        cls,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        atlas_meta: AtlasMeta,
        *,
        reference_projection: MaxZoomProjection | None = None,
    ) -> MaxZoomProjection | None:
        """从 `(plain, grid)` 帧差直接标定当前视口的单尺度 `MaxZoomProjection`。"""
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            return None
        fh, fw = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        exp_dx: float | None = None
        exp_dy: float | None = None
        if reference_projection is not None and reference_projection.matches_viewport(fw, fh):
            exp_dx = (cls.CHUNK_CELLS * atlas_meta.pixels_per_cell) / reference_projection.atlas_pixels_per_screen_width
            exp_dy = (cls.CHUNK_CELLS * atlas_meta.pixels_per_cell) / (
                reference_projection.atlas_pixels_per_screen_height * reference_projection.scale_y_ratio
            )

        lines = cls.try_extract_grid_diff_lines(
            no_grid_bgr, grid_bgr, expected_delta_x_norm=exp_dx, expected_delta_y_norm=exp_dy
        )
        if lines is None:
            return None
        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        dx = (lines.x1_intercept_norm + lines.x1_slope_per_y_norm * mid_y) - (
            lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        )
        dy = lines.y1_norm - lines.y0_norm
        if not (math.isfinite(dx) and math.isfinite(dy) and dx > 0.04 and dy > 0.04):
            return None
        if exp_dx is not None and exp_dy is not None:
            rx = dx / exp_dx
            ry = dy / exp_dy
            if not (0.72 <= rx <= 1.28 and 0.72 <= ry <= 1.28):
                return None
        return MaxZoomProjection(
            viewport_width=fw,
            viewport_height=fh,
            projection_id="grid-diff-calibrated",
            atlas_pixels_per_screen_width=(cls.CHUNK_CELLS / dx) * atlas_meta.pixels_per_cell,
            atlas_pixels_per_screen_height=(cls.CHUNK_CELLS / dy) * atlas_meta.pixels_per_cell,
            scale_y_ratio=1.0,
        )

    @classmethod
    def try_fit_grid_diff(
        cls,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        coarse_projector: Callable[[Uv], GridPoint],
        *,
        expected_delta_x_norm: float | None = None,
        expected_delta_y_norm: float | None = None,
    ) -> PerspectiveGridFit | None:
        """结合粗配准映射把帧差绿线对齐到整 16 格区块编号，产出局部透视模型。"""
        lines = cls.try_extract_grid_diff_lines(
            no_grid_bgr,
            grid_bgr,
            expected_delta_x_norm=expected_delta_x_norm,
            expected_delta_y_norm=expected_delta_y_norm,
        )
        if lines is None:
            return None
        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        x0_mid = lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        col0 = round(coarse_projector((x0_mid, mid_y)).col / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        row0 = round(coarse_projector((0.5, lines.y0_norm)).row / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        row1 = round(coarse_projector((0.5, lines.y1_norm)).row / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        if abs((row1 - row0) - cls.CHUNK_CELLS) > 1e-6:
            return None
        return PerspectiveGridFit(
            col0=float(col0),
            col_span=float(cls.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=float(row0),
            row1=float(row1),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )

    @classmethod
    def has_sufficient_texture(cls, bgr: Frame) -> tuple[bool, float, float]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        stddev = float(np.std(gray.astype(np.float32)))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        energy = float(np.mean(mag))
        ok = stddev >= cls.DEFAULT_MIN_TEXTURE_STDDEV and math.isfinite(energy) and energy >= cls.DEFAULT_MIN_GRADIENT_MEAN
        return (ok, stddev, energy)

    @staticmethod
    def _prepare_masked_view(
        frame_bgr: Frame,
        view_rect: tuple[int, int, int, int],
        nameplate_box: UvRect | None,
    ) -> tuple[Frame, int]:
        vx, vy, vw, vh = view_rect
        crop = frame_bgr[vy : vy + vh, vx : vx + vw].copy()
        valid_pixels = vw * vh
        if nameplate_box is not None:
            fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            plate_rect = _try_pixel_rect(fw, fh, nameplate_box)
            if plate_rect is not None:
                px, py, pw, ph = plate_rect
                lx0 = max(0, px - vx)
                ly0 = max(0, py - vy)
                lx1 = min(vw, px + pw - vx)
                ly1 = min(vh, py + ph - vy)
                if lx1 > lx0 and ly1 > ly0:
                    valid_pixels -= (lx1 - lx0) * (ly1 - ly0)
                    mean_bgr = tuple(int(round(v)) for v in cv2.mean(crop)[:3])
                    cv2.rectangle(crop, (lx0, ly0), (lx1 - 1, ly1 - 1), mean_bgr, -1)
        return (crop, valid_pixels)

    def _build_work_mats(
        self,
        atlas_bgr: Frame,
        view_crop: Frame,
        view_rect: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        projection: MaxZoomProjection,
    ) -> tuple[Frame, Frame] | None:
        ah, aw = int(atlas_bgr.shape[0]), int(atlas_bgr.shape[1])
        work_w = max(8, int(round(aw * self.atlas_downsample)))
        work_h = max(8, int(round(ah * self.atlas_downsample)))
        _, _, vw, vh = view_rect
        view_norm_w = vw / float(frame_w)
        view_norm_h = vh / float(frame_h)
        tpl_w = max(8, int(round(view_norm_w * projection.atlas_pixels_per_screen_width * self.atlas_downsample)))
        tpl_h = max(
            8,
            int(
                round(
                    view_norm_h
                    * projection.atlas_pixels_per_screen_height
                    * projection.scale_y_ratio
                    * self.atlas_downsample
                )
            ),
        )
        if tpl_w >= work_w or tpl_h >= work_h:
            return None
        work_atlas = cv2.resize(atlas_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        template = cv2.resize(view_crop, (tpl_w, tpl_h), interpolation=cv2.INTER_AREA)
        return (work_atlas, template)

    @staticmethod
    def _compute_gradient_feature(bgr: Frame) -> NDArray[np.float32]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        blurred = cv2.GaussianBlur(gray, (3, 3), 0.0)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return cv2.GaussianBlur(mag, (3, 3), 0.0).astype(np.float32)

    @staticmethod
    def _mask_outside_rect(scores: NDArray[np.float32], allowed: tuple[int, int, int, int]) -> None:
        ax, ay, aw, ah = allowed
        sh, sw = scores.shape
        if aw <= 0 or ah <= 0:
            scores.fill(-1.0)
            return
        if ax == 0 and ay == 0 and aw == sw and ah == sh:
            return
        if ay > 0:
            scores[:ay, :] = -1.0
        if ay + ah < sh:
            scores[ay + ah :, :] = -1.0
        if ax > 0:
            scores[ay : ay + ah, :ax] = -1.0
        if ax + aw < sw:
            scores[ay : ay + ah, ax + aw :] = -1.0

    def _compute_masked_scores(
        self,
        work_atlas: Frame,
        template: Frame,
        atlas_meta: AtlasMeta,
        anchor_in_view_x: float,
        anchor_in_view_y: float,
        search_bounds: MapSearchBounds | None,
    ) -> tuple[NDArray[np.float32], tuple[int, int, int, int]]:
        scores = cv2.matchTemplate(work_atlas, template, cv2.TM_CCOEFF_NORMED).astype(np.float32)
        scores = np.where(np.isfinite(scores), scores, -1.0).astype(np.float32)
        sh, sw = scores.shape
        allowed = (0, 0, sw, sh)
        if search_bounds is not None and search_bounds.is_valid:
            cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
            tpl_h, tpl_w = template.shape[:2]
            min_x = int(math.floor((search_bounds.min_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
            max_x = int(math.ceil((search_bounds.max_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
            min_y = int(math.floor((search_bounds.min_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
            max_y = int(math.ceil((search_bounds.max_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
            cx0 = max(0, min_x)
            cy0 = max(0, min_y)
            cx1 = min(sw, max_x + 1)
            cy1 = min(sh, max_y + 1)
            if cx1 > cx0 and cy1 > cy0:
                allowed = (cx0, cy0, cx1 - cx0, cy1 - cy0)
                self._mask_outside_rect(scores, allowed)
            else:
                scores.fill(-1.0)
                allowed = (0, 0, 0, 0)
        return (scores, allowed)

    @staticmethod
    def _top_two_peaks(scores: NDArray[np.float32], suppress_radius: int) -> tuple[float, float, tuple[int, int]]:
        _, best_val, _, best_loc = cv2.minMaxLoc(scores)
        bx, by = int(best_loc[0]), int(best_loc[1])
        suppressed = scores.copy()
        sh, sw = suppressed.shape
        x0 = max(0, bx - suppress_radius)
        y0 = max(0, by - suppress_radius)
        x1 = min(sw, bx + suppress_radius + 1)
        y1 = min(sh, by + suppress_radius + 1)
        if x1 > x0 and y1 > y0:
            suppressed[y0:y1, x0:x1] = -1.0
        _, second_val, _, _ = cv2.minMaxLoc(suppressed)
        b = float(best_val) if math.isfinite(best_val) else -1.0
        s = float(second_val) if math.isfinite(second_val) else -1.0
        return (b, s, (bx, by))

    def _evaluate_score_map(
        self,
        scores: NDArray[np.float32],
        allowed: tuple[int, int, int, int],
        tpl_w: int,
        tpl_h: int,
        atlas_meta: AtlasMeta,
        prior_cell: GridPoint | None,
        anchor_in_view_x: float,
        anchor_in_view_y: float,
        max_prior_radius_cells: float | None,
        bounded_min_raw: float,
    ) -> tuple[float, float, tuple[int, int]]:
        ax, ay, aw, ah = allowed
        if aw <= 0 or ah <= 0:
            return (-1.0, -1.0, (0, 0))

        if prior_cell is not None:
            cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
            prior_x = (prior_cell.col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px
            prior_y = (prior_cell.row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px
            px = int(round(prior_x - anchor_in_view_x * tpl_w))
            py = int(round(prior_y - anchor_in_view_y * tpl_h))

            if max_prior_radius_cells is not None and math.isfinite(max_prior_radius_cells) and max_prior_radius_cells > 0.0:
                bound_rad = max(8, int(round(max_prior_radius_cells * cells_to_px)))
                bx0 = max(ax, px - bound_rad)
                by0 = max(ay, py - bound_rad)
                bx1 = min(ax + aw, px + bound_rad + 1)
                by1 = min(ay + ah, py + bound_rad + 1)
                if bx1 - bx0 > 4 and by1 - by0 > 4:
                    local = scores[by0:by1, bx0:bx1].astype(np.float64)
                    valid = np.isfinite(local) & (local > -0.99)
                    ys = (np.arange(by0, by1, dtype=np.float64) - py) / max(1e-6, cells_to_px)
                    xs = (np.arange(bx0, bx1, dtype=np.float64) - px) / max(1e-6, cells_to_px)
                    dist_ratio = np.hypot(xs[None, :], ys[:, None]) / float(max_prior_radius_cells)
                    eligible = valid & (dist_ratio <= 1.05)
                    if not np.any(eligible):
                        return (-1.0, -1.0, (0, 0))
                    # 对称先验窗口内施加 -0.08 * distRatio^2 距离偏好，打破对称地标平局而不压制真实强峰。
                    rank_map = np.where(
                        eligible,
                        local - self.PRIOR_DISTANCE_PENALTY_WEIGHT * (dist_ratio ** 2),
                        -np.inf,
                    )
                    flat_idx = int(np.argmax(rank_map))
                    best_r, best_c = divmod(flat_idx, local.shape[1])
                    best_raw = float(local[best_r, best_c])
                    best_pt = (bx0 + best_c, by0 + best_r)
                    bg_mean = float(np.mean(local[valid])) if np.any(valid) else 0.0
                    if math.isfinite(best_raw) and best_raw >= bounded_min_raw and (best_raw - bg_mean) >= 0.10:
                        return (best_raw, min(best_raw - self.DEFAULT_MIN_PEAK_MARGIN, bg_mean), best_pt)
                    return (best_raw, best_raw, best_pt)
                return (-1.0, -1.0, (0, 0))

            near_rad = max(10, int(round(10.0 * cells_to_px)))
            nx0, ny0 = max(ax, px - near_rad), max(ay, py - near_rad)
            nx1, ny1 = min(ax + aw, px + near_rad), min(ay + ah, py + near_rad)
            if nx1 - nx0 > 4 and ny1 - ny0 > 4:
                near_sub = scores[ny0:ny1, nx0:nx1]
                _, nv, _, npt = cv2.minMaxLoc(near_sub)
                _, gbest, _, _ = cv2.minMaxLoc(scores)
                if math.isfinite(nv) and float(nv) >= self.DEFAULT_MIN_SCORE and float(nv) >= float(gbest) - 0.08:
                    return (float(nv), float(nv) - self.DEFAULT_MIN_PEAK_MARGIN, (nx0 + int(npt[0]), ny0 + int(npt[1])))

            rad = max(16, min(tpl_w, tpl_h) // 2)
            lx0, ly0 = max(ax, px - rad), max(ay, py - rad)
            lx1, ly1 = min(ax + aw, px + rad), min(ay + ah, py + rad)
            if lx1 - lx0 > 8 and ly1 - ly0 > 8:
                lv, l2, lpt = self._top_two_peaks(scores[ly0:ly1, lx0:lx1], max(4, min(tpl_w, tpl_h) // 6))
                local_margin = min(self.DEFAULT_MIN_PEAK_MARGIN, 0.025) if lv >= 0.78 else self.DEFAULT_MIN_PEAK_MARGIN
                if lv >= self.DEFAULT_MIN_SCORE and (lv - l2) >= local_margin:
                    return (lv, l2, (lx0 + lpt[0], ly0 + lpt[1]))

        return self._top_two_peaks(scores, max(6, min(tpl_w, tpl_h) // 5))

    def register(
        self,
        max_zoom_frame_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        projection: MaxZoomProjection,
        anchor_uv: Uv,
        *,
        nameplate_box: UvRect | None = None,
        perspective_grid: PerspectiveGridFit | None = None,
        prior_cell: GridPoint | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
        min_peak_margin: float = DEFAULT_MIN_PEAK_MARGIN,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
    ) -> RegistrationResult:
        """执行 Stage 1（纯 RGB）与 Stage 2（`0.55*RGB + 0.45*SobelGradMag`）单尺度底图配准。"""
        if max_zoom_frame_bgr.size == 0 or atlas_bgr.size == 0:
            raise LocalizationError("projection_missing", "Frame or atlas is empty.")
        fh, fw = int(max_zoom_frame_bgr.shape[0]), int(max_zoom_frame_bgr.shape[1])
        if not projection.matches_viewport(fw, fh):
            raise LocalizationError("projection_missing", "Projection does not match current viewport.")
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            raise LocalizationError("projection_missing", "Invalid atlas pixels_per_cell.")
        view_rect = _try_pixel_rect(fw, fh, self.REGISTRATION_VIEW_ROI)
        if view_rect is None:
            raise LocalizationError("projection_missing", "Invalid registration ROI.")

        view_crop, valid_pixels = self._prepare_masked_view(max_zoom_frame_bgr, view_rect, nameplate_box)
        textured, stddev, energy = self.has_sufficient_texture(view_crop)
        if not textured:
            raise LocalizationError(
                "weak_texture",
                f"Insufficient texture before matching: std={stddev:.2f}, energy={energy:.2f}, valid={valid_pixels}",
            )

        work_pair = self._build_work_mats(atlas_bgr, view_crop, view_rect, fw, fh, projection)
        if work_pair is None:
            raise LocalizationError("projection_missing", "Calibrated template exceeds atlas dimensions.")
        work_atlas, template = work_pair
        tpl_h, tpl_w = template.shape[:2]

        vx, vy, vw, vh = view_rect
        anchor_in_view_x = (anchor_uv[0] * fw - vx) / float(vw)
        anchor_in_view_y = (anchor_uv[1] * fh - vy) / float(vh)
        atlas_w_cells = atlas_meta.width_cells or (atlas_bgr.shape[1] / atlas_meta.pixels_per_cell)
        atlas_h_cells = atlas_meta.height_cells or (atlas_bgr.shape[0] / atlas_meta.pixels_per_cell)
        quadrant_constrained = search_bounds is not None and search_bounds.is_constrained(atlas_w_cells, atlas_h_cells)

        rgb_scores, allowed = self._compute_masked_scores(
            work_atlas, template, atlas_meta, anchor_in_view_x, anchor_in_view_y, search_bounds
        )
        best_val, second_val, best_loc = self._evaluate_score_map(
            rgb_scores,
            allowed,
            tpl_w,
            tpl_h,
            atlas_meta,
            prior_cell,
            anchor_in_view_x,
            anchor_in_view_y,
            max_prior_radius_cells,
            bounded_min_raw=0.58,
        )
        margin = best_val - second_val
        eff_min_score = min(min_score, 0.58) if (max_prior_radius_cells is not None and prior_cell is not None) else min_score
        eff_min_margin = min(min_peak_margin, 0.025) if best_val >= 0.78 else min_peak_margin
        strong_distinct = (best_val >= 0.56 and margin >= 0.18) or (
            quadrant_constrained and best_val >= 0.54 and margin >= 0.10
        )

        accepted = strong_distinct or (best_val >= eff_min_score and margin >= eff_min_margin)
        final_score = best_val
        final_margin = margin
        final_loc = best_loc
        stage: Literal["rgb", "rgb_grad_fused", "grid_diff"] = "rgb"

        if not accepted:
            atlas_grad = self._compute_gradient_feature(work_atlas)
            tpl_grad = self._compute_gradient_feature(template)
            grad_scores = cv2.matchTemplate(atlas_grad, tpl_grad, cv2.TM_CCOEFF_NORMED).astype(np.float32)
            grad_scores = np.where(np.isfinite(grad_scores), grad_scores, -1.0).astype(np.float32)
            fused_scores = (0.55 * rgb_scores + 0.45 * grad_scores).astype(np.float32)
            self._mask_outside_rect(fused_scores, allowed)

            fused_bounded_min = 0.46 if (quadrant_constrained or prior_cell is not None) else 0.55
            f_best, f_second, f_loc = self._evaluate_score_map(
                fused_scores,
                allowed,
                tpl_w,
                tpl_h,
                atlas_meta,
                prior_cell,
                anchor_in_view_x,
                anchor_in_view_y,
                max_prior_radius_cells,
                bounded_min_raw=fused_bounded_min,
            )
            f_margin = f_best - f_second
            rgb_at_fused = (
                float(rgb_scores[f_loc[1], f_loc[0]])
                if (0 <= f_loc[1] < rgb_scores.shape[0] and 0 <= f_loc[0] < rgb_scores.shape[1])
                else -1.0
            )
            if quadrant_constrained or (prior_cell is not None and max_prior_radius_cells is not None):
                fused_ok = (
                    (f_best >= 0.60 and f_margin >= 0.04 and rgb_at_fused >= 0.50)
                    or (f_best >= 0.48 and f_margin >= 0.06 and rgb_at_fused >= 0.30)
                    or (f_best >= 0.44 and f_margin >= 0.14 and rgb_at_fused >= 0.28)
                )
            else:
                fused_ok = (f_best >= 0.66 and f_margin >= 0.05 and rgb_at_fused >= 0.54) or (
                    f_best >= 0.58 and f_margin >= 0.08 and rgb_at_fused >= 0.40
                )

            if fused_ok:
                accepted = True
                final_score = max(f_best, rgb_at_fused)
                final_margin = f_margin
                final_loc = f_loc
                stage = "rgb_grad_fused"

        if not accepted:
            raise LocalizationError(
                "weak_texture",
                f"Registration rejected: score={best_val:.3f}, second={second_val:.3f}, margin={margin:.3f}",
            )

        atlas_x = (final_loc[0] + anchor_in_view_x * tpl_w) / self.atlas_downsample
        atlas_y = (final_loc[1] + anchor_in_view_y * tpl_h) / self.atlas_downsample
        coarse = GridPoint(
            col=atlas_meta.grid_at_pixel_zero.col + atlas_x / atlas_meta.pixels_per_cell,
            row=atlas_meta.grid_at_pixel_zero.row + atlas_y / atlas_meta.pixels_per_cell,
        )
        if perspective_grid is not None:
            refined = perspective_grid.project(anchor_uv)
            return RegistrationResult(
                point=refined,
                score=final_score,
                second_peak_margin=final_margin,
                error_cells=0.35,
                used_perspective_grid=True,
                stage=stage,
            )
        return RegistrationResult(
            point=coarse,
            score=final_score,
            second_peak_margin=final_margin,
            error_cells=0.60,
            used_perspective_grid=False,
            stage=stage,
        )

    def try_resolve_from_grid_diff(
        self,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        projection: MaxZoomProjection,
        anchor_uv: Uv,
        *,
        nameplate_box: UvRect | None = None,
        prior_cell: GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
        world_size_cells: tuple[float, float] | None = None,
        is_plausible_cell: Callable[[int, int], bool] | None = None,
    ) -> RegistrationResult | None:
        """Stage 3：由 `(plain, grid)` 锁死亚块偏移 `(col % 16, row % 16)`，仅在稀疏 16 格周期候选 chunk 枚举打分。"""
        if no_grid_bgr.size == 0 or grid_bgr.size == 0 or atlas_bgr.size == 0:
            return None
        fh, fw = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        if not projection.matches_viewport(fw, fh):
            return None
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            return None

        exp_dx = (self.CHUNK_CELLS * atlas_meta.pixels_per_cell) / projection.atlas_pixels_per_screen_width
        exp_dy = (self.CHUNK_CELLS * atlas_meta.pixels_per_cell) / (
            projection.atlas_pixels_per_screen_height * projection.scale_y_ratio
        )
        lines = self.try_extract_grid_diff_lines(
            no_grid_bgr, grid_bgr, expected_delta_x_norm=exp_dx, expected_delta_y_norm=exp_dy
        )
        if lines is None:
            return None

        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        dx = (lines.x1_intercept_norm + lines.x1_slope_per_y_norm * mid_y) - (
            lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        )
        dy = lines.y1_norm - lines.y0_norm
        if not (0.72 <= dx / exp_dx <= 1.28 and 0.72 <= dy / exp_dy <= 1.28):
            return None

        rel_fit = PerspectiveGridFit(
            col0=0.0,
            col_span=float(self.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=0.0,
            row1=float(self.CHUNK_CELLS),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )
        try:
            rel = rel_fit.project(anchor_uv)
        except LocalizationError:
            return None
        if not (math.isfinite(rel.col) and math.isfinite(rel.row)):
            return None

        view_rect = _try_pixel_rect(fw, fh, self.REGISTRATION_VIEW_ROI)
        if view_rect is None:
            return None
        view_crop, _ = self._prepare_masked_view(no_grid_bgr, view_rect, nameplate_box)
        work_pair = self._build_work_mats(atlas_bgr, view_crop, view_rect, fw, fh, projection)
        if work_pair is None:
            return None
        work_atlas, template = work_pair
        tpl_h, tpl_w = template.shape[:2]
        vx, vy, vw, vh = view_rect
        anchor_in_view_x = (anchor_uv[0] * fw - vx) / float(vw)
        anchor_in_view_y = (anchor_uv[1] * fh - vy) / float(vh)

        rgb_scores, allowed = self._compute_masked_scores(
            work_atlas, template, atlas_meta, anchor_in_view_x, anchor_in_view_y, search_bounds
        )
        atlas_grad = self._compute_gradient_feature(work_atlas)
        tpl_grad = self._compute_gradient_feature(template)
        grad_scores = cv2.matchTemplate(atlas_grad, tpl_grad, cv2.TM_CCOEFF_NORMED).astype(np.float32)
        grad_scores = np.where(np.isfinite(grad_scores), grad_scores, -1.0).astype(np.float32)
        self._mask_outside_rect(grad_scores, allowed)

        world_w = (
            float(world_size_cells[0])
            if world_size_cells is not None
            else float(atlas_meta.width_cells or (atlas_bgr.shape[1] / atlas_meta.pixels_per_cell))
        )
        world_h = (
            float(world_size_cells[1])
            if world_size_cells is not None
            else float(atlas_meta.height_cells or (atlas_bgr.shape[0] / atlas_meta.pixels_per_cell))
        )
        min_col, max_col = 0.0, world_w - 1.0
        min_row, max_row = 0.0, world_h - 1.0
        if search_bounds is not None and search_bounds.is_valid:
            min_col = max(min_col, search_bounds.min_col)
            max_col = min(max_col, search_bounds.max_col)
            min_row = max(min_row, search_bounds.min_row)
            max_row = min(max_row, search_bounds.max_row)
        if prior_cell is not None and max_prior_radius_cells is not None and math.isfinite(max_prior_radius_cells) and max_prior_radius_cells > 0.0:
            min_col = max(min_col, prior_cell.col - max_prior_radius_cells - 1.0)
            max_col = min(max_col, prior_cell.col + max_prior_radius_cells + 1.0)
            min_row = max(min_row, prior_cell.row - max_prior_radius_cells - 1.0)
            max_row = min(max_row, prior_cell.row + max_prior_radius_cells + 1.0)
        if max_col < min_col or max_row < min_row:
            return None

        kx_min = int(math.ceil((min_col - rel.col) / self.CHUNK_CELLS))
        kx_max = int(math.floor((max_col - rel.col) / self.CHUNK_CELLS))
        ky_min = int(math.ceil((min_row - rel.row) / self.CHUNK_CELLS))
        ky_max = int(math.floor((max_row - rel.row) / self.CHUNK_CELLS))

        ax, ay, aw, ah = allowed
        cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
        candidates: list[_GridChunkCandidate] = []
        for ky in range(ky_min, ky_max + 1):
            cand_row = ky * self.CHUNK_CELLS + rel.row
            if not (min_row <= cand_row <= max_row):
                continue
            for kx in range(kx_min, kx_max + 1):
                cand_col = kx * self.CHUNK_CELLS + rel.col
                if not (min_col <= cand_col <= max_col):
                    continue
                dist_to_prior = (
                    math.hypot(cand_col - prior_cell.col, cand_row - prior_cell.row)
                    if prior_cell is not None
                    else float("nan")
                )
                if (
                    prior_cell is not None
                    and max_prior_radius_cells is not None
                    and dist_to_prior > max_prior_radius_cells + 1.0
                ):
                    continue

                tx = int(round((cand_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
                ty = int(round((cand_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
                if tx < -2 or ty < -2 or tx >= rgb_scores.shape[1] + 2 or ty >= rgb_scores.shape[0] + 2:
                    continue
                sx0 = max(ax, tx - 2)
                sy0 = max(ay, ty - 2)
                sx1 = min(ax + aw, tx + 3)
                sy1 = min(ay + ah, ty + 3)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue

                rgb_max = float(np.max(rgb_scores[sy0:sy1, sx0:sx1]))
                grad_max = float(np.max(grad_scores[sy0:sy1, sx0:sx1]))
                if not math.isfinite(rgb_max):
                    rgb_max = -1.0
                if not math.isfinite(grad_max):
                    grad_max = -1.0
                fused = 0.55 * rgb_max + 0.45 * grad_max
                rank = fused
                if prior_cell is not None:
                    norm_dist = dist_to_prior / max(8.0, float(max_prior_radius_cells or 16.0))
                    rank -= self.PRIOR_DISTANCE_PENALTY_WEIGHT * (norm_dist ** 2)
                elif search_bounds is not None and search_bounds.coarse_center is not None:
                    dist_center = math.hypot(
                        cand_col - search_bounds.coarse_center.col,
                        cand_row - search_bounds.coarse_center.row,
                    )
                    rank -= 0.03 * min(1.0, dist_center / 64.0)

                if is_plausible_cell is not None:
                    ic = max(0, min(max(0, int(math.floor(world_w)) - 1), int(round(cand_col))))
                    ir = max(0, min(max(0, int(math.floor(world_h)) - 1), int(round(cand_row))))
                    if not is_plausible_cell(ic, ir):
                        rank -= self.OCEAN_IMPLAUSIBLE_PENALTY

                candidates.append(_GridChunkCandidate(kx, ky, cand_col, cand_row, rgb_max, grad_max, fused, rank, dist_to_prior))

        if not candidates:
            return None
        candidates.sort(key=lambda c: c.rank, reverse=True)
        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        rank_margin = (best.rank - second.rank) if second is not None else 0.25

        if prior_cell is not None:
            prior_rad = float(max_prior_radius_cells or 16.0)
            single_close = (
                len(candidates) == 1
                and best.dist_to_prior <= min(prior_rad, 10.5)
                and (best.fused >= 0.22 or best.rgb >= 0.22 or best.grad >= 0.25)
            )
            multi_clear = (best.fused >= 0.28 or best.rgb >= 0.30 or best.grad >= 0.30) and (
                second is None
                or rank_margin >= 0.025
                or (best.dist_to_prior <= 6.5 and best.fused >= second.fused - 0.03)
            )
            accepted = single_close or multi_clear
        else:
            accepted = (best.fused >= 0.34 or (best.rgb >= 0.35 and best.grad >= 0.28)) and (
                second is None or rank_margin >= 0.035
            )
        if not accepted:
            return None

        fit = PerspectiveGridFit(
            col0=float(best.kx * self.CHUNK_CELLS),
            col_span=float(self.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=float(best.ky * self.CHUNK_CELLS),
            row1=float((best.ky + 1) * self.CHUNK_CELLS),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )
        resolved = fit.project(anchor_uv)
        return RegistrationResult(
            point=resolved,
            score=max(best.rgb, best.fused),
            second_peak_margin=max(0.0, rank_margin),
            error_cells=0.35 if prior_cell is not None else 0.45,
            used_perspective_grid=True,
            stage="grid_diff",
        )

    def register_with_grid_diff(
        self,
        plain_frame_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        anchor_uv: Uv,
        *,
        grid_frame_bgr: Frame | None = None,
        projection: MaxZoomProjection | None = None,
        nameplate_box: UvRect | None = None,
        prior_cell: GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
        world_size_cells: tuple[float, float] | None = None,
        is_plausible_cell: Callable[[int, int], bool] | None = None,
    ) -> RegistrationResult:
        """统一三级配准入口：优先单尺度 RGB/梯度融合，并利用可选 `grid_frame_bgr` 精修或 Stage 3 兜底。"""
        fh, fw = int(plain_frame_bgr.shape[0]), int(plain_frame_bgr.shape[1])
        base_proj = projection or self.build_aspect_normalized_default_projection(fw, fh, atlas_meta)
        active_proj = base_proj
        if grid_frame_bgr is not None:
            calibrated = self.try_calibrate_projection_from_grid_diff(
                plain_frame_bgr, grid_frame_bgr, atlas_meta, reference_projection=base_proj
            )
            if calibrated is not None:
                active_proj = calibrated

        try:
            coarse = self.register(
                plain_frame_bgr,
                atlas_bgr,
                atlas_meta,
                active_proj,
                anchor_uv,
                nameplate_box=nameplate_box,
                prior_cell=prior_cell,
                max_prior_radius_cells=max_prior_radius_cells,
                search_bounds=search_bounds,
            )
        except LocalizationError as exc:
            if exc.reason != "weak_texture" or grid_frame_bgr is None:
                raise
            resolved = self.try_resolve_from_grid_diff(
                plain_frame_bgr,
                grid_frame_bgr,
                atlas_bgr,
                atlas_meta,
                active_proj,
                anchor_uv,
                nameplate_box=nameplate_box,
                prior_cell=prior_cell,
                max_prior_radius_cells=max_prior_radius_cells,
                search_bounds=search_bounds,
                world_size_cells=world_size_cells,
                is_plausible_cell=is_plausible_cell,
            )
            if resolved is not None:
                return resolved
            if prior_cell is not None and max_prior_radius_cells is not None:
                quad_resolved = self.try_resolve_from_grid_diff(
                    plain_frame_bgr,
                    grid_frame_bgr,
                    atlas_bgr,
                    atlas_meta,
                    active_proj,
                    anchor_uv,
                    nameplate_box=nameplate_box,
                    prior_cell=None,
                    max_prior_radius_cells=None,
                    search_bounds=search_bounds,
                    world_size_cells=world_size_cells,
                    is_plausible_cell=is_plausible_cell,
                )
                if quad_resolved is not None:
                    return quad_resolved
            raise

        if grid_frame_bgr is not None:
            # 直接基于已收敛 coarse.point 与单尺度投影做线性平移映射，避免在紧先验半径下重跑 register 被截断或抛错丢弃 coarse。
            span_cols = active_proj.atlas_pixels_per_screen_width / atlas_meta.pixels_per_cell
            span_rows = (
                active_proj.atlas_pixels_per_screen_height
                * active_proj.scale_y_ratio
                / atlas_meta.pixels_per_cell
            )
            exp_dx = self.CHUNK_CELLS / span_cols if span_cols > 1e-6 else None
            exp_dy = self.CHUNK_CELLS / span_rows if span_rows > 1e-6 else None

            def _coarse_project(uv: Uv) -> GridPoint:
                return GridPoint(
                    col=coarse.point.col + (uv[0] - anchor_uv[0]) * span_cols,
                    row=coarse.point.row + (uv[1] - anchor_uv[1]) * span_rows,
                )

            try:
                fit = self.try_fit_grid_diff(
                    plain_frame_bgr,
                    grid_frame_bgr,
                    _coarse_project,
                    expected_delta_x_norm=exp_dx,
                    expected_delta_y_norm=exp_dy,
                )
                if fit is not None:
                    return RegistrationResult(
                        point=fit.project(anchor_uv),
                        score=coarse.score,
                        second_peak_margin=coarse.second_peak_margin,
                        error_cells=0.35,
                        used_perspective_grid=True,
                        stage=coarse.stage,
                    )
            except LocalizationError:
                return coarse
        return coarse

    @staticmethod
    def _find_peaks(profile: NDArray[np.float64], count: int, span: int) -> list[tuple[int, float]]:
        work = profile.copy()
        peaks: list[tuple[int, float]] = []
        n = len(work)
        if n == 0:
            return peaks
        for _ in range(count):
            best_idx = int(np.argmax(work))
            best_val = float(work[best_idx])
            if best_val <= 0.0:
                break
            peaks.append((best_idx, best_val))
            lo = max(0, best_idx - span)
            hi = min(n, best_idx + span + 1)
            work[lo:hi] = 0.0
        return peaks

    @staticmethod
    def _refine_centroid(profile: NDArray[np.float64], center: int, radius: int) -> float:
        lo = max(0, center - radius)
        hi = min(len(profile) - 1, center + radius)
        seg = profile[lo : hi + 1]
        median = float(np.sort(seg)[len(seg) // 2])
        weights = np.maximum(0.0, seg - median) ** 2
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return float(center) + 0.5
        indices = np.arange(lo, hi + 1, dtype=np.float64)
        return float(np.sum(indices * weights) / w_sum) + 0.5

    @staticmethod
    def _select_best_adjacent_pair(sorted_positions: Sequence[float], expected_spacing_px: float | None) -> tuple[float, float]:
        if len(sorted_positions) <= 2 or expected_spacing_px is None or expected_spacing_px <= 1.0:
            return (float(sorted_positions[0]), float(sorted_positions[1]))
        best_err = float("inf")
        best_pair = (float(sorted_positions[0]), float(sorted_positions[1]))
        for i in range(len(sorted_positions)):
            for j in range(i + 1, len(sorted_positions)):
                d = sorted_positions[j] - sorted_positions[i]
                err = abs(d - expected_spacing_px)
                if err < best_err:
                    best_err = err
                    best_pair = (float(sorted_positions[i]), float(sorted_positions[j]))
        return best_pair

    @staticmethod
    def _select_best_peak_pair(
        sorted_peaks: Sequence[tuple[int, float]], expected_spacing_px: float | None
    ) -> list[tuple[int, float]]:
        if len(sorted_peaks) <= 2:
            return list(sorted_peaks)
        if expected_spacing_px is None or expected_spacing_px <= 1.0:
            top2 = sorted(sorted_peaks, key=lambda p: p[1], reverse=True)[:2]
            return sorted(top2, key=lambda p: p[0])
        best_score = float("-inf")
        best_pair = [sorted_peaks[0], sorted_peaks[1]]
        for i in range(len(sorted_peaks)):
            for j in range(i + 1, len(sorted_peaks)):
                d = sorted_peaks[j][0] - sorted_peaks[i][0]
                rel_err = abs(d - expected_spacing_px) / expected_spacing_px
                score = (sorted_peaks[i][1] + sorted_peaks[j][1]) - rel_err * 20.0
                if score > best_score:
                    best_score = score
                    best_pair = [sorted_peaks[i], sorted_peaks[j]]
        return best_pair

    @staticmethod
    def _fit_line(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
        mean_y = sum(p[0] for p in pts) / len(pts)
        mean_x = sum(p[1] for p in pts) / len(pts)
        num = sum((y - mean_y) * (x - mean_x) for y, x in pts)
        den = sum((y - mean_y) ** 2 for y, _ in pts)
        slope = (num / den) if abs(den) > 1e-12 else 0.0
        intercept = mean_x - slope * mean_y
        return (float(intercept), float(slope))


# ---------------------------------------------------------------------------
# 5. 无箭头遮挡保底：角色外围 12 块地形环投票（移植 MapAvatarMotion.cs）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AvatarMotionEstimate:
    """角色外围 12 块地形环投票反算出的绝对移动位移与罗盘航向（0°=北, 90°=东）。"""

    delta_col: float
    delta_row: float
    distance_cells: float
    world_yaw_deg: float
    vote_count: int
    support_count: int


def estimate_avatar_motion_from_ring(
    before_bgr: Frame,
    after_bgr: Frame,
    from_xy: tuple[float, float],
    to_xy: tuple[float, float],
    *,
    px_per_cell_x: float,
    px_per_cell_y: float | None = None,
    prior_delta_cells: tuple[float, float] | None = None,
    first_px_per_cell: tuple[float, float] | None = None,
    first_layer: int | None = None,
    last_layer: int | None = None,
    min_correlation: float = 0.82,
    search_radius_cells: float | None = None,
) -> AvatarMotionEstimate | None:
    """在角色外围半径 `10*sx` 环采样 12 个 `5*sx` 地形块模板匹配（默认 `CCoeffNormed >= 0.82`）取中位数投票。

    移植自 `MapAvatarMotion.cs`：不依赖角色橙色箭头、服装或指令方向，利用角色居中坐标系下
    背景地形反向平移的物理不变量，反算真实 `(delta_col, delta_row)` 与罗盘世界航向 `world_yaw_deg`。
    """
    sx = float(px_per_cell_x)
    sy = float(px_per_cell_y if px_per_cell_y is not None else px_per_cell_x)
    min_corr = float(min_correlation)
    if (
        before_bgr.size == 0
        or after_bgr.size == 0
        or before_bgr.shape != after_bgr.shape
        or not (6.0 <= sx <= 48.0 and 6.0 <= sy <= 48.0)
        or not (math.isfinite(min_corr) and 0.30 <= min_corr <= 1.0)
    ):
        return None
    if first_layer is not None and last_layer is not None and first_layer != last_layer:
        return None
    if first_px_per_cell is not None:
        if abs(first_px_per_cell[0] / sx - 1.0) > 0.04 or abs(first_px_per_cell[1] / sy - 1.0) > 0.04:
            return None

    dc, dr = (float(prior_delta_cells[0]), float(prior_delta_cells[1])) if prior_delta_cells is not None else (0.0, 0.0)
    if prior_delta_cells is not None:
        prior_dist = math.hypot(dc, dr)
        if not (0.75 <= prior_dist <= 8.0):
            return None

    h, w = int(before_bgr.shape[0]), int(before_bgr.shape[1])
    half = max(2, int(round(2.5 * sx)))
    tile_size = half * 2
    eff_search_cells = float(search_radius_cells) if search_radius_cells is not None else (
        1.5 if prior_delta_cells is not None else 6.0
    )
    search_x = int(math.ceil(eff_search_cells * sx))
    search_y = int(math.ceil(eff_search_cells * sy))

    fx, fy = float(from_xy[0]), float(from_xy[1])
    tx, ty = float(to_xy[0]), float(to_xy[1])
    votes: list[tuple[float, float]] = []

    for i in range(12):
        angle = i * (math.pi / 6.0)
        x = int(round(fx + 10.0 * sx * math.cos(angle))) - half
        y = int(round(fy + 10.0 * sy * math.sin(angle))) - half
        if x < 0 or y < 0 or x + tile_size > w or y + tile_size > h:
            continue

        left = x + int(round(tx - fx - dc * sx)) - search_x
        top = y + int(round(ty - fy - dr * sy)) - search_y
        win_w = tile_size + 2 * search_x
        win_h = tile_size + 2 * search_y
        if left < 0 or top < 0 or left + win_w > w or top + win_h > h:
            continue

        pattern = before_bgr[y : y + tile_size, x : x + tile_size]
        pat_gray = cv2.cvtColor(pattern, cv2.COLOR_BGR2GRAY) if pattern.ndim == 3 else pattern
        if float(np.std(pat_gray.astype(np.float32))) < 6.0:
            continue

        region = after_bgr[top : top + win_h, left : left + win_w]
        scores = cv2.matchTemplate(region, pattern, cv2.TM_CCOEFF_NORMED)
        _, peak, _, match_loc = cv2.minMaxLoc(scores)
        mx, my = int(match_loc[0]), int(match_loc[1])
        sh, sw = scores.shape
        if not math.isfinite(peak) or float(peak) < min_corr or mx <= 0 or my <= 0 or mx >= sw - 1 or my >= sh - 1:
            continue

        vote_col = (tx - fx - (left + mx - x)) / sx
        vote_row = (ty - fy - (top + my - y)) / sy
        votes.append((float(vote_col), float(vote_row)))

    if len(votes) < 3:
        return None
    col = float(np.median([v[0] for v in votes]))
    row = float(np.median([v[1] for v in votes]))
    support = sum(1 for vc, vr in votes if math.hypot(vc - col, vr - row) < 0.4)
    dist = math.hypot(col, row)
    if support < 3 or support * 2 <= len(votes) or dist < 1.0:
        return None
    if prior_delta_cells is not None and math.hypot(col - dc, row - dr) > 1.2:
        return None

    # 统一罗盘世界航向：0°=正北(-row)，90°=正东(+col)，180°=正南(+row)，270°=正西(-col)。
    world_yaw_deg = math.degrees(math.atan2(col, -row)) % 360.0
    return AvatarMotionEstimate(
        delta_col=col,
        delta_row=row,
        distance_cells=dist,
        world_yaw_deg=world_yaw_deg,
        vote_count=len(votes),
        support_count=support,
    )


# ---------------------------------------------------------------------------
# 6. GridDiffCalibrator：接入 positioning.py 注册表的统一校准器
# ---------------------------------------------------------------------------


class GridDiffCalibrator:
    """二阶段 + 16×16 网格差 + 高台视差补偿实时定位校准器（`mode = "grid_diff"`）。"""

    mode: str = "grid_diff"

    def __init__(
        self,
        *,
        zoom_reader: MapZoomReader | None = None,
        registration: AtlasRegistration | None = None,
    ) -> None:
        self.zoom_reader = zoom_reader if zoom_reader is not None else MapZoomReader()
        self.registration = registration if registration is not None else AtlasRegistration()

    def _capture_grid_toggle_pair(self, runtime: Any, plain_frame: Frame, *, settle_s: float = 0.42) -> Frame | None:
        click_fn = getattr(runtime, "click", None)
        capture_fn = getattr(runtime, "capture", None)
        if not callable(click_fn) or not callable(capture_fn):
            return None
        fh, fw = int(plain_frame.shape[0]), int(plain_frame.shape[1])
        tx = int(round(MapZoomReader.LOAD_GRID_TOGGLE_POINT[0] * fw))
        ty = int(round(MapZoomReader.LOAD_GRID_TOGGLE_POINT[1] * fh))
        try:
            with ReversibleActionGuard(
                apply=lambda: click_fn(tx, ty),
                restore=lambda: click_fn(tx, ty),
                is_cancelled=lambda: bool(getattr(runtime, "stopped", False)),
            ):
                sleep_fn = getattr(runtime, "sleep", None)
                if callable(sleep_fn):
                    sleep_fn(settle_s)
                grid_frame = capture_fn()
                return grid_frame if (grid_frame is not None and getattr(grid_frame, "size", 0) > 0) else None
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            return None

    def calibrate(
        self,
        runtime: Any,
        *,
        cache_root: Path | str | None = None,
        island_id: str = "",
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        coord_mapper: IslandCoordinateMapper | None = None,
        target_name: str | None = None,
        max_steps: int = 16,
        zoom_max: bool = True,
        prior_cell: tuple[float, float] | GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        toggle_load_grid: bool = True,
        plain_frame: Frame | None = None,
        grid_frame: Frame | None = None,
        anchor_uv: Uv | None = None,
        nameplate_box: UvRect | None = None,
        pan_odometry: MapPanOdometry | None = None,
        projection: MaxZoomProjection | None = None,
        **kwargs: Any,
    ) -> PlayerPosition3D | None:
        del kwargs
        store = IslandCacheStore(Path(cache_root)) if cache_root is not None else None
        if store is None:
            return None
        want = str(island_id or "").strip()
        cids = [want] if want else list(reversed(store.list_island_ids()))
        if not cids:
            return None

        self_name = str(target_name or "").strip() or str(load_player_name(store.root) or "").strip() or None
        opened_here = False
        try:
            frame = plain_frame
            eff_anchor = anchor_uv
            eff_plate_box = nameplate_box
            yaw_deg: float | None = None
            cardinal8: str | None = None
            pan_steps = 0

            if frame is None:
                if ensure_map_open:
                    f0 = runtime.capture()
                    if not is_map_visible(runtime, f0):
                        if not open_map_session(runtime, is_map_open_fn=is_map_visible):
                            return None
                        opened_here = True
                summary = locate_player_on_map_closed_loop(
                    runtime,
                    target_name=self_name,
                    max_steps=max_steps,
                    ensure_map_open=False,
                    close_on_finish=False,
                    enable_ocr=bool(self_name),
                    settle_s=0.18,
                    zoom_max_after_found=zoom_max,
                )
                frame = summary.frame
                pan_steps = int(summary.pan_steps)
                det = summary.detection
                if frame is None:
                    return None
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                if det is None:
                    loc = locate_map_player(frame, horizontal_scale=horizontal_scale_of(runtime))
                    det = loc.primary if loc.state == MapPlayerLocateState.IN_VIEW else None
                if det is not None:
                    fx, fy = det.effective_foot_pos
                    eff_anchor = (float(fx) / float(fw), float(fy) / float(fh))
                    if eff_plate_box is None and det.nameplate_bbox is not None:
                        px, py, pw, ph = det.nameplate_bbox
                        eff_plate_box = (
                            max(0.0, px / float(fw)),
                            max(0.0, py / float(fh)),
                            min(1.0, (px + pw) / float(fw)),
                            min(1.0, (py + ph) / float(fh)),
                        )
                    if det.orange_arrow is not None:
                        yaw_deg = float(det.orange_arrow.compass_heading_deg)
                        cardinal8 = angle_to_cardinal8(det.orange_arrow.facing_angle_deg)

            if frame is None or getattr(frame, "size", 0) == 0:
                return None
            if eff_anchor is None:
                eff_anchor = (0.50, 0.43)

            zoom_reading = self.zoom_reader.read(frame)
            eff_grid_frame = grid_frame
            if eff_grid_frame is None and toggle_load_grid and plain_frame is None:
                eff_grid_frame = self._capture_grid_toggle_pair(runtime, frame)

            prior_gp = (
                prior_cell
                if isinstance(prior_cell, GridPoint)
                else (GridPoint(float(prior_cell[0]), float(prior_cell[1])) if prior_cell is not None else None)
            )

            for cid in cids:
                pano_bgr = store.load_pano(cid)
                if pano_bgr is None or pano_bgr.size == 0:
                    continue
                mapper = (
                    coord_mapper
                    if (coord_mapper is not None and (not coord_mapper.island_id or coord_mapper.island_id == cid))
                    else IslandCoordinateMapper.from_island_cache(store, cid, runtime=runtime)
                )
                grid_obj = store.load_grid(cid)
                wg = mapper.world_grid
                atlas_meta = AtlasMeta(
                    pixels_per_cell=float(mapper.cell_px),
                    width_cells=float(wg.width),
                    height_cells=float(wg.height),
                )
                search_bounds = (
                    pan_odometry.build_search_bounds(eff_anchor, is_max_zoom=True)
                    if pan_odometry is not None
                    else None
                )

                def _layer_at(col: int, row: int) -> int | None:
                    if mapper.elevation_provider is None:
                        return None
                    _, _, tier = mapper.elevation_provider.sample_elevation(col + 0.5, row + 0.5)
                    return elevation_tier_to_parallax_layer(tier)

                atlas_prior = prior_gp
                if prior_gp is not None:
                    p_layer = _layer_at(int(round(prior_gp.col)), int(round(prior_gp.row)))
                    if p_layer is not None and p_layer > 0:
                        atlas_prior = apply_elevation_parallax(prior_gp.col, prior_gp.row, p_layer)

                is_plausible: Callable[[int, int], bool] | None = None
                if grid_obj is not None and grid_obj.terrain_code is not None:
                    tc = grid_obj.terrain_code
                    th, tw = tc.shape[:2]

                    def _check_land(col: int, row: int) -> bool:
                        if 0 <= row < th and 0 <= col < tw:
                            return int(tc[row, col]) != TERRAIN_WATER_DEEP
                        return True

                    is_plausible = _check_land

                try:
                    reg = self.registration.register_with_grid_diff(
                        frame,
                        pano_bgr,
                        atlas_meta,
                        eff_anchor,
                        grid_frame_bgr=eff_grid_frame,
                        projection=projection,
                        nameplate_box=eff_plate_box,
                        prior_cell=atlas_prior,
                        max_prior_radius_cells=max_prior_radius_cells,
                        search_bounds=search_bounds,
                        world_size_cells=(float(wg.width), float(wg.height)),
                        is_plausible_cell=is_plausible,
                    )
                except LocalizationError:
                    continue

                final_pt, resolved_layer = resolve_with_elevation_parallax(
                    reg.point,
                    layer_at=_layer_at,
                    used_perspective_grid=reg.used_perspective_grid,
                    prior=prior_gp,
                    grid_height=wg.height,
                )
                return mapper.cell_to_position3d(
                    final_pt.col,
                    final_pt.row,
                    yaw_deg=yaw_deg,
                    yaw_known=(yaw_deg is not None),
                    calibration_mode=self.mode,
                    source=f"grid_diff:{reg.stage}",
                    confidence=max(0.0, min(1.0, float(reg.score))),
                    timestamp=time.time(),
                    meta={
                        "swipes_used": pan_steps,
                        "opened_map_here": opened_here,
                        "cardinal8": cardinal8,
                        "zoom_fraction": zoom_reading.fraction,
                        "zoom_endpoint": zoom_reading.endpoint.value,
                        "registration_stage": reg.stage,
                        "used_perspective_grid": reg.used_perspective_grid,
                        "second_peak_margin": round(float(reg.second_peak_margin), 4),
                        "error_cells": round(float(reg.error_cells), 3),
                        "parallax_layer": resolved_layer,
                        "quadrant": search_bounds.quadrant_label if search_bounds is not None else None,
                    },
                )
            return None
        finally:
            if close_on_finish and plain_frame is None and not getattr(runtime, "stopped", False):
                try:
                    close_map_safe(runtime, prefer_vk_m=True)
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass


__all__ = [
    "AtlasMeta",
    "AtlasRegistration",
    "AvatarMotionEstimate",
    "ELEVATION_PARALLAX_CELLS_PER_LAYER",
    "GridDiffCalibrator",
    "GridDiffLines",
    "GridPoint",
    "LocalizationError",
    "MapPanOdometry",
    "MapPanStep",
    "MapSearchBounds",
    "MapZoomEndpoint",
    "MapZoomReader",
    "MapZoomReading",
    "MaxZoomProjection",
    "PerspectiveGridFit",
    "RegistrationResult",
    "apply_elevation_parallax",
    "elevation_tier_to_parallax_layer",
    "estimate_avatar_motion_from_ring",
    "remove_elevation_parallax",
    "resolve_with_elevation_parallax",
]

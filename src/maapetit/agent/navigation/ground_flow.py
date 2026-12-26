"""16 块地面 2D 相位相关光流估计与分层恢复公共符号再导出。

- `GroundFlowEstimator` 使用 OpenCV Hanning 窗相位相关估计左右 16 块地面 2D 位移，并显式消除奇数 DFT
  尺寸的 `+0.5px` 静止偏置。
- 纯算法碰撞分类、动态障碍覆盖层与分层恢复实现位于 `recovery_policy.py` 并在此统一再导出。
严禁反向导入 `action/*` 或 `coastal_patrol`。
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .recovery_policy import (
    CollisionAssessment,
    CollisionClassifier,
    CollisionClassifierOptions,
    CollisionState,
    Contact,
    FlowBlockSample,
    GroundFlowObservation,
    GroundFlowOptions,
    MeasuredProgress,
    RecoveryActionKind,
    RecoveryDecision,
    RecoveryPolicy,
    RecoveryPolicyOptions,
    SessionObstacleOverlay,
)


def _build_default_ground_blocks() -> tuple[tuple[float, float, float, float], ...]:
    """构建左右翼各 4×2 共 16 块地面纹理采样 ROI（避开中央角色与上下/右侧 HUD）。"""
    blocks: list[tuple[float, float, float, float]] = []
    for left, top, right, bottom in (
        (0.57031, 0.32639, 0.79297, 0.66667),
        (0.20703, 0.32639, 0.42969, 0.66667),
    ):
        cw = (right - left) / 2.0
        rh = (bottom - top) / 4.0
        for r in range(4):
            for c in range(2):
                blocks.append((left + c * cw, top + r * rh, left + (c + 1) * cw, top + (r + 1) * rh))
    return tuple(blocks)


def _to_gray_u8(frame: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame[:, :, 0]


def _uv_to_pixel_rect(
    width: int,
    height: int,
    roi_uv: tuple[float, float, float, float],
) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(width - 1, int(round(roi_uv[0] * width))))
    y0 = max(0, min(height - 1, int(round(roi_uv[1] * height))))
    x1 = max(x0, min(width, int(round(roi_uv[2] * width))))
    y1 = max(y0, min(height, int(round(roi_uv[3] * height))))
    rw, rh = x1 - x0, y1 - y0
    if rw < 16 or rh < 16:
        return None
    return (x0, y0, rw, rh)


def _median_float(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class GroundFlowEstimator:
    """16 块地面 2D 鲁棒相位相关光流估计器（移植自 BPP `V2/Recovery/GroundFlowEstimator.cs`）。

    关键设计：
    - 左右各 4×2 共 16 块纹理地面 ROI（`std >= 6.0`），避开角色与 HUD。
    - 对每块施加 Hanning 窗相位相关，并显式扣除 `(cv2.getOptimalDFTSize(axis) % 2) * 0.5`
      以消除 OpenCV 奇数 DFT 尺寸在静止画面上的 `+0.5px` 系统性偏置。
    - 至少 8 块有效时取中位数位移，按计划航向与相机偏航投影出带符号前向/侧向速度。
    """

    REFERENCE_GROUND_ROI: tuple[float, float, float, float] = (0.57031, 0.32639, 0.79297, 0.66667)
    DEFAULT_GROUND_BLOCKS: tuple[tuple[float, float, float, float], ...] = _build_default_ground_blocks()

    def __init__(
        self,
        options: GroundFlowOptions | None = None,
        *,
        blocks: tuple[tuple[float, float, float, float], ...] | None = None,
    ) -> None:
        self.options = options if options is not None else GroundFlowOptions()
        self._blocks = self.DEFAULT_GROUND_BLOCKS if blocks is None else blocks

    @property
    def blocks(self) -> tuple[tuple[float, float, float, float], ...]:
        return self._blocks

    @staticmethod
    def phase_correlate_unbiased(
        prev_patch: np.ndarray[Any, Any],
        curr_patch: np.ndarray[Any, Any],
    ) -> tuple[float, float, float]:
        """对单个灰度纹理块执行 Hanning 窗相位相关并修正奇数 DFT `+0.5px` 偏置。

        返回 `(dx_px, dy_px, response)`。
        """
        rh, rw = int(prev_patch.shape[0]), int(prev_patch.shape[1])
        prev_f = prev_patch.astype(np.float32, copy=False)
        curr_f = curr_patch.astype(np.float32, copy=False)
        hann = cv2.createHanningWindow((rw, rh), cv2.CV_32F)
        shift, response_raw = cv2.phaseCorrelate(prev_f, curr_f, hann)
        shift_x = float(shift[0])
        shift_y = float(shift[1])
        response = float(response_raw)
        # OpenCV phaseCorrelate 在奇数最优 DFT 轴上对零位移固定报告 +0.5px 偏置，必须显式扣除。
        dft_w = int(cv2.getOptimalDFTSize(rw))
        dft_h = int(cv2.getOptimalDFTSize(rh))
        dx_px = shift_x - (dft_w % 2) * 0.5
        dy_px = shift_y - (dft_h % 2) * 0.5
        return (dx_px, dy_px, response)

    def estimate(
        self,
        previous_bgr: np.ndarray[Any, Any] | None,
        current_bgr: np.ndarray[Any, Any] | None,
        dt_seconds: float,
        planned_world_bearing_deg: float,
        *,
        camera_yaw_deg: float = 0.0,
        suppressed: bool = False,
    ) -> GroundFlowObservation:
        """估计两帧间的地面背景位移并投影为角色前向与右侧向速度。"""
        total_blocks = len(self._blocks)
        if suppressed:
            return GroundFlowObservation.unknown(
                "Suppressed", valid_blocks=0, total_blocks=total_blocks, dt_seconds=dt_seconds, suppressed=True
            )
        if (
            previous_bgr is None
            or current_bgr is None
            or previous_bgr.size == 0
            or current_bgr.size == 0
            or previous_bgr.shape[:2] != current_bgr.shape[:2]
            or not math.isfinite(dt_seconds)
            or dt_seconds <= 1e-4
        ):
            return GroundFlowObservation.unknown(
                "InvalidFrameOrDt", valid_blocks=0, total_blocks=total_blocks, dt_seconds=dt_seconds
            )

        h, w = int(previous_bgr.shape[0]), int(previous_bgr.shape[1])
        prev_gray = _to_gray_u8(previous_bgr)
        curr_gray = _to_gray_u8(current_bgr)

        samples: list[FlowBlockSample] = []
        diff_sum = 0.0
        for block_uv in self._blocks:
            rect = _uv_to_pixel_rect(w, h, block_uv)
            if rect is None:
                continue
            x0, y0, rw, rh = rect
            prev_crop = prev_gray[y0 : y0 + rh, x0 : x0 + rw]
            curr_crop = curr_gray[y0 : y0 + rh, x0 : x0 + rw]

            _, std_prev_mat = cv2.meanStdDev(prev_crop)
            _, std_curr_mat = cv2.meanStdDev(curr_crop)
            std_prev = float(std_prev_mat[0, 0])
            std_curr = float(std_curr_mat[0, 0])
            if std_prev < self.options.min_texture_std_dev or std_curr < self.options.min_texture_std_dev:
                continue

            mad = float(np.mean(cv2.absdiff(prev_crop, curr_crop)))
            dx_px, dy_px, response = self.phase_correlate_unbiased(prev_crop, curr_crop)
            if not (math.isfinite(dx_px) and math.isfinite(dy_px) and math.isfinite(response)):
                continue
            if response < self.options.min_phase_response:
                continue

            dx_norm = dx_px / float(w)
            dy_norm = dy_px / float(h)
            if (
                abs(dx_norm) > self.options.max_pixel_shift_fraction
                or abs(dy_norm) > self.options.max_pixel_shift_fraction
            ):
                continue

            samples.append(FlowBlockSample(dx_norm, dy_norm, response, min(std_prev, std_curr)))
            diff_sum += mad

        if len(samples) < self.options.min_valid_blocks:
            return GroundFlowObservation.unknown(
                "LowTexture", valid_blocks=len(samples), total_blocks=total_blocks, dt_seconds=dt_seconds
            )

        median_dx = _median_float([s.dx_norm for s in samples])
        median_dy = _median_float([s.dy_norm for s in samples])
        mean_mad = diff_sum / float(len(samples))

        # 角色在屏幕中的表观位移与背景地面光流方向相反。
        char_vx = -median_dx / dt_seconds
        char_vy = -median_dy / dt_seconds

        # 计划航向在当前相机屏幕空间的方向向量（0°=向上 (0, -1), 90°=向右 (+1, 0)）。
        rad = math.radians(planned_world_bearing_deg - camera_yaw_deg)
        fwd_x, fwd_y = math.sin(rad), -math.cos(rad)
        lat_x, lat_y = math.cos(rad), math.sin(rad)

        fwd_norm_s = char_vx * fwd_x + char_vy * fwd_y
        lat_norm_s = char_vx * lat_x + char_vy * lat_y

        scale = self.options.meters_per_norm_unit
        has_scale = scale is not None and math.isfinite(scale) and scale > 0.0
        fwd_mps = fwd_norm_s * scale if (has_scale and scale is not None) else None
        lat_mps = lat_norm_s * scale if (has_scale and scale is not None) else None

        return GroundFlowObservation(
            is_known=True,
            is_suppressed=False,
            bg_dx_norm=median_dx,
            bg_dy_norm=median_dy,
            forward_norm_per_sec=fwd_norm_s,
            lateral_norm_per_sec=lat_norm_s,
            forward_mps=fwd_mps,
            lateral_mps=lat_mps,
            valid_blocks=len(samples),
            total_blocks=total_blocks,
            mean_abs_diff=mean_mad,
            dt_seconds=dt_seconds,
            reason="Ok",
        )


__all__ = [
    "CollisionAssessment",
    "CollisionClassifier",
    "CollisionClassifierOptions",
    "CollisionState",
    "Contact",
    "FlowBlockSample",
    "GroundFlowEstimator",
    "GroundFlowObservation",
    "GroundFlowOptions",
    "MeasuredProgress",
    "RecoveryActionKind",
    "RecoveryDecision",
    "RecoveryPolicy",
    "RecoveryPolicyOptions",
    "SessionObstacleOverlay",
]

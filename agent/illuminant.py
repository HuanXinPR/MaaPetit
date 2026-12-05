"""Deterministic time-of-day illuminant estimation and Von Kries chromatic adaptation.

Eliminates time-of-day color-cast failures across 《星布谷地》(Petit Planet)'s full
day-night lighting cycle (bright noon -> warm afternoon -> golden hour -> heavy orange
sunset -> pink dusk -> blue twilight -> dark moonlight -> overcast dawn):
- `estimate_scene_illuminant`: Samples unclipped bright surface pixels (`p65..p96`) to
  approximate the scene's multiplicative illuminant `(B, G, R)` in `< 2 ms`.
- `normalize_illuminant_bgr`: Applies clamped Bright-Patch Von Kries diagonal gain
  correction so tinted winter snow / rivers return to neutral D65 chromaticity without
  altering neutral daytime frames or washing out monochrome night deep ocean.
- `normalize_gray_world_bgr`: Gray-World diagonal adaptation used when detecting strong
  orange-red sunset/sunrise ocean water (`H≈8` -> cool blue `H≈107..114`) against red sand.
- `TemporalIlluminantEMA`: Smooths illuminant references across multi-hour patrol loops
  with bounded per-step drift so walking past colorful props never causes white-balance jitter.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_BRIGHT_CLIP_MAX = 248.0
_MIN_CHANNEL_FLOOR = 10.0


@dataclass(frozen=True)
class IlluminantEstimate:
    mean_bgr: tuple[float, float, float]
    bright_bgr: tuple[float, float, float]
    cast_type: str  # "neutral" | "warm_sunset" | "pink_dusk" | "cool_twilight" | "dark_night"
    cast_strength: float
    is_strong_sunset: bool


def _classify_cast(
    mean_bgr: tuple[float, float, float],
    bright_bgr: tuple[float, float, float],
) -> tuple[str, float, bool]:
    mb, mg, mr = mean_bgr
    pb, pg, pr = bright_bgr
    lo = max(min(pb, pg, pr), 1.0)
    hi = max(pb, pg, pr)
    strength = float(hi / lo - 1.0)

    r_over_b = mr / max(mb, 1.0)
    r_over_g = mr / max(mg, 1.0)
    # 区分真·橘红日落/朝霞（R 显著高于 G 与 B，如 16:56 实测 R/B=2.51, R-G=69）与正午金沙（G 也很高，R-G=32）。
    is_strong_sunset = (
        r_over_b >= 1.50
        and (mr - mb) >= 42.0
        and ((mr - mg) >= 38.0 or r_over_g >= 1.32)
    )

    mean_lum = 0.114 * mb + 0.587 * mg + 0.299 * mr
    if is_strong_sunset or (pr / max(pb, 1.0) >= 1.32 and pr >= pg * 1.06):
        if pb >= pg * 1.06 and pr >= pg * 1.15:
            return ("pink_dusk", strength, is_strong_sunset)
        return ("warm_sunset", strength, is_strong_sunset)
    if pr >= pg * 1.18 and pb >= pg * 1.04:
        return ("pink_dusk", strength, False)
    if pb / max(pr, 1.0) >= 1.28:
        if mean_lum < 90.0:
            return ("dark_night", strength, False)
        return ("cool_twilight", strength, False)
    if strength < 0.14:
        return ("neutral", strength, False)
    if mean_lum < 85.0:
        return ("dark_night", strength, False)
    return ("warm_sunset" if pr > pb else "cool_twilight", strength, False)


def estimate_scene_illuminant(
    bgr: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
) -> IlluminantEstimate:
    """Estimate current scene illuminant from the central playable frame region."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return IlluminantEstimate((128.0, 128.0, 128.0), (128.0, 128.0, 128.0), "neutral", 0.0, False)

    fh, fw = bgr.shape[:2]
    y0, y1 = int(fh * 0.14), max(int(fh * 0.14) + 1, int(fh * 0.88))
    x0, x1 = int(fw * 0.06), max(int(fw * 0.06) + 1, int(fw * 0.94))
    crop = bgr[y0:y1, x0:x1]
    # 4× 下采样加速统计至 < 1ms，不影响分位数与中位数精度。
    sh = max(16, crop.shape[0] // 4)
    sw = max(16, crop.shape[1] // 4)
    small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    if exclude_mask is not None and exclude_mask.shape[:2] == (fh, fw):
        ex_crop = exclude_mask[y0:y1, x0:x1]
        ex_small = cv2.resize(ex_crop, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        valid = ~ex_small
    else:
        valid = np.ones((sh, sw), dtype=bool)

    if int(np.count_nonzero(valid)) < 64:
        valid = np.ones((sh, sw), dtype=bool)

    pixels = small[valid]
    mb, mg, mr = (float(v) for v in np.mean(pixels, axis=0))
    lum = 0.114 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.299 * pixels[:, 2]
    p65, p96 = np.percentile(lum, [65.0, 96.0])
    unclipped = (
        (lum >= p65)
        & (lum <= p96)
        & (pixels[:, 0] < _BRIGHT_CLIP_MAX)
        & (pixels[:, 1] < _BRIGHT_CLIP_MAX)
        & (pixels[:, 2] < _BRIGHT_CLIP_MAX)
    )
    if int(np.count_nonzero(unclipped)) >= 48:
        pb, pg, pr = (float(v) for v in np.median(pixels[unclipped], axis=0))
    else:
        bright_only = lum >= p65
        if int(np.count_nonzero(bright_only)) >= 32:
            pb, pg, pr = (float(v) for v in np.median(pixels[bright_only], axis=0))
        else:
            pb, pg, pr = mb, mg, mr

    mean_t = (mb, mg, mr)
    bright_t = (pb, pg, pr)
    cast_type, strength, is_sunset = _classify_cast(mean_t, bright_t)
    return IlluminantEstimate(
        mean_bgr=mean_t,
        bright_bgr=bright_t,
        cast_type=cast_type,
        cast_strength=round(strength, 4),
        is_strong_sunset=is_sunset,
    )


def apply_von_kries_gains(
    bgr: np.ndarray,
    ref_bgr: tuple[float, float, float],
    *,
    max_gain: float = 2.6,
    strength: float = 1.0,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Apply clamped diagonal Von Kries white-balance gains derived from `ref_bgr`."""
    rb, rg, rr = (float(ref_bgr[0]), float(ref_bgr[1]), float(ref_bgr[2]))
    target = (rb + rg + rr) / 3.0
    if target <= 1.0:
        return (bgr, (1.0, 1.0, 1.0))
    lo_g = 1.0 / max(1.0, float(max_gain))
    hi_g = max(1.0, float(max_gain))
    s = max(0.0, min(1.0, float(strength)))
    raw_gains = [
        float(np.clip(target / max(ch, _MIN_CHANNEL_FLOOR), lo_g, hi_g))
        for ch in (rb, rg, rr)
    ]
    gains = tuple(1.0 + s * (g - 1.0) for g in raw_gains)
    if all(abs(g - 1.0) < 0.015 for g in gains):
        return (bgr, (1.0, 1.0, 1.0))
    g_arr = np.array(gains, dtype=np.float32).reshape(1, 1, 3)
    out = np.clip(bgr.astype(np.float32) * g_arr, 0.0, 255.0).astype(np.uint8)
    return (out, (float(gains[0]), float(gains[1]), float(gains[2])))


def normalize_illuminant_bgr(
    bgr: np.ndarray,
    *,
    estimate: IlluminantEstimate | None = None,
    ref_bgr: tuple[float, float, float] | None = None,
    exclude_mask: np.ndarray | None = None,
    max_gain: float = 2.8,
    min_cast_strength: float = 0.14,
) -> tuple[np.ndarray, bool, IlluminantEstimate]:
    """Return `(adapted_bgr, applied, estimate)` using Bright-Patch Von Kries adaptation."""
    est = estimate_scene_illuminant(bgr, exclude_mask=exclude_mask) if estimate is None else estimate
    if ref_bgr is None and est.cast_strength < min_cast_strength:
        return (bgr, False, est)
    chosen = est.bright_bgr if ref_bgr is None else ref_bgr
    # 保护纯单色极低红通道的深夜开阔深海/合成单色图，避免把纯蓝海水洗成中性灰。
    if min(chosen) < 20.0 and max(chosen) / max(min(chosen), 1.0) >= 4.0:
        return (bgr, False, est)
    out, gains = apply_von_kries_gains(bgr, chosen, max_gain=max_gain, strength=1.0)
    applied = any(abs(g - 1.0) >= 0.03 for g in gains)
    return (out, applied, est)


def normalize_gray_world_bgr(
    bgr: np.ndarray,
    *,
    estimate: IlluminantEstimate | None = None,
    max_gain: float = 2.8,
) -> tuple[np.ndarray, tuple[float, float, float], IlluminantEstimate]:
    """Return Gray-World balanced frame used for strong orange-red sunset/sunrise ocean separation."""
    est = estimate_scene_illuminant(bgr) if estimate is None else estimate
    out, gains = apply_von_kries_gains(bgr, est.mean_bgr, max_gain=max_gain, strength=1.0)
    return (out, gains, est)


class TemporalIlluminantEMA:
    """Deterministic exponential moving average tracker for multi-hour time-of-day shifts."""

    def __init__(self, *, alpha: float = 0.08, max_step_ratio: float = 0.15) -> None:
        self._alpha = max(0.01, min(1.0, float(alpha)))
        self._max_step = max(0.02, float(max_step_ratio))
        self._ref: tuple[float, float, float] | None = None

    @property
    def ref_bgr(self) -> tuple[float, float, float] | None:
        return self._ref

    def reset(self) -> None:
        self._ref = None

    def update(self, bgr: np.ndarray, *, exclude_mask: np.ndarray | None = None) -> IlluminantEstimate:
        est = estimate_scene_illuminant(bgr, exclude_mask=exclude_mask)
        cur = est.bright_bgr
        if self._ref is None:
            self._ref = cur
            return est
        updated: list[float] = []
        for prev_v, cur_v in zip(self._ref, cur):
            # 限制单帧最大跳变幅度，防止路过彩色道具/花丛造成色温基线抖动。
            lo = prev_v * (1.0 - self._max_step)
            hi = prev_v * (1.0 + self._max_step)
            clamped = max(lo, min(hi, cur_v))
            updated.append((1.0 - self._alpha) * prev_v + self._alpha * clamped)
        self._ref = (updated[0], updated[1], updated[2])
        return est

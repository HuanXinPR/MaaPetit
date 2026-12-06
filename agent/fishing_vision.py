"""Shared OpenCV fishing vision helpers for 《星布谷地》(Petit Planet).

Kept in a registration-free module so both `action/fishing.py` and
`daily/exploration.py` can share it without re-importing `@agent_action`.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
import ctypes
import ctypes.wintypes
from dataclasses import dataclass
import inspect
import math
import os
from pathlib import Path
import re

import cv2
import numpy as np

from daily.runtime import RESOURCE


BAG_FULL_KEYWORDS = ("背包已满", "背包空间不足", "背包满了", "鱼竿损坏", "工具耐久", "鱼饵不足", "没有鱼饵")
NO_STAMINA_KEYWORDS = ("没有力气", "无法使用工具", "食用食物", "体力不足", "饱食度不足")
REJECT_CAST_KEYWORDS = ("离水面近一点", "无法钓鱼", "不可钓鱼", "不能钓鱼", "太远")
BLOCKING_OVERLAY_PROMPT_KEYWORDS = (
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意处领取",
    "点击屏幕领取",
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击继续",
)
BLOCKING_OVERLAY_TITLE_KEYWORDS = (
    "种星月卡每日福利",
    "种星月卡",
    "每日福利",
    "获得物品",
    "恭喜获得",
)
BLOCKING_OVERLAY_FORBID_KEYWORDS = ("购买", "续费", "充值", "消耗", "前往", "退出游戏", "确定退出")

CENTER_TOAST_ROI = (260, 110, 760, 250)
BLOCKING_PROMPT_ROI = (360, 620, 560, 95)
BLOCKING_MODAL_ROI = (280, 140, 720, 420)
BLOCKING_DISMISS_POINT = (640, 675)
# Left-side item gain toast (scaled 2/3 from 1920x1080 verified HUD region + padding).
CATCH_TOAST_ROI = (55, 380, 220, 68)
# Cream dialogue text body for first-time / special catch announcements.
DIALOGUE_TEXT_ROI = (370, 540, 530, 128)

MAX_EAT_ATTEMPTS = 2

_BRACKET_NAME_RE = re.compile(r"[「『【《]([^」』】》\s]{1,12})[」』】》]")
_LEADING_PREFIX_RE = re.compile(r"^(?:恭喜)?(?:获得了?|钓到了?|钓上了?|捕获了?|[+＋]\s*\d+)\s*")
_TRAILING_QTY_RE = re.compile(r"\s*(?:[xX×*＋+]\s*\d+|\d+\s*[条尾个只份])+$")
_NON_NAME_CHARS_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9·•\-]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HARVEST_IGNORE_SUBSTRINGS = (
    "点击",
    "继续",
    "屏幕",
    "空白",
    "背包",
    "力气",
    "工具",
    "食物",
    "烹饪",
    "摇树",
    "新纪录",
    "新记录",
    "尺寸",
    "厘米",
    "图鉴",
    "足迹",
    "经验",
    "首次",
    "第一次",
)


def extract_catch_name(texts: Iterable[str], *, dialogue_only: bool = False) -> str | None:
    """Extract a clean fish/item name from catch dialogue or left-HUD gain toast OCR lines."""
    lines = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not lines:
        return None

    joined = " ".join(lines)
    bracket_match = _BRACKET_NAME_RE.search(joined)
    if bracket_match:
        candidate = _NON_NAME_CHARS_RE.sub("", bracket_match.group(1))
        if 1 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
            if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                return candidate

    for raw in lines:
        has_prefix = _LEADING_PREFIX_RE.search(raw) is not None
        if dialogue_only and not has_prefix:
            continue
        cleaned = _LEADING_PREFIX_RE.sub("", raw)
        cleaned = _TRAILING_QTY_RE.sub("", cleaned)
        cleaned = _NON_NAME_CHARS_RE.sub("", cleaned)
        if not (1 <= len(cleaned) <= 10) or not _CJK_RE.search(cleaned):
            continue
        if any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS):
            continue
        return cleaned
    return None


def format_harvest_summary(counts: Counter[str], total_catches: int) -> str:
    """Format caught fish counts into a concise human-readable log summary."""
    if not counts:
        return ""
    body = "、".join(f"{name} ×{cnt}" for name, cnt in counts.most_common())
    named_total = sum(counts.values())
    if total_catches > named_total:
        return f"{body}（未识别名称 ×{total_catches - named_total}）"
    return body


# Normalized 1280x720 ROIs (scaled 2/3 from 1920x1080 verified coordinates).
BITE_SEARCH_ROI = (80, 40, 1120, 620)
TOOL_TAB_ROI = (1175, 570, 90, 60)
ROD_ACTION_ROI = (1118, 632, 74, 80)
# 瞄准（按住左键）或抛线入水态下，跳跃与 Tab 图标隐藏，同一白色钓竿轮廓右移约 +70px（x: 1133 -> 1203）。
ROD_ACTION_ACTIVE_ROI = (1188, 632, 74, 80)
# 兼容本地更宽的抛线位检测 ROI（is_line_cast_icon_visible）。
CAST_ROD_ACTION_ROI = (1182, 630, 90, 85)
WHEEL_SEARCH_ROI = (400, 140, 480, 460)
WHEEL_BADGE_ROI = (1050, 70, 220, 80)
WHEEL_CENTER_XY = (640, 360)
WHEEL_ROD_DEFAULT_XY = (642, 206)
RED_LINE_ROI = (80, 100, 1120, 480)

BITE_SCALES = (0.72, 0.80, 0.88, 0.96, 1.00, 1.08, 1.18, 1.30)
BITE_CC_THRESHOLD = 0.78
BITE_SQ_THRESHOLD = 0.70

TOOL_TAB_CC_THRESHOLD = 0.75
TOOL_TAB_SQ_THRESHOLD = 0.75
ROD_ACTION_CC_THRESHOLD = 0.62
# 实拍 108 帧（1280x720）核验：19 帧抛线右移钓竿图标 (1203,648) 因略暗得分 0.545..0.613，
# 其余 89 帧非抛线/待机/地图得分均 <= 0.381；收紧至 0.52 兼顾全召回与 +0.139 误报余量。
CAST_ROD_ACTION_CC_THRESHOLD = 0.52
WHEEL_ROD_CC_THRESHOLD = 0.62
VK_TAB = 0x09

# Reeling & anti-snap control timings (restored f905094 gentle low-duty red-line pulse tap:
# immediately release LMB on red line, keep LMB released across synchronous capture_frame(),
# pulse-tap 45ms hold / 115ms rest (~28% duty), and require 2 consecutive clear frames before
# resuming continuous hold — avoids upstream 160ms/45ms 78%-duty snaps under frame/capture jitter).
INITIAL_LIFT_HOLD_S = 1.10
RED_TAP_INTERVAL_S = 0.16
RED_TAP_PULSE_S = 0.045
RED_CLEAR_CONFIRM_FRAMES = 2
# Aliases kept for callers importing RED_HOLD_S / RED_RELEASE_S.
RED_HOLD_S = RED_TAP_PULSE_S
RED_RELEASE_S = round(RED_TAP_INTERVAL_S - RED_TAP_PULSE_S, 4)
# HDR-only anti-snap safety heartbeat (disabled on SDR hosts per 5b66671 to avoid idle re-cast).
HDR_HEARTBEAT_HOLD_S = 0.48
HDR_HEARTBEAT_RELEASE_S = 0.045
_REEL_ILLUM_REFRESH_S = 2.0
_RED_EVENT_DEBOUNCE_S = 0.35


@dataclass(frozen=True)
class BiteHit:
    scale: float
    cc_score: float
    sq_score: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class ReelResult:
    outcome: str  # "caught" | "new_catch" | "timeout" | "focus_lost" | "stopped"
    red_events: int
    used_background: bool
    dialogue_frame: np.ndarray | None = None


def _lines_compatible(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    *,
    max_angle_deg: float = 18.0,
    max_perp_px: float = 24.0,
) -> bool:
    """Return True if two line segments share orientation and lie near the same line."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    avx, avy = float(ax2 - ax1), float(ay2 - ay1)
    bvx, bvy = float(bx2 - bx1), float(by2 - by1)
    alen = math.hypot(avx, avy)
    if alen < 1.0:
        return False
    angle_a = math.atan2(avy, avx)
    angle_b = math.atan2(bvy, bvx)
    angle_diff = abs((angle_b - angle_a + math.pi / 2.0) % math.pi - math.pi / 2.0)
    if angle_diff >= math.radians(max_angle_deg):
        return False
    mx = (bx1 + bx2) * 0.5 - ax1
    my = (by1 + by2) * 0.5 - ay1
    perp = abs(avx * my - avy * mx) / alen
    return perp <= max_perp_px


class RoundLineLock:
    """Latch a broad search region around the active fishing line for the current reel round.

    Once two geometrically compatible line observations confirm the line's position,
    restricting subsequent checks to a padded bounding box around that line prevents
    unrelated red shore/lantern/NPC details elsewhere in the water band from triggering
    false anti-snap pauses.
    """

    def __init__(self, bounds: tuple[int, int, int, int] = RED_LINE_ROI):
        self._bounds = bounds
        self.region: tuple[int, int, int, int] | None = None
        self._anchor: tuple[int, int, int, int] | None = None
        self._box: tuple[int, int, int, int] | None = None
        self._samples = 0

    def reset(self) -> None:
        self.region = None
        self._anchor = None
        self._box = None
        self._samples = 0

    def observe(self, line: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
        if self.region is not None or line is None:
            return self.region
        x1, y1, x2, y2 = line
        seg_box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if self._anchor is not None and _lines_compatible(self._anchor, line):
            ax0, ay0, ax1, ay1 = self._box or seg_box
            self._box = (min(ax0, seg_box[0]), min(ay0, seg_box[1]), max(ax1, seg_box[2]), max(ay1, seg_box[3]))
            self._samples += 1
        else:
            self._anchor = line
            self._box = seg_box
            self._samples = 1
        if self._samples >= 2 and self._box is not None:
            bx, by, bw, bh = self._bounds
            x0 = max(bx, self._box[0] - 110)
            y0 = max(by, self._box[1] - 75)
            x1_clamped = min(bx + bw, self._box[2] + 110)
            y1_clamped = min(by + bh, self._box[3] + 75)
            if x1_clamped - x0 >= 140 and y1_clamped - y0 >= 60:
                self.region = (x0, y0, x1_clamped - x0, y1_clamped - y0)
        return self.region


class FishingVision:
    """Fast local OpenCV detectors for 《星布谷地》 fishing cues (1280x720)."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing"):
        self._image_root = image_root
        self._bite_templates: list[tuple[float, np.ndarray]] = []
        self._bite_templates_half: list[tuple[float, np.ndarray]] = []
        self._max_bite_dim: int = 32
        self._tool_tab: np.ndarray | None = None
        self._rod_action_mask: np.ndarray | None = None
        self._wheel_rod_mask: np.ndarray | None = None
        self._load_templates()

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        return np.ascontiguousarray(raw[:, :, :3])

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self) -> None:
        bite = self._load_bgr("bite_icon.png")
        if bite is not None:
            bh, bw = bite.shape[:2]
            max_dim = 0
            for scale in BITE_SCALES:
                sw = max(8, int(round(bw * scale)))
                sh = max(8, int(round(bh * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                scaled = bite if abs(scale - 1.0) < 1e-6 else cv2.resize(bite, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bite_templates.append((scale, scaled_c))
                max_dim = max(max_dim, sw, sh)
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bite_templates_half.append((scale, np.ascontiguousarray(half)))
            if max_dim > 0:
                self._max_bite_dim = max_dim
        self._tool_tab = self._load_bgr("tool_tab.png")
        self._rod_action_mask = self._load_gray("rod_action_icon.png")
        self._wheel_rod_mask = self._load_gray("wheel_rod_icon.png")

    @property
    def bite_ready(self) -> bool:
        return bool(self._bite_templates)

    @property
    def tool_tab_ready(self) -> bool:
        return self._tool_tab is not None

    @property
    def rod_action_ready(self) -> bool:
        return self._rod_action_mask is not None

    def _match_bite_in_crop(
        self,
        sub: np.ndarray,
        ox: int,
        oy: int,
        best: BiteHit | None,
    ) -> BiteHit | None:
        sh, sw = sub.shape[:2]
        for scale, tpl in self._bite_templates:
            th, tw = tpl.shape[:2]
            if sh < th or sw < tw:
                continue
            cc_map = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(cc_map)
            cc_score = float(max_val)
            if cc_score < BITE_CC_THRESHOLD:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            patch = sub[ly : ly + th, lx : lx + tw]
            sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
            sq_score = 1.0 - sq_val
            if sq_score < BITE_SQ_THRESHOLD:
                continue
            if best is None or cc_score > best.cc_score:
                best = BiteHit(
                    scale=scale,
                    cc_score=cc_score,
                    sq_score=sq_score,
                    box=(ox + lx, oy + ly, tw, th),
                )
        return best

    def detect_bite(self, frame: np.ndarray) -> BiteHit | None:
        """Multi-scale shape + color match for the golden hook bite icon (half-res gold prefilter + 0.5x pyramid)."""
        if not self._bite_templates:
            return None
        rx, ry, rw, rh = BITE_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return None

        # 1. 半分辨率 INTER_AREA 亮金候选预筛（消除单相位混叠，同时供金字塔分支复用）。
        crop_half = cv2.resize(
            crop,
            (max(8, cw // 2), max(8, ch // 2)),
            interpolation=cv2.INTER_AREA,
        )
        hh_c, hw_c = crop_half.shape[:2]
        sx = cw / float(hw_c)
        sy = ch / float(hh_c)
        hb = crop_half[:, :, 0].astype(np.int16)
        hg = crop_half[:, :, 1].astype(np.int16)
        hr = crop_half[:, :, 2].astype(np.int16)
        # 严格亮金预筛：避免日间/日落暖色沙滩大面积命中；0.72× 最小真咬钩图标仍有 25+ 半分辨率亮金像素。
        gold_half = (
            (hr >= 200)
            & (hg >= 150)
            & ((hr - hb) >= 65)
            & ((hg - hb) >= 35)
        ).astype(np.uint8) * 255
        dim_only_mode = False
        min_blob_px = 8
        if int(cv2.countNonZero(gold_half)) < 8:
            # 画面无大面积亮暖沙滩（暗夜/冷海场景）：允许孤立小范围暗金预筛，兼顾 0.72x@0.82x 渐入咬钩。
            dim_half = (
                (hr >= 158)
                & (hg >= 115)
                & ((hr - hb) >= 48)
                & ((hg - hb) >= 22)
            ).astype(np.uint8) * 255
            dim_cnt = int(cv2.countNonZero(dim_half))
            if dim_cnt < 4 or dim_cnt > int(hw_c * hh_c * 0.04):
                return None
            gold_half = dim_half
            dim_only_mode = True
            min_blob_px = 4

        gold_dil = cv2.dilate(
            gold_half,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        num_g, _, stats_g, _ = cv2.connectedComponentsWithStats(gold_dil)
        pad = self._max_bite_dim + 12
        boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, num_g):
            gx, gy, gw, gh, _ = stats_g[lbl]
            raw_px = int(cv2.countNonZero(gold_half[gy : gy + gh, gx : gx + gw]))
            if raw_px < min_blob_px:
                continue
            x0 = max(0, int(int(gx) * sx) - pad)
            y0 = max(0, int(int(gy) * sy) - pad)
            x1 = min(cw, int(int(gx + gw) * sx) + 1 + pad)
            y1 = min(ch, int(int(gy + gh) * sy) + 1 + pad)
            boxes.append((x0, y0, x1, y1))
        if not boxes and dim_only_mode:
            for lbl in range(1, num_g):
                gx, gy, gw, gh, _ = stats_g[lbl]
                if int(cv2.countNonZero(gold_half[gy : gy + gh, gx : gx + gw])) <= 0:
                    continue
                x0 = max(0, int(int(gx) * sx) - pad)
                y0 = max(0, int(int(gy) * sy) - pad)
                x1 = min(cw, int(int(gx + gw) * sx) + 1 + pad)
                y1 = min(ch, int(int(gy + gh) * sy) + 1 + pad)
                boxes.append((x0, y0, x1, y1))
        if not boxes:
            return None

        merged: list[list[int]] = []
        for x0, y0, x1, y1 in sorted(boxes):
            placed = False
            for mb in merged:
                if x0 <= mb[2] and x1 >= mb[0] and y0 <= mb[3] and y1 >= mb[1]:
                    mb[0] = min(mb[0], x0)
                    mb[1] = min(mb[1], y0)
                    mb[2] = max(mb[2], x1)
                    mb[3] = max(mb[3], y1)
                    placed = True
                    break
            if not placed:
                merged.append([x0, y0, x1, y1])

        total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in merged)
        best: BiteHit | None = None
        area_cap = 0.08 if dim_only_mode else 0.20
        box_cap = 4 if dim_only_mode else 10
        if total_area <= int(cw * ch * area_cap) and len(merged) <= box_cap:
            for x0, y0, x1, y1 in merged:
                best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
            return best
        if dim_only_mode:
            return None

        # 2. 暖色高亮大面积铺屏时降级为 0.5x 由粗到精金字塔匹配，仅在接近阈值的候选峰周围小 ROI 局部精搜
        # （真咬钩图标 0.5x 峰值实测 >= 0.816，远高于 threshold - 0.14 = 0.64；禁止无条件全图全分辨率回退）。
        peaks: list[tuple[float, int, int]] = []
        coarse_thresh = BITE_CC_THRESHOLD - 0.14
        for _, tpl_h in self._bite_templates_half:
            th, tw = tpl_h.shape[:2]
            if hh_c < th or hw_c < tw:
                continue
            cc_h = cv2.matchTemplate(crop_half, tpl_h, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(cc_h)
            if float(mv) >= coarse_thresh:
                peaks.append((float(mv), int(round(int(ml[0]) * sx)), int(round(int(ml[1]) * sy))))
        peaks.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[int, int]] = []
        for _, px, py in peaks:
            if all(abs(px - ox) > 24 or abs(py - oy) > 24 for ox, oy in chosen):
                chosen.append((px, py))
                if len(chosen) >= 4:
                    break
        for px, py in chosen:
            x0 = max(0, px - pad)
            y0 = max(0, py - pad)
            x1 = min(cw, px + self._max_bite_dim + pad)
            y1 = min(ch, py + self._max_bite_dim + pad)
            best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
        if best is None and not self._bite_templates_half:
            # 仅当 0.5x 金字塔模板未就绪时回退全分辨率，正常运行时禁止无条件全图精搜。
            best = self._match_bite_in_crop(crop, rx, ry, None)
        return best

    def tool_tab_scores(self, frame: np.ndarray) -> tuple[float, float]:
        if self._tool_tab is None:
            return (0.0, 0.0)
        rx, ry, rw, rh = TOOL_TAB_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = self._tool_tab.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return (0.0, 0.0)
        cc_map = cv2.matchTemplate(crop, self._tool_tab, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(cc_map)
        cc_score = float(max_val)
        lx, ly = int(max_loc[0]), int(max_loc[1])
        patch = crop[ly : ly + th, lx : lx + tw]
        sq_score = 1.0 - float(cv2.matchTemplate(patch, self._tool_tab, cv2.TM_SQDIFF_NORMED)[0, 0])
        return (cc_score, sq_score)

    def is_tool_visible(self, frame: np.ndarray, runtime=None, *, allow_ocr: bool = False) -> bool:
        """Return True when the bottom-right `Tab` tool indicator is visible (idle / not fishing)."""
        if self._tool_tab is not None:
            cc_score, sq_score = self.tool_tab_scores(frame)
            if cc_score >= TOOL_TAB_CC_THRESHOLD and sq_score >= TOOL_TAB_SQ_THRESHOLD:
                return True
        if allow_ocr and runtime is not None:
            hits = runtime.ocr(roi=TOOL_TAB_ROI, frame=frame)
            for hit in hits:
                if "tab" in hit.text.lower():
                    return True
        return False

    def rod_action_score(self, frame: np.ndarray, *, roi: tuple[int, int, int, int] = ROD_ACTION_ROI) -> float:
        """Match the skin-independent bottom-right white fishing-rod action silhouette."""
        if self._rod_action_mask is None:
            return 0.0
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = self._rod_action_mask.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white_mask = ((hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 60)).astype(np.uint8) * 255
        if int(np.count_nonzero(white_mask)) < 80:
            return 0.0
        return float(cv2.matchTemplate(white_mask, self._rod_action_mask, cv2.TM_CCOEFF_NORMED).max())

    def is_fishing_rod_equipped(self, frame: np.ndarray) -> bool:
        """Return True when the bottom-right HUD shows the fishing rod as the active tool."""
        return self.rod_action_score(frame) >= ROD_ACTION_CC_THRESHOLD

    def is_fishing_rod_active(self, frame: np.ndarray) -> bool:
        """Return True when the rod icon is in its shifted active slot (aiming or cast in water)."""
        if self.tool_tab_ready and self.is_tool_visible(frame):
            return False
        return self.rod_action_score(frame, roi=ROD_ACTION_ACTIVE_ROI) >= ROD_ACTION_CC_THRESHOLD

    def is_line_cast_icon_visible(self, frame: np.ndarray) -> bool:
        """Return True when the fishing line is currently cast out (Tab hidden, rod icon shifted right).

        `CAST_ROD_ACTION_ROI` strictly encloses `ROD_ACTION_ACTIVE_ROI`, so a single pass at
        `CAST_ROD_ACTION_CC_THRESHOLD` (0.52) avoids duplicate template matching while recalling
        slightly dimmed in-water rod silhouettes (0.545..0.613 in live captures).
        """
        if self.tool_tab_ready and self.is_tool_visible(frame):
            return False
        return self.rod_action_score(frame, roi=CAST_ROD_ACTION_ROI) >= CAST_ROD_ACTION_CC_THRESHOLD

    def find_wheel_rod_slot(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the fishing rod icon inside an open Tab radial tool wheel (1280x720)."""
        if self._wheel_rod_mask is None:
            return None
        rx, ry, rw, rh = WHEEL_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = self._wheel_rod_mask.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright_bg = (hsv[:, :, 2] >= 170).astype(np.uint8) * 255
        bright_dil = cv2.dilate(bright_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        glyph_mask = ((hsv[:, :, 2] < 135) & (bright_dil > 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(glyph_mask)) < 120:
            return None
        res = cv2.matchTemplate(glyph_mask, self._wheel_rod_mask, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < WHEEL_ROD_CC_THRESHOLD:
            return None
        return (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)

    @staticmethod
    def is_wheel_slot_highlighted(frame: np.ndarray, slot_xy: tuple[int, int]) -> bool:
        """Return True when the Tab wheel slot at `slot_xy` has the bright golden selection fill."""
        h, w = frame.shape[:2]
        cx, cy = int(slot_xy[0]), int(slot_xy[1])
        x0, y0 = max(0, cx - 48), max(0, cy - 48)
        x1, y1 = min(w, cx + 48), min(h, cy + 48)
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 36)
            & (hsv[:, :, 1] >= 95)
            & (hsv[:, :, 2] >= 185)
        )
        return int(np.count_nonzero(gold)) >= 900

    @staticmethod
    def detect_red_line(
        frame: np.ndarray,
        region: tuple[int, int, int, int] | None = None,
        illuminant_est=None,
    ) -> tuple[int, int, int, int] | None:
        """Detect the taut thin red fishing line (anti-snap signal) and return its 1280x720 segment.

        Ported & scaled 2/3 from `mywen35-beep/XXB` (`FishingVision.HasRedLine`, GPL-3.0),
        extended to accept an optional per-round search region (`RoundLineLock`) and optional
        cached `illuminant_est` (`IlluminantEstimate`) to avoid per-frame illuminant estimation.
        """
        rx, ry, rw, rh = region if region is not None else RED_LINE_ROI
        fh, fw = frame.shape[:2]
        rx = max(0, min(fw - 1, int(rx)))
        ry = max(0, min(fh - 1, int(ry)))
        rw = max(1, min(fw - rx, int(rw)))
        rh = max(1, min(fh - ry, int(rh)))
        roi = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        if illuminant_est is None:
            from illuminant import estimate_scene_illuminant

            illuminant_est = estimate_scene_illuminant(frame)

        # 融合 f905094 抗锯齿粉红召回与 0bf2e37 强日落/纯红抑制：
        # - 常规时段（含亮青蓝海面）：保留 H∈[150, 179], S>=65, V>=105，避免细红线与青水抗锯齿混色偏粉后漏检；
        # - 强日落时段：收紧至 H∈[165, 179], S>=120, V>=165（16:56 实测 37px 早退且保留 V∈[165,179] 偏暗冷混红线）；
        # - pure [0, 2] + warm [3, 8] 覆盖纯亮红与偏暖红危险线。
        is_sunset = bool(getattr(illuminant_est, "is_strong_sunset", False))
        if is_sunset:
            mask_high = cv2.inRange(
                hsv,
                np.array([165, 120, 165], dtype=np.uint8),
                np.array([179, 255, 255], dtype=np.uint8),
            )
            mask_pure = cv2.inRange(hsv, np.array([0, 130, 165], dtype=np.uint8), np.array([2, 255, 255], dtype=np.uint8))
            mask_warm = cv2.inRange(hsv, np.array([3, 185, 155], dtype=np.uint8), np.array([6, 255, 255], dtype=np.uint8))
        else:
            mask_high = cv2.inRange(
                hsv,
                np.array([150, 65, 105], dtype=np.uint8),
                np.array([179, 255, 255], dtype=np.uint8),
            )
            mask_pure = cv2.inRange(hsv, np.array([0, 125, 155], dtype=np.uint8), np.array([2, 255, 255], dtype=np.uint8))
            mask_warm = cv2.inRange(hsv, np.array([3, 180, 150], dtype=np.uint8), np.array([8, 255, 255], dtype=np.uint8))
        red_mask = cv2.bitwise_or(cv2.bitwise_or(mask_high, mask_pure), mask_warm)

        if int(cv2.countNonZero(red_mask)) < 60:
            return None

        dilated = cv2.dilate(red_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        lines = cv2.HoughLinesP(
            dilated,
            rho=1,
            theta=math.pi / 180.0,
            threshold=24,
            minLineLength=80,
            maxLineGap=16,
        )
        if lines is None or len(lines) == 0:
            return None

        best_seg: tuple[int, int, int, int] | None = None
        best_len = 0.0
        for item in lines:
            x1, y1, x2, y2 = (int(v) for v in item[0])
            length = math.hypot(x2 - x1, y2 - y1)
            if length > best_len:
                best_len = length
                best_seg = (x1, y1, x2, y2)

        if best_seg is None or best_len < 80.0:
            return None

        x1, y1, x2, y2 = best_seg
        ux = (x2 - x1) / best_len
        uy = (y2 - y1) / best_len
        nx, ny = -uy, ux

        sample_count = 40
        thicknesses: list[int] = []
        hit_samples = 0
        flank_red_hits = 0
        for i in range(sample_count):
            t = (i + 0.5) / sample_count
            cx = x1 + (x2 - x1) * t
            cy = y1 + (y2 - y1) * t
            center_x, center_y = int(round(cx)), int(round(cy))
            if not (0 <= center_x < rw and 0 <= center_y < rh):
                continue
            found_center = False
            for d in (0, -1, 1, -2, 2):
                px = int(round(cx + nx * d))
                py = int(round(cy + ny * d))
                if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                    found_center = True
                    break
            if not found_center:
                continue
            hit_samples += 1
            width = 1
            for step in range(1, 11):
                px = int(round(cx + nx * step))
                py = int(round(cy + ny * step))
                if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                    width += 1
                else:
                    break
            for step in range(1, 11):
                px = int(round(cx - nx * step))
                py = int(round(cy - ny * step))
                if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                    width += 1
                else:
                    break
            thicknesses.append(width)
            # 孤立细红线两侧应为非红水面；采样 ±9..14px 避开发光红线自身光晕，同时拒绝大面积红衣/旗帜/屋顶。
            for d in (-14, -11, -9, 9, 11, 14):
                px = int(round(cx + nx * d))
                py = int(round(cy + ny * d))
                if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                    flank_red_hits += 1

        if hit_samples < 26 or not thicknesses:
            return None
        median_thickness = float(np.median(thicknesses))
        max_thickness = 5.5 if best_len < 130.0 else 6.5
        if median_thickness > max_thickness:
            return None
        if (flank_red_hits / max(1, hit_samples * 6)) > 0.22:
            return None

        ys, xs = np.nonzero(red_mask)
        if xs.size == 0:
            return None
        dx = xs.astype(np.float32) - float(x1)
        dy = ys.astype(np.float32) - float(y1)
        proj = dx * ux + dy * uy
        perp = np.abs(dx * nx + dy * ny)
        near = (perp <= 6.0) & (proj >= 0.0) & (proj <= best_len)
        near_proj = proj[near]
        if near_proj.size < 25:
            return None

        bins = 9
        bin_idx = np.clip((near_proj / best_len * bins).astype(np.int32), 0, bins - 1)
        counts = np.bincount(bin_idx, minlength=bins)
        min_bin_px = 4 if best_len < 130.0 else 5
        min_active_bins = 6 if best_len < 130.0 else 4
        active_bins = int(np.sum(counts >= min_bin_px))
        if active_bins < min_active_bins:
            return None
        return (rx + x1, ry + y1, rx + x2, ry + y2)

    @classmethod
    def has_red_line(
        cls,
        frame: np.ndarray,
        region: tuple[int, int, int, int] | None = None,
        illuminant_est=None,
    ) -> bool:
        """Boolean wrapper around `detect_red_line`."""
        return cls.detect_red_line(frame, region=region, illuminant_est=illuminant_est) is not None


def set_left_hold(
    adapter,
    held: bool,
    *,
    allow_background: bool = False,
    immediate: bool = False,
) -> bool:
    """Idempotently hold or release Left Mouse without cursor warping.

    Uses foreground `SendInput` when the game window is focused, and seamlessly
    routes to `PostMessageW` (`bg_left_down` / `bg_left_up`) when unfocused and
    `allow_background=True`. When `immediate=True`, releases foreground holds via
    direct Win32 `force_mouse_up` / `force_release_mouse` to bypass MaaFramework's
    serial `ControllerAgent` queue while an async `post_screencap()` is blocking.
    """
    def _drop_fg_left() -> bool:
        if 0 not in adapter.buttons:
            return True
        if immediate:
            is_fg = bool(adapter.foreground())
            if is_fg and callable(getattr(adapter, "force_mouse_up", None)):
                adapter.force_mouse_up(0)
                adapter.buttons.discard(0)
            elif not is_fg and callable(getattr(adapter, "force_release_mouse", None)):
                adapter.force_release_mouse(0)
                adapter.buttons.discard(0)
            else:
                adapter.release_mouse(0)
        else:
            adapter.release_mouse(0)
        return 0 not in adapter.buttons

    if not held:
        ok = _drop_fg_left()
        if hasattr(adapter, "bg_left_up"):
            if adapter.bg_left_up() is False:
                ok = False
        return ok

    if adapter.foreground():
        if hasattr(adapter, "bg_left_up"):
            adapter.bg_left_up()
        if 0 not in adapter.buttons:
            adapter.mouse_down(0)
        return True

    if allow_background and adapter.capturable() and hasattr(adapter, "bg_left_down"):
        _drop_fg_left()
        return bool(adapter.bg_left_down())

    _drop_fg_left()
    if hasattr(adapter, "bg_left_up"):
        adapter.bg_left_up()
    return False


def _query_windows_hdr_active() -> bool:
    """纯 Win32 查询当前活动显示器是否开启 Windows HDR（零遥测、零外部依赖）。"""
    if os.name != "nt":
        return False
    try:
        wt = ctypes.wintypes
        user32 = ctypes.windll.user32
        qdc_only_active = 2
        info_get_advanced_color = 9

        class _Luid(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _PathSource(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("statusFlags", wt.UINT),
            ]

        class _Rational(ctypes.Structure):
            _fields_ = [("Numerator", wt.UINT), ("Denominator", wt.UINT)]

        class _PathTarget(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("outputTechnology", wt.UINT),
                ("rotation", wt.UINT),
                ("scaling", wt.UINT),
                ("refreshRate", _Rational),
                ("scanLineOrdering", wt.UINT),
                ("targetAvailable", wt.BOOL),
                ("statusFlags", wt.UINT),
            ]

        class _PathInfo(ctypes.Structure):
            _fields_ = [("sourceInfo", _PathSource), ("targetInfo", _PathTarget), ("flags", wt.UINT)]

        class _ModeInfo(ctypes.Structure):
            _fields_ = [("infoType", wt.UINT), ("id", wt.UINT), ("adapterId", _Luid), ("pad", ctypes.c_byte * 48)]

        class _DeviceInfoHeader(ctypes.Structure):
            _fields_ = [("type", wt.UINT), ("size", wt.UINT), ("adapterId", _Luid), ("id", wt.UINT)]

        class _AdvancedColorInfo(ctypes.Structure):
            _fields_ = [
                ("header", _DeviceInfoHeader),
                ("value", wt.UINT),
                ("colorEncoding", wt.UINT),
                ("bitsPerColorChannel", wt.UINT),
            ]

        n_paths = wt.UINT(0)
        n_modes = wt.UINT(0)
        if user32.GetDisplayConfigBufferSizes(qdc_only_active, ctypes.byref(n_paths), ctypes.byref(n_modes)) != 0:
            return False
        if n_paths.value == 0:
            return False
        paths = (_PathInfo * n_paths.value)()
        modes = (_ModeInfo * max(1, n_modes.value))()
        if user32.QueryDisplayConfig(qdc_only_active, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None) != 0:
            return False
        for i in range(n_paths.value):
            info = _AdvancedColorInfo()
            info.header.type = info_get_advanced_color
            info.header.size = ctypes.sizeof(info)
            info.header.adapterId = paths[i].targetInfo.adapterId
            info.header.id = paths[i].targetInfo.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info)) == 0 and bool(info.value & 0x2):
                return True
        return False
    except (AttributeError, OSError, ValueError):
        return False


def _is_idle_hud(vision: FishingVision, frame: np.ndarray | None) -> bool:
    """Return True when the bottom-right HUD shows the player is back in idle (not cast/reeling)."""
    if frame is None:
        return False
    if getattr(vision, "tool_tab_ready", False):
        is_vis = getattr(vision, "is_tool_visible", None)
        if callable(is_vis) and is_vis(frame):
            return True
    if getattr(vision, "rod_action_ready", True):
        is_eq = getattr(vision, "is_fishing_rod_equipped", None)
        if callable(is_eq) and is_eq(frame):
            return True
    return False


def retract_cast_and_wait(
    runtime,
    adapter,
    vision: FishingVision,
    *,
    timeout_s: float = 2.4,
    retries: int = 2,
) -> bool:
    """Click LMB to retract an idle fishing line and wait until the idle HUD returns."""
    from task_control import task_time

    hud_checkable = bool(getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False))
    attempts = max(1, int(retries))
    for _ in range(attempts):
        if runtime.stopped:
            return False
        pre = runtime.capture()
        if _is_idle_hud(vision, pre):
            return True
        adapter.click_mouse(0, seconds=0.08)
        if not hud_checkable:
            runtime.sleep(1.8)
            return True
        deadline = task_time.monotonic() + timeout_s
        while task_time.monotonic() < deadline and not runtime.stopped:
            runtime.sleep(0.15)
            frame = runtime.capture()
            if _is_idle_hud(vision, frame):
                return True
    return False


def run_reel_loop(
    adapter,
    vision: FishingVision,
    *,
    capture_frame,
    sleep_fn,
    is_stopped,
    now_fn,
    detect_dialogue=None,
    detect_reticle=None,
    reel_timeout: float = 45.0,
    allow_background: bool = True,
    initial_lift_s: float = INITIAL_LIFT_HOLD_S,
    red_tap_interval: float = RED_TAP_INTERVAL_S,
    red_tap_pulse: float = RED_TAP_PULSE_S,
    red_hold_s: float | None = None,
    red_release_s: float | None = None,
    red_line_bounds: tuple[int, int, int, int] = RED_LINE_ROI,
    hdr_guard: bool | None = None,
    heartbeat_hold_s: float = HDR_HEARTBEAT_HOLD_S,
    heartbeat_release_s: float = HDR_HEARTBEAT_RELEASE_S,
) -> ReelResult:
    """Shared reeling state machine for all fishing modes and resident assist.

    严格单线程执行 `capture_frame()`：MaaFramework `AgentServer` 的 `Transceiver` IPC
    套接字非线程安全，严禁在子线程并发调用截图（实机已复现与 `get_node_data` 撞包导致
    `handle_image size mismatch [header.size=2764800] [msg.size()=90]` 并永久死锁）。
    """
    eff_red_hold = max(0.04, float(red_hold_s if red_hold_s is not None else red_tap_pulse))
    eff_red_release = max(
        0.035,
        float(
            red_release_s
            if red_release_s is not None
            else max(0.035, float(red_tap_interval) - eff_red_hold)
        ),
    )
    # 5b66671: 仅 Windows HDR 开启（或显式 hdr_guard=True）时启用 0.48s 防断线心跳；
    # 常规 SDR 无红线阶段保持纯连续长按，杜绝收竿结束瞬间微松重按触发二次抛竿。
    use_hdr_heartbeat = _query_windows_hdr_active() if hdr_guard is None else bool(hdr_guard)
    eff_hb_hold = max(0.15, float(heartbeat_hold_s))
    eff_hb_release = max(0.035, float(heartbeat_release_s))
    hud_checkable = bool(getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False))

    reel_start = now_fn()
    reel_deadline = reel_start + reel_timeout
    line_lock = RoundLineLock(bounds=red_line_bounds)
    # 兼容仅声明 (frame, region=None) 的单测/外部桩对象；支持 illuminant_est 时在循环内按 ~2s 低频缓存复用。
    try:
        _red_params = inspect.signature(vision.detect_red_line).parameters
        _pass_illum = "illuminant_est" in _red_params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in _red_params.values()
        )
    except (TypeError, ValueError):
        _pass_illum = False
    cached_illum = None
    cached_illum_at = -1e9
    tab_visible_streak = 0
    red_active = False
    red_clear_streak = 0
    red_events = 0
    last_red_seen_at = -1e9
    next_tap_at = 0.0
    used_background = False
    hold_started_at: float | None = None
    outcome = "timeout"
    dialogue_frame: np.ndarray | None = None

    def _can_drive() -> bool:
        if not adapter.window_alive():
            return False
        if adapter.foreground():
            return True
        return bool(allow_background and adapter.capturable())

    def _hold(want: bool, *, immediate: bool = False) -> bool:
        nonlocal used_background, hold_started_at
        if want and not adapter.foreground():
            used_background = True
        ok = set_left_hold(
            adapter,
            want,
            allow_background=allow_background,
            immediate=immediate,
        )
        if not want:
            if ok:
                hold_started_at = None
        elif ok and hold_started_at is None:
            hold_started_at = now_fn()
        return ok

    def _flush_and_rehold(release_s: float, *, check_idle: bool = True) -> bool:
        """Drop LMB for a crisp `release_s`, verify not back in idle/dialogue, then re-hold."""
        nonlocal outcome, dialogue_frame
        if not _hold(False):
            outcome = "focus_lost"
            return False
        if sleep_fn(release_s) is False:
            outcome = "stopped"
            return False
        if is_stopped():
            outcome = "stopped"
            return False
        if now_fn() >= reel_deadline:
            return False
        if check_idle and (hud_checkable or detect_dialogue is not None) and (now_fn() - reel_start) >= 0.80:
            chk = capture_frame()
            if is_stopped():
                outcome = "stopped"
                return False
            if chk is not None:
                if detect_dialogue is not None and detect_dialogue(chk) is not None:
                    outcome = "new_catch"
                    dialogue_frame = chk
                    return False
                if hud_checkable and _is_idle_hud(vision, chk):
                    outcome = "caught"
                    return False
            if now_fn() >= reel_deadline:
                return False
        if is_stopped():
            outcome = "stopped"
            return False
        if not _can_drive() or not _hold(True):
            outcome = "focus_lost"
            return False
        return True

    def _maybe_flush_heartbeat(cur_now: float, *, lead_s: float = 0.0, check_idle: bool = True) -> bool | None:
        """Enforce anti-snap heartbeat cap across slow captures, `frame is None`, and `initial_lift_s`."""
        if not use_hdr_heartbeat or hold_started_at is None or tab_visible_streak > 0:
            return None
        if (cur_now - hold_started_at) >= max(0.0, eff_hb_hold - lead_s):
            return _flush_and_rehold(eff_hb_release, check_idle=check_idle)
        return None

    est_cap_s = 0.06
    try:
        if not _can_drive() or not _hold(True):
            return ReelResult(outcome="focus_lost", red_events=0, used_background=used_background)

        while now_fn() < reel_deadline:
            if is_stopped():
                outcome = "stopped"
                break
            if not _can_drive():
                outcome = "focus_lost"
                break
            released_for_cap = False
            if use_hdr_heartbeat and hold_started_at is not None and tab_visible_streak == 0:
                if est_cap_s >= eff_hb_hold * 0.85:
                    # 单次截图耗时接近心跳上限时，在同步截图前先松键防断线（绝不跨线程调用 IPC 截图）。
                    if not _hold(False):
                        outcome = "focus_lost"
                        break
                    if sleep_fn(eff_hb_release) is False:
                        outcome = "stopped"
                        break
                    if is_stopped():
                        outcome = "stopped"
                        break
                    if now_fn() >= reel_deadline:
                        break
                    released_for_cap = True
                elif _maybe_flush_heartbeat(now_fn(), lead_s=est_cap_s, check_idle=True) is False:
                    break
            if now_fn() >= reel_deadline:
                _hold(False)
                break

            cap_t0 = now_fn()
            # 严格在主线程同步抓帧，避免并发访问 MaaFramework AgentServer 单线程 Transceiver IPC 套接字。
            frame = capture_frame()
            now = now_fn()
            cap_dt = max(0.0, now - cap_t0)
            if cap_dt > 0.0:
                est_cap_s = max(0.06, cap_dt)
            if is_stopped():
                _hold(False)
                outcome = "stopped"
                break
            if not _can_drive():
                _hold(False)
                outcome = "focus_lost"
                break
            if now >= reel_deadline:
                _hold(False)
                break
            if frame is None:
                if released_for_cap:
                    if not _can_drive() or not _hold(True):
                        outcome = "focus_lost"
                        break
                else:
                    hb_res = _maybe_flush_heartbeat(now, check_idle=False)
                    if hb_res is False:
                        break
                wait_nil = 0.05
                if use_hdr_heartbeat and hold_started_at is not None:
                    wait_nil = min(0.05, max(0.015, eff_hb_hold - (now_fn() - hold_started_at)))
                if sleep_fn(wait_nil) is False:
                    outcome = "stopped"
                    break
                continue

            elapsed = now - reel_start

            # Priority 1: New-catch cream dialogue bubble popped up -> release immediately.
            if detect_dialogue is not None and detect_dialogue(frame) is not None:
                _hold(False)
                outcome = "new_catch"
                dialogue_frame = frame
                break

            # Priority 2: Bottom-right idle HUD (Tab or idle rod icon) returned -> catch completed (5b66671).
            if hud_checkable and elapsed >= 0.80:
                if _is_idle_hud(vision, frame):
                    tab_visible_streak += 1
                    if tab_visible_streak >= 2:
                        _hold(False)
                        outcome = "caught"
                        break
                else:
                    tab_visible_streak = 0

            # 5b66671: 收线过程中绝不会出现抛竿瞄准准星；一旦出现说明误从空闲起手瞄准，立即松手结束。
            reticle_checked = False
            if detect_reticle is not None and elapsed >= 0.40:
                reticle_checked = True
                if detect_reticle(frame) is not None:
                    _hold(False)
                    outcome = "caught"
                    break

            # 刚看到空闲 HUD 时冻结微松重按，再持键确认 1 帧避免从空闲状态误起手二次抛竿。
            if tab_visible_streak > 0:
                if sleep_fn(0.05) is False:
                    outcome = "stopped"
                    break
                continue

            if released_for_cap:
                if not _can_drive() or not _hold(True):
                    outcome = "focus_lost"
                    break
                hb_res: bool | None = True
                now = now_fn()
                elapsed = now - reel_start
            else:
                # 慢截图返回后立即执行心跳检查，防止进入后续视觉检测前持续按住超时。
                if (
                    use_hdr_heartbeat
                    and hold_started_at is not None
                    and (now - hold_started_at) >= eff_hb_hold
                    and not reticle_checked
                    and detect_reticle is not None
                ):
                    reticle_checked = True
                    if detect_reticle(frame) is not None:
                        _hold(False)
                        outcome = "caught"
                        break
                hb_res = _maybe_flush_heartbeat(now, check_idle=True)
                if hb_res is False:
                    break
                if hb_res is True:
                    now = now_fn()
                    elapsed = now - reel_start

            # Priority 3: Initial hookset lift protection (ignore early splash, but honor anti-snap heartbeat).
            if elapsed < initial_lift_s:
                if hb_res is True:
                    if sleep_fn(min(0.05, eff_hb_hold)) is False:
                        outcome = "stopped"
                        break
                    continue
                if not _hold(True):
                    outcome = "focus_lost"
                    break
                wait_lift = 0.05
                if use_hdr_heartbeat and hold_started_at is not None:
                    wait_lift = min(0.05, max(0.015, eff_hb_hold - (now_fn() - hold_started_at)))
                if sleep_fn(wait_lift) is False:
                    outcome = "stopped"
                    break
                continue

            # Priority 4: 稳态低占空比红线缓钓（f905094）：见到红线立即松手卸力，
            # 同步 capture_frame() 期间全程保持松键，仅按 ~45ms 点按 / ~115ms 休息稳步泄压；
            # 仍保留 line_lock 丢失后回退全 ROI 的第 2/3 回合防丢线能力。
            if _pass_illum and (cached_illum is None or (now - cached_illum_at) >= _REEL_ILLUM_REFRESH_S):
                from illuminant import estimate_scene_illuminant

                cached_illum = estimate_scene_illuminant(frame)
                cached_illum_at = now

            if line_lock.region is not None:
                red_seg = (
                    vision.detect_red_line(frame, region=line_lock.region, illuminant_est=cached_illum)
                    if _pass_illum
                    else vision.detect_red_line(frame, region=line_lock.region)
                )
                if red_seg is None:
                    red_seg = (
                        vision.detect_red_line(frame, region=red_line_bounds, illuminant_est=cached_illum)
                        if _pass_illum
                        else vision.detect_red_line(frame, region=red_line_bounds)
                    )
                    if red_seg is not None:
                        line_lock.reset()
            else:
                red_seg = (
                    vision.detect_red_line(frame, region=red_line_bounds, illuminant_est=cached_illum)
                    if _pass_illum
                    else vision.detect_red_line(frame, region=red_line_bounds)
                )
            if red_seg is not None:
                line_lock.observe(red_seg)
                red_clear_streak = 0
                if not red_active:
                    red_active = True
                    if (now - last_red_seen_at) >= _RED_EVENT_DEBOUNCE_S:
                        red_events += 1
                    last_red_seen_at = now
                    _hold(False)
                    next_tap_at = now + 0.06
                    if sleep_fn(0.05) is False:
                        outcome = "stopped"
                        break
                    continue

                last_red_seen_at = now
                if now >= next_tap_at:
                    if is_stopped():
                        _hold(False)
                        outcome = "stopped"
                        break
                    if not _can_drive() or not _hold(True):
                        outcome = "focus_lost"
                        break
                    if sleep_fn(eff_red_hold) is False:
                        _hold(False)
                        outcome = "stopped"
                        break
                    _hold(False)
                    next_tap_at = now_fn() + max(0.05, eff_red_release)
                else:
                    _hold(False)
                    wait_s = min(0.05, max(0.02, next_tap_at - now))
                    if sleep_fn(wait_s) is False:
                        outcome = "stopped"
                        break
            else:
                if red_active:
                    red_clear_streak += 1
                    if red_clear_streak < RED_CLEAR_CONFIRM_FRAMES:
                        _hold(False)
                        if sleep_fn(0.05) is False:
                            outcome = "stopped"
                            break
                        continue
                    red_active = False
                    red_clear_streak = 0
                    line_lock.reset()

                if use_hdr_heartbeat:
                    held_s = (now - hold_started_at) if hold_started_at is not None else 0.0
                    if held_s >= eff_hb_hold:
                        if not reticle_checked and detect_reticle is not None and detect_reticle(frame) is not None:
                            _hold(False)
                            outcome = "caught"
                            break
                        if not _flush_and_rehold(eff_hb_release):
                            break
                        if sleep_fn(0.05) is False:
                            outcome = "stopped"
                            break
                        continue
                    if not _hold(True):
                        outcome = "focus_lost"
                        break
                    wait_s = min(0.055, max(0.015, eff_hb_hold - held_s))
                    if sleep_fn(wait_s) is False:
                        outcome = "stopped"
                        break
                else:
                    if not _hold(True):
                        outcome = "focus_lost"
                        break
                    if sleep_fn(0.055) is False:
                        outcome = "stopped"
                        break
    finally:
        set_left_hold(adapter, False, allow_background=allow_background)

    return ReelResult(
        outcome=outcome,
        red_events=red_events,
        used_background=used_background,
        dialogue_frame=dialogue_frame,
    )


def _resolve_tool_ring_vk(runtime) -> int:
    """Resolve the configured tool-wheel virtual key code, defaulting to Tab."""
    game_keys = getattr(runtime, "game_keys", None)
    if game_keys is not None:
        try:
            binding = game_keys.get("tool_ring")
            if getattr(binding, "kind", None) == "key":
                code = int(binding.code)
                if 0 < code < 256:
                    return code
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
    return VK_TAB


# 右上角「友邻来电」奶油白胶囊浮窗 ROI（1280×720 归一化，基于实拍 20261206_0604 测量）。
INCOMING_CALL_CAPSULE_ROI: tuple[int, int, int, int] = (884, 120, 353, 82)
REWARD_CONTINUE_KEYWORDS: tuple[str, ...] = (
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "获得物品",
)
REWARD_CONTINUE_ROI: tuple[int, int, int, int] = (380, 60, 520, 625)


def detect_incoming_call_popup(bgr: np.ndarray | None) -> tuple[int, int] | None:
    """纯 OpenCV 零延迟检测右上角「友邻来电」浮窗，命中返回归一化 `1280×720` 红色挂断钮中心 `(hx, hy)`。"""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None
    rx, ry, rw, rh = INCOMING_CALL_CAPSULE_ROI
    if fh == 720 and fw == 1280:
        cap_bgr = bgr[ry : ry + rh, rx : rx + rw]
    else:
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        cap_bgr = cv2.resize(bgr[y0:y1, x0:x1], (rw, rh), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(cap_bgr, cv2.COLOR_BGR2HSV)
    cream_ratio = float(np.mean((hsv[:, :, 1] <= 48) & (hsv[:, :, 2] >= 205)))
    if cream_ratio < 0.35:
        return None

    # 红钮搜索窗 (1120, 134, 52, 52) -> 相对胶囊 (236:288, 14:66)
    rr = hsv[14:66, 236:288]
    red_mask = ((rr[:, :, 0] <= 12) | (rr[:, :, 0] >= 172)) & (rr[:, :, 1] >= 115) & (rr[:, :, 2] >= 175)
    red_px = int(np.count_nonzero(red_mask))
    if not (400 <= red_px <= 1600):
        return None

    # 绿钮搜索窗 (1178, 134, 52, 52) -> 相对胶囊 (294:346, 14:66)
    gg = hsv[14:66, 294:346]
    green_mask = (gg[:, :, 0] >= 28) & (gg[:, :, 0] <= 58) & (gg[:, :, 1] >= 115) & (gg[:, :, 2] >= 130)
    green_px = int(np.count_nonzero(green_mask))
    if not (380 <= green_px <= 1600):
        return None

    rys, rxs = np.nonzero(red_mask)
    gys, gxs = np.nonzero(green_mask)
    rcx = 1120.0 + float(rxs.mean())
    rcy = 134.0 + float(rys.mean())
    gcx = 1178.0 + float(gxs.mean())
    gcy = 134.0 + float(gys.mean())
    if not (42.0 <= (gcx - rcx) <= 72.0 and abs(gcy - rcy) <= 10.0):
        return None
    return (int(round(rcx)), int(round(rcy)))


def _matches_blocking_overlay_texts(texts: Iterable[str]) -> str | None:
    """Return overlay kind ('monthly_card' | 'reward_overlay') if OCR matches a safe AFK blocking popup."""
    lines = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not lines:
        return None
    joined = "".join(lines)
    if any(bad in joined for bad in BLOCKING_OVERLAY_FORBID_KEYWORDS):
        return None
    if any(kw in joined for kw in ("种星月卡每日福利", "种星月卡", "点击任意处领取奖励", "点击任意位置领取奖励", "点击任意处领取", "点击屏幕领取")):
        return "monthly_card"
    if any(kw in joined for kw in BLOCKING_OVERLAY_PROMPT_KEYWORDS) or any(
        kw in joined for kw in ("获得物品", "恭喜获得")
    ):
        return "reward_overlay"
    return None


def _is_map_blocking(runtime, frame) -> bool:
    """Return True when `frame` is the full-screen `M` world map overlay."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] < 360
        or frame.shape[1] < 640
        or int(frame.max()) <= 0
    ):
        return False
    from river_vision import is_map_overlay_frame

    if not is_map_overlay_frame(frame):
        return False
    if callable(getattr(runtime, "find_text", None)):
        from navigation.beacon_nav import _is_map_open

        return bool(_is_map_open(runtime, frame))
    return True


def dismiss_fishing_blocking_popup(
    runtime,
    frame: np.ndarray | None = None,
    *,
    max_steps: int = 4,
    dismiss_point: tuple[int, int] = BLOCKING_DISMISS_POINT,
    click_post_delay: float = 0.75,
    hud_visible_fn: Callable[[np.ndarray], bool] | None = None,
) -> tuple[bool, np.ndarray | None]:
    """Safely claim/dismiss daily-reset monthly card, item-reward, or overeat confirm popups.

    Always inspects BOTH prompt and modal-body ROIs so purchase/currency forbid keywords in the
    modal body can never be bypassed by a generic bottom prompt, checks `M` map overlay first,
    checks `runtime.click(...)` return value, and only reports `dismissed_any=True` after OCR
    confirms the overlay dismissed or advanced to another allowed reward layer.
    """
    from food_vision import (
        OVEREAT_BUBBLE_ROI,
        OVEREAT_CHOICE_ROI,
        dismiss_overeat_confirm,
        is_overeat_confirm_texts,
    )

    curr = runtime.capture() if frame is None else frame
    if curr is None:
        return (False, curr)

    has_ocr = callable(getattr(runtime, "ocr", None))
    has_find = callable(getattr(runtime, "find_text", None))
    click_fn = getattr(runtime, "click", None)
    if (not has_ocr and not has_find) or not callable(click_fn):
        return (False, curr)

    def _classify(img) -> tuple[str | None, tuple[str, ...]]:
        if img is None:
            return (None, ())
        if has_ocr:
            prompt_hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=img) or ()
            modal_hits = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=img) or ()
            all_texts = tuple(
                t.strip()
                for t in (
                    *(getattr(h, "text", "") for h in prompt_hits),
                    *(getattr(h, "text", "") for h in modal_hits),
                )
                if isinstance(t, str) and t.strip()
            )
            return (_matches_blocking_overlay_texts(all_texts), all_texts)
        # 兼容仅实现 find_text 的轻量运行时存根：仍严格检查正文与底部禁止词。
        if (
            runtime.find_text(BLOCKING_OVERLAY_FORBID_KEYWORDS, roi=BLOCKING_MODAL_ROI, frame=img) is not None
            or runtime.find_text(BLOCKING_OVERLAY_FORBID_KEYWORDS, roi=BLOCKING_PROMPT_ROI, frame=img) is not None
        ):
            return (None, ())
        hit = runtime.find_text(REWARD_CONTINUE_KEYWORDS, roi=REWARD_CONTINUE_ROI, frame=img)
        if hit is not None:
            return ("reward_overlay", (str(getattr(hit, "text", "") or "").strip(),))
        return (None, ())

    def _rois_changed(a, b, rois: tuple[tuple[int, int, int, int], ...]) -> bool:
        """Return True when pixels inside `rois` genuinely changed (rejects static-frame OCR misses)."""
        if a is b:
            return False
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape:
            if a.ndim == 3 and a.shape[0] >= 720 and a.shape[1] >= 1280:
                for rx, ry, rw, rh in rois:
                    diff = cv2.absdiff(a[ry : ry + rh, rx : rx + rw], b[ry : ry + rh, rx : rx + rw])
                    if float(np.mean(diff)) > 2.0:
                        return True
                return False
            return float(np.mean(cv2.absdiff(a, b))) > 2.0
        return a != b

    dismissed_any = False
    unchanged_find_only = 0
    cached_cls: tuple[str | None, tuple[str, ...]] | None = None
    for _ in range(max(1, int(max_steps))):
        if getattr(runtime, "stopped", False) or curr is None:
            break
        if _is_map_blocking(runtime, curr):
            runtime.log("检测到当前处于 M 大地图界面，跳过弹窗点击避免误点地图。", detail=True)
            break
        if has_ocr:
            pre_hud_ov = hud_visible_fn is not None and bool(hud_visible_fn(curr))
            if dismiss_overeat_confirm(runtime, curr):
                nxt_ov = runtime.capture()
                if nxt_ov is not None:
                    ov_choice = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=nxt_ov) or ()
                    ov_bubble = runtime.ocr(roi=OVEREAT_BUBBLE_ROI, frame=nxt_ov) or ()
                    ov_texts = [
                        getattr(h, "text", "")
                        for h in (*ov_choice, *ov_bubble)
                        if isinstance(getattr(h, "text", ""), str)
                    ]
                    ov_hud_restored = (
                        hud_visible_fn is not None
                        and (not pre_hud_ov)
                        and bool(hud_visible_fn(nxt_ov))
                    )
                    ov_changed = ov_hud_restored or _rois_changed(
                        curr, nxt_ov, (OVEREAT_CHOICE_ROI, OVEREAT_BUBBLE_ROI)
                    )
                    if ov_changed and not is_overeat_confirm_texts(ov_texts):
                        dismissed_any = True
                        curr = nxt_ov
                        cached_cls = None
                        continue
                curr = nxt_ov
                break

        kind, texts = cached_cls if cached_cls is not None else _classify(curr)
        cached_cls = None
        if kind is None:
            break

        pre_hud = hud_visible_fn is not None and bool(hud_visible_fn(curr))
        if click_fn(dismiss_point[0], dismiss_point[1], post_delay=click_post_delay) is False:
            break
        if getattr(runtime, "stopped", False):
            break
        nxt = runtime.capture()
        if nxt is None:
            curr = None
            break

        nxt_kind, nxt_texts = _classify(nxt)
        if nxt_kind is None:
            # 仅认可「点击前隐藏 -> 点击后恢复」的正向 HUD 跃迁，避免半透明弹窗未遮住角落时配合 OCR 误识放行。
            hud_restored = (
                hud_visible_fn is not None
                and (not pre_hud)
                and bool(hud_visible_fn(nxt))
            )
            if not hud_restored and not _rois_changed(curr, nxt, (BLOCKING_PROMPT_ROI, BLOCKING_MODAL_ROI)):
                # 画面核心区域像素完全静止且底部 HUD 未恢复，判定为单帧 OCR 漏字/错字而非弹窗关闭。
                nxt_kind = kind
                nxt_texts = texts
        # 仅当遮罩彻底消退（nxt_kind is None 且画面确有变化/HUD 恢复）或明确切换至另一类别（nxt_kind != kind）才计为推进，
        # 防止同弹窗 OCR 单字抖动/错字漏检导致虚报 dismissed_any=True。
        progressed = (nxt_kind is None) or (has_ocr and nxt_kind != kind)
        curr = nxt
        cached_cls = (nxt_kind, nxt_texts)
        if progressed:
            dismissed_any = True
            unchanged_find_only = 0
            label = "种星月卡每日福利弹窗" if kind == "monthly_card" else "获得物品/提示弹窗"
            runtime.log(f"检测到{label}遮挡画面，已自动点击领取/关闭并继续挂机。", detail=True)
            if nxt_kind is None:
                break
        elif unchanged_find_only < 1 and (not has_ocr or nxt_texts != texts):
            # 兼容双层同类型奖励页（或 find_text 存根）：最多允许同 kind 再点 1 次验证，
            # 若第 2 次仍未消退或切类则直接退出，不置 dismissed_any=True。
            unchanged_find_only += 1
        else:
            break
    return (dismissed_any, curr)


def ensure_fishing_rod_equipped(
    runtime,
    adapter,
    vision: FishingVision,
    *,
    frame: np.ndarray | None = None,
    max_attempts: int = 2,
) -> bool:
    """Auto-switch to the fishing rod via the tool wheel if another tool is equipped.

    Checks the skin-independent bottom-right white action icon first (0 ms overhead when already
    holding a fishing rod). Supports both hold-and-release and toggle wheel behavior,
    as well as both locked-pointer and unlocked-cursor selection.
    """
    if not vision.rod_action_ready:
        return True

    curr = runtime.capture() if frame is None else frame
    if curr is not None and vision.is_fishing_rod_equipped(curr):
        return True

    if curr is not None and _is_map_blocking(runtime, curr):
        runtime.log("启动时检测到处于 M 大地图界面，跳过弹窗清理与切竿操作避免误点。", detail=True)
        return False

    # 启动前先清理右上角「友邻来电」与全屏「获得物品 / 点击屏幕继续」奖励结算遮罩，防止切竿失败。
    click_fn = getattr(runtime, "click", None)
    pre_popup_checked = False
    if callable(click_fn) and curr is not None and not getattr(runtime, "stopped", False):
        call_xy = detect_incoming_call_popup(curr)
        if call_xy is not None:
            runtime.log("启动时检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断。", detail=True)
            click_fn(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
            if getattr(runtime, "stopped", False):
                return False
            curr = runtime.capture()
            if curr is not None and vision.is_fishing_rod_equipped(curr):
                return True

        def _hud_restored(img) -> bool:
            return bool(
                vision.is_fishing_rod_equipped(img)
                or (getattr(vision, "tool_tab_ready", False) and vision.is_tool_visible(img))
            )

        if callable(getattr(runtime, "ocr", None)):
            if not (getattr(vision, "tool_tab_ready", False) and vision.is_tool_visible(curr)):
                pre_popup_checked = True
                cleared_pre, refreshed_pre = dismiss_fishing_blocking_popup(
                    runtime, curr, max_steps=4, hud_visible_fn=_hud_restored
                )
                if getattr(runtime, "stopped", False):
                    return False
                if cleared_pre and refreshed_pre is not None:
                    curr = refreshed_pre
                    if vision.is_fishing_rod_equipped(curr):
                        return True
        elif callable(getattr(runtime, "find_text", None)):
            cleared_pre, refreshed_pre = dismiss_fishing_blocking_popup(
                runtime,
                curr,
                max_steps=2,
                dismiss_point=(640, 645),
                click_post_delay=0.55,
                hud_visible_fn=_hud_restored,
            )
            if getattr(runtime, "stopped", False):
                return False
            if cleared_pre and refreshed_pre is not None:
                curr = refreshed_pre
                if vision.is_fishing_rod_equipped(curr):
                    return True
    if curr is None:
        return False

    # 若上次任务异常中止或启动前已处于瞄准（按住左键）/抛线入水态（Tab 隐藏且钓竿轮廓右移）：
    # 先释放可能残留的左键（遵循 allow_background），仍未回到待机持竿再收竿等待，绝不在弹窗误点。
    is_active_fn = getattr(vision, "is_fishing_rod_active", None)
    cast_check = getattr(vision, "is_line_cast_icon_visible", None)
    rod_is_active = (
        (callable(is_active_fn) and is_active_fn(curr))
        or (callable(cast_check) and cast_check(curr))
    )
    if rod_is_active:
        allow_bg = bool(getattr(runtime, "allow_background", False))
        if hasattr(adapter, "buttons"):
            set_left_hold(adapter, False, allow_background=allow_bg)
        runtime.sleep(0.35)
        chk = runtime.capture()
        if chk is not None and vision.is_fishing_rod_equipped(chk):
            runtime.log("检测到当前已处于持竿瞄准/抛竿状态，已自动复位为空闲持竿。", detail=True)
            return True
        chk_still_active = chk is not None and (
            (callable(is_active_fn) and is_active_fn(chk))
            or (callable(cast_check) and cast_check(chk))
        )
        both_active_checks = callable(is_active_fn) and callable(cast_check)
        if (
            chk is not None
            and getattr(vision, "tool_tab_ready", False)
            and not vision.is_tool_visible(chk)
            and (chk_still_active or not both_active_checks)
            and callable(getattr(adapter, "click_mouse", None))
        ):
            if _is_map_blocking(runtime, chk):
                runtime.log("启动时检测到处于 M 大地图界面，跳过左键收竿避免误点。", detail=True)
                return False
            else:
                if callable(getattr(adapter, "check", None)):
                    adapter.check()
                runtime.log("启动时检测到鱼线处于抛出状态，先自动收竿恢复待机。", detail=True)
                retracted = retract_cast_and_wait(runtime, adapter, vision)
                if not retracted:
                    runtime.log("启动时自动收竿等待超时，Tab 工具栏仍未恢复。", detail=True)
                chk = runtime.capture()
                if chk is not None and vision.is_fishing_rod_equipped(chk):
                    runtime.log("检测到当前已处于抛竿/收线状态，已自动收竿复位为手持钓竿。", detail=True)
                    return True
        still_active = chk is not None and (
            (callable(is_active_fn) and is_active_fn(chk))
            or (callable(cast_check) and cast_check(chk))
        )
        if still_active:
            runtime.log("检测到当前已手持钓竿（处于瞄准/抛竿状态），跳过工具轮盘切换。", detail=True)
            return True
        if chk is not None:
            curr = chk
            pre_popup_checked = False

    # If the bottom-right Tab HUD is hidden at startup (e.g. 06:00 monthly card overlay or
    # lingering overeat confirmation dialog), clear it before trying to open the tool wheel.
    if (
        not pre_popup_checked
        and curr is not None
        and getattr(vision, "tool_tab_ready", False)
        and not vision.is_tool_visible(curr)
        and callable(getattr(runtime, "ocr", None))
    ):
        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, curr)
        if cleared and refreshed is not None:
            curr = refreshed
            if vision.is_fishing_rod_equipped(curr):
                return True

    from navigation.controller import relative_camera

    tool_vk = _resolve_tool_ring_vk(runtime)

    def _wheel_open(img: np.ndarray) -> bool:
        if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=img) is not None:
            return True
        return vision.find_wheel_rod_slot(img) is not None

    def _rod_highlighted(img: np.ndarray, slot_xy: tuple[int, int]) -> bool:
        if vision.is_wheel_slot_highlighted(img, slot_xy):
            return True
        sx, sy = slot_xy
        label_roi = (max(0, sx - 75), max(0, sy - 95), 150, 68)
        return runtime.find_text(("钓竿", "鱼竿"), roi=label_roi, frame=img) is not None

    for _attempt in range(max(1, max_attempts)):
        if runtime.stopped:
            return False
        adapter.check()
        # 重试前先重新截图确认是否已切换为钓竿；仅在 Tab 工具栏不可见时按 Esc 关闭可能遮挡轮盘的
        # 手机/弹窗，避免工具栏本就可见时误按 Esc 反而打开手机界面。
        if _attempt > 0:
            retry_frame = runtime.capture()
            if retry_frame is not None and vision.is_fishing_rod_equipped(retry_frame):
                return True
            if runtime.stopped:
                return False
            is_tool_vis_fn = getattr(vision, "is_tool_visible", None)
            if not (retry_frame is not None and callable(is_tool_vis_fn) and is_tool_vis_fn(retry_frame)):
                runtime.press_key(27, post_delay=0.40)
                if runtime.stopped:
                    return False
                after_esc = runtime.capture()
                if after_esc is not None and vision.is_fishing_rod_equipped(after_esc):
                    return True

        # Hold tool-ring key to open radial tool wheel, always releasing safely in finally.
        tab_held = False
        slot_xy = WHEEL_ROD_DEFAULT_XY
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                tab_held = True
            runtime.sleep(0.28)
            wheel_frame = runtime.capture()
            if not _wheel_open(wheel_frame):
                runtime.sleep(0.20)
                wheel_frame = runtime.capture()
                if not _wheel_open(wheel_frame):
                    continue

            detected_slot = vision.find_wheel_rod_slot(wheel_frame)
            if detected_slot is not None:
                slot_xy = detected_slot

            vx = int(slot_xy[0] - WHEEL_CENTER_XY[0])
            vy = int(slot_xy[1] - WHEEL_CENTER_XY[1])
            relative_camera(runtime.controller, vx, vy)
            runtime.sleep(0.15)
            sel_frame = runtime.capture()
            if not _rod_highlighted(sel_frame, slot_xy):
                # Stronger relative nudge (for locked pointer) + direct move (for unlocked cursor).
                relative_camera(runtime.controller, int(round(vx * 1.4)), int(round(vy * 1.4)))
                runtime.sleep(0.12)
                sel_frame = runtime.capture()
            if not _rod_highlighted(sel_frame, slot_xy):
                runtime.controller.post_move(int(slot_xy[0]), int(slot_xy[1])).wait()
                runtime.sleep(0.14)
        finally:
            if tab_held:
                adapter.release_key(tool_vk)

        runtime.sleep(0.42)
        after_frame = runtime.capture()

        # Fallback if tool-ring acts as a toggle wheel (still open after release): click the rod slot directly.
        if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=after_frame) is not None:
            runtime.click(int(slot_xy[0]), int(slot_xy[1]), post_delay=0.42)
            after_frame = runtime.capture()
            if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=after_frame) is not None:
                runtime.controller.post_click_key(tool_vk).wait()
                runtime.sleep(0.25)
                after_frame = runtime.capture()

        if vision.is_fishing_rod_equipped(after_frame):
            runtime.log("检测到当前未手持钓竿，已自动通过工具轮盘切换为钓竿。")
            return True

    runtime.log("未能自动切换为钓竿，请确认工具轮盘中已有钓竿或手动切出钓竿后重试。")
    return False

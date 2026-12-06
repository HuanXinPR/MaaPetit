"""Shared zero-OCR pre-screen & claiming helpers for 足迹手册 and 万象收藏.

Kept in a registration-free module so both standalone daily claim tasks
(`agent/action/claim_tasks.py`) and resident assist (`agent/daily/exploration.py`)
share the exact same calibrated ROIs, cached templates, and safe claiming loops
without re-running `@agent_action`.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time as wall_time

import cv2
import numpy as np

from daily.runtime import RESOURCE

# Calibrated 1280x720 ROIs for 足迹手册 (Loomi Footprints).
FOOTPRINTS_HEADER_ROI = (30, 15, 260, 75)
FOOTPRINTS_HEADER_KEYWORDS = ("足迹手册", "络米足迹", "常驻")
FOOTPRINTS_TOP_TABS_ROI = (25, 10, 425, 68)
FOOTPRINTS_DAILY_TAB_BADGE_ROI = (260, 0, 220, 68)
FOOTPRINTS_DAILY_HINT_ROI = (20, 175, 920, 115)
FOOTPRINTS_DAILY_ANIM_ROI = (40, 180, 1180, 460)
FOOTPRINTS_DAILY_REWARD_ROI = (860, 400, 400, 240)
FOOTPRINTS_HUD_ENTRY_ROI = (900, 0, 380, 100)
FOOTPRINTS_SIDEBAR_ROI = (40, 68, 105, 632)
FOOTPRINTS_CARDS_ROI = (140, 100, 1030, 610)
FOOTPRINTS_JUMP_UP_ROI = (1135, 145, 115, 105)
FOOTPRINTS_JUMP_UP_PT = (1191, 191)
FOOTPRINTS_JUMP_DOWN_ROI = (1135, 590, 115, 115)
FOOTPRINTS_JUMP_DOWN_PT = (1191, 650)
FOOTPRINTS_SCROLL_PT = (640, 380)
FOOTPRINTS_SCROLL_WHEEL_DELTA = -120
FOOTPRINTS_SCROLL_WHEEL_STEPS = 4
FOOTPRINTS_SCROLL_START = (640, 540)
FOOTPRINTS_SCROLL_END = (640, 240)
FOOTPRINTS_SCROLL_DURATION_MS = 160
FOOTPRINTS_SCROLL_END_HOLD_MS = 300
FOOTPRINTS_SCROLL_POST_DELAY = 0.25

# Calibrated 1280x720 ROIs for 万象收藏 (Encyclopedia).
ENCYCLOPEDIA_HEADER_ROI = (20, 15, 220, 75)
ENCYCLOPEDIA_MAIN_BADGE_ROI = (10, 80, 1250, 620)
ENCYCLOPEDIA_MAIN_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("植物", 584, 238),
    ("杂物", 1014, 244),
    ("家具", 258, 478),
    ("服饰", 872, 399),
    ("生物", 598, 535),
    ("菜肴", 995, 577),
    ("当前收藏值", 147, 655),
)
ENCYCLOPEDIA_TOP_PILL_ROI = (340, 6, 600, 76)
ENCYCLOPEDIA_MILESTONE_BAR_ROI = (280, 608, 940, 98)
ENCYCLOPEDIA_CAPSULE_ROI = (50, 605, 280, 95)
ENCYCLOPEDIA_CAPSULE_PT = (180, 656)
ENCYCLOPEDIA_GROUP_GIFT_ROI = (1110, 82, 85, 535)
ENCYCLOPEDIA_RETURN_PT = (1222, 40)
ENCYCLOPEDIA_CATEGORY_HEADER_ROI = (70, 15, 220, 75)
ENCYCLOPEDIA_CATEGORY_KEYWORDS = ("生物", "植物", "杂物", "家具", "服饰", "菜肴")

# Shared reward overlay detection.
REWARD_POPUP_PROMPT_KEYWORDS = ("点击屏幕继续", "点击空白处继续", "点击任意位置继续", "点击继续")
REWARD_POPUP_TITLE_KEYWORDS = ("获得物品", "恭喜获得")
REWARD_POPUP_PROMPT_ROI = (420, 560, 440, 150)
REWARD_POPUP_TITLE_ROI = (480, 110, 320, 95)

# Union ROI covering all Footprints and Encyclopedia orange gift badges in one pass.
BADGE_SCAN_ROI = (10, 0, 1250, 706)
_ORANGE_BADGE_LOWER = np.array([2, 130, 160], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)
_ORANGE_JUMP_LOWER = np.array([3, 150, 180], dtype=np.uint8)
_ORANGE_JUMP_UPPER = np.array([16, 255, 255], dtype=np.uint8)


def _point_in_roi(pt: tuple[int, int], roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    return rx <= pt[0] < rx + rw and ry <= pt[1] < ry + rh


def filter_badges_in_roi(
    badges: list[tuple[int, int]],
    roi: tuple[int, int, int, int],
    *,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Filter pre-scanned badge centers to `roi` with optional sidebar sub-category ordering."""
    matched = [pt for pt in badges if _point_in_roi(pt, roi)]
    if prioritize_sub_x is not None:
        matched.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        matched.sort(key=lambda pt: (pt[0], pt[1]))
    return matched


def find_gift_badges_roi(
    frame: np.ndarray | None,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float = 0.76,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Detect deduplicated orange gift badges inside `roi`."""
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    # Fast half-res orange pre-filter: a 20x20 gift badge has ~203 orange px (~50 at 0.5x).
    half = crop[::2, ::2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    if int(cv2.countNonZero(cv2.inRange(hsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER))) < 14:
        return []
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    if ys.size == 0:
        return []
    raw_hits = sorted(
        ((float(res[y, x]), rx + int(x) + tw // 2, ry + int(y) + th // 2) for y, x in zip(ys, xs)),
        reverse=True,
    )
    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    if prioritize_sub_x is not None:
        deduped.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def has_orange_jump_btn(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> bool:
    """Detect the floating orange gift jump arrow on the right edge of 足迹手册."""
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _ORANGE_JUMP_LOWER, _ORANGE_JUMP_UPPER)
    return int(cv2.countNonZero(mask)) >= 220


def frame_changed(prev: np.ndarray | None, curr: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


def viewport_scrolled_vertically(
    prev: np.ndarray | None,
    curr: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    min_shift_px: int = 4,
    max_shift_px: int = 240,
) -> bool:
    """Detect genuine vertical viewport translation inside `roi`, ignoring local glow/shimmer.

    Compares an 8-column, 2x vertically downsampled grayscale strip via zero-mean normalized
    correlation across vertical lags `|d| <= max_shift_px`, plus right-edge scrollbar thumb
    centroid displacement. Returns True only when a non-zero vertical shift (`>= min_shift_px`)
    strictly outperforms zero-lag alignment.
    """
    if prev is None or curr is None or prev.ndim != 3 or curr.ndim != 3 or prev.shape != curr.shape:
        return False
    rx, ry, rw, rh = roi
    if rw < 16 or rh < 24 or prev.shape[0] < ry + rh or prev.shape[1] < rx + rw:
        return False
    p_crop = cv2.cvtColor(prev[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
    c_crop = cv2.cvtColor(curr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
    if (
        float(np.mean(cv2.absdiff(p_crop, c_crop))) <= 0.8
        and float(np.mean(cv2.absdiff(p_crop[:, -14:], c_crop[:, -14:]))) <= 0.8
    ):
        return False

    scale_y = 2 if rh >= 80 else 1
    sh = max(12, rh // scale_y)
    g0 = cv2.resize(p_crop, (8, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    g1 = cv2.resize(c_crop, (8, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    min_lag = max(1, (int(min_shift_px) + scale_y - 1) // scale_y)
    max_lag = min(sh // 2, max(min_lag, int(max_shift_px) // scale_y))

    def _pair_score(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        mae = float(np.mean(np.abs(a - b)))
        am = a - float(a.mean())
        bm = b - float(b.mean())
        denom = float(np.sqrt(np.sum(am * am) * np.sum(bm * bm)))
        if denom < 1e-3:
            return (0.0, mae)
        return (float(np.sum(am * bm)) / denom, mae)

    if float(np.std(g0.mean(axis=1))) >= 1.2 and float(np.std(g1.mean(axis=1))) >= 1.2:
        r0, mae0 = _pair_score(g0, g1)
        best_lag = 0
        best_r = r0
        best_mae = mae0
        for d in range(-max_lag, max_lag + 1):
            if d == 0:
                continue
            if d > 0:
                a, b = g0[: sh - d], g1[d:]
            else:
                a, b = g0[-d:], g1[: sh + d]
            r, mae = _pair_score(a, b)
            if r > best_r:
                best_r = r
                best_lag = d
                best_mae = mae
        if (
            abs(best_lag) >= min_lag
            and best_r >= 0.45
            and best_r >= r0 + 0.12
            and best_mae <= mae0 * 0.85
        ):
            return True

    # 兜底检测：右侧滚动条轨道滑块重心纵向位移（限制高度接近，防止局部闪光误判）。
    sb0 = p_crop[:, -14:].astype(np.float32)
    sb1 = c_crop[:, -14:].astype(np.float32)
    row0 = np.abs(sb0.mean(axis=1) - float(np.median(sb0)))
    row1 = np.abs(sb1.mean(axis=1) - float(np.median(sb1)))
    m0 = row0 >= 18.0
    m1 = row1 >= 18.0
    c0_cnt, c1_cnt = int(np.count_nonzero(m0)), int(np.count_nonzero(m1))
    if 6 <= c0_cnt <= int(rh * 0.65) and 6 <= c1_cnt <= int(rh * 0.65):
        if abs(c0_cnt - c1_cnt) <= max(6, int(0.25 * max(c0_cnt, c1_cnt))):
            ys = np.arange(rh, dtype=np.float32)
            cy0 = float(np.sum(ys[m0] * row0[m0]) / np.sum(row0[m0]))
            cy1 = float(np.sum(ys[m1] * row1[m1]) / np.sum(row1[m1]))
            if abs(cy1 - cy0) >= float(min_shift_px):
                return True
    return False


def is_footprints_open(runtime, frame: np.ndarray | None) -> bool:
    """Return True when the 足迹手册 header anchor (or daily orbit hint) is visible."""
    if frame is None:
        return False
    if runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None:
        return True
    return (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )


def verify_footprints_claim_disappeared(
    runtime,
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    clicked_box: tuple[int, int, int, int],
    *,
    tol_px: int = 12,
) -> bool:
    """Confirm a clicked 「领取」 button actually cleared (ignores background glow & OCR ordering).

    When `runtime.ocr` is available, inspects ALL exact 「领取」 hits in `FOOTPRINTS_CARDS_ROI`
    instead of `find_text`'s first hit (which can swap order across frames): if any hit center
    stays within `tol_px` of `clicked_box`'s center and the total visible 「领取」 count did not
    decrease relative to `before_frame`, returns False. Falls back to `find_text` only when
    `runtime` does not expose `ocr`.
    """
    bx, by, bw, bh = clicked_box
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0

    def _near_clicked(box: tuple[int, int, int, int] | None) -> bool:
        if box is None:
            return False
        ax, ay, aw, ah = box
        return abs((ax + aw / 2.0) - bcx) <= tol_px and abs((ay + ah / 2.0) - bcy) <= tol_px

    ocr_fn = getattr(runtime, "ocr", None)
    if callable(ocr_fn):
        after_hits = [
            h for h in (ocr_fn(roi=FOOTPRINTS_CARDS_ROI, frame=after_frame) or ())
            if (getattr(h, "text", "") or "").strip() == "领取"
        ]
        if not after_hits:
            return True
        if not any(_near_clicked(getattr(h, "box", None)) for h in after_hits):
            return True
        before_hits = [
            h for h in (ocr_fn(roi=FOOTPRINTS_CARDS_ROI, frame=before_frame) or ())
            if (getattr(h, "text", "") or "").strip() == "领取"
        ]
        return bool(before_hits) and len(after_hits) < len(before_hits)

    after_hit = runtime.find_text("领取", roi=FOOTPRINTS_CARDS_ROI, frame=after_frame, exact=True)
    if after_hit is None:
        return True
    return not _near_clicked(getattr(after_hit, "box", None))


def encyclopedia_main_target(bx: int, by: int) -> tuple[str, int, int]:
    """Map an orange gift badge on 万象收藏 main desk to its parent button center (never click the badge!)."""
    best: tuple[float, str, int, int] | None = None
    for name, cx, cy in ENCYCLOPEDIA_MAIN_TARGETS:
        if cx <= bx + 18 and cy >= by - 18:
            dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
            if dist <= 150.0 and (best is None or dist < best[0]):
                best = (dist, name, cx, cy)
    if best is not None:
        return (best[1], best[2], best[3])
    return ("分类", max(40, bx - 46), min(680, by + 30))


def is_encyclopedia_bar_expanded(frame: np.ndarray | None) -> bool:
    """Expanded bottom milestone progress bar fills (380..1160, 640..688) with dark brown."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 688 or frame.shape[1] < 1160:
        return False
    hsv = cv2.cvtColor(frame[640:688, 380:1160], cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2] < 95)) >= 0.55


def is_encyclopedia_top_tab_selected(frame: np.ndarray | None, tab_x: int) -> bool:
    """Selected top sub-tab circle shows bright yellow in its lower half (y=45..63)."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 63:
        return False
    x1 = max(0, tab_x - 14)
    x2 = min(frame.shape[1], tab_x + 14)
    patch = frame[45:63, x1:x2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 180)
    return float(np.mean(mask)) >= 0.18


class CollectionAssistVision:
    """Cached zero-OCR pre-screen for 足迹手册 and 万象收藏 resident auto-claim."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "ui"):
        self._image_root = image_root
        self._badge_tpl = self._load_bgr("gift_badge.png")

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._badge_tpl is not None

    @property
    def badge_template(self) -> np.ndarray | None:
        return self._badge_tpl

    def scan_gift_badges(self, frame: np.ndarray | None, *, threshold: float = 0.76) -> list[tuple[int, int]]:
        """Run a single deduplicated orange gift-badge scan across the shared UI union ROI."""
        return find_gift_badges_roi(frame, self._badge_tpl, BADGE_SCAN_ROI, threshold=threshold)

    def has_footprints_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 足迹手册 cues (jump arrows or sidebar/daily badges)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        if has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI) or has_orange_jump_btn(
            frame, FOOTPRINTS_JUMP_DOWN_ROI
        ):
            return True
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, FOOTPRINTS_SIDEBAR_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_TAB_BADGE_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_REWARD_ROI)
        )

    def has_encyclopedia_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 万象收藏 cues (main desk or category badges)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MAIN_BADGE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_TOP_PILL_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MILESTONE_BAR_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_CAPSULE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_GROUP_GIFT_ROI)
        )

    @staticmethod
    def header_signature(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (32, 12), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 4.0


def has_reward_popup(runtime, frame: np.ndarray | None, *, include_title: bool = True) -> bool:
    """Detect modal reward overlays strictly in centered prompt/title zones."""
    if frame is None:
        return False
    if runtime.find_text(REWARD_POPUP_PROMPT_KEYWORDS, roi=REWARD_POPUP_PROMPT_ROI, frame=frame) is not None:
        return True
    if include_title and runtime.find_text(REWARD_POPUP_TITLE_KEYWORDS, roi=REWARD_POPUP_TITLE_ROI, frame=frame) is not None:
        return True
    return False


def dismiss_reward_popup(
    runtime,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
    *,
    resident_mode: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss reward overlays until the underlying screen anchor reappears.

    In `resident_mode`, clicks ONLY when a reward overlay is positively detected so pressing
    `Esc` back to the 3D world never triggers blind clicks or false `dismissed=True`.
    """
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame, include_title=resident_mode):
            if clk(640, 675, 0.55) is False:
                return dismissed
            dismissed = True
            continue
        if resident_mode:
            break
        if runtime.find_text(screen_anchor, roi=anchor_roi, frame=frame) is not None:
            return dismissed
        if clk(640, 675, 0.55) is False:
            return dismissed
        dismissed = True
    return dismissed


def dismiss_encyclopedia_reward(
    runtime,
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss the 获得物品 / 点击屏幕继续 overlay inside 万象收藏."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame):
            if clk(640, 675, 0.65) is False:
                return dismissed
            dismissed = True
            continue
        break
    return dismissed


def wait_daily_orbit_badge(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    max_wait: float = 4.5,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[np.ndarray | None, list[tuple[int, int]]]:
    """Wait for unread-distance and orbit fill animations on 「每日」 to settle and yield the reward badge."""
    cap = capture_fn or runtime.capture
    slp = sleep_fn or (lambda s: (runtime.sleep(s), True)[1])
    now = now_fn or wall_time.monotonic
    stopped = is_stopped or (lambda: runtime.stopped)

    deadline = now() + max_wait
    prev_frame: np.ndarray | None = None
    quiet_polls = 0
    frame = cap()
    while not stopped() and frame is not None:
        badges = find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if badges:
            return (frame, badges)
        tab_has_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        animating = prev_frame is None or frame_changed(prev_frame, frame, FOOTPRINTS_DAILY_ANIM_ROI)
        if tab_has_badge or animating:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 2:
                return (frame, [])
        if now() >= deadline:
            if tab_has_badge:
                runtime.log("「每日」页签显示待领角标，但未在等待时间内检测到右侧奖励气泡角标。", detail=True)
            return (frame, [])
        prev_frame = frame
        if slp(0.35) is False:
            return (frame, [])
        frame = cap()
    return (frame, [])


def claim_footprints_daily_orbit(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    only_if_badged: bool = False,
    resident_mode: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Switch to 「每日」 tab (when unlocked) and claim all ready orbit reward bubbles."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    frame = cap()
    if frame is None or not is_footprints_open(runtime, frame):
        return 0
    daily_tab = runtime.find_text("每日", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
    if daily_tab is None:
        return 0

    on_daily = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if only_if_badged and not on_daily:
        has_tab_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        if not has_tab_badge:
            return 0

    if not on_daily:
        x, y, w, h = daily_tab.box
        if clk(x + w // 2, y + h // 2, 0.75) is False:
            return 0

    claimed_daily = 0
    stall_count = 0
    for round_idx in range(15):
        if stopped():
            break
        wait_sec = 4.8 if round_idx == 0 else 2.4
        frame, badges = wait_daily_orbit_badge(
            runtime,
            badge_tpl,
            max_wait=wait_sec,
            capture_fn=cap,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )
        if frame is None or not badges:
            break
        if resident_mode and not is_footprints_open(runtime, frame):
            break
        bx, by = badges[0]
        click_x = max(860, bx - 44)
        click_y = min(680, by + 36)
        if clk(click_x, click_y, 0.8) is False:
            break
        dismissed = dismiss_reward_popup(
            runtime,
            FOOTPRINTS_HEADER_KEYWORDS,
            FOOTPRINTS_HEADER_ROI,
            resident_mode=resident_mode,
            capture_fn=cap,
            click_fn=clk,
            is_stopped=stopped,
        )
        after_frame = cap()
        if after_frame is None:
            break
        after_badges = find_gift_badges_roi(after_frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        still_open = is_footprints_open(runtime, after_frame)
        if dismissed or (
            still_open
            and (not after_badges or frame_changed(frame, after_frame, FOOTPRINTS_DAILY_REWARD_ROI))
        ):
            claimed_daily += 1
            stall_count = 0
        elif resident_mode and not still_open:
            break
        else:
            stall_count += 1
            if stall_count >= 2:
                break
    return claimed_daily


def claim_footprints_current_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """Claim permanent milestones and daily orbit rewards on an already-open 足迹手册 page.

    In `resident_mode=True`:
    - If the user is on 「每日」, claims daily orbit rewards first without forcing a switch away
      unless permanent badges also exist.
    - Stops immediately if the user leaves 足迹手册.
    - Never closes the page when done.
    """
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed_perm = 0
    claimed_daily = 0

    frame = cap()
    if frame is None:
        return (0, 0)
    on_daily_initially = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if on_daily_initially:
        if resident_mode:
            claimed_daily += claim_footprints_daily_orbit(
                runtime,
                badge_tpl,
                only_if_badged=False,
                resident_mode=True,
                capture_fn=cap,
                click_fn=clk,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                is_stopped=stopped,
            )
            return (claimed_perm, claimed_daily)
        perm_tab = runtime.find_text("常驻", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
        if perm_tab is not None:
            x, y, w, h = perm_tab.box
            if clk(x + w // 2, y + h // 2, 0.7) is False:
                return (claimed_perm, claimed_daily)

    stall_count = 0
    consecutive_jumps = 0
    scroll_steps = 0
    just_scrolled = False
    last_jump_frame: np.ndarray | None = None
    last_scroll_frame: np.ndarray | None = None
    tried_badges: list[tuple[int, int]] = []

    for _ in range(max_rounds):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if resident_mode and not is_footprints_open(runtime, frame):
            if has_reward_popup(runtime, frame):
                if not dismiss_reward_popup(
                    runtime,
                    FOOTPRINTS_HEADER_KEYWORDS,
                    FOOTPRINTS_HEADER_ROI,
                    resident_mode=True,
                    capture_fn=cap,
                    click_fn=clk,
                    is_stopped=stopped,
                ):
                    break
                continue
            break

        # 1. Claim all visible golden 领取 cards first.
        hit = runtime.find_text("领取", roi=FOOTPRINTS_CARDS_ROI, frame=frame, exact=True)
        if hit is not None:
            x, y, w, h = hit.box
            if clk(x + w // 2, y + h // 2, 0.75) is False:
                break
            dismissed = dismiss_reward_popup(
                runtime,
                FOOTPRINTS_HEADER_KEYWORDS,
                FOOTPRINTS_HEADER_ROI,
                resident_mode=resident_mode,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
            after_f = cap()
            still_open = after_f is not None and is_footprints_open(runtime, after_f)
            verified = dismissed
            if not verified and still_open:
                verified = verify_footprints_claim_disappeared(runtime, frame, after_f, hit.box)
            if verified:
                claimed_perm += 1
                stall_count = 0
                consecutive_jumps = 0
                scroll_steps = 0
                just_scrolled = False
                last_jump_frame = None
                last_scroll_frame = None
                tried_badges.clear()
            elif resident_mode and not still_open:
                break
            else:
                stall_count += 1
                if stall_count >= 2:
                    break
            continue

        # 2. Primary navigation: click right-side floating orange gift jump button (up or down).
        stall_count = 0
        has_up = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI)
        has_down = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_DOWN_ROI)
        jump_stalled = last_jump_frame is not None and not frame_changed(
            last_jump_frame, frame, FOOTPRINTS_CARDS_ROI
        )
        if (has_up or has_down) and consecutive_jumps < 5 and not jump_stalled:
            if just_scrolled and has_up:
                pt = FOOTPRINTS_JUMP_UP_PT
            elif has_down:
                pt = FOOTPRINTS_JUMP_DOWN_PT
            else:
                pt = FOOTPRINTS_JUMP_UP_PT
            last_jump_frame = frame
            if clk(pt[0], pt[1], 0.75) is False:
                break
            consecutive_jumps += 1
            just_scrolled = False
            scroll_steps = 0
            last_scroll_frame = None
            continue

        badges = find_gift_badges_roi(
            frame, badge_tpl, FOOTPRINTS_SIDEBAR_ROI, threshold=0.78, prioritize_sub_x=102
        )
        if not badges and not (has_up or has_down):
            break

        # 3. Prefer instant zero-inertia mouse wheel scroll over the cards viewport;
        #    fall back to fast ease-out drag + end-hold when wheel returns False OR viewport does not move.
        can_scroll = scroll_steps < 5 and frame_changed(last_scroll_frame, frame, FOOTPRINTS_CARDS_ROI)
        if can_scroll:
            last_scroll_frame = frame
            scrolled = False
            checked_open_after_scr = False
            if scr is not None:
                scrolled = bool(
                    scr(
                        FOOTPRINTS_SCROLL_PT[0],
                        FOOTPRINTS_SCROLL_PT[1],
                        FOOTPRINTS_SCROLL_WHEEL_DELTA,
                        FOOTPRINTS_SCROLL_WHEEL_STEPS,
                        FOOTPRINTS_SCROLL_POST_DELAY,
                    )
                )
                if stopped():
                    break
                if scrolled:
                    after_scr = cap()
                    if after_scr is None or not is_footprints_open(runtime, after_scr):
                        break
                    checked_open_after_scr = True
                    if not viewport_scrolled_vertically(frame, after_scr, FOOTPRINTS_CARDS_ROI):
                        scrolled = False
            if not scrolled:
                if not checked_open_after_scr:
                    if stopped():
                        break
                    check_frame = cap()
                    if check_frame is None or not is_footprints_open(runtime, check_frame):
                        break
                swp(
                    FOOTPRINTS_SCROLL_START[0],
                    FOOTPRINTS_SCROLL_START[1],
                    FOOTPRINTS_SCROLL_END[0],
                    FOOTPRINTS_SCROLL_END[1],
                    FOOTPRINTS_SCROLL_DURATION_MS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            scroll_steps += 1
            just_scrolled = True
            last_jump_frame = None
            continue

        # 4. Fallback: switch to the next sidebar category/sub-category carrying an orange gift badge.
        next_badge: tuple[int, int] | None = None
        for cand in badges:
            if all(abs(cand[0] - tb[0]) > 14 or abs(cand[1] - tb[1]) > 14 for tb in tried_badges):
                next_badge = cand
                break
        if next_badge is None:
            break

        bx, by = next_badge
        tried_badges.append((bx, by))
        consecutive_jumps = 0
        scroll_steps = 0
        just_scrolled = False
        last_jump_frame = None
        last_scroll_frame = None
        target_x = max(30, bx - 32)
        target_y = min(690, by + 20)
        if clk(target_x, target_y, 0.75) is False:
            break

    if not stopped():
        claimed_daily += claim_footprints_daily_orbit(
            runtime,
            badge_tpl,
            only_if_badged=resident_mode,
            resident_mode=resident_mode,
            capture_fn=cap,
            click_fn=clk,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )

    return (claimed_perm, claimed_daily)


def is_encyclopedia_main_header(runtime, frame: np.ndarray | None) -> bool:
    """Return True only on the 万象收藏 main desk header (never on the 万象收藏值 sub-page)."""
    if frame is None:
        return False
    hit = runtime.find_text("万象收藏", roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    return "收藏值" not in (getattr(hit, "text", "") or "")


def is_encyclopedia_value_header(runtime, frame: np.ndarray | None) -> bool:
    """Return True on the 万象收藏值 milestone sub-page header."""
    if frame is None:
        return False
    hit = runtime.find_text("万象收藏", roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    return "收藏值" in (getattr(hit, "text", "") or "")


def claim_encyclopedia_collection_value_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    stall_count = 0
    for _ in range(8):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        if has_reward_popup(runtime, frame):
            if not dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped):
                break
            continue
        if not is_encyclopedia_value_header(runtime, frame):
            break
        hit = runtime.find_text(
            ("一键领取", "全部领取", "领取全部", "领取奖励", "领取"),
            roi=(100, 90, 1080, 600),
            frame=frame,
            exact=True,
        )
        if hit is not None:
            x, y, w, h = hit.box
            if clk(x + w // 2, y + h // 2, 0.75) is False:
                break
            dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            after_f = cap()
            still_val = after_f is not None and is_encyclopedia_value_header(runtime, after_f)
            after_hit = (
                runtime.find_text(
                    ("一键领取", "全部领取", "领取全部", "领取奖励", "领取"),
                    roi=(100, 90, 1080, 600),
                    frame=after_f,
                    exact=True,
                )
                if still_val
                else None
            )
            verified = dismissed or (
                still_val
                and (
                    frame_changed(frame, after_f, (100, 90, 1080, 600))
                    or after_hit is None
                    or getattr(after_hit, "box", None) != hit.box
                )
            )
            if verified:
                claimed += 1
                stall_count = 0
            elif not still_val:
                break
            else:
                stall_count += 1
                if stall_count >= 2:
                    break
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, (80, 90, 1120, 600), threshold=0.76)
        if badges:
            bx, by = badges[0]
            if clk(max(60, bx - 24), min(685, by + 20), 0.75) is False:
                break
            dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            after_f = cap()
            still_val = after_f is not None and is_encyclopedia_value_header(runtime, after_f)
            after_badges = (
                find_gift_badges_roi(after_f, badge_tpl, (80, 90, 1120, 600), threshold=0.76)
                if still_val
                else badges
            )
            verified = dismissed or (
                still_val
                and (
                    frame_changed(frame, after_f, (80, 90, 1120, 600))
                    or len(after_badges) < len(badges)
                    or all(abs(p[0] - bx) > 14 or abs(p[1] - by) > 14 for p in after_badges)
                )
            )
            if verified:
                claimed += 1
                stall_count = 0
            elif not still_val:
                break
            else:
                stall_count += 1
                if stall_count >= 2:
                    break
            continue
        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            if not is_encyclopedia_value_header(runtime, frame):
                break
            if clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.75) is False:
                break
    return claimed


def claim_encyclopedia_category_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    bar_stall = 0
    tried_tabs: list[int] = []
    tried_group_badges: list[tuple[int, int]] = []
    expanded_bar_this_tab = False
    scroll_steps = 0
    last_scroll_frame: np.ndarray | None = None

    def _is_on_category(img: np.ndarray, *, has_bar_badge: bool = False) -> bool:
        if has_bar_badge:
            return True
        if (
            runtime.find_text(
                ENCYCLOPEDIA_CATEGORY_KEYWORDS,
                roi=ENCYCLOPEDIA_CATEGORY_HEADER_ROI,
                frame=img,
            )
            is not None
        ):
            return True
        return runtime.find_text("收集度", roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=img) is not None

    for _ in range(20):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        if has_reward_popup(runtime, frame):
            if not dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped):
                break
            continue

        # 1. Expanded bottom milestone bar -> click golden ticket circle center (bottom-left of badge).
        bar_expanded = is_encyclopedia_bar_expanded(frame)
        bar_badges = (
            find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MILESTONE_BAR_ROI, threshold=0.76)
            if bar_expanded
            else []
        )
        if not _is_on_category(frame, has_bar_badge=bool(bar_badges)):
            break

        if bar_expanded:
            if bar_badges:
                bx, by = bar_badges[0]
                if clk(max(80, bx - 24), min(690, by + 20), 0.8) is False:
                    break
                dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
                after_f = cap()
                still_cat = (
                    after_f is not None
                    and not is_encyclopedia_main_header(runtime, after_f)
                    and (is_encyclopedia_bar_expanded(after_f) or _is_on_category(after_f))
                )
                after_bar = (
                    find_gift_badges_roi(after_f, badge_tpl, ENCYCLOPEDIA_MILESTONE_BAR_ROI, threshold=0.76)
                    if still_cat
                    else bar_badges
                )
                verified = dismissed or (
                    still_cat
                    and (
                        frame_changed(frame, after_f, ENCYCLOPEDIA_MILESTONE_BAR_ROI)
                        or len(after_bar) < len(bar_badges)
                        or all(abs(p[0] - bx) > 14 or abs(p[1] - by) > 14 for p in after_bar)
                    )
                )
                if verified:
                    claimed += 1
                    bar_stall = 0
                elif not still_cat:
                    break
                else:
                    bar_stall += 1
                    if bar_stall >= 2:
                        break
                continue
        else:
            # Only expand the collapsed bottom-left 收集度 capsule immediately when the capsule
            # itself displays an orange gift badge (avoids needlessly expanding an empty tab).
            capsule_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_CAPSULE_ROI, threshold=0.76)
            if capsule_badges:
                expanded_bar_this_tab = True
                if clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65) is False:
                    break
                continue

        bar_stall = 0
        # 2. Right-side per-group gift icons carrying an orange gift badge.
        group_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_GROUP_GIFT_ROI, threshold=0.76)
        untried_group = next(
            (
                pt
                for pt in group_badges
                if all(abs(pt[0] - tb[0]) > 14 or abs(pt[1] - tb[1]) > 14 for tb in tried_group_badges)
            ),
            None,
        )
        if untried_group is not None:
            bx, by = untried_group
            tried_group_badges.append(untried_group)
            if clk(max(1080, bx - 16), min(610, by + 16), 0.8) is False:
                break
            dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            after_f = cap()
            still_cat = (
                after_f is not None
                and not is_encyclopedia_main_header(runtime, after_f)
                and _is_on_category(after_f)
            )
            after_grp = (
                find_gift_badges_roi(after_f, badge_tpl, ENCYCLOPEDIA_GROUP_GIFT_ROI, threshold=0.76)
                if still_cat
                else group_badges
            )
            verified = dismissed or (
                still_cat
                and (
                    frame_changed(frame, after_f, ENCYCLOPEDIA_GROUP_GIFT_ROI)
                    or len(after_grp) < len(group_badges)
                    or all(abs(p[0] - bx) > 14 or abs(p[1] - by) > 14 for p in after_grp)
                )
            )
            if verified:
                claimed += 1
            elif not still_cat:
                break
            continue

        # 3. Top center sub-tab pill for sub-tabs carrying an orange gift badge.
        top_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_TOP_PILL_ROI, threshold=0.76)
        selected_has_badge = False
        next_tab: tuple[int, int] | None = None
        for bx, by in top_badges:
            tab_x = max(360, bx - 18)
            tab_y = max(44, min(62, by + 20))
            if is_encyclopedia_top_tab_selected(frame, tab_x):
                selected_has_badge = True
                continue
            if all(abs(tab_x - tx) > 22 for tx in tried_tabs):
                next_tab = (tab_x, tab_y)
                break

        # 4. If the currently active sub-tab itself still carries a badge (e.g., capsule badge
        #    missed or group reward lies below the fold), try expanding 收集度 once, then scroll.
        if selected_has_badge:
            if (
                not bar_expanded
                and not expanded_bar_this_tab
                and runtime.find_text("收集度", roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            ):
                expanded_bar_this_tab = True
                if clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65) is False:
                    break
                continue
            if scroll_steps < 4 and frame_changed(last_scroll_frame, frame, (60, 85, 1130, 520)):
                last_scroll_frame = frame
                swp(640, 500, 640, 220, 160, 0.3)
                scroll_steps += 1
                tried_group_badges.clear()
                continue

        if next_tab is not None:
            tried_tabs.append(next_tab[0])
            tried_group_badges.clear()
            expanded_bar_this_tab = False
            scroll_steps = 0
            last_scroll_frame = None
            if clk(next_tab[0], next_tab[1], 0.85) is False:
                break
            continue

        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            if not _is_on_category(frame):
                break
            if clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8) is False:
                break
    return claimed


def claim_encyclopedia_main_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Claim all badged categories & collection-value rewards from 万象收藏 main desk."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    tried_main_targets: set[str] = set()
    for _ in range(8):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if not is_encyclopedia_main_header(runtime, frame):
            if resident_mode:
                break
            if clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8) is False:
                break
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MAIN_BADGE_ROI, threshold=0.76)
        next_target: tuple[str, int, int] | None = None
        for bx, by in badges:
            name, tx, ty = encyclopedia_main_target(bx, by)
            key = f"{name}:{tx // 20}:{ty // 20}"
            if key not in tried_main_targets:
                tried_main_targets.add(key)
                next_target = (name, tx, ty)
                break
        if next_target is None:
            break

        name, tx, ty = next_target
        if clk(tx, ty, 0.95) is False:
            break
        if name == "当前收藏值":
            claimed += claim_encyclopedia_collection_value_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
        else:
            claimed += claim_encyclopedia_category_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                swipe_fn=swipe_fn,
                is_stopped=stopped,
            )
    return claimed

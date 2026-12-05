"""Resident assist loop for 《星布谷地》(Petit Planet), starting with auto-dialogue.

Design follows MaaNikki's resident exploration architecture:
- Uses `ForegroundSession.coalesce_stop_queries()` and `background_observation()` so
  switching away from the game never triggers focus-loss popups or steals focus.
- Runs on a lightweight `PeriodicSchedule` (0.28s foreground / 0.55s background).
- Detects 《星布谷地》's exact dialogue bubble (warm cream interior + text +
  top-right `”` watermark), pauses immediately whenever right-side charcoal
  dialogue choice pills or the bottom 3-dot waiting indicator (`○ ○ ○`) are
  present, and advances both:
  1. Ready lines (bouncing cream/gold teardrop), and
  2. Typing-in-progress lines (no bottom indicator yet) to speed up text reveal.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import re
import time as wall_time

import cv2
import numpy as np

from client_config import node_action_params
from daily.runtime import RESOURCE, Runtime
from game_view import GameFrameSizeError, require_game_frame
from navigation.controller import ForegroundInput
from navigation.models import GameWindowClosed
from scheduling import PeriodicSchedule
from task_control import TaskStopped, active_session


# Normalized 1280x720 ROIs calibrated from launch-day 《星布谷地》 screenshots.
# Dialogue bubble interior: warm cream rounded box.
BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
# Subtle quotation mark watermark on the top-right shoulder of the dialogue bubble.
QUOTE_ROI = (890, 512, 52, 42)
# Right-side column where dialogue choice capsules appear (supports 1-6+ stacked options).
CHOICE_ROI = (820, 60, 420, 430)
# Bouncing teardrop indicator (cream hollow peak at y=690..705, golden dip at y=696..711).
ARROW_ROI = (615, 682, 50, 36)
# Closing-line 3 golden dots indicator (centered at x=618..664, y=669..685).
DOTS_ROI = (605, 662, 70, 33)

MIN_BUBBLE_CREAM_RATIO = 0.62
MIN_BUBBLE_TEXT_RATIO = 0.003

QUOTE_SQ_THRESHOLD = 0.95
QUOTE_CC_THRESHOLD = 0.88
ARROW_SQ_THRESHOLD = 0.91
ARROW_CC_THRESHOLD = 0.72
DOTS_SQ_THRESHOLD = 0.91
DOTS_CC_THRESHOLD = 0.75

# Calibrated 1280x720 ROIs for `[F] 拾取` / `[F] 采集` interact prompt column.
INTERACT_F_ROI = (830, 340, 50, 180)
PICKUP_PILL_X = 865
PICKUP_PILL_W = 220
INTERACT_F_CC_THRESHOLD = 0.84
INTERACT_F_SQ_THRESHOLD = 0.86
PICKUP_TEXT_CC_THRESHOLD = 0.86
PICKUP_TEXT_SQ_THRESHOLD = 0.88
SAFE_PICKUP_LABELS = frozenset({
    "拾取",
    "采集",
    "收获",
    "摘取",
    "捡取",
    "拾起",
    "挖取",
    "收取",
    "拔草",
    "收集",
})
DEFAULT_PICKUP_BLACKLIST: tuple[str, ...] = ("拾取雪球",)
DEFAULT_DIALOGUE_CHOICE_BLACKLIST: tuple[str, ...] = (
    # 友邻（邻居）日常互动菜单
    "聊一聊",
    "闲聊",
    "聊天",
    "送礼",
    "赠礼",
    "送礼物",
    "送份礼物",
    "赠送礼物",
    "友邻服饰",
    "换装",
    "搬家",
    "定居",
    "邀请入住",
    "一起散步",
    "邀你同行",
    "合影",
    # 功能 NPC / 商店 / 传送菜单
    "星海旅行",
    "星海航行",
    "去星海",
    "去星空街市",
    "星空街市",
    "返回星球",
    "逛街",
    "商店",
    "购买",
    "出售",
    "菜价",
    "开石",
    "扩建",
    "改造",
    "兑换",
    # 友邻与功能菜单常见收尾项
    "没什么事",
    "有其他的事",
    "下次再说",
    "先不了",
    "再见",
)
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;；\s]+")
_PICKUP_SEP_RE = re.compile(r"[\s·•:：]+")
_CHOICE_NORM_RE = re.compile(r"[\s·•:：，,。.!！?？~～]+")


def _normalize_pickup_text(text: str) -> str:
    return _PICKUP_SEP_RE.sub("", text or "")


def _normalize_choice_text(text: str) -> str:
    return _CHOICE_NORM_RE.sub("", text or "")


def parse_pickup_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated pickup filter keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_pickup_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def parse_dialogue_choice_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated dialogue-choice blacklist keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_choice_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def match_dialogue_choice_blacklist(
    texts: Iterable[str],
    blacklist: Iterable[str],
) -> str | None:
    """Return the first blacklisted keyword hit by any visible choice text line, else None."""
    norm_rules = [(_normalize_choice_text(kw), kw) for kw in blacklist if isinstance(kw, str)]
    norm_rules = [(nkw, raw) for nkw, raw in norm_rules if nkw]
    if not norm_rules:
        return None
    for text in texts:
        if not isinstance(text, str):
            continue
        norm = _normalize_choice_text(text)
        if not norm:
            continue
        for nkw, raw in norm_rules:
            if nkw in norm:
                return raw
    return None


def choice_menu_roi(
    choice_boxes: Iterable[tuple[int, int, int, int]],
    fallback: tuple[int, int, int, int] = CHOICE_ROI,
    *,
    pad: int = 6,
) -> tuple[int, int, int, int]:
    """Build a tight 1280x720 OCR ROI spanning all detected choice capsules."""
    boxes = [b for b in choice_boxes if b and len(b) == 4 and b[2] > 0 and b[3] > 0]
    if not boxes:
        return fallback
    x0 = max(0, min(b[0] for b in boxes) - pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    x1 = min(1280, max(b[0] + b[2] for b in boxes) + pad)
    y1 = min(720, max(b[1] + b[3] for b in boxes) + pad)
    if x1 <= x0 or y1 <= y0:
        return fallback
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


@dataclass(frozen=True)
class PickupHit:
    kind: str  # "template" | "ocr"
    label: str
    y: int
    cc_score: float = 1.0
    sq_score: float = 1.0
    box: tuple[int, int, int, int] | None = None


class PickupDetector:
    """Fast (<0.5ms) detector for 《星布谷地》 `[F] 拾取` and safe pickup prompts."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        *,
        blacklist: Iterable[str] = DEFAULT_PICKUP_BLACKLIST,
        extra_whitelist: Iterable[str] = (),
    ):
        self._image_root = image_root
        self._f_tpl = self._load_bgr("interact_f.png")
        self._pickup_tpl = self._load_bgr("pickup_text.png")
        self._blacklist: tuple[str, ...] = ()
        self._extra_whitelist: tuple[str, ...] = ()
        self._last_rejected_sig: np.ndarray | None = None
        self._last_rejected_at: float = 0.0
        self.configure_filter(blacklist=blacklist, extra_whitelist=extra_whitelist)

    def configure_filter(
        self,
        *,
        blacklist: Iterable[str] = DEFAULT_PICKUP_BLACKLIST,
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._blacklist = parse_pickup_keywords(blacklist)
        self._extra_whitelist = parse_pickup_keywords(extra_whitelist)
        self.reset_cache()

    @property
    def blacklist(self) -> tuple[str, ...]:
        return self._blacklist

    @property
    def extra_whitelist(self) -> tuple[str, ...]:
        return self._extra_whitelist

    def is_blacklisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        return bool(norm) and any(bad in norm for bad in self._blacklist)

    def is_whitelisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        if not norm or self.is_blacklisted(norm):
            return False
        if norm in SAFE_PICKUP_LABELS:
            return True
        if len(norm) <= 12 and any(norm.startswith(prefix) for prefix in SAFE_PICKUP_LABELS):
            return True
        return any(kw in norm for kw in self._extra_whitelist)

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._f_tpl is not None or self._pickup_tpl is not None

    @staticmethod
    def _match_bgr(crop: np.ndarray, tpl: np.ndarray) -> tuple[float, float, int, int]:
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            return (0.0, 0.0, 0, 0)
        cc_map = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
        lx, ly = int(cc_loc[0]), int(cc_loc[1])
        patch = crop[ly : ly + tpl.shape[0], lx : lx + tpl.shape[1]]
        sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return (1.0 - sq_val, float(cc_val), lx, ly)

    @staticmethod
    def _has_trailing_pill_text(crop: np.ndarray, lx: int, ly: int, th: int) -> bool:
        """Return True if the charcoal interact pill continues with text after `拾取`.

        In `pickup_text.png` (80x34), `拾取` spans x=17..55 and x=56..79 is dark charcoal
        fill (~BGR [43, 46, 54]). Checking in-pill columns beyond x=58 distinguishes bare
        `[F] 拾取` (even on bright snow backgrounds) from extended prompts like `[F] 拾取雪球`.
        """
        x1 = lx + 58
        x2 = min(crop.shape[1], lx + 124)
        if x2 - x1 < 8:
            return False
        top = crop[max(0, ly + 1) : min(crop.shape[0], ly + 5), x1:x2]
        bot = crop[max(0, ly + th - 5) : min(crop.shape[0], ly + th - 1), x1:x2]
        mid = crop[max(0, ly + 5) : min(crop.shape[0], ly + th - 5), x1:x2]
        if top.size == 0 or bot.size == 0 or mid.size == 0:
            return False

        def _charcoal_cols(band: np.ndarray) -> np.ndarray:
            b = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            r = band[:, :, 2].astype(np.int16)
            mask = (np.abs(b - 43) <= 22) & (np.abs(g - 46) <= 22) & (np.abs(r - 54) <= 22)
            return mask.mean(axis=0) >= 0.5

        in_pill_cols = _charcoal_cols(top) & _charcoal_cols(bot)
        if not np.any(in_pill_cols):
            return False
        pill_mid = mid[:, in_pill_cols]
        cream_ink = (
            (pill_mid[:, :, 0] >= 160)
            & (pill_mid[:, :, 1] >= 180)
            & (pill_mid[:, :, 2] >= 185)
        )
        return int(cream_ink.sum()) >= 12

    @staticmethod
    def _pill_sig(frame: np.ndarray, fy: int) -> np.ndarray:
        y1 = max(0, fy - 20)
        y2 = min(720, fy + 20)
        crop = frame[y1:y2, 875:1055]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (36, 10), interpolation=cv2.INTER_AREA).astype(np.int16)

    def reset_cache(self) -> None:
        self._last_rejected_sig = None
        self._last_rejected_at = 0.0

    def detect(self, frame: np.ndarray | None, runtime: Runtime | None = None) -> PickupHit | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None

        fy = 445
        f_matched = False
        if self._f_tpl is not None:
            fx, fy0, fw, fh = INTERACT_F_ROI
            sq_f, cc_f, _, ly = self._match_bgr(frame[fy0 : fy0 + fh, fx : fx + fw], self._f_tpl)
            if cc_f < INTERACT_F_CC_THRESHOLD or sq_f < INTERACT_F_SQ_THRESHOLD:
                self.reset_cache()
                return None
            fy = fy0 + ly + self._f_tpl.shape[0] // 2
            f_matched = True

        # Fast template path (<0.4ms) for bare `[F] 拾取` when not blocked by blacklist rules.
        if self._pickup_tpl is not None and not self.is_blacklisted("拾取"):
            ry = max(0, fy - 26)
            rh = min(52, 720 - ry)
            crop = frame[ry : ry + rh, PICKUP_PILL_X : PICKUP_PILL_X + PICKUP_PILL_W]
            sq_p, cc_p, lx_p, ly_p = self._match_bgr(crop, self._pickup_tpl)
            if cc_p >= PICKUP_TEXT_CC_THRESHOLD and sq_p >= PICKUP_TEXT_SQ_THRESHOLD:
                if not self._blacklist or not self._has_trailing_pill_text(
                    crop, lx_p, ly_p, self._pickup_tpl.shape[0]
                ):
                    self.reset_cache()
                    return PickupHit(
                        "template",
                        "拾取",
                        fy,
                        cc_score=cc_p,
                        sq_score=sq_p,
                        box=(PICKUP_PILL_X, ry, PICKUP_PILL_W, rh),
                    )

        # Safe OCR fallback ONLY when `[F]` badge is confirmed and pill changed since last rejected prompt.
        if f_matched and runtime is not None:
            now = wall_time.monotonic()
            sig = self._pill_sig(frame, fy)
            if (
                self._last_rejected_sig is not None
                and (now - self._last_rejected_at) < 1.5
                and float(np.abs(sig - self._last_rejected_sig).mean()) < 4.5
            ):
                return None
            ocr_y = max(0, fy - 24)
            ocr_h = min(48, 720 - ocr_y)
            hits = runtime.ocr(roi=(875, ocr_y, 195, ocr_h), frame=frame)
            row_hits = [
                h
                for h in hits
                if getattr(h, "text", "").strip()
                and (
                    not getattr(h, "box", None)
                    or len(h.box) < 4
                    or abs((h.box[1] + h.box[3] / 2.0) - fy) <= 18.0
                )
            ]
            row_hits.sort(
                key=lambda h: h.box[0] if getattr(h, "box", None) and len(h.box) >= 4 else 0
            )
            combined_label = _normalize_pickup_text("".join(h.text for h in row_hits))
            if combined_label and (
                self.is_blacklisted(combined_label)
                or any(self.is_blacklisted(h.text) for h in row_hits)
            ):
                self._last_rejected_sig = sig
                self._last_rejected_at = now
                return None
            if combined_label and self.is_whitelisted(combined_label):
                self.reset_cache()
                return PickupHit("ocr", combined_label, fy, box=row_hits[0].box if row_hits else None)
            for hit in row_hits:
                label = _normalize_pickup_text(hit.text)
                if self.is_whitelisted(label):
                    self.reset_cache()
                    return PickupHit("ocr", label, fy, box=hit.box)
            self._last_rejected_sig = sig
            self._last_rejected_at = now
        return None


@dataclass(frozen=True)
class DialogueHit:
    kind: str  # "choice" | "teardrop" | "typing"
    template: str
    sq_score: float
    cc_score: float
    box: tuple[int, int, int, int] | None = None
    choice_count: int = 0
    choice_boxes: tuple[tuple[int, int, int, int], ...] = ()


class DialogueDetector:
    """Fast (~1ms) background-invariant detector for 《星布谷地》 dialogue states."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "dialogue"):
        self._image_root = image_root
        self._quote_template: tuple[str, np.ndarray, np.ndarray] | None = None
        self._arrow_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._dots_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._load_templates()

    def _load_one(self, filename: str) -> tuple[str, np.ndarray, np.ndarray] | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        if raw.shape[2] == 4:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
        else:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return (filename, bgr, alpha)

    def _load_templates(self) -> None:
        self._quote_template = self._load_one("bubble_quote.png")
        for name in ("continue_cream.png", "continue_gold.png"):
            item = self._load_one(name)
            if item is not None:
                self._arrow_templates.append(item)
        item = self._load_one("continue_dots.png")
        if item is not None:
            self._dots_templates.append(item)

    @property
    def ready(self) -> bool:
        return bool(self._quote_template or self._arrow_templates or self._dots_templates)

    @staticmethod
    def _match_masked(crop: np.ndarray, bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
        if crop.shape[0] < bgr.shape[0] or crop.shape[1] < bgr.shape[1]:
            return (0.0, 0.0)
        sq_res = cv2.matchTemplate(crop, bgr, cv2.TM_SQDIFF_NORMED, mask=alpha)
        sq_score = 1.0 - float(cv2.minMaxLoc(sq_res)[0])
        cc_res = cv2.matchTemplate(crop, bgr, cv2.TM_CCOEFF_NORMED, mask=alpha)
        cc_res = np.nan_to_num(cc_res, nan=0.0, posinf=0.0, neginf=0.0)
        cc_score = float(cv2.minMaxLoc(cc_res)[1])
        return (sq_score, cc_score)

    def _match_bubble_quote(self, frame: np.ndarray) -> tuple[float, float] | None:
        if self._quote_template is None:
            return None
        qx, qy, qw, qh = QUOTE_ROI
        crop = frame[qy : qy + qh, qx : qx + qw]
        _, bgr, alpha = self._quote_template
        sq, cc = self._match_masked(crop, bgr, alpha)
        if sq >= QUOTE_SQ_THRESHOLD and cc >= QUOTE_CC_THRESHOLD:
            return (sq, cc)
        return None

    @staticmethod
    def _has_cream_bubble_body(frame: np.ndarray) -> bool:
        x, y, w, h = BUBBLE_INTERIOR_ROI
        box = frame[y : y + h, x : x + w]
        b = box[:, :, 0].astype(np.int16)
        g = box[:, :, 1].astype(np.int16)
        r = box[:, :, 2].astype(np.int16)
        # Warm cream background (median BGR ~ [212, 234, 236]).
        cream = (
            (b >= 190) & (b <= 238)
            & (g >= 215) & (g <= 252)
            & (r >= 220) & (r <= 254)
            & (r >= b + 10)
        )
        if float(cream.mean()) < MIN_BUBBLE_CREAM_RATIO:
            return False
        # Accept any colored narration/dialogue text (dark brown, warm light brown,
        # green, cyan, gold) by measuring non-cream ink pixels inside the bubble.
        ink = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236)) > 35
        return float(ink.mean()) >= MIN_BUBBLE_TEXT_RATIO

    @staticmethod
    def _find_choice_pills(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect right-side dialogue choice capsules (golden quest pills & charcoal normal pills).

        Golden quest pills (solid BGR ~ [106, 211, 244] with dark text) are prioritized
        ahead of charcoal normal pills (solid BGR ~ [42, 46, 53] with white text).
        """
        cx, cy, cw, ch = CHOICE_ROI
        roi = frame[cy : cy + ch, cx : cx + cw]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        found: list[tuple[int, int, int, int, int]] = []

        # 1. Golden quest / task completion pills (e.g. "家具做好了！", "关于友邻服饰。").
        # Tight tolerance (±4 around flat UI fill [106, 211, 244]) keeps the capsule cleanly
        # separated from shaded yellow 3D scenery (like cottage doors) behind it.
        gold = (np.abs(b - 106) <= 4) & (np.abs(g - 211) <= 4) & (np.abs(r - 244) <= 4)
        count, _, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w >= 85 and 30 <= h <= 96 and area / float(w * h) >= 0.50:
                patch = roi[y : y + h, x : x + w]
                dark = (patch[:, :, 0] < 120) & (patch[:, :, 1] < 120) & (patch[:, :, 2] < 130)
                if float(dark.mean()) >= 0.015:
                    found.append((0, int(x + cx), int(y + cy), int(w), int(h)))

        # 2. Standard charcoal choice pills (1-line and 2-line).
        charcoal = (np.abs(b - 42) <= 14) & (np.abs(g - 46) <= 14) & (np.abs(r - 53) <= 14)
        count, _, stats, _ = cv2.connectedComponentsWithStats(charcoal.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w >= 85 and 30 <= h <= 96 and area / float(w * h) >= 0.50:
                patch = roi[y : y + h, x : x + w]
                white = (patch[:, :, 0] > 190) & (patch[:, :, 1] > 190) & (patch[:, :, 2] > 190)
                if float(white.mean()) >= 0.015:
                    found.append((1, int(x + cx), int(y + cy), int(w), int(h)))

        found.sort(key=lambda item: (item[0], item[2]))
        return [(x, y, w, h) for _, x, y, w, h in found]

    def _has_waiting_dots(self, frame: np.ndarray) -> bool:
        """Detect the 3-dot waiting wave (`○ ○ ○`) that cannot be sped up with F.

        Uses both animation-invariant blob geometry (3 aligned dots inside the
        blank bottom-center strip of the bubble) and the `continue_dots.png` template.
        """
        crop = frame[666:688, 610:672]
        b = crop[:, :, 0].astype(np.int16)
        g = crop[:, :, 1].astype(np.int16)
        r = crop[:, :, 2].astype(np.int16)
        diff = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236))
        count, _, stats, _ = cv2.connectedComponentsWithStats((diff > 25).astype(np.uint8))
        dots = [
            (stats[i][0], stats[i][1], stats[i][2], stats[i][3])
            for i in range(1, count)
            if 8 <= stats[i][2] <= 18 and 8 <= stats[i][3] <= 18 and stats[i][4] >= 50
        ]
        if len(dots) >= 3:
            ys = [d[1] for d in dots]
            if max(ys) - min(ys) <= 4:
                return True

        dx, dy, dw, dh = DOTS_ROI
        dots_crop = frame[dy : dy + dh, dx : dx + dw]
        for _, bgr, alpha in self._dots_templates:
            sq, cc = self._match_masked(dots_crop, bgr, alpha)
            if sq >= DOTS_SQ_THRESHOLD and cc >= DOTS_CC_THRESHOLD:
                return True
        return False

    def detect(self, frame: np.ndarray | None) -> DialogueHit | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._has_cream_bubble_body(frame):
            return None
        quote_scores = self._match_bubble_quote(frame)
        if self._quote_template is not None and quote_scores is None:
            return None
        # Return choice pills first so Exploration can click or pause per user setting.
        pills = self._find_choice_pills(frame)
        if pills:
            return DialogueHit(
                "choice",
                f"choice_{len(pills)}",
                1.0,
                1.0,
                box=pills[0],
                choice_count=len(pills),
                choice_boxes=tuple(pills),
            )
        # Pause cleanly on the 3-dot waiting indicator (`○ ○ ○`).
        if self._has_waiting_dots(frame):
            return None

        ax, ay, aw, ah = ARROW_ROI
        arrow_crop = frame[ay : ay + ah, ax : ax + aw]
        best_arrow: DialogueHit | None = None
        for name, bgr, alpha in self._arrow_templates:
            sq, cc = self._match_masked(arrow_crop, bgr, alpha)
            if sq >= ARROW_SQ_THRESHOLD and cc >= ARROW_CC_THRESHOLD:
                hit = DialogueHit("teardrop", name, sq, cc)
                if best_arrow is None or (hit.cc_score, hit.sq_score) > (best_arrow.cc_score, best_arrow.sq_score):
                    best_arrow = hit
        if best_arrow is not None:
            return best_arrow

        # Confirmed dialogue bubble with text, no choice pills, and no 3-dot wait:
        # press advance key to speed up text reveal.
        if quote_scores is not None:
            return DialogueHit("typing", "bubble_quote.png", quote_scores[0], quote_scores[1])
        return None


class Exploration(Runtime):
    """Resident assist runner invoked by `MaaPetit_Exploration`."""

    FOREGROUND_INTERVAL = 0.25
    BACKGROUND_INTERVAL = 0.55
    PICKUP_INTERVAL = 0.14
    PICKUP_COOLDOWN = 0.24
    FISHING_INTERVAL = 0.08
    FISHING_COOLDOWN = 0.80
    AUTO_EAT_INTERVAL = 0.80
    AUTO_EAT_COOLDOWN = 2.80
    AUTO_EAT_GUARD = 1.50
    AUTO_JUMP_INTERVAL = 0.10
    AUTO_JUMP_COOLDOWN = 0.55
    AUTO_CATCH_INTERVAL = 0.08
    AUTO_CATCH_COOLDOWN = 0.75
    AUTO_BUG_INTERVAL = 0.08
    AUTO_BUG_COOLDOWN = 0.75
    RHYTHM_INTERVAL = 0.06
    RHYTHM_COOLDOWN = 2.0
    COOKING_INTERVAL = 0.18
    COOKING_COOLDOWN = 0.40
    COOKING_SHOWCASE_COOLDOWN = 0.22
    COOKING_POST_SKIP_WINDOW = 15.0
    TYPING_COOLDOWN = 0.30
    TEARDROP_COOLDOWN = 0.48
    CHOICE_COOLDOWN = 0.48
    CLOSING_LINE_GUARD = 1.0
    TYPING_RETRY_GUARD = 1.2

    def __init__(self, context):
        super().__init__(context)
        self._detector = DialogueDetector()
        self._pickup = PickupDetector()
        self._fishing_vision = None
        self._food_vision = None
        self._tongs_vision = None
        self._bug_vision = None
        self._rhythm_vision = None
        self._cooking_vision = None

    @staticmethod
    def _bubble_text_sig(frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        crop = frame[540:668, 370:900]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def _sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 3.5

    @staticmethod
    def _bubble_text_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        """Detect text changes inside the opaque cream bubble, including short 1-line pages.

        A single short line occupies only ~1.5-2.5% of the bubble interior, so replacing
        Page 1 with a different 1-line Page 2 can produce a whole-box mean diff of ~2.5
        (< 3.5) while still shifting dozens of local grid cells sharply (>= 12 gray levels).
        """
        if prev is None or curr is None:
            return True
        diff = np.abs(prev - curr)
        return float(diff.mean()) >= 3.5 or int(np.count_nonzero(diff >= 12)) >= 6

    def _feature_enabled(self, node: str, default: bool = True) -> bool:
        params = node_action_params(self.context, node)
        return bool(params.get("value", default))

    def _choice_mode(self) -> str:
        params = node_action_params(self.context, "MaaPetit_Assist_DialogueChoice")
        mode = str(params.get("mode", "first")).strip().lower()
        return mode if mode in {"first", "single", "pause"} else "first"

    def _choice_blacklist_config(self) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
        params = node_action_params(self.context, "MaaPetit_Assist_DialogueChoice")
        skip_npc_menu = bool(params.get("skip_npc_menu", True))
        custom_blacklist = parse_dialogue_choice_keywords(params.get("blacklist", ""))
        combined = parse_dialogue_choice_keywords((
            *(DEFAULT_DIALOGUE_CHOICE_BLACKLIST if skip_npc_menu else ()),
            *custom_blacklist,
        ))
        return (skip_npc_menu, custom_blacklist, combined)

    @staticmethod
    def _choice_menu_sig(
        frame: np.ndarray | None,
        roi: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        crop = frame[ry : ry + rh, rx : rx + rw]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)

    def _should_skip_choice_menu(
        self,
        frame: np.ndarray,
        hit: DialogueHit,
        blacklist: tuple[str, ...],
        cache: dict[str, object],
    ) -> tuple[bool, str | None]:
        """Pause auto-selection when any visible dialogue choice hits the blacklist.

        Caches the OCR decision per visual signature of the choice capsule region so a paused
        neighbor/NPC menu incurs only one OCR call instead of running OCR every poll tick.
        """
        if not blacklist:
            return (False, None)
        boxes = hit.choice_boxes if hit.choice_boxes else ((hit.box,) if hit.box is not None else ())
        menu_roi = choice_menu_roi(boxes)
        sig = self._choice_menu_sig(frame, menu_roi)
        cached_sig = cache.get("sig")
        empty_streak = int(cache.get("empty_streak", 0))
        if (
            sig is not None
            and cached_sig is not None
            and empty_streak == 0
            and not self._sig_changed(cached_sig, sig)
        ):
            matched_cached = cache.get("matched")
            return (matched_cached is not None, matched_cached if isinstance(matched_cached, str) else None)

        ocr_hits = self.ocr(roi=menu_roi, frame=frame)
        texts = [h.text for h in ocr_hits if isinstance(h.text, str) and h.text.strip()]
        if not texts:
            next_empty = empty_streak + 1
            if next_empty < 2:
                # Choice capsules can appear 1 tick before text finishes fading in; wait 1 poll.
                cache["empty_streak"] = next_empty
                return (True, None)
            cache["sig"] = sig
            cache["matched"] = None
            cache["empty_streak"] = 0
            return (False, None)

        matched = match_dialogue_choice_blacklist(texts, blacklist)
        cache["sig"] = sig
        cache["matched"] = matched
        cache["empty_streak"] = 0
        return (matched is not None, matched)

    def _assist_pause(self, seconds: float) -> bool:
        deadline = wall_time.monotonic() + max(0.0, float(seconds))
        while True:
            if self.stopped:
                return False
            if self._input is not None and not self._input.window_alive():
                raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
            remaining = deadline - wall_time.monotonic()
            if remaining <= 0:
                return True
            wall_time.sleep(min(0.05, remaining))

    def _capture_assist(self):
        job = self.controller.post_screencap()
        job.wait()
        if not job.succeeded:
            return None
        frame = self.controller.cached_image
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        try:
            require_game_frame(frame)
        except GameFrameSizeError:
            return None
        return frame

    def _advance_dialogue(self, adapter: ForegroundInput, foreground: bool, *, prefer_bg_click: bool = False) -> bool:
        binding = self.game_keys.get("skip")
        if binding.kind == "mouse":
            if foreground:
                return adapter.click_mouse(binding.code, seconds=0.04)
            if binding.code == 0:
                return adapter.click_window_pos(640, 620, self._assist_pause, seconds=0.06)
            return False
        # Foreground uses native Maa key input (zero cursor movement).
        if foreground:
            return bool(self.controller.post_click_key(binding.code).wait().succeeded)
        # Background dialogue: prefer invisible window-scoped key first; fall back to
        # borrowed-cursor click on the dialogue bubble only if the key stops advancing.
        if prefer_bg_click:
            return adapter.click_window_pos(640, 620, self._assist_pause, seconds=0.06)
        return adapter.click_window_key(binding.code, self._assist_pause, seconds=0.06)

    def _click_choice(self, adapter: ForegroundInput, box: tuple[int, int, int, int], foreground: bool) -> bool:
        x, y, w, h = box
        cx = max(0, min(1279, x + w // 2))
        cy = max(0, min(719, y + h // 2))
        return self._click_point(adapter, (cx, cy), foreground)

    def _click_point(self, adapter: ForegroundInput, point: tuple[int, int], foreground: bool) -> bool:
        cx = max(0, min(1279, int(point[0])))
        cy = max(0, min(719, int(point[1])))
        if foreground:
            return bool(self.controller.post_click(cx, cy).wait().succeeded)
        return adapter.click_window_pos(cx, cy, self._assist_pause, seconds=0.05)

    def _press_escape(self, adapter: ForegroundInput, foreground: bool) -> bool:
        if foreground:
            return bool(self.controller.post_click_key(27).wait().succeeded)
        return adapter.click_window_key(27, self._assist_pause, seconds=0.06)

    def _trigger_pickup(self, adapter: ForegroundInput, foreground: bool) -> bool:
        # 3D world interact (`F`) requires foreground focus in 《星布谷地》.
        if not foreground:
            return False
        binding = self.game_keys.get("interact")
        if binding.kind == "mouse":
            return adapter.click_mouse(binding.code, seconds=0.04)
        return bool(self.controller.post_click_key(binding.code).wait().succeeded)

    def _run_auto_reel(self, adapter: ForegroundInput, vision):
        """Reel a hooked fish with initial lift hold, red-line pulsing, and background support."""
        from fishing_vision import run_reel_loop

        return run_reel_loop(
            adapter,
            vision,
            capture_frame=self._capture_assist,
            sleep_fn=self._assist_pause,
            is_stopped=lambda: self.stopped,
            now_fn=wall_time.monotonic,
            detect_dialogue=self._detector.detect if self._detector.ready else None,
            reel_timeout=45.0,
            allow_background=not adapter.capture_requires_foreground,
        )

    def _pickup_filter_config(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        params = node_action_params(self.context, "MaaPetit_Assist_PickupFilter")
        skip_snowball = bool(params.get("skip_snowball", True))
        custom_blacklist = parse_pickup_keywords(params.get("blacklist", ""))
        custom_whitelist = parse_pickup_keywords(params.get("whitelist", ""))
        blacklist = parse_pickup_keywords((
            *(DEFAULT_PICKUP_BLACKLIST if skip_snowball else ()),
            *custom_blacklist,
        ))
        return (blacklist, custom_whitelist)

    def run_assist(self) -> bool:
        dialogue_on = self._feature_enabled("MaaPetit_Assist_Dialogue", True)
        pickup_on = self._feature_enabled("MaaPetit_Assist_Pickup", False)
        fishing_on = self._feature_enabled("MaaPetit_Assist_Fishing", False)
        auto_eat_on = self._feature_enabled("MaaPetit_Assist_AutoEat", False)
        auto_jump_on = self._feature_enabled("MaaPetit_Assist_AutoJump", False)
        auto_catch_on = self._feature_enabled("MaaPetit_Assist_AutoCatch", False)
        auto_bug_on = self._feature_enabled("MaaPetit_Assist_AutoBug", False)
        rhythm_on = self._feature_enabled("MaaPetit_Assist_Rhythm", False)
        cooking_on = self._feature_enabled("MaaPetit_Assist_Cooking", False)
        if (
            not dialogue_on
            and not pickup_on
            and not fishing_on
            and not auto_eat_on
            and not auto_jump_on
            and not auto_catch_on
            and not auto_bug_on
            and not rhythm_on
            and not cooking_on
        ):
            self.log("未开启任何辅助功能，常驻助手已退出。")
            return True
        if dialogue_on and not self._detector.ready:
            self.log("缺少自动对话识别模板（resource/image/dialogue/），自动对话将跳过。")
            dialogue_on = False
        if pickup_on:
            if not self._pickup.ready:
                self.log("缺少自动拾取识别模板（resource/image/exploration/），自动拾取将跳过。")
                pickup_on = False
            else:
                blacklist, extra_whitelist = self._pickup_filter_config()
                self._pickup.configure_filter(blacklist=blacklist, extra_whitelist=extra_whitelist)
        if fishing_on:
            from fishing_vision import FishingVision
            self._fishing_vision = FishingVision()
            if not self._fishing_vision.bite_ready:
                self.log("缺少咬钩图标模板（resource/image/fishing/bite_icon.png），自动提竿将跳过。")
                fishing_on = False
        if auto_eat_on:
            from food_vision import FoodVision, VK_Z
            self._food_vision = FoodVision()
            if not self._food_vision.ready:
                self.log("缺少食物状态识别模板（resource/image/exploration/food_*.png），自动吃食物将跳过。")
                auto_eat_on = False
        else:
            VK_Z = ord("Z")
        if auto_jump_on:
            from jump_vision import has_jump_prompt
        else:
            has_jump_prompt = None
        if auto_catch_on:
            from tongs_vision import TongsVision
            self._tongs_vision = TongsVision()
            if not self._tongs_vision.ready:
                self.log("缺少赶海识别模板（resource/image/exploration/tongs_catch_icon.png），自动赶海将跳过。")
                auto_catch_on = False
        if auto_bug_on:
            from tongs_vision import BugNetVision
            self._bug_vision = BugNetVision()
            if not self._bug_vision.ready:
                self.log("缺少捕虫识别模板（resource/image/exploration/bug_catch_icon.png），自动捕虫将跳过。")
                auto_bug_on = False
        if rhythm_on:
            from rhythm_vision import RhythmVision, run_rhythm_session
            self._rhythm_vision = RhythmVision()
            if not self._rhythm_vision.ready:
                self.log("缺少节奏挑战识别模板（resource/image/rhythm/），自动节奏挑战将跳过。")
                rhythm_on = False
        else:
            run_rhythm_session = None
        if cooking_on:
            from cooking_vision import CookingVision
            self._cooking_vision = CookingVision()
            if not self._cooking_vision.ready:
                self.log("缺少辅助做菜识别模板（resource/image/exploration/cook_*.png），辅助做菜将跳过。")
                cooking_on = False
        if (
            not dialogue_on
            and not pickup_on
            and not fishing_on
            and not auto_eat_on
            and not auto_jump_on
            and not auto_catch_on
            and not auto_bug_on
            and not rhythm_on
            and not cooking_on
        ):
            return False

        adapter = self._foreground_input()
        binding = self.game_keys.get("skip")
        jump_binding = self.game_keys.get("jump")
        choice_mode = self._choice_mode()
        choice_skip_npc, choice_custom_blacklist, choice_blacklist = self._choice_blacklist_config()
        choice_labels = {
            "first": "自动选第一项",
            "single": "仅自动选唯一选项",
            "pause": "遇到选项暂停",
        }
        key_hint = "鼠标左键" if binding.kind == "mouse" else (
            "Space" if binding.code == 32 else chr(binding.code) if 32 < binding.code < 127 else f"VK_{binding.code}"
        )
        enabled_desc: list[str] = []
        if dialogue_on:
            choice_notes = [f"选项：{choice_labels[choice_mode]}"]
            if choice_mode != "pause" and choice_blacklist:
                if choice_skip_npc:
                    choice_notes.append("避开友邻/功能菜单")
                if choice_custom_blacklist:
                    preview = "/".join(choice_custom_blacklist[:3])
                    if len(choice_custom_blacklist) > 3:
                        preview += "…"
                    choice_notes.append(f"自定义排除：{preview}")
            enabled_desc.append(f"自动对话（推进键 {key_hint}，{'，'.join(choice_notes)}）")
        if pickup_on:
            filter_notes: list[str] = ["[F] 拾取/采集/收获"]
            if self._pickup.blacklist:
                preview = "/".join(self._pickup.blacklist[:3])
                if len(self._pickup.blacklist) > 3:
                    preview += "…"
                filter_notes.append(f"排除：{preview}")
            if self._pickup.extra_whitelist:
                preview = "/".join(self._pickup.extra_whitelist[:3])
                if len(self._pickup.extra_whitelist) > 3:
                    preview += "…"
                filter_notes.append(f"补充：{preview}")
            enabled_desc.append(f"自动拾取（{'，'.join(filter_notes)}）")
        if fishing_on:
            bg_note = "，支持后台收线" if not adapter.capture_requires_foreground else ""
            enabled_desc.append(f"自动提竿（咬钩自动收线 + 红线点按防断线{bg_note}）")
        if auto_eat_on:
            enabled_desc.append("自动吃食物（饥饿值为 0 且已配置食物时按 Z）")
        if auto_jump_on:
            enabled_desc.append("自动跳跃（右侧黄色跳跃提示出现时自动按空格）")
        if auto_catch_on:
            enabled_desc.append("自动赶海（出现黄色赶海捕捉提示时自动按左键）")
        if auto_bug_on:
            enabled_desc.append("自动捕虫（出现黄色蝴蝶捕捉提示时自动按左键）")
        if rhythm_on:
            enabled_desc.append("自动节奏挑战（阿莱舞台对局中纯视觉识别动作并按节拍按键）")
        if cooking_on:
            enabled_desc.append("辅助做菜（烹饪过场、熟练度展示与获得物品页自动按 Esc，不抢鼠标）")
        self.log(f"常驻辅助已启动：{'、'.join(enabled_desc)}。")

        session = active_session()
        now = wall_time.monotonic()
        intervals: dict[str, float] = {}
        cooldowns: dict[str, float] = {}
        if dialogue_on:
            intervals["dialogue"] = self.FOREGROUND_INTERVAL
            cooldowns["dialogue"] = self.TEARDROP_COOLDOWN
        if pickup_on:
            intervals["pickup"] = self.PICKUP_INTERVAL
            cooldowns["pickup"] = self.PICKUP_COOLDOWN
        if fishing_on:
            intervals["fishing"] = self.FISHING_INTERVAL
            cooldowns["fishing"] = self.FISHING_COOLDOWN
        if auto_eat_on:
            intervals["auto_eat"] = self.AUTO_EAT_INTERVAL
            cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
        if auto_jump_on:
            intervals["auto_jump"] = self.AUTO_JUMP_INTERVAL
            cooldowns["auto_jump"] = self.AUTO_JUMP_COOLDOWN
        if auto_catch_on:
            intervals["auto_catch"] = self.AUTO_CATCH_INTERVAL
            cooldowns["auto_catch"] = self.AUTO_CATCH_COOLDOWN
        if auto_bug_on:
            intervals["auto_bug"] = self.AUTO_BUG_INTERVAL
            cooldowns["auto_bug"] = self.AUTO_BUG_COOLDOWN
        if rhythm_on:
            intervals["rhythm"] = self.RHYTHM_INTERVAL
            cooldowns["rhythm"] = self.RHYTHM_COOLDOWN
        if cooking_on:
            intervals["cooking"] = self.COOKING_INTERVAL
            cooldowns["cooking"] = self.COOKING_COOLDOWN
        schedule = PeriodicSchedule(intervals, cooldowns, now=now)

        advances = 0
        pickups = 0
        reels = 0
        eats = 0
        jumps = 0
        catches = 0
        bugs = 0
        rhythm_runs = 0
        cooking_clicks = 0
        cook_armed_until = 0.0
        cook_reward_seen = False
        cook_reward_done = False
        cook_reward_miss = 0
        cook_showcase_seen = False
        cook_showcase_done = False
        cook_showcase_miss = 0
        eat_stall_streak = 0
        last_eat_at = 0.0
        eat_cooldown_until = 0.0
        last_dialogue_seen_at = 0.0
        last_teardrop_sig: np.ndarray | None = None
        last_teardrop_at = 0.0
        typing_acted_sig: np.ndarray | None = None
        typing_acted_at = 0.0
        bg_key_stall_count = 0
        bg_key_last_sig: np.ndarray | None = None
        bg_use_click_fallback = False
        choice_cache: dict[str, object] = {
            "sig": None,
            "matched": None,
            "empty_streak": 0,
            "logged_kw": None,
        }

        def _reset_choice_cache() -> None:
            choice_cache["sig"] = None
            choice_cache["matched"] = None
            choice_cache["empty_streak"] = 0
            choice_cache["logged_kw"] = None

        def _loop() -> bool:
            nonlocal advances, pickups, reels, eats, jumps, catches, bugs, rhythm_runs, cooking_clicks
            nonlocal cook_armed_until, cook_reward_seen, cook_reward_done, cook_reward_miss
            nonlocal cook_showcase_seen, cook_showcase_done, cook_showcase_miss, eat_stall_streak
            nonlocal last_eat_at, eat_cooldown_until, last_dialogue_seen_at
            nonlocal last_teardrop_sig, last_teardrop_at, typing_acted_sig, typing_acted_at
            nonlocal bg_key_stall_count, bg_key_last_sig, bg_use_click_fallback
            while not self.stopped:
                if not adapter.window_alive():
                    raise GameWindowClosed("连接的游戏窗口已经关闭。")
                if adapter.minimized():
                    if not self._assist_pause(0.25):
                        break
                    continue

                foreground = adapter.foreground()
                if dialogue_on:
                    schedule.intervals["dialogue"] = (
                        self.FOREGROUND_INTERVAL if foreground else self.BACKGROUND_INTERVAL
                    )
                if pickup_on:
                    schedule.intervals["pickup"] = self.PICKUP_INTERVAL if foreground else 0.30
                if fishing_on:
                    can_bg_fish = not adapter.capture_requires_foreground
                    schedule.intervals["fishing"] = (
                        self.FISHING_INTERVAL if (foreground or can_bg_fish) else 0.50
                    )
                if auto_eat_on:
                    schedule.intervals["auto_eat"] = self.AUTO_EAT_INTERVAL if foreground else 1.20
                if auto_jump_on:
                    schedule.intervals["auto_jump"] = self.AUTO_JUMP_INTERVAL if foreground else 0.40
                if auto_catch_on:
                    schedule.intervals["auto_catch"] = self.AUTO_CATCH_INTERVAL if foreground else 0.40
                if auto_bug_on:
                    schedule.intervals["auto_bug"] = self.AUTO_BUG_INTERVAL if foreground else 0.40
                if rhythm_on:
                    can_bg_rhythm = not adapter.capture_requires_foreground
                    schedule.intervals["rhythm"] = (
                        self.RHYTHM_INTERVAL if (foreground or can_bg_rhythm) else 0.50
                    )
                if cooking_on:
                    can_bg_cook = not adapter.capture_requires_foreground
                    schedule.intervals["cooking"] = (
                        self.COOKING_INTERVAL if (foreground or can_bg_cook) else 0.45
                    )

                now = wall_time.monotonic()
                due = schedule.due(now)
                if not due:
                    wait_for = max(0.02, schedule.deadline() - now)
                    fast_mode = fishing_on or auto_jump_on or auto_catch_on or auto_bug_on or rhythm_on
                    if not self._assist_pause(min(wait_for, 0.08 if fast_mode else 0.12)):
                        break
                    continue

                if adapter.capture_requires_foreground and not foreground:
                    for name in due:
                        schedule.checked(name, wall_time.monotonic(), acted=False)
                    continue

                frame = self._capture_assist()
                frame_ts = wall_time.monotonic()
                dialogue_active_now = False

                if "rhythm" in due and self._rhythm_vision is not None and run_rhythm_session is not None:
                    rhythm_acted = False
                    can_rhythm_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if frame is not None and can_rhythm_now and not self.stopped:
                        b_hit = self._rhythm_vision.detect_banner(frame)
                        if b_hit is not None:
                            rhythm_acted = True
                            rhythm_runs += 1
                            # Log locally without blocking RPC so Round 1's t_listen stays exact.
                            self.log(
                                f"检测到阿莱舞台「节奏挑战」（{b_hit.phase}），开始第 {rhythm_runs} 场自动接管。",
                                detail=True,
                            )
                            result = run_rhythm_session(
                                adapter,
                                self.controller,
                                self._rhythm_vision,
                                capture_frame=self._capture_assist,
                                sleep_fn=self._assist_pause,
                                is_stopped=lambda: self.stopped,
                                now_fn=wall_time.monotonic,
                                initial_phase=b_hit.phase,
                                initial_frame=frame,
                                initial_ts=frame_ts,
                                log_fn=lambda msg: self.log(msg, detail=True),
                            )
                            bar_note = f"，平均小节 {result.avg_bar_sec:.2f}s" if result.avg_bar_sec > 0 else ""
                            self.log(
                                f"自动节奏挑战第 {rhythm_runs} 场结束（状态：{result.outcome}，完成 {result.rounds} 轮，按键 {result.notes_played} 次{bar_note}）。"
                            )
                            now_r = wall_time.monotonic()
                            for name in due:
                                schedule.checked(name, now_r, acted=(name == "rhythm"))
                            continue
                    schedule.checked("rhythm", wall_time.monotonic(), acted=rhythm_acted)

                if "dialogue" in due:
                    hit = self._detector.detect(frame)
                    acted = False
                    if hit is None:
                        last_teardrop_sig = None
                        last_teardrop_at = 0.0
                        typing_acted_sig = None
                        typing_acted_at = 0.0
                        bg_key_stall_count = 0
                        bg_key_last_sig = None
                        bg_use_click_fallback = False
                        _reset_choice_cache()
                    elif not self.stopped and adapter.window_alive():
                        dialogue_active_now = True
                        now_d = wall_time.monotonic()
                        last_dialogue_seen_at = now_d
                        is_fg = adapter.foreground()
                        if hit.kind == "choice":
                            last_teardrop_sig = None
                            last_teardrop_at = 0.0
                            typing_acted_sig = None
                            typing_acted_at = 0.0
                            should_pick = (
                                choice_mode == "first"
                                or (choice_mode == "single" and hit.choice_count == 1)
                            )
                            if should_pick and hit.box is not None:
                                blocked, matched_kw = self._should_skip_choice_menu(
                                    frame, hit, choice_blacklist, choice_cache
                                )
                                if blocked:
                                    if matched_kw and choice_cache.get("logged_kw") != matched_kw:
                                        choice_cache["logged_kw"] = matched_kw
                                        self.log(
                                            f"检测到友邻/受保护对话选项（命中「{matched_kw}」），已暂停自动选择等待手动操作。",
                                            detail=True,
                                        )
                                else:
                                    acted = self._click_choice(adapter, hit.box, is_fg)
                                    schedule.cooldowns["dialogue"] = self.CHOICE_COOLDOWN
                        elif hit.kind == "teardrop":
                            _reset_choice_cache()
                            sig = self._bubble_text_sig(frame)
                            if not is_fg and not bg_use_click_fallback and binding.kind == "key":
                                if bg_key_last_sig is not None and not self._bubble_text_changed(bg_key_last_sig, sig):
                                    bg_key_stall_count += 1
                                    if bg_key_stall_count >= 2:
                                        bg_use_click_fallback = True
                                        self.log(
                                            "后台键盘消息连续 2 次未被游戏响应，已临时切换为短暂借用鼠标的后台点击推进。",
                                            detail=True,
                                        )
                                else:
                                    bg_key_stall_count = 0
                                bg_key_last_sig = sig
                            else:
                                bg_key_stall_count = 0
                                bg_key_last_sig = None
                            last_teardrop_sig = sig
                            last_teardrop_at = now_d
                            typing_acted_sig = None
                            typing_acted_at = 0.0
                            acted = self._advance_dialogue(
                                adapter,
                                is_fg,
                                prefer_bg_click=bg_use_click_fallback,
                            )
                            schedule.cooldowns["dialogue"] = self.TEARDROP_COOLDOWN
                        elif hit.kind == "typing":
                            _reset_choice_cache()
                            sig = self._bubble_text_sig(frame)
                            is_closing_same_line = (
                                last_teardrop_sig is not None
                                and (now_d - last_teardrop_at) < self.CLOSING_LINE_GUARD
                                and not self._bubble_text_changed(last_teardrop_sig, sig)
                            )
                            already_sped = (
                                typing_acted_sig is not None
                                and (now_d - typing_acted_at) < self.TYPING_RETRY_GUARD
                                and not self._bubble_text_changed(typing_acted_sig, sig)
                            )
                            if not is_closing_same_line and not already_sped:
                                acted = self._advance_dialogue(
                                    adapter,
                                    is_fg,
                                    prefer_bg_click=bg_use_click_fallback,
                                )
                                if acted:
                                    typing_acted_sig = sig
                                    typing_acted_at = now_d
                                    last_teardrop_sig = None
                                    last_teardrop_at = 0.0
                                    schedule.cooldowns["dialogue"] = self.TYPING_COOLDOWN
                        if acted:
                            advances += 1
                            if advances == 1 or advances % 25 == 0:
                                self.log(
                                    f"自动对话已触发 {advances} 次（最近状态：{hit.kind} / {hit.template}）。",
                                    detail=True,
                                )
                    schedule.checked("dialogue", wall_time.monotonic(), acted=acted)

                # Priority: check zero-stamina auto-eat BEFORE stamina-consuming tools
                # (fishing / tongs / bug net) so zero hunger always eats first instead of
                # triggering tool actions or interrupting the eating animation.
                stamina_tool_due = any(
                    name in due for name in ("fishing", "auto_catch", "auto_bug")
                )
                eat_blocks_stamina_tools = False
                if self._food_vision is not None and ("auto_eat" in due or stamina_tool_due):
                    eat_acted = False
                    now_e = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_e - last_dialogue_seen_at) < 0.60
                    in_eat_anim = last_eat_at > 0.0 and (now_e - last_eat_at) < self.AUTO_EAT_GUARD
                    if in_eat_anim:
                        eat_blocks_stamina_tools = True
                    if not in_dialogue_guard and frame is not None and adapter.foreground() and not self.stopped:
                        food_st = self._food_vision.inspect(frame)
                        if food_st.should_eat:
                            if now_e >= eat_cooldown_until:
                                eat_acted = bool(self.controller.post_click_key(VK_Z).wait().succeeded)
                                if eat_acted:
                                    eats += 1
                                    eat_stall_streak += 1
                                    last_eat_at = wall_time.monotonic()
                                    cooldown = (
                                        8.0 if eat_stall_streak >= 2 else self.AUTO_EAT_COOLDOWN
                                    )
                                    eat_cooldown_until = last_eat_at + cooldown
                                    schedule.cooldowns["auto_eat"] = cooldown
                                    eat_blocks_stamina_tools = True
                                    if eats == 1 or eats % 10 == 0:
                                        self.log(
                                            f"自动吃食物已触发 {eats} 次（饥饿值为 0，已按 Z）。",
                                            detail=True,
                                        )
                            elif eat_stall_streak < 2:
                                eat_blocks_stamina_tools = True
                        elif not in_eat_anim:
                            eat_stall_streak = 0
                            schedule.cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
                    if "auto_eat" in due or eat_acted:
                        schedule.checked("auto_eat", wall_time.monotonic(), acted=eat_acted)

                if "fishing" in due and self._fishing_vision is not None:
                    fishing_acted = False
                    can_reel_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if (
                        not dialogue_active_now
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and can_reel_now
                        and not self.stopped
                    ):
                        # Only scan for bite icon when actively fishing (Tab hidden) or if tool_tab unavailable.
                        in_water = (
                            not self._fishing_vision.tool_tab_ready
                            or not self._fishing_vision.is_tool_visible(frame)
                        )
                        if in_water:
                            bite = self._fishing_vision.detect_bite(frame)
                            if bite is not None:
                                fishing_acted = True
                                reels += 1
                                result = self._run_auto_reel(adapter, self._fishing_vision)
                                bg_tag = "，后台收线" if result.used_background else ""
                                self.log(
                                    f"自动提竿第 {reels} 次完成（状态：{result.outcome}，红线控线 {result.red_events} 次{bg_tag}）。",
                                    detail=True,
                                )
                    schedule.checked("fishing", wall_time.monotonic(), acted=fishing_acted)

                if "pickup" in due:
                    pickup_acted = False
                    # Guard: 3D interact (`F`) requires foreground, never during or right after a dialogue bubble.
                    now_p = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_p - last_dialogue_seen_at) < 0.55
                    if not in_dialogue_guard and frame is not None and adapter.foreground() and not self.stopped:
                        # If dialogue_on is disabled, still double-check no dialogue bubble is open.
                        if not dialogue_on and self._detector.ready and self._detector.detect(frame) is not None:
                            last_dialogue_seen_at = now_p
                        else:
                            p_hit = self._pickup.detect(frame, runtime=self)
                            if p_hit is not None and adapter.foreground() and not self.stopped:
                                pickup_acted = self._trigger_pickup(adapter, True)
                                if pickup_acted:
                                    pickups += 1
                                    if pickups == 1 or pickups % 20 == 0:
                                        self.log(
                                            f"自动拾取已触发 {pickups} 次（{p_hit.label} / {p_hit.kind}）。",
                                            detail=True,
                                        )
                    schedule.checked("pickup", wall_time.monotonic(), acted=pickup_acted)

                if "auto_jump" in due and has_jump_prompt is not None:
                    jump_acted = False
                    now_j = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_j - last_dialogue_seen_at) < 0.55
                    if not in_dialogue_guard and frame is not None and adapter.foreground() and not self.stopped:
                        if has_jump_prompt(frame):
                            if jump_binding.kind == "mouse":
                                jump_acted = adapter.click_mouse(jump_binding.code, seconds=0.04)
                            else:
                                jump_acted = bool(self.controller.post_click_key(jump_binding.code).wait().succeeded)
                            if jump_acted:
                                jumps += 1
                                if jumps == 1 or jumps % 20 == 0:
                                    self.log(
                                        f"自动跳跃已触发 {jumps} 次（检测到右侧黄色跳跃提示）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_jump", wall_time.monotonic(), acted=jump_acted)

                if "auto_catch" in due and self._tongs_vision is not None:
                    catch_acted = False
                    now_c = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_c - last_dialogue_seen_at) < 0.55
                    if (
                        not in_dialogue_guard
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                    ):
                        c_hit = self._tongs_vision.detect(frame)
                        if c_hit is not None and adapter.foreground() and not self.stopped:
                            catch_acted = adapter.click_mouse(0, seconds=0.05)
                            if catch_acted:
                                catches += 1
                                if catches == 1 or catches % 15 == 0:
                                    self.log(
                                        f"自动赶海已触发 {catches} 次（提示={c_hit.icon_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_catch", wall_time.monotonic(), acted=catch_acted)

                if "auto_bug" in due and self._bug_vision is not None:
                    bug_acted = False
                    now_b = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_b - last_dialogue_seen_at) < 0.55
                    if (
                        not in_dialogue_guard
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                    ):
                        b_hit = self._bug_vision.detect(frame)
                        if b_hit is not None and adapter.foreground() and not self.stopped:
                            bug_acted = adapter.click_mouse(0, seconds=0.05)
                            if bug_acted:
                                bugs += 1
                                if bugs == 1 or bugs % 15 == 0:
                                    self.log(
                                        f"自动捕虫已触发 {bugs} 次（提示={b_hit.icon_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_bug", wall_time.monotonic(), acted=bug_acted)

                if "cooking" in due and self._cooking_vision is not None:
                    cook_acted = False
                    can_cook_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if not dialogue_active_now and frame is not None and can_cook_now and not self.stopped:
                        now_k = wall_time.monotonic()
                        armed = now_k <= cook_armed_until
                        if not armed:
                            cook_armed_until = 0.0
                            cook_reward_seen = cook_reward_done = False
                            cook_showcase_seen = cook_showcase_done = False
                            cook_reward_miss = cook_showcase_miss = 0
                        allow_reward = armed and not cook_reward_done
                        allow_showcase = armed and not cook_showcase_done
                        c_hit = self._cooking_vision.detect(
                            frame,
                            allow_reward=allow_reward,
                            allow_showcase=allow_showcase,
                        )
                        if c_hit is None:
                            if cook_reward_seen and not cook_reward_done:
                                cook_reward_miss += 1
                                if cook_reward_miss >= 2:
                                    cook_reward_done = True
                            if cook_showcase_seen and not cook_showcase_done:
                                cook_showcase_miss += 1
                                if cook_showcase_miss >= 2:
                                    cook_showcase_done = True
                            if cook_reward_done and cook_showcase_done:
                                cook_armed_until = 0.0
                        elif not self.stopped and adapter.window_alive():
                            cook_acted = self._press_escape(adapter, adapter.foreground())
                            if cook_acted:
                                cooking_clicks += 1
                                now_done = wall_time.monotonic()
                                if c_hit.kind == "skip":
                                    cook_armed_until = now_done + self.COOKING_POST_SKIP_WINDOW
                                    cook_reward_seen = cook_reward_done = False
                                    cook_showcase_seen = cook_showcase_done = False
                                    cook_reward_miss = cook_showcase_miss = 0
                                    schedule.cooldowns["cooking"] = self.COOKING_COOLDOWN
                                elif c_hit.kind == "reward":
                                    cook_reward_seen = True
                                    cook_reward_miss = 0
                                    if cook_showcase_seen:
                                        cook_showcase_done = True
                                    cook_armed_until = max(cook_armed_until, now_done + 8.0)
                                    schedule.cooldowns["cooking"] = self.COOKING_COOLDOWN
                                else:
                                    cook_showcase_seen = True
                                    cook_showcase_miss = 0
                                    if cook_reward_seen:
                                        cook_reward_done = True
                                    cook_armed_until = max(cook_armed_until, now_done + 8.0)
                                    schedule.cooldowns["cooking"] = self.COOKING_SHOWCASE_COOLDOWN
                                if cooking_clicks == 1 or cooking_clicks % 10 == 0:
                                    stage_labels = {
                                        "skip": "按 Esc 跳过烹饪过场",
                                        "reward": "按 Esc 关闭获得物品页",
                                        "showcase": "按 Esc 加速菜品熟练度展示",
                                    }
                                    stage = stage_labels.get(c_hit.kind, c_hit.kind)
                                    self.log(
                                        f"辅助做菜已触发 {cooking_clicks} 次（最近状态：{stage}，score={c_hit.primary_score:.2f}/{c_hit.secondary_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("cooking", wall_time.monotonic(), acted=cook_acted)
            return True

        try:
            if session is not None:
                with session.coalesce_stop_queries(0.05), session.background_observation():
                    return _loop()
            return _loop()
        except GameWindowClosed:
            self.log("游戏窗口已关闭，自动对话已暂停等待重连。")
            return True
        except TaskStopped:
            return True
        finally:
            try:
                adapter.release()
            except Exception:
                pass

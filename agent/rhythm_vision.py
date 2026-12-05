"""Shared OpenCV vision & beat-replay helpers for 阿莱舞台「节奏挑战」in 《星布谷地》(Petit Planet).

Kept in a registration-free module so both resident assist (`daily/exploration.py`)
and future standalone tasks can import it cleanly without re-running `@agent_action`.

Design overview (100% vision-only, zero audio dependency, BPM-adaptive):
- Every gameplay round alternates between two equal-duration bars:
  1. LISTEN bar: top-center white banner 「记住当前动作」 while host 阿莱 demonstrates
     1..5 single-key poses (`A` left, `W` up, `D` right) from a fixed camera angle.
  2. PLAY bar: top-center yellow banner 「一起跳！」 where the player reproduces those
     exact poses on the matching musical beats.
- Session entry uses strict alpha-masked template matching (`banner_listen.png` /
  `banner_play.png`) for zero false positives anywhere outside the stage.
- Once inside an active rhythm session, bar switches are timed from frame-0 banner
  appearance (immune to scale-in animation lag) while host pose recording continues
  across the entire LISTEN bar (even after the banner fades out mid-bar) until PLAY starts.
- Consecutive identical keys (e.g. `W-W-W`, `A-A-A`) are separated from single-note
  return-to-idle animations via a causal post-impulse confirmation window: a genuine
  same-pose retrigger holds that active pose throughout the window, whereas an
  exit-to-idle impulse flips to `IDLE` right away.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time as wall_time

import cv2
import numpy as np

from daily.runtime import RESOURCE


# Normalized 1280x720 ROIs calibrated from full 《星布谷地》 rhythm-challenge captures.
LISTEN_BANNER_ROI = (504, 176, 272, 58)
PLAY_BANNER_ROI = (552, 176, 164, 58)
BANNER_COLOR_ROI = (500, 180, 280, 56)
HOST_POSE_ROI = (570, 330, 140, 180)

# Verified across full 5-minute session capture:
#   non-gameplay max <= 0.245, active gameplay >= 0.993.
BANNER_MATCH_THRESHOLD = 0.72
HOST_MIN_CONFIDENCE = 0.45

# Instantaneous frame-0 banner color thresholds (used ONLY once session is confirmed active).
PLAY_BANNER_YELLOW_MIN = 280
LISTEN_BANNER_WHITE_MIN = 350

# Rate-normalized motion impulse parameters (normalized to 33.3ms equivalent step).
MOTION_REF_TARGET_DT = 0.0333
MOTION_REF_MIN_DT = 0.025
MOTION_REF_MAX_DT = 0.090
RETRIG_ARM_MOTION = 6.0
RETRIG_SPIKE_MOTION = 11.5

# Replay timing offset (seconds) relative to `t_play + (t_onset - t_listen)`.
# Visual pose onset follows the musical beat by ~25ms while PLAY banner appears crisply
# on beat 0; +0.020s centers presses inside the generous (+-180ms) PERFECT window.
DEFAULT_REPLAY_BIAS = 0.020

VK_MAP: dict[str, int] = {
    "A": ord("A"),
    "W": ord("W"),
    "D": ord("D"),
}


@dataclass(frozen=True)
class BannerHit:
    phase: str  # "LISTEN" | "PLAY"
    score: float


@dataclass(frozen=True)
class HostSample:
    t: float
    pose: str  # "IDLE" | "A" | "W" | "D"
    score: float
    motion: float


@dataclass(frozen=True)
class RhythmNote:
    offset: float  # seconds after bar start (t_listen)
    key: str  # "A" | "W" | "D"
    kind: str  # "POSE" | "RETRIG"


@dataclass(frozen=True)
class RhythmSessionResult:
    rounds: int
    notes_played: int
    avg_bar_sec: float
    outcome: str  # "completed" | "stopped" | "window_lost"


def _load_rgba_template(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3:
        return None
    bgr = np.ascontiguousarray(raw[:, :, :3])
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        mask3 = np.ascontiguousarray(cv2.merge([alpha, alpha, alpha]))
    else:
        mask3 = np.full(bgr.shape, 255, dtype=np.uint8)
    return (bgr, mask3)


def _load_bgr_template(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.ndim != 3:
        return None
    return np.ascontiguousarray(raw)


class RhythmVision:
    """Fast vision detector for 阿莱舞台「节奏挑战」."""

    _HOST_FILES: dict[str, tuple[str, ...]] = {
        "IDLE": ("host_idle_1.png", "host_idle_2.png"),
        "A": ("host_a.png", "host_a_on.png"),
        "D": ("host_d.png", "host_d_on.png"),
        "W": ("host_w.png", "host_w_in.png", "host_w_on.png"),
    }

    def __init__(self, image_root: Path = RESOURCE / "image" / "rhythm"):
        self._image_root = image_root
        self._listen_tpl = _load_rgba_template(image_root / "banner_listen.png")
        self._play_tpl = _load_rgba_template(image_root / "banner_play.png")
        self._host_tpls: dict[str, list[np.ndarray]] = {}
        for pose, names in self._HOST_FILES.items():
            loaded: list[np.ndarray] = []
            for name in names:
                tpl = _load_bgr_template(image_root / name)
                if tpl is not None:
                    loaded.append(tpl)
            if loaded:
                self._host_tpls[pose] = loaded

    @property
    def ready(self) -> bool:
        return (
            self._listen_tpl is not None
            and self._play_tpl is not None
            and all(pose in self._host_tpls for pose in ("IDLE", "A", "W", "D"))
        )

    @staticmethod
    def _match_masked_roi(
        frame: np.ndarray,
        roi: tuple[int, int, int, int],
        tpl_pair: tuple[np.ndarray, np.ndarray] | None,
    ) -> float:
        if tpl_pair is None:
            return 0.0
        rx, ry, rw, rh = roi
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return 0.0
        tpl_bgr, tpl_mask = tpl_pair
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.shape[0] < tpl_bgr.shape[0] or crop.shape[1] < tpl_bgr.shape[1]:
            return 0.0
        res = cv2.matchTemplate(crop, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return float(max_val) if np.isfinite(max_val) else 0.0

    @staticmethod
    def detect_banner_fast(frame: np.ndarray | None) -> str | None:
        """Sub-0.1ms frame-0 phase detector (captures banners even during scale-in animation).

        Used ONLY after strict `detect_banner()` has confirmed an active rhythm session,
        or as a fast pre-filter before running the masked template match.
        """
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        bx, by, bw, bh = BANNER_COLOR_ROI
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0]
        g = crop[:, :, 1]
        r = crop[:, :, 2]
        yellow = int(((r > 210) & (g > 180) & (b < 125)).sum())
        if yellow >= PLAY_BANNER_YELLOW_MIN:
            return "PLAY"
        white = int(((r > 220) & (g > 220) & (b > 220)).sum())
        if white >= LISTEN_BANNER_WHITE_MIN:
            return "LISTEN"
        return None

    def detect_banner(self, frame: np.ndarray | None) -> BannerHit | None:
        """Strict zero-false-positive detector for active rhythm-challenge banners."""
        fast = self.detect_banner_fast(frame)
        if fast is None:
            return None
        if fast == "PLAY":
            play_score = self._match_masked_roi(frame, PLAY_BANNER_ROI, self._play_tpl)
            if play_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("PLAY", play_score)
            listen_score = self._match_masked_roi(frame, LISTEN_BANNER_ROI, self._listen_tpl)
            if listen_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("LISTEN", listen_score)
            return None
        listen_score = self._match_masked_roi(frame, LISTEN_BANNER_ROI, self._listen_tpl)
        if listen_score >= BANNER_MATCH_THRESHOLD:
            return BannerHit("LISTEN", listen_score)
        play_score = self._match_masked_roi(frame, PLAY_BANNER_ROI, self._play_tpl)
        if play_score >= BANNER_MATCH_THRESHOLD:
            return BannerHit("PLAY", play_score)
        return None

    def extract_host_crop(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        hx, hy, hw, hh = HOST_POSE_ROI
        return np.ascontiguousarray(frame[hy : hy + hh, hx : hx + hw])

    def classify_host_crop(self, crop: np.ndarray) -> tuple[str, float]:
        """Classify host 阿莱's pose from a 140x180 crop into `IDLE | A | W | D`."""
        best_pose = "IDLE"
        best_score = -1.0
        for pose, tpls in self._host_tpls.items():
            pose_best = -1.0
            for tpl in tpls:
                val = float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if np.isfinite(val) and val > pose_best:
                    pose_best = val
            if pose_best > best_score:
                best_score = pose_best
                best_pose = pose
        if best_score < HOST_MIN_CONFIDENCE:
            return ("IDLE", best_score)
        return (best_pose, best_score)


def parse_listen_notes(
    samples: list[HostSample],
    t_listen: float,
    t_play: float,
) -> list[RhythmNote]:
    """Extract ordered `(offset, key)` notes from one completed LISTEN bar.

    All guard intervals scale proportionally with the measured `bar_dur = t_play - t_listen`,
    keeping detection accurate across slow (110 BPM) and fast (150 / 170 BPM) tracks.
    """
    bar_dur = max(0.8, float(t_play - t_listen))
    start_skip = min(0.20, bar_dur * 0.09)
    end_margin = min(0.08, bar_dur * 0.035)
    min_pose_gap = max(0.11, min(0.22, bar_dur * 0.10))
    min_retrig_gap = max(0.13, min(0.25, bar_dur * 0.115))
    confirm_win = max(0.072, min(0.115, bar_dur * 0.050))

    window = [
        s for s in samples
        if (t_listen + start_skip) <= s.t <= (t_play - end_margin)
    ]
    if len(window) < 2:
        return []

    notes: list[RhythmNote] = []
    cur_active = "IDLE"
    motion_armed = False

    for j in range(1, len(window)):
        s = window[j]
        pose = s.pose
        if pose == "IDLE":
            cur_active = "IDLE"
            motion_armed = False
            continue

        if pose != cur_active:
            # Require at least one following sample to agree so 1-frame blend glitches are ignored.
            if j + 1 < len(window) and window[j + 1].pose == pose:
                if not notes or (s.t - (t_listen + notes[-1].offset)) >= min_pose_gap:
                    notes.append(RhythmNote(offset=s.t - t_listen, key=pose, kind="POSE"))
                    cur_active = pose
                    motion_armed = False
        else:
            if s.motion < RETRIG_ARM_MOTION:
                motion_armed = True
            elif motion_armed and s.motion >= RETRIG_SPIKE_MOTION:
                # Causal check: genuine repeated note holds the same active pose throughout
                # the post-impulse confirm window (~100ms); return-to-idle impulses flip to IDLE quickly.
                future_poses = [
                    window[m].pose
                    for m in range(j + 1, len(window))
                    if window[m].t <= s.t + confirm_win
                ]
                if len(future_poses) >= 2 and all(p == pose for p in future_poses):
                    if not notes or (s.t - (t_listen + notes[-1].offset)) >= min_retrig_gap:
                        notes.append(RhythmNote(offset=s.t - t_listen, key=pose, kind="RETRIG"))
                        motion_armed = False

    return notes


def _compute_fps_invariant_motion(
    history: deque[tuple[float, np.ndarray]],
    now_t: float,
    crop: np.ndarray,
) -> float:
    """Compute rate-normalized mean absdiff equivalent to a 33.3ms step."""
    best_ref: tuple[float, np.ndarray] | None = None
    best_err = 999.0
    for prev_t, prev_crop in reversed(history):
        dt = now_t - prev_t
        if dt < MOTION_REF_MIN_DT:
            continue
        if dt > MOTION_REF_MAX_DT:
            break
        err = abs(dt - MOTION_REF_TARGET_DT)
        if err < best_err:
            best_err = err
            best_ref = (dt, prev_crop)
    if best_ref is None:
        return 0.0
    dt, ref_crop = best_ref
    raw = float(np.mean(cv2.absdiff(crop, ref_crop)))
    # Normalize if capture jitter caused a wider-than-33ms interval so 2-frame jumps
    # do not inflate exit-to-idle motion into a false retrigger spike.
    if dt > MOTION_REF_TARGET_DT * 1.15:
        raw *= MOTION_REF_TARGET_DT / dt
    return raw


def run_rhythm_session(
    adapter,
    controller,
    vision: RhythmVision,
    *,
    capture_frame: Callable[[], np.ndarray | None],
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    now_fn: Callable[[], float] = wall_time.monotonic,
    initial_phase: str = "LISTEN",
    initial_frame: np.ndarray | None = None,
    replay_bias: float = DEFAULT_REPLAY_BIAS,
    log_fn: Callable[[str], None] | None = None,
) -> RhythmSessionResult:
    """Run one complete rhythm-challenge session until the song ends or user stops."""
    phase = initial_phase
    now = now_fn()
    t_listen = now if phase == "LISTEN" else 0.0
    t_play = now if phase == "PLAY" else 0.0
    phase_entered_at = now
    last_verified_banner_at = now

    listen_samples: list[HostSample] = []
    crop_history: deque[tuple[float, np.ndarray]] = deque(maxlen=16)
    pending_notes: list[RhythmNote] = []
    next_note_idx = 0

    rounds = 0
    notes_played = 0
    bar_durations: list[float] = []

    def _record_host(frame: np.ndarray, ts: float) -> None:
        crop = vision.extract_host_crop(frame)
        if crop is None:
            return
        pose, score = vision.classify_host_crop(crop)
        motion = _compute_fps_invariant_motion(crop_history, ts, crop)
        crop_history.append((ts, crop))
        listen_samples.append(HostSample(t=ts, pose=pose, score=score, motion=motion))

    def _tap_key(key: str) -> bool:
        vk = VK_MAP.get(key)
        if vk is None or is_stopped():
            return False
        if adapter.foreground():
            return bool(controller.post_click_key(vk).wait().succeeded)
        if not adapter.capture_requires_foreground and adapter.capturable():
            return bool(adapter.click_window_key(vk, sleep_fn, seconds=0.04))
        return False

    if phase == "LISTEN" and initial_frame is not None:
        _record_host(initial_frame, now)

    # After the final PLAY bar finishes, banners disappear for ~25s during celebration;
    # 4.2s without seeing any banner cleanly ends the rhythm session.
    NO_BANNER_EXIT_SEC = 4.2
    # Minimum elapsed time inside a bar before allowing a phase transition (shortest possible
    # 4-beat bar at 170 BPM is 1.41s, so 0.85s safely prevents bounce/fade glitches).
    MIN_BAR_SWITCH_SEC = 0.85
    SAMPLE_STEP_SEC = 0.030  # ~33Hz sampling

    while not is_stopped():
        if not adapter.window_alive():
            return RhythmSessionResult(
                rounds=rounds,
                notes_played=notes_played,
                avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
                outcome="window_lost",
            )

        # In PLAY phase, fire due notes tightly BEFORE capturing so screencap never delays a beat.
        if phase == "PLAY" and next_note_idx < len(pending_notes):
            note = pending_notes[next_note_idx]
            target_t = t_play + note.offset + replay_bias
            rem = target_t - now_fn()
            if rem <= 0.008:
                if _tap_key(note.key):
                    notes_played += 1
                next_note_idx += 1
                continue
            if rem <= SAMPLE_STEP_SEC:
                if not sleep_fn(rem):
                    break
                continue

        loop_start = now_fn()
        frame = capture_frame()
        ts = now_fn()
        if frame is None:
            if not sleep_fn(0.03):
                break
            continue

        # Fast frame-0 banner check (catches the very first frame of LISTEN/PLAY even during scale-in).
        fast_phase = vision.detect_banner_fast(frame)
        if fast_phase is not None:
            last_verified_banner_at = ts
            if fast_phase != phase and (ts - phase_entered_at) >= MIN_BAR_SWITCH_SEC:
                if fast_phase == "LISTEN":
                    phase = "LISTEN"
                    t_listen = ts
                    phase_entered_at = ts
                    listen_samples.clear()
                    crop_history.clear()
                    pending_notes = []
                    next_note_idx = 0
                elif fast_phase == "PLAY":
                    prev_phase = phase
                    phase = "PLAY"
                    t_play = ts
                    phase_entered_at = ts
                    if prev_phase == "LISTEN" and t_listen > 0.0:
                        bar_dur = ts - t_listen
                        if 0.8 <= bar_dur <= 6.0:
                            bar_durations.append(bar_dur)
                        pending_notes = parse_listen_notes(listen_samples, t_listen, t_play)
                        next_note_idx = 0
                        rounds += 1
                        if log_fn is not None:
                            seq = "".join(n.key for n in pending_notes) or "(无)"
                            log_fn(
                                f"节奏挑战第 {rounds} 轮：识别到 {seq}（小节 {bar_dur:.2f}s）。"
                            )
                    else:
                        pending_notes = []
                        next_note_idx = 0
                    listen_samples.clear()
                    crop_history.clear()
        else:
            if (ts - last_verified_banner_at) >= NO_BANNER_EXIT_SEC:
                return RhythmSessionResult(
                    rounds=rounds,
                    notes_played=notes_played,
                    avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
                    outcome="completed",
                )

        # CRITICAL: keep recording host poses throughout the ENTIRE LISTEN bar — even after
        # the white banner fades out mid-bar — right up until the PLAY bar begins!
        if phase == "LISTEN":
            _record_host(frame, ts)

        # Pace loop cleanly while waking early if a scheduled PLAY note is approaching.
        elapsed = now_fn() - loop_start
        wait = max(0.005, SAMPLE_STEP_SEC - elapsed)
        if phase == "PLAY" and next_note_idx < len(pending_notes):
            note = pending_notes[next_note_idx]
            rem = (t_play + note.offset + replay_bias) - now_fn()
            wait = min(wait, max(0.0, rem))
        if wait > 0.002:
            if not sleep_fn(wait):
                break

    return RhythmSessionResult(
        rounds=rounds,
        notes_played=notes_played,
        avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
        outcome="stopped",
    )

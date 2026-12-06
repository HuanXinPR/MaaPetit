"""Upstream v0.1.13 (3fb7105..e39b9a2) selective regression tests (zero telemetry)."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import bazaar_fishing_vision as bv_mod
import coastal_vision as cv_mod
import fishing_vision as fv_mod
from daily.exploration import DEFAULT_PICKUP_BLACKLIST, PickupDetector


class TestReelLoopOptimalStrategyV13(unittest.TestCase):
    class _FakeClockAdapter:
        def __init__(self, *, fg: bool = True) -> None:
            self.buttons: set[int] = set()
            self._fg = fg
            self.alive = True
            self.events: list[tuple[float, str]] = []
            self.now = 0.0

        def window_alive(self) -> bool:
            return self.alive

        def foreground(self) -> bool:
            return self._fg

        def capturable(self) -> bool:
            return True

        def mouse_down(self, btn: int) -> None:
            self.buttons.add(btn)
            self.events.append((self.now, "down"))

        def release_mouse(self, btn: int) -> None:
            self.buttons.discard(btn)
            self.events.append((self.now, "up"))

    def test_sdr_high_duty_red_pulse_flushes_promptly_and_resumes_immediately(self) -> None:
        adapter = self._FakeClockAdapter()
        seg = (500, 300, 620, 420)

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: seg if 1.40 <= adapter.now < 2.40 else None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 1)
        self.assertNotIn(0, adapter.buttons)

        releases: list[tuple[float, float]] = []
        holds_during_red: list[float] = []
        down_at: float | None = None
        up_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                if up_at is not None:
                    releases.append((up_at, ts - up_at))
                    up_at = None
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= 1.40 and ts <= 2.60:
                    holds_during_red.append(ts - down_at)
                up_at = ts
                down_at = None

        self.assertTrue(all(1.38 <= t_up <= 2.45 for t_up, _ in releases), f"unexpected release timing: {releases}")
        self.assertGreaterEqual(len(releases), 4)
        for _, dur in releases:
            self.assertAlmostEqual(dur, fv_mod.RED_RELEASE_S, delta=1e-6)
        self.assertTrue(holds_during_red)
        self.assertLess(max(holds_during_red), 0.25)
        total_red_rel = sum(dur for t_up, dur in releases if 1.40 <= t_up < 2.40)
        self.assertGreater(1.0 - total_red_rel / 1.0, 0.70)

    def test_hdr_guard_caps_continuous_hold_when_red_detection_is_blind(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 3.20,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=True,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 0)
        self.assertNotIn(0, adapter.buttons)

        holds_after_lift: list[float] = []
        rels_after_lift: list[float] = []
        down_at: float | None = None
        up_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                if up_at is not None and up_at >= fv_mod.INITIAL_LIFT_HOLD_S:
                    rels_after_lift.append(ts - up_at)
                up_at = None
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= fv_mod.INITIAL_LIFT_HOLD_S:
                    holds_after_lift.append(ts - down_at)
                up_at = ts
                down_at = None

        self.assertGreaterEqual(len(rels_after_lift), 3)
        for dur in rels_after_lift:
            self.assertAlmostEqual(dur, fv_mod.HDR_HEARTBEAT_RELEASE_S, delta=1e-6)
        self.assertTrue(holds_after_lift)
        self.assertLess(max(holds_after_lift), 0.56)

    def test_red_flicker_is_debounced_without_double_flush(self) -> None:
        adapter = self._FakeClockAdapter()
        seg = (500, 300, 620, 420)
        frame_idx = 0

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        def _detect_red(_frame, region=None):
            nonlocal frame_idx
            frame_idx += 1
            if 1.40 <= adapter.now < 2.00:
                return None if frame_idx == 2 else seg
            return None

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 2.30,
            detect_red_line=_detect_red,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 1)
        self.assertNotIn(0, adapter.buttons)

    def test_round_2_shifted_red_line_recovers_after_round_1_lock(self) -> None:
        adapter = self._FakeClockAdapter()
        seg_r1 = (780, 220, 980, 300)
        seg_r2 = (300, 440, 390, 510)

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        def _seg_in_region(seg: tuple[int, int, int, int], region: tuple[int, int, int, int] | None) -> bool:
            if region is None:
                return True
            rx, ry, rw, rh = region
            x1, y1, x2, y2 = seg
            return rx <= min(x1, x2) and max(x1, x2) <= rx + rw and ry <= min(y1, y2) and max(y1, y2) <= ry + rh

        def _detect_red(_frame, region=None):
            if 1.30 <= adapter.now < 2.00:
                return seg_r1 if _seg_in_region(seg_r1, region) else None
            if 2.80 <= adapter.now < 3.60:
                return seg_r2 if _seg_in_region(seg_r2, region) else None
            return None

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 4.00,
            detect_red_line=_detect_red,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 2)
        self.assertNotIn(0, adapter.buttons)

        r2_holds: list[float] = []
        down_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= 2.80 and ts <= 3.70:
                    r2_holds.append(ts - down_at)
                down_at = None
        self.assertGreaterEqual(len(r2_holds), 3)
        self.assertLess(max(r2_holds), 0.25)

    def test_short_close_range_red_line_detected_and_default_heartbeat_active(self) -> None:
        canvas = np.full((720, 1280, 3), (180, 120, 20), dtype=np.uint8)
        cv2.line(canvas, (640, 470), (725, 535), (30, 30, 245), thickness=2)
        seg = fv_mod.FishingVision.detect_red_line(canvas)
        self.assertIsNotNone(seg)
        self.assertFalse(hasattr(fv_mod, "_detect_windows_hdr_active"))

        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
        )
        self.assertEqual(res.outcome, "caught")
        holds_after_lift: list[float] = []
        down_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= fv_mod.INITIAL_LIFT_HOLD_S:
                    holds_after_lift.append(ts - down_at)
                down_at = None
        self.assertGreaterEqual(len(holds_after_lift), 3)
        self.assertLess(max(holds_after_lift), 0.56)


class TestCoastalVisionAndPickupV13(unittest.TestCase):
    def test_sunlit_teal_shelf_extends_bright_and_rejects_dim_overcast(self) -> None:
        # Bright sunlit ocean (V=168) extends smoothly into calm turquoise nearshore water (V=174).
        day = np.zeros((720, 1280, 3), dtype=np.uint8)
        day[460:, :] = (110, 155, 185)
        day[240:460, :] = (174, 156, 49)
        day[:240, :] = (168, 138, 24)
        oc_day = cv_mod.segment_open_ocean(day)
        self.assertEqual(int(oc_day[120, 640]), 255)
        self.assertEqual(int(oc_day[360, 640]), 255)

        # Dimmer cool overcast ocean (V=136 < 150, cold shore warm_ctx < 0.10) rejects shallow reef band.
        overcast = np.zeros((720, 1280, 3), dtype=np.uint8)
        overcast[460:, :] = (108, 110, 112)
        overcast[240:460, :] = (138, 126, 44)
        overcast[:240, :] = (136, 110, 22)
        oc_ov = cv_mod.segment_open_ocean(overcast)
        self.assertEqual(int(oc_ov[120, 640]), 255)
        self.assertEqual(int(oc_ov[360, 640]), 0)

    def test_tropical_teal_morning_ocean_fish_detected_and_grass_rejected(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :620] = (148, 166, 48)      # tropical teal morning ocean (H~85, B-G=-18)
        frame[:, 620:632] = (210, 214, 212)  # white breaking surf foam
        frame[:, 632:] = (88, 148, 198)      # sunlit warm beach sand
        cv2.ellipse(frame, (320, 360), (26, 13), 0, 0, 360, (92, 104, 30), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        self.assertGreater(int(np.count_nonzero(ocean)), 200000)
        self.assertEqual(cv_mod.detect_ocean_side(frame, ocean_mask=ocean), "left")
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_yolo=False)
        self.assertTrue(
            any(abs(f.cx - 320) <= 30 and abs(f.cy - 360) <= 30 for f in fishes),
            f"shallow tropical-teal fish missed: {fishes}",
        )

        # Dark moonlit teal-green inland grass without white surf foam or warm context must be rejected.
        grass = np.zeros((720, 1280, 3), dtype=np.uint8)
        grass[:, :620] = (96, 110, 32)
        grass[:, 620:] = (74, 70, 62)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(grass))), 0)

    def test_bazaar_quest_hud_mask_covers_left_panel(self) -> None:
        hud = bv_mod.build_bazaar_hud_mask(720, 1280)
        self.assertEqual(int(hud[231, 314]), 255)
        self.assertEqual(int(hud[200, 370]), 255)
        self.assertEqual(int(hud[269, 383]), 255)
        self.assertEqual(int(hud[260, 420]), 0)

    def test_interact_f_template_is_background_invariant_on_snow_and_dark_scenes(self) -> None:
        detector = PickupDetector(blacklist=DEFAULT_PICKUP_BLACKLIST)
        self.assertIsNotNone(detector._f_tpl)
        self.assertIsNotNone(detector._pickup_tpl)
        f_tpl = detector._f_tpl
        p_tpl = detector._pickup_tpl
        g_minus_r = f_tpl[:, :, 1].astype(np.int16) - f_tpl[:, :, 2].astype(np.int16)
        self.assertLessEqual(int(g_minus_r.max()), 5)

        for bg_bgr in ((215, 225, 222), (51, 136, 72), (22, 24, 34), (250, 250, 250)):
            canvas = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
            canvas[437 : 437 + f_tpl.shape[0], 842 : 842 + f_tpl.shape[1]] = f_tpl
            canvas[428 : 428 + p_tpl.shape[0], 881 : 881 + p_tpl.shape[1]] = p_tpl
            hit = detector.detect(canvas)
            self.assertIsNotNone(hit, f"expected pickup hit on background {bg_bgr}")
            self.assertEqual(hit.label, "拾取")


class TestCodexReviewFixesV13(unittest.TestCase):
    def test_hdr_guard_flushes_in_initial_lift_and_none_frames_and_aborts_on_failed_release(self) -> None:
        adapter = TestReelLoopOptimalStrategyV13._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        def _capture():
            if 1.20 <= adapter.now < 2.50:
                return None
            return np.zeros((4, 4, 3), dtype=np.uint8)

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 3.20,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=_capture,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=True,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertNotIn(0, adapter.buttons)

        all_holds: list[tuple[float, float]] = []
        up_times: list[float] = []
        down_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                down_at = ts
            elif kind == "up" and down_at is not None:
                all_holds.append((down_at, ts - down_at))
                up_times.append(ts)
                down_at = None
        self.assertTrue(all_holds)
        self.assertLess(max(d for _, d in all_holds), 0.56, f"hold exceeded cap: {all_holds}")
        self.assertTrue(any(0.35 <= t < fv_mod.INITIAL_LIFT_HOLD_S for t in up_times), f"no lift flush: {up_times}")
        self.assertGreaterEqual(
            sum(1 for t in up_times if 1.20 <= t < 2.50),
            2,
            f"no heartbeat flushes during None frame gap: {up_times}",
        )

        # Background release failure must abort reel loop with focus_lost instead of spinning stuck.
        class _StuckBgAdapter:
            def __init__(self) -> None:
                self.buttons: set[int] = set()
                self.now = 0.0
                self.up_calls = 0

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return False

            def capturable(self) -> bool:
                return True

            def bg_left_down(self) -> bool:
                return True

            def bg_left_up(self) -> bool:
                self.up_calls += 1
                return False

            def release_mouse(self, btn: int) -> None:
                self.buttons.discard(btn)

        bg = _StuckBgAdapter()
        res_bg = fv_mod.run_reel_loop(
            bg,
            SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: False, detect_red_line=lambda _f, region=None: None),
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=lambda s: (setattr(bg, "now", bg.now + s), True)[1],
            is_stopped=lambda: False,
            now_fn=lambda: bg.now,
            reel_timeout=10.0,
            allow_background=True,
            hdr_guard=True,
        )
        self.assertEqual(res_bg.outcome, "focus_lost")
        self.assertGreaterEqual(bg.up_calls, 1)

    def test_bg_left_up_preserves_state_on_postmessage_failure_and_clears_on_retry_or_dead_window(self) -> None:
        from navigation.controller import ForegroundInput

        def _make_fi(post_results: list[int], *, alive: int = 1) -> tuple[ForegroundInput, list[tuple]]:
            calls: list[tuple] = []
            it = iter(post_results)
            fi = ForegroundInput.__new__(ForegroundInput)
            fi.hwnd = 4321
            fi._bg_left_held = True
            fi._bg_left_lparam = 0x012C0280
            fi._bg_held_buttons = {0}
            fi.user32 = SimpleNamespace(
                IsWindow=lambda _h: alive,
                PostMessageW=lambda *a: (calls.append(a), next(it, 0))[1],
            )
            return (fi, calls)

        fi_fail, calls_fail = _make_fi([0, 0], alive=1)
        self.assertFalse(fi_fail.bg_left_up())
        self.assertEqual(len(calls_fail), 2)
        self.assertTrue(fi_fail._bg_left_held)
        self.assertIn(0, fi_fail._bg_held_buttons)

        fi_retry, calls_retry = _make_fi([0, 1], alive=1)
        self.assertTrue(fi_retry.bg_left_up())
        self.assertEqual(len(calls_retry), 2)
        self.assertFalse(fi_retry._bg_left_held)
        self.assertNotIn(0, fi_retry._bg_held_buttons)

        fi_dead, calls_dead = _make_fi([], alive=0)
        self.assertTrue(fi_dead.bg_left_up())
        self.assertEqual(calls_dead, [])
        self.assertFalse(fi_dead._bg_left_held)
        self.assertNotIn(0, fi_dead._bg_held_buttons)

    def test_swipe_controller_releases_when_touch_down_wait_raises(self) -> None:
        from navigation.controller import swipe_controller

        class _Job:
            def __init__(self, *, ok: bool = True, exc: Exception | None = None) -> None:
                self.succeeded = ok
                self._exc = exc

            def wait(self):
                if self._exc is not None:
                    raise self._exc
                return self

        events: list[str] = []

        class _CtrlTouchUpOk:
            def post_touch_move(self, *_a):
                events.append("move")
                return _Job(ok=True)

            def post_touch_down(self, *_a):
                events.append("down")
                return _Job(exc=RuntimeError("ipc interrupted"))

            def post_touch_up(self, *_a):
                events.append("up")
                return _Job(ok=True)

        with self.assertRaises(RuntimeError):
            swipe_controller(
                _CtrlTouchUpOk(),
                (640, 540),
                (640, 240),
                duration_ms=160,
                end_hold_ms=200,
                sleep_fn=lambda _s: True,
                stopped=lambda: False,
                ready=lambda: True,
            )
        self.assertEqual(events, ["move", "down", "up"])

        fb_calls: list[str] = []

        class _CtrlTouchUpFail(_CtrlTouchUpOk):
            def post_touch_up(self, *_a):
                events.append("up_fail")
                return _Job(ok=False)

        with self.assertRaises(RuntimeError):
            swipe_controller(
                _CtrlTouchUpFail(),
                (640, 540),
                (640, 240),
                duration_ms=160,
                end_hold_ms=200,
                sleep_fn=lambda _s: True,
                stopped=lambda: False,
                ready=lambda: True,
                release_fallback=lambda: fb_calls.append("fallback"),
            )
        self.assertEqual(fb_calls, ["fallback"])

    def test_bright_moonlit_night_keeps_crisp_small_fish_and_rejects_weak_ripple_and_micro_speck(self) -> None:
        # Bright moonlit ocean (V=76 > 72, H~103, S~174, B-G=22).
        base = np.full((720, 1280, 3), (76, 54, 24), dtype=np.uint8)
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        ocean[:, :640] = 255

        # 1) Crisp compact small fish shadow (raw_px ~ 85..100, inside 65..109 tiered band) -> MUST keep.
        crisp = base.copy()
        cv2.ellipse(crisp, (320, 360), (6, 5), 0, 0, 360, (108, 79, 34), -1)
        fishes_crisp = cv_mod.detect_fish_shadows(crisp, ocean_mask=ocean, use_yolo=False)
        self.assertTrue(
            any(abs(f.cx - 320) <= 20 and abs(f.cy - 360) <= 20 for f in fishes_crisp),
            f"expected bright-night crisp small fish to be retained, got: {fishes_crisp}",
        )

        # 2) Same-size soft/weak-contrast moonlight ripple (vg_p95 < 45 / vhp_p98 < 10) -> MUST reject.
        ripple = base.copy()
        cv2.ellipse(ripple, (320, 360), (6, 5), 0, 0, 360, (87, 62, 28), -1)
        ripple = cv2.GaussianBlur(ripple, (5, 5), 1.2)
        fishes_ripple = cv_mod.detect_fish_shadows(ripple, ocean_mask=ocean, use_yolo=False)
        self.assertEqual(fishes_ripple, [], f"expected weak ripple rejected, got: {fishes_ripple}")

        # 3) Micro-speck (< 65 px) even with high contrast -> MUST reject.
        speck = base.copy()
        cv2.ellipse(speck, (320, 360), (4, 3), 0, 0, 360, (108, 79, 34), -1)
        fishes_speck = cv_mod.detect_fish_shadows(speck, ocean_mask=ocean, use_yolo=False)
        self.assertEqual(fishes_speck, [], f"expected <65 px micro-speck rejected, got: {fishes_speck}")

    def test_reel_loop_never_reholds_past_deadline_and_handles_slow_capture_heartbeat(self) -> None:
        # Part A: release sleep crosses reel_deadline -> MUST NOT press LMB down again.
        adapter = TestReelLoopOptimalStrategyV13._FakeClockAdapter()
        timeout = 0.50

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        res = fv_mod.run_reel_loop(
            adapter,
            SimpleNamespace(
                tool_tab_ready=True,
                is_tool_visible=lambda _f: False,
                detect_red_line=lambda _f, region=None: None,
            ),
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=timeout,
            hdr_guard=True,
        )
        self.assertEqual(res.outcome, "timeout")
        self.assertNotIn(0, adapter.buttons)
        self.assertEqual(adapter.events[-1][1], "up")
        downs_after_deadline = [ts for ts, kind in adapter.events if kind == "down" and ts >= timeout]
        self.assertEqual(downs_after_deadline, [], f"re-held after deadline: {adapter.events}")

        # Part B: slow capture_frame advances clock by 0.25s each call -> flushes both before/after capture, no rehold >= deadline.
        slow = TestReelLoopOptimalStrategyV13._FakeClockAdapter()

        def _slow_cap():
            slow.now += 0.25
            return np.zeros((4, 4, 3), dtype=np.uint8)

        res_slow = fv_mod.run_reel_loop(
            slow,
            SimpleNamespace(
                tool_tab_ready=True,
                is_tool_visible=lambda _f: False,
                detect_red_line=lambda _f, region=None: None,
            ),
            capture_frame=_slow_cap,
            sleep_fn=lambda s: (setattr(slow, "now", slow.now + s), True)[1],
            is_stopped=lambda: False,
            now_fn=lambda: slow.now,
            reel_timeout=1.60,
            hdr_guard=True,
        )
        self.assertEqual(res_slow.outcome, "timeout")
        self.assertNotIn(0, slow.buttons)
        self.assertGreaterEqual(sum(1 for _, k in slow.events if k == "up"), 3)
        self.assertEqual([ts for ts, k in slow.events if k == "down" and ts >= 1.60], [])

    def test_swipe_controller_releases_idempotently_when_touch_down_returns_false(self) -> None:
        from navigation.controller import swipe_controller

        class _Job:
            def __init__(self, ok: bool) -> None:
                self.succeeded = ok

            def wait(self):
                return self

        events: list[str] = []

        class _CtrlDownFalse:
            def post_touch_move(self, *_a):
                events.append("move")
                return _Job(True)

            def post_touch_down(self, *_a):
                events.append("down_false")
                return _Job(False)

            def post_touch_up(self, *_a):
                events.append("up")
                return _Job(True)

        ok = swipe_controller(
            _CtrlDownFalse(),
            (640, 540),
            (640, 240),
            duration_ms=160,
            end_hold_ms=200,
            sleep_fn=lambda _s: True,
            stopped=lambda: False,
            ready=lambda: True,
        )
        self.assertFalse(ok)
        self.assertEqual(events, ["move", "down_false", "up"])

    def test_pure_bg_swipe_window_pos_retains_held_state_and_returns_false_on_up_failure(self) -> None:
        from unittest import mock
        import navigation.controller as ctrl_mod

        up_posts: list[tuple] = []
        up_results = iter([0, 0, 1])

        def _post_msg(_hwnd, msg, wparam, lparam):
            if msg == ctrl_mod._WM_LBUTTONUP:
                up_posts.append((wparam, lparam))
                return next(up_results, 0)
            return 1

        fi = ctrl_mod.ForegroundInput.__new__(ctrl_mod.ForegroundInput)
        fi.hwnd = 9999
        fi._bg_left_held = False
        fi._bg_left_lparam = 0
        fi._bg_held_buttons = set()
        fi._bg_cursor_xy = None
        fi.stopped = lambda: False
        fi.capturable = lambda: True
        fi._pure_background_messages = lambda: True
        fi._bg_post_focus_burst = lambda: None
        fi._window_point_coords = lambda x, y, **_kw: (((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF), int(x), int(y), int(x), int(y))
        fi.user32 = SimpleNamespace(IsWindow=lambda _h: 1, PostMessageW=_post_msg)

        clock = [0.0]
        with (
            mock.patch.object(ctrl_mod.wall_time, "sleep", side_effect=lambda s: clock.__setitem__(0, clock[0] + s)),
            mock.patch.object(ctrl_mod.wall_time, "monotonic", side_effect=lambda: clock[0]),
        ):
            ok = fi.swipe_window_pos((640, 540), (640, 240), duration_ms=80, end_hold_ms=0)

        self.assertFalse(ok)
        self.assertEqual(len(up_posts), 2)
        self.assertTrue(fi._bg_left_held)
        self.assertIn(0, fi._bg_held_buttons)
        self.assertEqual(fi._bg_left_lparam, ((240 & 0xFFFF) << 16) | (640 & 0xFFFF))
        # Subsequent retry clears pending held state.
        self.assertTrue(fi.bg_left_up())
        self.assertFalse(fi._bg_left_held)
        self.assertNotIn(0, fi._bg_held_buttons)

    def test_reel_loop_adaptive_lead_prevents_overlong_hold_on_040s_and_045s_captures(self) -> None:
        for cap_s in (0.40, 0.45):
            adapter = TestReelLoopOptimalStrategyV13._FakeClockAdapter()

            def _slow_cap(step: float = cap_s, ad=adapter):
                ad.now += step
                return np.zeros((4, 4, 3), dtype=np.uint8)

            res = fv_mod.run_reel_loop(
                adapter,
                SimpleNamespace(
                    tool_tab_ready=True,
                    is_tool_visible=lambda _f: False,
                    detect_red_line=lambda _f, region=None: None,
                ),
                capture_frame=_slow_cap,
                sleep_fn=lambda s, ad=adapter: (setattr(ad, "now", ad.now + s), True)[1],
                is_stopped=lambda: False,
                now_fn=lambda ad=adapter: ad.now,
                reel_timeout=2.0,
                hdr_guard=True,
            )
            self.assertEqual(res.outcome, "timeout")
            self.assertNotIn(0, adapter.buttons)
            holds: list[float] = []
            down_at: float | None = None
            for ts, kind in adapter.events:
                if kind == "down":
                    down_at = ts
                elif kind == "up" and down_at is not None:
                    holds.append(ts - down_at)
                    down_at = None
            self.assertTrue(holds)
            self.assertLessEqual(
                max(holds),
                0.50,
                f"cap_s={cap_s} allowed overlong hold (expected <=0.50s, not 0.85s): {holds}",
            )

        # Deadline crossed inside _flush_and_rehold sleep (0.45 + 0.045 = 0.495 >= 0.46) must not re-hold.
        ad_dl = TestReelLoopOptimalStrategyV13._FakeClockAdapter()
        res_dl = fv_mod.run_reel_loop(
            ad_dl,
            SimpleNamespace(
                tool_tab_ready=True,
                is_tool_visible=lambda _f: False,
                detect_red_line=lambda _f, region=None: None,
            ),
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=lambda s: (setattr(ad_dl, "now", ad_dl.now + s), True)[1],
            is_stopped=lambda: False,
            now_fn=lambda: ad_dl.now,
            reel_timeout=0.46,
            hdr_guard=True,
        )
        self.assertEqual(res_dl.outcome, "timeout")
        self.assertEqual(ad_dl.events[-1][1], "up")
        self.assertEqual([ts for ts, k in ad_dl.events if k == "down" and ts >= 0.46], [])

    def test_reel_loop_flushes_on_time_during_sudden_072s_blocking_capture_spike(self) -> None:
        import contextvars
        import threading
        import time

        main_tid = threading.get_ident()
        t0 = time.monotonic()
        cap_calls = [0]
        adapter_tids: set[int] = set()
        # 模拟 MaaFramework C++ ControllerAgent 串行队列锁：post_screencap 与 release_mouse/post_touch_up 共用同一把锁。
        ctrl_queue_lock = threading.Lock()
        force_up_calls = [0]
        session_var: contextvars.ContextVar[str] = contextvars.ContextVar("test_active_session", default="none")
        seen_ctx_values: list[str] = []

        class _RealClockSerialQueueAdapter:
            def __init__(self) -> None:
                self.buttons: set[int] = set()
                self.events: list[tuple[float, str]] = []

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

            def mouse_down(self, btn: int) -> None:
                adapter_tids.add(threading.get_ident())
                self.buttons.add(btn)
                self.events.append((time.monotonic() - t0, "down"))

            def release_mouse(self, btn: int) -> None:
                # 若未走 immediate force_mouse_up，会被正在持锁 0.72s 的 post_screencap 堵死。
                with ctrl_queue_lock:
                    adapter_tids.add(threading.get_ident())
                    self.buttons.discard(btn)
                    self.events.append((time.monotonic() - t0, "up"))

            def force_mouse_up(self, btn: int) -> None:
                # 直走 Win32 mouse_event/SendInput，不经过 ControllerAgent 串行锁。
                del btn
                adapter_tids.add(threading.get_ident())
                force_up_calls[0] += 1
                self.events.append((time.monotonic() - t0, "up"))

        def _spiky_capture():
            seen_ctx_values.append(session_var.get())
            cap_calls[0] += 1
            delay = 0.72 if cap_calls[0] == 3 else 0.06
            with ctrl_queue_lock:
                time.sleep(delay)
            return np.zeros((4, 4, 3), dtype=np.uint8)

        ad = _RealClockSerialQueueAdapter()
        tok = session_var.set("sess-42")
        try:
            res = fv_mod.run_reel_loop(
                ad,
                SimpleNamespace(
                    tool_tab_ready=True,
                    is_tool_visible=lambda _f: False,
                    detect_red_line=lambda _f, region=None: None,
                ),
                capture_frame=_spiky_capture,
                sleep_fn=lambda s: (time.sleep(s), True)[1],
                is_stopped=lambda: False,
                now_fn=time.monotonic,
                reel_timeout=1.10,
                hdr_guard=True,
            )
        finally:
            session_var.reset(tok)

        self.assertEqual(res.outcome, "timeout")
        self.assertNotIn(0, ad.buttons)
        self.assertGreaterEqual(cap_calls[0], 3)
        self.assertGreaterEqual(force_up_calls[0], 1, "expected immediate force_mouse_up during blocking capture")
        # adapter 严禁跨线程调用，全部鼠标事件必须在主线程发出。
        self.assertEqual(adapter_tids, {main_tid})
        # ContextVar（active_session）必须完整传播到工作线程内的 capture_frame。
        self.assertTrue(seen_ctx_values and all(v == "sess-42" for v in seen_ctx_values), seen_ctx_values)

        holds: list[float] = []
        down_at: float | None = None
        for ts, kind in ad.events:
            if kind == "down":
                down_at = ts
            elif kind == "up" and down_at is not None:
                holds.append(ts - down_at)
                down_at = None
        self.assertGreaterEqual(len(holds), 2, f"expected mid-spike flush: {ad.events}")
        # 绕开 ControllerAgent 串行锁后，即使第 3 帧突发持锁阻塞 0.72s，最大连按仍 <= 0.50s。
        self.assertLessEqual(max(holds), 0.50, f"spike caused overlong hold: {holds}, events={ad.events}")

        # 异常在工作线程抛出后必须在主线程原样传播，且先松开左键再回收线程。
        class _CustomCaptureBoom(RuntimeError):
            pass

        ad_boom = _RealClockSerialQueueAdapter()
        with self.assertRaises(_CustomCaptureBoom):
            fv_mod.run_reel_loop(
                ad_boom,
                SimpleNamespace(
                    tool_tab_ready=True,
                    is_tool_visible=lambda _f: False,
                    detect_red_line=lambda _f, region=None: None,
                ),
                capture_frame=lambda: (_ for _ in ()).throw(_CustomCaptureBoom("bad frame")),
                sleep_fn=lambda _s: True,
                is_stopped=lambda: False,
                now_fn=time.monotonic,
                reel_timeout=2.0,
                hdr_guard=True,
            )
        self.assertNotIn(0, ad_boom.buttons)


if __name__ == "__main__":
    unittest.main()

"""Targeted regression tests for fishing IPC safety, drift prevention, 6-dir hex micro-probe, and input release."""
from __future__ import annotations

import builtins
import inspect
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from _support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()

import coastal_vision as cv_mod  # noqa: E402
import fishing_vision as fv_mod  # noqa: E402
import river_vision as rv_mod  # noqa: E402


class _FakeClockAdapter:
    def __init__(self) -> None:
        self.now = 0.0
        self.buttons: set[int] = set()
        self.events: list[tuple[float, str]] = []

    def window_alive(self) -> bool:
        return True

    def foreground(self) -> bool:
        return True

    def capturable(self) -> bool:
        return True

    def mouse_down(self, btn: int) -> None:
        self.buttons.add(btn)
        self.events.append((self.now, "down"))

    def release_mouse(self, btn: int) -> None:
        self.buttons.discard(btn)
        self.events.append((self.now, "up"))


class TestFishingHardeningAndPRInvariants(unittest.TestCase):
    def test_run_reel_loop_strictly_single_threaded_sync_capture(self) -> None:
        """capture_frame() must run synchronously on caller thread (AgentServer IPC socket is not thread-safe)."""
        src = inspect.getsource(fv_mod)
        self.assertNotIn("ThreadPoolExecutor", src)

        main_tid = threading.get_ident()
        seen_tids: set[int] = set()
        adapter = _FakeClockAdapter()

        def _cap():
            seen_tids.add(threading.get_ident())
            adapter.now += 0.04
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 2.2,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=_cap,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=6.0,
            hdr_guard=True,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(seen_tids, {main_tid})
        self.assertNotIn(0, adapter.buttons)

    def test_run_reel_loop_slow_capture_precheck_and_deadline_no_rehold(self) -> None:
        """HDR heartbeat pre-releases before slow captures (post initial_lift) and never re-holds past deadline."""
        adapter = _FakeClockAdapter()

        def _cap():
            adapter.now += 0.42
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: False,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=_cap,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=2.5,
            initial_lift_s=0.0,
            hdr_guard=True,
            heartbeat_hold_s=0.48,
            heartbeat_release_s=0.045,
        )
        self.assertEqual(res.outcome, "timeout")
        self.assertNotIn(0, adapter.buttons)
        # Never issue a new 'down' at or after reel_timeout.
        for ts, kind in adapter.events:
            if kind == "down":
                self.assertLess(ts, 2.5, f"unexpected re-hold past deadline: {adapter.events}")
        # Must have performed multiple micro-releases instead of one unbroken 2.5s hold.
        ups = [ts for ts, kind in adapter.events if kind == "up"]
        self.assertGreaterEqual(len(ups), 3, f"expected pre-capture heartbeat releases: {adapter.events}")

    def test_coastline_steering_excludes_sunlit_teal_shelf_zero_inland_drift(self) -> None:
        """Sunlit turquoise nearshore shelf stays in default fish mask, NOT in coastline steering boundary."""
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :420] = (168, 138, 24)     # deep sunlit ocean (V=168, R/B=0.143)
        frame[:, 420:600] = (174, 156, 49)  # smooth sunlit turquoise nearshore shelf (180 px wide)
        frame[:, 600:] = (110, 155, 185)    # sunlit beach sand

        oc_full = cv_mod.segment_open_ocean(frame, include_teal_shelf=True)
        oc_nav = cv_mod.segment_open_ocean(frame, include_teal_shelf=False)
        self.assertEqual(int(oc_full[360, 510]), 255)
        self.assertEqual(int(oc_nav[360, 510]), 0)
        self.assertEqual(int(oc_nav[360, 260]), 255)

        st_default = cv_mod.analyze_coastline(frame, "left", desired_offset_px=165.0)
        st_full = cv_mod.analyze_coastline(frame, "left", desired_offset_px=165.0, ocean_mask=oc_full)
        self.assertIsNotNone(st_default.ahead_x)
        self.assertIsNotNone(st_full.ahead_x)
        self.assertAlmostEqual(float(st_default.ahead_x), 419.0, delta=6.0)
        self.assertGreater(float(st_full.ahead_x) - float(st_default.ahead_x), 120.0)

    def test_day_neutral_glow_surf_exempts_true_dark_fish_rejects_bright_pocket(self) -> None:
        """day_neutral glow-surf rejection must keep true dark fish (V < ocean_v_med - 4) and reject bright pockets."""
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        cv2 = cv_mod.cv2
        base = np.zeros((720, 1280, 3), dtype=np.uint8)
        base[:, :220] = (92, 132, 165)    # beach sand
        base[:, 220:] = (110, 92, 24)     # calm ocean (V=110)
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        ocean[:, 220:] = 255

        # Draw 6 glowing cyan surf spots (>= 300 px total) surrounding candidate center (640, 340).
        glow_bgr = (210, 165, 22)
        for ang in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
            gx = int(round(640 + 58 * np.cos(ang)))
            gy = int(round(340 + 58 * np.sin(ang)))
            cv2.circle(base, (gx, gy), 11, glow_bgr, -1)

        # Case A: True dark fish silhouette (V=66 << ocean_v_med=110 - 4) with same hue -> kept.
        dark_img = base.copy()
        cv2.ellipse(dark_img, (640, 340), (22, 12), 0, 0, 360, (66, 55, 14), -1)
        dark_fishes = cv_mod.detect_fish_shadows(dark_img, ocean_mask=ocean)
        self.assertTrue(
            any(abs(f.cx - 640) <= 25 and abs(f.cy - 340) <= 25 for f in dark_fishes),
            f"dark fish beside glowing surf was wrongly suppressed: {dark_fishes}",
        )

        # Case B: Bright enclosed pocket (V=122 > ocean_v_med=110 + 2 inside V=168 patch) -> rejected.
        pocket_img = base.copy()
        cv2.circle(pocket_img, (640, 340), 75, (168, 140, 24), -1)
        for ang in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
            gx = int(round(640 + 52 * np.cos(ang)))
            gy = int(round(340 + 52 * np.sin(ang)))
            cv2.circle(pocket_img, (gx, gy), 11, glow_bgr, -1)
        cv2.ellipse(pocket_img, (640, 340), (20, 11), 0, 0, 360, (122, 102, 22), -1)
        pocket_fishes = cv_mod.detect_fish_shadows(pocket_img, ocean_mask=ocean)
        self.assertFalse(
            any(abs(f.cx - 640) <= 25 and abs(f.cy - 340) <= 25 for f in pocket_fishes),
            f"bright surf pocket leaked as fish: {pocket_fishes}",
        )

    def test_aim_reticle_6dir_hex_micro_probe_large_fish_and_swim_exit(self) -> None:
        """Verify 360-deg 6-direction absolute hex micro-probe, 1.35x large-fish scaling, clamp skip, and swim exit."""
        import navigation.controller as nav_ctrl

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocean = np.full((720, 1280), 255, dtype=np.uint8)
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None, buttons=set())
        fvision = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)

        # 1. Large fish (area=702 >= 450) hits on 5th hex direction (bottom-left (-28, 32) * 1.35).
        #    Follows actual 1.35x hex vertices without bouncing back to centroid.
        big_fish = cv_mod.FishShadow(400.0, 300.0, 702, 42.0, (370, 280, 60, 40), 220.0, source="primary")
        moves1: list[tuple[int, int]] = []
        seq1 = iter([
            cv_mod.CastReticle("miss", 400, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("miss", 457, 300, 0.9, 0.48, 12, 65),
            cv_mod.CastReticle("miss", 438, 257, 0.9, 0.50, 11, 70),
            cv_mod.CastReticle("miss", 362, 257, 0.9, 0.52, 10, 75),
            cv_mod.CastReticle("miss", 343, 300, 0.9, 0.55, 10, 80),
            cv_mod.CastReticle("hit", 362, 343, 0.96, 0.92, 0, 195),
        ])
        rt1 = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame,
            sleep=lambda _s: None, log=lambda *a, **kw: None, find_text=lambda *a, **kw: None,
        )
        coastal1 = SimpleNamespace(detect_cast_reticle=lambda _f: next(seq1, None))
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=ocean),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[big_fish]),
            mock.patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy: (moves1.append((dx, dy)), True)[1]),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res1 = cv_mod.aim_and_cast_reticle(
                rt1, adapter, coastal1, fvision,
                mode="strict", initial_target=big_fish, ocean_side="left",
            )
        self.assertEqual(res1.status, "hit_cast")
        self.assertEqual(res1.drop_xy, (362, 343))
        # First probe move targets (+42 * 1.35) * gain_x(3.2) = ~181 counts right (un-split since dy=0).
        self.assertGreater(moves1[0][0], 160)

        # 1b. If the reticle stays stuck (<6 px disp) for 3 consecutive micro-probe commands,
        #     cancel with `out_of_range` instead of falsely penalizing the branch with `on_target_miss`.
        stuck_seq = iter([
            cv_mod.CastReticle("miss", 400, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("miss", 401, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("miss", 400, 301, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("miss", 401, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("red", 980, 580, 0.2, 0.6, 0, 500),
        ])
        coastal_stuck = SimpleNamespace(detect_cast_reticle=lambda _f: next(stuck_seq, None))
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=ocean),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[big_fish]),
            mock.patch.object(nav_ctrl, "relative_camera", return_value=True),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res_stuck = cv_mod.aim_and_cast_reticle(
                rt1, adapter, coastal_stuck, fvision,
                mode="strict", initial_target=big_fish, ocean_side="left",
            )
        self.assertEqual(res_stuck.status, "cancelled")
        self.assertEqual(res_stuck.cancel_reason, "out_of_range")

        # 2. Large fish (area=702) stays dashed on centroid + all 6 hex directions -> on_target_miss with diag log.
        logs2: list[str] = []
        rt2 = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame,
            sleep=lambda _s: None, log=lambda m, **_kw: logs2.append(str(m)), find_text=lambda *a, **kw: None,
        )
        seq2 = iter([
            cv_mod.CastReticle("miss", 400, 300, 0.9, 0.61, 14, 112),
            cv_mod.CastReticle("miss", 457, 300, 0.9, 0.55, 16, 80),
            cv_mod.CastReticle("miss", 438, 257, 0.9, 0.50, 16, 75),
            cv_mod.CastReticle("miss", 362, 257, 0.9, 0.52, 16, 78),
            cv_mod.CastReticle("miss", 343, 300, 0.9, 0.58, 12, 95),
            cv_mod.CastReticle("miss", 362, 343, 0.9, 0.49, 16, 70),
            cv_mod.CastReticle("miss", 438, 343, 0.9, 0.47, 16, 68),
            cv_mod.CastReticle("red", 900, 300, 0.2, 0.6, 0, 500),
        ])
        coastal2 = SimpleNamespace(detect_cast_reticle=lambda _f: next(seq2, None))
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=ocean),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[big_fish]),
            mock.patch.object(nav_ctrl, "relative_camera", return_value=True),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res2 = cv_mod.aim_and_cast_reticle(
                rt2, adapter, coastal2, fvision,
                mode="strict", initial_target=big_fish, ocean_side="left",
            )
        self.assertEqual(res2.status, "cancelled")
        self.assertEqual(res2.cancel_reason, "on_target_miss")
        self.assertTrue(
            any("cov=0.61" in m and "tr=14" in m and "ib=112" in m and "面积=702" in m for m in logs2),
            f"missing best_ring_diag in cancel log: {logs2}",
        )

        # 3. Fish swims > 48 px away during micro-probe -> exits micro-probe and servos after new position.
        swam_fish = cv_mod.FishShadow(470.0, 300.0, 300, 35.0, (450, 285, 40, 30), 200.0, source="primary")
        fish_iter = iter([
            [cv_mod.FishShadow(400.0, 300.0, 300, 35.0, (380, 285, 40, 30), 200.0, source="primary")],
            [swam_fish],
        ])
        seq3 = iter([
            cv_mod.CastReticle("miss", 400, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("miss", 442, 300, 0.9, 0.45, 14, 60),
            cv_mod.CastReticle("hit", 470, 300, 0.96, 0.94, 0, 195),
        ])
        moves3: list[tuple[int, int]] = []
        coastal3 = SimpleNamespace(detect_cast_reticle=lambda _f: next(seq3, None))
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=ocean),
            mock.patch.object(cv_mod, "detect_fish_shadows", side_effect=lambda *_a, **_kw: next(fish_iter, [swam_fish])),
            mock.patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy: (moves3.append((dx, dy)), True)[1]),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res3 = cv_mod.aim_and_cast_reticle(
                rt1, adapter, coastal3, fvision,
                mode="strict", initial_target=cv_mod.FishShadow(400.0, 300.0, 300, 35.0, (380, 285, 40, 30), 200.0),
                ocean_side="left",
            )
        self.assertEqual(res3.status, "hit_cast")
        # Second frame exited hex probe (would have moved up-left to (428, 268), dy < 0) and moved pure right (dy == 0).
        self.assertEqual(moves3[-1][1], 0)
        self.assertGreater(moves3[-1][0], 0)

    def test_bobber_ring_classification_invariants_preserved(self) -> None:
        """Guard solid-ring classification thresholds against accidental relaxation."""
        src = inspect.getsource(cv_mod.CoastalVision._classify_bobber_ring)
        self.assertIn("vals >= 145.0", src)
        self.assertIn("0.82", src)
        self.assertIn("170", src)
        self.assertIn("65.0", src)

    def test_bg_left_up_retry_retention_and_swipe_down_attempted(self) -> None:
        """Verify bg_left_up retry/retention and swipe_controller idempotent mouse release."""
        from navigation import controller as ctrl_mod

        fi = object.__new__(ctrl_mod.ForegroundInput)
        fi.hwnd = 12345
        fi._bg_left_held = True
        fi._bg_left_lparam = 0x00100020

        # 1. Retry once on transient failure -> succeeds and clears held state.
        calls = iter([0, 1])
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: 1,
            PostMessageW=lambda *_a: next(calls),
        )
        self.assertTrue(fi.bg_left_up())
        self.assertFalse(fi._bg_left_held)
        self.assertEqual(fi._bg_left_lparam, 0)

        # 2. Double failure on live window -> retains _bg_left_held so later release retries.
        fi._bg_left_held = True
        fi._bg_left_lparam = 0x00100020
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: 1,
            PostMessageW=lambda *_a: 0,
        )
        self.assertFalse(fi.bg_left_up())
        self.assertTrue(fi._bg_left_held)
        self.assertEqual(fi._bg_left_lparam, 0x00100020)

        # 2b. Dead window clears held state cleanly without retrying stuck loop.
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: 0,
            PostMessageW=lambda *_a: 0,
        )
        self.assertTrue(fi.bg_left_up())
        self.assertFalse(fi._bg_left_held)
        self.assertEqual(fi._bg_left_lparam, 0)

        # 3. swipe_controller releases touch even if post_touch_down reports succeeded=False or raises.
        up_calls: list[int] = []

        class _FailDownCtrl:
            def post_touch_down(self, *_a):
                return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=False))

            def post_touch_move(self, *_a):
                return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

            def post_touch_up(self, contact, *_a):
                up_calls.append(contact)
                return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

        self.assertFalse(
            ctrl_mod.swipe_controller(
                _FailDownCtrl(), (100, 100), (200, 100),
                duration_ms=80, end_hold_ms=50, sleep_fn=lambda _s: True,
            )
        )
        self.assertEqual(up_calls, [0])

        up_calls.clear()

        class _RaiseDownCtrl(_FailDownCtrl):
            def post_touch_down(self, *_a):
                raise RuntimeError("down interrupted")

        with self.assertRaises(RuntimeError):
            ctrl_mod.swipe_controller(
                _RaiseDownCtrl(), (100, 100), (200, 100),
                duration_ms=80, end_hold_ms=50, sleep_fn=lambda _s: True,
            )
        self.assertEqual(up_calls, [0])

    def test_runtime_click_hold_alt_foreground_releases_on_exception(self) -> None:
        """Runtime.click(..., hold_alt=True) holds Alt across click and always releases it in finally."""
        from daily.runtime import Runtime

        events: list[tuple[str, int]] = []

        class _Job:
            succeeded = True

            def wait(self):
                return self

        class _Ctrl:
            def post_key_down(self, vk: int):
                events.append(("kd", vk))
                return _Job()

            def post_key_up(self, vk: int):
                events.append(("ku", vk))
                return _Job()

            def post_click(self, _x: int, _y: int):
                events.append(("click", 0))
                raise RuntimeError("boom")

        rt = object.__new__(Runtime)
        rt.controller = _Ctrl()
        rt._bg_borrowed = False
        rt._game_keys = None
        rt._last_fg = True
        rt.allow_background = False
        rt.sleep = lambda _s: None
        rt._ensure_foreground = lambda: True
        rt._is_background_mode = lambda: False

        with (
            mock.patch.object(Runtime, "stopped", new_callable=mock.PropertyMock, return_value=False),
            self.assertRaises(RuntimeError),
        ):
            rt.click(640, 360, hold_alt=True)
        self.assertEqual(events[0][0], "kd")
        self.assertEqual(events[1], ("click", 0))
        self.assertEqual(events[-1], ("ku", events[0][1]))

    def test_bazaar_same_other_cast_and_river_onnx_optional_and_ocean_sanity(self) -> None:
        """Verify bazaar 120px proximity dedupe, river_vision accepts use_yolo without importing ghost fish_onnx, and ocean sanity."""
        from action import bazaar_bridge_fishing as bbf

        c1 = SimpleNamespace(kind="bobber", cx=500.0, cy=300.0)
        c2 = SimpleNamespace(kind="bobber", cx=580.0, cy=360.0)   # dist=100 <= 120
        c3 = SimpleNamespace(kind="bobber", cx=700.0, cy=300.0)   # dist=200 > 120
        c4 = SimpleNamespace(kind="line", cx=505.0, cy=300.0)
        self.assertTrue(bbf.BazaarBridgeFishingAction._same_other_cast(c1, c2))
        self.assertFalse(bbf.BazaarBridgeFishingAction._same_other_cast(c1, c3))
        self.assertFalse(bbf.BazaarBridgeFishingAction._same_other_cast(c1, c4))

        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # river_vision keeps `use_yolo` parameter compatibility without attempting per-frame ghost `fish_onnx` import.
        orig_import = builtins.__import__
        onnx_attempted = {"n": 0}

        def _block_onnx(name, *args, **kwargs):
            if name == "fish_onnx":
                onnx_attempted["n"] += 1
                raise ImportError("no optional onnx module")
            return orig_import(name, *args, **kwargs)

        riv_frame = np.full((720, 1280, 3), (62, 58, 16), dtype=np.uint8)
        riv_frame[90:650, 90:520] = (80, 49, 19)
        cv_mod.cv2.ellipse(riv_frame, (320, 330), (24, 12), 0, 0, 360, (105, 66, 20), -1)
        riv_mask = rv_mod.segment_river_water(riv_frame)
        with mock.patch.object(builtins, "__import__", side_effect=_block_onnx):
            riv_fishes = rv_mod.detect_river_fish_shadows(riv_frame, water_mask=riv_mask, use_yolo=True)
        self.assertEqual(onnx_attempted["n"], 0)
        self.assertTrue(
            any(abs(f.cx - 320) <= 20 and abs(f.cy - 330) <= 20 for f in riv_fishes),
            f"OpenCV river fish missed when use_yolo=True: {riv_fishes}",
        )

        # Day/night ocean vs dark plaza negative (ported from split PR scope).
        day_sea = np.full((720, 1280, 3), (120, 175, 205), dtype=np.uint8)
        day_sea[110:610, :580] = (170, 130, 18)
        self.assertEqual(cv_mod.detect_ocean_side(day_sea), "left")

        dark_plaza = np.full((720, 1280, 3), (52, 42, 34), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(dark_plaza))), 0)
        self.assertIsNone(cv_mod.detect_ocean_side(dark_plaza))

    def test_bullseye_beacon_yellow_arrow_rejected_and_real_gold_fish_kept_plus_cancel_pull(self) -> None:
        """Reject floating cyan bullseye beacon's yellow arrow (`◎ ▸`), keep distant gold & nearby dark fish, and pull 7 steps to dry land."""
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        import navigation.controller as nav_ctrl

        cv2 = cv_mod.cv2
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        ocean[:, 220:] = 255
        base = np.zeros((720, 1280, 3), dtype=np.uint8)
        base[:, :220] = (90, 138, 178)
        base[:, 220:] = (140, 105, 18)  # calm cool ocean

        gold_bgr = (138, 215, 205)  # H~34, S~91, V=215, rb=+67, gb=+77 (passes classic gold branch)
        # Control frame: arrow-sized yellow triangle WITHOUT bullseye beacon -> detected as gold.
        ctrl = base.copy()
        tri_pts = np.array([[504, 292], [520, 300], [504, 308]], dtype=np.int32)
        cv2.fillConvexPoly(ctrl, tri_pts, gold_bgr)
        ctrl_gold = [f for f in cv_mod.detect_fish_shadows(ctrl, ocean_mask=ocean) if f.is_gold]
        self.assertTrue(
            any(abs(f.cx - 509) <= 20 and abs(f.cy - 300) <= 20 for f in ctrl_gold),
            f"control yellow arrow should hit gold branch without beacon: {ctrl_gold}",
        )

        # Target frame: same yellow arrow next to 3-layer cyan bullseye `◎` at (480, 300),
        # plus an independent genuine gold fish 46 px away at (480, 346) (dist=46 > 17.58*2.45=43.07),
        # a distant genuine gold fish at (860, 340), and a nearby dark fish (area>500) at (528, 346).
        scene = ctrl.copy()
        cv2.circle(scene, (480, 300), 15, (245, 220, 90), -1)  # bright cyan outer ring
        cv2.circle(scene, (480, 300), 9, (55, 52, 50), -1)     # dark charcoal middle ring
        cv2.circle(scene, (480, 300), 3, (245, 245, 245), -1)  # white center dot
        cv2.ellipse(scene, (480, 348), (12, 6), 0, 0, 360, gold_bgr, -1)
        cv2.ellipse(scene, (860, 340), (14, 7), 0, 0, 360, gold_bgr, -1)
        cv2.ellipse(scene, (550, 346), (22, 11), 0, 0, 360, (82, 46, 8), -1)

        fishes = cv_mod.detect_fish_shadows(scene, ocean_mask=ocean)
        gold_fishes = [f for f in fishes if f.is_gold]
        self.assertFalse(
            any(abs(f.cx - 509) <= 20 and abs(f.cy - 300) <= 20 for f in gold_fishes),
            f"beacon yellow arrow falsely reported as gold fish: {gold_fishes}",
        )
        self.assertTrue(
            any(abs(f.cx - 480) <= 18 and abs(f.cy - 348) <= 18 for f in gold_fishes),
            f"independent genuine gold fish 48px from beacon was wrongly suppressed: {gold_fishes}",
        )
        self.assertTrue(
            any(abs(f.cx - 860) <= 25 and abs(f.cy - 340) <= 25 for f in gold_fishes),
            f"distant genuine gold fish lost: {gold_fishes}",
        )
        self.assertTrue(
            any((not f.is_gold) and abs(f.cx - 550) <= 25 and abs(f.cy - 346) <= 25 for f in fishes),
            f"nearby dark fish suppressed by beacon guard: {fishes}",
        )

        # Non-'down' cancel pull targets land_tx=640+land_dir*420, land_ty=630 for up to 7 steps (early-exits on red).
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        full_oc = np.full((720, 1280), 255, dtype=np.uint8)
        far_fish = cv_mod.FishShadow(120.0, 160.0, 260, 30.0, (100, 150, 40, 20), 540.0, source="primary")
        # 4 clamped miss frames -> out_of_range -> 6 miss cancel checks + 7th turns red (early exits cleanly).
        ret_seq = iter(
            [cv_mod.CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50)] * 4
            + [cv_mod.CastReticle("miss", 520, 380, 0.9, 0.4, 8, 50)] * 6
            + [cv_mod.CastReticle("red", 1040, 620, 0.2, 0.6, 0, 500)]
        )
        pull_moves: list[tuple[int, int]] = []
        rt = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame,
            sleep=lambda _s: None, log=lambda *a, **kw: None, find_text=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None, buttons=set())
        fvision = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_seq, None))
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=full_oc),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
            mock.patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy: (pull_moves.append((dx, dy)), True)[1]),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision,
                mode="strict", initial_target=far_fish, ocean_side="left",
            )
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "out_of_range")
        # Rightward (+x) and downward (+y) shoreward drag commands were issued across all 7 cancel pull iterations.
        shore_pulls = [m for m in pull_moves if m[0] > 0 and m[1] > 0]
        self.assertGreaterEqual(len(shore_pulls), 7, f"expected >=7 shoreward drag chunks: {pull_moves}")

    def test_ema_tracked_transition_keeps_ocean_fish_and_extend_shelf_superset(self) -> None:
        """EMA-tracked transitional ocean must never be zeroed out by a tracker-less static re-segmentation."""
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        tracker = cv_mod.CoastalAdaptiveTracker()
        for bgr_water in ((62, 44, 10), (54, 38, 8), (46, 31, 6)):
            f = np.zeros((720, 1280, 3), dtype=np.uint8)
            f[:, :380] = (34, 38, 52)
            f[:, 380:] = bgr_water
            cv_mod.segment_open_ocean(f, tracker=tracker, include_teal_shelf=False)
        self.assertTrue(tracker.ocean_ready)

        # Midnight/twilight gap frame (B-G=13 < 14 static floor) where static returns 0 px, but EMA succeeds.
        gap = np.zeros((720, 1280, 3), dtype=np.uint8)
        gap[:, :380] = (24, 28, 34)
        gap[:, 380:] = (40, 27, 5)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(gap, include_teal_shelf=True))), 0)
        oc_ema = cv_mod.segment_open_ocean(gap, tracker=tracker, include_teal_shelf=False)
        self.assertEqual(tracker.last_ocean_mode, "ema_tracked")
        self.assertGreater(int(np.count_nonzero(oc_ema)), 200_000)

        # extend_sunlit_teal_shelf is a no-op on dark EMA frames and a strict superset on bright sunlit frames.
        self.assertIs(cv_mod.extend_sunlit_teal_shelf(gap, oc_ema), oc_ema)

        sun = np.zeros((720, 1280, 3), dtype=np.uint8)
        sun[:, :420] = (168, 138, 24)
        sun[:, 420:600] = (174, 156, 49)
        sun[:, 600:] = (110, 155, 185)
        oc_nav = cv_mod.segment_open_ocean(sun, include_teal_shelf=False)
        oc_ext = cv_mod.extend_sunlit_teal_shelf(sun, oc_nav)
        self.assertEqual(int(np.count_nonzero((oc_nav > 0) & (oc_ext == 0))), 0)
        self.assertEqual(int(oc_ext[360, 510]), 255)

    def test_cancel_pull_never_skips_on_stale_prev_red_or_hijacks_distant_hit(self) -> None:
        """Stale prev_ret=red must still drag & re-verify; distant passing hits must not hijack cancel."""
        import navigation.controller as nav_ctrl

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        full_oc = np.full((720, 1280), 255, dtype=np.uint8)
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None, buttons=set())
        fvision = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)
        rt = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame,
            sleep=lambda _s: None, log=lambda *a, **kw: None, find_text=lambda *a, **kw: None,
        )

        # (a) Stale prev_ret="red" followed by dropped frames (no_reticle) MUST still issue a shoreward drag.
        cand = cv_mod.FishShadow(300.0, 260.0, 260, 30.0, (280, 245, 40, 30), 340.0, source="primary")
        stale_seq = iter(
            [cv_mod.CastReticle("red", 980, 580, 0.2, 0.6, 0, 500)]
            + [None] * 10
            + [cv_mod.CastReticle("red", 1040, 620, 0.2, 0.6, 0, 500)]
        )
        t_box = {"now": 0.0}

        def _tick_sleep(s: float):
            t_box["now"] += s

        rt_t = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: frame,
            sleep=_tick_sleep, log=lambda *a, **kw: None, find_text=lambda *a, **kw: None,
        )
        moves_a: list[tuple[int, int]] = []
        import task_control as tc_mod
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=full_oc),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[cand]),
            mock.patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy: (moves_a.append((dx, dy)), True)[1]),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
            mock.patch.object(tc_mod.task_time, "monotonic", side_effect=lambda: t_box["now"]),
        ):
            res_a = cv_mod.aim_and_cast_reticle(
                rt_t, adapter, SimpleNamespace(detect_cast_reticle=lambda _f: next(stale_seq, None)),
                fvision, mode="strict", initial_target=cand, ocean_side="left", timeout_s=1.0,
            )
        self.assertEqual(res_a.status, "cancelled")
        self.assertTrue(any(dx > 0 and dy > 0 for dx, dy in moves_a), f"stale red skipped cancel drag: {moves_a}")

        # (b) out_of_range cancel with a passing hit 260 px away MUST stay cancelled (no accidental cast).
        far_fish = cv_mod.FishShadow(120.0, 160.0, 260, 30.0, (100, 150, 40, 20), 540.0, source="primary")
        hijack_seq = iter(
            [cv_mod.CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50)] * 4
            + [
                cv_mod.CastReticle("hit", 620, 420, 0.95, 0.94, 0, 195),
                cv_mod.CastReticle("red", 1040, 620, 0.2, 0.6, 0, 500),
            ]
        )
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=full_oc),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
            mock.patch.object(nav_ctrl, "relative_camera", return_value=True),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res_b = cv_mod.aim_and_cast_reticle(
                rt, adapter, SimpleNamespace(detect_cast_reticle=lambda _f: next(hijack_seq, None)),
                fvision, mode="strict", initial_target=far_fish, ocean_side="left",
            )
        self.assertEqual(res_b.status, "cancelled")
        self.assertEqual(res_b.cancel_reason, "out_of_range")

        # (c) on_target_miss + near hit (<=110 px) rejects original branch and does NOT reward it back.
        fp_cand = cv_mod.FishShadow(400.0, 300.0, 260, 30.0, (380, 285, 40, 30), 220.0, source="day_neutral")
        near_seq = iter([
            cv_mod.CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 442, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 428, 268, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 372, 268, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 358, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 372, 332, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 428, 332, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("hit", 460, 320, 0.96, 0.94, 0, 195),  # dist ~ 63 <= 110
        ])
        with (
            mock.patch.object(cv_mod, "segment_open_ocean", return_value=full_oc),
            mock.patch.object(cv_mod, "detect_fish_shadows", return_value=[fp_cand]),
            mock.patch.object(nav_ctrl, "relative_camera", return_value=True),
            mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res_c = cv_mod.aim_and_cast_reticle(
                rt, adapter, SimpleNamespace(detect_cast_reticle=lambda _f: next(near_seq, None)),
                fvision, mode="strict", initial_target=fp_cand, ocean_side="left",
            )
        self.assertEqual(res_c.status, "hit_cast")
        self.assertEqual(res_c.rejected_sources, ("day_neutral",))
        self.assertIsNone(res_c.target_source)
        tr = cv_mod.CoastalAdaptiveTracker()
        tr.record_aim_outcome(res_c, candidate=fp_cand, now=10.0)
        self.assertAlmostEqual(tr.branch_bias["day_neutral"], 1.08, places=4)

    def test_runtime_hold_alt_releases_when_post_key_down_wait_raises(self) -> None:
        """If post_key_down().wait() itself raises, finally still executes post_key_up().wait()."""
        from daily.runtime import Runtime

        events: list[tuple[str, int]] = []

        class _Ctrl:
            def post_key_down(self, vk: int):
                events.append(("kd", vk))
                return SimpleNamespace(wait=lambda: (_ for _ in ()).throw(RuntimeError("wait interrupted")))

            def post_key_up(self, vk: int):
                events.append(("ku", vk))
                return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

            def post_click(self, _x: int, _y: int):
                raise AssertionError("click must not run after post_key_down failure")

        rt = object.__new__(Runtime)
        rt.controller = _Ctrl()
        rt._bg_borrowed = False
        rt._game_keys = None
        rt._last_fg = True
        rt.allow_background = False
        rt.sleep = lambda _s: None
        rt._ensure_foreground = lambda: True
        rt._is_background_mode = lambda: False
        with (
            mock.patch.object(Runtime, "stopped", new_callable=mock.PropertyMock, return_value=False),
            self.assertRaises(RuntimeError),
        ):
            rt.click(640, 360, hold_alt=True)
        self.assertEqual(events, [("kd", 0x12), ("ku", 0x12)])

    def test_map_river_nav_closes_map_on_exception_and_timeout_falls_back_to_house(self) -> None:
        """Map errors always close M map in finally; anchor timeout (arrived=False) falls back to house slot."""
        rf = sys.modules.get("agent.action.river_fishing") or sys.modules.get("action.river_fishing")
        if rf is None:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from agent.action import river_fishing as rf
        import coastal_patrol as cp
        from navigation import map_river_nav as mrn
        from navigation.models import NavigationError

        # (a) select_and_track_nearest_river_anchor exception closes map in finally.
        close_calls = {"n": 0}
        rt_err = SimpleNamespace(
            stopped=False,
            log=lambda *a, **kw: None,
            click=lambda *a, **kw: (_ for _ in ()).throw(NavigationError("zoom boom")),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        )
        with (
            mock.patch("navigation.beacon_nav.open_map", return_value=True),
            mock.patch.object(mrn, "_close_map_with_verify", side_effect=lambda _r: (close_calls.__setitem__("n", close_calls["n"] + 1), True)[1]),
            self.assertRaises(NavigationError),
        ):
            mrn.select_and_track_nearest_river_anchor(rt_err)
        self.assertEqual(close_calls["n"], 1)

        # (b) track_first_house_slot exception closes map in finally.
        close_calls["n"] = 0
        rt_err2 = SimpleNamespace(
            stopped=False,
            capture=lambda: (_ for _ in ()).throw(NavigationError("cap boom")),
        )
        with (
            mock.patch("navigation.beacon_nav.open_map", return_value=True),
            mock.patch.object(mrn, "_close_map_with_verify", side_effect=lambda _r: (close_calls.__setitem__("n", close_calls["n"] + 1), True)[1]),
            self.assertRaises(NavigationError),
        ):
            cp.track_first_house_slot(rt_err2)
        self.assertEqual(close_calls["n"], 1)

        # (c) _auto_find_inland_river falls back to house slot when nav_res.arrived is False.
        logs: list[str] = []
        house_called = {"n": 0}
        cand = mrn.RiverAnchorCandidate("友邻", 160, "云果", 40.0, 3200, (10.0, 0.0), "东")
        timeout_res = mrn.RiverAnchorNavResult(candidate=cand, arrived=False)
        rt_fb = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            log=lambda m, **_kw: logs.append(str(m)),
        )
        ad_fb = SimpleNamespace(release=lambda: None, bindings={})
        with (
            mock.patch.object(mrn, "navigate_to_nearest_river_anchor", return_value=(timeout_res, 3200)),
            mock.patch.object(cp, "track_first_house_slot", side_effect=lambda _r: (house_called.__setitem__("n", house_called["n"] + 1), None)[1]),
            mock.patch.object(rf, "_scan_for_river_side", return_value="right"),
        ):
            side, mpx = rf._auto_find_inland_river(
                rt_fb, ad_fb,
                relative_camera_fn=lambda *_a: True,
                segment_fn=lambda f: np.zeros(f.shape[:2], dtype=np.uint8),
                side_fn=lambda *_a, **_kw: "right",
                beach_check_fn=lambda _f: False,
                pitch_down_fn=lambda: None,
                jump_check_fn=lambda _f: False,
            )
        self.assertEqual(side, "right")
        self.assertEqual(mpx, 3200)
        self.assertEqual(house_called["n"], 1)
        self.assertFalse(any("抵达河边" in m for m in logs), f"timeout misreported arrival: {logs}")

    def test_exhausted_recoveries_caps_retry_and_flush_stops_after_capture(self) -> None:
        """_finish_cast_and_reel threads persistent stamina_state cap; _flush_and_rehold stops after capture."""
        cf_mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
        if cf_mod is None:
            from action import coastal_fishing as cf_mod
        CoastalFishingAction = cf_mod.CoastalFishingAction

        act = CoastalFishingAction.__new__(CoastalFishingAction)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            find_text=lambda *_a, **_kw: SimpleNamespace(text="没有力气"),
        )
        fv_fake = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
        food_fake = SimpleNamespace(ready=True)
        det_fake = SimpleNamespace(detect=lambda _f: None)
        ad_fake = SimpleNamespace(release=lambda: None)

        state = [0]
        outcomes: list[str] = []
        with mock.patch.object(
            act, "_try_fallback_eat",
            side_effect=lambda _rt, _fv, _fr, *, auto_eat, exhausted_recoveries, reason: (
                (False, False, exhausted_recoveries)
                if exhausted_recoveries >= fv_mod.MAX_EAT_ATTEMPTS
                else (True, False, exhausted_recoveries + 1)
            ),
        ):
            for i in range(fv_mod.MAX_EAT_ATTEMPTS + 2):
                out, _ = act._finish_cast_and_reel(
                    rt, ad_fake, fv_fake, det_fake, food_fake,
                    bite_timeout=8.0, reel_timeout=15.0, auto_eat=True,
                    record_harvest=False, harvest_counts={}, cast_idx=i + 1,
                    stamina_state=state,
                )
                outcomes.append(out)
                if out == "stop":
                    break
        self.assertEqual(outcomes[-1], "stop")
        self.assertEqual(state[0], fv_mod.MAX_EAT_ATTEMPTS)

        # _flush_and_rehold stops immediately if is_stopped() flips True during capture_frame().
        adapter = _FakeClockAdapter()
        stop_flag = {"v": False}
        flushed = {"hit": False}

        def _cap_stop():
            if 0 not in adapter.buttons:
                # Runs specifically inside _flush_and_rehold while LMB is temporarily released.
                flushed["hit"] = True
                stop_flag["v"] = True
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def _slp(sec: float) -> bool:
            adapter.now += sec
            return True

        vis = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: False,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter, vis, capture_frame=_cap_stop, sleep_fn=_slp,
            is_stopped=lambda: stop_flag["v"], now_fn=lambda: adapter.now,
            reel_timeout=10.0, initial_lift_s=0.0, hdr_guard=True,
            heartbeat_hold_s=0.15, heartbeat_release_s=0.045,
        )
        self.assertTrue(flushed["hit"], "expected capture_frame inside _flush_and_rehold")
        self.assertEqual(res.outcome, "stopped")
        self.assertEqual([k for _, k in adapter.events], ["down", "up"])
        self.assertNotIn(0, adapter.buttons)

    def test_detect_red_line_sunset_high_v_min_165_and_reel_loop_caches_illuminant_and_reticle(self) -> None:
        """Strong sunset accepts dim cool-mixed red line (V=172), rejects pink foam (V=138),
        and run_reel_loop caches illuminant_est (~2s) without duplicate per-frame detect_reticle."""
        import illuminant as ill

        if hasattr(fv_mod.cv2, "cvtColor"):
            # 1. 强橘红日落背景（R/B≈3.0, R-G=89）：保留偏暗冷混红线 (H=170, S=145, V=172)，拦截粉紫浪花 (V=138)。
            sunset_bg = np.full((720, 1280, 3), (58, 86, 175), dtype=np.uint8)
            est = ill.estimate_scene_illuminant(sunset_bg)
            self.assertTrue(est.is_strong_sunset)
            foam = sunset_bg.copy()
            fv_mod.cv2.line(foam, (380, 380), (620, 390), (112, 74, 138), 2)
            self.assertIsNone(fv_mod.FishingVision.detect_red_line(foam, illuminant_est=est))

            dim_red = sunset_bg.copy()
            dim_bgr = tuple(
                int(x)
                for x in fv_mod.cv2.cvtColor(np.uint8([[[170, 145, 172]]]), fv_mod.cv2.COLOR_HSV2BGR)[0, 0]
            )
            fv_mod.cv2.line(dim_red, (420, 260), (640, 340), dim_bgr, thickness=3)
            self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(dim_red, illuminant_est=est))

            # 传入 cached illuminant_est 时不得再次调用 estimate_scene_illuminant。
            with mock.patch.object(ill, "estimate_scene_illuminant", side_effect=AssertionError("should not recompute")):
                self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(dim_red, illuminant_est=est))

        # 2. run_reel_loop 按 ~2s 缓存 illuminant_est，且同帧 not red_active 时 detect_reticle 仅调 1 次。
        adapter = _FakeClockAdapter()
        frames_seen: list[object] = []
        reticle_per_frame: dict[int, int] = {}
        seen_illums: list[object] = []

        def _cap():
            f = np.zeros((32, 32, 3), dtype=np.uint8)
            frames_seen.append(f)
            return f

        def _slp(sec: float) -> bool:
            adapter.now += sec
            return True

        def _det_ret(f):
            fid = id(f)
            reticle_per_frame[fid] = reticle_per_frame.get(fid, 0) + 1
            return None

        def _det_red(_f, region=None, illuminant_est=None):
            del region
            seen_illums.append(illuminant_est)
            return None

        vis = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: adapter.now >= 4.2,
            detect_red_line=_det_red,
        )
        fake_est = ill.IlluminantEstimate((120.0, 120.0, 120.0), (120.0, 120.0, 120.0), "neutral", 0.0, False)
        with mock.patch.object(ill, "estimate_scene_illuminant", return_value=fake_est) as m_illum:
            res = fv_mod.run_reel_loop(
                adapter,
                vis,
                capture_frame=_cap,
                sleep_fn=_slp,
                is_stopped=lambda: False,
                now_fn=lambda: adapter.now,
                detect_reticle=_det_ret,
                reel_timeout=8.0,
                initial_lift_s=0.0,
                hdr_guard=True,
                heartbeat_hold_s=0.40,
                heartbeat_release_s=0.045,
            )
        self.assertEqual(res.outcome, "caught")
        # ~4.2s 内约 60+ 帧 detect_red_line，但光源估计按 2.0s 刷新仅应调用 2~3 次。
        self.assertGreater(len(seen_illums), 20)
        self.assertTrue(all(x is fake_est for x in seen_illums))
        self.assertLessEqual(m_illum.call_count, 3)
        self.assertGreaterEqual(m_illum.call_count, 2)
        # 任意单帧不得重复调用 detect_reticle。
        self.assertTrue(reticle_per_frame)
        self.assertEqual(max(reticle_per_frame.values()), 1)

    def test_detect_bite_warm_sand_no_unconditional_full_res_fallback(self) -> None:
        """Large sunlit warm sand without a near-threshold 0.5x peak must NOT run full-res crop matchTemplate."""
        if not hasattr(fv_mod.cv2, "matchTemplate"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        if not vision.bite_ready:
            self.skipTest("requires bite_icon.png resource")

        # 1. 中等暖色日落沙滩 (BGR=70,130,185: 命中旧 158/115/48/22，但被恢复后的严格 200/150/65/35 零成本早退)。
        warm_sand = np.full((720, 1280, 3), (70, 130, 185), dtype=np.uint8)
        with mock.patch.object(vision, "_match_bite_in_crop", wraps=vision._match_bite_in_crop) as m_match:
            self.assertIsNone(vision.detect_bite(warm_sand))
        self.assertEqual(m_match.call_count, 0)

        # 2. 极亮金沙铺满全屏（>20% 进 0.5x 金字塔分支）且无候选峰 -> 绝不回退全分辨率 _match_bite_in_crop。
        bright_gold = np.full((720, 1280, 3), (90, 190, 240), dtype=np.uint8)
        with mock.patch.object(vision, "_match_bite_in_crop", wraps=vision._match_bite_in_crop) as m_match:
            self.assertIsNone(vision.detect_bite(bright_gold))
        self.assertEqual(m_match.call_count, 0)


if __name__ == "__main__":
    unittest.main()

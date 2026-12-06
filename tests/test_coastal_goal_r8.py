"""Round 8 behavioral regression tests: BeaconNavigator early beach arrival_check_fn, _arrived_open_beach guard, _scan_ocean_side_360(prefer_side='right') without blind _turn_around, and bounded 8-step _turn_around rewind."""
from __future__ import annotations

import contextlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from _support import ensure_runtime_stubs

ensure_runtime_stubs()


def _import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod


class TestCoastalGoalRound8(unittest.TestCase):
    def test_r8_1_beacon_navigator_arrival_check_fn_timing_and_compat(self):
        from navigation import beacon_nav as bn

        frame = np.full((720, 1280, 3), (90, 120, 140), dtype=np.uint8)

        def _make_nav(wall_times: list[float], *, match_target_at: int | None = None):
            w_idx = {"i": 0}
            t_cap = {"n": 0}
            releases = {"n": 0}

            def _w_mono():
                i = w_idx["i"]
                if i < len(wall_times):
                    w_idx["i"] += 1
                    return wall_times[i]
                return wall_times[-1]

            class _AD:
                def release(self):
                    releases["n"] += 1
                def _down(self, _b): pass
                def _up(self, _b): pass
                def wait(self, _s, **_kw): pass

            class _RT:
                stopped = False
                controller = object()
                def _foreground_guard(self, **_kw): pass
                def _foreground_input(self): return _AD()
                def capture(self):
                    t_cap["n"] += 1
                    return frame
                def log(self, *_a, **_kw): pass
                def sleep(self, _s): pass

            nav = bn.BeaconNavigator.__new__(bn.BeaconNavigator)
            nav.runtime = _RT()
            nav._beacon_tpl = np.ones((12, 12), dtype=np.uint8)
            nav._matches_target = lambda _img, _names: (
                match_target_at is not None and t_cap["n"] >= match_target_at
            )
            nav.detect_beacon = lambda _img: (640.0, 360.0, 0.9)
            nav._tap_key = lambda *_a, **_kw: None
            return nav, _w_mono, releases, t_cap

        # (a) <3.0s 不调用 arrival_check_fn；3.0s 首次调用返回 False；3.5s (<0.8s 节流) 跳过；3.9s 命中立即 release 并返回 True
        # wall_time.monotonic() 在 nav_started_at 读 1 次，每轮循环 1b 读 1 次（detect_beacon 命中后可能再读，用恒定步进序列）
        clk_t = {"t": 100.0}
        cap_times = [100.0, 101.0, 102.6, 103.0, 103.5, 103.9]
        cap_idx = {"i": 0}
        chk_times: list[float] = []

        nav_a, _, rel_a, _ = _make_nav([100.0])

        def _cap_a():
            i = cap_idx["i"]
            cap_idx["i"] += 1
            if i < len(cap_times):
                clk_t["t"] = cap_times[i]
            else:
                clk_t["t"] += 1.0
            return frame

        nav_a.runtime.capture = _cap_a
        nav_a.detect_beacon = lambda _img: None  # 避免内部额外推进复杂转向分支

        def _arr_fn(_frm):
            chk_times.append(round(clk_t["t"] - 100.0, 2))
            return len(chk_times) >= 2

        with (
            mock.patch.object(bn, "wall_time", SimpleNamespace(monotonic=lambda: clk_t["t"], sleep=lambda _s: None)),
            mock.patch.object(bn, "task_time", SimpleNamespace(monotonic=lambda: clk_t["t"])),
            mock.patch.object(bn, "_is_dialogue_open", return_value=False),
            mock.patch.object(bn, "_has_jump_prompt", return_value=False),
            mock.patch.object(bn, "relative_camera", side_effect=lambda *_a: None),
        ):
            ok_a = nav_a.navigate_to("艾莎莎尼", timeout_s=45.0, arrival_check_fn=_arr_fn)

        self.assertTrue(ok_a)
        # 1.0s 和 2.6s (<3.0s) 均未调用；3.0s 首次调用(False)；3.5s (<0.8s) 节流跳过；3.9s 第二次调用(True)
        self.assertEqual(chk_times, [3.0, 3.9])
        self.assertGreaterEqual(rel_a["n"], 1)

        # (b) arrival_check_fn=None 保持既有 [F] 目标到达行为不变
        nav_b, _wm_b, rel_b, _ = _make_nav([200.0, 201.0, 202.0], match_target_at=2)
        with (
            mock.patch.object(bn, "wall_time", SimpleNamespace(monotonic=_wm_b, sleep=lambda _s: None)),
            mock.patch.object(bn, "task_time", SimpleNamespace(monotonic=lambda: 200.0)),
            mock.patch.object(bn, "_is_dialogue_open", return_value=False),
            mock.patch.object(bn, "_has_jump_prompt", return_value=False),
            mock.patch.object(bn, "relative_camera", side_effect=lambda *_a: None),
        ):
            ok_b = nav_b.navigate_to("艾莎莎尼", timeout_s=45.0)
        self.assertTrue(ok_b)
        self.assertGreaterEqual(rel_b["n"], 1)

    def test_r8_2_navigate_return_to_coast_arrived_open_beach_callback(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod
        import river_vision as rv

        inland_frame = np.full((720, 1280, 3), (80, 118, 90), dtype=np.uint8)
        beach_frame = np.full((720, 1280, 3), (95, 145, 185), dtype=np.uint8)
        beach_frame[120:480, 720:1220] = (150, 174, 57)  # 180,000 px 翡翠海
        zero_water = np.zeros((720, 1280), dtype=np.uint8)
        big_oc = np.zeros((720, 1280), dtype=np.uint8)
        big_oc[120:420, 720:1020] = 255  # 90,000 px >= 70,000
        small_oc = np.zeros((720, 1280), dtype=np.uint8)
        small_oc[120:320, 720:920] = 255  # 40,000 px < 70,000

        def _capture_cb(*, allow_shortcut: bool, pre_frame: np.ndarray):
            got: dict = {}

            class _RT:
                stopped = False
                controller = object()
                def capture(self): return pre_frame
                def sleep(self, _s): pass
                def log(self, *_a, **_kw): pass
                def press_key(self, *_a, **_kw): pass

            class _AD:
                bindings = {"forward": "W"}
                def release(self): pass

            class _FakeNav:
                def __init__(self, _rt): pass
                def navigate_to(self, target, timeout_s=None, arrival_check_fn=None):
                    got["target"] = target
                    got["timeout_s"] = timeout_s
                    got["cb"] = arrival_check_fn
                    return True

            with (
                mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True),
                mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
                mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=zero_water),
            ):
                cp.navigate_return_to_coast(
                    _RT(),
                    _AD(),
                    label="海岸钓鱼",
                    pitch_down_fn=lambda: None,
                    scan_ocean_fn=lambda: "right",
                    relative_camera_fn=lambda *_a: None,
                    allow_shoreline_shortcut=allow_shortcut,
                )
            return got

        # (a) 普通内陆出发（allow_shoreline_shortcut=True）
        info_a = _capture_cb(allow_shortcut=True, pre_frame=inland_frame)
        cb_a = info_a["cb"]
        self.assertEqual(info_a["timeout_s"], 45.0)
        self.assertTrue(callable(cb_a))

        # 空帧/黑帧/小帧 -> False
        self.assertFalse(cb_a(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertFalse(cb_a(np.full((200, 300, 3), 120, dtype=np.uint8)))
        # 真开阔沙滩见海 -> True（使用真实视觉函数）
        self.assertTrue(cb_a(beach_frame))
        # 在木栈桥上（pier=True） -> False
        with mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(True, 0.9)):
            self.assertFalse(cb_a(beach_frame))
        # 海面 < 70,000 -> False
        with mock.patch.object(cvmod, "segment_open_ocean", return_value=small_oc):
            self.assertFalse(cb_a(beach_frame))
        # 非海滩（草坡/雪河） -> False
        with (
            mock.patch.object(cvmod, "segment_open_ocean", return_value=big_oc),
            mock.patch.object(rv, "is_coastal_beach_scene", return_value=False),
        ):
            self.assertFalse(cb_a(beach_frame))

        # (b) 看门狗/草坡出发（allow_shoreline_shortcut=False）：位移 < 28 不提前停步，>= 28 正常停步
        info_b = _capture_cb(allow_shortcut=False, pre_frame=beach_frame)
        cb_b = info_b["cb"]
        with mock.patch.object(cvmod, "coastal_scene_motion", return_value=12.0):
            self.assertFalse(cb_b(beach_frame))
        with mock.patch.object(cvmod, "coastal_scene_motion", return_value=32.5):
            self.assertTrue(cb_b(beach_frame))

    def test_r8_3_scan_ocean_side_360_prefer_right_and_safe_left_fallback(self):
        cf_mod = _import_coastal_fishing()
        dummy_frame = np.full((720, 1280, 3), (120, 140, 160), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[140:500, 740:1140] = 255  # 144,000 px

        def _run_scan(nav_sides: list[str | None], *, right_clear: bool = True, right_boulder: bool = False):
            in_nav = {"on": False, "idx": 0}
            patrol_on = {"on": False}
            nav_cam_dxs: list[int] = []
            turn_calls: list[str] = []
            seen_sides: list[str] = []

            class _AD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def check(self): pass
                def release(self): pass
                def _down(self, _k): pass
                def _up(self, _k): pass
                def wait(self, _s, **_kw): pass

            class _RT:
                stopped = False
                controller = object()
                def _foreground_input(self): return _AD()
                def capture(self): return dummy_frame
                def sleep(self, _s): pass
                def find_text(self, *_a, **_kw): return None
                def log(self, *_a, **_kw): pass

            rt = _RT()
            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r8_scan",
                custom_action_name="maapetit.coastal_fishing",
                custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": False}),
            )

            def _det(_f, ocean_mask=None):
                if not in_nav["on"]:
                    return None
                i = in_nav["idx"]
                in_nav["idx"] += 1
                return nav_sides[i] if i < len(nav_sides) else None

            def _fake_nav(_r, _a, *, scan_ocean_fn, **_kw):
                in_nav["on"] = True
                try:
                    return scan_ocean_fn()
                finally:
                    in_nav["on"] = False

            def _ac(_f, side, **_kw):
                if not patrol_on["on"]:
                    ok = True if side == "left" else right_clear
                    return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=ok)
                seen_sides.append(side)
                rt.stopped = True
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

            def _boulder(_f, deep_ocean_mask=None):
                cur_step = in_nav["idx"] - 1
                cur_side = nav_sides[cur_step] if 0 <= cur_step < len(nav_sides) else None
                if right_boulder and cur_side == "right":
                    return (True, 0.9)
                return (False, 0.0)

            def _rel_cam(_c, dx, dy):
                if in_nav["on"] and dy == 0:
                    nav_cam_dxs.append(int(dx))

            with contextlib.ExitStack() as st:
                for p in (
                    mock.patch.object(cf_mod, "Runtime", return_value=rt),
                    mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                    mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                    mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                    mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                    mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False))),
                    mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                    mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                    mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det),
                    mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_fake_nav),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", side_effect=_boulder),
                    mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=_rel_cam),
                    mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: 100.0)),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                    mock.patch.object(act, "_turn_around", side_effect=lambda _r, _a, s, **_kw: (turn_calls.append(s) or s)),
                    mock.patch("river_vision.is_coastal_beach_scene", return_value=True),
                ):
                    st.enter_context(p)
                act.run(SimpleNamespace(tasker=SimpleNamespace(controller=rt.controller, stopping=False)), argv)
            return seen_sides, turn_calls, nav_cam_dxs

        # (a) 第 0 步畅通 "left"、第 2 步畅通 "right" -> 优选 "right"，0 次 _turn_around
        s_a, t_a, dx_a = _run_scan(["left", None, "right"])
        self.assertEqual(s_a, ["right"])
        self.assertEqual(t_a, [])
        self.assertEqual(dx_a, [320, 320])

        # (b) 第 1 步畅通 "left"、第 4 步 "right" 前方断岸/栈桥阻挡 -> 扫满 10 步后回退 9 步锁 "left"，0 次 _turn_around
        s_b, t_b, dx_b = _run_scan([None, "left", None, None, "right"], right_clear=False)
        self.assertEqual(s_b, ["left"])
        self.assertEqual(t_b, [])
        self.assertEqual(dx_b, [320] * 10 + [-320] * 9)

        # (c) "right" 前方巨石墙阻挡而 "left" 畅通 -> 同样安全回退锁 "left"，0 次 _turn_around
        s_c, t_c, dx_c = _run_scan(["left", "right"], right_clear=True, right_boulder=True)
        self.assertEqual(s_c, ["left"])
        self.assertEqual(t_c, [])
        self.assertEqual(dx_c, [320] * 10 + [-320] * 10)

    def test_r8_4_turn_around_caps_at_8_steps_and_rewinds_safely(self):
        cf_mod = _import_coastal_fishing()
        valid_f = np.full((720, 1280, 3), (120, 120, 120), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        oc_50k = np.zeros((720, 1280), dtype=np.uint8)
        oc_50k[150:400, 800:1000] = 255   # 50,000 px
        oc_120k = np.zeros((720, 1280), dtype=np.uint8)
        oc_120k[150:450, 800:1200] = 255  # 120,000 px

        def _make_rt():
            logs: list[str] = []
            rt = SimpleNamespace(
                stopped=False,
                controller=object(),
                capture=lambda: valid_f,
                sleep=lambda _s: None,
                log=lambda m, **_kw: logs.append(str(m)),
            )
            ad = SimpleNamespace(
                bindings={"backward": "S"},
                release=lambda: None,
                _down=lambda _k: None,
                _up=lambda _k: None,
                wait=lambda _s, **_kw: None,
            )
            return rt, ad, logs

        # (a) old="left" -> new="right", turn_sign=-1：第 3 步见 50k、第 5 步见 120k（均 has_ahead_coast=False），
        #     第 6-8 步转进内陆 0% 海面 -> 最多转 8 步后自动反方向回调 3 步 (+210*3) 回到得分最高的第 5 步
        rt_a, ad_a, logs_a = _make_rt()
        act_a = cf_mod.CoastalFishingAction()
        dxs_a: list[int] = []
        cur_step_a = {"s": 0}

        def _cam_a(_c, dx, dy):
            if dy == 0:
                dxs_a.append(int(dx))
                cur_step_a["s"] += -1 if dx > 0 else 1

        def _seg_a(_f):
            if cur_step_a["s"] == 3:
                return oc_50k
            if cur_step_a["s"] == 5:
                return oc_120k
            return empty_oc

        with (
            mock.patch.object(cf_mod, "relative_camera", side_effect=_cam_a),
            mock.patch.object(cf_mod, "segment_open_ocean", side_effect=_seg_a),
            mock.patch.object(
                cf_mod,
                "analyze_coastline",
                return_value=SimpleNamespace(has_ahead_coast=False, steer_err_x=30.0),
            ),
            mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            mock.patch.object(act_a, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
        ):
            side_a = act_a._turn_around(rt_a, ad_a, "left", desired_offset_px=165.0)

        self.assertEqual(side_a, "right")
        self.assertEqual(dxs_a, [-210] * 8 + [210] * 3)
        self.assertTrue(any("旋转 5 步" in m for m in logs_a), logs_a)

        # (b) 全程 0% 海面且第 8 步 obs_side=None -> 回调 3 步至第 5 步（标准 ~180°）并复查海侧
        rt_b, ad_b, logs_b = _make_rt()
        act_b = cf_mod.CoastalFishingAction()
        dxs_b: list[int] = []
        det_seq_b = iter([None, "right"])

        with (
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: dxs_b.append(int(dx)) if dy == 0 else None),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=empty_oc),
            mock.patch.object(
                cf_mod,
                "analyze_coastline",
                return_value=SimpleNamespace(has_ahead_coast=False, steer_err_x=None),
            ),
            mock.patch.object(cf_mod, "detect_ocean_side", side_effect=lambda *_a, **_kw: next(det_seq_b, None)),
            mock.patch.object(act_b, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
        ):
            side_b = act_b._turn_around(rt_b, ad_b, "left", desired_offset_px=165.0)

        self.assertEqual(side_b, "right")
        self.assertEqual(dxs_b, [-210] * 8 + [210] * 3)
        self.assertTrue(any("旋转 5 步" in m for m in logs_b), logs_b)


if __name__ == "__main__":
    unittest.main()

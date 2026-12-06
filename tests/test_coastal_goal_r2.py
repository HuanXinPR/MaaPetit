"""Round 2 behavioral regression tests for pier bypass recovery, 50s anti-sawing, east preference, and east-end margin."""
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


def _make_bypass_env(t0: float = 100.0):
    clk = {"t": t0}
    held: list[str] = []
    events: list[tuple[str, str, float]] = []
    logs: list[str] = []

    class _RT:
        stopped = False
        def capture(self): return clk["t"]
        def sleep(self, s): clk["t"] += float(s)
        def log(self, m, **_kw): logs.append(str(m))

    class _AD:
        bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
        def release(self): held.clear()
        def _down(self, k):
            held.append(k)
            events.append(("down", k, round(clk["t"], 3)))
        def _up(self, k):
            if k in held:
                held.remove(k)
            events.append(("up", k, round(clk["t"], 3)))
        def wait(self, s, **_kw): clk["t"] += float(s)

    return clk, held, events, logs, _RT(), _AD()


def _key_durs(events: list[tuple[str, str, float]], key: str) -> list[float]:
    downs = [t for op, k, t in events if op == "down" and k == key]
    ups = [t for op, k, t in events if op == "up" and k == key]
    return [round(u - d, 3) for d, u in zip(downs, ups)]


class TestCoastalGoalRound2(unittest.TestCase):
    def test_r2_1_short_strafe_hit_cliff_returns_false_without_forward(self):
        import coastal_patrol as cp

        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)

        # 0.4s 碰到内陆草坡（hit_cliff=True）提前退出，即使 chk 无桥且有沙地也不得假装通过直行撞桥
        clk, held, ev, logs, rt, ad = _make_bypass_env(100.0)
        st = cp.CoastalBridgeState(stable_ahead_x=800.0)
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            ok, walking = cp.try_bypass_wooden_pier(
                rt, ad, st, "right",
                min_strafe_s=1.8,
                is_pier_fn=lambda _t: (False, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                # S 占 0.85s -> 平移从 100.85 开始，0.40s（t=101.25）顶到内陆草坡
                land_fn=lambda t: full_m if 101.20 <= t < 101.30 else empty_m,
                sand_fn=lambda _t, _w, _l: full_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertFalse(ok)
        self.assertFalse(walking)
        self.assertEqual(held, [])
        self.assertEqual([k for op, k, _ in ev if op == "down"], ["S", "A"])
        self.assertNotIn("W", [k for _, k, _ in ev])
        self.assertTrue(any("未脱离坡道" in ln and "0.4s/1.8s" in ln for ln in logs), logs)

    def test_r2_1_tail_pier_extra_fwd_reapproach_and_clear_stable_ahead_x(self):
        import coastal_patrol as cp

        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)
        # (a) 无阻挡大平移 t_strafe ≈ 3.45s -> 回贴上限放开至 min(2.8, 3.45*0.85) = 2.8s，且清空 stable_ahead_x
        clk, held, ev, _, rt, ad = _make_bypass_env(100.0)
        st = cp.CoastalBridgeState(stable_ahead_x=815.0)
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            ok, _ = cp.try_bypass_wooden_pier(
                rt, ad, st, "right",
                is_pier_fn=lambda t: (t < 103.65, 0.0),  # S(0.85) + A(2.80) + margin(0.65) = t_strafe 3.45s
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 103.65 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok)
        self.assertEqual(held, [])
        self.assertIsNone(st.stable_ahead_x)
        self.assertAlmostEqual(_key_durs(ev, "D")[0], 2.8, delta=0.05)

        # (b) 首次回贴在 0.36s (<0.85s) 擦到西坡道尾端 -> 补按 W 直行 1.1s -> 二次回贴 D 直到水线
        # 时间线：S: 100.0..100.85, A: 100.85..104.30 (3.45s), W1: 104.30..107.80 (3.5s)
        # D1: 107.80 开始，108.12..108.30 擦到桥尾（0.36s 中断）-> W2: 108.16..109.26 (1.1s) -> D2: 109.26 开始
        side_water_20 = np.zeros((720, 1280), dtype=np.uint8)
        side_water_20[110:600, 1020:1280] = 255
        clk2, held2, ev2, logs2, rt2, ad2 = _make_bypass_env(100.0)
        st2 = cp.CoastalBridgeState(stable_ahead_x=790.0)
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk2["t"])):
            ok2, _ = cp.try_bypass_wooden_pier(
                rt2, ad2, st2, "right",
                is_pier_fn=lambda t: (t < 103.65 or (108.10 <= t <= 108.40), 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda t: side_water_20 if t >= 110.10 else empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 103.65 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok2)
        self.assertEqual(held2, [])
        self.assertIsNone(st2.stable_ahead_x)
        self.assertEqual([k for op, k, _ in ev2 if op == "down"], ["S", "A", "W", "D", "W", "D"])
        w_durs = _key_durs(ev2, "W")
        d_durs = _key_durs(ev2, "D")
        self.assertAlmostEqual(w_durs[0], 3.5, delta=0.05)
        self.assertAlmostEqual(w_durs[1], 1.1, delta=0.05)
        self.assertAlmostEqual(d_durs[0], 0.36, delta=0.05)
        self.assertGreaterEqual(d_durs[1], 0.70)
        self.assertLessEqual(d_durs[1], 1.20)
        self.assertTrue(any("桥尾补直行 1.1s" in ln for ln in logs2), logs2)

    def test_r2_2_pier_50s_anti_sawing_forces_turnaround_on_third_attempt(self):
        cf_mod = _import_coastal_fishing()

        dummy_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255
        clk = {"t": 100.0}
        iters = {"n": 0}
        bp_calls = {"n": 0}
        turn_calls: list[str] = []
        logs: list[str] = []

        class _AD:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): pass
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk["t"] += float(s)

        class _RT:
            stopped = False
            controller = object()
            def _foreground_input(self): return _AD()
            def capture(self): return dummy_frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, msg, **_kw): logs.append(str(msg))

        rt = _RT()

        patrol_started_flag = {"on": False}

        def _fake_analyze(_f, _side, **_kw):
            if not patrol_started_flag["on"]:
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=5.0, ahead_x=820.0, has_ahead_coast=True)
            iters["n"] += 1
            # 每次偶数帧凑齐 pier_seen_streak=2 时推进 16s（>14s 冷却，但 3 次总跨度 32s <= 50s）
            if iters["n"] in (3, 5):
                clk["t"] += 16.0
            if iters["n"] >= 7:
                rt.stopped = True
            return SimpleNamespace(ocean_ratio=0.22, steer_err_x=5.0, ahead_x=820.0, has_ahead_coast=True)

        def _fake_bp(_rt, _ad, st, _side, **_kw):
            bp_calls["n"] += 1
            clk["t"] += 1.0
            st.bridge_glide_lock_until = clk["t"] + 1.0
            return (True, False)

        def _fake_turn(_r, _a, side, **_kw):
            turn_calls.append(side)
            rt.stopped = True
            return "left" if side == "right" else "right"

        trk_stub = SimpleNamespace(
            check_star_sea=lambda _f: (patrol_started_flag.__setitem__("on", True) and False),
            last_probe_at=-1e9,
            disabled_until=0.0,
            disabled_star_sea=False,
            visited_west_end=False,
            visited_east_end=False,
            last_coast_info=None,
        )
        act = cf_mod.CoastalFishingAction()
        argv = SimpleNamespace(
            node_name="test_r2_pier",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param=json.dumps({"auto_return_coast": False, "auto_eat": False}),
        )
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(cf_mod, "Runtime", return_value=rt),
                mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=trk_stub),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(True, 0.9)),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch.object(cf_mod, "probe_map_stall_decision", return_value=(True, None)),
                mock.patch.object(cf_mod, "handle_turnaround_ping_pong", return_value=False),
                mock.patch.object(cf_mod, "try_bypass_wooden_pier", side_effect=_fake_bp),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_fake_analyze),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                mock.patch.object(act, "_turn_around", side_effect=_fake_turn),
            ):
                stack.enter_context(p_ctx)
            act.run(object(), argv)

        self.assertEqual(bp_calls["n"], 2, "3rd pier bypass within 50s must be skipped")
        self.assertEqual(len(turn_calls), 1, "3rd pier hit within 50s must force 180 turnaround")
        self.assertTrue(
            any("木栈桥区域 50s 内连续绕行未脱离，强制 180° 掉头驶向开阔海滩。" in m for m in logs),
            logs,
        )

    def test_r2_2_return_to_coast_prefers_east_open_beach(self):
        cf_mod = _import_coastal_fishing()
        import coastal_patrol as cp

        dummy_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255

        def _run_startup(scan_side: str | None, nav_seq: list[str | None] | None, *, right_clear: bool = True):
            seen_sides: list[str] = []
            turns: list[str] = []
            created: list[cp.CoastalBridgeState] = []
            orig_cls = cp.CoastalBridgeState
            in_nav = {"on": False, "idx": 0}
            patrol_on = {"on": False}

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
                node_name="test_r2_east",
                custom_action_name="maapetit.coastal_fishing",
                custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": False}),
            )

            def _det(_f, ocean_mask=None):
                if in_nav["on"] and nav_seq is not None:
                    i = in_nav["idx"]
                    in_nav["idx"] += 1
                    return nav_seq[i] if i < len(nav_seq) else None
                return scan_side

            def _fake_nav(_r, _a, *, scan_ocean_fn, **_kw):
                in_nav["on"] = True
                try:
                    return scan_ocean_fn()
                finally:
                    in_nav["on"] = False

            def _ac(_f, side, **_kw):
                if not patrol_on["on"]:
                    ok_ahead = True if side == "left" else right_clear
                    return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=ok_ahead)
                seen_sides.append(side)
                rt.stopped = True
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

            def _st(*a, **kw):
                s = orig_cls(*a, **kw)
                created.append(s)
                return s

            with contextlib.ExitStack() as stack:
                for p_ctx in (
                    mock.patch.object(cf_mod, "Runtime", return_value=rt),
                    mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                    mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                    mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                    mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                    mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False))),
                    mock.patch.object(cf_mod, "CoastalBridgeState", side_effect=_st),
                    mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                    mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                    mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det),
                    mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_fake_nav),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                    mock.patch.object(act, "_turn_around", side_effect=lambda _r, _a, s, **_kw: (turns.append(s) or ("right" if s == "left" else "left"))),
                    mock.patch("river_vision.is_coastal_beach_scene", return_value=True),
                ):
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return seen_sides, turns, created[-1].true_turnarounds

        # 启动通过艾莎莎尼返航扫海（Round 8：prefer_side="right" 东向畅通时直接选 "right"，不盲目 _turn_around）
        sides1, turns1, tt1 = _run_startup(scan_side=None, nav_seq=["left", "right"], right_clear=True)
        self.assertEqual(sides1, ["right"])
        self.assertEqual(turns1, [])
        self.assertEqual(tt1, 0)

        # 东向被木栈桥/断岸阻挡时安全保留畅通 "left"，绝不强转撞桥
        sides1b, turns1b, tt1b = _run_startup(scan_side=None, nav_seq=["left", "right"], right_clear=False)
        self.assertEqual(sides1b, ["left"])
        self.assertEqual(turns1b, [])
        self.assertEqual(tt1b, 0)

        # 启动直接 360° 锁海为 "left"（未走 navigate_return_to_coast）-> 保持 "left" 不强转
        sides2, turns2, tt2 = _run_startup(scan_side="left", nav_seq=["right"])
        self.assertEqual(sides2, ["left"])
        self.assertEqual(turns2, [])
        self.assertEqual(tt2, 0)

        # 巡逻中偏离内陆通过 navigate_return_to_coast 返回 "left" -> 自动转 "right"，保留原 true_turnarounds
        clk = {"t": 100.0}
        step = {"n": 0}
        patrol_sides: list[str] = []
        patrol_turns: list[str] = []
        scan_init = {"done": False}
        states_mid: list[cp.CoastalBridgeState] = []
        orig_cls = cp.CoastalBridgeState

        class _AD2:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): pass
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk["t"] += float(s)

        class _RT2:
            stopped = False
            controller = object()
            def _foreground_input(self): return _AD2()
            def capture(self): return dummy_frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        rt2 = _RT2()
        act2 = cf_mod.CoastalFishingAction()
        argv2 = SimpleNamespace(
            node_name="test_r2_east_mid",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": False}),
        )

        in_nav_mid = {"on": False, "idx": 0}
        nav_mid_seq = ["left", "right"]

        def _det_mid(_f, ocean_mask=None):
            if in_nav_mid["on"]:
                i = in_nav_mid["idx"]
                in_nav_mid["idx"] += 1
                return nav_mid_seq[i] if i < len(nav_mid_seq) else None
            if not scan_init["done"]:
                scan_init["done"] = True
                return "right"
            return None

        def _fake_nav_mid(_r, _a, *, scan_ocean_fn, **_kw):
            in_nav_mid["on"] = True
            try:
                return scan_ocean_fn()
            finally:
                in_nav_mid["on"] = False

        def _ac_mid(_f, side, **_kw):
            if in_nav_mid["on"]:
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)
            step["n"] += 1
            patrol_sides.append(side)
            clk["t"] += 4.5
            if len(states_mid) >= 2:
                rt2.stopped = True
            return SimpleNamespace(ocean_ratio=0.02, steer_err_x=None, ahead_x=None, has_ahead_coast=False)

        def _st_mid(*a, **kw):
            s = orig_cls(*a, **kw)
            if not states_mid:
                s.true_turnarounds = 1
            states_mid.append(s)
            return s

        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(cf_mod, "Runtime", return_value=rt2),
                mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: False)),
                mock.patch.object(cf_mod, "CoastalBridgeState", side_effect=_st_mid),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", side_effect=lambda _f: init_oc if (not scan_init["done"] or in_nav_mid["on"]) else np.zeros((720, 1280), dtype=np.uint8)),
                mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det_mid),
                mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_fake_nav_mid),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac_mid),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(act2, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                mock.patch.object(act2, "_turn_around", side_effect=lambda _r, _a, s, **_kw: (patrol_turns.append(s) or ("right" if s == "left" else "left"))),
                mock.patch("river_vision.is_coastal_beach_scene", side_effect=lambda _f: in_nav_mid["on"]),
            ):
                stack.enter_context(p_ctx)
            act2.run(object(), argv2)

        self.assertEqual(patrol_turns, [])
        self.assertEqual(patrol_sides[-1], "right")
        self.assertEqual(states_mid[-1].true_turnarounds, 1)

    def test_r2_3_glide_turn_around_suppresses_true_turnarounds(self):
        cf_mod = _import_coastal_fishing()
        import coastal_patrol as cp
        from navigation import map_player_loc as mpl

        dummy_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255

        def _run_glide_turns(*, trigger_pier_first: bool, seen_south: bool, turn_count_target: int):
            clk = {"t": 100.0}
            walk_ticks = {"n": 0}
            turns_done = {"n": 0}
            pier_done = {"done": not trigger_pier_first}
            logs: list[str] = []
            created: list[cp.CoastalBridgeState] = []
            orig_cls = cp.CoastalBridgeState

            class _AD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def check(self): pass
                def release(self): pass
                def _down(self, _k): pass
                def _up(self, _k): pass
                def wait(self, s, **_kw): clk["t"] += float(s)

            class _RT:
                stopped = False
                controller = object()
                def _foreground_input(self): return _AD()
                def capture(self): return dummy_frame
                def sleep(self, s): clk["t"] += float(s)
                def find_text(self, *_a, **_kw): return None
                def log(self, m, **_kw): logs.append(str(m))

            rt = _RT()
            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r2_tt",
                custom_action_name="maapetit.coastal_fishing",
                custom_action_param=json.dumps({"patrol_mode": "single_pass", "auto_return_coast": False, "auto_eat": False}),
            )

            def _pier_fn(_f):
                return (True, 0.9) if (not pier_done["done"] and walk_ticks["n"] in (40, 41)) else (False, 0.0)

            def _bp_fn(_r, _a, st, _s, **_kw):
                pier_done["done"] = True
                st.bridge_glide_lock_until = clk["t"]
                return (True, False)

            def _eval_glide(*_a, **_kw):
                walk_ticks["n"] += 1
                # 每 40 步（walk_time += 0.45 * 40 = 18.0s）触发一次 glide_action="turn_around"
                if pier_done["done"] and walk_ticks["n"] > 42 and (walk_ticks["n"] % 42 == 0):
                    return "turn_around"
                return "normal"

            def _sleep_step(_f, _s, **_kw):
                clk["t"] += 0.45  # 单步 dt_loop <= 0.50，累积真实 walk_time >= 18s
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

            def _turn(_r, _a, s, **_kw):
                turns_done["n"] += 1
                if turns_done["n"] >= turn_count_target:
                    rt.stopped = True
                return "left" if s == "right" else "right"

            def _st(*a, **kw):
                s = orig_cls(*a, **kw)
                created.append(s)
                return s

            ci_seen = mpl.MapCoastInfo(True, 90000, 90000) if seen_south else None
            trk = SimpleNamespace(
                check_star_sea=lambda _f: False,
                last_coast_info=ci_seen,
                visited_west_end=False,
                visited_east_end=False,
            )
            with contextlib.ExitStack() as stack:
                for p_ctx in (
                    mock.patch.object(cf_mod, "Runtime", return_value=rt),
                    mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                    mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                    mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                    mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                    mock.patch.object(cf_mod, "MapPositionTracker", return_value=trk),
                    mock.patch.object(cf_mod, "CoastalBridgeState", side_effect=_st),
                    mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                    mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                    mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", side_effect=_pier_fn),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
                    mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                    mock.patch.object(cf_mod, "update_progress_anchor", return_value=(False, False)),
                    mock.patch.object(cf_mod, "try_bypass_wooden_pier", side_effect=_bp_fn),
                    mock.patch.object(cf_mod, "evaluate_bridge_glide", side_effect=_eval_glide),
                    mock.patch.object(cf_mod, "analyze_coastline", side_effect=_sleep_step),
                    mock.patch.object(cf_mod, "check_patrol_pass_done", return_value=None),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                    mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                    mock.patch.object(act, "_turn_around", side_effect=_turn),
                ):
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return created[-1].true_turnarounds, logs

        # (a) 绕桥后 <25s 内触发丢海掉头（即使 walk_time >= 18s）-> 强制 count_true=False
        tt_pier, logs_pier = _run_glide_turns(trigger_pier_first=True, seen_south=False, turn_count_target=1)
        self.assertEqual(tt_pier, 0)
        self.assertTrue(any("距上次木栈桥绕行仅" in m and "不计入往返完成次数" in m for m in logs_pier), logs_pier)

        # (b) single_pass 曾见过南海岸且未覆盖双端 -> 前 2 次抑制，第 3 次计入 true_turnarounds=1
        tt_sp, logs_sp = _run_glide_turns(trigger_pier_first=False, seen_south=True, turn_count_target=3)
        self.assertEqual(tt_sp, 1)
        self.assertTrue(any("抑制 1/2" in m for m in logs_sp), logs_sp)
        self.assertTrue(any("抑制 2/2" in m for m in logs_sp), logs_sp)

    def test_r2_4_near_east_end_threshold_85px(self):
        from navigation import map_player_loc as mpl

        # 合成 1280x720 南海岸 M 地图帧：亮黄主沙带 x∈[80, 1219], y∈[120, 260]；南向蓝绿海面 y∈[260, 495]
        map_img = np.full((720, 1280, 3), (45, 55, 45), dtype=np.uint8)
        # 亮黄沙：BGR=(80, 185, 220) -> H≈23, S≈162, V=220, R-B=140>30, 面积=140*1140=159,600 >= 70k
        map_img[120:260, 80:1220] = (80, 185, 220)
        # 南海：BGR=(195, 175, 40) -> H≈86, S≈203, V=195, 面积=235*1200=282,000 >= 45k
        map_img[260:495, 40:1240] = (195, 175, 40)

        base_ci = mpl.analyze_south_coast_map(map_img)
        self.assertTrue(base_ci.is_south_coast_visible)
        self.assertEqual(base_ci.x_east, 1219)

        for dx_e, expected in ((73.0, True), (77.0, True), (85.0, True), (86.0, False), (120.0, False)):
            ci = mpl.analyze_south_coast_map(map_img, player_xy=(float(base_ci.x_east) - dx_e, 190.0))
            self.assertAlmostEqual(ci.dx_east, dx_e, delta=0.1)
            self.assertEqual(ci.near_east_end, expected, f"dx_east={dx_e} expected near_east_end={expected}")


if __name__ == "__main__":
    unittest.main()

"""Round 3 behavioral regression tests for post-eat pier guard, map truth veto, and clear-heading 360 ocean scan."""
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


def _make_base_env(t0: float = 200.0):
    clk = {"t": t0}
    logs: list[str] = []
    cam_moves: list[tuple[int, int]] = []
    dummy_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
    init_oc = np.zeros((720, 1280), dtype=np.uint8)
    init_oc[150:500, 750:1150] = 255  # 140,000 px

    class _AD:
        bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
        def check(self): pass
        def release(self): pass
        def _down(self, _k): pass
        def _up(self, _k): pass
        def wait(self, s, **_kw): clk["t"] += float(s)

    ad = _AD()

    class _RT:
        stopped = False
        controller = object()
        def _foreground_input(self): return ad
        def capture(self): return dummy_frame
        def sleep(self, s): clk["t"] += float(s)
        def find_text(self, *_a, **_kw): return None
        def log(self, msg, **_kw): logs.append(str(msg))

    return clk, logs, cam_moves, dummy_frame, init_oc, _RT()


class TestCoastalGoalRound3(unittest.TestCase):
    def test_r3_1_post_eat_clears_pier_streak_and_suppresses_bypass_for_1_8s(self):
        cf_mod = _import_coastal_fishing()
        clk, _, _, _, init_oc, rt = _make_base_env(200.0)
        patrol_ticks = {"n": 0}
        bp_times: list[float] = []
        eat_done_at = {"t": None}

        def _ensure_stam(_self, _rt, _ad, _fv, frame, **_kw):
            # 第 1 帧已累积 pier_seen_streak=1；第 2 帧触发补食 -> 必须清零 streak 且 1.8s 内禁止 want_pier_bypass_cf
            if patrol_ticks["n"] == 1 and eat_done_at["t"] is None:
                clk["t"] += 0.5
                eat_done_at["t"] = clk["t"]
                return (True, 1, frame)
            return (True, 0, frame)

        def _pier_det(_f):
            # 帧 1~5 全返回 True：若无 1.8s 屏蔽，帧 2（streak 1->2）或帧 3（+0.4s）就会误触发绕桥
            return (True, 0.85)

        def _analyze(_f, _side, **_kw):
            # 区分启动 _scan_ocean_side_360 与主循环（主循环才递增 patrol_ticks）
            if eat_done_at["t"] is None and clk["t"] == 200.0 and patrol_ticks["n"] == 0:
                pass
            return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

        def _tick_capture():
            return np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)

        orig_sleep = rt.sleep
        def _sleep_step(s):
            orig_sleep(s)

        rt.sleep = _sleep_step
        rt.capture = _tick_capture

        def _eval_glide(*_a, **_kw):
            patrol_ticks["n"] += 1
            if patrol_ticks["n"] == 1:
                clk["t"] += 0.2
            elif patrol_ticks["n"] == 2:
                clk["t"] += 0.4   # 距补食 0.4s < 1.8s（即使 streak=2 也不得触发！）
            elif patrol_ticks["n"] == 3:
                clk["t"] += 0.8   # 距补食 1.2s < 1.8s（仍不得触发！）
            elif patrol_ticks["n"] == 4:
                clk["t"] += 0.8   # 距补食 2.0s >= 1.8s -> 下一帧允许触发！
            else:
                rt.stopped = True
            return "normal"

        def _fake_bp(*_a, **_kw):
            bp_times.append(clk["t"])
            rt.stopped = True
            return (True, False)

        act = cf_mod.CoastalFishingAction()
        argv = SimpleNamespace(
            node_name="test_r3_eat_pier",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param=json.dumps({"auto_return_coast": False, "auto_eat": True}),
        )
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(cf_mod, "Runtime", return_value=rt),
                mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=True)),
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: False)),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", side_effect=_pier_det),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
                mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_analyze),
                mock.patch.object(cf_mod, "evaluate_bridge_glide", side_effect=_eval_glide),
                mock.patch.object(cf_mod, "try_bypass_wooden_pier", side_effect=_fake_bp),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                mock.patch.object(cf_mod.CoastalFishingAction, "_ensure_stamina", _ensure_stam),
            ):
                stack.enter_context(p_ctx)
            act.run(object(), argv)

        self.assertIsNotNone(eat_done_at["t"])
        self.assertEqual(len(bp_times), 1, f"expected single trigger strictly after 1.8s cooldown, got {bp_times}")
        self.assertGreaterEqual(bp_times[0] - eat_done_at["t"], 1.8 - 1e-6)

    def test_r3_1_map_truth_vetoes_mid_beach_false_pier_but_keeps_true_pier(self):
        cf_mod = _import_coastal_fishing()
        from navigation import map_player_loc as mpl

        def _run_case(*, is_near_pier: bool, map_xy: tuple[float, float]):
            clk, logs, _, _, init_oc, rt = _make_base_env(300.0)
            obs_bypass_calls = {"n": 0}
            turn_calls = {"n": 0}
            pier_bp_calls = {"n": 0}
            ci_val = mpl.MapCoastInfo(
                is_south_coast_visible=True,
                sea_south_px=120000,
                sand_px=95000,
                x_west=72,
                x_east=1216,
                dx_west=map_xy[0] - 72.0,
                dx_east=1216.0 - map_xy[0],
                near_west_end=False,
                near_east_end=False,
                is_near_pier=is_near_pier,
            )
            trk = SimpleNamespace(
                check_star_sea=lambda _f: False,
                last_probe_at=-1e9,
                disabled_until=0.0,
                disabled_star_sea=False,
                visited_west_end=False,
                visited_east_end=False,
                last_coast_info=ci_val,
            )

            def _fake_probe(_rt, _ad, tracker, *_a, force_turnaround=False, **_kw):
                tracker.last_probe_at = clk["t"]
                return (force_turnaround, map_xy)

            def _fake_pier_bp(*_a, **_kw):
                pier_bp_calls["n"] += 1
                return (False, False)  # 模拟假栈桥/真栈桥绕行未脱离 -> pier_deadlock_turn=True

            def _fake_obs_bp(*_a, **_kw):
                obs_bypass_calls["n"] += 1
                rt.stopped = True
                return (True, False)

            def _fake_turn(_r, _a, s, **_kw):
                turn_calls["n"] += 1
                rt.stopped = True
                return "left" if s == "right" else "right"

            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r3_veto",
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
                    mock.patch.object(cf_mod, "MapPositionTracker", return_value=trk),
                    mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                    mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                    mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(True, 0.85)),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
                    mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                    mock.patch.object(cf_mod, "analyze_coastline", return_value=SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)),
                    mock.patch.object(cf_mod, "probe_map_stall_decision", side_effect=_fake_probe),
                    mock.patch.object(cf_mod, "handle_turnaround_ping_pong", return_value=False),
                    mock.patch.object(cf_mod, "try_bypass_wooden_pier", side_effect=_fake_pier_bp),
                    mock.patch.object(cf_mod, "try_bypass_coastal_obstacle", side_effect=_fake_obs_bp),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                    mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                    mock.patch.object(act, "_turn_around", side_effect=_fake_turn),
                ):
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return pier_bp_calls["n"], obs_bypass_calls["n"], turn_calls["n"], logs

        # (a) (534, 384) 开阔海滩中段（is_near_pier=False）-> 否决假栈桥强制掉头，改走常规一阶绕障
        pb_mid, obs_mid, turn_mid, logs_mid = _run_case(is_near_pier=False, map_xy=(534.0, 384.0))
        self.assertEqual(pb_mid, 1)
        self.assertEqual(obs_mid, 1)
        self.assertEqual(turn_mid, 0)
        self.assertTrue(
            any("取消假栈桥强制掉头改走常规绕障" in m for m in logs_mid),
            logs_mid,
        )

        # (b) (196, 227) 真木栈桥区（is_near_pier=True）-> 仍保留 is_pier_zone=True 并掉头，不走常规绕障
        pb_true, obs_true, turn_true, logs_true = _run_case(is_near_pier=True, map_xy=(196.0, 227.0))
        self.assertEqual(pb_true, 1)
        self.assertEqual(obs_true, 0)
        self.assertEqual(turn_true, 1)
        self.assertTrue(any("卡阻点位于木栈桥区域" in m for m in logs_true), logs_true)

    def test_r3_2_scan_ocean_side_360_prefers_clear_heading_and_rewinds_on_fallback(self):
        cf_mod = _import_coastal_fishing()

        def _run_scan(step_table: dict[int, tuple[str | None, bool, bool]]):
            """step_table[yaw_step] = (ocean_side, has_ahead_coast, boulder_wall)."""
            clk, logs, cam_moves, dummy_frame, init_oc, rt = _make_base_env(400.0)
            yaw = {"steps": 0}
            locked_sides: list[str] = []
            locked_yaw = {"v": None}

            def _rel_cam(_ctrl, dx, dy):
                cam_moves.append((dx, dy))
                if dx == 320:
                    yaw["steps"] += 1
                elif dx == -320:
                    yaw["steps"] -= 1

            def _det_side(_f, ocean_mask=None):
                entry = step_table.get(yaw["steps"])
                return None if entry is None else entry[0]

            def _analyze(_f, side, **_kw):
                entry = step_table.get(yaw["steps"], (side, True, False))
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=entry[1])

            def _wall(_f, deep_ocean_mask=None):
                entry = step_table.get(yaw["steps"], (None, True, False))
                return (entry[2], 0.85 if entry[2] else 0.0)

            def _on_loop_glide(_st, _coast, side, *_a, **_kw):
                locked_sides.append(side)
                locked_yaw["v"] = yaw["steps"]
                rt.stopped = True
                return "normal"

            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r3_scan",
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
                    mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: False)),
                    mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                    mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                    mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det_side),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", side_effect=_wall),
                    mock.patch.object(cf_mod, "analyze_coastline", side_effect=_analyze),
                    mock.patch.object(cf_mod, "evaluate_bridge_glide", side_effect=_on_loop_glide),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=_rel_cam),
                    mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                ):
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return locked_sides, locked_yaw["v"], cam_moves, logs

        # (a) 首帧即畅通 -> 零额外旋转直接返回
        sides_a, yaw_a, moves_a, _ = _run_scan({0: ("right", True, False)})
        self.assertEqual(sides_a, ["right"])
        self.assertEqual(yaw_a, 0)
        self.assertEqual(moves_a, [])

        # (b) 首帧朝绝壁（has_ahead_coast=False），step=1 被巨石墙挡住（boulder_wall=True），step=5 对向畅通 "left" -> 自动改锁 "left"
        sides_b, yaw_b, moves_b, logs_b = _run_scan({
            0: ("right", False, False),
            1: ("right", True, True),
            5: ("left", True, False),
        })
        self.assertEqual(sides_b, ["left"])
        self.assertEqual(yaw_b, 5)
        self.assertEqual(moves_b, [(320, 0)] * 5)
        self.assertTrue(any("改锁前方畅通海岸（海面位于左侧）" in m for m in logs_b), logs_b)

        # (c) 全圈均无 has_ahead_coast（如极端裁剪合成帧），step=2 首个命中 "right" -> 扫完 10 步后精确回退 8 步 (-320) 回到 yaw=2 返回 "right"
        sides_c, yaw_c, moves_c, _ = _run_scan({
            2: ("right", False, False),
            6: ("left", False, True),
        })
        self.assertEqual(sides_c, ["right"])
        self.assertEqual(yaw_c, 2)
        self.assertEqual(moves_c.count((320, 0)), 10)
        self.assertEqual(moves_c.count((-320, 0)), 8)


if __name__ == "__main__":
    unittest.main()

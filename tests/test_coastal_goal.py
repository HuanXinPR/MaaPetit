"""全量海岸巡逻钓鱼目标回归与 5 阶段优化单元测试（合并 r1..r8 与 overhaul）。"""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"
for _p in (str(ROOT), str(AGENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ==========================================================================
# Section from test_coastal_goal_r1.py
# ==========================================================================
import contextlib
import inspect
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
def _m0_import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod
class TestCoastalGoalRound1(unittest.TestCase):
    def test_flicker_below_006_does_not_reset_lost_coast_ticks(self):
        import coastal_patrol as cp

        dry_mask = np.zeros((720, 1280), dtype=np.uint8)
        lost_coast = SimpleNamespace(ocean_ratio=0.020, steer_err_x=None, ahead_x=None)
        flicker_coast = SimpleNamespace(ocean_ratio=0.031, steer_err_x=40.0, ahead_x=780.0)
        healthy_coast = SimpleNamespace(ocean_ratio=0.060, steer_err_x=15.0, ahead_x=800.0)

        st = cp.CoastalBridgeState()
        # 丢海累积到 THRESHOLD - 1
        for i in range(cp.LOST_COAST_THRESHOLD - 1):
            act = cp.evaluate_bridge_glide(st, lost_coast, "right", dry_mask, now=10.0 + i * 0.2, walking=False)
            self.assertEqual(act, "search")
        saved = st.lost_coast_ticks
        self.assertEqual(saved, cp.LOST_COAST_THRESHOLD - 1)

        # 雪地内陆 3.1% (< 6%) 边缘闪烁不得把 lost_coast_ticks 清零
        self.assertEqual(
            cp.evaluate_bridge_glide(st, flicker_coast, "right", dry_mask, now=15.0, walking=False),
            "normal",
        )
        self.assertEqual(st.lost_coast_ticks, saved)

        # 下一帧再丢海 -> 立即累加到阈值并触发 turn_around
        self.assertEqual(
            cp.evaluate_bridge_glide(st, lost_coast, "right", dry_mask, now=15.2, walking=False),
            "turn_around",
        )

        # 仅当 ocean_ratio >= 0.06 的健康海岸出现时才重置 lost_coast_ticks
        self.assertEqual(
            cp.evaluate_bridge_glide(st, healthy_coast, "right", dry_mask, now=16.0, walking=True),
            "normal",
        )
        self.assertEqual(st.lost_coast_ticks, 0)

    def _run_coastal_fishing_scenario(
        self,
        *,
        coast_fn,
        is_beach: bool,
        rescan_side: str | None,
        nav_return_side: str | None,
        step_dt: float = 2.6,
        seed_true_turns: int = 2,
        seed_origin_feat=None,
        eat_delay_once: float = 0.0,
        max_iters: int = 12,
    ):
        cf_mod = _m0_import_coastal_fishing()
        import coastal_patrol as cp

        dummy_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255  # 140,000 px，保证启动 360° 扫描正常锁海进入巡逻
        clk = {"t": 100.0}
        iters = {"n": 0}
        held: list[str] = []
        up_events: list[tuple[str, int]] = []
        logs: list[str] = []
        nav_calls = {"n": 0}
        scan_phase = {"init_done": False}
        created_states: list[cp.CoastalBridgeState] = []
        ate_once = {"done": False}

        class _AD:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): held.clear()
            def _down(self, k):
                if k not in held:
                    held.append(k)
            def _up(self, k):
                if k in held:
                    held.remove(k)
                up_events.append((k, iters["n"]))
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

        rt = _RT()

        orig_state_cls = cp.CoastalBridgeState
        def _state_factory(*args, **kwargs):
            st = orig_state_cls(*args, **kwargs)
            if not created_states:
                st.true_turnarounds = seed_true_turns
                st.origin_feat = seed_origin_feat
            created_states.append(st)
            return st

        def _det_ocean_side(_f, ocean_mask=None):
            if not scan_phase["init_done"]:
                scan_phase["init_done"] = True
                scan_phase["in_heading_check"] = True
                return "right"
            if rescan_side is not None:
                scan_phase["in_heading_check"] = True
            return rescan_side

        def _analyze_coast(_f, side, **_kw):
            if scan_phase.pop("in_heading_check", False):
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)
            iters["n"] += 1
            if iters["n"] > max_iters:
                rt.stopped = True
            else:
                clk["t"] += step_dt
            return coast_fn(iters["n"], side, clk["t"])

        def _nav_ret(*_a, **_kw):
            nav_calls["n"] += 1
            if nav_return_side is not None:
                # 返海成功后立即结束下一轮，便于校验重置后的 bridge_state
                return nav_return_side
            return None

        def _ensure_stam(_self, _rt, _ad, _fv, frame, **_kw):
            if eat_delay_once > 0.0 and (not ate_once["done"]) and iters["n"] == 2:
                ate_once["done"] = True
                clk["t"] += eat_delay_once
                return (True, 1, frame)
            return (True, 0, frame)

        def _check_done(*_a, **_kw):
            if nav_calls["n"] >= 1 and nav_return_side is not None and len(created_states) >= 2:
                return "测试完成"
            return None

        fv_stub = SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)
        cv_stub = SimpleNamespace(reticle_ready=True)
        trk_stub = SimpleNamespace(check_star_sea=lambda _f: False)
        argv = SimpleNamespace(
            node_name="test_coastal_fishing",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": True}),
        )

        act = cf_mod.CoastalFishingAction()
        patches = [
            mock.patch.object(cf_mod, "Runtime", return_value=rt),
            mock.patch.object(cf_mod, "FishingVision", return_value=fv_stub),
            mock.patch.object(cf_mod, "CoastalVision", return_value=cv_stub),
            mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=True)),
            mock.patch.object(cf_mod, "MapPositionTracker", return_value=trk_stub),
            mock.patch.object(cf_mod, "CoastalBridgeState", side_effect=_state_factory),
            mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            mock.patch.object(
                cf_mod,
                "segment_open_ocean",
                side_effect=lambda _f: init_oc if (not scan_phase["init_done"] or rescan_side is not None) else empty_oc,
            ),
            mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det_ocean_side),
            mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
            mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
            mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
            mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
            mock.patch.object(cf_mod, "analyze_coastline", side_effect=_analyze_coast),
            mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_nav_ret),
            mock.patch.object(cf_mod, "check_patrol_pass_done", side_effect=_check_done),
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
            mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
            mock.patch.object(act, "_turn_around", side_effect=lambda _r, _a, side, **_kw: "left" if side == "right" else "right"),
            mock.patch.object(cf_mod.CoastalFishingAction, "_ensure_stamina", _ensure_stam),
            mock.patch("river_vision.is_coastal_beach_scene", return_value=is_beach),
        ]
        with contextlib.ExitStack() as stack:
            for p_ctx in patches:
                stack.enter_context(p_ctx)
            ret_ok = act.run(object(), argv)
        return ret_ok, nav_calls["n"], created_states, up_events, logs, held

    def test_inland_snow_triggers_auto_return_and_stops_walk_on_search(self):
        sentinel_origin = object()
        # 第 1 帧正常走起来（ocean_ratio=0.07：健康 >=0.06 但 <0.08 不设 stable_ahead_x），
        # 第 2 帧掉入 2.4% 雪地内陆池塘直接进入 search 分支 -> 必须立即释放 W，随后 10s+ 触发自动返海。
        def _coast_snow(idx, _side, _t):
            if idx == 1:
                return SimpleNamespace(ocean_ratio=0.07, steer_err_x=10.0, ahead_x=820.0, has_ahead_coast=True)
            if idx == 2:
                return SimpleNamespace(ocean_ratio=0.024, steer_err_x=None, ahead_x=None, has_ahead_coast=False)
            # 交替 0.031 闪烁与 0.024 丢海，模拟内陆雪地 10s+ 场景
            r = 0.031 if (idx % 2 == 1) else 0.024
            return SimpleNamespace(ocean_ratio=r, steer_err_x=(30.0 if r >= 0.03 else None), ahead_x=780.0, has_ahead_coast=False)

        ret_ok, nav_n, states, up_events, logs, held = self._run_coastal_fishing_scenario(
            coast_fn=_coast_snow,
            is_beach=False,
            rescan_side=None,
            nav_return_side="left",
            step_dt=3.0,
            seed_true_turns=2,
            seed_origin_feat=sentinel_origin,
        )
        self.assertTrue(ret_ok)
        self.assertEqual(held, [])
        # 第 2 帧 search 立即抬起 W，不顶进灌木
        self.assertIn(("W", 2), up_events)
        # 触发自动返海且保留 true_turnarounds 与 origin_feat
        self.assertEqual(nav_n, 1)
        self.assertTrue(any("艾莎莎尼" in m and "返回海岸" in m for m in logs), logs)
        self.assertGreaterEqual(len(states), 2)
        self.assertEqual(states[-1].true_turnarounds, 2)
        self.assertIs(states[-1].origin_feat, sentinel_origin)

        # 沙滩上背海 18s+ 时 360° 扫描本身能重新锁海 -> 零 navigate_return_to_coast 直接恢复
        # （非沙滩/草坡高地自 Round 4 起跳过原地 360° 扫海直接导航返海，由 test_coastal_goal_r4 覆盖）
        _, nav_rescan, states_rs, _, logs_rs, _ = self._run_coastal_fishing_scenario(
            coast_fn=lambda i, _s, _t: SimpleNamespace(
                ocean_ratio=0.024, steer_err_x=None, ahead_x=None, has_ahead_coast=False
            ),
            is_beach=True,
            rescan_side="left",
            nav_return_side="left",
            step_dt=6.5,
            max_iters=4,
        )
        self.assertEqual(nav_rescan, 0)
        self.assertGreaterEqual(len(states_rs), 2)
        self.assertTrue(any("360° 扫描重新锁定左侧海面" in m for m in logs_rs), logs_rs)

        # navigate_return_to_coast 失败返回 None -> 立即 break 退出不死锁
        ret_fail, nav_fail, _, _, logs_fail, _ = self._run_coastal_fishing_scenario(
            coast_fn=lambda i, _s, _t: SimpleNamespace(
                ocean_ratio=0.022, steer_err_x=None, ahead_x=None, has_ahead_coast=False
            ),
            is_beach=False,
            rescan_side=None,
            nav_return_side=None,
            step_dt=4.0,
            max_iters=20,
        )
        self.assertTrue(ret_fail)
        self.assertEqual(nav_fail, 1)
        self.assertTrue(any("返回海岸失败" in m for m in logs_fail), logs_fail)

        # 即使 is_beach=True，持续 >= 18s 且 ocean_ratio=0.045 (< 0.05) 也必须触发自动返海
        _, nav_18s, _, _, _, _ = self._run_coastal_fishing_scenario(
            coast_fn=lambda i, _s, _t: SimpleNamespace(
                ocean_ratio=0.045, steer_err_x=15.0, ahead_x=800.0, has_ahead_coast=True
            ),
            is_beach=True,
            rescan_side=None,
            nav_return_side="left",
            step_dt=5.0,
            max_iters=6,
        )
        self.assertEqual(nav_18s, 1)

        # 吃食物耗时 15s 必须顺延 last_healthy_ocean_at，不得在仅巡逻 6s 时误触发返海
        _, nav_eat, _, _, _, _ = self._run_coastal_fishing_scenario(
            coast_fn=lambda i, _s, _t: SimpleNamespace(
                ocean_ratio=0.035, steer_err_x=15.0, ahead_x=800.0, has_ahead_coast=True
            ),
            is_beach=False,
            rescan_side=None,
            nav_return_side="left",
            step_dt=1.5,
            eat_delay_once=15.0,
            max_iters=4,
        )
        self.assertEqual(nav_eat, 0)

    def test_try_bypass_wooden_pier_reapproach_and_early_stops(self):
        import coastal_patrol as cp

        self.assertEqual(inspect.signature(cp.try_bypass_wooden_pier).parameters["max_fwd_s"].default, 3.5)

        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)
        # 16% 水面带（>= 0.14）但避开中央前方走廊
        side_water_16 = np.zeros((720, 1280), dtype=np.uint8)
        side_water_16[110:600, 1020:1280] = 255  # 260/1280 = 20.3% >= 14%
        # 中央走廊水占比 > 0.12
        corridor_wet = np.zeros((720, 1280), dtype=np.uint8)
        corridor_wet[180:460, 560:720] = 255

        def _env():
            clk = {"t": 100.0}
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

        def _key_dur(events, key):
            d = next(t for op, k, t in events if op == "down" and k == key)
            u = next(t for op, k, t in events if op == "up" and k == key)
            return round(u - d, 3)

        # (a) 正常完整回贴：t_strafe = 2.65s -> max_re_s = min(2.8, 2.65*0.85) = 2.2525s，glide=2.0/1.8
        clk, held, ev, logs, rt, ad = _env()
        st = cp.CoastalBridgeState()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            ok, walking = cp.try_bypass_wooden_pier(
                rt, ad, st, "right",
                is_pier_fn=lambda t: (t < 102.85, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok)
        self.assertFalse(walking)
        self.assertEqual(held, [])
        self.assertEqual([k for op, k, _ in ev if op == "down"], ["S", "A", "W", "D"])
        self.assertAlmostEqual(_key_dur(ev, "W"), 3.5, delta=0.05)
        self.assertAlmostEqual(_key_dur(ev, "D"), min(2.8, 2.65 * 0.85), delta=0.05)
        self.assertAlmostEqual(st.bridge_glide_until - clk["t"], 2.0, delta=0.02)
        self.assertAlmostEqual(st.bridge_glide_lock_until - clk["t"], 1.8, delta=0.02)
        self.assertTrue(any("向海回贴" in ln for ln in logs), logs)

        # (b) 回贴途中遇桥面 -> 首拍 0.18s 立即松键停步
        clk2, held2, ev2, _, rt2, ad2 = _env()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk2["t"])):
            ok2, _ = cp.try_bypass_wooden_pier(
                rt2, ad2, cp.CoastalBridgeState(), "right",
                is_pier_fn=lambda t: (t < 102.85 or t >= 107.10, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok2)
        self.assertEqual(held2, [])
        self.assertLessEqual(_key_dur(ev2, "D"), 0.25)

        # (c) 回贴途中水线 >= 0.14 -> 立即松键停步
        clk3, held3, ev3, _, rt3, ad3 = _env()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk3["t"])):
            ok3, _ = cp.try_bypass_wooden_pier(
                rt3, ad3, cp.CoastalBridgeState(), "right",
                is_pier_fn=lambda t: (t < 102.85, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda t: side_water_16 if t >= 107.10 else empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok3)
        self.assertEqual(held3, [])
        self.assertLessEqual(_key_dur(ev3, "D"), 0.25)

        # (d) 回贴途中前方走廊水占比 > 0.12 -> 立即松键停步（ocean_side="left" 时向海键为 A）
        clk4, held4, ev4, _, rt4, ad4 = _env()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk4["t"])):
            ok4, _ = cp.try_bypass_wooden_pier(
                rt4, ad4, cp.CoastalBridgeState(), "left",
                is_pier_fn=lambda t: (t < 102.85, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda t: corridor_wet if t >= 107.10 else empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok4)
        self.assertEqual(held4, [])
        self.assertIn("A", [k for op, k, _ in ev4 if op == "down"])
        self.assertLessEqual(_key_dur(ev4, "A"), 0.25)

        # (e) t_strafe < 2.2 -> 跳过回贴，保持 2.8 / 2.6 滑行锁
        clk5, held5, ev5, logs5, rt5, ad5 = _env()
        st5 = cp.CoastalBridgeState()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk5["t"])):
            ok5, _ = cp.try_bypass_wooden_pier(
                rt5, ad5, st5, "right",
                min_strafe_s=1.0,
                margin_strafe_s=0.2,
                is_pier_fn=lambda _t: (False, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda *_a: full_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok5)
        self.assertEqual(held5, [])
        self.assertEqual([k for op, k, _ in ev5 if op == "down"], ["S", "A", "W"])
        self.assertAlmostEqual(st5.bridge_glide_until - clk5["t"], 2.8, delta=0.02)
        self.assertAlmostEqual(st5.bridge_glide_lock_until - clk5["t"], 2.6, delta=0.02)
        self.assertFalse(any("向海回贴" in ln for ln in logs5), logs5)

    def test_find_player_name_raw_filters_ui_and_preserves_west_end(self):
        from navigation import map_player_loc as mpl

        map_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = mpl.MapPositionTracker()
        tracker.player_name = "测试星旅"  # 合成占位昵称，不含真实玩家信息

        def _hit(text: str, cx: float, cy: float):
            return SimpleNamespace(text=text, box=(int(cx) - 10, int(cy) - 8, 20, 16))

        no_south = mpl.MapCoastInfo(is_south_coast_visible=False, sea_south_px=0, sand_px=0)
        yes_south = mpl.MapCoastInfo(is_south_coast_visible=True, sea_south_px=30000, sand_px=30000)

        # 未滑出南海岸：拒绝左下 (26,533)、左上 (120,40)、左侧缩放/图例栏 (25,125)，且带坐标 ocr 不触发冗余 find_text
        with mock.patch.object(mpl, "analyze_south_coast_map", return_value=no_south):
            for bad_xy in ((26, 533), (120, 40), (25, 125)):
                ft_calls = {"n": 0}
                rt_bad = SimpleNamespace(
                    ocr=lambda **_kw: [_hit("测试星旅", *bad_xy)],
                    find_text=lambda *_a, **_kw: ft_calls.__setitem__("n", ft_calls["n"] + 1),
                )
                self.assertIsNone(tracker._find_player_name_raw(rt_bad, map_frame), bad_xy)
                self.assertEqual(ft_calls["n"], 0)

            # ocr 同时有误命中 (26,533) 与真昵称 (640,260) -> 跳过误命中返回真昵称
            rt_multi = SimpleNamespace(
                ocr=lambda **_kw: [_hit("测试星旅", 26, 533), _hit("测试星旅", 25, 125), _hit("测试星旅", 640, 260)]
            )
            self.assertEqual(tracker._find_player_name_raw(rt_multi, map_frame), (640.0, 260.0))

            # 无 ocr 方法时兼容回退 find_text，且同样拒绝 (26,533) 与未滑图 (25,125)
            rt_ft_bad = SimpleNamespace(find_text=lambda *_a, **_kw: _hit("测试星旅", 25, 125))
            self.assertIsNone(tracker._find_player_name_raw(rt_ft_bad, map_frame))
            rt_ft_ok = SimpleNamespace(find_text=lambda *_a, **_kw: _hit("测试星旅", 520, 220))
            self.assertEqual(tracker._find_player_name_raw(rt_ft_ok, map_frame), (520.0, 220.0))

            # ocr 返回空列表时兼容回退 find_text
            rt_empty_ocr = SimpleNamespace(
                ocr=lambda **_kw: [],
                find_text=lambda *_a, **_kw: _hit("测试星旅", 510, 230),
            )
            self.assertEqual(tracker._find_player_name_raw(rt_empty_ocr, map_frame), (510.0, 230.0))

        # 滑出南海岸后：仍拒绝左下 (26,533)，但 100% 保留真西尽头 (18,91)/(39,92)/(81,91)
        with mock.patch.object(mpl, "analyze_south_coast_map", return_value=yes_south):
            rt_bl = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", 26, 533)])
            self.assertIsNone(tracker._find_player_name_raw(rt_bl, map_frame))
            for west_xy in ((18, 91), (39, 92), (81, 91)):
                rt_w = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", *west_xy)])
                self.assertEqual(
                    tracker._find_player_name_raw(rt_w, map_frame),
                    (float(west_xy[0]), float(west_xy[1])),
                )

    def test_sunny_bright_ocean_connected_extension_without_snow_or_sand_leak(self):
        import coastal_vision as cvmod

        # 晴天沙滩底色（暖干沙 BGR=[145, 185, 215]）
        img = np.full((720, 1280, 3), (145, 185, 215), dtype=np.uint8)
        # 右侧大片晴天 strict 深海（V=200 >= 145, H=102, S=205, R/B=0.195, B-G=60, 面积=260*340=88,400 >= 40,000）
        img[220:480, 760:1100] = (200, 140, 39)
        # 紧邻上方的天光微泛白亮青蓝外海（H≈100, S≈164, V=205, B-G=52>=35, R/B=73/205=0.356<=0.36）
        img[130:222, 760:1100] = (205, 153, 73)
        # 左下方不连通的同色亮青色块（如内陆蓝屋顶/指示牌）-> 必须不被并入！
        img[420:540, 120:260] = (205, 153, 73)
        # 左侧大片冬季浅蓝白雪地（BGR=[223, 189, 144], S=90, R/B=0.646）-> 必须零误增！
        img[140:380, 80:460] = (223, 189, 144)

        mask = cvmod.segment_open_ocean(img)
        # 1. strict 深海主体完整保留
        self.assertGreater(int(np.count_nonzero(mask[220:480, 760:1100])), 80_000)
        # 2. 紧邻连通的天光微泛白外海被成功补回
        self.assertGreater(int(np.count_nonzero(mask[135:218, 765:1095])), 22_000)
        # 3. 不连通的同色亮青孤立块零污染
        self.assertEqual(int(np.count_nonzero(mask[420:540, 120:260])), 0)
        # 4. 雪地与干沙零污染
        self.assertEqual(int(np.count_nonzero(mask[140:380, 80:460])), 0)
        self.assertEqual(int(np.count_nonzero(mask[520:680, 480:720])), 0)

        # 纯冬季雪地 + 暗墨绿内陆池塘（无 strict >= 40k 深海）：零误增
        snow_pond = np.full((720, 1280, 3), (223, 189, 144), dtype=np.uint8)
        snow_pond[420:660, 40:360] = (70, 65, 19)  # B-G=5 < 12, R/B=0.271
        self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(snow_pond))), 0)

# ==========================================================================
# Section from test_coastal_goal_r2.py
# ==========================================================================
import contextlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
def _m1_import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod
def _m1_make_bypass_env(t0: float = 100.0):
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
        clk, held, ev, logs, rt, ad = _m1_make_bypass_env(100.0)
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
        clk, held, ev, _, rt, ad = _m1_make_bypass_env(100.0)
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
        clk2, held2, ev2, logs2, rt2, ad2 = _m1_make_bypass_env(100.0)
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
        cf_mod = _m1_import_coastal_fishing()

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
        cf_mod = _m1_import_coastal_fishing()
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
        cf_mod = _m1_import_coastal_fishing()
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

# ==========================================================================
# Section from test_coastal_goal_r3.py
# ==========================================================================
import contextlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
def _m2_import_coastal_fishing():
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
        cf_mod = _m2_import_coastal_fishing()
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
        cf_mod = _m2_import_coastal_fishing()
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
        cf_mod = _m2_import_coastal_fishing()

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

# ==========================================================================
# Section from test_coastal_goal_r4.py
# ==========================================================================
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import cv2
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
_DATASET_DIR = Path(r"E:\MaaPetit\debug\mcp_captures\coastal_goal_dataset")
_CALL_IMG_PATH = _DATASET_DIR / "20261206_0604_incoming_call_grass_slope.png"
def _m3_import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod
def _make_synthetic_call_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((720, 1280, 3), (75, 118, 65), dtype=np.uint8)
    # 奶油白胶囊主体 (884, 120, 353, 82)
    img[120:202, 884:1237] = (232, 240, 246)
    # 红色挂断圆钮 (1146, 160), r=19 (BGR: 亮红 H≈6, S≈170, V≈235)
    cv2.circle(img, (1146, 160), 19, (78, 95, 235), -1)
    cv2.line(img, (1138, 160), (1154, 160), (250, 250, 250), 3)
    # 绿色接听圆钮 (1203, 159), r=19 (BGR: 翠绿 H≈39, S≈175, V≈178)
    cv2.circle(img, (1203, 159), 19, (56, 178, 140), -1)
    cv2.line(img, (1196, 159), (1210, 159), (250, 250, 250), 3)
    if (w, h) != (1280, 720):
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img
def _make_job(ok: bool = True, err: Exception | None = None):
    def _wait():
        if err is not None:
            raise err
        return SimpleNamespace(succeeded=ok)
    return SimpleNamespace(wait=_wait)
class TestCoastalGoalRound4(unittest.TestCase):
    def test_r4_1_runtime_click_hold_alt_foreground_and_finally_release(self):
        from daily.runtime import Runtime

        def _make_rt(events: list, *, click_err: Exception | None = None, with_key_api: bool = True, custom_vk: int | None = None):
            rt = Runtime.__new__(Runtime)
            rt.allow_background = False
            rt._foreground_guard = lambda **_kw: None
            rt._use_background_input = lambda: False
            rt.sleep = lambda s: events.append(("sleep", round(float(s), 3)))
            if custom_vk is not None:
                rt.game_keys = SimpleNamespace(get=lambda k: SimpleNamespace(kind="key", code=custom_vk) if k == "cursor" else None)
            else:
                rt.game_keys = None
            ctrl_ns = dict(
                post_click=lambda x, y: (events.append(("click", x, y)) or _make_job(True, click_err)),
            )
            if with_key_api:
                ctrl_ns["post_key_down"] = lambda vk: (events.append(("key_down", vk)) or _make_job(True))
                ctrl_ns["post_key_up"] = lambda vk: (events.append(("key_up", vk)) or _make_job(True))
            rt.controller = SimpleNamespace(**ctrl_ns)
            return rt

        # 1. 前台 hold_alt=True 默认 VK_MENU(18): down -> sleep(0.08) -> click -> sleep(0.03) -> up -> post_delay
        ev1: list = []
        rt1 = _make_rt(ev1)
        self.assertTrue(rt1.click(1146, 159, post_delay=0.45, hold_alt=True))
        self.assertEqual(
            ev1,
            [
                ("key_down", 18),
                ("sleep", 0.08),
                ("click", 1146, 159),
                ("sleep", 0.03),
                ("key_up", 18),
                ("sleep", 0.45),
            ],
        )

        # 2. 自定义 cursor 键码（如 0xA4 = 164）
        ev2: list = []
        rt2 = _make_rt(ev2, custom_vk=0xA4)
        self.assertTrue(rt2.click(1146, 159, post_delay=0.0, hold_alt=True))
        self.assertEqual(ev2[0], ("key_down", 0xA4))
        self.assertEqual(ev2[-1], ("key_up", 0xA4))

        # 3. post_click 异常时 finally 必须释放 Alt（零粘键）
        ev3: list = []
        rt3 = _make_rt(ev3, click_err=RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            rt3.click(1146, 159, post_delay=0.45, hold_alt=True)
        self.assertEqual(ev3[0], ("key_down", 18))
        self.assertEqual(ev3[-1], ("key_up", 18))

        # 4. hold_alt=False 不按 Alt；无 post_key_down 的旧 mock 平滑退回 post_click
        ev4: list = []
        self.assertTrue(_make_rt(ev4).click(640, 645, post_delay=0.0, hold_alt=False))
        self.assertEqual(ev4, [("click", 640, 645)])
        ev5: list = []
        self.assertTrue(_make_rt(ev5, with_key_api=False).click(1146, 159, post_delay=0.0, hold_alt=True))
        self.assertEqual(ev5, [("click", 1146, 159)])

    def test_r4_2_detect_incoming_call_popup_synthetic_and_live_dataset(self):
        import fishing_vision as fv
        import river_vision as rv

        # 合成 720p & 1080p 均返回归一化 1280x720 挂断钮中心
        for w, h in ((1280, 720), (1920, 1080)):
            syn = _make_synthetic_call_frame(w, h)
            xy = fv.detect_incoming_call_popup(syn)
            self.assertIsNotNone(xy, f"missed synthetic incoming call at {w}x{h}")
            self.assertLessEqual(abs(xy[0] - 1146), 3)
            self.assertLessEqual(abs(xy[1] - 160), 3)

        # 负样本：缺奶油底 / 缺绿钮 / 空白帧 / 极小帧
        no_cream = _make_synthetic_call_frame()
        no_cream[120:202, 884:1120] = (50, 60, 40)
        self.assertIsNone(fv.detect_incoming_call_popup(no_cream))

        no_green = _make_synthetic_call_frame()
        no_green[134:186, 1178:1230] = (232, 240, 246)
        self.assertIsNone(fv.detect_incoming_call_popup(no_green))

        self.assertIsNone(fv.detect_incoming_call_popup(None))
        self.assertIsNone(fv.detect_incoming_call_popup(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(fv.detect_incoming_call_popup(np.zeros((60, 80, 3), dtype=np.uint8)))

        # 实拍验证（若本机样本目录存在）
        if _CALL_IMG_PATH.is_file():
            call_bgr = cv2.imdecode(np.fromfile(str(_CALL_IMG_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
            live_xy = fv.detect_incoming_call_popup(call_bgr)
            self.assertIsNotNone(live_xy, "failed to detect live incoming call popup")
            self.assertLessEqual(abs(live_xy[0] - 1146), 4, live_xy)
            self.assertLessEqual(abs(live_xy[1] - 160), 4, live_xy)
            self.assertFalse(bool(rv.is_coastal_beach_scene(call_bgr)))

            # 同目录其余全部归档图 + 19 张回归矩阵图必须 0 误报
            checked_neg = 0
            for p in sorted(list(_DATASET_DIR.glob("*.png")) + list(_DATASET_DIR.glob("*.jpg"))):
                if p.name == _CALL_IMG_PATH.name:
                    continue
                im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNone(fv.detect_incoming_call_popup(im), f"false positive on {p.name}")
                checked_neg += 1
            cap_root = _DATASET_DIR.parent
            for tok in (
                "s10c_cp2", "s10e_cp2", "s9_cp6_river", "s9_cp7", "winter_river_diag",
                "r5_cp5", "r6_s1_cp1", "r6_s1_cp2", "r5_cp4", "185000", "192734",
                "180825", "175953", "s10_cp2", "s10_cp3", "s10c_cp1",
            ):
                matches = sorted(cap_root.glob(f"*{tok}*.png"))
                if matches:
                    im = cv2.imdecode(np.fromfile(str(matches[-1]), dtype=np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNone(fv.detect_incoming_call_popup(im), f"false positive on {matches[-1].name}")
                    checked_neg += 1
            self.assertGreaterEqual(checked_neg, 5)

    def test_r4_2_ensure_fishing_rod_equipped_clears_call_and_reward_overlay(self):
        import fishing_vision as fv

        clean_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        call_frame = _make_synthetic_call_frame()

        # (a) 启动时先挂断右上角「友邻来电」（hold_alt=True）并恢复持竿
        clicks_a: list[tuple] = []
        state_a = {"cap": 0}
        rt_a = SimpleNamespace(
            stopped=False,
            capture=lambda: (state_a.__setitem__("cap", state_a["cap"] + 1) or clean_frame),
            click=lambda x, y, post_delay=0.45, hold_alt=False: (clicks_a.append((x, y, post_delay, hold_alt)) or True),
            find_text=lambda *_a, **_kw: None,
            log=lambda *_a, **_kw: None,
        )
        vis_a = SimpleNamespace(
            rod_action_ready=True,
            is_fishing_rod_equipped=lambda f: f is clean_frame,
        )
        self.assertTrue(fv.ensure_fishing_rod_equipped(rt_a, SimpleNamespace(), vis_a, frame=call_frame))
        self.assertEqual(len(clicks_a), 1)
        self.assertLessEqual(abs(clicks_a[0][0] - 1146), 3)
        self.assertLessEqual(abs(clicks_a[0][1] - 160), 3)
        self.assertTrue(clicks_a[0][3], "incoming call dismiss must use hold_alt=True")

        # (b) 启动时连点 2 层「获得物品 / 点击屏幕继续」奖励结算遮罩并恢复持竿
        clicks_b: list[tuple] = []
        state_b = {"layer": 2}
        rt_b = SimpleNamespace(
            stopped=False,
            capture=lambda: clean_frame,
            click=lambda x, y, post_delay=0.45, hold_alt=False: (
                clicks_b.append((x, y, post_delay, hold_alt)),
                state_b.__setitem__("layer", state_b["layer"] - 1),
                True,
            )[-1],
            find_text=lambda kws, roi=None, frame=None: (
                SimpleNamespace(text="点击屏幕继续") if state_b["layer"] > 0 and "点击屏幕继续" in kws else None
            ),
            log=lambda *_a, **_kw: None,
        )
        vis_b = SimpleNamespace(
            rod_action_ready=True,
            is_fishing_rod_equipped=lambda _f: state_b["layer"] <= 0,
        )
        self.assertTrue(fv.ensure_fishing_rod_equipped(rt_b, SimpleNamespace(), vis_b, frame=clean_frame))
        self.assertEqual(clicks_b, [(640, 645, 0.55, False), (640, 645, 0.55, False)])

    def test_r4_3_patrol_hangs_up_call_and_caps_inplace_steer_at_6(self):
        cf_mod = _m3_import_coastal_fishing()
        call_frame = _make_synthetic_call_frame()
        clean_frame = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255

        # (a) 巡逻中每 1.5s 检测到来电 -> 停步释放 W + hold_alt=True 点击挂断 + 补压俯角
        clk = {"t": 100.0}
        cap_n = {"n": 0}
        held: list[str] = []
        w_ups = {"n": 0}
        clicks: list[tuple] = []
        pitch_calls: list[int] = []
        logs: list[str] = []
        call_active = {"on": False}

        class _AD:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): held.clear()
            def _down(self, k):
                if k not in held:
                    held.append(k)
            def _up(self, k):
                if k in held:
                    held.remove(k)
                if k == "W":
                    w_ups["n"] += 1
            def wait(self, s, **_kw): clk["t"] += float(s)

        ad = _AD()

        class _RT:
            stopped = False
            controller = object()
            def _foreground_input(self): return ad
            def capture(self):
                cap_n["n"] += 1
                return call_frame if call_active["on"] else clean_frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def click(self, x, y, post_delay=0.45, hold_alt=False):
                clicks.append((x, y, hold_alt))
                call_active["on"] = False
                return True
            def log(self, m, **_kw): logs.append(str(m))

        rt = _RT()
        patrol_on = {"on": False}
        loop_i = {"n": 0}

        def _ac_call(_f, _s, **_kw):
            if patrol_on["on"]:
                loop_i["n"] += 1
                if loop_i["n"] == 1:
                    clk["t"] += 2.0
                    call_active["on"] = True  # 第 1 帧开始 walking=True，第 2 帧弹出来电
            return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

        act = cf_mod.CoastalFishingAction()
        argv = SimpleNamespace(
            node_name="test_r4_call",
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
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False))),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac_call),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(
                    act,
                    "_pitch_to_top_down",
                    side_effect=lambda _r, _a, steps=3, **_kw: (
                        pitch_calls.append(steps),
                        setattr(rt, "stopped", True) if steps == 2 else None,
                    ),
                ),
            ):
                stack.enter_context(p_ctx)
            act.run(object(), argv)

        self.assertEqual(len(clicks), 1)
        self.assertTrue(clicks[0][2])
        self.assertGreaterEqual(w_ups["n"], 1, "must release W before clicking hangup")
        self.assertIn(2, pitch_calls, "must re-pitch 2 steps after hangup")
        self.assertTrue(any("友邻来电" in m for m in logs), logs)

        # (b) abs(err_x) = 298 > 215 连续 6 拍 continue 后，第 7 拍必须按下 W 落入行走与卡阻检测
        clk2 = {"t": 100.0}
        patrol_on2 = {"on": False}
        steer_tick = {"n": 0}
        w_down_at: list[int] = []

        class _AD2:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): pass
            def _down(self, k):
                if k == "W":
                    w_down_at.append(steer_tick["n"])
                    rt2.stopped = True
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk2["t"] += float(s)

        class _RT2:
            stopped = False
            controller = object()
            def _foreground_input(self): return _AD2()
            def capture(self): return clean_frame
            def sleep(self, s): clk2["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        rt2 = _RT2()
        act2 = cf_mod.CoastalFishingAction()
        def _ac_steer(_f, _s, **_kw):
            if not patrol_on2["on"]:
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)
            steer_tick["n"] += 1
            if steer_tick["n"] > 10:
                rt2.stopped = True
            return SimpleNamespace(ocean_ratio=0.10, steer_err_x=-298.0, ahead_x=202.0, has_ahead_coast=True)

        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(cf_mod, "Runtime", return_value=rt2),
                mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on2.__setitem__("on", True) and False))),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                mock.patch.object(cf_mod, "detect_ocean_side", return_value="left"),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac_steer),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk2["t"])),
                mock.patch.object(act2, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
            ):
                stack.enter_context(p_ctx)
            act2.run(object(), argv)

        self.assertEqual(w_down_at, [7], f"expected W down immediately on 7th tick after 6 in-place steers, got {w_down_at}")

    def test_r4_3_grass_slope_skips_rescan_and_22s_zero_walk_watchdog(self):
        cf_mod = _m3_import_coastal_fishing()
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255

        if _CALL_IMG_PATH.is_file():
            slope_frame = cv2.imdecode(np.fromfile(str(_CALL_IMG_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
            # 抹除右上角来电胶囊，专注验证草坡高地返海守卫与跳过 360° 扫海
            slope_frame[115:208, 830:1245] = (75, 118, 65)
            use_real_beach_fn = True
        else:
            slope_frame = np.full((720, 1280, 3), (75, 118, 65), dtype=np.uint8)
            use_real_beach_fn = False

        def _run_watchdog_case(*, coast_ratio: float, err_x: float | None, step_dt: float, beach_override: bool | None, big_land: bool = False, max_ticks: int = 10):
            clk = {"t": 100.0}
            patrol_on = {"on": False}
            det_calls_in_patrol = {"n": 0}
            nav_calls = {"n": 0}
            ticks = {"n": 0}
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
                def capture(self): return slope_frame
                def sleep(self, s): clk["t"] += float(s)
                def find_text(self, *_a, **_kw): return None
                def click(self, *_a, **_kw): return True
                def log(self, m, **_kw): logs.append(str(m))

            rt = _RT()
            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r4_wd",
                custom_action_name="maapetit.coastal_fishing",
                custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": False}),
            )

            def _det_side(_f, ocean_mask=None):
                if patrol_on["on"]:
                    det_calls_in_patrol["n"] += 1
                return "left"

            def _ac(_f, _s, **_kw):
                if not patrol_on["on"]:
                    return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)
                ticks["n"] += 1
                if ticks["n"] > max_ticks:
                    rt.stopped = True
                clk["t"] += step_dt
                return SimpleNamespace(ocean_ratio=coast_ratio, steer_err_x=err_x, ahead_x=202.0, has_ahead_coast=True)

            def _nav(*_a, **_kw):
                nav_calls["n"] += 1
                rt.stopped = True
                return "right"

            big_lm = np.zeros((720, 1280), dtype=np.uint8)
            big_lm[200:650, 200:750] = 255  # 247,500 >= 180,000
            empty_sm = np.zeros((720, 1280), dtype=np.uint8)

            patches = [
                mock.patch.object(cf_mod, "Runtime", return_value=rt),
                mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
                mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False))),
                mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
                mock.patch.object(cf_mod, "detect_ocean_side", side_effect=_det_side),
                mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
                mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac),
                mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_nav),
                mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                mock.patch.object(act, "_turn_around", side_effect=lambda _r, _a, s, **_kw: "right"),
            ]
            if beach_override is not None:
                patches.append(mock.patch("river_vision.is_coastal_beach_scene", return_value=beach_override))
            if big_land:
                patches.append(mock.patch.object(cf_mod, "segment_inland_edge_mask", return_value=big_lm))
                patches.append(mock.patch.object(cf_mod, "segment_dry_sand_mask", return_value=empty_sm))

            with contextlib.ExitStack() as stack:
                for p_ctx in patches:
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return nav_calls["n"], det_calls_in_patrol["n"], logs

        # (a) 0604 草坡高地：ocean_ratio=0.0998, err_x=-298.0 -> 不刷新 last_healthy_ocean_at，14s+ 直接返海且跳过原地 360° 扫海
        nav_a, det_a, _ = _run_watchdog_case(
            coast_ratio=0.0998,
            err_x=-298.0,
            step_dt=4.0,
            beach_override=None if use_real_beach_fn else False,
            max_ticks=6,
        )
        self.assertEqual(nav_a, 1)
        self.assertEqual(det_a, 0, "grass slope must skip in-place _scan_ocean_side_360")

        # (b) is_beach=True 但大草坡无沙滩（lm>=180k, sm<35k）兜底 -> 同样直接返海且跳过原地 360° 扫海
        nav_b, det_b, _ = _run_watchdog_case(
            coast_ratio=0.11,
            err_x=-260.0,
            step_dt=4.0,
            beach_override=True,
            big_land=True,
            max_ticks=6,
        )
        self.assertEqual(nav_b, 1)
        self.assertEqual(det_b, 0)

        # (c) 22s 全局零有效行走看门狗：即使 ocean_ratio=0.25 且 is_beach=True，22s 内 walk_delta < 2.0s 直接返海
        nav_c, det_c, logs_c = _run_watchdog_case(
            coast_ratio=0.25,
            err_x=-298.0,
            step_dt=5.0,  # 5 拍 = 25s，均在 6 拍原地转向内 -> walk_time == 0.0 < 2.0s！
            beach_override=True,
            max_ticks=6,
        )
        self.assertEqual(nav_c, 1)
        self.assertEqual(det_c, 0, "22s zero-walk watchdog must skip in-place _scan_ocean_side_360")
        self.assertTrue(any("连续 22s 零有效行走" in m for m in logs_c), logs_c)

# ==========================================================================
# Section from test_coastal_goal_r5.py
# ==========================================================================
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import cv2
import numpy as np
from _support import ROOT, ensure_runtime_stubs
ensure_runtime_stubs()
_m4_CAP_DIR = Path(r"E:\MaaPetit\debug\mcp_captures")
_m4_DS_DIR = _m4_CAP_DIR / "coastal_goal_dataset"
def _m4_import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod
def _m4_load_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
class TestCoastalGoalRound5(unittest.TestCase):
    def test_r5_1_warm_dawn_cyan_ocean_extension_and_beach_scene(self):
        import coastal_vision as cvmod
        import river_vision as rv

        # 合成 1280x720：暖光上下文 (R-B>=18, R>=70) 占 >25%，右侧青绿海面 H≈89, S≈175, V≈120, B-G=-4, R/B<=0.40, R/G<=0.38
        warm_img = np.full((720, 1280, 3), (85, 130, 165), dtype=np.uint8)  # 暖沙滩 R-B=80, R=165
        # BGR=(116, 120, 36): H≈89, S=179, V=120, B-G=-4>=-12, R/B=0.31<=0.40, R/G=0.30<=0.38
        warm_img[160:460, 760:1140] = (116, 120, 36)
        warm_mask = cvmod.segment_open_ocean(warm_img)
        self.assertGreater(int(np.count_nonzero(warm_mask[160:460, 760:1140])), 90_000)

        # 相同青绿块在冷暗无暖光上下文（warm_ctx < 0.10）下不被误增
        cold_img = np.full((720, 1280, 3), (60, 58, 52), dtype=np.uint8)
        cold_img[160:460, 760:1140] = (116, 120, 36)
        self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(cold_img))), 0)

        # 实拍样本核验（若存在）
        dawn_p = _m4_DS_DIR / "20261206_0626_dawn_cyan_beach_right_ocean.png"
        if dawn_p.is_file():
            dawn_bgr = _m4_load_bgr(dawn_p)
            dawn_oc = cvmod.segment_open_ocean(dawn_bgr)
            self.assertGreaterEqual(int(np.count_nonzero(dawn_oc)), 300_000)
            self.assertTrue(bool(rv.is_coastal_beach_scene(dawn_bgr)))
            self.assertEqual(int(np.count_nonzero(rv.segment_river_water(dawn_bgr))), 0)

        p0650 = _m4_CAP_DIR / "20261206-065014-148_water_inspect.png"
        if p0650.is_file():
            bgr0650 = _m4_load_bgr(p0650)
            self.assertGreaterEqual(int(np.count_nonzero(cvmod.segment_open_ocean(bgr0650))), 89_000)

        for name, check_zero_oc in (
            ("20261206-003516-073_s10c_cp2.png", True),
            ("20261206-010340-910_s10e_cp2.png", False),
        ):
            p = _m4_CAP_DIR / name
            if p.is_file():
                im = _m4_load_bgr(p)
                self.assertFalse(bool(rv.is_coastal_beach_scene(im)), name)
                if check_zero_oc:
                    self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(im))), 0, name)
        slope_p = _m4_DS_DIR / "20261206_0604_incoming_call_grass_slope.png"
        if slope_p.is_file():
            self.assertFalse(bool(rv.is_coastal_beach_scene(_m4_load_bgr(slope_p))))

    def test_r5_2_warm_wooden_dock_pier_detection(self):
        import coastal_vision as cvmod

        # 合成暖光金褐木板平行缝（H≈20, S≈132, V≈148，8 条平行横木缝覆盖中上区域）
        syn_dock = np.full((720, 1280, 3), (72, 122, 148), dtype=np.uint8)
        for y in range(190, 410, 26):
            cv2.line(syn_dock, (280, y), (980, y), (38, 70, 92), 2)
        hit_syn, _ = cvmod.detect_pier_ramp_or_dock(syn_dock)
        self.assertTrue(hit_syn, "expected warm golden-brown plank dock to be detected")

        # 实拍木码头正样本
        for p in (
            _m4_DS_DIR / "20261206_0642_warm_dawn_aisashani_wooden_dock.png",
            _m4_DS_DIR / "20261206_0546_late_afternoon_cyan_ocean.png",
            _m4_CAP_DIR / "20261206-065014-148_water_inspect.png",
        ):
            if p.is_file():
                ok_p, sc_p = cvmod.detect_pier_ramp_or_dock(_m4_load_bgr(p))
                self.assertTrue(ok_p, f"missed pier/dock on {p.name} (score={sc_p})")

        # 实拍非木码头负样本必须 False
        for p in (
            _m4_CAP_DIR / "20261206-003516-073_s10c_cp2.png",
            _m4_DS_DIR / "20261206_0604_incoming_call_grass_slope.png",
            _m4_DS_DIR / "20261206_0436_sunny_day_right_ocean.png",
            _m4_DS_DIR / "20261206_0626_dawn_cyan_beach_right_ocean.png",
            _m4_CAP_DIR / "20261205-210658-040_r6_s1_cp1.png",
        ):
            if p.is_file():
                ok_n, sc_n = cvmod.detect_pier_ramp_or_dock(_m4_load_bgr(p))
                self.assertFalse(ok_n, f"false pier hit on {p.name} (score={sc_n})")

    def test_r5_3_navigate_return_to_coast_exits_wooden_dock_to_east_beach(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod
        import jump_vision as jv

        def _make_mask(*, behind: bool, ahead: bool) -> np.ndarray:
            m = np.zeros((720, 1280), dtype=np.uint8)
            if behind:
                m[440:720, :] = 255
            if ahead:
                m[80:340, 340:940] = 255
            return m

        valid_frame = np.full((720, 1280, 3), (120, 120, 120), dtype=np.uint8)

        def _run_nav(*, on_dock_flag: bool, scan_returns: list[str | None], flat_masks: bool = False):
            clk = {"t": 500.0}
            cam_dxs: list[int] = []
            held: list[str] = []
            fwd_segments: list[float] = []
            cur_fwd_acc = {"s": 0.0}
            jumps = {"n": 0}
            scan_calls = {"n": 0}
            pitch_calls = {"n": 0}
            yaw_idx = {"i": 0}

            class _AD:
                bindings = {"forward": "W", "jump": "SPACE"}
                def release(self): held.clear()
                def _down(self, k):
                    held.append(k)
                    if k == "W":
                        cur_fwd_acc["s"] = 0.0
                    elif k == "SPACE":
                        jumps["n"] += 1
                def _up(self, k):
                    if k in held:
                        held.remove(k)
                    if k == "W":
                        fwd_segments.append(round(cur_fwd_acc["s"], 2))
                def wait(self, s, **_kw):
                    clk["t"] += float(s)
                    if "W" in held:
                        cur_fwd_acc["s"] += float(s)

            class _RT:
                stopped = False
                controller = object()
                def capture(self):
                    return valid_frame
                def sleep(self, s):
                    clk["t"] += float(s)
                def log(self, *_a, **_kw): pass
                def press_key(self, *_a, **_kw): pass

            def _rel_cam(_c, dx, dy):
                if dy == 0:
                    cam_dxs.append(int(dx))
                    if dx == 400:
                        yaw_idx["i"] += 1

            def _seg_shore(_f):
                if flat_masks:
                    return np.zeros((720, 1280), dtype=np.uint8)
                # idx=2 身后全是海、正前方无水（北向上岸斜坡），其余朝向前方有水
                if yaw_idx["i"] == 2:
                    return _make_mask(behind=True, ahead=False)
                return _make_mask(behind=False, ahead=True)

            def _scan():
                i = scan_calls["n"]
                scan_calls["n"] += 1
                return scan_returns[i] if i < len(scan_returns) else scan_returns[-1]

            class _FakeNav:
                def __init__(self, _rt): pass
                def navigate_to(self, *_a, **_kw): return True

            with (
                mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True),
                mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
                mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(on_dock_flag, 0.9 if on_dock_flag else 0.0)),
                mock.patch.object(cvmod, "segment_coastal_shore_water", side_effect=_seg_shore),
                mock.patch.object(jv, "has_jump_prompt", side_effect=lambda _f: True),
                mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(cp.wall_time, "sleep", side_effect=lambda _s: None),
            ):
                side = cp.navigate_return_to_coast(
                    _RT(),
                    _AD(),
                    label="测试海钓",
                    pitch_down_fn=lambda: pitch_calls.__setitem__("n", pitch_calls["n"] + 1),
                    scan_ocean_fn=_scan,
                    relative_camera_fn=_rel_cam,
                )
            return side, cam_dxs, fwd_segments, jumps["n"], scan_calls["n"], pitch_calls["n"], held

        # (a) on_dock=True：跳过首次扫海，8 步（7×+400）选 idx=2 -> 回调 5×-400 -> W 3.8s -> 2×+340 -> W 2.2s -> 压俯角复扫
        side_a, dxs_a, segs_a, jmp_a, scans_a, pitches_a, held_a = _run_nav(
            on_dock_flag=True, scan_returns=["right"]
        )
        self.assertEqual(side_a, "right")
        self.assertEqual(held_a, [])
        self.assertEqual(scans_a, 1)
        self.assertEqual(pitches_a, 2)
        self.assertEqual(dxs_a, [400] * 7 + [-400] * 5 + [340, 340])
        self.assertEqual(segs_a, [3.8, 2.2])
        self.assertGreaterEqual(jmp_a, 2)

        # (b) on_dock=False 但初次扫海 None -> 同样走下桥入滩后二次扫海返回 "right"
        side_b, dxs_b, segs_b, _, scans_b, pitches_b, held_b = _run_nav(
            on_dock_flag=False, scan_returns=[None, "right"]
        )
        self.assertEqual(side_b, "right")
        self.assertEqual(held_b, [])
        self.assertEqual(scans_b, 2)
        self.assertEqual(pitches_b, 2)
        self.assertEqual(dxs_b, [400] * 7 + [-400] * 5 + [340, 340])
        self.assertEqual(segs_b, [3.8, 2.2])

        # (c) 全帧无水体差异（纯假帧）-> 回退 +320 后仍完成 3.8s + 2×340 + 2.2s
        side_c, dxs_c, segs_c, _, _, _, held_c = _run_nav(
            on_dock_flag=False, scan_returns=[None, "right"], flat_masks=True
        )
        self.assertEqual(side_c, "right")
        self.assertEqual(held_c, [])
        self.assertEqual(dxs_c, [400] * 7 + [320, 340, 340])
        self.assertEqual(segs_c, [3.8, 2.2])

    def test_r5_4_map_player_loc_blocks_left_toolbar_and_eval_script_precision(self):
        from navigation import map_player_loc as mpl

        map_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker = mpl.MapPositionTracker()
        tracker.player_name = "测试星旅"  # 合成占位昵称，不含真实玩家信息

        def _hit(text: str, cx: float, cy: float):
            return SimpleNamespace(text=text, box=(int(cx) - 10, int(cy) - 8, 20, 16))

        ci_yes = mpl.MapCoastInfo(is_south_coast_visible=True, sea_south_px=90000, sand_px=90000, x_west=72, x_east=1216)
        ci_no = mpl.MapCoastInfo(is_south_coast_visible=False, sea_south_px=0, sand_px=0)

        # south_visible=True 与 False 下均拦截左侧固定按钮栏 (26,145)/(25,125)/(57,112) 与左下 (26,533)
        for ci in (ci_yes, ci_no):
            with mock.patch.object(mpl, "analyze_south_coast_map", return_value=ci):
                for bad_xy in ((26, 145), (25, 125), (57, 112), (26, 533)):
                    rt_b = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", *bad_xy)])
                    self.assertIsNone(tracker._find_player_name_raw(rt_b, map_frame), (ci.is_south_coast_visible, bad_xy))
                # _discover_player_name_on_map 同步屏蔽左侧固定栏 (26,145)/(25,125)
                rt_disc_bad = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", 26, 145), _hit("测试星旅", 25, 125)])
                self.assertIsNone(tracker._discover_player_name_on_map(rt_disc_bad, map_frame, coast_info=ci, arrow_xy=None))

        # south_visible=True 保留真西尽头 (18,91)/(39,92)/(81,91)；south_visible=False 拦截 (39,92)
        with mock.patch.object(mpl, "analyze_south_coast_map", return_value=ci_yes):
            for ok_xy in ((18, 91), (39, 92), (81, 91)):
                rt_ok = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", *ok_xy)])
                self.assertEqual(tracker._find_player_name_raw(rt_ok, map_frame), (float(ok_xy[0]), float(ok_xy[1])))
            rt_disc_ok = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", 81, 91)])
            self.assertEqual(
                tracker._discover_player_name_on_map(rt_disc_ok, map_frame, coast_info=ci_yes, arrow_xy=None),
                ("测试星旅", (81.0, 91.0)),
            )
        with mock.patch.object(mpl, "analyze_south_coast_map", return_value=ci_no):
            rt_w_no = SimpleNamespace(ocr=lambda **_kw: [_hit("测试星旅", 39, 92)])
            self.assertIsNone(tracker._find_player_name_raw(rt_w_no, map_frame))

        # eval_coastal_goal.py anomalous_map_coords 区分 (26,145) 异常与 (39,92) 真西尽头
        eval_path = ROOT / ".build/goal-tools/eval_coastal_goal.py"
        if eval_path.is_file():
            spec = importlib.util.spec_from_file_location("eval_coastal_goal_mod", eval_path)
            eval_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(eval_mod)
            with tempfile.TemporaryDirectory() as td:
                log_p = Path(td) / "20261206-99999.log"
                log_p.write_text(
                    "[2026-12-06 06:30:00] INFO M 地图OCR定位 (39, 92)px\n"
                    "[2026-12-06 06:31:00] INFO M 地图OCR定位 (26, 145)px\n"
                    "[2026-12-06 06:32:00] INFO M 地图OCR定位 (26, 533)px\n",
                    encoding="utf-8",
                )
                with mock.patch.object(eval_mod, "MSG_DIR", Path(td)):
                    summary = eval_mod.analyze_pid_log(99999)
                self.assertEqual(summary["anomalous_map_coords"], [(26, 145), (26, 533)])

    def test_r5_5_coast_end_topology_correction_and_turn_around_self_heal(self):
        cf_mod = _m4_import_coastal_fishing()
        from navigation import map_player_loc as mpl

        def _run_end_case(*, initial_side: str, near_west: bool, near_east: bool, map_xy: tuple[float, float]):
            clk = {"t": 600.0}
            dummy = np.full((720, 1280, 3), (180, 180, 180), dtype=np.uint8)
            init_oc = np.zeros((720, 1280), dtype=np.uint8)
            init_oc[150:500, 750:1150] = 255
            patrol_on = {"on": False}
            obs_calls = {"n": 0}
            turn_args: list[str] = []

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
                def capture(self): return dummy
                def sleep(self, s): clk["t"] += float(s)
                def find_text(self, *_a, **_kw): return None
                def log(self, *_a, **_kw): pass

            rt = _RT()
            ci = mpl.MapCoastInfo(
                is_south_coast_visible=True,
                sea_south_px=120000,
                sand_px=95000,
                x_west=72,
                x_east=1216,
                dx_west=map_xy[0] - 72.0,
                dx_east=1216.0 - map_xy[0],
                near_west_end=near_west,
                near_east_end=near_east,
                is_near_pier=False,
            )
            trk = SimpleNamespace(
                check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False),
                last_probe_at=-1e9,
                disabled_until=0.0,
                disabled_star_sea=False,
                visited_west_end=near_west,
                visited_east_end=near_east,
                last_coast_info=ci,
            )

            def _ac(_f, _s, **_kw):
                if patrol_on["on"]:
                    clk["t"] += 0.45
                return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

            def _probe(_r, _a, tracker, *_args, force_turnaround=False, **_kw):
                tracker.last_probe_at = clk["t"]
                return (force_turnaround, map_xy)

            def _turn(_r, _a, from_side, **_kw):
                turn_args.append(from_side)
                rt.stopped = True
                return "right" if from_side == "left" else "left"

            act = cf_mod.CoastalFishingAction()
            argv = SimpleNamespace(
                node_name="test_r5_topo",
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
                    mock.patch.object(cf_mod, "detect_ocean_side", return_value=initial_side),
                    mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
                    mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
                    mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
                    mock.patch.object(cf_mod, "coastal_scene_motion", return_value=0.2),  # 触发 stall_ticks>=5
                    mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                    mock.patch.object(cf_mod, "update_progress_anchor", return_value=(False, False)),
                    mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac),
                    mock.patch.object(cf_mod, "probe_map_stall_decision", side_effect=_probe),
                    mock.patch.object(cf_mod, "handle_turnaround_ping_pong", return_value=False),
                    mock.patch.object(cf_mod, "try_bypass_coastal_obstacle", side_effect=lambda *_a, **_kw: (obs_calls.__setitem__("n", obs_calls["n"] + 1) or (True, False))),
                    mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
                    mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                    mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
                    mock.patch.object(act, "_turn_around", side_effect=_turn),
                ):
                    stack.enter_context(p_ctx)
                act.run(object(), argv)
            return obs_calls["n"], turn_args

        # (a) 西尽头 (80,280) 即使 ocean_side 错乱为 "right" -> 跳过一阶平移，传入 _turn_around("left") 翻成 "right" 东行
        obs_w, args_w = _run_end_case(initial_side="right", near_west=True, near_east=False, map_xy=(80.0, 280.0))
        self.assertEqual(obs_w, 0)
        self.assertEqual(args_w, ["left"])

        # (b) 东尽头 (1160,220) 即使 ocean_side 错乱为 "left" -> 跳过一阶平移，传入 _turn_around("right") 翻成 "left" 西行
        obs_e, args_e = _run_end_case(initial_side="left", near_west=False, near_east=True, map_xy=(1160.0, 220.0))
        self.assertEqual(obs_e, 0)
        self.assertEqual(args_e, ["right"])

        # (c) _turn_around 转满 10 步未对齐 -> 按真实画面 detect_ocean_side 自愈纠正
        act_t = cf_mod.CoastalFishingAction()
        valid_f = np.full((720, 1280, 3), (120, 120, 120), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        t_logs: list[str] = []
        rt_t = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: valid_f,
            sleep=lambda _s: None,
            log=lambda m, **_kw: t_logs.append(str(m)),
        )
        ad_t = SimpleNamespace(
            bindings={"backward": "S"},
            release=lambda: None,
            _down=lambda _k: None,
            _up=lambda _k: None,
            wait=lambda _s, **_kw: None,
        )
        with (
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=empty_oc),
            mock.patch.object(
                cf_mod,
                "analyze_coastline",
                return_value=SimpleNamespace(has_ahead_coast=False, steer_err_x=None),
            ),
            mock.patch.object(cf_mod, "detect_ocean_side", return_value="left"),
            mock.patch.object(act_t, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
        ):
            # old="left" 默认翻转 "right"，但 10 步未对齐且实测海面仍在 "left" -> 自愈返回 "left"
            healed = act_t._turn_around(rt_t, ad_t, "left", desired_offset_px=165.0)
        self.assertEqual(healed, "left")
        self.assertTrue(any("自愈纠正为左侧" in m for m in t_logs), t_logs)

        # 若在第 5 步已精确对齐（aligned=True），不触发自愈覆盖
        step_cnt = {"n": 0}
        def _ac_align(*_a, **_kw):
            step_cnt["n"] += 1
            if step_cnt["n"] == 2:  # step=5
                return SimpleNamespace(has_ahead_coast=True, steer_err_x=20.0)
            return SimpleNamespace(has_ahead_coast=False, steer_err_x=None)

        with (
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=empty_oc),
            mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac_align),
            mock.patch.object(cf_mod, "detect_ocean_side", return_value="left") as det_spy,
            mock.patch.object(act_t, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
        ):
            aligned_side = act_t._turn_around(rt_t, ad_t, "left", desired_offset_px=165.0)
        self.assertEqual(aligned_side, "right")
        self.assertEqual(det_spy.call_count, 0)

    def test_r5_6_startup_on_wooden_dock_walks_off_and_stops_early_on_beach(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod
        import jump_vision as jv

        cf_mod = _m4_import_coastal_fishing()
        valid_f = np.full((720, 1280, 3), (120, 120, 120), dtype=np.uint8)
        beach_f = np.full((720, 1280, 3), (140, 160, 180), dtype=np.uint8)

        # (a) walk_off_pier_dock_to_beach(on_dock=True): elapsed>=1.5s 踏上无木板帧立即早停防过冲，再右转 +680 东行 2.2s
        clk = {"t": 100.0}
        held: list[str] = []
        fwd_segs: list[float] = []
        cur_fwd = {"s": 0.0}
        cam_dxs: list[int] = []
        logs_w: list[str] = []
        yaw_idx = {"i": 0}

        class _AD:
            bindings = {"forward": "W", "jump": "SPACE"}
            def release(self): held.clear()
            def _down(self, k):
                held.append(k)
                if k == "W":
                    cur_fwd["s"] = 0.0
            def _up(self, k):
                if k in held:
                    held.remove(k)
                if k == "W":
                    fwd_segs.append(round(cur_fwd["s"], 2))
            def wait(self, s, **_kw):
                clk["t"] += float(s)
                if "W" in held:
                    cur_fwd["s"] += float(s)

        class _RT:
            stopped = False
            controller = object()
            def capture(self):
                # 第一段北向直行到 1.75s 时已走下木码头踏上沙滩
                return beach_f if ("W" in held and len(fwd_segs) == 0 and cur_fwd["s"] >= 1.75 - 1e-6) else valid_f
            def sleep(self, s): clk["t"] += float(s)
            def log(self, m, **_kw): logs_w.append(str(m))

        behind_m = np.zeros((720, 1280), dtype=np.uint8)
        behind_m[440:720, :] = 255
        ahead_m = np.zeros((720, 1280), dtype=np.uint8)
        ahead_m[80:340, 340:940] = 255

        def _rel_cam(_c, dx, dy):
            if dy == 0:
                cam_dxs.append(int(dx))
                if dx == 400:
                    yaw_idx["i"] += 1

        with (
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", side_effect=lambda f: (f is valid_f, 0.9 if f is valid_f else 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", side_effect=lambda _f: behind_m if yaw_idx["i"] == 4 else ahead_m),
            mock.patch.object(jv, "has_jump_prompt", return_value=False),
            mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
        ):
            res_side = cp.walk_off_pier_dock_to_beach(
                _RT(),
                _AD(),
                label="测试海钓",
                pitch_down_fn=lambda: None,
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=_rel_cam,
                on_dock=True,
            )
        self.assertEqual(res_side, "right")
        self.assertEqual(held, [])
        self.assertEqual(fwd_segs, [1.75, 2.2])
        self.assertEqual(cam_dxs, [400] * 7 + [-400] * 3 + [340, 340])
        self.assertTrue(any("提前结束下桥直行防过冲" in m for m in logs_w), logs_w)

        # (b) CoastalFishingAction.run 启动首帧位于木码头（detect_pier_ramp_or_dock==True）-> 先下桥再东向优选起跑
        dock_p = _m4_DS_DIR / "20261206_0642_warm_dawn_aisashani_wooden_dock.png"
        start_frame = _m4_load_bgr(dock_p) if dock_p.is_file() else valid_f
        walk_off_calls: list[bool] = []
        turn_calls: list[str] = []
        seen_patrol_sides: list[str] = []
        patrol_on = {"on": False}
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[150:500, 750:1150] = 255

        class _AD2:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def release(self): pass
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, _s, **_kw): pass

        class _RT2:
            stopped = False
            controller = object()
            def _foreground_input(self): return _AD2()
            def capture(self): return start_frame
            def sleep(self, _s): pass
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        rt2 = _RT2()
        act2 = cf_mod.CoastalFishingAction()
        argv2 = SimpleNamespace(
            node_name="test_r5_start_dock",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param=json.dumps({"auto_return_coast": True, "auto_eat": False}),
        )

        dock_scan_seq = iter(["left", "right"])

        def _fake_walk_off(_r, _a, *, on_dock=False, scan_ocean_fn=None, **_kw):
            walk_off_calls.append(bool(on_dock))
            # Round 8：经 scan_ocean_fn (_scan_ocean_side_360(prefer_side="right")) 安全优选东向 "right"，不盲目 _turn_around
            return scan_ocean_fn() if callable(scan_ocean_fn) else "left"

        def _ac_stop(_f, side, **_kw):
            if patrol_on["on"]:
                seen_patrol_sides.append(side)
                rt2.stopped = True
            return SimpleNamespace(ocean_ratio=0.22, steer_err_x=0.0, ahead_x=800.0, has_ahead_coast=True)

        patches = [
            mock.patch.object(cf_mod, "Runtime", return_value=rt2),
            mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
            mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=lambda _f: (patrol_on.__setitem__("on", True) and False))),
            mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
            mock.patch.object(cf_mod, "detect_ocean_side", side_effect=lambda *_a, **_kw: next(dock_scan_seq, None)),
            mock.patch.object(cf_mod, "walk_off_pier_dock_to_beach", side_effect=_fake_walk_off),
            mock.patch.object(cf_mod, "navigate_return_to_coast"),
            mock.patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
            mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
            mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "analyze_coastline", side_effect=_ac_stop),
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
            mock.patch.object(act2, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
            mock.patch.object(act2, "_turn_around", side_effect=lambda _r, _a, s, **_kw: (turn_calls.append(s) or "right")),
            mock.patch("river_vision.is_coastal_beach_scene", return_value=True),
        ]
        if not dock_p.is_file():
            patches.append(mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(True, 0.9)))
        with contextlib.ExitStack() as stack:
            entered = [stack.enter_context(p) for p in patches]
            nav_mock = entered[10]
            act2.run(object(), argv2)

        self.assertEqual(walk_off_calls, [True], "must walk off wooden dock before starting patrol")
        self.assertEqual(nav_mock.call_count, 0)
        self.assertEqual(turn_calls, [])
        self.assertEqual(seen_patrol_sides, ["right"])

# ==========================================================================
# Section from test_coastal_goal_r6.py
# ==========================================================================
from pathlib import Path
import unittest
from unittest import mock
import cv2
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
_m5_CAP_DIR = Path(r"E:\MaaPetit\debug\mcp_captures")
_m5_DS_DIR = _m5_CAP_DIR / "coastal_goal_dataset"
def _m5_load_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
def _m5_find_capture(substr: str) -> Path | None:
    for root in (_m5_DS_DIR, _m5_CAP_DIR):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() == ".png" and substr in p.name:
                return p
    return None
def _make_emerald_beach_frame() -> np.ndarray:
    """合成 1280x720 无雪清晨暖沙滩 + 右侧翡翠青绿海面（H≈84, B-G=-24, B-R=+93）。"""
    img = np.full((720, 1280, 3), (95, 145, 185), dtype=np.uint8)  # 暖沙滩 R-B=90, R=185
    img[110:490, 680:1240] = (150, 174, 57)  # 翡翠青绿海 BGR=(150,174,57) -> H≈84, S≈172, V=174
    return img
class TestCoastalGoalRound6(unittest.TestCase):
    def test_r6_1_emerald_dawn_ocean_hole_fill_and_grass_river_guard(self):
        import coastal_vision as cvmod
        import river_vision as rv

        # 合成翡翠海 + 超出 25px 闭运算半径的内部暗洞（面积 ~6000 <= 28000），验证内孔填充生效
        syn = _make_emerald_beach_frame()
        hole_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(hole_mask, (960, 295), (60, 32), 0, 0, 360, 255, -1)
        syn[hole_mask > 0] = (24, 30, 8)  # V=30 < 52 且 B-R=16 < 48，确保 wc 种子中为真实孔洞

        oc = cvmod.segment_open_ocean(syn)
        opx = int(np.count_nonzero(oc))
        self.assertGreaterEqual(opx, 130_000)
        self.assertEqual(
            int(np.count_nonzero(oc[hole_mask > 0])),
            int(np.count_nonzero(hole_mask)),
            "expected <=28000 px interior hole inside emerald ocean to be filled",
        )
        self.assertEqual(cvmod.detect_ocean_side(syn), "right")
        self.assertTrue(bool(rv.is_coastal_beach_scene(syn)))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(syn))), 0)

        # 绿草河岸排除门控（day_grass_r >= 0.05，内陆暖光土岸无真金沙 true_sand_r=0.0）：
        # 背景 BGR=(80,118,124) -> warm_ctx>=0.45 但 R-G=6<15 非金沙；绿草 BGR=(40,130,50) -> H≈57, G-R=80
        grass_river = np.full((720, 1280, 3), (80, 118, 124), dtype=np.uint8)
        grass_river[110:490, 680:1240] = (150, 174, 57)
        grass_river[140:560, 80:460] = (40, 130, 50)  # ~159,600 px (~17% 全屏)
        self.assertEqual(
            int(np.count_nonzero(cvmod.segment_open_ocean(grass_river))),
            0,
            "green-grass riverbank (day_grass_r >= 0.05) must not expand into open ocean",
        )

        # 实拍 0723 无雪清晨翡翠海样本（若存在）
        p0723 = _m5_DS_DIR / "20261206_0723_emerald_dawn_nosnow_beach_fish.png"
        if p0723.is_file():
            bgr = _m5_load_bgr(p0723)
            oc_real = cvmod.segment_open_ocean(bgr)
            self.assertGreaterEqual(int(np.count_nonzero(oc_real)), 130_000)
            self.assertEqual(cvmod.detect_ocean_side(bgr), "right")
            self.assertTrue(bool(rv.is_coastal_beach_scene(bgr)))
            self.assertEqual(int(np.count_nonzero(rv.segment_river_water(bgr))), 0)

    def test_r6_2_emerald_fish_shadow_recall_and_blue_ocean_no_regression(self):
        import coastal_vision as cvmod

        # 合成无金边普通深色翡翠海鱼影：BGR=(72,81,14) -> H≈86, B-G=-9, B-R=+58, V=81
        syn = _make_emerald_beach_frame()
        cv2.ellipse(syn, (960, 295), (30, 14), 0, 0, 360, (72, 81, 14), -1)
        fishes_syn = cvmod.detect_fish_shadows(syn, use_yolo=False)
        self.assertGreaterEqual(len(fishes_syn), 1)
        self.assertGreaterEqual(max(int(f.area_px) for f in fishes_syn), 400)
        self.assertTrue(
            any(abs(f.cx - 960.0) <= 20.0 and abs(f.cy - 295.0) <= 20.0 for f in fishes_syn),
            f"unexpected fish centroids: {[(f.cx, f.cy, f.area_px) for f in fishes_syn]}",
        )

        # 实拍 0723 翡翠海大鱼影 (1051.4, 224.5)
        p0723 = _m5_DS_DIR / "20261206_0723_emerald_dawn_nosnow_beach_fish.png"
        if p0723.is_file():
            bgr = _m5_load_bgr(p0723)
            fishes_real = cvmod.detect_fish_shadows(bgr, use_yolo=False)
            self.assertGreaterEqual(len(fishes_real), 1)
            self.assertGreaterEqual(max(int(f.area_px) for f in fishes_real), 500)
            self.assertTrue(
                any(
                    abs(f.cx - 1051.4) <= 45.0 and abs(f.cy - 224.5) <= 45.0 and f.area_px >= 500
                    for f in fishes_real
                ),
                f"expected 0723 fish near (1051, 225) area>=500, got {[(f.cx, f.cy, f.area_px) for f in fishes_real]}",
            )

        # 蓝海历史样本鱼影数 0 退化
        for tag in ("r5_cp4", "192734", "175953"):
            p = _m5_find_capture(tag)
            if p is not None:
                bgr_b = _m5_load_bgr(p)
                oc_b = cvmod.segment_open_ocean(bgr_b)
                fishes_b = cvmod.detect_fish_shadows(bgr_b, ocean_mask=oc_b, use_yolo=False)
                self.assertGreaterEqual(len(fishes_b), 1, f"blue-ocean fish recall regressed on {p.name}")

    def test_r6_3_navigate_return_to_coast_skips_beacon_at_shoreline(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        # 真暖沙滩 + 翡翠海合成帧，满足 is_beach_ctx == True（无需 mock 地形门控）
        valid_frame = _make_emerald_beach_frame()
        shore_mask = np.zeros((720, 1280), dtype=np.uint8)
        shore_mask[110:490, 680:1240] = 255  # 212,800 px >= 140,000

        def _make_env():
            logs: list[str] = []
            cam_moves: list[tuple[int, int]] = []
            pitch_calls: list[int] = []

            class _RT:
                stopped = False
                controller = object()
                def capture(self): return valid_frame
                def sleep(self, _s): pass
                def log(self, msg, **_kw): logs.append(str(msg))
                def press_key(self, *_a, **_kw): pass

            class _AD:
                bindings = {"forward": "W"}
                def release(self): pass

            return _RT(), _AD(), logs, cam_moves, pitch_calls

        # (a) 已在沙滩水线旁且初次压俯角扫海直接命中
        rt_a, ad_a, logs_a, cam_a, pitch_a = _make_env()
        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_mask),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach") as m_walk,
        ):
            side_a = cp.navigate_return_to_coast(
                rt_a,
                ad_a,
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_a.append(1),
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=lambda _c, dx, dy: cam_a.append((dx, dy)),
            )
        self.assertEqual(side_a, "right")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        m_walk.assert_not_called()
        self.assertEqual(cam_a, [])
        self.assertEqual(len(pitch_a), 1)
        self.assertTrue(any("当前已在海边水线附近，无需远距寻路" in m for m in logs_a))

        # (b) 已在沙滩水线旁但初次扫海 None -> 走 walk_off_pier_dock_to_beach(on_dock=False) 兜底，仍不跑信标寻路
        rt_b, ad_b, _, cam_b, pitch_b = _make_env()
        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_mask),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="left") as m_walk,
        ):
            side_b = cp.navigate_return_to_coast(
                rt_b,
                ad_b,
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_b.append(1),
                scan_ocean_fn=lambda: None,
                relative_camera_fn=lambda _c, dx, dy: cam_b.append((dx, dy)),
            )
        self.assertEqual(side_b, "left")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        m_walk.assert_called_once()
        self.assertFalse(bool(m_walk.call_args.kwargs.get("on_dock")))
        self.assertEqual(cam_b, [])
        self.assertEqual(len(pitch_b), 1)

    def test_r6_4_navigate_return_to_coast_skips_beacon_on_wooden_dock(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        valid_frame = np.full((720, 1280, 3), (90, 115, 145), dtype=np.uint8)
        cam_moves: list[tuple[int, int]] = []
        pitch_calls: list[int] = []
        scan_calls: list[int] = []

        class _RT:
            stopped = False
            controller = object()
            def capture(self): return valid_frame
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def press_key(self, *_a, **_kw): pass

        class _AD:
            bindings = {"forward": "W"}
            def release(self): pass

        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(True, 0.92)),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="right") as m_walk,
        ):
            side = cp.navigate_return_to_coast(
                _RT(),
                _AD(),
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_calls.append(1),
                scan_ocean_fn=lambda: (scan_calls.append(1), "left")[1],
                relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
            )
        self.assertEqual(side, "right")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        self.assertEqual(scan_calls, [])
        self.assertEqual(cam_moves, [])
        self.assertEqual(len(pitch_calls), 1)
        m_walk.assert_called_once()
        self.assertTrue(bool(m_walk.call_args.kwargs.get("on_dock")))

    def test_r6_5_navigate_return_to_coast_inland_calls_beacon_with_45s_timeout(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        inland_frame = np.full((720, 1280, 3), (85, 110, 90), dtype=np.uint8)
        small_water = np.zeros((720, 1280), dtype=np.uint8)
        small_water[0:200, 0:250] = 255  # 50,000 px < 140,000（内陆小水体/无近岸海）
        nav_calls: list[tuple[str, float | None]] = []
        cam_moves: list[tuple[int, int]] = []
        pressed: list[str] = []

        class _RT:
            stopped = False
            controller = object()
            def capture(self): return inland_frame
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def press_key(self, name, **_kw): pressed.append(name)

        class _AD:
            bindings = {"forward": "W"}
            def release(self): pass

        class _FakeNav:
            def __init__(self, _rt): pass
            def navigate_to(self, target, timeout_s=None, **_kw):
                nav_calls.append((target, timeout_s))
                return True

        with (
            mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True) as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=small_water),
        ):
            side = cp.navigate_return_to_coast(
                _RT(),
                _AD(),
                label="海岸钓鱼",
                pitch_down_fn=lambda: None,
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
            )
        self.assertEqual(side, "right")
        m_track.assert_called_once()
        self.assertEqual(m_track.call_args.args[1], "艾莎莎尼")
        self.assertEqual(m_track.call_args.kwargs.get("category"), "友邻")
        self.assertEqual(nav_calls, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_moves, [(0, -240), (0, -240), (0, -240)])
        self.assertNotIn("interact", pressed)

    def test_r6_6_shoreline_shortcut_guards_grass_cliff_river_and_watchdog(self):
        import inspect
        import sys

        import coastal_patrol as cp
        import coastal_vision as cvmod

        def _run_case(frame: np.ndarray, *, allow_shortcut: bool = True, on_dock: bool | None = None, mock_sw_px: bool = False):
            nav_calls: list[tuple[str, float | None]] = []
            cam_moves: list[tuple[int, int]] = []
            shore_big = np.zeros((720, 1280), dtype=np.uint8)
            shore_big[100:460, 200:760] = 255  # 201,600 px >= 140,000

            class _RT:
                stopped = False
                controller = object()
                def capture(self): return frame
                def sleep(self, _s): pass
                def log(self, *_a, **_kw): pass
                def press_key(self, *_a, **_kw): pass

            class _AD:
                bindings = {"forward": "W"}
                def release(self): pass

            class _FakeNav:
                def __init__(self, _rt): pass
                def navigate_to(self, target, timeout_s=None, **_kw):
                    nav_calls.append((target, timeout_s))
                    return True

            ctx = [
                mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True),
                mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
                mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="right"),
            ]
            if on_dock is not None:
                ctx.append(mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(on_dock, 0.9 if on_dock else 0.0)))
            if mock_sw_px:
                ctx.append(mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_big))

            import contextlib
            with contextlib.ExitStack() as st:
                m_track = st.enter_context(ctx[0])
                st.enter_context(ctx[1])
                m_walk = st.enter_context(ctx[2])
                for c in ctx[3:]:
                    st.enter_context(c)
                side = cp.navigate_return_to_coast(
                    _RT(),
                    _AD(),
                    label="海岸钓鱼",
                    pitch_down_fn=lambda: None,
                    scan_ocean_fn=lambda: "right",
                    relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
                    allow_shoreline_shortcut=allow_shortcut,
                )
            return side, m_track.call_count, nav_calls, cam_moves, m_walk.call_count

        # ① 合成高草低沙帧：即使 pre_sw >= 140,000，也必须被地形门控拦截并走地图信标寻路
        grass_cliff = np.full((720, 1280, 3), (40, 130, 50), dtype=np.uint8)  # 绿草高地 lm>>180k, sm=0
        side_g, tc_g, nav_g, cam_g, _ = _run_case(grass_cliff, on_dock=False, mock_sw_px=True)
        self.assertEqual(side_g, "right")
        self.assertEqual(tc_g, 1)
        self.assertEqual(nav_g, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_g, [(0, -240), (0, -240), (0, -240)])

        # 实拍 0604 草坡悬崖与 s9_cp6 内陆窄雪河（真实分割 pre_sw >= 140,000，必须仍走地图信标寻路）
        for substr in ("0604_incoming_call_grass_slope", "s9_cp6_river"):
            p = _m5_find_capture(substr)
            if p is not None:
                bgr = _m5_load_bgr(p)
                self.assertGreaterEqual(
                    int(np.count_nonzero(cvmod.segment_coastal_shore_water(bgr))),
                    140_000,
                    f"expected real pre_sw >= 140k on {p.name}",
                )
                side_r, tc_r, nav_r, _, _ = _run_case(bgr)
                self.assertEqual(side_r, "right", p.name)
                self.assertEqual(tc_r, 1, f"{p.name} must NOT trigger shoreline shortcut")
                self.assertEqual(nav_r, [("艾莎莎尼", 45.0)], p.name)

        # 未知新色调海面兜底（is_coastal_beach_scene=False 但干沙滩 sm>=140k & lm<180k）仍放行免信标直扫
        beach_frame = _make_emerald_beach_frame()
        with mock.patch("river_vision.is_coastal_beach_scene", return_value=False):
            side_u, tc_u, nav_u, cam_u, _ = _run_case(beach_frame, on_dock=False, mock_sw_px=True)
        self.assertEqual(side_u, "right")
        self.assertEqual(tc_u, 0)
        self.assertEqual(nav_u, [])
        self.assertEqual(cam_u, [])

        # ② 22s 零有效行走看门狗 / 草坡 skip_rescan=True -> allow_shoreline_shortcut=False 强制信标脱困
        side_w, tc_w, nav_w, cam_w, _ = _run_case(
            beach_frame, allow_shortcut=False, on_dock=False, mock_sw_px=True
        )
        self.assertEqual(side_w, "right")
        self.assertEqual(tc_w, 1)
        self.assertEqual(nav_w, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_w, [(0, -240), (0, -240), (0, -240)])

        # 在木码头上（pre_on_dock=True）即使 allow_shoreline_shortcut=False 仍走下桥实质位移脱困
        side_d, tc_d, nav_d, _, wc_d = _run_case(beach_frame, allow_shortcut=False, on_dock=True)
        self.assertEqual(side_d, "right")
        self.assertEqual(tc_d, 0)
        self.assertEqual(nav_d, [])
        self.assertEqual(wc_d, 1)

        # 确认 coastal_fishing.py 6.1 节已透传 allow_shoreline_shortcut=not skip_rescan
        cf_mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
        if cf_mod is None:
            from action import coastal_fishing as cf_mod
        self.assertIn("allow_shoreline_shortcut=not skip_rescan", inspect.getsource(cf_mod.CoastalFishingAction))

# ==========================================================================
# Section from test_coastal_goal_r7.py
# ==========================================================================
import contextlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import cv2
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
_m6_CAP_DIR = Path(r"E:\MaaPetit\debug\mcp_captures")
_m6_DS_DIR = _m6_CAP_DIR / "coastal_goal_dataset"
def _m6_load_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
def _m6_find_capture(substr: str) -> Path | None:
    for root in (_m6_DS_DIR, _m6_CAP_DIR):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg") and substr in p.name:
                return p
    return None
def _m6_import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod
class TestCoastalGoalRound7(unittest.TestCase):
    def test_r7_1_noon_glare_seaweed_beach_recovery(self):
        import coastal_vision as cvmod
        import river_vision as rv

        # 合成正午强日照退潮海草浅海：
        # 暖光背景 BGR=(80,118,124) + 右上真金沙滩 BGR=(95,145,185) (~14%) + 左侧青绿海 BGR=(146,149,38) + 中下水下绿海草 BGR=(40,140,62) (~18% < warm_ctx)
        syn = np.full((720, 1280, 3), (80, 118, 124), dtype=np.uint8)
        syn[110:530, 20:520] = (146, 149, 38)    # 210,000 px，H≈89, S≈191, V=149, B-G=-3, B-R=108
        syn[60:320, 740:1240] = (95, 145, 185)   # ~130,000 px 真金沙滩（~14% >= 0.08）
        syn[360:640, 520:1120] = (40, 140, 62)   # ~168,000 px 水下绿海草（~18% >= 0.05 且 < warm_ctx）

        oc = cvmod.segment_open_ocean(syn)
        self.assertGreaterEqual(int(np.count_nonzero(oc)), 150_000)
        self.assertEqual(cvmod.detect_ocean_side(syn), "left")
        self.assertTrue(bool(rv.is_coastal_beach_scene(syn)))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(syn))), 0)

        # 实拍第 25 张样本 20261206_0809_noon_glare_seaweed_ocean.png（若存在）
        p0809 = _m6_find_capture("noon_glare_seaweed_ocean")
        if p0809 is not None:
            bgr = _m6_load_bgr(p0809)
            oc_r = cvmod.segment_open_ocean(bgr)
            self.assertGreaterEqual(int(np.count_nonzero(oc_r)), 150_000)
            self.assertEqual(cvmod.detect_ocean_side(bgr), "left")
            self.assertTrue(bool(rv.is_coastal_beach_scene(bgr)))
            self.assertEqual(int(np.count_nonzero(rv.segment_river_water(bgr))), 0)

    def test_r7_2_inland_green_grass_riverbank_still_blocked(self):
        import coastal_vision as cvmod
        import river_vision as rv

        # (a) 暖光土岸绿草河：warm_ctx >= 0.35 但 true_sand_r = 0.0 < 0.08，仍被 100% 拦截
        mud_grass = np.full((720, 1280, 3), (80, 118, 124), dtype=np.uint8)
        mud_grass[110:490, 680:1240] = (150, 174, 57)
        mud_grass[140:560, 80:460] = (40, 130, 50)
        self.assertEqual(
            int(np.count_nonzero(cvmod.segment_open_ocean(mud_grass))),
            0,
            "warm inland mud+grass riverbank without true sand must stay blocked",
        )

        # (b) 少量金沙但绿草占比 >= 暖区占比（day_grass_r >= warm_ctx），仍被 100% 拦截
        grass_dom = np.full((720, 1280, 3), (40, 130, 50), dtype=np.uint8)   # 大片绿草
        grass_dom[110:490, 740:1240] = (150, 174, 57)                        # 190,000 px 翡翠水域
        grass_dom[100:460, 40:340] = (95, 145, 185)                          # ~108k 金沙（~11%），暖区 < 草区（~50%）
        grass_dom[460:640, 40:640] = (80, 118, 124)                          # ~108k 暖岸，总 warm_ctx≈0.29 < grass≈0.36
        self.assertEqual(
            int(np.count_nonzero(cvmod.segment_open_ocean(grass_dom))),
            0,
            "grass-dominated scene (day_grass_r >= warm_ctx) must stay blocked",
        )

        # (c) 实拍暖光冬河与草坡悬崖（若存在）
        pw = _m6_find_capture("winter_river_diag")
        if pw is not None:
            im_w = _m6_load_bgr(pw)
            self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(im_w))), 0)
            self.assertFalse(bool(rv.is_coastal_beach_scene(im_w)))
        pg = _m6_find_capture("0604_incoming_call_grass_slope")
        if pg is not None:
            self.assertFalse(bool(rv.is_coastal_beach_scene(_m6_load_bgr(pg))))

    def test_r7_3_shallow_seaweed_reef_beach_scene_gate(self):
        import river_vision as rv

        # 浅水海草礁滩：sand≈11.5%（避开左上 HUD，严格落在 8%..16% 之间），warm_ctx_b≈0.40 >= 0.32，snow=0，ocean_px=33,000
        reef = np.full((720, 1280, 3), (70, 70, 70), dtype=np.uint8)
        reef[220:520, 120:420] = (95, 145, 185)     # 90,000 px 真金沙（占 valid ~11.5%）
        reef[120:600, 440:960] = (80, 118, 124)     # 249,600 px 暖光浅滩（R-B=44, 非 true_sand）
        oc_33k = np.zeros((720, 1280), dtype=np.uint8)
        oc_33k[160:310, 960:1180] = 255            # 33,000 px
        oc_20k = np.zeros((720, 1280), dtype=np.uint8)
        oc_20k[160:260, 960:1160] = 255            # 20,000 px < 25,000

        st = rv._compute_surface_stats(reef)
        v_cnt = int(np.count_nonzero(st["valid"]))
        sand_r = float(np.count_nonzero(st["valid"] & st["true_sand"])) / max(1, v_cnt)
        snow_r = float(np.count_nonzero(st["valid"] & st["snow_day"])) / max(1, v_cnt)
        self.assertGreaterEqual(sand_r, 0.08)
        self.assertLess(sand_r, 0.16)
        self.assertLess(snow_r, 0.04)

        with mock.patch.object(rv, "segment_open_ocean", return_value=oc_33k):
            self.assertTrue(bool(rv.is_coastal_beach_scene(reef)))
        with mock.patch.object(rv, "segment_open_ocean", return_value=oc_20k):
            self.assertFalse(bool(rv.is_coastal_beach_scene(reef)))

        # 暖光上下文不足（warm_ctx_b < 0.32） -> False
        cool_reef = reef.copy()
        cool_reef[120:600, 440:960] = (70, 70, 70)
        with mock.patch.object(rv, "segment_open_ocean", return_value=oc_33k):
            self.assertFalse(bool(rv.is_coastal_beach_scene(cool_reef)))

        # 积雪 >= 4%（日落雪地河防护；带细微纹理避免被 _build_popup_only_mask 当平坦亮白 UI 弹窗剔除） -> False
        snow_reef = reef.copy()
        snow_reef[120:420:2, 980:1220] = (216, 214, 210)
        snow_reef[121:420:2, 980:1220] = (204, 202, 198)
        st_s = rv._compute_surface_stats(snow_reef)
        self.assertGreaterEqual(
            float(np.count_nonzero(st_s["valid"] & st_s["snow_day"])) / max(1, v_cnt),
            0.04,
        )
        with mock.patch.object(rv, "segment_open_ocean", return_value=oc_33k):
            self.assertFalse(bool(rv.is_coastal_beach_scene(snow_reef)))

        # 实拍草坡与冬雪河全部 False
        for tag in ("0604_incoming_call_grass_slope", "s10e_cp2", "s9_cp6_river", "s9_cp7", "winter_river_diag"):
            p = _m6_find_capture(tag)
            if p is not None:
                self.assertFalse(bool(rv.is_coastal_beach_scene(_m6_load_bgr(p))), p.name)

    def test_r7_4_multiview_verify_reject_defers_watchdog_from_loop_start(self):
        cf_mod = _m6_import_coastal_fishing()
        import coastal_vision as cvmod

        clk = {"t": 1000.0}
        logs: list[str] = []
        frame = np.full((720, 1280, 3), (95, 145, 185), dtype=np.uint8)
        init_oc = np.zeros((720, 1280), dtype=np.uint8)
        init_oc[120:520, 760:1160] = 255  # 160,000 px

        fish_stub = cvmod.FishShadow(
            cx=820.0,
            cy=320.0,
            area_px=620,
            peak_contrast=48.0,
            box=(790, 305, 60, 30),
            dist_to_player=220.0,
            is_gold=False,
        )
        loop_n = {"i": 0}
        patrol_on = {"on": False}
        nav_calls = {"n": 0}

        class _AD:
            bindings = {"forward": "W", "left": "A", "right": "D", "back": "S", "jump": "SPACE"}
            def check(self): pass
            def release(self): pass
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk["t"] += float(s)

        ad = _AD()

        class _RT:
            stopped = False
            controller = object()
            def _foreground_input(self):
                return ad
            def capture(self):
                return frame
            def sleep(self, s):
                clk["t"] += float(s)
            def log(self, msg, **_kw):
                logs.append(str(msg))
            def press_key(self, *_a, **_kw): pass
            def click(self, *_a, **_kw): return True
            def find_text(self, *_a, **_kw): return None

        rt = _RT()
        act = cf_mod.CoastalFishingAction()

        def _detect_fish(_f, **_kw):
            i = loop_n["i"]
            loop_n["i"] += 1
            if i < 2:
                # 模拟 capture/分割/鱼影检测耗时 12.0s（两轮累计 24.0s > 22.0s 看门狗阈值）
                clk["t"] += 12.0
                return [fish_stub]
            return []

        def _verify_mv(*_a, **_kw):
            clk["t"] += 5.0
            return None, 0

        patrol_ac = {"n": 0}

        def _analyze_coast(*_a, **_kw):
            if patrol_on["on"]:
                patrol_ac["n"] += 1
                clk["t"] += 0.5  # 越过 0.35s skip_fish_until 冷却，总非验鱼耗时仍远小于 22s
                if patrol_ac["n"] >= 4:
                    rt.stopped = True
            return SimpleNamespace(
                ocean_ratio=0.22,
                steer_err_x=0.0,
                ahead_x=760.0,
                has_ahead_coast=True,
            )

        def _nav(*_a, **_kw):
            nav_calls["n"] += 1
            rt.stopped = True
            return "right"

        def _check_map(_f):
            patrol_on["on"] = True
            return False

        patches = [
            mock.patch.object(cf_mod, "Runtime", return_value=rt),
            mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=True, is_tool_visible=lambda _f: True)),
            mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            mock.patch.object(cf_mod, "MapPositionTracker", return_value=SimpleNamespace(check_star_sea=_check_map)),
            mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=init_oc),
            mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            mock.patch.object(cf_mod, "detect_fish_shadows", side_effect=_detect_fish),
            mock.patch.object(cf_mod, "select_fish_shadows", side_effect=lambda fs, **_kw: list(fs)),
            mock.patch.object(cf_mod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "detect_pier_umbrella_canopy", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "has_jump_prompt", return_value=False),
            mock.patch.object(cf_mod, "has_ahead_boulder_wall", return_value=(False, 0.0)),
            mock.patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
            mock.patch.object(cf_mod, "extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
            mock.patch.object(cf_mod, "analyze_coastline", side_effect=_analyze_coast),
            mock.patch.object(cf_mod, "navigate_return_to_coast", side_effect=_nav),
            mock.patch.object(cf_mod, "relative_camera", side_effect=lambda *_a: None),
            mock.patch.object(cf_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch.object(act, "_pitch_to_top_down", side_effect=lambda *_a, **_kw: None),
            mock.patch.object(act, "_verify_fish_multi_angle", side_effect=_verify_mv),
            mock.patch.object(act, "_turn_around", side_effect=lambda _r, _a, s, **_kw: s),
            mock.patch.object(cf_mod.CoastalFishingAction, "_ensure_stamina", return_value=(True, 0, frame)),
            mock.patch("fishing_vision.detect_incoming_call_popup", return_value=None),
        ]

        argv = SimpleNamespace(
            node_name="CoastalFishing",
            custom_action_name="maapetit.coastal_fishing",
            custom_action_param='{"auto_return_coast": true, "auto_eat": false, "target_quality": "any", "max_duration_min": 5}',
        )
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            act.run(
                SimpleNamespace(tasker=SimpleNamespace(controller=rt.controller, stopping=False)),
                argv,
            )

        reject_logs = [m for m in logs if "换视角二次确认未见符合条件的鱼影" in m]
        self.assertEqual(len(reject_logs), 2, f"expected 2 multi-view reject logs, got {reject_logs}")
        self.assertGreaterEqual(clk["t"] - 1000.0, 34.0)
        self.assertEqual(
            nav_calls["n"],
            0,
            f"multi-view verify rejection must defer 22s watchdog from loop start; logs={logs}",
        )
        self.assertFalse(any("连续 22s 零有效行走" in m for m in logs), logs)

# ==========================================================================
# Section from test_coastal_goal_r8.py
# ==========================================================================
import contextlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from _support import ensure_runtime_stubs
ensure_runtime_stubs()
def _m7_import_coastal_fishing():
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
        cf_mod = _m7_import_coastal_fishing()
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
        cf_mod = _m7_import_coastal_fishing()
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

# ==========================================================================
# Section from test_coastal_overhaul.py
# ==========================================================================
import datetime as _dt
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import cv2
import numpy as np
AGENT_DIR = Path(__file__).resolve().parent.parent / "agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
def _m8_make_bypass_env(start_t: float = 100.0):
    clk = {"t": float(start_t)}
    held: list[str] = []
    events: list[tuple[str, str, float]] = []
    logs: list[str] = []

    class _RT:
        stopped = False

        def capture(self):
            return clk["t"]

        def sleep(self, s):
            clk["t"] += float(s)

        def log(self, m, **_kw):
            logs.append(str(m))

    class _AD:
        bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}

        def release(self):
            held.clear()

        def _down(self, k):
            held.append(k)
            events.append(("down", k, round(clk["t"], 3)))

        def _up(self, k):
            if k in held:
                held.remove(k)
            events.append(("up", k, round(clk["t"], 3)))

        def wait(self, s, **_kw):
            clk["t"] += float(s)

    return clk, held, events, logs, _RT(), _AD()
class TestHardFrameCollector(unittest.TestCase):
    def test_triggers_cooldowns_and_lru_eviction(self):
        from hard_frame_collector import HardFrameCollector

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 255, size=(180, 320, 3), dtype=np.uint8)
        clk = {"t": 100.0}
        day = _dt.datetime(2026, 12, 6, 17, 30, 0)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "fish_dataset"
            col = HardFrameCollector(
                base,
                max_bytes=2 * 1024 * 1024 * 1024,
                now_fn=lambda: clk["t"],
                wall_dt_fn=lambda: day + _dt.timedelta(seconds=clk["t"]),
            )
            # 1. nofish30: <30s 不保存；>=30s 保存且 10s 冷却
            self.assertIsNone(col.maybe_save_nofish(frame, no_fish_elapsed_s=29.5))
            p1 = col.maybe_save_nofish(frame, no_fish_elapsed_s=30.0)
            self.assertIsNotNone(p1)
            self.assertTrue(p1.is_file())
            self.assertEqual(p1.parent.name, "20261206")
            clk["t"] += 5.0
            self.assertIsNone(col.maybe_save_nofish(frame, no_fish_elapsed_s=35.0))
            clk["t"] += 5.5
            p2 = col.maybe_save_nofish(frame, no_fish_elapsed_s=40.5)
            self.assertIsNotNone(p2)

            # 2. verify_fail: 2s 冷却
            pv1 = col.maybe_save(frame, "verify_fail", meta="x120_y240/../bad")
            self.assertIsNotNone(pv1)
            self.assertNotIn("..", pv1.name)
            clk["t"] += 1.0
            self.assertIsNone(col.maybe_save(frame, "verify_fail"))
            clk["t"] += 1.2
            self.assertIsNotNone(col.maybe_save(frame, "verify_fail"))

            # 3. hit_cast: 默认无冷却，连续两次都落盘
            ph1 = col.maybe_save(frame, "hit_cast")
            ph2 = col.maybe_save(frame, "hit_cast")
            self.assertIsNotNone(ph1)
            self.assertIsNotNone(ph2)
            self.assertNotEqual(ph1, ph2)

            # 4. LRU 容量驱逐：按最旧 mtime 淘汰直到 <= max_bytes，保留最新帧
            sample_sz = p1.stat().st_size
            old_dir = base / "20261201"
            old_dir.mkdir(parents=True, exist_ok=True)
            oldest = old_dir / "nofish30_000001.jpg"
            oldest.write_bytes(b"\xff\xd8" + b"\x00" * (sample_sz * 2))
            os.utime(oldest, (1_700_000_000, 1_700_000_000))

            col.max_bytes = sample_sz * 2 + 128
            removed = col.enforce_budget(keep_path=ph2)
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(oldest.exists())
            self.assertFalse(old_dir.exists())  # 空旧日期目录自动清理
            self.assertTrue(ph2.exists())
            rem_total = sum(p.stat().st_size for p in base.rglob("*.jpg"))
            self.assertLessEqual(rem_total, col.max_bytes)

    def test_invalid_inputs_and_disabled(self):
        from hard_frame_collector import HardFrameCollector

        with tempfile.TemporaryDirectory() as td:
            col = HardFrameCollector(td, enabled=False)
            self.assertIsNone(col.maybe_save(np.zeros((10, 10, 3), dtype=np.uint8), "hit_cast"))
            col.enabled = True
            self.assertIsNone(col.maybe_save(None, "hit_cast"))
            self.assertIsNone(col.maybe_save(np.zeros((10, 10), dtype=np.uint8), "hit_cast"))
class TestSmartPatrolSprint(unittest.TestCase):
    def test_gating_and_hysteresis(self):
        import coastal_patrol as cp

        base_kw = dict(
            walking=True,
            err_x=40.0,
            ocean_ratio=0.28,
            has_fish_candidate=False,
            fish_confirm_streak=0,
            pier_seen_streak=0,
            want_pier_bypass=False,
            fast_wall_streak=0,
            near_coast_end=False,
            near_pier=False,
            now=20.0,
            sprint_unlock_at=10.0,
            stall_ticks=0,
            glide_action="normal",
            currently_sprinting=False,
        )
        self.assertTrue(cp.should_patrol_sprint(**base_kw))
        # 滞回：145px 未疾跑时不启动，已疾跑时保持不抖动；>155px 立刻退出
        self.assertFalse(cp.should_patrol_sprint(**{**base_kw, "err_x": 145.0, "currently_sprinting": False}))
        self.assertTrue(cp.should_patrol_sprint(**{**base_kw, "err_x": 145.0, "currently_sprinting": True}))
        self.assertFalse(cp.should_patrol_sprint(**{**base_kw, "err_x": 160.0, "currently_sprinting": True}))
        # 任意风险条件立刻关闭疾跑
        for override in (
            {"walking": False},
            {"ocean_ratio": 0.10},
            {"has_fish_candidate": True},
            {"fish_confirm_streak": 1},
            {"pier_seen_streak": 1},
            {"want_pier_bypass": True},
            {"fast_wall_streak": 1},
            {"near_coast_end": True},
            {"near_pier": True},
            {"now": 9.5},
            {"stall_ticks": 1},
            {"glide_action": "glide"},
        ):
            self.assertFalse(cp.should_patrol_sprint(**{**base_kw, **override}), override)

    def test_is_sprinting_handles_tiny_or_none_frame(self):
        from navigation.beacon_nav import _is_sprinting

        self.assertFalse(_is_sprinting(None))
        self.assertFalse(_is_sprinting(np.zeros((64, 64, 3), dtype=np.uint8)))
class TestPierBypassEscalation(unittest.TestCase):
    def test_fwd_blocked_early_recovers_on_second_escalation_with_jump(self):
        import coastal_patrol as cp

        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)
        wet_m = np.zeros((720, 1280), dtype=np.uint8)
        wet_m[180:460, 560:720] = 255

        clk, held, ev, logs, rt, ad = _m8_make_bypass_env(100.0)
        st = cp.CoastalBridgeState()
        # 首次 W 约在 t=103.50 开始 -> 立即遇水/护沿受阻；第 1 次加深(S 0.4 + A 1.2)后第 2 次 W 仍受阻；
        # 第 2 次加深(S 0.4 + SPACE + A 1.2)后第 3 次 W 畅通通过！
        w_count = {"n": 0}
        orig_down = ad._down

        def _track_down(k):
            if k == "W":
                w_count["n"] += 1
            orig_down(k)

        ad._down = _track_down

        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])), \
             mock.patch.object(cp, "wall_time", SimpleNamespace(sleep=lambda _s: None)):
            ok, walking = cp.try_bypass_wooden_pier(
                rt,
                ad,
                st,
                "right",
                is_pier_fn=lambda t: (t < 102.85, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: wet_m if w_count["n"] in (1, 2) and "W" in held else empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertTrue(ok)
        self.assertFalse(walking)
        self.assertEqual(held, [])
        self.assertEqual(w_count["n"], 3)
        down_keys = [k for op, k, _ in ev if op == "down"]
        self.assertIn("SPACE", down_keys)
        self.assertTrue(any("2 次加深绕行" in ln for ln in logs), logs)

    def test_exhausting_two_escalations_returns_false(self):
        import coastal_patrol as cp

        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)
        wet_m = np.zeros((720, 1280), dtype=np.uint8)
        wet_m[180:460, 560:720] = 255

        clk, held, ev, logs, rt, ad = _m8_make_bypass_env(100.0)
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])), \
             mock.patch.object(cp, "wall_time", SimpleNamespace(sleep=lambda _s: None)):
            ok, _ = cp.try_bypass_wooden_pier(
                rt,
                ad,
                cp.CoastalBridgeState(),
                "right",
                is_pier_fn=lambda t: (t < 102.85, 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: wet_m if "W" in held else empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 102.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.0,
            )
        self.assertFalse(ok)
        self.assertEqual(held, [])
        self.assertEqual(sum(1 for op, k, _ in ev if op == "down" and k == "W"), 3)
        self.assertTrue(any("绕桥后直行受阻" in ln for ln in logs), logs)
class TestSouthCoastPanoramaAndDeadReckoner(unittest.TestCase):
    def test_stitch_save_load_match_and_2d_coords(self):
        from navigation.map_player_loc import PANO_VIEWPORT_ROI, SouthCoastPanoramaCache

        # 构造带丰富独特地标的合成南海岸全景世界（宽 2400，高 460）
        rng = np.random.default_rng(7)
        world = np.zeros((460, 2400, 3), dtype=np.uint8)
        world[:, :] = (40, 100, 50)  # 海水背景
        # 暖黄沙滩带 x∈[220, 2180]
        world[140:340, 220:2180] = (55, 195, 235)
        # 唯一几何纹理块用于精准配准与 matchTemplate
        for i in range(45):
            cx = 160 + i * 48
            cy = 70 + int(rng.integers(0, 320))
            col = tuple(int(c) for c in rng.integers(30, 240, size=3))
            cv2.rectangle(world, (cx - 12, cy - 10), (cx + 12, cy + 10), col, -1)
            cv2.circle(world, (cx + 5, cy - 3), 6, (255 - col[0], col[1], 255 - col[2]), -1)

        rx, ry, rw, rh = PANO_VIEWPORT_ROI

        def _snap(wx: int) -> np.ndarray:
            fr = np.full((720, 1280, 3), 32, dtype=np.uint8)
            fr[ry : ry + rh, rx : rx + rw] = world[20 : 20 + rh, wx : wx + rw]
            return fr

        tiles = [_snap(0), _snap(420), _snap(840), _snap(1260)]
        with tempfile.TemporaryDirectory() as td:
            c1 = SouthCoastPanoramaCache(td, scale=0.5)
            pano, meta = c1.stitch_tiles(tiles, zoom="min")
            self.assertEqual(meta["tile_count"], 4)
            self.assertEqual(meta["coord_frame"], "north_up_pano_px")
            self.assertIn("traversable_grid_path", meta)
            self.assertIn("landmarks", meta)
            self.assertGreater(pano.shape[1], int(rw * 0.5) + 400)
            self.assertTrue(c1.save())

            c2 = SouthCoastPanoramaCache(td)
            self.assertTrue(c2.load())
            self.assertTrue(c2.ready)

            # 匹配中间任意视口 wx=630（允许 ±4px 缩放误差）
            probe_f = _snap(630)
            ok, vp_x, vp_y, conf = c2.match_viewport(probe_f)
            self.assertTrue(ok, f"conf={conf}")
            self.assertGreater(conf, 0.85)
            self.assertAlmostEqual(vp_x, 630 * 0.5, delta=6.0)

            # 2D 坐标往返换算（方案 3 复用底座）
            px, py = c2.frame_xy_to_pano_xy(640.0, 260.0, vp_x, vp_y)
            fx, fy = c2.pano_xy_to_frame_xy(px, py, vp_x, vp_y)
            self.assertAlmostEqual(fx, 640.0, delta=1e-3)
            self.assertAlmostEqual(fy, 260.0, delta=1e-3)

            # 滩位映射与单次定向拖拽方向
            t_mid = c2.frame_x_to_t(640.0, vp_x)
            self.assertIsNotNone(t_mid)
            self.assertTrue(0.35 <= t_mid <= 0.65, t_mid)
            drag_east = c2.suggested_single_drag_for_t(0.0, 0.95)
            self.assertIsNotNone(drag_east)
            self.assertLess(drag_east[2], drag_east[0])  # 目标在东侧 -> 鼠标向左拖
            drag_west = c2.suggested_single_drag_for_t(630.0, 0.05)
            self.assertIsNotNone(drag_west)
            self.assertGreater(drag_west[2], drag_west[0])  # 目标在西侧 -> 鼠标向右拖

            # 离屏玩家方向标签检测（如截图左边缘 `◀ 幻`）
            fake_rt = SimpleNamespace(
                ocr=lambda roi=None, frame=None: [SimpleNamespace(text="◀幻", box=(6, 220, 42, 26))]
            )
            self.assertEqual(
                c2.detect_offscreen_player_side(fake_rt, probe_f, player_name="幻歆"),
                "west",
            )

    def test_dead_reckoner_directions_calibration_and_key_moments(self):
        from navigation.map_player_loc import CoastDeadReckoner

        dr = CoastDeadReckoner()
        # 1. 开局无锚点 -> 触发 start
        self.assertEqual(dr.should_probe_map(10.0, "left"), (True, "start"))
        dr.sync_anchor(0.80, 10.0, ocean_side="left")
        # 常规巡逻中段不开图
        self.assertEqual(dr.should_probe_map(15.0, "left"), (False, ""))

        # 2. ocean_side="left" 向西走 -> t 减小；疾跑 10s 后自校准速度
        old_sprint = dr.sprint_speed_t_per_s
        for _ in range(10):
            dr.step(1.0, "left", walking=True, sprinting=True)
        self.assertLess(dr.t, 0.80)
        # 实际移动更快：从 0.80 走到 0.56（delta=0.24 / 10s = 0.024）
        dr.sync_anchor(0.56, 20.0, ocean_side="left")
        self.assertGreater(dr.sprint_speed_t_per_s, old_sprint)

        # 3. 接近木栈桥（pier_t=0.45，距离 0.11 / spd <= 8s）-> 18s 后触发 pre_pier
        self.assertTrue(dr.is_near_pier("left", sprinting=True))
        self.assertEqual(dr.should_probe_map(39.0, "left", sprinting=True), (True, "pre_pier"))
        dr.mark_probe_attempted(39.0, reason="pre_pier")
        # 去重：同一段不再重复 pre_pier
        self.assertEqual(dr.should_probe_map(60.0, "left", sprinting=True), (False, ""))

        # 4. 绕桥后 -> post_pier；掉头后 -> post_turn
        dr.on_pier_bypassed(62.0, ocean_side="left")
        self.assertEqual(dr.should_probe_map(62.0, "left"), (True, "post_pier"))
        dr.sync_anchor(0.38, 62.0, ocean_side="left")

        dr.on_turn_around(80.0)
        self.assertEqual(dr.should_probe_map(80.0, "right"), (True, "post_turn"))
        dr.sync_anchor(0.40, 80.0, ocean_side="right")

        # 5. ocean_side="right" 向东走 -> t 增大，靠近东端 (1.0)
        dr.sync_anchor(0.90, 90.0, ocean_side="right")
        self.assertTrue(dr.is_near_ahead_end("right", sprinting=False))
        self.assertFalse(dr.is_near_ahead_end("left", sprinting=False))

        # 6. 超过 max_drift_s (75s) -> max_drift
        dr.sync_anchor(0.60, 100.0, ocean_side="right")
        self.assertEqual(dr.should_probe_map(170.0, "right"), (False, ""))
        self.assertEqual(dr.should_probe_map(176.0, "right"), (True, "max_drift"))
class TestPortedPr36Fixes(unittest.TestCase):
    def test_detect_bite_no_unconditional_full_res_fallback(self):
        from fishing_vision import FishingVision

        fv = FishingVision.__new__(FishingVision)
        rng = np.random.default_rng(123)
        tpl = np.zeros((32, 32, 3), dtype=np.uint8)
        tpl[:, :16] = (20, 220, 250)
        tpl[16:, :] = (250, 40, 20)
        fv._bite_templates = [(1.0, tpl)]
        fv._bite_templates_half = [(1.0, cv2.resize(tpl, (16, 16), interpolation=cv2.INTER_AREA))]
        fv._max_bite_dim = 32
        # 全屏暖亮金沙滩带随机噪声（触发 >20% 面积 0.5× 分支），无咬钩峰 -> 绝不调用全图 _match_bite_in_crop
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :, 0] = rng.integers(20, 60, size=(720, 1280), dtype=np.uint8)
        frame[:, :, 1] = rng.integers(175, 215, size=(720, 1280), dtype=np.uint8)
        frame[:, :, 2] = rng.integers(220, 255, size=(720, 1280), dtype=np.uint8)
        with mock.patch.object(fv, "_match_bite_in_crop", side_effect=AssertionError("should not run full-res fallback")):
            self.assertIsNone(fv.detect_bite(frame))

    def test_detect_red_line_caches_illuminant_and_preserves_pink_and_sunset_165(self):
        from fishing_vision import FishingVision
        import illuminant as illum_mod

        # 常规时段粉红抗锯齿细线（H=158, S=80, V=120）在 feature/future 必须继续检出
        cool_bg = np.full((720, 1280, 3), (180, 120, 20), dtype=np.uint8)
        pink_bgr = tuple(int(x) for x in cv2.cvtColor(np.uint8([[[158, 80, 120]]]), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.line(cool_bg, (520, 260), (660, 400), pink_bgr, 2)
        est_cool = SimpleNamespace(is_strong_sunset=False)
        with mock.patch.object(illum_mod, "estimate_scene_illuminant", side_effect=AssertionError("should reuse cached est")):
            seg = FishingVision.detect_red_line(cool_bg, illuminant_est=est_cool)
        self.assertIsNotNone(seg)

        # 强日落时段 V=172 冷混红线（165 <= 172 < 180）应被校准后的 high_v_min=165 召回
        sun_bg = np.full((720, 1280, 3), (40, 60, 110), dtype=np.uint8)
        sun_red = tuple(int(x) for x in cv2.cvtColor(np.uint8([[[172, 145, 172]]]), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.line(sun_bg, (520, 260), (660, 400), sun_red, 2)
        est_sun = SimpleNamespace(is_strong_sunset=True)
        self.assertIsNotNone(FishingVision.detect_red_line(sun_bg, illuminant_est=est_sun))

    def test_ensure_fishing_rod_equipped_skips_esc_when_tool_visible(self):
        import fishing_vision as fv_mod

        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _run(tool_vis: bool) -> list[int]:
            pressed: list[int] = []

            class _Vis:
                rod_action_ready = True
                tool_tab_ready = True

                def is_fishing_rod_equipped(self, _f):
                    return False

                def is_tool_visible(self, _f):
                    return tool_vis

                def find_wheel_rod_slot(self, _f):
                    return None

            class _RT:
                stopped = False
                game_keys = None

                def capture(self):
                    return dummy

                def sleep(self, _s):
                    pass

                def press_key(self, vk, **_kw):
                    pressed.append(int(vk))

                def find_text(self, *_a, **_kw):
                    return None

                def log(self, *_a, **_kw):
                    pass

            class _Ctrl:
                def post_key_down(self, _vk):
                    return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=False))

            class _Ad:
                controller = _Ctrl()
                held: set[int] = set()

                def check(self):
                    pass

                def release_key(self, _vk):
                    pass

            fv_mod.ensure_fishing_rod_equipped(_RT(), _Ad(), _Vis(), max_attempts=2)
            return pressed

        # Tab 工具栏可见 -> 重试绝不误按 Esc (27) 打开手机
        self.assertNotIn(27, _run(tool_vis=True))
        # Tab 工具栏被遮挡不可见 -> 重试应按 Esc (27) 关闭遮挡弹窗
        self.assertIn(27, _run(tool_vis=False))

    def test_perform_safe_eat_does_not_double_press_z_after_overeat_cancel(self):
        import food_vision as food_mod

        clk = {"t": 10.0}
        keys: list[object] = []
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _RT:
            stopped = False
            game_keys = None

            def capture(self):
                return frame

            def sleep(self, s):
                clk["t"] += float(s)

            def press_key(self, k, **_kw):
                keys.append(k)

            def find_text(self, *_a, **_kw):
                # 模拟旧「没有力气」吐司在取消确认框后前 0.5s 仍在淡出
                return SimpleNamespace(text="没有力气") if clk["t"] < 10.5 else None

            def log(self, *_a, **_kw):
                pass

        hud_seq = iter([False, True, True, True, True, True])

        class _FV:
            def is_hud_visible(self, _f):
                return next(hud_seq, True)

            def inspect(self, _f):
                return SimpleNamespace(
                    hud_visible=True,
                    hunger_zero=False,
                    slot_empty=False,
                    slot_has_food=True,
                )

        with mock.patch.object(food_mod, "dismiss_overeat_confirm", return_value=True), \
             mock.patch.object(food_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            ok, ate, _ = food_mod.perform_safe_eat(
                _RT(),
                _FV(),
                frame,
                max_attempts=2,
                stamina_toast_active_fn=lambda _f: clk["t"] < 10.5,
            )
        self.assertTrue(ok)
        self.assertEqual(ate, 0)
        self.assertEqual(keys, [])
class TestStage234CoastalVision(unittest.TestCase):
    def test_dual_mask_expands_shallow_teal_without_polluting_strict_ocean(self):
        import coastal_vision as cv_mod

        # 冷光背景（避免触发既有 _apply_warm_cyan_ext）：左半边严格深蓝海（B-G=45），紧邻青绿浅滩（B-G=4 < 12）
        img = np.full((720, 1280, 3), (135, 130, 130), dtype=np.uint8)
        img[:, :360] = (150, 105, 10)  # 严格深海
        img[:, 360:680] = (130, 126, 10)  # 青绿浅海（B-G=4 < 12）
        strict_oc = cv_mod.segment_open_ocean(img)
        fish_w = cv_mod.segment_fish_water_candidates(img, base_ocean=strict_oc)
        self.assertGreater(int(np.count_nonzero(strict_oc[:, :320])), 100000)
        self.assertEqual(int(np.count_nonzero(strict_oc[:, 460:640])), 0)
        self.assertGreater(int(np.count_nonzero(fish_w[:, 460:640])), 60000)

        # 冷夜青绿萤火草坪/管状海葵滩（warm≈0, H≈84..89, B-G<0）绝不被吞入 fish_water
        night_grass = np.full((720, 1280, 3), (94, 110, 33), dtype=np.uint8)
        night_grass[:, :360] = (116, 89, 0)  # 左侧深蓝夜海
        ng_oc = cv_mod.segment_open_ocean(night_grass)
        ng_fw = cv_mod.segment_fish_water_candidates(night_grass, base_ocean=ng_oc)
        self.assertEqual(int(np.count_nonzero(ng_fw[:, 520:])), 0)

    def test_sunset_demo_pier_boulder_and_coffee_ocean_if_present(self):
        import coastal_vision as cv_mod

        demo_dir = Path(r"E:\MaaPetit\debug\demos\20261206-164817_01\frames")
        pier_p = demo_dir / "001952.jpg"
        bldr_p = demo_dir / "000610.jpg"
        coffee_p = demo_dir / "006588.jpg"
        if not (pier_p.is_file() and bldr_p.is_file() and coffee_p.is_file()):
            self.skipTest("local 164817 sunset demo frames not present")

        def _load(p: Path) -> np.ndarray:
            im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            return cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)

        # 1. 黄昏木栈桥命中，且不被误判为巨石墙
        pier_img = _load(pier_p)
        self.assertTrue(cv_mod.detect_pier_ramp_or_dock(pier_img)[0])
        self.assertFalse(cv_mod.has_ahead_boulder_wall(pier_img, near_coast_end=True)[0])

        # 2. 东尽头黄昏巨石仅在 near_coast_end=True 提前命中且得分 >= 0.68
        bldr_img = _load(bldr_p)
        bh, bs = cv_mod.has_ahead_boulder_wall(bldr_img, near_coast_end=True)
        self.assertTrue(bh)
        self.assertGreaterEqual(bs, 0.68)

        # 3. 咖啡棕黄昏镜面海面恢复，且黄绿草开阔帧不误判巨石
        coffee_img = _load(coffee_p)
        oc_c = cv_mod.segment_open_ocean(coffee_img)
        self.assertGreater(int(np.count_nonzero(oc_c)), 20000)
        self.assertFalse(cv_mod.has_ahead_boulder_wall(coffee_img, deep_ocean_mask=oc_c, near_coast_end=True)[0])

if __name__ == "__main__":
    unittest.main()

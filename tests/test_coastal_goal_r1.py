"""Round 1 behavioral regression tests for coastal fishing navigation, map OCR filtering, and sunny bright ocean."""
from __future__ import annotations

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


def _import_coastal_fishing():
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
        cf_mod = _import_coastal_fishing()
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


if __name__ == "__main__":
    unittest.main()

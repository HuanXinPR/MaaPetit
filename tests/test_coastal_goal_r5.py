"""Round 5 behavioral regression tests: warm dawn cyan ocean, warm wooden dock, dock exit nav, left map toolbar filter, and coast-end topology self-heal."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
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

_ENV_CAP = os.environ.get("MAAPETIT_MCP_CAPTURES_DIR", "").strip()
_CAP_DIR = Path(_ENV_CAP) if _ENV_CAP else (ROOT / "debug" / "mcp_captures")
_DS_DIR = _CAP_DIR / "coastal_goal_dataset"


def _import_coastal_fishing():
    mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
    if mod is None:
        from action import coastal_fishing as mod
    return mod


def _load_bgr(path: Path) -> np.ndarray:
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

        # 实拍样本核验（先执行已存在样本，有缺失时显式 skipTest 避免静默 PASS）
        missing: list[str] = []
        dawn_p = _DS_DIR / "20261206_0626_dawn_cyan_beach_right_ocean.png"
        if dawn_p.is_file():
            dawn_bgr = _load_bgr(dawn_p)
            dawn_oc = cvmod.segment_open_ocean(dawn_bgr)
            self.assertGreaterEqual(int(np.count_nonzero(dawn_oc)), 300_000)
            self.assertTrue(bool(rv.is_coastal_beach_scene(dawn_bgr)))
            self.assertEqual(int(np.count_nonzero(rv.segment_river_water(dawn_bgr))), 0)
        else:
            missing.append(dawn_p.name)

        p0650 = _CAP_DIR / "20261206-065014-148_water_inspect.png"
        if p0650.is_file():
            bgr0650 = _load_bgr(p0650)
            self.assertGreaterEqual(int(np.count_nonzero(cvmod.segment_open_ocean(bgr0650))), 89_000)
        else:
            missing.append(p0650.name)

        for name, check_zero_oc in (
            ("20261206-003516-073_s10c_cp2.png", True),
            ("20261206-010340-910_s10e_cp2.png", False),
        ):
            p = _CAP_DIR / name
            if p.is_file():
                im = _load_bgr(p)
                self.assertFalse(bool(rv.is_coastal_beach_scene(im)), name)
                if check_zero_oc:
                    self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(im))), 0, name)
            else:
                missing.append(name)
        slope_p = _DS_DIR / "20261206_0604_incoming_call_grass_slope.png"
        if slope_p.is_file():
            self.assertFalse(bool(rv.is_coastal_beach_scene(_load_bgr(slope_p))))
        else:
            missing.append(slope_p.name)
        if missing:
            self.skipTest(f"missing private live capture(s): {', '.join(missing)}")

    def test_r5_2_warm_wooden_dock_pier_detection(self):
        import coastal_vision as cvmod

        # 合成暖光金褐木板平行缝（H≈20, S≈132, V≈148，8 条平行横木缝覆盖中上区域）
        syn_dock = np.full((720, 1280, 3), (72, 122, 148), dtype=np.uint8)
        for y in range(190, 410, 26):
            cv2.line(syn_dock, (280, y), (980, y), (38, 70, 92), 2)
        hit_syn, _ = cvmod.detect_pier_ramp_or_dock(syn_dock)
        self.assertTrue(hit_syn, "expected warm golden-brown plank dock to be detected")

        # 实拍木码头正样本（有缺失时在执行完已存在样本后显式 skipTest）
        missing: list[str] = []
        for p in (
            _DS_DIR / "20261206_0642_warm_dawn_aisashani_wooden_dock.png",
            _DS_DIR / "20261206_0546_late_afternoon_cyan_ocean.png",
            _CAP_DIR / "20261206-065014-148_water_inspect.png",
        ):
            if p.is_file():
                ok_p, sc_p = cvmod.detect_pier_ramp_or_dock(_load_bgr(p))
                self.assertTrue(ok_p, f"missed pier/dock on {p.name} (score={sc_p})")
            else:
                missing.append(p.name)

        # 实拍非木码头负样本必须 False
        for p in (
            _CAP_DIR / "20261206-003516-073_s10c_cp2.png",
            _DS_DIR / "20261206_0604_incoming_call_grass_slope.png",
            _DS_DIR / "20261206_0436_sunny_day_right_ocean.png",
            _DS_DIR / "20261206_0626_dawn_cyan_beach_right_ocean.png",
            _CAP_DIR / "20261205-210658-040_r6_s1_cp1.png",
        ):
            if p.is_file():
                ok_n, sc_n = cvmod.detect_pier_ramp_or_dock(_load_bgr(p))
                self.assertFalse(ok_n, f"false pier hit on {p.name} (score={sc_n})")
            else:
                missing.append(p.name)
        if missing:
            self.skipTest(f"missing private live capture(s): {', '.join(missing)}")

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
        cf_mod = _import_coastal_fishing()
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
            if step_cnt["n"] in (2, 3):  # step=5 + hold-to-verify frame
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

        cf_mod = _import_coastal_fishing()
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
        dock_p = _DS_DIR / "20261206_0642_warm_dawn_aisashani_wooden_dock.png"
        start_frame = _load_bgr(dock_p) if dock_p.is_file() else valid_f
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


if __name__ == "__main__":
    unittest.main()

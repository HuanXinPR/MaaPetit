"""Round 4 behavioral regression tests for foreground hold_alt, incoming-call/reward dismissal, steer cap, grass slope, and 22s watchdog."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from _support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()

_ENV_CAP = os.environ.get("MAAPETIT_MCP_CAPTURES_DIR", "").strip()
_DATASET_DIR = (Path(_ENV_CAP) if _ENV_CAP else (ROOT / "debug" / "mcp_captures")) / "coastal_goal_dataset"
_CALL_IMG_PATH = _DATASET_DIR / "20261206_0604_incoming_call_grass_slope.png"


def _import_coastal_fishing():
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

        # 实拍验证（缺失私有样本时显式 skipTest，避免静默 PASS）
        if not _CALL_IMG_PATH.is_file():
            self.skipTest(f"missing private live capture: {_CALL_IMG_PATH.name}")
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
        cf_mod = _import_coastal_fishing()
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
        cf_mod = _import_coastal_fishing()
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


if __name__ == "__main__":
    unittest.main()

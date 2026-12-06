"""Round 7 behavioral regression tests: noon glare seaweed/coral shallow beach recovery, inland green-grass riverbank guard, shallow reef beach gate, and multi-view verify watchdog deferral."""
from __future__ import annotations

import contextlib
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
_CAP_DIR = Path(_ENV_CAP) if _ENV_CAP else (ROOT / "debug" / "mcp_captures")
_DS_DIR = _CAP_DIR / "coastal_goal_dataset"


def _load_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _find_capture(substr: str) -> Path | None:
    for root in (_DS_DIR, _CAP_DIR):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg") and substr in p.name:
                return p
    return None


def _import_coastal_fishing():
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
        # 预留上游扩展后的左上角任务追踪 HUD 遮罩（[:272,:420] + [272:318,:245]）后仍有 >150k px 可见浅海
        syn[110:590, 20:520] = (146, 149, 38)    # 240,000 px（扣除左上 HUD 后 ~165k px），H≈89, S≈191, V=149
        syn[60:320, 740:1240] = (95, 145, 185)   # ~130,000 px 真金沙滩（~14% >= 0.08）
        syn[360:640, 520:1120] = (40, 140, 62)   # ~168,000 px 水下绿海草（~18% >= 0.05 且 < warm_ctx）

        oc = cvmod.segment_open_ocean(syn)
        self.assertGreaterEqual(int(np.count_nonzero(oc)), 150_000)
        self.assertEqual(cvmod.detect_ocean_side(syn), "left")
        self.assertTrue(bool(rv.is_coastal_beach_scene(syn)))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(syn))), 0)

        # 实拍第 25 张样本 20261206_0809_noon_glare_seaweed_ocean.png（缺失时显式 skipTest，避免静默 PASS）
        p0809 = _find_capture("noon_glare_seaweed_ocean")
        if p0809 is None:
            self.skipTest("missing private live capture: *noon_glare_seaweed_ocean*")
        bgr = _load_bgr(p0809)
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

        # (c) 实拍暖光冬河与草坡悬崖（先执行已存在样本，缺失时显式 skipTest）
        missing: list[str] = []
        pw = _find_capture("winter_river_diag")
        if pw is not None:
            im_w = _load_bgr(pw)
            self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(im_w))), 0)
            self.assertFalse(bool(rv.is_coastal_beach_scene(im_w)))
        else:
            missing.append("*winter_river_diag*")
        pg = _find_capture("0604_incoming_call_grass_slope")
        if pg is not None:
            self.assertFalse(bool(rv.is_coastal_beach_scene(_load_bgr(pg))))
        else:
            missing.append("*0604_incoming_call_grass_slope*")
        if missing:
            self.skipTest(f"missing private live capture(s): {', '.join(missing)}")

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

        # 实拍草坡与冬雪河全部 False（先执行已存在样本，缺失时显式 skipTest）
        missing: list[str] = []
        for tag in ("0604_incoming_call_grass_slope", "s10e_cp2", "s9_cp6_river", "s9_cp7", "winter_river_diag"):
            p = _find_capture(tag)
            if p is not None:
                self.assertFalse(bool(rv.is_coastal_beach_scene(_load_bgr(p))), p.name)
            else:
                missing.append(f"*{tag}*")
        if missing:
            self.skipTest(f"missing private live capture(s): {', '.join(missing)}")

    def test_r7_4_multiview_verify_reject_defers_watchdog_from_loop_start(self):
        cf_mod = _import_coastal_fishing()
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


if __name__ == "__main__":
    unittest.main()

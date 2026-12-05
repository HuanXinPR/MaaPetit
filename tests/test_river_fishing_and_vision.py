"""Unit tests for `river_fishing` task & `river_vision` freshwater day/night detection."""
from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
TESTS_DIR = ROOT / "tests"
for _entry in (str(ROOT), str(AGENT_DIR), str(TESTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import test_npc_chat as _base  # noqa: E402,F401
import registration  # noqa: E402
from agent.action import river_fishing as rf  # noqa: E402


def _load_mcp_server():
    spec = importlib.util.spec_from_file_location("maapetit_mcp_server_rf", ROOT / "ai" / "mcp_server.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRiverFishingParamsAndConfig(unittest.TestCase):
    def test_action_registered(self):
        self.assertIn("maapetit.river_fishing", registration._ACTION_TYPES)
        self.assertIs(registration._ACTION_TYPES["maapetit.river_fishing"], rf.RiverFishingAction)

    def test_parse_river_fishing_params_defaults_and_validation(self):
        cfg = rf.parse_river_fishing_params(None)
        self.assertEqual(cfg.max_catches, 50)
        self.assertEqual(cfg.bite_timeout, 18.0)
        self.assertEqual(cfg.reel_timeout, 45.0)
        self.assertTrue(cfg.auto_eat)
        self.assertTrue(cfg.record_harvest)
        self.assertEqual(cfg.river_offset_px, 120.0)
        self.assertEqual(cfg.nav_mode, "none")
        self.assertEqual(cfg.nav_target, "")

        custom = rf.parse_river_fishing_params({
            "max_catches": 0,
            "bite_timeout": 25,
            "reel_timeout": 60,
            "auto_eat": False,
            "record_harvest": "false",
            "river_offset_px": 95,
            "nav_mode": "house",
            "nav_target": "  云果的小屋 ",
        })
        self.assertEqual(custom.max_catches, 0)
        self.assertEqual(custom.bite_timeout, 25.0)
        self.assertEqual(custom.reel_timeout, 60.0)
        self.assertFalse(custom.auto_eat)
        self.assertFalse(custom.record_harvest)
        self.assertEqual(custom.river_offset_px, 95.0)
        self.assertEqual(custom.nav_mode, "house")
        self.assertEqual(custom.nav_target, "云果的小屋")

        for bad in (
            {"max_catches": -1},
            {"max_catches": 501},
            {"max_catches": True},
            {"max_catches": 1.5},
            {"bite_timeout": 7.5},
            {"bite_timeout": 41.0},
            {"reel_timeout": 14.0},
            {"reel_timeout": 61.0},
            {"river_offset_px": 69.0},
            {"river_offset_px": 221.0},
            {"nav_mode": "teleport"},
            {"auto_eat": "maybe"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rf.parse_river_fishing_params(bad)

    def test_empty_nav_target_logs_hint_and_does_not_fail(self):
        logs: list[str] = []

        class FakeRT:
            stopped = False

            def log(self, msg: str, **kw) -> None:
                del kw
                logs.append(msg)

        cfg = rf.parse_river_fishing_params({"nav_mode": "facility", "nav_target": ""})
        rf._navigate_to_anchor(FakeRT(), cfg)
        self.assertTrue(any("未填写锚点名称" in m and "设施" in m for m in logs))

    def test_config_utf8_no_bom_and_mcp_discovery(self):
        for rel in ("tasks/Fishing.json", "resource/pipeline/common.json"):
            raw = (ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{rel} has UTF-8 BOM")
            json.loads(raw.decode("utf-8"))

        common = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))
        node = common["MaaPetit_RiverFishing"]
        self.assertEqual(node["custom_action"], "maapetit.river_fishing")
        self.assertEqual(node["timeout"], 7200000)
        self.assertEqual(node["custom_action_param"]["max_catches"], 50)
        self.assertEqual(node["custom_action_param"]["river_offset_px"], 120.0)
        self.assertEqual(node["custom_action_param"]["nav_mode"], "none")
        self.assertEqual(node["custom_action_param"]["nav_target"], "")
        self.assertEqual(node["custom_action_param"]["patrol_mode"], "by_catches")
        self.assertEqual(node["custom_action_param"]["patrol_minutes"], 8.0)
        self.assertTrue(node["custom_action_param"]["auto_find_river"])

        mcp = _load_mcp_server()
        tasks = mcp.list_tasks({})
        names = [t["name"] for t in tasks]
        self.assertIn("fishing_river", names)
        self.assertEqual(names.index("fishing_river"), names.index("fishing_coastal") + 1)

        entry = next(t for t in tasks if t["name"] == "fishing_river")
        self.assertEqual(entry["label"], "河流巡逻自动钓鱼")
        self.assertEqual(entry["group"], ["periodic"])
        self.assertFalse(entry["default_enabled"])
        expected_opts = [
            "RiverFishing_MaxCatches",
            "RiverFishing_PatrolMode",
            "RiverFishing_PatrolMinutes",
            "RiverFishing_AutoFindRiver",
            "RiverFishing_NavMode",
            "RiverFishing_NavTarget",
            "RiverFishing_AutoEat",
            "RiverFishing_RecordHarvest",
        ]
        self.assertEqual(entry["options"], expected_opts)

        opts = {o["key"]: o for o in mcp.get_task_options({"task": "fishing_river"})["options"]}
        self.assertEqual([c["name"] for c in opts["RiverFishing_MaxCatches"]["cases"]], ["10", "20", "50", "100", "0"])
        self.assertEqual(opts["RiverFishing_MaxCatches"]["default"], "50")
        self.assertEqual([c["name"] for c in opts["RiverFishing_PatrolMode"]["cases"]], ["by_catches", "single_pass", "one_way"])
        self.assertEqual(opts["RiverFishing_PatrolMode"]["default"], "by_catches")
        self.assertEqual([c["name"] for c in opts["RiverFishing_PatrolMinutes"]["cases"]], ["5", "8", "12", "15", "0"])
        self.assertEqual(opts["RiverFishing_PatrolMinutes"]["default"], "8")
        self.assertEqual(opts["RiverFishing_AutoFindRiver"]["type"], "switch")
        self.assertEqual(opts["RiverFishing_AutoFindRiver"]["default"], "Yes")
        self.assertEqual([c["name"] for c in opts["RiverFishing_NavMode"]["cases"]], ["none", "house", "facility", "resident"])
        self.assertEqual(opts["RiverFishing_NavMode"]["default"], "none")
        self.assertEqual(opts["RiverFishing_NavTarget"]["type"], "input")
        self.assertEqual(opts["RiverFishing_NavTarget"]["fields"][0]["default"], "")
        self.assertEqual(opts["RiverFishing_AutoEat"]["type"], "switch")
        self.assertEqual(opts["RiverFishing_AutoEat"]["default"], "Yes")
        self.assertEqual(opts["RiverFishing_RecordHarvest"]["type"], "switch")
        self.assertEqual(opts["RiverFishing_RecordHarvest"]["default"], "Yes")


class TestRiverVisionAndAimCallback(unittest.TestCase):
    @staticmethod
    def _require_cv2():
        import cv2
        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")
        import coastal_vision as cvmod
        import river_vision as rv
        return cv2, cvmod, rv

    def test_day_emerald_river_vs_grass_and_dark_fish(self):
        cv2, _, rv = self._require_cv2()
        # 白天暖绿草地：BGR=(30, 140, 75) -> H≈48, S≈200, V=140, G-R=65, R-B=45
        bgr = np.full((720, 1280, 3), (30, 140, 75), dtype=np.uint8)
        # 白天翡翠淡水河（右侧）：BGR=(80, 140, 82) -> H≈59, S≈109, V=140, B/G=0.57, G-R=58, B-R=-2
        bgr[90:640, 760:1180] = (80, 140, 82)
        # 白天暗色河鱼：BGR=(64, 55, 8) -> H=95, S=225, V=64
        cv2.ellipse(bgr, (940, 310), (24, 12), 10, 0, 360, (64, 55, 8), -1)

        water = rv.segment_river_water(bgr)
        self.assertEqual(rv.detect_river_side(bgr, water_mask=water), "right")
        # 左侧草地必须零误报
        self.assertEqual(int(np.count_nonzero(water[120:600, :680])), 0)
        self.assertGreater(int(np.count_nonzero(water[120:600, 770:1170])), 180000)

        fish = rv.detect_river_fish_shadows(bgr, water_mask=water)
        self.assertEqual(len(fish), 1)
        self.assertFalse(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 940.0, delta=6.0)
        self.assertAlmostEqual(fish[0].cy, 310.0, delta=6.0)

        # analyze_river_bank：河岸左边缘在 x=760，target_edge_x = 640 + 120 = 760 -> steer_err_x ≈ 0
        bank = rv.analyze_river_bank(bgr, "right", desired_offset_px=120.0, water_mask=water)
        self.assertTrue(bank.has_ahead_coast)
        self.assertIsNotNone(bank.steer_err_x)
        self.assertAlmostEqual(bank.steer_err_x, 0.0, delta=8.0)

    def test_night_blue_river_vs_night_grass_and_bright_cyan_fish(self):
        cv2, _, rv = self._require_cv2()
        # 夜草：BGR=(56, 50, 16) -> H=95? 用真实 hexi_night 特性 H≈92, B-G=+6: BGR=(66, 60, 18) -> H=94; (62, 58, 16) -> H=92, B-G=4
        bgr = np.full((720, 1280, 3), (62, 58, 16), dtype=np.uint8)
        # 夜河（左侧）：BGR=(80, 49, 19) -> H=105, S=194, V=80, B-G=31, R/B=0.2375
        bgr[90:650, 90:520] = (80, 49, 19)
        # 暗夜亮青河鱼：BGR=(105, 66, 20) -> ΔB=+25, ΔG=+17, ΔR=+1
        cv2.ellipse(bgr, (320, 330), (24, 12), 0, 0, 360, (105, 66, 20), -1)

        water = rv.segment_river_water(bgr)
        self.assertEqual(rv.detect_river_side(bgr, water_mask=water), "left")
        # 右侧夜草必须零误报
        self.assertEqual(int(np.count_nonzero(water[120:600, 600:])), 0)

        fish = rv.detect_river_fish_shadows(bgr, water_mask=water)
        self.assertEqual(len(fish), 1)
        self.assertFalse(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 320.0, delta=6.0)

    def test_gold_rimmed_river_fish_detected(self):
        cv2, _, rv = self._require_cv2()
        bgr = np.full((720, 1280, 3), (30, 140, 75), dtype=np.uint8)
        bgr[90:640, 740:1200] = (80, 140, 82)
        # 金边轮廓：BGR=(28, 198, 240)
        cv2.ellipse(bgr, (960, 320), (22, 12), 0, 0, 360, (28, 198, 240), 4)
        water = rv.segment_river_water(bgr)
        fish = rv.detect_river_fish_shadows(bgr, water_mask=water)
        self.assertEqual(len(fish), 1)
        self.assertTrue(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 960.0, delta=6.0)

    def test_river_scene_motion_detects_grass_bank_scroll(self):
        cv2, _, rv = self._require_cv2()
        prev = np.full((720, 1280, 3), (30, 140, 75), dtype=np.uint8)
        prev[:, 760:] = (80, 140, 82)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[:, 760:] = 255
        # 在左侧高饱和绿草岸绘制花丛/石块纹理，模拟前进时纵向滚动
        for x in (180, 320, 460):
            for y in range(160, 540, 60):
                cv2.circle(prev, (x, y), 18, (25, 195, 120), -1)
        curr = np.roll(prev, 24, axis=0)
        curr[:, 760:] = (80, 140, 82)

        still_m = rv.river_scene_motion(prev, prev.copy(), water_side="right", water_mask=water)
        move_m = rv.river_scene_motion(prev, curr, water_side="right", water_mask=water)
        self.assertAlmostEqual(still_m, 0.0, places=4)
        self.assertGreater(move_m, 2.5)

    def test_aim_and_cast_reticle_custom_callbacks_and_default_compat(self):
        _, cvmod, _ = self._require_cv2()
        sig = inspect.signature(cvmod.aim_and_cast_reticle)
        self.assertIn("water_segmenter", sig.parameters)
        self.assertIn("fish_detector", sig.parameters)
        self.assertIsNone(sig.parameters["water_segmenter"].default)
        self.assertIsNone(sig.parameters["fish_detector"].default)
        self.assertEqual(sig.parameters["water_segmenter"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(sig.parameters["fish_detector"].kind, inspect.Parameter.KEYWORD_ONLY)

        calls = {"seg": 0, "det": 0}
        dummy_mask = np.zeros((720, 1280), dtype=np.uint8)
        dummy_fish = cvmod.FishShadow(cx=820.0, cy=320.0, area_px=300, peak_contrast=30.0, box=(800, 305, 40, 30), dist_to_player=190.0)

        def fake_seg(frame):
            del frame
            calls["seg"] += 1
            return dummy_mask

        def fake_det(frame, ocean_mask=None):
            del frame
            self.assertIs(ocean_mask, dummy_mask)
            calls["det"] += 1
            return [dummy_fish]

        class FakeAdapter:
            def release(self): pass
            def check(self): pass

        class FakeRT:
            stopped = False
            controller = object()
            def capture(self): return np.zeros((720, 1280, 3), dtype=np.uint8)
            def sleep(self, s): del s
            def log(self, m, **kw): del m, kw

        class FakeCoastal:
            def __init__(self):
                self.calls = 0

            def detect_cast_reticle(self, frame):
                del frame
                self.calls += 1
                # 8611a7e 实线命中前置秒放：第 1 帧返回 miss 验证自定义回调路由，第 2 帧返回 hit 立即抛竿。
                return cvmod.CastReticle(
                    state="miss" if self.calls == 1 else "hit",
                    cx=820, cy=320, score=0.95,
                    coverage=0.55 if self.calls == 1 else 0.88,
                    transitions=14 if self.calls == 1 else 2,
                    inner_bright=18,
                )

        import fishing_vision
        with (
            mock.patch.object(fishing_vision, "set_left_hold"),
            mock.patch("navigation.controller.relative_camera"),
        ):
            res = cvmod.aim_and_cast_reticle(
                FakeRT(), FakeAdapter(), FakeCoastal(), object(),
                mode="strict", initial_target=dummy_fish, ocean_side="right",
                water_segmenter=fake_seg, fish_detector=fake_det,
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertGreaterEqual(calls["seg"], 1)
        self.assertGreaterEqual(calls["det"], 1)

    def test_is_coastal_beach_scene_rejects_sand_and_ocean_accepts_rivers(self):
        _, _, rv = self._require_cv2()
        # 1. 大片金黄沙滩 -> 拒绝（True）
        sand_bgr = np.full((720, 1280, 3), (125, 195, 225), dtype=np.uint8)
        self.assertTrue(rv.is_coastal_beach_scene(sand_bgr))

        # 2. 大片深海 + 无草地（栈桥/礁石暗灰）-> 拒绝（True）
        ocean_bgr = np.full((720, 1280, 3), (90, 95, 100), dtype=np.uint8)
        ocean_bgr[95:640, 520:1260] = (135, 96, 6)
        self.assertTrue(rv.is_coastal_beach_scene(ocean_bgr))

        # 3. 白天翡翠河 + 暖绿草地 -> 放行（False）
        day_river = np.full((720, 1280, 3), (30, 140, 75), dtype=np.uint8)
        day_river[90:640, 760:1180] = (80, 140, 82)
        self.assertFalse(rv.is_coastal_beach_scene(day_river))

        # 4. 夜间深蓝河 + 暗青绿草地 -> 放行（False）
        night_river = np.full((720, 1280, 3), (38, 66, 36), dtype=np.uint8)
        night_river[90:640, 760:1180] = (108, 66, 32)
        self.assertFalse(rv.is_coastal_beach_scene(night_river))

    def test_parse_river_patrol_params(self):
        p_def = rf.parse_river_fishing_params("{}")
        self.assertEqual(p_def.patrol_mode, "by_catches")
        self.assertEqual(p_def.patrol_minutes, 8.0)
        self.assertTrue(p_def.auto_find_river)

        p_sp = rf.parse_river_fishing_params(json.dumps({
            "patrol_mode": "single_pass", "patrol_minutes": 12, "auto_find_river": False,
        }))
        self.assertEqual(p_sp.patrol_mode, "single_pass")
        self.assertEqual(p_sp.patrol_minutes, 12.0)
        self.assertFalse(p_sp.auto_find_river)

        with self.assertRaises(ValueError):
            rf.parse_river_fishing_params(json.dumps({"patrol_mode": "invalid_mode"}))

    def test_winter_snow_river_noon_and_warm_afternoon_not_beach(self):
        cv2, _, rv = self._require_cv2()
        # 1. 冬季正午暖白雪地（BGR=(147,175,171), H≈33, S≈41, V=175）+ 翠绿河水（BGR=(60,126,76), H≈53）
        noon = np.full((720, 1280, 3), (147, 175, 171), dtype=np.uint8)
        noon[120:460, 40:980] = (60, 126, 76)
        cv2.ellipse(noon, (420, 290), (24, 12), 0, 0, 360, (52, 64, 32), -1)
        self.assertFalse(rv.is_coastal_beach_scene(noon))
        w_noon = rv.segment_river_water(noon)
        self.assertGreater(int(np.count_nonzero(w_noon[140:440, 80:940])), 200_000)
        self.assertEqual(int(np.count_nonzero(w_noon[520:700, 100:1100])), 0)
        self.assertEqual(rv.describe_river_scene(noon)["mode"], "winter")
        fishes = rv.detect_river_fish_shadows(noon, water_mask=w_noon, use_yolo=False)
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 420.0, delta=8.0)

        # 2. 冬季下午暖光雪地（BGR=(132,165,166)）+ 橄榄绿河水（BGR=(51,114,76), H≈48）
        aft = np.full((720, 1280, 3), (132, 165, 166), dtype=np.uint8)
        aft[150:480, 620:1220] = (51, 114, 76)
        self.assertFalse(rv.is_coastal_beach_scene(aft))
        w_aft = rv.segment_river_water(aft)
        self.assertEqual(rv.detect_river_side(aft, water_mask=w_aft), "right")
        self.assertGreater(int(np.count_nonzero(w_aft[170:460, 660:1180])), 120_000)

        # 3. 冬季纯雪地无河（不能误报河流，也不能误报海滩）
        pure_snow = np.full((720, 1280, 3), (185, 210, 212), dtype=np.uint8)
        self.assertFalse(rv.is_coastal_beach_scene(pure_snow))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(pure_snow))), 0)

    def test_dialogue_bubble_on_green_grass_and_map_overlay_rejected(self):
        _, _, rv = self._require_cv2()
        # 1. 白天暗绿草地 + 大面积刺眼纯白/米白平坦对话气泡 -> 绝不误触发冬季雪地河流
        dlg = np.full((720, 1280, 3), (50, 118, 62), dtype=np.uint8)
        dlg[480:695, 190:1090] = (232, 240, 244)  # L≈240, Laplacian=0
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(dlg))), 0)

        # 2. 大地图底部深灰黑头像栏 -> 既不判河流也不判海滩
        map_f = np.full((720, 1280, 3), (38, 175, 110), dtype=np.uint8)
        map_f[90:520, 260:420] = (128, 122, 18)
        map_f[640:720, :] = (52, 56, 60)
        self.assertTrue(rv.is_map_overlay_frame(map_f))
        self.assertFalse(rv.is_coastal_beach_scene(map_f))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(map_f))), 0)

    def test_map_inland_river_strips_outer_ocean_and_scores_anchor(self):
        self._require_cv2()
        from navigation import map_river_nav as mrn

        # 合成大地图：四周深蓝大海 + 中间亮绿陆地 + 左侧纵向蜿蜒青绿内陆河（即使顶部连着外海也应剥离外海保留河道）
        m = np.full((720, 1280, 3), (125, 88, 14), dtype=np.uint8)  # 外海
        m[75:580, 160:1080] = (42, 188, 118)  # 岛屿绿草
        m[75:500, 330:382] = (126, 128, 18)   # 宽 52px 内陆河道
        m[640:720, :] = (52, 56, 60)          # 底栏
        rm = mrn.segment_map_inland_river(m)
        self.assertGreater(int(np.count_nonzero(rm[140:470, 332:380])), 9000)
        # 四周外海必须被剥离
        self.assertEqual(int(np.count_nonzero(rm[:, :130])), 0)
        self.assertEqual(int(np.count_nonzero(rm[:, 1100:])), 0)

        near_score = mrn.score_map_target_to_river(rm, (410.0, 290.0))
        far_score = mrn.score_map_target_to_river(rm, (820.0, 290.0))
        self.assertIsNotNone(near_score)
        self.assertIsNotNone(far_score)
        self.assertLess(near_score[0], 45.0)
        self.assertEqual(near_score[2], "西")
        self.assertGreater(far_score[0], 400.0)

        # 冬季雪地大地图 + 翠绿内陆河同样可提取
        wm = np.full((720, 1280, 3), (125, 88, 14), dtype=np.uint8)
        wm[75:580, 160:1080] = (196, 206, 204)
        wm[120:490, 330:380] = (60, 126, 76)
        wrm = mrn.segment_map_inland_river(wm)
        self.assertGreater(int(np.count_nonzero(wrm[140:470, 332:378])), 8000)
        self.assertEqual(int(np.count_nonzero(wrm[:, :130])), 0)

        # 无变化且无气泡时返回 None，不伪造地图中心 0px 假最近锚点
        self.assertIsNone(mrn.locate_selected_map_target(m, m.copy()))

        # 点击槽位前后帧差分定位新弹出白色标签气泡
        after = m.copy()
        after[230:272, 390:510] = (234, 240, 242)
        loc = mrn.locate_selected_map_target(m, after)
        self.assertIsNotNone(loc)
        tx, ty = loc
        self.assertAlmostEqual(tx, 450.0, delta=12.0)
        self.assertAlmostEqual(ty, 294.0, delta=14.0)

        # 仅接触右侧视口边缘的宽阔外海也必须被剥离
        right_sea = np.full((720, 1280, 3), (42, 188, 118), dtype=np.uint8)
        right_sea[60:510, 820:1010] = (125, 88, 14)
        self.assertEqual(int(np.count_nonzero(mrn.segment_map_inland_river(right_sea))), 0)

    def test_fish_onnx_graceful_fallback_and_merge_dedupe(self):
        _, cvmod, _ = self._require_cv2()
        import fish_onnx

        fish_onnx.reset_fish_onnx_cache()
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        missing = ROOT / "resource" / "model" / "fishing" / "__nonexistent__.onnx"
        self.assertEqual(fish_onnx.detect_fish_onnx(dummy, model_path=missing), [])
        fish_onnx.reset_fish_onnx_cache()

        with mock.patch.object(fish_onnx, "_load_net", return_value=object()):
            with self.assertRaises(ValueError):
                fish_onnx.detect_fish_onnx(dummy, water_mask=np.zeros((100, 100), dtype=np.uint8))

        a = cvmod.FishShadow(cx=300.0, cy=250.0, area_px=300, peak_contrast=40.0, box=(285, 240, 30, 20), dist_to_player=380.0, is_gold=True)
        dup = cvmod.FishShadow(cx=315.0, cy=258.0, area_px=260, peak_contrast=82.0, box=(300, 248, 30, 20), dist_to_player=365.0, is_gold=False)
        far = cvmod.FishShadow(cx=1090.0, cy=547.0, area_px=900, peak_contrast=90.3, box=(1066, 512, 48, 71), dist_to_player=467.0, is_gold=False)
        merged = fish_onnx.merge_fish_shadows([a], [dup, far], dist_px=42.0)
        self.assertEqual(len(merged), 2)
        self.assertTrue(merged[0].is_gold)
        self.assertAlmostEqual(merged[1].cx, 1090.0)

    def test_time_of_day_illuminant_adaptation_across_river_ocean_map_and_red_line(self):
        cv2, cvmod, rv = self._require_cv2()
        import fishing_vision as fv
        import illuminant as ill
        from navigation import map_river_nav as mrn

        # 1. 冬季雪地河流在 6 种极端时段乘性色偏下均应保持识别为内陆河且不误判海滩
        base_river = np.full((720, 1280, 3), (147, 175, 171), dtype=np.uint8)
        base_river[130:470, 80:1040] = (58, 124, 75)
        for label, mul in (
            ("golden_hour", (0.72, 0.88, 1.22)),
            ("heavy_sunset", (0.48, 0.70, 1.30)),
            ("pink_dusk", (0.88, 0.72, 1.24)),
            ("blue_twilight", (1.28, 0.90, 0.68)),
            ("dark_moonlight", (0.85, 0.62, 0.44)),
            ("overcast_dawn", (1.12, 1.02, 0.86)),
        ):
            with self.subTest(illuminant=label):
                tinted = np.clip(base_river.astype(np.float32) * np.array(mul, np.float32), 0, 255).astype(np.uint8)
                self.assertFalse(rv.is_coastal_beach_scene(tinted), f"{label} misclassified as beach")
                w = rv.segment_river_water(tinted)
                self.assertGreater(int(np.count_nonzero(w)), 120_000, f"{label} lost river mask")

        # 2. 强日落橘红大海（采用 16:56 真实实测 BGR：沙滩 (57,67,154)、海面 (74,78,123)、天空 (72,129,232)）
        sunset_sea = np.full((720, 1280, 3), (57, 67, 154), dtype=np.uint8)
        sunset_sea[120:460, 560:1240] = (74, 78, 123)
        sunset_sea[:120, :] = (72, 129, 232)
        ocean = cvmod.segment_open_ocean(sunset_sea)
        self.assertGreater(int(np.count_nonzero(ocean[140:440, 580:1220])), 80_000)
        self.assertEqual(int(np.count_nonzero(ocean[520:700, 100:460])), 0)

        # 3. 强日落下低饱和粉紫浪花细线不应误报为红线，而高亮发光纯红线仍应检出
        sunset_bg = np.full((720, 1280, 3), (58, 86, 175), dtype=np.uint8)
        cv2.line(sunset_bg, (380, 380), (620, 390), (112, 74, 138), 2)  # 粉紫浪花（V=138, S≈118）
        self.assertFalse(fv.FishingVision.has_red_line(sunset_bg))
        cv2.line(sunset_bg, (380, 240), (620, 320), (48, 32, 248), 2)   # 真实高亮发光红线（V=248）
        self.assertTrue(fv.FishingVision.has_red_line(sunset_bg))

        # 4. 重度日落冬季雪地大地图仍能提取内陆河道并剥离外海
        wm = np.full((720, 1280, 3), (125, 88, 14), dtype=np.uint8)
        wm[75:580, 160:1080] = (192, 202, 200)
        wm[120:490, 330:382] = (58, 124, 75)
        wm_sun = np.clip(wm.astype(np.float32) * np.array([0.52, 0.72, 1.28], np.float32), 0, 255).astype(np.uint8)
        self.assertGreater(int(np.count_nonzero(mrn.segment_map_inland_river(wm_sun))), 5000)

        # 5. TemporalIlluminantEMA 应对单帧突变限幅平滑
        ema = ill.TemporalIlluminantEMA(alpha=0.10, max_step_ratio=0.10)
        ema.update(np.full((180, 320, 3), (150, 150, 150), dtype=np.uint8))
        ema.update(np.full((180, 320, 3), (20, 20, 240), dtype=np.uint8))
        rb, rg, rr = ema.ref_bgr
        self.assertGreater(rb, 145.0)
        self.assertLess(rr, 155.0)


if __name__ == "__main__":
    unittest.main()

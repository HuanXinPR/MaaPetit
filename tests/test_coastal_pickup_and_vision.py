"""Unit tests for `coastal_pickup` task & `coastal_vision` day/night/gold fish detection."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
TESTS_DIR = ROOT / "tests"
for _entry in (str(ROOT), str(AGENT_DIR), str(TESTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import test_npc_chat as _base  # noqa: E402,F401  (installs optional cv2/maa stubs if absent)
import registration  # noqa: E402
from agent.action import coastal_pickup as cp  # noqa: E402


def _load_mcp_server():
    spec = importlib.util.spec_from_file_location("maapetit_mcp_server_cp", ROOT / "ai" / "mcp_server.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _VirtualClock:
    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class TestCoastalPickupLogic(unittest.TestCase):
    def test_action_registered(self):
        self.assertIn("maapetit.coastal_pickup", registration._ACTION_TYPES)
        self.assertIs(registration._ACTION_TYPES["maapetit.coastal_pickup"], cp.CoastalPickupAction)

    def test_parse_coastal_pickup_params_defaults_and_bounds(self):
        cfg = cp.parse_coastal_pickup_params(None)
        self.assertEqual(cfg.filter_mode, "shell_coral")
        self.assertEqual(cfg.patrol_minutes, 5.0)
        self.assertEqual(cfg.interval_minutes, 30.0)
        self.assertEqual(cfg.max_cycles, 0)
        self.assertEqual(cfg.beach_offset_px, 225.0)
        self.assertTrue(cfg.auto_jump)

        custom = cp.parse_coastal_pickup_params({
            "filter_mode": "coral_only",
            "patrol_minutes": 0,
            "interval_minutes": 720,
            "max_cycles": 100,
            "beach_offset_px": 185,
            "auto_jump": False,
        })
        self.assertEqual(custom.filter_mode, "coral_only")
        self.assertEqual(custom.patrol_minutes, 0.0)
        self.assertEqual(custom.interval_minutes, 720.0)
        self.assertEqual(custom.max_cycles, 100)
        self.assertEqual(custom.beach_offset_px, 185.0)
        self.assertFalse(custom.auto_jump)

        for bad in (
            {"filter_mode": "invalid"},
            {"patrol_minutes": -0.1},
            {"patrol_minutes": 181.0},
            {"patrol_minutes": True},
            {"interval_minutes": -1},
            {"interval_minutes": 721},
            {"max_cycles": -1},
            {"max_cycles": 101},
            {"max_cycles": 1.5},
            {"max_cycles": True},
            {"beach_offset_px": 119.0},
            {"beach_offset_px": 341.0},
            {"auto_jump": "maybe"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cp.parse_coastal_pickup_params(bad)

    def test_classify_beach_item_label_all_modes(self):
        # shell_coral 默认模式
        self.assertEqual(cp.classify_beach_item_label(["贝 壳"], "shell_coral"), "shell")
        self.assertEqual(cp.classify_beach_item_label(["碎贝壳 x1"], "shell_coral"), "shell")
        self.assertEqual(cp.classify_beach_item_label(["珊瑚枝"], "shell_coral"), "coral")
        self.assertEqual(cp.classify_beach_item_label(["杂草"], "shell_coral"), "reject")
        self.assertEqual(cp.classify_beach_item_label(["雪球"], "shell_coral"), "reject")
        self.assertEqual(cp.classify_beach_item_label(["仙人掌纤维"], "shell_coral"), "reject")
        self.assertEqual(cp.classify_beach_item_label(["未知气泡"], "shell_coral"), "unknown")
        self.assertEqual(cp.classify_beach_item_label([], "shell_coral"), "unknown")

        # shell_only / coral_only 互斥拒绝
        self.assertEqual(cp.classify_beach_item_label(["碎贝壳"], "shell_only"), "shell")
        self.assertEqual(cp.classify_beach_item_label(["珊瑚枝"], "shell_only"), "reject")
        self.assertEqual(cp.classify_beach_item_label(["珊瑚"], "coral_only"), "coral")
        self.assertEqual(cp.classify_beach_item_label(["贝壳"], "coral_only"), "reject")

        # all_coastal：仅屏蔽雪球，贝壳/珊瑚归类，其余归 other
        self.assertEqual(cp.classify_beach_item_label(["雪球"], "all_coastal"), "reject")
        self.assertEqual(cp.classify_beach_item_label(["贝壳"], "all_coastal"), "shell")
        self.assertEqual(cp.classify_beach_item_label(["珊瑚枝"], "all_coastal"), "coral")
        self.assertEqual(cp.classify_beach_item_label(["碎木"], "all_coastal"), "other")
        self.assertEqual(cp.classify_beach_item_label([], "all_coastal"), "other")

    def test_lane_offset_px_alternation_and_clamping(self):
        self.assertEqual(cp.lane_offset_px(225.0, 0), 190.0)
        self.assertEqual(cp.lane_offset_px(225.0, 1), 260.0)
        self.assertEqual(cp.lane_offset_px(225.0, 2), 190.0)
        self.assertEqual(cp.lane_offset_px(150.0, 0), 140.0)
        self.assertEqual(cp.lane_offset_px(150.0, 1), 185.0)
        self.assertEqual(cp.lane_offset_px(295.0, 0), 260.0)
        self.assertEqual(cp.lane_offset_px(295.0, 1), 310.0)

    def test_wait_pickup_interval_countdown_logs_and_early_stop(self):
        # 12 分钟等待：在第 5 分钟（剩 7 分钟）和第 10 分钟（剩 2 分钟）打印 2 次倒计时日志。
        clock = _VirtualClock()
        logs: list[str] = []
        done = cp.wait_pickup_interval(
            12.0,
            is_stopped=lambda: False,
            sleep_fn=clock.sleep,
            clock=clock,
            log_fn=logs.append,
        )
        self.assertTrue(done)
        self.assertAlmostEqual(clock.now, 720.0)
        self.assertEqual(len(logs), 2)
        self.assertIn("7 分钟", logs[0])
        self.assertIn("2 分钟", logs[1])

        # 提前 stopped 立即返回 False
        clock2 = _VirtualClock()
        logs2: list[str] = []
        stopped = {"flag": False}

        def stop_after_3s(dt: float) -> None:
            clock2.sleep(dt)
            if clock2.now >= 3.0:
                stopped["flag"] = True

        done2 = cp.wait_pickup_interval(
            30.0,
            is_stopped=lambda: stopped["flag"],
            sleep_fn=stop_after_3s,
            clock=clock2,
            log_fn=logs2.append,
        )
        self.assertFalse(done2)
        self.assertAlmostEqual(clock2.now, 3.0)
        self.assertEqual(logs2, [])

    def test_config_utf8_no_bom_and_mcp_discovery(self):
        for rel in ("tasks/Fishing.json", "resource/pipeline/common.json", "interface.json"):
            raw = (ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{rel} has UTF-8 BOM")
            json.loads(raw.decode("utf-8"))

        common = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))
        node = common["MaaPetit_CoastalPickup"]
        self.assertEqual(node["custom_action"], "maapetit.coastal_pickup")
        self.assertEqual(node["timeout"], 28800000)
        self.assertEqual(node["custom_action_param"]["filter_mode"], "shell_coral")
        self.assertEqual(node["custom_action_param"]["patrol_minutes"], 5.0)
        self.assertEqual(node["custom_action_param"]["interval_minutes"], 30.0)
        self.assertEqual(node["custom_action_param"]["max_cycles"], 0)
        self.assertEqual(node["custom_action_param"]["beach_offset_px"], 225.0)
        self.assertTrue(node["custom_action_param"]["auto_jump"])
        self.assertEqual(node["custom_action_param"]["patrol_mode"], "scheduled")
        self.assertTrue(node["custom_action_param"]["auto_return_coast"])

        cf_node = common["MaaPetit_CoastalFishing"]
        self.assertEqual(cf_node["custom_action_param"]["coast_offset_px"], 165.0)
        self.assertEqual(cf_node["custom_action_param"]["patrol_mode"], "unlimited")
        self.assertEqual(cf_node["custom_action_param"]["patrol_minutes"], 10.0)
        self.assertTrue(cf_node["custom_action_param"]["auto_return_coast"])

        mcp = _load_mcp_server()
        tasks = mcp.list_tasks({})
        entry = next((t for t in tasks if t["name"] == "coastal_pickup"), None)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["label"], "定时捡贝壳和珊瑚枝")
        self.assertEqual(entry["group"], ["periodic"])
        self.assertFalse(entry["default_enabled"])
        expected_opts = [
            "CoastalPickup_Filter",
            "CoastalPickup_PatrolMode",
            "CoastalPickup_AutoReturnCoast",
            "CoastalPickup_PatrolMin",
            "CoastalPickup_IntervalMin",
            "CoastalPickup_MaxCycles",
            "CoastalPickup_Offset",
        ]
        self.assertEqual(entry["options"], expected_opts)

        opts = {o["key"]: o for o in mcp.get_task_options({"task": "coastal_pickup"})["options"]}
        self.assertEqual([c["name"] for c in opts["CoastalPickup_Filter"]["cases"]], ["shell_coral", "shell_only", "coral_only", "all_coastal"])
        self.assertEqual(opts["CoastalPickup_Filter"]["default"], "shell_coral")
        self.assertEqual([c["name"] for c in opts["CoastalPickup_PatrolMode"]["cases"]], ["scheduled", "single_pass", "one_way"])
        self.assertEqual(opts["CoastalPickup_PatrolMode"]["default"], "scheduled")
        self.assertEqual(opts["CoastalPickup_AutoReturnCoast"]["type"], "switch")
        self.assertEqual(opts["CoastalPickup_AutoReturnCoast"]["default"], "Yes")
        self.assertEqual([c["name"] for c in opts["CoastalPickup_PatrolMin"]["cases"]], ["2", "3", "5", "8", "10", "0"])
        self.assertEqual(opts["CoastalPickup_PatrolMin"]["default"], "5")
        self.assertEqual([c["name"] for c in opts["CoastalPickup_IntervalMin"]["cases"]], ["0", "10", "15", "30", "60"])
        self.assertEqual(opts["CoastalPickup_IntervalMin"]["default"], "30")
        self.assertEqual([c["name"] for c in opts["CoastalPickup_MaxCycles"]["cases"]], ["1", "3", "6", "12", "0"])
        self.assertEqual(opts["CoastalPickup_MaxCycles"]["default"], "0")
        self.assertEqual([c["name"] for c in opts["CoastalPickup_Offset"]["cases"]], ["185", "225", "275"])
        self.assertEqual(opts["CoastalPickup_Offset"]["default"], "225")


class TestCoastalVisionEnhanced(unittest.TestCase):
    @staticmethod
    def _require_cv2():
        import cv2
        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")
        import coastal_vision as cvmod
        return cv2, cvmod

    def test_day_dark_fish_detected(self):
        cv2, cvmod = self._require_cv2()
        # 白天深海（右侧）：BGR=(135, 96, 6) -> H=99, S=244, V=135, R/B=0.044
        bgr = np.full((720, 1280, 3), (120, 165, 195), dtype=np.uint8)
        bgr[95:640, 520:1260] = (135, 96, 6)
        # 暗靛蓝鱼影：BGR=(92, 46, 12) -> H=107 (+8), dG=50, dV=43, B-G=46
        cv2.ellipse(bgr, (820, 310), (26, 14), 15, 0, 360, (92, 46, 12), -1)
        ocean = cvmod.segment_open_ocean(bgr)
        self.assertEqual(cvmod.detect_ocean_side(bgr, ocean_mask=ocean), "right")
        fish = cvmod.detect_fish_shadows(bgr, ocean_mask=ocean)
        self.assertEqual(len(fish), 1)
        self.assertFalse(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 820.0, delta=6.0)
        self.assertAlmostEqual(fish[0].cy, 310.0, delta=6.0)

    def test_night_bright_cyan_fish_detected_and_edge_ripple_rejected(self):
        cv2, cvmod = self._require_cv2()
        # 暗夜深海（R/B = 19/79 = 0.2405，验证 r_ratio <= 0.27 放宽生效）
        bgr = np.full((720, 1280, 3), (38, 40, 44), dtype=np.uint8)
        bgr[95:660, 10:1270] = (79, 48, 19)
        # 中央真鱼：亮青且 R 几乎不变 BGR=(104, 65, 20) -> ΔB=+25, ΔG=+17, ΔR=+1
        cv2.ellipse(bgr, (680, 300), (26, 14), 0, 0, 360, (104, 65, 20), -1)
        # 左右边缘亮波纹（x < 65 与 x >= w - 65）必须被过滤
        cv2.ellipse(bgr, (35, 300), (24, 14), 0, 0, 360, (106, 67, 20), -1)
        cv2.ellipse(bgr, (1245, 300), (24, 14), 0, 0, 360, (106, 67, 20), -1)
        # 高红抬升浪花/白沫（ΔR = +14 > 5.5）必须被拒绝
        cv2.ellipse(bgr, (450, 300), (24, 14), 0, 0, 360, (112, 74, 33), -1)

        ocean = cvmod.segment_open_ocean(bgr)
        self.assertGreater(int(np.count_nonzero(ocean)), 600000)
        fish = cvmod.detect_fish_shadows(bgr, ocean_mask=ocean)
        self.assertEqual(len(fish), 1)
        self.assertFalse(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 680.0, delta=6.0)
        self.assertAlmostEqual(fish[0].cy, 300.0, delta=6.0)

    def test_gold_rimmed_fish_detected(self):
        cv2, cvmod = self._require_cv2()
        bgr = np.full((720, 1280, 3), (120, 165, 195), dtype=np.uint8)
        bgr[95:640, 520:1260] = (128, 86, 8)
        # 金边轮廓：BGR=(30, 195, 235) -> H≈24, S≈222, V=235, R-B=205, G-B=165
        cv2.ellipse(bgr, (780, 320), (24, 14), 0, 0, 360, (30, 195, 235), 4)
        ocean = cvmod.segment_open_ocean(bgr)
        fish = cvmod.detect_fish_shadows(bgr, ocean_mask=ocean)
        self.assertEqual(len(fish), 1)
        self.assertTrue(fish[0].is_gold)
        self.assertAlmostEqual(fish[0].cx, 780.0, delta=6.0)

    def test_dark_plaza_and_shallow_green_coral_rejected(self):
        _, cvmod = self._require_cv2()
        # 暗色广场
        plaza = np.full((720, 1280, 3), (52, 42, 34), dtype=np.uint8)
        plaza_mask = cvmod.segment_open_ocean(plaza)
        self.assertIsNone(cvmod.detect_ocean_side(plaza, ocean_mask=plaza_mask))
        self.assertEqual(int(np.count_nonzero(plaza_mask)), 0)
        self.assertEqual(cvmod.detect_fish_shadows(plaza, ocean_mask=plaza_mask), [])

        # 浅滩绿色珊瑚（H=92, B-G=8）被收紧后的 hh>=93 & B-G>=12 排除
        coral = np.full((720, 1280, 3), (120, 112, 10), dtype=np.uint8)
        coral_mask = cvmod.segment_open_ocean(coral)
        self.assertEqual(int(np.count_nonzero(coral_mask)), 0)

    def test_fish_target_quality_normalize_and_select(self):
        _, cvmod = self._require_cv2()
        self.assertEqual(cvmod.normalize_fish_target_quality(None), "all")
        self.assertEqual(cvmod.normalize_fish_target_quality("GOLD_PRIORITY"), "gold_priority")
        self.assertEqual(cvmod.normalize_fish_target_quality("gold_only"), "gold_only")
        self.assertEqual(cvmod.normalize_fish_target_quality("invalid"), "all")

        n1 = cvmod.FishShadow(cx=100, cy=200, area_px=200, peak_contrast=20, box=(90, 190, 20, 20), dist_to_player=100, is_gold=False)
        g1 = cvmod.FishShadow(cx=300, cy=200, area_px=200, peak_contrast=20, box=(290, 190, 20, 20), dist_to_player=220, is_gold=True)
        n2 = cvmod.FishShadow(cx=150, cy=200, area_px=200, peak_contrast=20, box=(140, 190, 20, 20), dist_to_player=140, is_gold=False)
        g2 = cvmod.FishShadow(cx=350, cy=200, area_px=200, peak_contrast=20, box=(340, 190, 20, 20), dist_to_player=260, is_gold=True)
        items = [n1, g1, n2, g2]
        self.assertEqual(cvmod.select_fish_shadows(items, "all"), [n1, g1, n2, g2])
        self.assertEqual(cvmod.select_fish_shadows(items, "gold_priority"), [g1, g2, n1, n2])
        self.assertEqual(cvmod.select_fish_shadows(items, "gold_only"), [g1, g2])

    def test_overcast_muted_ocean_fallback_and_night_strict_preserved(self):
        _, cvmod = self._require_cv2()
        # 阴天/降雪/雾面海水：BGR=(160, 120, 56) -> R/B=0.35 > 0.27, S≈166, H≈108, B-G=40
        overcast = np.full((720, 1280, 3), (140, 150, 160), dtype=np.uint8)
        overcast[110:610, 660:1240] = (160, 120, 56)
        om = cvmod.segment_open_ocean(overcast)
        self.assertEqual(cvmod.detect_ocean_side(overcast, ocean_mask=om), "right")
        self.assertGreater(int(np.count_nonzero(om)), 100000)

        # 暗夜深海：BGR=(79, 48, 19) -> R/B=0.2405 <= 0.27，继续命中 strict_seed
        night = np.full((720, 1280, 3), (40, 35, 30), dtype=np.uint8)
        night[110:610, 40:600] = (79, 48, 19)
        nm = cvmod.segment_open_ocean(night)
        self.assertEqual(cvmod.detect_ocean_side(night, ocean_mask=nm), "left")
        self.assertGreater(int(np.count_nonzero(nm)), 100000)

        # 浅滩绿色珊瑚仍被拒绝
        coral = np.full((720, 1280, 3), (120, 112, 10), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(coral))), 0)

    def test_coastal_shore_water_detects_noon_shallow_surf_and_rejects_plaza(self):
        self._require_cv2()
        import coastal_vision as cvmod

        # 1. 正午金色沙滩 + 右侧平滑浅色浪线（无深蓝海水）：钓鱼 segment_open_ocean 仍为 0，
        #    巡滩 segment_coastal_shore_water 准确识别右侧海岸并给出向右纠偏。
        noon = np.full((720, 1280, 3), (100, 164, 215), dtype=np.uint8)
        noon[:, 900:] = (180, 202, 202)
        self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(noon))), 0)
        shore = cvmod.segment_coastal_shore_water(noon)
        self.assertEqual(cvmod.detect_ocean_side(noon, ocean_mask=shore), "right")
        coast = cvmod.analyze_coastline(noon, "right", desired_offset_px=190.0, ocean_mask=shore)
        self.assertIsNotNone(coast.ahead_x)
        # 15×15 Laplacian 平滑核在锐利阶跃边上存在 7px 半宽收缩（实测 907.0）。
        self.assertAlmostEqual(coast.ahead_x, 900.0, delta=10.0)
        self.assertGreater(coast.steer_err_x, 50.0)

        # 2. 浅滩浪线 + 远端深蓝海区共存时，并集掩码保持边线锁定在同一浪线（不跳变到 1120）。
        mixed = noon.copy()
        mixed[:, 1120:] = (210, 125, 25)
        mixed_mask = cvmod.segment_coastal_shore_water(mixed)
        mixed_coast = cvmod.analyze_coastline(mixed, "right", desired_offset_px=190.0, ocean_mask=mixed_mask)
        self.assertAlmostEqual(mixed_coast.ahead_x, coast.ahead_x, delta=2.0)

        # 3. 内陆城镇广场砖（S≈81, R-B≈54）+ 居中手机白框 / 右侧高纹理人行道均被拒绝。
        plaza = np.full((720, 1280, 3), (120, 160, 174), dtype=np.uint8)
        plaza[80:620, 110:488] = (212, 234, 236)
        plaza[:, 960:] = (200, 229, 231)
        plaza[::4, 960::4] = (150, 170, 175)
        self.assertEqual(int(np.count_nonzero(cvmod.segment_coastal_shore_water(plaza))), 0)

        # 4. 金色沙滩上的居中浅色卡片（不贴左右边）也被拒绝。
        card = np.full((720, 1280, 3), (100, 164, 215), dtype=np.uint8)
        card[140:580, 220:600] = (212, 234, 236)
        self.assertEqual(int(np.count_nonzero(cvmod.segment_coastal_shore_water(card))), 0)

    def test_fast_gaussian_and_split_reticle_move_invariants(self):
        self._require_cv2()
        import cv2
        import coastal_vision as cvmod

        # 低频渐变场上 4× 下采样高斯近似应与全分辨率 sigma=30 高度一致。
        yy, xx = np.mgrid[0:720, 0:1280].astype(np.float32)
        field = (80.0 + 40.0 * np.sin(xx / 180.0) + 30.0 * np.cos(yy / 150.0)).astype(np.float32)
        ref = cv2.GaussianBlur(field, (0, 0), sigmaX=30.0, sigmaY=30.0)
        approx = cvmod._fast_gaussian_sigma(field, sigma=30.0, scale=4)
        self.assertEqual(approx.shape, ref.shape)
        self.assertLess(float(np.max(np.abs(approx[60:-60, 60:-60] - ref[60:-60, 60:-60]))), 1.0)

        # 纵向大位移拆分为 <=2 段，每段严格满足 |dy| <= 260 且精确守恒总和。
        self.assertEqual(cvmod._split_reticle_move(0, 0), [])
        self.assertEqual(cvmod._split_reticle_move(300, 260), [(300, 260)])
        chunks = cvmod._split_reticle_move(517, -519, max_dy_chunk=260)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(sum(c[0] for c in chunks), 517)
        self.assertEqual(sum(c[1] for c in chunks), -519)
        self.assertTrue(all(abs(c[1]) <= 260 for c in chunks))

        # detect_cast_reticle 支持 hint_xy 参数并在无命中时安全返回 None。
        vis = cvmod.CoastalVision()
        blank = np.full((720, 1280, 3), (120, 70, 20), dtype=np.uint8)
        self.assertIsNone(vis.detect_cast_reticle(blank, hint_xy=(640, 300)))

    def test_fishing_rod_templates_and_ensure_equipped_integration(self):
        self._require_cv2()
        import fishing_vision as fv

        rod_tpl = ROOT / "resource" / "image" / "fishing" / "rod_action_icon.png"
        wheel_tpl = ROOT / "resource" / "image" / "fishing" / "wheel_rod_icon.png"
        self.assertTrue(rod_tpl.is_file())
        self.assertTrue(wheel_tpl.is_file())
        vis = fv.FishingVision()
        self.assertTrue(vis.rod_action_ready)
        self.assertIsNotNone(getattr(vis, "_wheel_rod_mask", None))

        # 模板缺失或已手持钓竿时应安全返回 True 且不发送按键。
        class _DummyVis:
            rod_action_ready = False
            wheel_rod_ready = False
            _wheel_rod_mask = None
            def is_fishing_rod_equipped(self, _f): return True
        class _DummyRT:
            stopped = False
            def capture(self): return np.zeros((720, 1280, 3), dtype=np.uint8)
            def log(self, *_a, **_kw): pass
        class _NoInputAdapter:
            def check(self): pass
            def release(self): pass
        self.assertTrue(fv.ensure_fishing_rod_equipped(_DummyRT(), _NoInputAdapter(), _DummyVis()))

        # 验证海岸与河流钓鱼动作均接入 ensure_fishing_rod_equipped 且无 coastal_samples 残留。
        cf_src = (ROOT / "agent" / "action" / "coastal_fishing.py").read_text(encoding="utf-8")
        rf_src = (ROOT / "agent" / "action" / "river_fishing.py").read_text(encoding="utf-8")
        self.assertIn("ensure_fishing_rod_equipped(", cf_src)
        self.assertIn("ensure_fishing_rod_equipped(", rf_src)
        self.assertNotIn("coastal_samples", cf_src)

    def test_interface_v018_disables_auto_update_and_telemetry_upload(self):
        import json, re

        raw_txt = (ROOT / "interface.json").read_text(encoding="utf-8")
        data = json.loads(raw_txt)
        self.assertEqual(data["version"], "0.1.8")
        self.assertFalse(data["auto_update_ui"])
        self.assertFalse(data["auto_update_maafw"])
        self.assertNotIn("mirrorchyan_rid", data)
        self.assertNotIn("mirrorchyan_multiplatform", data)
        self.assertTrue(data.get("github"))

        sentry = data["telemetry"]["sentry"]
        self.assertEqual(sentry["dsn"], "")
        self.assertFalse(sentry["tracing"])
        self.assertEqual(sentry["traces_sample_rate"], 0.0)
        self.assertEqual(sentry["node_trace_sample_rate"], 0.0)
        self.assertEqual(sentry["failure_attachments_sample_rate"], 0.0)
        self.assertNotIn("failure_upload_endpoint", sentry)
        self.assertNotIn("coastal_sample_endpoint", sentry)

        win_re = re.compile(data["controller"][0]["win32"]["window_regex"])
        for title in ("Petit Planet", "PetitPlanet", "星布谷地"):
            self.assertIsNotNone(win_re.fullmatch(title), title)

        self.assertFalse((ROOT / "agent" / "coastal_samples.py").exists())
        for rel in ("interface.json", "CHANGELOG.md", "agent/action/coastal_fishing.py"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("coastal_samples", txt, rel)
            self.assertNotIn("diagnostics.maanikki.cn", txt, rel)


class TestCoastalPatrolHelpers(unittest.TestCase):
    def test_bridge_glide_corridor_abort_inland_jump_and_antipingpong(self):
        from types import SimpleNamespace
        import coastal_patrol as cp

        dry_mask = np.zeros((720, 1280), dtype=np.uint8)
        wet_mask = np.zeros((720, 1280), dtype=np.uint8)
        wet_mask[230:410, 540:740] = 255  # 走廊 100% 深海（> 0.35）

        # 1. 稳定海岸建立 stable_ahead_x，丢海触发 3.0s 过桥保持，走廊深海 >0.35 提前中止。
        st = cp.CoastalBridgeState()
        ok_coast = SimpleNamespace(ocean_ratio=0.18, steer_err_x=0.0, ahead_x=820.0)
        lost_coast = SimpleNamespace(ocean_ratio=0.01, steer_err_x=None, ahead_x=None)
        self.assertEqual(cp.evaluate_bridge_glide(st, ok_coast, "right", dry_mask, now=10.0, walking=True), "normal")
        self.assertAlmostEqual(st.stable_ahead_x, 820.0)
        self.assertEqual(cp.evaluate_bridge_glide(st, lost_coast, "right", dry_mask, now=10.5, walking=True), "glide")
        self.assertAlmostEqual(st.bridge_glide_until, 13.5)
        self.assertEqual(cp.evaluate_bridge_glide(st, lost_coast, "right", dry_mask, now=11.5, walking=True), "glide")
        # 正前方出现大片深海：提前结束 glide，转 search 并计入 lost_coast_ticks。
        self.assertEqual(cp.evaluate_bridge_glide(st, lost_coast, "right", wet_mask, now=12.0, walking=True), "search")
        self.assertEqual(st.bridge_glide_until, 0.0)
        self.assertEqual(st.lost_coast_ticks, 1)

        # 2. 抗入海口 90° 内拐锁：海在右向左突跳 >165px、海在左向右突跳 >165px。
        self.assertTrue(cp.is_inland_ahead_jump("right", 820.0, 640.0))
        self.assertFalse(cp.is_inland_ahead_jump("right", 820.0, 995.0))
        self.assertTrue(cp.is_inland_ahead_jump("left", 420.0, 600.0))
        self.assertFalse(cp.is_inland_ahead_jump("left", 420.0, 240.0))
        st_jump = cp.CoastalBridgeState(stable_ahead_x=820.0)
        jump_coast = SimpleNamespace(ocean_ratio=0.16, steer_err_x=-40.0, ahead_x=620.0)
        self.assertEqual(cp.evaluate_bridge_glide(st_jump, jump_coast, "right", dry_mask, now=20.0, walking=True), "glide")

        # 3. 掉头 2.2s 防乒乓保护窗口 + 连续 14 tick 丢海触发 turn_around。
        st.on_turn_around(30.0)
        self.assertEqual(st.true_turnarounds, 1)
        self.assertEqual(cp.evaluate_bridge_glide(st, lost_coast, "left", dry_mask, now=31.0, walking=True), "search")
        self.assertEqual(st.lost_coast_ticks, 0)
        for i in range(cp.LOST_COAST_THRESHOLD - 1):
            res = cp.evaluate_bridge_glide(st, lost_coast, "left", dry_mask, now=33.0 + i * 0.1, walking=True)
            self.assertEqual(res, "search")
        self.assertEqual(
            cp.evaluate_bridge_glide(st, lost_coast, "left", dry_mask, now=35.0, walking=True),
            "turn_around",
        )

    def test_two_stage_bypass_origin_revisit_and_pass_done(self):
        from unittest import mock
        import coastal_patrol as cp

        class _FakeClock:
            def __init__(self):
                self.t = 100.0
            def monotonic(self):
                return self.t
            def advance(self, dt):
                self.t += dt

        clock = _FakeClock()

        class _FakeAdapter:
            def __init__(self):
                self.bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "Space"}
                self.events = []
            def release(self):
                self.events.append(("release", None))
            def _down(self, key):
                self.events.append(("down", key))
            def _up(self, key):
                self.events.append(("up", key))
            def wait(self, sec, restore=False):
                del restore
                clock.advance(sec)

        class _FakeRT:
            stopped = False
            def __init__(self):
                self.logs = []
            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def sleep(self, sec):
                clock.advance(sec)
            def log(self, msg, **kw):
                del kw
                self.logs.append(msg)

        st = cp.CoastalBridgeState()
        adapter = _FakeAdapter()
        rt = _FakeRT()
        dry = np.zeros((720, 1280), dtype=np.uint8)
        with mock.patch.object(cp, "task_time", clock):
            ok1, walk1 = cp.try_bypass_coastal_obstacle(
                rt, adapter, st, "right",
                segment_fn=lambda _f: dry,
                motion_fn=lambda *_a, **_kw: 5.0,
            )
            self.assertTrue(ok1)
            self.assertTrue(walk1)
            self.assertEqual(st.bypass_stage, 1)
            # 海在右 -> 向内陆即按 A（left）
            self.assertIn(("down", "A"), adapter.events)
            # 第 2 阶若横移位移 < 1.2 判定贴死，直接返回 False 交由掉头。
            ok2, walk2 = cp.try_bypass_coastal_obstacle(
                rt, adapter, st, "right",
                segment_fn=lambda _f: dry,
                motion_fn=lambda *_a, **_kw: 0.4,
            )
            self.assertFalse(ok2)
            self.assertFalse(walk2)
            self.assertEqual(st.bypass_stage, 2)
            # 第 3 次不再绕障。
            self.assertEqual(
                cp.try_bypass_coastal_obstacle(
                    rt, adapter, st, "right", segment_fn=lambda _f: dry, motion_fn=lambda *_a, **_kw: 9.0,
                ),
                (False, False),
            )
        # 连续正常行走 >= 4.5s 重置 bypass_stage。
        st.record_clean_walk(2.0)
        self.assertEqual(st.bypass_stage, 2)
        st.record_clean_walk(2.6)
        self.assertEqual(st.bypass_stage, 0)

        # 闭环 ORB 回访判定与 single_pass / one_way 退出条件。
        st_loop = cp.CoastalBridgeState(origin_feat="orig")
        self.assertFalse(cp.check_origin_revisit(st_loop, 60.0, "cur", lambda *_: (True, 0, 10, 20, 0.9), patrol_mode="single_pass"))
        self.assertFalse(cp.check_origin_revisit(st_loop, 76.0, "cur", lambda *_: (True, 0, 120, 20, 0.9), patrol_mode="single_pass"))
        self.assertFalse(cp.check_origin_revisit(st_loop, 77.0, "cur", lambda *_: (True, 0, 10, 20, 0.9), patrol_mode="single_pass"))
        self.assertTrue(cp.check_origin_revisit(st_loop, 78.5, "cur", lambda *_: (True, 0, 15, 20, 0.9), patrol_mode="single_pass"))
        self.assertIsNotNone(cp.check_patrol_pass_done("one_way", true_turnarounds=1, elapsed_s=20.0, patrol_minutes=10.0))
        self.assertIsNone(cp.check_patrol_pass_done("single_pass", true_turnarounds=1, elapsed_s=20.0, patrol_minutes=10.0))
        self.assertIsNotNone(cp.check_patrol_pass_done("single_pass", true_turnarounds=2, elapsed_s=20.0, patrol_minutes=10.0))
        self.assertIsNotNone(cp.check_patrol_pass_done("single_pass", true_turnarounds=0, elapsed_s=600.0, patrol_minutes=10.0))
        self.assertIsNone(cp.check_patrol_pass_done("unlimited", true_turnarounds=9, elapsed_s=9999.0, patrol_minutes=1.0))

        # 礁石死胡同防误清零：长基线 ORB 锚点 + 第 1 阶绕障撞墙直转 + 第 1 阶零横移立即放弃。
        fake_desc = np.ones((2, 32), dtype=np.uint8)
        f_a = type("_F", (), {"descriptors": fake_desc})()
        f_b = type("_F", (), {"descriptors": fake_desc})()
        st_wall = cp.CoastalBridgeState(bypass_stage=1, bypass_anchor_feat=f_a, cancelled_streak=2)
        self.assertTrue(cp.should_skip_bypass_on_wall(st_wall, f_b, lambda *_: (True, 20, 12.0, -40.0, 0.9)))
        # 18:05:36 回归：BYPASS_MIN_BREAKTHROUGH_DY_PX 提升至 95px，斜滑 dy=71/72px 仍判定贴墙直接掉头。
        self.assertTrue(cp.should_skip_bypass_on_wall(st_wall, f_b, lambda *_: (True, 20, 71.0, -103.0, 0.9)))
        self.assertFalse(cp.should_skip_bypass_on_wall(st_wall, f_b, lambda *_: (True, 20, 105.0, 5.0, 0.9)))
        self.assertFalse(cp.should_skip_bypass_on_wall(cp.CoastalBridgeState(bypass_stage=0, bypass_anchor_feat=f_a), f_b, lambda *_: (True, 20, 5.0, 0.0, 0.9)))

        # 初始化锚点 -> 5.5s 顶墙斜滑不得清零 bypass_stage -> 9.0s 触发 hard_stall -> bypass_stage=1 时回弹 95px 与失配不得清零 -> dy=150px 才清零。
        self.assertEqual(cp.update_progress_anchor(st_wall, 10.0, f_a, lambda *_: (True, 20, 0.0, 0.0, 1.0), stagnant_now=False), (False, False))
        self.assertEqual(cp.update_progress_anchor(st_wall, 15.5, f_b, lambda *_: (True, 20, 15.0, -90.0, 0.9), stagnant_now=False), (False, False))
        self.assertEqual(st_wall.bypass_stage, 1)
        self.assertEqual(st_wall.cancelled_streak, 2)
        self.assertEqual(cp.update_progress_anchor(st_wall, 19.0, f_b, lambda *_: (True, 20, 20.0, -80.0, 0.9), stagnant_now=True), (True, False))
        # 绕障后前 2.4s 历史窗口未成型（has_history_window=False）时，即使旧锚点失配也不得清零 bypass_stage。
        self.assertEqual(
            cp.update_progress_anchor(
                st_wall, 19.5, f_b, lambda *_: (False, 0, 0.0, 0.0, 0.0),
                stagnant_now=False, has_history_window=False,
            ),
            (False, False),
        )
        self.assertEqual(st_wall.bypass_stage, 1)
        # bypass_stage=1 时即使 has_history_window=True 且两个锚点都失配（dt_a=9.8s < 14.0s），绝不得清零 bypass_stage！
        f_anchor = type("_F", (), {"descriptors": fake_desc})()
        st_wall.progress_anchor_feat = f_anchor
        self.assertEqual(
            cp.update_progress_anchor(
                st_wall, 19.8, f_b,
                lambda _a, _b: (False, 0, 0.0, 0.0, 0.0),
                stagnant_now=False, has_history_window=True,
            ),
            (False, False),
        )
        self.assertEqual(st_wall.bypass_stage, 1)
        # bypass_stage=1 时后退再前进回弹 dy=95px（< 145px）不得清零 bypass_stage。
        self.assertEqual(
            cp.update_progress_anchor(st_wall, 20.0, f_b, lambda *_: (True, 20, 95.0, 5.0, 0.9), stagnant_now=False),
            (False, False),
        )
        self.assertEqual(st_wall.bypass_stage, 1)
        # 实证纵向前进 dy=150px（>= 145px）才清零 bypass_stage。
        self.assertEqual(cp.update_progress_anchor(st_wall, 20.5, f_b, lambda *_: (True, 20, 150.0, 5.0, 0.9), stagnant_now=False), (False, True))
        self.assertEqual(st_wall.bypass_stage, 0)
        self.assertEqual(st_wall.cancelled_streak, 0)
        self.assertIsNone(st_wall.bypass_anchor_feat)

        # 左上角任务追踪 HUD 掩码须覆盖星海岛长提示（如 x=267, y=203），避免叠在左侧深海上被误报为金边鱼影。
        import coastal_vision as cv_mod
        hud_mask = cv_mod.build_hud_mask(720, 1280)
        self.assertEqual(int(hud_mask[203, 267]), 255)
        self.assertEqual(int(hud_mask[203, 308]), 255)
        self.assertEqual(int(hud_mask[260, 267]), 0)

        # 第 1 阶向内陆横移本身贴死（motion < 1.2）也立即返回 False 交由掉头。
        st_s1 = cp.CoastalBridgeState()
        with mock.patch.object(cp.task_time, "monotonic", side_effect=list(range(1, 20))):
            self.assertEqual(
                cp.try_bypass_coastal_obstacle(
                    rt, adapter, st_s1, "right",
                    segment_fn=lambda _f: dry,
                    motion_fn=lambda *_a, **_kw: 0.5,
                ),
                (False, False),
            )
            self.assertEqual(st_s1.bypass_stage, 1)

    def test_navigate_return_to_coast_never_presses_interact(self):
        from types import SimpleNamespace
        from unittest import mock
        import coastal_patrol as cp

        pressed = []
        cam_moves = []

        class _RT:
            stopped = False
            controller = object()
            def capture(self): return np.zeros((720, 1280, 3), dtype=np.uint8)
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def press_key(self, name, **_kw): pressed.append(name)

        class _Adapter:
            bindings = {"forward": "W"}
            def release(self): pass

        class _Det:
            def detect(self, _f):
                return SimpleNamespace(kind="npc")

        class _FakeNav:
            def __init__(self, _rt): pass
            def navigate_to(self, target, timeout_s=75.0, **_kw):
                del timeout_s
                return target == "艾莎莎尼"

        pitch_calls = []
        with (
            mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True) as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
        ):
            side = cp.navigate_return_to_coast(
                _RT(), _Adapter(),
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_calls.append(1),
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
                detector=_Det(),
            )
        self.assertEqual(side, "right")
        m_track.assert_called_once()
        self.assertEqual(m_track.call_args.kwargs.get("category"), "友邻")
        self.assertEqual(cam_moves, [(0, -240), (0, -240), (0, -240)])
        self.assertEqual(pressed, ["skip"])
        self.assertNotIn("interact", pressed)
        self.assertEqual(len(pitch_calls), 1)

    def test_map_translation_tracker_star_sea_and_aim_result_reason(self):
        import cv2
        import pathlib
        from unittest import mock
        import coastal_vision as cvmod
        from navigation import map_player_loc as mpl

        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")

        # 1. 构造高纹理确定性固定正北合成大地图，验证 player (dx=+24, dy=-18) 与原地 (0, 0) 配准精度。
        canvas = np.full((900, 1500, 3), (70, 115, 85), dtype=np.uint8)
        for gx in range(80, 1420, 55):
            for gy in range(60, 840, 48):
                rad = 7 + ((gx * 3 + gy * 7) % 14)
                col = (
                    (gx * 5 + 40) % 210 + 25,
                    (gy * 9 + 60) % 190 + 35,
                    ((gx + gy) * 11) % 200 + 30,
                )
                if ((gx // 55) + (gy // 48)) % 2 == 0:
                    cv2.circle(canvas, (gx, gy), rad, col, -1)
                    cv2.circle(canvas, (gx, gy), rad, (25, 30, 35), 2)
                else:
                    cv2.rectangle(canvas, (gx - rad, gy - rad // 2), (gx + rad, gy + rad // 2), col, -1)
                    cv2.line(canvas, (gx - rad, gy - rad), (gx + rad, gy + rad), (220, 210, 180), 2)

        # 玩家向东 +24、向北 -18 => 视口在画布上向右移 +24、向上移 -18（即视口内背景向左 -24、向下 +18）。
        ref = canvas[80:800, 100:1380].copy()
        moved = canvas[80 - 18 : 800 - 18, 100 + 24 : 1380 + 24].copy()

        ok0, dx0, dy0, conf0 = mpl.estimate_map_translation(ref, ref.copy())
        self.assertTrue(ok0)
        self.assertAlmostEqual(dx0, 0.0, delta=0.8)
        self.assertAlmostEqual(dy0, 0.0, delta=0.8)
        self.assertGreater(conf0, 0.3)

        ok1, dx1, dy1, conf1 = mpl.estimate_map_translation(ref, moved)
        self.assertTrue(ok1)
        self.assertAlmostEqual(dx1, 24.0, delta=1.5)
        self.assertAlmostEqual(dy1, -18.0, delta=1.5)
        self.assertGreater(conf1, 0.25)

        # 2. MapPositionTracker：坐标追踪、死胡同记忆（含 TTL）、原地停滞与乒乓判定。
        tracker = mpl.MapPositionTracker(min_interval_s=8.5, dead_end_ttl_s=240.0)
        self.assertEqual(tracker.update_from_map_frame(ref, now=10.0), (True, (0.0, 0.0)))
        ok_u, xy_u = tracker.update_from_map_frame(moved, now=20.0)
        self.assertTrue(ok_u)
        self.assertIsNotNone(xy_u)
        self.assertAlmostEqual(xy_u[0], 24.0, delta=1.5)
        self.assertAlmostEqual(xy_u[1], -18.0, delta=1.5)

        tracker.record_dead_end((24.0, -18.0), "right", now=20.0)
        self.assertTrue(tracker.is_near_dead_end((30.0, -14.0), "right", radius_px=28.0, now=50.0))
        self.assertFalse(tracker.is_near_dead_end((30.0, -14.0), "left", radius_px=28.0, now=50.0))
        self.assertFalse(tracker.is_near_dead_end((100.0, -14.0), "right", radius_px=28.0, now=50.0))
        self.assertFalse(tracker.is_near_dead_end((24.0, -18.0), "right", radius_px=28.0, now=300.0))

        self.assertTrue(tracker.is_stalled_since((24.0, -18.0), (30.0, -14.0), min_move_px=16.0))
        self.assertFalse(tracker.is_stalled_since((24.0, -18.0), (50.0, -18.0), min_move_px=16.0))

        self.assertFalse(tracker.is_ping_pong_turn((24.0, -18.0)))
        tracker.record_turn((24.0, -18.0))
        self.assertTrue(tracker.is_ping_pong_turn((40.0, -5.0), radius_px=45.0))
        self.assertFalse(tracker.is_ping_pong_turn((120.0, 50.0), radius_px=45.0))

        # 3. 星海岛「回家」按钮：合成夕阳满屏拒判 + 真图（若存在）173422=True vs 180825=False。
        sunset_full = np.full((720, 1280, 3), (120, 200, 248), dtype=np.uint8)
        self.assertFalse(mpl.is_star_sea_island(sunset_full))
        p_star = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures\20261205-173422-195_coast_end_stuck_now.png")
        p_main = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures\20261205-180825-091_user_report_1807.png")
        if p_star.is_file():
            img_s = cv2.imdecode(np.frombuffer(p_star.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertTrue(mpl.is_star_sea_island(img_s))
        if p_main.is_file():
            img_m = cv2.imdecode(np.frombuffer(p_main.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertFalse(mpl.is_star_sea_island(img_m))

        # 4. AimResult.reason 默认 "" 向后兼容，且 aim_and_cast_reticle 精准区分 clamped 与 not_fish。
        ar_default = cvmod.AimResult("cancelled", None, None)
        self.assertEqual(ar_default.reason, "")

        import fishing_vision
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        dummy_fish = cvmod.FishShadow(cx=1020.0, cy=220.0, area_px=300, peak_contrast=30.0, box=(1000, 205, 40, 30), dist_to_player=420.0)

        class _ClampCoastal:
            def __init__(self, ret_x: int, ret_y: int):
                self._rx, self._ry = ret_x, ret_y
                self.cancel_calls = 0
            def detect_cast_reticle(self, _f):
                return cvmod.CastReticle(state="miss", cx=self._rx, cy=self._ry, score=0.9, coverage=0.6, transitions=8, inner_bright=10)

        class _FakeRT:
            stopped = False
            controller = object()
            def capture(self): return blank
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def find_text(self, *_a, **_kw): return None

        class _FakeAdapter:
            def release(self): pass
            def check(self): pass
            def click_mouse(self, *_a, **_kw): pass

        class _FakeFV:
            tool_tab_ready = True
            def is_tool_visible(self, _f): return True

        cam_moves = []
        with (
            mock.patch.object(fishing_vision, "set_left_hold"),
            mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cam_moves.append((dx, dy))),
        ):
            res_clamp = cvmod.aim_and_cast_reticle(
                _FakeRT(), _FakeAdapter(), _ClampCoastal(800, 320), _FakeFV(),
                mode="strict", initial_target=dummy_fish, ocean_side="right",
                water_segmenter=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
                fish_detector=lambda _f, ocean_mask=None: [dummy_fish],
            )
            res_notfish = cvmod.aim_and_cast_reticle(
                _FakeRT(), _FakeAdapter(), _ClampCoastal(1020, 220), _FakeFV(),
                mode="strict", initial_target=dummy_fish, ocean_side="right",
                water_segmenter=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
                fish_detector=lambda _f, ocean_mask=None: [dummy_fish],
            )
        self.assertEqual(res_clamp.status, "cancelled")
        self.assertEqual(res_clamp.reason, "clamped")
        # 取消抛竿时必须斜向拉向内陆脚边（含 dy > 0 向下分量），不再纯横拖 dy=0。
        self.assertTrue(any(dx < 0 and dy > 0 for dx, dy in cam_moves))
        self.assertEqual(res_notfish.status, "cancelled")
        self.assertEqual(res_notfish.reason, "not_fish")

    def test_beach_collectibles_land_edge_keywords_and_patrol_sprint(self):
        import cv2
        import pathlib
        from types import SimpleNamespace
        from unittest import mock
        import coastal_patrol as cp
        import coastal_vision as cvmod
        from agent.action import coastal_pickup as pickup_mod

        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")

        # 1. SHELL_KEYWORDS 覆盖扩展贝壳/海螺/扇贝且拒绝雪球/杂草。
        for good in ("蓝海螺", "粉扇贝", "碎贝壳", "星螺", "法螺", "金贝"):
            self.assertEqual(pickup_mod.classify_beach_item_label([good], "shell_coral"), "shell", good)
        self.assertEqual(pickup_mod.classify_beach_item_label(["珊瑚枝"], "shell_coral"), "coral")
        for bad in ("雪球", "杂草", "碎木", "碎石"):
            self.assertEqual(pickup_mod.classify_beach_item_label([bad], "shell_coral"), "reject", bad)

        # 2. 合成干沙滩：亮蓝海螺命中、暗脚印与沙坑 100% 拒判。
        syn = np.full((720, 1280, 3), (93, 90, 86), dtype=np.uint8)  # 夜晚灰褐干沙滩
        cv2.ellipse(syn, (420, 340), (22, 13), 0, 0, 360, (55, 53, 50), -1)  # 暗脚印
        cv2.ellipse(syn, (860, 290), (24, 15), 10, 0, 360, (245, 195, 110), -1)  # 亮蓝海螺
        syn_hits = cvmod.detect_beach_collectibles(syn)
        self.assertEqual(len(syn_hits), 1)
        self.assertAlmostEqual(syn_hits[0].cx, 860.0, delta=6.0)
        self.assertAlmostEqual(syn_hits[0].cy, 290.0, delta=6.0)

        # 3. 5 张实机正样本全部检出 + 180825 无贝壳礁石图零误报（若本地截图存在）。
        pos_paths = [
            ("185000", r"E:\MaaPetit\debug\mcp_captures\20261205-185000-233_loop_anomaly_map_stuck.png", (854, 294)),
            ("652cdd34", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796467809065_652cdd34.jpg", (573, 336)),
            ("cad51e17", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796467932323_cad51e17.jpg", (205, 199)),
            ("8342788d", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796467949761_8342788d.png", (80, 136)),
            ("2f745003", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796447396425_2f745003.jpg", None),
        ]
        for tag, pstr, expected_xy in pos_paths:
            p = pathlib.Path(pstr)
            if not p.is_file():
                continue
            im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            hits = cvmod.detect_beach_collectibles(im)
            self.assertGreaterEqual(len(hits), 1, f"{tag} should detect collectible")
            if expected_xy is not None:
                ex, ey = expected_xy
                self.assertTrue(
                    any(((h.cx - ex) ** 2 + (h.cy - ey) ** 2) ** 0.5 <= 25.0 for h in hits),
                    f"{tag} expected near {expected_xy}, got {[(int(h.cx), int(h.cy)) for h in hits]}",
                )

        p_neg = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures\20261205-180825-091_user_report_1807.png")
        if p_neg.is_file():
            im_neg = cv2.imdecode(np.frombuffer(p_neg.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(cvmod.detect_beach_collectibles(im_neg), [])

        # 4. 雪地 ↔ 干沙滩分界线识别（185000 与 652cdd34）。
        for tag, pstr in (
            ("185000", r"E:\MaaPetit\debug\mcp_captures\20261205-185000-233_loop_anomaly_map_stuck.png"),
            ("652cdd34", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796467809065_652cdd34.jpg"),
        ):
            p = pathlib.Path(pstr)
            if not p.is_file():
                continue
            im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            side = cvmod.detect_inland_edge_side(im)
            self.assertEqual(side, "left", tag)
            edge = cvmod.analyze_beach_land_edge(im, side, desired_offset_px=210.0)
            self.assertTrue(edge.has_ahead_edge, tag)
            self.assertIsNotNone(edge.ahead_x, tag)
            self.assertIsNotNone(edge.steer_err_x, tag)

        # 4.5 空数组边界安全（不得抛 cv2.error）。
        empty_bgr = np.zeros((0, 0, 3), dtype=np.uint8)
        self.assertEqual(cvmod.segment_inland_edge_mask(empty_bgr).shape, (0, 0))
        self.assertEqual(cvmod.segment_dry_sand_mask(empty_bgr).shape, (0, 0))
        self.assertEqual(cvmod.detect_beach_collectibles(empty_bgr), [])
        self.assertEqual(cvmod.segment_inland_edge_mask(np.zeros((10, 10, 1), dtype=np.uint8)).shape, (0, 0))

        # 5. ensure_patrol_sprint：默认 MouseRight 绑定前台走 _down(Binding("key", 0xA0)) 绝不调 key_down(int)；
        # 1.8s 节流；Pause 模式失焦（allow_background_input=False）不发后台键；Background 模式失焦走 click_window_key。
        from game_keys import Binding
        events = []
        class _SpRT:
            stopped = False
            def press_key(self, vk, **_kw): events.append(("press", vk))
        class _SpAd:
            def __init__(self, fg: bool, kind: str = "mouse", allow_bg: bool = False):
                self._fg = fg
                self._allow_bg = allow_bg
                self.bindings = {"sprint": SimpleNamespace(kind=kind, code=1 if kind == "mouse" else 0xA0)}
            def foreground(self): return self._fg
            def allow_background_input(self): return self._allow_bg
            def _down(self, b): events.append(("bdown", b.kind, b.code, isinstance(b, Binding)))
            def _up(self, b): events.append(("bup", b.kind, b.code, isinstance(b, Binding)))
            def key_down(self, key):
                # 模拟真实 ForegroundInput.key_down 仅接受 MACRO_KEYS 字符串，拒绝 int VK 码。
                if not isinstance(key, str):
                    raise ValueError("宏按键未登记。")
                events.append(("kdown", key))
            def release_key(self, vk): events.append(("kup", vk))
            def click_window_key(self, vk, seconds=0.04): events.append(("bg", vk, seconds))

        dummy_f = np.zeros((720, 1280, 3), dtype=np.uint8)
        with mock.patch("navigation.beacon_nav._is_sprinting", return_value=False), mock.patch.object(cp.wall_time, "sleep"):
            # 前台默认 MouseRight 绑定 -> 构造 Binding("key", 0xA0) 走 _down/_up，绝不调 key_down(160)
            t1 = cp.ensure_patrol_sprint(_SpRT(), _SpAd(True, "mouse"), dummy_f, now=10.0, last_toggle_at=-999.0, want_sprint=True)
            self.assertEqual(t1, 10.0)
            self.assertEqual(events[-2:], [("bdown", "key", 0xA0, True), ("bup", "key", 0xA0, True)])
            # 1.8s 节流窗口内不重复切换
            t2 = cp.ensure_patrol_sprint(_SpRT(), _SpAd(True, "mouse"), dummy_f, now=11.2, last_toggle_at=t1, want_sprint=True)
            self.assertEqual(t2, 10.0)
            self.assertEqual(len(events), 2)
            # Pause 模式失焦（allow_background_input=False）严禁发送后台按键
            t_pause = cp.ensure_patrol_sprint(_SpRT(), _SpAd(False, "key", allow_bg=False), dummy_f, now=12.5, last_toggle_at=t2, want_sprint=True)
            self.assertEqual(t_pause, 10.0)
            self.assertEqual(len(events), 2)
            # Background 模式失焦（allow_background_input=True）调用 click_window_key
            t3 = cp.ensure_patrol_sprint(_SpRT(), _SpAd(False, "key", allow_bg=True), dummy_f, now=12.5, last_toggle_at=t2, want_sprint=True)
            self.assertEqual(t3, 12.5)
            self.assertEqual(events[-1], ("bg", 0xA0, 0.04))
        with mock.patch("navigation.beacon_nav._is_sprinting", return_value=True), mock.patch.object(cp.wall_time, "sleep"):
            # 靠近鱼影/贝壳 want_sprint=False 减速切换
            t4 = cp.ensure_patrol_sprint(_SpRT(), _SpAd(True, "key"), dummy_f, now=15.0, last_toggle_at=t3, want_sprint=False)
            self.assertEqual(t4, 15.0)
            self.assertEqual(events[-2:], [("bdown", "key", 0xA0, False), ("bup", "key", 0xA0, False)])

        # 6. aim_and_cast_reticle 按 runtime.allow_background 透传给 set_left_hold。
        import fishing_vision
        hold_calls = []
        class _BgRT:
            stopped = True
            allow_background = True
            controller = object()
            def capture(self): return dummy_f
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
        class _NoOpAd:
            def release(self): pass
            def check(self): pass
        with mock.patch.object(fishing_vision, "set_left_hold", side_effect=lambda _ad, held, allow_background=False: hold_calls.append((held, allow_background))):
            cvmod.aim_and_cast_reticle(_BgRT(), _NoOpAd(), SimpleNamespace(), SimpleNamespace(), mode="strict")
        self.assertEqual(hold_calls, [(True, True), (False, True)])

        # 7. 宽沙滩无海面视野时 coastal_pickup._turn_around 在第 4 步命中雪地-沙滩分界即提前 break（不跑满 10 步）。
        snow_beach = np.full((720, 1280, 3), (93, 90, 86), dtype=np.uint8)
        snow_beach[110:580, :430] = (245, 220, 145)  # 左侧亮蓝白雪，右缘 x=429 对齐 640-210=430
        yaw_steps = []
        class _TurnRT:
            stopped = False
            controller = object()
            def capture(self): return snow_beach
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
        class _TurnAd:
            bindings = {"backward": "S"}
            def release(self): pass
            def check(self): pass
            def _down(self, _b): pass
            def _up(self, _b): pass
            def wait(self, _s, restore=False): pass
        new_s = pickup_mod._turn_around(
            _TurnRT(), _TurnAd(), "left", desired_offset_px=210.0,
            segment_open_ocean_fn=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
            analyze_coastline_fn=lambda _f, side, **_kw: cvmod.CoastlineState(side, 0.0, None, None, None, 0, 0, False),
            relative_camera_fn=lambda _c, dx, dy: yaw_steps.append((dx, dy)),
        )
        self.assertEqual(new_s, "right")
        # 4 步水平旋转（dx != 0）即 break，不跑满 10 步。
        self.assertEqual(len([1 for dx, dy in yaw_steps if dx != 0]), 4)

    def test_boulder_wall_fixed_map_safe_beach_offset_and_stop_stats(self):
        import cv2
        import pathlib
        from types import SimpleNamespace
        from unittest import mock
        import coastal_patrol as cp
        import coastal_vision as cvmod
        from agent.action import coastal_pickup as pickup_mod
        from navigation import map_player_loc as mpl
        from task_control import TaskStopped

        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")

        # 1. 4/4 礁石墙真图 has_ahead_boulder_wall=True，3/3 开阔图 False + 跨水木桥防误杀 + 空图安全。
        self.assertEqual(cvmod.has_ahead_boulder_wall(np.zeros((0, 0, 3), dtype=np.uint8)), (False, 0.0))
        wall_paths = [
            ("bed1238a", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796470009845_bed1238a.jpg"),
            ("192734", r"E:\MaaPetit\debug\mcp_captures\20261205-192734-253_pickup_drift_1927.png"),
            ("180825", r"E:\MaaPetit\debug\mcp_captures\20261205-180825-091_user_report_1807.png"),
            ("173422", r"E:\MaaPetit\debug\mcp_captures\20261205-173422-195_coast_end_stuck_now.png"),
        ]
        for tag, pstr in wall_paths:
            p = pathlib.Path(pstr)
            if not p.is_file():
                continue
            im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            is_w, blk = cvmod.has_ahead_boulder_wall(im)
            self.assertTrue(is_w, f"{tag} expected boulder wall True (blk={blk:.2f})")
            if tag in ("192734", "bed1238a"):
                self.assertEqual(cvmod.detect_beach_collectibles(im), [], f"{tag} should have 0 collectibles")

        open_paths = [
            ("185000", r"E:\MaaPetit\debug\mcp_captures\20261205-185000-233_loop_anomaly_map_stuck.png"),
            ("652cdd34", r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796467809065_652cdd34.jpg"),
            ("175953", r"E:\MaaPetit\debug\mcp_captures\20261205-175953-012_live_r3_cp1.png"),
        ]
        for tag, pstr in open_paths:
            p = pathlib.Path(pstr)
            if not p.is_file():
                continue
            im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            is_w, blk = cvmod.has_ahead_boulder_wall(im)
            self.assertFalse(is_w, f"{tag} expected open scene False (blk={blk:.2f})")

        # 合成跨水木桥（中间深棕桥面、左右两侧均深海 >=35%）必须拒判为礁石墙。
        bridge = np.full((720, 1280, 3), (38, 42, 48), dtype=np.uint8)
        bridge[120:600, :320] = (140, 95, 8)
        bridge[120:600, 960:] = (140, 95, 8)
        self.assertFalse(cvmod.has_ahead_boulder_wall(bridge)[0])

        # 2. 固定全岛地图：背景零平移但内部存在大块未配对变化（>45px）时必须返回 False，绝不误报 (0,0) 触发假乒乓！
        base_map = np.full((720, 1280, 3), (70, 110, 82), dtype=np.uint8)
        for gx in range(130, 960, 70):
            for gy in range(60, 480, 60):
                cv2.rectangle(base_map, (gx - 9, gy - 7), (gx + 9, gy + 7), (42, 68, 52), -1)
                cv2.circle(base_map, (gx, gy), 3, (175, 190, 160), -1)
        changed_map = base_map.copy()
        # 3 处显著变化块（未形成 2 块小人配对，模拟 NPC/玩家/标签同时移动）
        cv2.circle(changed_map, (320, 210), 10, (240, 235, 225), -1)
        cv2.circle(changed_map, (520, 310), 10, (240, 235, 225), -1)
        cv2.circle(changed_map, (700, 240), 10, (240, 235, 225), -1)
        ok_chg, _, _, _ = mpl.estimate_map_translation(base_map, changed_map)
        self.assertFalse(ok_chg)
        # 真正静止（含 <=4px 孤立单点噪点）仍返回 (True, 0, 0)
        still_map = base_map.copy()
        still_map[220:222, 450:452] = (240, 240, 240)
        ok_st, sx, sy, _ = mpl.estimate_map_translation(base_map, still_map)
        self.assertTrue(ok_st)
        self.assertEqual((sx, sy), (0.0, 0.0))

        # 玩家头顶昵称 OCR 绝对定位 + 36s 间隔不误判乒乓 + streak>=2 才脱困。
        trk = mpl.MapPositionTracker()
        trk.record_turn((100.0, 100.0))
        st_pp = cp.CoastalBridgeState(last_turn_walk=10.0)
        with mock.patch.object(cp, "try_deep_inland_escape", return_value=True) as m_esc:
            # 走了 36s（>= 22s），即使地图坐标接近也绝不是乒乓
            self.assertFalse(cp.handle_turnaround_ping_pong(
                SimpleNamespace(log=lambda *_a, **_kw: None), SimpleNamespace(), trk, st_pp, "right",
                walk_time=46.0, now=46.0, curr_xy=(102.0, 101.0),
                segment_fn=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
                relative_camera_fn=lambda *_a: None,
            ))
            self.assertEqual(st_pp.ping_pong_streak, 0)
            # 第 1 次短程（8s）只记 streak=1，不立刻冲进树林
            st_pp.last_turn_walk = 46.0
            self.assertFalse(cp.handle_turnaround_ping_pong(
                SimpleNamespace(log=lambda *_a, **_kw: None), SimpleNamespace(), trk, st_pp, "right",
                walk_time=54.0, now=54.0, curr_xy=(105.0, 102.0),
                segment_fn=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
                relative_camera_fn=lambda *_a: None,
            ))
            self.assertEqual(st_pp.ping_pong_streak, 1)
            self.assertEqual(m_esc.call_count, 0)
            # 第 2 次连续短程（streak=2）才触发脱困
            st_pp.last_turn_walk = 54.0
            self.assertTrue(cp.handle_turnaround_ping_pong(
                SimpleNamespace(log=lambda *_a, **_kw: None), SimpleNamespace(), trk, st_pp, "right",
                walk_time=61.0, now=61.0, curr_xy=(106.0, 103.0),
                segment_fn=lambda _f: np.zeros((720, 1280), dtype=np.uint8),
                relative_camera_fn=lambda *_a: None,
            ))
            self.assertEqual(m_esc.call_count, 1)

        # 3. 窄沙滩夹心偏移不进海、宽沙滩紧贴雪/草分界线 55..95px（#143 需求更新）。
        # 窄滩 200px，交替 desired=260px -> 限幅 95px（距雪 95>=50、距浅水 105>=80，绝不涉水）
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 400.0, 600.0, 260.0), 95.0)
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("right", 800.0, 600.0, 260.0), 95.0)
        # 极窄滩 150px -> 距浅水 >= 80px -> 70px
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 400.0, 550.0, 95.0), 70.0)
        # 宽滩 560px，desired=260px -> 限幅 95px；desired=75px -> 75px；desired=30px -> 55px
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 200.0, 760.0, 260.0), 95.0)
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 200.0, 760.0, 75.0), 75.0)
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 200.0, 760.0, 30.0), 55.0)
        # 无海宽滩 -> 限幅 [55, 95]
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 200.0, None, 280.0), 95.0)
        self.assertAlmostEqual(pickup_mod.compute_safe_beach_offset("left", 200.0, None, 30.0), 55.0)

        # 2.5 玩家头顶昵称 OCR 绝对定位（过滤 UI 提示词 + 地图背景平移补偿）。
        trk_name = mpl.MapPositionTracker()
        map_open_flag = {"open": False}
        class _NameRT:
            stopped = False
            def capture(self):
                return base_map
            def ocr(self, roi=None, frame=None):
                del roi, frame
                return [SimpleNamespace(text="拾取"), SimpleNamespace(text="小星")]
            def find_text(self, pat, roi=None, frame=None):
                del roi, frame
                if pat == "小星":
                    return SimpleNamespace(box=(400, 260, 40, 20))
                return None
            def press_key(self, _vk, **_kw):
                map_open_flag["open"] = not map_open_flag["open"]
            def click(self, *_a, **_kw):
                map_open_flag["open"] = False
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
        with (
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: map_open_flag["open"]),
            mock.patch("river_vision.is_map_overlay_frame", return_value=False),
        ):
            ok_n, xy_n = trk_name.probe(_NameRT(), SimpleNamespace(release=lambda: None), now=10.0)
        self.assertTrue(ok_n)
        self.assertEqual(trk_name.player_name, "小星")
        self.assertEqual(xy_n, (420.0, 270.0))
        self.assertFalse(map_open_flag["open"])

        # 4. CoastalPickup.run() 在 _run_patrol_cycle 中途抛 TaskStopped 时保留已拾取计数。
        logs = []
        class _StopRT:
            stopped = False
            def __init__(self, *_a, **_kw): pass
            def _foreground_input(self): return SimpleNamespace(release=lambda: None)
            def log(self, msg, **_kw): logs.append(msg)
        act = pickup_mod.CoastalPickupAction()
        def _fake_cycle(_rt, _ad, _cfg, _idx, *, stats=None):
            stats.shells = 2
            stats.corals = 1
            raise TaskStopped("manual stop")
        with (
            mock.patch("daily.runtime.Runtime", _StopRT),
            mock.patch.object(act, "_run_patrol_cycle", side_effect=_fake_cycle),
        ):
            try:
                act.run(None, SimpleNamespace(node_name="MaaPetit_CoastalPickup", custom_action_param="{}"))
            except TaskStopped:
                pass
        self.assertTrue(any("贝壳 2" in ln and "珊瑚枝 1" in ln for ln in logs), logs)

    def test_night_sailfish_verify_frame3_bypass_lock_and_map_arrow(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import coastal_patrol as cp
        import coastal_vision as cvmod
        from action import coastal_fishing as cf_mod
        from navigation import map_player_loc as mpl
        from task_control import TaskStopped

        # 1. 四张实机夜海大鱼/旗鱼样本（1.0x & 0.5x，纯 CV use_yolo=False）全命中。
        def _embed_ocean_crop(crop: np.ndarray, scale: float) -> np.ndarray:
            ch, cw = crop.shape[:2]
            if scale != 1.0:
                crop = cv2.resize(
                    crop,
                    (max(8, int(cw * scale)), max(8, int(ch * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                ch, cw = crop.shape[:2]
            border = np.concatenate([crop[0, :, :], crop[-1, :, :], crop[:, 0, :], crop[:, -1, :]], axis=0)
            bg = np.median(border, axis=0).astype(np.uint8)
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            canvas[:, :360] = (90, 110, 125)
            canvas[:, 360:] = bg
            x0 = max(380, min(1260 - cw, 820 - cw // 2))
            y0 = max(120, min(680 - ch, 360 - ch // 2))
            canvas[y0 : y0 + ch, x0 : x0 + cw] = crop
            return canvas

        upload_dir = Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )
        fish_samples = [
            "media_1796471155869_70758ef8.png",
            "media_1796471203586_9e149234.jpg",
            "media_1796471218984_44dd4fae.jpg",
            "media_1796471363022_db4caba7.png",
        ]
        for fname in fish_samples:
            fpath = upload_dir / fname
            if fpath.is_file():
                raw = cv2.imdecode(np.fromfile(str(fpath), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(raw, fname)
                for sc in (1.0, 0.5):
                    hits = cvmod.detect_fish_shadows(_embed_ocean_crop(raw, sc), use_yolo=False)
                    self.assertGreaterEqual(len(hits), 1, f"{fname}@{sc}x missed by CV")

        # 合成开阔深海低 med_dh(~2.6) 大鱼影 -> 命中；近岸(dist_from_shore<18)同色相斑块 -> 仍拦截。
        syn = np.zeros((720, 1280, 3), dtype=np.uint8)
        syn[:, :320] = (95, 115, 130)
        syn[:, 320:] = (138, 100, 4)  # H≈98, B=138, G=100, R=4
        cv2.ellipse(syn, (820, 360), (20, 14), 0, 0, 360, (124, 74, 4), -1)  # 开阔深海大鱼影
        cv2.ellipse(syn, (334, 360), (10, 14), 0, 0, 360, (124, 74, 4), -1)  # 紧贴岸线(<18px)低色相斑块
        syn_hits = cvmod.detect_fish_shadows(syn, use_yolo=False)
        self.assertTrue(any(abs(f.cx - 820) <= 25 and abs(f.cy - 360) <= 25 for f in syn_hits), syn_hits)
        self.assertFalse(any(abs(f.cx - 334) <= 30 for f in syn_hits), syn_hits)

        # 2. _verify_fish_multi_angle：大鱼偏转角 f2 漏检 -> 回正 frame3(<=85px) 救回；小鱼与超距仍返回 None。
        act = cf_mod.CoastalFishingAction()
        big_f1 = cvmod.FishShadow(cx=900.0, cy=320.0, area_px=380, peak_contrast=28.0, box=(860, 290, 80, 60), dist_to_player=280.0)
        big_f3_near = cvmod.FishShadow(cx=925.0, cy=345.0, area_px=360, peak_contrast=27.0, box=(885, 315, 80, 60), dist_to_player=295.0)
        big_f3_far = cvmod.FishShadow(cx=1030.0, cy=340.0, area_px=360, peak_contrast=27.0, box=(990, 310, 80, 60), dist_to_player=390.0)
        small_f1 = cvmod.FishShadow(cx=900.0, cy=320.0, area_px=150, peak_contrast=22.0, box=(880, 305, 40, 30), dist_to_player=280.0)

        class _VRT:
            stopped = False
            controller = object()
            def __init__(self, seq):
                self._seq = list(seq)
                self._i = 0
            def capture(self):
                idx = min(self._i, len(self._seq) - 1)
                self._i += 1
                return self._seq[idx]
            def sleep(self, _s):
                pass

        v_ad = SimpleNamespace(check=lambda: None)
        with (
            mock.patch.object(cf_mod, "relative_camera"),
            mock.patch.object(cf_mod, "detect_fish_shadows", side_effect=lambda f: f),
        ):
            vf, vy = act._verify_fish_multi_angle(_VRT([[big_f1], [], [], [big_f3_near]]), v_ad, "right")
            self.assertEqual(vf, big_f3_near)
            self.assertEqual(vy, 0)

            vf_far, vy_far = act._verify_fish_multi_angle(_VRT([[big_f1], [], [], [big_f3_far]]), v_ad, "right")
            self.assertIsNone(vf_far)
            self.assertEqual(vy_far, 0)

            rt_small = _VRT([[small_f1], [], [], [small_f1]])
            vf_sm, vy_sm = act._verify_fish_multi_angle(rt_small, v_ad, "right")
            self.assertIsNone(vf_sm)
            self.assertEqual(vy_sm, 0)
            self.assertEqual(rt_small._i, 3)  # 小鱼不抓 frame3

        # 3. CoastalFishingAction.run() 手动停止（TaskStopped）必定输出 1 次总结日志。
        fish_logs: list[str] = []

        class _FishStopRT:
            stopped = False
            controller = object()
            def __init__(self, *_a, **_kw):
                pass
            def _foreground_input(self):
                return SimpleNamespace(
                    bindings={"forward": "W", "jump": "Space"},
                    release=lambda: None,
                    check=lambda: None,
                )
            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def find_text(self, *_a, **_kw):
                return None
            def sleep(self, _s):
                raise TaskStopped("manual stop")
            def log(self, msg, **_kw):
                fish_logs.append(msg)

        with (
            mock.patch.object(cf_mod, "Runtime", _FishStopRT),
            mock.patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(ready=True, bite_ready=True, tool_tab_ready=False)),
            mock.patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            mock.patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            mock.patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            mock.patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            mock.patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            mock.patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            mock.patch.object(act, "_pitch_to_top_down"),
            mock.patch.object(act, "_ensure_stamina", side_effect=TaskStopped("manual stop")),
        ):
            try:
                act.run(None, SimpleNamespace(node_name="MaaPetit_CoastalFishing", custom_action_param="{}"))
            except TaskStopped:
                pass
        end_lines = [ln for ln in fish_logs if "海岸巡逻自动钓鱼结束" in ln]
        self.assertEqual(len(end_lines), 1, fish_logs)
        self.assertIn("手动停止", end_lines[0])
        self.assertIn("共抛竿 0 次", end_lines[0])

        # 4. bridge_glide_lock_until 锁直行 + 深海走廊仍立即中止 + 第 2 阶绕障卡墙早停（< 2.1s）。
        dry_m = np.zeros((720, 1280), dtype=np.uint8)
        wet_m = np.zeros((720, 1280), dtype=np.uint8)
        wet_m[230:410, 540:740] = 255
        ok_c = SimpleNamespace(ocean_ratio=0.30, steer_err_x=0.0, ahead_x=800.0)
        st_lock = cp.CoastalBridgeState(
            stable_ahead_x=800.0,
            bridge_glide_until=13.6,
            bridge_glide_lock_until=11.8,
        )
        # 锁定期内即使看到木平台下残海也保持 glide，不提前拐回 L 角。
        self.assertEqual(cp.evaluate_bridge_glide(st_lock, ok_c, "right", dry_m, now=11.0, walking=True), "glide")
        # 锁定期满后看到正常海岸恢复 normal。
        self.assertEqual(cp.evaluate_bridge_glide(st_lock, ok_c, "right", dry_m, now=11.9, walking=True), "normal")
        self.assertEqual(st_lock.bridge_glide_lock_until, 0.0)
        # 锁定期内正前方出现深海走廊 -> 仍无条件立刻中止防下海。
        st_wet = cp.CoastalBridgeState(
            stable_ahead_x=800.0,
            bridge_glide_until=13.6,
            bridge_glide_lock_until=11.8,
        )
        self.assertEqual(cp.evaluate_bridge_glide(st_wet, ok_c, "right", wet_m, now=10.5, walking=True), "normal")
        self.assertEqual(st_wet.bridge_glide_until, 0.0)
        self.assertEqual(st_wet.bridge_glide_lock_until, 0.0)
        st_wet.bridge_glide_lock_until = 99.0
        st_wet.on_turn_around(20.0)
        self.assertEqual(st_wet.bridge_glide_lock_until, 0.0)

        # 第 2 阶绕障：连续 2 次 0.40s 采样 < 1.2 提前退出；畅通时设定 3.6s glide + 1.8s lock。
        class _Clk:
            def __init__(self):
                self.t = 50.0
            def monotonic(self):
                return self.t
            def adv(self, dt):
                self.t += dt

        clk = _Clk()
        ad_bp = SimpleNamespace(
            bindings={"forward": "W", "backward": "S", "left": "A", "right": "D"},
            release=lambda: None,
            _down=lambda _k: None,
            _up=lambda _k: None,
            wait=lambda sec, restore=False: clk.adv(sec),
        )
        rt_bp = SimpleNamespace(
            stopped=False,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda sec: clk.adv(sec),
            log=lambda *_a, **_kw: None,
        )
        with mock.patch.object(cp, "task_time", clk):
            st_early = cp.CoastalBridgeState(bypass_stage=1)
            t0 = clk.monotonic()
            ok_e, walk_e = cp.try_bypass_coastal_obstacle(
                rt_bp, ad_bp, st_early, "right",
                segment_fn=lambda _f: dry_m,
                motion_fn=lambda *_a, **_kw: 0.3,
            )
            elapsed_e = clk.monotonic() - t0
            self.assertFalse(ok_e)
            self.assertFalse(walk_e)
            # 0.55s 后退 + ~0.96s（2 次 0.40s 采样），远小于 0.55 + 2.10 = 2.65s。
            self.assertLess(elapsed_e, 1.85)

            st_ok2 = cp.CoastalBridgeState(bypass_stage=1)
            ok_s2, walk_s2 = cp.try_bypass_coastal_obstacle(
                rt_bp, ad_bp, st_ok2, "right",
                segment_fn=lambda _f: dry_m,
                motion_fn=lambda *_a, **_kw: 6.5,
            )
            self.assertTrue(ok_s2)
            self.assertTrue(walk_s2)
            self.assertAlmostEqual(st_ok2.bridge_glide_until - clk.monotonic(), cp.BYPASS_GLIDE_STAGE2_S, places=2)
            self.assertAlmostEqual(st_ok2.bridge_glide_lock_until - clk.monotonic(), cp.BYPASS_GLIDE_LOCK_S, places=2)

        # 5. detect_map_player_arrow（实机上下对比图 + 合成干扰排除）与 probe() 下拉南海岸。
        p_top = upload_dir / "media_1796471602655_3154683a.jpg"
        p_south = upload_dir / "media_1796471614395_5a6e2fbb.jpg"
        if p_top.is_file():
            img_top = cv2.imdecode(np.fromfile(str(p_top), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNone(mpl.detect_map_player_arrow(img_top))
        if p_south.is_file():
            img_south = cv2.imdecode(np.fromfile(str(p_south), dtype=np.uint8), cv2.IMREAD_COLOR)
            pt_arrow = mpl.detect_map_player_arrow(img_south)
            self.assertIsNotNone(pt_arrow)
            self.assertAlmostEqual(pt_arrow[0], 344.8, delta=6.0)
            self.assertAlmostEqual(pt_arrow[1], 301.0, delta=6.0)

        # 合成图：含亮橙三角（500, 320）、浅金黄屋顶干扰（750, 440）、左下友邻排除区（200, 500）、左上排除区（160, 60）。
        syn_top = np.full((720, 1280, 3), (185, 195, 200), dtype=np.uint8)
        cv2.rectangle(syn_top, (730, 425), (765, 450), (87, 190, 224), -1)  # 浅金黄屋顶（低 LAB_a）
        cv2.fillPoly(syn_top, [np.array([[195, 490], [215, 500], [195, 510]])], (48, 142, 220))  # 左下排除区
        cv2.fillPoly(syn_top, [np.array([[155, 50], [175, 60], [155, 70]])], (48, 142, 220))  # 左上排除区
        self.assertIsNone(mpl.detect_map_player_arrow(syn_top))

        syn_south = syn_top.copy()
        cv2.fillPoly(syn_south, [np.array([[494, 310], [510, 320], [494, 330]])], (48, 142, 220))
        pt_syn = mpl.detect_map_player_arrow(syn_south)
        self.assertIsNotNone(pt_syn)
        self.assertAlmostEqual(pt_syn[0], 500.0, delta=4.0)
        self.assertAlmostEqual(pt_syn[1], 320.0, delta=4.0)

        # MapPositionTracker.probe() 上半部无昵称/箭头 -> 自动 swipe 下拉南海岸 -> mode=arrow 命中。
        trk_arr = mpl.MapPositionTracker()
        m_state = {"open": False, "swiped": False}
        swipe_calls = []
        arr_logs: list[str] = []

        class _ArrowRT:
            stopped = False
            def capture(self):
                return syn_south if m_state["swiped"] else syn_top
            def ocr(self, roi=None, frame=None):
                del roi, frame
                return []
            def find_text(self, *_a, **_kw):
                return None
            def press_key(self, _vk, **_kw):
                m_state["open"] = not m_state["open"]
            def swipe(self, x1, y1, x2, y2, *, duration_ms=350, post_delay=0.5):
                swipe_calls.append((x1, y1, x2, y2, duration_ms, post_delay))
                m_state["swiped"] = True
                return True
            def click(self, *_a, **_kw):
                m_state["open"] = False
            def sleep(self, _s):
                pass
            def log(self, msg, **_kw):
                arr_logs.append(msg)

        with (
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: m_state["open"]),
            mock.patch("river_vision.is_map_overlay_frame", return_value=False),
        ):
            ok_a, xy_a = trk_arr.probe(_ArrowRT(), SimpleNamespace(release=lambda: None), now=25.0)
        self.assertTrue(ok_a)
        self.assertIsNotNone(xy_a)
        self.assertAlmostEqual(xy_a[0], 500.0, delta=4.0)
        self.assertAlmostEqual(xy_a[1], 320.0, delta=4.0)
        self.assertEqual(swipe_calls, [(640, 480, 640, 110, 340, 0.30)])
        self.assertEqual(trk_arr._coord_mode, "arrow")
        self.assertTrue(any("M 地图定位成功(mode=arrow)" in ln for ln in arr_logs), arr_logs)
        self.assertFalse(m_state["open"])

    def test_upstream_merge_and_pickup_p0_regressions(self):
        from pathlib import Path
        from types import SimpleNamespace
        import cv2
        import coastal_patrol as cp
        import coastal_vision as cvmod
        import bazaar_fishing_vision as bfv
        import rhythm_vision as rym
        from daily import exploration as exp_mod
        from navigation import map_player_loc as mpl

        # 1. 上游 b91601d：黄昏紫灰海面 + 冷色度鱼影（需暖色晚霞上下文）
        dusk = np.zeros((720, 1280, 3), dtype=np.uint8)
        dusk[:, :360] = (68, 62, 138)
        dusk[:, 360:430] = (145, 118, 138)
        dusk[:, 430:560] = (62, 92, 48)
        dusk[:, 560:] = (64, 52, 46)
        cv2.ellipse(dusk, (920, 300), (36, 16), 0, 0, 360, (74, 56, 36), -1)
        dusk_oc = cvmod.segment_open_ocean(dusk)
        self.assertEqual(int(dusk_oc[360, 200]), 0)
        self.assertEqual(int(dusk_oc[360, 920]), 255)
        dusk_f = cvmod.detect_fish_shadows(dusk, ocean_mask=dusk_oc, use_yolo=False)
        self.assertEqual(len(dusk_f), 1)
        self.assertAlmostEqual(dusk_f[0].cx, 920.0, delta=15.0)

        # 2. 上游 5692c3a：夜海亮边鱼 night_rim（拒判紫蓝月光浪花）与极晚霞 plum_core
        nframe = np.full((720, 1280, 3), (70, 50, 24), dtype=np.uint8)
        nframe[500:, :] = (58, 108, 48)
        cv2.ellipse(nframe, (620, 240), (24, 12), 0, 0, 360, (86, 62, 32), -1)
        cv2.ellipse(nframe, (620, 240), (24, 12), 0, 0, 360, (96, 70, 36), 2)
        cv2.ellipse(nframe, (920, 240), (26, 14), 0, 0, 360, (94, 56, 34), -1)
        n_oc = cvmod.segment_open_ocean(nframe)
        n_f = cvmod.detect_fish_shadows(nframe, ocean_mask=n_oc, use_yolo=False)
        self.assertEqual(len(n_f), 1)
        self.assertAlmostEqual(n_f[0].cx, 620.0, delta=15.0)

        plum = np.zeros((720, 1280, 3), dtype=np.uint8)
        plum[:380, :] = (50, 54, 78)
        plum[380:, :] = (48, 62, 142)
        cv2.ellipse(plum, (720, 220), (30, 14), 0, 0, 360, (54, 48, 46), -1)
        p_oc = cvmod.segment_open_ocean(plum)
        self.assertEqual(int(p_oc[220, 720]), 255)
        self.assertEqual(int(p_oc[560, 720]), 0)
        p_f = cvmod.detect_fish_shadows(plum, ocean_mask=p_oc, use_yolo=False)
        self.assertEqual(len(p_f), 1)

        # 3. 上游 c68f9d0：贴岸连续暗影倒影拒绝
        sh_f = np.full((720, 1280, 3), (95, 115, 130), dtype=np.uint8)
        sh_f[:, 360:] = (138, 100, 4)
        cv2.rectangle(sh_f, (360, 310), (430, 355), (105, 62, 4), -1)  # 贴岸倒影
        cv2.ellipse(sh_f, (820, 340), (22, 13), 0, 0, 360, (115, 65, 4), -1)  # 独立深海鱼
        sh_hits = cvmod.detect_fish_shadows(sh_f, use_yolo=False)
        self.assertTrue(any(abs(f.cx - 820) <= 25 for f in sh_hits), sh_hits)
        self.assertFalse(any(f.cx < 500 for f in sh_hits), sh_hits)

        # 4. 上游 22c8d95 对话黑名单 + d12fcdd 短气泡变化 + 721d78d/街市图集资源就绪
        self.assertEqual(
            exp_mod.match_dialogue_choice_blacklist(["星海旅行", "普通对话"], exp_mod.DEFAULT_DIALOGUE_CHOICE_BLACKLIST),
            "星海旅行",
        )
        self.assertIsNone(
            exp_mod.match_dialogue_choice_blacklist(["继续剧情", "看看附近"], exp_mod.DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
        )
        sig1 = np.full((24, 64), 200, dtype=np.int16)
        sig2 = sig1.copy()
        sig2[10:12, 10:15] = 170  # 仅 10 格变化，均值差 < 3.5 但局部锐变 >= 12
        self.assertTrue(exp_mod.Exploration._bubble_text_changed(sig1, sig2))
        self.assertTrue(rym.RhythmVision().ready)
        self.assertTrue(bfv.BazaarBridgeLocalizer().ready)

        # 5. #135 头顶昵称长度 >= 2 过滤单字噪声 + #136 check_origin_revisit 已折返 >=1 次绝不提前结束
        rt_one = SimpleNamespace(ocr=lambda **_kw: [SimpleNamespace(text="星"), SimpleNamespace(text="123")])
        self.assertIsNone(mpl._extract_overhead_player_name(rt_one, np.zeros((720, 1280, 3), dtype=np.uint8)))
        rt_two = SimpleNamespace(ocr=lambda **_kw: [SimpleNamespace(text="星"), SimpleNamespace(text="星旅")])
        self.assertEqual(mpl._extract_overhead_player_name(rt_two, np.zeros((720, 1280, 3), dtype=np.uint8)), "星旅")

        st_turn1 = cp.CoastalBridgeState(origin_feat="orig", true_turnarounds=1)
        self.assertFalse(
            cp.check_origin_revisit(st_turn1, 120.0, "cur", lambda *_: (True, 0, 5, 20, 0.95), patrol_mode="single_pass")
        )

        # 6. #136 实拍扇贝 r5_cp5（检出 (694,96)、排除 (734.8,310.2) 竿尖浮标）与 00b38c07 多尺度
        p_cp5 = Path(r"E:\MaaPetit\debug\mcp_captures\20261205-203053-642_r5_cp5.png")
        if p_cp5.is_file():
            im5 = cv2.imdecode(np.frombuffer(p_cp5.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(im5))), 0)
            hits5 = cvmod.detect_beach_collectibles(im5)
            self.assertTrue(any(((h.cx - 694) ** 2 + (h.cy - 96) ** 2) ** 0.5 <= 20.0 for h in hits5), hits5)
            self.assertFalse(any(((h.cx - 734.8) ** 2 + (h.cy - 310.2) ** 2) ** 0.5 <= 35.0 for h in hits5), hits5)

        p_sc = Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded\media_1796473806698_00b38c07.png"
        )
        if p_sc.is_file():
            sc_raw = cv2.imdecode(np.frombuffer(p_sc.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            border = np.median(np.concatenate([sc_raw[0], sc_raw[-1], sc_raw[:, 0], sc_raw[:, -1]], axis=0), axis=0).astype(np.uint8)
            for ratio in (0.22, 0.30, 0.45, 0.60):
                rs = cv2.resize(
                    sc_raw,
                    (max(8, int(sc_raw.shape[1] * ratio)), max(8, int(sc_raw.shape[0] * ratio))),
                    interpolation=cv2.INTER_AREA,
                )
                canv = np.full((720, 1280, 3), border, dtype=np.uint8)
                canv[240 : 240 + rs.shape[0], 360 : 360 + rs.shape[1]] = rs
                hits_sc = cvmod.detect_beach_collectibles(canv)
                self.assertGreaterEqual(len(hits_sc), 1, f"00b38c07@{ratio}x missed")

    def test_stage6_surf_filter_glow_shallow_and_map_south_coast_ocr(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import coastal_patrol as cp
        import coastal_vision as cvmod
        import river_vision as rv
        from navigation import map_player_loc as mpl

        cap = Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )

        # 1. 冷蓝白退潮浪花反光条（r6_cp1）与 r6_cp2 / r6_pre / r5_cp4 全部 0 误检；合成细长冷蓝白条也拒绝。
        syn_surf = np.full((720, 1280, 3), (95, 90, 88), dtype=np.uint8)
        cv2.rectangle(syn_surf, (780, 140), (836, 155), (234, 210, 165), -1)  # 56x15 ar=3.73 冷蓝白浪条
        cv2.ellipse(syn_surf, (450, 240), (18, 14), 0, 0, 360, (234, 212, 167), -1)  # 紧凑冷蓝白浪沫 B-R=67, S~73
        self.assertEqual(cvmod.detect_beach_collectibles(syn_surf), [])

        for fn in (
            "20261205-210658-040_r6_s1_cp1.png",
            "20261205-210807-353_r6_s1_cp2.png",
            "20261205-210516-362_r6_precheck.png",
            "20261205-202922-123_r5_cp4.png",
        ):
            p = cap / fn
            if p.is_file():
                fr = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(cvmod.detect_beach_collectibles(fr), [], fn)

        # 2. 夜间发光青绿浅海海草带（r6_s1_cp2）：shore_water ahead >= 0.45 且 is_coastal_beach_scene == True。
        p_cp2 = cap / "20261205-210807-353_r6_s1_cp2.png"
        if p_cp2.is_file():
            fr2 = cv2.imdecode(np.frombuffer(p_cp2.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            sh2 = cvmod.segment_coastal_shore_water(fr2)
            self.assertGreaterEqual(cp.ahead_corridor_water_ratio(sh2), 0.45)
            self.assertTrue(rv.is_coastal_beach_scene(fr2))

        # 3. 4 张实机 M 地图 analyze_south_coast_map + t_beach 验证（零 UID/昵称日志）。
        map_cases = [
            (cap / "20261205-194451-139_r4_cp2.png", False),
            (udir / "media_1796471602655_3154683a.jpg", False),
            (cap / "20261205-184912-326_loop_cp2.png", True),
            (udir / "media_1796471614395_5a6e2fbb.jpg", True),
        ]
        for mp, exp_vis in map_cases:
            if mp.is_file():
                im = cv2.imdecode(np.frombuffer(mp.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                arr = mpl.detect_map_player_arrow(im)
                ci = mpl.analyze_south_coast_map(im, player_xy=arr)
                self.assertEqual(ci.is_south_coast_visible, exp_vis, mp.name)
                if mp.name.endswith("5a6e2fbb.jpg"):
                    self.assertIsNotNone(ci.t_beach)
                    self.assertGreater(ci.t_beach, 0.45)
                    self.assertLess(ci.t_beach, 0.75)

        # 4. 地图直接 OCR 发现玩家昵称（不依赖主画面头顶昵称）+ 最多 3 次 swipe + MAD<1.5 早停 + 零昵称明文日志。
        south_syn = np.full((720, 1280, 3), (180, 190, 195), dtype=np.uint8)
        south_syn[200:340, 100:1100] = (90, 195, 225)   # 黄沙带 (H~24, S~153, V=225, R-B=135)
        south_syn[340:500, 0:1280] = (175, 180, 30)     # 南侧青蓝海面 (H~91, S~212, V=180)
        top_syn = np.full((720, 1280, 3), (140, 150, 160), dtype=np.uint8)
        top_syn[100:160, 200:500] = (90, 195, 225)      # 少量沙（<70k）触发继续下拉
        st_m = {"open": False, "step": 0}
        logs_m: list[str] = []
        sw_cnt = {"n": 0}

        class _MapOcrRT:
            stopped = False
            def capture(self):
                return south_syn if st_m["step"] >= 2 else top_syn
            def ocr(self, roi=None, frame=None):
                if roi == mpl.OVERHEAD_NAME_ROI:
                    return []  # 主画面无头顶昵称
                if st_m["step"] >= 2:
                    return [
                        SimpleNamespace(text="星海星", box=(100, 60, 80, 24)),
                        SimpleNamespace(text="区域负荷", box=(900, 60, 80, 24)),
                        SimpleNamespace(text="测昵称", box=(120, 270, 60, 22)),
                    ]
                return []
            def find_text(self, *_a, **_kw):
                return None
            def press_key(self, _vk, **_kw):
                st_m["open"] = not st_m["open"]
            def swipe(self, *_a, **_kw):
                sw_cnt["n"] += 1
                st_m["step"] += 1
                return True
            def click(self, *_a, **_kw):
                st_m["open"] = False
            def sleep(self, _s):
                pass
            def log(self, msg, **_kw):
                logs_m.append(msg)

        # 用 2 步才到南海岸（step=1 给不同灰度防 MAD<1.5 早停）
        mid_syn = top_syn.copy()
        mid_syn[150:220, 300:700] = (90, 195, 225)
        rt_m = _MapOcrRT()
        rt_m.capture = lambda: top_syn if st_m["step"] == 0 else (mid_syn if st_m["step"] == 1 else south_syn)
        trk_ocr = mpl.MapPositionTracker()
        with (
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: st_m["open"]),
            mock.patch("river_vision.is_map_overlay_frame", return_value=False),
        ):
            ok_o, xy_o = trk_ocr.probe(rt_m, SimpleNamespace(release=lambda: None), now=40.0)
        self.assertTrue(ok_o)
        self.assertEqual(sw_cnt["n"], 2)
        self.assertEqual(trk_ocr._coord_mode, "name")
        self.assertIsNotNone(trk_ocr.last_coast_info)
        self.assertTrue(trk_ocr.last_coast_info.is_south_coast_visible)
        self.assertTrue(trk_ocr.last_coast_info.near_west_end)  # px=150 <= x_west(100)+90
        self.assertTrue(trk_ocr.visited_west_end)
        self.assertAlmostEqual(xy_o[0], 150.0, delta=2.0)
        self.assertTrue(any("M 地图 OCR 定位(mode=name)" in ln and "滩位 t=" in ln for ln in logs_m), logs_m)
        # 严禁在日志中明文回显玩家昵称！
        self.assertFalse(any("测昵称" in ln for ln in logs_m), logs_m)

        # MAD < 1.5 早停：画面静止不动时第 1 次 swipe 后立即停止，不空滑满 3 次。
        sw_flat = {"n": 0}
        st_f = {"open": False}
        rt_flat = SimpleNamespace(
            stopped=False,
            capture=lambda: top_syn,
            ocr=lambda **_kw: [],
            find_text=lambda *_a, **_kw: None,
            press_key=lambda *_a, **_kw: st_f.__setitem__("open", not st_f["open"]),
            swipe=lambda *_a, **_kw: sw_flat.__setitem__("n", sw_flat["n"] + 1) or True,
            click=lambda *_a, **_kw: st_f.__setitem__("open", False),
            sleep=lambda _s: None,
            log=lambda *_a, **_kw: None,
        )
        with (
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: st_f["open"]),
            mock.patch("river_vision.is_map_overlay_frame", return_value=False),
        ):
            mpl.MapPositionTracker().probe(rt_flat, SimpleNamespace(release=lambda: None), now=50.0)
        self.assertEqual(sw_flat["n"], 1)

        # 5. #144 & #145：栈桥遮阳伞检测（bd47df4a == True，全部沙滩/桥头/坡道负例 == False）、
        #    umbrella 帧不把伞面当 land_mask 雪边、PIER_NPC_KEYWORDS 匹配、f0bb1add 贝壳 0 误检。
        from agent.action import coastal_pickup as pk_mod
        self.assertEqual(pk_mod.match_pier_npc_keyword(["与艾莎莎尼交谈"]), "艾莎莎尼")
        self.assertEqual(pk_mod.match_pier_npc_keyword(["星海航行"]), "星海航行")
        self.assertIsNone(pk_mod.match_pier_npc_keyword(["碎贝壳", "珊瑚枝"]))
        self.assertAlmostEqual(cp.BYPASS_STRAFE_STAGE1_S, 1.30, places=2)

        p_umb = udir / "media_1796477017942_bd47df4a.jpg"
        if p_umb.is_file():
            im_u = cv2.imdecode(np.frombuffer(p_umb.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            in_u, r_u = cvmod.detect_pier_umbrella_canopy(im_u)
            self.assertTrue(in_u, f"bd47df4a ratio={r_u}")
            self.assertEqual(int(np.count_nonzero(cvmod.segment_inland_edge_mask(im_u))), 0)

        for neg_p in (
            udir / "media_1796471479998_0a4bac7e.jpg",
            udir / "media_1796477081103_f0bb1add.jpg",
            cap / "20261205-203053-642_r5_cp5.png",
            cap / "20261205-202922-123_r5_cp4.png",
            cap / "20261205-210516-362_r6_precheck.png",
            cap / "20261205-210658-040_r6_s1_cp1.png",
            cap / "20261205-210807-353_r6_s1_cp2.png",
            udir / "media_1796467809065_652cdd34.jpg",
            cap / "20261205-185000-233_loop_anomaly_map_stuck.png",
            udir / "media_1796470009845_bed1238a.jpg",
        ):
            if neg_p.is_file():
                im_n = cv2.imdecode(np.frombuffer(neg_p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertFalse(cvmod.detect_pier_umbrella_canopy(im_n)[0], neg_p.name)

        p_ramp = udir / "media_1796477081103_f0bb1add.jpg"
        if p_ramp.is_file():
            im_r = cv2.imdecode(np.frombuffer(p_ramp.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(cvmod.detect_beach_collectibles(im_r), [], "f0bb1add orig")
            im_r16 = cv2.resize(im_r, (1280, 720), interpolation=cv2.INTER_AREA)
            self.assertEqual(cvmod.detect_beach_collectibles(im_r16), [], "f0bb1add 1280x720")

    def test_review_148_single_pass_guard_ocr_distance_and_pier_npc(self):
        from unittest import mock
        import cv2
        import numpy as np
        from agent.action import coastal_pickup as pk_mod
        from navigation.map_player_loc import MapCoastInfo
        from types import SimpleNamespace

        # 1. Medium-1: single_pass 首折中段抑制 + 双端覆盖校验 + 最多抑制 2 次防死循环。
        ci_mid = MapCoastInfo(
            is_south_coast_visible=True, sea_south_px=120000, sand_px=95000,
            x_west=145, x_east=1037, dx_west=320.0, dx_east=572.0,
            near_west_end=False, near_east_end=False,
        )
        ci_west = MapCoastInfo(
            is_south_coast_visible=True, sea_south_px=120000, sand_px=95000,
            x_west=145, x_east=1037, dx_west=35.0, dx_east=857.0,
            near_west_end=True, near_east_end=False,
        )
        ci_east = MapCoastInfo(
            is_south_coast_visible=True, sea_south_px=120000, sand_px=95000,
            x_west=145, x_east=1037, dx_west=850.0, dx_east=42.0,
            near_west_end=False, near_east_end=True,
        )
        fn = pk_mod._should_suppress_single_pass_turn
        # 首折在中段障碍 -> 抑制；首折到达西尽头 -> 放行。
        self.assertTrue(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=0, coast_info=ci_mid, visited_west_end=False, visited_east_end=False, suppressed_turns=0))
        self.assertFalse(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=0, coast_info=ci_west, visited_west_end=True, visited_east_end=False, suppressed_turns=0))
        # 第 2 折未双端覆盖（同端重复或东侧卡在 >90px）-> 抑制；双端均已访问 -> 放行。
        self.assertTrue(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=1, coast_info=ci_west, visited_west_end=True, visited_east_end=False, suppressed_turns=0))
        self.assertTrue(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=1, coast_info=ci_mid, visited_west_end=True, visited_east_end=False, suppressed_turns=1))
        self.assertFalse(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=1, coast_info=ci_east, visited_west_end=True, visited_east_end=True, suppressed_turns=1))
        # 已达抑制上限 2 次 -> 强制放行（防 patrol_minutes=0 死循环）。
        self.assertFalse(fn(count_true=True, patrol_mode="single_pass", true_turnarounds=1, coast_info=ci_mid, visited_west_end=True, visited_east_end=False, suppressed_turns=2))
        # 非 single_pass 或本身不计入 -> 不抑制。
        self.assertFalse(fn(count_true=True, patrol_mode="scheduled", true_turnarounds=0, coast_info=ci_mid, visited_west_end=False, visited_east_end=False, suppressed_turns=0))
        self.assertFalse(fn(count_true=False, patrol_mode="single_pass", true_turnarounds=0, coast_info=ci_mid, visited_west_end=False, visited_east_end=False, suppressed_turns=0))

        # 确认 coastal_fishing.py 同步具备 map_suppressed_turns < 2 与双端覆盖条件。
        cf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\coastal_fishing.py").read_text(encoding="utf-8")
        self.assertIn("map_suppressed_turns < 2", cf_src)
        self.assertIn("later_incomplete = bridge_state.true_turnarounds >= 1 and not both_ends", cf_src)

        # 2. Medium-2: _find_ocr_item_center 过滤无效 box 并取最近中心。
        self.assertIsNone(pk_mod._find_ocr_item_center([SimpleNamespace(text="碎贝壳")], "shell_coral", "shell"))
        self.assertIsNone(pk_mod._find_ocr_item_center([SimpleNamespace(text="碎贝壳", box=(600, 350, 0, 20))], "shell_coral", "shell"))
        c_xy = pk_mod._find_ocr_item_center(
            [
                SimpleNamespace(text="碎贝壳", box=(720, 160, 60, 20)),
                SimpleNamespace(text="碎贝壳", box=(610, 340, 60, 20)),
                SimpleNamespace(text="杂草", box=(630, 400, 20, 10)),
            ],
            "shell_coral",
            "shell",
        )
        self.assertEqual(c_xy, (640.0, 350.0))

        # 3. 端到端 _run_patrol_cycle 轻量桩：验证 Medium-2（远距不按 F / 近距不消失不虚增 / 补按消失计 1 / 无 box 兼容）与 Low-1（横切拦 NPC / all_coastal 空 OCR 重试拦 NPC）。
        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        zero_mask = np.zeros((720, 1280), dtype=np.uint8)
        left_ocean = zero_mask.copy()
        left_ocean[:, :220] = 255
        right_land = zero_mask.copy()
        right_land[:, 980:] = 255

        def _run_scenario(
            ocr_seq,
            *,
            filter_mode="shell_coral",
            pickup_hit=False,
            cut_has_land=True,
            max_caps=12,
        ):
            clk = {"t": 100.0}
            pressed: list[str] = []
            cams: list[tuple[int, int]] = []
            held: list[str] = []
            down_hist: list[str] = []
            logs: list[str] = []
            idx = {"ocr": 0, "cap": 0}

            class _FakeRT:
                controller = object()
                stopped = False

                def capture(self):
                    idx["cap"] += 1
                    if idx["cap"] >= max_caps:
                        self.stopped = True
                    return dummy_frame

                def ocr(self, **_kw):
                    i = idx["ocr"]
                    idx["ocr"] += 1
                    if i < len(ocr_seq):
                        return ocr_seq[i]
                    return ocr_seq[-1] if ocr_seq else []

                def find_text(self, *_a, **_kw):
                    return None

                def press_key(self, key, post_delay=0.0):
                    pressed.append(key)
                    clk["t"] += float(post_delay)

                def sleep(self, sec):
                    clk["t"] += float(sec)

                def log(self, msg, **_kw):
                    logs.append(msg)

            class _FakeAdapter:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}

                def check(self):
                    pass

                def _down(self, b):
                    held.append(b)
                    down_hist.append(b)

                def _up(self, b):
                    if b in held:
                        held.remove(b)

                def wait(self, sec, **_kw):
                    clk["t"] += float(sec)

                def release(self):
                    held.clear()

            class _FakeTracker:
                last_probe_at = 0.0
                disabled_until = 0.0
                disabled_star_sea = True
                visited_west_end = False
                visited_east_end = False
                last_coast_info = None

                def check_star_sea(self, _f):
                    return False

                def prime_player_name(self, _rt, _f):
                    return None

                def probe(self, *_a, **_kw):
                    return None

            class _FakePickup:
                ready = True

                def detect(self, _f):
                    return object() if pickup_hit else None

            class _FakeDlg:
                def detect(self, _f):
                    return None

            rt = _FakeRT()
            ad = _FakeAdapter()
            fake_time = SimpleNamespace(monotonic=lambda: clk["t"])
            land_used = right_land if cut_has_land else zero_mask
            fake_coast = SimpleNamespace(has_ahead_coast=True, ahead_x=220.0, side_x=220.0, steer_err_x=0.0)
            fake_land = SimpleNamespace(
                has_ahead_edge=cut_has_land, land_ratio=0.18 if cut_has_land else 0.0,
                ahead_x=980.0 if cut_has_land else None, side_x=980.0 if cut_has_land else None,
                steer_err_x=0.0,
            )
            cfg = pk_mod.CoastalPickupConfig(filter_mode=filter_mode, patrol_minutes=1.0, auto_jump=False)
            with (
                mock.patch.object(pk_mod, "task_time", fake_time),
                mock.patch("coastal_vision.segment_open_ocean", return_value=left_ocean),
                mock.patch("coastal_vision.segment_coastal_shore_water", return_value=left_ocean),
                mock.patch("coastal_vision.segment_inland_edge_mask", return_value=land_used),
                mock.patch("coastal_vision.segment_dry_sand_mask", return_value=zero_mask),
                mock.patch("coastal_vision.detect_ocean_side", return_value="left"),
                mock.patch("coastal_vision.detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch("coastal_vision.detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch("coastal_vision.detect_beach_collectibles", return_value=[]),
                mock.patch("coastal_vision.analyze_coastline", return_value=fake_coast),
                mock.patch("coastal_vision.analyze_beach_land_edge", return_value=fake_land),
                mock.patch("coastal_vision.coastal_scene_motion", return_value=5.0),
                mock.patch("coastal_vision.extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch("coastal_vision.has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                mock.patch("coastal_patrol.evaluate_bridge_glide", return_value=("normal", 0)),
                mock.patch("daily.exploration.PickupDetector", return_value=_FakePickup()),
                mock.patch("daily.exploration.DialogueDetector", return_value=_FakeDlg()),
                mock.patch("navigation.map_player_loc.MapPositionTracker", return_value=_FakeTracker()),
                mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cams.append((dx, dy))),
            ):
                st = pk_mod.CoastalPickupAction()._run_patrol_cycle(rt, ad, cfg, 1)
            return st, pressed, cams, held, down_hist, logs

        # 3a. 远距气泡 (>150px) -> 不按 interact、计数为 0、产生向右温和转向 (dx > 0)。
        st_far, pr_far, cam_far, held_far, _, _ = _run_scenario(
            [[SimpleNamespace(text="碎贝壳", box=(720, 170, 60, 26))]],
            max_caps=8,
        )
        self.assertEqual(pr_far, [])
        self.assertEqual(st_far.shells, 0)
        self.assertTrue(any(dx > 0 for dx, _ in cam_far), cam_far)
        self.assertEqual(held_far, [])

        # 3b. 近距气泡 (<=150px) 但复检始终不消失 -> 初按 + 短走 0.30s 补按共 2 次，stats.shells 仍为 0，无粘键。
        st_stay, pr_stay, _, held_stay, dh_stay, _ = _run_scenario(
            [[SimpleNamespace(text="碎贝壳", box=(610, 320, 60, 26))]],
            max_caps=10,
        )
        self.assertEqual(pr_stay.count("interact"), 2, pr_stay)
        self.assertEqual(st_stay.shells, 0)
        self.assertIn("W", dh_stay)
        self.assertEqual(held_stay, [])

        # 3c. 近距气泡补按后消失 -> 累加 stats.shells == 1。
        st_ok, pr_ok, _, held_ok, _, _ = _run_scenario(
            [
                [SimpleNamespace(text="碎贝壳", box=(610, 320, 60, 26))],
                [SimpleNamespace(text="碎贝壳", box=(610, 320, 60, 26))],
                [],
            ],
            max_caps=10,
        )
        self.assertEqual(pr_ok.count("interact"), 2, pr_ok)
        self.assertEqual(st_ok.shells, 1)
        self.assertEqual(held_ok, [])

        # 3d. 无 box 合成桩 -> 按 1 次 interact 兼容计 1。
        st_nb, pr_nb, _, held_nb, _, _ = _run_scenario(
            [[SimpleNamespace(text="珊瑚枝")]],
            max_caps=9,
        )
        self.assertEqual(pr_nb.count("interact"), 1, pr_nb)
        self.assertEqual(st_nb.corals, 1)
        self.assertEqual(held_nb, [])

        # 3e. Low-1: _cut_inland_to_land_edge 周期 OCR 命中艾莎莎尼 -> 立即停止 (停止=pier_npc)，不按 interact。
        st_cut, pr_cut, _, held_cut, _, logs_cut = _run_scenario(
            [[SimpleNamespace(text="与艾莎莎尼交谈", box=(580, 300, 120, 28))]],
            cut_has_land=False,
            max_caps=8,
        )
        self.assertEqual(pr_cut, [])
        self.assertEqual(held_cut, [])
        self.assertTrue(any("停止=pier_npc" in ln for ln in logs_cut), logs_cut)

        # 3f. Low-1: all_coastal [F] 分支首帧 OCR 为空 -> 重试 OCR 命中「星海航行」-> 禁按 interact 且触发后退撤离。
        st_all, pr_all, _, held_all, dh_all, logs_all = _run_scenario(
            [[], [SimpleNamespace(text="星海航行", box=(600, 320, 90, 26))]],
            filter_mode="all_coastal",
            pickup_hit=True,
            max_caps=8,
        )
        self.assertEqual(pr_all, [])
        self.assertEqual(st_all.others, 0)
        self.assertIn("S", dh_all)
        self.assertEqual(held_all, [])
        self.assertTrue(any("星海航行" in ln for ln in logs_all), logs_all)

    def test_stage7_pier_ramp_bypass_and_name_feet_offset(self):
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import numpy as np
        import coastal_patrol as cp
        import coastal_vision as cvmod
        from navigation import map_player_loc as mpl

        cap = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = pathlib.Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )

        # 1. MAP_NAME_TO_FEET_DY == 32.0: mode="name" 传入 analyze_south_coast_map 的 y 偏移 +32px，mode="arrow" 保持原 y。
        self.assertAlmostEqual(mpl.MAP_NAME_TO_FEET_DY, 32.0, places=2)
        p_map = udir / "media_1796471614395_5a6e2fbb.jpg"
        if p_map.is_file():
            im_map = cv2.imdecode(np.frombuffer(p_map.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            im_map_720 = cv2.resize(im_map, (1280, 720), interpolation=cv2.INTER_AREA)
            ci_raw_name = mpl.analyze_south_coast_map(im_map_720, player_xy=(345.0, 269.0))
            ci_feet = mpl.analyze_south_coast_map(im_map_720, player_xy=(345.0, 269.0 + mpl.MAP_NAME_TO_FEET_DY))
            self.assertIsNotNone(ci_raw_name.t_beach)
            self.assertIsNotNone(ci_feet.t_beach)
            self.assertGreater(ci_feet.t_beach, ci_raw_name.t_beach + 0.20)

            seen_pts: list[tuple[float, float]] = []
            real_analyze = mpl.analyze_south_coast_map

            def _spy_analyze(frame_arg, player_xy=None):
                if player_xy is not None:
                    seen_pts.append(player_xy)
                return real_analyze(frame_arg, player_xy=player_xy)

            logs_n: list[str] = []
            st_m = {"open": False}
            rt_name = SimpleNamespace(
                stopped=False,
                capture=lambda: im_map_720,
                ocr=lambda **_kw: [SimpleNamespace(text="测昵称", center=(345, 269), box=(315, 259, 60, 20))],
                find_text=lambda *_a, **_kw: SimpleNamespace(text="测昵称", center=(345, 269), box=(315, 259, 60, 20)),
                press_key=lambda *_a, **_kw: st_m.__setitem__("open", not st_m["open"]),
                swipe=lambda *_a, **_kw: True,
                click=lambda *_a, **_kw: st_m.__setitem__("open", False),
                sleep=lambda _s: None,
                log=lambda msg, **_kw: logs_n.append(msg),
            )
            with (
                mock.patch.object(mpl, "analyze_south_coast_map", side_effect=_spy_analyze),
                mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: st_m["open"]),
                mock.patch("river_vision.is_map_overlay_frame", return_value=False),
            ):
                trk_n = mpl.MapPositionTracker(player_name="测昵称")
                ok_n, xy_n = trk_n.probe(rt_name, SimpleNamespace(release=lambda: None), now=10.0)
            self.assertTrue(ok_n)
            self.assertEqual(xy_n, (345.0, 269.0))
            self.assertIn((345.0, 301.0), seen_pts)
            self.assertFalse(any("测昵称" in ln for ln in logs_n), logs_n)

            # mode="arrow" 不加 +32px 偏移。
            seen_arrow: list[tuple[float, float]] = []
            st_a = {"open": False}
            rt_arr = SimpleNamespace(
                stopped=False,
                capture=lambda: im_map_720,
                ocr=lambda **_kw: [],
                find_text=lambda *_a, **_kw: None,
                press_key=lambda *_a, **_kw: st_a.__setitem__("open", not st_a["open"]),
                swipe=lambda *_a, **_kw: True,
                click=lambda *_a, **_kw: st_a.__setitem__("open", False),
                sleep=lambda _s: None,
                log=lambda *_a, **_kw: None,
            )
            with (
                mock.patch.object(
                    mpl,
                    "analyze_south_coast_map",
                    side_effect=lambda f, player_xy=None: (seen_arrow.append(player_xy) if player_xy else None) or real_analyze(f, player_xy=player_xy),
                ),
                mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: st_a["open"]),
                mock.patch("river_vision.is_map_overlay_frame", return_value=False),
            ):
                trk_a = mpl.MapPositionTracker()
                ok_a, xy_a = trk_a.probe(rt_arr, SimpleNamespace(release=lambda: None), now=20.0)
            self.assertTrue(ok_a)
            self.assertIsNotNone(xy_a)
            self.assertTrue(seen_arrow)
            self.assertAlmostEqual(seen_arrow[-1][1], xy_a[1], places=2)

        # 2. detect_pier_ramp_or_dock: 5/5 正例 True + 正常沙滩/礁石/雪边负例全 False + 栈桥贝壳误检全 0。
        self.assertEqual(cvmod.detect_pier_ramp_or_dock(None), (False, 0.0))
        self.assertEqual(cvmod.detect_pier_ramp_or_dock(np.zeros((80, 80, 3), dtype=np.uint8)), (False, 0.0))
        pier_pos = [
            cap / "20261205-215930-032_r7_cp1.png",
            udir / "media_1796479173524_bdb419a4.jpg",
            udir / "media_1796477017942_bd47df4a.jpg",
            udir / "media_1796471479998_0a4bac7e.jpg",
            udir / "media_1796477081103_f0bb1add.jpg",
        ]
        for p in pier_pos:
            if p.is_file():
                im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                hit_p, sc_p = cvmod.detect_pier_ramp_or_dock(im)
                self.assertTrue(hit_p, f"{p.name} expected pier True (score={sc_p:.2f})")
                self.assertEqual(cvmod.detect_beach_collectibles(im), [], f"{p.name} collectibles expected []")

        p_def2 = cap / "20261205-215747-198_map_s7_0_default2.png"
        if p_def2.is_file():
            im_d2 = cv2.imdecode(np.frombuffer(p_def2.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(cvmod.detect_beach_collectibles(im_d2), [], "map_s7_0_default2 expected []")

        pier_negs = [
            cap / "20261205-203053-642_r5_cp5.png",
            cap / "20261205-202922-123_r5_cp4.png",
            cap / "20261205-210516-362_r6_precheck.png",
            cap / "20261205-210658-040_r6_s1_cp1.png",
            cap / "20261205-210807-353_r6_s1_cp2.png",
            udir / "media_1796467809065_652cdd34.jpg",
            cap / "20261205-185000-233_loop_anomaly_map_stuck.png",
            udir / "media_1796470009845_bed1238a.jpg",
            cap / "20261205-192734-253_pickup_drift_1927.png",
            cap / "20261205-174749-398_live_cp1.png",
            cap / "20261205-174828-068_live_cp2.png",
            cap / "20261205-175017-391_live_cp3.png",
            cap / "20261205-180825-091_user_report_1807.png",
            cap / "20261205-180224-886_live_r3_cp3.png",
            udir / "media_1796447396425_2f745003.jpg",
        ]
        for p in pier_negs:
            if p.is_file():
                im = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                hit_n, sc_n = cvmod.detect_pier_ramp_or_dock(im)
                self.assertFalse(hit_n, f"{p.name} expected pier False (score={sc_n:.2f})")

        # 3. is_heading_into_coast_end 方向判定。
        ci_w = mpl.MapCoastInfo(is_south_coast_visible=True, sea_south_px=120000, sand_px=95000, near_west_end=True, near_east_end=False)
        ci_e = mpl.MapCoastInfo(is_south_coast_visible=True, sea_south_px=120000, sand_px=95000, near_west_end=False, near_east_end=True)
        self.assertTrue(cp.is_heading_into_coast_end("left", ci_w))
        self.assertFalse(cp.is_heading_into_coast_end("right", ci_w))  # 西端面向东走：绕桥去主沙滩！
        self.assertTrue(cp.is_heading_into_coast_end("right", ci_e))
        self.assertFalse(cp.is_heading_into_coast_end("left", ci_e))

        # 4. try_bypass_wooden_pier: (a) 闭环成功 + 释键 + 滑行锁；(b) 侧移卡墙早停；(c) 直行遇伞早停。
        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        full_m = np.full((720, 1280), 255, dtype=np.uint8)

        def _make_bypass_env():
            clk = {"t": 200.0}
            held: list[str] = []
            seq: list[tuple[str, str, float]] = []
            logs_b: list[str] = []

            class _RT:
                stopped = False
                def capture(self): return clk["t"]
                def sleep(self, s): clk["t"] += float(s)
                def log(self, m, **_kw): logs_b.append(m)

            class _AD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def release(self): held.clear()
                def _down(self, k):
                    held.append(k)
                    seq.append(("down", k, round(clk["t"], 2)))
                def _up(self, k):
                    if k in held:
                        held.remove(k)
                    seq.append(("up", k, round(clk["t"], 2)))
                def wait(self, s, **_kw): clk["t"] += float(s)

            return clk, held, seq, logs_b, _RT(), _AD()

        # 4a. 正常闭环：S 0.85s -> A 平移 2.0s 脱离栈桥 + 0.65s 余量 -> W 直行 3.5s -> D 闭环向海回贴（t_strafe>=2.2 且水占比<0.10）。
        clk, held, seq, logs_b, rt_b, ad_b = _make_bypass_env()
        st_b = cp.CoastalBridgeState()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            ok_bp, walk_bp = cp.try_bypass_wooden_pier(
                rt_b, ad_b, st_b, "right",
                is_pier_fn=lambda t: (t < 202.85, 0.8 if t < 202.85 else 0.0),
                canopy_fn=lambda _t: (False, 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda t, _w, _l: full_m if t >= 202.85 else empty_m,
                motion_fn=lambda *_a, **_kw: 6.5,
            )
        self.assertTrue(ok_bp)
        self.assertFalse(walk_bp)
        self.assertEqual(held, [])
        self.assertEqual([k for op, k, _ in seq if op == "down"], ["S", "A", "W", "D"])
        self.assertGreaterEqual(st_b.bridge_glide_until, clk["t"] + 1.9)
        self.assertGreaterEqual(st_b.bridge_glide_lock_until, clk["t"] + 1.7)
        self.assertTrue(any("识别到木栈桥/坡道，已闭环向内陆平移" in ln and "向海回贴" in ln for ln in logs_b), logs_b)

        # 4b. 侧移连续 2 次 motion < 1.0 卡墙早停 -> (False, False) 且无粘键。
        clk2, held2, seq2, _, rt_b2, ad_b2 = _make_bypass_env()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk2["t"])):
            ok_s, _ = cp.try_bypass_wooden_pier(
                rt_b2, ad_b2, cp.CoastalBridgeState(), "left",
                is_pier_fn=lambda _t: (True, 0.9),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda *_a: empty_m,
                motion_fn=lambda *_a, **_kw: 0.3,
            )
        self.assertFalse(ok_s)
        self.assertEqual(held2, [])
        self.assertEqual([k for op, k, _ in seq2 if op == "down"], ["S", "D"])

        # 4c. 侧移脱离后直行 <0.6s 遇遮阳伞 -> (False, False) 且 W 释放干净。
        clk3, held3, _, _, rt_b3, ad_b3 = _make_bypass_env()
        with mock.patch.object(cp, "task_time", SimpleNamespace(monotonic=lambda: clk3["t"])):
            ok_c, _ = cp.try_bypass_wooden_pier(
                rt_b3, ad_b3, cp.CoastalBridgeState(), "right",
                is_pier_fn=lambda _t: (False, 0.0),
                canopy_fn=lambda t: (t >= 203.0, 0.7 if t >= 203.0 else 0.0),
                segment_fn=lambda _t: empty_m,
                land_fn=lambda _t: empty_m,
                sand_fn=lambda *_a: full_m,
                motion_fn=lambda *_a, **_kw: 5.0,
            )
        self.assertFalse(ok_c)
        self.assertEqual(held3, [])

        # 5. _cut_inland_to_land_edge: t_beach <= 0.34 直接跳过、纯 A/D 侧移不旋转镜头。
        from agent.action import coastal_pickup as pk_mod
        dummy_f = np.zeros((720, 1280, 3), dtype=np.uint8)
        clk4 = {"t": 300.0}
        down4: list[str] = []
        cams4: list[tuple[int, int]] = []
        logs4: list[str] = []

        class _CutRT:
            controller = object()
            stopped = False
            n = 0
            def capture(self):
                self.n += 1
                if self.n >= 4:
                    self.stopped = True
                return dummy_f
            def ocr(self, **_kw): return []
            def find_text(self, *_a, **_kw): return None
            def press_key(self, *_a, **_kw): pass
            def sleep(self, s): clk4["t"] += float(s)
            def log(self, m, **_kw):
                logs4.append(m)
                if "<= 0.34" in m or "向内陆侧移" in m:
                    self.stopped = True

        class _CutAD:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def _down(self, k): down4.append(k)
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk4["t"] += float(s)
            def release(self): pass

        class _CutTrk:
            last_probe_at = 0.0
            disabled_until = 0.0
            disabled_star_sea = False
            visited_west_end = False
            visited_east_end = False
            last_coast_info = mpl.MapCoastInfo(is_south_coast_visible=True, sea_south_px=120000, sand_px=95000, t_beach=0.28)
            def check_star_sea(self, _f): return False
            def probe(self, *_a, **_kw):
                self.last_probe_at = clk4["t"]
                return (True, (200.0, 260.0))

        with (
            mock.patch.object(pk_mod, "task_time", SimpleNamespace(monotonic=lambda: clk4["t"])),
            mock.patch("coastal_vision.segment_open_ocean", return_value=empty_m),
            mock.patch("coastal_vision.segment_coastal_shore_water", return_value=empty_m),
            mock.patch("coastal_vision.segment_inland_edge_mask", return_value=empty_m),
            mock.patch("coastal_vision.segment_dry_sand_mask", return_value=empty_m),
            mock.patch("coastal_vision.detect_ocean_side", return_value="right"),
            mock.patch("coastal_vision.detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch("coastal_vision.detect_pier_umbrella_canopy", return_value=(False, 0.0)),
            mock.patch("daily.exploration.PickupDetector", return_value=SimpleNamespace(ready=True, detect=lambda _f: None)),
            mock.patch("daily.exploration.DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            mock.patch("navigation.map_player_loc.MapPositionTracker", return_value=_CutTrk()),
            mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cams4.append((dx, dy))),
        ):
            pk_mod.CoastalPickupAction()._run_patrol_cycle(
                _CutRT(), _CutAD(), pk_mod.CoastalPickupConfig(patrol_minutes=1.0, auto_jump=False), 1
            )
        self.assertTrue(any("<= 0.34" in ln for ln in logs4), logs4)
        self.assertNotIn("A", down4)
        self.assertNotIn("D", down4)
        self.assertTrue(all(dx == 0 for dx, _ in cams4), cams4)

    def test_stage8_map_vignette_pier_range_and_priority(self):
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import numpy as np
        import coastal_patrol as cp
        import coastal_vision as cvmod
        from agent.action import coastal_pickup as pk_mod
        from navigation import map_player_loc as mpl

        cap = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = pathlib.Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )
        load = lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

        # 1. 暗角全宽 x_span + 木栈桥凸起 pier_x_range + px=208/95/1170 判定 + r4_cp2/3154683a 保持 False。
        for neg_mp in (cap / "20261205-194451-139_r4_cp2.png", udir / "media_1796471602655_3154683a.jpg"):
            if neg_mp.is_file():
                self.assertFalse(mpl.analyze_south_coast_map(load(neg_mp)).is_south_coast_visible, neg_mp.name)

        for mp, pier_py in (
            (udir / "media_1796471614395_5a6e2fbb.jpg", 340.0),  # y=[251,459], t=0.43
            (cap / "20261205-184912-326_loop_cp2.png", 257.0),   # y=[156,354], t=0.51
        ):
            if not mp.is_file():
                continue
            im_m = cv2.resize(load(mp), (1280, 720), interpolation=cv2.INTER_AREA)
            ci_pier = mpl.analyze_south_coast_map(im_m, player_xy=(208.0, pier_py))
            self.assertTrue(ci_pier.is_south_coast_visible, mp.name)
            self.assertLessEqual(ci_pier.x_west, 80, f"{mp.name} x_west={ci_pier.x_west}")
            self.assertGreaterEqual(ci_pier.x_east, 1195, f"{mp.name} x_east={ci_pier.x_east}")
            self.assertIsNotNone(ci_pier.pier_x_range, mp.name)
            pw = ci_pier.pier_x_range[1] - ci_pier.pier_x_range[0] + 1
            self.assertTrue(40 <= pw <= 140, f"{mp.name} pier_x_range={ci_pier.pier_x_range}")
            self.assertTrue(ci_pier.is_near_pier, f"{mp.name} px=208 pier={ci_pier.pier_x_range}")
            self.assertFalse(ci_pier.near_west_end, f"{mp.name} px=208 must not be near_west_end")
            self.assertFalse(ci_pier.near_east_end, mp.name)

            ci_w = mpl.analyze_south_coast_map(im_m, player_xy=(95.0, 257.0))
            self.assertFalse(ci_w.is_near_pier, f"{mp.name} px=95 pier={ci_w.pier_x_range}")
            self.assertTrue(ci_w.near_west_end, f"{mp.name} px=95 x_west={ci_w.x_west}")

            ci_e = mpl.analyze_south_coast_map(im_m, player_xy=(1170.0, 257.0))
            self.assertFalse(ci_e.is_near_pier, mp.name)
            self.assertTrue(ci_e.near_east_end, f"{mp.name} px=1170 x_east={ci_e.x_east}")

        # probe() 命中 px=208 时输出「位于木栈桥区域，非尽头」、不置 visited_west_end、零明文昵称。
        p_m5 = udir / "media_1796471614395_5a6e2fbb.jpg"
        if p_m5.is_file():
            im_m5 = cv2.resize(load(p_m5), (1280, 720), interpolation=cv2.INTER_AREA)
            logs_p: list[str] = []
            st_o = {"open": False}
            rt_p = SimpleNamespace(
                stopped=False,
                capture=lambda: im_m5,
                ocr=lambda **_kw: [],
                find_text=lambda *_a, **_kw: SimpleNamespace(text="隐私昵称", center=(208, 308), box=(180, 298, 56, 20)),
                press_key=lambda *_a, **_kw: st_o.__setitem__("open", not st_o["open"]),
                swipe=lambda *_a, **_kw: True,
                click=lambda *_a, **_kw: st_o.__setitem__("open", False),
                sleep=lambda _s: None,
                log=lambda m, **_kw: logs_p.append(m),
            )
            with (
                mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, _f: st_o["open"]),
                mock.patch("river_vision.is_map_overlay_frame", return_value=False),
            ):
                trk_p = mpl.MapPositionTracker(player_name="隐私昵称", player_name_probed=True)
                ok_p, _ = trk_p.probe(rt_p, SimpleNamespace(release=lambda: None), now=10.0)
            self.assertTrue(ok_p)
            self.assertTrue(trk_p.last_coast_info.is_near_pier)
            self.assertFalse(trk_p.visited_west_end)
            self.assertTrue(any("位于木栈桥区域，非尽头" in ln for ln in logs_p), logs_p)
            self.assertFalse(any("已达西尽头" in ln for ln in logs_p), logs_p)
            self.assertFalse(any("隐私昵称" in ln for ln in logs_p), logs_p)

        # 2. 6 张栈桥图 has_ahead_boulder_wall == (False, 0.0)；5 张真巨石墙 True 且 blk >= 0.78；5 张开阔沙滩 False。
        for p in (
            cap / "20261205-215930-032_r7_cp1.png",
            udir / "media_1796479173524_bdb419a4.jpg",
            udir / "media_1796477017942_bd47df4a.jpg",
            udir / "media_1796471479998_0a4bac7e.jpg",
            udir / "media_1796477081103_f0bb1add.jpg",
            cap / "20261205-195131-997_bridge_stuck_1951.png",
        ):
            if p.is_file():
                self.assertEqual(cvmod.has_ahead_boulder_wall(load(p)), (False, 0.0), p.name)

        for p in (
            udir / "media_1796470009845_bed1238a.jpg",
            cap / "20261205-192734-253_pickup_drift_1927.png",
            cap / "20261205-180825-091_user_report_1807.png",
            cap / "20261205-173422-195_coast_end_stuck_now.png",
            cap / "20261205-181444-010_probe_bg_current.png",
        ):
            if p.is_file():
                hw, blk = cvmod.has_ahead_boulder_wall(load(p))
                self.assertTrue(hw, f"{p.name} blk={blk:.3f}")
                self.assertGreaterEqual(blk, 0.78, f"{p.name} blk={blk:.3f}")

        for p in (
            cap / "20261205-202922-123_r5_cp4.png",
            cap / "20261205-203053-642_r5_cp5.png",
            cap / "20261205-210807-353_r6_s1_cp2.png",
            cap / "20261205-185000-233_loop_anomaly_map_stuck.png",
            udir / "media_1796467809065_652cdd34.jpg",
        ):
            if p.is_file():
                self.assertFalse(cvmod.has_ahead_boulder_wall(load(p))[0], p.name)

        # 3. 优先级：is_near_pier / is_pier_frame 豁免 is_heading_into_coast_end 与 dead_end，保底掉头不写 dead_ends。
        ci_fake_both = mpl.MapCoastInfo(
            is_south_coast_visible=True, sea_south_px=120000, sand_px=95000,
            near_west_end=True, is_near_pier=True, pier_x_range=(199, 272),
        )
        self.assertFalse(cp.is_heading_into_coast_end("left", ci_fake_both))

        class _StubTrk:
            disabled_star_sea = False
            last_probe_at = 0.0
            def __init__(self, xy, ci):
                self._xy = xy
                self.last_coast_info = ci
                self.recorded = []
            def probe(self, *_a, **_kw):
                self.last_probe_at = 50.0
                return (True, self._xy)
            def is_near_dead_end(self, *_a, **_kw):
                return True
            def is_stalled_since(self, *_a, **_kw):
                return True
            def is_ping_pong_turn(self, *_a, **_kw):
                return False
            def record_dead_end(self, xy, side, now=0.0):
                self.recorded.append((xy, side))
            def record_turn(self, _xy):
                pass

        rt_noop = SimpleNamespace(log=lambda *_a, **_kw: None)
        t_pf = _StubTrk((208.0, 225.0), mpl.MapCoastInfo(True, 120000, 95000, near_west_end=False, is_near_pier=False))
        ft_pf, _ = cp.probe_map_stall_decision(rt_noop, None, t_pf, cp.CoastalBridgeState(), "left", now=50.0, force_turnaround=False, is_pier_frame=True)
        self.assertFalse(ft_pf)

        t_pm = _StubTrk((208.0, 225.0), ci_fake_both)
        ft_pm, _ = cp.probe_map_stall_decision(rt_noop, None, t_pm, cp.CoastalBridgeState(), "left", now=50.0, force_turnaround=False, is_pier_frame=False)
        self.assertFalse(ft_pm)

        t_end = _StubTrk((95.0, 225.0), mpl.MapCoastInfo(True, 120000, 95000, near_west_end=True, is_near_pier=False))
        ft_end, _ = cp.probe_map_stall_decision(rt_noop, None, t_end, cp.CoastalBridgeState(), "left", now=50.0, force_turnaround=False, is_pier_frame=False)
        self.assertTrue(ft_end)

        cp.handle_turnaround_ping_pong(
            rt_noop, None, t_pm, cp.CoastalBridgeState(), "left",
            walk_time=20.0, now=50.0, curr_xy=(208.0, 225.0),
            segment_fn=None, relative_camera_fn=None, record_dead_end=False,
        )
        self.assertEqual(t_pm.recorded, [])

        # 4. 端到端 CoastalPickupAction：木桥绕桥失败保底掉头不写 dead_ends & 不置 visited_west_end；巨石墙 >=0.78 2 帧秒掉头。
        dummy_f = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        left_oc = empty_m.copy(); left_oc[:, :200] = 255
        right_lm = empty_m.copy(); right_lm[:, 980:] = 255
        fake_coast = SimpleNamespace(has_ahead_coast=True, ahead_x=200.0, side_x=200.0, steer_err_x=0.0)
        fake_land = SimpleNamespace(has_ahead_edge=True, land_ratio=0.18, ahead_x=720.0, side_x=720.0, steer_err_x=0.0)

        def _drive_pk(*, pier_hit: bool, wall_ret: tuple[bool, float], bypass_ret: tuple[bool, bool], stop_on: str):
            clk = {"t": 500.0}
            logs_d: list[str] = []
            bp_calls = {"n": 0}
            rec_de: list = []

            class _RT:
                controller = object()
                stopped = False
                caps = 0
                def capture(self):
                    self.caps += 1
                    clk["t"] += 0.22
                    if self.caps >= 40:
                        self.stopped = True
                    return dummy_f
                def ocr(self, **_kw): return []
                def find_text(self, *_a, **_kw): return None
                def press_key(self, *_a, post_delay=0.0): clk["t"] += float(post_delay)
                def sleep(self, s): clk["t"] += float(s)
                def log(self, m, **_kw):
                    logs_d.append(m)
                    if stop_on in m:
                        self.stopped = True

            class _AD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def check(self): pass
                def foreground(self): return False
                def _down(self, _k): pass
                def _up(self, _k): pass
                def wait(self, s, **_kw): clk["t"] += float(s)
                def release(self): pass

            class _Trk:
                disabled_star_sea = False
                last_probe_at = 0.0
                disabled_until = 0.0
                visited_west_end = False
                visited_east_end = False
                last_coast_info = ci_fake_both
                def check_star_sea(self, _f): return False
                def probe(self, *_a, **_kw):
                    self.last_probe_at = clk["t"]
                    if pier_hit:
                        # 模拟极端情况下误标 visited_west_end，验证被木桥守卫清回 False
                        self.visited_west_end = True
                    return (True, (208.0, 225.0))
                def is_near_dead_end(self, *_a, **_kw): return True
                def is_stalled_since(self, *_a, **_kw): return False
                def is_ping_pong_turn(self, *_a, **_kw): return False
                def record_dead_end(self, xy, side, now=0.0): rec_de.append((xy, side))
                def record_turn(self, _xy): pass

            trk_inst = _Trk()
            def _fake_bp(*_a, **_kw):
                bp_calls["n"] += 1
                return bypass_ret

            import contextlib
            patches = [
                mock.patch.object(pk_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(pk_mod, "_turn_around", side_effect=lambda rt, *_a, **_kw: (rt.log("TURNED_180"), "right")[1]),
                mock.patch("coastal_vision.segment_open_ocean", return_value=left_oc),
                mock.patch("coastal_vision.segment_coastal_shore_water", return_value=left_oc),
                mock.patch("coastal_vision.segment_inland_edge_mask", return_value=right_lm),
                mock.patch("coastal_vision.segment_dry_sand_mask", return_value=empty_m),
                mock.patch("coastal_vision.detect_ocean_side", return_value="left"),
                mock.patch("coastal_vision.detect_pier_ramp_or_dock", return_value=(pier_hit, 0.9 if pier_hit else 0.0)),
                mock.patch("coastal_vision.detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch("coastal_vision.detect_beach_collectibles", return_value=[]),
                mock.patch("coastal_vision.analyze_coastline", return_value=fake_coast),
                mock.patch("coastal_vision.analyze_beach_land_edge", return_value=fake_land),
                mock.patch("coastal_vision.coastal_scene_motion", return_value=6.0),
                mock.patch("coastal_vision.extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch("coastal_vision.has_ahead_boulder_wall", return_value=wall_ret),
                mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                mock.patch("coastal_patrol.evaluate_bridge_glide", return_value=("normal", 0)),
                mock.patch("coastal_patrol.try_bypass_wooden_pier", side_effect=_fake_bp),
                mock.patch("daily.exploration.PickupDetector", return_value=SimpleNamespace(ready=True, detect=lambda _f: None)),
                mock.patch("daily.exploration.DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch("navigation.map_player_loc.MapPositionTracker", return_value=trk_inst),
                mock.patch("navigation.controller.relative_camera", side_effect=lambda *_a: None),
            ]
            with contextlib.ExitStack() as stack:
                for p_ctx in patches:
                    stack.enter_context(p_ctx)
                pk_mod.CoastalPickupAction()._run_patrol_cycle(
                    _RT(), _AD(), pk_mod.CoastalPickupConfig(patrol_minutes=2.0, auto_jump=False), 1
                )
            return bp_calls["n"], rec_de, trk_inst.visited_west_end, logs_d

        # 4a. 木桥帧（即使 cached near_west_end=True 且 is_near_dead_end=True）-> 仍调 try_bypass_wooden_pier；失败保底掉头不写 dead_end 且 visited_west_end=False。
        bp_n, de_list, vw_flag, logs_pier = _drive_pk(
            pier_hit=True, wall_ret=(False, 0.0), bypass_ret=(False, False), stop_on="TURNED_180",
        )
        self.assertEqual(bp_n, 1, logs_pier)
        self.assertEqual(de_list, [])
        self.assertFalse(vw_flag)
        self.assertTrue(any("识别到海边木栈桥（非海岸尽头）" in ln for ln in logs_pier), logs_pier)

        # 4b. 正常行走连续 2 帧巨石墙 (blk=0.88 >= 0.78) -> 不等 4.4s 卡死立即打印并 180° 掉头。
        _, _, _, logs_wall = _drive_pk(
            pier_hit=False, wall_ret=(True, 0.88), bypass_ret=(False, False), stop_on="TURNED_180",
        )
        self.assertTrue(any("前方识别到海岸尽头巨石墙（阻挡率 88%），立即 180° 掉头。" in ln for ln in logs_wall), logs_wall)

        # 5. 确认 coastal_fishing.py 同步具备抛竿后零鱼计时重置、14s 主动绕桥、0.35s 巨石墙秒掉头与 record_dead_end 豁免。
        cf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\coastal_fishing.py").read_text(encoding="utf-8")
        self.assertIn("now_after_cast = task_time.monotonic()", cf_src)
        self.assertIn("and (now - last_pier_bypass_at) >= 14.0", cf_src)
        self.assertIn("if fw_hit and fw_blk >= 0.78:", cf_src)
        self.assertIn("record_dead_end=(not is_pier_zone)", cf_src)

    def test_stage9_wood_gate_snow_canopy_and_river_scan_reject(self):
        import contextlib
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import numpy as np
        import coastal_vision as cvmod
        from agent.action import coastal_pickup as pk_mod

        cap = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = pathlib.Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )
        load = lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

        # 1. 冬雪/雪地河岸误报帧全部 umb=False, pier=False；s9_cp5 检出 (468, 82) 纯白珊瑚枝。
        snow_negs = [
            cap / "20261205-231925-292_s9_cp5.png",
            cap / "20261205-232133-796_s9_cp6_river.png",
            cap / "20261205-232339-974_s9_cp7.png",
            cap / "20261205-192813-733_r3_anom_failed.png",
        ]
        for p in snow_negs:
            if p.is_file():
                im = load(p)
                self.assertFalse(cvmod.detect_pier_umbrella_canopy(im)[0], p.name)
                self.assertFalse(cvmod.detect_pier_ramp_or_dock(im)[0], p.name)

        p_cp5 = cap / "20261205-231925-292_s9_cp5.png"
        if p_cp5.is_file():
            cols = cvmod.detect_beach_collectibles(load(p_cp5))
            self.assertTrue(
                any(abs(c.cx - 468.0) <= 12.0 and abs(c.cy - 82.0) <= 12.0 for c in cols),
                [(round(c.cx, 1), round(c.cy, 1)) for c in cols],
            )

        # 2. 6 张真木桥/遮阳伞帧维持 True；合成纯蓝雪无木板 False，加底部暗棕木板行 True。
        for p in (
            udir / "media_1796477017942_bd47df4a.jpg",
            cap / "20261205-215930-032_r7_cp1.png",
            udir / "media_1796479173524_bdb419a4.jpg",
            udir / "media_1796471479998_0a4bac7e.jpg",
            udir / "media_1796477081103_f0bb1add.jpg",
            cap / "20261205-195131-997_bridge_stuck_1951.png",
        ):
            if p.is_file():
                im = load(p)
                self.assertTrue(cvmod.detect_pier_ramp_or_dock(im)[0], p.name)
                if p.name.endswith("bd47df4a.jpg"):
                    self.assertTrue(cvmod.detect_pier_umbrella_canopy(im)[0], p.name)

        syn_snow = np.full((720, 1280, 3), (250, 215, 145), dtype=np.uint8)  # HSV≈(106,107,250) 纯亮蓝白无木板
        self.assertFalse(cvmod.detect_pier_umbrella_canopy(syn_snow)[0])
        syn_umb = syn_snow.copy()
        syn_umb[520:700, 120:1160] = (92, 82, 86)  # 底部暗棕木板甲板 (S≈28, V≈92)
        # 阶段 10.3：纯平暗色矩形等同夜间平滑干沙（s10b_cp1），补画真实木板横/纵接缝线。
        syn_umb[526:698:10, 120:1160] = (46, 40, 44)
        syn_umb[520:700, 160:1120:180] = (46, 40, 44)
        self.assertTrue(cvmod.detect_pier_umbrella_canopy(syn_umb)[0])

        # 3. _scan_shore_360 面对内陆窄雪河 s9_cp6_river 时拒绝误判为大海并触发 navigate_return_to_coast。
        p_cp6 = cap / "20261205-232133-796_s9_cp6_river.png"
        if p_cp6.is_file():
            im_cp6 = load(p_cp6)
            nav_called = {"n": 0}
            logs_r: list[str] = []

            class _RiverRT:
                controller = object()
                stopped = False
                def capture(self): return im_cp6
                def sleep(self, _s): pass
                def log(self, m, **_kw): logs_r.append(m)

            class _RiverAD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def check(self): pass
                def release(self): pass

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch("daily.exploration.PickupDetector", return_value=SimpleNamespace(ready=True, detect=lambda _f: None)))
                stack.enter_context(mock.patch("daily.exploration.DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)))
                stack.enter_context(mock.patch("navigation.controller.relative_camera", side_effect=lambda *_a: None))
                stack.enter_context(
                    mock.patch(
                        "coastal_patrol.navigate_return_to_coast",
                        side_effect=lambda *_a, **_kw: (nav_called.__setitem__("n", nav_called["n"] + 1), None)[1],
                    )
                )
                pk_mod.CoastalPickupAction()._run_patrol_cycle(
                    _RiverRT(), _RiverAD(), pk_mod.CoastalPickupConfig(auto_return_coast=True), 1
                )
            self.assertEqual(nav_called["n"], 1, logs_r)
            self.assertTrue(any("内陆窄河" in ln for ln in logs_r), logs_r)

        # 4. 确认 coastal_fishing.py 与 coastal_pickup.py 的保底木桥掉头均强制 count_as_true=False 且含内陆河拒判。
        cf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\coastal_fishing.py").read_text(encoding="utf-8")
        pk_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\coastal_pickup.py").read_text(encoding="utf-8")
        self.assertIn("count_true_cf = (not escaped_pp) and (not is_pier_zone)", cf_src)
        self.assertIn("count_true_pk = (not escaped_pp) and (not is_pier_zone)", pk_src)
        self.assertIn("def _is_valid_coast_scan", cf_src)
        self.assertIn("is_coastal_beach_scene(sf)", cf_src)

    def test_stage10_winter_night_river_and_gates(self):
        from types import SimpleNamespace
        import cv2
        import numpy as np
        import coastal_vision as cvmod
        import river_vision as rv
        from navigation import map_player_loc as mpl

        cap = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = pathlib.Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )
        load = lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)

        # 1. 冬季夜河青绿水体 H∈[82,102] 恢复：wm >= 0.14 且检出 (1109, 166) 真鱼影、不炸鹅卵石。
        p_cp6 = cap / "20261205-232133-796_s9_cp6_river.png"
        if p_cp6.is_file():
            im6 = load(p_cp6)
            self.assertFalse(rv.is_coastal_beach_scene(im6))
            wm6 = rv.segment_river_water(im6)
            self.assertGreaterEqual(float(np.mean(wm6 > 0)), 0.14)
            fs6 = rv.detect_river_fish_shadows(im6, water_mask=wm6)
            self.assertLessEqual(len(fs6), 6, fs6)
            self.assertTrue(
                any(abs(f.cx - 1109.0) <= 12.0 and abs(f.cy - 166.0) <= 12.0 for f in fs6),
                [(round(f.cx, 1), round(f.cy, 1)) for f in fs6],
            )

        p_cp7 = cap / "20261205-232339-974_s9_cp7.png"
        if p_cp7.is_file():
            im7 = load(p_cp7)
            self.assertFalse(rv.is_coastal_beach_scene(im7))
            wm7 = rv.segment_river_water(im7)
            self.assertGreaterEqual(float(np.mean(wm7 > 0)), 0.14)
            self.assertLessEqual(len(rv.detect_river_fish_shadows(im7, water_mask=wm7)), 8)

        # 含海面海滩/涉水帧保持 is_coastal_beach_scene==True 且 river_px==0；纯干沙 river_px==0；bed1238a 不被误扩。
        for p in (
            cap / "20261205-210807-353_r6_s1_cp2.png",
            cap / "20261205-210658-040_r6_s1_cp1.png",
            cap / "20261205-202922-123_r5_cp4.png",
            cap / "20261205-210516-362_r6_precheck.png",
            cap / "20261205-185000-233_loop_anomaly_map_stuck.png",
            cap / "20261205-192734-253_pickup_drift_1927.png",
            cap / "20261205-180825-091_user_report_1807.png",
            cap / "20261205-175953-012_live_r3_cp1.png",
        ):
            if p.is_file():
                im = load(p)
                self.assertTrue(rv.is_coastal_beach_scene(im), p.name)
                self.assertEqual(int(np.count_nonzero(rv.segment_river_water(im))), 0, p.name)

        for p in (
            cap / "20261205-203053-642_r5_cp5.png",
            udir / "media_1796467809065_652cdd34.jpg",
            cap / "20261205-231925-292_s9_cp5.png",
        ):
            if p.is_file():
                self.assertEqual(int(np.count_nonzero(rv.segment_river_water(load(p)))), 0, p.name)

        p_bed = udir / "media_1796470009845_bed1238a.jpg"
        if p_bed.is_file():
            self.assertLessEqual(int(np.count_nonzero(rv.segment_river_water(load(p_bed)))), 35_000)

        # 2. river_fishing: 死函数 _ensure_river_sprint 已清理 + 射程放宽 + 远鱼温和靠岸偏转防下水。
        rf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\river_fishing.py").read_text(encoding="utf-8")
        self.assertNotIn("def _ensure_river_sprint", rf_src)
        self.assertIn("f.dist_to_player <= 520.0", rf_src)
        self.assertIn("f.cy >= 165.0 and f.dist_to_player <= 460.0", rf_src)
        from agent.action import river_fishing as rf_mod
        far_r = SimpleNamespace(cx=1109.0, cy=166.0, dist_to_player=533.0)
        far_l = SimpleNamespace(cx=40.0, cy=200.0, dist_to_player=580.0)
        self.assertEqual(rf_mod._compute_far_river_fish_steer([far_r], 0.12), 94)
        self.assertEqual(rf_mod._compute_far_river_fish_steer([far_l], 0.10), -110)  # 限幅 ±110
        self.assertEqual(rf_mod._compute_far_river_fish_steer([far_r], 0.28), 0)     # >0.25 防下水
        self.assertEqual(rf_mod._compute_far_river_fish_steer([SimpleNamespace(cx=900.0, cy=250.0, dist_to_player=420.0)], 0.0), 0)
        self.assertEqual(rf_mod._compute_far_river_fish_steer([SimpleNamespace(cx=1250.0, cy=250.0, dist_to_player=640.0)], 0.0), 0)

        # 3. is_near_pier 纵向门控 t_beach >= 0.10（北缘/内陆 t=-0.17, 0.03 不误报位于木栈桥区域）。
        p_lp = cap / "20261205-184912-326_loop_cp2.png"
        if p_lp.is_file():
            im_lp = cv2.resize(load(p_lp), (1280, 720), interpolation=cv2.INTER_AREA)
            self.assertFalse(mpl.analyze_south_coast_map(im_lp, (208.0, 123.0)).is_near_pier)
            self.assertTrue(mpl.analyze_south_coast_map(im_lp, (208.0, 257.0)).is_near_pier)
        p_m5 = udir / "media_1796471614395_5a6e2fbb.jpg"
        if p_m5.is_file():
            im_m5 = cv2.resize(load(p_m5), (1280, 720), interpolation=cv2.INTER_AREA)
            self.assertFalse(mpl.analyze_south_coast_map(im_m5, (208.0, 257.0)).is_near_pier)  # t=0.03 < 0.10
            self.assertTrue(mpl.analyze_south_coast_map(im_m5, (208.0, 340.0)).is_near_pier)   # t=0.43 >= 0.10

        # 4. 遮阳伞暗棕木板门控收紧 (bot_w>=0.24 and out_w>=0.22)：小块暗崖影配雪地 False。
        syn_cliff = np.full((720, 1280, 3), (250, 215, 145), dtype=np.uint8)
        syn_cliff[660:710, 120:960] = (92, 82, 86)  # bot_w≈0.19, out_w≈0.06 -> 旧版 >=0.12 会误报，现 False
        self.assertFalse(cvmod.detect_pier_umbrella_canopy(syn_cliff)[0])

    def test_stage10_2_cyan_beacon_filter_and_edge_hud_guard(self):
        import contextlib
        from types import SimpleNamespace
        from unittest import mock
        import cv2
        import numpy as np
        import coastal_vision as cvmod
        from agent.action import coastal_pickup as pk_mod

        cap = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = pathlib.Path(
            r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
        )
        load = lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

        # 1. 实拍 s10_cp4.png 亮青追踪信标 ◎ 返回 []；真珊瑚/扇贝/蓝海螺正样本 100% 召回。
        p_bcn = cap / "20261206-000229-523_s10_cp4.png"
        if p_bcn.is_file():
            self.assertEqual(cvmod.detect_beach_collectibles(load(p_bcn)), [], "s10_cp4 cyan beacon")
        for p in (
            cap / "20261205-231925-292_s9_cp5.png",
            cap / "20261205-203053-642_r5_cp5.png",
            cap / "20261205-185000-233_loop_anomaly_map_stuck.png",
            udir / "media_1796467809065_652cdd34.jpg",
            udir / "media_1796467932323_cad51e17.jpg",
            udir / "media_1796467949761_8342788d.png",
            udir / "media_1796447396425_2f745003.jpg",
        ):
            if p.is_file():
                self.assertGreaterEqual(len(cvmod.detect_beach_collectibles(load(p))), 1, p.name)

        # 2. 合成测试：亮青追踪信标 ◎ -> []；暖橙扇贝 & 高饱和蓝海螺 (H≈108, B>G>R) -> 正常检出。
        sand_bg = np.full((720, 1280, 3), (126, 124, 128), dtype=np.uint8)
        im_cyan = sand_bg.copy()
        cv2.circle(im_cyan, (240, 280), 13, (232, 232, 96), -1)  # BGR=(232,232,96) -> H=90, S=149, V=232
        cv2.circle(im_cyan, (240, 280), 6, (250, 250, 240), -1)
        self.assertEqual(cvmod.detect_beach_collectibles(im_cyan), [])

        im_warm_blue = sand_bg.copy()
        cv2.circle(im_warm_blue, (340, 280), 14, (85, 195, 248), -1)   # 暖橙扇贝
        cv2.circle(im_warm_blue, (860, 280), 15, (248, 165, 92), -1)   # 高饱和蓝海螺 H≈106, B>G>R
        got_wb = cvmod.detect_beach_collectibles(im_warm_blue)
        self.assertTrue(any(abs(c.cx - 340) <= 10 for c in got_wb), got_wb)
        self.assertTrue(any(abs(c.cx - 860) <= 10 for c in got_wb), got_wb)

        # 3. 状态机旋转不变屏边 HUD 守卫：模拟黄色任务 ◎ 信标贴在左侧 (231, 277) 随相机左转几乎不动，
        #    不重置计时器、不重复刷「发现疑似贝壳/珊瑚」，累计转向 |cum_yaw| >= 280px (仅 3 拍) 立即拉黑 25s。
        dummy_f = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_m = np.zeros((720, 1280), dtype=np.uint8)
        left_oc = empty_m.copy(); left_oc[:, :140] = 255
        right_lm = empty_m.copy(); right_lm[:, 980:] = 255
        sand_m = np.full((720, 1280), 255, dtype=np.uint8)
        sand_m[:, :140] = 0; sand_m[:, 980:] = 0
        clk = {"t": 800.0}
        logs_u: list[str] = []
        cams_u: list[int] = []
        seq_xy = [(231.0, 277.0), (225.0, 282.0), (220.0, 288.0), (222.0, 284.0), (224.0, 280.0)]
        det_idx = {"i": 0}

        def _fake_det(*_a, **_kw):
            i = min(det_idx["i"], len(seq_xy) - 1)
            det_idx["i"] += 1
            x, y = seq_xy[i]
            return [cvmod.BeachCollectible(cx=x, cy=y, area_px=420, box=(int(x)-14, int(y)-14, 28, 28), dist_to_player=428.0, saliency=98.0)]

        class _RT:
            controller = object()
            stopped = False
            caps = 0
            def capture(self):
                self.caps += 1
                clk["t"] += 0.12
                if self.caps >= 18:
                    self.stopped = True
                return dummy_f
            def ocr(self, **_kw): return []
            def find_text(self, *_a, **_kw): return None
            def press_key(self, *_a, post_delay=0.0): clk["t"] += float(post_delay)
            def sleep(self, s): clk["t"] += float(s)
            def log(self, m, **_kw):
                logs_u.append(m)
                if "疑似屏边 UI/追踪信标" in m:
                    self.stopped = True

        class _AD:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
            def check(self): pass
            def foreground(self): return False
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, s, **_kw): clk["t"] += float(s)
            def release(self): pass

        fake_coast = SimpleNamespace(has_ahead_coast=True, ahead_x=140.0, side_x=140.0, steer_err_x=0.0)
        fake_land = SimpleNamespace(has_ahead_edge=True, land_ratio=0.18, ahead_x=720.0, side_x=720.0, steer_err_x=0.0)
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(pk_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch("coastal_vision.segment_open_ocean", return_value=left_oc),
                mock.patch("coastal_vision.segment_coastal_shore_water", return_value=left_oc),
                mock.patch("coastal_vision.segment_inland_edge_mask", return_value=right_lm),
                mock.patch("coastal_vision.segment_dry_sand_mask", return_value=sand_m),
                mock.patch("coastal_vision.detect_ocean_side", return_value="left"),
                mock.patch("coastal_vision.detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                mock.patch("coastal_vision.detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                mock.patch("coastal_vision.detect_beach_collectibles", side_effect=_fake_det),
                mock.patch("coastal_vision.analyze_coastline", return_value=fake_coast),
                mock.patch("coastal_vision.analyze_beach_land_edge", return_value=fake_land),
                mock.patch("coastal_vision.coastal_scene_motion", return_value=5.0),
                mock.patch("coastal_vision.extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                mock.patch("coastal_vision.has_ahead_boulder_wall", return_value=(False, 0.0)),
                mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                mock.patch("coastal_patrol.evaluate_bridge_glide", return_value=("normal", 0)),
                mock.patch("daily.exploration.PickupDetector", return_value=SimpleNamespace(ready=True, detect=lambda _f: None)),
                mock.patch("daily.exploration.DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                mock.patch("navigation.map_player_loc.MapPositionTracker", return_value=SimpleNamespace(disabled_star_sea=True, last_probe_at=0.0, disabled_until=0.0, check_star_sea=lambda _f: False, last_coast_info=None)),
                mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cams_u.append(dx) if dx != 0 else None),
            ):
                stack.enter_context(p_ctx)
            pk_mod.CoastalPickupAction()._run_patrol_cycle(
                _RT(), _AD(), pk_mod.CoastalPickupConfig(patrol_minutes=2.0, auto_jump=False), 1
            )
        self.assertEqual(sum("发现疑似贝壳/珊瑚" in ln for ln in logs_u), 1, logs_u)
        self.assertTrue(any("疑似屏边 UI/追踪信标，已忽略 25s" in ln for ln in logs_u), logs_u)
        self.assertEqual(len(cams_u), 3, cams_u)  # 3 × (-106..-110) >= 280px 立刻拉黑，绝不死追 30+ 次

    def test_stage10_3_wooden_deck_plank_gate(self):
        """阶段 10.3：木板接缝纹理门控拦截 s10b_cp1 夜间平滑干沙误判，6/6 真木栈桥/遮阳伞全检出。"""
        from pathlib import Path
        import cv2
        import numpy as np
        import coastal_vision as cvmod

        cap = Path(r"E:\MaaPetit\debug\mcp_captures")
        udir = Path(r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded")

        def _load(path: Path):
            return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)

        # 1. s10b_cp1 夜间平滑干沙+冬雪：umb=False, pier=False，且解除 pier 短路后仍不误检 (1013,490) 青色信标。
        p_s10b = cap / "20261206-001444-662_s10b_cp1.png"
        if p_s10b.is_file():
            im_s10b = _load(p_s10b)
            self.assertFalse(cvmod.detect_pier_umbrella_canopy(im_s10b)[0])
            self.assertFalse(cvmod.detect_pier_ramp_or_dock(im_s10b)[0])
            self.assertEqual(cvmod.detect_beach_collectibles(im_s10b), [])

        for neg_name in (
            "20261205-231925-292_s9_cp5.png",
            "20261205-203053-642_r5_cp5.png",
            "20261206-000229-523_s10_cp4.png",
        ):
            p_neg = cap / neg_name
            if p_neg.is_file():
                im_n = _load(p_neg)
                self.assertFalse(cvmod.detect_pier_umbrella_canopy(im_n)[0], neg_name)
                self.assertFalse(cvmod.detect_pier_ramp_or_dock(im_n)[0], neg_name)

        # 2. 6/6 真木栈桥/遮阳伞实拍全 True（含 bridge_stuck_1951）。
        for p_pos in (
            udir / "media_1796477017942_bd47df4a.jpg",
            udir / "media_1796479173524_bdb419a4.jpg",
            udir / "media_1796477081103_f0bb1add.jpg",
            udir / "media_1796471479998_0a4bac7e.jpg",
            cap / "20261205-215930-032_r7_cp1.png",
            cap / "20261205-195131-997_bridge_stuck_1951.png",
        ):
            if p_pos.is_file():
                im_p = _load(p_pos)
                self.assertTrue(cvmod.detect_pier_ramp_or_dock(im_p)[0], p_pos.name)
                if p_pos.name.endswith("bd47df4a.jpg"):
                    self.assertTrue(cvmod.detect_pier_umbrella_canopy(im_p)[0], p_pos.name)

        # 3. 合成对照：平滑冬雪+夜间平滑暗沙 (97,88,91) -> False；补木板接缝线 -> True（中心伞与上部伞双路径）。
        syn_base = np.full((720, 1280, 3), (250, 215, 145), dtype=np.uint8)
        syn_smooth_sand = syn_base.copy()
        syn_smooth_sand[520:700, 120:1160] = (97, 88, 91)
        self.assertFalse(cvmod.detect_pier_umbrella_canopy(syn_smooth_sand)[0])

        syn_planked = syn_base.copy()
        syn_planked[520:700, 120:1160] = (92, 82, 86)
        syn_planked[526:698:10, 120:1160] = (46, 40, 44)
        syn_planked[520:700, 160:1120:180] = (46, 40, 44)
        self.assertTrue(cvmod.detect_pier_umbrella_canopy(syn_planked)[0])

        # 上部遮阳伞路径对照（y=0..180 亮蓝白伞 + y=220..710 暗地面）
        syn_up_sand = np.full((720, 1280, 3), (97, 88, 91), dtype=np.uint8)
        syn_up_sand[0:180, 300:900] = (255, 225, 175)  # S≈80, V=255, lap≈0
        hsv_us = cv2.cvtColor(syn_up_sand, cv2.COLOR_BGR2HSV)
        gray_us = cv2.cvtColor(syn_up_sand, cv2.COLOR_BGR2GRAY)
        self.assertEqual(cvmod._detect_upper_pier_umbrella_mask(syn_up_sand, hsv_us, gray_us)[1], 0)

        syn_up_plank = syn_up_sand.copy()
        syn_up_plank[240:680:14, 100:1180] = (46, 40, 44)
        syn_up_plank[240:680, 160:1120:200] = (46, 40, 44)
        hsv_up = cv2.cvtColor(syn_up_plank, cv2.COLOR_BGR2HSV)
        gray_up = cv2.cvtColor(syn_up_plank, cv2.COLOR_BGR2GRAY)
        self.assertGreaterEqual(cvmod._detect_upper_pier_umbrella_mask(syn_up_plank, hsv_up, gray_up)[1], 18000)

    def test_stage12_dead_end_gate_map_name_guard_and_aim_timeout(self):
        """阶段 12：河钓 aim timeout_s=6.0（海钓默认 4.5s 不变）、南海岸中段卡阻不写 dead_ends、M 地图昵称防误缓存地标。"""
        import contextlib
        import inspect
        from types import SimpleNamespace
        from unittest import mock
        import numpy as np
        import coastal_vision as cvmod
        from navigation import map_player_loc as mpl
        from agent.action import coastal_pickup as pk_mod

        # 1. aim_and_cast_reticle 默认保持 4.5s（海钓不变），river_fishing 显式传 timeout_s=6.0。
        self.assertEqual(inspect.signature(cvmod.aim_and_cast_reticle).parameters["timeout_s"].default, 4.5)
        rf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\river_fishing.py").read_text(encoding="utf-8")
        self.assertIn("timeout_s=6.0,", rf_src)
        cf_src = pathlib.Path(r"d:\Work\MaaPetit\agent\action\coastal_fishing.py").read_text(encoding="utf-8")
        self.assertIn("bool(ci_turn.near_west_end or ci_turn.near_east_end)", cf_src)

        # 2. coastal_pickup：南海岸可见且非双端尽头 (923,92) 不写入 dead_ends；真东/西尽头正常写入；不可见时保持写入。
        def _run_pk_turn(ci_obj):
            rec_de: list[tuple] = []
            dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
            left_oc = np.zeros((720, 1280), dtype=np.uint8)
            left_oc[:, :400] = 255
            right_lm = np.zeros((720, 1280), dtype=np.uint8)
            right_lm[:, 900:] = 255
            sand_m = np.zeros((720, 1280), dtype=np.uint8)
            sand_m[:, 400:900] = 255
            clk = {"t": 20.0}
            st = {"turns": 0}

            class _Trk:
                disabled_star_sea = False
                last_probe_at = 0.0
                disabled_until = 0.0
                visited_west_end = False
                visited_east_end = False
                last_coast_info = ci_obj
                def check_star_sea(self, _f): return False
                def probe(self, *_a, **_kw):
                    self.last_probe_at = clk["t"]
                    return (True, (923.0, 92.0))
                def is_near_dead_end(self, *_a, **_kw): return False
                def is_stalled_since(self, *_a, **_kw): return False
                def is_ping_pong_turn(self, *_a, **_kw): return False
                def record_turn(self, *_a, **_kw): pass
                def record_dead_end(self, xy, side, now=0.0): rec_de.append((xy, side))

            class _RT:
                controller = object()
                stopped = False
                def capture(self): return dummy
                def sleep(self, s): clk["t"] += float(s)
                def find_text(self, *_a, **_kw): return None
                def ocr(self, **_kw): return []
                def log(self, *_a, **_kw): pass

            rt_inst = _RT()

            class _AD:
                bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D", "jump": "SPACE"}
                def check(self): pass
                def foreground(self): return False
                def release(self): pass
                def _down(self, _k): pass
                def _up(self, _k): pass
                def wait(self, s, **_kw): clk["t"] += float(s)

            def _fake_turn(*_a, **_kw):
                st["turns"] += 1
                rt_inst.stopped = True
                return "right"

            fake_coast = SimpleNamespace(ocean_ratio=0.30, has_ahead_coast=True, ahead_x=140.0, side_x=140.0, steer_err_x=0.0)
            fake_land = SimpleNamespace(has_ahead_edge=True, land_ratio=0.18, ahead_x=720.0, side_x=720.0, steer_err_x=0.0)
            with contextlib.ExitStack() as stack:
                for p_ctx in (
                    mock.patch.object(pk_mod, "task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                    mock.patch.object(pk_mod, "_turn_around", side_effect=_fake_turn),
                    mock.patch("coastal_vision.segment_open_ocean", return_value=left_oc),
                    mock.patch("coastal_vision.segment_coastal_shore_water", return_value=left_oc),
                    mock.patch("coastal_vision.segment_inland_edge_mask", return_value=right_lm),
                    mock.patch("coastal_vision.segment_dry_sand_mask", return_value=sand_m),
                    mock.patch("coastal_vision.detect_ocean_side", return_value="left"),
                    mock.patch("coastal_vision.detect_pier_ramp_or_dock", return_value=(False, 0.0)),
                    mock.patch("coastal_vision.detect_pier_umbrella_canopy", return_value=(False, 0.0)),
                    mock.patch("coastal_vision.detect_beach_collectibles", return_value=[]),
                    mock.patch("coastal_vision.analyze_coastline", return_value=fake_coast),
                    mock.patch("coastal_vision.analyze_beach_land_edge", return_value=fake_land),
                    mock.patch("coastal_vision.coastal_scene_motion", return_value=0.1),
                    mock.patch("coastal_vision.extract_shore_features", return_value=SimpleNamespace(descriptors=None)),
                    mock.patch("coastal_vision.has_ahead_boulder_wall", return_value=(True, 0.88)),
                    mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                    mock.patch("coastal_patrol.evaluate_bridge_glide", return_value=("normal", 0)),
                    mock.patch("coastal_patrol.probe_map_stall_decision", return_value=(True, (923.0, 92.0))),
                    mock.patch("coastal_patrol.try_bypass_coastal_obstacle", return_value=(False, False)),
                    mock.patch("daily.exploration.PickupDetector", return_value=SimpleNamespace(ready=True, detect=lambda _f: None)),
                    mock.patch("daily.exploration.DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                    mock.patch("navigation.map_player_loc.MapPositionTracker", return_value=_Trk()),
                    mock.patch("navigation.controller.relative_camera"),
                ):
                    stack.enter_context(p_ctx)
                pk_mod.CoastalPickupAction()._run_patrol_cycle(
                    rt_inst, _AD(), pk_mod.CoastalPickupConfig(patrol_minutes=2.0, auto_jump=False), 1
                )
            self.assertEqual(st["turns"], 1)
            return rec_de

        ci_mid = mpl.MapCoastInfo(
            is_south_coast_visible=True, x_west=72.0, x_east=1217.0,
            sand_px=60000, sea_south_px=50000, t_beach=0.74,
            dx_west=851.0, dx_east=294.0, near_west_end=False, near_east_end=False,
        )
        ci_east = mpl.MapCoastInfo(
            is_south_coast_visible=True, x_west=72.0, x_east=1217.0,
            sand_px=60000, sea_south_px=50000, t_beach=0.97,
            dx_west=1110.0, dx_east=35.0, near_west_end=False, near_east_end=True,
        )
        ci_hidden = mpl.MapCoastInfo(is_south_coast_visible=False, sand_px=0, sea_south_px=0)
        self.assertEqual(_run_pk_turn(ci_mid), [])  # 中段 (923,92) 绝不写入 dead_ends
        self.assertEqual(len(_run_pk_turn(ci_east)), 1)  # 真东端尽头正常写入
        self.assertEqual(len(_run_pk_turn(ci_hidden)), 1)  # 南海岸不可见保持兼容写入

        # 3. _discover_player_name_on_map：
        mf = np.zeros((720, 1280, 3), dtype=np.uint8)
        def _mk_rt(hits):
            return SimpleNamespace(ocr=lambda **_kw: [SimpleNamespace(text=t, center=(x, y)) for t, x, y in hits])

        trk_sc = mpl.MapPositionTracker(prefer_south_coast=True)
        # 3a. prefer_south_coast=True + is_south_coast_visible=False + arrow_xy=None -> 拒缓存单一内陆地标 (453,341)
        self.assertIsNone(
            trk_sc._discover_player_name_on_map(
                _mk_rt([("测试标", 453.0, 341.0)]), mf, coast_info=ci_hidden, arrow_xy=None
            )
        )
        # 3b. 同条件下若有明确橙色箭头 或 prefer_south_coast=False 则允许返回
        self.assertEqual(
            trk_sc._discover_player_name_on_map(
                _mk_rt([("测试标", 453.0, 341.0)]), mf, coast_info=ci_hidden, arrow_xy=(453.0, 372.0)
            ),
            ("测试标", (453.0, 341.0)),
        )
        trk_no_sc = mpl.MapPositionTracker(prefer_south_coast=False)
        self.assertEqual(
            trk_no_sc._discover_player_name_on_map(
                _mk_rt([("测试标", 453.0, 341.0)]), mf, coast_info=ci_hidden, arrow_xy=None
            ),
            ("测试标", (453.0, 341.0)),
        )
        # 3c. 过滤固定地标词（「云果的家」「中心广场」「港口码头」等）
        self.assertIsNone(
            trk_sc._discover_player_name_on_map(
                _mk_rt([("云果的家", 453.0, 341.0), ("中心广场", 600.0, 300.0), ("渔人码头", 220.0, 260.0)]),
                mf, coast_info=ci_mid, arrow_xy=None,
            )
        )
        # 3d. 左上星球名 (120, 58) 仍被排除，但南海岸可见时东西尽头 (81, 91) / (1170, 91) / (197, 222) 全部正常发现！
        self.assertIsNone(
            trk_sc._discover_player_name_on_map(
                _mk_rt([("星球名", 120.0, 58.0)]), mf, coast_info=ci_mid, arrow_xy=None
            )
        )
        for pt in ((1170.0, 91.0), (197.0, 222.0), (81.0, 91.0)):
            # 附带 1 个 y=510 超出 near_sand 范围的干扰词，确保命中 near_sand (70<=y<=470) 而非退化到 len(cands)==1。
            got = trk_sc._discover_player_name_on_map(
                _mk_rt([("示例名", pt[0], pt[1]), ("底部词", 640.0, 510.0)]), mf, coast_info=ci_mid, arrow_xy=None
            )
            self.assertEqual(got, ("示例名", pt), pt)


if __name__ == "__main__":
    unittest.main()

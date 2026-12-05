"""Regression tests for night-beach misclassification fixes and 3-task river handoff."""
from __future__ import annotations

import pathlib
import sys
import types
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
from agent.action import river_fishing as rf  # noqa: E402

MCP_CAPTURES_DIR = pathlib.Path(r"E:\MaaPetit\debug\mcp_captures")
USER_UPLOADED_DIR = pathlib.Path(
    r"C:\Users\mcxia\.gemini\antigravity\brain\ffa61c48-1f8c-4426-92dc-9a7bb84b5a29\.user_uploaded"
)


def _read_bgr(cv2_mod, path: pathlib.Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2_mod.imdecode(data, cv2_mod.IMREAD_COLOR)


class TestNightBeachVisionFixes(unittest.TestCase):
    @staticmethod
    def _require_cv2():
        import cv2
        if not hasattr(cv2, "cvtColor"):
            raise unittest.SkipTest("OpenCV (cv2) unavailable in host Python")
        import coastal_vision as cvmod
        import river_vision as rv
        return cv2, cvmod, rv

    def test_is_map_overlay_frame_accepts_flat_map_bar_and_rejects_dark_wet_sand(self):
        cv2, _, rv = self._require_cv2()

        self.assertFalse(rv.is_map_overlay_frame(None))  # type: ignore[arg-type]
        self.assertFalse(rv.is_map_overlay_frame(np.zeros((0, 0, 3), dtype=np.uint8)))

        # 1. 合成大地图纯深灰底栏（含 ~9% 白字/图标拉高整条 stdV > 30，模拟真实 M 地图截图）
        for bar_bgr in ((59, 64, 65), (52, 56, 60), (64, 69, 70)):
            with self.subTest(bar_bgr=bar_bgr):
                frame = np.full((720, 1280, 3), (40, 165, 105), dtype=np.uint8)
                frame[640:720, :] = bar_bgr
                frame[665:695, 160:280] = (245, 245, 245)  # 模拟底栏高亮图标/文字
                self.assertTrue(rv.is_map_overlay_frame(frame))
                self.assertFalse(rv.is_coastal_beach_scene(frame))
                self.assertEqual(int(np.count_nonzero(rv.segment_river_water(frame))), 0)

        # 2. 暗湿夜沙滩与平滑冷灰干沙滩（含 185000_loop_anomaly_map_stuck 实测 med=(66,65,60)）必须拒绝
        for wet_bgr in ((40, 39, 39), (31, 31, 33), (42, 41, 39), (66, 65, 60)):
            with self.subTest(wet_bgr=wet_bgr):
                beach = np.full((720, 1280, 3), (118, 88, 0), dtype=np.uint8)
                beach[620:720, :] = wet_bgr
                self.assertFalse(rv.is_map_overlay_frame(beach))

        # 3. 与大地图底栏同色 (59,64,65) 但具高频颗粒纹理的湿沙/碎石必须被平滑度守卫拒绝
        textured = np.full((720, 1280, 3), (59, 64, 65), dtype=np.uint8)
        yy, xx = np.indices((720, 1280))
        grain = (((xx + yy) % 2) * 16 - 8).astype(np.int16)
        textured = np.clip(textured.astype(np.int16) + grain[:, :, None], 0, 255).astype(np.uint8)
        self.assertFalse(rv.is_map_overlay_frame(textured))

        # 4. 真实大地图截图（存在时验证原图与 JPEG q=50 压缩）及 185000 误报回归
        for map_path in (
            USER_UPLOADED_DIR / "media_1796405669354_a69cc355.jpg",
            MCP_CAPTURES_DIR / "20261205-184912-326_loop_cp2.png",
        ):
            real_map = _read_bgr(cv2, map_path)
            if real_map is not None:
                with self.subTest(real_map=map_path.name):
                    self.assertTrue(rv.is_map_overlay_frame(real_map), f"{map_path.name} missed as map")
                    self.assertFalse(rv.is_coastal_beach_scene(real_map))
                    self.assertEqual(int(np.count_nonzero(rv.segment_river_water(real_map))), 0)
                    ok, buf = cv2.imencode(".jpg", real_map, [cv2.IMWRITE_JPEG_QUALITY, 50])
                    self.assertTrue(ok)
                    recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    self.assertTrue(rv.is_map_overlay_frame(recomp))

        stuck_path = MCP_CAPTURES_DIR / "20261205-185000-233_loop_anomaly_map_stuck.png"
        stuck_img = _read_bgr(cv2, stuck_path)
        if stuck_img is not None:
            self.assertFalse(rv.is_map_overlay_frame(stuck_img), "smooth night dry sand misclassified as map")

    def test_synthetic_night_beach_shallow_water_rejected_while_night_rivers_kept(self):
        _, _, rv = self._require_cv2()

        # 1. 夜晚主星海滩：深海 (125,95,0) + 近岸青绿浅海 (H≈90, B-G≈-1, V≈90, ~105k px) + 暗湿沙滩 (40,39,39)
        night_beach = np.full((720, 1280, 3), (40, 39, 39), dtype=np.uint8)
        night_beach[80:640, 0:520] = (125, 95, 0)       # ~291k px 深海
        night_beach[80:640, 520:720] = (89, 90, 12)     # ~112k px 近岸青绿浅海（H=90, B-G=-1）
        self.assertFalse(rv.is_map_overlay_frame(night_beach))
        self.assertTrue(rv.is_coastal_beach_scene(night_beach))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(night_beach))), 0)
        desc = rv.describe_river_scene(night_beach)
        self.assertEqual(desc["mode"], "beach")
        self.assertTrue(desc["is_beach"])
        self.assertEqual(desc["water_ratio"], 0.0)

        # 2. 月光浅滩海滩（live_cp2/cp3 回归）：高饱和深海 38% + 青绿浅海过渡带 17% + 月光浅绿滩涂
        moon_beach = np.full((720, 1280, 3), (80, 102, 30), dtype=np.uint8)
        moon_beach[:, :490] = (110, 82, 0)
        moon_beach[:, 490:720] = (95, 96, 12)
        self.assertFalse(rv.is_map_overlay_frame(moon_beach))
        self.assertTrue(rv.is_coastal_beach_scene(moon_beach))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(moon_beach))), 0)

        # 3. 真实 hexi_night 特性内陆夜河（大片暗冷青夜草 H≈92, B-G=+4, V=62 + 非纯深海夜河 R=19, S=194）必须放行
        hexi = np.full((720, 1280, 3), (62, 58, 16), dtype=np.uint8)
        hexi[90:650, 90:520] = (80, 49, 19)
        self.assertFalse(rv.is_map_overlay_frame(hexi))
        self.assertFalse(rv.is_coastal_beach_scene(hexi))
        self.assertGreater(int(np.count_nonzero(rv.segment_river_water(hexi))), 180_000)

        # 4. 暗绿夜草内陆夜河（H=62, G-B=+28）必须放行
        dark_green_river = np.full((720, 1280, 3), (38, 66, 36), dtype=np.uint8)
        dark_green_river[90:640, 760:1180] = (108, 66, 32)
        self.assertFalse(rv.is_coastal_beach_scene(dark_green_river))
        self.assertGreater(int(np.count_nonzero(rv.segment_river_water(dark_green_river))), 180_000)

    def test_real_captures_regression_matrix(self):
        cv2, _, rv = self._require_cv2()
        beach_files = (
            MCP_CAPTURES_DIR / "20261205-165612-843_winter_river_1655_sunset.png",
            MCP_CAPTURES_DIR / "20261205-174749-398_live_cp1.png",
            MCP_CAPTURES_DIR / "20261205-174828-068_live_cp2.png",
            MCP_CAPTURES_DIR / "20261205-175017-391_live_cp3.png",
            MCP_CAPTURES_DIR / "20261205-175454-127_live_r2_a.png",
            MCP_CAPTURES_DIR / "20261205-175953-012_live_r3_cp1.png",
            MCP_CAPTURES_DIR / "20261205-180115-782_live_r3_cp2.png",
            MCP_CAPTURES_DIR / "20261205-180224-886_live_r3_cp3.png",
            MCP_CAPTURES_DIR / "20261205-180825-091_user_report_1807.png",
            MCP_CAPTURES_DIR / "20261205-181444-010_probe_bg_current.png",
        )
        river_files = (
            MCP_CAPTURES_DIR / "20261205-161147-426_winter_river_diag.png",
            USER_UPLOADED_DIR / "media_1796457629974_56cf47e0.jpg",
        )
        checked = 0
        for path in beach_files:
            bgr = _read_bgr(cv2, path)
            if bgr is None:
                continue
            checked += 1
            with self.subTest(beach=path.name):
                self.assertFalse(rv.is_map_overlay_frame(bgr), f"{path.name} falsely flagged as map")
                self.assertTrue(rv.is_coastal_beach_scene(bgr), f"{path.name} missed as beach")
                self.assertEqual(
                    int(np.count_nonzero(rv.segment_river_water(bgr))),
                    0,
                    f"{path.name} leaked ocean pixels into river mask",
                )

        for path in river_files:
            bgr = _read_bgr(cv2, path)
            if bgr is None:
                continue
            checked += 1
            with self.subTest(river=path.name):
                self.assertFalse(rv.is_map_overlay_frame(bgr), f"{path.name} falsely flagged as map")
                self.assertFalse(rv.is_coastal_beach_scene(bgr), f"{path.name} falsely flagged as beach")
                self.assertGreaterEqual(
                    int(np.count_nonzero(rv.segment_river_water(bgr))),
                    200_000,
                    f"{path.name} lost river segmentation coverage",
                )

        if checked == 0:
            self.skipTest("No local debug screenshots present on this machine")


class TestRiverFishingLoopHandoff(unittest.TestCase):
    def test_scan_skips_beach_and_auto_find_uses_map_anchor_without_pressing_f(self):
        pressed: list[object] = []
        cam_calls: list[tuple[int, int]] = []
        logs: list[str] = []
        state = {"phase": "beach"}

        class FakeRT:
            stopped = False
            controller = object()

            def capture(self):
                return state["phase"]

            def sleep(self, _s: float) -> None:
                pass

            def press_key(self, key, **_kw) -> None:
                pressed.append(key)

            def log(self, msg: str, **_kw) -> None:
                logs.append(msg)

        class FakeAdapter:
            bindings = {"forward": "W", "jump": "SPACE", "left": "A", "right": "D"}
            released = 0

            def release(self) -> None:
                self.released += 1

        rt = FakeRT()
        adapter = FakeAdapter()
        seg_fn = lambda f: f
        side_fn = lambda f, water_mask=None: "right" if f == "river" else None
        beach_fn = lambda f: f == "beach"
        cam_fn = lambda _c, dx, dy: cam_calls.append((dx, dy))

        # 1. 海滩初始 360° 扫视必须全部跳过并返回 None
        self.assertIsNone(rf._scan_for_river_side(rt, seg_fn, side_fn, cam_fn, beach_check_fn=beach_fn))

        # 2. 触发 _auto_find_inland_river -> 调用大地图最近河岸锚点导航且绝不按 F
        fake_cand = types.SimpleNamespace(name="云果的小屋", direction_cn="西")
        fake_nav = types.SimpleNamespace(candidate=fake_cand, arrived=True)

        def _fake_map_nav(_rt, timeout_s=75.0):
            del timeout_s
            state["phase"] = "river"
            return (fake_nav, 4200)

        with mock.patch("navigation.map_river_nav.navigate_to_nearest_river_anchor", side_effect=_fake_map_nav):
            side, max_px = rf._auto_find_inland_river(
                rt,
                adapter,
                relative_camera_fn=cam_fn,
                segment_fn=seg_fn,
                side_fn=side_fn,
                beach_check_fn=beach_fn,
                pitch_down_fn=lambda: None,
                jump_check_fn=lambda _f: False,
            )
        self.assertEqual(side, "right")
        self.assertEqual(max_px, 4200)
        self.assertNotIn("F", pressed)
        self.assertNotIn(ord("F"), pressed)
        self.assertNotIn("interact", pressed)
        self.assertGreaterEqual(adapter.released, 2)

    def test_auto_find_fallback_push_turns_away_from_right_ocean(self):
        yaw_turns: list[int] = []
        now_box = {"t": 0.0}

        class FakeRT:
            stopped = False
            controller = object()

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, s: float) -> None:
                now_box["t"] += s

            def log(self, _msg: str, **_kw) -> None:
                pass

        class FakeAdapter:
            bindings = {"forward": "W", "jump": "SPACE", "left": "A", "right": "D"}

            def __init__(self):
                self.held: set[str] = set()

            def release(self) -> None:
                self.held.clear()

            def _down(self, k: str) -> None:
                self.held.add(k)

            def _up(self, k: str) -> None:
                self.held.discard(k)

            def wait(self, s: float, restore: bool = False) -> None:
                del restore
                now_box["t"] += s

        push_state = {"walking_ticks": 0}

        def _beach_in_push(_f):
            if "W" not in adapter.held:
                return False
            push_state["walking_ticks"] += 1
            return push_state["walking_ticks"] == 1

        def _side_after_turn(_f, water_mask=None):
            del water_mask
            return "left" if push_state["walking_ticks"] >= 2 else None

        adapter = FakeAdapter()
        with (
            mock.patch("navigation.map_river_nav.navigate_to_nearest_river_anchor", return_value=(None, 0)),
            mock.patch("coastal_patrol.track_first_house_slot", return_value=None),
            mock.patch("coastal_vision.segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            mock.patch("coastal_vision.detect_ocean_side", return_value="right"),
            mock.patch.object(rf.task_time, "monotonic", side_effect=lambda: now_box["t"]),
        ):
            side, _ = rf._auto_find_inland_river(
                FakeRT(),
                adapter,
                relative_camera_fn=lambda _c, dx, dy: yaw_turns.append(dx) if dy == 0 and abs(dx) == 540 else None,
                segment_fn=lambda f: f,
                side_fn=_side_after_turn,
                beach_check_fn=_beach_in_push,
                pitch_down_fn=lambda: None,
                jump_check_fn=lambda _f: False,
            )
        self.assertEqual(side, "left")
        # 初始与中途遇右侧大海均应向左负转 (-540)，绝不能向右正转冲进海里
        self.assertGreaterEqual(len(yaw_turns), 2)
        self.assertTrue(all(dx == -540 for dx in yaw_turns), f"unexpected yaw_turns={yaw_turns}")
        self.assertEqual(adapter.held, set())

    def test_turn_around_bounded_below_full_circle_and_verify_filters_far_fish(self):
        act = rf.RiverFishingAction.__new__(rf.RiverFishingAction)
        turns: list[int] = []

        class FakeRT:
            stopped = False
            controller = object()

            def capture(self):
                return None

            def sleep(self, _s: float) -> None:
                pass

            def log(self, _msg: str, **_kw) -> None:
                pass

        class FakeAdapter:
            bindings = {"backward": "S"}

            def check(self) -> None:
                pass

            def release(self) -> None:
                pass

            def _down(self, _k: str) -> None:
                pass

            def _up(self, _k: str) -> None:
                pass

            def wait(self, _s: float, restore: bool = False) -> None:
                del restore

        no_bank = types.SimpleNamespace(has_ahead_coast=False, steer_err_x=None)
        new_side = act._turn_around(
            FakeRT(),
            FakeAdapter(),
            "left",
            offset_px=120.0,
            relative_camera_fn=lambda _c, dx, dy: turns.append(dx) if dy == 0 else None,
            segment_fn=lambda f: f,
            bank_fn=lambda *_a, **_kw: no_bank,
        )
        self.assertEqual(new_side, "right")
        self.assertEqual(len(turns), 10)  # <= 10 步 (~287°)，绝不转超 360° 撞回原障碍

        far_fish = types.SimpleNamespace(cy=200.0, dist_to_player=520.0)
        near_fish = types.SimpleNamespace(cy=280.0, dist_to_player=310.0)
        cam_seq: list[int] = []
        got_far, yaw_far = act._verify_fish_multi_angle(
            FakeRT(), FakeAdapter(), "right",
            lambda _c, dx, _dy: cam_seq.append(dx),
            lambda f: f,
            lambda _f, water_mask=None: [far_fish],
        )
        self.assertIsNone(got_far)
        self.assertEqual(yaw_far, 0)
        self.assertEqual(cam_seq, [70, -70])

        got_near, yaw_near = act._verify_fish_multi_angle(
            FakeRT(), FakeAdapter(), "right",
            lambda _c, dx, _dy: cam_seq.append(dx),
            lambda f: f,
            lambda _f, water_mask=None: [far_fish, near_fish],
        )
        self.assertIs(got_near, near_fish)
        self.assertEqual(yaw_near, 70)

    def test_single_pass_handoff_and_aim_reason_compat(self):
        from coastal_patrol import check_patrol_pass_done

        self.assertIsNone(check_patrol_pass_done("single_pass", true_turnarounds=1, elapsed_s=60.0, patrol_minutes=8.0))
        self.assertIsNotNone(check_patrol_pass_done("single_pass", true_turnarounds=2, elapsed_s=60.0, patrol_minutes=8.0))
        self.assertIsNotNone(check_patrol_pass_done("single_pass", true_turnarounds=0, elapsed_s=480.0, patrol_minutes=8.0))
        # 兼容有无 reason 属性的 AimResult
        legacy_res = types.SimpleNamespace(status="cancelled")
        clamped_res = types.SimpleNamespace(status="cancelled", reason="clamped")
        self.assertEqual(getattr(legacy_res, "reason", ""), "")
        self.assertEqual(getattr(clamped_res, "reason", ""), "clamped")


class TestBackgroundInputAndMapCloseSafety(unittest.TestCase):
    @staticmethod
    def _make_mock_adapter(*, foreground: bool = False, minimized: bool = False):
        import ctypes
        from ctypes import wintypes
        from navigation import controller as ctrl_mod

        posts: list[tuple[int, int, int, int]] = []
        forbidden_calls: list[str] = []

        class FakeUser32:
            def IsWindow(self, _hwnd):
                return 1

            def IsIconic(self, _hwnd):
                return 1 if minimized else 0

            def GetForegroundWindow(self):
                return 0x1234 if foreground else 0x9999

            def MapVirtualKeyW(self, vk, _mode):
                # 精确模拟左右修饰键与扩展键扫描码
                return {
                    39: 0xE04D,     # VK_RIGHT (extended)
                    0xA0: 0x002A,   # VK_LSHIFT
                    0xA1: 0x0036,   # VK_RSHIFT
                    0xA2: 0x001D,   # VK_LCONTROL
                    0xA3: 0xE01D,   # VK_RCONTROL (extended)
                    0xA4: 0x0038,   # VK_LMENU
                    0xA5: 0xE038,   # VK_RMENU (extended)
                }.get(vk, 0x0011)

            def keybd_event(self, vk, scan, flags, extra):
                posts.append((0, 0xFF01, int(vk), int(flags)))
                del scan, extra

            def mouse_event(self, flags, dx, dy, data, extra):
                posts.append((0, 0xFF02, int(flags), int(data)))
                del dx, dy, extra

            def GetClientRect(self, _hwnd, rect_ptr):
                r = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
                r.left, r.top, r.right, r.bottom = 0, 0, 1280, 720
                return 1

            def PostMessageW(self, hwnd, msg, wparam, lparam):
                posts.append((int(hwnd), int(msg), int(wparam), int(lparam)))
                return 1

            def SetForegroundWindow(self, _hwnd):
                forbidden_calls.append("SetForegroundWindow")
                return 1

            def SetCursorPos(self, _x, _y):
                forbidden_calls.append("SetCursorPos")
                return 1

        adapter = ctrl_mod.ForegroundInput.__new__(ctrl_mod.ForegroundInput)
        adapter.hwnd = 0x1234
        adapter.controller = mock.MagicMock()
        adapter.stopped = lambda: False
        adapter.ready = lambda: True
        adapter.held = set()
        adapter.buttons = set()
        adapter._bg_left_held = False
        adapter._bg_left_lparam = 0
        adapter._bg_held_keys = set()
        adapter._bg_held_buttons = set()
        adapter._bg_cursor_xy = None
        adapter._bg_cam_warned = False
        adapter.capture_requires_foreground = False
        adapter.user32 = FakeUser32()
        adapter.bindings = ctrl_mod.GameKeys()
        return ctrl_mod, adapter, posts, forbidden_calls

    def test_bg_key_mouse_delta_and_release_post_burst_without_stealing_focus(self):
        from game_keys import Binding

        ctrl_mod, adapter, posts, forbidden = self._make_mock_adapter(foreground=False)
        fake_session = types.SimpleNamespace(
            _allow_background=True,
            background_mode=lambda: True,
            wait=mock.MagicMock(),
            notify=mock.MagicMock(),
            adapter=adapter,
            generation=0,
        )
        with (
            mock.patch("task_control.active_session", return_value=fake_session),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
        ):
            self.assertTrue(adapter.allow_background_input())
            # 1. 普通键与扩展键扫描码 lParam + WM_ACTIVATE/WM_SETFOCUS burst
            adapter._down(Binding("key", ord("W")))
            self.assertIn(ord("W"), adapter._bg_held_keys)
            self.assertEqual(posts[0][1], ctrl_mod._WM_ACTIVATE)
            self.assertEqual(posts[1][1], ctrl_mod._WM_SETFOCUS)
            self.assertEqual(posts[2][1], 0x0100)
            self.assertEqual(posts[2][2], ord("W"))
            self.assertEqual((posts[2][3] >> 16) & 0xFF, 0x11)
            self.assertEqual((posts[2][3] >> 24) & 1, 0)

            self.assertTrue(adapter.bg_key_down(39))  # Right arrow (extended 0xE04D)
            ext_post = posts[-1]
            self.assertEqual((ext_post[3] >> 16) & 0xFF, 0x4D)
            self.assertEqual((ext_post[3] >> 24) & 1, 1)

            # 2. 鼠标左/右键按下与单击脉冲
            self.assertTrue(adapter.bg_mouse_down(0))
            self.assertTrue(adapter._bg_left_held)
            self.assertTrue(adapter.bg_mouse_down(1))
            self.assertIn(1, adapter._bg_held_buttons)
            self.assertTrue(adapter.bg_click_mouse(1, seconds=0.02))
            self.assertNotIn(1, adapter._bg_held_buttons)

            # 3. 相对视角微调通过 WM_MOUSEMOVE 投递虚拟坐标且仅首次告警
            posts_before_cam = len(posts)
            self.assertTrue(ctrl_mod.relative_camera(adapter.controller, 120, -20))
            self.assertTrue(ctrl_mod.relative_camera(adapter.controller, 24, 0))
            self.assertEqual(fake_session.notify.call_count, 1)
            cam_moves = [p for p in posts[posts_before_cam:] if p[1] == ctrl_mod._WM_MOUSEMOVE]
            self.assertGreaterEqual(len(cam_moves), 2)
            # 按住左键时 wParam 必须携带 _MK_LBUTTON
            self.assertTrue(all((p[2] & ctrl_mod._MK_LBUTTON) != 0 for p in cam_moves))

            # 4. release() 释放全部后台按键与鼠标，零卡键
            adapter.release()
            self.assertEqual(adapter._bg_held_keys, set())
            self.assertEqual(adapter._bg_held_buttons, set())
            self.assertFalse(adapter._bg_left_held)
            up_msgs = [p[1] for p in posts]
            self.assertIn(0x0101, up_msgs)
            self.assertIn(ctrl_mod._WM_LBUTTONUP, up_msgs)
            self.assertIn(ctrl_mod._WM_RBUTTONUP, up_msgs)

        # 绝不调用 SetForegroundWindow 或 SetCursorPos，也不调用 Maa 前台 post_key_down
        self.assertEqual(forbidden, [])
        adapter.controller.post_key_down.assert_not_called()

    def test_default_pause_mode_never_routes_to_background_input(self):
        from game_keys import Binding

        _, adapter, posts, _ = self._make_mock_adapter(foreground=False)
        wait_calls: list[dict] = []
        pause_session = types.SimpleNamespace(
            _allow_background=True,
            background_mode=lambda: False,  # 默认 Pause 模式
            wait=lambda _ad, **kw: wait_calls.append(kw),
        )
        adapter.controller.post_key_down.return_value.wait.return_value.succeeded = True
        with mock.patch("task_control.active_session", return_value=pause_session):
            self.assertFalse(adapter.allow_background_input())
            adapter._down(Binding("key", ord("W")))
        self.assertEqual(posts, [])
        self.assertEqual(wait_calls, [{"require_foreground": True}])
        adapter.controller.post_key_down.assert_called_once_with(ord("W"))

    def test_map_player_loc_closes_with_vk_m_first_and_never_clicks_without_ocr(self):
        from navigation import map_player_loc as mpl

        events: list[tuple[str, object]] = []
        state = {"open": False}
        map_frame = np.full((720, 1280, 3), (40, 165, 105), dtype=np.uint8)
        map_frame[640:720, :] = (59, 64, 65)
        main_frame = np.full((720, 1280, 3), (40, 120, 70), dtype=np.uint8)

        class FakeRT:
            stopped = False

            def capture(self):
                return map_frame if state["open"] else main_frame

            def press_key(self, key, post_delay=0.0, **_kw):
                del post_delay
                events.append(("key", key))
                if key == ord("M"):
                    state["open"] = not state["open"]
                return True

            def click(self, x, y, post_delay=0.0, **_kw):
                del post_delay
                events.append(("click", (x, y)))
                return True

            def sleep(self, _s):
                pass

            def log(self, _msg, **_kw):
                pass

        class FakeAdapter:
            def release(self):
                pass

        tracker = mpl.MapPositionTracker()
        # 场景 1：按 M 成功打开并由 finally 优先按 M 关闭，绝不点 (1222, 40)
        with (
            mock.patch.object(mpl, "is_star_sea_island", return_value=False),
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _rt, img: img is map_frame),
            mock.patch("river_vision.is_map_overlay_frame", side_effect=lambda img: img is map_frame),
        ):
            ok, xy = tracker.probe(FakeRT(), FakeAdapter(), now=20.0, force=True)
        self.assertTrue(ok)
        self.assertEqual(xy, (0.0, 0.0))
        self.assertEqual(events, [("key", ord("M")), ("key", ord("M"))])

        # 场景 2：按 M 关图后仅像素命中而 OCR 为 False -> 绝不点 (1222, 40) 防误点 E 背包
        events.clear()
        state["open"] = False
        ocr_calls = {"n": 0}

        def _ocr_open_only_initially(_rt, img):
            if img is not map_frame:
                return False
            ocr_calls["n"] += 1
            return ocr_calls["n"] <= 2

        class StickyPixelRT(FakeRT):
            def press_key(self, key, post_delay=0.0, **_kw):
                del post_delay
                events.append(("key", key))
                state["open"] = True  # 模拟按 M 后画面像素仍误匹配底栏
                return True

        tracker2 = mpl.MapPositionTracker()
        with (
            mock.patch.object(mpl, "is_star_sea_island", return_value=False),
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=_ocr_open_only_initially),
            mock.patch("river_vision.is_map_overlay_frame", side_effect=lambda img: img is map_frame),
        ):
            tracker2.probe(StickyPixelRT(), FakeAdapter(), now=40.0, force=True)
        self.assertFalse(any(kind == "click" for kind, _ in events), f"must not click (1222,40) when OCR=False: {events}")

    def test_foreground_held_inputs_released_on_blur_in_background_mode(self):
        from game_keys import Binding

        _, adapter, posts, forbidden = self._make_mock_adapter(foreground=False)
        fake_session = types.SimpleNamespace(
            _allow_background=True,
            background_mode=lambda: True,
            wait=mock.MagicMock(),
        )
        with mock.patch("task_control.active_session", return_value=fake_session):
            # 1. check() 在失焦瞬间释放前台遗留的 held / buttons，防止 W 粘滞打入新焦点窗口
            adapter.held.add(ord("W"))
            adapter.buttons.add(0)
            adapter.check()
            self.assertEqual(adapter.held, set())
            self.assertEqual(adapter.buttons, set())
            self.assertTrue(any(m == 0xFF01 and wp == ord("W") for _, m, wp, _ in posts))
            self.assertTrue(any(m == 0xFF02 and wp == 0x0004 for _, m, wp, _ in posts))

            # 2. 直接调用 _up / key_up / mouse_up 亦能无泄漏释放前台残留键鼠
            posts.clear()
            adapter.held.add(ord("W"))
            adapter._up(Binding("key", ord("W")))
            self.assertEqual(adapter.held, set())

            adapter.held.add(ord("A"))
            adapter.key_up("left")
            self.assertEqual(adapter.held, set())

            adapter.buttons.add(1)
            adapter.mouse_up(1)
            self.assertEqual(adapter.buttons, set())
            self.assertTrue(any(m == 0xFF02 and wp == 0x0010 for _, m, wp, _ in posts))
        self.assertEqual(forbidden, [])

    def test_background_minimize_releases_bg_held_inputs_before_waiting(self):
        import task_control as tc

        state = {"min": True}
        _, adapter, posts, _ = self._make_mock_adapter(foreground=False, minimized=False)
        adapter.minimized = lambda: state["min"]
        adapter._bg_held_keys.add(ord("W"))
        adapter._bg_left_held = True
        adapter._bg_held_buttons.add(0)

        fake_ctx = types.SimpleNamespace(
            tasker=types.SimpleNamespace(controller=adapter.controller, stopping=False),
            run_task=lambda *_a, **_kw: None,
        )
        session = tc.ForegroundSession(fake_ctx)
        session.started = True
        session._allow_background = True
        session.register(adapter)

        release_seen_before_unmin: list[tuple[bool, bool]] = []

        def _fake_sleep(_s: float) -> None:
            release_seen_before_unmin.append((len(adapter._bg_held_keys) == 0, not adapter._bg_left_held))
            state["min"] = False

        with mock.patch.object(tc.wall_time, "sleep", side_effect=_fake_sleep):
            session.wait(adapter, allow_background=True)

        self.assertEqual(release_seen_before_unmin, [(True, True)])
        self.assertEqual(adapter._bg_held_keys, set())
        self.assertEqual(adapter._bg_held_buttons, set())
        self.assertFalse(adapter._bg_left_held)
        msgs = [m for _, m, _, _ in posts]
        self.assertIn(0x0101, msgs)
        self.assertIn(0x0202, msgs)

    def test_modifier_wparam_normalized_while_preserving_side_scancode(self):
        ctrl_mod, adapter, posts, forbidden = self._make_mock_adapter(foreground=False)
        with mock.patch.object(ctrl_mod.wall_time, "sleep"):
            # 1. bg_key_down / bg_key_up: VK_LSHIFT (0xA0) -> wParam=0x10, scan=0x2A, ext=0
            self.assertTrue(adapter.bg_key_down(0xA0))
            down_ev = posts[-1]
            self.assertEqual(down_ev[1], 0x0100)
            self.assertEqual(down_ev[2], 0x10)
            self.assertEqual((down_ev[3] >> 16) & 0xFF, 0x2A)
            self.assertEqual((down_ev[3] >> 24) & 1, 0)
            self.assertIn(0xA0, adapter._bg_held_keys)

            adapter.bg_key_up(0xA0)
            up_ev = posts[-1]
            self.assertEqual(up_ev[1], 0x0101)
            self.assertEqual(up_ev[2], 0x10)
            self.assertEqual((up_ev[3] >> 16) & 0xFF, 0x2A)
            self.assertEqual(adapter._bg_held_keys, set())

            # 2. VK_RCONTROL (0xA3) -> wParam=0x11, scan=0x1D, ext=1
            self.assertTrue(adapter.bg_key_down(0xA3))
            rc_ev = posts[-1]
            self.assertEqual(rc_ev[2], 0x11)
            self.assertEqual((rc_ev[3] >> 16) & 0xFF, 0x1D)
            self.assertEqual((rc_ev[3] >> 24) & 1, 1)
            adapter.bg_key_up(0xA3)

            # 3. click_window_key: VK_LSHIFT (0xA0) & VK_RMENU (0xA5)
            posts.clear()
            self.assertTrue(adapter.click_window_key(0xA0, seconds=0.02))
            key_evs = [p for p in posts if p[1] in (0x0100, 0x0101)]
            self.assertEqual(len(key_evs), 2)
            self.assertTrue(all(p[2] == 0x10 and ((p[3] >> 16) & 0xFF) == 0x2A for p in key_evs))

            posts.clear()
            self.assertTrue(adapter.click_window_key(0xA5, seconds=0.02))
            alt_evs = [p for p in posts if p[1] in (0x0104, 0x0105)]
            self.assertEqual(len(alt_evs), 2)
            self.assertTrue(all(p[2] == 0x12 and ((p[3] >> 16) & 0xFF) == 0x38 and ((p[3] >> 24) & 1) == 1 for p in alt_evs))
        self.assertEqual(forbidden, [])

    def test_stage10_1_river_turnaround_gate_and_leaving_beach(self):
        # 1. _should_count_river_turnaround: 起步 <5s 抑制、>=5s 计第 1 次、间隔 <15s 抑制、>=15s 计第 2 次。
        fn = rf._should_count_river_turnaround
        self.assertFalse(fn(0, 0.0, None))
        self.assertFalse(fn(0, 4.99, None))
        self.assertTrue(fn(0, 5.0, None))
        self.assertTrue(fn(0, 12.0, None))
        self.assertFalse(fn(1, 5.0, 5.0))
        self.assertFalse(fn(1, 19.99, 5.0))
        self.assertTrue(fn(1, 20.0, 5.0))
        self.assertTrue(fn(1, 26.5, 5.0))
        self.assertTrue(fn(1, 1.0, None))

        # 2. _turn_around(..., leaving_beach=True): 最多 6 步 × 195px 严格背海 + 受控内陆步进 (>=1.35s / <=2.70s) + 零卡键。
        act = rf.RiverFishingAction.__new__(rf.RiverFishingAction)
        no_bank = types.SimpleNamespace(has_ahead_coast=False, steer_err_x=None)

        def _make_env(*, stop_on_wait_idx=None):
            held = []
            waits = []
            logs = []
            cams = []
            state = {"cap": 0, "w": 0}

            class _RT:
                stopped = False
                controller = object()
                def capture(self):
                    state["cap"] += 1
                    return state["cap"]
                def sleep(self, _s):
                    pass
                def log(self, m, **_kw):
                    logs.append(m)

            class _AD:
                bindings = {"forward": "W", "backward": "S"}
                def check(self):
                    pass
                def release(self):
                    held.clear()
                def _down(self, k):
                    held.append(k)
                def _up(self, k):
                    if k in held:
                        held.remove(k)
                def wait(self, s, **_kw):
                    state["w"] += 1
                    waits.append((list(held), round(float(s), 2)))
                    if stop_on_wait_idx is not None and state["w"] == stop_on_wait_idx:
                        raise RuntimeError("abort_mid_wait")

            return _RT(), _AD(), held, waits, logs, cams

        # 2a. 全程未检出河岸时最多 6 步（绝不转满 10 步回海面），海在 left -> 右转 (+195)，第 3 步后脱离海滩多走 1 步。
        rt1, ad1, held1, waits1, logs1, cams1 = _make_env()
        beach_seq = iter([True, True, True, True, True, True, False, False])
        new_s = act._turn_around(
            rt1, ad1, "left",
            offset_px=120.0,
            relative_camera_fn=lambda _c, dx, dy: cams1.append((dx, dy)),
            segment_fn=lambda f: f,
            bank_fn=lambda *_a, **_kw: no_bank,
            leaving_beach=True,
            beach_check_fn=lambda _f: next(beach_seq, False),
            ocean_side_fn=lambda _f: "left",
            ahead_water_fn=lambda _f: 0.10,
        )
        self.assertEqual(new_s, "right")
        yaw_turns = [dx for dx, dy in cams1 if dx != 0]
        self.assertEqual(len(yaw_turns), 6)
        self.assertTrue(all(dx == 195 for dx in yaw_turns), yaw_turns)
        self.assertEqual(waits1[0], (["S"], 0.90))
        fwd_waits = [w for ks, w in waits1[1:] if ks == ["W"]]
        self.assertGreaterEqual(len(fwd_waits), 3)
        self.assertLessEqual(len(fwd_waits), 6)
        self.assertEqual(held1, [])
        self.assertTrue(any("背海掉头（6 步）" in m for m in logs1), logs1)

        # 2b. ocean_side_fn 返回 None 时顺沿 lost_ticks=1..3 的背水方向（old_side="left" -> +195）不抵消前 3 步；
        #     且内陆步进遇 ahead_water > 0.28 立即停步禁下水并释放 fwd_b。
        rt2, ad2, held2, waits2, _, cams2 = _make_env()
        w_ratios = iter([0.12, 0.35])
        act._turn_around(
            rt2, ad2, "left",
            offset_px=120.0,
            relative_camera_fn=lambda _c, dx, dy: cams2.append((dx, dy)),
            segment_fn=lambda f: f,
            bank_fn=lambda *_a, **_kw: no_bank,
            leaving_beach=True,
            beach_check_fn=lambda _f: False,
            ocean_side_fn=lambda _f: None,
            ahead_water_fn=lambda _f: next(w_ratios, 0.50),
        )
        yaw2 = [dx for dx, dy in cams2 if dx != 0]
        self.assertTrue(len(yaw2) <= 6 and all(dx == 195 for dx in yaw2), yaw2)
        fwd_waits2 = [w for ks, w in waits2[1:] if ks == ["W"]]
        self.assertEqual(len(fwd_waits2), 1)
        self.assertEqual(held2, [])

        # 2c. 步进 wait 中途抛异常 -> try/finally 保证释放 fwd_b 零卡键。
        rt3, ad3, held3, _, _, _ = _make_env(stop_on_wait_idx=2)
        with self.assertRaises(RuntimeError):
            act._turn_around(
                rt3, ad3, "right",
                offset_px=120.0,
                relative_camera_fn=lambda *_a: None,
                segment_fn=lambda f: f,
                bank_fn=lambda *_a, **_kw: no_bank,
                leaving_beach=True,
                beach_check_fn=lambda _f: False,
                ocean_side_fn=lambda _f: "right",
                ahead_water_fn=lambda _f: 0.0,
            )
        self.assertEqual(held3, [])

        # 2d. 确认 step >= 3 脱离海滩且看到对侧河岸时提前 break（3 步结束）。
        rt4, ad4, held4, _, _, cams4 = _make_env()
        good_bank = types.SimpleNamespace(has_ahead_coast=True, steer_err_x=40.0)
        act._turn_around(
            rt4, ad4, "right",
            offset_px=120.0,
            relative_camera_fn=lambda _c, dx, dy: cams4.append((dx, dy)),
            segment_fn=lambda f: f,
            bank_fn=lambda *_a, **_kw: good_bank,
            leaving_beach=True,
            beach_check_fn=lambda _f: False,
            ocean_side_fn=lambda _f: "right",
            ahead_water_fn=lambda _f: 0.0,
        )
        yaw4 = [dx for dx, dy in cams4 if dx != 0]
        self.assertEqual(yaw4, [-195, -195, -195])
        self.assertEqual(held4, [])

    def test_stage10_3_river_startup_recheck_and_zero_walk_autofind(self):
        """阶段 10.3：RiverFishing 启动二次确认（water_ratio<2.5% 或 is_beach）+ 起步零步行连转 2 次触发巡中自动寻河兜底。"""
        import contextlib
        import json
        from unittest import mock

        def _make_mask(ratio: float) -> np.ndarray:
            m = np.zeros((720, 1280), dtype=np.uint8)
            rows = int(round((600 - 110) * ratio))
            if rows > 0:
                m[110 : 110 + rows, :] = 255
            return m

        def _run_case(
            *,
            scan_side: str | None = "left",
            chk_ratio: float = 0.01,
            chk_beach: bool = False,
            loop_beach: bool = False,
            auto_find_results: list[tuple[str | None, int]] | None = None,
            stop_after_turns: int | None = None,
            walk_dt_per_tick: float = 0.0,
            loop_bank_valid_ticks: int = 0,
            max_caps: int = 80,
        ):
            auto_queue = list(auto_find_results or [(None, 0)])
            auto_calls: list[int] = []
            turn_calls: list[str] = []
            ema_updates: list[int] = []
            logs: list[str] = []
            held: list[str] = []
            state = {"cap": 0, "t": 100.0, "loop_tick": 0}
            dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            class _AD:
                bindings = {"forward": "W", "backward": "S", "jump": "SPACE", "left": "A", "right": "D"}
                def check(self): pass
                def release(self): held.clear()
                def _down(self, k):
                    if k is not None and k not in held:
                        held.append(k)
                def _up(self, k):
                    if k in held:
                        held.remove(k)
                def wait(self, _s, **_kw): pass

            class _RT:
                controller = object()
                stopped = False
                def __init__(self, *_a, **_kw): pass
                def _foreground_input(self): return _AD()
                def capture(self):
                    state["cap"] += 1
                    if state["cap"] >= max_caps:
                        self.stopped = True
                    return dummy_frame
                def sleep(self, _s):
                    state["t"] += walk_dt_per_tick
                def find_text(self, *_a, **_kw): return None
                def log(self, m, **_kw): logs.append(m)

            rt_holder: dict[str, _RT] = {}

            def _rt_factory(*a, **kw):
                inst = _RT(*a, **kw)
                rt_holder["rt"] = inst
                return inst

            class _FakeEMA:
                ref_bgr = None
                def __init__(self, *_a, **_kw): pass
                def update(self, _f):
                    ema_updates.append(state["cap"])

            def _fake_auto_find(*_a, **_kw):
                auto_calls.append(len(turn_calls))
                return auto_queue.pop(0) if auto_queue else (None, 0)

            def _fake_turn(_self, _rt, _ad, cur_side, **_kw):
                turn_calls.append(cur_side)
                if stop_after_turns is not None and len(turn_calls) >= stop_after_turns:
                    rt_holder["rt"].stopped = True
                return "right" if cur_side == "left" else "left"

            def _fake_seg(_f, **_kw):
                # 第 1 次 capture 为启动二次确认帧，返回 chk_ratio；巡河期返回 0 或有效水面
                if state["cap"] <= 1:
                    return _make_mask(chk_ratio)
                return _make_mask(0.10 if state["loop_tick"] <= loop_bank_valid_ticks else 0.0)

            def _fake_is_beach(_f, **_kw):
                if state["cap"] <= 1:
                    return chk_beach
                state["loop_tick"] += 1
                if state["loop_tick"] <= loop_bank_valid_ticks:
                    return False
                return loop_beach

            def _fake_bank(*_a, **_kw):
                if state["loop_tick"] <= loop_bank_valid_ticks:
                    return types.SimpleNamespace(ocean_ratio=0.12, steer_err_x=0.0, has_ahead_coast=True)
                return types.SimpleNamespace(ocean_ratio=0.0, steer_err_x=None, has_ahead_coast=False)

            fake_fv = types.SimpleNamespace(bite_ready=True, tool_tab_ready=False)
            fake_cv = types.SimpleNamespace(reticle_ready=True)
            fake_diag = {"mode": "winter", "cast_type": "cool", "cast_strength": 0.5, "wb_applied": False,
                         "water_ratio": chk_ratio, "snow_ratio": 0.2, "grass_ratio": 0.0, "sand_ratio": 0.1, "is_beach": chk_beach}
            argv = types.SimpleNamespace(
                node_name="RiverFishingTest",
                custom_action_name="maapetit.river_fishing",
                custom_action_param=json.dumps({
                    "auto_find_river": True, "auto_eat": False, "patrol_mode": "single_pass", "patrol_minutes": 5.0,
                }),
            )
            with contextlib.ExitStack() as stack:
                for p_ctx in (
                    mock.patch.object(rf, "task_time", types.SimpleNamespace(monotonic=lambda: state["t"])),
                    mock.patch.object(rf, "_navigate_to_anchor"),
                    mock.patch.object(rf, "_scan_for_river_side", return_value=scan_side),
                    mock.patch.object(rf, "_auto_find_inland_river", side_effect=_fake_auto_find),
                    mock.patch.object(rf.RiverFishingAction, "_pitch_to_top_down"),
                    mock.patch.object(rf.RiverFishingAction, "_turn_around", _fake_turn),
                    mock.patch("daily.runtime.Runtime", side_effect=_rt_factory),
                    mock.patch("fishing_vision.FishingVision", return_value=fake_fv),
                    mock.patch("fishing_vision.ensure_fishing_rod_equipped", return_value=True),
                    mock.patch("coastal_vision.CoastalVision", return_value=fake_cv),
                    mock.patch("coastal_vision.extract_shore_features", return_value=types.SimpleNamespace(descriptors=None)),
                    mock.patch("coastal_vision.match_shore_progress", return_value=(False, 0, 0.0)),
                    mock.patch("daily.exploration.DialogueDetector", return_value=types.SimpleNamespace(detect=lambda _f: None)),
                    mock.patch("food_vision.FoodVision", return_value=object()),
                    mock.patch("illuminant.TemporalIlluminantEMA", _FakeEMA),
                    mock.patch("jump_vision.has_jump_prompt", return_value=False),
                    mock.patch("navigation.controller.relative_camera"),
                    mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                    mock.patch("river_vision.segment_river_water", side_effect=_fake_seg),
                    mock.patch("river_vision.is_coastal_beach_scene", side_effect=_fake_is_beach),
                    mock.patch("river_vision.describe_river_scene", return_value=fake_diag),
                    mock.patch("river_vision.detect_river_fish_shadows", return_value=[]),
                    mock.patch("river_vision.analyze_river_bank", side_effect=_fake_bank),
                    mock.patch("river_vision.river_scene_motion", return_value=5.0),
                ):
                    stack.enter_context(p_ctx)
                class _FakeCFAction:
                    def _ensure_stamina(self, _rt, _ad, _fv, f, **_kw):
                        return (True, 0, f)

                fake_cf_mod = types.SimpleNamespace(CoastalFishingAction=_FakeCFAction)
                stack.enter_context(mock.patch.dict(sys.modules, {f"{rf.__package__}.coastal_fishing": fake_cf_mod}))
                ok = rf.RiverFishingAction().run(object(), argv)
            return ok, auto_calls, turn_calls, ema_updates, logs, held

        # 1a. 启动二次确认：water_ratio=0.010 (<0.025) -> 放弃单帧误判并自动调用 _auto_find_inland_river。
        ok1, ac1, tc1, _, logs1, held1 = _run_case(chk_ratio=0.010, chk_beach=False, auto_find_results=[(None, 42)])
        self.assertFalse(ok1)
        self.assertEqual(ac1, [0])
        self.assertEqual(tc1, [])
        self.assertEqual(held1, [])
        self.assertTrue(any("启动二次确认未通过" in m for m in logs1), logs1)

        # 1b. 启动二次确认：即使 water_ratio=0.10，若 is_beach=True 同样转入 _auto_find_inland_river。
        ok1b, ac1b, _, _, logs1b, _ = _run_case(chk_ratio=0.10, chk_beach=True, auto_find_results=[(None, 7)])
        self.assertFalse(ok1b)
        self.assertEqual(ac1b, [0])
        self.assertTrue(any("beach=True" in m for m in logs1b), logs1b)

        # 2. 巡中零步行连转兜底（成功路径）：第 2 次 walk_time<3.0 折返触发 1 次 _auto_find_inland_river，
        #    更新 water_side 与 illuminant_ema；后续第 3/4 次零步行折返不再重复触发（防死循环）。
        ok2, ac2, tc2, ema2, logs2, held2 = _run_case(
            chk_ratio=0.06, chk_beach=False, loop_beach=True,
            auto_find_results=[("right", 888)], stop_after_turns=4, max_caps=60,
        )
        self.assertTrue(ok2)
        self.assertEqual(ac2, [2])  # 仅在第 2 次折返触发 1 次
        self.assertEqual(len(tc2), 4)
        self.assertEqual(tc2[2], "right")  # 第 2 次兜底返回 "right" 已接管后续 water_side
        self.assertGreaterEqual(len(ema2), 2)
        self.assertEqual(held2, [])
        self.assertTrue(any("触发 M 地图自动寻河兜底" in m for m in logs2), logs2)
        self.assertTrue(any("巡中自动寻河成功" in m for m in logs2), logs2)

        # 3. 巡中零步行连转兜底（未找到河）：返回 False 并输出含 map_river_px 的诊断日志，零卡键。
        ok3, ac3, tc3, _, logs3, held3 = _run_case(
            chk_ratio=0.06, chk_beach=False, loop_beach=True,
            auto_find_results=[(None, 123)], max_caps=60,
        )
        self.assertFalse(ok3)
        self.assertEqual(ac3, [2])
        self.assertEqual(len(tc3), 2)
        self.assertEqual(held3, [])
        self.assertTrue(any("map_river_px=123" in m and "巡中自动寻河未定位到内陆河面" in m for m in logs3), logs3)

        # 4. walk_time >= 3.0 后清零：连续折返 3 次绝不误触发巡中自动寻河。
        ok4, ac4, tc4, _, _, held4 = _run_case(
            chk_ratio=0.06, chk_beach=False, loop_beach=True,
            walk_dt_per_tick=0.45, loop_bank_valid_ticks=10,
            stop_after_turns=3, max_caps=60,
        )
        self.assertTrue(ok4)
        self.assertEqual(ac4, [])
        self.assertEqual(len(tc4), 3)
        self.assertEqual(held4, [])

    def test_stage10_4_winter_pine_texture_filter(self):
        """阶段 10.4：winter/cool 连通域 Laplacian 纹理门控剔除积雪深青绿松树，完整保留真冬雪河。"""
        import cv2
        import river_vision as rv

        # 1. 实拍负例：s10c_cp2（冬雪松树）与 s10c_cp1（海滩）全为 0px。
        for neg_name in (
            "20261206-003516-073_s10c_cp2.png",
            "20261206-003351-096_s10c_cp1.png",
        ):
            p = MCP_CAPTURES_DIR / neg_name
            if p.is_file():
                im = _read_bgr(cv2, p)
                self.assertEqual(int(np.count_nonzero(rv.segment_river_water(im))), 0, neg_name)
                self.assertEqual(float(rv.describe_river_scene(im).get("water_ratio", -1.0)), 0.0, neg_name)

        # 2. 实拍真冬雪河 3/3 零掉像素。
        for pos_name, expected_px in (
            ("20261205-161147-426_winter_river_diag.png", 314_757),
            ("20261205-232133-796_s9_cp6_river.png", 141_695),
            ("20261205-232339-974_s9_cp7.png", 170_951),
        ):
            p = MCP_CAPTURES_DIR / pos_name
            if p.is_file():
                im = _read_bgr(cv2, p)
                self.assertEqual(int(np.count_nonzero(rv.segment_river_water(im))), expected_px, pos_name)

        # 3. 合成对照：高纹理针叶松树块 -> 0px；平滑冬雪河 -> 完整保留。
        syn_base = np.full((720, 1280, 3), (196, 206, 210), dtype=np.uint8)
        syn_smooth = syn_base.copy()
        syn_smooth[180:480, 220:980] = (58, 124, 75)
        self.assertGreater(int(np.count_nonzero(rv.segment_river_water(syn_smooth))), 180_000)

        syn_pine = syn_base.copy()
        patch = np.full((300, 760, 3), (58, 124, 75), dtype=np.uint8)
        yy, xx = np.indices((300, 760))
        needle = ((yy + xx) % 2) == 0
        patch[needle] = (74, 146, 92)
        patch[~needle] = (42, 102, 58)
        syn_pine[180:480, 220:980] = patch
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(syn_pine))), 0)

    def test_stage10_4_map_river_nav_track_button_and_hud_guard(self):
        """阶段 10.4：大地图选河校验追踪按钮、禁盲点 fallback、支持替换确认弹窗与关图 HUD 海边残留拦截。"""
        import coastal_patrol as cp
        from navigation import beacon_nav as bn
        from navigation import map_river_nav as mrn

        dummy_map = np.zeros((720, 1280, 3), dtype=np.uint8)
        river_mask = np.zeros((720, 1280), dtype=np.uint8)
        river_mask[180:420, 420:520] = 255  # 24,000 px

        def _hit(text: str):
            return types.SimpleNamespace(text=text, box=(0, 0, 10, 10))

        # 1. _click_track_and_close：仅存在裸「取消」或杂字符「i」时不得命中也不得盲点 fallback，关闭地图并返回 False。
        class _NoBtnRT:
            stopped = False
            def __init__(self, btn_text: str):
                self.btn_text = btn_text
                self.clicks: list[tuple[int, int]] = []
                self.logs: list[str] = []
                self.map_open = True
            def capture(self): return dummy_map
            def click(self, x, y, **_kw):
                self.clicks.append((x, y))
                if (x, y) == bn.MAP_CLOSE_PT:
                    self.map_open = False
            def find_text(self, labels, roi=None, **_kw):
                if isinstance(labels, str):
                    labels = (labels,)
                if roi == bn.MAP_TRACK_BTN_ROI:
                    return _hit(self.btn_text) if any(lb in self.btn_text for lb in labels) else None
                return None
            def click_text(self, labels, roi=None, **_kw):
                return self.find_text(labels, roi=roi)
            def log(self, m, **_kw): self.logs.append(m)

        for noise in ("i | i | i", "取消"):
            rt_nb = _NoBtnRT(noise)
            with mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _r, _f: rt_nb.map_open):
                self.assertFalse(mrn._click_track_and_close(rt_nb, "房屋"), noise)
            self.assertNotIn(bn.MAP_TRACK_BTN_FALLBACK, rt_nb.clicks, noise)
            self.assertFalse(rt_nb.map_open, noise)

        # 1b. 已在追踪中（「取消寻找」）直接关图返回 True，不点追踪按钮。
        rt_act = _NoBtnRT("取消寻找")
        with mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _r, _f: rt_act.map_open):
            self.assertTrue(mrn._click_track_and_close(rt_act, "友邻"))
        self.assertEqual(rt_act.clicks, [bn.MAP_CLOSE_PT])

        # 2. select_and_track_nearest_river_anchor：跳过无追踪按钮的房屋「L」(i) 与海边「艾莎莎尼」，
        #    选中「友邻」下带「寻找友邻」按钮的「莫白」并点掉二次确认弹窗「替换」。
        slot_xs = bn.MAP_PORTRAIT_XS[:2]

        class _ScanRT:
            stopped = False
            def __init__(self):
                self.tab = None
                self.slot = None
                self.map_open = True
                self.clicked_texts: list[tuple[str, object]] = []
                self.clicks: list[tuple[int, int]] = []
                self.logs: list[str] = []
                self.popup_open = False
            def capture(self):
                return (self.tab, self.slot, self.popup_open)
            def click(self, x, y, **_kw):
                self.clicks.append((x, y))
                if y == bn.MAP_PORTRAIT_Y:
                    self.slot = x
                elif (x, y) == bn.MAP_CLOSE_PT:
                    self.map_open = False
            def _slot_info(self, frame):
                tab, sx, _ = frame
                if tab == "房屋" and sx == slot_xs[0]:
                    return ("L", "i | i | i")
                if tab == "友邻" and sx == slot_xs[0]:
                    return ("艾莎莎尼", "寻找友邻")
                if tab == "友邻" and sx == slot_xs[1]:
                    return ("莫白", "寻找友邻")
                return ("", "")
            def ocr(self, roi=None, frame=None):
                if roi == bn.MAP_SELECTED_NAME_ROI and frame is not None:
                    nm, _ = self._slot_info(frame)
                    return [_hit(nm)] if nm else []
                return []
            def find_text(self, labels, roi=None, frame=None):
                if isinstance(labels, str):
                    labels = (labels,)
                if roi == bn.MAP_TRACK_BTN_ROI and frame is not None:
                    _, btn = self._slot_info(frame)
                    return _hit(btn) if any(lb in btn for lb in labels) else None
                return None
            def click_text(self, labels, roi=None, frame=None, **_kw):
                if isinstance(labels, str):
                    labels = (labels,)
                if roi == bn.MAP_TABS_ROI:
                    for lb in labels:
                        if lb in ("房屋", "友邻", "设施"):
                            self.tab = lb
                            self.slot = None
                            self.clicked_texts.append((lb, roi))
                            return _hit(lb)
                    return None
                if roi == bn.MAP_TRACK_BTN_ROI and frame is not None:
                    _, btn = self._slot_info(frame)
                    if any(lb in btn for lb in labels):
                        self.clicked_texts.append((btn, roi))
                        self.popup_open = True
                        return _hit(btn)
                    return None
                if roi == mrn._TRACK_CONFIRM_ROI and self.popup_open and "替换" in labels:
                    self.popup_open = False
                    self.clicked_texts.append(("替换", roi))
                    return _hit("替换")
                return None
            def log(self, m, **_kw): self.logs.append(m)

        # 阶段 10.5：默认先扫「友邻/设施」省去 7 个无按钮房屋槽耗时；此处显式传 ("房屋", "友邻", "设施") 验证跳过房屋逻辑。
        import inspect
        self.assertEqual(
            inspect.signature(mrn.select_and_track_nearest_river_anchor).parameters["categories"].default,
            ("友邻", "设施", "房屋"),
        )
        rt_sc = _ScanRT()
        with (
            mock.patch("navigation.beacon_nav.open_map", return_value=True),
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _r, _f: rt_sc.map_open),
            mock.patch("navigation.beacon_nav._slot_has_portrait", side_effect=lambda f, sx: (f[0] == "房屋" and sx == slot_xs[0]) or (f[0] == "友邻" and sx in slot_xs)),
            mock.patch.object(mrn, "segment_map_inland_river", return_value=river_mask),
            mock.patch.object(mrn, "locate_selected_map_target", return_value=(470.0, 300.0)),
        ):
            cand, max_px = mrn.select_and_track_nearest_river_anchor(rt_sc, categories=("房屋", "友邻", "设施"))
        self.assertIsNotNone(cand)
        self.assertEqual(cand.category, "友邻")
        self.assertEqual(cand.name, "莫白")
        self.assertEqual(max_px, 24_000)
        self.assertIn(("寻找友邻", bn.MAP_TRACK_BTN_ROI), rt_sc.clicked_texts)
        self.assertIn(("替换", mrn._TRACK_CONFIRM_ROI), rt_sc.clicked_texts)
        self.assertNotIn(bn.MAP_TRACK_BTN_FALLBACK, rt_sc.clicks)
        self.assertTrue(any("跳过无追踪按钮的大地图槽位：房屋#1" in m for m in rt_sc.logs), rt_sc.logs)
        self.assertFalse(any("房屋「L」" in m for m in rt_sc.logs), rt_sc.logs)

        # 3. navigate_to_nearest_river_anchor：关图后 HUD 仍挂着「正在寻找艾莎莎尼」时拒绝启动 BeaconNavigator。
        fake_cand = mrn.RiverAnchorCandidate("友邻", slot_xs[1], "莫白", 20.0, 24_000, (-10.0, 0.0), "西")
        nav_logs: list[str] = []

        class _HudRT:
            stopped = False
            def capture(self): return dummy_map
            def log(self, m, **_kw): nav_logs.append(m)

        nav_mock = mock.MagicMock()
        with (
            mock.patch.object(mrn, "select_and_track_nearest_river_anchor", return_value=(fake_cand, 24_000)),
            mock.patch("navigation.beacon_nav._is_already_tracking_on_hud", side_effect=lambda _r, _f, nm: nm == "艾莎莎尼"),
            mock.patch("navigation.beacon_nav.BeaconNavigator", nav_mock),
        ):
            res, mpx = mrn.navigate_to_nearest_river_anchor(_HudRT())
        self.assertIsNone(res)
        self.assertEqual(mpx, 24_000)
        nav_mock.assert_not_called()
        self.assertTrue(any("追踪未成功切换" in m and "艾莎莎尼" in m for m in nav_logs), nav_logs)

        # 4. coastal_patrol.track_first_house_slot：房屋首槽无追踪按钮时返回 None 且绝不盲点 fallback。
        rt_h = _ScanRT()
        with (
            mock.patch("navigation.beacon_nav.open_map", return_value=True),
            mock.patch("navigation.beacon_nav._is_map_open", side_effect=lambda _r, _f: rt_h.map_open),
            mock.patch("navigation.beacon_nav._slot_has_portrait", side_effect=lambda _f, sx: sx == slot_xs[0]),
        ):
            self.assertIsNone(cp.track_first_house_slot(rt_h))
        self.assertNotIn(bn.MAP_TRACK_BTN_FALLBACK, rt_h.clicks)
        self.assertFalse(rt_h.map_open)

    def test_stage10_5_top_band_and_stuck_spin_escape(self):
        """阶段 10.5：顶缘 y<150 拦截屋后远端桥影/水波；walk_time>=3.0 增量 0s 触发侧移绕障 + 仅 1 次寻河 + 满 5 次安全退出 + 零卡键。"""
        import contextlib
        import json

        # 1. ready_to_cast 顶缘门控
        self.assertFalse(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=114.8, dist_to_player=342.5)))
        self.assertFalse(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=149.9, dist_to_player=300.0)))
        self.assertTrue(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=150.0, dist_to_player=380.0)))
        self.assertFalse(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=150.0, dist_to_player=420.0)))
        self.assertTrue(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=166.4, dist_to_player=420.0)))
        self.assertFalse(rf._is_river_fish_ready_to_cast(types.SimpleNamespace(cy=166.4, dist_to_player=461.0)))

        # 2. walk_time≈3.3s 后相邻折返增量恒为 0.0s：
        #    - 第 1 折（walk_delta=3.3>=1.5）-> stuck_spin_turns=0；
        #    - 第 2/3 折（delta=0.0）-> stuck_spin_turns=1/2，交替向左右侧移绕屋 + 受控微步前移（遇水 >0.28 立刻停步）；
        #    - 第 4 折（delta=0.0）-> stuck_spin_turns=3，触发 1 次 _auto_find_inland_river 并清零 stuck_spin_turns；
        #    - 第 5..9 折（delta=0.0, mid_auto_find_used=True）-> 第 9 折（stuck_spin_turns=5）安全退出 return False，绝不重复寻河。
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water_ok_mask = np.zeros((720, 1280), dtype=np.uint8)
        water_ok_mask[110:200, :] = 255  # ratio≈0.184 >= 0.025
        held: list[str] = []
        waits: list[tuple[list[str], float]] = []
        auto_calls: list[int] = []
        turn_calls: list[str] = []
        logs: list[str] = []
        state = {"cap": 0, "t": 100.0, "loop_tick": 0, "escape_ahead_calls": 0}

        class _AD:
            bindings = {"forward": "W", "backward": "S", "jump": "SPACE", "left": "A", "right": "D"}
            def check(self): pass
            def release(self): held.clear()
            def _down(self, k):
                if k is not None and k not in held:
                    held.append(k)
            def _up(self, k):
                if k in held:
                    held.remove(k)
            def wait(self, s, **_kw):
                waits.append((list(held), round(float(s), 2)))

        class _RT:
            controller = object()
            stopped = False
            def __init__(self, *_a, **_kw): pass
            def _foreground_input(self): return _AD()
            def capture(self):
                state["cap"] += 1
                if state["cap"] >= 260:
                    self.stopped = True
                return dummy_frame
            def sleep(self, _s):
                if state["loop_tick"] <= 9:
                    state["t"] += 0.42
            def find_text(self, *_a, **_kw): return None
            def log(self, m, **_kw): logs.append(m)

        def _fake_seg(_f, **_kw):
            return water_ok_mask if state["cap"] <= 1 else np.zeros((720, 1280), dtype=np.uint8)

        def _fake_is_beach(_f, **_kw):
            if state["cap"] <= 1:
                return False
            state["loop_tick"] += 1
            return state["loop_tick"] > 9

        def _fake_bank(*_a, **_kw):
            if state["loop_tick"] <= 9:
                return types.SimpleNamespace(ocean_ratio=0.12, steer_err_x=0.0, has_ahead_coast=True)
            return types.SimpleNamespace(ocean_ratio=0.0, steer_err_x=None, has_ahead_coast=False)

        def _fake_ahead(_m):
            # 第 1 次侧移前移走 1 步后遇水 >0.28 提前停步禁下水
            if len(turn_calls) == 2 and held == ["W"]:
                state["escape_ahead_calls"] += 1
                if state["escape_ahead_calls"] >= 2:
                    return 0.35
            return 0.05

        def _fake_turn(_self, _rt, _ad, cur_side, **_kw):
            turn_calls.append(cur_side)
            return "right" if cur_side == "left" else "left"

        def _fake_auto_find(*_a, **_kw):
            auto_calls.append(len(turn_calls))
            return ("right", 512)

        class _FakeCFAction:
            def _ensure_stamina(self, _rt, _ad, _fv, f, **_kw):
                return (True, 0, f)

        argv = types.SimpleNamespace(
            node_name="RiverFishingStage105",
            custom_action_name="maapetit.river_fishing",
            custom_action_param=json.dumps({
                "auto_find_river": True, "auto_eat": False, "patrol_mode": "single_pass", "patrol_minutes": 5.0,
            }),
        )
        fake_diag = {"mode": "winter", "cast_type": "cool", "cast_strength": 0.4, "wb_applied": False,
                     "water_ratio": 0.0, "snow_ratio": 0.4, "grass_ratio": 0.0, "sand_ratio": 0.0, "is_beach": False}
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(rf, "task_time", types.SimpleNamespace(monotonic=lambda: state["t"])),
                mock.patch.object(rf, "_navigate_to_anchor"),
                mock.patch.object(rf, "_scan_for_river_side", return_value="left"),
                mock.patch.object(rf, "_auto_find_inland_river", side_effect=_fake_auto_find),
                mock.patch.object(rf.RiverFishingAction, "_pitch_to_top_down"),
                mock.patch.object(rf.RiverFishingAction, "_turn_around", _fake_turn),
                mock.patch("daily.runtime.Runtime", _RT),
                mock.patch("fishing_vision.FishingVision", return_value=types.SimpleNamespace(bite_ready=True, tool_tab_ready=False)),
                mock.patch("fishing_vision.ensure_fishing_rod_equipped", return_value=True),
                mock.patch("coastal_vision.CoastalVision", return_value=types.SimpleNamespace(reticle_ready=True)),
                mock.patch("coastal_vision.segment_coastal_shore_water", return_value=np.zeros((720, 1280), dtype=np.uint8)),
                mock.patch("coastal_vision.extract_shore_features", return_value=types.SimpleNamespace(descriptors=None)),
                mock.patch("coastal_vision.match_shore_progress", return_value=(False, 0, 0.0)),
                mock.patch("daily.exploration.DialogueDetector", return_value=types.SimpleNamespace(detect=lambda _f: None)),
                mock.patch("food_vision.FoodVision", return_value=object()),
                mock.patch("illuminant.TemporalIlluminantEMA", lambda *_a, **_kw: types.SimpleNamespace(ref_bgr=None, update=lambda _f: None)),
                mock.patch("jump_vision.has_jump_prompt", return_value=False),
                mock.patch("navigation.controller.relative_camera"),
                mock.patch("coastal_patrol.ahead_corridor_water_ratio", side_effect=_fake_ahead),
                mock.patch("river_vision.segment_river_water", side_effect=_fake_seg),
                mock.patch("river_vision.is_coastal_beach_scene", side_effect=_fake_is_beach),
                mock.patch("river_vision.describe_river_scene", return_value=fake_diag),
                mock.patch("river_vision.detect_river_fish_shadows", return_value=[]),
                mock.patch("river_vision.analyze_river_bank", side_effect=_fake_bank),
                mock.patch("river_vision.river_scene_motion", return_value=5.0),
                mock.patch.dict(sys.modules, {f"{rf.__package__}.coastal_fishing": types.SimpleNamespace(CoastalFishingAction=_FakeCFAction)}),
            ):
                stack.enter_context(p_ctx)
            ok = rf.RiverFishingAction().run(object(), argv)

        self.assertFalse(ok)
        self.assertEqual(auto_calls, [4])  # 仅在第 4 折（stuck_spin_turns=3）触发 1 次寻河
        self.assertEqual(len(turn_calls), 9)  # 第 4 折清零后再连转 5 次（第 9 折）安全退出
        self.assertEqual(held, [])
        strafe_waits = [(ks[0], dur) for ks, dur in waits if ks in (["A"], ["D"])]
        self.assertIn(("D", 1.2), strafe_waits, strafe_waits)
        self.assertIn(("A", 1.4), strafe_waits, strafe_waits)
        self.assertGreaterEqual(state["escape_ahead_calls"], 2)  # 前移遇水 >0.28 提前停步禁下水
        self.assertTrue(any("尝试侧移绕过房屋/障碍贴近河岸" in m for m in logs), logs)
        self.assertTrue(any("连续原地折返 5 次未能脱困，提前安全停止" in m for m in logs), logs)

    def test_stage11_house_occluded_winter_river_and_cancel_retract(self):
        """阶段 11：屋遮非纯深海冬雪河豁免、启动复检 ref_bgr 口径一致不污染主 EMA、取消瞄准慢落水补收竿。"""
        import contextlib
        import json
        import cv2
        import river_vision as rv

        # 1a. 实拍 s10e_cp2（屋遮冬雪夜河）：is_coastal_beach_scene=False 且恢复 >=10% 内陆夜河水体。
        p_s10e = MCP_CAPTURES_DIR / "20261206-010340-910_s10e_cp2.png"
        if p_s10e.is_file():
            im_s10e = _read_bgr(cv2, p_s10e)
            self.assertFalse(rv.is_coastal_beach_scene(im_s10e))
            w_ratio = float(np.mean(rv.segment_river_water(im_s10e) > 0))
            self.assertGreaterEqual(w_ratio, 0.10, f"s10e_cp2 water_ratio={w_ratio:.4f}")

        # 1b. 9/9 真实海滩（存在时）全部保持 True。
        for bch_name in (
            "20261205-210807-353_r6_s1_cp2.png",
            "20261205-210658-040_r6_s1_cp1.png",
            "20261205-202922-123_r5_cp4.png",
            "20261205-185000-233_loop_anomaly_map_stuck.png",
            "20261205-192734-253_pickup_drift_1927.png",
            "20261205-180825-091_user_report_1807.png",
            "20261205-175953-012_live_r3_cp1.png",
            "20261205-235753-032_s10_cp2.png",
            "20261205-235932-428_s10_cp3.png",
            "20261206-003351-096_s10c_cp1.png",
        ):
            p_b = MCP_CAPTURES_DIR / bch_name
            if p_b.is_file():
                self.assertTrue(rv.is_coastal_beach_scene(_read_bgr(cv2, p_b)), bch_name)

        # 1c. 合成对照：psr=0.0, snow_r≈0.12 屋遮冬河 -> False；psr=0.90, snow_r≈0.14 夜间真海 -> True。
        oc_mask = np.zeros((720, 1280), dtype=np.uint8)
        oc_mask[200:400, 120:460] = 255  # 68,000 px (>= 60,000)

        syn_riv = np.full((720, 1280, 3), (52, 58, 72), dtype=np.uint8)  # 暗木屋顶遮挡背景
        syn_riv[200:400, 120:460] = (128, 92, 24)  # R=24 > 6 -> pure_sea_ratio=0.0
        syn_riv[200:400, 600:1000] = (198, 195, 192)  # 80,000 px 白雪（L≈198<226，snow_ratio≈0.12）
        st_riv = rv._compute_surface_stats(syn_riv)
        self.assertGreaterEqual(st_riv["snow_ratio"], 0.10)
        self.assertLess(st_riv["snow_ratio"], 0.16)
        self.assertFalse(rv.is_coastal_beach_scene(syn_riv, ocean_mask=oc_mask))

        syn_sea = np.full((720, 1280, 3), (52, 58, 72), dtype=np.uint8)
        syn_sea[200:380, 120:460] = (160, 120, 2)  # 90% 纯深蓝夜海（S=252>=240, R=2<=6 -> psr=0.90）
        syn_sea[380:400, 120:460] = (128, 92, 24)  # 10% 非纯海
        syn_sea[200:440, 600:990] = (198, 195, 192)  # 93,600 px 白雪（snow_ratio≈0.14）
        st_sea = rv._compute_surface_stats(syn_sea)
        self.assertGreaterEqual(st_sea["snow_ratio"], 0.10)
        self.assertLess(st_sea["snow_ratio"], 0.16)
        self.assertTrue(rv.is_coastal_beach_scene(syn_sea, ocean_mask=oc_mask))

        # 2. 启动二次确认：raw_ratio=0.08 通过，但代入临时 probe_ema ref_bgr 后回落到 0.0% -> 拒绝启动、
        #    不污染主 illuminant_ema，并自动转入 _auto_find_inland_river。
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        ok_mask = np.zeros((720, 1280), dtype=np.uint8)
        ok_mask[110:190, :] = 255
        zero_mask = np.zeros((720, 1280), dtype=np.uint8)
        ema_instances: list[object] = []
        auto_find_n = {"n": 0}
        logs_ref: list[str] = []

        class _TrackEMA:
            def __init__(self, *_a, **_kw):
                self.ref_bgr = None
                self.updates = 0
                ema_instances.append(self)
            def update(self, _f):
                self.updates += 1
                self.ref_bgr = (180.0, 140.0, 110.0)

        class _SimpleAD:
            bindings = {"forward": "W", "backward": "S", "jump": "SPACE", "left": "A", "right": "D"}
            def check(self): pass
            def release(self): pass
            def _down(self, _k): pass
            def _up(self, _k): pass
            def wait(self, _s, **_kw): pass
            def click_mouse(self, *_a, **_kw): pass

        class _SimpleRT:
            controller = object()
            stopped = False
            def __init__(self, *_a, **_kw): pass
            def _foreground_input(self): return _SimpleAD()
            def capture(self): return dummy
            def sleep(self, _s): pass
            def find_text(self, *_a, **_kw): return None
            def log(self, m, **_kw): logs_ref.append(m)

        class _FakeCFAction:
            def _ensure_stamina(self, _rt, _ad, _fv, f, **_kw):
                return (True, 0, f)

        argv = types.SimpleNamespace(
            node_name="RiverFishingStage11Ref",
            custom_action_name="maapetit.river_fishing",
            custom_action_param=json.dumps({"auto_find_river": True, "auto_eat": False}),
        )
        fake_diag = {"mode": "cool", "cast_type": "cool_twilight", "cast_strength": 0.9, "wb_applied": False,
                     "water_ratio": 0.0, "snow_ratio": 0.1, "grass_ratio": 0.0, "sand_ratio": 0.0, "is_beach": False}
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(rf, "_navigate_to_anchor"),
                mock.patch.object(rf, "_scan_for_river_side", return_value="left"),
                mock.patch.object(rf, "_auto_find_inland_river", side_effect=lambda *_a, **_kw: (auto_find_n.__setitem__("n", auto_find_n["n"] + 1) or None, 0)),
                mock.patch.object(rf.RiverFishingAction, "_pitch_to_top_down"),
                mock.patch("daily.runtime.Runtime", _SimpleRT),
                mock.patch("fishing_vision.FishingVision", return_value=types.SimpleNamespace(bite_ready=True, tool_tab_ready=False)),
                mock.patch("fishing_vision.ensure_fishing_rod_equipped", return_value=True),
                mock.patch("coastal_vision.CoastalVision", return_value=types.SimpleNamespace(reticle_ready=True)),
                mock.patch("daily.exploration.DialogueDetector", return_value=types.SimpleNamespace(detect=lambda _f: None)),
                mock.patch("food_vision.FoodVision", return_value=object()),
                mock.patch("illuminant.TemporalIlluminantEMA", _TrackEMA),
                mock.patch("jump_vision.has_jump_prompt", return_value=False),
                mock.patch("navigation.controller.relative_camera"),
                mock.patch("river_vision.is_coastal_beach_scene", return_value=False),
                mock.patch("river_vision.segment_river_water", side_effect=lambda _f, ref_bgr=None: zero_mask if ref_bgr is not None else ok_mask),
                mock.patch("river_vision.describe_river_scene", return_value=fake_diag),
                mock.patch.dict(sys.modules, {f"{rf.__package__}.coastal_fishing": types.SimpleNamespace(CoastalFishingAction=_FakeCFAction)}),
            ):
                stack.enter_context(p_ctx)
            ok_ref = rf.RiverFishingAction().run(object(), argv)

        self.assertFalse(ok_ref)
        self.assertEqual(auto_find_n["n"], 1)
        self.assertEqual(len(ema_instances), 2)
        self.assertEqual(ema_instances[0].updates, 0)  # 主 illuminant_ema 未被失败帧污染
        self.assertEqual(ema_instances[1].updates, 1)  # 仅临时 probe_ema 试算
        self.assertTrue(any("启动二次确认未通过" in m and "ref_ratio=0.0%" in m for m in logs_ref), logs_ref)

        # 3. aim_res.status == "cancelled" 且 is_tool_visible=False & is_line_cast_icon_visible=True -> 立即 click_mouse(0) 补收竿 1 次。
        mouse_clicks: list[tuple[int, float]] = []
        logs_c: list[str] = []
        clk = {"t": 10.0, "tool_checks": 0, "retracted": False}
        fish_obj = types.SimpleNamespace(cx=500.0, cy=300.0, dist_to_player=220.0)
        cancel_frame = np.ones((720, 1280, 3), dtype=np.uint8)

        class _CancelAD(_SimpleAD):
            def click_mouse(self, btn, seconds=0.08):
                mouse_clicks.append((btn, seconds))
                clk["retracted"] = True

        rt_c_holder: dict[str, object] = {}

        class _CancelRT(_SimpleRT):
            def __init__(self, *_a, **_kw):
                self.stopped = False
                rt_c_holder["rt"] = self
            def _foreground_input(self): return _CancelAD()
            def sleep(self, s): clk["t"] += float(s)
            def log(self, m, **_kw): logs_c.append(m)

        def _is_tool_vis(f):
            # 巡河顶栏守卫帧（dummy）返回 True；取消瞄准帧（cancel_frame）未收竿前返回 False，补点左键后恢复 True 并停止循环。
            if f is cancel_frame:
                return False
            if clk["retracted"]:
                clk["tool_checks"] += 1
                rt_c_holder["rt"].stopped = True
                return True
            return True

        fake_fv_c = types.SimpleNamespace(
            bite_ready=True,
            tool_tab_ready=True,
            is_tool_visible=_is_tool_vis,
            is_line_cast_icon_visible=lambda f: f is cancel_frame,
        )
        fake_aim = types.SimpleNamespace(status="cancelled", reason="cancelled", frame=cancel_frame)
        aim_spy = mock.MagicMock(return_value=fake_aim)
        with contextlib.ExitStack() as stack:
            for p_ctx in (
                mock.patch.object(rf, "task_time", types.SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch.object(rf, "_navigate_to_anchor"),
                mock.patch.object(rf, "_scan_for_river_side", return_value="left"),
                mock.patch.object(rf.RiverFishingAction, "_pitch_to_top_down"),
                mock.patch.object(rf.RiverFishingAction, "_verify_fish_multi_angle", return_value=(fish_obj, 0)),
                mock.patch("daily.runtime.Runtime", _CancelRT),
                mock.patch("fishing_vision.FishingVision", return_value=fake_fv_c),
                mock.patch("fishing_vision.ensure_fishing_rod_equipped", return_value=True),
                mock.patch("coastal_vision.CoastalVision", return_value=types.SimpleNamespace(reticle_ready=True)),
                mock.patch("coastal_vision.aim_and_cast_reticle", aim_spy),
                mock.patch("daily.exploration.DialogueDetector", return_value=types.SimpleNamespace(detect=lambda _f: None)),
                mock.patch("food_vision.FoodVision", return_value=object()),
                mock.patch("illuminant.TemporalIlluminantEMA", lambda *_a, **_kw: types.SimpleNamespace(ref_bgr=None, update=lambda _f: None)),
                mock.patch("jump_vision.has_jump_prompt", return_value=False),
                mock.patch("navigation.controller.relative_camera"),
                mock.patch("coastal_patrol.ahead_corridor_water_ratio", return_value=0.0),
                mock.patch("river_vision.is_coastal_beach_scene", return_value=False),
                mock.patch("river_vision.segment_river_water", return_value=ok_mask),
                mock.patch("river_vision.describe_river_scene", return_value={**fake_diag, "water_ratio": 0.16}),
                mock.patch("river_vision.detect_river_fish_shadows", return_value=[fish_obj]),
                mock.patch("river_vision.analyze_river_bank", return_value=types.SimpleNamespace(ocean_ratio=0.16, steer_err_x=0.0, has_ahead_coast=True)),
                mock.patch("river_vision.river_scene_motion", return_value=5.0),
                mock.patch.dict(sys.modules, {f"{rf.__package__}.coastal_fishing": types.SimpleNamespace(CoastalFishingAction=_FakeCFAction)}),
            ):
                stack.enter_context(p_ctx)
            ok_c = rf.RiverFishingAction().run(object(), argv)

        self.assertTrue(ok_c)
        self.assertEqual(aim_spy.call_count, 1)
        self.assertEqual(aim_spy.call_args.kwargs.get("timeout_s"), 6.0)
        self.assertEqual(mouse_clicks, [(0, 0.08)])
        self.assertGreaterEqual(clk["tool_checks"], 1)
        self.assertTrue(any("取消瞄准后检测到鱼线仍已落水，立即补点左键收竿 1 次" in m for m in logs_c), logs_c)


if __name__ == "__main__":
    unittest.main()

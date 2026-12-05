"""Unit tests for decoupled InputMode (`Foreground`/`Auto`/`Background`) and FocusLostBehavior."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import importlib.util
import json
import pathlib
import sys
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
AI_DIR = ROOT / "ai"
TESTS_DIR = ROOT / "tests"
for _entry in (str(ROOT), str(AGENT_DIR), str(TESTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import test_npc_chat as _base  # noqa: E402,F401
import client_config as cc  # noqa: E402
from navigation import controller as ctrl_mod  # noqa: E402
from navigation.models import NavigationError  # noqa: E402
import task_control as tc  # noqa: E402


def _load_override_builder():
    spec = importlib.util.spec_from_file_location(
        "maapetit_override_builder_im",
        AI_DIR / "override_builder.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ob = _load_override_builder()


def _make_context(input_mode=None, focus_lost=None, *, include_input_node: bool = True):
    nodes: dict[str, dict] = {}
    if include_input_node and input_mode is not None:
        nodes["MaaPetit_InputMode"] = {
            "action": {
                "type": "Custom",
                "param": {
                    "custom_action": "maapetit.feature_settings",
                    "custom_action_param": {"mode": input_mode},
                },
            }
        }
    if focus_lost is not None:
        nodes["MaaPetit_FocusLost"] = {
            "action": {
                "type": "Custom",
                "param": {
                    "custom_action": "maapetit.feature_settings",
                    "custom_action_param": {"mode": focus_lost},
                },
            }
        }
    controller = mock.MagicMock()
    controller.post_key_up.return_value.wait.return_value.succeeded = True
    controller.post_click_key.return_value.wait.return_value.succeeded = True
    tasker = types.SimpleNamespace(controller=controller, stopping=False)
    messages: list[str] = []

    def _run_task(name, override=None):
        if name == "MaaPetit_Daily_Message" and isinstance(override, dict):
            msg = override.get("MaaPetit_Daily_Message", {}).get("focus", {}).get("Node.Action.Starting")
            if msg:
                messages.append(msg)

    ctx = types.SimpleNamespace(
        tasker=tasker,
        get_node_data=lambda key: nodes.get(key),
        run_task=_run_task,
        _messages=messages,
    )
    return ctx


def _make_bg_adapter(*, foreground: bool = False, minimized: bool = False, cap_req_fg: bool = False):
    posts: list[tuple[int, int, int, int]] = []
    forbidden: list[str] = []

    class FakeUser32:
        def IsWindow(self, _hwnd):
            return 1

        def IsIconic(self, _hwnd):
            return 1 if minimized else 0

        def GetForegroundWindow(self):
            return 0x1234 if foreground else 0x9999

        def MapVirtualKeyW(self, vk, _mode):
            return 0x0038 if vk == 18 else 0x001E

        def GetClientRect(self, _hwnd, rect_ptr):
            r = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
            r.left, r.top, r.right, r.bottom = 0, 0, 1280, 720
            return 1

        def ClientToScreen(self, _hwnd, pt_ptr):
            p = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
            p.x += 100
            p.y += 50
            return 1

        def MonitorFromWindow(self, _hwnd, _flags):
            return 0x5555

        def GetMonitorInfoW(self, _hmon, info_ptr):
            mi = ctypes.cast(info_ptr, ctypes.POINTER(ctrl_mod._MONITORINFO)).contents
            mi.rcMonitor = wintypes.RECT(0, 0, 1920, 1080)
            mi.rcWork = wintypes.RECT(0, 0, 1920, 1040)
            return 1

        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posts.append((int(hwnd), int(msg), int(wparam), int(lparam)))
            return 1

        def SetForegroundWindow(self, _hwnd):
            forbidden.append("SetForegroundWindow")
            return 1

        def SetCursorPos(self, _x, _y):
            forbidden.append("SetCursorPos")
            return 1

        def SetWindowsHookExW(self, *_a):
            forbidden.append("SetWindowsHookExW")
            return 0

    adapter = ctrl_mod.ForegroundInput.__new__(ctrl_mod.ForegroundInput)
    adapter.hwnd = 0x1234
    adapter.controller = mock.MagicMock()
    adapter.controller.post_key_up.return_value.wait.return_value.succeeded = True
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
    adapter.capture_requires_foreground = cap_req_fg
    adapter.user32 = FakeUser32()
    adapter.bindings = ctrl_mod.GameKeys()
    return adapter, posts, forbidden


class TestInputModeConfigAndJson(unittest.TestCase):
    def test_interface_and_option_json_valid_utf8_no_bom(self):
        rel_files = (
            "interface.json",
            "options/Input.json",
            "options/Runtime.json",
            "resource/pipeline/input.json",
            "resource/pipeline/runtime_options.json",
        )
        parsed = {}
        for rel in rel_files:
            raw = (ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{rel} has UTF-8 BOM")
            parsed[rel] = json.loads(raw.decode("utf-8"))

        imports = parsed["interface.json"]["import"]
        self.assertEqual(imports[0], "options/Input.json")
        self.assertLess(imports.index("options/Input.json"), imports.index("options/Runtime.json"))

        inp = parsed["options/Input.json"]
        self.assertEqual(inp["global_option"], ["InputMode"])
        self.assertEqual(inp["setting"][0]["name"], "input_mode")
        self.assertTrue(inp["setting"][0]["default_expand"])
        opt = inp["option"]["InputMode"]
        self.assertEqual(opt["type"], "select")
        self.assertEqual(opt["default_case"], "Foreground")
        case_modes = {
            c["name"]: c["pipeline_override"]["MaaPetit_InputMode"]["custom_action_param"]["mode"]
            for c in opt["cases"]
        }
        self.assertEqual(case_modes, {"Auto": "auto", "Foreground": "foreground", "Background": "background"})

        rt_opt = parsed["options/Runtime.json"]["option"]["FocusLostBehavior"]
        self.assertEqual(rt_opt["default_case"], "Pause")
        self.assertEqual([c["name"] for c in rt_opt["cases"]], ["Pause", "Return"])

        pipe_node = parsed["resource/pipeline/input.json"]["MaaPetit_InputMode"]
        self.assertEqual(pipe_node["custom_action"], "maapetit.feature_settings")
        self.assertEqual(pipe_node["custom_action_param"], {"mode": "foreground"})

    def test_mcp_override_builder_migrates_legacy_and_rejects_unknown_input_mode(self):
        inp_opt = json.loads((ROOT / "options/Input.json").read_text(encoding="utf-8"))["option"]
        rt_opt = json.loads((ROOT / "options/Runtime.json").read_text(encoding="utf-8"))["option"]
        fake_iface = {
            "global_options": ["InputMode", "FocusLostBehavior"],
            "options": {**inp_opt, **rt_opt},
            "tasks": [{"name": "claim_mail", "entry": "MaaPetit_ClaimMail", "group": ["routine"]}],
        }
        # 旧配置 FocusLostBehavior="Background"（缺少 InputMode 键）自动迁移为 Auto + Pause
        ov = ob.build_task_pipeline_override(
            fake_iface,
            {"globalOptionValues": {"FocusLostBehavior": {"type": "select", "caseName": "Background"}}},
            "claim_mail",
        )
        self.assertEqual(ov["MaaPetit_InputMode"]["custom_action_param"]["mode"], "auto")
        self.assertEqual(ov["MaaPetit_FocusLost"]["custom_action_param"]["mode"], "pause")

        # 已显式选择 InputMode="Foreground" 且残留旧 FocusLostBehavior="Background"：保留 Foreground，仅清洗 FocusLostBehavior
        ov_fg = ob.build_task_pipeline_override(
            fake_iface,
            {
                "globalOptionValues": {
                    "InputMode": {"type": "select", "caseName": "Foreground"},
                    "FocusLostBehavior": {"type": "select", "caseName": "Background"},
                }
            },
            "claim_mail",
        )
        self.assertEqual(ov_fg["MaaPetit_InputMode"]["custom_action_param"]["mode"], "foreground")
        self.assertEqual(ov_fg["MaaPetit_FocusLost"]["custom_action_param"]["mode"], "pause")

        # 显式 Background 正常展开
        ov_bg = ob.build_task_pipeline_override(
            fake_iface,
            {"globalOptionValues": {"InputMode": {"type": "select", "caseName": "background"}}},
            "claim_mail",
        )
        self.assertEqual(ov_bg["MaaPetit_InputMode"]["custom_action_param"]["mode"], "background")

        # 未知 InputMode 显式拒绝（不静默回退 background）
        with self.assertRaises(ob.BridgeError):
            ob.build_task_pipeline_override(
                fake_iface,
                {"globalOptionValues": {"InputMode": {"type": "select", "caseName": "window_move"}}},
                "claim_mail",
            )


class TestInputModeResolutionAndStrictBackground(unittest.TestCase):
    def test_three_mode_matrix_and_legacy_migration(self):
        cases = [
            # (input_mode, focus_lost, expected_input, expected_focus, bg_mode, strict_bg, returns)
            (None, None, "foreground", "pause", False, False, False),
            ("foreground", "pause", "foreground", "pause", False, False, False),
            ("foreground", "return", "foreground", "return", False, False, True),
            ("auto", "pause", "auto", "pause", True, False, False),
            ("auto", "return", "auto", "return", True, False, True),
            ("background", "pause", "background", "pause", True, True, False),
            # 显式 Background 绝不执行 return 自动切回前台
            ("background", "return", "background", "return", True, True, False),
            # 旧配置迁移：FocusLost=background + 未显式/默认 foreground -> auto + pause
            (None, "background", "auto", "pause", True, False, False),
            ("foreground", "background", "auto", "pause", True, False, False),
            ("background", "background", "background", "pause", True, True, False),
        ]
        for im, fl, exp_im, exp_fl, exp_bg, exp_strict, exp_ret in cases:
            with self.subTest(im=im, fl=fl):
                ctx = _make_context(im, fl, include_input_node=(im is not None))
                self.assertEqual(tc.resolve_input_settings(ctx), (exp_im, exp_fl))
                sess = tc.ForegroundSession(ctx)
                self.assertEqual(sess.input_mode(), exp_im)
                self.assertEqual(sess.focus_lost_mode(), exp_fl)
                self.assertEqual(sess.background_mode(), exp_bg)
                self.assertEqual(sess.strict_background_mode(), exp_strict)
                self.assertEqual(sess._returns_to_game(), exp_ret)

    def test_unknown_input_mode_raises_value_error_never_falls_back(self):
        for bad in ("window_move", "interception", "bg", "invalid", 123, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cc.validate_input_mode(bad)
                ctx = _make_context(bad, "pause")
                with self.assertRaises(ValueError):
                    tc.resolve_input_settings(ctx)
                sess = tc.ForegroundSession(ctx)
                with self.assertRaises(ValueError):
                    sess.input_mode()

    def test_session_logs_input_mode_once_on_bind(self):
        ctx = _make_context("auto", "return")
        logged: list[tuple[str, object]] = []
        with mock.patch.object(tc, "write_message", side_effect=lambda full, disp=None: logged.append((full, disp))):
            with tc.task_session(ctx, task_id=90001) as sess:
                self.assertIsNotNone(sess)
                sess.log_input_mode_once()  # 重复调用不应重复刷日志
        self.assertEqual(logged, [("输入模式：auto（失焦策略：return）", None)])

    def test_strict_background_rejects_unsupported_task_without_refocusing(self):
        # 即使失焦策略设为 return 且游戏在后台，也不得暗中调用 post_key_up(18) 切回前台
        ctx = _make_context("background", "return")
        sess = tc.ForegroundSession(ctx)
        adapter, _, forbidden = _make_bg_adapter(foreground=False)
        sess.register(adapter)
        with mock.patch.object(tc, "write_message"):
            # 1. 不支持后台的任务（allow_background=False）
            with self.assertRaises(NavigationError) as cm1:
                sess.wait(adapter, allow_background=False)
            self.assertIn("后台兼容", str(cm1.exception))
            # 2. 强制前台动作（require_foreground=True）
            with self.assertRaises(NavigationError) as cm2:
                sess.wait(adapter, allow_background=True, require_foreground=True)
            self.assertIn("强制前台", str(cm2.exception))
            # 3. 截图方式要求前台
            fg_cap_adapter, _, _ = _make_bg_adapter(foreground=False, cap_req_fg=True)
            with self.assertRaises(NavigationError) as cm3:
                sess.wait(fg_cap_adapter, allow_background=True)
            self.assertIn("截图方式", str(cm3.exception))
        adapter.controller.post_key_up.assert_not_called()
        self.assertEqual(forbidden, [])
        self.assertGreaterEqual(len(ctx._messages), 3)

        # 4. 支持后台的白名单任务（allow_background=True）在后台非最小化时直接放行
        with mock.patch.object(tc, "write_message"):
            sess.wait(adapter, allow_background=True)
        adapter.controller.post_key_up.assert_not_called()

    def test_pure_background_disables_borrowed_cursor_hook_and_brief_focus(self):
        from daily.runtime import Runtime

        ctx = _make_context("background", "return")
        sess = tc.ForegroundSession(ctx)
        adapter, posts, forbidden = _make_bg_adapter(foreground=False)
        sess.adapter = adapter
        sess.register(adapter)

        def _fail_borrow(*_a, **_kw):
            raise AssertionError("_borrowed_cursor / WH_MOUSE_LL must not be called in pure background mode")

        def _fail_brief_focus(*_a, **_kw):
            raise AssertionError("pulse_key_brief_focus must not be called in strict background mode")

        adapter._borrowed_cursor = _fail_borrow
        adapter.pulse_key_brief_focus = _fail_brief_focus

        with (
            mock.patch.object(tc, "write_message"),
            mock.patch("task_control.active_session", return_value=sess),
            mock.patch("daily.runtime.active_session", return_value=sess),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
        ):
            # click_window_pos / swipe_window_pos / scroll_window_pos 均走纯 PostMessageW
            self.assertTrue(adapter.click_window_pos(640, 360, with_cursor_pos=True, seconds=0.02))
            self.assertTrue(adapter.swipe_window_pos((300, 360), (900, 360), duration_ms=160))
            self.assertTrue(adapter.scroll_window_pos(640, 360, 0, -120))

            # Runtime.press_key(allow_brief_focus=True) 在 strict background 下禁止抢焦，改走纯 click_window_key
            rt = Runtime.__new__(Runtime)
            rt.context = ctx
            rt.allow_background = True
            rt.controller = adapter.controller
            rt.game_keys = adapter.bindings
            rt._input = adapter
            rt.sleep = lambda _s: None
            self.assertTrue(rt.press_key(ord("M"), post_delay=0.0, allow_brief_focus=True))

        msgs = [m for _, m, _, _ in posts]
        self.assertIn(ctrl_mod._WM_LBUTTONDOWN, msgs)
        self.assertIn(ctrl_mod._WM_LBUTTONUP, msgs)
        self.assertIn(ctrl_mod._WM_MOUSEWHEEL, msgs)
        self.assertIn(0x0100, msgs)
        self.assertIn(0x0101, msgs)
        self.assertEqual(forbidden, [])

    def test_auto_mode_also_avoids_borrowed_cursor_on_window_pos(self):
        from daily.runtime import Runtime

        ctx = _make_context("auto", "pause")
        sess = tc.ForegroundSession(ctx)
        adapter, posts, forbidden = _make_bg_adapter(foreground=False)
        sess.adapter = adapter
        adapter._borrowed_cursor = mock.MagicMock(side_effect=AssertionError("must not borrow cursor in auto bg"))
        adapter.pulse_key_brief_focus = mock.MagicMock(
            side_effect=AssertionError("pulse_key_brief_focus must not be called in auto+pause bg")
        )
        with (
            mock.patch.object(tc, "write_message"),
            mock.patch("task_control.active_session", return_value=sess),
            mock.patch("daily.runtime.active_session", return_value=sess),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
        ):
            self.assertTrue(adapter.click_window_pos(400, 300, with_cursor_pos=True, seconds=0.02))
            self.assertTrue(adapter.swipe_window_pos((200, 300), (500, 300), duration_ms=140))
            self.assertTrue(adapter.scroll_window_pos(400, 300, 0, 120))
            # Auto + Pause 下领奖等任务传 allow_brief_focus=True 也不得暗中抢焦（int 与 str 按键均走 click_window_key）
            rt = Runtime.__new__(Runtime)
            rt.context = ctx
            rt.allow_background = True
            rt.controller = adapter.controller
            rt.game_keys = adapter.bindings
            rt._input = adapter
            rt.sleep = lambda _s: None
            self.assertTrue(rt.press_key(27, post_delay=0.0, allow_brief_focus=True))
            self.assertTrue(rt.press_key("F5", post_delay=0.0, allow_brief_focus=True))
        self.assertEqual(forbidden, [])
        self.assertGreater(len(posts), 0)

    def test_pure_background_allows_offscreen_window_and_refreshes_focus_burst(self):
        ctx = _make_context("background", "pause")
        sess = tc.ForegroundSession(ctx)
        adapter, posts, forbidden = _make_bg_adapter(foreground=False)

        # 模拟游戏窗口被半拖出显示器右边缘：客户区右上角 (1222, 40) 映射到屏幕 x=2822 (> 1920)
        def _offscreen_client_to_screen(_hwnd, pt_ptr):
            p = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
            p.x += 1600
            p.y += 50
            return 1

        adapter.user32.ClientToScreen = _offscreen_client_to_screen
        with (
            mock.patch("task_control.active_session", return_value=sess),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
        ):
            # 前台物理点击路径仍严格拦截屏外坐标
            self.assertIsNone(adapter._window_point_coords(1222, 40, require_on_screen=True))
            # 纯后台 PostMessageW 允许屏外客户区坐标，且紧贴按下/滚轮前均补发 WM_ACTIVATE + WM_SETFOCUS burst
            posts.clear()
            self.assertTrue(adapter.click_window_pos(1222, 40, with_cursor_pos=True, seconds=0.02))
            click_msgs = [m for _, m, _, _ in posts]
            down_idx = click_msgs.index(ctrl_mod._WM_LBUTTONDOWN)
            self.assertEqual(click_msgs[down_idx - 2 : down_idx], [ctrl_mod._WM_ACTIVATE, ctrl_mod._WM_SETFOCUS])
            self.assertGreater(down_idx, click_msgs.index(ctrl_mod._WM_MOUSEMOVE))

            posts.clear()
            self.assertTrue(adapter.swipe_window_pos((300, 360), (1222, 40), duration_ms=140))
            swipe_msgs = [m for _, m, _, _ in posts]
            swipe_down_idx = swipe_msgs.index(ctrl_mod._WM_LBUTTONDOWN)
            self.assertEqual(
                swipe_msgs[swipe_down_idx - 2 : swipe_down_idx],
                [ctrl_mod._WM_ACTIVATE, ctrl_mod._WM_SETFOCUS],
            )
            self.assertGreater(swipe_down_idx, swipe_msgs.index(ctrl_mod._WM_MOUSEMOVE))

            posts.clear()
            self.assertTrue(adapter.scroll_window_pos(1222, 40, 0, -120))
            wheel_msgs = [m for _, m, _, _ in posts]
            wheel_idx = wheel_msgs.index(ctrl_mod._WM_MOUSEWHEEL)
            self.assertEqual(wheel_msgs[wheel_idx - 2 : wheel_idx], [ctrl_mod._WM_ACTIVATE, ctrl_mod._WM_SETFOCUS])
            self.assertGreater(wheel_idx, wheel_msgs.index(ctrl_mod._WM_MOUSEMOVE))
        self.assertEqual(forbidden, [])

    def test_foreground_mode_never_enables_background_input(self):
        ctx = _make_context("foreground", "pause")
        sess = tc.ForegroundSession(ctx)
        adapter, _, _ = _make_bg_adapter(foreground=False)
        sess._allow_background = True
        with mock.patch("task_control.active_session", return_value=sess):
            self.assertFalse(sess.background_mode())
            self.assertFalse(adapter.allow_background_input())
            self.assertFalse(adapter._pure_background_messages())


if __name__ == "__main__":
    unittest.main()

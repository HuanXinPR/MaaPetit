"""纯标准库 ctypes Win32 后台输入模式、配置解析与前端/Runtime 路由离线单元测试。"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    from tests._support import ROOT, ensure_paths
except ImportError:
    from _support import ROOT, ensure_paths

ensure_paths()

import client_config as cc
from daily import runtime as daily_rt
from game_keys import Binding
from navigation import bg_input as bg
from navigation.controller import ForegroundInput, relative_camera
from navigation.models import NavigationError
import task_control as tc


def _unwrap_ptr(ptr):
    """兼容 `ctypes.byref(struct)` 返回的 CArgObject，取出底层 `_obj`。"""
    return getattr(ptr, "_obj", ptr)


class _FakeUser32:
    """可控 Win32 `user32` 内存桩，按时间顺序记录所有事件用于验证消息/移窗先后序。"""

    def __init__(self, *, hwnd: int = 12345, client_wh: tuple[int, int] = (1280, 720),
                 win_rect: tuple[int, int, int, int] = (100, 50, 1396, 809),
                 client_origin: tuple[int, int] = (108, 81), cursor: tuple[int, int] = (500, 400),
                 iconic: bool = False, zoomed: bool = False, alive: bool = True, foreground_hwnd: int = 99999) -> None:
        self.hwnd, self.client_wh, self.win_rect, self.client_origin = hwnd, client_wh, win_rect, client_origin
        self.cursor_seq, self.cursor_idx, self.cursor_ok = [cursor], 0, True
        self.iconic, self.zoomed, self.alive, self.foreground_hwnd = iconic, zoomed, alive, foreground_hwnd
        self.map_vk_ex: dict[int, int] = {}
        self.map_vk_basic: dict[int, int] = {}
        self.post_results: list[int] = []
        self.send_results: list[int] = []
        self.swp_results: list[int] = []
        self.last_error_val = 0
        self.events: list[tuple] = []
        self.set_cursor_calls: list[tuple[int, int]] = []
        self.set_fg_calls: list[int] = []
        self.layered_calls: list[tuple] = []

    def IsWindow(self, hwnd: int) -> int: return 1 if (self.alive and hwnd == self.hwnd) else 0
    def IsIconic(self, _hwnd: int) -> int: return 1 if self.iconic else 0
    def IsZoomed(self, _hwnd: int) -> int: return 1 if self.zoomed else 0
    def GetForegroundWindow(self) -> int: return self.foreground_hwnd
    def SetForegroundWindow(self, hwnd: int) -> int: self.set_fg_calls.append(hwnd); return 1
    def SetLayeredWindowAttributes(self, *args) -> int: self.layered_calls.append(args); return 1
    def SetWindowLongW(self, *args) -> int: self.layered_calls.append(args); return 1
    def GetClientRect(self, _hwnd: int, rect_ptr) -> int:
        rc = _unwrap_ptr(rect_ptr); rc.left, rc.top = 0, 0; rc.right, rc.bottom = self.client_wh; return 1
    def GetWindowRect(self, _hwnd: int, rect_ptr) -> int:
        rc = _unwrap_ptr(rect_ptr); rc.left, rc.top, rc.right, rc.bottom = self.win_rect; return 1
    def ClientToScreen(self, _hwnd: int, pt_ptr) -> int:
        pt = _unwrap_ptr(pt_ptr); pt.x = int(pt.x) + self.client_origin[0]; pt.y = int(pt.y) + self.client_origin[1]; return 1
    def GetCursorPos(self, pt_ptr) -> int:
        if not self.cursor_ok: return 0
        cx, cy = self.cursor_seq[min(self.cursor_idx, len(self.cursor_seq) - 1)]
        self.cursor_idx += 1
        pt = _unwrap_ptr(pt_ptr); pt.x, pt.y = cx, cy; return 1
    def SetCursorPos(self, x: int, y: int) -> int:
        self.set_cursor_calls.append((int(x), int(y))); self.events.append(("SetCursorPos", int(x), int(y))); return 1
    def SetWindowPos(self, hwnd: int, after: int, x: int, y: int, cx: int, cy: int, flags: int) -> int:
        self.events.append(("SetWindowPos", hwnd, after, int(x), int(y), int(cx), int(cy), int(flags)))
        return self.swp_results.pop(0) if self.swp_results else 1
    def MapVirtualKeyW(self, vk: int, mode: int) -> int:
        return self.map_vk_ex.get(vk, 0) if mode == 4 else self.map_vk_basic.get(vk, 0)
    def PostMessageW(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        self.events.append(("Post", hwnd, msg, int(wparam), int(lparam)))
        return self.post_results.pop(0) if self.post_results else 1
    def SendMessageTimeoutW(self, hwnd: int, msg: int, wparam: int, lparam: int, flags: int, timeout: int, _res) -> int:
        self.events.append(("Send", hwnd, msg, int(wparam), int(lparam), int(flags), int(timeout)))
        return self.send_results.pop(0) if self.send_results else 1
    def SetThreadDpiAwarenessContext(self, _ctx): return None


def _make_adapter(u32: _FakeUser32, *, stopped_fn=None) -> ForegroundInput:
    """绕过真实 Win32 窗口校验构造 `ForegroundInput` 实例用于纯离线单测。"""
    ad = ForegroundInput.__new__(ForegroundInput)
    ad.controller = SimpleNamespace(info={"type": "win32", "hwnd": u32.hwnd})
    ad.stopped = (lambda: False) if stopped_fn is None else stopped_fn
    ad.ready = lambda: True
    ad.held = set()
    ad.buttons = set()
    ad._bg_left_held = False
    ad._bg_left_lparam = 0
    ad._bg_keys_held = set()
    ad._bg_buttons_held = {}
    ad._bg_cursor_xy = None
    ad.bindings = SimpleNamespace()
    ad.hwnd = u32.hwnd
    ad.capture_requires_foreground = False
    ad.user32 = u32
    ad.kernel32 = SimpleNamespace(GetCurrentThreadId=lambda: 1)
    return ad


class TestBgInputPrimitives(unittest.TestCase):
    """验证 `agent/navigation/bg_input.py` 底层 Win32 消息构造、派发、静默激活与移窗。"""

    def test_make_key_wparam_and_lparam_and_pair(self) -> None:
        # L/R Shift/Ctrl/Alt 归一化为通用虚拟键码
        for vk, exp_vk in ((0xA0, 0x10), (0xA1, 0x10), (0xA2, 0x11), (0xA3, 0x11), (0xA4, 0x12), (0xA5, 0x12), (ord("W"), ord("W"))):
            self.assertEqual(bg.make_key_wparam(vk), exp_vk)
        for vk in (0x12, 0xA4, 0xA5):
            self.assertEqual(bg.key_message_pair(vk), (bg.WM_SYSKEYDOWN, bg.WM_SYSKEYUP))
        self.assertEqual(bg.key_message_pair(ord("E")), (bg.WM_KEYDOWN, bg.WM_KEYUP))

        u32 = _FakeUser32()
        u32.map_vk_ex[ord("W")] = 0x11
        self.assertEqual(bg.make_key_lparam(u32, ord("W")), 1 | (0x11 << 16))
        self.assertEqual(bg.make_key_lparam(u32, ord("W"), key_up=True), 1 | (0x11 << 16) | 0xC0000000)
        self.assertEqual(bg.make_key_lparam(u32, ord("W"), alt_down=True), 1 | (0x11 << 16) | (1 << 29))

        # MapVirtualKeyW(..., 4) 返回 0 时自动回退到 mode=0
        u32.map_vk_ex[0x26] = 0
        u32.map_vk_basic[0x26] = 0x48  # VK_UP 属于 EXTENDED_KEY_VKS
        lp_up = bg.make_key_lparam(u32, 0x26)
        self.assertEqual(lp_up, 1 | (0x48 << 16) | (1 << 24))

        # 0xE0 前缀也能置位 extended bit 24
        u32.map_vk_ex[0x0D] = 0xE01C
        self.assertTrue(bool(bg.make_key_lparam(u32, 0x0D) & (1 << 24)))
        # 验证 EXTENDED_KEY_VKS 覆盖方向键/翻页/导航/右修饰/Win/Apps/Divide/NumLock
        self.assertTrue({0x21, 0x25, 0x28, 0x2E, 0x5B, 0x5D, 0x6F, 0x90, 0xA3, 0xA5}.issubset(bg.EXTENDED_KEY_VKS))

    def test_pack_lparam_point_positive_and_negative(self) -> None:
        self.assertEqual(bg.pack_lparam_point(320, 240), (240 << 16) | 320)
        lp_neg = bg.pack_lparam_point(-120, -45)
        low_x = ctypes.c_short(lp_neg & 0xFFFF).value
        high_y = ctypes.c_short((lp_neg >> 16) & 0xFFFF).value
        self.assertEqual((low_x, high_y), (-120, -45))

    def test_resolve_channel_api_and_dispatch_window_message(self) -> None:
        self.assertEqual(bg.resolve_channel_api("auto", "mouse"), "send")
        self.assertEqual(bg.resolve_channel_api("auto", "activate"), "send")
        self.assertEqual(bg.resolve_channel_api("auto", "key"), "post")
        self.assertEqual(bg.resolve_channel_api("auto", "char"), "post")
        for ch in bg.MESSAGE_CHANNELS:
            self.assertEqual(bg.resolve_channel_api("post", ch), "post")
            self.assertEqual(bg.resolve_channel_api("send", ch), "send")
        with self.assertRaises(ValueError):
            bg.resolve_channel_api("unknown", "mouse")
        with self.assertRaises(ValueError):
            bg.resolve_channel_api("auto", "bogus")

        u32 = _FakeUser32()
        # Post 通道
        self.assertTrue(bg.dispatch_window_message(u32, u32.hwnd, bg.WM_KEYDOWN, 65, 1, api="post"))
        self.assertEqual(u32.events[-1][0], "Post")

        # Send 通道校验 SMTO_ABORTIFHUNG | SMTO_BLOCK (0x0003)
        self.assertTrue(bg.dispatch_window_message(u32, u32.hwnd, bg.WM_LBUTTONDOWN, 1, 0, api="send"))
        self.assertEqual(u32.events[-1][0], "Send")
        self.assertEqual(u32.events[-1][5], bg.SMTO_ABORTIFHUNG | bg.SMTO_BLOCK)

        # 超时 (1460) 返回 False；开启 allow_post_fallback 降级为 PostMessageW
        noop = lambda _e: None
        u32.send_results = [0]
        self.assertFalse(bg.dispatch_window_message(u32, u32.hwnd, bg.WM_LBUTTONDOWN, 1, 0, api="send", get_last_error=lambda: bg.ERROR_TIMEOUT, set_last_error=noop))
        u32.events.clear()
        u32.send_results, u32.post_results = [0], [1]
        self.assertTrue(bg.dispatch_window_message(u32, u32.hwnd, bg.WM_LBUTTONUP, 0, 0, api="send", allow_post_fallback=True, get_last_error=lambda: bg.ERROR_TIMEOUT, set_last_error=noop))
        self.assertEqual([e[0] for e in u32.events], ["Send", "Post"])
        # 真实 Win32 错误 (如 ERROR_ACCESS_DENIED=5) 抛出 NavigationError
        u32.send_results = [0]
        with self.assertRaises(NavigationError):
            bg.dispatch_window_message(u32, u32.hwnd, bg.WM_LBUTTONDOWN, 1, 0, "点击", api="send", get_last_error=lambda: 5, set_last_error=noop)
        u32.post_results = [0]
        with self.assertRaises(NavigationError):
            bg.dispatch_window_message(u32, u32.hwnd, bg.WM_KEYDOWN, 65, 1, "按键", api="post", get_last_error=lambda: 5, set_last_error=noop)

    def test_activate_window_no_zorder_never_steals_focus_or_alpha(self) -> None:
        u32 = _FakeUser32()
        ok = bg.activate_window_no_zorder(u32, u32.hwnd, api="post", with_setfocus=True)
        self.assertTrue(ok)
        self.assertEqual(u32.set_fg_calls, [])
        self.assertEqual(u32.layered_calls, [])
        self.assertEqual([(e[0], e[2], e[3]) for e in u32.events], [
            ("Post", bg.WM_ACTIVATE, bg.WA_ACTIVE),
            ("Post", bg.WM_SETFOCUS, 0),
        ])

    def test_window_under_cursor_math_negative_coords_restore_and_guards(self) -> None:
        # 副屏负坐标：外框 (-1200, 100)，客户区原点 (-1192, 131) -> border=(-8, -31)，光标 (-800, 300)
        u32 = _FakeUser32(
            win_rect=(-1200, 100, 96, 859),
            client_origin=(-1192, 131),
            cursor=(-800, 300),
        )
        u32.cursor_seq = [(-800, 300), (-795, 305)]
        with bg.window_under_cursor(u32, u32.hwnd, 200, 150) as handle:
            self.assertIsNotNone(handle)
            self.assertEqual((handle.cursor_x, handle.cursor_y), (-800, 300))
            self.assertEqual((handle.border_dx, handle.border_dy), (-8, -31))
            moved = handle.move_client_point(250, 180)
            self.assertEqual(moved, (-795, 305))
        swps = [e for e in u32.events if e[0] == "SetWindowPos"]
        self.assertEqual(len(swps), 3)
        # 初次移窗：target = (-800 - 200 - 8, 300 - 150 - 31) = (-1008, 119)
        self.assertEqual((swps[0][3], swps[0][4], swps[0][7]), (-1008, 119, bg.SWP_BG_MOVE_FLAGS))
        # 跟随手抖移窗：target = (-795 - 250 - 8, 305 - 180 - 31) = (-1053, 94)
        self.assertEqual((swps[1][3], swps[1][4], swps[1][7]), (-1053, 94, bg.SWP_BG_MOVE_FLAGS))
        # finally 还原至原位 (-1200, 100)
        self.assertEqual((swps[2][3], swps[2][4], swps[2][7]), (-1200, 100, bg.SWP_BG_MOVE_FLAGS))
        self.assertEqual(u32.set_cursor_calls, [])

        # 异常时 try/finally 必还原，且首次还原失败自动重试一次
        u32_err = _FakeUser32()
        u32_err.swp_results = [1, 0, 1]
        with self.assertRaises(RuntimeError):
            with bg.window_under_cursor(u32_err, u32_err.hwnd, 100, 100) as h2:
                self.assertIsNotNone(h2)
                raise RuntimeError("boom")
        swps_err = [e for e in u32_err.events if e[0] == "SetWindowPos"]
        self.assertEqual(len(swps_err), 3)
        self.assertEqual((swps_err[1][3], swps_err[1][4]), (100, 50))
        self.assertEqual((swps_err[2][3], swps_err[2][4]), (100, 50))

        # 最小化 / 最大化 / 锁屏 GetCursorPos 失败均拒绝移窗
        for kw in ({"iconic": True}, {"zoomed": True}):
            u_bad = _FakeUser32(**kw)
            with bg.window_under_cursor(u_bad, u_bad.hwnd, 10, 10) as hb:
                self.assertIsNone(hb)
            self.assertEqual(u_bad.events, [])

        u_lock = _FakeUser32()
        u_lock.cursor_ok = False
        with bg.window_under_cursor(u_lock, u_lock.hwnd, 10, 10) as hl:
            self.assertIsNone(hl)
        self.assertEqual(u_lock.events, [])

    def test_input_window_text_bmp_surrogate_and_stop(self) -> None:
        u32 = _FakeUser32()
        self.assertTrue(bg.input_window_text(u32, u32.hwnd, ""))
        self.assertEqual(u32.events, [])

        sleeps: list[float] = []
        ok = bg.input_window_text(u32, u32.hwnd, "A星😀", api="post", char_delay_s=0.01, sleep_fn=sleeps.append)
        self.assertTrue(ok)
        units = [e[3] for e in u32.events if e[0] == "Post" and e[2] == bg.WM_CHAR]
        self.assertEqual(units, [ord("A"), ord("星"), 0xD83D, 0xDE00])
        # 高代理项与低代理项之间不插延迟：仅 'A' 后和 '星' 后 sleep
        self.assertEqual(len(sleeps), 2)

        # stopped() 中断
        u32_stop = _FakeUser32()
        count = {"n": 0}

        def _stop():
            count["n"] += 1
            return count["n"] >= 3

        self.assertFalse(bg.input_window_text(u32_stop, u32_stop.hwnd, "ABCD", api="post", char_delay_s=0.0, stopped=_stop))
        self.assertLess(len(u32_stop.events), 4)


class TestForegroundInputRoutingAndCleanup(unittest.TestCase):
    """验证 `ForegroundInput` 三模式路由、后台键鼠原语与 `release()` 防卡键。"""

    def test_click_swipe_scroll_three_modes(self) -> None:
        # 1) bg_window_move: 不调 SetCursorPos，WM_LBUTTONUP 严格先于窗口复位
        u32 = _FakeUser32(cursor=(600, 350))
        ad = _make_adapter(u32)
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            ok_c = ad.click_window_pos(320, 200, seconds=0.02, mode="bg_window_move", message_api="post")
        self.assertTrue(ok_c)
        self.assertEqual(u32.set_cursor_calls, [])
        up_idx = next(i for i, e in enumerate(u32.events) if e[0] == "Post" and e[2] == bg.WM_LBUTTONUP)
        restore_idx = max(i for i, e in enumerate(u32.events) if e[0] == "SetWindowPos")
        self.assertLess(up_idx, restore_idx)

        # bg_window_move 拖拽：同样不调 SetCursorPos，且 WM_LBUTTONUP 先于窗口复位
        u32_sw = _FakeUser32(cursor=(600, 350))
        ad_sw = _make_adapter(u32_sw)
        t_box = {"t": 0.0}

        def _mono():
            t_box["t"] += 0.05
            return t_box["t"]

        with (
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
            mock.patch("navigation.controller.wall_time.monotonic", side_effect=_mono),
        ):
            ok_sw = ad_sw.swipe_window_pos((100, 100), (220, 180), duration_ms=100, mode="bg_window_move", message_api="send")
        self.assertTrue(ok_sw)
        self.assertEqual(u32_sw.set_cursor_calls, [])
        up_sw_idx = next(i for i, e in enumerate(u32_sw.events) if e[0] == "Send" and e[2] == bg.WM_LBUTTONUP)
        rest_sw_idx = max(i for i, e in enumerate(u32_sw.events) if e[0] == "SetWindowPos")
        self.assertLess(up_sw_idx, rest_sw_idx)

        # bg_window_move 滚轮：WM_MOUSEWHEEL 的 lParam 必须为实时光标屏幕坐标 (777, 444)
        u32_sc = _FakeUser32(cursor=(777, 444))
        ad_sc = _make_adapter(u32_sc)
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            ok_sc = ad_sc.scroll_window_pos(300, 200, 0, -120, mode="bg_window_move", message_api="post")
        self.assertTrue(ok_sc)
        wheel_ev = next(e for e in u32_sc.events if e[0] == "Post" and e[2] == bg.WM_MOUSEWHEEL)
        self.assertEqual(wheel_ev[4], bg.pack_lparam_point(777, 444))
        self.assertEqual(u32_sc.set_cursor_calls, [])

        # 2) 旧签名 with_cursor_pos=False 内部纯消息兼容：既不借光标也不移窗；对外 mode="bg_message" 已被移除拒绝
        u32_msg = _FakeUser32()
        ad_msg = _make_adapter(u32_msg)
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            self.assertTrue(ad_msg.click_window_pos(100, 100, seconds=0.02, with_cursor_pos=False))
        self.assertEqual(u32_msg.set_cursor_calls, [])
        self.assertFalse(any(e[0] == "SetWindowPos" for e in u32_msg.events))
        with self.assertRaises(ValueError):
            ad_msg.scroll_window_pos(100, 100, 0, 120, mode="bg_message")

        # 3) bg_cursor：走 _borrowed_cursor
        u32_cur = _FakeUser32()
        ad_cur = _make_adapter(u32_cur)
        borrowed = {"n": 0}

        def _fake_borrow(sx, sy, **_kw):
            borrowed["n"] += 1
            return nullcontext(SimpleNamespace(renew=lambda _ms: None))

        with (
            mock.patch.object(ad_cur, "_window_point_coords", return_value=(bg.pack_lparam_point(50, 60), 158, 141, 50, 60)),
            mock.patch.object(ad_cur, "_borrowed_cursor", side_effect=_fake_borrow),
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
        ):
            self.assertTrue(ad_cur.click_window_pos(50, 60, seconds=0.02, mode="bg_cursor"))
        self.assertEqual(borrowed["n"], 1)

    def test_bg_key_mouse_primitives_and_release_cleanup(self) -> None:
        u32 = _FakeUser32()
        u32.map_vk_ex[0xA2] = 0x1D
        ad = _make_adapter(u32)

        # click_window_key 归一化 VK_LCONTROL -> VK_CONTROL
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            self.assertTrue(ad.click_window_key(0xA2, seconds=0.02, message_api="post"))
        key_downs = [e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_KEYDOWN]
        key_ups = [e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_KEYUP]
        self.assertEqual(key_downs[0][3], 0x11)
        self.assertEqual(key_ups[0][3], 0x11)
        self.assertTrue(bool(key_ups[0][4] & 0xC0000000))

        # bg_key_down + bg_mouse_down (L/R/M) -> release() 全部释放防卡键
        u32.events.clear()
        self.assertTrue(ad.bg_key_down(ord("W"), message_api="post"))
        for btn in (0, 1, 2):
            self.assertTrue(ad.bg_mouse_down(btn, x=100, y=100, message_api="post"))
        self.assertIn(ord("W"), ad._bg_keys_held)
        self.assertEqual(set(ad._bg_buttons_held.keys()), {0, 1, 2})
        self.assertTrue(ad._bg_left_held)

        ad.release()
        self.assertEqual(ad._bg_keys_held, set())
        self.assertEqual(ad._bg_buttons_held, {})
        self.assertFalse(ad._bg_left_held)
        sent_msgs = {e[2] for e in u32.events}
        self.assertTrue({bg.WM_KEYUP, bg.WM_LBUTTONUP, bg.WM_RBUTTONUP, bg.WM_MBUTTONUP}.issubset(sent_msgs))

        # bg_click_mouse 覆盖右键
        u32.events.clear()
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            self.assertTrue(ad.bg_click_mouse(1, seconds=0.02, message_api="post"))
        self.assertIn(bg.WM_RBUTTONDOWN, [e[2] for e in u32.events])
        self.assertIn(bg.WM_RBUTTONUP, [e[2] for e in u32.events])
        self.assertNotIn(1, ad._bg_buttons_held)


class TestConfigSessionAndRuntimeWiring(unittest.TestCase):
    """验证配置校验、旧版兼容、JSON 结构与 `daily.runtime.Runtime` 后台路由。"""

    def test_validate_and_resolve_input_settings(self) -> None:
        self.assertEqual(bg.INPUT_MODES, ("foreground", "bg_cursor", "bg_window_move"))
        self.assertEqual(bg.BACKGROUND_INPUT_MODES, ("bg_cursor", "bg_window_move"))
        for m in bg.INPUT_MODES:
            self.assertEqual(cc.validate_input_mode(f"  {m.upper()} "), m)
        for a in bg.MESSAGE_APIS:
            self.assertEqual(cc.validate_message_api(f" {a.upper()} "), a)
        for bad in ("", "invalid", "bg_message", None, 123):
            with self.assertRaises(ValueError):
                cc.validate_input_mode(bad)
        for bad_api in ("", "invalid", None, 123):
            with self.assertRaises(ValueError):
                cc.validate_message_api(bad_api)

        # 默认回退
        self.assertEqual(cc.resolve_input_settings(None, None), ("foreground", "auto", "pause"))
        # 旧版 FocusLostBehavior=background 兼容映射为 bg_cursor；显式后台模式优先并将残留归约为 pause
        self.assertEqual(cc.resolve_input_settings({"mode": "foreground", "message_api": "post"}, {"mode": "background"}), ("bg_cursor", "post", "background"))
        self.assertEqual(cc.resolve_input_settings({"mode": "bg_window_move", "message_api": "send"}, {"mode": "background"}), ("bg_window_move", "send", "pause"))
        self.assertEqual(cc.resolve_input_settings({"mode": "bg_cursor"}, {"mode": "return"}), ("bg_cursor", "auto", "return"))
        # 非法值（含已移除的 bg_message）拒绝
        for in_p, fl_p in (({"mode": "bg_message"}, {}), ({"message_api": "bogus"}, {}), ({}, {"mode": "bogus"})):
            with self.assertRaises(ValueError):
                cc.resolve_input_settings(in_p, fl_p)

        # ForegroundSession 集成（覆盖 MaaFramework v5 action.param 与旧版 action="Custom" 两种节点结构）
        nodes = {
            "MaaPetit_InputMode": {
                "action": {"type": "Custom", "param": {"custom_action_param": {"mode": "bg_window_move", "message_api": "post"}}}
            },
            "MaaPetit_FocusLost": {"action": "Custom", "custom_action_param": {"mode": "return"}},
        }
        ctx = SimpleNamespace(get_node_data=lambda n: nodes.get(n))
        sess = tc.ForegroundSession(ctx)
        self.assertEqual(sess.input_mode(), "bg_window_move")
        self.assertEqual(sess.message_api(), "post")
        self.assertTrue(sess.background_mode())
        self.assertTrue(sess._returns_to_game())

        # 旧版仅配置 FocusLostBehavior=background 时，ForegroundSession 自动兼容映射为 bg_cursor
        legacy_nodes = {
            "MaaPetit_FocusLost": {"action": "Custom", "custom_action_param": {"mode": "background"}},
        }
        sess_legacy = tc.ForegroundSession(SimpleNamespace(get_node_data=lambda n: legacy_nodes.get(n)))
        self.assertEqual(sess_legacy.input_mode(), "bg_cursor")
        self.assertEqual(sess_legacy.message_api(), "auto")
        self.assertTrue(sess_legacy.background_mode())
        self.assertFalse(sess_legacy._returns_to_game())

    def test_options_pipeline_and_interface_structure(self) -> None:
        iface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertIn("options/Input.json", iface["import"])
        self.assertIn("options/Runtime.json", iface["import"])
        # 保持 Seize 不变，切换 InputMode 无需重连窗口
        self.assertEqual(iface["controller"][0]["win32"]["mouse"], "Seize")
        self.assertEqual(iface["controller"][0]["win32"]["keyboard"], "Seize")

        in_opt = json.loads((ROOT / "options" / "Input.json").read_text(encoding="utf-8"))
        self.assertEqual(in_opt["global_option"], ["InputMode", "BackgroundMessageApi"])
        self.assertEqual(in_opt["setting"][0]["name"], "input_method")
        self.assertTrue(in_opt["setting"][0]["default_expand"])
        mode_cases = {c["name"]: c["pipeline_override"]["MaaPetit_InputMode"]["custom_action_param"]["mode"]
                      for c in in_opt["option"]["InputMode"]["cases"]}
        self.assertEqual(mode_cases, {"Foreground": "foreground", "BackgroundCursor": "bg_cursor", "BackgroundWindowMove": "bg_window_move"})
        api_cases = {c["name"]: c["pipeline_override"]["MaaPetit_InputMode"]["custom_action_param"]["message_api"]
                     for c in in_opt["option"]["BackgroundMessageApi"]["cases"]}
        self.assertEqual(api_cases, {"Auto": "auto", "PostMessage": "post", "SendMessage": "send"})

        pipe = json.loads((ROOT / "resource" / "pipeline" / "input.json").read_text(encoding="utf-8"))
        self.assertEqual(pipe["MaaPetit_InputMode"]["custom_action"], "maapetit.feature_settings")
        self.assertEqual(pipe["MaaPetit_InputMode"]["custom_action_param"], {"mode": "foreground", "message_api": "auto"})

        rt_opt = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        self.assertEqual([c["name"] for c in rt_opt["option"]["FocusLostBehavior"]["cases"]], ["Pause", "Return", "Background"])

    def test_daily_runtime_background_routing_no_focus_steal(self) -> None:
        rt = daily_rt.Runtime.__new__(daily_rt.Runtime)
        rt.allow_background = True
        rt.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        rt.controller = SimpleNamespace()
        rt.game_keys = SimpleNamespace(get=lambda name: Binding("mouse", 1) if name == "sprint" else Binding("key", 0x45))

        calls: list[tuple] = []
        fake_ad = SimpleNamespace(
            foreground=lambda: False,
            capturable=lambda: True,
            click_window_pos=lambda x, y, **kw: calls.append(("click", x, y, kw)) or True,
            click_window_key=lambda vk, **kw: calls.append(("key", vk, kw)) or True,
            pulse_key_brief_focus=lambda vk: calls.append(("brief_focus", vk)) or True,
            bg_click_mouse=lambda btn, **kw: calls.append(("bg_mouse", btn, kw)) or True,
            click_mouse=lambda btn: calls.append(("fg_mouse", btn)) or True,
        )
        rt._input = fake_ad
        fake_sess = SimpleNamespace(
            _allow_background=True,
            background_mode=lambda: True,
            stopped=lambda: False,
            wait=lambda **_kw: None,
        )
        with (
            mock.patch.object(daily_rt, "active_session", return_value=fake_sess),
            mock.patch.object(rt, "sleep", lambda _s: None),
        ):
            self.assertTrue(rt.click(300, 200, post_delay=0.0, hold_alt=True))
            # 后台模式下即使 allow_brief_focus=True 也绝不偷焦调 pulse_key_brief_focus
            self.assertTrue(rt.press_key(0x4D, post_delay=0.0, allow_brief_focus=True))
            self.assertTrue(rt.press_key("interact", post_delay=0.0, allow_brief_focus=True))
            # 鼠标绑定快捷键在后台模式下走 bg_click_mouse 而非强切前台
            self.assertTrue(rt.press_key("sprint", post_delay=0.0))

        self.assertEqual(calls[0], ("click", 300, 200, {"hold_alt": True}))
        self.assertNotIn("with_cursor_pos", calls[0][3])
        self.assertEqual(calls[1][0], "key")
        self.assertEqual(calls[2][0], "key")
        self.assertFalse(any(c[0] == "brief_focus" for c in calls))
        self.assertEqual(calls[3][0], "bg_mouse")
        self.assertEqual(calls[3][1], 1)


class TestFullBackgroundUnblockAndCamera(unittest.TestCase):
    """验证全任务后台解锁、侧键/长按路由、分步 3D 视角位移与业务模块后台适配。"""

    def test_session_background_allowed_and_fg_capture_notify_once(self) -> None:
        notes: list[str] = []
        bg_nodes = {"MaaPetit_InputMode": {"action": "Custom", "custom_action_param": {"mode": "bg_cursor"}}}
        ctx = SimpleNamespace(
            get_node_data=lambda n: bg_nodes.get(n),
            tasker=SimpleNamespace(stopping=False, controller=SimpleNamespace()),
        )
        sess = tc.ForegroundSession(ctx)
        sess.notify = lambda m: notes.append(m)
        # 默认 _allow_background=None 跟随 background_mode()
        self.assertTrue(sess.background_allowed())
        # start_game 等显式禁用后台
        sess._allow_background = False
        self.assertFalse(sess.background_allowed())
        sess._allow_background = None

        # capture_requires_foreground=True 时仅首次 notify 一次
        u32 = _FakeUser32(foreground_hwnd=12345)  # 已在前台避免阻塞循环
        ad = _make_adapter(u32)
        ad.capture_requires_foreground = True
        sess.wait(ad, require_foreground=False, allow_background=False)
        sess.wait(ad, require_foreground=False, allow_background=False)
        self.assertEqual(len(notes), 1)
        self.assertIn("FramePool", notes[0])

        # Runtime(context) 默认 allow_background=True：后台模式启用，前台模式仍为 False
        with mock.patch.object(daily_rt, "active_session", return_value=sess), \
             mock.patch("daily.ui.GameUI", lambda *_a: SimpleNamespace()):
            rt_default = daily_rt.Runtime(ctx)
            self.assertTrue(rt_default.allow_background)
            rt_explicit_off = daily_rt.Runtime(ctx, allow_background=False)
            self.assertFalse(rt_explicit_off.allow_background)
            self.assertIs(sess._allow_background, False)
        fg_sess = tc.ForegroundSession(SimpleNamespace(get_node_data=lambda _n: {}, tasker=ctx.tasker))
        with mock.patch.object(daily_rt, "active_session", return_value=fg_sess), \
             mock.patch("daily.ui.GameUI", lambda *_a: SimpleNamespace()):
            self.assertFalse(daily_rt.Runtime(ctx).allow_background)

    def test_check_down_up_xbuttons_and_release_in_background(self) -> None:
        u32 = _FakeUser32()
        u32.map_vk_ex[0x12] = 0x38
        ad = _make_adapter(u32)
        wait_calls: list[dict] = []
        fake_sess = SimpleNamespace(
            background_allowed=lambda: True,
            input_mode=lambda: "bg_window_move",
            message_api=lambda: "post",
            wait=lambda _ad, **kw: wait_calls.append(kw),
        )
        with (
            mock.patch.object(tc, "active_session", return_value=fake_sess),
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
        ):
            ad.check()
            self.assertEqual(wait_calls[-1], {"require_foreground": False, "allow_background": True})
            ad._down(Binding("key", 0x12))  # Alt 应置位 bit 29
            ad.mouse_down(3)  # XBUTTON1
            self.assertTrue(ad.click_mouse(4, seconds=0.02))  # XBUTTON2 短按
            self.assertIn(0x12, ad._bg_keys_held)
            self.assertIn(3, ad._bg_buttons_held)
            self.assertNotIn(4, ad._bg_buttons_held)
            ad.release()
        self.assertEqual(ad._bg_keys_held, set())
        self.assertEqual(ad._bg_buttons_held, {})
        alt_down = next(e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_SYSKEYDOWN)
        alt_up = next(e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_SYSKEYUP)
        self.assertTrue(bool(alt_down[4] & (1 << 29)))
        self.assertFalse(bool(alt_up[4] & (1 << 29)))  # 释放唯一 Alt 时 bit 29 必须清零
        x_downs = [e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_XBUTTONDOWN]
        self.assertEqual((x_downs[0][3] >> 16, x_downs[0][3] & 0xFFFF), (bg.XBUTTON1, bg.MK_XBUTTON1))
        self.assertEqual((x_downs[1][3] >> 16, x_downs[1][3] & 0xFFFF), (bg.XBUTTON2, bg.MK_XBUTTON1 | bg.MK_XBUTTON2))

        # click_window_key(Alt) 释放清零 bit 29；双 Alt 同按仅先释放一方时保留 bit 29
        u32.events.clear()
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            self.assertTrue(ad.click_window_key(0x12, seconds=0.02, message_api="post"))
        clk_dn = next(e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_SYSKEYDOWN)
        clk_up = next(e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_SYSKEYUP)
        self.assertTrue(bool(clk_dn[4] & (1 << 29)))
        self.assertFalse(bool(clk_up[4] & (1 << 29)))
        u32.events.clear()
        ad.bg_key_down(0xA4, message_api="post")
        ad.bg_key_down(0xA5, message_api="post")
        ad.bg_key_up(0xA4, message_api="post")
        ad.bg_key_up(0xA5, message_api="post")
        sys_ups = [e for e in u32.events if e[0] == "Post" and e[2] == bg.WM_SYSKEYUP]
        self.assertEqual([bool(e[4] & (1 << 29)) for e in sys_ups], [True, False])

    def test_plan_camera_steps_bg_mouse_delta_and_relative_camera(self) -> None:
        self.assertEqual(bg.plan_camera_steps(0, 0), [])
        steps = bg.plan_camera_steps(95, -41, max_step=28)
        self.assertEqual((sum(s[0] for s in steps), sum(s[1] for s in steps)), (95, -41))
        self.assertTrue(all(abs(sx) <= 28 and abs(sy) <= 28 for sx, sy in steps))

        # 1) bg_window_move：按住左键带 MK_LBUTTON、逼近右边缘触发回中、不调 SetCursorPos、finally 还原
        u32_wm = _FakeUser32(client_wh=(200, 120), cursor=(500, 400))
        ad_wm = _make_adapter(u32_wm)
        ad_wm._bg_left_held = True
        ad_wm._bg_cursor_xy = (170, 60)
        with mock.patch("navigation.controller.wall_time.sleep", lambda _s: None):
            self.assertTrue(ad_wm.bg_mouse_delta(60, 0, mode="bg_window_move", message_api="post"))
        self.assertEqual(u32_wm.set_cursor_calls, [])
        mm_ev = [e for e in u32_wm.events if e[0] == "Post" and e[2] == bg.WM_MOUSEMOVE]
        self.assertTrue(all(e[3] == bg.MK_LBUTTON for e in mm_ev))
        self.assertIn(bg.pack_lparam_point(100, 60), [e[4] for e in mm_ev])  # 触发过中心回正
        swps = [e for e in u32_wm.events if e[0] == "SetWindowPos"]
        self.assertEqual((swps[-1][3], swps[-1][4]), (100, 50))  # 必还原原位

        # 2) bg_cursor + relative_camera：复用 session.inputs 中的 adapter 且仅首次 notify 提示
        u32_c = _FakeUser32(client_wh=(200, 120))
        ad_c = _make_adapter(u32_c)
        ctrl = ad_c.controller
        notes: list[str] = []
        sess = SimpleNamespace(
            adapter=None, inputs={ad_c}, _bg_cam_warned=False,
            background_allowed=lambda: True, input_mode=lambda: "bg_cursor", message_api=lambda: "post",
            stopped=lambda: False, wait=lambda *_a, **_kw: None, notify=notes.append,
        )
        with (
            mock.patch.object(tc, "active_session", return_value=sess),
            mock.patch.object(ad_c, "_screen_point_clickable", return_value=True),
            mock.patch.object(ad_c, "_borrowed_cursor", lambda *_a, **_kw: nullcontext(SimpleNamespace(renew=lambda _m: None))),
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
        ):
            self.assertTrue(relative_camera(ctrl, 40, -10))
            self.assertTrue(relative_camera(ctrl, -20, 5))
        self.assertEqual(len(notes), 1)
        self.assertGreaterEqual(len(u32_c.set_cursor_calls), 2)

    def test_business_helpers_background_routing(self) -> None:
        from fishing_vision import set_left_hold
        from navigation.beacon_nav import BeaconNavigator
        from daily.exploration import Exploration

        # set_left_hold 自动识别 allow_background_input()
        bg_calls: list[str] = []
        ad_f = SimpleNamespace(
            buttons=set(), foreground=lambda: False, capturable=lambda: True,
            allow_background_input=lambda: True,
            bg_left_down=lambda: bg_calls.append("down") or True,
            bg_left_up=lambda: bg_calls.append("up") or True,
        )
        self.assertTrue(set_left_hold(ad_f, True))
        self.assertTrue(set_left_hold(ad_f, False))
        self.assertEqual(bg_calls, ["down", "up"])

        # beacon_nav._tap_key 后台走 click_window_key
        nav = BeaconNavigator.__new__(BeaconNavigator)
        nav.runtime = SimpleNamespace(stopped=False, controller=SimpleNamespace())
        tapped: list[int] = []
        ad_n = SimpleNamespace(
            allow_background_input=lambda: True, capturable=lambda: True, foreground=lambda: False,
            click_window_key=lambda vk, **_kw: tapped.append(vk) or True,
        )
        nav._tap_key(ad_n, 0x20, hold_s=0.04)
        self.assertEqual(tapped, [0x20])

        # exploration 后台门控与路由（前台模式失焦仍拒判）
        exp = Exploration.__new__(Exploration)
        exp.controller = SimpleNamespace()
        exp.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        exp.game_keys = SimpleNamespace(get=lambda _k: Binding("key", 0x46))
        exp._assist_pause = lambda _s: True
        ev: list[tuple] = []
        ad_e = SimpleNamespace(
            foreground=lambda: False, capturable=lambda: True, allow_background_input=lambda: True,
            click_window_pos=lambda x, y, *_a, **_kw: ev.append(("click", x, y)) or True,
            swipe_window_pos=lambda b, e, **_kw: ev.append(("swipe", b, e)) or True,
            scroll_window_pos=lambda x, y, dx, dy, **_kw: ev.append(("scroll", x, y, dy)) or True,
            click_window_key=lambda vk, *_a, **_kw: ev.append(("key", vk)) or True,
        )
        with mock.patch.object(daily_rt, "active_session", return_value=None):
            self.assertTrue(exp._input_ready(ad_e))
            self.assertTrue(exp._assist_click(ad_e, 10, 20, post_delay=0.0))
            self.assertTrue(exp._assist_swipe(ad_e, 1, 2, 3, 4, post_delay=0.0))
            self.assertTrue(exp._assist_scroll(ad_e, 5, 6, dy=-120, post_delay=0.0))
            self.assertTrue(exp._trigger_pickup(ad_e, False))
            ad_fg_only = SimpleNamespace(foreground=lambda: False, capturable=lambda: True, allow_background_input=lambda: False)
            self.assertFalse(exp._input_ready(ad_fg_only))
            self.assertFalse(exp._trigger_pickup(ad_fg_only, False))
        self.assertEqual([x[0] for x in ev], ["click", "swipe", "scroll", "key"])

    def test_exploration_loop_background_capture_and_intervals(self) -> None:
        """回归 #74：仅开启 pickup/footprints 且失焦时，后台模式照常截图并保持正常轮询间隔，前台模式仍跳过。"""
        from daily import exploration as exp_mod

        def _run_one_cycle(allow_bg: bool):
            exp = exp_mod.Exploration.__new__(exp_mod.Exploration)
            exp.controller = SimpleNamespace()
            exp.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False), get_node_data=lambda _n: {})
            exp.game_keys = SimpleNamespace(get=lambda _k: Binding("key", 0x46))
            exp._detector = SimpleNamespace(ready=False, detect=lambda _f: None)
            exp._food_vision = exp._fishing_vision = exp._rhythm_vision = exp._cooking_vision = exp._tongs_vision = exp._bug_vision = None
            exp._pickup = SimpleNamespace(ready=True, blacklist=(), extra_whitelist=(), configure_filter=lambda **_kw: None, detect=lambda _f, **_kw: None)
            exp._feature_enabled = lambda node, _d=False: node in {"MaaPetit_Assist_Pickup", "MaaPetit_Assist_Footprints"}
            exp._pickup_filter_config, exp._choice_mode = (lambda: ((), ())), (lambda: "pause")
            exp._choice_blacklist_config, exp._load_tool_tab_template = (lambda: (False, (), ())), (lambda: None)
            exp._is_tab_hud_visible, exp.log = (lambda _f: True), (lambda *_a, **_kw: None)
            captures: list[int] = []
            exp._capture_assist, exp._assist_pause = (lambda: captures.append(1) or object()), (lambda _s: False)
            ad = SimpleNamespace(window_alive=lambda: True, minimized=lambda: False, foreground=lambda: False, capturable=lambda: True, capture_requires_foreground=False, allow_background_input=lambda: allow_bg, release=lambda: None)
            exp._foreground_input = lambda: ad
            scheds: list = []
            orig_sched = exp_mod.PeriodicSchedule
            tick = {"n": 0}
            def _mono() -> float:
                tick["n"] += 1
                return 100.0 if tick["n"] <= 2 else 105.0
            fake_claim = SimpleNamespace(CollectionAssistVision=lambda: SimpleNamespace(ready=True, scan_gift_badges=lambda _f: []))
            with (
                mock.patch.object(exp_mod, "active_session", return_value=None),
                mock.patch.object(daily_rt, "active_session", return_value=None),
                mock.patch.object(exp_mod, "PeriodicSchedule", side_effect=lambda *a, **kw: scheds.append(orig_sched(*a, **kw)) or scheds[-1]),
                mock.patch.object(exp_mod.wall_time, "monotonic", side_effect=_mono),
                mock.patch.dict(sys.modules, {"claim_assist": fake_claim}),
            ):
                self.assertTrue(exp.run_assist())
            return exp, captures, scheds[0]

        exp_bg, cap_bg, sch_bg = _run_one_cycle(True)
        self.assertEqual(len(cap_bg), 1)
        self.assertEqual(sch_bg.intervals["pickup"], exp_bg.PICKUP_INTERVAL)
        self.assertEqual(sch_bg.intervals["footprints"], exp_bg.FOOTPRINTS_INTERVAL)
        _, cap_fg, sch_fg = _run_one_cycle(False)
        self.assertEqual(cap_fg, [])
        self.assertEqual((sch_fg.intervals["pickup"], sch_fg.intervals["footprints"]), (1.00, 1.00))

    def test_rod_wheel_bg_releases_key_before_window_restore(self) -> None:
        """回归 #74：后台工具轮盘切竿必须在 SetWindowPos 还原窗口及归还光标前先发 bg_key_up(tool_vk)。"""
        import fishing_vision as fv
        u32 = _FakeUser32(cursor=(500, 400))
        ad = _make_adapter(u32)
        fake_sess = SimpleNamespace(
            adapter=ad, inputs={ad}, _bg_cam_warned=True, background_allowed=lambda: True,
            input_mode=lambda: "bg_window_move", message_api=lambda: "post",
            stopped=lambda: False, wait=lambda *_a, **_kw: None, notify=lambda _m: None,
        )
        frames = iter(["wheel", "sel1", "sel2", "after"])
        rt = SimpleNamespace(
            stopped=False, controller=ad.controller, game_keys=SimpleNamespace(get=lambda _k: Binding("key", 0x09)),
            capture=lambda: next(frames), find_text=lambda *_a, **_kw: None,
            sleep=lambda _s: None, log=lambda *_a, **_kw: None,
        )
        vis = SimpleNamespace(
            rod_action_ready=True, tool_tab_ready=False, is_fishing_rod_equipped=lambda f: f == "after",
            is_fishing_rod_active=lambda _f: False, find_wheel_rod_slot=lambda _f: (820, 420),
            is_wheel_slot_highlighted=lambda _f, _xy: False,
        )
        with (
            mock.patch.object(tc, "active_session", return_value=fake_sess),
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
        ):
            self.assertTrue(fv.ensure_fishing_rod_equipped(rt, ad, vis, frame="init", max_attempts=1))
        self.assertEqual(u32.set_cursor_calls, [])
        tab_up_idx = next(i for i, e in enumerate(u32.events) if e[0] == "Post" and e[2] == bg.WM_KEYUP and e[3] == 0x09)
        restore_idx = max(i for i, e in enumerate(u32.events) if e[0] == "SetWindowPos" and (e[3], e[4]) == (100, 50))
        shift_idx = max(i for i in range(tab_up_idx) if u32.events[i][0] == "SetWindowPos" and (u32.events[i][3], u32.events[i][4]) != (100, 50))
        self.assertLess(shift_idx, tab_up_idx)
        self.assertLess(tab_up_idx, restore_idx)
        between = u32.events[shift_idx + 1 : tab_up_idx]
        self.assertFalse(any(e[0] == "SetWindowPos" and (e[3], e[4]) == (100, 50) for e in between))
        self.assertTrue(any(e[0] == "Post" and e[2] == bg.WM_MOUSEMOVE and e[4] == bg.pack_lparam_point(820, 420) for e in between))

        # bg_cursor 同样在归还 OS 光标前完成 bg_key_up(0x09)
        order: list[str] = []
        u32_c = _FakeUser32()
        ad_c = _make_adapter(u32_c)
        orig_up = ad_c.bg_key_up
        @contextmanager
        def _trace_borrow(*_a, **_kw):
            order.append("borrow_enter")
            try: yield SimpleNamespace(renew=lambda _m: None)
            finally: order.append("borrow_exit")
        sess_c = SimpleNamespace(**{**fake_sess.__dict__, "adapter": ad_c, "inputs": {ad_c}, "input_mode": lambda: "bg_cursor"})
        frames_c = iter(["wheel", "sel1", "sel2", "after"])
        rt_c = SimpleNamespace(**{**rt.__dict__, "controller": ad_c.controller, "capture": lambda: next(frames_c)})
        with (
            mock.patch.object(tc, "active_session", return_value=sess_c),
            mock.patch.object(ad_c, "_window_point_coords", return_value=(bg.pack_lparam_point(820, 420), 928, 501, 820, 420)),
            mock.patch.object(ad_c, "_screen_point_clickable", return_value=True),
            mock.patch.object(ad_c, "_borrowed_cursor", side_effect=_trace_borrow),
            mock.patch.object(ad_c, "bg_key_up", side_effect=lambda vk, **kw: order.append(f"keyup:{vk}") or orig_up(vk, **kw)),
            mock.patch("navigation.controller.wall_time.sleep", lambda _s: None),
        ):
            self.assertTrue(fv.ensure_fishing_rod_equipped(rt_c, ad_c, vis, frame="init", max_attempts=1))
        self.assertEqual(order[-3:], ["borrow_enter", "keyup:9", "borrow_exit"])


if __name__ == "__main__":
    unittest.main()

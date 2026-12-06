from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import logging
import math
import os
import re
import time as wall_time
from task_control import task_time as time

from .models import GameWindowClosed, NavigationError
from game_keys import Binding, GameKeys, MACRO_KEYS

_LOGGER = logging.getLogger(__name__)


MAX_CAMERA_PIXELS = 8192
CAMERA_MAX_STEP_PX = 48
CAMERA_MAX_SUBSTEPS = 10
CAMERA_STEP_INTERVAL_S = 0.008
_WM_ACTIVATE = 0x0006
_WM_SETFOCUS = 0x0007
_WA_ACTIVE = 1
_WM_CHAR = 0x0102
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_RBUTTONDOWN = 0x0204
_WM_RBUTTONUP = 0x0205
_WM_MBUTTONDOWN = 0x0207
_WM_MBUTTONUP = 0x0208
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSEHWHEEL = 0x020E
_MK_LBUTTON = 0x0001
_MK_RBUTTON = 0x0002
_MK_MBUTTON = 0x0010
_BG_KEY_REPEAT_INTERVAL_S = 0.12
# Win32 / Unity 6+ 规范：WM_KEYDOWN/UP 的 wParam 使用通用修饰键码，左右区分保留在 lParam 扫描码与扩展位。
_WM_KEY_WPARAM_MAP = {
    0xA0: 0x10,  # VK_LSHIFT -> VK_SHIFT
    0xA1: 0x10,  # VK_RSHIFT -> VK_SHIFT
    0xA2: 0x11,  # VK_LCONTROL -> VK_CONTROL
    0xA3: 0x11,  # VK_RCONTROL -> VK_CONTROL
    0xA4: 0x12,  # VK_LMENU -> VK_MENU
    0xA5: 0x12,  # VK_RMENU -> VK_MENU
}
_SMTO_NORMAL = 0x0000
_ERROR_TIMEOUT = 1460
_WINDOW_SEND_TIMEOUT_MS = 2000
_MONITOR_DEFAULTTONEAREST = 2


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class MouseEvent(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class InputPayload(ctypes.Union):
    # Windows x64 INPUT's largest member is MOUSEINPUT (32 bytes).
    _fields_ = [("mouse", MouseEvent), ("alignment", ctypes.c_byte*32)]


class MouseInput(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("payload", InputPayload)]


def send_mouse(user32, flags, *, dx=0, dy=0, data=0):
    event = MouseInput(type=0, payload=InputPayload(mouse=MouseEvent(
        dx=dx, dy=dy, mouseData=data, dwFlags=flags)))
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(MouseInput), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    return user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) == 1


class ForegroundInput:
    """Bounded Maa key pulses. Stop/focus loss always releases held keys."""
    def __init__(self, controller, stopped, ready=lambda: True, bindings=None):
        self.controller = controller
        self.stopped = stopped
        self.ready = ready
        self.held = set()
        self.buttons = set()
        self._bg_left_held = False
        self._bg_left_lparam = 0
        self._bg_held_keys: set[int] = set()
        self._bg_held_buttons: set[int] = set()
        self._bg_cursor_xy: tuple[int, int] | None = None
        self._bg_cam_warned: bool = False
        self.bindings = bindings or GameKeys()
        if os.name != "nt":
            raise NavigationError("前台导航仅支持 Windows 游戏窗口。")
        # Controller.info is forwarded by MaaAgentServer; Toolkit enumeration
        # is not. Bind to the client's actual HWND, never an independently found
        # window or the current foreground window.
        try:
            info = controller.info
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
            raise NavigationError("无法读取当前连接的游戏窗口，请重新连接后再试。") from error
        hwnd = info.get("hwnd") if isinstance(info, dict) else None
        if (not isinstance(info, dict) or info.get("type") != "win32" or type(hwnd) is not int
                or not 0 < hwnd < 2**(ctypes.sizeof(ctypes.c_void_p)*8)):
            raise NavigationError("当前连接没有有效的 Windows 游戏窗口，导航已停止。")
        self.hwnd = hwnd
        from maa.define import MaaWin32ScreencapMethodEnum
        capture_method = info.get("screencap_method", 0)
        screen_methods = int(MaaWin32ScreencapMethodEnum.Foreground
                             | MaaWin32ScreencapMethodEnum.DXGI_DesktopDup)
        self.capture_requires_foreground = bool(type(capture_method) is int
                                                and capture_method & screen_methods)
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.GetCurrentThreadId.argtypes = []
        self.kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        self.user32.GetForegroundWindow.argtypes = []
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        self.user32.SetForegroundWindow.restype = wintypes.BOOL
        self.user32.BringWindowToTop.argtypes = [wintypes.HWND]
        self.user32.BringWindowToTop.restype = wintypes.BOOL
        self.user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self.user32.ShowWindow.restype = wintypes.BOOL
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        self.user32.AttachThreadInput.restype = wintypes.BOOL
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.IsWindow.argtypes = [wintypes.HWND]
        self.user32.IsWindow.restype = wintypes.BOOL
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.IsIconic.restype = wintypes.BOOL
        self.user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        self.user32.MapVirtualKeyW.restype = wintypes.UINT
        self.user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.user32.PostMessageW.restype = wintypes.BOOL
        self.user32.SendMessageTimeoutW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.user32.SendMessageTimeoutW.restype = ctypes.c_size_t
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClientRect.restype = wintypes.BOOL
        self.user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user32.ClientToScreen.restype = wintypes.BOOL
        self.user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.user32.SetCursorPos.restype = wintypes.BOOL
        self.user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        self.user32.MonitorFromWindow.restype = wintypes.HMONITOR
        self.user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
        self.user32.GetMonitorInfoW.restype = wintypes.BOOL
        try:
            self.user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
            self.user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
        except Exception:
            pass
        self.user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self.user32.GetWindowTextLengthW.restype = ctypes.c_int
        self.user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetWindowTextW.restype = ctypes.c_int
        self.user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetClassNameW.restype = ctypes.c_int
        if not self.user32.IsWindow(self.hwnd):
            raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
        class_name = ctypes.create_unicode_buffer(257)
        if (not self.user32.GetClassNameW(self.hwnd, class_name, len(class_name))
                or class_name.value not in {"UnityWndClass", "UnrealWindow"}):
            raise NavigationError("当前连接的窗口不是游戏客户端，请重新连接星布谷地。")
        length = self.user32.GetWindowTextLengthW(self.hwnd)
        if not 0 < length <= 256:
            raise NavigationError("无法确认连接窗口的标题，导航已停止。")
        title = ctypes.create_unicode_buffer(length+1)
        if (not self.user32.GetWindowTextW(self.hwnd, title, len(title))
                or not re.fullmatch(r"\s*(Petit\s*Planet|星布谷地)\s*", title.value)):
            raise NavigationError("当前连接的窗口不是星布谷地，导航已停止，请检查连接对象。")
        from task_control import active_session
        session = active_session()
        if session is not None:
            session.register(self)

    def window_alive(self):
        return bool(self.user32.IsWindow(self.hwnd))

    def minimized(self):
        return bool(self.user32.IsIconic(self.hwnd))

    def foreground(self):
        return bool(self.user32.IsWindow(self.hwnd) and self.user32.GetForegroundWindow() == self.hwnd)

    def allow_background_input(self) -> bool:
        """是否允许对非前台且未最小化的游戏窗口投递标准 Win32 `PostMessageW` 后台输入。"""
        from task_control import active_session
        session = active_session()
        return bool(
            session is not None
            and getattr(session, "_allow_background", False)
            and session.background_mode()
            and (not self.foreground())
            and self.capturable()
        )

    def check(self):
        if self.stopped():
            raise NavigationError("已停止导航。")
        from task_control import active_session
        session = active_session()
        if session is not None:
            if (
                getattr(session, "_allow_background", False)
                and session.background_mode()
                and not self.capture_requires_foreground
            ):
                # 后台模式：未最小化直接放行不抢焦点；最小化则安全暂停等恢复。
                session.wait(self, allow_background=True)
                if self.foreground():
                    if self._bg_held_keys or self._bg_held_buttons or self._bg_left_held:
                        self._release_bg_inputs()
                elif self.held or self.buttons:
                    # 前台按住期间用户切窗失焦：立即释放 OS 级 held/buttons，防止 W 粘滞输入到新焦点窗口。
                    for key in list(self.held):
                        self.release_key(key)
                    for button in list(self.buttons):
                        self.release_mouse(button)
                return
            session.wait(self, require_foreground=True)
        elif not self.foreground():
            self.release()
            while not self.foreground():
                if self.stopped():
                    raise NavigationError("任务已停止。")
                if not self.user32.IsWindow(self.hwnd):
                    raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
                time.sleep(.05)

    def capturable(self):
        return bool(
            self.user32.IsWindow(self.hwnd)
            and not self.user32.IsIconic(self.hwnd)
            and (not self.capture_requires_foreground or self.foreground())
        )

    @contextmanager
    def _per_monitor_dpi(self):
        prev = None
        try:
            prev = self.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            prev = None
        try:
            yield
        finally:
            if prev:
                try:
                    self.user32.SetThreadDpiAwarenessContext(prev)
                except Exception:
                    pass

    def _clickable_screen_bounds(
        self,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Compute physical screen bounds inside client area and away from taskbar/offscreen edges."""
        with self._per_monitor_dpi():
            if not self.user32.IsWindow(self.hwnd):
                return None
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return None
            cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if cw <= 0 or ch <= 0:
                return None
            origin = wintypes.POINT(0, 0)
            if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
                return None
            c_left, c_top = int(origin.x), int(origin.y)
            c_right, c_bottom = c_left + cw, c_top + ch
            hmon = self.user32.MonitorFromWindow(self.hwnd, _MONITOR_DEFAULTTONEAREST)
            if not hmon:
                return None
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if not self.user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                return None
            mon, work = mi.rcMonitor, mi.rcWork
            left = max(c_left, int(mon.left))
            top = max(c_top, int(mon.top))
            right = min(c_right, int(mon.right))
            bottom = min(c_bottom, int(mon.bottom))
            if left >= right or top >= bottom:
                return None
            if not check_work_area:
                return left, top, right, bottom
            mon_w = int(mon.right - mon.left)
            mon_h = int(mon.bottom - mon.top)
            is_oversized = ch > mon_h + 2 or cw > mon_w + 2
            is_fullscreen_fg = (
                not is_oversized
                and c_left <= int(mon.left)
                and c_top <= int(mon.top)
                and c_right >= int(mon.right)
                and c_bottom >= int(mon.bottom)
                and int(self.user32.GetForegroundWindow() or 0) == int(self.hwnd)
            )
            if is_fullscreen_fg:
                return left, top, right, bottom
            pad = max(0, int(margin_px))
            s_left = int(work.left) + pad if work.left > mon.left else int(work.left)
            s_top = int(work.top) + pad if work.top > mon.top else int(work.top)
            s_right = int(work.right) - pad if work.right < mon.right else int(work.right)
            s_bottom = int(work.bottom) - pad if work.bottom < mon.bottom else int(work.bottom)
            left = max(left, s_left)
            top = max(top, s_top)
            right = min(right, s_right)
            bottom = min(bottom, s_bottom)
            if left >= right or top >= bottom:
                return None
            return left, top, right, bottom

    def _screen_point_clickable(
        self,
        screen_x: int,
        screen_y: int,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> bool:
        bounds = self._clickable_screen_bounds(
            margin_px=margin_px,
            check_work_area=check_work_area,
        )
        if bounds is None:
            return False
        left, top, right, bottom = bounds
        return left <= screen_x < right and top <= screen_y < bottom

    @contextmanager
    def _borrowed_cursor(self, screen_x: int, screen_y: int, *, enabled: bool = True, lease_ms: int = 450):
        from mouse_guard import guarded_borrowed_cursor

        clip_rect = (
            self._clickable_screen_bounds(margin_px=2, check_work_area=True)
            if enabled
            else None
        )
        with guarded_borrowed_cursor(
            screen_x,
            screen_y,
            enabled=enabled,
            clickable_check=lambda sx, sy: self._screen_point_clickable(
                sx, sy, margin_px=2, check_work_area=True
            ),
            per_monitor_dpi=self._per_monitor_dpi,
            stopped=self.stopped,
            ready=self.capturable,
            lease_ms=lease_ms,
            clip_rect=clip_rect,
        ) as lease:
            yield lease

    def _send_window_message(
        self,
        msg: int,
        wparam: int,
        lparam: int,
        error_label: str,
        *,
        allow_post_fallback: bool = False,
        ignore_stop: bool = False,
    ) -> bool:
        if not self.hwnd or not self.user32.IsWindow(self.hwnd):
            return False
        if not ignore_stop and self.stopped():
            return False
        result = ctypes.c_size_t(0)
        ctypes.set_last_error(0)
        ok = self.user32.SendMessageTimeoutW(
            self.hwnd,
            msg,
            wparam,
            lparam,
            _SMTO_NORMAL,
            _WINDOW_SEND_TIMEOUT_MS,
            ctypes.byref(result),
        )
        if ok:
            return True
        err = ctypes.get_last_error()
        if allow_post_fallback and err in (0, _ERROR_TIMEOUT) and self.user32.IsWindow(self.hwnd):
            ctypes.set_last_error(0)
            if self.user32.PostMessageW(self.hwnd, msg, wparam, lparam):
                return True
            err = ctypes.get_last_error() or err
        if self.stopped() or not self.user32.IsWindow(self.hwnd):
            return False
        if err in (0, _ERROR_TIMEOUT):
            return False
        raise NavigationError(f"无法向游戏窗口发送{error_label}（错误 {err}）。")

    def _wake_background_window(self, pause=None) -> bool:
        """Notify an unfocused Unity window via WM_ACTIVATE + WM_SETFOCUS without stealing OS focus."""
        if not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if not self.foreground():
            if not self._send_window_message(_WM_ACTIVATE, _WA_ACTIVE, 0, "后台激活通知", allow_post_fallback=True):
                return False
            self._send_window_message(_WM_SETFOCUS, 0, 0, "后台焦点通知", allow_post_fallback=True)
            if pause is not None:
                pause(0.015)
            else:
                wall_time.sleep(0.015)
        return not self.stopped()

    def _window_point_coords(
        self,
        x,
        y,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        check_work_area: bool = True,
        require_on_screen: bool = True,
    ):
        if (type(x) not in (int, float) or type(y) not in (int, float)
                or not (x == x and y == y) or not self.user32.IsWindow(self.hwnd)):
            return None
        with self._per_monitor_dpi():
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return None
            width, height = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if width <= 0 or height <= 0:
                return None
            ref_w, ref_h = ref_size
            cx = max(0, min(width - 1, int(round(float(x) * width / ref_w))))
            cy = max(0, min(height - 1, int(round(float(y) * height / ref_h))))
            pt = wintypes.POINT(cx, cy)
            if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
                return None
            sx, sy = int(pt.x), int(pt.y)
            if require_on_screen and not self._screen_point_clickable(
                sx, sy, margin_px=2, check_work_area=check_work_area
            ):
                return None
            lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
            return lparam, sx, sy, cx, cy

    def _activate_window(self, target_hwnd: int) -> bool:
        """Reliably switch OS foreground focus to target_hwnd using AttachThreadInput fallback."""
        if (
            not target_hwnd
            or not self.user32.IsWindow(target_hwnd)
            or not self.user32.IsWindowVisible(target_hwnd)
        ):
            return False
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        if self.user32.SetForegroundWindow(target_hwnd):
            if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
                return True
        cur_tid = int(self.kernel32.GetCurrentThreadId())
        fg_hwnd = int(self.user32.GetForegroundWindow() or 0)
        fg_tid = int(self.user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(self.user32.GetWindowThreadProcessId(target_hwnd, None))
        attached: list[int] = []
        try:
            for tid in dict.fromkeys((fg_tid, target_tid)):
                if tid and tid != cur_tid and self.user32.AttachThreadInput(cur_tid, tid, True):
                    attached.append(tid)
            if self.user32.IsIconic(target_hwnd):
                self.user32.ShowWindow(target_hwnd, 9)
            self.user32.BringWindowToTop(target_hwnd)
            self.user32.SetForegroundWindow(target_hwnd)
        finally:
            for tid in reversed(attached):
                self.user32.AttachThreadInput(cur_tid, tid, False)
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        # Final fallback: lone Alt key-up unlocks Windows foreground lock without opening menus.
        self.user32.keybd_event(18, 0, 0x0002, 0)
        self.user32.BringWindowToTop(target_hwnd)
        self.user32.SetForegroundWindow(target_hwnd)
        return int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd)

    def pulse_key_brief_focus(self, key: int) -> bool:
        """Wait for a natural keyboard/mouse pause, briefly focus (~0.3s) to send a 3D hotkey, then restore focus."""
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)

        from mouse_guard import yield_for_user_idle
        if not yield_for_user_idle(
            stopped=self.stopped,
            ready=self.capturable,
            game_foreground=self.foreground,
        ):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)

        prev_hwnd = int(self.user32.GetForegroundWindow() or 0)
        succeeded = False
        try:
            if not self._activate_window(self.hwnd):
                self.controller.post_key_up(18).wait()
            deadline = wall_time.monotonic() + 0.32
            while not self.foreground() and wall_time.monotonic() < deadline:
                if self.stopped():
                    return False
                wall_time.sleep(0.015)
            if self.foreground() and not self.stopped():
                # Give Unity ~150ms after WM_ACTIVATE so Raw Input re-binds and won't swallow the first key.
                wall_time.sleep(0.15)
                if self.foreground() and not self.stopped():
                    succeeded = bool(self.controller.post_click_key(key).wait().succeeded)
                    wall_time.sleep(0.10)
        finally:
            if prev_hwnd and prev_hwnd != self.hwnd:
                for _ in range(3):
                    if self._activate_window(prev_hwnd):
                        break
                    wall_time.sleep(0.03)
        return succeeded

    def click_window_key(self, key, pause=None, seconds=.05):
        """Post an atomic window-scoped key pulse (back-to-back PostMessageW, zero gap)."""
        if type(key) is not int or not 0 < key < 256 or not .01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        # Queue WM_ACTIVATE + WM_SETFOCUS + WM_KEYDOWN back-to-back in the same Win32
        # message-pump burst (matching verified commit 88c7537) so Unity consumes focus
        # and keydown before the next frame boundary can clear focus.
        if not self.foreground():
            self.user32.PostMessageW(self.hwnd, _WM_ACTIVATE, _WA_ACTIVE, 0)
            self.user32.PostMessageW(self.hwnd, _WM_SETFOCUS, 0, 0)
        down, wparam, flags = self._build_key_message(key)
        up, _, up_flags = self._build_key_message(key, is_up=True)
        if not self.user32.PostMessageW(self.hwnd, down, wparam, flags):
            raise NavigationError(f"无法向游戏窗口发送后台按键（错误 {ctypes.get_last_error()}）。")
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            if self.user32.IsWindow(self.hwnd):
                self.user32.PostMessageW(self.hwnd, up, wparam, up_flags)

    def _pure_background_messages(self) -> bool:
        """在 `auto` / `background` 模式下禁止 `_borrowed_cursor`（`WH_MOUSE_LL` / `SetCursorPos`）。"""
        from task_control import active_session
        session = active_session()
        return bool(session is not None and session.background_mode())

    def click_window_pos(
        self,
        x,
        y,
        pause=None,
        seconds=.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ):
        """Send a background left click without stealing focus; pure `PostMessageW` (zero Hook/cursor borrow) under `auto`/`background`."""
        if not .01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        pure_bg = (not with_cursor_pos) or self._pure_background_messages()
        coords = self._window_point_coords(
            x, y, ref_size=ref_size, check_work_area=not pure_bg, require_on_screen=not pure_bg
        )
        if coords is None:
            return False
        lparam, screen_x, screen_y, cx, cy = coords
        alt_scan = self.user32.MapVirtualKeyW(18, 4) if hold_alt else 0
        alt_down_lp = (1 | ((alt_scan & 0xFF) << 16) | (1 << 29)) if hold_alt else 0
        alt_up_lp = (alt_down_lp | 0xC0000000) if hold_alt else 0
        if pure_bg:
            alt_sent = False
            self._bg_post_focus_burst()
            try:
                if hold_alt:
                    self.user32.PostMessageW(self.hwnd, 0x0104, 18, alt_down_lp)
                    alt_sent = True
                    wall_time.sleep(0.03)
                if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons(), lparam):
                    return False
                self._bg_cursor_xy = (cx, cy)
                wall_time.sleep(0.01)
                # 跨帧 sleep 后 Unity 失焦边界可能清掉内部 isFocused，紧贴按下前再补发一次同泵 burst。
                self._bg_post_focus_burst()
                if not self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, self._bg_wparam_buttons() | _MK_LBUTTON, lparam):
                    return False
                try:
                    pressed = bool(pause(seconds)) if pause is not None else (wall_time.sleep(seconds), not self.stopped())[1]
                finally:
                    if self.user32.IsWindow(self.hwnd):
                        self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, self._bg_wparam_buttons(), lparam)
                return pressed and not self.stopped()
            finally:
                if alt_sent and self.user32.IsWindow(self.hwnd):
                    self.user32.PostMessageW(self.hwnd, 0x0105, 18, alt_up_lp)
        if not self._wake_background_window(pause):
            return False
        alt_sent = False
        with self._borrowed_cursor(screen_x, screen_y, enabled=with_cursor_pos, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            try:
                if hold_alt:
                    self.user32.PostMessageW(self.hwnd, 0x0104, 18, alt_down_lp)
                    alt_sent = True
                    wall_time.sleep(0.045)
                if with_cursor_pos:
                    wall_time.sleep(0.002)
                if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
                    return False
                # Let unfocused Unity EventSystem / InputSystem update hover coordinates before DOWN.
                wall_time.sleep(0.06 if with_cursor_pos else 0.01)
                if with_cursor_pos and hasattr(cursor_ok, "renew"):
                    cursor_ok.renew(350)
                if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lparam, "后台鼠标点击"):
                    return False
                try:
                    if with_cursor_pos:
                        wall_time.sleep(seconds)
                        pressed = not self.stopped()
                    else:
                        pressed = bool(pause(seconds)) if pause is not None else (wall_time.sleep(seconds), not self.stopped())[1]
                finally:
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, lparam, "后台鼠标点击释放", allow_post_fallback=True, ignore_stop=True
                    )
                if with_cursor_pos:
                    wall_time.sleep(0.025)
                    return pressed and not self.stopped()
                return pressed
            finally:
                if alt_sent and self.user32.IsWindow(self.hwnd):
                    self.user32.PostMessageW(self.hwnd, 0x0105, 18, alt_up_lp)

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        """Send a bounded background drag; pure `PostMessageW` (zero Hook/cursor borrow) under `auto`/`background`."""
        if self.stopped() or not self.capturable():
            return False
        pure_bg = self._pure_background_messages()
        c0 = self._window_point_coords(
            begin[0], begin[1], ref_size=ref_size, check_work_area=not pure_bg, require_on_screen=not pure_bg
        )
        c1 = self._window_point_coords(
            end[0], end[1], ref_size=ref_size, check_work_area=not pure_bg, require_on_screen=not pure_bg
        )
        if c0 is None or c1 is None:
            return False
        lp0, sx0, sy0, cx0, cy0 = c0
        lp1, sx1, sy1, cx1, cy1 = c1
        duration_s = max(0.08, min(1.5, float(duration_ms or 160) / 1000.0))
        hold_s = max(0.0, min(1.0, float(end_hold_ms or 0) / 1000.0))
        use_eased = hold_s > 0.0
        dist_px = ((end[0] - begin[0]) ** 2 + (end[1] - begin[1]) ** 2) ** 0.5
        last_lp = lp0
        if pure_bg:
            pressed = False
            self._bg_post_focus_burst()
            if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons(), lp0):
                return False
            self._bg_cursor_xy = (cx0, cy0)
            wall_time.sleep(0.02)
            # 紧贴 WM_LBUTTONDOWN 前补发焦点 burst，避免跨帧悬停等待后丢失内部焦点。
            self._bg_post_focus_burst()
            if not self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, self._bg_wparam_buttons() | _MK_LBUTTON, lp0):
                return False
            pressed = True
            try:
                def _move_pure_bg(cx: int, cy: int) -> bool:
                    nonlocal last_lp
                    last_lp = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
                    if not self.user32.PostMessageW(
                        self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons() | _MK_LBUTTON, last_lp
                    ):
                        return False
                    self._bg_cursor_xy = (cx, cy)
                    return True

                start_cx, start_cy = cx0, cy0
                if use_eased and dist_px >= 40.0:
                    prime_frac = min(14.0, dist_px * 0.10) / dist_px
                    start_cx = round(cx0 + (cx1 - cx0) * prime_frac)
                    start_cy = round(cy0 + (cy1 - cy0) * prime_frac)
                    if not _move_pure_bg(start_cx, start_cy):
                        return False
                    wall_time.sleep(0.014)

                step_interval = 0.014
                t0 = wall_time.monotonic()
                last_c = (start_cx, start_cy)
                while True:
                    if self.stopped() or not self.capturable():
                        return False
                    elapsed = wall_time.monotonic() - t0
                    if elapsed <= 0.0:
                        wall_time.sleep(min(step_interval, duration_s))
                        continue
                    u = min(1.0, elapsed / duration_s)
                    ratio = (1.0 - (1.0 - u) ** 3) if use_eased else u
                    cx = round(start_cx + (cx1 - start_cx) * ratio)
                    cy = round(start_cy + (cy1 - start_cy) * ratio)
                    if (cx, cy) != last_c or u >= 1.0:
                        if not _move_pure_bg(cx, cy):
                            return False
                        last_c = (cx, cy)
                    if u >= 1.0:
                        break
                    remaining = duration_s - (wall_time.monotonic() - t0)
                    if remaining > 0.0:
                        wall_time.sleep(min(step_interval, remaining))

                if last_lp != lp1 and not _move_pure_bg(cx1, cy1):
                    return False

                if hold_s > 0.0:
                    hold_deadline = wall_time.monotonic() + hold_s
                    while True:
                        if self.stopped() or not self.capturable():
                            return False
                        remaining = hold_deadline - wall_time.monotonic()
                        if remaining <= 0.0:
                            break
                        wall_time.sleep(min(0.025, remaining))
                else:
                    wall_time.sleep(0.02)
                alive_before = bool(self.user32.IsWindow(self.hwnd))
                ok_up = self._post_bg_left_up(last_lp)
                pressed = False
                return alive_before and ok_up and not self.stopped()
            finally:
                if pressed:
                    self._post_bg_left_up(last_lp)
        if not self._wake_background_window():
            return False
        pressed = False
        with self._borrowed_cursor(sx0, sy0, enabled=True, lease_ms=500) as cursor_lease:
            if not cursor_lease:
                return False
            wall_time.sleep(0.002)
            if not self._send_window_message(_WM_MOUSEMOVE, 0, lp0, "后台拖动起点", allow_post_fallback=True):
                return False
            wall_time.sleep(0.02)
            if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lp0, "后台拖动按下"):
                return False
            pressed = True
            try:
                wall_time.sleep(0.015)

                def _move_bg(cx: int, cy: int, sx: int, sy: int) -> bool:
                    nonlocal last_lp
                    if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=True):
                        return False
                    last_lp = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
                    cursor_lease.renew(400)
                    with self._per_monitor_dpi():
                        self.user32.SetCursorPos(sx, sy)
                    return self._send_window_message(
                        _WM_MOUSEMOVE, _MK_LBUTTON, last_lp, "后台拖动轨迹", allow_post_fallback=True
                    )

                start_cx, start_cy, start_sx, start_sy = cx0, cy0, sx0, sy0
                if use_eased and dist_px >= 40.0:
                    prime_frac = min(14.0, dist_px * 0.10) / dist_px
                    start_cx = round(cx0 + (cx1 - cx0) * prime_frac)
                    start_cy = round(cy0 + (cy1 - cy0) * prime_frac)
                    start_sx = round(sx0 + (sx1 - sx0) * prime_frac)
                    start_sy = round(sy0 + (sy1 - sy0) * prime_frac)
                    if not _move_bg(start_cx, start_cy, start_sx, start_sy):
                        return False
                    wall_time.sleep(0.014)

                step_interval = 0.014
                t0 = wall_time.monotonic()
                last_c = (start_cx, start_cy)
                while True:
                    if self.stopped() or not self.capturable():
                        return False
                    elapsed = wall_time.monotonic() - t0
                    if elapsed <= 0.0:
                        wall_time.sleep(min(step_interval, duration_s))
                        continue
                    u = min(1.0, elapsed / duration_s)
                    ratio = (1.0 - (1.0 - u) ** 3) if use_eased else u
                    cx = round(start_cx + (cx1 - start_cx) * ratio)
                    cy = round(start_cy + (cy1 - start_cy) * ratio)
                    sx = round(start_sx + (sx1 - start_sx) * ratio)
                    sy = round(start_sy + (sy1 - start_sy) * ratio)
                    if (cx, cy) != last_c or u >= 1.0:
                        if not _move_bg(cx, cy, sx, sy):
                            return False
                        last_c = (cx, cy)
                    if u >= 1.0:
                        break
                    remaining = duration_s - (wall_time.monotonic() - t0)
                    if remaining > 0.0:
                        wall_time.sleep(min(step_interval, remaining))

                if last_lp != lp1 and not _move_bg(cx1, cy1, sx1, sy1):
                    return False

                if hold_s > 0.0:
                    hold_deadline = wall_time.monotonic() + hold_s
                    while True:
                        if self.stopped() or not self.capturable():
                            return False
                        cursor_lease.renew(400)
                        remaining = hold_deadline - wall_time.monotonic()
                        if remaining <= 0.0:
                            break
                        wall_time.sleep(min(0.025, remaining))
                else:
                    wall_time.sleep(0.03)
                return not self.stopped()
            finally:
                if pressed:
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, last_lp, "后台拖动释放", allow_post_fallback=True, ignore_stop=True
                    )
                    wall_time.sleep(0.02)

    def scroll_window_pos(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        """Send WM_MOUSEWHEEL in background; pure `PostMessageW` (zero Hook/cursor borrow) under `auto`/`background`."""
        if self.stopped() or not self.capturable():
            return False
        pure_bg = self._pure_background_messages()
        coords = self._window_point_coords(
            x, y, ref_size=ref_size, check_work_area=not pure_bg, require_on_screen=not pure_bg
        )
        if coords is None:
            return False
        lparam, screen_x, screen_y, cx, cy = coords
        screen_lparam = ((screen_y & 0xFFFF) << 16) | (screen_x & 0xFFFF)
        repeat = max(1, min(12, int(steps or 1)))
        gap = max(0.0, min(0.2, float(step_interval)))
        if pure_bg:
            self._bg_post_focus_burst()
            if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons(), lparam):
                return False
            self._bg_cursor_xy = (cx, cy)
            wall_time.sleep(0.02)
            if dy or dx:
                # 紧贴滚轮消息前补发焦点 burst，避免跨帧悬停等待后丢失内部焦点。
                self._bg_post_focus_burst()
            for idx in range(repeat):
                if self.stopped() or not self.capturable():
                    return False
                if dy:
                    delta_y = max(-32768, min(32767, round(dy)))
                    if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEWHEEL, (delta_y & 0xFFFF) << 16, screen_lparam):
                        return False
                if dx:
                    delta_x = max(-32768, min(32767, round(dx)))
                    if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEHWHEEL, (delta_x & 0xFFFF) << 16, screen_lparam):
                        return False
                if idx + 1 < repeat and gap > 0.0:
                    wall_time.sleep(gap)
            wall_time.sleep(0.02)
            return not self.stopped()
        if not self._wake_background_window():
            return False
        with self._borrowed_cursor(screen_x, screen_y, enabled=True, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            wall_time.sleep(0.002)
            if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
                return False
            wall_time.sleep(0.04)
            for idx in range(repeat):
                if self.stopped() or not self.capturable():
                    return False
                if hasattr(cursor_ok, "renew"):
                    cursor_ok.renew(350)
                if dy:
                    delta_y = max(-32768, min(32767, round(dy)))
                    if not self._send_window_message(_WM_MOUSEWHEEL, (delta_y & 0xFFFF) << 16, screen_lparam, "后台滚轮消息"):
                        return False
                if dx:
                    delta_x = max(-32768, min(32767, round(dx)))
                    if not self._send_window_message(_WM_MOUSEHWHEEL, (delta_x & 0xFFFF) << 16, screen_lparam, "后台横向滚轮消息"):
                        return False
                if idx + 1 < repeat and gap > 0.0:
                    wall_time.sleep(gap)
            wall_time.sleep(0.03)
        return not self.stopped()

    @property
    def generation(self):
        from task_control import active_session
        session = active_session()
        return session.generation if session else 0

    def _build_key_message(self, key: int, *, repeat: bool = False, is_up: bool = False) -> tuple[int, int, int]:
        scan = self.user32.MapVirtualKeyW(key, 4)  # MAPVK_VK_TO_VSC_EX
        extended = (scan >> 8) in (0xE0, 0xE1)
        flags = 1 | ((scan & 0xFF) << 16) | (int(extended) << 24)
        wparam = _WM_KEY_WPARAM_MAP.get(key, key)
        down_msg, up_msg = (0x0104, 0x0105) if key in (18, 164, 165) else (0x0100, 0x0101)
        if is_up:
            return (up_msg, wparam, flags | 0xC0000000)
        if repeat:
            return (down_msg, wparam, flags | 0x40000000)
        return (down_msg, wparam, flags)

    def _bg_post_focus_burst(self) -> None:
        if not self.foreground():
            self.user32.PostMessageW(self.hwnd, _WM_ACTIVATE, _WA_ACTIVE, 0)
            self.user32.PostMessageW(self.hwnd, _WM_SETFOCUS, 0, 0)

    def _client_size(self) -> tuple[int, int] | None:
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return None
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width <= 0 or height <= 0:
            return None
        return (width, height)

    def _ensure_bg_cursor_xy(self) -> tuple[int, int, int, int] | None:
        size = self._client_size()
        if size is None:
            return None
        w, h = size
        if self._bg_cursor_xy is None:
            cx, cy = w // 2, h // 2
        else:
            cx = max(0, min(w - 1, int(self._bg_cursor_xy[0])))
            cy = max(0, min(h - 1, int(self._bg_cursor_xy[1])))
        self._bg_cursor_xy = (cx, cy)
        return (cx, cy, w, h)

    def _bg_wparam_buttons(self) -> int:
        mask = 0
        if self._bg_left_held or 0 in self._bg_held_buttons:
            mask |= _MK_LBUTTON
        if 1 in self._bg_held_buttons:
            mask |= _MK_RBUTTON
        if 2 in self._bg_held_buttons:
            mask |= _MK_MBUTTON
        return mask

    def bg_key_down(self, key: int, *, repeat: bool = False) -> bool:
        """通过标准 Win32 `PostMessageW` burst 投递后台按键按下（不抢焦点、不移动光标）。"""
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.capturable():
            return False
        if not repeat and key in self._bg_held_keys:
            return True
        self._bg_post_focus_burst()
        msg, wparam, lparam = self._build_key_message(key, repeat=repeat)
        if not self.user32.PostMessageW(self.hwnd, msg, wparam, lparam):
            return False
        self._bg_held_keys.add(key)
        return True

    def bg_key_up(self, key: int) -> None:
        """释放由 `bg_key_down` 投递的后台按键。"""
        if key not in self._bg_held_keys:
            return
        self._bg_held_keys.discard(key)
        if self.user32.IsWindow(self.hwnd):
            msg, wparam, lparam = self._build_key_message(key, is_up=True)
            self.user32.PostMessageW(self.hwnd, msg, wparam, lparam)

    def bg_left_down(self) -> bool:
        """Hold Left Mouse via window message without stealing focus or moving the cursor.

        Used by background fishing reel where Unity reads button state directly without
        requiring screen cursor positioning.
        """
        if self.stopped() or not self.capturable():
            return False
        if self._bg_left_held:
            return True
        pos = self._ensure_bg_cursor_xy()
        if pos is None:
            return False
        cx, cy, _, _ = pos
        lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
        self._bg_post_focus_burst()
        if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons(), lparam):
            return False
        if not self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, self._bg_wparam_buttons() | _MK_LBUTTON, lparam):
            return False
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        self._bg_held_buttons.add(0)
        return True

    def _post_bg_left_up(self, lparam: int) -> bool:
        """Post `WM_LBUTTONUP` with one retry; preserve pending held state if both attempts fail."""
        if not self.user32.IsWindow(self.hwnd):
            self._bg_held_buttons.discard(0)
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        wparam = self._bg_wparam_buttons() & ~_MK_LBUTTON
        posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, wparam, lparam))
        if not posted:
            posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, wparam, lparam))
        if posted:
            self._bg_held_buttons.discard(0)
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        self._bg_held_buttons.add(0)
        _LOGGER.warning(
            "后台 PostMessageW WM_LBUTTONUP 投递失败（hwnd=%s, lparam=0x%x），保留按住状态待后续重试。",
            self.hwnd,
            lparam,
        )
        return False

    def bg_left_up(self) -> bool:
        """Release any background Left Mouse hold posted by `bg_left_down`."""
        if not self._bg_left_held:
            self._bg_held_buttons.discard(0)
            return True
        return self._post_bg_left_up(self._bg_left_lparam)

    def bg_mouse_down(self, button: int = 0) -> bool:
        """通过标准 Win32 `PostMessageW` 投递后台鼠标按下（左键 0 复用 `bg_left_down`，支持右键 1 / 中键 2）。"""
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        if button == 0:
            return self.bg_left_down()
        if button not in (1, 2):
            return False
        if self.stopped() or not self.capturable():
            return False
        if button in self._bg_held_buttons:
            return True
        pos = self._ensure_bg_cursor_xy()
        if pos is None:
            return False
        cx, cy, _, _ = pos
        lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
        down_msg, mk = (_WM_RBUTTONDOWN, _MK_RBUTTON) if button == 1 else (_WM_MBUTTONDOWN, _MK_MBUTTON)
        self._bg_post_focus_burst()
        if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, self._bg_wparam_buttons(), lparam):
            return False
        if not self.user32.PostMessageW(self.hwnd, down_msg, self._bg_wparam_buttons() | mk, lparam):
            return False
        self._bg_held_buttons.add(button)
        return True

    def bg_mouse_up(self, button: int = 0) -> None:
        """释放由 `bg_mouse_down` 投递的后台鼠标按键。"""
        if button == 0:
            self.bg_left_up()
            return
        if button not in self._bg_held_buttons:
            return
        self._bg_held_buttons.discard(button)
        if button not in (1, 2) or not self.user32.IsWindow(self.hwnd):
            return
        pos = self._ensure_bg_cursor_xy()
        cx, cy = (pos[0], pos[1]) if pos is not None else (0, 0)
        lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
        up_msg = _WM_RBUTTONUP if button == 1 else _WM_MBUTTONUP
        self.user32.PostMessageW(self.hwnd, up_msg, self._bg_wparam_buttons(), lparam)

    def bg_click_mouse(self, button: int = 0, seconds: float = 0.05) -> bool:
        """通过标准 Win32 `PostMessageW` 投递后台鼠标单击脉冲（不抢焦点、不移动 OS 光标）。"""
        if button not in (0, 1, 2, 3, 4) or not 0.01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        if not self.bg_mouse_down(button):
            return False
        try:
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            self.bg_mouse_up(button)

    def bg_mouse_delta(self, dx: int, dy: int) -> bool:
        """在客户区虚拟坐标 `_bg_cursor_xy` 上分步投递 `WM_MOUSEMOVE`（绝不移动真实 OS 光标）。"""
        if self.stopped() or not self.capturable():
            return False
        if dx == 0 and dy == 0:
            return True
        pos = self._ensure_bg_cursor_xy()
        if pos is None:
            return False
        cx, cy, w, h = pos
        margin_x = min(16, max(1, w // 10))
        margin_y = min(16, max(1, h // 10))
        steps = plan_camera_steps(dx, dy)
        wparam = self._bg_wparam_buttons()
        for idx, (sdx, sdy) in enumerate(steps):
            if sdx == 0 and sdy == 0:
                continue
            if self.stopped() or not self.capturable():
                return False
            nx, ny = cx + sdx, cy + sdy
            if nx < margin_x or nx >= w - margin_x or ny < margin_y or ny >= h - margin_y:
                cx, cy = w // 2, h // 2
                anchor_lp = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
                self._bg_post_focus_burst()
                if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, wparam, anchor_lp):
                    return False
                nx = max(0, min(w - 1, cx + sdx))
                ny = max(0, min(h - 1, cy + sdy))
            self._bg_post_focus_burst()
            lparam = ((ny & 0xFFFF) << 16) | (nx & 0xFFFF)
            if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, wparam, lparam):
                return False
            cx, cy = nx, ny
            self._bg_cursor_xy = (cx, cy)
            if idx + 1 < len(steps):
                wall_time.sleep(CAMERA_STEP_INTERVAL_S)
        return True

    def _release_bg_inputs(self) -> None:
        for key in list(self._bg_held_keys):
            self.bg_key_up(key)
        for button in list(self._bg_held_buttons):
            self.bg_mouse_up(button)
        self.bg_left_up()

    def release(self):
        # Maa Seize's key_up can refocus the game. Direct ups on focus loss avoid
        # stealing focus while still preventing globally stuck movement keys.
        for key in list(self.held):
            self.release_key(key)
        for button in list(self.buttons):
            self.release_mouse(button)
        self._release_bg_inputs()

    def face_camera(self):
        """Align the character to the camera with a brief Ctrl+forward pulse."""
        forward = self.bindings.get("forward")
        control = Binding("key", 17)
        if forward.kind != "key" or forward.code in {17, 162, 163}:
            raise NavigationError("朝向对齐需要前进键为 Ctrl 以外的键盘按键。")
        self.check()
        if not self.ready():
            raise NavigationError("当前不是可移动的主界面，未调整角色朝向。")
        self.release()
        generation = self.generation
        hold, settle = .08, .4
        try:
            self._down(control)
            if self.generation != generation:
                raise NavigationError("调整朝向时游戏前台发生变化，请重新确认朝向。")
            started = time.monotonic()
            self._down(forward)
            # Count key-down submission time within the short pulse. Never
            # restore a held W after focus loss or perform OCR while holding it.
            self.wait(max(0, hold-(time.monotonic()-started)), restore=False)
        finally:
            # Release W before Ctrl so cleanup cannot leave ordinary forward
            # movement held. These releases also work after Stop/focus loss.
            try:
                self.release_key(forward.code)
                released_at = time.monotonic()
            finally:
                self.release_key(control.code)
        self.wait(settle, restore=False)
        if self.generation != generation:
            raise NavigationError("调整朝向时游戏前台发生变化，请重新确认朝向。")
        return {"hold_seconds": hold, "settle_seconds": settle,
                "forward_input_seconds": released_at-started}

    def release_key(self, key):
        if key in self._bg_held_keys:
            self.bg_key_up(key)
        if key not in self.held:
            return
        try:
            if self.foreground():
                try:
                    released = self.controller.post_key_up(key).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_key_up(key)
            else:
                self.force_key_up(key)
        finally:
            self.held.discard(key)

    def release_mouse(self, button):
        if button in self._bg_held_buttons or (button == 0 and self._bg_left_held):
            self.bg_mouse_up(button)
        if button not in self.buttons:
            return
        try:
            if self.foreground():
                try:
                    released = self.controller.post_touch_up(button).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_mouse_up(button)
            else:
                self.force_release_mouse(button)
        finally:
            self.buttons.discard(button)

    def force_release_mouse(self, button: int = 0) -> None:
        """Release a mouse button without refocusing the game window, also clearing game-side LMB state."""
        self.force_mouse_up(button)
        # SendInput 仅投递 WM_LBUTTONUP 到当前前台窗口；窗口失焦时同步补发给游戏 HWND 防止左键卡住。
        if button == 0 and self.user32.IsWindow(self.hwnd):
            lparam = self._bg_left_lparam
            if not lparam:
                rect = ctypes.wintypes.RECT()
                if self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
                    cx = max(1, (rect.right - rect.left) // 2)
                    cy = max(1, (rect.bottom - rect.top) // 2)
                    lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
            posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
            if not posted:
                _LOGGER.warning(
                    "失焦补发 WM_LBUTTONUP 失败（hwnd=%s, lparam=0x%x）。",
                    self.hwnd,
                    lparam,
                )

    def click_mouse(self, button, seconds=.05):
        """Pulse a scene button without moving the cursor or releasing movement."""
        if button not in (0, 1, 2, 3, 4) or not .01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        self.check()
        if self.allow_background_input():
            return self.bg_click_mouse(button, seconds=seconds)
        if button in self.buttons:
            raise NavigationError("该鼠标按键正在按住，不能重复点击。")
        try:
            self.mouse_down(button)
            self.wait(seconds, restore=False)
            self.check()
            return True
        finally:
            self.release_mouse(button)

    def force_key_up(self, key):
        # Cleanup only: do not require a working Agent channel or refocus.
        extended = key in {33, 34, 35, 36, 37, 38, 39, 40, 45, 46, 163, 165}
        self.user32.keybd_event(key, 0, 0x0002 | (0x0001 if extended else 0), 0)

    def force_mouse_up(self, button):
        self.user32.mouse_event({0: 0x0004, 1: 0x0010, 2: 0x0040, 3: 0x0100, 4: 0x0100}[button],
                                0, 0, button-2 if button >= 3 else 0, 0)

    def hold(self, key, seconds):
        """Press any registered game action, for route-authored key steps."""
        binding = self.bindings.get(key)
        self._down(binding)
        try:
            self.wait(seconds)
        finally:
            self._up(binding)

    def key_down(self, key):
        if key not in MACRO_KEYS:
            raise NavigationError("宏按键未登记。")
        self.check()
        self._down(self.bindings.get(key))

    def _down(self, binding):
        self.check()
        if self.allow_background_input():
            if binding.kind == "mouse":
                if not self.bg_mouse_down(binding.code) and not self.stopped() and not self.minimized():
                    raise NavigationError("后台鼠标动作输入失败。")
                return
            if not self.bg_key_down(binding.code) and not self.stopped() and not self.minimized():
                raise NavigationError("后台按键输入失败。")
            return
        if binding.kind == "key" and binding.code in self.held:
            return
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                return
            self.mouse_down(binding.code)
            return
        self.held.add(binding.code)
        if not self.controller.post_key_down(binding.code).wait().succeeded:
            raise NavigationError("宏按键输入失败。")

    def key_up(self, key):
        if key not in MACRO_KEYS:
            raise NavigationError("宏按键未登记。")
        binding = self.bindings.get(key)
        if binding.kind == "mouse" and (binding.code in self._bg_held_buttons or (binding.code == 0 and self._bg_left_held)):
            self.bg_mouse_up(binding.code)
            return
        if binding.kind == "key" and binding.code in self._bg_held_keys:
            self.bg_key_up(binding.code)
            return
        # 若前台按住期间在后台模式下切窗失焦，先释放 OS 级 held/buttons 再返回，避免残留卡键。
        if binding.kind == "mouse" and binding.code in self.buttons and self.allow_background_input():
            self.release_mouse(binding.code)
            return
        if binding.kind == "key" and binding.code in self.held and self.allow_background_input():
            self.release_key(binding.code)
            return
        self.check()
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                if not self.foreground():
                    self.release_mouse(binding.code)
                else:
                    self.mouse_up(binding.code)
            return
        if binding.code in self.held:
            if not self.foreground():
                self.release_key(binding.code)
                return
            if not self.controller.post_key_up(binding.code).wait().succeeded:
                raise NavigationError("宏按键释放失败。")
            self.held.discard(binding.code)
            return
        if self.allow_background_input():
            return

    def _up(self, binding):
        if binding.kind == "mouse" and (binding.code in self._bg_held_buttons or (binding.code == 0 and self._bg_left_held)):
            self.bg_mouse_up(binding.code)
            return
        if binding.kind == "key" and binding.code in self._bg_held_keys:
            self.bg_key_up(binding.code)
            return
        if binding.kind == "mouse" and binding.code in self.buttons and self.allow_background_input():
            self.release_mouse(binding.code)
            return
        if binding.kind == "key" and binding.code in self.held and self.allow_background_input():
            self.release_key(binding.code)
            return
        self.check()
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                if not self.foreground():
                    self.release_mouse(binding.code)
                else:
                    self.mouse_up(binding.code)
            return
        if binding.code in self.held:
            if not self.foreground():
                self.release_key(binding.code)
                return
            if not self.controller.post_key_up(binding.code).wait().succeeded:
                raise NavigationError("按键释放失败。")
            self.held.discard(binding.code)
            return
        if self.allow_background_input():
            return

    def mouse_down(self, button=0):
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        self.check()
        if self.allow_background_input():
            if not self.bg_mouse_down(button) and not self.stopped() and not self.minimized():
                raise NavigationError("后台鼠标动作输入失败。")
            return
        self.buttons.add(button)
        # Maa Seize touch_down relocates the cursor before pressing. Scene
        # buttons must only press, otherwise that warp can turn the camera.
        flags = {0: 0x0002, 1: 0x0008, 2: 0x0020, 3: 0x0080, 4: 0x0080}[button]
        if not send_mouse(self.user32, flags, data=button-2 if button >= 3 else 0):
            raise NavigationError("鼠标动作输入失败。")

    def mouse_up(self, button=0):
        if button in self._bg_held_buttons or (button == 0 and self._bg_left_held):
            self.bg_mouse_up(button)
            return
        if button not in self.buttons:
            raise NavigationError("鼠标按键尚未按下。")
        if self.allow_background_input():
            self.release_mouse(button)
            return
        self.check()
        if button not in self.buttons:
            return
        if not self.foreground():
            self.release_mouse(button)
            return
        if not self.controller.post_touch_up(button).wait().succeeded:
            raise NavigationError("鼠标动作释放失败。")
        self.buttons.discard(button)

    def wait(self, seconds, *, restore=True):
        if not 0 <= seconds <= 8:
            raise NavigationError("动作等待时间超出限制。")
        keys, buttons = set(self.held), set(self.buttons)
        generation = self.generation
        deadline = time.monotonic()+seconds
        last_bg_repeat = wall_time.monotonic()
        while time.monotonic() < deadline:
            self.check()
            if self.allow_background_input() and self._bg_held_keys:
                now_wall = wall_time.monotonic()
                if (now_wall - last_bg_repeat) >= _BG_KEY_REPEAT_INTERVAL_S:
                    for key in list(self._bg_held_keys):
                        self.bg_key_down(key, repeat=True)
                    last_bg_repeat = now_wall
            elif restore and self.generation != generation:
                generation = self.generation
                # A bounded macro/ability hold resumes only its remaining
                # active duration. Navigation movement replans separately.
                from game_keys import Binding
                for key in keys:
                    self._down(Binding("key", key))
                for button in buttons:
                    self.mouse_down(button)
            time.sleep(min(.05, max(0, deadline-time.monotonic())))


def plan_camera_steps(
    dx: int,
    dy: int,
    *,
    max_step: int = CAMERA_MAX_STEP_PX,
    max_steps: int = CAMERA_MAX_SUBSTEPS,
) -> list[tuple[int, int]]:
    """把单帧大角度相对位移拆分为确定性等步长整数增量，减少画面跳变与运动模糊。

    严格保持 sum(sdx) == dx、sum(sdy) == dy，不含任何随机抖动；小幅微调（<= max_step）
    保持单步直发，避免给抛竿落点微调增加额外延时。
    """
    if dx == 0 and dy == 0:
        return []
    peak = max(abs(dx), abs(dy))
    if max_step <= 0 or max_steps <= 1 or peak <= max_step:
        return [(dx, dy)]
    count = min(max_steps, int(math.ceil(peak / float(max_step))))
    steps: list[tuple[int, int]] = []
    prev_x = 0
    prev_y = 0
    for idx in range(1, count + 1):
        cur_x = int(round(dx * idx / count))
        cur_y = int(round(dy * idx / count))
        steps.append((cur_x - prev_x, cur_y - prev_y))
        prev_x = cur_x
        prev_y = cur_y
    return steps


def relative_camera(controller, dx: int, dy: int) -> bool:
    """Prefer native Maa relative motion; bounded fallback for older Seize builds.

    大位移自动按 `plan_camera_steps` 做确定性等步长分段发送，每步复核前台状态。
    仅当当前任务显式开启 `Background` 后台模式且窗口非最小化失焦时，回退至标准 Win32
    `PostMessageW(WM_MOUSEMOVE)` 虚拟客户区增量投递（绝不抢焦点/移动 OS 光标）。
    """
    if (type(dx) is not int or type(dy) is not int
            or abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > 300):
        return False
    if dx == 0 and dy == 0:
        return True
    from task_control import active_session
    session = active_session()
    session_adapter = getattr(session, "adapter", None) if session is not None else None
    if (
        session is not None
        and session_adapter is not None
        and getattr(session, "_allow_background", False)
        and session.background_mode()
        and getattr(session_adapter, "controller", None) is controller
    ):
        adapter = session_adapter
    else:
        adapter = ForegroundInput(controller, lambda: False)
    allow_bg = getattr(adapter, "allow_background_input", None)
    if callable(allow_bg) and allow_bg():
        if not getattr(adapter, "_bg_cam_warned", False):
            adapter._bg_cam_warned = True
            if session is not None and callable(getattr(session, "notify", None)):
                session.notify(
                    "后台运行模式：已改用标准 Win32 WM_MOUSEMOVE 投递视角微调（不抢焦点）；"
                    "若游戏后台忽略鼠标移动，请切回前台或改选「自动暂停 / 回到游戏」。"
                )
        return bool(adapter.bg_mouse_delta(dx, dy))
    steps = plan_camera_steps(dx, dy)
    for idx, (sdx, sdy) in enumerate(steps):
        if sdx == 0 and sdy == 0:
            continue
        if session is not None:
            adapter.check()
        if not adapter.foreground():
            return False
        if not controller.post_relative_move(sdx, sdy).wait().succeeded:
            if session is not None:
                adapter.check()
            if not adapter.foreground():
                return False
            if not send_mouse(adapter.user32, 0x0001, dx=sdx, dy=sdy):
                return False
        if idx + 1 < len(steps):
            wall_time.sleep(CAMERA_STEP_INTERVAL_S)
    return True


def swipe_controller(
    controller,
    begin: tuple[int, int],
    end: tuple[int, int],
    *,
    duration_ms: int = 160,
    end_hold_ms: int = 0,
    contact: int = 0,
    stopped=None,
    ready=None,
    now_fn=None,
    sleep_fn=None,
    release_fallback=None,
) -> bool:
    """Perform a foreground swipe; when `end_hold_ms > 0`, use fast ease-out drag + hold to cancel ScrollRect inertia."""
    is_stopped = stopped or (lambda: False)
    is_ready = ready or (lambda: True)
    now = now_fn or wall_time.monotonic
    slp = sleep_fn or wall_time.sleep

    if is_stopped() or not is_ready():
        return False

    sx1 = max(0, min(1279, int(begin[0])))
    sy1 = max(0, min(719, int(begin[1])))
    sx2 = max(0, min(1279, int(end[0])))
    sy2 = max(0, min(719, int(end[1])))
    dur_ms = max(80, min(1500, int(duration_ms or 160)))
    hold_ms = max(0, min(1000, int(end_hold_ms or 0)))

    can_touch = (
        hasattr(controller, "post_touch_down")
        and hasattr(controller, "post_touch_move")
        and hasattr(controller, "post_touch_up")
    )
    if hold_ms <= 0 or not can_touch:
        return bool(controller.post_swipe(sx1, sy1, sx2, sy2, max(100, dur_ms)).wait().succeeded)

    # Hover start point first so Unity EventSystem updates pointer position before LMB down.
    if not controller.post_touch_move(sx1, sy1, contact).wait().succeeded:
        return False
    if slp(0.015) is False or is_stopped() or not is_ready():
        return False

    down_attempted = False
    pressed = False
    try:
        down_attempted = True
        # 即使 wait().succeeded 返回 False，按下消息也可能已投递后等待超时；保留 down_attempted=True 由 finally 幂等释放。
        if not controller.post_touch_down(sx1, sy1, contact).wait().succeeded:
            return False
        pressed = True
        if slp(0.015) is False or is_stopped() or not is_ready():
            return False

        start_x, start_y = sx1, sy1
        dist = ((sx2 - sx1) ** 2 + (sy2 - sy1) ** 2) ** 0.5
        if dist >= 40.0:
            # Prime drag just past Unity's pixelDragThreshold so OnBeginDrag anchors near start
            # instead of absorbing the first high-speed ease-out step.
            prime_frac = min(14.0, dist * 0.10) / dist
            start_x = round(sx1 + (sx2 - sx1) * prime_frac)
            start_y = round(sy1 + (sy2 - sy1) * prime_frac)
            if not controller.post_touch_move(start_x, start_y, contact).wait().succeeded:
                return False
            if slp(0.014) is False or is_stopped() or not is_ready():
                return False

        duration_s = dur_ms / 1000.0
        step_interval = 0.014
        t0 = now()
        last_pt = (start_x, start_y)
        while True:
            if is_stopped() or not is_ready():
                return False
            elapsed = now() - t0
            if elapsed <= 0.0:
                if slp(min(step_interval, duration_s)) is False:
                    return False
                continue
            u = min(1.0, elapsed / duration_s)
            ratio = 1.0 - (1.0 - u) ** 3
            nx = round(start_x + (sx2 - start_x) * ratio)
            ny = round(start_y + (sy2 - start_y) * ratio)
            if (nx, ny) != last_pt or u >= 1.0:
                if not controller.post_touch_move(nx, ny, contact).wait().succeeded:
                    return False
                last_pt = (nx, ny)
            if u >= 1.0:
                break
            remaining = duration_s - (now() - t0)
            if remaining > 0.0:
                if slp(min(step_interval, remaining)) is False:
                    return False

        if last_pt != (sx2, sy2):
            if not controller.post_touch_move(sx2, sy2, contact).wait().succeeded:
                return False

        # Hold stationary at destination while LMB stays pressed so Unity ScrollRect decays
        # m_Velocity toward zero before OnEndDrag (preventing post-release inertial coasting).
        hold_deadline = now() + (hold_ms / 1000.0)
        while True:
            if is_stopped() or not is_ready():
                return False
            remaining = hold_deadline - now()
            if remaining <= 0.0:
                break
            if slp(min(0.025, remaining)) is False:
                return False

        return not is_stopped() and bool(is_ready())
    finally:
        if pressed or down_attempted:
            still_ready = bool(is_ready())
            released = False
            if still_ready:
                try:
                    released = bool(controller.post_touch_up(contact).wait().succeeded)
                except (OSError, RuntimeError, ValueError):
                    released = False
            if not released and release_fallback is not None:
                release_fallback()
            elif not released and not still_ready:
                try:
                    controller.post_touch_up(contact).wait()
                except (OSError, RuntimeError, ValueError):
                    pass


def scroll_controller(
    controller,
    x: int,
    y: int,
    dx: int = 0,
    dy: int = -120,
    *,
    steps: int = 1,
    step_interval: float = 0.025,
    stopped=None,
    ready=None,
    sleep_fn=None,
) -> bool:
    """Hover `(x, y)` inside the target scroll viewport and send foreground mouse-wheel ticks (zero inertia)."""
    is_stopped = stopped or (lambda: False)
    is_ready = ready or (lambda: True)
    slp = sleep_fn or wall_time.sleep

    if is_stopped() or not is_ready() or not hasattr(controller, "post_scroll"):
        return False

    sx = max(0, min(1279, int(x)))
    sy = max(0, min(719, int(y)))
    if hasattr(controller, "post_touch_move"):
        if not controller.post_touch_move(sx, sy).wait().succeeded:
            return False
        # Give Unity EventSystem ~2 frames to update pointer hover over the scrollable viewport.
        if slp(0.03) is False or is_stopped() or not is_ready():
            return False

    repeat = max(1, min(12, int(steps or 1)))
    gap = max(0.0, min(0.2, float(step_interval)))
    scroll_dx = int(dx)
    scroll_dy = int(dy)
    for idx in range(repeat):
        if is_stopped() or not is_ready():
            return False
        if not controller.post_scroll(scroll_dx, scroll_dy).wait().succeeded:
            return False
        if idx + 1 < repeat and gap > 0.0:
            if slp(gap) is False:
                return False

    return not is_stopped() and bool(is_ready())


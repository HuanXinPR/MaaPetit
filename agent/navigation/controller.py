from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import logging
import os
import re
import time as wall_time
from task_control import task_time as time

from .bg_input import (
    BACKGROUND_INPUT_MODES,
    CAMERA_STEP_INTERVAL_S,
    DEFAULT_SEND_TIMEOUT_MS,
    MOUSE_BUTTON_MESSAGES,
    MOUSE_XBUTTON_IDS,
    SMTO_SAFE_FLAGS,
    activate_window_no_zorder,
    bind_bg_user32,
    dispatch_window_message,
    input_window_text as _bg_input_window_text,
    key_message_pair,
    make_key_lparam,
    make_key_wparam,
    mouse_buttons_wparam,
    pack_lparam_point,
    plan_camera_steps,
    resolve_channel_api,
    window_under_cursor,
)
from .models import GameWindowClosed, NavigationError
from game_keys import Binding, GameKeys, MACRO_KEYS


MAX_CAMERA_PIXELS = 8192
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSEHWHEEL = 0x020E
_MK_LBUTTON = 0x0001
_MONITOR_DEFAULTTONEAREST = 2
_LOGGER = logging.getLogger(__name__)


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
        self._bg_keys_held: set[int] = set()
        self._bg_buttons_held: dict[int, int] = {}
        self._bg_cursor_xy: tuple[int, int] | None = None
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
        bind_bg_user32(self.user32)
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
        """当前会话已启用后台模式且截图方式支持后台采集时返回 True。"""
        if self.capture_requires_foreground:
            return False
        from task_control import active_session
        session = active_session()
        if session is None:
            return False
        fn = getattr(session, "background_allowed", None)
        return bool(fn()) if callable(fn) else bool(getattr(session, "background_mode", lambda: False)())

    def check(self):
        if self.stopped():
            raise NavigationError("已停止导航。")
        from task_control import active_session
        session = active_session()
        if session is not None:
            if self.allow_background_input():
                # 后台模式下仅在窗口最小化时暂停等待，绝不切前台或因失焦暂停。
                session.wait(self, require_foreground=False, allow_background=True)
            else:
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

    def _active_input_settings(self) -> tuple[str, str]:
        """读取当前会话的 `(input_mode, message_api)`；无会话或前台模式下回退 `('bg_cursor', api)` 保单测兼容。"""
        from task_control import active_session

        session = active_session()
        if session is None:
            return ("bg_cursor", "auto")
        mode = session.input_mode() if callable(getattr(session, "input_mode", None)) else "bg_cursor"
        api = session.message_api() if callable(getattr(session, "message_api", None)) else "auto"
        return (mode if mode in BACKGROUND_INPUT_MODES else "bg_cursor", api)

    def _resolve_bg_mode_api(
        self,
        mode: str | None,
        message_api: str | None,
        *,
        with_cursor_pos: bool | None = None,
    ) -> tuple[str, str]:
        """解析本次后台操作使用的输入模式与消息 API（显式 `with_cursor_pos=False` 强制纯消息模式）。"""
        default_mode, default_api = self._active_input_settings()
        eff_api = default_api if message_api is None else str(message_api).strip().lower()
        if mode is not None:
            eff_mode = str(mode).strip().lower()
            if eff_mode not in BACKGROUND_INPUT_MODES:
                raise ValueError(f"不支持的后台输入模式：{mode!r}（可选：{', '.join(BACKGROUND_INPUT_MODES)}）。")
            return (eff_mode, eff_api)
        if with_cursor_pos is False:
            # 仅作内部纯消息签名兼容保留，不再作为对外 InputMode 配置值暴露。
            return ("_pure_msg", eff_api)
        if with_cursor_pos is True:
            return ("bg_cursor", eff_api)
        return (default_mode, eff_api)

    def _client_point_coords(
        self,
        x,
        y,
        *,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> tuple[int, int, int] | None:
        """仅按 `GetClientRect` 缩放客户区坐标，跳过工作区裁剪（供移窗与纯消息模式使用）。"""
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
            return (pack_lparam_point(cx, cy), cx, cy)

    def _send_window_message(
        self,
        msg: int,
        wparam: int,
        lparam: int,
        error_label: str,
        *,
        api: str = "send",
        allow_post_fallback: bool = False,
        ignore_stop: bool = False,
    ) -> bool:
        return dispatch_window_message(
            self.user32,
            self.hwnd,
            msg,
            wparam,
            lparam,
            error_label,
            api=api,
            timeout_ms=DEFAULT_SEND_TIMEOUT_MS,
            flags=SMTO_SAFE_FLAGS,
            allow_post_fallback=allow_post_fallback,
            ignore_stop=ignore_stop,
            stopped=self.stopped,
        )

    def _wake_background_window(self, pause=None, *, message_api: str | None = None) -> bool:
        """Notify an unfocused Unity window via WM_ACTIVATE + WM_SETFOCUS without stealing OS focus."""
        if not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if not self.foreground():
            _, eff_api = self._active_input_settings()
            act_api = resolve_channel_api(eff_api if message_api is None else message_api, "activate")
            if not activate_window_no_zorder(
                self.user32,
                self.hwnd,
                api=act_api,
                with_setfocus=True,
                timeout_ms=DEFAULT_SEND_TIMEOUT_MS,
                allow_post_fallback=True,
                stopped=self.stopped,
            ):
                return False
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
            if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=check_work_area):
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

    def click_window_key(self, key, pause=None, seconds=.05, *, message_api: str | None = None):
        """Post/send an atomic window-scoped key pulse normalized for Unity 6+."""
        if type(key) is not int or not 0 < key < 256 or not .01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        _, default_api = self._active_input_settings()
        key_api = resolve_channel_api(default_api if message_api is None else message_api, "key")
        # 在同一消息突发内连续投递 WM_ACTIVATE + WM_SETFOCUS + WM_KEYDOWN，防 Unity 帧边界清除焦点。
        if not self.foreground():
            activate_window_no_zorder(
                self.user32,
                self.hwnd,
                api=key_api,
                with_setfocus=True,
                allow_post_fallback=True,
                stopped=self.stopped,
            )
        wparam = make_key_wparam(key)
        is_alt = key in (0x12, 0xA4, 0xA5)
        down_lp = make_key_lparam(self.user32, key, key_up=False, alt_down=is_alt)
        # 原生 WM_SYSKEYUP 仅在仍有其他 Alt 键处于按下态时置位 bit 29。
        other_alt_held = bool((set(getattr(self, "_bg_keys_held", ())) - {key}) & {0x12, 0xA4, 0xA5})
        up_lp = make_key_lparam(self.user32, key, key_up=True, alt_down=other_alt_held)
        down_msg, up_msg = key_message_pair(key)
        if not self._send_window_message(
            down_msg, wparam, down_lp, "后台按键", api=key_api, allow_post_fallback=(key_api == "send")
        ):
            return False
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            if self.user32.IsWindow(self.hwnd):
                self._send_window_message(
                    up_msg,
                    wparam,
                    up_lp,
                    "后台按键释放",
                    api=key_api,
                    allow_post_fallback=True,
                    ignore_stop=True,
                )

    def click_window_pos(
        self,
        x,
        y,
        pause=None,
        seconds=.06,
        *,
        with_cursor_pos: bool | None = None,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
        mode: str | None = None,
        message_api: str | None = None,
    ):
        """按当前后台输入模式（`bg_cursor` / `bg_window_move`）投递左键点击。"""
        if not .01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api, with_cursor_pos=with_cursor_pos)
        mouse_api = resolve_channel_api(eff_api, "mouse")
        key_api = resolve_channel_api(eff_api, "key")
        use_cursor = eff_mode == "bg_cursor"
        use_win_move = eff_mode == "bg_window_move"

        if use_cursor:
            coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
            if coords is None:
                return False
            lparam, screen_x, screen_y, cx, cy = coords
        else:
            # 移窗与纯消息模式不移动 OS 光标，跳过原屏幕位置的工作区裁剪限制。
            ccoords = self._client_point_coords(x, y, ref_size=ref_size)
            if ccoords is None:
                return False
            lparam, cx, cy = ccoords
            screen_x = screen_y = 0

        if not self._wake_background_window(pause, message_api=eff_api):
            return False
        alt_down_lp = make_key_lparam(self.user32, 18, key_up=False, alt_down=True) if hold_alt else 0
        alt_up_lp = make_key_lparam(self.user32, 18, key_up=True, alt_down=True) if hold_alt else 0
        alt_sent = False

        def _dispatch_click(cursor_lease=None) -> bool:
            nonlocal alt_sent
            try:
                if hold_alt:
                    self._send_window_message(
                        0x0104, 18, alt_down_lp, "后台 Alt 按下", api=key_api, allow_post_fallback=True
                    )
                    alt_sent = True
                    wall_time.sleep(0.045)
                if use_cursor or use_win_move:
                    wall_time.sleep(0.002)
                if not self._send_window_message(
                    _WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", api=mouse_api, allow_post_fallback=True
                ):
                    return False
                # 给未聚焦 Unity EventSystem / InputSystem 留出刷新悬停坐标的窗口期。
                wall_time.sleep(0.06 if (use_cursor or use_win_move) else 0.01)
                if cursor_lease is not None and hasattr(cursor_lease, "renew"):
                    cursor_lease.renew(350)
                if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lparam, "后台鼠标点击", api=mouse_api):
                    return False
                try:
                    if use_cursor or use_win_move:
                        wall_time.sleep(seconds)
                        pressed = not self.stopped()
                    else:
                        pressed = bool(pause(seconds)) if pause is not None else (wall_time.sleep(seconds), not self.stopped())[1]
                finally:
                    # 必须在 window_under_cursor 复位窗口之前发出 WM_LBUTTONUP。
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, lparam, "后台鼠标点击释放", api=mouse_api, allow_post_fallback=True, ignore_stop=True
                    )
                if use_cursor or use_win_move:
                    wall_time.sleep(0.025)
                    return pressed and not self.stopped()
                return pressed
            finally:
                if alt_sent and self.user32.IsWindow(self.hwnd):
                    self._send_window_message(
                        0x0105, 18, alt_up_lp, "后台 Alt 释放", api=key_api, allow_post_fallback=True, ignore_stop=True
                    )

        if use_cursor:
            with self._borrowed_cursor(screen_x, screen_y, enabled=True, lease_ms=450) as cursor_ok:
                if not cursor_ok:
                    return False
                return _dispatch_click(cursor_ok)
        if use_win_move:
            with window_under_cursor(
                self.user32, self.hwnd, cx, cy, per_monitor_dpi=self._per_monitor_dpi
            ) as wm_handle:
                if wm_handle is None:
                    return False
                return _dispatch_click(None)
        return _dispatch_click(None)

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
        mode: str | None = None,
        message_api: str | None = None,
    ) -> bool:
        """按当前后台输入模式（`bg_cursor` / `bg_window_move`）投递平滑拖拽。"""
        if self.stopped() or not self.capturable():
            return False
        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api)
        mouse_api = resolve_channel_api(eff_api, "mouse")
        use_cursor = eff_mode == "bg_cursor"
        use_win_move = eff_mode == "bg_window_move"

        if use_cursor:
            c0 = self._window_point_coords(begin[0], begin[1], ref_size=ref_size, check_work_area=True)
            c1 = self._window_point_coords(end[0], end[1], ref_size=ref_size, check_work_area=True)
            if c0 is None or c1 is None:
                return False
            lp0, sx0, sy0, cx0, cy0 = c0
            lp1, sx1, sy1, cx1, cy1 = c1
        else:
            c0_c = self._client_point_coords(begin[0], begin[1], ref_size=ref_size)
            c1_c = self._client_point_coords(end[0], end[1], ref_size=ref_size)
            if c0_c is None or c1_c is None:
                return False
            lp0, cx0, cy0 = c0_c
            lp1, cx1, cy1 = c1_c
            sx0 = sy0 = sx1 = sy1 = 0

        if not self._wake_background_window(message_api=eff_api):
            return False
        duration_s = max(0.08, min(1.5, float(duration_ms or 160) / 1000.0))
        hold_s = max(0.0, min(1.0, float(end_hold_ms or 0) / 1000.0))
        use_eased = hold_s > 0.0

        def _run_drag(cursor_lease=None, wm_handle=None) -> bool:
            last_lp = lp0
            pressed = False
            wall_time.sleep(0.002)
            if not self._send_window_message(
                _WM_MOUSEMOVE, 0, lp0, "后台拖动起点", api=mouse_api, allow_post_fallback=True
            ):
                return False
            wall_time.sleep(0.02)
            if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lp0, "后台拖动按下", api=mouse_api):
                return False
            pressed = True
            try:
                wall_time.sleep(0.015)

                def _move_bg(cx: int, cy: int, sx: int, sy: int) -> bool:
                    nonlocal last_lp
                    if use_cursor:
                        if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=True):
                            return False
                        cursor_lease.renew(400)
                        with self._per_monitor_dpi():
                            self.user32.SetCursorPos(sx, sy)
                    elif use_win_move:
                        if wm_handle.move_client_point(cx, cy) is None:
                            return False
                    last_lp = pack_lparam_point(cx, cy)
                    return self._send_window_message(
                        _WM_MOUSEMOVE, _MK_LBUTTON, last_lp, "后台拖动轨迹", api=mouse_api, allow_post_fallback=True
                    )

                start_cx, start_cy, start_sx, start_sy = cx0, cy0, sx0, sy0
                dist_px = ((end[0] - begin[0]) ** 2 + (end[1] - begin[1]) ** 2) ** 0.5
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

                if last_lp != lp1:
                    if not _move_bg(cx1, cy1, sx1, sy1):
                        return False

                if hold_s > 0.0:
                    hold_deadline = wall_time.monotonic() + hold_s
                    while True:
                        if self.stopped() or not self.capturable():
                            return False
                        if cursor_lease is not None:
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
                    # 必须在 window_under_cursor 退出复位窗口之前释放左键。
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, last_lp, "后台拖动释放", api=mouse_api, allow_post_fallback=True, ignore_stop=True
                    )
                    wall_time.sleep(0.02)

        if use_cursor:
            with self._borrowed_cursor(sx0, sy0, enabled=True, lease_ms=500) as cursor_lease:
                if not cursor_lease:
                    return False
                return _run_drag(cursor_lease=cursor_lease)
        if use_win_move:
            with window_under_cursor(
                self.user32, self.hwnd, cx0, cy0, per_monitor_dpi=self._per_monitor_dpi
            ) as wm_handle:
                if wm_handle is None:
                    return False
                return _run_drag(wm_handle=wm_handle)
        return _run_drag()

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
        mode: str | None = None,
        message_api: str | None = None,
    ) -> bool:
        """按当前后台输入模式（`bg_cursor` / `bg_window_move`）投递滚轮消息。"""
        if self.stopped() or not self.capturable():
            return False
        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api)
        mouse_api = resolve_channel_api(eff_api, "mouse")
        use_cursor = eff_mode == "bg_cursor"
        use_win_move = eff_mode == "bg_window_move"

        if use_cursor:
            coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
            if coords is None:
                return False
            lparam, screen_x, screen_y, cx, cy = coords
        else:
            ccoords = self._client_point_coords(x, y, ref_size=ref_size)
            if ccoords is None:
                return False
            lparam, cx, cy = ccoords
            screen_x, screen_y = cx, cy
            if not use_win_move:
                with self._per_monitor_dpi():
                    pt = wintypes.POINT(cx, cy)
                    if self.user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
                        screen_x, screen_y = int(pt.x), int(pt.y)

        if not self._wake_background_window(message_api=eff_api):
            return False
        repeat = max(1, min(12, int(steps or 1)))
        gap = max(0.0, min(0.2, float(step_interval)))

        def _dispatch_scroll(screen_lparam: int, cursor_ok=None) -> bool:
            wall_time.sleep(0.002)
            if not self._send_window_message(
                _WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", api=mouse_api, allow_post_fallback=True
            ):
                return False
            wall_time.sleep(0.04)
            for idx in range(repeat):
                if self.stopped() or not self.capturable():
                    return False
                if cursor_ok is not None and hasattr(cursor_ok, "renew"):
                    cursor_ok.renew(350)
                if dy:
                    delta_y = max(-32768, min(32767, round(dy)))
                    if not self._send_window_message(
                        _WM_MOUSEWHEEL, (delta_y & 0xFFFF) << 16, screen_lparam, "后台滚轮消息", api=mouse_api
                    ):
                        return False
                if dx:
                    delta_x = max(-32768, min(32767, round(dx)))
                    if not self._send_window_message(
                        _WM_MOUSEHWHEEL, (delta_x & 0xFFFF) << 16, screen_lparam, "后台横向滚轮消息", api=mouse_api
                    ):
                        return False
                if idx + 1 < repeat and gap > 0.0:
                    wall_time.sleep(gap)
            wall_time.sleep(0.03)
            return not self.stopped()

        if use_cursor:
            with self._borrowed_cursor(screen_x, screen_y, enabled=True, lease_ms=450) as cursor_ok:
                if not cursor_ok:
                    return False
                return _dispatch_scroll(pack_lparam_point(screen_x, screen_y), cursor_ok)
        if use_win_move:
            with window_under_cursor(
                self.user32, self.hwnd, cx, cy, per_monitor_dpi=self._per_monitor_dpi
            ) as wm_handle:
                if wm_handle is None:
                    return False
                # WM_MOUSEWHEEL 的 lParam 为屏幕坐标；移窗后目标客户区像素正位于实时光标下方。
                return _dispatch_scroll(pack_lparam_point(wm_handle.cursor_x, wm_handle.cursor_y))
        return _dispatch_scroll(pack_lparam_point(screen_x, screen_y))

    @property
    def generation(self):
        from task_control import active_session
        session = active_session()
        return session.generation if session else 0

    def bg_left_down(self) -> bool:
        """Hold Left Mouse via window message without stealing focus or moving the cursor.

        Used by background fishing reel where Unity reads button state directly without
        requiring screen cursor positioning.
        """
        if self.stopped() or not self.capturable():
            return False
        if self._bg_left_held:
            return True
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return False
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return False
        cx = width // 2
        cy = height // 2
        lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
        if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, 0, lparam):
            return False
        if not self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, _MK_LBUTTON, lparam):
            return False
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        return True

    def _post_bg_left_up(self, lparam: int) -> bool:
        """Post `WM_LBUTTONUP` with one retry; retain pending held state if both attempts fail."""
        if not self.user32.IsWindow(self.hwnd):
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if not posted:
            posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if posted:
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        _LOGGER.warning(
            "Background PostMessageW WM_LBUTTONUP failed (hwnd=%s, lparam=0x%x); keeping held state for retry.",
            self.hwnd,
            lparam,
        )
        return False

    def bg_left_up(self) -> bool:
        """Release any background Left Mouse hold posted by `bg_left_down`."""
        if not self._bg_left_held:
            return True
        ok = self._post_bg_left_up(self._bg_left_lparam)
        if ok:
            held_btns = getattr(self, "_bg_buttons_held", None)
            if held_btns is not None:
                held_btns.pop(0, None)
        return ok

    def bg_key_down(self, key: int, *, message_api: str | None = None) -> bool:
        """向目标窗口投递后台按键按下并登记到 `_bg_keys_held`（`release()` 自动防卡键）。"""
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        held_keys = getattr(self, "_bg_keys_held", None)
        if held_keys is None:
            held_keys = self._bg_keys_held = set()
        if key in held_keys:
            return True
        _, default_api = self._active_input_settings()
        key_api = resolve_channel_api(default_api if message_api is None else message_api, "key")
        if not self.foreground():
            activate_window_no_zorder(
                self.user32, self.hwnd, api=key_api, with_setfocus=True, allow_post_fallback=True, stopped=self.stopped
            )
        down_msg, _ = key_message_pair(key)
        wparam = make_key_wparam(key)
        alt_down = key in (0x12, 0xA4, 0xA5) or bool(held_keys & {0x12, 0xA4, 0xA5})
        lparam = make_key_lparam(self.user32, key, key_up=False, alt_down=alt_down)
        if not self._send_window_message(
            down_msg, wparam, lparam, "后台按键按下", api=key_api, allow_post_fallback=(key_api == "send")
        ):
            return False
        held_keys.add(key)
        return True

    def bg_key_up(self, key: int, *, message_api: str | None = None) -> bool:
        """释放已按下的后台按键（失败重试一次，仍失败保留登记状态待后续 `release()` 重试）。"""
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("后台按键参数无效。")
        held_keys = getattr(self, "_bg_keys_held", None)
        if held_keys is not None and key not in held_keys:
            return True
        if not self.user32.IsWindow(self.hwnd):
            if held_keys is not None:
                held_keys.discard(key)
            return True
        _, default_api = self._active_input_settings()
        key_api = resolve_channel_api(default_api if message_api is None else message_api, "key")
        _, up_msg = key_message_pair(key)
        wparam = make_key_wparam(key)
        # 释放 Alt 自身时，仅在仍有其他 Alt 键处于按下态时置位 bit 29。
        alt_down = bool((set(held_keys or ()) - {key}) & {0x12, 0xA4, 0xA5})
        lparam = make_key_lparam(self.user32, key, key_up=True, alt_down=alt_down)
        sent = self._send_window_message(
            up_msg, wparam, lparam, "后台按键释放", api=key_api, allow_post_fallback=True, ignore_stop=True
        )
        if not sent and self.user32.IsWindow(self.hwnd):
            sent = self._send_window_message(
                up_msg, wparam, lparam, "后台按键释放", api="post", ignore_stop=True
            )
        if sent:
            if held_keys is not None:
                held_keys.discard(key)
            return True
        _LOGGER.warning("后台按键释放失败（hwnd=%s, vk=%d），保留按住状态待后续重试。", self.hwnd, key)
        return False

    def _current_bg_mouse_mask(self, *, add: int | None = None, remove: int | None = None) -> int:
        held = set(getattr(self, "_bg_buttons_held", None) or ())
        if getattr(self, "_bg_left_held", False):
            held.add(0)
        if add is not None:
            held.add(add)
        if remove is not None:
            held.discard(remove)
        return mouse_buttons_wparam(held)

    def bg_mouse_down(
        self,
        button: int = 0,
        x: int | float | None = None,
        y: int | float | None = None,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        message_api: str | None = None,
    ) -> bool:
        """通过纯窗口消息长按鼠标键（0..4 含侧键 X1/X2），不长期锁死实体鼠标或保持窗口偏移。"""
        if button not in MOUSE_BUTTON_MESSAGES:
            raise NavigationError("后台鼠标按键仅支持 0..4（左/右/中/X1/X2）。")
        if self.stopped() or not self.capturable():
            return False
        held_btns = getattr(self, "_bg_buttons_held", None)
        if held_btns is None:
            held_btns = self._bg_buttons_held = {}
        if button in held_btns or (button == 0 and self._bg_left_held):
            return True
        if x is not None and y is not None:
            ccoords = self._client_point_coords(x, y, ref_size=ref_size)
            if ccoords is None:
                return False
            lparam, cx, cy = ccoords
        else:
            rect = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
                return False
            width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)
            if width <= 0 or height <= 0:
                return False
            cx, cy = width // 2, height // 2
            lparam = pack_lparam_point(cx, cy)
        _, default_api = self._active_input_settings()
        eff_api = default_api if message_api is None else message_api
        mouse_api = resolve_channel_api(eff_api, "mouse")
        if not self.foreground():
            activate_window_no_zorder(
                self.user32,
                self.hwnd,
                api=resolve_channel_api(eff_api, "activate"),
                with_setfocus=True,
                allow_post_fallback=True,
                stopped=self.stopped,
            )
        down_msg, _, _ = MOUSE_BUTTON_MESSAGES[button]
        xbtn_hi = MOUSE_XBUTTON_IDS.get(button, 0) << 16
        move_wp = self._current_bg_mouse_mask()
        down_wp = xbtn_hi | self._current_bg_mouse_mask(add=button)
        if not self._send_window_message(
            _WM_MOUSEMOVE, move_wp, lparam, "后台鼠标移动", api=mouse_api, allow_post_fallback=True
        ):
            return False
        if not self._send_window_message(
            down_msg, down_wp, lparam, "后台鼠标按下", api=mouse_api, allow_post_fallback=(mouse_api == "send")
        ):
            return False
        held_btns[button] = lparam
        self._bg_cursor_xy = (cx, cy)
        if button == 0:
            self._bg_left_held = True
            self._bg_left_lparam = lparam
        return True

    def bg_mouse_up(self, button: int = 0, *, message_api: str | None = None) -> bool:
        """释放已按下的后台鼠标键（0..4 含侧键 X1/X2），失败自动重试一次并防卡键。"""
        if button not in MOUSE_BUTTON_MESSAGES:
            raise NavigationError("后台鼠标按键仅支持 0..4（左/右/中/X1/X2）。")
        held_btns = getattr(self, "_bg_buttons_held", None)
        if button == 0 and self._bg_left_held and (held_btns is None or 0 not in held_btns):
            return self.bg_left_up()
        if held_btns is None or button not in held_btns:
            return True
        lparam = held_btns[button]
        if not self.user32.IsWindow(self.hwnd):
            held_btns.pop(button, None)
            if button == 0:
                self._bg_left_held = False
                self._bg_left_lparam = 0
            return True
        _, default_api = self._active_input_settings()
        mouse_api = resolve_channel_api(default_api if message_api is None else message_api, "mouse")
        _, up_msg, _ = MOUSE_BUTTON_MESSAGES[button]
        up_wp = (MOUSE_XBUTTON_IDS.get(button, 0) << 16) | self._current_bg_mouse_mask(remove=button)
        sent = self._send_window_message(
            up_msg, up_wp, lparam, "后台鼠标释放", api=mouse_api, allow_post_fallback=True, ignore_stop=True
        )
        if not sent and self.user32.IsWindow(self.hwnd):
            sent = self._send_window_message(
                up_msg, up_wp, lparam, "后台鼠标释放", api="post", ignore_stop=True
            )
        if sent:
            held_btns.pop(button, None)
            if button == 0:
                self._bg_left_held = False
                self._bg_left_lparam = 0
            return True
        _LOGGER.warning("后台鼠标释放失败（hwnd=%s, button=%d, lparam=0x%x），保留按住状态待重试。", self.hwnd, button, lparam)
        return False

    def bg_click_mouse(
        self,
        button: int = 0,
        x: int | float | None = None,
        y: int | float | None = None,
        seconds: float = 0.05,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        mode: str | None = None,
        message_api: str | None = None,
    ) -> bool:
        """执行一次后台短按鼠标点击（支持 0..4 含侧键；指定坐标时按 `bg_cursor`/`bg_window_move` 定位，`finally` 必释放）。"""
        if button not in MOUSE_BUTTON_MESSAGES or not 0.01 <= seconds <= 1.0:
            raise NavigationError("后台鼠标点击参数无效。")
        if x is None or y is None:
            if not self.bg_mouse_down(button, message_api=message_api):
                return False
            try:
                wall_time.sleep(seconds)
                return not self.stopped()
            finally:
                self.bg_mouse_up(button, message_api=message_api)
        if self.stopped() or not self.capturable():
            return False
        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api)
        if eff_mode == "bg_cursor":
            coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
            if coords is None:
                return False
            _, sx, sy, cx, cy = coords
            with self._borrowed_cursor(sx, sy, enabled=True, lease_ms=450) as ok_c:
                if not ok_c or not self.bg_mouse_down(button, x=x, y=y, ref_size=ref_size, message_api=eff_api):
                    return False
                try:
                    wall_time.sleep(seconds)
                    return not self.stopped()
                finally:
                    self.bg_mouse_up(button, message_api=eff_api)
        ccoords = self._client_point_coords(x, y, ref_size=ref_size)
        if ccoords is None:
            return False
        _, cx, cy = ccoords
        with window_under_cursor(self.user32, self.hwnd, cx, cy, per_monitor_dpi=self._per_monitor_dpi) as wm_h:
            if wm_h is None or not self.bg_mouse_down(button, x=x, y=y, ref_size=ref_size, message_api=eff_api):
                return False
            try:
                wall_time.sleep(seconds)
                return not self.stopped()
            finally:
                self.bg_mouse_up(button, message_api=eff_api)

    @contextmanager
    def bg_hover_window_pos(
        self,
        x: int | float,
        y: int | float,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        lease_ms: int = 600,
        mode: str | None = None,
        message_api: str | None = None,
    ):
        """保持指针后台悬停至目标客户区点，待调用方完成按键释放后再归还光标或还原窗口。"""
        if self.stopped() or not self.capturable():
            yield False
            return
        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api)
        mouse_api = resolve_channel_api(eff_api, "mouse")
        btn_wp = self._current_bg_mouse_mask()
        if not self._wake_background_window(message_api=eff_api):
            yield False
            return
        if eff_mode == "bg_cursor":
            coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
            if coords is None:
                yield False
                return
            lparam, sx, sy, cx, cy = coords
            with self._borrowed_cursor(sx, sy, enabled=True, lease_ms=lease_ms) as ok_c:
                if not ok_c:
                    yield False
                    return
                ok = self._send_window_message(_WM_MOUSEMOVE, btn_wp, lparam, "后台悬停移动", api=mouse_api, allow_post_fallback=True)
                if ok:
                    self._bg_cursor_xy = (cx, cy)
                yield bool(ok)
            return
        ccoords = self._client_point_coords(x, y, ref_size=ref_size)
        if ccoords is None:
            yield False
            return
        lparam, cx, cy = ccoords
        with window_under_cursor(self.user32, self.hwnd, cx, cy, per_monitor_dpi=self._per_monitor_dpi) as wm_h:
            if wm_h is None:
                yield False
                return
            ok = self._send_window_message(_WM_MOUSEMOVE, btn_wp, lparam, "后台悬停移动", api=mouse_api, allow_post_fallback=True)
            if ok:
                self._bg_cursor_xy = (cx, cy)
            yield bool(ok)

    def bg_move_window_pos(
        self,
        x: int | float,
        y: int | float,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        mode: str | None = None,
        message_api: str | None = None,
    ) -> bool:
        """按当前 `bg_cursor`/`bg_window_move` 将指针后台悬停至目标客户区点（供工具轮盘切竿使用）。"""
        with self.bg_hover_window_pos(x, y, ref_size=ref_size, lease_ms=350, mode=mode, message_api=message_api) as hovered:
            if hovered:
                wall_time.sleep(0.025)
            return bool(hovered)

    def bg_mouse_delta(
        self,
        dx: int,
        dy: int,
        *,
        mode: str | None = None,
        message_api: str | None = None,
    ) -> bool:
        """按 `bg_cursor` 或 `bg_window_move` 分步投递相对指针位移（支持按住左键瞄准拖圈与边缘回中）。"""
        if type(dx) is not int or type(dy) is not int or abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > 300:
            return False
        if dx == 0 and dy == 0:
            return True
        if self.stopped() or not self.capturable():
            return False
        with self._per_monitor_dpi():
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return False
            width, height = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if width <= 4 or height <= 4:
            return False

        eff_mode, eff_api = self._resolve_bg_mode_api(mode, message_api)
        mouse_api = resolve_channel_api(eff_api, "mouse")
        steps = plan_camera_steps(dx, dy)
        mid_x, mid_y = width // 2, height // 2
        margin = min(24, max(2, min(width, height) // 10))
        prev_xy = getattr(self, "_bg_cursor_xy", None)
        if prev_xy is not None and margin <= prev_xy[0] < width - margin and margin <= prev_xy[1] < height - margin:
            cx, cy = int(prev_xy[0]), int(prev_xy[1])
        else:
            cx, cy = mid_x, mid_y
        btn_wp = self._current_bg_mouse_mask()
        if not self._wake_background_window(message_api=eff_api):
            return False

        def _post_mm(px: int, py: int) -> bool:
            return self._send_window_message(
                _WM_MOUSEMOVE, btn_wp, pack_lparam_point(px, py), "后台视角移动", api=mouse_api, allow_post_fallback=True
            )

        if eff_mode == "bg_cursor":
            with self._per_monitor_dpi():
                origin = wintypes.POINT(0, 0)
                if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
                    return False
                ox, oy = int(origin.x), int(origin.y)
            if not self._screen_point_clickable(ox + cx, oy + cy, margin_px=2, check_work_area=True):
                cx, cy = mid_x, mid_y
                if not self._screen_point_clickable(ox + cx, oy + cy, margin_px=2, check_work_area=True):
                    return False
            with self._borrowed_cursor(ox + cx, oy + cy, enabled=True, lease_ms=500) as lease:
                if not lease:
                    return False
                if not _post_mm(cx, cy):
                    return False
                for step_dx, step_dy in steps:
                    if self.stopped() or not self.capturable():
                        return False
                    nx, ny = cx + step_dx, cy + step_dy
                    if nx < margin or nx >= width - margin or ny < margin or ny >= height - margin:
                        cx, cy = mid_x, mid_y
                        with self._per_monitor_dpi():
                            self.user32.SetCursorPos(ox + cx, oy + cy)
                        if not _post_mm(cx, cy):
                            return False
                        nx = max(0, min(width - 1, cx + step_dx))
                        ny = max(0, min(height - 1, cy + step_dy))
                    if hasattr(lease, "renew"):
                        lease.renew(400)
                    with self._per_monitor_dpi():
                        self.user32.SetCursorPos(ox + nx, oy + ny)
                    if not _post_mm(nx, ny):
                        return False
                    cx, cy = nx, ny
                    self._bg_cursor_xy = (cx, cy)
                    wall_time.sleep(CAMERA_STEP_INTERVAL_S)
            return not self.stopped()

        # bg_window_move：绝不移动实体鼠标，通过连续平移游戏窗口产生相对光标位移，finally 必还原原位。
        with window_under_cursor(self.user32, self.hwnd, cx, cy, per_monitor_dpi=self._per_monitor_dpi) as wm_h:
            if wm_h is None:
                return False
            if not _post_mm(cx, cy):
                return False
            for step_dx, step_dy in steps:
                if self.stopped() or not self.capturable():
                    return False
                nx, ny = cx + step_dx, cy + step_dy
                if nx < margin or nx >= width - margin or ny < margin or ny >= height - margin:
                    cx, cy = mid_x, mid_y
                    if wm_h.move_client_point(cx, cy) is None or not _post_mm(cx, cy):
                        return False
                    nx = max(0, min(width - 1, cx + step_dx))
                    ny = max(0, min(height - 1, cy + step_dy))
                if wm_h.move_client_point(nx, ny) is None or not _post_mm(nx, ny):
                    return False
                cx, cy = nx, ny
                self._bg_cursor_xy = (cx, cy)
                wall_time.sleep(CAMERA_STEP_INTERVAL_S)
        return not self.stopped()

    def input_window_text(
        self,
        text: str,
        char_delay_s: float = 0.01,
        *,
        message_api: str | None = None,
    ) -> bool:
        """向目标窗口后台逐字符投递 `WM_CHAR`（支持 BMP 与 UTF-16 代理对）。"""
        _, default_api = self._active_input_settings()
        char_api = resolve_channel_api(default_api if message_api is None else message_api, "char")
        return _bg_input_window_text(
            self.user32,
            self.hwnd,
            text,
            api=char_api,
            char_delay_s=char_delay_s,
            timeout_ms=DEFAULT_SEND_TIMEOUT_MS,
            stopped=self.stopped,
        )

    def release(self):
        # Maa Seize's key_up can refocus the game. Direct ups on focus loss avoid
        # stealing focus while still preventing globally stuck movement keys.
        for key in list(self.held):
            self.release_key(key)
        for button in list(self.buttons):
            self.release_mouse(button)
        for key in list(getattr(self, "_bg_keys_held", ())):
            try:
                self.bg_key_up(key)
            except NavigationError as err:
                _LOGGER.warning("release() 释放后台按键 vk=%s 失败：%s", key, err)
        for button in list(getattr(self, "_bg_buttons_held", ())):
            try:
                self.bg_mouse_up(button)
            except NavigationError as err:
                _LOGGER.warning("release() 释放后台鼠标 button=%s 失败：%s", button, err)
        self.bg_left_up()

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
        # SendInput only delivers WM_LBUTTONUP to the currently focused window;
        # post WM_LBUTTONUP directly to the backgrounded game HWND as well so
        # switching windows to stop an aiming/reeling/dragging task cannot leave LMB stuck.
        if button == 0 and self.user32.IsWindow(self.hwnd):
            lparam = self._bg_left_lparam
            if not lparam:
                rect = ctypes.wintypes.RECT()
                if self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
                    cx = max(1, (rect.right - rect.left) // 2)
                    cy = max(1, (rect.bottom - rect.top) // 2)
                    lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
            self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam)

    def click_mouse(self, button, seconds=.05):
        """Pulse a scene button without moving the cursor or releasing movement."""
        if button not in (0, 1, 2, 3, 4) or not .01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        self.check()
        if self.allow_background_input():
            held_btns = getattr(self, "_bg_buttons_held", None) or {}
            if button in held_btns or (button == 0 and self._bg_left_held):
                raise NavigationError("该鼠标按键正在按住，不能重复点击。")
            return bool(self.bg_click_mouse(button, seconds=seconds))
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
        self._up(binding)

    def _up(self, binding):
        held_bg_keys = getattr(self, "_bg_keys_held", None) or ()
        held_bg_btns = getattr(self, "_bg_buttons_held", None) or ()
        # 优先按实际按下通道释放，避免中途切焦点/切模式导致卡键。
        if binding.kind == "mouse":
            if binding.code in held_bg_btns or (binding.code == 0 and self._bg_left_held):
                self.bg_mouse_up(binding.code)
                return
            if binding.code in self.buttons and self.allow_background_input():
                self.release_mouse(binding.code)
                return
            self.check()
            if binding.code in self.buttons:
                self.mouse_up(binding.code)
            return
        if binding.code in held_bg_keys:
            self.bg_key_up(binding.code)
            return
        if binding.code in self.held and self.allow_background_input():
            self.release_key(binding.code)
            return
        self.check()
        if binding.code in self.held:
            if not self.controller.post_key_up(binding.code).wait().succeeded:
                raise NavigationError("按键释放失败。")
            self.held.discard(binding.code)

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
        held_bg_btns = getattr(self, "_bg_buttons_held", None) or ()
        if button in held_bg_btns or (button == 0 and self._bg_left_held):
            self.bg_mouse_up(button)
            return
        if button not in self.buttons:
            raise NavigationError("鼠标按键尚未按下。")
        if self.allow_background_input():
            self.release_mouse(button)
            return
        self.check()
        if not self.controller.post_touch_up(button).wait().succeeded:
            raise NavigationError("鼠标动作释放失败。")
        self.buttons.discard(button)

    def wait(self, seconds, *, restore=True):
        if not 0 <= seconds <= 8:
            raise NavigationError("动作等待时间超出限制。")
        keys = set(self.held) | set(getattr(self, "_bg_keys_held", ()))
        buttons = set(self.buttons) | set(getattr(self, "_bg_buttons_held", ()))
        if getattr(self, "_bg_left_held", False):
            buttons.add(0)
        generation = self.generation
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            self.check()
            if restore and self.generation != generation:
                generation = self.generation
                # 恢复暂停前按住的键鼠；_down/mouse_down 会自动按当前前/后台模式路由。
                for key in keys:
                    self._down(Binding("key", key))
                for button in buttons:
                    self.mouse_down(button)
            time.sleep(min(.05, max(0, deadline-time.monotonic())))


def relative_camera(controller, dx: int, dy: int) -> bool:
    """投递 3D 相对视角位移：前台优先 Maa 原生接口，后台模式经 `bg_mouse_delta`（借光标/移窗）投递。"""
    if (type(dx) is not int or type(dy) is not int
            or abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > 300):
        return False
    from task_control import active_session
    session = active_session()
    adapter = None
    if session is not None and getattr(session, "adapter", None) is not None:
        if getattr(session.adapter, "controller", None) is controller:
            adapter = session.adapter
    if adapter is None and session is not None:
        # 优先复用同 controller 已注册的 ForegroundInput，共享 _bg_left_held / _bg_buttons_held / _bg_cursor_xy。
        for reg in list(getattr(session, "inputs", ())):
            if getattr(reg, "controller", None) is controller:
                adapter = reg
                break
    if adapter is None:
        adapter = ForegroundInput(controller, session.stopped if session is not None else (lambda: False))
        if session is not None and getattr(session, "adapter", None) is None:
            session.adapter = adapter
    if adapter.allow_background_input():
        if session is not None and not getattr(session, "_bg_cam_warned", False):
            session._bg_cam_warned = True
            try:
                session.notify(
                    "当前以后台借光标/移窗 WM_MOUSEMOVE 投递视角移动；"
                    "若游戏仅响应前台 RawInput 导致视角不动，请切回「前台输入」。"
                )
            except Exception:
                pass
        adapter.check()
        return bool(adapter.bg_mouse_delta(dx, dy))
    if session is not None:
        adapter.check()
    if not adapter.foreground():
        return False
    if controller.post_relative_move(dx, dy).wait().succeeded:
        return True
    if session is not None:
        adapter.check()
    if not adapter.foreground():
        return False
    return send_mouse(adapter.user32, 0x0001, dx=dx, dy=dy)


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
        # Keep down_attempted=True even if wait().succeeded is False so finally idempotently releases LMB.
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




"""纯标准库 `ctypes` Win32 后台输入原语（零第三方依赖、零注入、零驱动 Hook）。

基于原生 `ctypes` 与标准 Win32 消息实现，兼容 Unity 6+ 按键消息格式：
- `make_key_wparam` / `make_key_lparam`：补齐 scan code、extended flag 与左右修饰键归一化；
- `dispatch_window_message`：统一异步 `PostMessageW` 与带 `SMTO_ABORTIFHUNG | SMTO_BLOCK` 的 `SendMessageTimeoutW`；
- `activate_window_no_zorder`：静默发 `WM_ACTIVATE`/`WM_SETFOCUS`，不抢前台、不改 Z 序、绝不改透明度；
- `window_under_cursor`：不移动用户实体鼠标，静默平移目标客户区像素至光标下方，`finally` 必还原（失败重试一次）。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes
import logging
import math
import struct
import time as wall_time
from typing import Any

from .models import NavigationError

_LOGGER = logging.getLogger(__name__)

# 输入模式与后台消息 API 枚举常量（对应 options/Input.json 的 3 个输入模式）。
INPUT_MODES: tuple[str, ...] = ("foreground", "bg_cursor", "bg_window_move")
BACKGROUND_INPUT_MODES: tuple[str, ...] = ("bg_cursor", "bg_window_move")
MESSAGE_APIS: tuple[str, ...] = ("auto", "post", "send")
MESSAGE_CHANNELS: tuple[str, ...] = ("mouse", "key", "char", "activate")

WM_ACTIVATE, WM_SETFOCUS, WA_ACTIVE = 0x0006, 0x0007, 1
WM_KEYDOWN, WM_KEYUP, WM_CHAR, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0100, 0x0101, 0x0102, 0x0104, 0x0105
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
WM_RBUTTONDOWN, WM_RBUTTONUP = 0x0204, 0x0205
WM_MBUTTONDOWN, WM_MBUTTONUP = 0x0207, 0x0208
WM_MOUSEWHEEL, WM_MOUSEHWHEEL = 0x020A, 0x020E
WM_XBUTTONDOWN, WM_XBUTTONUP = 0x020B, 0x020C
MK_LBUTTON, MK_RBUTTON, MK_MBUTTON = 0x0001, 0x0002, 0x0010
MK_XBUTTON1, MK_XBUTTON2 = 0x0020, 0x0040
XBUTTON1, XBUTTON2 = 1, 2
CAMERA_STEP_INTERVAL_S = 0.008

# 鼠标按键编号映射：0=左、1=右、2=中、3=X1、4=X2 -> (down_msg, up_msg, mk_flag)。
MOUSE_BUTTON_MESSAGES: dict[int, tuple[int, int, int]] = {
    0: (WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON),
    1: (WM_RBUTTONDOWN, WM_RBUTTONUP, MK_RBUTTON),
    2: (WM_MBUTTONDOWN, WM_MBUTTONUP, MK_MBUTTON),
    3: (WM_XBUTTONDOWN, WM_XBUTTONUP, MK_XBUTTON1),
    4: (WM_XBUTTONDOWN, WM_XBUTTONUP, MK_XBUTTON2),
}
MOUSE_BUTTON_MK_FLAGS: dict[int, int] = {
    0: MK_LBUTTON, 1: MK_RBUTTON, 2: MK_MBUTTON, 3: MK_XBUTTON1, 4: MK_XBUTTON2,
}
MOUSE_XBUTTON_IDS: dict[int, int] = {3: XBUTTON1, 4: XBUTTON2}

# SendMessageTimeoutW 安全标志：窗口假死立即放弃 + 阻塞期间禁止同线程重入。
SMTO_BLOCK, SMTO_ABORTIFHUNG = 0x0001, 0x0002
SMTO_SAFE_FLAGS = SMTO_ABORTIFHUNG | SMTO_BLOCK
ERROR_TIMEOUT = 1460
DEFAULT_SEND_TIMEOUT_MS = 1500

# 扩展键（lParam bit 24）：仅靠 MapVirtualKeyW 在部分键盘布局下会漏判，需与静态表取并集。
EXTENDED_KEY_VKS: frozenset[int] = frozenset({
    0x21, 0x22, 0x23, 0x24,  # VK_PRIOR, VK_NEXT, VK_END, VK_HOME
    0x25, 0x26, 0x27, 0x28,  # VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN
    0x2D, 0x2E,              # VK_INSERT, VK_DELETE
    0x5B, 0x5C, 0x5D,        # VK_LWIN, VK_RWIN, VK_APPS
    0x6F, 0x90,              # VK_DIVIDE, VK_NUMLOCK
    0xA3, 0xA5,              # VK_RCONTROL, VK_RMENU
})

# Unity 6+ 窗口消息处理器按通用修饰键 wParam 分发，左右修饰键需归一化。
MESSAGE_KEY_WPARAMS: dict[int, int] = {
    0xA0: 0x10, 0xA1: 0x10,  # L/R Shift -> VK_SHIFT
    0xA2: 0x11, 0xA3: 0x11,  # L/R Ctrl -> VK_CONTROL
    0xA4: 0x12, 0xA5: 0x12,  # L/R Alt -> VK_MENU
}

# SetWindowPos 静默移窗标志：不改尺寸、不改 Z 序、不触发重绘、不激活、不发 WM_WINDOWPOSCHANGING。
SWP_NOSIZE, SWP_NOZORDER, SWP_NOREDRAW, SWP_NOACTIVATE, SWP_NOSENDCHANGING = (
    0x0001, 0x0004, 0x0008, 0x0010, 0x0400,
)
SWP_BG_MOVE_FLAGS = SWP_NOSIZE | SWP_NOZORDER | SWP_NOREDRAW | SWP_NOACTIVATE | SWP_NOSENDCHANGING

_IS_32BIT_LPARAM = ctypes.sizeof(wintypes.LPARAM) == 4
_P_RECT = ctypes.POINTER(wintypes.RECT)
_P_POINT = ctypes.POINTER(wintypes.POINT)
_P_SIZE = ctypes.POINTER(ctypes.c_size_t)


def _coerce_lparam(user32: Any, value: int) -> int:
    """在 32 位真实 `ctypes.CDLL` 上将无符号 32 位 `lParam` 转为有符号 `c_long` 避免溢出。"""
    iv = int(value)
    if _IS_32BIT_LPARAM and isinstance(user32, ctypes.CDLL) and iv >= 0x80000000:
        return ctypes.c_long(iv).value
    return iv


def bind_bg_user32(user32: Any) -> None:
    """为真实 `ctypes` `user32` 句柄绑定 64 位安全的 `argtypes`/`restype`（跳过单测 mock）。"""
    if not isinstance(user32, ctypes.CDLL):
        return
    h, u, ci, b = wintypes.HWND, wintypes.UINT, ctypes.c_int, wintypes.BOOL
    specs = (
        ("IsWindow", [h], b),
        ("IsIconic", [h], b),
        ("IsZoomed", [h], b),
        ("GetWindowRect", [h, _P_RECT], b),
        ("GetClientRect", [h, _P_RECT], b),
        ("ClientToScreen", [h, _P_POINT], b),
        ("GetCursorPos", [_P_POINT], b),
        ("SetWindowPos", [h, h, ci, ci, ci, ci, u], b),
        ("MapVirtualKeyW", [u, u], u),
        ("PostMessageW", [h, u, wintypes.WPARAM, wintypes.LPARAM], b),
        ("SendMessageTimeoutW", [h, u, wintypes.WPARAM, wintypes.LPARAM, u, u, _P_SIZE], ctypes.c_size_t),
    )
    for name, argtypes, restype in specs:
        fn = getattr(user32, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def make_key_wparam(vk: int) -> int:
    """将左右修饰键虚拟键码归一化为通用 `wParam`（兼容 Unity 6+ 窗口消息处理）。"""
    vk_i = int(vk)
    return MESSAGE_KEY_WPARAMS.get(vk_i, vk_i)


def make_key_lparam(user32: Any, vk: int, *, key_up: bool = False, alt_down: bool = False) -> int:
    """构造含 scan code、extended/alt/key-up 标志的 `WM_KEYDOWN/UP` `lParam`。

    优先 `MapVirtualKeyW(vk, 4)`（`MAPVK_VK_TO_VSC_EX`），返回 0 时回退 `MapVirtualKeyW(vk, 0)`。
    """
    vk_i = int(vk)
    scan = int(user32.MapVirtualKeyW(vk_i, 4) or 0)
    if scan == 0:
        scan = int(user32.MapVirtualKeyW(vk_i, 0) or 0)
    extended = ((scan >> 8) in (0xE0, 0xE1)) or (vk_i in EXTENDED_KEY_VKS)
    lparam = 1 | ((scan & 0xFF) << 16)
    if extended:
        lparam |= 1 << 24
    if alt_down:
        lparam |= 1 << 29
    if key_up:
        # bit 30 (previous key state) + bit 31 (transition state)
        lparam |= 0xC0000000
    return lparam


def key_message_pair(vk: int) -> tuple[int, int]:
    """返回按键对应的 `(down_msg, up_msg)`：`Alt` 系使用 `WM_SYSKEYDOWN/UP`。"""
    return (WM_SYSKEYDOWN, WM_SYSKEYUP) if int(vk) in (0x12, 0xA4, 0xA5) else (WM_KEYDOWN, WM_KEYUP)


def pack_lparam_point(x: int, y: int) -> int:
    """将二维坐标打包为 Win32 `lParam`（signed 16-bit 截断以保留多屏负坐标语义）。"""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def mouse_buttons_wparam(held_buttons: Iterable[int]) -> int:
    """将当前按住的鼠标键集合（0..4）合并为 `WM_MOUSEMOVE` / `WM_*BUTTON*` 低 16 位 `MK_*` 掩码。"""
    mask = 0
    for btn in held_buttons:
        mask |= MOUSE_BUTTON_MK_FLAGS.get(int(btn), 0)
    return mask


def plan_camera_steps(dx: int, dy: int, max_step: int = 28) -> list[tuple[int, int]]:
    """将相对镜头位移 `(dx, dy)` 拆分为平滑小步列表，严格保证累加和等于 `(dx, dy)`。"""
    tx, ty = int(dx), int(dy)
    if tx == 0 and ty == 0:
        return []
    cap = max(1, int(max_step))
    count = max(1, math.ceil(max(abs(tx), abs(ty)) / cap))
    steps: list[tuple[int, int]] = []
    px = py = 0
    for idx in range(1, count + 1):
        nx = round(tx * idx / count)
        ny = round(ty * idx / count)
        steps.append((nx - px, ny - py))
        px, py = nx, ny
    return steps


def resolve_channel_api(message_api: str, channel: str) -> str:
    """解析通道实际投递方式：`auto` 时 `mouse`/`activate` -> `send`，`key`/`char` -> `post`。"""
    api_norm = str(message_api or "").strip().lower()
    if api_norm not in MESSAGE_APIS:
        raise ValueError(f"不支持的后台消息 API：{message_api!r}（可选：{', '.join(MESSAGE_APIS)}）。")
    ch_norm = str(channel or "").strip().lower()
    if ch_norm not in MESSAGE_CHANNELS:
        raise ValueError(f"不支持的消息通道：{channel!r}（可选：{', '.join(MESSAGE_CHANNELS)}）。")
    if api_norm in ("post", "send"):
        return api_norm
    return "send" if ch_norm in ("mouse", "activate") else "post"


def dispatch_window_message(
    user32: Any,
    hwnd: int,
    msg: int,
    wparam: int,
    lparam: int,
    error_label: str = "后台窗口消息",
    *,
    api: str = "send",
    timeout_ms: int = DEFAULT_SEND_TIMEOUT_MS,
    flags: int = SMTO_SAFE_FLAGS,
    allow_post_fallback: bool = False,
    ignore_stop: bool = False,
    stopped: Callable[[], bool] | None = None,
    get_last_error: Callable[[], int] | None = None,
    set_last_error: Callable[[int], None] | None = None,
) -> bool:
    """向 `hwnd` 安全投递一条 Win32 消息；超时/停止/关窗返 `False`，真实 Win32 错误抛 `NavigationError`。"""
    if api not in ("post", "send"):
        raise ValueError(f"dispatch_window_message 的 api 仅支持 'post' 或 'send'，收到：{api!r}。")
    if not hwnd or not user32.IsWindow(hwnd):
        return False
    if (not ignore_stop) and stopped is not None and stopped():
        return False

    get_err = ctypes.get_last_error if get_last_error is None else get_last_error
    set_err = ctypes.set_last_error if set_last_error is None else set_last_error
    lp = _coerce_lparam(user32, lparam)

    if api == "post":
        set_err(0)
        if user32.PostMessageW(hwnd, msg, wparam, lp):
            return True
        err = int(get_err() or 0)
        if (stopped is not None and stopped()) or not user32.IsWindow(hwnd) or err in (0, ERROR_TIMEOUT):
            return False
        raise NavigationError(f"无法向游戏窗口发送{error_label}（错误 {err}）。")

    result = ctypes.c_size_t(0)
    set_err(0)
    if user32.SendMessageTimeoutW(hwnd, msg, wparam, lp, int(flags), max(1, int(timeout_ms)), ctypes.byref(result)):
        return True
    err = int(get_err() or 0)
    if allow_post_fallback and err in (0, ERROR_TIMEOUT) and user32.IsWindow(hwnd):
        set_err(0)
        if user32.PostMessageW(hwnd, msg, wparam, lp):
            return True
        err = int(get_err() or 0) or err
    if (stopped is not None and stopped()) or not user32.IsWindow(hwnd) or err in (0, ERROR_TIMEOUT):
        return False
    raise NavigationError(f"无法向游戏窗口发送{error_label}（错误 {err}）。")


def activate_window_no_zorder(
    user32: Any,
    hwnd: int,
    *,
    api: str = "post",
    with_setfocus: bool = True,
    timeout_ms: int = DEFAULT_SEND_TIMEOUT_MS,
    allow_post_fallback: bool = True,
    stopped: Callable[[], bool] | None = None,
) -> bool:
    """静默通知未聚焦窗口进入激活态：绝不调用 `SetForegroundWindow`，不改 Z 序与透明度。"""
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return False
    if not dispatch_window_message(
        user32, hwnd, WM_ACTIVATE, WA_ACTIVE, 0, "后台激活通知",
        api=api, timeout_ms=timeout_ms, allow_post_fallback=allow_post_fallback, stopped=stopped,
    ):
        return False
    if with_setfocus:
        dispatch_window_message(
            user32, hwnd, WM_SETFOCUS, 0, 0, "后台焦点通知",
            api=api, timeout_ms=timeout_ms, allow_post_fallback=allow_post_fallback, stopped=stopped,
        )
    return not (stopped is not None and stopped())


class WindowMoveHandle:
    """`window_under_cursor` 返回的活动移窗句柄，记录实时光标屏幕坐标并支持连续拖拽移窗。"""

    def __init__(
        self, *, user32: Any, hwnd: int, cursor_x: int, cursor_y: int,
        orig_left: int, orig_top: int, border_dx: int, border_dy: int,
        dpi_ctx_factory: Callable[[], Any],
    ) -> None:
        self._user32 = user32
        self._hwnd = hwnd
        self.cursor_x, self.cursor_y = int(cursor_x), int(cursor_y)
        self.orig_left, self.orig_top = int(orig_left), int(orig_top)
        self.border_dx, self.border_dy = int(border_dx), int(border_dy)
        self._dpi_ctx_factory = dpi_ctx_factory

    def move_client_point(self, cx: int, cy: int) -> tuple[int, int] | None:
        """重读实时光标位置，将客户区 `(cx, cy)` 平移至光标正下方以抵消用户轻微手抖。"""
        with self._dpi_ctx_factory():
            if not self._user32.IsWindow(self._hwnd) or self._user32.IsIconic(self._hwnd) or self._user32.IsZoomed(self._hwnd):
                return None
            cur = wintypes.POINT(0, 0)
            if not self._user32.GetCursorPos(ctypes.byref(cur)):
                return None
            cur_x, cur_y = int(cur.x), int(cur.y)
            tx, ty = cur_x - int(cx) + self.border_dx, cur_y - int(cy) + self.border_dy
            if not self._user32.SetWindowPos(self._hwnd, 0, tx, ty, 0, 0, SWP_BG_MOVE_FLAGS):
                return None
            self.cursor_x, self.cursor_y = cur_x, cur_y
            return (cur_x, cur_y)


@contextmanager
def window_under_cursor(
    user32: Any,
    hwnd: int,
    client_x: int,
    client_y: int,
    *,
    per_monitor_dpi: Callable[[], Any] | None = None,
):
    """将目标客户区 `(client_x, client_y)` 静默平移至当前实体鼠标下方，`finally` 必还原窗口位置。

    最小化（`IsIconic`）、最大化（`IsZoomed`）或锁屏/UAC 导致 `GetCursorPos` 失败时
    直接 yield `None`，绝不破坏用户最大化布局、不调用 `SetCursorPos`、不改透明度。
    """
    dpi_factory = nullcontext if per_monitor_dpi is None else per_monitor_dpi
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        yield None
        return
    if user32.IsZoomed(hwnd):
        _LOGGER.warning("移窗免抢鼠标模式跳过最大化窗口（hwnd=%s），请改用窗口化或切换输入方式。", hwnd)
        yield None
        return

    bind_bg_user32(user32)
    moved = False
    orig_left = orig_top = 0
    handle: WindowMoveHandle | None = None
    with dpi_factory():
        cursor = wintypes.POINT(0, 0)
        if not user32.GetCursorPos(ctypes.byref(cursor)):
            _LOGGER.warning("GetCursorPos 失败（可能处于锁屏/UAC 界面），取消本次静默移窗。")
            yield None
            return
        win_rect = wintypes.RECT()
        cli_origin = wintypes.POINT(0, 0)
        if not user32.GetWindowRect(hwnd, ctypes.byref(win_rect)) or not user32.ClientToScreen(hwnd, ctypes.byref(cli_origin)):
            yield None
            return
        orig_left, orig_top = int(win_rect.left), int(win_rect.top)
        # 边框偏移 = 窗口外框左上角 - 客户区(0,0)屏幕坐标（通常为负值，兼容多屏负坐标）。
        border_dx, border_dy = orig_left - int(cli_origin.x), orig_top - int(cli_origin.y)
        cur_x, cur_y = int(cursor.x), int(cursor.y)
        tx, ty = cur_x - int(client_x) + border_dx, cur_y - int(client_y) + border_dy
        if not user32.SetWindowPos(hwnd, 0, tx, ty, 0, 0, SWP_BG_MOVE_FLAGS):
            yield None
            return
        moved = True
        handle = WindowMoveHandle(
            user32=user32, hwnd=hwnd, cursor_x=cur_x, cursor_y=cur_y,
            orig_left=orig_left, orig_top=orig_top, border_dx=border_dx, border_dy=border_dy,
            dpi_ctx_factory=dpi_factory,
        )

    try:
        yield handle
    finally:
        if moved and user32.IsWindow(hwnd):
            with dpi_factory():
                restored = bool(user32.SetWindowPos(hwnd, 0, orig_left, orig_top, 0, 0, SWP_BG_MOVE_FLAGS))
                if not restored:
                    restored = bool(user32.SetWindowPos(hwnd, 0, orig_left, orig_top, 0, 0, SWP_BG_MOVE_FLAGS))
                if not restored:
                    _LOGGER.warning("静默移窗还原失败（hwnd=%s, target=(%d, %d)）。", hwnd, orig_left, orig_top)


def input_window_text(
    user32: Any,
    hwnd: int,
    text: str,
    *,
    api: str = "post",
    char_delay_s: float = 0.01,
    timeout_ms: int = DEFAULT_SEND_TIMEOUT_MS,
    stopped: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> bool:
    """按 UTF-16LE 16-bit code unit 逐个投递 `WM_CHAR`（支持 BMP 与非 BMP 代理对）。"""
    if not text:
        return True
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return False
    raw = str(text).encode("utf-16-le")
    count = len(raw) // 2
    if count <= 0:
        return True
    units = struct.unpack(f"<{count}H", raw)
    delay = max(0.0, float(char_delay_s))
    sleeper = wall_time.sleep if sleep_fn is None else sleep_fn
    for idx, unit in enumerate(units):
        if stopped is not None and stopped():
            return False
        if not dispatch_window_message(
            user32, hwnd, WM_CHAR, int(unit), 1, "后台文本输入",
            api=api, timeout_ms=timeout_ms, allow_post_fallback=(api == "send"), stopped=stopped,
        ):
            return False
        # UTF-16 高代理项紧邻低代理项立即发送，避免窗口过程拆分代理对。
        if not (0xD800 <= unit <= 0xDBFF) and delay > 0.0 and idx + 1 < count:
            sleeper(delay)
    return not (stopped is not None and stopped())


__all__ = [
    "BACKGROUND_INPUT_MODES", "CAMERA_STEP_INTERVAL_S", "DEFAULT_SEND_TIMEOUT_MS", "ERROR_TIMEOUT",
    "EXTENDED_KEY_VKS", "INPUT_MODES", "MESSAGE_APIS", "MESSAGE_CHANNELS", "MESSAGE_KEY_WPARAMS",
    "MK_LBUTTON", "MK_MBUTTON", "MK_RBUTTON", "MK_XBUTTON1", "MK_XBUTTON2",
    "MOUSE_BUTTON_MESSAGES", "MOUSE_BUTTON_MK_FLAGS", "MOUSE_XBUTTON_IDS",
    "SMTO_ABORTIFHUNG", "SMTO_BLOCK", "SMTO_SAFE_FLAGS", "SWP_BG_MOVE_FLAGS",
    "SWP_NOACTIVATE", "SWP_NOREDRAW", "SWP_NOSENDCHANGING", "SWP_NOSIZE", "SWP_NOZORDER",
    "WA_ACTIVE", "WM_ACTIVATE", "WM_CHAR", "WM_KEYDOWN", "WM_KEYUP",
    "WM_LBUTTONDOWN", "WM_LBUTTONUP", "WM_MBUTTONDOWN", "WM_MBUTTONUP",
    "WM_MOUSEHWHEEL", "WM_MOUSEMOVE", "WM_MOUSEWHEEL", "WM_RBUTTONDOWN", "WM_RBUTTONUP",
    "WM_SETFOCUS", "WM_SYSKEYDOWN", "WM_SYSKEYUP", "WM_XBUTTONDOWN", "WM_XBUTTONUP",
    "XBUTTON1", "XBUTTON2", "WindowMoveHandle",
    "activate_window_no_zorder", "bind_bg_user32", "dispatch_window_message",
    "input_window_text", "key_message_pair", "make_key_lparam", "make_key_wparam",
    "mouse_buttons_wparam", "pack_lparam_point", "plan_camera_steps",
    "resolve_channel_api", "window_under_cursor",
]

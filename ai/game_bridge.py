"""Opt-in local game-window bridge for MaaPetit MCP server (`--allow-game-control`).

严格限定于本地 stdio MCP 与《星布谷地》（Petit Planet）游戏窗口：
- 仅匹配 `interface.json` 规定的窗口类名与标题正则，拒绝操作任意其他窗口。
- 截屏自动遮挡右下角 UID 区域后再落盘或返回，避免隐私泄漏。
- 镜头转动复用 `navigation.controller.relative_camera` 的确定性等步长分段逻辑（无随机抖动）。
- 按键/点击均限定白名单、时长上限与前台焦点，`try/finally` 确保松键不粘滞。
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sys
import time as wall_time


WINDOW_CLASS_RE = re.compile(r"^(UnityWndClass|UnrealWindow)$")
WINDOW_TITLE_RE = re.compile(r"^\s*(Petit\s*Planet|星布谷地)\s*$")
SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+")

# 严格白名单：仅允许常见游戏操作键，拒绝系统热键或任意组合键。
ALLOWED_KEYS: dict[str, int] = {
    "W": ord("W"),
    "A": ord("A"),
    "S": ord("S"),
    "D": ord("D"),
    "F": ord("F"),
    "M": ord("M"),
    "E": ord("E"),
    "Z": ord("Z"),
    "Q": ord("Q"),
    "R": ord("R"),
    "G": ord("G"),
    "L": ord("L"),
    "J": ord("J"),
    "C": ord("C"),
    "X": ord("X"),
    "TAB": 9,
    "SPACE": 32,
    "ESC": 27,
    "ESCAPE": 27,
    "ENTER": 13,
    "LSHIFT": 160,
    "LCTRL": 162,
}

MAX_KEY_HOLD_S = 2.5
MIN_KEY_HOLD_S = 0.03
MAX_CLICK_HOLD_S = 1.5
MIN_CLICK_HOLD_S = 0.02
MAX_CAMERA_DX = 1200
MAX_CAMERA_DY = 300
MAX_TASK_TIMEOUT_S = 300

_CACHED_CTRL = None
_CACHED_HWND: int = 0


class BridgeError(Exception):
    """用户可读的游戏桥接错误。"""


def _ensure_runtime_paths(root: Path) -> None:
    # 始终将 `agent/` 置于 `sys.path` 首位，防止 `ai/diagnostics.py` 遮蔽 `agent/diagnostics.py`。
    for entry in (str(root), str(root / "agent")):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    maafw_dir = root / "maafw"
    if maafw_dir.is_dir() and not os.environ.get("MAAFW_BINARY_PATH"):
        os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)


def _check_windows() -> None:
    if os.name != "nt":
        raise BridgeError("游戏窗口桥接仅支持 Windows。")


def find_game_window_info(maapetit_running: bool = False) -> dict:
    """只读枚举匹配《星布谷地》类名与标题的桌面窗口。"""
    _check_windows()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    matches: list[dict] = []

    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        cls_buf = ctypes.create_unicode_buffer(256)
        if not user32.GetClassNameW(hwnd, cls_buf, len(cls_buf)):
            return True
        cls_name = cls_buf.value
        if not WINDOW_CLASS_RE.fullmatch(cls_name):
            return True
        tlen = user32.GetWindowTextLengthW(hwnd)
        if not (0 < tlen <= 256):
            return True
        title_buf = ctypes.create_unicode_buffer(tlen + 1)
        user32.GetWindowTextW(hwnd, title_buf, tlen + 1)
        title = title_buf.value
        if not WINDOW_TITLE_RE.fullmatch(title):
            return True
        rect = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        cw = max(0, int(rect.right - rect.left))
        ch = max(0, int(rect.bottom - rect.top))
        matches.append({
            "hwnd": int(hwnd),
            "title": title,
            "class_name": cls_name,
            "client_width": cw,
            "client_height": ch,
            "minimized": bool(user32.IsIconic(hwnd)),
            "is_foreground": int(hwnd) == fg_hwnd,
        })
        return True

    user32.EnumWindows(enum_proc_t(_cb), 0)
    if not matches:
        return {
            "found": False,
            "maapetit_running": bool(maapetit_running),
            "hint": "未找到运行中的《星布谷地》（Petit Planet）窗口，请先启动游戏。",
        }
    best = next((m for m in matches if m["is_foreground"]), matches[0])
    return {
        "found": True,
        **best,
        "window_count": len(matches),
        "maapetit_running": bool(maapetit_running),
    }


def _is_hwnd_foreground(hwnd: int) -> bool:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    return bool(user32.IsWindow(hwnd) and not user32.IsIconic(hwnd) and int(user32.GetForegroundWindow() or 0) == int(hwnd))


def _connect_controller(root: Path):
    """复用或建立绑定到《星布谷地》窗口的 MaaFramework Win32Controller（短边归一 720）。"""
    global _CACHED_CTRL, _CACHED_HWND
    info = find_game_window_info()
    if not info.get("found"):
        _CACHED_CTRL = None
        _CACHED_HWND = 0
        raise BridgeError(info["hint"])
    if info.get("minimized"):
        raise BridgeError("游戏窗口已最小化，请先还原窗口后再截屏或操作。")

    hwnd = int(info["hwnd"])
    _ensure_runtime_paths(root)
    try:
        from maa.controller import Win32Controller
        from maa.define import MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum
    except Exception as err:
        raise BridgeError(f"无法加载 MaaFramework 运行时（请确认使用运行包自带 Python 与 maafw 目录）：{err}") from err

    if _CACHED_CTRL is not None and _CACHED_HWND == hwnd and getattr(_CACHED_CTRL, "connected", False):
        return _CACHED_CTRL, info

    methods = (
        int(MaaWin32ScreencapMethodEnum.FramePool),
        int(MaaWin32ScreencapMethodEnum.DXGI_DesktopDup_Window),
        int(MaaWin32ScreencapMethodEnum.ScreenDC),
    )
    last_err = "未知连接错误"
    for method in methods:
        ctrl = Win32Controller(
            hwnd,
            screencap_method=method,
            mouse_method=int(MaaWin32InputMethodEnum.Seize),
            keyboard_method=int(MaaWin32InputMethodEnum.Seize),
        )
        if hasattr(ctrl, "set_screenshot_target_short_side"):
            ctrl.set_screenshot_target_short_side(720)
        try:
            job = ctrl.post_connection().wait()
            if job.succeeded:
                _CACHED_CTRL = ctrl
                _CACHED_HWND = hwnd
                return ctrl, info
            last_err = f"screencap_method={method} 连接失败"
        except Exception as err:
            last_err = str(err)
    raise BridgeError(f"连接游戏窗口失败：{last_err}")


def mask_uid_in_frame(bgr):
    """按右对齐坐标遮挡右下角 UID 文本条（适配 1280×720 及任意 16:9/宽屏分辨率）。"""
    h, w = bgr.shape[:2]
    masked = bgr.copy()
    strip_w = min(w, max(200, int(round(w * 0.19))))
    strip_h = min(h, max(28, int(round(h * 0.048))))
    masked[h - strip_h : h, w - strip_w : w] = (24, 24, 24)
    return masked


def _grab_normalized_frame(root: Path):
    import cv2

    ctrl, info = _connect_controller(root)
    job = ctrl.post_screencap().wait()
    if not job.succeeded:
        raise BridgeError("游戏截屏失败，请确认游戏窗口未最小化且画面正常。")
    frame = ctrl.cached_image
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 60 or frame.shape[1] < 60:
        raise BridgeError("截取到的画面为空或尺寸异常。")
    if frame.shape[0] != 720 or frame.shape[1] != 1280:
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    return frame, info


def capture_game_screen(root: Path, args: dict) -> tuple[dict, dict | None]:
    """截取 1280×720 游戏画面、自动遮挡右下角 UID 并落盘到 `debug/mcp_captures/`。"""
    import cv2

    raw_tag = str(args.get("tag") or "live").strip()
    safe_tag = SAFE_TAG_RE.sub("_", raw_tag).strip("_")[:40] or "live"
    return_image = bool(args.get("return_image", False))

    frame, info = _grab_normalized_frame(root)
    masked = mask_uid_in_frame(frame)
    out_dir = root / "debug" / "mcp_captures"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:19]
    out_path = out_dir / f"{ts}_{safe_tag}.png"
    ok, png_buf = cv2.imencode(".png", masked)
    if not ok:
        raise BridgeError("PNG 编码失败。")
    png_bytes = png_buf.tobytes()
    out_path.write_bytes(png_bytes)

    payload = {
        "path": str(out_path),
        "width": int(masked.shape[1]),
        "height": int(masked.shape[0]),
        "uid_masked": True,
        "is_foreground": bool(info.get("is_foreground")),
        "sha256_prefix": hashlib.sha256(png_bytes).hexdigest()[:16],
    }
    image_item = None
    if return_image:
        ok_jpg, jpg_buf = cv2.imencode(".jpg", masked, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok_jpg:
            image_item = {
                "type": "image",
                "data": base64.b64encode(jpg_buf.tobytes()).decode("ascii"),
                "mimeType": "image/jpeg",
            }
    return payload, image_item


def _resolve_safe_image_path(root: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as err:
        raise BridgeError("image_path 必须位于 MaaPetit 安装目录内。") from err
    if resolved.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not resolved.is_file():
        raise BridgeError(f"找不到有效图片文件：{raw_path}")
    return resolved


def _water_color_summary(bgr, mask) -> dict | None:
    import cv2
    import numpy as np

    wb = mask > 0
    cnt = int(np.count_nonzero(wb))
    if cnt == 0:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    med_bgr = [int(round(v)) for v in np.median(bgr[wb], axis=0)]
    med_hsv = [int(round(v)) for v in np.median(hsv[wb], axis=0)]
    return {"pixels": cnt, "ratio": round(cnt / float(mask.size), 4), "median_bgr": med_bgr, "median_hsv": med_hsv}


def load_frame_for_inspection(root: Path, image_path: str | None = None, *, tag: str = "inspect"):
    """加载目录内已有截图或触发一次实时截屏，统一归一到 1280×720 BGR 并对右下角 UID 打码。"""
    import cv2
    import numpy as np

    raw_path = str(image_path or "").strip()
    if raw_path:
        path = _resolve_safe_image_path(root, raw_path)
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise BridgeError(f"图片解码失败：{raw_path}")
        if bgr.shape[0] != 720 or bgr.shape[1] != 1280:
            bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        return mask_uid_in_frame(bgr), str(path)
    meta, _ = capture_game_screen(root, {"tag": tag, "return_image": False})
    saved_path = meta["path"]
    bgr = cv2.imdecode(np.fromfile(saved_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise BridgeError("实时截屏解码失败。")
    return bgr, saved_path


def clear_runtime_caches() -> None:
    """清理视觉/OCR 惰性缓存（保留当前游戏窗口控制器连接以免影响后续调用）。"""
    diag_mod = sys.modules.get("ai.diagnostics")
    if diag_mod is not None and hasattr(diag_mod, "clear_diagnostics_caches"):
        diag_mod.clear_diagnostics_caches()


def inspect_water_vision(root: Path, args: dict) -> dict:
    """对实时截屏或目录内截图运行海岸/河流分割与鱼影检测，输出结构化标定指标。"""
    mode = str(args.get("mode") or "both").strip().lower()
    if mode not in {"both", "ocean", "river"}:
        raise BridgeError("mode 只能是 both、ocean 或 river。")

    bgr, saved_path = load_frame_for_inspection(root, args.get("image_path"), tag="water_inspect")

    _ensure_runtime_paths(root)
    result: dict = {"image_path": saved_path, "width": int(bgr.shape[1]), "height": int(bgr.shape[0])}

    if mode in {"both", "ocean"}:
        import coastal_vision as cv_mod

        ocean = cv_mod.segment_open_ocean(bgr)
        side = cv_mod.detect_ocean_side(bgr, ocean_mask=ocean)
        coast = cv_mod.analyze_coastline(bgr, side, ocean_mask=ocean) if side else None
        fishes = cv_mod.detect_fish_shadows(bgr, ocean_mask=ocean) if side else []
        result["ocean"] = {
            "side": side,
            "summary": _water_color_summary(bgr, ocean),
            "steer_err_x": round(coast.steer_err_x, 1) if (coast and coast.steer_err_x is not None) else None,
            "has_ahead_coast": bool(coast.has_ahead_coast) if coast else False,
            "fish_count": len(fishes),
            "fishes": [
                {
                    "cx": round(f.cx, 1),
                    "cy": round(f.cy, 1),
                    "area_px": int(f.area_px),
                    "peak_contrast": round(f.peak_contrast, 1),
                    "is_gold": bool(getattr(f, "is_gold", False)),
                }
                for f in fishes[:10]
            ],
        }

    if mode in {"both", "river"}:
        try:
            import river_vision as rv_mod
        except ModuleNotFoundError as err:
            result["river"] = {"error": f"未找到 river_vision 模块：{err}"}
        else:
            water = rv_mod.segment_river_water(bgr)
            side = rv_mod.detect_river_side(bgr, water_mask=water)
            bank = rv_mod.analyze_river_bank(bgr, side, water_mask=water) if side else None
            fishes = rv_mod.detect_river_fish_shadows(bgr, water_mask=water) if side else []
            result["river"] = {
                "side": side,
                "summary": _water_color_summary(bgr, water),
                "steer_err_x": round(bank.steer_err_x, 1) if (bank and bank.steer_err_x is not None) else None,
                "has_ahead_bank": bool(bank.has_ahead_coast) if bank else False,
                "fish_count": len(fishes),
                "fishes": [
                    {
                        "cx": round(f.cx, 1),
                        "cy": round(f.cy, 1),
                        "area_px": int(f.area_px),
                        "peak_contrast": round(f.peak_contrast, 1),
                        "is_gold": bool(getattr(f, "is_gold", False)),
                    }
                    for f in fishes[:10]
                ],
            }
    return result


def _require_foreground(info: dict) -> None:
    if not _is_hwnd_foreground(int(info["hwnd"])):
        raise BridgeError("游戏窗口当前不在前台，已拒绝发送输入（请先切回《星布谷地》窗口）。")


def validate_key_action(key_raw: str, hold_raw) -> tuple[str, int, float]:
    key_name = str(key_raw or "").strip().upper()
    if key_name not in ALLOWED_KEYS:
        raise BridgeError(f"不支持的按键「{key_raw}」，允许范围：{sorted(ALLOWED_KEYS)}。")
    if isinstance(hold_raw, bool):
        raise BridgeError("hold_seconds 必须是数字。")
    hold = 0.06 if hold_raw is None else float(hold_raw)
    if not (MIN_KEY_HOLD_S <= hold <= MAX_KEY_HOLD_S):
        raise BridgeError(f"hold_seconds 必须在 {MIN_KEY_HOLD_S}..{MAX_KEY_HOLD_S} 秒之间。")
    return key_name, ALLOWED_KEYS[key_name], hold


def move_camera(root: Path, args: dict) -> dict:
    """确定性分段相对转动游戏镜头（严格前台、有界）。"""
    dx = args.get("dx", 0)
    dy = args.get("dy", 0)
    if type(dx) is not int or type(dy) is not int:
        raise BridgeError("dx 和 dy 必须是整数。")
    if abs(dx) > MAX_CAMERA_DX or abs(dy) > MAX_CAMERA_DY:
        raise BridgeError(f"单次镜头位移超出上限（|dx| <= {MAX_CAMERA_DX}, |dy| <= {MAX_CAMERA_DY}）。")
    ctrl, info = _connect_controller(root)
    _require_foreground(info)
    _ensure_runtime_paths(root)
    from navigation.controller import plan_camera_steps, relative_camera

    steps = plan_camera_steps(dx, dy)
    ok = bool(relative_camera(ctrl, dx, dy))
    if not ok:
        raise BridgeError("镜头转动未成功（可能游戏窗口失去前台焦点）。")
    return {"dx": dx, "dy": dy, "steps": len(steps), "succeeded": True}


def game_key_action(root: Path, args: dict) -> dict:
    """向前台《星布谷地》窗口发送受限白名单按键，并在 finally 中强制抬键。"""
    key_name, vk, hold = validate_key_action(args.get("key", ""), args.get("hold_seconds"))
    ctrl, info = _connect_controller(root)
    _require_foreground(info)
    ctrl.post_key_down(vk).wait()
    try:
        deadline = wall_time.monotonic() + hold
        while wall_time.monotonic() < deadline:
            if not _is_hwnd_foreground(int(info["hwnd"])):
                break
            wall_time.sleep(min(0.05, max(0.0, deadline - wall_time.monotonic())))
    finally:
        ctrl.post_key_up(vk).wait()
    return {"key": key_name, "vk": vk, "hold_seconds": round(hold, 3), "succeeded": True}


def game_click(root: Path, args: dict) -> dict:
    """向前台《星布谷地》窗口发送归一化 1280×720 坐标点击。"""
    x = args.get("x")
    y = args.get("y")
    if type(x) is not int or type(y) is not int or not (0 <= x < 1280 and 0 <= y < 720):
        raise BridgeError("x 必须在 0..1279、y 必须在 0..719 之间的整数。")
    button = str(args.get("button") or "left").strip().lower()
    if button not in {"left", "right"}:
        raise BridgeError("button 只能是 left 或 right。")
    hold_raw = args.get("hold_seconds")
    if isinstance(hold_raw, bool):
        raise BridgeError("hold_seconds 必须是数字。")
    hold = 0.04 if hold_raw is None else float(hold_raw)
    if not (MIN_CLICK_HOLD_S <= hold <= MAX_CLICK_HOLD_S):
        raise BridgeError(f"hold_seconds 必须在 {MIN_CLICK_HOLD_S}..{MAX_CLICK_HOLD_S} 秒之间。")
    contact = 0 if button == "left" else 1
    ctrl, info = _connect_controller(root)
    _require_foreground(info)
    ctrl.post_touch_down(contact, x, y, 0).wait()
    try:
        deadline = wall_time.monotonic() + hold
        while wall_time.monotonic() < deadline:
            if not _is_hwnd_foreground(int(info["hwnd"])):
                break
            wall_time.sleep(min(0.05, max(0.0, deadline - wall_time.monotonic())))
    finally:
        ctrl.post_touch_up(contact).wait()
    return {"x": x, "y": y, "button": button, "hold_seconds": round(hold, 3), "succeeded": True}


def run_task_entry(
    root: Path,
    interface: dict,
    args: dict,
    *,
    maapetit_running: bool,
    config: dict | None = None,
) -> dict:
    """在 MaaPetit 客户端关闭时，同步执行单个已在 interface.json 登记的任务（委托 `task_runner`）。"""
    ai_dir = str(Path(__file__).resolve().parent)
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)
    import task_runner

    return task_runner.RUNNER.run_sync(
        root,
        interface,
        config,
        args,
        maapetit_running=maapetit_running,
        connect_fn=_connect_controller,
        require_fg_fn=_require_foreground,
    )

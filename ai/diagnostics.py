"""Read-only diagnostics, log/snapshot inspection, and offline/live frame probes.

所有文本输出均经 `redact_uid` 脱敏，所有路径参数均严格校验位于 `root.resolve()` 内。
顶层仅依赖标准库；`cv2` / `numpy` / `maa` / `agent.*` 仅在调用图像与 OCR 工具时惰性导入。
"""
from __future__ import annotations

from datetime import datetime
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading

_AI_DIR = Path(__file__).resolve().parent
if str(_AI_DIR) not in sys.path:
    sys.path.append(str(_AI_DIR))

from game_bridge import BridgeError, _ensure_runtime_paths  # noqa: E402

UID_RE = re.compile(r"UID\s*[:：]?\s*\d+", re.IGNORECASE)
_UID_JSON_RE = re.compile(r'(["\']uid["\']\s*:\s*)(["\']?)\d+\2', re.IGNORECASE)
_UID_CN_RE = re.compile(r"\bCN\s*[:：]\s*\d+", re.IGNORECASE)
_UID_DIGITS_RE = re.compile(r"\d{4,}")
_MSG_STARTING_RE = re.compile(r'"Node\.Action\.Starting"\s*:\s*"((?:\\.|[^"\\])*)"')
_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\]")
_LEADING_BRACKET_RE = re.compile(r"^\[[^\]]+\]\s*")
_OCR_ALL_RE = re.compile(r"\[all_results_=(\[.*?\])\](?:\s|$)")
_ACTION_DEC_RE = re.compile(r'@agent_action\(\s*["\']([^"\']+)["\']')
_RECO_DEC_RE = re.compile(r'@agent_recognition\(\s*["\']([^"\']+)["\']')
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg"})
CORE_TEMPLATES: tuple[str, ...] = (
    "exploration/interact_f.png", "exploration/pickup_text.png",
    "exploration/tongs_catch_icon.png", "exploration/bug_catch_icon.png",
    "nav/beacon_bullseye.png", "fishing/bite_icon.png",
    "fishing/cast_bobber_hit.png", "fishing/cast_bobber_miss.png",
)
# 与 `agent/action/npc_chat.py:34,37` 保持一致，避免在非 local_registration 下导入 `@agent_action`。
_TEXT_INPUT_MODAL_ROI, _TEXT_INPUT_MODAL_CREAM_RATIO = (410, 220, 460, 210), 0.55

_CACHE_LOCK = threading.Lock()
_OCR_SESSION: tuple[str, object, object, object] | None = None
_DLG_DETECTOR = None
_PICKUP_DETECTOR = None


def clear_diagnostics_caches() -> None:
    """清空惰性缓存的离线 OCR 会话与视觉检测器（供热重载调用）。"""
    global _OCR_SESSION, _DLG_DETECTOR, _PICKUP_DETECTOR
    with _CACHE_LOCK:
        _OCR_SESSION = _DLG_DETECTOR = _PICKUP_DETECTOR = None

def _ensure_agent_import_safe(root: Path) -> None:
    """确保 `agent/` 排在 `sys.path` 最前，且顶层 `diagnostics` 未被 `ai/diagnostics.py` 占坑。"""
    _ensure_runtime_paths(root)
    top = sys.modules.get("diagnostics")
    if top is not None and (tf := getattr(top, "__file__", "") or "") and Path(tf).resolve() == Path(__file__).resolve():
        sys.modules.setdefault("ai.diagnostics", top)
        sys.modules.pop("diagnostics", None)

def redact_uid(text: str) -> str:
    """将文本中的游戏 UID 编号（含 JSON `"uid"` 与 `CN:` 形式）脱敏替换。"""
    out = UID_RE.sub("UID:<redacted>", str(text))
    out = _UID_JSON_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}<redacted>{m.group(2)}" if m.group(2) else f'{m.group(1)}"<redacted>"',
        out,
    )
    return _UID_CN_RE.sub("CN:<redacted>", out)


def _is_uid_corner_hit(text: str, box) -> bool:
    """识别右下角 UID 区域内的 OCR 框（含被拆分为纯数字的独立框）。"""
    if int(box[0]) < 1035 or int(box[1]) < 680:
        return False
    low = text.strip().lower()
    return "uid" in low or bool(_UID_DIGITS_RE.search(low))

def _ensure_within(base: Path, target: Path, label: str) -> Path:
    resolved = target.resolve()
    try:
        resolved.relative_to(base.resolve())
    except ValueError as err:
        raise BridgeError(f"{label} 必须位于允许目录内。") from err
    return resolved

def _check_int(raw, *, default: int, low: int, high: int, name: str) -> int:
    val = default if raw is None else raw
    if type(val) is not int or not (low <= val <= high):
        raise BridgeError(f"{name} 必须是 {low}..{high} 之间的整数。")
    return val


def _validate_roi(raw_roi, *, default: tuple[int, int, int, int] | None = (0, 0, 1280, 720)) -> tuple[int, int, int, int]:
    if raw_roi is None:
        if default is None:
            raise BridgeError("缺少 roi 参数，格式为 [x, y, w, h]。")
        return default
    if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4 or any(type(v) is not int for v in raw_roi):
        raise BridgeError("roi 必须是长度为 4 的整数数组 [x, y, w, h]。")
    x, y, w, h = raw_roi
    if not (0 <= x < 1280 and 0 <= y < 720 and w >= 1 and h >= 1 and x + w <= 1280 and y + h <= 720):
        raise BridgeError("roi 必须完全位于 1280×720 范围内且 w>=1, h>=1。")
    return (x, y, w, h)


def _extract_message_text(line: str) -> str | None:
    if "MaaPetit_Daily_Message" not in line:
        return None
    if "handle_context_run_task" in line and "enter" not in line:
        return None
    m = _MSG_STARTING_RE.search(line)
    if not m:
        return line[:300] if ("handle_context_run_task" in line and "enter" in line) else None
    try:
        msg = json.loads(f'"{m.group(1)}"')
    except ValueError:
        msg = m.group(1)
    ts_m = _TS_RE.match(line)
    return f"{f'[{ts_m.group(1)}] ' if ts_m else ''}{msg}"


def _read_tail_lines(path: Path, tail_kb: int) -> tuple[int, list[str]]:
    max_bytes = tail_kb * 1024
    with open(path, "rb") as stream:
        total_size = stream.seek(0, 2)
        start = max(0, total_size - max_bytes)
        stream.seek(start)
        raw_lines = stream.read(max_bytes).decode("utf-8", errors="replace").splitlines()
    if start > 0 and raw_lines:
        raw_lines = raw_lines[1:]
    return total_size, raw_lines


def _read_messages_jsonl(root: Path, *, limit: int, tail_kb: int, keyword: str, pid: int | None) -> dict | None:
    """优先读取 `debug/messages/*.log` 中最新的 JSONL 任务消息（含 `detail=True` 细粒度事件）。"""
    msg_dir = _ensure_within(root, root / "debug" / "messages", "messages_dir")
    if not msg_dir.is_dir():
        return None
    pattern = f"*-{pid}.log" if pid is not None else "*.log"
    candidates = [p for p in msg_dir.glob(pattern) if p.is_file()]
    if not candidates:
        if pid is not None:
            return {"exists": False, "source": "messages", "origin": "messages_jsonl",
                    "pid": pid, "count": 0, "lines": []}
        return None
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    target = _ensure_within(root, candidates[0], candidates[0].name)
    total_size, raw_lines = _read_tail_lines(target, tail_kb)

    out: list[str] = []
    last_key: str | None = None
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        item: str
        try:
            rec = json.loads(stripped)
        except ValueError:
            item = stripped[:400]
        else:
            if isinstance(rec, dict) and "message" in rec:
                ts = str(rec.get("timestamp") or "").strip()
                action = str(rec.get("action") or "").strip()
                msg = str(rec.get("message") or "").strip()
                if not msg:
                    continue
                parts = []
                if ts:
                    parts.append(f"[{ts}]")
                if action:
                    parts.append(f"[{action}]")
                parts.append(msg)
                item = " ".join(parts)[:400]
            else:
                item = stripped[:400]
        item = redact_uid(item)
        if keyword and keyword not in item:
            continue
        dkey = _LEADING_BRACKET_RE.sub("", item).strip()
        if dkey == last_key:
            continue
        last_key = dkey
        out.append(item)

    sliced = out[-limit:]
    rel = target.relative_to(root.resolve()).as_posix()
    res = {"exists": True, "source": "messages", "origin": "messages_jsonl", "file": rel,
           "file_size_bytes": total_size, "tail_kb": tail_kb, "matched_total": len(out),
           "count": len(sliced), "lines": sliced}
    if pid is not None:
        res["pid"] = pid
    return res


def read_recent_logs(root: Path, args: dict) -> dict:
    """读取、过滤、去重并脱敏最近日志；`messages` 优先读 `debug/messages/*.log`，缺失回退 `debug/maafw.log`。"""
    source = str(args.get("source") or "messages").strip().lower()
    if source not in {"messages", "errors", "ocr", "all"}:
        raise BridgeError("source 只能是 messages、errors、ocr 或 all。")
    limit = _check_int(args.get("limit"), default=30, low=1, high=100, name="limit")
    tail_kb = _check_int(args.get("tail_kb"), default=512, low=32, high=4096, name="tail_kb")
    keyword = str(args.get("keyword") or "").strip()
    raw_pid = args.get("pid")
    pid: int | None = None
    if raw_pid is not None:
        if type(raw_pid) is not int or raw_pid <= 0:
            raise BridgeError("pid 必须是正整数。")
        pid = raw_pid

    if source == "messages":
        jsonl_res = _read_messages_jsonl(root, limit=limit, tail_kb=tail_kb, keyword=keyword, pid=pid)
        if jsonl_res is not None:
            return jsonl_res
        if pid is not None:
            return {"exists": False, "source": "messages", "origin": "messages_jsonl",
                    "pid": pid, "count": 0, "lines": []}

    log_path = _ensure_within(root, root / "debug" / "maafw.log", "log_path")
    if not log_path.is_file():
        return {"exists": False, "source": source, "count": 0, "lines": []}
    total_size, raw_lines = _read_tail_lines(log_path, tail_kb)

    out: list[str] = []
    last_key: str | None = None
    for line in raw_lines:
        item: str | None = None
        if source == "messages":
            item = line[:360] if "[ERR]" in line else _extract_message_text(line)
        elif source == "errors":
            item = line[:360] if ("[ERR]" in line or "[WRN]" in line) else None
        elif source == "ocr" and "OCRer.cpp" in line:
            m = _OCR_ALL_RE.search(line)
            if m and m.group(1) != "[]":
                ts_m = _TS_RE.match(line)
                item = f"{f'[{ts_m.group(1)}] ' if ts_m else ''}{m.group(1)[:320]}"
        elif source == "all":
            item = line[:400]
        if not item:
            continue
        item = redact_uid(item)
        if keyword and keyword not in item:
            continue
        dkey = _TS_RE.sub("", item).strip()
        if source == "messages" and dkey == last_key:
            continue
        last_key = dkey
        out.append(item)

    sliced = out[-limit:]
    return {"exists": True, "source": source, "file_size_bytes": total_size,
            "tail_kb": tail_kb, "matched_total": len(out), "count": len(sliced), "lines": sliced}


def list_error_snapshots(root: Path, args: dict) -> dict:
    """按修改时间倒序列出 `debug/on_error` 与 `debug/mcp_captures` 截图及脱敏元信息。"""
    folder = str(args.get("folder") or "both").strip().lower()
    if folder not in {"both", "on_error", "mcp_captures"}:
        raise BridgeError("folder 只能是 both、on_error 或 mcp_captures。")
    limit = _check_int(args.get("limit"), default=15, low=1, high=50, name="limit")
    targets = ["on_error", "mcp_captures"] if folder == "both" else [folder]
    root_res = root.resolve()
    entries: list[tuple[float, dict]] = []
    for sub in targets:
        dpath = root / "debug" / sub
        if not dpath.is_dir():
            continue
        _ensure_within(root_res, dpath, sub)
        for p in dpath.iterdir():
            if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTS:
                continue
            rp = _ensure_within(root_res, p, p.name)
            st = rp.stat()
            item: dict = {"relative_path": rp.relative_to(root_res).as_posix(), "size_bytes": int(st.st_size),
                          "modified_at": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"), "folder": sub}
            if (mp := rp.with_suffix(".json")).is_file():
                try:
                    raw = json.loads(mp.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        det = raw.get("details") if isinstance(raw.get("details"), dict) else {}
                        picked = {k: redact_uid(str(v)) for k in ("reason", "node", "phase")
                                  if (v := raw.get(k) if raw.get(k) is not None else det.get(k)) is not None}
                        if picked:
                            item["meta"] = picked
                except (OSError, ValueError):
                    pass
            entries.append((st.st_mtime, item))
    entries.sort(key=lambda pair: pair[0], reverse=True)
    items = [it for _, it in entries[:limit]]
    return {"folder": folder, "total_found": len(entries), "count": len(items), "items": items}


def _pkg_ver(names: tuple[str, ...]) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def verify_runtime_health(root: Path, load_interface_fn, load_config_fn) -> dict:
    """只读健康检查：依赖、核心模板、管线 JSON、遥测/隐私开关与动作声明（不触碰 AgentServer）。"""
    _ensure_runtime_paths(root)
    cv2_ok, maa_ok = importlib.util.find_spec("cv2") is not None, importlib.util.find_spec("maa") is not None
    deps = {
        "python": sys.version.split()[0],
        "cv2": {"available": cv2_ok, "version": _pkg_ver(("opencv-python", "opencv-python-headless")) if cv2_ok else None},
        "maa": {"available": maa_ok, "version": _pkg_ver(("maafw", "maa")) if maa_ok else None},
    }
    img_root = root / "resource" / "image"
    missing_tpls = [rel for rel in CORE_TEMPLATES if not (img_root / rel).is_file()]
    pdir = root / "resource" / "pipeline"
    pfiles = sorted(pdir.glob("*.json")) if pdir.is_dir() else []
    perrs = []
    for pf in pfiles:
        try:
            json.loads(pf.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as err:
            perrs.append({"file": pf.name, "error": str(err)})

    raw_iface = json.loads((root / "interface.json").read_text(encoding="utf-8-sig"))
    iface = load_interface_fn()
    sentry = (raw_iface.get("telemetry") or {}).get("sentry") or {}
    rates = {k: sentry.get(k, 0) for k in ("traces_sample_rate", "node_trace_sample_rate", "failure_attachments_sample_rate")}
    tel_off = (sentry.get("dsn") or "") == "" and sentry.get("tracing") is False and all(v == 0 for v in rates.values())

    cfg = load_config_fn()
    st = cfg.get("settings", {}) if isinstance(cfg, dict) else {}
    cfg_priv = {"config_exists": cfg is not None,
                **{k: (st.get(k) if cfg is not None else None) for k in ("helpImproveSoftware", "helpImproveRouteTelemetry", "webServerEnabled")}}

    def _scan(subdir: str, pat: re.Pattern) -> list[str]:
        d = root / "agent" / subdir
        return sorted({n for py in sorted(d.glob("*.py")) if py.name != "__init__.py"
                       for n in pat.findall(py.read_text(encoding="utf-8-sig", errors="replace"))}) if d.is_dir() else []

    act_dir, main_p = root / "agent" / "action", root / "agent" / "main.py"
    main_txt = main_p.read_text(encoding="utf-8-sig", errors="replace") if main_p.is_file() else ""
    unimported = [py.stem for py in sorted(act_dir.glob("*.py"))
                  if py.name != "__init__.py" and f"agent.action.{py.stem}" not in main_txt] if act_dir.is_dir() else []
    reg_mod = sys.modules.get("registration") or sys.modules.get("agent.registration")
    return {
        "healthy": not missing_tpls and not perrs and tel_off,
        "version": iface.get("version"), "task_count": len(iface.get("tasks", [])), "dependencies": deps,
        "templates": {"total": len(CORE_TEMPLATES), "missing": missing_tpls, "all_present": not missing_tpls},
        "pipelines": {"total": len(pfiles), "valid": len(pfiles) - len(perrs), "errors": perrs},
        "telemetry": {"all_disabled": tel_off, "dsn_empty": (sentry.get("dsn") or "") == "", "tracing": sentry.get("tracing"), **rates},
        "config_privacy": cfg_priv,
        "agent_registry": {"declared_actions": _scan("action", _ACTION_DEC_RE),
                           "declared_recognitions": _scan("recognition", _RECO_DEC_RE),
                           "unimported_action_modules": unimported,
                           "loaded_actions_count": len(getattr(reg_mod, "_ACTION_TYPES", {})) if reg_mod else 0},
    }


def sample_region_colors(root: Path, args: dict, load_frame_fn) -> dict:
    """采样指定 1280×720 ROI 的 BGR/HSV 分布、通道比差及暖米白对话气泡占比。"""
    import cv2
    import numpy as np

    roi = _validate_roi(args.get("roi"), default=None)
    bgr, img_path = load_frame_fn(root, args.get("image_path"), tag="color_sample")
    x, y, w, h = roi
    patch = bgr[y : y + h, x : x + w]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    def _stats(arr):
        flat = arr.reshape(-1, 3).astype(np.float32)
        return {"mean": [round(float(v), 2) for v in flat.mean(axis=0)],
                **{f"p{q}": [round(float(v), 2) for v in np.percentile(flat, q, axis=0)] for q in (10, 50, 90)}}

    b, g, r = (patch[:, :, i].astype(np.float32) for i in range(3))
    cream = (b >= 190) & (b <= 238) & (g >= 215) & (g <= 252) & (r >= 220) & (r <= 254) & (r >= b + 10)
    return {"image_path": img_path, "roi": list(roi), "pixel_count": int(w * h),
            "bgr": _stats(patch), "hsv": _stats(hsv),
            "median_r_over_b": round(float(np.median(r / np.maximum(b, 1.0))), 4),
            "median_b_minus_g": round(float(np.median(b - g)), 2),
            "median_g_minus_r": round(float(np.median(g - r)), 2),
            "cream_bubble_ratio": round(float(cream.mean()), 4)}


def match_template_region(root: Path, args: dict, load_frame_fn) -> dict:
    """在指定 ROI 中匹配 `resource/image/` 下的模板（算法对齐 `PickupDetector._match_bgr`）。"""
    import cv2
    import numpy as np

    raw_tpl = str(args.get("template") or "").strip()
    if not raw_tpl or Path(raw_tpl).is_absolute():
        raise BridgeError("template 必须是 resource/image/ 下的相对路径。")
    img_root = (root / "resource" / "image").resolve()
    tpl_path = _ensure_within(img_root, img_root / raw_tpl, "template")
    if tpl_path.suffix.lower() not in _IMAGE_EXTS or not tpl_path.is_file():
        raise BridgeError(f"找不到有效模板图片：{raw_tpl}")
    roi = _validate_roi(args.get("roi"), default=(0, 0, 1280, 720))
    tpl = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if tpl is None:
        raise BridgeError(f"模板解码失败：{raw_tpl}")
    bgr, img_path = load_frame_fn(root, args.get("image_path"), tag="tpl_match")
    rx, ry, rw, rh = roi
    th, tw = int(tpl.shape[0]), int(tpl.shape[1])
    crop = bgr[ry : ry + rh, rx : rx + rw]
    if crop.shape[0] < th or crop.shape[1] < tw:
        raise BridgeError(f"ROI 尺寸（{rw}×{rh}）小于模板尺寸（{tw}×{th}）。")
    _, cc_val, _, cc_loc = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
    lx, ly = int(cc_loc[0]), int(cc_loc[1])
    sq_score = 1.0 - float(cv2.matchTemplate(crop[ly : ly + th, lx : lx + tw], tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
    gx, gy = rx + lx, ry + ly
    return {"image_path": img_path, "roi": list(roi), "template": tpl_path.relative_to(img_root).as_posix(),
            "template_size": [tw, th], "cc_score": round(float(cc_val), 4), "sq_score": round(sq_score, 4),
            "center": [gx + tw // 2, gy + th // 2], "box": [gx, gy, tw, th]}


def _get_ocr_session(root: Path):
    global _OCR_SESSION
    res_dir = str((root / "resource").resolve())
    with _CACHE_LOCK:
        if _OCR_SESSION is not None and _OCR_SESSION[0] == res_dir:
            return _OCR_SESSION[1], _OCR_SESSION[2], _OCR_SESSION[3]
        _ensure_agent_import_safe(root)
        from maa.controller import CustomController
        from maa.resource import Resource
        from maa.tasker import Tasker

        class _MemCtrl(CustomController):
            def __init__(self):
                super().__init__()
                self.frame = None
            def connect(self) -> bool: return True
            def request_uuid(self) -> str: return "maapetit-mcp-offline-ocr"
            def screencap(self): return self.frame

        res, ctrl, tasker = Resource(), _MemCtrl(), Tasker()
        if not res.post_bundle(res_dir).wait().succeeded:
            raise BridgeError("加载 OCR resource 管线资源失败。")
        if not ctrl.post_connection().wait().succeeded or not tasker.bind(res, ctrl):
            raise BridgeError("初始化离线 OCR 会话失败。")
        _OCR_SESSION = (res_dir, res, ctrl, tasker)
        return res, ctrl, tasker


def ocr_game_region(root: Path, args: dict, load_frame_fn) -> dict:
    """对实时截屏或目录内截图运行 `MaaPetit_Daily_OCR`，过滤右下角 UID 并脱敏输出。"""
    roi = _validate_roi(args.get("roi"), default=(0, 0, 1280, 720))
    raw_exp = args.get("expected")
    expected = [".*"] if raw_exp is None else list(raw_exp) if (isinstance(raw_exp, list) and raw_exp and all(isinstance(s, str) and s for s in raw_exp)) else None
    if expected is None:
        raise BridgeError("expected 必须是非空正则字符串数组。")
    for pat in expected:
        try:
            re.compile(pat)
        except re.error as err:
            raise BridgeError(f"expected 正则无效（{pat}）：{err}") from err
    bgr, img_path = load_frame_fn(root, args.get("image_path"), tag="ocr")
    _, ctrl, tasker = _get_ocr_session(root)
    with _CACHE_LOCK:
        ctrl.frame = bgr
        detail = tasker.post_task("MaaPetit_Daily_OCR", {"MaaPetit_Daily_OCR": {"expected": expected, "roi": list(roi)}}).wait().get()
    _ensure_agent_import_safe(root)
    from daily.runtime import _extract_ocr_hits
    raw_hits = _extract_ocr_hits(detail.nodes[0].recognition) if (detail and getattr(detail, "nodes", None)) else []
    cleaned = [
        {"text": redact_uid(str(h.text)), "score": round(float(h.score), 4), "box": [int(v) for v in h.box]}
        for h in raw_hits
        if not _is_uid_corner_hit(str(h.text), h.box)
    ]
    return {"image_path": img_path, "roi": list(roi), "count": len(cleaned), "hits": cleaned}


def detect_game_state(root: Path, args: dict, load_frame_fn) -> dict:
    """单帧快速汇总对话、输入弹窗、拾取、跳跃、疾跑与海/河鱼影状态（零 OCR 开销）。"""
    global _DLG_DETECTOR, _PICKUP_DETECTOR
    bgr, img_path = load_frame_fn(root, args.get("image_path"), tag="state")
    _ensure_agent_import_safe(root)
    import coastal_vision as cv_mod, jump_vision, river_vision as rv_mod
    from daily.exploration import DialogueDetector, PickupDetector
    from navigation.beacon_nav import _is_sprinting
    with _CACHE_LOCK:
        _DLG_DETECTOR = _DLG_DETECTOR or DialogueDetector()
        _PICKUP_DETECTOR = _PICKUP_DETECTOR or PickupDetector()
        dlg_det, pick_det = _DLG_DETECTOR, _PICKUP_DETECTOR
    dlg_hit, pick_hit = dlg_det.detect(bgr), pick_det.detect(bgr)
    mx, my, mw, mh = _TEXT_INPUT_MODAL_ROI
    m = bgr[my : my + mh, mx : mx + mw]
    has_modal = float(((m[:, :, 2] >= 220) & (m[:, :, 1] >= 210) & (m[:, :, 0] >= 175) & (m[:, :, 2] >= m[:, :, 0])).mean()) >= _TEXT_INPUT_MODAL_CREAM_RATIO
    om, rm = cv_mod.segment_open_ocean(bgr), rv_mod.segment_river_water(bgr)
    oside, rside = cv_mod.detect_ocean_side(bgr, ocean_mask=om), rv_mod.detect_river_side(bgr, water_mask=rm)
    return {
        "image_path": img_path, "has_dialogue_bubble": bool(dlg_det._has_cream_bubble_body(bgr)),
        "choice_pill_count": len(dlg_det._find_choice_pills(bgr)), "waiting_dots": bool(dlg_det._has_waiting_dots(bgr)),
        "dialogue_hit_kind": dlg_hit.kind if dlg_hit is not None else None, "has_text_input_modal": has_modal,
        "pickup_hit": {"label": pick_hit.label, "kind": pick_hit.kind, "box": list(pick_hit.box)} if pick_hit is not None else None,
        "has_jump_prompt": bool(jump_vision.has_jump_prompt(bgr)), "is_sprinting": bool(_is_sprinting(bgr)),
        "ocean": {"side": oside, "fish_count": len(cv_mod.detect_fish_shadows(bgr, ocean_mask=om)) if oside else 0},
        "river": {"side": rside, "fish_count": len(rv_mod.detect_river_fish_shadows(bgr, water_mask=rm)) if rside else 0},
    }

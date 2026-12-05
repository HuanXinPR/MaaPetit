"""MaaPetit MCP server: lets a user's own AI tool help with setup and optional game debugging.

Speaks MCP over stdio with the standard library only in default/write modes.
Reading is always available. Writing needs --allow-write and the app to be closed.
Optional live capture, water-vision diagnostics, bounded foreground input and task execution
require explicitly passing --allow-game-control (disabled by default; strictly scoped to
the Petit Planet / 星布谷地 window, with automatic UID masking on saved/returned captures).
"""
from datetime import datetime
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "mxu-MaaPetit.json"
BACKUPS = ROOT / "config" / "ai-backups"
MANUAL = ROOT / "docs" / "manual.md"
PROTOCOL_VERSION = "2025-06-18"
MAX_BACKUPS = 20
START_TASK = "__MXU_PRETASK__start_game"
# Not safe to turn on for users: they exist for development and need manual setup.
HIDDEN_GROUPS = {"developer", "developer_zhaoxi", "developer_xinghai"}
BACKUP_NAME_RE = re.compile(r"^mxu-MaaPetit-\d{8}-\d{6}-[0-9a-f]{6}\.json$")
MAX_BATCH_OPS = 50


class ToolError(Exception):
    """A problem the AI can explain to the user or correct."""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_interface():
    data = read_json(ROOT / "interface.json")
    tasks, options, presets, pretasks, global_options = (
        list(data.get("task", [])), dict(data.get("option", {})), list(data.get("preset", [])),
        list(data.get("pretask", [])), list(data.get("global_option", [])))
    for name in data.get("import", []):
        part = read_json(ROOT / name)
        tasks += part.get("task", [])
        options.update(part.get("option", {}))
        presets += part.get("preset", [])
        pretasks += part.get("pretask", [])
        global_options += part.get("global_option", [])
    return {"version": data.get("version"), "tasks": tasks, "options": options, "presets": presets,
            "pretasks": pretasks, "global_options": global_options}


def visible(task):
    return not task.get("developer_only") and not HIDDEN_GROUPS.intersection(task.get("group", []))


def task_definitions(interface):
    definitions = {task["name"]: task for task in interface["tasks"]}
    for item in interface["pretasks"]:
        definitions[f"__MXU_PRETASK__{item.get('name') or item.get('exec')}"] = {**item, "name": f"__MXU_PRETASK__{item.get('name') or item.get('exec')}"}
    return definitions


def option_keys(option_key, options, found=None):
    """An option and every option nested under its cases."""
    found = [] if found is None else found
    if option_key in found or option_key not in options:
        return found
    found.append(option_key)
    for case in options[option_key].get("cases", []):
        for nested in case.get("option", []):
            option_keys(nested, options, found)
    return found


def describe_option(key, definition):
    kind = definition.get("type", "select")
    result = {"key": key, "type": kind, "label": definition.get("label"),
              "description": definition.get("description")}
    if kind in ("select", "checkbox"):
        result["cases"] = [{"name": case["name"], "label": case.get("label")} for case in definition.get("cases", [])]
        result["default"] = definition.get("default_case")
    elif kind == "switch":
        result["default"] = definition.get("default_case")
    elif kind in ("input", "hotkey"):
        entries = definition.get("inputs" if kind == "input" else "hotkeys", [])
        result["fields"] = [{"name": item["name"], "label": item.get("label"), "default": item.get("default"),
                             "format": item.get("pattern_msg")} for item in entries]
    return result


def running():
    """Whether the app holds the config. Unknown counts as running, so writes stay safe."""
    if os.name != "nt":
        return True
    try:
        output = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq MaaPetit.exe", "/NH"],
            capture_output=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout or b""
    except (OSError, subprocess.SubprocessError):
        return True
    return b"maapetit.exe" in output.lower()


def load_config():
    if not CONFIG.is_file():
        return None
    return read_json(CONFIG)


def page_of(config, page):
    if config is None:
        raise ToolError("还没有配置文件。请先打开一次 MaaPetit，完成首次设置后关闭，再继续。")
    instances = config.get("instances", [])
    matches = [item for item in instances if item.get("name") == page or item.get("id") == page]
    if len(matches) != 1:
        raise ToolError(f"找不到配置页「{page}」。现有配置页：{[item.get('name') for item in instances]}")
    return matches[0]


def task_of(page, task_name):
    tasks = [task for task in page.get("tasks", []) if task.get("taskName") == task_name]
    if not tasks:
        raise ToolError(f"配置页「{page.get('name')}」没有任务 {task_name}，可以用 add_task 添加。")
    return tasks[0]


def checked_value(key, definition, value):
    """Convert a plain JSON value to the app's stored form, or explain what is wrong."""
    kind = definition.get("type", "select")
    if kind == "switch":
        if not isinstance(value, bool):
            raise ToolError(f"选项 {key} 需要 true 或 false。")
        return {"type": "switch", "value": value}
    names = [case["name"] for case in definition.get("cases", [])]
    if kind == "select":
        if value not in names:
            raise ToolError(f"选项 {key} 只能选择 {names}。")
        return {"type": "select", "caseName": value}
    if kind == "checkbox":
        if not isinstance(value, list) or any(item not in names for item in value):
            raise ToolError(f"选项 {key} 需要从 {names} 中选择的数组。")
        return {"type": "checkbox", "caseNames": value}
    if kind in ("input", "hotkey"):
        entries = definition.get("inputs" if kind == "input" else "hotkeys", [])
        if not isinstance(value, dict) or any(not isinstance(item, str) for item in value.values()):
            raise ToolError(f"选项 {key} 需要字段名到字符串的对象：{[item['name'] for item in entries]}")
        allowed = {item["name"]: item for item in entries}
        for name, text in value.items():
            if name not in allowed:
                raise ToolError(f"选项 {key} 没有字段 {name}。")
            pattern = allowed[name].get("verify")
            if pattern and not re.search(pattern, text):
                raise ToolError(f"{key}.{name} 的值不符合要求：{allowed[name].get('pattern_msg') or pattern}")
        return {"type": kind, "values": {**{item["name"]: item.get("default", "") for item in entries}, **value}}
    raise ToolError(f"选项 {key} 的类型 {kind} 暂不支持修改。")


def _backup_current_config(previous_config=None):
    """在修改配置前自动保存一份备份到 `config/ai-backups/`，保留最近 `MAX_BACKUPS` 份。"""
    BACKUPS.mkdir(parents=True, exist_ok=True)
    raw_bytes = None
    if previous_config is not None:
        raw_bytes = json.dumps(previous_config, ensure_ascii=False, indent=2).encode("utf-8")
    elif CONFIG.is_file():
        raw_bytes = CONFIG.read_bytes()
    if raw_bytes is None:
        return None
    backup = BACKUPS / f"mxu-MaaPetit-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}.json"
    backup.write_bytes(raw_bytes)
    for old in sorted(BACKUPS.glob("mxu-MaaPetit-*.json"))[:-MAX_BACKUPS]:
        old.unlink(missing_ok=True)
    return str(backup.relative_to(ROOT))


def save_config(config, *, via_gui=False, previous_config=None):
    """Back up, then hot-push via GUI control bridge or atomically replace on disk."""
    backup_rel = _backup_current_config(previous_config)
    if via_gui:
        _call_gui(lambda gc: gc.put_config(ROOT, config))
        return backup_rel
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=CONFIG.parent, prefix=".mxu-ai-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
        os.replace(temp, CONFIG)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    return backup_rel


def _gui_client():
    return _import_ai("gui_client")


def _call_gui(fn):
    gc = _gui_client()
    try:
        return fn(gc)
    except (gc.GuiBridgeUnavailable, gc.GuiBridgeError) as err:
        raise ToolError(str(err)) from err


def _probe_gui_status():
    return _gui_client().probe_status(ROOT)


# ---------- Reading ----------

def get_setup_status(_):
    interface = load_interface()
    app_running = running()
    gui_status = _probe_gui_status() if app_running else None
    gui_avail = gui_status is not None
    config = load_config()
    if config is None and gui_avail:
        try:
            config = _gui_client().get_config(ROOT)
        except Exception:
            config = None
    can_write = bool(ALLOW_WRITE and ((not app_running and config is not None) or gui_avail))
    status = {
        "version": interface["version"], "app_running": app_running,
        "gui_bridge_available": gui_avail,
        "gui_running_instances": list(gui_status.get("active_running_instances") or []) if gui_status else [],
        "config_exists": config is not None,
        "can_write": can_write, "write_enabled": ALLOW_WRITE,
        "first_run_notice_confirmed": False, "pages": [],
        "requirements": ["游戏画面为 16:9 窗口模式，推荐 1920×1080 或 1280×720",
                         "若游戏以管理员权限运行，请同样以管理员权限启动 MaaPetit",
                         "核对「设置 → 任务设置 → 游戏键位与对话辅助」符合当前操作习惯",
                         "所选任务涉及的界面或地图功能（如星空街市、足迹手册）已在游戏内解锁"],
    }
    if config:
        status["first_run_notice_confirmed"] = bool(config.get("settings", {}).get("setupVersion"))
        status["pages"] = [{
            "name": page.get("name"),
            "loop_settings": page.get("loopSettings"),
            "tasks": [
                {"id": task.get("id"), "task": task.get("taskName"), "enabled": task.get("enabled", False)}
                for task in page.get("tasks", [])
            ],
        } for page in config.get("instances", [])]
    return status


def _load_readable_config():
    """读取当前配置：GUI 控制桥在线时优先取最新内存态，否则读取磁盘 `mxu-MaaPetit.json`。"""
    if running() and _probe_gui_status() is not None:
        try:
            return _gui_client().get_config(ROOT)
        except Exception:
            pass
    return load_config()


def list_tasks(_):
    interface = load_interface()
    definitions = task_definitions(interface)
    return [{"name": name, "label": task.get("label"), "description": task.get("description"),
             "group": task.get("group", []), "default_enabled": task.get("default_check", False),
             "options": task.get("option", [])}
            for name, task in definitions.items() if visible(task)]


def get_task_options(args):
    if args["task"] == "__MXU_GOTO__":
        result = {
            "options": [
                {"key": "target_step", "type": "integer", "label": "目标步骤（1-based）", "min": 1, "max": 50, "default": 1},
                {"key": "target_task_id", "type": "string", "label": "目标任务 ID（优先于 target_step）", "default": ""},
                {"key": "max_jumps", "type": "integer", "label": "最大跳转次数（0 表示无限）", "min": 0, "max": 999, "default": 0},
                {"key": "wait_seconds", "type": "number", "label": "跳转前等待秒数", "min": 0.0, "max": 3600.0, "default": 2.0},
            ]
        }
        page = args.get("page")
        if page:
            saved = _task_of_id(page_of(_load_readable_config(), page), "__MXU_GOTO__", args.get("task_id")).get("optionValues", {})
            result["current"] = _call_ai("override_builder", lambda ob: ob.extract_saved_goto_params(saved))
        return result
    interface = load_interface()
    task = task_definitions(interface).get(args["task"])
    if not task or not visible(task):
        raise ToolError(f"没有任务 {args['task']}，可以先调用 list_tasks。")
    keys = []
    for key in task.get("option", []):
        option_keys(key, interface["options"], keys)
    result = {"options": [describe_option(key, interface["options"][key]) for key in keys]}
    page = args.get("page")
    if page:
        saved = _task_of_id(page_of(_load_readable_config(), page), args["task"], args.get("task_id")).get("optionValues", {})
        result["current"] = {key: saved[key] for key in keys if key in saved}
    return result


def read_manual(args):
    text = MANUAL.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^(?=## )", text)
    titles = [section.splitlines()[0][3:] for section in sections if section.startswith("## ")]
    wanted = args.get("section")
    if not wanted:
        return {"sections": titles}
    for section in sections:
        if section.startswith(f"## {wanted}"):
            return {"content": section}
    raise ToolError(f"手册没有章节「{wanted}」。现有章节：{titles}")


def list_config_backups(args):
    """列出 `config/ai-backups/` 下由 MCP 生成的配置备份（按修改时间倒序）。"""
    limit = args.get("limit", MAX_BACKUPS)
    if type(limit) is not int or not (1 <= limit <= 50):
        raise ToolError("limit 必须是 1..50 之间的整数。")
    if not BACKUPS.is_dir():
        return {"count": 0, "items": []}
    backups_root = BACKUPS.resolve()
    root_resolved = ROOT.resolve()
    entries = []
    for path in BACKUPS.iterdir():
        if not path.is_file() or not BACKUP_NAME_RE.fullmatch(path.name):
            continue
        rp = path.resolve()
        try:
            rp.relative_to(backups_root)
        except ValueError:
            continue
        st = rp.stat()
        entries.append((st.st_mtime, {
            "name": rp.name,
            "size_bytes": int(st.st_size),
            "modified_at": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "relative_path": rp.relative_to(root_resolved).as_posix(),
        }))
    entries.sort(key=lambda pair: pair[0], reverse=True)
    items = [item for _, item in entries[:limit]]
    return {"total_found": len(entries), "count": len(items), "items": items}


def tool_read_recent_logs(args):
    return _call_ai("diagnostics", lambda mod: mod.read_recent_logs(ROOT, args))


def tool_list_error_snapshots(args):
    return _call_ai("diagnostics", lambda mod: mod.list_error_snapshots(ROOT, args))


def tool_verify_runtime_health(_args):
    return _call_ai("diagnostics", lambda mod: mod.verify_runtime_health(ROOT, load_interface, load_config))


def tool_get_task_status(args):
    log_limit = args.get("log_limit", 10)
    res = _call_ai("task_runner", lambda mod: mod.RUNNER.get_status(ROOT, log_limit=log_limit))
    if running():
        gui_status = _probe_gui_status()
        if gui_status is not None:
            instances = list(gui_status.get("instances") or [])
            active_ids = list(gui_status.get("active_running_instances") or [])
            res["mode"] = "gui_bridge"
            res["gui_pid"] = gui_status.get("pid")
            res["gui_instances"] = instances
            res["active_running_instances"] = active_ids
            if type(log_limit) is int and log_limit > 0:
                # 优先取运行中实例的 mxu-agent PID 读取 debug/messages/*-<pid>.log；若暂无则回退最新日志。
                ordered = sorted(instances, key=lambda it: it.get("id") not in active_ids)
                agent_pids = [p for it in ordered for p in (it.get("agent_pids") or []) if type(p) is int and p > 0]
                if agent_pids:
                    pid_logs = _call_ai("diagnostics", lambda mod: mod.read_recent_logs(
                        ROOT, {"source": "messages", "limit": log_limit, "pid": agent_pids[0]}))
                    if pid_logs.get("lines"):
                        res["recent_logs"] = pid_logs["lines"]
                        res["recent_logs_pid"] = agent_pids[0]
    return res


def tool_get_session_overrides(_args):
    return _call_ai("task_runner", lambda mod: mod.RUNNER.get_session_overrides())


# ---------- Writing ----------

def _require_write_flag():
    if not ALLOW_WRITE:
        raise ToolError("当前是只读模式。请让用户在「设置 → AI 助手」开启写入，并用新命令重新添加 MCP。")


def _writable_context():
    """返回 `(config, via_gui, previous_config)`；客户端运行时自动走本地鉴权控制桥热读写。"""
    _require_write_flag()
    if running():
        gc = _gui_client()
        try:
            cfg = gc.get_config(ROOT)
        except gc.GuiBridgeUnavailable as err:
            raise ToolError(
                "MaaPetit 正在运行且本地控制桥不可达（可能为旧版客户端），直接写盘会被覆盖。"
                "请先关闭软件，或升级重启到带本地控制桥的版本后重试。"
            ) from err
        except gc.GuiBridgeError as err:
            raise ToolError(str(err)) from err
        return cfg, True, copy.deepcopy(cfg)
    config = load_config()
    if config is None:
        raise ToolError("还没有配置文件。请先打开一次 MaaPetit，完成首次设置后关闭，再继续。")
    return config, False, None


def writable_config():
    config, _, _ = _writable_context()
    return config


def _with_write_meta(payload, config, via_gui, prev_cfg, *, backup_key="backup"):
    payload[backup_key] = save_config(config, via_gui=via_gui, previous_config=prev_cfg)
    if via_gui:
        payload["applied_via"] = "gui_bridge"
    return payload


_GOTO_KEYS = ("target_step", "target_task_id", "max_jumps", "wait_seconds")


def _task_of_id(page, task_name, task_id=None):
    if task_id is not None and str(task_id).strip():
        tid = str(task_id).strip()
        for task in page.get("tasks", []):
            if task.get("taskName") == task_name and task.get("id") == tid:
                return task
        raise ToolError(f"配置页「{page.get('name')}」没有 id={tid} 的任务 {task_name}。")
    return task_of(page, task_name)


def _extract_goto_args(src):
    raw = {}
    for container in ("optionValues", "goto_params", "param_override"):
        if isinstance(src.get(container), dict):
            raw.update(src[container])
    for key in _GOTO_KEYS:
        if key in src:
            raw[key] = src[key]
    return raw


def _apply_enable(page, task_name, enabled, *, task_id=None):
    task = _task_of_id(page, task_name, task_id)
    if not isinstance(enabled, bool):
        raise ToolError("enabled 需要 true 或 false。")
    task["enabled"] = enabled
    res = {"op": "enable", "task": task_name, "enabled": enabled}
    if task_id is not None and str(task_id).strip():
        res["id"] = str(task_id).strip()
    return res


def _apply_add(page, interface, task_name, *, goto_params=None):
    if task_name == "__MXU_GOTO__":
        def _build_goto(ob):
            val = ob.validate_goto_params(goto_params or {})
            return val, ob.goto_params_to_option_values(val)

        validated, stored_ov = _call_ai("override_builder", _build_goto)
        new_id = uuid4().hex[:7]
        page.setdefault("tasks", []).append({
            "id": new_id, "taskName": "__MXU_GOTO__", "enabled": True,
            "optionValues": stored_ov, "expanded": False,
        })
        return {"op": "add", "task": task_name, "id": new_id, "params": validated, "optionValues": stored_ov}
    definition = task_definitions(interface).get(task_name)
    if not definition or not visible(definition):
        raise ToolError(f"没有任务 {task_name}，可以先调用 list_tasks。")
    if any(task.get("taskName") == task_name for task in page.get("tasks", [])):
        raise ToolError(f"配置页已经有任务 {task_name}。")
    page.setdefault("tasks", []).append({"id": uuid4().hex[:7], "taskName": task_name, "enabled": True,
                                         "optionValues": {}, "expanded": False})
    return {"op": "add", "task": task_name}


def _apply_remove(page, task_name, *, task_id=None):
    tasks = page.get("tasks", [])
    if task_id is not None and str(task_id).strip():
        tid = str(task_id).strip()
        kept = [task for task in tasks if not (task.get("taskName") == task_name and task.get("id") == tid)]
    else:
        kept = [task for task in tasks if task.get("taskName") != task_name]
    if len(kept) == len(tasks):
        raise ToolError(f"配置页「{page.get('name')}」没有任务 {task_name}。")
    page["tasks"] = kept
    return {"op": "remove", "task": task_name, "removed_count": len(tasks) - len(kept)}


def _apply_option(page, interface, task_name, option_key, raw_value, *, task_id=None):
    if task_name == "__MXU_GOTO__":
        if option_key not in _GOTO_KEYS:
            raise ToolError(f"虚拟跳转任务 {task_name} 没有选项 {option_key}。可用选项：{list(_GOTO_KEYS)}")
        task = _task_of_id(page, task_name, task_id)

        def _update_goto(ob):
            cur = ob.extract_saved_goto_params(task.get("optionValues"))
            cur[option_key] = raw_value
            val = ob.validate_goto_params(cur)
            return val, ob.goto_params_to_option_values(val)

        validated, stored_ov = _call_ai("override_builder", _update_goto)
        task["optionValues"] = stored_ov
        return {
            "op": "option", "task": task_name, "id": task.get("id"),
            "option": option_key, "stored": validated[option_key],
            "params": validated, "optionValues": stored_ov,
        }
    definition = task_definitions(interface).get(task_name)
    if not definition or not visible(definition):
        raise ToolError(f"没有任务 {task_name}。")
    allowed = []
    for key in definition.get("option", []):
        option_keys(key, interface["options"], allowed)
    if option_key not in allowed:
        raise ToolError(f"任务 {task_name} 没有选项 {option_key}。可用选项：{allowed}")
    task = task_of(page, task_name)
    value = checked_value(option_key, interface["options"][option_key], raw_value)
    task.setdefault("optionValues", {})[option_key] = value
    return {"op": "option", "task": task_name, "option": option_key, "stored": value}


def _apply_loop(page, raw_args):
    if "enabled" not in raw_args or not isinstance(raw_args["enabled"], bool):
        raise ToolError("enabled 需要 true 或 false。")
    payload = {
        "enabled": raw_args["enabled"],
        "count": raw_args.get("count", 0),
        "interval_secs": raw_args["interval_secs"] if "interval_secs" in raw_args else raw_args.get("intervalSecs", 0),
        "stop_on_error": raw_args["stop_on_error"] if "stop_on_error" in raw_args else raw_args.get("stopOnError", False),
    }

    def _validate(ob):
        lc = ob.validate_loop_config(payload)
        return lc, ob.loop_config_to_settings(lc)

    lc, settings = _call_ai("override_builder", _validate)
    page["loopSettings"] = settings
    return {"op": "loop", "page": page.get("name"), "loop_config": lc, "loop_settings": settings}


def _apply_game_key(config, interface, option_key, raw_value):
    allowed_keys = [key for key in interface["global_options"] if key.startswith("GameKey")]
    if option_key not in allowed_keys:
        raise ToolError(f"按键选项只能是 {allowed_keys}。")
    value = checked_value(option_key, interface["options"][option_key], raw_value)
    config.setdefault("globalOptionValues", {})[option_key] = value
    return {"op": "game_key", "option": option_key, "stored": value}


def set_task_enabled(args):
    config, via_gui, prev_cfg = _writable_context()
    page = page_of(config, args["page"])
    _apply_enable(page, args["task"], args["enabled"], task_id=args.get("task_id"))
    return _with_write_meta({"task": args["task"], "enabled": args["enabled"]}, config, via_gui, prev_cfg)


def add_task(args):
    config, via_gui, prev_cfg = _writable_context()
    page = page_of(config, args["page"])
    goto_params = _extract_goto_args(args) if args["task"] == "__MXU_GOTO__" else None
    res = _apply_add(page, load_interface(), args["task"], goto_params=goto_params)
    out = {"task": args["task"]}
    if "id" in res:
        out["id"] = res["id"]
    if "params" in res:
        out["params"] = res["params"]
    if "optionValues" in res:
        out["optionValues"] = res["optionValues"]
    return _with_write_meta(out, config, via_gui, prev_cfg)


def remove_task(args):
    config, via_gui, prev_cfg = _writable_context()
    page = page_of(config, args["page"])
    res = _apply_remove(page, args["task"], task_id=args.get("task_id"))
    return _with_write_meta({"task": args["task"], "removed_count": res["removed_count"]}, config, via_gui, prev_cfg)


def reorder_tasks(args):
    """按提供的完整任务名数组重排配置页任务顺序（拒绝缺项、重复或未知项）。"""
    config, via_gui, prev_cfg = _writable_context()
    page = page_of(config, args["page"])
    desired = args["tasks"]
    if not isinstance(desired, list) or any(not isinstance(item, str) for item in desired):
        raise ToolError("tasks 必须是任务名字符串数组。")
    if len(set(desired)) != len(desired):
        raise ToolError("tasks 不能包含重复任务名。")
    current_tasks = page.get("tasks", [])
    current_names = [t.get("taskName") for t in current_tasks]
    if len(set(current_names)) != len(current_names):
        raise ToolError("当前配置页存在同名重复任务，无法按名称安全重排。")
    if set(desired) != set(current_names):
        missing = [n for n in current_names if n not in desired]
        unknown = [n for n in desired if n not in current_names]
        raise ToolError(f"tasks 必须与配置页现有任务完全一致（缺少：{missing}，未知：{unknown}）。")
    by_name = {t.get("taskName"): t for t in current_tasks}
    page["tasks"] = [by_name[name] for name in desired]
    return _with_write_meta({"page": page.get("name"), "tasks": desired}, config, via_gui, prev_cfg)


def set_task_option(args):
    config, via_gui, prev_cfg = _writable_context()
    page = page_of(config, args["page"])
    res = _apply_option(page, load_interface(), args["task"], args["option"], args["value"], task_id=args.get("task_id"))
    out = {"option": args["option"], "stored": res["stored"]}
    if "params" in res:
        out["params"] = res["params"]
    if "optionValues" in res:
        out["optionValues"] = res["optionValues"]
    return _with_write_meta(out, config, via_gui, prev_cfg)


def set_page_loop(args):
    """设置并持久化指定配置页的队列循环配置（`loopSettings`）。"""
    config, via_gui, prev_cfg = _writable_context()
    raw_page = args.get("page")
    if raw_page is not None and str(raw_page).strip():
        page = page_of(config, str(raw_page).strip())
    else:
        gui_status = _probe_gui_status() if via_gui else None
        _, _, page = _resolve_target_instance(config, gui_status, None)
        if page is None:
            raise ToolError("找不到目标配置页，请显式指定 page。")
    res = _apply_loop(page, args)
    return _with_write_meta(
        {"page": res["page"], "loop_config": res["loop_config"], "loop_settings": res["loop_settings"]},
        config, via_gui, prev_cfg,
    )


def set_game_keys(args):
    config, via_gui, prev_cfg = _writable_context()
    raw_value = args["value"] if "value" in args else args["values"]
    res = _apply_game_key(config, load_interface(), args["option"], raw_value)
    return _with_write_meta({"option": args["option"], "stored": res["stored"]}, config, via_gui, prev_cfg)


def apply_task_config_batch(args):
    """在深拷贝上校验全部批量配置操作；任一失败零写入，全部通过仅生成 1 份备份原子落盘或热推。"""
    config, via_gui, prev_cfg = _writable_context()
    operations = args["operations"]
    if not isinstance(operations, list) or not (1 <= len(operations) <= MAX_BATCH_OPS):
        raise ToolError(f"operations 必须是包含 1..{MAX_BATCH_OPS} 条操作的数组。")
    interface = load_interface()
    draft = copy.deepcopy(config)
    page = page_of(draft, args["page"])
    applied = []
    for idx, item in enumerate(operations):
        if not isinstance(item, dict):
            raise ToolError(f"operations[{idx}] 必须是对象。")
        op = str(item.get("op") or item.get("action") or item.get("type") or "").strip().lower()
        try:
            if op == "add":
                gp = _extract_goto_args(item) if item["task"] == "__MXU_GOTO__" else None
                applied.append(_apply_add(page, interface, item["task"], goto_params=gp))
            elif op == "remove":
                applied.append(_apply_remove(page, item["task"], task_id=item.get("task_id")))
            elif op == "enable":
                applied.append(_apply_enable(page, item["task"], item["enabled"], task_id=item.get("task_id")))
            elif op == "option":
                applied.append(_apply_option(page, interface, item["task"], item["option"], item["value"], task_id=item.get("task_id")))
            elif op == "game_key":
                raw_val = item["value"] if "value" in item else item["values"]
                applied.append(_apply_game_key(draft, interface, item["option"], raw_val))
            elif op == "loop":
                applied.append(_apply_loop(page, item))
            else:
                raise ToolError(f"不支持的操作类型「{op}」，仅支持 add/remove/enable/option/game_key/loop。")
        except KeyError as err:
            raise ToolError(f"operations[{idx}]（{op}）缺少参数 {err}。") from err
        except ToolError as err:
            raise ToolError(f"operations[{idx}]（{op}）校验失败，已取消整批写入：{err}") from err
    return _with_write_meta(
        {"page": page.get("name"), "applied_count": len(applied), "applied": applied},
        draft, via_gui, prev_cfg,
    )


def restore_config_backup(args):
    """校验备份名与合法 JSON 后，先自动备份当前配置再原子替换（或经控制桥热推）恢复。"""
    _require_write_flag()
    via_gui = False
    prev_cfg = None
    if running():
        gc = _gui_client()
        try:
            prev_cfg = gc.get_config(ROOT)
            via_gui = True
        except gc.GuiBridgeUnavailable as err:
            raise ToolError(
                "MaaPetit 正在运行且本地控制桥不可达，无法恢复配置备份。请先关闭软件，或升级重启到带本地控制桥的版本。"
            ) from err
        except gc.GuiBridgeError as err:
            raise ToolError(str(err)) from err
    backup_name = str(args.get("backup_name") or "").strip()
    if not BACKUP_NAME_RE.fullmatch(backup_name):
        raise ToolError("backup_name 格式非法，必须匹配 mxu-MaaPetit-YYYYMMDD-HHMMSS-xxxxxx.json。")
    if not BACKUPS.is_dir():
        raise ToolError(f"找不到备份文件：{backup_name}")
    backups_root = BACKUPS.resolve()
    target = (BACKUPS / backup_name).resolve()
    try:
        target.relative_to(backups_root)
    except ValueError as err:
        raise ToolError("backup_name 路径越界，已拒绝。") from err
    if not target.is_file():
        raise ToolError(f"找不到备份文件：{backup_name}")
    try:
        restored = read_json(target)
    except (OSError, ValueError) as err:
        raise ToolError(f"备份文件 JSON 解析失败：{err}") from err
    if (
        not isinstance(restored, dict)
        or not isinstance(restored.get("instances"), list)
        or not isinstance(restored.get("settings"), dict)
    ):
        raise ToolError("备份文件缺少合法的配置结构（需要顶层对象且包含 instances 列表与 settings 对象）。")
    return _with_write_meta({"restored_from": backup_name}, restored, via_gui, prev_cfg,
                            backup_key="previous_config_backup")


def tool_manage_session_overrides(args):
    """内存态临时热覆盖（无需关闭 MaaPetit.exe）。"""
    _require_write_flag()
    return _call_ai("task_runner", lambda mod: mod.RUNNER.manage_session_overrides(
        args["action"], target=args.get("target"), override=args.get("override")))


def tool_reload_runtime(_args):
    """空闲时热重载 interface.json、校验 pipeline JSON、清理 agent/ 缓存；客户端在线时同步通知重载资源。"""
    _require_write_flag()
    gb = _bridge()
    mcp_res = _call_ai("task_runner", lambda mod: mod.RUNNER.reload_runtime(
        ROOT, load_interface, clear_caches_fn=gb.clear_runtime_caches))
    if running() and _probe_gui_status() is not None:
        gui_res = _call_gui(lambda gc: gc.reload_resources(ROOT))
        return {**mcp_res, "mode": "gui_bridge", "mcp": mcp_res, "gui": gui_res}
    return mcp_res


PAGE = {"type": "string", "description": "配置页名称，来自 get_setup_status"}
TASK = {"type": "string", "description": "任务名，来自 list_tasks"}
ROI = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4,
       "description": "1280×720 归一化矩形区域 [x, y, w, h]"}
IMG_PATH = {"type": "string", "description": "可选，安装目录内的 .png/.jpg 路径；留空则实时截屏"}

READ_TOOLS = {
    "get_setup_status": (get_setup_status, "首先调用。返回版本、软件是否运行、能否写入、现有配置页和任务，以及开始前要向用户确认的事项。", {}, []),
    "list_tasks": (list_tasks, "列出面向用户的全部任务及其说明和选项。", {}, []),
    "get_task_options": (get_task_options, "返回任务的选项、可选值和默认值；提供 page 时同时返回当前值（GUI 控制桥在线时优先取最新内存配置）。",
                         {"task": TASK, "page": PAGE,
                          "task_id": {"type": "string", "description": "可选，同名任务（如多条 __MXU_GOTO__）的精确任务 ID"}}, ["task"]),
    "read_manual": (read_manual, "读取用户手册。不带 section 时列出章节，带 section 时返回该章节。", {"section": {"type": "string"}}, []),
    "list_config_backups": (list_config_backups, "列出 config/ai-backups/ 中由 MCP 生成的配置备份（按时间倒序）。",
                            {"limit": {"type": "integer", "description": "返回条数（1..50，默认 20）"}}, []),
    "read_recent_logs": (tool_read_recent_logs, "读取、过滤、去重并自动脱敏 UID 的最近日志；messages 优先读 debug/messages/*.log，缺失回退 debug/maafw.log。",
                         {"source": {"type": "string", "enum": ["messages", "errors", "ocr", "all"], "description": "日志视图（默认 messages）"},
                          "limit": {"type": "integer", "description": "返回条数（1..100，默认 30）"},
                          "keyword": {"type": "string", "description": "可选子串过滤"},
                          "tail_kb": {"type": "integer", "description": "从文件末尾读取的 KB 数（32..4096，默认 512）"},
                          "pid": {"type": "integer", "description": "可选，仅读取指定 mxu-agent PID 的 debug/messages/*-<pid>.log"}}, []),
    "list_error_snapshots": (tool_list_error_snapshots, "按修改时间倒序列出 debug/on_error 与 debug/mcp_captures 截图及脱敏元信息。",
                             {"folder": {"type": "string", "enum": ["both", "on_error", "mcp_captures"], "description": "目录范围（默认 both）"},
                              "limit": {"type": "integer", "description": "返回条数（1..50，默认 15）"}}, []),
    "verify_runtime_health": (tool_verify_runtime_health, "检查 Python/cv2/maa 依赖、8 个核心模板、pipeline JSON、遥测关闭状态与动作声明。", {}, []),
    "get_task_status": (tool_get_task_status, "非阻塞查询 MCP 托管任务/队列当前状态、耗时、历史记录与最近脱敏进度日志。",
                        {"log_limit": {"type": "integer", "description": "附带最近进度日志条数（0..100，默认 10）"}}, []),
    "get_session_overrides": (tool_get_session_overrides, "查看当前内存态临时 pipeline 热覆盖条目。", {}, []),
}
WRITE_TOOLS = {
    "set_task_enabled": (set_task_enabled, "勾选或取消勾选任务。需要先取得用户同意。",
                         {"page": PAGE, "task": TASK, "enabled": {"type": "boolean"},
                          "task_id": {"type": "string", "description": "可选，同名虚拟跳转项的精确任务 ID"}}, ["page", "task", "enabled"]),
    "add_task": (add_task, "把任务（含虚拟跳转 __MXU_GOTO__）添加到配置页末尾。需要先取得用户同意。",
                 {"page": PAGE, "task": TASK,
                  "target_step": {"type": "integer", "description": "可选，仅 __MXU_GOTO__：目标步骤 1..50"},
                  "target_task_id": {"type": "string", "description": "可选，仅 __MXU_GOTO__：目标任务 ID（优先）"},
                  "max_jumps": {"type": "integer", "description": "可选，仅 __MXU_GOTO__：最大跳转次数 0..999（0=无限）"},
                  "wait_seconds": {"type": "number", "description": "可选，仅 __MXU_GOTO__：跳转前等待秒数 0..3600"}}, ["page", "task"]),
    "remove_task": (remove_task, "从配置页删除指定任务（自动备份）。需要先取得用户同意。",
                    {"page": PAGE, "task": TASK,
                     "task_id": {"type": "string", "description": "可选，仅删除指定 ID 的同名任务（如 __MXU_GOTO__）"}}, ["page", "task"]),
    "reorder_tasks": (reorder_tasks, "按完整任务名数组重排配置页任务顺序（拒缺项/重复/未知项，自动备份）。需要先取得用户同意。",
                      {"page": PAGE, "tasks": {"type": "array", "items": {"type": "string"}}}, ["page", "tasks"]),
    "set_task_option": (set_task_option, "修改任务选项（含 __MXU_GOTO__ 的 target_step/target_task_id/max_jumps/wait_seconds）。需要先取得用户同意。",
                        {"page": PAGE, "task": TASK, "option": {"type": "string"}, "value": {},
                         "task_id": {"type": "string", "description": "可选，同名 __MXU_GOTO__ 项的精确任务 ID"}}, ["page", "task", "option", "value"]),
    "set_page_loop": (set_page_loop, "设置并持久化配置页的队列循环参数（loopSettings）。需要先取得用户同意。",
                      {"page": PAGE,
                       "enabled": {"type": "boolean", "description": "是否启用队列循环"},
                       "count": {"type": "integer", "description": "循环总轮数（0..999，0 表示无限循环，默认 0）"},
                       "interval_secs": {"type": "integer", "description": "轮次间隔秒数（0..86400，默认 0）"},
                       "stop_on_error": {"type": "boolean", "description": "单步失败时是否立即停止循环（默认 false）"}}, ["enabled"]),
    "set_game_keys": (set_game_keys, "修改全局游戏键位选项（如 GameKey_Skip）。select 传 case 名到 value，input/hotkey 传字段对象到 value 或 values。需要先取得用户同意。",
                      {"option": {"type": "string"}, "value": {}, "values": {"type": "object"}}, ["option"]),
    "apply_task_config_batch": (apply_task_config_batch, "原子批量修改配置（op: add/remove/enable/option/game_key/loop）；任一失败零写入，全部通过仅生成 1 份备份。",
                                {"page": PAGE, "operations": {"type": "array", "items": {"type": "object"}}}, ["page", "operations"]),
    "restore_config_backup": (restore_config_backup, "按备份文件名恢复配置（先备份当前配置再原子替换）。需要先取得用户同意。",
                              {"backup_name": {"type": "string", "description": "格式 mxu-MaaPetit-YYYYMMDD-HHMMSS-xxxxxx.json"}}, ["backup_name"]),
    "manage_session_overrides": (tool_manage_session_overrides, "管理内存态临时 pipeline 热覆盖（get/set/delete/clear，无需关闭 MaaPetit.exe）。",
                                 {"action": {"type": "string", "enum": ["get", "set", "delete", "clear"]},
                                  "target": {"type": "string", "description": "节点名或任务名（set/delete 必填）"},
                                  "override": {"type": "object", "description": "节点覆盖对象（set 必填）"}}, ["action"]),
    "reload_runtime": (tool_reload_runtime, "空闲时校验 pipeline JSON、重载 interface.json 并清理 agent/ 纯 Python 模块缓存。", {}, []),
}
ALLOW_WRITE = False
ALLOW_GAME_CONTROL = False


def _import_ai(module_name):
    ai_dir = Path(__file__).resolve().parent
    root_dir = str(ai_dir.parent)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    if module_name in ("diagnostics", "gui_client"):
        # 通过 `ai.*` 命名空间加载，避免占坑顶层 `sys.modules` 遮蔽 `agent/` 同名模块。
        return importlib.import_module(f"ai.{module_name}")
    if str(ai_dir) not in sys.path:
        sys.path.append(str(ai_dir))
    return __import__(module_name)


def _bridge():
    return _import_ai("game_bridge")


def _call_ai(module_name, fn):
    gb = _bridge()
    mod = gb if module_name == "game_bridge" else _import_ai(module_name)
    try:
        return fn(mod)
    except gb.BridgeError as err:
        raise ToolError(str(err)) from err


def _call_bridge(fn):
    return _call_ai("game_bridge", fn)


def tool_find_game_window(_args):
    return _call_bridge(lambda gb: gb.find_game_window_info(maapetit_running=running()))


def tool_capture_game_screen(args):
    return _call_bridge(lambda gb: gb.capture_game_screen(ROOT, args))


def tool_inspect_water_vision(args):
    return _call_bridge(lambda gb: gb.inspect_water_vision(ROOT, args))


def tool_move_camera(args):
    return _call_bridge(lambda gb: gb.move_camera(ROOT, args))


def tool_game_key_action(args):
    return _call_bridge(lambda gb: gb.game_key_action(ROOT, args))


def tool_game_click(args):
    return _call_bridge(lambda gb: gb.game_click(ROOT, args))


def tool_run_task_entry(args):
    return _call_bridge(lambda gb: gb.run_task_entry(
        ROOT, load_interface(), args, maapetit_running=running(), config=load_config()))


def _validate_wait_seconds(raw, *, default=8.0, low=0.5, high=20.0):
    val = default if raw is None else raw
    if isinstance(val, bool):
        raise ToolError("wait_seconds 必须是数字。")
    try:
        num = float(val)
    except (TypeError, ValueError) as err:
        raise ToolError("wait_seconds 必须是数字。") from err
    if not (low <= num <= high):
        raise ToolError(f"wait_seconds 必须在 {low:g}..{high:g} 秒之间。")
    return num


def _validate_bool_opt(args, key, default=False):
    val = args.get(key, default)
    if not isinstance(val, bool):
        raise ToolError(f"{key} 必须是布尔值。")
    return val


def _resolve_target_instance(config, gui_status, explicit_page):
    """解析目标配置页：显式 page > 首个运行中实例 > 首个配置页。"""
    instances = config.get("instances", []) if isinstance(config, dict) else []
    if explicit_page is not None and str(explicit_page).strip():
        inst = page_of(config, str(explicit_page).strip())
        return inst.get("id"), inst.get("name"), inst
    if gui_status:
        active_ids = gui_status.get("active_running_instances") or []
        for aid in active_ids:
            for inst in instances:
                if inst.get("id") == aid:
                    return inst.get("id"), inst.get("name"), inst
        gui_insts = gui_status.get("instances") or []
        if active_ids:
            for gi in gui_insts:
                if gi.get("id") == active_ids[0]:
                    return gi.get("id"), gi.get("name"), None
    if instances:
        inst = instances[0]
        return inst.get("id"), inst.get("name"), inst
    return None, None, None


def _enabled_public_task_specs(inst_obj, interface, ob, *, use_saved=True, inst_name=None, timeout_seconds=None):
    """提取配置页中已勾选且可执行的公开任务与虚拟 `__MXU_GOTO__`（跳过 `__MXU_PRETASK__*`），保留各自 `id`。"""
    if not isinstance(inst_obj, dict):
        raise ToolError("找不到目标配置页，无法自动收集已勾选任务；请显式指定 page 或 task。")
    gb = _bridge()
    by_name = {t["name"]: t for t in interface.get("tasks", []) if t.get("name")}
    specs = []
    for item in inst_obj.get("tasks", []):
        if item.get("enabled") is not True:
            continue
        tname = str(item.get("taskName") or "").strip()
        if not tname or tname.startswith("__MXU_PRETASK__"):
            continue
        tid = str(item.get("id") or "").strip()
        if tname == ob.GOTO_TASK_NAME:
            try:
                gp = ob.extract_saved_goto_params(item.get("optionValues"))
            except gb.BridgeError as err:
                raise ToolError(str(err)) from err
            spec = {"type": "goto", "task": ob.GOTO_TASK_NAME, **gp}
            if tid:
                spec["id"] = tid
            specs.append(spec)
            continue
        tdef = by_name.get(tname)
        if tdef and ob.is_task_allowed(tdef) and tdef.get("entry"):
            spec = {"task": tname, "use_saved_config": use_saved}
            if tid:
                spec["id"] = tid
            if inst_name:
                spec["page"] = inst_name
            if timeout_seconds is not None:
                spec["timeout_seconds"] = timeout_seconds
            specs.append(spec)
    if not specs:
        raise ToolError(f"配置页「{inst_obj.get('name')}」没有已勾选且可执行的公开任务。")
    return specs


def _enabled_public_task_names(inst_obj, interface, ob):
    """兼容辅助：返回已勾选公开任务名（含 `__MXU_GOTO__`，跳过 `__MXU_PRETASK__*`）。"""
    return [s["task"] for s in _enabled_public_task_specs(inst_obj, interface, ob)]


def _resolve_gui_loop_config(args, inst_obj, tr, gb, *, default_stop=True):
    """解析队列循环配置：显式 `loop_config` > `loop_count`/`loop_interval_seconds` > 已保存 `loopSettings`。"""
    try:
        if args.get("loop_config") is not None:
            return tr.validate_loop_config(args["loop_config"], default_stop_on_error=default_stop)
        if args.get("loop_count") is not None or args.get("loop_interval_seconds") is not None:
            cnt = 0 if args.get("loop_count") is None else args["loop_count"]
            iv = 0 if args.get("loop_interval_seconds") is None else args["loop_interval_seconds"]
            return tr.validate_loop_config({
                "enabled": True, "count": cnt, "interval_secs": iv, "stop_on_error": default_stop,
            })
        if isinstance(inst_obj, dict):
            ls = inst_obj.get("loopSettings")
            if isinstance(ls, dict) and ls.get("enabled") is True:
                return tr.validate_loop_config(ls)
    except gb.BridgeError as err:
        raise ToolError(str(err)) from err
    return None


def _resolve_gui_start_index(args, tasks_payload, tr, gb):
    try:
        return tr.resolve_start_from_index(
            args.get("start_from"), tasks_payload, start_from_index=args.get("start_from_index"),
        )
    except gb.BridgeError as err:
        raise ToolError(str(err)) from err


def _build_gui_tasks(interface, config, raw_items, *, default_page=None, inst_obj=None):
    """按白名单与已保存配置 + 内存热覆盖 + param_override 构造 GUI 控制桥的 `tasks` 数组（支持 `__MXU_GOTO__`）。"""
    if not isinstance(raw_items, list) or not (1 <= len(raw_items) <= 20):
        raise ToolError("items 必须是包含 1..20 项的数组。")
    gb = _bridge()
    tr = _import_ai("task_runner")
    sess = tr.RUNNER.get_session_overrides().get("overrides") or {}
    id_queues = {}
    for it in (inst_obj.get("tasks", []) if isinstance(inst_obj, dict) else []):
        if it.get("taskName") and it.get("id"):
            id_queues.setdefault(it["taskName"], []).append(str(it["id"]))
    tasks_out = []
    for idx, item in enumerate(raw_items):
        spec = {"task": item} if isinstance(item, str) else item
        if not isinstance(spec, dict):
            raise ToolError(f"items[{idx}] 必须是任务名字符串或对象。")
        tname_raw = str(spec.get("task") or "").strip()
        is_goto = (
            str(spec.get("type") or "").strip().lower() == "goto"
            or tname_raw == tr.GOTO_TASK_NAME
            or str(spec.get("entry") or "").strip() == tr.GOTO_ENTRY
        )
        explicit_id = str(spec.get("id") or "").strip()
        page_ref = spec.get("page") if spec.get("page") is not None else default_page
        if is_goto:
            use_saved = spec.get("use_saved_config", True)
            if not isinstance(use_saved, bool):
                raise ToolError(f"items[{idx}].use_saved_config 必须是布尔值。")
            if explicit_id:
                resolved_id = explicit_id
                if explicit_id in id_queues.get(tr.GOTO_TASK_NAME, []):
                    id_queues[tr.GOTO_TASK_NAME].remove(explicit_id)
            elif id_queues.get(tr.GOTO_TASK_NAME):
                resolved_id = id_queues[tr.GOTO_TASK_NAME].pop(0)
            else:
                resolved_id = ""
            raw_goto = {}
            if isinstance(spec.get("param_override"), dict):
                raw_goto.update(spec["param_override"])
            for gk in tr.GOTO_OPTION_KEYS:
                if gk in spec:
                    raw_goto[gk] = spec[gk]
            try:
                if not raw_goto and use_saved and isinstance(config, dict):
                    ov = tr.build_task_pipeline_override(
                        interface, config, tr.GOTO_TASK_NAME, page=page_ref,
                        task_id=resolved_id or None,
                        use_saved_config=True, session_overrides=sess,
                    )
                else:
                    ov = tr.validate_goto_params(raw_goto)
            except gb.BridgeError as err:
                raise ToolError(str(err)) from err
            entry_obj = {"name": tr.GOTO_TASK_NAME, "entry": tr.GOTO_ENTRY, "pipeline_override": ov}
            if resolved_id:
                entry_obj["id"] = resolved_id
            tasks_out.append(entry_obj)
            continue
        use_saved = spec.get("use_saved_config", True)
        if not isinstance(use_saved, bool):
            raise ToolError(f"items[{idx}].use_saved_config 必须是布尔值。")
        if explicit_id:
            resolved_id = explicit_id
            if explicit_id in id_queues.get(tname_raw, []):
                id_queues[tname_raw].remove(explicit_id)
        elif id_queues.get(tname_raw):
            resolved_id = id_queues[tname_raw].pop(0)
        else:
            resolved_id = ""
        try:
            tdef = tr.resolve_allowed_task(interface, tname_raw)
            ov = tr.build_task_pipeline_override(
                interface, config, tname_raw, page=page_ref,
                task_id=resolved_id or None,
                use_saved_config=use_saved, session_overrides=sess,
                param_override=spec.get("param_override"),
            )
        except gb.BridgeError as err:
            raise ToolError(str(err)) from err
        entry_obj = {"name": tname_raw, "entry": str(tdef["entry"]), "pipeline_override": ov}
        if resolved_id:
            entry_obj["id"] = resolved_id
        tasks_out.append(entry_obj)
    return tasks_out


def tool_start_task(args):
    if running():
        gui_status = _probe_gui_status()
        if gui_status is not None:
            reload_res = _validate_bool_opt(args, "reload_resources", False)
            auto_conn = _validate_bool_opt(args, "auto_connect", True)
            cfg = _call_gui(lambda gc: gc.get_config(ROOT))
            iface = load_interface()
            inst_id, inst_name, inst_obj = _resolve_target_instance(cfg, gui_status, args.get("page"))
            item = {k: args[k] for k in ("task", "page", "use_saved_config", "param_override") if k in args}
            tasks_payload = _build_gui_tasks(iface, cfg, [item], default_page=inst_name, inst_obj=inst_obj)
            body = {"tasks": tasks_payload, "reload_resources": reload_res, "auto_connect": auto_conn}
            if inst_id:
                body["instance_id"] = inst_id
            if inst_name:
                body["page_name"] = inst_name
            resp = _call_gui(lambda gc: gc.start_tasks(ROOT, body))
            return {"mode": "gui_bridge", "started": True, **resp}
    gb = _bridge()
    return _call_ai("task_runner", lambda mod: mod.RUNNER.start_task(
        ROOT, load_interface(), load_config(), args,
        maapetit_running=running(), connect_fn=gb._connect_controller, require_fg_fn=gb._require_foreground))


def tool_start_task_queue(args):
    if running():
        gui_status = _probe_gui_status()
        if gui_status is not None:
            reload_res = _validate_bool_opt(args, "reload_resources", False)
            auto_conn = _validate_bool_opt(args, "auto_connect", True)
            stop_on_err = _validate_bool_opt(args, "stop_on_error", True)
            cfg = _call_gui(lambda gc: gc.get_config(ROOT))
            iface = load_interface()
            inst_id, inst_name, inst_obj = _resolve_target_instance(cfg, gui_status, args.get("page"))
            tasks_payload = _build_gui_tasks(iface, cfg, args.get("items"), default_page=inst_name, inst_obj=inst_obj)
            gb = _bridge()
            tr = _import_ai("task_runner")
            loop_cfg = _resolve_gui_loop_config(args, inst_obj, tr, gb, default_stop=stop_on_err)
            start_idx = _resolve_gui_start_index(args, tasks_payload, tr, gb)
            body = {"tasks": tasks_payload, "reload_resources": reload_res, "auto_connect": auto_conn}
            if inst_id:
                body["instance_id"] = inst_id
            if inst_name:
                body["page_name"] = inst_name
            if loop_cfg is not None:
                body["loop_config"] = loop_cfg
            if start_idx is not None:
                body["start_from_index"] = start_idx
            resp = _call_gui(lambda gc: gc.start_tasks(ROOT, body))
            return {"mode": "gui_bridge", "started": True, **resp}
    gb = _bridge()
    return _call_ai("task_runner", lambda mod: mod.RUNNER.start_task_queue(
        ROOT, load_interface(), load_config(), args,
        maapetit_running=running(), connect_fn=gb._connect_controller, require_fg_fn=gb._require_foreground))


def tool_stop_task(args):
    tr = _import_ai("task_runner")
    cur_state = tr.RUNNER.get_status(ROOT, log_limit=0).get("state")
    if cur_state in ("running", "stopping"):
        wait_s = args.get("wait_seconds", 5.0)
        return _call_ai("task_runner", lambda mod: mod.RUNNER.stop_task(wait_seconds=wait_s))
    if running():
        gui_status = _probe_gui_status()
        if gui_status is not None:
            wait_s = _validate_wait_seconds(args.get("wait_seconds"), default=8.0, low=0.5, high=20.0)
            stop_all = _validate_bool_opt(args, "all", False)
            body = {"wait_seconds": wait_s}
            if stop_all:
                body["all"] = True
            elif args.get("page") is not None and str(args["page"]).strip():
                raw_page = str(args["page"]).strip()
                matched_id = None
                matched_name = None
                for gi in gui_status.get("instances") or []:
                    if gi.get("id") == raw_page or gi.get("name") == raw_page:
                        matched_id, matched_name = gi.get("id"), gi.get("name")
                        break
                if matched_id:
                    body["instance_id"] = matched_id
                if matched_name:
                    body["page_name"] = matched_name
                if not matched_id and not matched_name:
                    body["page_name"] = raw_page
            resp = _call_gui(lambda gc: gc.stop_tasks(ROOT, body, wait_seconds=wait_s))
            return {"mode": "gui_bridge", **resp}
    wait_s = args.get("wait_seconds", 5.0)
    return _call_ai("task_runner", lambda mod: mod.RUNNER.stop_task(wait_seconds=wait_s))


def tool_restart_task(args):
    """一键优雅停旧任务并拉起新 mxu-agent 重启（客户端在线走控制桥，离线走独立 RUNNER）。"""
    has_task = args.get("task") is not None and str(args.get("task")).strip() != ""
    has_items = args.get("items") is not None
    if has_task and has_items:
        raise ToolError("task 与 items 不能同时指定。")
    use_saved = _validate_bool_opt(args, "use_saved_config", True)
    reload_res = _validate_bool_opt(args, "reload_resources", False)
    auto_conn = _validate_bool_opt(args, "auto_connect", True)
    stop_on_err = _validate_bool_opt(args, "stop_on_error", True)
    wait_s = _validate_wait_seconds(args.get("wait_seconds"), default=8.0, low=0.5, high=20.0)
    iface = load_interface()
    tr = _import_ai("task_runner")

    def _collect_items(cfg, inst_name, inst_obj):
        if has_task:
            item = {"task": str(args["task"]).strip(), "use_saved_config": use_saved}
            if inst_name:
                item["page"] = inst_name
            if "param_override" in args:
                item["param_override"] = args["param_override"]
            if "timeout_seconds" in args:
                item["timeout_seconds"] = args["timeout_seconds"]
            return [item]
        if has_items:
            return args["items"]
        return _enabled_public_task_specs(
            inst_obj, iface, tr, use_saved=use_saved, inst_name=inst_name,
            timeout_seconds=args.get("timeout_seconds"),
        )

    if running():
        gui_status = _probe_gui_status()
        if gui_status is None:
            raise ToolError(
                "MaaPetit 正在运行且本地控制桥不可达，无法重启任务。请先关闭软件，或升级重启到带本地控制桥的版本。"
            )
        cfg = _call_gui(lambda gc: gc.get_config(ROOT))
        inst_id, inst_name, inst_obj = _resolve_target_instance(cfg, gui_status, args.get("page"))
        raw_items = _collect_items(cfg, inst_name, inst_obj)
        tasks_payload = _build_gui_tasks(iface, cfg, raw_items, default_page=inst_name, inst_obj=inst_obj)
        gb = _bridge()
        loop_cfg = _resolve_gui_loop_config(args, inst_obj, tr, gb, default_stop=stop_on_err)
        start_idx = _resolve_gui_start_index(args, tasks_payload, tr, gb)
        body = {
            "tasks": tasks_payload, "reload_resources": reload_res,
            "auto_connect": auto_conn, "wait_seconds": wait_s,
        }
        if inst_id:
            body["instance_id"] = inst_id
        if inst_name:
            body["page_name"] = inst_name
        if loop_cfg is not None:
            body["loop_config"] = loop_cfg
        if start_idx is not None:
            body["start_from_index"] = start_idx
        resp = _call_gui(lambda gc: gc.restart_tasks(ROOT, body, wait_seconds=wait_s))
        return {"mode": "gui_bridge", **resp}

    stopped_prev = False
    if tr.RUNNER.get_status(ROOT, log_limit=0).get("state") in ("running", "stopping"):
        stop_res = _call_ai("task_runner", lambda mod: mod.RUNNER.stop_task(wait_seconds=min(wait_s, 15.0)))
        stopped_prev = bool(stop_res.get("stopped"))
    cfg = load_config()
    _, inst_name, inst_obj = _resolve_target_instance(cfg, None, args.get("page"))
    raw_items = _collect_items(cfg, inst_name, inst_obj)
    queue_args = {"items": raw_items, "stop_on_error": stop_on_err}
    if inst_name:
        queue_args["page"] = inst_name
    for key in ("loop_config", "loop_count", "loop_interval_seconds", "start_from", "start_from_index"):
        if key in args and args[key] is not None:
            queue_args[key] = args[key]
    gb = _bridge()
    started = _call_ai("task_runner", lambda mod: mod.RUNNER.start_task_queue(
        ROOT, iface, cfg, queue_args,
        maapetit_running=False, connect_fn=gb._connect_controller, require_fg_fn=gb._require_foreground))
    return {"mode": "standalone", "stopped_previous": stopped_prev, **started}


def tool_ocr_game_region(args):
    gb = _bridge()
    return _call_ai("diagnostics", lambda mod: mod.ocr_game_region(ROOT, args, gb.load_frame_for_inspection))


def tool_sample_region_colors(args):
    gb = _bridge()
    return _call_ai("diagnostics", lambda mod: mod.sample_region_colors(ROOT, args, gb.load_frame_for_inspection))


def tool_match_template_region(args):
    gb = _bridge()
    return _call_ai("diagnostics", lambda mod: mod.match_template_region(ROOT, args, gb.load_frame_for_inspection))


def tool_detect_game_state(args):
    gb = _bridge()
    return _call_ai("diagnostics", lambda mod: mod.detect_game_state(ROOT, args, gb.load_frame_for_inspection))


GAME_CONTROL_TOOLS = {
    "find_game_window": (
        tool_find_game_window,
        "查找运行中的《星布谷地》窗口（返回 hwnd、标题、分辨率、前台状态与 MaaPetit 是否运行）。",
        {},
        [],
    ),
    "capture_game_screen": (
        tool_capture_game_screen,
        "截取《星布谷地》1280×720 画面并自动遮挡右下角 UID，保存到 debug/mcp_captures/；return_image=true 时附带 JPEG 图像块。",
        {
            "tag": {"type": "string", "description": "截图文件名标签（可选）"},
            "return_image": {"type": "boolean", "description": "是否同时在 MCP 返回体中内联 JPEG 图像（默认 false）"},
        },
        [],
    ),
    "inspect_water_vision": (
        tool_inspect_water_vision,
        "对实时截屏或安装目录内已有截图运行海岸/河流分割与鱼影检测，输出结构化颜色与命中坐标。",
        {
            "image_path": {"type": "string", "description": "可选，安装目录内的 .png/.jpg 路径；留空则实时截屏"},
            "mode": {"type": "string", "enum": ["both", "ocean", "river"], "description": "诊断模式（默认 both）"},
        },
        [],
    ),
    "move_camera": (
        tool_move_camera,
        "向前台《星布谷地》窗口发送确定性等步长分段相对镜头位移（|dx|<=1200, |dy|<=300）。",
        {
            "dx": {"type": "integer", "description": "水平相对像素（右正左负）"},
            "dy": {"type": "integer", "description": "垂直相对像素（下正上负，范围 -300..300）"},
        },
        ["dx", "dy"],
    ),
    "game_key_action": (
        tool_game_key_action,
        "向前台《星布谷地》窗口发送白名单单键按下并自动松开（W/A/S/D/F/M/E/Z/Space/Esc/Tab 等，时长 0.03..2.5s）。",
        {
            "key": {"type": "string", "description": "白名单键名，如 W/A/S/D/F/M/Space/Esc"},
            "hold_seconds": {"type": "number", "description": "按住时长（秒，0.03..2.5，默认 0.06）"},
        },
        ["key"],
    ),
    "game_click": (
        tool_game_click,
        "向前台《星布谷地》窗口发送归一化 1280×720 坐标点击。",
        {
            "x": {"type": "integer", "description": "横坐标 0..1279"},
            "y": {"type": "integer", "description": "纵坐标 0..719"},
            "button": {"type": "string", "enum": ["left", "right"], "description": "鼠标按键（默认 left）"},
            "hold_seconds": {"type": "number", "description": "按住时长（秒，0.02..1.5，默认 0.04）"},
        },
        ["x", "y"],
    ),
    "run_task_entry": (
        tool_run_task_entry,
        "在 MaaPetit.exe 关闭时执行单个已登记任务（带 5..300s 超时自动停止）。",
        {
            "task": TASK,
            "param_override": {"type": "object", "description": "可选，覆盖该任务的 custom_action_param"},
            "timeout_seconds": {"type": "integer", "description": "超时秒数（5..300，默认 60）"},
        },
        ["task"],
    ),
    "start_task": (
        tool_start_task,
        "异步启动单个公开任务（客户端在线且控制桥可达时自动热路由到 MaaPetit.exe，否则走独立托管 runner）。",
        {
            "task": TASK, "page": PAGE,
            "use_saved_config": {"type": "boolean", "description": "是否合并已保存的全局与任务配置（默认 true）"},
            "param_override": {"type": "object", "description": "可选，覆盖该任务的 custom_action_param"},
            "timeout_seconds": {"type": "integer", "description": "独立模式超时秒数（10..28800，默认 1800）"},
            "reload_resources": {"type": "boolean", "description": "GUI 控制桥模式下启动前是否重载管线资源（默认 false）"},
            "auto_connect": {"type": "boolean", "description": "GUI 控制桥模式下未连接时是否自动连接游戏窗口（默认 true）"},
        },
        ["task"],
    ),
    "start_task_queue": (
        tool_start_task_queue,
        "异步顺序执行 1..20 个任务队列（支持循环、虚拟 Goto 跳转与指定起始任务；客户端在线时自动热路由到 MaaPetit.exe）。",
        {
            "items": {"type": "array", "minItems": 1, "maxItems": 20, "description": "任务队列（1..20 项，可含 {\"type\":\"goto\",...} 或 __MXU_GOTO__）"},
            "stop_on_error": {"type": "boolean", "description": "单项失败或超时时是否立即中止队列（默认 true）"},
            "page": PAGE,
            "loop_config": {"type": "object", "description": "可选循环配置 {enabled, count, interval_secs, stop_on_error}；未传时若配置页 loopSettings.enabled=true 则自动加载"},
            "loop_count": {"type": "integer", "description": "可选快捷循环总轮数（0..999，0 表示无限循环）"},
            "loop_interval_seconds": {"type": "integer", "description": "可选快捷轮次间隔秒数（0..86400）"},
            "start_from": {"description": "可选起始步骤（1-based 正整数序号或任务名字符串，与 start_from_index 互斥）"},
            "start_from_index": {"type": "integer", "description": "可选 0-based 起始步骤下标（与 start_from 互斥）"},
            "reload_resources": {"type": "boolean", "description": "GUI 控制桥模式下启动前是否重载管线资源（默认 false）"},
            "auto_connect": {"type": "boolean", "description": "GUI 控制桥模式下未连接时是否自动连接游戏窗口（默认 true）"},
        },
        ["items"],
    ),
    "stop_task": (
        tool_stop_task,
        "停止当前运行中的任务/队列并等待退出（优先停独立 runner，否则经控制桥停止 MaaPetit.exe 运行中实例）。",
        {
            "wait_seconds": {"type": "number", "description": "等待退出秒数（独立模式 0.5..15 默认 5；控制桥模式 0.5..20 默认 8）"},
            "page": PAGE,
            "all": {"type": "boolean", "description": "控制桥模式下是否停止全部运行中实例"},
        },
        [],
    ),
    "restart_task": (
        tool_restart_task,
        "一键优雅停止旧任务（等待旧 mxu-agent 退出）、可选重载资源并拉起新 mxu-agent 重启；省略 task 与 items 时自动运行目标配置页已勾选的公开任务（含 __MXU_GOTO__ 与已启用的 loopSettings）。",
        {
            "page": PAGE,
            "task": TASK,
            "items": {"type": "array", "minItems": 1, "maxItems": 20, "description": "可选任务队列（1..20 项，可含 {\"type\":\"goto\",...}，与 task 互斥）"},
            "param_override": {"type": "object", "description": "可选，仅配合 task 时覆盖 custom_action_param"},
            "use_saved_config": {"type": "boolean", "description": "是否合并已保存的全局与任务配置（默认 true）"},
            "stop_on_error": {"type": "boolean", "description": "单项失败或超时时是否立即中止队列（默认 true）"},
            "loop_config": {"type": "object", "description": "可选循环配置 {enabled, count, interval_secs, stop_on_error}"},
            "loop_count": {"type": "integer", "description": "可选快捷循环总轮数（0..999，0 表示无限循环）"},
            "loop_interval_seconds": {"type": "integer", "description": "可选快捷轮次间隔秒数（0..86400）"},
            "start_from": {"description": "可选起始步骤（1-based 正整数序号或任务名字符串，与 start_from_index 互斥）"},
            "start_from_index": {"type": "integer", "description": "可选 0-based 起始步骤下标（与 start_from 互斥）"},
            "reload_resources": {"type": "boolean", "description": "控制桥模式下重启前是否重载管线资源（默认 false）"},
            "auto_connect": {"type": "boolean", "description": "控制桥模式下未连接时是否自动连接游戏窗口（默认 true）"},
            "wait_seconds": {"type": "number", "description": "等待旧任务与 mxu-agent 退出的秒数（0.5..20，默认 8）"},
            "timeout_seconds": {"type": "integer", "description": "独立模式单任务超时秒数（10..28800，默认 1800）"},
        },
        [],
    ),
    "ocr_game_region": (
        tool_ocr_game_region,
        "对实时截屏或安装目录内截图离线运行 MaaPetit_Daily_OCR（自动过滤右下角 UID 并脱敏）。",
        {"image_path": IMG_PATH, "roi": ROI,
         "expected": {"type": "array", "items": {"type": "string"}, "description": "可选正则列表（默认 ['.*']）"}},
        [],
    ),
    "sample_region_colors": (
        tool_sample_region_colors,
        "采样 1280×720 指定 ROI 的 BGR/HSV 均值与分位数、通道比差及暖米白气泡占比。",
        {"roi": ROI, "image_path": IMG_PATH},
        ["roi"],
    ),
    "match_template_region": (
        tool_match_template_region,
        "在指定 ROI 中匹配 resource/image/ 下的模板（返回 TM_CCOEFF_NORMED 与 1-TM_SQDIFF_NORMED 分数及坐标）。",
        {"template": {"type": "string", "description": "resource/image/ 下的相对路径"},
         "roi": ROI, "image_path": IMG_PATH},
        ["template"],
    ),
    "detect_game_state": (
        tool_detect_game_state,
        "单帧快速识别对话气泡、选项胶囊、三点等待、输入弹窗、拾取提示、跳跃、疾跑与海/河鱼影。",
        {"image_path": IMG_PATH},
        [],
    ),
}

RESOURCES = [
    {"uri": "maapetit://status", "name": "setup_status", "description": "当前 MaaPetit 版本、运行状态与配置页概览", "mimeType": "application/json"},
    {"uri": "maapetit://tasks", "name": "tasks", "description": "面向用户的全部任务清单与选项键", "mimeType": "application/json"},
    {"uri": "maapetit://manual", "name": "manual", "description": "MaaPetit 完整用户手册（Markdown）", "mimeType": "text/markdown"},
]


def read_resource(uri):
    if uri == "maapetit://status":
        text = json.dumps(get_setup_status({}), ensure_ascii=False, indent=2)
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
    if uri == "maapetit://tasks":
        text = json.dumps(list_tasks({}), ensure_ascii=False, indent=2)
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
    if uri == "maapetit://manual":
        text = MANUAL.read_text(encoding="utf-8") if MANUAL.is_file() else ""
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}
    raise LookupError(f"Resource not found: {uri}")


def tools():
    return {
        **READ_TOOLS,
        **(WRITE_TOOLS if ALLOW_WRITE else {}),
        **(GAME_CONTROL_TOOLS if ALLOW_GAME_CONTROL else {}),
    }


def schema(name, entry):
    _, description, properties, required = entry
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}


def handle(message):
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        instructions = "帮助用户完成 MaaPetit 的首次配置。先调用 get_setup_status。修改配置前先说明要改什么并取得同意。"
        if ALLOW_GAME_CONTROL:
            instructions += " 已启用 --allow-game-control（仅限《星布谷地》前台窗口，截屏自动遮挡右下角 UID）。"
        else:
            instructions += " 当前未启用游戏控制，不能启动任务或操作游戏。"
        return {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "maapetit", "version": load_interface()["version"]},
                "instructions": instructions}
    if method == "ping":
        return {}
    if method == "resources/list":
        return {"resources": list(RESOURCES)}
    if method == "resources/read":
        return read_resource(params.get("uri"))
    if method == "tools/list":
        return {"tools": [schema(name, entry) for name, entry in tools().items()]}
    if method == "tools/call":
        entry = tools().get(params.get("name"))
        if not entry:
            return text_result(f"没有工具 {params.get('name')}。", True)
        try:
            raw_res = entry[0](params.get("arguments") or {})
            if isinstance(raw_res, tuple) and len(raw_res) == 2:
                meta, extra_block = raw_res
                content = [{"type": "text", "text": json.dumps(meta, ensure_ascii=False, indent=2)}]
                if extra_block is not None:
                    content.append(extra_block)
                return {"content": content, "isError": False}
            return text_result(json.dumps(raw_res, ensure_ascii=False, indent=2))
        except ToolError as error:
            return text_result(str(error), True)
        except KeyError as error:
            return text_result(f"缺少参数 {error}。", True)
        except (OSError, ValueError) as error:
            return text_result(f"读取或写入失败：{error}", True)
    raise LookupError(method)


def text_result(text, is_error=False):
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def main():
    global ALLOW_WRITE, ALLOW_GAME_CONTROL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-write", action="store_true", help="允许修改配置；默认只读")
    parser.add_argument("--allow-game-control", action="store_true", help="允许对《星布谷地》窗口截屏、视觉诊断、受限前台输入与单任务执行；默认关闭")
    parsed = parser.parse_args()
    ALLOW_WRITE = parsed.allow_write
    ALLOW_GAME_CONTROL = parsed.allow_game_control
    # Keep Chinese text and line endings intact on a Windows console pipe.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if "id" not in message:
            continue  # Notifications need no reply.
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message)
        except LookupError:
            reply["error"] = {"code": -32601, "message": f"Method not found: {message.get('method')}"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

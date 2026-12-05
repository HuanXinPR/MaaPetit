"""Task allowlist validation and `pipeline_override` builder for MaaPetit MCP.

纯标准库实现：支持任务白名单过滤（放行 `inspect_daily_ui`、屏蔽 `developer_only` 与开发组）、
深度合并 `pipeline_override`、展开 `select`/`switch`/`checkbox`/`input`/`hotkey`（含 `{field}` 占位符
与 `pipeline_type` 转换），并按「任务自带 < 已保存配置 < 内存热覆盖 < param_override」优先级合并。
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re
import sys

_AI_DIR = Path(__file__).resolve().parent
if str(_AI_DIR) not in sys.path:
    sys.path.append(str(_AI_DIR))

from game_bridge import BridgeError  # noqa: E402

HIDDEN_GROUPS = frozenset({"developer", "developer_zhaoxi", "developer_xinghai"})
ALLOWED_DEV_TASKS = frozenset({"inspect_daily_ui"})
GOTO_TASK_NAME = "__MXU_GOTO__"
GOTO_ENTRY = "__MXU_FLOW_GOTO__"
GOTO_OPTION_KEY = "__MXU_GOTO_OPTION__"
MAX_GOTO_STEP = 50
MAX_GOTO_JUMPS = 999
MAX_GOTO_WAIT_S = 3600.0
MAX_LOOP_COUNT = 999
MAX_LOOP_INTERVAL_S = 86400
GOTO_OPTION_KEYS = ("target_step", "target_task_id", "max_jumps", "wait_seconds")


def validate_goto_params(raw: dict | None = None) -> dict:
    """校验并返回 `__MXU_FLOW_GOTO__` 虚拟跳转节点的冻结契约参数。"""
    src = {} if raw is None else raw
    if not isinstance(src, dict):
        raise BridgeError("goto 参数必须是 JSON 对象。")

    step_raw = src.get("target_step", 1)
    if type(step_raw) is not int or not (1 <= step_raw <= MAX_GOTO_STEP):
        raise BridgeError(f"target_step 必须是 1..{MAX_GOTO_STEP} 之间的整数。")

    tid_raw = src.get("target_task_id", "")
    if tid_raw is None:
        tid_raw = ""
    if not isinstance(tid_raw, str):
        raise BridgeError("target_task_id 必须是字符串。")

    jumps_raw = src.get("max_jumps", 0)
    if type(jumps_raw) is not int or not (0 <= jumps_raw <= MAX_GOTO_JUMPS):
        raise BridgeError(f"max_jumps 必须是 0..{MAX_GOTO_JUMPS} 之间的整数。")

    wait_raw = src.get("wait_seconds", 2.0)
    if isinstance(wait_raw, bool):
        raise BridgeError("wait_seconds 必须是数字。")
    try:
        wait_val = float(wait_raw)
    except (TypeError, ValueError) as err:
        raise BridgeError("wait_seconds 必须是数字。") from err
    if not math.isfinite(wait_val) or not (0.0 <= wait_val <= MAX_GOTO_WAIT_S):
        raise BridgeError(f"wait_seconds 必须在 0..{int(MAX_GOTO_WAIT_S)} 秒之间。")

    return {
        "target_step": step_raw,
        "target_task_id": tid_raw.strip(),
        "max_jumps": jumps_raw,
        "wait_seconds": wait_val,
    }


def goto_params_to_option_values(raw: dict | None = None) -> dict:
    """将 `__MXU_GOTO__` 参数包装为前端 `specialTasks.ts` / `pipelineOverride.ts` 标准 `OptionValue` 结构。"""
    norm = validate_goto_params(raw)
    wait_val = norm["wait_seconds"]
    wait_str = str(int(wait_val)) if wait_val.is_integer() else f"{wait_val:g}"
    return {
        GOTO_OPTION_KEY: {
            "type": "input",
            "values": {
                "target_step": str(norm["target_step"]),
                "target_task_id": norm["target_task_id"],
                "max_jumps": str(norm["max_jumps"]),
                "wait_seconds": wait_str,
            },
        }
    }


def extract_saved_goto_params(option_values: dict | None) -> dict:
    """从 `mxu-MaaPetit.json` 保存的 `optionValues` 中提取 `__MXU_GOTO__` 参数（优先标准 `__MXU_GOTO_OPTION__`，兼容旧扁平结构）。"""
    if not isinstance(option_values, dict):
        return validate_goto_params({})
    merged: dict = {}
    for k, v in option_values.items():
        if k == GOTO_OPTION_KEY:
            continue
        if k in GOTO_OPTION_KEYS:
            if isinstance(v, dict) and isinstance(v.get("values"), dict):
                sub = v["values"].get(k, v["values"].get("value"))
                merged[k] = sub
            elif isinstance(v, dict) and "value" in v:
                merged[k] = v["value"]
            else:
                merged[k] = v
        elif isinstance(v, dict) and isinstance(v.get("values"), dict):
            for gk in GOTO_OPTION_KEYS:
                if gk in v["values"] and (gk == "target_task_id" or v["values"][gk] != ""):
                    merged[gk] = v["values"][gk]
    std_opt = option_values.get(GOTO_OPTION_KEY)
    if isinstance(std_opt, dict) and isinstance(std_opt.get("values"), dict):
        std_vals = std_opt["values"]
        for gk in GOTO_OPTION_KEYS:
            if gk in std_vals and (gk == "target_task_id" or std_vals[gk] != ""):
                merged[gk] = std_vals[gk]
    # 兼容前端 input 字符串存储格式（如 `"1"` / `"2.0"`）。
    for ik in ("target_step", "max_jumps"):
        if ik in merged and isinstance(merged[ik], str) and merged[ik].strip():
            try:
                merged[ik] = int(merged[ik].strip())
            except ValueError:
                pass
    if "wait_seconds" in merged and isinstance(merged["wait_seconds"], str) and merged["wait_seconds"].strip():
        try:
            merged["wait_seconds"] = float(merged["wait_seconds"].strip())
        except ValueError:
            pass
    return validate_goto_params(merged)


def validate_loop_config(
    raw: dict | None,
    *,
    default_enabled: bool = False,
    default_count: int = 0,
    default_interval: int = 0,
    default_stop_on_error: bool = False,
) -> dict:
    """校验并规范化队列循环配置为 Rust 冻结契约 `snake_case`（兼容 `camelCase` 输入）。"""
    src = {} if raw is None else raw
    if not isinstance(src, dict):
        raise BridgeError("loop_config 必须是 JSON 对象。")
    enabled = src.get("enabled", default_enabled)
    if not isinstance(enabled, bool):
        raise BridgeError("loop enabled 必须是布尔值。")
    count = src.get("count", default_count)
    if type(count) is not int or not (0 <= count <= MAX_LOOP_COUNT):
        raise BridgeError(f"loop count 必须是 0..{MAX_LOOP_COUNT} 之间的整数（0 表示无限循环）。")
    interval_raw = src["interval_secs"] if "interval_secs" in src else src.get("intervalSecs", default_interval)
    if type(interval_raw) is not int or not (0 <= interval_raw <= MAX_LOOP_INTERVAL_S):
        raise BridgeError(f"interval_secs 必须是 0..{MAX_LOOP_INTERVAL_S} 之间的整数。")
    stop_raw = src["stop_on_error"] if "stop_on_error" in src else src.get("stopOnError", default_stop_on_error)
    if not isinstance(stop_raw, bool):
        raise BridgeError("stop_on_error 必须是布尔值。")
    return {
        "enabled": enabled,
        "count": count,
        "interval_secs": interval_raw,
        "stop_on_error": stop_raw,
    }


def loop_config_to_settings(loop_cfg: dict) -> dict:
    """将规范 `loop_config` 转换为 `mxu-MaaPetit.json` 持久化字段 `loopSettings`（camelCase）。"""
    norm = validate_loop_config(loop_cfg)
    return {
        "enabled": norm["enabled"],
        "count": norm["count"],
        "intervalSecs": norm["interval_secs"],
        "stopOnError": norm["stop_on_error"],
    }


def resolve_start_from_index(start_from, tasks: list[dict], *, start_from_index=None) -> int | None:
    """解析起始执行下标：支持 0-based `start_from_index` 或 1-based 序号 / 任务名 `start_from`。"""
    if start_from is not None and start_from_index is not None:
        raise BridgeError("start_from 与 start_from_index 不能同时指定。")
    total = len(tasks)
    if start_from_index is not None:
        if type(start_from_index) is not int or not (0 <= start_from_index < total):
            raise BridgeError(f"start_from_index 必须是 0..{max(0, total - 1)} 之间的整数。")
        return start_from_index
    if start_from is None:
        return None
    if type(start_from) is int:
        if not (1 <= start_from <= total):
            raise BridgeError(f"start_from 序号必须在 1..{total} 之间（1-based）。")
        return start_from - 1
    if isinstance(start_from, str) and start_from.strip():
        target = start_from.strip()
        for idx, item in enumerate(tasks):
            if item.get("name") == target or item.get("task") == target or item.get("id") == target:
                return idx
        raise BridgeError(f"start_from 在当前任务队列中找不到「{target}」。")
    raise BridgeError("start_from 必须是 1-based 正整数序号或非空任务名字符串。")


def is_task_allowed(task: dict) -> bool:
    """判断任务是否允许通过 MCP 公开或调试调用（含虚拟跳转 `__MXU_GOTO__`）。"""
    name = task.get("name")
    if name in ALLOWED_DEV_TASKS or name == GOTO_TASK_NAME:
        return True
    return not task.get("developer_only") and not HIDDEN_GROUPS.intersection(task.get("group", []))


def resolve_allowed_task(interface: dict, task_name: str) -> dict:
    """校验并返回允许执行的任务定义，拒绝隐藏开发任务与未登记任务；支持 `__MXU_GOTO__`。"""
    name = str(task_name or "").strip()
    if not name:
        raise BridgeError("task 不能为空。")
    if name == GOTO_TASK_NAME:
        return {
            "name": GOTO_TASK_NAME,
            "entry": GOTO_ENTRY,
            "label": "跳转到指定任务",
            "group": ["flow"],
            "option": list(GOTO_OPTION_KEYS),
        }
    for task in interface.get("tasks", []):
        if task.get("name") == name and is_task_allowed(task):
            if not task.get("entry"):
                raise BridgeError(f"任务「{name}」缺少可执行 entry。")
            return task
    raise BridgeError(f"未找到可执行的公开任务「{name}」。")


def _deep_merge(base: dict, patch: dict) -> dict:
    """递归深合并嵌套字典（如 custom_action_param），不修改入参。"""
    out = copy.deepcopy(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _coerce_value(text: str, ptype: str | None):
    if ptype == "int":
        try:
            return int(text)
        except ValueError:
            return text
    if ptype == "float":
        try:
            return float(text)
        except ValueError:
            return text
    if ptype == "bool" and (low := text.strip().lower()) in ("true", "1", "yes", "false", "0", "no"):
        return low in ("true", "1", "yes")
    return text


def _apply_placeholders(obj, values: dict[str, str], field_types: dict[str, str]):
    """递归替换 input/hotkey `pipeline_override` 中的 `{field}` 字符串占位符。"""
    if isinstance(obj, dict):
        return {k: _apply_placeholders(v, values, field_types) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_apply_placeholders(item, values, field_types) for item in obj]
    if isinstance(obj, str):
        if not values:
            return obj
        for fname, fval in values.items():
            if obj == "{" + fname + "}":
                return _coerce_value(fval, field_types.get(fname))
        pattern = re.compile("|".join(re.escape("{" + k + "}") for k in sorted(values, key=len, reverse=True)))
        return pattern.sub(lambda m: values[m.group(0)[1:-1]], obj)
    return copy.deepcopy(obj)


def _expand_option(key: str, options_map: dict, saved_map: dict, acc: dict, visited: set[str]) -> dict:
    """按 `interface["options"]` 递归展开 select / switch / checkbox / input / hotkey。"""
    if key in visited or key not in options_map or (stored := saved_map.get(key)) is None:
        return acc
    visited.add(key)
    opt_def = options_map[key]
    kind = opt_def.get("type", "select")
    chosen_names: set[str] | None = None
    if kind == "select":
        chosen_names = {stored.get("caseName") if isinstance(stored, dict) else stored}
    elif kind == "switch":
        raw = stored.get("value") if isinstance(stored, dict) else stored
        chosen_names = {("Yes" if raw else "No") if isinstance(raw, bool) else str(raw)}
    elif kind == "checkbox":
        sel = stored.get("caseNames", []) if isinstance(stored, dict) else stored
        chosen_names = set(sel) if isinstance(sel, list) else set()
    if chosen_names is not None:
        for case in opt_def.get("cases", []):
            if case.get("name") in chosen_names:
                if isinstance(case.get("pipeline_override"), dict):
                    acc = _deep_merge(acc, case["pipeline_override"])
                for nested in case.get("option", []):
                    acc = _expand_option(nested, options_map, saved_map, acc, visited)
        return acc
    if kind in ("input", "hotkey") and isinstance(opt_def.get("pipeline_override"), dict):
        entries = opt_def.get("inputs" if kind == "input" else "hotkeys", [])
        defaults = {it["name"]: str(it.get("default", "")) for it in entries if "name" in it}
        ftypes = {it["name"]: it.get("pipeline_type") for it in entries if "name" in it}
        raw_vals = stored.get("values", {}) if isinstance(stored, dict) else {}
        if isinstance(raw_vals, dict):
            merged = {**defaults, **{k: str(v) for k, v in raw_vals.items()}}
            acc = _deep_merge(acc, _apply_placeholders(opt_def["pipeline_override"], merged, ftypes))
    return acc


def _find_saved_task_options(
    config: dict, task_name: str, page: str | None, *, task_id: str | None = None,
) -> dict:
    instances = config.get("instances", [])
    if not isinstance(instances, list):
        return {}
    if page is not None and str(page).strip():
        target = str(page).strip()
        matches = [it for it in instances if it.get("name") == target or it.get("id") == target]
        if len(matches) != 1:
            raise BridgeError(f"找不到配置页「{target}」。")
        instances = matches
    wanted_id = str(task_id).strip() if task_id is not None and str(task_id).strip() else None
    for inst in instances:
        for item in inst.get("tasks", []):
            if item.get("taskName") != task_name:
                continue
            if wanted_id is not None and str(item.get("id") or "").strip() != wanted_id:
                continue
            if isinstance(item.get("optionValues"), dict):
                return item["optionValues"]
            return {}
    return {}


_INPUT_MODE_CANONICAL = {
    "foreground": "Foreground",
    "auto": "Auto",
    "background": "Background",
}


def normalize_global_option_values(raw: dict | None) -> dict:
    """规范化全局选项：迁移旧版 `FocusLostBehavior="Background"` → `InputMode="Auto" + Pause`，并拒绝未知 `InputMode`。"""
    if not isinstance(raw, dict):
        return {}
    result = dict(raw)
    im = result.get("InputMode")
    im_name: str | None = None
    if im is not None:
        im_raw = im.get("caseName") if isinstance(im, dict) else im
        if not isinstance(im_raw, str) or im_raw.strip().lower() not in _INPUT_MODE_CANONICAL:
            raise BridgeError(f"不支持的输入模式 InputMode={im_raw!r}，仅支持 Foreground / Auto / Background。")
        im_name = im_raw.strip().lower()
        result["InputMode"] = {"type": "select", "caseName": _INPUT_MODE_CANONICAL[im_name]}
    fl = result.get("FocusLostBehavior")
    fl_raw = fl.get("caseName") if isinstance(fl, dict) else fl
    if isinstance(fl_raw, str) and fl_raw.strip().lower() == "background":
        result["FocusLostBehavior"] = {"type": "select", "caseName": "Pause"}
        # 仅旧配置缺少 InputMode 键时迁移为 Auto；若已显式指定（含 Foreground）则保留用户选择。
        if im_name is None:
            result["InputMode"] = {"type": "select", "caseName": "Auto"}
    return result


def build_task_pipeline_override(
    interface: dict, config: dict | None, task_name: str, *,
    page: str | None = None, task_id: str | None = None,
    use_saved_config: bool = True,
    session_overrides: dict | None = None, param_override: dict | None = None,
) -> dict:
    """按优先级构建 `pipeline_override`：任务自带 < 已保存配置 < 内存热覆盖 < param_override。"""
    task_def = resolve_allowed_task(interface, task_name)
    entry = str(task_def["entry"])
    if task_def["name"] == GOTO_TASK_NAME:
        base_goto = (
            extract_saved_goto_params(_find_saved_task_options(config, GOTO_TASK_NAME, page, task_id=task_id))
            if (use_saved_config and isinstance(config, dict))
            else validate_goto_params({})
        )
        if session_overrides and isinstance(session_overrides, dict):
            for key in (GOTO_TASK_NAME, GOTO_ENTRY):
                if isinstance(session_overrides.get(key), dict):
                    base_goto.update(session_overrides[key])
        if param_override is not None:
            if not isinstance(param_override, dict):
                raise BridgeError("param_override 必须是 JSON 对象。")
            base_goto.update(param_override)
        return validate_goto_params(base_goto)
    options_map = interface.get("options", {})
    override = _deep_merge({}, task_def["pipeline_override"]) if isinstance(task_def.get("pipeline_override"), dict) else {}

    if use_saved_config and isinstance(config, dict):
        g_saved = normalize_global_option_values(config.get("globalOptionValues"))
        if g_saved:
            vg: set[str] = set()
            for gkey in dict.fromkeys([*interface.get("global_options", []), *g_saved.keys()]):
                override = _expand_option(gkey, options_map, g_saved, override, vg)
        if t_saved := _find_saved_task_options(config, task_name, page, task_id=task_id):
            vt: set[str] = set()
            for okey in task_def.get("option", []):
                override = _expand_option(okey, options_map, t_saved, override, vt)

    if session_overrides:
        if not isinstance(session_overrides, dict):
            raise BridgeError("session_overrides 必须是 JSON 对象。")
        t_entries = {t["name"]: t["entry"] for t in interface.get("tasks", []) if t.get("name") and t.get("entry")}
        entry_names = set(t_entries.values())
        for target, patch in session_overrides.items():
            if isinstance(patch, dict):
                node = t_entries[target] if (target in t_entries and target not in entry_names) else target
                override = _deep_merge(override, {node: patch})

    if param_override is not None:
        if not isinstance(param_override, dict):
            raise BridgeError("param_override 必须是 JSON 对象。")
        if param_override:
            override = _deep_merge(override, {entry: {"custom_action_param": param_override}})
    return override

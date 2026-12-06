from __future__ import annotations

import json
import os
from pathlib import Path

from navigation.bg_input import BACKGROUND_INPUT_MODES, INPUT_MODES, MESSAGE_APIS

FOCUS_LOST_MODES: tuple[str, ...] = ("pause", "return", "background")


def validate_input_mode(value) -> str:
    """严格校验 `InputMode` 配置值，未知或非字符串值抛出 `ValueError`（禁止静默吞错）。"""
    if not isinstance(value, str):
        raise ValueError(f"无效的输入模式：{value!r}（可选：{', '.join(INPUT_MODES)}）。")
    norm = value.strip().lower()
    if norm not in INPUT_MODES:
        raise ValueError(f"无效的输入模式：{value!r}（可选：{', '.join(INPUT_MODES)}）。")
    return norm


def validate_message_api(value) -> str:
    """严格校验 `BackgroundMessageApi` 配置值，未知或非字符串值抛出 `ValueError`。"""
    if not isinstance(value, str):
        raise ValueError(f"无效的后台消息投递方式：{value!r}（可选：{', '.join(MESSAGE_APIS)}）。")
    norm = value.strip().lower()
    if norm not in MESSAGE_APIS:
        raise ValueError(f"无效的后台消息投递方式：{value!r}（可选：{', '.join(MESSAGE_APIS)}）。")
    return norm


def resolve_input_settings(
    input_params: dict | None,
    focus_lost_params: dict | None,
) -> tuple[str, str, str]:
    """合并 `MaaPetit_InputMode` 与旧版 `MaaPetit_FocusLost`，返回 `(input_mode, message_api, focus_lost_mode)`。

    - 显式 `bg_cursor`/`bg_window_move` 优先生效；此时若旧 `FocusLostBehavior`
      仍为 `background`，对强前台暂停动作归约为 `pause`。
    - 当 `InputMode` 缺省或为 `foreground` 而旧 `FocusLostBehavior` 为 `background` 时，
      向后兼容映射为 `("bg_cursor", message_api, "background")`，避免破坏旧版用户配置。
    """
    in_cfg = {} if input_params is None else input_params
    fl_cfg = {} if focus_lost_params is None else focus_lost_params
    if not isinstance(in_cfg, dict):
        raise ValueError("MaaPetit_InputMode 参数必须是对象。")
    if not isinstance(fl_cfg, dict):
        raise ValueError("MaaPetit_FocusLost 参数必须是对象。")

    raw_mode = in_cfg.get("mode")
    if raw_mode is None or (isinstance(raw_mode, str) and not raw_mode.strip()):
        input_mode = "foreground"
    else:
        input_mode = validate_input_mode(raw_mode)

    raw_api = in_cfg.get("message_api")
    if raw_api is None or (isinstance(raw_api, str) and not raw_api.strip()):
        message_api = "auto"
    else:
        message_api = validate_message_api(raw_api)

    raw_fl = fl_cfg.get("mode")
    if raw_fl is None or (isinstance(raw_fl, str) and not raw_fl.strip()):
        focus_lost = "pause"
    elif isinstance(raw_fl, str) and raw_fl.strip().lower() in FOCUS_LOST_MODES:
        focus_lost = raw_fl.strip().lower()
    else:
        raise ValueError(f"无效的失焦处理模式：{raw_fl!r}（可选：{', '.join(FOCUS_LOST_MODES)}）。")

    if input_mode in BACKGROUND_INPUT_MODES:
        return (input_mode, message_api, "pause" if focus_lost == "background" else focus_lost)
    if focus_lost == "background":
        return ("bg_cursor", message_api, "background")
    return ("foreground", message_api, focus_lost)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_custom_param(payload, label: str = "参数") -> dict:
    value = json.loads(payload or "{}") if isinstance(payload, str) else payload
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label}必须是对象。")
    return value


def node_action_params(context, name: str) -> dict:
    node = context.get_node_data(name) or {}
    action = node.get("action", {})
    value = (action.get("param", {}).get("custom_action_param", {}) if isinstance(action, dict)
             else node.get("custom_action_param", {}))
    return parse_custom_param(value, f"{name} 的动作参数")


def mxu_config(root: Path) -> dict | None:
    path = root / "config" / "mxu-MaaPetit.json"
    return read_json(path) if path.is_file() else None


def active_instance(root: Path) -> tuple[str, dict] | None:
    config = mxu_config(root)
    if config is None:
        return None
    instance = next((item for item in config.get("instances", [])
                     if item.get("id") == config.get("lastActiveInstanceId")), None)
    return ("mxu", instance) if instance else None


def active_controller(root: Path) -> dict | None:
    """The submitted controller overrides the tab currently saved by the UI."""
    value = os.environ.get("PI_CONTROLLER")
    if value is not None:
        try:
            controller = json.loads(value)
            return controller if isinstance(controller, dict) else None
        except (ValueError, TypeError):
            return None
    saved = active_instance(root)
    if saved is None:
        return None
    return next((item for item in read_json(root / "interface.json").get("controller", [])
                 if item.get("name") == saved[1].get("controllerName")), None)


def supports_foreground_inputs(controller):
    if not isinstance(controller, dict) or controller.get("type") != "Win32":
        return False
    win32 = controller.get("win32")
    allowed = {"Seize", "SeizeWithBlockInput"}
    return (isinstance(win32, dict) and win32.get("mouse") in allowed
            and win32.get("keyboard") in allowed)


def task_options(task: dict, definitions: dict) -> dict:
    options = []
    for name, value in task.get("optionValues", {}).items():
        definition = definitions.get(name, {})
        item = {"name": name}
        kind = value.get("type")
        if kind == "input":
            item["data"] = value.get("values", {})
        elif kind == "checkbox":
            item["selected_cases"] = value.get("caseNames", [])
        elif kind in {"select", "switch"}:
            chosen = value.get("caseName") if kind == "select" else ("Yes" if value.get("value") else "No")
            item["index"] = next((i for i, case in enumerate(definition.get("cases", []))
                                  if case["name"] == chosen), None)
        options.append(item)
    return {"name": task["taskName"], "option": options}

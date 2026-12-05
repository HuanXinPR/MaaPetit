"""Pure-stdlib loopback HTTP client for MaaPetit's authenticated MCP control bridge.

仅连接 `<ROOT>/config/.mcp-control.json` 宣告的 `127.0.0.1:<port>` 本地鉴权服务：
- 严格校验发现文件 schema（`version==1`、`host=="127.0.0.1"`、合法端口、64 位小写 hex token、正整数 pid）。
- 强制使用 `ProxyHandler({})` 绕过系统/环境变量代理，防止 Windows 代理软件劫持回环请求。
- 请求头固定携带 `Authorization: Bearer <token>` 与 `Host: 127.0.0.1:<port>`，绝不发送 `Origin`。
- 所有异常与错误文案均经 `_scrub_token` 脱敏，绝不回显 Bearer token。
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import socket
import urllib.error
import urllib.request

CONTROL_FILENAME = ".mcp-control.json"
_TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")
_BEARER_RE = re.compile(r"(Bearer\s+)[0-9a-fA-F]{16,}", re.IGNORECASE)
class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """彻底禁止 3xx 重定向，防止同机跨端口重定向转发 Bearer token 或跳往外部地址。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, int(code), "拒绝本地控制桥 HTTP 重定向", headers, fp
        )


_NO_PROXY_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


class GuiBridgeUnavailable(RuntimeError):
    """本地控制桥未启动、发现文件缺失/过期或连接被拒。"""


class GuiBridgeError(RuntimeError):
    """本地控制桥返回业务错误、HTTP 4xx/5xx 或请求超时。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _scrub_token(text: object, token: str | None = None) -> str:
    """清除文本中可能出现的 Bearer token 或原始 64 位 hex token。"""
    out = str(text)
    if token:
        out = out.replace(token, "<redacted>")
    return _BEARER_RE.sub(r"\1<redacted>", out)


def discover_control(root: Path) -> dict | None:
    """读取并严格校验 `<root>/config/.mcp-control.json`；缺失或格式非法返回 None。"""
    cfg_dir = (root / "config").resolve()
    ctrl_path = root / "config" / CONTROL_FILENAME
    try:
        resolved = ctrl_path.resolve()
        resolved.relative_to(cfg_dir)
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    host = raw.get("host")
    port = raw.get("port")
    token = raw.get("token")
    pid = raw.get("pid")
    if version != 1 or type(version) is not int:
        return None
    if host != "127.0.0.1":
        return None
    if type(port) is not int or not (1 <= port <= 65535):
        return None
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        return None
    if type(pid) is not int or pid <= 0:
        return None
    return {
        "version": 1,
        "pid": pid,
        "host": "127.0.0.1",
        "port": port,
        "token": token,
        "started_at": raw.get("started_at"),
        "app_version": raw.get("app_version"),
    }


def _extract_error_text(raw_body: bytes, token: str, fallback: str) -> str:
    text = raw_body.decode("utf-8", errors="replace").strip()
    if text:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and obj.get("error"):
                return _scrub_token(obj["error"], token)
        except ValueError:
            pass
        return _scrub_token(text[:300], token)
    return _scrub_token(fallback, token)


def _request(
    root: Path,
    method: str,
    path: str,
    *,
    payload: dict | None = None,
    timeout: float = 5.0,
) -> dict:
    info = discover_control(root)
    if info is None:
        raise GuiBridgeUnavailable("未发现有效的本地 GUI 控制桥（config/.mcp-control.json 缺失或已失效）。")

    port: int = info["port"]
    token: str = info["token"]
    host_header = f"127.0.0.1:{port}"
    url = f"http://{host_header}{path}"
    body_bytes: bytes | None = None
    headers = {
        "Accept": "application/json",
    }
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif method in ("POST", "PUT"):
        body_bytes = b"{}"
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    # 强制显式设置 Host 与 Authorization 为不可重定向头，且绝不附带 Origin 头。
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    req.add_unredirected_header("Host", host_header)

    try:
        with _NO_PROXY_OPENER.open(req, timeout=float(timeout)) as resp:
            raw_body = resp.read()
    except urllib.error.HTTPError as err:
        try:
            err_body = err.read()
        except OSError:
            err_body = b""
        msg = _extract_error_text(err_body, token, err.reason or f"HTTP {err.code}")
        raise GuiBridgeError(f"GUI 控制桥返回错误（HTTP {err.code}）：{msg}", status_code=int(err.code)) from None
    except (TimeoutError, socket.timeout):
        raise GuiBridgeError(f"GUI 控制桥请求超时（{method} {path}，{timeout:.1f}s）。") from None
    except urllib.error.URLError as err:
        reason = err.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise GuiBridgeError(f"GUI 控制桥请求超时（{method} {path}，{timeout:.1f}s）。") from None
        raise GuiBridgeUnavailable(f"无法连接本地 GUI 控制桥：{_scrub_token(reason, token)}") from None
    except (OSError, http.client.HTTPException) as err:
        raise GuiBridgeUnavailable(f"本地 GUI 控制桥通信中断：{_scrub_token(err, token)}") from None

    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise GuiBridgeError(f"GUI 控制桥返回了无效 JSON（{method} {path}）。") from None
    if not isinstance(parsed, dict):
        raise GuiBridgeError(f"GUI 控制桥响应格式异常（{method} {path}）。")
    if parsed.get("ok") is not True:
        err_msg = _scrub_token(parsed.get("error") or "未知错误", token)
        raise GuiBridgeError(f"GUI 控制桥操作失败：{err_msg}")
    data = parsed.get("data")
    if not isinstance(data, dict):
        return {}
    return data


def get_status(root: Path, *, timeout: float = 2.5) -> dict:
    """查询运行中 MaaPetit.exe 的实时实例与任务状态，并交叉校验返回 PID。"""
    info = discover_control(root)
    if info is None:
        raise GuiBridgeUnavailable("未找到有效的本地 GUI 控制桥发现文件（config/.mcp-control.json）。")
    data = _request(root, "GET", "/mcp/v1/status", timeout=timeout)
    resp_pid = data.get("pid")
    if type(resp_pid) is not int or resp_pid != info["pid"]:
        raise GuiBridgeUnavailable("本地 GUI 控制桥 PID 不匹配（发现文件可能已过期）。")
    return data


def probe_status(root: Path, *, timeout: float = 2.5) -> dict | None:
    """无害探测本地 GUI 控制桥是否可达；不可达或鉴权失效时返回 None。"""
    try:
        return get_status(root, timeout=timeout)
    except (GuiBridgeUnavailable, GuiBridgeError):
        return None


def get_config(root: Path, *, timeout: float = 5.0) -> dict:
    """读取运行中 MaaPetit.exe 内存中的最新配置对象。"""
    data = _request(root, "GET", "/mcp/v1/config", timeout=timeout)
    cfg = data.get("config")
    if not isinstance(cfg, dict):
        raise GuiBridgeError("GUI 控制桥返回的 config 不是有效 JSON 对象。")
    return cfg


def put_config(root: Path, config: dict, *, timeout: float = 8.0) -> dict:
    """将配置热推给运行中的 MaaPetit.exe（原子落盘并通知前端刷新）。"""
    return _request(root, "PUT", "/mcp/v1/config", payload={"config": config}, timeout=timeout)


def start_tasks(root: Path, payload: dict, *, timeout: float = 25.0) -> dict:
    """请求运行中的 MaaPetit.exe 启动单任务或任务队列。"""
    return _request(root, "POST", "/mcp/v1/tasks/start", payload=payload, timeout=timeout)


def stop_tasks(root: Path, payload: dict, *, wait_seconds: float = 8.0) -> dict:
    """请求运行中的 MaaPetit.exe 优雅停止任务并等待 mxu-agent 退出。"""
    timeout = max(20.0, float(wait_seconds) + 15.0)
    return _request(root, "POST", "/mcp/v1/tasks/stop", payload=payload, timeout=timeout)


def restart_tasks(root: Path, payload: dict, *, wait_seconds: float = 8.0) -> dict:
    """请求运行中的 MaaPetit.exe 同步停旧任务并拉起新 mxu-agent 重启任务。"""
    timeout = max(20.0, float(wait_seconds) + 15.0)
    return _request(root, "POST", "/mcp/v1/tasks/restart", payload=payload, timeout=timeout)


def reload_resources(root: Path, *, timeout: float = 25.0) -> dict:
    """请求运行中的 MaaPetit.exe 在空闲时热重载 interface.json 与管线资源。"""
    return _request(root, "POST", "/mcp/v1/resources/reload", payload={}, timeout=timeout)

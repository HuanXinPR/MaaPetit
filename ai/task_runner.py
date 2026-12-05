"""Managed async/sync MaaFramework task runner and pipeline override builder.

提供任务白名单解析、已保存配置 `pipeline_override` 展开、内存态临时热覆盖、
单任务/多任务队列异步执行、Watchdog 超时中止、回调防悬垂保护与 `agent/` 安全热重载。
顶层仅依赖标准库，保证只读模式零三方依赖。
"""
from __future__ import annotations

import copy
from datetime import datetime
import importlib
import json
from pathlib import Path
import sys
import threading
import time as wall_time
from uuid import uuid4

_AI_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _AI_DIR.parent
for _p in (str(_ROOT_DIR), str(_AI_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

from game_bridge import BridgeError, _ensure_runtime_paths  # noqa: E402
from override_builder import (  # noqa: E402, F401
    ALLOWED_DEV_TASKS,
    GOTO_ENTRY,
    GOTO_OPTION_KEY,
    GOTO_OPTION_KEYS,
    GOTO_TASK_NAME,
    HIDDEN_GROUPS,
    _deep_merge,
    build_task_pipeline_override,
    extract_saved_goto_params,
    goto_params_to_option_values,
    is_task_allowed,
    loop_config_to_settings,
    resolve_allowed_task,
    resolve_start_from_index,
    validate_goto_params,
    validate_loop_config,
)

MAX_CONSECUTIVE_VIRTUAL_JUMPS = 8

MAX_SESSION_OVERRIDES, MAX_QUEUE_ITEMS, MAX_HISTORY = 64, 20, 20
MIN_ASYNC_TIMEOUT_S, MAX_ASYNC_TIMEOUT_S, DEFAULT_ASYNC_TIMEOUT_S = 10, 28800, 1800
MIN_SYNC_TIMEOUT_S, MAX_SYNC_TIMEOUT_S, DEFAULT_SYNC_TIMEOUT_S = 5, 300, 60
CALLBACK_SETTLE_TIMEOUT_S = 10.0
_WATCHDOG_POLL_S = 0.2
_NATIVE_EXTS = frozenset({".pyd", ".so", ".dll", ".dylib"})

# 原生取消后若 Python 回调未在超时内退出，保留引用避免 GC 导致 ctypes 悬垂指针。
_LEAKED_REFS: list[tuple] = []


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _validate_timeout(raw, *, default: int, low: int, high: int) -> int:
    val = default if raw is None else raw
    if type(val) is not int or not (low <= val <= high):
        raise BridgeError(f"timeout_seconds 必须是 {low}..{high} 之间的整数。")
    return val


def _is_under(path_like, root_resolved: Path) -> bool:
    try:
        Path(path_like).resolve().relative_to(root_resolved)
        return True
    except (OSError, ValueError):
        return False


class ManagedTaskRunner:
    """线程安全的 MCP 后台任务/队列管理器（含内存热覆盖与回调防悬垂保护）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state = "idle"
        self._run_id: str | None = None
        self._tasks: list[str] = []
        self._current_task: str | None = None
        self._queue_index = self._queue_total = 0
        self._loop_count = 0
        self._max_loops: int | None = None
        self._started_at: str | None = None
        self._started_mono: float | None = None
        self._finished_at: str | None = None
        self._elapsed_seconds = 0.0
        self._results: list[dict] = []
        self._callbacks_settled = True
        self._history: list[dict] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_tasker = None
        self._session_overrides: dict[str, dict] = {}

    def get_session_overrides(self) -> dict:
        with self._lock:
            return {"count": len(self._session_overrides), "overrides": copy.deepcopy(self._session_overrides)}

    def manage_session_overrides(self, action: str, target: str | None = None, override: dict | None = None) -> dict:
        act = str(action or "").strip().lower()
        if act not in {"get", "set", "delete", "clear"}:
            raise BridgeError("action 只能是 get、set、delete 或 clear。")
        with self._lock:
            if act == "get":
                return self.get_session_overrides()
            if act == "clear":
                n = len(self._session_overrides)
                self._session_overrides.clear()
                return {"action": "clear", "cleared": n, "count": 0, "overrides": {}}
            key = str(target or "").strip()
            if not key:
                raise BridgeError(f"action={act} 需要非空的 target（节点名或任务名）。")
            if act == "delete":
                existed = self._session_overrides.pop(key, None) is not None
                return {"action": "delete", "target": key, "deleted": existed,
                        "count": len(self._session_overrides), "overrides": copy.deepcopy(self._session_overrides)}
            if not isinstance(override, dict):
                raise BridgeError("override 必须是 JSON 对象。")
            if key not in self._session_overrides and len(self._session_overrides) >= MAX_SESSION_OVERRIDES:
                raise BridgeError(f"临时热覆盖条目已达上限（{MAX_SESSION_OVERRIDES}）。")
            self._session_overrides[key] = copy.deepcopy(override)
            return {"action": "set", "target": key, "count": len(self._session_overrides),
                    "overrides": copy.deepcopy(self._session_overrides)}

    def _create_session(self, root: Path, ctrl):
        _ensure_runtime_paths(root)
        from maa.resource import Resource
        from maa.tasker import Tasker
        from registration import local_registration

        res = Resource()
        if not res.post_bundle(str(root / "resource")).wait().succeeded:
            raise BridgeError("加载 resource 管线资源失败。")
        with local_registration(res) as handlers:
            import agent.main  # noqa: F401
        tasker = Tasker()
        if not tasker.bind(res, ctrl):
            raise BridgeError("绑定 Tasker 资源与控制器失败。")
        return res, tasker, handlers

    def _prepare_items(
        self, interface: dict, config: dict | None, raw_items, bounds: tuple[int, int, int],
        *, default_page: str | None = None,
    ) -> list[dict]:
        if not isinstance(raw_items, list) or not (1 <= len(raw_items) <= MAX_QUEUE_ITEMS):
            raise BridgeError(f"items 必须是包含 1..{MAX_QUEUE_ITEMS} 项的数组。")
        default_t, low_t, high_t = bounds
        with self._lock:
            sess = copy.deepcopy(self._session_overrides)
        page_id_queues: dict[str | None, dict[str, list[str]]] = {}

        def _consume_task_id(page_ref: str | None, tname: str, explicit_id: str) -> str:
            key = str(page_ref).strip() if page_ref is not None and str(page_ref).strip() else None
            if key not in page_id_queues:
                queues: dict[str, list[str]] = {}
                if isinstance(config, dict):
                    insts = config.get("instances") or []
                    if key is not None:
                        insts = [it for it in insts if it.get("name") == key or it.get("id") == key]
                    for inst in insts:
                        for saved_it in inst.get("tasks", []):
                            sn, sid = saved_it.get("taskName"), saved_it.get("id")
                            if sn and sid:
                                queues.setdefault(str(sn), []).append(str(sid))
                page_id_queues[key] = queues
            q = page_id_queues[key].get(tname, [])
            if explicit_id:
                if explicit_id in q:
                    q.remove(explicit_id)
                return explicit_id
            return q.pop(0) if q else ""

        out: list[dict] = []
        for idx, item in enumerate(raw_items):
            spec = {"task": item} if isinstance(item, str) else item
            if not isinstance(spec, dict):
                raise BridgeError(f"items[{idx}] 必须是任务名字符串或对象。")
            page_ref = spec.get("page") if spec.get("page") is not None else default_page
            explicit_id = str(spec.get("id") or "").strip()
            is_goto = (
                str(spec.get("type") or "").strip().lower() == "goto"
                or str(spec.get("task") or "").strip() == GOTO_TASK_NAME
                or str(spec.get("entry") or "").strip() == GOTO_ENTRY
            )
            if is_goto:
                use_saved = spec.get("use_saved_config", True)
                if not isinstance(use_saved, bool):
                    raise BridgeError(f"items[{idx}].use_saved_config 必须是布尔值。")
                resolved_id = _consume_task_id(page_ref, GOTO_TASK_NAME, explicit_id)
                raw_goto = {}
                if isinstance(spec.get("param_override"), dict):
                    raw_goto.update(spec["param_override"])
                for gk in GOTO_OPTION_KEYS:
                    if gk in spec:
                        raw_goto[gk] = spec[gk]
                if not raw_goto and use_saved and isinstance(config, dict):
                    ov = build_task_pipeline_override(
                        interface, config, GOTO_TASK_NAME, page=page_ref,
                        task_id=resolved_id or None,
                        use_saved_config=True, session_overrides=sess,
                    )
                else:
                    ov = validate_goto_params(raw_goto)
                out.append({
                    "id": resolved_id,
                    "task": GOTO_TASK_NAME,
                    "entry": GOTO_ENTRY,
                    "timeout_seconds": default_t,
                    "override": ov,
                })
                continue
            tname = str(spec.get("task") or "").strip()
            tdef = resolve_allowed_task(interface, tname)
            use_saved = spec.get("use_saved_config", True)
            if not isinstance(use_saved, bool):
                raise BridgeError(f"items[{idx}].use_saved_config 必须是布尔值。")
            resolved_id = _consume_task_id(page_ref, tname, explicit_id)
            timeout_s = _validate_timeout(spec.get("timeout_seconds"), default=default_t, low=low_t, high=high_t)
            ov = build_task_pipeline_override(interface, config, tname, page=page_ref,
                                              task_id=resolved_id or None,
                                              use_saved_config=use_saved, session_overrides=sess,
                                              param_override=spec.get("param_override"))
            out.append({
                "id": resolved_id,
                "task": tname,
                "entry": str(tdef["entry"]),
                "timeout_seconds": timeout_s,
                "override": ov,
            })
        return out

    @staticmethod
    def _resolve_loop_cfg(config: dict | None, args: dict, *, default_stop: bool) -> dict | None:
        if args.get("loop_config") is not None:
            lc = validate_loop_config(args["loop_config"], default_stop_on_error=default_stop)
            return lc if lc["enabled"] else None
        if args.get("loop_count") is not None or args.get("loop_interval_seconds") is not None:
            cnt = 0 if args.get("loop_count") is None else args["loop_count"]
            iv = 0 if args.get("loop_interval_seconds") is None else args["loop_interval_seconds"]
            return validate_loop_config({
                "enabled": True, "count": cnt, "interval_secs": iv, "stop_on_error": default_stop,
            })
        page_ref = args.get("page")
        if page_ref and isinstance(config, dict):
            for inst in config.get("instances") or []:
                if inst.get("name") == page_ref or inst.get("id") == page_ref:
                    ls = inst.get("loopSettings")
                    if isinstance(ls, dict) and ls.get("enabled") is True:
                        return validate_loop_config(ls)
                    break
        return None

    def start_task(self, root: Path, interface: dict, config: dict | None, args: dict, *,
                   maapetit_running: bool, connect_fn, require_fg_fn) -> dict:
        item = {k: args[k] for k in ("task", "page", "use_saved_config", "param_override", "timeout_seconds") if k in args}
        return self.start_task_queue(root, interface, config, {"items": [item], "stop_on_error": True},
                                     maapetit_running=maapetit_running, connect_fn=connect_fn, require_fg_fn=require_fg_fn)

    def start_task_queue(
        self, root: Path, interface: dict, config: dict | None, args: dict, *,
        maapetit_running: bool, connect_fn, require_fg_fn,
        _timeout_bounds: tuple[int, int, int] = (DEFAULT_ASYNC_TIMEOUT_S, MIN_ASYNC_TIMEOUT_S, MAX_ASYNC_TIMEOUT_S),
    ) -> dict:
        if maapetit_running:
            raise BridgeError("MaaPetit.exe 正在运行，请先关闭客户端以避免双控制器争抢游戏窗口。")
        stop_on_error = args.get("stop_on_error", True)
        if not isinstance(stop_on_error, bool):
            raise BridgeError("stop_on_error 必须是布尔值。")
        prepared = self._prepare_items(
            interface, config, args.get("items"), _timeout_bounds, default_page=args.get("page"),
        )
        loop_cfg = self._resolve_loop_cfg(config, args, default_stop=stop_on_error)
        start_idx = resolve_start_from_index(
            args.get("start_from"), prepared, start_from_index=args.get("start_from_index")
        ) or 0
        with self._lock:
            if self._state in ("running", "stopping"):
                raise BridgeError(f"当前已有任务正在执行（run_id={self._run_id}, state={self._state}），请先等待或调用 stop_task。")
            prev_state, self._state = self._state, "running"
        try:
            ctrl, info = connect_fn(root)
            require_fg_fn(info)
        except BaseException:
            with self._lock:
                self._state = prev_state
            raise
        run_id, stop_ev = uuid4().hex[:10], threading.Event()
        started_at, started_mono = _now_iso(), wall_time.monotonic()
        names = [p["task"] for p in prepared]
        max_loops = int(loop_cfg["count"]) if loop_cfg else None
        eff_stop_on_error = bool(loop_cfg["stop_on_error"]) if loop_cfg else stop_on_error
        with self._lock:
            self._run_id, self._tasks, self._current_task = run_id, names, names[start_idx]
            self._queue_index, self._queue_total = start_idx, len(prepared)
            self._loop_count, self._max_loops = 1, max_loops
            self._started_at, self._started_mono, self._finished_at = started_at, started_mono, None
            self._elapsed_seconds, self._results, self._callbacks_settled = 0.0, [], True
            self._stop_event, self._active_tasker = stop_ev, None
            self._thread = threading.Thread(
                target=self._worker, name=f"mcp-runner-{run_id}", daemon=True,
                args=(root, ctrl, prepared, eff_stop_on_error, run_id, stop_ev, started_at, started_mono, loop_cfg, start_idx),
            )
            self._thread.start()
        return {"started": True, "run_id": run_id, "state": "running", "tasks": names,
                "queue_total": len(prepared), "start_from_index": start_idx,
                "loop_count": 1, "max_loops": max_loops,
                "stop_on_error": eff_stop_on_error, "started_at": started_at}

    def _worker(self, root: Path, ctrl, prepared: list[dict], stop_on_error: bool,
                run_id: str, stop_ev: threading.Event, started_at: str, started_mono: float,
                loop_cfg: dict | None = None, start_idx: int = 0) -> None:
        res = tasker = None
        handlers, results, final_state = {}, [], "succeeded"
        try:
            res, tasker, handlers = self._create_session(root, ctrl)
            with self._lock:
                self._active_tasker = tasker
            pc = start_idx
            loop_iter = 1
            goto_counts: dict[int, int] = {}
            consecutive_virtual = 0
            ran_real_in_round = False
            id_to_idx = {it["id"]: i for i, it in enumerate(prepared) if it.get("id")}
            while not stop_ev.is_set():
                if pc >= len(prepared):
                    if loop_cfg and loop_cfg["enabled"] and (loop_cfg["count"] == 0 or loop_iter < loop_cfg["count"]):
                        if not ran_real_in_round:
                            break
                        iv = int(loop_cfg.get("interval_secs") or 0)
                        if iv > 0 and stop_ev.wait(timeout=float(iv)):
                            final_state = "stopped"
                            break
                        loop_iter += 1
                        goto_counts.clear()
                        ran_real_in_round = False
                        pc = 0
                        with self._lock:
                            self._loop_count = loop_iter
                        continue
                    break

                item = prepared[pc]
                with self._lock:
                    self._queue_index, self._current_task = pc, item["task"]

                if item["entry"] == GOTO_ENTRY:
                    gp = item["override"]
                    tid = str(gp.get("target_task_id") or "")
                    target_pc = id_to_idx[tid] if (tid and tid in id_to_idx) else (int(gp["target_step"]) - 1)
                    if not (0 <= target_pc < len(prepared)) or target_pc == pc:
                        final_state = "failed"
                        results.append({"task": GOTO_TASK_NAME, "entry": GOTO_ENTRY, "succeeded": False,
                                        "error": f"无效跳转目标（target_pc={target_pc + 1}, current={pc + 1}）。"})
                        break
                    max_j = int(gp.get("max_jumps") or 0)
                    done_j = goto_counts.get(pc, 0)
                    if max_j > 0 and done_j >= max_j:
                        goto_counts.pop(pc, None)
                        pc += 1
                        continue
                    consecutive_virtual += 1
                    if consecutive_virtual >= MAX_CONSECUTIVE_VIRTUAL_JUMPS:
                        final_state = "failed"
                        results.append({"task": GOTO_TASK_NAME, "entry": GOTO_ENTRY, "succeeded": False,
                                        "error": "连续纯虚拟跳转达到上限（8 次），已终止防空转。"})
                        break
                    wait_s = float(gp.get("wait_seconds") or 0.0)
                    if wait_s > 0.0 and stop_ev.wait(timeout=wait_s):
                        final_state = "stopped"
                        break
                    goto_counts[pc] = done_j + 1
                    if target_pc < pc:
                        for inner_pc in list(goto_counts):
                            if target_pc <= inner_pc < pc:
                                goto_counts.pop(inner_pc, None)
                    results.append({"task": GOTO_TASK_NAME, "entry": GOTO_ENTRY, "succeeded": True,
                                    "jumped_to": target_pc + 1, "jump_count": done_j + 1, "loop_iteration": loop_iter})
                    with self._lock:
                        self._results = list(results)
                    pc = target_pc
                    continue

                consecutive_virtual = 0
                ran_real_in_round = True
                t0 = wall_time.monotonic()
                job, deadline, timed_out = tasker.post_task(item["entry"], item["override"]), t0 + item["timeout_seconds"], False
                while not job.done:
                    if stop_ev.is_set() or wall_time.monotonic() >= deadline:
                        timed_out = not stop_ev.is_set()
                        tasker.post_stop().wait()
                        break
                    wall_time.sleep(_WATCHDOG_POLL_S)
                ok = bool(job.succeeded) and not timed_out and not stop_ev.is_set()
                results.append({"task": item["task"], "entry": item["entry"], "succeeded": ok, "timed_out": timed_out,
                                "stopped": stop_ev.is_set(), "timeout_seconds": item["timeout_seconds"],
                                "elapsed_seconds": round(wall_time.monotonic() - t0, 2), "loop_iteration": loop_iter})
                with self._lock:
                    self._results = list(results)
                if stop_ev.is_set():
                    final_state = "stopped"
                    break
                if timed_out or not ok:
                    final_state = "timed_out" if timed_out else "failed"
                    if stop_on_error:
                        break
                pc += 1
            if stop_ev.is_set():
                final_state = "stopped"
        except Exception as err:
            final_state = "stopped" if stop_ev.is_set() else "failed"
            results.append({"task": self._current_task, "succeeded": False, "error": str(err)})
        finally:
            settled = True
            for handler in handlers.values():
                if (ev := getattr(handler, "callback_finished", None)) is not None:
                    ev.wait(timeout=CALLBACK_SETTLE_TIMEOUT_S)
                    if not ev.is_set():
                        settled = False
            if not settled and (tasker is not None or res is not None):
                _LEAKED_REFS.append((tasker, res, handlers))
            finished_at, elapsed = _now_iso(), round(wall_time.monotonic() - started_mono, 2)
            rec = {"run_id": run_id, "tasks": [p["task"] for p in prepared], "state": final_state,
                   "started_at": started_at, "finished_at": finished_at, "elapsed_seconds": elapsed,
                   "results": copy.deepcopy(results), "callbacks_settled": settled}
            with self._lock:
                self._active_tasker = self._current_task = None
                self._state, self._finished_at, self._elapsed_seconds = final_state, finished_at, elapsed
                self._results, self._callbacks_settled = copy.deepcopy(results), settled
                self._history = [*self._history, rec][-MAX_HISTORY:]

    def get_status(self, root: Path, *, log_limit: int = 10) -> dict:
        if type(log_limit) is not int or not (0 <= log_limit <= 100):
            raise BridgeError("log_limit 必须是 0..100 之间的整数。")
        with self._lock:
            elapsed = (round(wall_time.monotonic() - self._started_mono, 2)
                       if self._state in ("running", "stopping") and self._started_mono is not None
                       else self._elapsed_seconds)
            payload = {
                "state": self._state, "run_id": self._run_id, "current_task": self._current_task,
                "queue_index": self._queue_index, "queue_total": self._queue_total,
                "loop_count": self._loop_count, "max_loops": self._max_loops,
                "started_at": self._started_at, "finished_at": self._finished_at,
                "elapsed_seconds": elapsed, "results": copy.deepcopy(self._results),
                "callbacks_settled": self._callbacks_settled, "leaked_sessions": len(_LEAKED_REFS),
                "history": copy.deepcopy(self._history[-5:]), "recent_logs": [],
            }
        if log_limit > 0:
            # 使用 `ai.diagnostics` 命名空间避免与 `agent/diagnostics.py` 顶层模块名冲突。
            diag = importlib.import_module("ai.diagnostics")
            payload["recent_logs"] = diag.read_recent_logs(root, {"source": "messages", "limit": log_limit}).get("lines", [])
        return payload

    def stop_task(self, *, wait_seconds: float = 5.0) -> dict:
        if isinstance(wait_seconds, bool):
            raise BridgeError("wait_seconds 必须是数字。")
        try:
            wait_s = float(wait_seconds)
        except (TypeError, ValueError) as err:
            raise BridgeError("wait_seconds 必须是数字。") from err
        if not (0.5 <= wait_s <= 15.0):
            raise BridgeError("wait_seconds 必须在 0.5..15.0 秒之间。")
        with self._lock:
            if self._state not in ("running", "stopping"):
                return {"stopped": False, "state": self._state, "callbacks_settled": self._callbacks_settled,
                        "message": "当前没有运行中的 MCP 任务。"}
            self._state = "stopping"
            self._stop_event.set()
            tasker, th = self._active_tasker, self._thread
        if tasker is not None:
            try:
                tasker.post_stop().wait()
            except Exception:
                pass
        if th is not None and th.is_alive():
            th.join(timeout=wait_s)
        with self._lock:
            return {"stopped": self._state not in ("running", "stopping"), "state": self._state,
                    "run_id": self._run_id, "callbacks_settled": self._callbacks_settled,
                    "results": copy.deepcopy(self._results)}

    def run_sync(self, root: Path, interface: dict, config: dict | None, args: dict, *,
                 maapetit_running: bool, connect_fn, require_fg_fn) -> dict:
        """同步执行单个任务（5..300s），供 `run_task_entry` 复用并保持向后兼容。"""
        timeout_s = _validate_timeout(args.get("timeout_seconds"), default=DEFAULT_SYNC_TIMEOUT_S,
                                      low=MIN_SYNC_TIMEOUT_S, high=MAX_SYNC_TIMEOUT_S)
        item = {"task": args.get("task"), "timeout_seconds": timeout_s, "use_saved_config": args.get("use_saved_config", True)}
        for opt_k in ("page", "param_override"):
            if opt_k in args:
                item[opt_k] = args[opt_k]
        self.start_task_queue(root, interface, config, {"items": [item], "stop_on_error": True},
                              maapetit_running=maapetit_running, connect_fn=connect_fn, require_fg_fn=require_fg_fn,
                              _timeout_bounds=(DEFAULT_SYNC_TIMEOUT_S, MIN_SYNC_TIMEOUT_S, MAX_SYNC_TIMEOUT_S))
        with self._lock:
            th = self._thread
        if th is not None:
            th.join()
        with self._lock:
            first = self._results[0] if self._results else {}
            tname = str(args.get("task") or "").strip()
            return {"task": tname, "entry": first.get("entry") or resolve_allowed_task(interface, tname)["entry"],
                    "succeeded": bool(first.get("succeeded")) and not bool(first.get("timed_out")),
                    "timed_out": bool(first.get("timed_out")), "timeout_seconds": timeout_s,
                    "callbacks_settled": self._callbacks_settled, "run_id": self._run_id}

    def reload_runtime(self, root: Path, load_interface_fn, *, clear_caches_fn=None) -> dict:
        """空闲时热校验 pipeline JSON、清理 `agent/` 纯 Python 模块缓存并重载 interface。"""
        with self._lock:
            if self._state in ("running", "stopping"):
                raise BridgeError("当前有 MCP 任务正在运行或停止中，拒绝执行热重载。")
            has_pending_leaked = any(
                (ev := getattr(h, "callback_finished", None)) is not None and not ev.is_set()
                for _, _, hs in _LEAKED_REFS
                for h in hs.values()
            )
            if not self._callbacks_settled or has_pending_leaked:
                raise BridgeError("存在尚未退出的底层任务回调，拒绝执行热重载；请待回调结束或重启 MCP 进程。")
            pdir = root / "resource" / "pipeline"
            if not pdir.is_dir():
                raise BridgeError("找不到 resource/pipeline 目录。")
            pfiles = sorted(pdir.glob("*.json"))
            for pf in pfiles:
                try:
                    json.loads(pf.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError) as err:
                    raise BridgeError(f"管线文件校验失败（{pf.name}）：{err}") from err
            agent_root = (root / "agent").resolve()
            dropped: list[str] = []
            for mname, mod in list(sys.modules.items()):
                if mod is None or mname.split(".", 1)[0] in {"maa", "cv2", "numpy", "PIL"}:
                    continue
                mfile = getattr(mod, "__file__", None)
                if isinstance(mfile, str) and mfile:
                    if Path(mfile).suffix.lower() not in _NATIVE_EXTS and _is_under(mfile, agent_root):
                        dropped.append(mname)
                elif (locs := getattr(getattr(mod, "__spec__", None), "submodule_search_locations", None)):
                    if any(_is_under(loc, agent_root) for loc in locs):
                        dropped.append(mname)
            for mname in dropped:
                sys.modules.pop(mname, None)
            if clear_caches_fn is not None:
                clear_caches_fn()
            iface = load_interface_fn()
            return {"version": iface.get("version"), "task_count": len(iface.get("tasks", [])),
                    "pipeline_files": [p.name for p in pfiles], "reloaded_modules_count": len(dropped),
                    "reloaded_sample": sorted(dropped)[:15], "reloaded_at": _now_iso()}


RUNNER = ManagedTaskRunner()

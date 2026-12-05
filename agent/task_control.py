"""Cooperative foreground pause and active-time deadlines for game tasks."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import time as wall_time
import traceback
from weakref import WeakSet

from client_config import node_action_params, validate_input_mode
from navigation.models import GameWindowClosed, NavigationError
from game_view import GameFrameSizeError, require_game_frame
from message_log import write_message
from diagnostics import FailureEvidence
from performance import count


class TaskStopped(NavigationError):
    pass


class ForegroundChanged(RuntimeError):
    """A guarded input was cancelled before submission after a focus pause."""


_ACTIVE = ContextVar("foreground_task", default=None)
REFOCUS_INTERVAL = 3
_SESSIONS = OrderedDict()
_RUNNING = {}


def _safe_node_params(context, name: str) -> dict:
    """读取节点动作参数；当测试桩缺少 `get_node_data` 或返回非 dict 时返回空字典。"""
    getter = getattr(context, "get_node_data", None)
    if not callable(getter):
        return {}
    raw_node = getter(name)
    if not isinstance(raw_node, dict):
        return {}
    return node_action_params(context, name)


def resolve_input_settings(context) -> tuple[str, str]:
    """解析 `(input_mode, focus_lost_mode)` 并执行旧版配置迁移。

    规则：
    - `input_mode` 仅允许 `foreground | auto | background`，未知值显式抛 `ValueError`，绝不静默回退 `background`。
    - `focus_lost_mode` 归一化为 `pause | return`。
    - 旧版 `MaaPetit_FocusLost.mode == "background"` 且 `MaaPetit_InputMode` 未显式设为 `auto`/`background`
      （缺失、空值或默认 `foreground`）时，自动迁移为 `("auto", "pause")`。
    """
    input_params = _safe_node_params(context, "MaaPetit_InputMode")
    raw_input = input_params.get("mode") if "mode" in input_params else None
    has_explicit_input = raw_input is not None and not (isinstance(raw_input, str) and not raw_input.strip())
    input_mode = validate_input_mode(raw_input, default="foreground")

    focus_params = _safe_node_params(context, "MaaPetit_FocusLost")
    raw_focus_val = focus_params.get("mode")
    raw_focus = str(raw_focus_val or "pause").strip().lower() if isinstance(raw_focus_val, str) or raw_focus_val is None else "pause"
    if raw_focus == "background":
        if (not has_explicit_input) or input_mode == "foreground":
            return ("auto", "pause")
        return (input_mode, "pause")
    focus_lost = raw_focus if raw_focus in {"pause", "return"} else "pause"
    return (input_mode, focus_lost)


def active_session():
    return _ACTIVE.get()


class ForegroundSession:
    def __init__(self, context):
        self.context = context
        self._controller = None
        self.adapter = None
        self.inputs = WeakSet()
        self.started = False
        self.paused_seconds = 0.0
        self.generation = 0
        self.waiting = False
        self._stop_poll_interval = 0.0
        self._stop_checked_at = None
        self._cached_stopping = False
        self._background_observation = False
        self._allow_background = False
        self._observed_foreground = None
        self._input_mode_logged = False
        self.frame_validated = False
        self.account_uid = None
        self.account_generation = None
        self.account_mismatch = False
        self._frame_failure = None
        self.evidence = FailureEvidence()

    def register(self, inputs):
        self.inputs.add(inputs)

    @property
    def controller(self):
        # Repeated Tasker.controller queries replace the Agent's native proxy,
        # invalidating controllers already held by Runtime/input adapters.
        # All nested callbacks must use one proxy for the active root scope.
        if self._controller is None:
            self._controller = self.context.tasker.controller
        return self._controller

    def notify(self, message):
        self.context.run_task("MaaPetit_Daily_Message", {
            "MaaPetit_Daily_Message": {"focus": {"Node.Action.Starting": message}}})

    def validate_frame(self, frame):
        """Reject incompatible coordinates once, before any recovery can click."""
        if self._frame_failure:
            raise TaskStopped(self._frame_failure)
        try:
            require_game_frame(frame)
        except GameFrameSizeError as error:
            self.evidence.save("frame_size", str(error), image=frame, generation=self.generation)
            message = f"任务已停止：{error}"
            self._frame_failure = message
            write_message(message, message)
            for inputs in list(self.inputs):
                try:
                    inputs.release()
                except Exception:
                    traceback.print_exc()
            try:
                self.notify(message)
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    self.context.tasker.post_stop()
                except Exception:
                    traceback.print_exc()
            raise TaskStopped(message) from error
        self.frame_validated = True

    def input_mode(self) -> str:
        """返回生效输入模式：`'foreground' | 'auto' | 'background'`（未知值抛 `ValueError`）。"""
        mode, _ = resolve_input_settings(self.context)
        return mode

    def focus_lost_mode(self) -> str:
        """返回生效失焦策略：`'pause' | 'return'`（已自动迁移旧版 `'background'` → `'pause'`）。"""
        _, focus_lost = resolve_input_settings(self.context)
        return focus_lost

    def _focus_lost_mode(self) -> str:
        return self.focus_lost_mode()

    def strict_background_mode(self) -> bool:
        """仅当用户显式选择「后台兼容」（`input_mode == 'background'`）时为 `True`。"""
        return self.input_mode() == "background"

    def _returns_to_game(self) -> bool:
        # 显式后台兼容模式铁律：绝不执行 mode == "return" 的自动切回前台。
        mode, focus_lost = resolve_input_settings(self.context)
        return mode != "background" and focus_lost == "return"

    def background_mode(self) -> bool:
        return self.input_mode() in {"auto", "background"}

    def log_input_mode_once(self) -> tuple[str, str]:
        """校验并在每个会话首次绑定时写入一行确定性详细日志（`detail=True` 等价，不弹 UI Toast）。"""
        mode, focus_lost = resolve_input_settings(self.context)
        if not self._input_mode_logged:
            self._input_mode_logged = True
            try:
                write_message(f"输入模式：{mode}（失焦策略：{focus_lost}）", None)
            except Exception:
                traceback.print_exc()
        return (mode, focus_lost)

    def window_closed(self):
        """Stop the queue: every task after a closed game could only fail too.

        The resident helper handles this itself and waits for the game to return.
        """
        for inputs in list(self.inputs):
            inputs.release()
        if not self._background_observation:
            try:
                self.notify("游戏窗口已关闭，后续任务已停止。重新打开游戏后再运行。")
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    self.context.tasker.post_stop()
                except Exception:
                    traceback.print_exc()
        raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")

    @contextmanager
    def coalesce_stop_queries(self, interval=.05):
        """Bound resident-helper IPC polling without caching window focus."""
        previous = self._stop_poll_interval
        self._stop_poll_interval = interval
        self._stop_checked_at = None
        self._cached_stopping = False
        try:
            yield
        finally:
            self._stop_poll_interval = previous
            self._stop_checked_at = None
            self._cached_stopping = False

    def stopped(self, *, fresh=False):
        if self._frame_failure:
            return True
        now = wall_time.monotonic()
        if (not fresh and self._stop_poll_interval > 0 and self._stop_checked_at is not None
                and (self._cached_stopping or now-self._stop_checked_at < self._stop_poll_interval)):
            count("control.stop_reused")
            return self._cached_stopping
        stopping = bool(self.context.tasker.stopping)
        # Timestamp after the IPC response so slow queries do not immediately repeat.
        self._stop_checked_at = wall_time.monotonic()
        self._cached_stopping = stopping
        count("control.stop_queries")
        return stopping

    @contextmanager
    def background_observation(self):
        """Allow resident-helper captures; physical input still requires focus."""
        previous = self._background_observation
        self._background_observation = True
        self._observed_foreground = None
        self.generation += 1
        try:
            yield
        finally:
            self._background_observation = previous
            self._observed_foreground = None
            self.generation += 1

    def wait(self, adapter=None, *, require_foreground=False, allow_background=False):
        if self.waiting:
            return
        if adapter is None:
            if self.adapter is None:
                from navigation.controller import ForegroundInput
                self.adapter = ForegroundInput(self.controller, self.stopped)
            adapter = self.adapter
        if not adapter.user32.IsWindow(adapter.hwnd):
            self.window_closed()
        mode, _ = self.log_input_mode_once()
        strict_bg = mode == "background"
        bg_capable = bool(
            (allow_background or self._allow_background)
            and not require_foreground
            and not adapter.capture_requires_foreground
        )
        # 显式「后台兼容」铁律：不支持后台的任务 / 强制前台动作 / 前台截图方式必须明确中止，绝不暗中切前台。
        if strict_bg and not bg_capable and not (self._background_observation and not require_foreground):
            for inputs in list(self.inputs):
                inputs.release()
            if adapter.capture_requires_foreground:
                reason = "当前为「后台兼容」输入模式，但当前截图方式要求游戏位于前台；已中止执行（绝不暗中切回前台）。"
            elif require_foreground and (allow_background or self._allow_background):
                reason = "当前为「后台兼容」输入模式，但该动作需要强制前台输入；已中止执行（绝不暗中切回前台）。"
            else:
                reason = "当前为「后台兼容」输入模式，该任务不支持纯后台窗口消息输入；已中止执行（请改选「前台模式」或「自动模式」）。"
            try:
                self.notify(reason)
            except Exception:
                traceback.print_exc()
            raise NavigationError(reason)
        if not self.started:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            self.started = True
            # Keep automatic startup focus for foreground tasks, never steal focus in background UI mode.
            if not self._background_observation and not bg_capable and not strict_bg and not adapter.foreground():
                if not adapter.controller.post_key_up(18).wait().succeeded:
                    raise NavigationError("未能自动聚焦游戏，请检查窗口连接。")
        if bg_capable:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            if not adapter.minimized():
                return
            begin = wall_time.monotonic()
            self.waiting = True
            try:
                for inputs in list(self.inputs):
                    inputs.release()
                self.notify("游戏窗口已最小化，任务暂停；恢复窗口后自动继续（无需置于前台）。")
                while adapter.minimized():
                    if self.stopped() or adapter.stopped():
                        raise TaskStopped("任务已停止。")
                    if not adapter.user32.IsWindow(adapter.hwnd):
                        self.window_closed()
                    wall_time.sleep(0.08)
                self.generation += 1
                self.notify("游戏窗口已恢复，任务继续。")
            finally:
                self.paused_seconds += wall_time.monotonic() - begin
                self.waiting = False
            return
        if self._background_observation and not require_foreground:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            foreground = adapter.foreground()
            if self._observed_foreground is not None and foreground != self._observed_foreground:
                for inputs in list(self.inputs):
                    inputs.release()
                self.generation += 1
            self._observed_foreground = foreground
            return
        if adapter.foreground():
            return
        if self.stopped():
            raise TaskStopped("任务已停止。")
        begin = wall_time.monotonic()
        self.waiting = True
        try:
            for inputs in list(self.inputs):
                inputs.release()
            bring_back = not self._background_observation and self._returns_to_game()
            self.notify("游戏已离开前台，正在切回游戏继续运行。" if bring_back
                        else "游戏已离开前台，任务暂停；切回星布谷地后自动继续。")
            stable_since = None
            refocused_at = None
            while True:
                if self.stopped() or adapter.stopped():
                    raise TaskStopped("任务已停止。")
                if not adapter.user32.IsWindow(adapter.hwnd):
                    self.window_closed()
                now = wall_time.monotonic()
                if adapter.foreground():
                    stable_since = now if stable_since is None else stable_since
                    if now-stable_since >= .15:
                        break
                else:
                    stable_since = None
                    # Spaced out so a user alt-tabbing away can still reach the stop button.
                    if bring_back and (refocused_at is None or now-refocused_at >= REFOCUS_INTERVAL):
                        refocused_at = now
                        adapter.controller.post_key_up(18).wait()
                wall_time.sleep(.05)
            self.generation += 1
            self.notify("游戏已回到前台，任务继续。")
        finally:
            self.paused_seconds += wall_time.monotonic()-begin
            self.waiting = False


@contextmanager
def task_session(context, task_id):
    parent = active_session()
    if parent is not None:
        yield parent
        return
    tasker = getattr(context, "tasker", None)
    if tasker is None:
        yield None
        return
    handle = getattr(tasker, "_handle", None)
    handle = getattr(handle, "value", handle)
    tasker_key = handle if type(handle) is int else id(tasker)
    if tasker_key in _RUNNING:
        # Native nested callbacks can arrive on another Python thread.
        # They must share their waiting parent's input gate and active clock.
        session = _RUNNING[tasker_key]
        token = _ACTIVE.set(session)
        try:
            yield session
        finally:
            _ACTIVE.reset(token)
        return
    key = (tasker_key, task_id)
    session = _SESSIONS.get(key)
    if session is None:
        session = ForegroundSession(context)
        _SESSIONS[key] = session
        while len(_SESSIONS) > 16:
            _SESSIONS.popitem(last=False)
    else:
        _SESSIONS.move_to_end(key)
        session.context = context
    token = _ACTIVE.set(session)
    _RUNNING[tasker_key] = session
    try:
        session.log_input_mode_once()
        yield session
    finally:
        try:
            for inputs in list(session.inputs):
                inputs.release()
            if session._frame_failure or context.tasker.stopping:
                _SESSIONS.pop(key, None)
        finally:
            # Native proxy/context lifetimes end with the callback. Persist
            # only pause accounting across successive pipeline nodes.
            session.inputs.clear()
            session._allow_background = False
            session.evidence.release_frame()
            session.frame_validated = False
            session.adapter = session._controller = session.context = None
            _RUNNING.pop(tasker_key, None)
            _ACTIVE.reset(token)


class TaskTime:
    def monotonic(self):
        session = active_session()
        if session is not None:
            session.wait()
        return wall_time.monotonic()-(session.paused_seconds if session else 0)

    def sleep(self, seconds):
        if active_session() is None:
            return wall_time.sleep(seconds)
        deadline = self.monotonic()+seconds
        while True:
            if active_session().stopped():
                raise TaskStopped("任务已停止。")
            remaining = deadline-self.monotonic()
            if remaining <= 0:
                return
            wall_time.sleep(min(.05, remaining))

    def __getattr__(self, name):
        return getattr(wall_time, name)


task_time = TaskTime()

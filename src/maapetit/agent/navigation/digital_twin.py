"""256 步时间回溯导航数字孪生（纯算法实现，零 OpenCV / ctypes 依赖）。

移植自 BPP `V2/Twin/NavigationDigitalTwin.cs` 与 `V2/Contracts/NavigationState.cs`。

核心不变量：
- 回执流强有序：每条输入回执强制校验 `seq == prev + 1`、`mono_ms` 单调非降、`overlay_version` 一致。
- 原子滞后纠偏：`correct(fix)` 按 `captured_ms` 回溯至历史对应时刻并在局部副本上重放全部后续输入回执；
  任一后缀重放失败时整笔回滚，绝不污染当前状态与历史窗口。
- 方向性水线约束：`observe_waterline(normal_x, normal_y)` 仅压缩垂直岸线方向漂移，保留沿海岸切向漂移分量。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
import threading

from .time_cost_planner import (
    DIRECTIONS_MASK,
    MOVEMENT_MASK,
    CellId,
    GridPoint,
    InputMode,
    KeyMask,
    MapKey,
    MotionModel,
    MotionPhase,
    MotionProfile,
    NavCell,
    NavTopology,
    Surface,
    TwinFrame,
    TwinState,
    bearing_deg,
    grid_distance,
    round_cell,
    wrap_180,
    wrap_360,
)


class MotionEventKind(Enum):
    """数字孪生输入回执事件类型。"""

    DOWN = "Down"
    UP = "Up"
    CAMERA_DX = "CameraDx"
    TICK = "Tick"
    JUMP_SEEN = "JumpSeen"
    LANDED = "Landed"
    CONTACT = "Contact"
    RESET = "Reset"
    TURN_PULSE = "TurnPulse"
    SETTLED = "Settled"
    WATERLINE = "Waterline"
    NORTH_RESET = "NorthReset"


@dataclass(frozen=True)
class MotionEvent:
    """序列化输入/观测回执。"""

    seq: int
    mono_ms: int
    kind: MotionEventKind
    keys: KeyMask = KeyMask.NONE
    dx: int = 0
    forward_m: float = 0.0
    lateral_m: float = 0.0
    in_world: bool = True
    mode: InputMode = InputMode.WORLD
    shore_normal_deg: float = 0.0
    waiting_for_step_prompt: bool = False
    pulse_ms: int = 0
    landing: CellId | None = None
    overlay_version: int | None = None


@dataclass(frozen=True)
class TwinPositionFix:
    """滞后时间戳绝对位置锚定观测（支持按 `captured_ms` 回溯重放）。"""

    map_key: MapKey
    point: GridPoint
    layer: int | None
    elevation_m: float | None
    body_yaw_deg: float | None
    error_cells: float
    score: float
    captured_ms: int
    evidence_id: str


PositionFix = TwinPositionFix


@dataclass(frozen=True)
class _TwinCursor:
    frame: TwinFrame
    since_ms: int
    initial_body_deg: float
    world: bool
    jump_length_m: float = 0.0
    jump_yaw_deg: float = 0.0


class NavigationDigitalTwin:
    """有界 256 步时间回溯数字孪生：串联运动学积分、滞后定位原子重放与岸线法向漂移压缩。"""

    def __init__(
        self,
        grid: NavTopology,
        profile: MotionProfile,
        initial: TwinFrame,
        *,
        capacity: int = 256,
    ) -> None:
        if capacity < 1 or initial.state.active_keys != KeyMask.NONE or initial.state.speed_mps != 0.0:
            raise ValueError("A stationary baseline and positive history capacity are required.")
        self._lock = threading.RLock()
        self._grid = grid
        self._capacity = int(capacity)
        self._model = MotionModel(profile, grid.metadata.spec.meters_per_cell)
        state = MotionModel.rotate(initial.state, 0.0)
        if not initial.position_valid:
            state = replace(state, col=math.nan, row=math.nan, elevation_m=math.nan)
        else:
            self._validate_site(GridPoint(state.col, state.row), state.layer, state.elevation_m)
        if initial.body_known and not math.isfinite(state.body_yaw_deg):
            raise ValueError("Invalid initial body yaw angle.")
        self._baseline = _TwinCursor(
            frame=replace(initial, state=state),
            since_ms=initial.mono_ms,
            initial_body_deg=state.body_yaw_deg,
            world=True,
        )
        self._history: list[tuple[MotionEvent, _TwinCursor]] = []

    @property
    def _latest(self) -> _TwinCursor:
        return self._baseline if not self._history else self._history[-1][1]

    @property
    def current(self) -> TwinFrame:
        with self._lock:
            return self._latest.frame

    @property
    def baseline(self) -> TwinFrame:
        with self._lock:
            return self._baseline.frame

    @property
    def history_len(self) -> int:
        with self._lock:
            return len(self._history)

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def grid(self) -> NavTopology:
        return self._grid

    @property
    def model(self) -> MotionModel:
        return self._model

    def apply(self, event: MotionEvent) -> TwinFrame:
        """校验序号连续性、时钟单调性与障碍版本一致后推进孪生状态。"""
        with self._lock:
            cursor = self._latest
            frame = cursor.frame
            if (
                event.seq != frame.seq + 1
                or event.mono_ms < frame.mono_ms
                or (event.overlay_version is not None and event.overlay_version != frame.overlay_version)
                or not isinstance(event.kind, MotionEventKind)
                or not isinstance(event.mode, InputMode)
                or not math.isfinite(event.forward_m)
                or not math.isfinite(event.lateral_m)
            ):
                raise ValueError(
                    f"Discontinuous or invalid motion receipt: seq={event.seq} (expected {frame.seq + 1}), "
                    f"mono_ms={event.mono_ms} (prev {frame.mono_ms}), overlay={event.overlay_version}"
                )
            nxt = self._advance(cursor, event)
            if event.kind == MotionEventKind.RESET:
                self._history.clear()
                self._baseline = nxt
            else:
                self._history.append((event, nxt))
                if len(self._history) > self._capacity:
                    self._baseline = self._history[0][1]
                    self._history.pop(0)
            return nxt.frame

    def correct(self, fix: TwinPositionFix) -> TwinFrame:
        """按 `fix.captured_ms` 回溯至历史时刻并在副本上原子重放全部后续输入回执。

        若任意后缀回执重放非法，直接抛异常且整笔回滚，当前态与历史窗口丝毫不被污染。
        """
        with self._lock:
            latest_ms = self._latest.frame.mono_ms
            if (
                fix.map_key != self._grid.metadata.key
                or fix.captured_ms < self._baseline.frame.mono_ms
                or fix.captured_ms > latest_ms
                or not math.isfinite(fix.error_cells)
                or fix.error_cells < 0.0
                or not math.isfinite(fix.score)
                or not fix.evidence_id.strip()
                or (fix.body_yaw_deg is not None and not math.isfinite(fix.body_yaw_deg))
            ):
                raise ValueError(f"Stale or invalid fix: captured_ms={fix.captured_ms}, window=[{self._baseline.frame.mono_ms}, {latest_ms}]")

            cut = -1
            for idx in range(len(self._history) - 1, -1, -1):
                if self._history[idx][0].mono_ms <= fix.captured_ms:
                    cut = idx
                    break
            cursor = self._baseline if cut < 0 else self._history[cut][1]
            cursor = self._integrate(cursor, fix.captured_ms)
            frame = cursor.frame
            if cursor.jump_length_m > 0.0 or (not frame.position_valid and fix.layer is None):
                raise ValueError("Cannot apply fix during jump or with unknown layer.")
            layer = fix.layer if fix.layer is not None else frame.state.layer
            cell = self._validate_site(fix.point, layer, fix.elevation_m)
            if fix.layer is None and len(self._grid.at(cell.id.col, cell.id.row)) != 1:
                raise ValueError(f"Ambiguous layer at ({cell.id.col}, {cell.id.row}).")
            if cell.elevation_m is None:
                raise ValueError(f"Missing ground elevation at {cell.id}.")
            corrected_state = replace(
                frame.state,
                col=fix.point.col,
                row=fix.point.row,
                layer=layer,
                elevation_m=fix.elevation_m if fix.elevation_m is not None else cell.elevation_m,
                estimated_drift_cells=fix.error_cells,
                shore_normal_deg=None,
                along_shore_cells=0.0,
                body_yaw_deg=wrap_360(fix.body_yaw_deg) if fix.body_yaw_deg is not None else frame.state.body_yaw_deg,
            )
            cursor = replace(
                cursor,
                frame=replace(
                    frame,
                    position_valid=True,
                    state=corrected_state,
                    body_known=frame.body_known or (fix.body_yaw_deg is not None),
                ),
            )

            # 在局部副本上原子重放全部后缀回执；若中途抛异常，实例字段保持原状不污染。
            new_baseline = cursor
            new_suffix: list[tuple[MotionEvent, _TwinCursor]] = []
            replay_cursor = cursor
            for ev, _ in self._history[cut + 1 :]:
                replay_cursor = self._advance(replay_cursor, ev)
                new_suffix.append((ev, replay_cursor))

            self._baseline = new_baseline
            self._history = new_suffix
            return replay_cursor.frame

    def observe_waterline(
        self,
        normal_x: float,
        normal_y: float,
        *,
        mono_ms: int | None = None,
        overlay_version: int | None = None,
    ) -> TwinFrame:
        """观测海岸水线法向 `(normal_x, normal_y)`：仅压缩垂直岸线方向漂移，保留切向漂移分量。"""
        if not (math.isfinite(normal_x) and math.isfinite(normal_y)):
            raise ValueError(f"Waterline normal must be finite, got ({normal_x!r}, {normal_y!r})")
        if abs(normal_x) < 1e-9 and abs(normal_y) < 1e-9:
            raise ValueError("Waterline normal vector cannot be zero.")
        shore_normal_deg = bearing_deg(normal_x, normal_y)
        with self._lock:
            cur = self._latest.frame
            ts = cur.mono_ms if mono_ms is None else int(mono_ms)
            ev = MotionEvent(
                seq=cur.seq + 1,
                mono_ms=ts,
                kind=MotionEventKind.WATERLINE,
                shore_normal_deg=shore_normal_deg,
                overlay_version=overlay_version,
            )
            return self.apply(ev)

    def _validate_site(self, point: GridPoint, layer: int, height_m: float | None) -> NavCell:
        cid = round_cell(point, layer, self._grid.metadata.spec)
        cell = self._grid.get(cid)
        if (
            cell is None
            or cell.surface in (Surface.UNKNOWN, Surface.BLOCKED)
            or cell.elevation_m is None
            or (height_m is not None and not (abs(height_m - cell.elevation_m) <= 0.20 + 1e-9))
        ):
            raise ValueError(f"Unsupported position: {point} layer={layer} height={height_m}")
        return cell

    def _integrate(self, cursor: _TwinCursor, time_ms: int) -> _TwinCursor:
        frame = cursor.frame
        st = frame.state
        start_s = (frame.mono_ms - cursor.since_ms) / 1000.0
        end_s = (time_ms - cursor.since_ms) / 1000.0
        if cursor.world and end_s > start_s and frame.position_valid:
            if cursor.jump_length_m > 0.0:
                st = self._model.jump(st, cursor.jump_yaw_deg, cursor.jump_length_m, start_s, end_s)
            elif frame.phase == MotionPhase.MOVING and (st.active_keys & DIRECTIONS_MASK) != KeyMask.NONE:
                st = self._model.integrate(st, st.active_keys, cursor.initial_body_deg, start_s, end_s)
                if math.isfinite(st.col) and math.isfinite(st.row):
                    spec = self._grid.metadata.spec
                    col = max(0, min(spec.width - 1, int(round(st.col))))
                    row = max(0, min(spec.height - 1, int(round(st.row))))
                    walked = self._grid.get(CellId(col, row, st.layer))
                    if walked is not None and walked.elevation_m is not None and math.isfinite(walked.elevation_m):
                        st = replace(st, elevation_m=walked.elevation_m)
        return replace(cursor, frame=replace(frame, mono_ms=time_ms, state=st))

    def _advance(self, cursor: _TwinCursor, ev: MotionEvent) -> _TwinCursor:
        world = ev.in_world and ev.mode == InputMode.WORLD
        if not world:
            cursor = replace(cursor, world=False)
        cursor = self._integrate(cursor, ev.mono_ms)
        frame = replace(cursor.frame, seq=ev.seq)
        st = frame.state
        keys = st.active_keys

        if ev.kind == MotionEventKind.TURN_PULSE and world:
            if (
                not frame.position_valid
                or not frame.body_known
                or not frame.north_trusted
                or cursor.jump_length_m > 0.0
                or (keys & DIRECTIONS_MASK) != KeyMask.NONE
                or (ev.keys & ~DIRECTIONS_MASK) != KeyMask.NONE
            ):
                raise ValueError("Turn pulse requires an anchored stationary body.")
            target_yaw = MotionModel.heading(ev.keys, st.camera_yaw_deg)
            st = self._model.pulse(st, target_yaw, float(ev.pulse_ms))
            frame = replace(frame, phase=MotionPhase.IDLE)
            cursor = replace(cursor, since_ms=ev.mono_ms, initial_body_deg=st.body_yaw_deg, world=True)

        elif ev.kind in (MotionEventKind.DOWN, MotionEventKind.UP):
            keys = (keys | ev.keys) if ev.kind == MotionEventKind.DOWN else (keys & ~ev.keys)
            if cursor.jump_length_m <= 0.0 and (ev.keys & MOVEMENT_MASK) != KeyMask.NONE:
                elapsed_ms = ev.mono_ms - cursor.since_ms
                if (
                    world
                    and cursor.world
                    and frame.phase == MotionPhase.MOVING
                    and (keys & DIRECTIONS_MASK) == KeyMask.NONE
                    and MotionProfile.PULSE_MIN_MS <= elapsed_ms <= MotionProfile.PULSE_MAX_MS
                ):
                    yaw = MotionModel.heading(st.active_keys, st.camera_yaw_deg)
                    if abs(wrap_180(yaw - cursor.initial_body_deg)) > 1e-6:
                        st = self._model.pulse(
                            replace(st, body_yaw_deg=cursor.initial_body_deg),
                            yaw,
                            float(elapsed_ms),
                        )
                if (
                    world
                    and ev.kind == MotionEventKind.UP
                    and ev.landing is not None
                    and int(round(st.col)) == ev.landing.col
                    and int(round(st.row)) == ev.landing.row
                ):
                    stair_cell = self._grid.get(ev.landing)
                    if stair_cell is not None and stair_cell.elevation_m is not None:
                        st = replace(st, layer=ev.landing.layer, elevation_m=stair_cell.elevation_m)
                moving = world and (keys & DIRECTIONS_MASK) != KeyMask.NONE
                if moving:
                    if not frame.position_valid or not frame.body_known or not frame.north_trusted:
                        raise ValueError("Unanchored movement.")
                    self._model.profile.gait(keys)
                    MotionProfile.loss_seconds(keys, st.body_yaw_deg, MotionModel.heading(keys, st.camera_yaw_deg))
                phase = MotionPhase.WAITING_FOR_PROMPT if ev.waiting_for_step_prompt else MotionPhase.MOVING
                frame = replace(frame, phase=phase if moving else MotionPhase.IDLE)
                st = replace(st, speed_mps=0.0)
                cursor = replace(cursor, since_ms=ev.mono_ms, initial_body_deg=st.body_yaw_deg, world=world)

        elif ev.kind == MotionEventKind.CAMERA_DX and world:
            if cursor.jump_length_m > 0.0 or (keys & DIRECTIONS_MASK) != KeyMask.NONE:
                raise ValueError("Camera rotation requires stationary body.")
            st = MotionModel.rotate(st, ev.dx * self._model.profile.deg_per_dx)

        elif ev.kind == MotionEventKind.JUMP_SEEN and world:
            if cursor.jump_length_m > 0.0 or not frame.position_valid or ev.forward_m <= 0.0:
                raise ValueError("Missing jump evidence.")
            cursor = replace(
                cursor,
                since_ms=ev.mono_ms,
                jump_length_m=ev.forward_m,
                jump_yaw_deg=MotionModel.heading(keys, st.camera_yaw_deg),
                world=True,
            )
            st = replace(st, speed_mps=0.0)
            frame = replace(frame, phase=MotionPhase.JUMPING)

        elif ev.kind == MotionEventKind.LANDED and world:
            if cursor.jump_length_m <= 0.0 or ev.landing is None or self._grid.get(ev.landing) is None:
                raise ValueError("Unconfirmed landing.")
            target = ev.landing
            max_err = max(2.0, min(6.0, st.estimated_drift_cells + 1.5))
            if grid_distance(st.col - target.col, st.row - target.row) > max_err:
                raise ValueError("Unconfirmed landing: exceeded max landing tolerance.")
            try:
                landed_cell = self._validate_site(GridPoint(st.col, st.row), target.layer, None)
            except ValueError:
                landed_cell = self._validate_site(GridPoint(float(target.col), float(target.row)), target.layer, None)
                st = replace(st, col=float(target.col), row=float(target.row))
            if landed_cell.id.layer != target.layer or landed_cell.elevation_m is None:
                raise ValueError("Unconfirmed landing layer mismatch.")
            st = replace(st, elevation_m=landed_cell.elevation_m, layer=target.layer)
            cursor = replace(cursor, jump_length_m=0.0, since_ms=ev.mono_ms)
            frame = replace(frame, phase=MotionPhase.LANDING)

        elif ev.kind == MotionEventKind.CONTACT and world:
            st = replace(
                st,
                speed_mps=0.0,
                estimated_drift_cells=st.estimated_drift_cells + abs(ev.lateral_m) / self._model.scale,
            )
            cursor = replace(cursor, jump_length_m=0.0, since_ms=ev.mono_ms)
            frame = replace(frame, phase=MotionPhase.BLOCKED if ev.lateral_m == 0.0 else MotionPhase.SLIDING)

        elif ev.kind == MotionEventKind.SETTLED:
            if (
                not world
                or keys != KeyMask.NONE
                or ev.keys != KeyMask.NONE
                or st.speed_mps != 0.0
                or cursor.jump_length_m != 0.0
                or frame.phase not in (MotionPhase.BLOCKED, MotionPhase.SLIDING, MotionPhase.LANDING)
            ):
                raise ValueError("Settling requires a stopped contact or landing.")
            frame = replace(frame, phase=MotionPhase.IDLE)
            cursor = replace(cursor, since_ms=ev.mono_ms, initial_body_deg=st.body_yaw_deg, world=True)

        elif ev.kind == MotionEventKind.WATERLINE and world:
            if (
                not frame.position_valid
                or frame.phase != MotionPhase.IDLE
                or keys != KeyMask.NONE
                or not math.isfinite(ev.shore_normal_deg)
            ):
                raise ValueError("Waterline alignment requires a stationary pose.")
            along = st.drift_along(ev.shore_normal_deg + 90.0)
            st = replace(
                st,
                shore_normal_deg=wrap_360(ev.shore_normal_deg),
                along_shore_cells=along,
                estimated_drift_cells=along,
            )

        elif ev.kind == MotionEventKind.NORTH_RESET and world:
            if frame.phase != MotionPhase.IDLE or keys != KeyMask.NONE:
                raise ValueError("North reset requires a stationary pose.")
            st = MotionModel.rotate(st, -st.camera_offset_from_north_deg)

        elif ev.kind == MotionEventKind.RESET:
            keys = KeyMask.NONE
            st = replace(st, col=math.nan, row=math.nan, elevation_m=math.nan, speed_mps=0.0)
            frame = replace(
                frame,
                position_valid=False,
                body_known=False,
                north_trusted=False,
                pitch_locked=False,
                phase=MotionPhase.IDLE,
            )
            cursor = replace(cursor, jump_length_m=0.0)

        return replace(cursor, frame=replace(frame, state=replace(st, active_keys=keys)))


__all__ = [
    "MotionEvent",
    "MotionEventKind",
    "NavigationDigitalTwin",
    "PositionFix",
    "TwinPositionFix",
]

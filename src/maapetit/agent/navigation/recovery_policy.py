"""零相机偏航碰撞分类、防误封动态障碍覆盖层与分层恢复策略（纯算法，零 OpenCV/ctypes 依赖）。

移植自 BPP `V2/Recovery/{CollisionClassifier,RecoveryPolicy}.cs`、
`V2/Planning/{SessionObstacleOverlay,MapDataFile}.cs`、`V2/Localization/UnstuckService.cs`
及 `DynamicObstaclePatcher.cs` 的先定后判航向纠偏规则。

核心不变量：
- `CollisionAssessment.camera_yaw_delta_deg == 0.0` 且 `RecoveryDecision.camera_yaw_delta_deg == 0.0`：
  任何碰撞判定与恢复决策严禁改写相机偏航。
- 先定后判防幻影墙：若实测位移 `>= 3.5` 格且航向偏差 `>= 25°`，直接返回 `RECALIBRATE_YAW` 且绝不写障碍。
- 防误封保护：首次碰壁仅写 `Sweep` 软代价 `18s`（TTL `120s`）；二次确认/重复或 `Stuck` 才升级为
  `Session` 硬阻断（TTL `300s`）；玩家 1 格内强制 `radius=0` 禁 3×3 膨胀；楼梯口 3×3 保护区永久免疫；
  仅持久化二次确认的单格中心，按 `(map_id, revision)` 原子 `.tmp` 落盘。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence, Set as AbstractSet
from dataclasses import dataclass
from enum import Enum
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading

from .digital_twin import MotionEvent, MotionEventKind
from .time_cost_planner import (
    BlockScope,
    CellId,
    EdgeKind,
    GridPoint,
    InputMode,
    KeyMask,
    MapKey,
    NavEdge,
    NavTopology,
    ObstacleView,
    Region,
    Surface,
    TwinFrame,
    bearing_deg,
    round_cell,
    wrap_180,
)

_LOGGER = logging.getLogger(__name__)
_UNSAFE_STANDING_REGIONS: Region = Region.WATER | Region.OCEAN | Region.CLIFF | Region.WATERFALL


def _safe_io_error(exc: Exception) -> str:
    """脱敏 I/O 与解析异常摘要，避免 Python OSError.__str__ 泄露含盘符与用户名的完整路径。"""
    if isinstance(exc, OSError) and exc.errno is not None:
        return f"{type(exc).__name__}(errno={exc.errno})"
    return type(exc).__name__


# --------------------------------------------------------------------------------------
# 地面 2D 光流纯数据契约（由 ground_flow.GroundFlowEstimator 产出，零 OpenCV 依赖）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundFlowOptions:
    """16 块地面 2D 相位相关光流配置。"""

    min_valid_blocks: int = 8
    min_texture_std_dev: float = 6.0
    min_phase_response: float = 0.15
    max_pixel_shift_fraction: float = 0.15
    meters_per_norm_unit: float | None = None


@dataclass(frozen=True)
class FlowBlockSample:
    """单个地面纹理块的去偏置归一化位移样本。"""

    dx_norm: float
    dy_norm: float
    response: float
    std_dev: float


@dataclass(frozen=True)
class GroundFlowObservation:
    """单帧地面 2D 光流聚合观测（带符号前向/右侧向速度，用于区分 WallStop 与 Slide）。"""

    is_known: bool
    is_suppressed: bool
    bg_dx_norm: float
    bg_dy_norm: float
    forward_norm_per_sec: float
    lateral_norm_per_sec: float
    forward_mps: float | None
    lateral_mps: float | None
    valid_blocks: int
    total_blocks: int
    mean_abs_diff: float
    dt_seconds: float
    reason: str

    @classmethod
    def unknown(
        cls,
        reason: str,
        *,
        valid_blocks: int = 0,
        total_blocks: int = 0,
        dt_seconds: float = 0.0,
        suppressed: bool = False,
    ) -> GroundFlowObservation:
        return cls(
            is_known=False,
            is_suppressed=suppressed,
            bg_dx_norm=0.0,
            bg_dy_norm=0.0,
            forward_norm_per_sec=0.0,
            lateral_norm_per_sec=0.0,
            forward_mps=None,
            lateral_mps=None,
            valid_blocks=valid_blocks,
            total_blocks=total_blocks,
            mean_abs_diff=0.0,
            dt_seconds=dt_seconds,
            reason=reason,
        )


# --------------------------------------------------------------------------------------
# 零相机偏航碰撞分类器（CollisionClassifier）
# --------------------------------------------------------------------------------------


class CollisionState(Enum):
    """碰撞与滑墙状态分类。"""

    FREE = "Free"
    WALL_STOP = "WallStop"
    SLIDE = "Slide"
    STUCK = "Stuck"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class CollisionClassifierOptions:
    """碰撞分类阈值配置（默认海岸/通用启动宽限 `0.40s`，内陆预设 `0.26s`）。"""

    startup_grace_seconds: float = 0.40
    low_forward_ratio_threshold: float = 0.20
    min_cruise_forward_norm_per_sec: float = 0.015
    min_slide_lateral_norm_per_sec: float = 0.012
    max_free_lateral_norm_per_sec: float = 0.010
    min_low_flow_samples: int = 4
    min_slide_samples: int = 3
    stuck_sample_threshold: int = 8
    max_cumulative_slide_norm: float = 0.09
    max_unknown_consecutive: int = 6

    @classmethod
    def inland(cls) -> CollisionClassifierOptions:
        """内陆窄通道预设：更短启动宽限 `0.26s` 以提前拦截近障碰壁。"""
        return cls(startup_grace_seconds=0.26, min_low_flow_samples=3)


@dataclass(frozen=True)
class CollisionAssessment:
    """单步碰撞分类结果（核心不变量：`camera_yaw_delta_deg` 恒为 `0.0`）。"""

    state: CollisionState
    forward_ratio: float
    mean_lateral_norm_per_sec: float
    cumulative_lateral_norm: float
    cumulative_lateral_meters: float | None
    valid_blocks: int
    consecutive_low_flow: int
    consecutive_slide: int
    consecutive_unknown: int
    evidence: str

    @property
    def camera_yaw_delta_deg(self) -> float:
        """不变量：碰撞分类绝不改动相机偏航。"""
        return 0.0


class CollisionClassifier:
    """将地面 2D 光流序列分类为 `FREE` / `WALL_STOP` / `SLIDE` / `STUCK` / `UNKNOWN`。"""

    def __init__(self, options: CollisionClassifierOptions | None = None) -> None:
        self._options = options if options is not None else CollisionClassifierOptions()
        self._recent_lateral: deque[float] = deque()
        self._cruise_peak_forward: float = 0.0
        self._consecutive_low_flow: int = 0
        self._consecutive_slide: int = 0
        self._consecutive_unknown: int = 0
        self._last_lateral_sign: int = 0
        self._cumulative_lateral_norm: float = 0.0
        self._cumulative_lateral_meters: float = 0.0
        self._has_calibrated_meters: bool = False
        self.false_positive_candidates: int = 0

    @property
    def options(self) -> CollisionClassifierOptions:
        return self._options

    @property
    def cruise_peak_forward(self) -> float:
        return self._cruise_peak_forward

    def reset(self) -> None:
        """重置当前航段的峰值与连续计数状态。"""
        self._recent_lateral.clear()
        self._cruise_peak_forward = 0.0
        self._consecutive_low_flow = 0
        self._consecutive_slide = 0
        self._consecutive_unknown = 0
        self._last_lateral_sign = 0
        self._cumulative_lateral_norm = 0.0
        self._cumulative_lateral_meters = 0.0
        self._has_calibrated_meters = False

    def observe(
        self,
        sample: GroundFlowObservation,
        elapsed_moving_seconds: float,
        *,
        suppressed: bool = False,
    ) -> CollisionAssessment:
        """输入一帧地面光流观测并更新碰撞分类状态机。"""
        cum_m = self._cumulative_lateral_meters if self._has_calibrated_meters else None
        if suppressed or sample.is_suppressed:
            return CollisionAssessment(
                CollisionState.UNKNOWN,
                1.0,
                0.0,
                self._cumulative_lateral_norm,
                cum_m,
                sample.valid_blocks,
                self._consecutive_low_flow,
                self._consecutive_slide,
                self._consecutive_unknown,
                "Suppressed",
            )

        if elapsed_moving_seconds < self._options.startup_grace_seconds:
            if sample.is_known and sample.forward_norm_per_sec > self._cruise_peak_forward:
                self._cruise_peak_forward = sample.forward_norm_per_sec
            return CollisionAssessment(
                CollisionState.UNKNOWN,
                1.0,
                0.0,
                self._cumulative_lateral_norm,
                cum_m,
                sample.valid_blocks,
                0,
                0,
                0,
                "StartupGrace",
            )

        if not sample.is_known:
            self._consecutive_unknown += 1
            return CollisionAssessment(
                CollisionState.UNKNOWN,
                0.0,
                0.0,
                self._cumulative_lateral_norm,
                cum_m,
                sample.valid_blocks,
                self._consecutive_low_flow,
                self._consecutive_slide,
                self._consecutive_unknown,
                f"Unknown:{sample.reason}",
            )

        self._consecutive_unknown = 0
        fwd = max(0.0, sample.forward_norm_per_sec)
        lat = sample.lateral_norm_per_sec
        if fwd > self._cruise_peak_forward:
            self._cruise_peak_forward = fwd

        ref_cruise = max(self._cruise_peak_forward, self._options.min_cruise_forward_norm_per_sec)
        ratio = fwd / ref_cruise
        is_low_forward = (
            ratio < self._options.low_forward_ratio_threshold
            or fwd < self._options.min_cruise_forward_norm_per_sec * 0.25
        )
        lat_sign = (1 if lat > 0.0 else -1) if abs(lat) >= self._options.min_slide_lateral_norm_per_sec else 0

        if not is_low_forward and abs(lat) <= self._options.max_free_lateral_norm_per_sec:
            if self._consecutive_low_flow > 0 or self._consecutive_slide > 0:
                self.false_positive_candidates += 1
            self._consecutive_low_flow = 0
            self._consecutive_slide = 0
            self._last_lateral_sign = 0
            self._recent_lateral.clear()
            return CollisionAssessment(
                CollisionState.FREE,
                ratio,
                lat,
                self._cumulative_lateral_norm,
                cum_m,
                sample.valid_blocks,
                0,
                0,
                0,
                f"Free:ratio={ratio:.2f}",
            )

        if is_low_forward and lat_sign != 0:
            if self._last_lateral_sign == 0 or self._last_lateral_sign == lat_sign:
                self._consecutive_slide += 1
                self._last_lateral_sign = lat_sign
                self._recent_lateral.append(lat)
                max_len = max(self._options.min_slide_samples, 6)
                while len(self._recent_lateral) > max_len:
                    self._recent_lateral.popleft()
                self._cumulative_lateral_norm += lat * sample.dt_seconds
                if sample.lateral_mps is not None:
                    self._has_calibrated_meters = True
                    self._cumulative_lateral_meters += sample.lateral_mps * sample.dt_seconds
            else:
                self._consecutive_slide = 1
                self._last_lateral_sign = lat_sign
                self._recent_lateral.clear()
                self._recent_lateral.append(lat)

            self._consecutive_low_flow += 1
            mean_lat = sum(self._recent_lateral) / len(self._recent_lateral) if self._recent_lateral else lat
            cum_m = self._cumulative_lateral_meters if self._has_calibrated_meters else None

            if abs(self._cumulative_lateral_norm) >= self._options.max_cumulative_slide_norm:
                return CollisionAssessment(
                    CollisionState.STUCK,
                    ratio,
                    mean_lat,
                    self._cumulative_lateral_norm,
                    cum_m,
                    sample.valid_blocks,
                    self._consecutive_low_flow,
                    self._consecutive_slide,
                    0,
                    f"Stuck:SlideExceededCorridor={self._cumulative_lateral_norm:.4f}",
                )

            if self._consecutive_slide >= self._options.min_slide_samples:
                return CollisionAssessment(
                    CollisionState.SLIDE,
                    ratio,
                    mean_lat,
                    self._cumulative_lateral_norm,
                    cum_m,
                    sample.valid_blocks,
                    self._consecutive_low_flow,
                    self._consecutive_slide,
                    0,
                    f"Slide:ratio={ratio:.2f},lat={mean_lat:.4f}",
                )

        elif is_low_forward:
            self._consecutive_low_flow += 1
            self._consecutive_slide = 0
            self._last_lateral_sign = 0
            self._recent_lateral.clear()

            if self._consecutive_low_flow >= self._options.stuck_sample_threshold:
                return CollisionAssessment(
                    CollisionState.STUCK,
                    ratio,
                    0.0,
                    self._cumulative_lateral_norm,
                    cum_m,
                    sample.valid_blocks,
                    self._consecutive_low_flow,
                    0,
                    0,
                    f"Stuck:LowFlowSamples={self._consecutive_low_flow}",
                )

            if self._consecutive_low_flow >= self._options.min_low_flow_samples:
                return CollisionAssessment(
                    CollisionState.WALL_STOP,
                    ratio,
                    0.0,
                    self._cumulative_lateral_norm,
                    cum_m,
                    sample.valid_blocks,
                    self._consecutive_low_flow,
                    0,
                    0,
                    f"WallStop:ratio={ratio:.2f},samples={self._consecutive_low_flow}",
                )

        return CollisionAssessment(
            CollisionState.FREE,
            ratio,
            lat,
            self._cumulative_lateral_norm,
            cum_m,
            sample.valid_blocks,
            self._consecutive_low_flow,
            self._consecutive_slide,
            0,
            f"Transient:ratio={ratio:.2f}",
        )

    @staticmethod
    def build_contact_event(next_seq: int, mono_ms: int, assessment: CollisionAssessment) -> MotionEvent:
        """将碰撞判定封装为数字孪生 `CONTACT` 回执事件。"""
        lateral_m = (
            assessment.cumulative_lateral_meters
            if (assessment.state == CollisionState.SLIDE and assessment.cumulative_lateral_meters is not None)
            else 0.0
        )
        return MotionEvent(
            seq=next_seq,
            mono_ms=mono_ms,
            kind=MotionEventKind.CONTACT,
            keys=KeyMask.NONE,
            dx=0,
            forward_m=0.0,
            lateral_m=lateral_m,
            in_world=True,
            mode=InputMode.WORLD,
        )


# --------------------------------------------------------------------------------------
# 防误封动态障碍覆盖层（SessionObstacleOverlay）+ 原子 `.tmp` 持久化
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Contact:
    """一次碰撞接触写入请求（软障碍带 `soft_seconds` 且 `scope=SWEEP`，硬障碍 `soft_seconds=None`）。"""

    hit: CellId
    radius: int
    scope: BlockScope
    expires_at_ms: int
    evidence_id: str
    soft_seconds: float | None = None


def _encode_cell(cid: CellId) -> list[int]:
    return [cid.col, cid.row, cid.layer]


def _decode_cell(raw: object) -> CellId | None:
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    c0, c1, c2 = raw[0], raw[1], raw[2]
    if isinstance(c0, bool) or isinstance(c1, bool) or isinstance(c2, bool):
        return None
    if isinstance(c0, int) and isinstance(c1, int) and isinstance(c2, int):
        return CellId(c0, c1, c2)
    return None


class SessionObstacleOverlay:
    """动态障碍覆盖层：支持软/硬分层、TTL 过期、去重有界缓存、楼梯口 3×3 永久免疫、按 `(map_id, revision)` 原子落盘与 `block_step`。"""

    def __init__(
        self,
        grid: NavTopology,
        *,
        retreat: Iterable[CellId] | None = None,
        persistence_path: str | Path | None = None,
        versioned: bool = True,
        confirmation_count: int = 2,
        max_entries: int = 512,
        max_confirmations: int = 2048,
    ) -> None:
        self._lock = threading.RLock()
        self._grid = grid
        self._persistence_path: Path | None = (
            Path(persistence_path)
            if (persistence_path is not None and str(persistence_path).strip())
            else None
        )
        self._versioned = bool(versioned)
        self._confirmation_count = max(1, int(confirmation_count))
        self._max_entries = max(1, int(max_entries))
        self._max_confirmations = max(1, int(max_confirmations))
        self._protected: set[CellId] = set(retreat) if retreat is not None else set()
        # 楼梯口 3×3 永久免疫：任何软/硬写入与持久化均绝不污染楼梯上下口及其 8 邻域。
        for cell in grid.cells:
            for edge in grid.edges_from(cell.id):
                if edge.kind != EdgeKind.STAIR:
                    continue
                for end in (edge.src, edge.dst):
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            self._protected.add(CellId(end.col + dx, end.row + dy, end.layer))
        # 按 (hit, scope) 去重的有界活跃障碍表，以及独立有界的 SESSION 确认计次表与已持久化单格集合。
        self._active_entries: dict[tuple[CellId, BlockScope], tuple[Contact, tuple[CellId, ...]]] = {}
        self._session_confirmations: dict[CellId, int] = {}
        self._persisted_cells: set[CellId] = set()
        self._blocked_steps: set[tuple[CellId, CellId]] = set()
        self._version: int = 0
        self._load_persisted_obstacles()

    @property
    def protected_cells(self) -> frozenset[CellId]:
        return frozenset(self._protected)

    @property
    def active_entry_count(self) -> int:
        with self._lock:
            return len(self._active_entries)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _evict_if_full_locked(self) -> None:
        while len(self._active_entries) >= self._max_entries:
            oldest_key = min(
                self._active_entries.keys(),
                key=lambda k: (self._active_entries[k][0].expires_at_ms, k[0], k[1].value),
            )
            del self._active_entries[oldest_key]

    def _increment_confirmation_locked(self, cid: CellId) -> int:
        if cid in self._session_confirmations:
            cnt = self._session_confirmations.pop(cid) + 1
            self._session_confirmations[cid] = cnt
            return cnt
        if len(self._session_confirmations) >= self._max_confirmations:
            # 优先淘汰最早且尚未达确认阈值的条目，防止长会话计次表无界增长。
            evict_key = next(
                (k for k, v in self._session_confirmations.items() if v < self._confirmation_count),
                next(iter(self._session_confirmations)),
            )
            del self._session_confirmations[evict_key]
        self._session_confirmations[cid] = 1
        return 1

    def record(
        self,
        hit: Contact,
        confirmed_free: AbstractSet[CellId],
        now_ms: int,
    ) -> ObstacleView:
        """写入动态障碍（受 `confirmed_free` 与楼梯口 3×3 保护区过滤，按 `(hit, scope)` 去重并有界淘汰）。"""
        if (
            self._grid.get(hit.hit) is None
            or not (0 <= hit.radius <= 1)
            or not isinstance(hit.scope, BlockScope)
            or hit.expires_at_ms <= now_ms
            or not hit.evidence_id.strip()
            or (
                hit.soft_seconds is not None
                and (hit.soft_seconds <= 0.0 or not math.isfinite(hit.soft_seconds) or hit.scope != BlockScope.SWEEP)
            )
        ):
            raise ValueError(f"Invalid contact: {hit}")

        with self._lock:
            self._expire_locked(now_ms)
            cells: list[CellId] = []
            for dx in range(-hit.radius, hit.radius + 1):
                for dy in range(-hit.radius, hit.radius + 1):
                    cid = CellId(hit.hit.col + dx, hit.hit.row + dy, hit.hit.layer)
                    if self._grid.get(cid) is None or cid in confirmed_free or cid in self._protected:
                        continue
                    cells.append(cid)
            if cells and hit.hit not in confirmed_free and hit.hit not in self._protected:
                entry_key = (hit.hit, hit.scope)
                existing = self._active_entries.get(entry_key)
                if existing is not None:
                    prev_contact, _ = existing
                    merged_expires = max(prev_contact.expires_at_ms, hit.expires_at_ms)
                    merged_soft = hit.soft_seconds
                    if prev_contact.soft_seconds is not None and hit.soft_seconds is not None:
                        merged_soft = max(prev_contact.soft_seconds, hit.soft_seconds)
                    merged_contact = Contact(
                        hit=hit.hit,
                        radius=hit.radius,
                        scope=hit.scope,
                        expires_at_ms=merged_expires,
                        evidence_id=hit.evidence_id,
                        soft_seconds=merged_soft,
                    )
                    self._active_entries[entry_key] = (merged_contact, tuple(cells))
                else:
                    self._evict_if_full_locked()
                    self._active_entries[entry_key] = (hit, tuple(cells))
                self._version += 1
                if hit.soft_seconds is None and hit.scope == BlockScope.SESSION:
                    cnt = self._increment_confirmation_locked(hit.hit)
                    if cnt >= self._confirmation_count:
                        self._persisted_cells.add(hit.hit)
                        self._save_persisted_obstacles_locked()
            return self.snapshot(now_ms)

    def block_step(self, edge: NavEdge) -> None:
        """永久拉黑无提示或失败的 `EdgeKind.STEP` 阶跃边，并按 `(map_id, revision)` 原子落盘。"""
        if edge.kind != EdgeKind.STEP:
            raise ValueError(f"Expected EdgeKind.STEP, got {edge.kind!r}")
        with self._lock:
            pair = (edge.src, edge.dst)
            if pair in self._blocked_steps:
                return
            self._blocked_steps.add(pair)
            self._version += 1
            self._save_persisted_obstacles_locked()

    def snapshot(self, now_ms: int) -> ObstacleView:
        """清理过期条目后返回不可变 `ObstacleView` 快照。"""
        with self._lock:
            self._expire_locked(now_ms)
            hard: set[CellId] = set(self._persisted_cells)
            soft: dict[CellId, float] = {}
            for contact, cells in self._active_entries.values():
                for cid in cells:
                    if contact.soft_seconds is not None:
                        prev = soft.get(cid, 0.0)
                        if contact.soft_seconds > prev:
                            soft[cid] = contact.soft_seconds
                    else:
                        hard.add(cid)
            return ObstacleView(
                map_key=self._grid.metadata.key,
                version=self._version,
                blocked=frozenset(hard),
                risk_seconds=soft,
                blocked_steps=frozenset(self._blocked_steps),
            )

    def end_sweep(self) -> None:
        """结束当前巡航：清空所有 `BlockScope.SWEEP` 软障碍。"""
        with self._lock:
            sweep_keys = [k for k in self._active_entries if k[1] == BlockScope.SWEEP]
            for k in sweep_keys:
                del self._active_entries[k]
            self._version += 1

    def _expire_locked(self, now_ms: int) -> None:
        expired_keys = [k for k, (contact, _) in self._active_entries.items() if contact.expires_at_ms <= now_ms]
        if expired_keys:
            for k in expired_keys:
                del self._active_entries[k]
            self._version += 1

    def _read_store_maps(self) -> dict[str, dict[str, object]]:
        if self._persistence_path is None or not self._persistence_path.exists():
            return {}
        try:
            raw: object = json.loads(self._persistence_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Cannot read persisted obstacles %s: %s", self._persistence_path.name, _safe_io_error(exc))
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict[str, object]] = {}
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, dict):
                entry: dict[str, object] = {}
                for ek, ev in v.items():
                    if isinstance(ek, str):
                        entry[ek] = ev
                out[k] = entry
        return out

    def _load_persisted_obstacles(self) -> None:
        if self._persistence_path is None or not self._persistence_path.exists():
            return
        key = self._grid.metadata.key
        cells_raw: Sequence[object] = ()
        steps_raw: Sequence[object] = ()
        if self._versioned:
            maps = self._read_store_maps()
            entry = maps.get(key.map_id)
            if entry is None or entry.get("revision") != key.revision:
                return
            c_obj = entry.get("cells")
            s_obj = entry.get("blocked_steps")
            if isinstance(c_obj, list):
                cells_raw = c_obj
            if isinstance(s_obj, list):
                steps_raw = s_obj
        else:
            try:
                raw: object = json.loads(self._persistence_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                _LOGGER.warning("Cannot load obstacles %s: %s", self._persistence_path.name, _safe_io_error(exc))
                return
            if not isinstance(raw, dict) or raw.get("map_id") != key.map_id or raw.get("revision") != key.revision:
                return
            c_obj = raw.get("cells")
            s_obj = raw.get("blocked_steps")
            if isinstance(c_obj, list):
                cells_raw = c_obj
            if isinstance(s_obj, list):
                steps_raw = s_obj

        loaded_cells: list[CellId] = []
        for item in cells_raw:
            cid = _decode_cell(item)
            if cid is not None and self._grid.get(cid) is not None and cid not in self._protected:
                loaded_cells.append(cid)

        for item in steps_raw:
            if not isinstance(item, list) or len(item) != 2:
                continue
            src = _decode_cell(item[0])
            dst = _decode_cell(item[1])
            if src is None or dst is None or self._grid.get(src) is None:
                continue
            if any(e.kind == EdgeKind.STEP and e.dst == dst for e in self._grid.edges_from(src)):
                self._blocked_steps.add((src, dst))

        if loaded_cells:
            self._persisted_cells.update(loaded_cells)
        if loaded_cells or self._blocked_steps:
            self._version += 1

    def _save_persisted_obstacles_locked(self) -> None:
        if self._persistence_path is None:
            return
        # 仅持久化二次确认的单格中心（以及此前已持久化的格），严禁把 3×3 膨胀圈写入磁盘。
        persisted: set[CellId] = set(self._persisted_cells)
        for cid, cnt in self._session_confirmations.items():
            if cnt >= self._confirmation_count:
                persisted.add(cid)
        persisted.difference_update(self._protected)
        if not persisted and not self._blocked_steps:
            return

        key = self._grid.metadata.key
        payload_obj: dict[str, object]
        if self._versioned:
            maps = self._read_store_maps()
            prev = maps.get(key.map_id)
            merged_cells: set[CellId] = set(persisted)
            merged_steps: set[tuple[CellId, CellId]] = set(self._blocked_steps)
            if prev is not None and prev.get("revision") == key.revision:
                prev_cells = prev.get("cells")
                if isinstance(prev_cells, list):
                    for item in prev_cells:
                        cid = _decode_cell(item)
                        if cid is not None and cid not in self._protected:
                            merged_cells.add(cid)
                prev_steps = prev.get("blocked_steps")
                if isinstance(prev_steps, list):
                    for item in prev_steps:
                        if isinstance(item, list) and len(item) == 2:
                            s = _decode_cell(item[0])
                            d = _decode_cell(item[1])
                            if s is not None and d is not None:
                                merged_steps.add((s, d))
            maps[key.map_id] = {
                "revision": key.revision,
                "cells": [_encode_cell(c) for c in sorted(merged_cells)],
                "blocked_steps": [[_encode_cell(s), _encode_cell(d)] for s, d in sorted(merged_steps)],
            }
            payload_obj = dict(maps)
        else:
            payload_obj = {
                "map_id": key.map_id,
                "revision": key.revision,
                "cells": [_encode_cell(c) for c in sorted(persisted)],
                "blocked_steps": [[_encode_cell(s), _encode_cell(d)] for s, d in sorted(self._blocked_steps)],
            }

        target = self._persistence_path
        tmp_path: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f"{target.name}.", suffix=".tmp", dir=target.parent)
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload_obj, stream, ensure_ascii=False, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            _LOGGER.warning("Cannot save persisted obstacles %s: %s", target.name, _safe_io_error(exc))
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


# --------------------------------------------------------------------------------------
# 分层恢复策略状态机（RecoveryPolicy）
# --------------------------------------------------------------------------------------


class RecoveryActionKind(Enum):
    """分级恢复动作枚举。"""

    CONTINUE = "Continue"
    RETRY_CAPTURE_OR_STOP = "RetryCaptureOrStop"
    RECALIBRATE_YAW = "RecalibrateYaw"
    RETREAT_AND_REHEARSE = "RetreatAndRehearse"
    REHEARSE = "Rehearse"
    REQUEST_FIX_AND_REHEARSE = "RequestFixAndRehearse"
    UNSTUCK = "Unstuck"
    FAIL = "Fail"


@dataclass(frozen=True)
class MeasuredProgress:
    """“先定后判”实测位移输入：用于识别航向偏差并防止在错误方向贴幻影墙。"""

    planned_bearing_deg: float
    measured_d_col: float
    measured_d_row: float
    planned_distance_cells: float = 0.0


@dataclass(frozen=True)
class RecoveryPolicyOptions:
    """分层恢复限流、软硬升级、先定后判与脱困冷却配置。"""

    max_detours_per_contact: int = 2
    max_recoveries_per_leg: int = 5
    soft_obstacle_seconds: float = 18.0
    sweep_obstacle_ttl_ms: int = 120_000
    session_obstacle_ttl_ms: int = 300_000
    min_safe_clearance_m: float = 0.20
    wide_inflation_clearance_m: float = 0.55
    max_same_layer_delta_m: float = 0.20
    max_unknown_retries: int = 3
    yaw_recalibrate_min_cells: float = 3.5
    yaw_recalibrate_min_angle_deg: float = 25.0
    unstuck_cooldown_ms: int = 58_000


@dataclass(frozen=True)
class RecoveryDecision:
    """分层恢复决策结果（核心不变量：`camera_yaw_delta_deg` 恒为 `0.0`）。"""

    action: RecoveryActionKind
    classification: CollisionState
    contact_cell: CellId | None
    retreat_cell: CellId | None
    need_position_fix: bool
    overlay_updated: bool
    overlay_version: int
    contact_attempts: int
    leg_recoveries: int
    reason: str
    measured_bearing_deg: float | None = None
    bearing_error_deg: float | None = None
    next_unstuck_ready_ms: int | None = None

    @property
    def camera_yaw_delta_deg(self) -> float:
        """不变量：恢复策略绝不自行旋转相机偏航。"""
        return 0.0


class RecoveryPolicy:
    """有界分层恢复状态机：先定后判 → 立足/撤退校验 → 软硬两级障碍写入 → 58s 冷却门控 Unstuck。"""

    def __init__(self, options: RecoveryPolicyOptions | None = None) -> None:
        self._options = options if options is not None else RecoveryPolicyOptions()
        self._contact_attempts: dict[CellId, int] = {}
        self._failed_signatures: set[tuple[CellId, str]] = set()
        self._leg_recoveries: int = 0
        self._unknown_retries: int = 0
        self._last_unstuck_ms: int | None = None

    @property
    def options(self) -> RecoveryPolicyOptions:
        return self._options

    @property
    def leg_recoveries(self) -> int:
        return self._leg_recoveries

    @property
    def max_detours_per_contact(self) -> int:
        return self._options.max_detours_per_contact

    @property
    def max_recoveries_per_leg(self) -> int:
        return self._options.max_recoveries_per_leg

    @property
    def last_unstuck_ms(self) -> int | None:
        return self._last_unstuck_ms

    def begin_new_leg(self) -> None:
        """开始新航段时清零接触点与单航段恢复计数（保留跨航段 58s 脱困冷却时间戳）。"""
        self._leg_recoveries = 0
        self._unknown_retries = 0
        self._contact_attempts.clear()
        self._failed_signatures.clear()

    def attempts_for(self, contact: CellId) -> int:
        return self._contact_attempts.get(contact, 0)

    def record_unstuck_completed(self, completed_ms: int) -> None:
        """记录一次脱困完成时刻以启用 `58s` 冷却门控。"""
        self._last_unstuck_ms = int(completed_ms)

    def is_unstuck_cooldown_ready(self, now_ms: int) -> bool:
        """检查距离上次脱困是否已满 `unstuck_cooldown_ms`（默认 `58_000ms`）。"""
        if self._last_unstuck_ms is None:
            return True
        return (now_ms - self._last_unstuck_ms) >= self._options.unstuck_cooldown_ms

    def next_unstuck_ready_ms(self) -> int | None:
        if self._last_unstuck_ms is None:
            return None
        return self._last_unstuck_ms + self._options.unstuck_cooldown_ms

    def escalate_no_path(
        self,
        grid: NavTopology,
        overlay: SessionObstacleOverlay,
        now_ms: int,
        *,
        contact: CellId | None = None,
        rescue_cooldown_ready: bool = True,
        reason: str = "NoPath",
    ) -> RecoveryDecision:
        """规划无路时按 58s 冷却门控升级为 `UNSTUCK` 或终止返回 `FAIL`。"""
        snap = overlay.snapshot(now_ms)
        attempts = self.attempts_for(contact) if contact is not None else 0
        return self._escalate_or_fail(grid, snap.version, contact, attempts, now_ms, rescue_cooldown_ready, reason)

    def decide(
        self,
        grid: NavTopology,
        overlay: SessionObstacleOverlay,
        current_frame: TwinFrame,
        assessment: CollisionAssessment,
        suspected_obstacle: CellId | None,
        verified_recent_cells: Sequence[CellId],
        plan_signature: str,
        now_ms: int,
        *,
        rescue_cooldown_ready: bool = True,
        measured_progress: MeasuredProgress | None = None,
    ) -> RecoveryDecision:
        """执行完整分级恢复决策。"""
        current_snap = overlay.snapshot(now_ms)

        if assessment.state == CollisionState.FREE:
            self._unknown_retries = 0
            return RecoveryDecision(
                RecoveryActionKind.CONTINUE,
                CollisionState.FREE,
                None,
                None,
                False,
                False,
                current_snap.version,
                0,
                self._leg_recoveries,
                "Free",
            )

        # 低纹理/帧异常绝不写障碍。
        if assessment.state == CollisionState.UNKNOWN:
            self._unknown_retries += 1
            if self._unknown_retries <= self._options.max_unknown_retries:
                return RecoveryDecision(
                    RecoveryActionKind.RETRY_CAPTURE_OR_STOP,
                    CollisionState.UNKNOWN,
                    None,
                    None,
                    False,
                    False,
                    current_snap.version,
                    0,
                    self._leg_recoveries,
                    f"UnknownRetry:{self._unknown_retries}/{self._options.max_unknown_retries}",
                )
            return RecoveryDecision(
                RecoveryActionKind.FAIL,
                CollisionState.UNKNOWN,
                None,
                None,
                False,
                False,
                current_snap.version,
                0,
                self._leg_recoveries,
                "UnknownTimeout:StoppedSafely",
            )

        self._unknown_retries = 0

        # 先定后判：若实测已顺畅走过 >= 3.5 格且方向偏离 >= 25°，说明是航向偏置而非撞墙，绝不贴幻影墙！
        if measured_progress is not None:
            act_dist = math.hypot(measured_progress.measured_d_col, measured_progress.measured_d_row)
            if act_dist >= self._options.yaw_recalibrate_min_cells:
                act_bearing = bearing_deg(measured_progress.measured_d_col, measured_progress.measured_d_row)
                err_deg = wrap_180(act_bearing - measured_progress.planned_bearing_deg)
                if abs(err_deg) >= self._options.yaw_recalibrate_min_angle_deg:
                    return RecoveryDecision(
                        RecoveryActionKind.RECALIBRATE_YAW,
                        assessment.state,
                        None,
                        None,
                        True,
                        False,
                        current_snap.version,
                        0,
                        self._leg_recoveries,
                        f"RecalibrateYaw:dist={act_dist:.2f},err={err_deg:+.1f}deg",
                        measured_bearing_deg=act_bearing,
                        bearing_error_deg=err_deg,
                    )

        current_cell = self._try_resolve_current_cell(grid, current_frame)
        retreat = self.find_safe_retreat(grid, current_frame, verified_recent_cells, current_cell)
        footing_safe = current_cell is not None and self.is_safe_dry_standing_cell(
            grid, current_cell, current_frame.state.elevation_m
        )
        need_fix = (
            not current_frame.position_valid
            or not footing_safe
            or assessment.state in (CollisionState.STUCK, CollisionState.SLIDE)
        )

        contact = suspected_obstacle if suspected_obstacle is not None else current_cell
        contact_cell_data = grid.get(contact) if contact is not None else None
        has_valid_contact = contact is not None and contact_cell_data is not None

        if not footing_safe and retreat is None:
            return self._escalate_or_fail(
                grid,
                current_snap.version,
                contact if has_valid_contact else None,
                0,
                now_ms,
                rescue_cooldown_ready,
                "NoSafeFootingOrRetreat",
            )

        prior_attempts = self.attempts_for(contact) if (has_valid_contact and contact is not None) else 0
        duplicate_failure = (
            has_valid_contact
            and contact is not None
            and bool(plan_signature)
            and (contact, plan_signature) in self._failed_signatures
        )

        if self._leg_recoveries >= self._options.max_recoveries_per_leg or prior_attempts >= self._options.max_detours_per_contact:
            budget_reason = (
                f"LegRecoveryBudgetExhausted:{self._leg_recoveries}/{self._options.max_recoveries_per_leg}"
                if self._leg_recoveries >= self._options.max_recoveries_per_leg
                else f"ContactDetourBudgetExhausted:{prior_attempts}/{self._options.max_detours_per_contact}"
            )
            return self._escalate_or_fail(
                grid,
                current_snap.version,
                contact if has_valid_contact else None,
                prior_attempts,
                now_ms,
                rescue_cooldown_ready,
                budget_reason,
            )

        new_attempts = prior_attempts + 1
        self._leg_recoveries += 1
        if has_valid_contact and contact is not None:
            self._contact_attempts[contact] = new_attempts
            if plan_signature:
                self._failed_signatures.add((contact, plan_signature))

        overlay_version = current_snap.version
        overlay_updated = False
        if has_valid_contact and contact is not None and contact_cell_data is not None:
            confirmed_free: set[CellId] = set()
            if current_cell is not None and footing_safe:
                confirmed_free.add(current_cell)
            if retreat is not None:
                confirmed_free.add(retreat)
            for verified in verified_recent_cells:
                if verified != contact and self.is_safe_dry_standing_cell(
                    grid, verified, current_frame.state.elevation_m
                ):
                    confirmed_free.add(verified)

            hard_block = new_attempts >= 2 or duplicate_failure or assessment.state == CollisionState.STUCK
            # 玩家 1 格内强制 radius=0 禁 3×3 膨胀，避免把玩家侧向逃生格一并封死触发假 NoPath。
            adjacent_to_player = (
                current_cell is not None
                and current_cell.layer == contact.layer
                and abs(current_cell.col - contact.col) <= 1
                and abs(current_cell.row - contact.row) <= 1
            )
            radius = (
                1
                if (
                    not adjacent_to_player
                    and contact_cell_data.clearance_m >= self._options.wide_inflation_clearance_m
                    and hard_block
                )
                else 0
            )
            hit = Contact(
                hit=contact,
                radius=radius,
                scope=BlockScope.SESSION if hard_block else BlockScope.SWEEP,
                expires_at_ms=now_ms + (self._options.session_obstacle_ttl_ms if hard_block else self._options.sweep_obstacle_ttl_ms),
                evidence_id=f"rec-{assessment.state.value}-{new_attempts}-{now_ms}",
                soft_seconds=None if hard_block else self._options.soft_obstacle_seconds,
            )
            updated = overlay.record(hit, confirmed_free, now_ms)
            overlay_updated = updated.version != current_snap.version
            overlay_version = updated.version

        if retreat is not None and not footing_safe:
            action = RecoveryActionKind.RETREAT_AND_REHEARSE
        elif need_fix:
            action = RecoveryActionKind.REQUEST_FIX_AND_REHEARSE
        elif retreat is not None:
            action = RecoveryActionKind.RETREAT_AND_REHEARSE
        else:
            action = RecoveryActionKind.REHEARSE

        return RecoveryDecision(
            action=action,
            classification=assessment.state,
            contact_cell=contact if has_valid_contact else None,
            retreat_cell=retreat,
            need_position_fix=need_fix,
            overlay_updated=overlay_updated,
            overlay_version=overlay_version,
            contact_attempts=new_attempts,
            leg_recoveries=self._leg_recoveries,
            reason=f"Recover:{assessment.state.value}:contactAttempt={new_attempts},leg={self._leg_recoveries}",
        )

    def find_safe_retreat(
        self,
        grid: NavTopology,
        current_frame: TwinFrame,
        verified_recent_cells: Sequence[CellId],
        current_cell: CellId | None,
    ) -> CellId | None:
        """从近期验证通过的干地逆序寻找安全撤退格（同层优先，窄高台允许退回 2 格内低层干地）。"""
        if not verified_recent_cells:
            return None
        current_layer = current_frame.state.layer
        current_elev = current_frame.state.elevation_m
        cur_data = grid.get(current_cell) if current_cell is not None else None
        on_narrow = cur_data is not None and (cur_data.narrow or cur_data.step_seam)

        for candidate in reversed(verified_recent_cells):
            if current_cell is not None and candidate == current_cell:
                continue
            cell = grid.get(candidate)
            if cell is None:
                continue
            same_layer = candidate.layer == current_layer and (
                not math.isfinite(current_elev)
                or (cell.elevation_m is not None and abs(cell.elevation_m - current_elev) <= self._options.max_same_layer_delta_m)
            )
            lower_near = (
                on_narrow
                and candidate.layer == current_layer - 1
                and current_cell is not None
                and abs(candidate.col - current_cell.col) + abs(candidate.row - current_cell.row) <= 2
            )
            if not same_layer and not lower_near:
                continue
            if self.is_safe_dry_standing_cell(grid, candidate, current_elev if same_layer else None):
                return candidate
        return None

    def is_safe_dry_standing_cell(
        self,
        grid: NavTopology,
        cell_id: CellId,
        expected_elevation_m: float | None = None,
        *,
        allow_perimeter_stop: bool = False,
    ) -> bool:
        """校验单格是否为安全干地立足点（排除水/崖/窄台/无落点及净空不足格）。"""
        cell = grid.get(cell_id)
        if cell is None or cell.surface not in (Surface.CLEAR, Surface.BUFFER):
            return False
        if cell.step_seam or cell.narrow:
            return False
        if cell.no_landing and not (allow_perimeter_stop and cell.supported_perimeter):
            return False
        if cell.elevation_m is None or not math.isfinite(cell.elevation_m):
            return False
        if (cell.tags & _UNSAFE_STANDING_REGIONS) != Region.NONE:
            return False
        if cell.clearance_m < self._options.min_safe_clearance_m:
            return False
        if (
            expected_elevation_m is not None
            and math.isfinite(expected_elevation_m)
            and abs(cell.elevation_m - expected_elevation_m) > self._options.max_same_layer_delta_m
        ):
            return False
        return True

    def _escalate_or_fail(
        self,
        grid: NavTopology,
        overlay_version: int,
        contact: CellId | None,
        contact_attempts: int,
        now_ms: int,
        rescue_cooldown_ready: bool,
        reason: str,
    ) -> RecoveryDecision:
        cooldown_ok = rescue_cooldown_ready and self.is_unstuck_cooldown_ready(now_ms)
        if grid.metadata.supports_rescue and cooldown_ok:
            return RecoveryDecision(
                action=RecoveryActionKind.UNSTUCK,
                classification=CollisionState.STUCK,
                contact_cell=contact,
                retreat_cell=None,
                need_position_fix=True,
                overlay_updated=False,
                overlay_version=overlay_version,
                contact_attempts=contact_attempts,
                leg_recoveries=self._leg_recoveries,
                reason=f"EscalateUnstuck:{reason}",
                next_unstuck_ready_ms=now_ms + self._options.unstuck_cooldown_ms,
            )
        next_ready = self.next_unstuck_ready_ms()
        suffix = "UnstuckCooling" if (grid.metadata.supports_rescue and not cooldown_ok) else reason
        return RecoveryDecision(
            action=RecoveryActionKind.FAIL,
            classification=CollisionState.STUCK,
            contact_cell=contact,
            retreat_cell=None,
            need_position_fix=False,
            overlay_updated=False,
            overlay_version=overlay_version,
            contact_attempts=contact_attempts,
            leg_recoveries=self._leg_recoveries,
            reason=f"RecoveryFailed:{suffix}:{reason}",
            next_unstuck_ready_ms=next_ready,
        )

    @staticmethod
    def _try_resolve_current_cell(grid: NavTopology, frame: TwinFrame) -> CellId | None:
        if not frame.position_valid or not math.isfinite(frame.state.col) or not math.isfinite(frame.state.row):
            return None
        try:
            return round_cell(GridPoint(frame.state.col, frame.state.row), frame.state.layer, grid.metadata.spec)
        except ValueError:
            return None


__all__ = [
    "CollisionAssessment",
    "CollisionClassifier",
    "CollisionClassifierOptions",
    "CollisionState",
    "Contact",
    "FlowBlockSample",
    "GroundFlowObservation",
    "GroundFlowOptions",
    "MeasuredProgress",
    "RecoveryActionKind",
    "RecoveryDecision",
    "RecoveryPolicy",
    "RecoveryPolicyOptions",
    "SessionObstacleOverlay",
]

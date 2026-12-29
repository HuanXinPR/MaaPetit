"""标定运动学、8 邻域防切角拓扑、多标签 Pareto 时间代价 A* 与路径编译。

本模块严格保持纯算法实现（仅依赖 Python 标准库，零 OpenCV / Win32 / ctypes 依赖），
算法与标定常数移植自 BPP `V2/{Contracts,Planning,Twin}` 与 `DeadReckoningKinematics`
（CN-0.2 & Round 10B 实机标定数据）。

核心不变量：
- 正北坐标系：`+col` 为东、`+row` 为南、`-row` 为北；`yaw_deg ∈ [0, 360)` 顺时针递增（`0°=北, 90°=东`）。
- `MotionModel.integrate(start, end)` 通过累计位移做差积分，严格与 tick 采样间隔无关，消除死区双重补偿。
- 对角边须两端及双侧格均为平地且两两高差 `<= 0.20m`，彻底禁止切角穿墙。
- 多标签 Pareto A* 每状态最多保留 4 个非支配 `(cost_s, drift_cells)` 标签，且支持 `preserve_drift_until_fix`
  防作弊门控与单格窄高台 `DoubleStep` 双跳成对相机事务。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum, IntFlag
import hashlib
import heapq
import json
import math
from typing import Literal

# --------------------------------------------------------------------------------------
# 基础数学函数（正北坐标系：0°=北 -row, 90°=东 +col）
# --------------------------------------------------------------------------------------


def _is_finite(val: float | None) -> bool:
    return val is None or math.isfinite(val)


def _is_non_negative(val: float) -> bool:
    return math.isfinite(val) and val >= 0.0


def wrap_360(degrees: float) -> float:
    """将角度规范化到 `[0.0, 360.0)`，非有限值直接抛 `ValueError`。"""
    if not math.isfinite(degrees):
        raise ValueError(f"angle must be finite, got {degrees!r}")
    yaw = degrees % 360.0
    if yaw < 0.0:
        yaw += 360.0
    if abs(yaw - 360.0) < 1e-9 or abs(yaw) < 1e-9:
        return 0.0
    return yaw


def wrap_180(degrees: float) -> float:
    """将角度规范化到 `(-180.0, 180.0]`。"""
    yaw = wrap_360(degrees)
    return yaw - 360.0 if yaw > 180.0 else yaw


def bearing_deg(d_col: float, d_row: float) -> float:
    """由网格增量 `(d_col, d_row)` 计算正北顺时针方位角（`0°=北 -row, 90°=东 +col`）。"""
    if abs(d_col) < 1e-9 and abs(d_row) < 1e-9:
        return 0.0
    return wrap_360(math.degrees(math.atan2(d_col, -d_row)))


def unit_vector(yaw_deg: float) -> tuple[float, float]:
    """返回正北航向 `yaw_deg` 对应的网格单位位移向量 `(d_col, d_row)`。"""
    rad = math.radians(wrap_360(yaw_deg))
    return (math.sin(rad), -math.cos(rad))


def grid_distance(dx: float, dy: float) -> float:
    """二维欧氏距离。"""
    return math.hypot(dx, dy)


def _round_away_from_zero(val: float) -> int:
    return int(math.floor(val + 0.5)) if val >= 0.0 else -int(math.floor(-val + 0.5))


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _norm_angle_key(deg: float) -> float:
    val = round(wrap_360(deg), 6)
    return 0.0 if val >= 360.0 or abs(val) < 1e-9 else val


# --------------------------------------------------------------------------------------
# 拓扑与规划契约类型
# --------------------------------------------------------------------------------------


class Region(IntFlag):
    """地形区域语义位掩码（与 BPP `V2.Contracts.Region` 严格一致）。"""

    NONE = 0
    OPEN_AREA = 1
    BEACH = 2
    SEA_CATCHING = 4
    RIVER_BANK = 8
    CLIFF = 16
    WATER = 32
    CROP = 64
    OCEAN = 128
    DOCK = 256
    SHOAL = 512
    FISHING_HINT = 1024
    WATERFALL = 2048


_VALID_REGION_MASK: int = 4095
_UNSAFE_REGIONS: Region = Region.WATER | Region.OCEAN | Region.WATERFALL | Region.CLIFF


class Surface(Enum):
    """单元格表面可行域分类。"""

    UNKNOWN = "Unknown"
    BLOCKED = "Blocked"
    CLEAR = "Clear"
    BUFFER = "Buffer"
    SUPPORTED_EDGE = "SupportedEdge"


class EdgeKind(Enum):
    """拓扑边类型。"""

    GROUND = "Ground"
    RAMP = "Ramp"
    STAIR = "Stair"
    STEP = "Step"


class KeyMask(IntFlag):
    """键盘与鼠标按键状态位掩码。"""

    NONE = 0
    W = 1
    A = 2
    S = 4
    D = 8
    SHIFT = 16
    CTRL = 32
    SPACE = 64
    TAB = 128
    F = 256
    Z = 512
    M = 1024
    ESC = 2048
    LEFT_MOUSE = 4096
    RIGHT_MOUSE = 8192


DIRECTIONS_MASK: KeyMask = KeyMask.W | KeyMask.A | KeyMask.S | KeyMask.D
MOVEMENT_MASK: KeyMask = DIRECTIONS_MASK | KeyMask.CTRL | KeyMask.SHIFT


class InputMode(Enum):
    """当前游戏输入上下文（仅 `WORLD` 接受 3D 行走推进）。"""

    WORLD = "World"
    MAP = "Map"
    PHONE = "Phone"
    TOOL = "Tool"
    AIM = "Aim"


class MotionPhase(Enum):
    """数字孪生运动相位。"""

    IDLE = "Idle"
    TURNING = "Turning"
    MOVING = "Moving"
    JUMPING = "Jumping"
    LANDING = "Landing"
    BLOCKED = "Blocked"
    SLIDING = "Sliding"
    FROZEN = "Frozen"
    WAITING_FOR_PROMPT = "WaitingForPrompt"


class FixReason(IntEnum):
    """开图锚定优先级：`START < LONG_DISTANCE < KEY_TARGET < RECOVERY`。"""

    START = 0
    LONG_DISTANCE = 1
    KEY_TARGET = 2
    RECOVERY = 3


class BlockScope(Enum):
    """动态障碍作用域：`SWEEP` 为单次巡航软阻断，`SESSION` 为会话硬阻断。"""

    SWEEP = "Sweep"
    SESSION = "Session"


class TravelMode(Enum):
    """步态模式。"""

    WALK = "Walk"
    SLOW = "Slow"
    SPRINT = "Sprint"


class SegmentKind(Enum):
    """编译后的可执行路径段类型。"""

    AXIS = "Axis"
    DIAGONAL45 = "Diagonal45"
    STAIR = "Stair"
    SINGLE_STEP = "SingleStep"
    DOUBLE_STEP = "DoubleStep"
    TURN = "Turn"
    RESTORE = "Restore"
    FACE = "Face"


class Suppression(IntFlag):
    """开图锚定抑制标志：转镜/台阶/窄台/转向期间禁止打开 M 图。"""

    NONE = 0
    BODY_TURN = 1
    CAMERA_TRANSACTION = 2
    TOOL = 4
    SINGLE_STEP = 8
    DOUBLE_STEP = 16
    NARROW_LANDING = 32
    RESTORE = 64


@dataclass(frozen=True)
class GridPoint:
    """连续浮点网格坐标 `(col, row)`。"""

    col: float
    row: float


@dataclass(frozen=True, order=True)
class CellId:
    """三维离散拓扑单元格索引 `(col, row, layer)`。"""

    col: int
    row: int
    layer: int = 0


@dataclass(frozen=True)
class MapKey:
    """地图身份与拓扑版本号。"""

    map_id: str
    revision: str


@dataclass(frozen=True)
class GridSpec:
    """拓扑网格几何规格。"""

    width: int
    height: int
    meters_per_cell: float = 0.6
    level_meters: float = 0.6
    north_yaw_deg: float = 0.0


def round_cell(point: GridPoint, layer: int, spec: GridSpec) -> CellId:
    """将连续坐标四舍五入至合法单元格索引，越界或非有限值抛 `ValueError`。"""
    if not (math.isfinite(point.col) and math.isfinite(point.row)):
        raise ValueError(f"non-finite point: {point}")
    # Python 内置 round 与 C# Math.Round 均为银行家舍入，保持一致。
    col = int(round(point.col))
    row = int(round(point.row))
    if not (0 <= col < spec.width and 0 <= row < spec.height):
        raise ValueError(f"point {point} out of bounds for {spec.width}x{spec.height}")
    return CellId(col=col, row=row, layer=layer)


@dataclass(frozen=True)
class NavCell:
    """拓扑网格单格语义与几何属性。"""

    id: CellId
    elevation_m: float | None
    tags: Region = Region.NONE
    surface: Surface = Surface.CLEAR
    clearance_m: float = 0.0
    risk_seconds: float = 0.0
    water_body_id: int | None = None
    bank_layer: int | None = None
    water_surface_m: float | None = None
    step_seam: bool = False
    supports_terrace: CellId | None = None
    narrow: bool = False
    stair_only: bool = False
    no_landing: bool = False
    supported_perimeter: bool = False


@dataclass(frozen=True)
class GridLink:
    """有向实测特殊边（`Step` / `Stair` / `Ramp`）。"""

    src: CellId
    dst: CellId
    kind: EdgeKind
    evidence_id: str


@dataclass(frozen=True)
class NavEdge:
    """拓扑有向边。"""

    src: CellId
    dst: CellId
    kind: EdgeKind
    length_m: float
    delta_m: float
    bearing_deg: float
    clearance_m: float
    swept: tuple[CellId, ...] = ()
    evidence_id: str = ""


@dataclass(frozen=True)
class Anchor:
    """地图锚点或入口点。"""

    anchor_id: str
    point: GridPoint
    layer: int = 0
    camera_yaw_deg: float | None = None
    body_yaw_deg: float | None = None
    error_cells: float = 0.0


@dataclass(frozen=True)
class MapMetadata:
    """地图静态元数据。"""

    key: MapKey
    spec: GridSpec
    entrance: Anchor | None = None
    landmarks: tuple[Anchor, ...] = ()
    supports_map_ui: bool = True
    supports_rescue: bool = True


@dataclass(frozen=True)
class TwinState:
    """数字孪生连续位姿与方向性漂移状态。"""

    col: float
    row: float
    layer: int = 0
    elevation_m: float = 0.0
    camera_yaw_deg: float = 0.0
    body_yaw_deg: float = 0.0
    speed_mps: float = 0.0
    active_keys: KeyMask = KeyMask.NONE
    estimated_drift_cells: float = 0.0
    camera_offset_from_north_deg: float = 0.0
    shore_normal_deg: float | None = None
    along_shore_cells: float = 0.0

    def drift_along(self, yaw_deg: float) -> float:
        """计算沿给定正北航向 `yaw_deg` 方向投影后的位置漂移分量（格）。

        未做水线观测前误差各向同性（每轴方差均分 `D^2 / 2`）；观测到岸线法向后，
        垂直岸线方向漂移压缩为 0，仅保留沿海岸切向漂移分量 `along_shore_cells`。
        """
        along = (
            min(self.along_shore_cells, self.estimated_drift_cells)
            if self.shore_normal_deg is not None
            else 0.0
        )
        normal = self.shore_normal_deg if self.shore_normal_deg is not None else 0.0
        projected = along * math.sin(math.radians(yaw_deg - normal))
        residual = max(0.0, (self.estimated_drift_cells * self.estimated_drift_cells - along * along) / 2.0)
        return math.sqrt(projected * projected + residual)


@dataclass(frozen=True)
class TwinFrame:
    """带单调序号与时钟的数字孪生帧快照。"""

    seq: int
    mono_ms: int
    state: TwinState
    phase: MotionPhase = MotionPhase.IDLE
    position_valid: bool = True
    body_known: bool = True
    north_trusted: bool = True
    pitch_locked: bool = True
    overlay_version: int = 0


@dataclass(frozen=True)
class ObstacleView:
    """不可变动态障碍视图快照（硬阻断格、软代价表与拉黑阶跃边）。"""

    map_key: MapKey
    version: int = 0
    blocked: frozenset[CellId] = frozenset()
    risk_seconds: Mapping[CellId, float] = field(default_factory=dict)
    blocked_steps: frozenset[tuple[CellId, CellId]] = frozenset()

    def __post_init__(self) -> None:
        # 拷贝成独立 dict，防止外部修改传入映射破坏视图不可变性。
        object.__setattr__(self, "risk_seconds", dict(self.risk_seconds))


class NavPlanError(ValueError):
    """路径预演或搜索失败异常（携带结构化错误码与证据）。"""

    def __init__(self, code: str, target: CellId, evidence: str) -> None:
        super().__init__(f"{code} at {target}: {evidence}")
        self.code = code
        self.target = target
        self.evidence = evidence


# --------------------------------------------------------------------------------------
# 标定运动学（CN-0.2 & Round 10B 实测常数）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftBounds:
    """各步态速度/定时/航向/脉冲/跳跃的漂移预算上界。"""

    speed_mps: float
    timing_seconds: float
    yaw_deg: float
    pulse_cells: float
    jump_cells: float
    calibrated: bool = False


@dataclass(frozen=True)
class StepJumpTiming:
    """单跳/连跳的在线方向键精准定时释放时序（由实测 Root Motion 运动学推导）。"""

    post_space_hold_seconds: float
    landing_settle_seconds: float
    inter_step_delay_seconds: float
    expected_jump_meters: float
    max_approach_seconds: float = 2.4
    poll_interval_seconds: float = 0.045


@dataclass(frozen=True)
class MotionProfile:
    """CN-0.2 & Round 10B 标定运动学参数配置。"""

    TURN_TOLERANCE_DEG = 2.0
    WALK_MPS_DEFAULT = 2.9924
    SPRINT_MPS_DEFAULT = 4.339
    SLOW_MPS_DEFAULT = 0.875
    EXTRA_90_MS = 211.9
    EXTRA_180_MS = 96.4
    PULSE_MIN_MS = 40.0
    PULSE_MAX_MS = 130.0
    WALK_SHORT_DEAD_TIME_MS = 95.0
    WALK_STEADY_DEAD_TIME_MS = 167.1
    SPRINT_STEADY_DEAD_TIME_MS = 41.1
    SLOW_WALK_DEAD_TIME_MS = 40.0
    JUMP_FLIGHT_START_S = 0.21
    JUMP_FLIGHT_END_S = 0.54

    profile_id: str = "CN-0.2"
    walk_mps: float = WALK_MPS_DEFAULT
    sprint_mps: float = SPRINT_MPS_DEFAULT
    slow_mps: float = SLOW_MPS_DEFAULT
    pulse_ms: float = 70.0
    deg_per_dx: float = 0.053618
    jump_seconds: float = 0.95
    # 实机标定（6 组 0/250/650ms 上下跳对照）：[␣] 跳跃为固定 1.228m ± 0.004m 的 Root Motion 跨距；
    # 点按 Space 后 0.20s 内抬起方向键、再静候 0.80s 完成落地收招，可彻底杜绝落地后多走 2~2.5m 过冲。
    step_root_motion_m: float = 1.228
    step_post_space_hold_seconds: float = 0.20
    step_landing_settle_seconds: float = 0.80
    approach_seconds: float = 0.0
    prompt_seconds: float = 0.68
    up_interval: float = 1.117
    down_interval: float = 1.017
    radius_m: float = 0.13
    stop_margin_m: float = 0.0
    anchor_meters: float = 25.0
    diagonal_penalty_seconds: float = 0.01
    camera_batch_deg: float = 0.0078125 / 0.00728537
    camera_batch_seconds: float = 0.00854
    camera_settle_seconds: float = 0.5
    walking: DriftBounds = field(default_factory=lambda: DriftBounds(0.01, 0.001, 0.3, 0.071, 0.05))
    running: DriftBounds = field(default_factory=lambda: DriftBounds(0.02, 0.001, 0.3, 0.071, 0.05))
    slow_walking: DriftBounds = field(default_factory=lambda: DriftBounds(0.01, 0.001, 0.3, 0.071, 0.05))

    def camera_seconds(self, angle_deg: float) -> float:
        """转镜 `angle_deg` 所需的分批输入与稳定等待总时长（秒）。"""
        if abs(angle_deg) < 1e-8:
            return 0.0
        return math.ceil(abs(angle_deg) / self.camera_batch_deg) * self.camera_batch_seconds + self.camera_settle_seconds

    def jump_duration(self, count: int, up: bool) -> float:
        """单跳（`count=1`）或连续双跳（`count=2`）总动画时长（秒）。"""
        second = max(self.jump_seconds, self.up_interval if up else self.down_interval) if count == 2 else 0.0
        return self.approach_seconds + self.prompt_seconds + self.jump_seconds + second

    def step_execution_timing(self, count: int = 1, *, up: bool = True) -> StepJumpTiming:
        """返回在线执行 `SINGLE_STEP` / `DOUBLE_STEP` 的精准定时抬键参数。"""
        interval = self.up_interval if up else self.down_interval
        single_span = self.step_post_space_hold_seconds + self.step_landing_settle_seconds
        inter_delay = max(0.0, interval - single_span) if count >= 2 else 0.0
        return StepJumpTiming(
            post_space_hold_seconds=self.step_post_space_hold_seconds,
            landing_settle_seconds=self.step_landing_settle_seconds,
            inter_step_delay_seconds=inter_delay,
            expected_jump_meters=self.step_root_motion_m,
        )

    def gait(self, keys: KeyMask) -> tuple[float, DriftBounds]:
        """按修饰键解析步态稳态速度与漂移预算。"""
        mods = keys & (KeyMask.SHIFT | KeyMask.CTRL)
        if mods == KeyMask.SHIFT:
            return (self.sprint_mps, self.running)
        if mods == KeyMask.CTRL:
            return (self.slow_mps, self.slow_walking)
        if mods == KeyMask.NONE:
            return (self.walk_mps, self.walking)
        raise ValueError("Conflicting gaits: Shift and Ctrl cannot be held simultaneously.")

    @staticmethod
    def is_direct_walk_turn(from_deg: float, target_deg: float) -> bool:
        """判断当前身向到目标航向的转角是否属于已标定的步行直转离散角（0°/45°/90°/135°/180°）。"""
        change = abs(wrap_180(target_deg - from_deg))
        return any(
            abs(change - angle) <= MotionProfile.TURN_TOLERANCE_DEG
            for angle in (0.0, 45.0, 90.0, 135.0, 180.0)
        )

    @staticmethod
    def loss_seconds(keys: KeyMask, from_deg: float, target_deg: float) -> float:
        """起步与全 8 向直转损耗（秒）。

        - 0°（直走）：~0.070s（90° 轴 0.0697s / 180° 轴 0.0736s）
        - 45°（小角直转）：0.0701s（无原地停顿，避免 70ms 脉冲滑步）
        - 90°（直角直转）：0.2816s
        - 135°（钝角直转）：0.1748s
        - 180°（折返直转）：0.1701s
        """
        change = abs(wrap_180(target_deg - from_deg))
        if (keys & (KeyMask.SHIFT | KeyMask.CTRL)) != KeyMask.NONE:
            if change <= MotionProfile.TURN_TOLERANCE_DEG:
                return 0.0
            raise ValueError("Uncalibrated gait change.")
        if abs(change - 45.0) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.0701
        if abs(change - 90.0) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.2816
        if abs(change - 135.0) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.1748
        if abs(change - 180.0) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.1701
        if change > MotionProfile.TURN_TOLERANCE_DEG:
            raise ValueError("Uncalibrated direct turn.")
        if abs(wrap_180(target_deg - 180.0)) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.0736
        if abs(wrap_180(target_deg - 90.0)) <= MotionProfile.TURN_TOLERANCE_DEG:
            return 0.0697
        return 0.070

    def validate(self) -> None:
        """校验所有标定常数的有限性与物理正性约束。"""
        for value in (
            self.walk_mps,
            self.sprint_mps,
            self.slow_mps,
            self.anchor_meters,
            self.jump_seconds,
            self.step_root_motion_m,
            self.camera_batch_deg,
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"Positive finite calibration parameter expected, got {value!r}")
        if (
            not math.isfinite(self.step_post_space_hold_seconds)
            or not (0.0 <= self.step_post_space_hold_seconds <= self.jump_seconds)
            or not math.isfinite(self.step_landing_settle_seconds)
            or self.step_landing_settle_seconds < 0.0
        ):
            raise ValueError("Invalid step jump release timing parameters.")
        if (
            not math.isfinite(self.deg_per_dx)
            or self.deg_per_dx == 0.0
            or not (self.PULSE_MIN_MS <= self.pulse_ms <= self.PULSE_MAX_MS)
            or not self.profile_id.strip()
        ):
            raise ValueError("Invalid calibration profile.")
        for bounds in (self.walking, self.running, self.slow_walking):
            for val in (
                bounds.speed_mps,
                bounds.timing_seconds,
                bounds.yaw_deg,
                bounds.pulse_cells,
                bounds.jump_cells,
                self.radius_m,
                self.stop_margin_m,
                self.approach_seconds,
                self.prompt_seconds,
                self.up_interval,
                self.down_interval,
                self.diagonal_penalty_seconds,
                self.camera_batch_seconds,
                self.camera_settle_seconds,
            ):
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"Non-negative finite calibration parameter expected, got {val!r}")
            if bounds.yaw_deg > 90.0:
                raise ValueError(f"Yaw error bound exceeds 90 deg: {bounds.yaw_deg!r}")


class DeadReckoningKinematics:
    """标定 2.5D 航位推算运动学（去双重补偿按键时长与死区斜坡位移积分）。"""

    WALK_SPEED_MPS: float = MotionProfile.WALK_MPS_DEFAULT
    WALK_SHORT_DEAD_TIME_MS: float = MotionProfile.WALK_SHORT_DEAD_TIME_MS
    WALK_STEADY_DEAD_TIME_MS: float = MotionProfile.WALK_STEADY_DEAD_TIME_MS

    SPRINT_SPEED_MPS: float = MotionProfile.SPRINT_MPS_DEFAULT
    SPRINT_STEADY_DEAD_TIME_MS: float = MotionProfile.SPRINT_STEADY_DEAD_TIME_MS

    SLOW_WALK_SPEED_MPS: float = MotionProfile.SLOW_MPS_DEFAULT
    SLOW_WALK_DEAD_TIME_MS: float = MotionProfile.SLOW_WALK_DEAD_TIME_MS

    TRIMMED_DRIFT_CELLS_PER_CELL: float = 0.035
    UNTRIMMED_DRIFT_CELLS_PER_CELL: float = 0.062

    @classmethod
    def get_steady_speed_mps(cls, mode: TravelMode, profile: MotionProfile | None = None) -> float:
        """返回指定步态的稳态速度（m/s）。"""
        if profile is not None:
            if mode == TravelMode.SLOW:
                return profile.slow_mps
            if mode == TravelMode.SPRINT:
                return profile.sprint_mps
            return profile.walk_mps
        if mode == TravelMode.SLOW:
            return cls.SLOW_WALK_SPEED_MPS
        if mode == TravelMode.SPRINT:
            return cls.SPRINT_SPEED_MPS
        return cls.WALK_SPEED_MPS

    @classmethod
    def interpolate_walk_dead_time_ms(cls, distance_m: float) -> float:
        """步行死区 `[0.6m, 3.0m]` 线性插值 `95.0ms -> 167.1ms`。"""
        if distance_m <= 0.6:
            return cls.WALK_SHORT_DEAD_TIME_MS
        if distance_m >= 3.0:
            return cls.WALK_STEADY_DEAD_TIME_MS
        t = (distance_m - 0.6) / 2.4
        return cls.WALK_SHORT_DEAD_TIME_MS + t * (cls.WALK_STEADY_DEAD_TIME_MS - cls.WALK_SHORT_DEAD_TIME_MS)

    @classmethod
    def startup_loss_ms(cls, distance_m: float, mode: TravelMode) -> float:
        """单次起步的等效净死区时长（ms）。"""
        if mode == TravelMode.SLOW:
            return cls.SLOW_WALK_DEAD_TIME_MS
        if mode == TravelMode.SPRINT:
            return cls.SPRINT_STEADY_DEAD_TIME_MS * _clamp(distance_m / 1.8, 0.4, 1.0)
        return cls.interpolate_walk_dead_time_ms(distance_m)

    @staticmethod
    def compute_turn_penalty_meters(turn_angle_deg: float) -> float:
        """行进中直接转向造成的等效前向位移损失（m，Round 10B 实测）。"""
        if not math.isfinite(turn_angle_deg):
            return 0.0
        abs_deg = abs(wrap_180(turn_angle_deg))
        if abs_deg < 25.0:
            return 0.0
        if abs_deg < 65.0:
            return 0.14
        if abs_deg <= 125.0:
            return 0.42
        return 0.25

    @classmethod
    def compute_hold_ms(
        cls,
        distance_m: float,
        mode: TravelMode = TravelMode.WALK,
        modulator_speed_factor: float = 1.0,
        turn_from_prev_deg: float = 0.0,
        *,
        continuous: bool = False,
        pre_turn_pulsed: bool = False,
        profile: MotionProfile | None = None,
    ) -> int:
        """计算直线段标定按键持续时长（ms），显式避免死区与脉冲转向的双重补偿。

        去双重补偿规则：
        - `continuous=True`：处于连续同向巡航中，不再二次叠加起步死区与转向损失；
        - `pre_turn_pulsed=True`：已先插入静止脉冲对准目标航向，不再二次计入直转位移损失。
        """
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return 0
        factor = _clamp(modulator_speed_factor, 0.70, 1.0) if math.isfinite(modulator_speed_factor) else 1.0
        speed_mps = cls.get_steady_speed_mps(mode, profile=profile) * factor
        dead_time_ms = 0.0 if continuous else cls.startup_loss_ms(distance_m, mode)
        turn_loss_m = 0.0 if (continuous or pre_turn_pulsed) else cls.compute_turn_penalty_meters(turn_from_prev_deg)
        effective_m = distance_m + turn_loss_m
        raw_ms = (effective_m / speed_mps) * 1000.0 + dead_time_ms
        return max(60, _round_away_from_zero(raw_ms))

    @classmethod
    def estimate_held_meters(
        cls,
        elapsed_ms: float,
        duration_ms: int,
        meters: float,
        mode: TravelMode = TravelMode.WALK,
    ) -> float:
        """单次按住的线性加速斜坡累计位移积分（避免分段采样双重扣除死区面积）。"""
        if (
            not math.isfinite(elapsed_ms)
            or elapsed_ms <= 0.0
            or duration_ms <= 0
            or not math.isfinite(meters)
            or meters <= 0.0
        ):
            return 0.0
        if elapsed_ms >= duration_ms:
            return meters
        loss = cls.startup_loss_ms(meters, mode)
        delay = min(cls.WALK_SHORT_DEAD_TIME_MS, loss / 2.0) if mode == TravelMode.WALK else 0.0
        ramp = min(duration_ms - delay, 2.0 * (loss - delay))
        denom = duration_ms - delay - ramp / 2.0
        if denom <= 1e-9:
            return meters * (elapsed_ms / duration_ms)
        t = max(0.0, elapsed_ms - delay)
        area = (t * t / (2.0 * ramp)) if (ramp > 1e-9 and t < ramp) else (t - ramp / 2.0)
        return meters * area / denom

    @classmethod
    def compute_uncertainty_delta_cells(
        cls,
        distance_m: float,
        turn_angle_deg: float,
        is_bearing_trimmed: bool,
        *,
        meters_per_cell: float = 0.6,
    ) -> float:
        """估算单段盲走产生的位置不确定度增量（格）。"""
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return 0.0
        dist_cells = distance_m / meters_per_cell
        rate = cls.TRIMMED_DRIFT_CELLS_PER_CELL if is_bearing_trimmed else cls.UNTRIMMED_DRIFT_CELLS_PER_CELL
        abs_turn = abs(wrap_180(turn_angle_deg)) if math.isfinite(turn_angle_deg) else 0.0
        turn_var = 0.28 if abs_turn >= 60.0 else (0.10 if abs_turn >= 25.0 else 0.0)
        return dist_cells * rate + turn_var

    @staticmethod
    def compute_adaptive_reprobe_budget(
        corridor_clearance_cells: float,
        is_bearing_trimmed: bool,
    ) -> tuple[float, float]:
        """根据走廊净空与航向修偏状态返回 `(distance_budget_m, uncertainty_budget_cells)`。"""
        if corridor_clearance_cells >= 2.5 and is_bearing_trimmed:
            return (28.0, 3.6)
        if corridor_clearance_cells >= 1.5:
            return (22.0 if is_bearing_trimmed else 20.0, 3.2)
        return (14.0, 2.2)

    @staticmethod
    def cn_turn_loss_seconds(turn_angle_deg: float, *, continuous: bool = False) -> float:
        """国服 CN-0.2 实机标定的起步/连续转向等效时间损耗（秒）。

        - 静止起步（`continuous=False`）：`0°..45°=0.070s`、`90°=0.260s`、`180°=0.170s` 线性分段插值；
        - 连续不停顿切弦（`continuous=True`，路点间不抬键）：仅计入角色圆弧转向损耗（`<20°:0s`、`20°..65°:0.035s`、`65°..125°:0.065s`、`>125°:0.110s`）。
        """
        if not math.isfinite(turn_angle_deg):
            return 0.0 if continuous else 0.070
        abs_deg = abs(wrap_180(turn_angle_deg))
        if continuous:
            if abs_deg < 20.0:
                return 0.0
            if abs_deg < 65.0:
                return 0.035
            if abs_deg <= 125.0:
                return 0.065
            return 0.110
        if abs_deg <= 45.0:
            return 0.070
        if abs_deg <= 90.0:
            return 0.070 + ((abs_deg - 45.0) / 45.0) * (0.260 - 0.070)
        return 0.260 + ((abs_deg - 90.0) / 90.0) * (0.170 - 0.260)

    @classmethod
    def compute_cn_chord_hold_s(
        cls,
        distance_m: float,
        *,
        speed_mps: float = MotionProfile.WALK_MPS_DEFAULT,
        modulator_speed_factor: float = 1.0,
        turn_angle_deg: float = 0.0,
        continuous: bool = False,
        min_hold_s: float = 0.060,
    ) -> float:
        """计算国服任意连续角度弦段的精确按键持续时长（秒）。"""
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return 0.0
        eff_v = max(0.5, float(speed_mps)) * _clamp(float(modulator_speed_factor), 0.70, 1.0)
        loss_s = cls.cn_turn_loss_seconds(turn_angle_deg, continuous=continuous)
        return max(float(min_hold_s), (float(distance_m) / eff_v) + loss_s)

    @classmethod
    def estimate_cn_chord_meters(
        cls,
        elapsed_s: float,
        *,
        speed_mps: float = MotionProfile.WALK_MPS_DEFAULT,
        modulator_speed_factor: float = 1.0,
        turn_angle_deg: float = 0.0,
        continuous: bool = False,
    ) -> float:
        """按实耗按键时长反算弦段已推进的物理距离（米），用于中途撞墙中断时无损记账。"""
        if not math.isfinite(elapsed_s) or elapsed_s <= 0.0:
            return 0.0
        loss_s = cls.cn_turn_loss_seconds(turn_angle_deg, continuous=continuous)
        eff_t = max(0.0, float(elapsed_s) - loss_s)
        eff_v = max(0.5, float(speed_mps)) * _clamp(float(modulator_speed_factor), 0.70, 1.0)
        return eff_t * eff_v


class ContinuousVectorModulator:
    """一阶 ΔΣ 主轴长按连续角度 WASD 调制器（对齐 BPP `VectorMoveModulator` 并适配国服实测）。

    核心原理：
    - 固定视角下保持主轴按键全程不松（零抬键刹车滑行），仅按 40 ms 节拍调制垂直副轴；
    - 副轴占空比采用 Unity 归一化对角输入精确解：`p = tanθ / (1/√2 + (1 - 1/√2) * tanθ)`；
    - 结合国服 40 ms 输入平滑特性输出 `effective_speed_factor`，使任意 0°..360° 直弦兼具低航向误差与厘米级步距精度。
    """

    INV_SQRT2: float = 1.0 / math.sqrt(2.0)
    TICK_SECONDS: float = 0.040
    # 40 ms 调制下 Unity 角色转向平滑使实际合速度略高于瞬切理论下界 cos(22.5°)=0.9239（实测 ~0.966）。
    SMOOTHING_RECOVERY: float = 0.55

    def __init__(self, rel_yaw_deg: float) -> None:
        self.rel_yaw_deg: float = wrap_180(float(rel_yaw_deg))
        rad = math.radians(self.rel_yaw_deg)
        uf = math.cos(rad)
        ur = math.sin(rad)
        abs_f, abs_r = abs(uf), abs(ur)
        sign_f = 1.0 if uf >= 0.0 else -1.0
        sign_r = 1.0 if ur >= 0.0 else -1.0

        if abs_f >= abs_r:
            self._major: tuple[float, float] = (sign_f, 0.0)
            self._minor: tuple[float, float] = (0.0, sign_r)
            tan_theta = abs_r / max(1e-9, abs_f)
        else:
            self._major = (0.0, sign_r)
            self._minor = (sign_f, 0.0)
            tan_theta = abs_f / max(1e-9, abs_r)

        if tan_theta < 0.03:
            self.duty: float = 0.0
            self.ideal_speed_factor: float = 1.0
            self.effective_speed_factor: float = 1.0
        elif tan_theta > 0.96:
            self.duty = 1.0
            self.ideal_speed_factor = 1.0
            self.effective_speed_factor = 1.0
        else:
            inv = self.INV_SQRT2
            p = tan_theta / (inv + (1.0 - inv) * tan_theta)
            self.duty = _clamp(p, 0.0, 1.0)
            self.ideal_speed_factor = math.hypot((1.0 - self.duty) + self.duty * inv, self.duty * inv)
            self.effective_speed_factor = 1.0 - (1.0 - self.SMOOTHING_RECOVERY) * (1.0 - self.ideal_speed_factor)
        # 时间加权副轴赤字（单位：秒）：即使中途被 200~300ms 截屏阻塞，后续拍也会自动偿还偏差保持净占空比恒定。
        self._acc_s: float = 0.0
        self._last_minor_on: bool = False
        self._started: bool = False

    @property
    def is_modulated(self) -> bool:
        """是否处于需要周期切换副轴的连续调制态（非纯正交/纯 45° 对角）。"""
        return 0.0 < self.duty < 1.0

    def reset(self) -> None:
        self._acc_s = 0.0
        self._last_minor_on = False
        self._started = False

    def tick(self, dt_s: float | None = None) -> tuple[float, float]:
        """推进一拍调制状态，返回可直接送入 `driver.move(fwd, right)` 的按键分量。

        传入 `dt_s`（距上一拍实际经过的秒数）时执行时间加权 ΔΣ 积分，彻底抵消截屏/调度抖动对平均航向的拉偏；
        省略 `dt_s` 时按标称 `TICK_SECONDS`（40 ms）推进。
        """
        if self.duty <= 0.0:
            self._last_minor_on = False
            self._started = True
            return self._major
        if self.duty >= 1.0:
            self._last_minor_on = True
            self._started = True
            return (self._major[0] + self._minor[0], self._major[1] + self._minor[1])
        h = self.TICK_SECONDS
        if self._started:
            step = h if dt_s is None else max(0.0, float(dt_s))
            self._acc_s += (self.duty - (1.0 if self._last_minor_on else 0.0)) * step
            self._acc_s = _clamp(self._acc_s, -0.40, 0.40)
        self._started = True
        want_minor = self._acc_s >= (0.5 - self.duty) * h - 1e-12
        self._last_minor_on = want_minor
        if want_minor:
            return (self._major[0] + self._minor[0], self._major[1] + self._minor[1])
        return self._major


class MotionModel:
    """tick 无关的累计位移运动学积分器（严格对齐 BPP `V2.Twin.MotionModel`）。"""

    DIRECTIONS: KeyMask = DIRECTIONS_MASK

    def __init__(self, profile: MotionProfile, meters_per_cell: float = 0.6) -> None:
        profile.validate()
        if not math.isfinite(meters_per_cell) or meters_per_cell <= 0.0:
            raise ValueError(f"meters_per_cell must be positive finite, got {meters_per_cell!r}")
        self.profile = profile
        self.scale = float(meters_per_cell)

    @staticmethod
    def heading(keys: KeyMask, camera_yaw_deg: float) -> float:
        """根据当前相机航向与 WASD 方向键计算世界正北行进航向。"""
        if (
            (keys & (KeyMask.W | KeyMask.S)) == (KeyMask.W | KeyMask.S)
            or (keys & (KeyMask.A | KeyMask.D)) == (KeyMask.A | KeyMask.D)
            or (keys & DIRECTIONS_MASK) == KeyMask.NONE
        ):
            raise ValueError(f"Invalid direction key mask: {keys!r}")
        x = 1 if (keys & KeyMask.D) else (-1 if (keys & KeyMask.A) else 0)
        y = 1 if (keys & KeyMask.S) else (-1 if (keys & KeyMask.W) else 0)
        return wrap_360(camera_yaw_deg + bearing_deg(float(x), float(y)))

    @staticmethod
    def rotate(state: TwinState, degrees: float) -> TwinState:
        """累加相机相对正北偏转角并同步刷新 `camera_yaw_deg`。"""
        offset = state.camera_offset_from_north_deg + degrees
        return replace(state, camera_offset_from_north_deg=offset, camera_yaw_deg=wrap_360(offset))

    def hold(
        self,
        state: TwinState,
        keys: KeyMask,
        seconds: float,
        mode: InputMode = InputMode.WORLD,
    ) -> TwinState:
        """从静止起完整按住 `keys` 持续 `seconds` 秒后松键停步。"""
        if mode != InputMode.WORLD:
            return state
        moved = self.integrate(state, keys, state.body_yaw_deg, 0.0, seconds)
        return replace(moved, speed_mps=0.0, active_keys=KeyMask.NONE)

    def integrate(
        self,
        state: TwinState,
        keys: KeyMask,
        initial_body_deg: float,
        start: float,
        end: float,
    ) -> TwinState:
        """在按住时间区间 `[start, end]`（秒）内通过累计位移差分积分，严格与 tick 切分无关。"""
        if not (start >= 0.0 and end >= start and math.isfinite(end)):
            raise ValueError(f"Invalid integration interval [{start}, {end}]")
        speed, error = self.profile.gait(keys)
        yaw = self.heading(keys, state.camera_yaw_deg)
        loss = MotionProfile.loss_seconds(keys, initial_body_deg, yaw)
        effective = max(0.0, end - loss) - max(0.0, start - loss)
        distance = effective * speed
        timing_term = speed * error.timing_seconds if (start == 0.0 and end > 0.0) else 0.0
        uncertainty = (
            effective * error.speed_mps
            + timing_term
            + distance * math.sin(math.radians(error.yaw_deg))
        )
        dx, dy = unit_vector(yaw)
        return replace(
            state,
            col=state.col + dx * distance / self.scale,
            row=state.row + dy * distance / self.scale,
            body_yaw_deg=yaw if end * 1000.0 >= MotionProfile.PULSE_MIN_MS else initial_body_deg,
            active_keys=keys,
            speed_mps=speed if end > loss else 0.0,
            estimated_drift_cells=state.estimated_drift_cells + uncertainty / self.scale,
        )

    @staticmethod
    def is_pulse_angle(change_deg: float) -> bool:
        """校验转角是否为已标定的 45° 量化脉冲角。"""
        return abs(change_deg - 45.0 * round(change_deg / 45.0)) <= MotionProfile.TURN_TOLERANCE_DEG

    def pulse(self, state: TwinState, yaw_deg: float, milliseconds: float) -> TwinState:
        """原地静止脉冲转向（`[40, 130]ms`），将任意连续初始身向对齐至合法 8 向相机相对航向并计入脉冲漂移。"""
        change = abs(wrap_180(yaw_deg - state.body_yaw_deg))
        if change <= MotionProfile.TURN_TOLERANCE_DEG:
            return state
        rel_target = abs(wrap_180(yaw_deg - state.camera_yaw_deg))
        if (
            not (MotionProfile.PULSE_MIN_MS <= milliseconds <= MotionProfile.PULSE_MAX_MS)
            or not (self.is_pulse_angle(rel_target) or self.is_pulse_angle(change))
        ):
            raise ValueError(f"Unverified stationary turn: change={change}, rel_target={rel_target}, ms={milliseconds}")
        return replace(
            state,
            body_yaw_deg=wrap_360(yaw_deg),
            speed_mps=0.0,
            estimated_drift_cells=state.estimated_drift_cells + self.profile.walking.pulse_cells,
        )

    def jump(
        self,
        state: TwinState,
        bearing: float,
        length_m: float,
        start: float,
        end: float,
    ) -> TwinState:
        """台阶跳跃水平位移积分：仅在 `[0.21, 0.54]s` 空中飞行窗内线性推进，落层由着陆证据确认。"""
        if not math.isfinite(length_m) or length_m <= 0.0 or not (start >= 0.0 and end >= start and math.isfinite(end)):
            raise ValueError(f"Invalid jump integration params: length_m={length_m}, [{start}, {end}]")

        flight_start = MotionProfile.JUMP_FLIGHT_START_S
        flight_span = MotionProfile.JUMP_FLIGHT_END_S - flight_start

        def _progress(t: float) -> float:
            return _clamp((t / self.profile.jump_seconds * 0.95 - flight_start) / flight_span, 0.0, 1.0)

        dx, dy = unit_vector(bearing)
        fraction = _progress(end) - _progress(start)
        return replace(
            state,
            col=state.col + dx * length_m * fraction / self.scale,
            row=state.row + dy * length_m * fraction / self.scale,
            speed_mps=0.0,
            body_yaw_deg=wrap_360(bearing),
            estimated_drift_cells=state.estimated_drift_cells + self.profile.walking.jump_cells * fraction,
        )


# --------------------------------------------------------------------------------------
# 8 邻域防切角拓扑构建器（Chebyshev 净空 + Step/DoubleStep + SHA-256 revision）
# --------------------------------------------------------------------------------------

_AXES_4: tuple[tuple[int, int], ...] = ((0, -1), (1, 0), (0, 1), (-1, 0))


def is_walkable_cell(cell: NavCell) -> bool:
    """判定单格是否为可通行地面/缓冲/支撑边缘（楼梯内部豁免 `Region.CLIFF`）。"""
    if cell.surface not in (Surface.CLEAR, Surface.BUFFER, Surface.SUPPORTED_EDGE):
        return False
    if cell.elevation_m is None or not math.isfinite(cell.elevation_m) or cell.step_seam:
        return False
    expected_unsafe = (cell.tags & Region.CLIFF) if cell.stair_only else Region.NONE
    return (cell.tags & _UNSAFE_REGIONS) == expected_unsafe


def _is_ordinary_cell(cell: NavCell) -> bool:
    return is_walkable_cell(cell) and not cell.stair_only and not cell.narrow


def _offset_cell(cell_id: CellId, dx: int, dy: int) -> CellId:
    return CellId(cell_id.col + dx, cell_id.row + dy, cell_id.layer)


def _sign(val: float) -> int:
    if val > 0.0:
        return 1
    if val < 0.0:
        return -1
    return 0


def compute_clearance_chebyshev(
    cells: Mapping[CellId, NavCell],
    meters_per_cell: float,
) -> dict[CellId, NavCell]:
    """基于 Chebyshev 8 邻接距离变换计算保守内切半宽 `clearance_m`。"""
    result: dict[CellId, NavCell] = {cid: replace(c, clearance_m=0.0) for cid, c in cells.items()}
    frontier: deque[CellId] = deque()

    def _neighbors_8(cid: CellId) -> Iterable[CellId]:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx != 0 or dy != 0:
                    yield CellId(cid.col + dx, cid.row + dy, cid.layer)

    for cid in sorted(result.keys(), key=lambda c: (c.row, c.col, c.layer)):
        cell = result[cid]
        if not is_walkable_cell(cell):
            continue
        all_walkable = all(
            (nb := result.get(p)) is not None and is_walkable_cell(nb)
            for p in _neighbors_8(cid)
        )
        if not all_walkable:
            result[cid] = replace(cell, clearance_m=meters_per_cell / 2.0)
            frontier.append(cid)

    while frontier:
        cur_id = frontier.popleft()
        cur_clearance = result[cur_id].clearance_m
        for nb_id in _neighbors_8(cur_id):
            nb = result.get(nb_id)
            if nb is None or nb.clearance_m > 0.0 or not is_walkable_cell(nb):
                continue
            result[nb_id] = replace(nb, clearance_m=cur_clearance + meters_per_cell)
            frontier.append(nb_id)

    return result


def _create_edge(
    a: NavCell,
    b: NavCell,
    kind: EdgeKind,
    spec: GridSpec,
    swept: list[NavCell],
    evidence_id: str,
) -> NavEdge:
    a_elev = a.elevation_m
    b_elev = b.elevation_m
    if a_elev is None or b_elev is None:
        raise ValueError(f"Edge endpoints require finite elevation: {a.id} -> {b.id}")
    dx = b.id.col - a.id.col
    dy = b.id.row - a.id.row
    clearance = min(a.clearance_m, b.clearance_m)
    for c in swept:
        if not c.step_seam:
            clearance = min(clearance, c.clearance_m)
    return NavEdge(
        src=a.id,
        dst=b.id,
        kind=kind,
        length_m=spec.meters_per_cell * grid_distance(float(dx), float(dy)),
        delta_m=b_elev - a_elev,
        bearing_deg=bearing_deg(float(dx), float(dy)),
        clearance_m=clearance,
        swept=tuple(c.id for c in swept),
        evidence_id=evidence_id,
    )


def try_special_edge(
    cells: Mapping[CellId, NavCell],
    spec: GridSpec,
    link: GridLink,
) -> NavEdge | None:
    """校验并构建实测特殊边（`Step` / `Stair` / `Ramp`），不合法返回 `None`。"""
    a = cells.get(link.src)
    b = cells.get(link.dst)
    if a is None or b is None or not is_walkable_cell(a) or not is_walkable_cell(b):
        return None
    a_elev = a.elevation_m
    b_elev = b.elevation_m
    if a_elev is None or b_elev is None:
        return None
    dx = b.id.col - a.id.col
    dy = b.id.row - a.id.row
    # 特殊边只允许沿正交四向。
    if (dx == 0) == (dy == 0):
        return None
    span = abs(dx + dy)
    delta = b_elev - a_elev
    layers = b.id.layer - a.id.layer
    swept: list[NavCell] = []

    def _seam(cid: CellId, other_layer: int) -> bool:
        c = cells.get(cid)
        if c is None:
            c = cells.get(CellId(cid.col, cid.row, other_layer))
        if c is None or not c.step_seam:
            return False
        swept.append(c)
        return True

    def _support(end: NavCell, sx: int, sy: int) -> bool:
        end_elev = end.elevation_m
        if end_elev is None:
            return False
        back = _offset_cell(end.id, sx, sy)

        def _level(p: CellId) -> bool:
            c = cells.get(p)
            if (
                c is None
                or not is_walkable_cell(c)
                or c.no_landing
                or c.stair_only
                or c.elevation_m is None
                or abs(c.elevation_m - end_elev) > 0.20 + 1e-9
            ):
                return False
            swept.append(c)
            return True

        def _strip(p: CellId) -> bool:
            c = cells.get(p)
            if (
                c is None
                or not c.step_seam
                or c.supports_terrace != end.id
                or c.elevation_m is None
                or abs(c.elevation_m - end_elev) > 0.31
            ):
                return False
            swept.append(c)
            return True

        if not end.narrow:
            return _level(back)

        # 单格窄高台必须具备左右侧支撑与干裙边，方可作为双跳中继高台。
        left = _offset_cell(end.id, sy, -sx)
        right = _offset_cell(end.id, -sy, sx)
        full_left = _level(left)
        full_right = _level(right)
        if (not full_left and not full_right) or (not full_left and not _strip(left)) or (not full_right and not _strip(right)):
            return False
        direction = _sign(delta) if end.id == b.id else -_sign(delta)
        next_layer = end.id.layer + direction
        apron = cells.get(back)
        if apron is None:
            apron = cells.get(CellId(back.col, back.row, next_layer))
        if apron is None or not apron.step_seam or apron.elevation_m is None:
            return False
        rise = apron.elevation_m - end_elev
        if rise < -0.31 or rise > 0.10 or apron.id.layer != end.id.layer:
            nxt_id = CellId(back.col + sx, back.row + sy, next_layer)
            landing = cells.get(nxt_id)
            if (
                not (0.0 <= rise * direction <= 0.62)
                or landing is None
                or not is_walkable_cell(landing)
                or landing.no_landing
                or landing.stair_only
                or landing.narrow
                or landing.elevation_m is None
                or abs((landing.elevation_m - end_elev) * direction - spec.level_meters) > max(0.15, 0.25 * spec.level_meters) + 1e-6
            ):
                return False
        swept.append(apron)
        return True

    step_tol = max(0.15, 0.25 * spec.level_meters) + 1e-6
    if link.kind == EdgeKind.STEP:
        if (
            span > 2
            or _sign(delta) != layers
            or abs(abs(delta) - spec.level_meters) > step_tol
            or a.no_landing
            or b.no_landing
            or a.stair_only
            or b.stair_only
        ):
            return None
        ux = _sign(float(dx))
        uy = _sign(float(dy))
        if span == 2 and not _seam(_offset_cell(a.id, ux, uy), b.id.layer):
            return None
        if not _support(a, -ux, -uy) or not _support(b, ux, uy):
            return None
    elif (
        span != 1
        or link.kind not in (EdgeKind.STAIR, EdgeKind.RAMP)
        or (link.kind == EdgeKind.RAMP and (layers != 0 or a.stair_only or b.stair_only or abs(delta) > 0.20))
        or abs(layers) > 1
        or abs(delta) > 0.62
        or (layers != 0 and _sign(delta) != layers)
        or a.narrow
        or b.narrow
    ):
        return None

    return _create_edge(a, b, link.kind, spec, swept, link.evidence_id)


def _validate_metadata(meta: MapMetadata) -> None:
    spec = meta.spec
    if (
        not meta.key.map_id.strip()
        or not meta.key.revision.strip()
        or spec.width <= 0
        or spec.height <= 0
        or not math.isfinite(spec.meters_per_cell)
        or spec.meters_per_cell <= 0.0
        or not math.isfinite(spec.level_meters)
        or spec.level_meters <= 0.0
        or spec.north_yaw_deg != 0.0
        or not math.isfinite(spec.meters_per_cell * max(spec.width, spec.height) * 2.0)
    ):
        raise ValueError("Invalid map metadata.")
    anchors = list(meta.landmarks)
    if meta.entrance is not None:
        anchors.append(meta.entrance)
    for anc in anchors:
        if (
            not anc.anchor_id.strip()
            or not _is_non_negative(anc.error_cells)
            or not _is_finite(anc.camera_yaw_deg)
            or not _is_finite(anc.body_yaw_deg)
        ):
            raise ValueError(f"Invalid anchor: {anc}")
        round_cell(anc.point, anc.layer, spec)


def _canonical_topology_payload(
    meta: MapMetadata,
    ordered_cells: tuple[NavCell, ...],
    ordered_links: tuple[GridLink, ...],
) -> bytes:
    def _opt_cell(cid: CellId | None) -> list[int] | None:
        return None if cid is None else [cid.col, cid.row, cid.layer]

    def _anchor(a: Anchor | None) -> dict[str, object] | None:
        if a is None:
            return None
        return {
            "id": a.anchor_id,
            "point": [a.point.col, a.point.row],
            "layer": a.layer,
            "camera_yaw_deg": a.camera_yaw_deg,
            "body_yaw_deg": a.body_yaw_deg,
            "error_cells": a.error_cells,
        }

    payload = {
        "metadata": {
            "map_id": meta.key.map_id,
            "spec": [
                meta.spec.width,
                meta.spec.height,
                meta.spec.meters_per_cell,
                meta.spec.level_meters,
                meta.spec.north_yaw_deg,
            ],
            "entrance": _anchor(meta.entrance),
            "landmarks": [_anchor(a) for a in meta.landmarks],
            "supports_map_ui": meta.supports_map_ui,
            "supports_rescue": meta.supports_rescue,
        },
        "cells": [
            [
                c.id.col,
                c.id.row,
                c.id.layer,
                c.elevation_m,
                int(c.tags),
                c.surface.value,
                round(c.clearance_m, 9),
                round(c.risk_seconds, 9),
                c.water_body_id,
                c.bank_layer,
                c.water_surface_m,
                c.step_seam,
                _opt_cell(c.supports_terrace),
                c.narrow,
                c.stair_only,
                c.no_landing,
                c.supported_perimeter,
            ]
            for c in ordered_cells
        ],
        "links": [
            [
                l.src.col,
                l.src.row,
                l.src.layer,
                l.dst.col,
                l.dst.row,
                l.dst.layer,
                l.kind.value,
                l.evidence_id,
            ]
            for l in ordered_links
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class NavTopology:
    """不可变导航拓扑快照（带稳定 SHA-256 `revision` 与 O(1) 格/边查询）。"""

    def __init__(
        self,
        metadata: MapMetadata,
        cells: Mapping[CellId, NavCell],
        ordered: tuple[NavCell, ...],
        edges: Mapping[CellId, tuple[NavEdge, ...]],
    ) -> None:
        self.metadata = metadata
        self._cells: dict[CellId, NavCell] = dict(cells)
        self.cells: tuple[NavCell, ...] = ordered
        self._edges: dict[CellId, tuple[NavEdge, ...]] = dict(edges)
        at_map: dict[tuple[int, int], list[NavCell]] = {}
        for cell in ordered:
            at_map.setdefault((cell.id.col, cell.id.row), []).append(cell)
        self._at: dict[tuple[int, int], tuple[NavCell, ...]] = {k: tuple(v) for k, v in at_map.items()}

    @property
    def revision(self) -> str:
        return self.metadata.key.revision

    def get(self, cell_id: CellId) -> NavCell | None:
        return self._cells.get(cell_id)

    def at(self, col: int, row: int) -> tuple[NavCell, ...]:
        return self._at.get((col, row), ())

    def edges_from(self, src: CellId) -> tuple[NavEdge, ...]:
        return self._edges.get(src, ())


def build_nav_topology(
    metadata: MapMetadata,
    cells: Iterable[NavCell],
    links: Iterable[GridLink] = (),
    *,
    compute_clearance: bool | Literal["auto"] = "auto",
) -> NavTopology:
    """构建 8 邻域防切角导航拓扑：计算保守内切净空、校验特殊边、生成平地边并签发 SHA-256 revision。"""
    _validate_metadata(metadata)
    spec = metadata.spec
    index: dict[CellId, NavCell] = {}
    has_explicit_clearance = False
    for c in cells:
        if (
            not (0 <= c.id.col < spec.width and 0 <= c.id.row < spec.height)
            or c.id in index
            or (int(c.tags) & ~_VALID_REGION_MASK) != 0
            or not _is_finite(c.elevation_m)
            or not _is_finite(c.water_surface_m)
            or not _is_non_negative(c.clearance_m)
            or not _is_non_negative(c.risk_seconds)
            or (c.surface == Surface.BUFFER and c.risk_seconds <= 0.0)
            or (c.step_seam and (c.surface != Surface.BLOCKED or c.elevation_m is None or (c.tags & _UNSAFE_REGIONS) != 0))
            or (c.supports_terrace is not None and not c.step_seam)
            or (c.surface in (Surface.CLEAR, Surface.BUFFER, Surface.SUPPORTED_EDGE) and not is_walkable_cell(c))
        ):
            raise ValueError(f"Invalid or duplicate cell {c.id}")
        if c.clearance_m > 0.0:
            has_explicit_clearance = True
        index[c.id] = c
    if not index:
        raise ValueError("Empty grid.")

    should_compute_clearance = (compute_clearance is True) or (compute_clearance == "auto" and not has_explicit_clearance)
    if should_compute_clearance:
        index = compute_clearance_chebyshev(index, spec.meters_per_cell)

    annotations = tuple(
        sorted(
            links,
            key=lambda l: (l.src.row, l.src.col, l.src.layer, l.dst.row, l.dst.col, l.dst.layer),
        )
    )
    directed: set[tuple[CellId, CellId]] = set()
    edges_mut: dict[CellId, list[NavEdge]] = {}

    def _add_edge(edge: NavEdge) -> None:
        edges_mut.setdefault(edge.src, []).append(edge)

    for link in annotations:
        if not link.evidence_id.strip() or (link.src, link.dst) in directed:
            raise ValueError(f"Invalid or duplicate link {link}")
        edge = try_special_edge(index, spec, link)
        if edge is None:
            raise ValueError(f"Invalid connection {link}")
        directed.add((link.src, link.dst))
        _add_edge(edge)

    def _ground_ok(a: NavCell | None, b: NavCell | None) -> bool:
        if a is None or b is None or not _is_ordinary_cell(a) or not _is_ordinary_cell(b):
            return False
        if a.id.layer != b.id.layer:
            return False
        if a.elevation_m is None or b.elevation_m is None:
            return False
        if abs(a.elevation_m - b.elevation_m) > 0.20 + 1e-9:
            return False
        return (a.id, b.id) not in directed and (b.id, a.id) not in directed

    ordered = tuple(sorted(index.values(), key=lambda c: (c.id.row, c.id.col, c.id.layer)))
    for a in ordered:
        if not _is_ordinary_cell(a):
            continue
        for dx, dy in _AXES_4:
            b = index.get(_offset_cell(a.id, dx, dy))
            if b is not None and _ground_ok(a, b):
                _add_edge(_create_edge(a, b, EdgeKind.GROUND, spec, [], "ground"))
            side = index.get(_offset_cell(a.id, -dy, dx))
            diag = index.get(_offset_cell(a.id, dx - dy, dy + dx))
            # 防切角不变量：对角移动必须两端及双侧邻格全为平地且两两高差 <= 0.20m。
            if (
                b is not None
                and side is not None
                and diag is not None
                and _ground_ok(a, diag)
                and _ground_ok(a, b)
                and _ground_ok(a, side)
                and _ground_ok(side, diag)
                and _ground_ok(b, diag)
            ):
                _add_edge(_create_edge(a, diag, EdgeKind.GROUND, spec, [b, side], "diagonal"))

    digest = hashlib.sha256(_canonical_topology_payload(metadata, ordered, annotations)).hexdigest().upper()
    final_meta = replace(metadata, key=replace(metadata.key, revision=digest))
    frozen_edges = {k: tuple(v) for k, v in edges_mut.items()}
    return NavTopology(final_meta, index, ordered, frozen_edges)


# --------------------------------------------------------------------------------------
# 多标签 Pareto 时间代价 A* 与路径编译器
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutePolicy:
    """寻路策略、普适离障缓冲与防作弊门控配置。"""

    allow_diagonal: bool = True
    mode: TravelMode = TravelMode.WALK
    forbidden: frozenset[CellId] = frozenset()
    extra_seconds: Mapping[CellId, float] = field(default_factory=dict)
    anchor_distance_m: float | None = None
    checkpoint_density: str | None = None
    preserve_drift_until_fix: bool = False
    allow_map_fix_in_view: bool = True
    keep_view_on_step: bool = False
    turn_penalty_seconds: float = 0.0
    open_shore: frozenset[CellId] = frozenset()
    # 普适离障舒适净空（米）与单位路程贴障惩罚（秒/米）：引导 A* 远离障碍边缘走开阔中线，杜绝主动贴边滑行。
    # 设为 0.0 可显式关闭额外静缓冲（仅保留动态漂移净空赤字惩罚）。
    preferred_clearance_m: float = 0.90
    obstacle_buffer_penalty_s_per_m: float = 2.8
    # 步行模式下优先采用全 8 向标定直转（不强插 70ms 预转向脉冲，规避 90° 收步延迟与 45° 脉冲滑步）。
    direct_walk_turns: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_seconds", dict(self.extra_seconds))

    def resolved_anchor_policy(self, default_anchor_m: float) -> tuple[float, bool]:
        """解析生效的 `(长途锚定距离米数, 是否允许周期性长途开图)`。"""
        if self.checkpoint_density is not None:
            from .models import checkpoint_density_spec

            spec = checkpoint_density_spec(self.checkpoint_density)
            dist_m = float(self.anchor_distance_m) if self.anchor_distance_m is not None else float(spec.anchor_distance_m)
            return (dist_m, not bool(spec.zero_periodic_reprobe))
        if self.anchor_distance_m is not None:
            return (float(self.anchor_distance_m), True)
        return (float(default_anchor_m), True)


@dataclass(frozen=True)
class NavGoal:
    """单个导航目标及到点容差与终态朝向要求。"""

    cell: CellId
    tolerance_cells: float = 0.5
    key_target: bool = False
    facing_deg: float | None = None
    travel_policy: RoutePolicy | None = None
    allow_perimeter_stop: bool = False


@dataclass(frozen=True)
class RouteRequest:
    """完整多目标路径预演请求。"""

    start: TwinFrame
    goals: tuple[NavGoal, ...]
    policy: RoutePolicy
    profile_id: str = "CN-0.2"
    distance_since_fix_m: float = 0.0


@dataclass(frozen=True)
class Traversal:
    """A* 单步转移（单边或经窄高台的双跳边对）。"""

    edges: tuple[NavEdge, ...]
    continuous: bool
    turn_deg: float
    pulse_ms: float
    seconds: float
    cost: float
    drift: float


@dataclass(frozen=True)
class RouteSegment:
    """编译后的可执行动作段。"""

    kind: SegmentKind
    edges: tuple[NavEdge, ...]
    keys: KeyMask
    turn_deg: float
    turn_pair_id: int | None
    hold_ms: float
    expected_seconds: float
    drift_after_cells: float
    can_anchor_after: bool
    expected_end: TwinState
    pre_turn_ms: float = 0.0
    elapsed_seconds: float = 0.0
    cost_seconds: float = 0.0


@dataclass(frozen=True)
class TracePoint:
    """预演轨迹采样点。"""

    segment: int
    seconds: float
    pose: TwinState
    can_anchor_after: bool


@dataclass(frozen=True)
class PlannedFix:
    """路径预演中排程的开图锚定点。"""

    segment: int
    reason: FixReason
    uses_map: bool


@dataclass(frozen=True)
class RoutePlan:
    """完整路径预演输出（段列表、轨迹、计划锚点与总代价）。"""

    map_key: MapKey
    overlay_version: int
    start_seq: int
    profile_id: str
    segments: tuple[RouteSegment, ...]
    goal_end_indices: tuple[int, ...]
    total_seconds: float
    distance_since_fix_m: float = 0.0
    trajectory: tuple[TracePoint, ...] = ()
    anchors: tuple[PlannedFix, ...] = ()
    calibrated: bool = False
    cost_seconds: float = 0.0


def view_direction_keys(bearing: float, camera_yaw_deg: float) -> KeyMask:
    """由世界方位角与当前相机偏航计算 8 向 WASD 键位（不重复旋转已有相机系键位）。"""
    sector = wrap_360(bearing - camera_yaw_deg) / 45.0
    nearest = round(sector)
    if abs(sector - nearest) * 45.0 > MotionProfile.TURN_TOLERANCE_DEG:
        raise NavPlanError("UnalignedDirection", CellId(0, 0, 0), f"bearing={bearing}")
    table: tuple[KeyMask, ...] = (
        KeyMask.W,
        KeyMask.W | KeyMask.D,
        KeyMask.D,
        KeyMask.S | KeyMask.D,
        KeyMask.S,
        KeyMask.S | KeyMask.A,
        KeyMask.A,
        KeyMask.W | KeyMask.A,
    )
    return table[nearest % 8]


def segment_keys_for_camera(segment: RouteSegment, camera_yaw_deg: float) -> KeyMask:
    """按给定相机航向重新解析路径段的 WASD 方向键。"""
    if segment.kind == SegmentKind.FACE:
        bearing = segment.expected_end.body_yaw_deg
    elif segment.edges:
        bearing = segment.edges[0].bearing_deg
    else:
        return segment.keys
    return (segment.keys & ~DIRECTIONS_MASK) | view_direction_keys(bearing, camera_yaw_deg)


@dataclass(frozen=True)
class _SearchState:
    cell_id: CellId
    heading_deg: float
    camera_deg: float
    stopped: bool
    stair: bool


@dataclass
class _SearchLabel:
    state: _SearchState
    cost: float
    drift: float
    distance_m: float
    turns: int
    jumps: int
    clearance: float
    parent: _SearchLabel | None
    move: Traversal | None


class TimeCostSearch:
    """多标签 Pareto 时间代价 A*（每状态最多保留 4 个非支配 `(cost_s, drift_cells)` 标签）。"""

    MAX_LABELS_PER_STATE: int = 4

    def __init__(
        self,
        grid: NavTopology,
        overlay: ObstacleView,
        policy: RoutePolicy,
        model: MotionModel,
    ) -> None:
        self.grid = grid
        self.overlay = overlay
        self.policy = policy
        self.model = model
        self._profile = model.profile
        if policy.mode == TravelMode.SLOW:
            self._gait = KeyMask.CTRL
        elif policy.mode == TravelMode.SPRINT:
            self._gait = KeyMask.SHIFT
        elif policy.mode == TravelMode.WALK:
            self._gait = KeyMask.NONE
        else:
            raise ValueError(f"Unsupported travel mode: {policy.mode!r}")

    def for_policy(self, next_policy: RoutePolicy) -> TimeCostSearch:
        if next_policy == self.policy:
            return self
        return TimeCostSearch(self.grid, self.overlay, next_policy, self.model)

    @staticmethod
    def changed(a_deg: float, b_deg: float) -> bool:
        return abs(wrap_180(a_deg - b_deg)) > 1e-6

    def _blocked(self, cell_id: CellId) -> bool:
        return cell_id in self.policy.forbidden or cell_id in self.overlay.blocked

    def _can_stop(self, cell_id: CellId) -> bool:
        if self._blocked(cell_id):
            return False
        cell = self.grid.get(cell_id)
        return cell is not None and is_walkable_cell(cell) and not cell.stair_only and not cell.narrow

    def _hard_required(self) -> float:
        return self._profile.radius_m + self._profile.stop_margin_m

    def _required(self, drift_cells: float) -> float:
        return self._hard_required() + drift_cells * self.model.scale

    def _can_depart(self, edge: NavEdge, drift: float, initial_drift: float) -> bool:
        """起步格已被观测支撑：允许仅对起步初始位置误差减免，但绝不放宽新运动误差或其他格净空。"""
        if initial_drift <= 0.0 or edge.kind != EdgeKind.GROUND:
            return False
        start_cell = self.grid.get(edge.src)
        end_cell = self.grid.get(edge.dst)
        if (
            start_cell is None
            or end_cell is None
            or edge.clearance_m != start_cell.clearance_m
            or start_cell.clearance_m < self._required(drift - initial_drift)
            or end_cell.clearance_m < self._required(drift)
        ):
            return False
        for sid in edge.swept:
            side = self.grid.get(sid)
            if side is None or side.clearance_m < self._required(drift):
                return False
        return True

    def allowed(self, edge: NavEdge, drift: float, initial_drift: float = 0.0) -> bool:
        """校验单条边在当前动态障碍与硬净空约束下是否允许通行。"""
        if (
            (edge.kind == EdgeKind.STEP and (edge.src, edge.dst) in self.overlay.blocked_steps)
            or self._blocked(edge.src)
            or self._blocked(edge.dst)
            or (edge.clearance_m < self._hard_required() and not self._can_depart(edge, drift, initial_drift))
        ):
            return False
        a = self.grid.get(edge.src)
        b = self.grid.get(edge.dst)
        if a is None or b is None or not is_walkable_cell(a) or not is_walkable_cell(b):
            return False
        if not self.policy.allow_diagonal and edge.src.col != edge.dst.col and edge.src.row != edge.dst.row:
            return False
        for sid in edge.swept:
            if self._blocked(sid):
                return False
            c = self.grid.get(sid)
            if c is None or not (is_walkable_cell(c) or (edge.kind == EdgeKind.STEP and c.step_seam)):
                return False
        return True

    def risk(self, edge: NavEdge, drift: float) -> float:
        """计算地形软风险、障碍远离距离场惩罚、动态净空赤字惩罚与对角微惩罚（秒）。"""
        cell = self.grid.get(edge.dst)
        cell_risk = cell.risk_seconds if cell is not None else 0.0
        contact_risk = self.overlay.risk_seconds.get(edge.dst, 0.0)
        for sid in edge.swept:
            s_risk = self.overlay.risk_seconds.get(sid, 0.0)
            if s_risk > contact_risk:
                contact_risk = s_risk
        total = cell_risk + contact_risk + self.policy.extra_seconds.get(edge.dst, 0.0)
        hard_req = self._hard_required()
        deficit = self._required(drift) - edge.clearance_m
        on_open_shore = (
            edge.src in self.policy.open_shore
            and edge.dst in self.policy.open_shore
            and all(sid in self.policy.open_shore for sid in edge.swept)
        )
        if not on_open_shore and edge.clearance_m >= hard_req:
            # 普适离障软缓冲：净空低于舒适阈值 preferred_clearance_m 时按归一化不足量施加超线性惩罚，
            # 使 A* 在有宽阔绕行空间时远离墙面/障碍边缘，而在必经窄通道中仍沿中线安全可达。
            pref_clr = float(self.policy.preferred_clearance_m)
            wall_pen = float(self.policy.obstacle_buffer_penalty_s_per_m)
            if pref_clr > hard_req + 1e-6 and wall_pen > 0.0 and edge.clearance_m < pref_clr:
                ratio = max(0.0, (pref_clr - edge.clearance_m) / (pref_clr - hard_req))
                total += edge.length_m * wall_pen * (0.35 * ratio + 0.65 * ratio * ratio)
            if deficit > 0.0:
                total += 4.0 * min(deficit, 0.5)
        if edge.src.col != edge.dst.col and edge.src.row != edge.dst.row:
            total += self._profile.diagonal_penalty_seconds
        return total

    @staticmethod
    def _dominates(a: _SearchLabel, b: _SearchLabel, ignore_drift: bool) -> bool:
        if not (ignore_drift or a.drift <= b.drift + 0.05):
            return False
        if a.cost < b.cost:
            return True
        return (
            a.cost == b.cost
            and a.clearance >= b.clearance
            and a.turns <= b.turns
            and a.jumps <= b.jumps
        )

    def find(
        self,
        pose: TwinState,
        goal: NavGoal,
        *,
        dijkstra: bool = False,
        distance_m: float = 0.0,
        initial_leg: bool = False,
    ) -> tuple[Traversal, ...]:
        """搜索从 `pose` 到 `goal` 的最优时间代价转移序列。"""
        try:
            start = round_cell(GridPoint(pose.col, pose.row), pose.layer, self.grid.metadata.spec)
        except ValueError as exc:
            raise NavPlanError(
                "UnsafeEndpoint",
                goal.cell,
                f"start=({pose.col:.2f},{pose.row:.2f},{pose.layer})",
            ) from exc
        if not self._can_stop(start) or not self._can_stop(goal.cell):
            raise NavPlanError("UnsafeEndpoint", goal.cell, f"start={start}")

        speed, error = self._profile.gait(self._gait)
        # 可采纳速度上界：单次台阶跳最多跨 2 格且至少耗时 `jump_seconds`。
        upper_speed = max(speed, 2.0 * self.model.scale / self._profile.jump_seconds)

        # 优先队列键：(cost + h, -clearance, turns, jumps, order)
        queue: list[tuple[float, float, int, int, int, _SearchLabel]] = []
        labels: dict[_SearchState, list[_SearchLabel]] = {}
        order = 0
        best: _SearchLabel | None = None
        best_cost = math.inf

        def _push(nxt: _SearchLabel) -> None:
            nonlocal order
            frontier = labels.setdefault(nxt.state, [])
            ignore_drift = self.policy.preserve_drift_until_fix
            if any(self._dominates(existing, nxt, ignore_drift) for existing in frontier):
                return
            frontier[:] = [existing for existing in frontier if not self._dominates(nxt, existing, ignore_drift)]
            if len(frontier) >= self.MAX_LABELS_PER_STATE:
                worst_idx = 0
                for idx in range(1, len(frontier)):
                    if frontier[idx].cost > frontier[worst_idx].cost:
                        worst_idx = idx
                if nxt.cost >= frontier[worst_idx].cost and any(l.drift <= nxt.drift + 0.1 for l in frontier):
                    return
                frontier.pop(worst_idx)
            frontier.append(nxt)
            cid = nxt.state.cell_id
            h = (
                0.0
                if dijkstra
                else grid_distance(float(goal.cell.col - cid.col), float(goal.cell.row - cid.row))
                * self.model.scale
                / upper_speed
            )
            heapq.heappush(queue, (nxt.cost + h, -nxt.clearance, nxt.turns, nxt.jumps, order, nxt))
            order += 1

        anchor_limit_m, allow_periodic_anchor = self.policy.resolved_anchor_policy(self._profile.anchor_meters)

        def _relax(node: _SearchLabel, edge: NavEdge, second: NavEdge | None) -> None:
            st = node.state
            is_jump = edge.kind == EdgeKind.STEP
            is_stair = edge.kind == EdgeKind.STAIR
            is_turn = self.changed(st.heading_deg, edge.bearing_deg)
            continuous = (not st.stopped) and (not is_jump) and (not is_turn) and (st.stair == is_stair)
            use_direct_walk = (
                not is_jump
                and self._gait == KeyMask.NONE
                and bool(self.policy.direct_walk_turns)
                and MotionProfile.is_direct_walk_turn(st.heading_deg, edge.bearing_deg)
            )
            need_pulse = is_turn and not use_direct_walk
            pulse = self._profile.pulse_ms if need_pulse else 0.0
            forward_jump = (
                not self.policy.keep_view_on_step
                and abs(wrap_180(st.camera_deg)) <= MotionProfile.TURN_TOLERANCE_DEG
            )
            camera_turn = wrap_180(edge.bearing_deg - st.camera_deg) if (is_jump and forward_jump) else 0.0
            drift = node.drift + (self._profile.walking.pulse_cells if need_pulse else 0.0)
            if is_jump:
                step_count = 1 if second is None else 2
                seconds = self._profile.jump_duration(step_count, edge.delta_m > 0.0) + 2.0 * self._profile.camera_seconds(camera_turn)
                drift += self._profile.walking.jump_cells * step_count
            else:
                from_heading = edge.bearing_deg if need_pulse else st.heading_deg
                loss = 0.0 if continuous else MotionProfile.loss_seconds(self._gait, from_heading, edge.bearing_deg)
                seconds = edge.length_m / speed + loss
                drift += (
                    (edge.length_m / speed) * error.speed_mps
                    + (0.0 if continuous else speed * error.timing_seconds)
                    + edge.length_m * math.sin(math.radians(error.yaw_deg))
                ) / self.model.scale
            seconds += pulse / 1000.0
            width = min(edge.clearance_m, second.clearance_m if second is not None else math.inf)
            last_edge = second if second is not None else edge
            restart_penalty = self.policy.turn_penalty_seconds if (not is_jump and not continuous) else 0.0
            step_cost = seconds + restart_penalty + self.risk(edge, drift) + (0.0 if second is None else self.risk(second, drift))
            if not math.isfinite(step_cost + node.cost):
                return
            edges_tuple = (edge,) if second is None else (edge, second)
            move = Traversal(
                edges=edges_tuple,
                continuous=continuous,
                turn_deg=camera_turn,
                pulse_ms=pulse,
                seconds=seconds,
                cost=step_cost,
                drift=drift,
            )
            next_dist = node.distance_m + edge.length_m + (second.length_m if second is not None else 0.0)
            should_anchor = (
                (allow_periodic_anchor and next_dist >= anchor_limit_m)
                or (self.policy.anchor_distance_m is not None and (is_jump or is_stair))
            ) and self._can_stop(last_edge.dst)
            next_drift = 0.0 if (should_anchor and not self.policy.preserve_drift_until_fix) else drift
            next_state = _SearchState(
                cell_id=last_edge.dst,
                heading_deg=_norm_angle_key(edge.bearing_deg),
                camera_deg=st.camera_deg,
                stopped=is_jump or should_anchor,
                stair=is_stair,
            )
            _push(
                _SearchLabel(
                    state=next_state,
                    cost=node.cost + step_cost,
                    drift=next_drift,
                    distance_m=0.0 if should_anchor else next_dist,
                    turns=node.turns + (1 if is_turn else 0),
                    jumps=node.jumps + (len(edges_tuple) if is_jump else 0),
                    clearance=min(width, node.clearance),
                    parent=node,
                    move=move,
                )
            )

        init_state = _SearchState(
            cell_id=start,
            heading_deg=_norm_angle_key(pose.body_yaw_deg),
            camera_deg=_norm_angle_key(pose.camera_yaw_deg),
            stopped=True,
            stair=False,
        )
        _push(
            _SearchLabel(
                state=init_state,
                cost=0.0,
                drift=pose.estimated_drift_cells,
                distance_m=distance_m,
                turns=0,
                jumps=0,
                clearance=math.inf,
                parent=None,
                move=None,
            )
        )

        while queue:
            f_cost, _, _, _, _, node = heapq.heappop(queue)
            if f_cost > best_cost + 1e-10:
                break
            frontier_list = labels.get(node.state)
            if frontier_list is None or not any(l is node for l in frontier_list):
                continue
            if node.state.cell_id == goal.cell:
                facing_extra = (
                    self._profile.pulse_ms / 1000.0
                    if (goal.facing_deg is not None and self.changed(node.state.heading_deg, goal.facing_deg))
                    else 0.0
                )
                total = node.cost + facing_extra
                if total < best_cost:
                    best_cost = total
                    best = node
                continue
            for edge in self.grid.edges_from(node.state.cell_id):
                dep_drift = pose.estimated_drift_cells if (initial_leg and node.parent is None) else 0.0
                if not self.allowed(edge, node.drift, dep_drift):
                    continue
                if edge.kind == EdgeKind.STEP:
                    mid = self.grid.get(edge.dst)
                    if mid is not None and mid.narrow:
                        for second in self.grid.edges_from(edge.dst):
                            if (
                                second.kind == EdgeKind.STEP
                                and abs(wrap_180(second.bearing_deg - edge.bearing_deg)) <= 1e-6
                                and _sign(second.delta_m) == _sign(edge.delta_m)
                                and self._can_stop(second.dst)
                                and self.allowed(second, node.drift)
                            ):
                                _relax(node, edge, second)
                        continue
                _relax(node, edge, None)

        if best is None:
            raise NavPlanError("NoPath", goal.cell, f"from={start}, overlay={self.overlay.version}")

        rev_moves: list[Traversal] = []
        cur: _SearchLabel | None = best
        while cur is not None and cur.move is not None:
            rev_moves.append(cur.move)
            cur = cur.parent
        rev_moves.reverse()
        return tuple(rev_moves)


# --------------------------------------------------------------------------------------
# 开图锚定策略（AnchorPolicy）与路径编译器（SegmentCompiler）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorPermit:
    """单次经门控批准的开图/锚定凭证。"""

    permit_id: int
    reason: FixReason
    uses_map: bool


class AnchorPolicy:
    """单会话开图锚定门控：优先级 `START < LONG_DISTANCE < KEY_TARGET < RECOVERY`，动作期抑制开图。"""

    def __init__(
        self,
        uses_map: bool,
        threshold_meters: float = 25.0,
        anchored: bool = False,
        *,
        allow_periodic_long_distance: bool = True,
    ) -> None:
        if not math.isfinite(threshold_meters) or threshold_meters <= 0.0:
            raise ValueError(f"threshold_meters must be positive finite, got {threshold_meters!r}")
        self._threshold = float(threshold_meters)
        self._allow_periodic = bool(allow_periodic_long_distance)
        self._uses_map = bool(uses_map)
        self._targets: set[CellId] = set()
        self._pending_targets: set[CellId] = set()
        self._pending: FixReason | None = None
        self._active: AnchorPermit | None = None
        self._issued: int = 0
        self._opened: bool = False
        self.map_opens: int = 0
        self.failures: int = 0
        self.anchored: bool = bool(anchored)
        self.distance_m: float = 0.0

    @property
    def threshold_meters(self) -> float:
        return self._threshold

    @property
    def allow_periodic_long_distance(self) -> bool:
        return self._allow_periodic

    def set_threshold(
        self,
        threshold_meters: float,
        *,
        allow_periodic_long_distance: bool | None = None,
    ) -> None:
        """动态切换当前目标段的长途锚定距离阈值与周期开图开关。"""
        if not math.isfinite(threshold_meters) or threshold_meters <= 0.0:
            raise ValueError(f"threshold_meters must be positive finite, got {threshold_meters!r}")
        self._threshold = float(threshold_meters)
        if allow_periodic_long_distance is not None:
            self._allow_periodic = bool(allow_periodic_long_distance)
        if self._allow_periodic and self.distance_m >= self._threshold:
            self._queue(FixReason.LONG_DISTANCE)

    @property
    def fix_pending(self) -> bool:
        return self._pending is not None

    @property
    def pending_reason(self) -> FixReason | None:
        return self._pending

    def _queue(self, reason: FixReason) -> None:
        if self._pending is None or reason > self._pending:
            self._pending = reason

    def queue_layer_change(self) -> None:
        """跨层着陆即使被窄台或相机事务暂时抑制，也须排队高优先级恢复锚定。"""
        self._queue(FixReason.RECOVERY)

    def evaluate(
        self,
        traveled_m: float,
        safe_stop: bool,
        suppressed: Suppression = Suppression.NONE,
        key_target: CellId | None = None,
        confirmed_fault: bool = False,
        north_and_pitch_ready: bool = True,
    ) -> AnchorPermit | None:
        """推进里程并评估当前是否应签发锚定凭证。"""
        if not _is_non_negative(traveled_m):
            raise ValueError(f"traveled_m must be non-negative finite, got {traveled_m!r}")
        if self._active is not None:
            raise RuntimeError("Anchor permit already outstanding.")
        self.distance_m += traveled_m
        if self._allow_periodic and self.distance_m >= self._threshold:
            self._queue(FixReason.LONG_DISTANCE)
        if key_target is not None and key_target not in self._targets:
            self._pending_targets.add(key_target)
            self._queue(FixReason.KEY_TARGET)
        if confirmed_fault:
            self._queue(FixReason.RECOVERY)
        if not safe_stop or not north_and_pitch_ready or suppressed != Suppression.NONE:
            return None
        if self.anchored and self._pending is None:
            return None
        self._opened = False
        self._issued += 1
        reason = self._pending if (self.anchored and self._pending is not None) else FixReason.START
        self._active = AnchorPermit(permit_id=self._issued, reason=reason, uses_map=self._uses_map)
        return self._active

    def _check(self, permit: AnchorPermit) -> None:
        if self._active is None or permit is not self._active:
            raise RuntimeError("Expired or unknown anchor permit.")

    def map_opened(self, permit: AnchorPermit) -> None:
        """登记一次真实开图行为（同一凭证最多开图一次）。"""
        self._check(permit)
        if not self._uses_map or self._opened:
            raise RuntimeError("Map open not authorized.")
        self._opened = True
        self.map_opens += 1

    def complete(self, permit: AnchorPermit, accepted: bool) -> None:
        """结束当前锚定事务；接受则重置里程与待处理原因，拒绝则累加失败计数。"""
        self._check(permit)
        self._active = None
        if not accepted:
            self.failures += 1
            return
        self.distance_m = 0.0
        self.anchored = True
        self._targets.update(self._pending_targets)
        self._pending_targets.clear()
        self._pending = None


class SegmentCompiler:
    """将 A* 转移序列编译为合并直行段、静止脉冲转向与成对相机台阶事务的 `RoutePlan`。"""

    def __init__(
        self,
        grid: NavTopology,
        model: MotionModel,
        search: TimeCostSearch,
        request: RouteRequest,
    ) -> None:
        self._grid = grid
        self._model = model
        self._profile = model.profile
        self._search = search
        self._gait = KeyMask.NONE
        self._pose = request.start.state
        self._elapsed = 0.0
        self._pair = 0
        self._calibrated = True
        self._segments: list[RouteSegment] = []
        self._trace: list[TracePoint] = []
        self._fixes: list[PlannedFix] = []
        self._ends: list[int] = []
        first_policy = (
            request.goals[0].travel_policy
            if (request.goals and request.goals[0].travel_policy is not None)
            else request.policy
        )
        init_anchor_m, init_periodic = first_policy.resolved_anchor_policy(self._profile.anchor_meters)
        self._anchors = AnchorPolicy(
            grid.metadata.supports_map_ui,
            init_anchor_m,
            allow_periodic_long_distance=init_periodic,
        )
        self._trace.append(TracePoint(-1, 0.0, self._pose, True))
        self._schedule(0.0, True)
        if (
            first_policy.anchor_distance_m is not None
            or request.policy.anchor_distance_m is not None
            or first_policy.checkpoint_density is not None
            or request.policy.checkpoint_density is not None
        ):
            self._anchors.evaluate(request.distance_since_fix_m, False)

    def compile(self, request: RouteRequest) -> RoutePlan:
        """顺序规划并编译全部目标，产出完整 `RoutePlan`。"""
        for goal in request.goals:
            policy = goal.travel_policy if goal.travel_policy is not None else request.policy
            eff_anchor_m, eff_periodic = policy.resolved_anchor_policy(self._profile.anchor_meters)
            self._anchors.set_threshold(eff_anchor_m, allow_periodic_long_distance=eff_periodic)
            self._search = self._search.for_policy(policy)
            if policy.mode == TravelMode.SPRINT:
                self._gait = KeyMask.SHIFT
            elif policy.mode == TravelMode.SLOW:
                self._gait = KeyMask.CTRL
            else:
                self._gait = KeyMask.NONE
            self._calibrated = self._calibrated and self._profile.gait(self._gait)[1].calibrated
            path = self._search.find(
                self._pose,
                goal,
                distance_m=self._anchors.distance_m,
                initial_leg=len(self._ends) == 0,
            )
            idx = 0
            while idx < len(path):
                move = path[idx]
                first = move.edges[0]
                start_i = idx
                idx += 1
                if first.kind == EdgeKind.STEP:
                    next_move = path[idx] if idx < len(path) else None
                    self._compile_step(move, next_move=next_move, goal_cell=goal.cell)
                else:
                    while idx < len(path) and path[idx].continuous:
                        idx += 1
                    self._compile_ground(path[start_i:idx])
                if policy.anchor_distance_m is not None and first.kind in (EdgeKind.STEP, EdgeKind.STAIR):
                    self._anchors.queue_layer_change()
                if idx < len(path):
                    self._schedule(0.0, self._segments[-1].can_anchor_after)

            # 若整条路径仅含单一方向（如纯 45° 对角段）导致起点正交亚格残差仍略超 tolerance_cells（<=0.85 格），
            # 自动追加一段极短的主轴正交微调，保证任意连续 2D 起点都能严格落入目标容差圆内。
            err = grid_distance(self._pose.col - goal.cell.col, self._pose.row - goal.cell.row)
            if self._pose.layer == goal.cell.layer and goal.tolerance_cells + 1e-8 < err <= 0.85:
                self._compile_subcell_settle(goal, policy)
                err = grid_distance(self._pose.col - goal.cell.col, self._pose.row - goal.cell.row)

            if goal.facing_deg is not None and TimeCostSearch.changed(self._pose.body_yaw_deg, goal.facing_deg):
                keys = self._keys(goal.facing_deg)
                self._face(goal.facing_deg)
                self._add(
                    SegmentKind.FACE,
                    (),
                    keys,
                    0.0,
                    None,
                    self._profile.pulse_ms,
                    self._profile.pulse_ms / 1000.0,
                    0.0,
                    False,
                )
            err = grid_distance(self._pose.col - goal.cell.col, self._pose.row - goal.cell.row)
            if self._pose.layer != goal.cell.layer or err > goal.tolerance_cells + 1e-8:
                raise NavPlanError("ArrivalTolerance", goal.cell, f"error={err}")
            self._schedule(0.0, True, key=goal.cell if goal.key_target else None)
            self._ends.append(len(self._segments) - 1)

        return RoutePlan(
            map_key=self._grid.metadata.key,
            overlay_version=request.start.overlay_version,
            start_seq=request.start.seq,
            profile_id=request.profile_id,
            segments=tuple(self._segments),
            goal_end_indices=tuple(self._ends),
            total_seconds=self._elapsed,
            distance_since_fix_m=self._anchors.distance_m,
            trajectory=tuple(self._trace),
            anchors=tuple(self._fixes),
            calibrated=self._calibrated,
            cost_seconds=sum(seg.cost_seconds for seg in self._segments),
        )

    def _compile_ground(self, moves: tuple[Traversal, ...]) -> None:
        edges = tuple(m.edges[0] for m in moves)
        first = edges[0]
        keys = self._keys(first.bearing_deg) | self._gait
        if first.kind == EdgeKind.STAIR:
            kind = SegmentKind.STAIR
        elif first.src.col == first.dst.col or first.src.row == first.dst.row:
            kind = SegmentKind.AXIS
        else:
            kind = SegmentKind.DIAGONAL45
        pre = moves[0].pulse_ms
        if pre > 0.0:
            self._face(first.bearing_deg)
        initial_body = self._pose.body_yaw_deg
        loss = MotionProfile.loss_seconds(keys, initial_body, first.bearing_deg)
        hold = 0.0
        speed = self._profile.gait(keys)[0]
        # 普适亚格投影补偿：当连续起止位姿相对整格格心存在亚格偏移时，将沿前进方向的投影差值补偿在首条边，
        # 使行进轴误差立刻收敛归零，从几何不变量上消除二维连续起点触发 ArrivalTolerance 的边界问题。
        scale = self._model.scale
        rad = math.radians(first.bearing_deg)
        ux, uy = math.sin(rad), -math.cos(rad)
        d_nom = sum(e.length_m for e in edges)
        d_proj = ((edges[-1].dst.col - self._pose.col) * ux + (edges[-1].dst.row - self._pose.row) * uy) * scale
        min_adj = -max(0.85 * scale, min(1.20 * scale, max(0.0, d_nom - 0.05 * scale)))
        subcell_adj = max(min_adj, min(0.85 * scale, d_proj - d_nom))
        if abs(subcell_adj) < 1e-9:
            subcell_adj = 0.0
        rem_adj = subcell_adj
        for i, edge in enumerate(edges):
            if rem_adj < 0.0:
                take = max(-(edge.length_m - 0.05 * scale), rem_adj)
                eff_len = edge.length_m + take
                rem_adj -= take
            elif rem_adj > 0.0 and i == 0:
                eff_len = edge.length_m + rem_adj
                rem_adj = 0.0
            else:
                eff_len = edge.length_m
            nxt = hold + eff_len / speed + (loss if i == 0 else 0.0)
            self._pose = self._model.integrate(self._pose, keys, initial_body, hold, nxt)
            hold = nxt
            init_drift = self._trace[0].pose.estimated_drift_cells if (i == 0 and not self._segments and not self._ends) else 0.0
            self._check(edge, init_drift)
            self._schedule(eff_len, False)
            if i + 1 < len(edges):
                self._trace.append(TracePoint(len(self._segments), self._elapsed + pre / 1000.0 + hold, self._pose, False))
        self._pose = replace(self._pose, active_keys=KeyMask.NONE, speed_mps=0.0)
        end_cell = self._grid.get(edges[-1].dst)
        safe = end_cell is not None and not end_cell.narrow and not end_cell.stair_only
        self._add(
            kind,
            edges,
            keys,
            0.0,
            None,
            hold * 1000.0,
            hold + pre / 1000.0,
            sum(m.cost - m.seconds for m in moves),
            safe,
            pre=pre,
        )

    def _compile_subcell_settle(self, goal: NavGoal, policy: RoutePolicy) -> None:
        """沿最大残差正交轴补一段极短亚格收口段，消除纯 45° 路径无法沿行进轴吸收的正交亚格偏置。"""
        dc = goal.cell.col - self._pose.col
        dr = goal.cell.row - self._pose.row
        if abs(dc) >= abs(dr):
            bearing = 90.0 if dc >= 0.0 else 270.0
            dist_m = abs(dc) * self._model.scale
        else:
            bearing = 180.0 if dr >= 0.0 else 0.0
            dist_m = abs(dr) * self._model.scale
        if dist_m <= 1e-6:
            return
        keys = self._keys(bearing) | self._gait
        is_turn = TimeCostSearch.changed(self._pose.body_yaw_deg, bearing)
        use_direct = (
            self._gait == KeyMask.NONE
            and bool(policy.direct_walk_turns)
            and MotionProfile.is_direct_walk_turn(self._pose.body_yaw_deg, bearing)
        )
        pre = self._profile.pulse_ms if (is_turn and not use_direct) else 0.0
        if pre > 0.0:
            self._face(bearing)
        initial_body = self._pose.body_yaw_deg
        loss = MotionProfile.loss_seconds(keys, initial_body, bearing)
        speed = self._profile.gait(keys)[0]
        hold = dist_m / speed + loss
        self._pose = self._model.integrate(self._pose, keys, initial_body, 0.0, hold)
        self._pose = replace(self._pose, active_keys=KeyMask.NONE, speed_mps=0.0)
        end_cell = self._grid.get(goal.cell)
        safe = end_cell is not None and not end_cell.narrow and not end_cell.stair_only
        self._schedule(dist_m, False)
        self._add(
            SegmentKind.AXIS,
            (),
            keys,
            0.0,
            None,
            hold * 1000.0,
            hold + pre / 1000.0,
            0.0,
            safe,
            pre=pre,
        )

    def _compile_step(
        self,
        move: Traversal,
        *,
        next_move: Traversal | None = None,
        goal_cell: CellId | None = None,
    ) -> None:
        first = move.edges[0]
        twice = len(move.edges) == 2
        pair_id: int | None = None
        if abs(move.turn_deg) > 1e-8:
            self._pair += 1
            pair_id = self._pair
            self._camera(move.turn_deg, pair_id, restore=False)
        if move.pulse_ms > 0.0:
            self._face(first.bearing_deg)
        direction = self._keys(first.bearing_deg)
        duration = self._profile.jump_duration(len(move.edges), first.delta_m > 0.0)
        trigger = self._profile.approach_seconds + self._profile.prompt_seconds
        last_trigger = duration - self._profile.jump_seconds
        for i, edge in enumerate(move.edges):
            at = self._elapsed + move.pulse_ms / 1000.0 + (trigger if i == 0 else last_trigger)
            self._pose = replace(self._pose, active_keys=direction | KeyMask.SPACE)
            self._trace.append(TracePoint(len(self._segments), at, self._pose, False))
            # 当单跳边为 1 格（0.6m）且后续平地段沿同一方向直行进入已验证支撑格时，
            # 按实测 Root Motion 跨距（~1.228m）推进落点，由下一段亚格投影自动扣减重叠位移，消除 0.6~1.2m 落点偏置。
            jump_span_m = edge.length_m
            landing_override: NavCell | None = None
            if (
                not twice
                and edge.length_m + 1e-6 < self._profile.step_root_motion_m
                and edge.dst != goal_cell
                and next_move is not None
                and next_move.edges
                and next_move.edges[0].kind == EdgeKind.GROUND
                and not TimeCostSearch.changed(edge.bearing_deg, next_move.edges[0].bearing_deg)
            ):
                ux = _sign(float(edge.dst.col - edge.src.col))
                uy = _sign(float(edge.dst.row - edge.src.row))
                support_id = _offset_cell(edge.dst, ux, uy)
                support_cell = self._grid.get(support_id)
                if (
                    support_cell is not None
                    and support_cell.id == next_move.edges[0].dst
                    and is_walkable_cell(support_cell)
                    and support_cell.elevation_m is not None
                ):
                    jump_span_m = min(self._profile.step_root_motion_m, edge.length_m + self._model.scale * 1.05)
                    landing_override = support_cell
            half = self._profile.jump_seconds / 2.0
            self._pose = replace(
                self._model.jump(self._pose, edge.bearing_deg, jump_span_m, 0.0, half),
                active_keys=direction,
            )
            self._trace.append(TracePoint(len(self._segments), at + half, self._pose, False))
            self._pose = self._model.jump(self._pose, edge.bearing_deg, jump_span_m, half, self._profile.jump_seconds)
            self._check(edge, landing_override=landing_override)
            if i == 0 and twice:
                self._trace.append(TracePoint(len(self._segments), at + self._profile.jump_seconds, self._pose, False))
        self._pose = replace(self._pose, active_keys=KeyMask.NONE)
        self._add(
            SegmentKind.DOUBLE_STEP if twice else SegmentKind.SINGLE_STEP,
            move.edges,
            direction | KeyMask.SPACE,
            0.0,
            pair_id,
            (last_trigger + 0.45) * 1000.0,
            duration + move.pulse_ms / 1000.0,
            move.cost - move.seconds,
            pair_id is None,
            pre=move.pulse_ms,
        )
        self._schedule(
            sum(e.length_m for e in move.edges),
            False,
            suppressed=Suppression.DOUBLE_STEP if twice else Suppression.SINGLE_STEP,
        )
        if pair_id is not None:
            self._camera(-move.turn_deg, pair_id, restore=True)

    def _camera(self, angle_deg: float, pair_id: int, *, restore: bool) -> None:
        self._schedule(0.0, False, suppressed=Suppression.RESTORE if restore else Suppression.CAMERA_TRANSACTION)
        self._pose = MotionModel.rotate(self._pose, angle_deg)
        self._add(
            SegmentKind.RESTORE if restore else SegmentKind.TURN,
            (),
            KeyMask.NONE,
            angle_deg,
            pair_id,
            0.0,
            self._profile.camera_seconds(angle_deg),
            0.0,
            restore,
        )

    def _face(self, yaw_deg: float) -> None:
        self._schedule(0.0, False, suppressed=Suppression.BODY_TURN)
        change = abs(wrap_180(yaw_deg - self._pose.body_yaw_deg))
        rel_target = abs(wrap_180(yaw_deg - self._pose.camera_yaw_deg))
        if not (MotionModel.is_pulse_angle(rel_target) or MotionModel.is_pulse_angle(change)):
            raise NavPlanError("UnalignedDirection", CellId(0, 0, 0), f"turn={change}, target={rel_target}")
        if (
            abs(change - 90.0) > MotionProfile.TURN_TOLERANCE_DEG
            and abs(change - 180.0) > MotionProfile.TURN_TOLERANCE_DEG
        ):
            self._calibrated = False
        self._pose = self._model.pulse(self._pose, yaw_deg, self._profile.pulse_ms)

    def _check(
        self,
        edge: NavEdge,
        initial_drift: float = 0.0,
        *,
        landing_override: NavCell | None = None,
    ) -> None:
        cell = landing_override if landing_override is not None else self._grid.get(edge.dst)
        if not self._search.allowed(edge, self._pose.estimated_drift_cells, initial_drift) or cell is None or cell.elevation_m is None:
            raise NavPlanError("UnsafeSweep", edge.dst, edge.evidence_id)
        try:
            rounded = round_cell(GridPoint(self._pose.col, self._pose.row), cell.id.layer, self._grid.metadata.spec)
        except ValueError:
            rounded = None
        if rounded != cell.id and grid_distance(self._pose.col - cell.id.col, self._pose.row - cell.id.row) > 0.85:
            raise NavPlanError("UnsafeSweep", edge.dst, edge.evidence_id)
        self._pose = replace(self._pose, layer=cell.id.layer, elevation_m=cell.elevation_m)

    def _schedule(
        self,
        distance_m: float,
        safe: bool,
        *,
        key: CellId | None = None,
        suppressed: Suppression = Suppression.NONE,
    ) -> None:
        permit = self._anchors.evaluate(distance_m, safe, suppressed=suppressed, key_target=key)
        if permit is None:
            return
        self._fixes.append(PlannedFix(len(self._segments) - 1, permit.reason, permit.uses_map))
        self._anchors.complete(permit, True)
        if permit.reason != FixReason.START:
            self._pose = replace(self._pose, estimated_drift_cells=0.0)

    def _add(
        self,
        kind: SegmentKind,
        edges: tuple[NavEdge, ...],
        keys: KeyMask,
        angle_deg: float,
        pair_id: int | None,
        hold_ms: float,
        seconds: float,
        penalty: float,
        safe: bool,
        *,
        pre: float = 0.0,
    ) -> None:
        self._elapsed += seconds
        seg_idx = len(self._segments)
        self._trace.append(TracePoint(seg_idx, self._elapsed, self._pose, safe))
        self._segments.append(
            RouteSegment(
                kind=kind,
                edges=edges,
                keys=keys,
                turn_deg=angle_deg,
                turn_pair_id=pair_id,
                hold_ms=hold_ms,
                expected_seconds=seconds,
                drift_after_cells=self._pose.estimated_drift_cells,
                can_anchor_after=safe,
                expected_end=self._pose,
                pre_turn_ms=pre,
                elapsed_seconds=self._elapsed,
                cost_seconds=seconds + penalty,
            )
        )

    def _keys(self, bearing: float) -> KeyMask:
        return view_direction_keys(bearing, self._pose.camera_yaw_deg)


class RoutePreRehearsalPlanner:
    """带版本/起终点/风险全量校验的端到端路径预演规划器。"""

    def __init__(self, profile: MotionProfile | None = None) -> None:
        self.profile = profile if profile is not None else MotionProfile()

    def rehearse(
        self,
        grid: NavTopology,
        overlay: ObstacleView,
        request: RouteRequest,
    ) -> RoutePlan:
        """校验请求版本、起点与障碍一致性后执行搜索与路径段编译。"""
        if not request.goals:
            raise ValueError("No goals provided.")
        target = request.goals[0].cell
        frame = request.start
        st = frame.state
        spec = grid.metadata.spec
        if (
            grid.metadata.key != overlay.map_key
            or frame.overlay_version != overlay.version
            or overlay.version < 0
            or request.profile_id != self.profile.profile_id
        ):
            raise NavPlanError("StaleRequest", target, request.profile_id)
        if (
            not frame.position_valid
            or not frame.body_known
            or not frame.north_trusted
            or not frame.pitch_locked
            or frame.phase != MotionPhase.IDLE
            or st.active_keys != KeyMask.NONE
            or st.speed_mps != 0.0
            or not math.isfinite(st.elevation_m)
            or not math.isfinite(st.body_yaw_deg)
            or not math.isfinite(st.camera_yaw_deg)
            or not math.isfinite(st.camera_offset_from_north_deg)
            or TimeCostSearch.changed(st.camera_yaw_deg, st.camera_offset_from_north_deg)
            or not _is_non_negative(st.estimated_drift_cells)
        ):
            raise NavPlanError("InvalidStart", target, f"seq={frame.seq}")
        for goal in request.goals:
            if not _is_non_negative(goal.tolerance_cells) or (
                goal.facing_deg is not None and not math.isfinite(goal.facing_deg)
            ):
                raise NavPlanError("InvalidGoal", goal.cell, "Invalid tolerance or heading.")
        policies = [g.travel_policy if g.travel_policy is not None else request.policy for g in request.goals]
        policies.append(request.policy)
        for v in overlay.risk_seconds.values():
            if not _is_non_negative(v):
                raise NavPlanError("InvalidCost", target, "Invalid overlay risk.")
        for pol in policies:
            if pol.anchor_distance_m is not None and (
                not math.isfinite(pol.anchor_distance_m) or pol.anchor_distance_m <= 0.0
            ):
                raise NavPlanError("InvalidCost", target, f"Invalid anchor_distance_m={pol.anchor_distance_m}")
            for v in pol.extra_seconds.values():
                if not _is_non_negative(v):
                    raise NavPlanError("InvalidCost", target, "Invalid policy extra cost.")
        try:
            start_id = round_cell(GridPoint(st.col, st.row), st.layer, spec)
        except ValueError as exc:
            raise NavPlanError("UnsupportedStart", target, f"({st.col:.2f},{st.row:.2f},{st.layer})") from exc
        start_cell = grid.get(start_id)
        if (
            start_cell is None
            or start_cell.elevation_m is None
            or abs(start_cell.elevation_m - st.elevation_m) > 0.20
            or start_cell.clearance_m < self.profile.radius_m + self.profile.stop_margin_m
        ):
            raise NavPlanError("UnsupportedStart", target, str(start_id))

        motion_profile = (
            replace(self.profile, anchor_meters=request.policy.anchor_distance_m)
            if request.policy.anchor_distance_m is not None
            else self.profile
        )
        model = MotionModel(motion_profile, spec.meters_per_cell)
        search = TimeCostSearch(grid, overlay, request.policy, model)
        return SegmentCompiler(grid, model, search, request).compile(request)


__all__ = [
    "Anchor",
    "AnchorPermit",
    "AnchorPolicy",
    "BlockScope",
    "CellId",
    "ContinuousVectorModulator",
    "DIRECTIONS_MASK",
    "DeadReckoningKinematics",
    "DriftBounds",
    "EdgeKind",
    "FixReason",
    "GridLink",
    "GridPoint",
    "GridSpec",
    "InputMode",
    "KeyMask",
    "MOVEMENT_MASK",
    "MapKey",
    "MapMetadata",
    "MotionModel",
    "MotionPhase",
    "MotionProfile",
    "NavCell",
    "NavEdge",
    "NavGoal",
    "NavPlanError",
    "NavTopology",
    "ObstacleView",
    "PlannedFix",
    "Region",
    "RoutePlan",
    "RoutePolicy",
    "RoutePreRehearsalPlanner",
    "RouteRequest",
    "RouteSegment",
    "SegmentCompiler",
    "SegmentKind",
    "StepJumpTiming",
    "Suppression",
    "Surface",
    "TimeCostSearch",
    "TracePoint",
    "TravelMode",
    "Traversal",
    "TwinFrame",
    "TwinState",
    "bearing_deg",
    "build_nav_topology",
    "compute_clearance_chebyshev",
    "grid_distance",
    "is_walkable_cell",
    "round_cell",
    "segment_keys_for_camera",
    "try_special_edge",
    "unit_vector",
    "view_direction_keys",
    "wrap_180",
    "wrap_360",
]

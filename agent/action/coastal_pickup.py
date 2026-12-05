"""Scheduled top-down coastal patrol pickup for 碎贝壳 (贝壳) and 珊瑚枝 in 《星布谷地》.

Pure vision / OCR state machine reusing existing repository modules:
- `coastal_vision` for ocean segmentation, pure-pursuit shoreline steering, and dual-scale
  rotation-invariant stall detection (`extract_shore_features` / `match_shore_progress` +
  `coastal_scene_motion`).
- `daily.exploration.PickupDetector` (<0.5ms template check for `[F] 拾取`, zero OCR while walking)
  and `DialogueDetector` (auto-dismiss non-choice popups such as first-pickup tips).
- `jump_vision.has_jump_prompt` for optional automatic obstacle jumping (`Space`).
- Inter-cycle waiting uses cooperative `wall_time.sleep` without requiring foreground focus,
  so the user can switch windows freely between pickup cycles.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time as wall_time
from typing import Callable, Iterable, Literal

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from registration import agent_action
from task_control import TaskStopped, task_time


VALID_FILTER_MODES = frozenset({"shell_coral", "shell_only", "coral_only", "all_coastal"})

# 官方图鉴双源核实（Petitopia/Planet-Plugin xinggu:30050/30051 + qingyanghuabendan/xbgd-wiki）：
# 海岸边沿杂物材料为「碎贝壳」（地上悬浮气泡显示「贝壳」）与「珊瑚枝」。
SHELL_KEYWORDS: tuple[str, ...] = (
    "碎贝壳", "贝壳", "海螺", "扇贝", "蛤蜊", "螺壳", "法螺", "星螺",
    "彩贝", "白贝", "蓝贝", "粉贝", "金贝",
)
CORAL_KEYWORDS: tuple[str, ...] = ("珊瑚枝", "珊瑚")
NON_TARGET_PICKUP_KEYWORDS: tuple[str, ...] = (
    "杂草", "碎木", "碎石", "树胶", "原木", "杉木", "银杏木", "热木",
    "猴面包木", "龙血树木", "仙人掌纤维", "竹子", "石英", "铁矿石",
    "流金石", "香菇", "金针菇", "平菇", "雪球",
)
# 艾莎莎尼木栈桥/码头 NPC 交互提示关键词：巡滩命中时严禁按 F，立即后退并向内陆沙滩绕离。
PIER_NPC_KEYWORDS: tuple[str, ...] = (
    "艾莎莎尼", "交谈", "对话", "星海航行", "登船", "出海", "唤舟", "码头",
)


def match_pier_npc_keyword(texts: Iterable[str]) -> str | None:
    """检查气泡/提示 OCR 文本是否命中栈桥或码头 NPC 关键词，命中返回首个关键词否则 None。"""
    for raw in texts:
        txt = "".join(str(raw or "").split())
        if not txt:
            continue
        for kw in PIER_NPC_KEYWORDS:
            if kw in txt:
                return kw
    return None


def _find_ocr_item_center(
    hits: Iterable,
    filter_mode: str,
    target_cat: str,
    player_xy: tuple[float, float] = (640.0, 405.0),
) -> tuple[float, float] | None:
    """返回命中 `target_cat` 且带有效 4 元 `(x,y,w,h)` 的最近 OCR 气泡中心，无有效 `box` 返回 `None`。"""
    best_xy: tuple[float, float] | None = None
    best_dist = float("inf")
    px, py = player_xy
    for h in hits:
        if classify_beach_item_label((getattr(h, "text", ""),), filter_mode) != target_cat:
            continue
        box = getattr(h, "box", None)
        if box is None or len(box) != 4:
            continue
        bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if bw <= 0.0 or bh <= 0.0:
            continue
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        d = math.hypot(cx - px, cy - py)
        if d < best_dist:
            best_dist = d
            best_xy = (cx, cy)
    return best_xy


def _should_suppress_single_pass_turn(
    *,
    count_true: bool,
    patrol_mode: str,
    true_turnarounds: int,
    coast_info,
    visited_west_end: bool,
    visited_east_end: bool,
    suppressed_turns: int,
    max_suppressions: int = 2,
) -> bool:
    """`single_pass` 地图尽头保护：抑制首折中段与未双端覆盖折返，最多抑制 `max_suppressions` 次防死循环。"""
    if (
        not count_true
        or patrol_mode != "single_pass"
        or coast_info is None
        or not getattr(coast_info, "is_south_coast_visible", False)
        or getattr(coast_info, "dx_west", None) is None
        or suppressed_turns >= max_suppressions
    ):
        return False
    near_w = bool(getattr(coast_info, "near_west_end", False))
    near_e = bool(getattr(coast_info, "near_east_end", False))
    if true_turnarounds == 0:
        return (not near_w) and (not near_e)
    return not (visited_west_end and visited_east_end)

# 角色周围地上悬浮物品气泡 OCR 区域（1280×720 归一化坐标）。
ITEM_TAG_ROI = (320, 150, 640, 410)

DEFAULT_FILTER_MODE = "shell_coral"
DEFAULT_PATROL_MINUTES = 5.0
DEFAULT_INTERVAL_MINUTES = 30.0
DEFAULT_MAX_CYCLES = 0
DEFAULT_BEACH_OFFSET_PX = 225.0
DEFAULT_AUTO_JUMP = True

LANE_ALTERNATE_DELTA_PX = 35.0
LANE_OFFSET_MIN_PX = 140.0
LANE_OFFSET_MAX_PX = 310.0

PITCH_KEEP_INTERVAL_S = 6.0
BAG_CHECK_INTERVAL_S = 3.0
JUMP_COOLDOWN_S = 0.55
PICKUP_POST_DELAY_S = 0.38
PICKUP_SETTLE_DELAY_S = 0.10
PICKUP_OCR_RETRY_DELAY_S = 0.12
PICKUP_SKIP_COOLDOWN_S = 1.8
COUNTDOWN_LOG_INTERVAL_S = 300.0

ItemCategory = Literal["shell", "coral", "other", "reject", "unknown"]


VALID_PATROL_MODES = ("scheduled", "single_pass", "one_way")


@dataclass(frozen=True)
class CoastalPickupConfig:
    filter_mode: str = DEFAULT_FILTER_MODE
    patrol_minutes: float = DEFAULT_PATROL_MINUTES
    interval_minutes: float = DEFAULT_INTERVAL_MINUTES
    max_cycles: int = DEFAULT_MAX_CYCLES
    beach_offset_px: float = DEFAULT_BEACH_OFFSET_PX
    auto_jump: bool = DEFAULT_AUTO_JUMP
    patrol_mode: str = "scheduled"
    auto_return_coast: bool = True


@dataclass
class _CycleStats:
    shells: int = 0
    corals: int = 0
    others: int = 0
    turnarounds: int = 0
    stop_all: bool = False
    failed: bool = False
    reason: str = ""

    def format_brief(self) -> str:
        return f"贝壳 {self.shells} / 珊瑚枝 {self.corals} / 其他 {self.others} / 折返 {self.turnarounds} 次"


def _parse_bounded_float(value, *, default: float, low: float, high: float, label: str) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是数字（范围 {low:g}~{high:g}）。")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{label}必须是数字（范围 {low:g}~{high:g}）。") from err
    if not math.isfinite(parsed) or parsed < low or parsed > high:
        raise ValueError(f"{label}必须在 {low:g}~{high:g} 之间。")
    return parsed


def _parse_bounded_int(value, *, default: int, low: int, high: int, label: str) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是整数（范围 {low}~{high}）。")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label}必须是整数（范围 {low}~{high}）。")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError as err:
            raise ValueError(f"{label}必须是整数（范围 {low}~{high}）。") from err
    else:
        raise ValueError(f"{label}必须是整数（范围 {low}~{high}）。")
    if parsed < low or parsed > high:
        raise ValueError(f"{label}必须在 {low}~{high} 之间。")
    return parsed


def _parse_bool(value, *, default: bool, label: str) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "y", "on"):
            return True
        if lowered in ("false", "0", "no", "n", "off"):
            return False
    raise ValueError(f"{label}必须是布尔值。")


def parse_coastal_pickup_params(raw) -> CoastalPickupConfig:
    """解析并校验 `maapetit.coastal_pickup` 的动作参数。"""
    params = parse_custom_param(raw, "定时捡贝壳和珊瑚枝参数")
    filter_mode = str(params.get("filter_mode") or DEFAULT_FILTER_MODE).strip().lower()
    if filter_mode not in VALID_FILTER_MODES:
        raise ValueError(
            f"不支持的拾取过滤模式「{filter_mode}」，仅支持 shell_coral / shell_only / coral_only / all_coastal。"
        )
    patrol_mode = str(params.get("patrol_mode") or "scheduled").strip().lower()
    if patrol_mode not in VALID_PATROL_MODES:
        raise ValueError(f"不支持的巡逻模式「{patrol_mode}」，仅支持 scheduled / single_pass / one_way。")
    return CoastalPickupConfig(
        filter_mode=filter_mode,
        patrol_minutes=_parse_bounded_float(
            params.get("patrol_minutes"), default=DEFAULT_PATROL_MINUTES, low=0.0, high=180.0, label="单轮巡滩时长（分钟）"
        ),
        interval_minutes=_parse_bounded_float(
            params.get("interval_minutes"), default=DEFAULT_INTERVAL_MINUTES, low=0.0, high=720.0, label="轮间等待时长（分钟）"
        ),
        max_cycles=_parse_bounded_int(
            params.get("max_cycles"), default=DEFAULT_MAX_CYCLES, low=0, high=100, label="最大循环轮数"
        ),
        beach_offset_px=_parse_bounded_float(
            params.get("beach_offset_px"), default=DEFAULT_BEACH_OFFSET_PX, low=120.0, high=340.0, label="海岸偏移像素"
        ),
        auto_jump=_parse_bool(params.get("auto_jump"), default=DEFAULT_AUTO_JUMP, label="自动跳跃"),
        patrol_mode=patrol_mode,
        auto_return_coast=_parse_bool(params.get("auto_return_coast"), default=True, label="自动返回海边"),
    )


def classify_beach_item_label(texts: Iterable[str], filter_mode: str) -> ItemCategory:
    """根据悬浮气泡 OCR 文本与过滤模式分类海岸可拾取物品。"""
    mode = str(filter_mode or "").strip().lower()
    if mode not in VALID_FILTER_MODES:
        raise ValueError(f"不支持的拾取过滤模式：{filter_mode}")

    compacted = ["".join(str(t or "").split()) for t in texts]
    compacted = [t for t in compacted if t]

    has_shell = any(any(kw in t for kw in SHELL_KEYWORDS) for t in compacted)
    has_coral = any(any(kw in t for kw in CORAL_KEYWORDS) for t in compacted)
    has_snowball = any("雪球" in t for t in compacted)
    has_non_target = any(any(kw in t for kw in NON_TARGET_PICKUP_KEYWORDS) for t in compacted)

    if mode == "all_coastal":
        if has_snowball:
            return "reject"
        if has_shell:
            return "shell"
        if has_coral:
            return "coral"
        return "other"

    if mode in ("shell_coral", "shell_only") and has_shell:
        return "shell"
    if mode in ("shell_coral", "coral_only") and has_coral:
        return "coral"
    if has_non_target or (mode == "shell_only" and has_coral) or (mode == "coral_only" and has_shell):
        return "reject"
    return "unknown"


def lane_offset_px(base: float, turnarounds: int) -> float:
    """每次折返在 `base - 35` 与 `base + 35` 间交替并限幅到 `[140, 310]`，覆盖浪线与中滩双道。"""
    delta = -LANE_ALTERNATE_DELTA_PX if (int(turnarounds) % 2 == 0) else LANE_ALTERNATE_DELTA_PX
    return max(LANE_OFFSET_MIN_PX, min(LANE_OFFSET_MAX_PX, float(base) + delta))


def wait_pickup_interval(
    interval_minutes: float,
    *,
    is_stopped: Callable[[], bool],
    sleep_fn: Callable[[float], None] = wall_time.sleep,
    clock: Callable[[], float] = wall_time.monotonic,
    log_fn: Callable[[str], None] | None = None,
    log_interval_s: float = COUNTDOWN_LOG_INTERVAL_S,
) -> bool:
    """后台可切窗的轮间定时等待；返回 True 表示等待结束，False 表示收到停止信号。"""
    total_s = max(0.0, float(interval_minutes) * 60.0)
    if is_stopped():
        return False
    if total_s <= 0.0:
        return True

    start = clock()
    deadline = start + total_s
    last_log_at = start

    while True:
        if is_stopped():
            return False
        now = clock()
        remaining = deadline - now
        if remaining <= 0.0:
            return True
        if log_fn is not None and log_interval_s > 0.0 and (now - last_log_at) >= log_interval_s:
            last_log_at = now
            rem_min = max(1, int(math.ceil(remaining / 60.0)))
            log_fn(f"【定时捡贝壳和珊瑚枝】距离下一轮巡滩约剩 {rem_min} 分钟（等待期间可切出窗口）。")
        sleep_fn(min(1.0, remaining))


def _pitch_to_top_down(runtime, adapter, relative_camera_fn, *, steps: int = 7, dy_step: int = 200) -> None:
    """将第三人称镜头平滑压低至最俯视视角。"""
    adapter.check()
    for _ in range(steps):
        if runtime.stopped:
            return
        relative_camera_fn(runtime.controller, 0, dy_step)
        runtime.sleep(0.03)
    runtime.sleep(0.12)


def _turn_around(
    runtime,
    adapter,
    old_ocean_side: str,
    *,
    desired_offset_px: float,
    segment_open_ocean_fn,
    analyze_coastline_fn,
    relative_camera_fn,
    corridor_mask_fn=None,
) -> str:
    """后退避让障碍并向原海侧旋转约 180° 对齐反向海岸线。"""
    adapter.release()
    back_b = adapter.bindings.get("backward")
    adapter._down(back_b)
    try:
        adapter.wait(0.85, restore=False)
    finally:
        adapter._up(back_b)

    from coastal_patrol import ahead_corridor_water_ratio

    new_side = "right" if old_ocean_side == "left" else "left"
    turn_sign = -1 if old_ocean_side == "left" else 1
    # 上限 10 步（约 220°~285°），防止失配时转超 360° 重新面朝原礁石墙。
    used_step = 0
    for step in range(1, 11):
        if runtime.stopped:
            return new_side
        used_step = step
        relative_camera_fn(runtime.controller, turn_sign * 210, 0)
        runtime.sleep(0.085)
        # 至少转过 4 步（~115°）且正前方行走走廊不是深海（优先使用纯深海掩码，避免被浅滩浪花误挡）。
        if step >= 4:
            frame = runtime.capture()
            ocean = segment_open_ocean_fn(frame)
            coast = analyze_coastline_fn(frame, new_side, desired_offset_px=desired_offset_px, ocean_mask=ocean)
            corridor_mask = ocean if corridor_mask_fn is None else corridor_mask_fn(frame)
            corridor_ok = ahead_corridor_water_ratio(corridor_mask) <= 0.30
            if (
                corridor_ok
                and coast.has_ahead_coast
                and coast.steer_err_x is not None
                and abs(coast.steer_err_x) <= 155.0
            ):
                break
            if corridor_ok and not coast.has_ahead_coast:
                from coastal_vision import analyze_beach_land_edge

                new_land_side = "left" if new_side == "right" else "right"
                land_edge = analyze_beach_land_edge(frame, new_land_side, desired_offset_px=desired_offset_px)
                if (
                    land_edge.has_ahead_edge
                    and land_edge.steer_err_x is not None
                    and abs(land_edge.steer_err_x) <= 155.0
                ):
                    break

    _pitch_to_top_down(runtime, adapter, relative_camera_fn, steps=3, dy_step=160)
    side_cn = "右侧" if new_side == "right" else "左侧"
    runtime.log(
        f"【定时捡贝壳和珊瑚枝】检测到海岸尽头或障碍，已掉头沿反方向巡滩（海面位于{side_cn}，偏移 {desired_offset_px:.0f}px，旋转 {used_step} 步）。"
    )
    return new_side


def _tap_binding(runtime, adapter, binding, hold_s: float = 0.05) -> None:
    if runtime.stopped:
        return
    bg_fn = getattr(adapter, "allow_background_input", None)
    if not adapter.foreground() and not (callable(bg_fn) and bg_fn()):
        return
    adapter._down(binding)
    try:
        wall_time.sleep(hold_s)
    finally:
        adapter._up(binding)


def compute_safe_beach_offset(
    land_side: str,
    land_x: float,
    coast_x: float | None,
    desired_offset: float,
) -> float:
    """将干沙滩循迹偏移严格夹在安全带内（宽滩紧贴雪/草分界线 55..95px，窄滩居中且距雪>=50px、距浅水>=80px）。"""
    capped_desired = max(55.0, min(95.0, float(desired_offset)))
    if coast_x is not None:
        beach_w = (coast_x - land_x) if land_side == "left" else (land_x - coast_x)
        if beach_w > 0.0:
            if beach_w <= 130.0:
                return float(beach_w * 0.50)
            eff = min(capped_desired, max(50.0, beach_w * 0.50))
            return float(max(50.0, min(beach_w - 80.0, eff)))
    return float(capped_desired)


@agent_action("maapetit.coastal_pickup")
class CoastalPickupAction(CustomAction):
    """Scheduled coastal patrol auto-pickup for 碎贝壳 and 珊瑚枝."""

    def _run_patrol_cycle(
        self,
        runtime,
        adapter,
        config: CoastalPickupConfig,
        cycle_idx: int,
        *,
        stats: _CycleStats | None = None,
    ) -> _CycleStats:
        from coastal_vision import (
            ShoreFeatures,
            analyze_beach_land_edge,
            analyze_coastline,
            coastal_scene_motion,
            detect_beach_collectibles,
            detect_inland_edge_side,
            detect_ocean_side,
            detect_pier_ramp_or_dock,
            detect_pier_umbrella_canopy,
            extract_shore_features,
            has_ahead_boulder_wall,
            match_shore_progress,
            segment_coastal_shore_water,
            segment_dry_sand_mask,
            segment_inland_edge_mask,
            segment_open_ocean,
        )
        from coastal_patrol import (
            CoastalBridgeState,
            ahead_corridor_water_ratio,
            check_origin_revisit,
            check_patrol_pass_done,
            ensure_patrol_sprint,
            evaluate_bridge_glide,
            handle_turnaround_ping_pong,
            is_heading_into_coast_end,
            navigate_return_to_coast,
            probe_map_stall_decision,
            should_skip_bypass_on_wall,
            try_bypass_coastal_obstacle,
            try_bypass_wooden_pier,
            update_progress_anchor,
        )
        from daily.exploration import DialogueDetector, PickupDetector
        from fishing_vision import BAG_FULL_KEYWORDS, CENTER_TOAST_ROI
        from jump_vision import has_jump_prompt
        from navigation.controller import relative_camera
        from navigation.map_player_loc import MapPositionTracker

        if stats is None:
            stats = _CycleStats()
        bridge_state = CoastalBridgeState()
        map_tracker = MapPositionTracker()
        pickup_detector = PickupDetector()
        dialogue_detector = DialogueDetector()
        if not pickup_detector.ready:
            runtime.log("【定时捡贝壳和珊瑚枝】缺少拾取图标模板（resource/image/exploration/），无法启动。")
            stats.failed = True
            stats.stop_all = True
            stats.reason = "缺少拾取图标模板"
            return stats

        fwd_b = adapter.bindings.get("forward")
        jump_b = adapter.bindings.get("jump")
        walking = False
        walk_time = 0.0
        stall_ticks = 0
        boulder_wall_streak = 0
        place_warned = False
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        last_bag_check_at = 0.0
        last_jump_at = 0.0
        last_sprint_toggle_at = -999.0
        sprint_unlock_at = 0.0
        skip_pickup_until = 0.0
        last_err_x = 0.0
        used_shallow_fallback = False
        used_land_edge_init = False
        rejected_item_spots: list[tuple[float, float, float]] = []  # (cx, cy, expire_at)
        active_item_xy: tuple[float, float] | None = None
        active_item_started_at = 0.0

        def _is_valid_coast_scan(sf, sd) -> bool:
            if int((sd > 0).sum()) >= 90_000:
                return True
            if getattr(sf, "ndim", 0) != 3 or sf.shape[0] < 360 or sf.shape[1] < 640:
                return True
            if int(sf.max()) == 0 or detect_pier_ramp_or_dock(sf)[0]:
                return True
            try:
                from river_vision import is_coastal_beach_scene

                return bool(is_coastal_beach_scene(sf))
            except Exception:
                return True

        def _scan_shore_360() -> str | None:
            nonlocal used_shallow_fallback, used_land_edge_init
            seen_land_step: int | None = None
            rejected_inland = False
            for step in range(11):
                if runtime.stopped:
                    return None
                if step > 0:
                    adapter.check()
                    relative_camera(runtime.controller, 320, 0)
                    runtime.sleep(0.14)
                sf = runtime.capture()
                sd = segment_open_ocean(sf)
                so = segment_coastal_shore_water(sf, deep_mask=sd)
                cand = detect_ocean_side(sf, ocean_mask=so)
                if cand is not None:
                    if _is_valid_coast_scan(sf, sd):
                        used_shallow_fallback = detect_ocean_side(sf, ocean_mask=sd) is None
                        used_land_edge_init = False
                        return cand
                    rejected_inland = True
                if seen_land_step is None:
                    lm = segment_inland_edge_mask(sf, ocean_mask=so)
                    ls = detect_inland_edge_side(sf, land_mask=lm)
                    if ls is not None:
                        sm = segment_dry_sand_mask(sf, ocean_mask=so, land_mask=lm)
                        if float((sm > 0).mean()) >= 0.18:
                            seen_land_step = step
            # 宽沙滩拍不到深海/浪线时，直接以「雪地/草地 ↔ 干沙滩」分界线启动巡滩。
            if seen_land_step is not None and not runtime.stopped:
                for _ in range(11):
                    if runtime.stopped:
                        return None
                    sf = runtime.capture()
                    lm = segment_inland_edge_mask(sf)
                    ls = detect_inland_edge_side(sf, land_mask=lm)
                    if ls is not None:
                        sm = segment_dry_sand_mask(sf, land_mask=lm)
                        if float((sm > 0).mean()) >= 0.18:
                            used_land_edge_init = True
                            return "right" if ls == "left" else "left"
                    adapter.check()
                    relative_camera(runtime.controller, 320, 0)
                    runtime.sleep(0.14)
            if rejected_inland:
                runtime.log("【定时捡贝壳和珊瑚枝】360° 找海仅检测到内陆窄河/非沙滩水体（deep<90k），跳过并准备导航返回海岸。", detail=True)
            return None

        try:
            _pitch_to_top_down(runtime, adapter, relative_camera, steps=7, dy_step=200)
            if runtime.stopped:
                stats.stop_all = True
                stats.reason = "收到手动停止信号"
                return stats

            ocean_side = _scan_shore_360()
            if ocean_side is None and config.auto_return_coast and not runtime.stopped:
                ocean_side = navigate_return_to_coast(
                    runtime, adapter, label="定时捡贝壳和珊瑚枝", detector=dialogue_detector,
                    pitch_down_fn=lambda: _pitch_to_top_down(runtime, adapter, relative_camera, steps=7, dy_step=200),
                    scan_ocean_fn=_scan_shore_360,
                    relative_camera_fn=relative_camera,
                )
            if runtime.stopped:
                stats.stop_all = True
                stats.reason = "收到手动停止信号"
                return stats
            if ocean_side is None:
                runtime.log("【定时捡贝壳和珊瑚枝】未在视野中识别到海岸水体或浅滩浪线，请站在海边沙滩或浅滩后重试。")
                stats.failed = True
                stats.stop_all = True
                stats.reason = "未识别到海岸水体"
                return stats

            if map_tracker.check_star_sea(runtime.capture()):
                runtime.log("【定时捡贝壳和珊瑚枝】检测到右上角「回家」按钮（星海航行岛），自动降级为纯视觉巡逻。", detail=True)
            start_at = task_time.monotonic()
            cycle_deadline = (start_at + config.patrol_minutes * 60.0) if config.patrol_minutes > 0.0 else None
            last_loop_at = start_at
            last_pitch_keep_at = start_at
            stall_grace_until = start_at + 2.0
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            water_cn = "浅滩浪线" if used_shallow_fallback else "深水海岸"
            if used_land_edge_init:
                water_cn = "雪/草沙滩分界推导海侧"
            runtime.log(
                f"【定时捡贝壳和珊瑚枝】第 {cycle_idx} 轮巡滩启动（{water_cn}位于{side_cn}，过滤={config.filter_mode}，"
                f"首道偏移={lane_offset_px(config.beach_offset_px, 0):.0f}px）。"
            )

            last_recut_stalled = False

            def _cut_inland_to_land_edge(cur_ocean_side: str, *, probe_map: bool, reason_tag: str) -> bool:
                """纯 `inland_b`（`A`/`D`）内陆侧移最多 6.5s 主动切入雪/草↔干沙滩分界线（严禁旋转镜头）。

                - 若 `M` 地图 OCR 滩位（含 `+32px` 脚底偏置）`t_beach <= 0.34`，已在北侧分界线直接跳过；
                - 若当前正对木栈桥/坡道（`detect_pier_ramp_or_dock`），跳过普通切线交由 `try_bypass_wooden_pier`；
                - 仅在看到陆缘、`[F]` 拾取、气泡 OCR 命中目标/栈桥 NPC、遇木桥、连续 2 次 `0.45s` `motion<1.2`
                  或推进 `>=0.8s` 后对侧涉水 `>=0.35` 时停止，全路径 `try...finally` 释键防粘键。
                """
                nonlocal last_recut_stalled
                inland_name = "left" if cur_ocean_side == "right" else "right"
                inland_b = adapter.bindings.get(inland_name)
                if runtime.stopped or inland_b is None:
                    return False
                t_beach_val: float | None = None
                prev_vw_cut = bool(getattr(map_tracker, "visited_west_end", False))
                if probe_map and not map_tracker.disabled_star_sea:
                    prev_pa = map_tracker.last_probe_at
                    prev_du = map_tracker.disabled_until
                    ok_m, m_xy = map_tracker.probe(runtime, adapter, now=task_time.monotonic(), force=True)
                    if runtime.stopped:
                        return False
                    if (
                        not map_tracker.disabled_star_sea
                        and (ok_m or m_xy is not None or (map_tracker.last_probe_at != prev_pa and map_tracker.disabled_until <= prev_du))
                    ):
                        _pitch_to_top_down(runtime, adapter, relative_camera, steps=2, dy_step=160)
                        if runtime.stopped:
                            return False
                    ci_now = getattr(map_tracker, "last_coast_info", None)
                    if ci_now is not None and ci_now.is_south_coast_visible:
                        t_beach_val = ci_now.t_beach
                chk_f = runtime.capture()
                if detect_pier_ramp_or_dock(chk_f)[0]:
                    if not prev_vw_cut and hasattr(map_tracker, "visited_west_end"):
                        map_tracker.visited_west_end = False
                    runtime.log(
                        f"【定时捡贝壳和珊瑚枝】当前正对木栈桥/坡道，跳过普通内陆切线交由闭环绕桥处理（{reason_tag}）。",
                        detail=True,
                    )
                    return False
                if t_beach_val is not None and t_beach_val <= 0.34:
                    runtime.log(
                        f"【定时捡贝壳和珊瑚枝】地图滩位 t={t_beach_val:.2f} <= 0.34（已位于北侧分界线），跳过内陆切线（{reason_tag}）。",
                        detail=True,
                    )
                    last_recut_stalled = False
                    return False
                chk_deep = segment_open_ocean(chk_f)
                chk_oc = segment_coastal_shore_water(chk_f, deep_mask=chk_deep)
                chk_lside = "right" if cur_ocean_side == "left" else "left"
                chk_lm = segment_inland_edge_mask(chk_f, ocean_mask=chk_oc)
                chk_le = analyze_beach_land_edge(chk_f, chk_lside, desired_offset_px=75.0, land_mask=chk_lm)
                need_cut = (
                    (not chk_le.has_ahead_edge)
                    or chk_le.land_ratio < 0.05
                    or (t_beach_val is not None and t_beach_val > 0.38)
                )
                if not need_cut:
                    last_recut_stalled = False
                    return False

                seek_t0 = task_time.monotonic()
                found_land = False
                stop_cause = "timeout"
                prev_sf = chk_f
                prev_sf_at = seek_t0
                low_mot_streak = 0
                last_seek_ocr = 0.0
                adapter._down(inland_b)
                try:
                    while not runtime.stopped:
                        now_s = task_time.monotonic()
                        if (now_s - seek_t0) >= 6.5:
                            break
                        runtime.sleep(0.16)
                        if runtime.stopped:
                            break
                        now_s = task_time.monotonic()
                        sf = runtime.capture()
                        if pickup_detector.detect(sf) is not None:
                            stop_cause = "pickup"
                            break
                        if detect_pier_ramp_or_dock(sf)[0]:
                            stop_cause = "pier"
                            break
                        if (now_s - last_seek_ocr) >= 0.65:
                            last_seek_ocr = now_s
                            t_hits = runtime.ocr(roi=ITEM_TAG_ROI, frame=sf)
                            t_texts = [h.text for h in t_hits]
                            if match_pier_npc_keyword(t_texts) is not None:
                                stop_cause = "pier_npc"
                                break
                            t_cat = classify_beach_item_label(t_texts, config.filter_mode)
                            if t_cat in ("shell", "coral"):
                                stop_cause = "ocr_item"
                                break
                        s_deep = segment_open_ocean(sf)
                        s_oc = segment_coastal_shore_water(sf, deep_mask=s_deep)
                        s_lm = segment_inland_edge_mask(sf, ocean_mask=s_oc)
                        s_le = analyze_beach_land_edge(sf, chk_lside, desired_offset_px=75.0, land_mask=s_lm)
                        if (s_le.has_ahead_edge and s_le.land_ratio >= 0.06) or ahead_corridor_water_ratio(s_lm) >= 0.22:
                            found_land = True
                            stop_cause = "land_edge"
                            break
                        if (now_s - seek_t0) >= 0.8 and ahead_corridor_water_ratio(s_oc) >= 0.35:
                            stop_cause = "water_guard"
                            break
                        if (now_s - prev_sf_at) >= 0.45:
                            mot = coastal_scene_motion(prev_sf, sf, ocean_side=cur_ocean_side, ocean_mask=s_oc)
                            prev_sf = sf
                            prev_sf_at = now_s
                            if mot < 1.2:
                                low_mot_streak += 1
                                if low_mot_streak >= 2:
                                    stop_cause = "stalled"
                                    break
                            else:
                                low_mot_streak = 0
                finally:
                    adapter._up(inland_b)

                last_recut_stalled = stop_cause == "stalled"
                seek_dt = task_time.monotonic() - seek_t0
                if not runtime.stopped:
                    tb_note = f"，滩位 t={t_beach_val:.2f}" if t_beach_val is not None else ""
                    if found_land:
                        runtime.log(
                            f"【定时捡贝壳和珊瑚枝】已向内陆侧移切入沙滩分界线（{reason_tag}，耗时 {seek_dt:.1f}s{tb_note}）。"
                        )
                    else:
                        runtime.log(
                            f"【定时捡贝壳和珊瑚枝】向内陆侧移 {seek_dt:.1f}s（{reason_tag}，停止={stop_cause}{tb_note}），继续保持平行巡滩。",
                            detail=True,
                        )
                return True

            if _cut_inland_to_land_edge(ocean_side, probe_map=True, reason_tag="起步寻线"):
                last_loop_at = task_time.monotonic()
                stall_grace_until = max(stall_grace_until, last_loop_at + 1.8)

            active_item_anchor_xy: tuple[float, float] | None = None
            active_item_anchor_walk = 0.0
            active_item_raw_xy: tuple[float, float] | None = None
            active_item_cum_yaw = 0.0
            active_item_dist = 999.0

            def _clear_active_item() -> None:
                nonlocal active_item_xy, active_item_started_at, active_item_anchor_xy
                nonlocal active_item_raw_xy, active_item_cum_yaw
                active_item_xy = None
                active_item_started_at = 0.0
                active_item_anchor_xy = None
                active_item_raw_xy = None
                active_item_cum_yaw = 0.0
            last_item_log_at = -999.0
            last_tag_ocr_at = 0.0
            last_land_seen_at = task_time.monotonic()
            last_inland_recut_at = last_land_seen_at
            last_canopy_retreat_at = -999.0
            last_pier_bypass_at = -999.0
            pier_seen_streak = 0
            last_fast_wall_at = 0.0
            fast_wall_streak = 0
            last_stall_map_xy: tuple[float, float] | None = None
            same_map_stall_streak = 0
            map_suppressed_turns = 0
            prev_seeking_item = False
            belt_angles = [i * (2.0 * math.pi / 24.0) for i in range(24)]
            belt_dirs = [(math.cos(a), math.sin(a)) for a in belt_angles]

            def _retreat_from_pier(log_msg: str, *, back_s: float, walk_s: float) -> None:
                nonlocal walking, active_item_xy, active_item_started_at, active_item_anchor_xy
                nonlocal active_item_dist, prev_seeking_item, prev_motion_frame, stall_ticks
                nonlocal stall_grace_until, skip_pickup_until, sprint_unlock_at
                if walking:
                    adapter._up(fwd_b)
                    walking = False
                runtime.log(log_msg)
                back_b_pk = adapter.bindings.get("backward")
                if back_b_pk is not None and not runtime.stopped:
                    adapter._down(back_b_pk)
                    try:
                        adapter.wait(back_s, restore=False)
                    finally:
                        adapter._up(back_b_pk)
                if not runtime.stopped and fwd_b is not None:
                    away_yaw = -320 if ocean_side == "right" else 320
                    relative_camera(runtime.controller, away_yaw, 0)
                    runtime.sleep(0.08)
                    w_t0 = task_time.monotonic()
                    adapter._down(fwd_b)
                    try:
                        while not runtime.stopped and (task_time.monotonic() - w_t0) < walk_s:
                            runtime.sleep(0.14)
                            if runtime.stopped:
                                break
                            wf = runtime.capture()
                            if ahead_corridor_water_ratio(segment_coastal_shore_water(wf)) >= 0.30:
                                break
                    finally:
                        adapter._up(fwd_b)
                    if not runtime.stopped:
                        relative_camera(runtime.controller, -away_yaw, 0)
                        runtime.sleep(0.08)
                now_ret = task_time.monotonic()
                if active_item_xy is not None:
                    rejected_item_spots.append((active_item_xy[0], active_item_xy[1], now_ret + 18.0))
                rejected_item_spots.append((640.0, 420.0, now_ret + 18.0))
                _clear_active_item()
                active_item_dist = 999.0
                prev_seeking_item = False
                prev_motion_frame = None
                stall_ticks = 0
                skip_pickup_until = max(skip_pickup_until, now_ret + 1.8)
                stall_grace_until = max(stall_grace_until, now_ret + 2.2)
                sprint_unlock_at = max(sprint_unlock_at, now_ret + 0.8)

            while not runtime.stopped:
                now = task_time.monotonic()
                if cycle_deadline is not None and now >= cycle_deadline:
                    stats.reason = f"已到达单轮巡滩时长（{config.patrol_minutes:g} 分钟）"
                    break
                if (pass_reason := check_patrol_pass_done(
                    config.patrol_mode,
                    true_turnarounds=bridge_state.true_turnarounds,
                    elapsed_s=now - start_at,
                    patrol_minutes=config.patrol_minutes,
                )) is not None:
                    stats.reason = pass_reason
                    break

                adapter.check()
                frame = runtime.capture()
                now = task_time.monotonic()
                dt_loop = max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now
                if walking:
                    walk_time += dt_loop

                # 1. 每 3 秒检查一次背包满提示，避免走路期间高频全屏 OCR。
                if now - last_bag_check_at >= BAG_CHECK_INTERVAL_S:
                    last_bag_check_at = now
                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        runtime.log("【定时捡贝壳和珊瑚枝】检测到背包已满，安全停止。")
                        stats.stop_all = True
                        stats.reason = "背包已满"
                        break

                # 2. 遇非选项对话气泡（如首次拾取/新图鉴提示）自动按 skip 关闭。
                dlg_hit = dialogue_detector.detect(frame)
                if dlg_hit is not None and dlg_hit.kind != "choice":
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    stall_grace_until = task_time.monotonic() + 1.8
                    continue

                # 2.5 艾莎莎尼木栈桥遮阳伞避让：已钻到伞下时立即停步后退并向内陆干沙滩撤离。
                if (now - last_canopy_retreat_at) >= 4.0:
                    in_canopy, canopy_r = detect_pier_umbrella_canopy(frame)
                    if in_canopy:
                        last_canopy_retreat_at = now
                        _retreat_from_pier(
                            f"【定时捡贝壳和珊瑚枝】检测到误入栈桥遮阳伞区域（覆盖率 {canopy_r:.0%}），自动后退并向内陆干沙滩撤离。",
                            back_s=1.1,
                            walk_s=1.4,
                        )
                        continue

                # 3. 轻量模板检测 `[F] 拾取`（先拦栈桥/NPC 关键词，严禁误按 F 触发艾莎莎尼对话/出海）。
                if now >= skip_pickup_until and pickup_detector.detect(frame) is not None:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(PICKUP_SETTLE_DELAY_S)
                    tag_frame = runtime.capture()
                    tag_hits = runtime.ocr(roi=ITEM_TAG_ROI, frame=tag_frame)
                    tag_texts = [h.text for h in tag_hits]
                    npc_kw = match_pier_npc_keyword(tag_texts)
                    if npc_kw is not None:
                        _retreat_from_pier(
                            f"【定时捡贝壳和珊瑚枝】检测到栈桥/NPC（艾莎莎尼）提示（命中「{npc_kw}」），后退并向内陆沙滩绕离。",
                            back_s=0.9,
                            walk_s=1.4,
                        )
                        continue
                    if config.filter_mode == "all_coastal":
                        if not any("".join(str(t or "").split()) for t in tag_texts) and not runtime.stopped:
                            runtime.sleep(PICKUP_OCR_RETRY_DELAY_S)
                            tag_frame = runtime.capture()
                            tag_hits = runtime.ocr(roi=ITEM_TAG_ROI, frame=tag_frame)
                            tag_texts = [h.text for h in tag_hits]
                            npc_kw_all = match_pier_npc_keyword(tag_texts)
                            if npc_kw_all is not None:
                                _retreat_from_pier(
                                    f"【定时捡贝壳和珊瑚枝】检测到栈桥/NPC（艾莎莎尼）提示（命中「{npc_kw_all}」），后退并向内陆沙滩绕离。",
                                    back_s=0.9,
                                    walk_s=1.4,
                                )
                                continue
                        if runtime.stopped:
                            break
                        runtime.press_key("interact", post_delay=PICKUP_POST_DELAY_S)
                        stats.others += 1
                        _clear_active_item()
                        runtime.log(f"【定时捡贝壳和珊瑚枝】已拾取海岸物品（本轮：{stats.format_brief()}）。", detail=True)
                    else:
                        category = classify_beach_item_label(tag_texts, config.filter_mode)
                        if category == "unknown" and not runtime.stopped:
                            runtime.sleep(PICKUP_OCR_RETRY_DELAY_S)
                            tag_frame = runtime.capture()
                            tag_hits = runtime.ocr(roi=ITEM_TAG_ROI, frame=tag_frame)
                            tag_texts = [h.text for h in tag_hits]
                            npc_kw2 = match_pier_npc_keyword(tag_texts)
                            if npc_kw2 is not None:
                                _retreat_from_pier(
                                    f"【定时捡贝壳和珊瑚枝】检测到栈桥/NPC（艾莎莎尼）提示（命中「{npc_kw2}」），后退并向内陆沙滩绕离。",
                                    back_s=0.9,
                                    walk_s=1.4,
                                )
                                continue
                            category = classify_beach_item_label(tag_texts, config.filter_mode)

                        if category in ("shell", "coral"):
                            runtime.press_key("interact", post_delay=PICKUP_POST_DELAY_S)
                            if category == "shell":
                                stats.shells += 1
                                label_cn = "碎贝壳"
                            else:
                                stats.corals += 1
                                label_cn = "珊瑚枝"
                            _clear_active_item()
                            runtime.log(f"【定时捡贝壳和珊瑚枝】拾取 {label_cn}（本轮：{stats.format_brief()}）。")
                        else:
                            now_rej = task_time.monotonic()
                            if active_item_xy is not None:
                                rejected_item_spots.append((active_item_xy[0], active_item_xy[1], now_rej + 18.0))
                            rejected_item_spots.append((640.0, 420.0, now_rej + 18.0))
                            _clear_active_item()
                            skip_pickup_until = now_rej + PICKUP_SKIP_COOLDOWN_S
                    prev_motion_frame = None
                    stall_ticks = 0
                    now_pk = task_time.monotonic()
                    stall_grace_until = now_pk + 2.0
                    sprint_unlock_at = max(sprint_unlock_at, now_pk + 0.5)
                    continue

                # 3.5 启用巡滩轻量气泡 OCR：每 0.65s（靠近目标 <240px 时每 0.35s）直扫 ITEM_TAG_ROI，
                # 弥补 `[F]` 模板漏检：远距（>150px）仅引导走近不停步不按 F；近距（<=150px 或无 box）
                # 停步按 interact 并复检名牌消失（仍在则短走 0.30s 补按 1 次）才累加计数。
                ocr_seek_xy: tuple[float, float] | None = None
                ocr_interval = 0.35 if (prev_seeking_item and active_item_dist < 240.0) else 0.65
                if now >= skip_pickup_until and (now - last_tag_ocr_at) >= ocr_interval:
                    last_tag_ocr_at = now
                    tag_hits_bg = runtime.ocr(roi=ITEM_TAG_ROI, frame=frame)
                    bg_texts = [h.text for h in tag_hits_bg]
                    npc_kw_bg = match_pier_npc_keyword(bg_texts)
                    if npc_kw_bg is not None:
                        _retreat_from_pier(
                            f"【定时捡贝壳和珊瑚枝】检测到栈桥/NPC（艾莎莎尼）提示（命中「{npc_kw_bg}」），后退并向内陆沙滩绕离。",
                            back_s=0.9,
                            walk_s=1.4,
                        )
                        continue
                    cat_bg = classify_beach_item_label(bg_texts, config.filter_mode)
                    if cat_bg in ("shell", "coral"):
                        hit_center = _find_ocr_item_center(tag_hits_bg, config.filter_mode, cat_bg)
                        hit_dist = (
                            math.hypot(hit_center[0] - 640.0, hit_center[1] - 405.0)
                            if hit_center is not None
                            else 0.0
                        )
                        if hit_center is not None and hit_dist > 150.0:
                            ocr_seek_xy = hit_center
                            active_item_xy = hit_center
                            active_item_raw_xy = hit_center
                            active_item_cum_yaw = 0.0
                            active_item_started_at = now
                            active_item_dist = hit_dist
                            prev_seeking_item = True
                        else:
                            if walking:
                                adapter._up(fwd_b)
                                walking = False
                            runtime.press_key("interact", post_delay=PICKUP_POST_DELAY_S)
                            still_there = False
                            npc_after: str | None = None
                            if not runtime.stopped:
                                chk_hits = runtime.ocr(roi=ITEM_TAG_ROI, frame=runtime.capture())
                                chk_texts = [h.text for h in chk_hits]
                                npc_after = match_pier_npc_keyword(chk_texts)
                                if npc_after is None:
                                    still_there = classify_beach_item_label(chk_texts, config.filter_mode) == cat_bg
                                    if still_there and hit_center is not None and not runtime.stopped:
                                        if abs(hit_center[0] - 640.0) > 28.0:
                                            dx_n = int(max(-90, min(90, round((hit_center[0] - 640.0) * 0.26))))
                                            if abs(dx_n) >= 12:
                                                relative_camera(runtime.controller, dx_n, 0)
                                        if fwd_b is not None:
                                            adapter._down(fwd_b)
                                            try:
                                                adapter.wait(0.30, restore=False)
                                            finally:
                                                adapter._up(fwd_b)
                                        if not runtime.stopped:
                                            runtime.press_key("interact", post_delay=PICKUP_POST_DELAY_S)
                                            if not runtime.stopped:
                                                chk2_texts = [
                                                    h.text
                                                    for h in runtime.ocr(roi=ITEM_TAG_ROI, frame=runtime.capture())
                                                ]
                                                npc_after = match_pier_npc_keyword(chk2_texts)
                                                still_there = (
                                                    npc_after is None
                                                    and classify_beach_item_label(chk2_texts, config.filter_mode)
                                                    == cat_bg
                                                )
                            if npc_after is not None:
                                _retreat_from_pier(
                                    f"【定时捡贝壳和珊瑚枝】检测到栈桥/NPC（艾莎莎尼）提示（命中「{npc_after}」），后退并向内陆沙滩绕离。",
                                    back_s=0.9,
                                    walk_s=1.4,
                                )
                                continue
                            picked_ok = (not still_there) or (hit_center is None)
                            label_cn = "碎贝壳" if cat_bg == "shell" else "珊瑚枝"
                            if picked_ok:
                                if cat_bg == "shell":
                                    stats.shells += 1
                                else:
                                    stats.corals += 1
                                runtime.log(
                                    f"【定时捡贝壳和珊瑚枝】气泡OCR命中并拾取 {label_cn}（本轮：{stats.format_brief()}）。"
                                )
                            else:
                                runtime.log(
                                    f"【定时捡贝壳和珊瑚枝】气泡OCR交互后 {label_cn} 名牌仍在，暂不计入拾取并冷却重试。",
                                    detail=True,
                                )
                            _clear_active_item()
                            active_item_dist = 999.0
                            prev_seeking_item = False
                            prev_motion_frame = None
                            stall_ticks = 0
                            now_pk = task_time.monotonic()
                            last_tag_ocr_at = now_pk + 1.2
                            stall_grace_until = now_pk + 2.0
                            sprint_unlock_at = max(sprint_unlock_at, now_pk + 0.5)
                            continue

                # 4. 可选自动跳跃低矮障碍。
                if config.auto_jump and has_jump_prompt(frame) and (now - last_jump_at) >= JUMP_COOLDOWN_S:
                    _tap_binding(runtime, adapter, jump_b)
                    last_jump_at = now

                # 5. 每 6 秒轻压俯角，防止镜头缓慢抬起偏离最俯视。
                if (now - last_pitch_keep_at) >= PITCH_KEEP_INTERVAL_S:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                # 6. 双线融合循迹（紧贴雪/草↔干沙滩分界线 55/95px + 严禁涉水护栏）+ 全天候 CIE LAB 主动寻物靠近。
                desired_offset = lane_offset_px(config.beach_offset_px, stats.turnarounds)
                land_lane_offset = 55.0 if (stats.turnarounds % 2 == 0) else 95.0  # 紧贴雪/草分界线双道交替
                deep_ocean = segment_open_ocean(frame)
                ocean = segment_coastal_shore_water(frame, deep_mask=deep_ocean)
                land_side = "right" if ocean_side == "left" else "left"
                land_mask = segment_inland_edge_mask(frame, ocean_mask=ocean)
                sand_mask = segment_dry_sand_mask(frame, ocean_mask=ocean, land_mask=land_mask)
                pier_hit_now, _ = detect_pier_ramp_or_dock(frame)
                pier_seen_streak = (pier_seen_streak + 1) if pier_hit_now else 0
                land_edge = analyze_beach_land_edge(frame, land_side, desired_offset_px=land_lane_offset, land_mask=land_mask)
                has_land_now = land_edge.has_ahead_edge and land_edge.land_ratio >= 0.05
                recut_cooldown_s = 30.0 if last_recut_stalled else 18.0
                if has_land_now:
                    last_land_seen_at = now
                elif (
                    (not pier_hit_now)
                    and (now - last_land_seen_at) >= recut_cooldown_s
                    and (now - last_inland_recut_at) >= recut_cooldown_s
                    and (not prev_seeking_item)
                ):
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    last_inland_recut_at = now
                    _cut_inland_to_land_edge(ocean_side, probe_map=True, reason_tag=f"失线>={recut_cooldown_s:.0f}s重切")
                    last_land_seen_at = task_time.monotonic()
                    last_loop_at = last_land_seen_at
                    prev_motion_frame = None
                    stall_grace_until = max(stall_grace_until, last_land_seen_at + 1.8)
                    continue
                # 宽沙滩暂未看到雪/草分界线时把浪线偏移强拉至 >=360px，促使迅速向内陆靠近抓回分界线。
                coast_desired = max(desired_offset, 360.0) if (not land_edge.has_ahead_edge or land_edge.land_ratio < 0.04) else desired_offset
                coast = analyze_coastline(frame, ocean_side, desired_offset_px=coast_desired, ocean_mask=ocean)

                ahead_land_ratio = ahead_corridor_water_ratio(land_mask)
                ahead_water_ratio = ahead_corridor_water_ratio(ocean)
                feet_patch = ocean[380:480, 560:720] if ocean.size > 0 else ocean
                feet_water_ratio = float((feet_patch > 0).mean()) if feet_patch.size > 0 else 0.0
                guardrail_dx = 0
                if ahead_water_ratio >= 0.22 or feet_water_ratio >= 0.20:
                    # 严禁涉水（含夜间发光青绿浅海海草带）：优先立即朝内陆急转脱离水域。
                    guardrail_dx = 190 if ocean_side == "left" else -190
                elif ahead_land_ratio >= 0.42:
                    guardrail_dx = 150 if land_side == "left" else -150

                def _in_safe_sand_belt(cx: float, cy: float) -> bool:
                    # 贝壳自身非沙色：禁止只判单点 sand_mask[cy,cx]，改为统计外环半径 18..36px 的干沙占比 >= 0.35。
                    fh_s, fw_s = sand_mask.shape[:2]
                    if fh_s <= 0 or fw_s <= 0:
                        return False
                    in_cnt = 0
                    sand_cnt = 0
                    for rad in (20.0, 34.0):
                        for dcx, dcy in belt_dirs:
                            rx = int(round(cx + rad * dcx))
                            ry = int(round(cy + rad * dcy))
                            if 0 <= rx < fw_s and 0 <= ry < fh_s:
                                in_cnt += 1
                                if sand_mask[ry, rx] > 0:
                                    sand_cnt += 1
                    if in_cnt == 0 or (sand_cnt / float(in_cnt)) < 0.35:
                        return False
                    lx = land_edge.ahead_x if land_edge.has_ahead_edge else None
                    ox = coast.ahead_x if coast.has_ahead_coast else None
                    # 允许贝壳贴雪/草分界线生长（放宽至 lx±6px）；海洋侧严格保留 28px 防下海。
                    if lx is not None and ox is not None:
                        if land_side == "left":
                            return (lx - 6.0) <= cx <= (ox - 28.0)
                        return (ox + 28.0) <= cx <= (lx + 6.0)
                    elif lx is not None:
                        return cx >= (lx - 6.0) if land_side == "left" else cx <= (lx + 6.0)
                    elif ox is not None:
                        return cx <= (ox - 28.0) if ocean_side == "right" else cx >= (ox + 28.0)
                    return True

                rejected_item_spots = [sp for sp in rejected_item_spots if sp[2] > now]
                seeking_item = False
                near_item = False
                active_item_dist = 999.0
                glide_action = "normal"
                if guardrail_dx != 0:
                    _clear_active_item()
                    prev_seeking_item = False
                    relative_camera(runtime.controller, guardrail_dx, 0)
                elif (not pier_hit_now) and now >= skip_pickup_until and ahead_water_ratio < 0.22 and feet_water_ratio < 0.20:
                    cand_items = [
                        it
                        for it in detect_beach_collectibles(
                            frame, ocean_mask=ocean, land_mask=land_mask, sand_mask=sand_mask
                        )
                        if 65.0 <= it.cy <= 590.0
                        and it.dist_to_player <= 480.0
                        and _in_safe_sand_belt(it.cx, it.cy)
                        and not any(
                            ((it.cx - rx) ** 2 + (it.cy - ry) ** 2) <= (90.0 ** 2)
                            for rx, ry, _ in rejected_item_spots
                        )
                    ]
                    if cand_items:
                        tgt = cand_items[0]
                        same_by_comp = (
                            active_item_xy is not None
                            and math.hypot(tgt.cx - active_item_xy[0], tgt.cy - active_item_xy[1]) <= 140.0
                        )
                        same_by_raw = (
                            active_item_raw_xy is not None
                            and math.hypot(tgt.cx - active_item_raw_xy[0], tgt.cy - active_item_raw_xy[1]) <= 55.0
                        )
                        if active_item_xy is None or (not same_by_comp and not same_by_raw):
                            active_item_xy = (tgt.cx, tgt.cy)
                            active_item_raw_xy = (tgt.cx, tgt.cy)
                            active_item_cum_yaw = 0.0
                            active_item_started_at = now
                            active_item_anchor_xy = (tgt.cx, tgt.cy)
                            active_item_anchor_walk = walk_time
                            if (now - last_item_log_at) >= 2.0:
                                last_item_log_at = now
                                runtime.log(
                                    f"【定时捡贝壳和珊瑚枝】发现疑似贝壳/珊瑚（位置 {tgt.cx:.0f},{tgt.cy:.0f}，显著度 {tgt.saliency:.0f}），转向靠近识别。"
                                )
                        elif (
                            active_item_raw_xy is not None
                            and abs(active_item_cum_yaw) >= 280.0
                            and math.hypot(tgt.cx - active_item_raw_xy[0], tgt.cy - active_item_raw_xy[1]) <= 65.0
                        ):
                            # 旋转不变屏边 HUD/信标防抖：累计主动转向 >=280px (~45°) 后仍贴在原屏位 ±65px 内，
                            # 必为屏边/悬浮 UI（如青色/黄色任务追踪 ◎ 信标）而非 3D 地面贝壳，立即拉黑 25s。
                            runtime.log(
                                f"【定时捡贝壳和珊瑚枝】目标（{tgt.cx:.0f},{tgt.cy:.0f}）累计转向 {abs(active_item_cum_yaw):.0f}px "
                                "后仍停在原屏位，疑似屏边 UI/追踪信标，已忽略 25s。",
                                detail=True,
                            )
                            rejected_item_spots.append((tgt.cx, tgt.cy, now + 25.0))
                            rejected_item_spots.append((active_item_raw_xy[0], active_item_raw_xy[1], now + 25.0))
                            _clear_active_item()
                        elif (
                            active_item_anchor_xy is not None
                            and (walk_time - active_item_anchor_walk) >= 2.0
                            and math.hypot(tgt.cx - active_item_anchor_xy[0], tgt.cy - active_item_anchor_xy[1]) < 26.0
                        ):
                            # 随身道具防抖：持续走路 >=2.0s 目标相对角色画面坐标几乎不动且未出 [F]，拉黑 18s 放弃。
                            runtime.log(
                                f"【定时捡贝壳和珊瑚枝】目标（{tgt.cx:.0f},{tgt.cy:.0f}）行走 2s 相对位置未变，疑似随身道具已忽略。",
                                detail=True,
                            )
                            rejected_item_spots.append((tgt.cx, tgt.cy, now + 18.0))
                            _clear_active_item()
                        elif (now - active_item_started_at) >= 4.2:
                            rejected_item_spots.append((active_item_xy[0], active_item_xy[1], now + 18.0))
                            rejected_item_spots.append((tgt.cx, tgt.cy, now + 18.0))
                            _clear_active_item()
                        if active_item_xy is not None:
                            seeking_item = True
                            active_item_dist = float(tgt.dist_to_player)
                            near_item = active_item_dist < 195.0
                            bridge_state.lost_coast_ticks = 0
                            item_err = tgt.cx - 640.0
                            dx_it = 0
                            if abs(item_err) > 210.0:
                                # 目标横向偏角过大：先短停 W 原地转向对准再前进，消除绕圈抖动。
                                if walking:
                                    adapter._up(fwd_b)
                                    walking = False
                                dx_it = int(max(-135, min(135, round(item_err * 0.26))))
                                if abs(dx_it) >= 12:
                                    relative_camera(runtime.controller, dx_it, 0)
                                    active_item_cum_yaw += float(dx_it)
                                active_item_xy = (tgt.cx - dx_it * 1.1, tgt.cy)
                                prev_seeking_item = True
                                prev_motion_frame = None
                                runtime.sleep(0.08)
                                continue
                            if abs(item_err) > 24.0:
                                dx_it = int(max(-135, min(135, round(item_err * 0.26))))
                                if abs(dx_it) >= 12:
                                    relative_camera(runtime.controller, dx_it, 0)
                                    active_item_cum_yaw += float(dx_it)
                            # 补偿本帧主动转向带来的屏幕水平偏移，防止被误判为新目标重置计时器/刷屏。
                            active_item_xy = (tgt.cx - dx_it * 1.1, tgt.cy)
                    elif ocr_seek_xy is not None:
                        seeking_item = True
                        active_item_dist = math.hypot(ocr_seek_xy[0] - 640.0, ocr_seek_xy[1] - 405.0)
                        near_item = active_item_dist < 195.0
                        bridge_state.lost_coast_ticks = 0
                        item_err = ocr_seek_xy[0] - 640.0
                        dx_it = 0
                        if abs(item_err) > 24.0:
                            dx_it = int(max(-135, min(135, round(item_err * 0.26))))
                            if abs(dx_it) >= 12:
                                relative_camera(runtime.controller, dx_it, 0)
                        active_item_xy = (ocr_seek_xy[0] - dx_it * 1.1, ocr_seek_xy[1])
                    else:
                        _clear_active_item()
                else:
                    _clear_active_item()
                prev_seeking_item = seeking_item

                want_pier_bypass_now = (
                    pier_seen_streak >= 2
                    and (now - last_pier_bypass_at) >= 10.0
                    and now >= bridge_state.bridge_glide_lock_until
                )
                use_land_primary = (
                    (not want_pier_bypass_now)
                    and guardrail_dx == 0
                    and (not seeking_item)
                    and land_edge.has_ahead_edge
                    and land_edge.land_ratio >= 0.05
                    and land_edge.ahead_x is not None
                    and ahead_corridor_water_ratio(deep_ocean) <= 0.35
                )
                if use_land_primary:
                    bridge_state.lost_coast_ticks = 0
                    lx_blend = (
                        0.72 * float(land_edge.ahead_x) + 0.28 * float(land_edge.side_x)
                        if land_edge.side_x is not None
                        else float(land_edge.ahead_x)
                    )
                    ox_ref = float(coast.ahead_x) if (coast.has_ahead_coast and coast.ahead_x is not None) else None
                    eff_off = compute_safe_beach_offset(land_side, lx_blend, ox_ref, land_lane_offset)
                    target_walk_x = (lx_blend + eff_off) if land_side == "left" else (lx_blend - eff_off)
                    err_x = target_walk_x - 640.0
                    if abs(err_x) > 215.0:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        dx = int(max(-260, min(260, round(err_x * 0.40))))
                        relative_camera(runtime.controller, dx, 0)
                        last_err_x = err_x
                        prev_motion_frame = None
                        runtime.sleep(0.10)
                        continue
                    if abs(err_x) > 38.0:
                        gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                        dx = int(max(-145, min(145, round(err_x * gain))))
                        if abs(dx) >= 12:
                            relative_camera(runtime.controller, dx, 0)
                    last_err_x = err_x
                elif (not want_pier_bypass_now) and guardrail_dx == 0 and not seeking_item:
                    glide_action = evaluate_bridge_glide(
                        bridge_state, coast, ocean_side, ocean, now=now, walking=walking
                    )
                    if glide_action == "turn_around":
                        walking = False
                        next_offset = lane_offset_px(config.beach_offset_px, stats.turnarounds + 1)
                        ocean_side = _turn_around(
                            runtime, adapter, ocean_side, desired_offset_px=next_offset,
                            segment_open_ocean_fn=segment_coastal_shore_water,
                            analyze_coastline_fn=analyze_coastline,
                            relative_camera_fn=relative_camera,
                            corridor_mask_fn=segment_open_ocean,
                        )
                        stats.turnarounds += 1
                        now_gl = task_time.monotonic()
                        last_t = max(0.0, bridge_state.last_turn_walk)
                        count_true = (walk_time - last_t) >= 18.0
                        bridge_state.on_turn_around(now_gl, walk_time=walk_time, count_as_true=count_true)
                        stall_ticks = 0
                        boulder_wall_streak = 0
                        place_history.clear()
                        place_warned = False
                        prev_motion_frame = None
                        rejected_item_spots.clear()
                        _clear_active_item()
                        stall_grace_until = now_gl + 3.5
                        sprint_unlock_at = now_gl + 0.5
                        continue
                    if glide_action == "search":
                        search_dx = -130 if ocean_side == "left" else 130
                        relative_camera(runtime.controller, search_dx, 0)
                        runtime.sleep(0.10)
                        continue
                    if glide_action == "normal":
                        err_x = coast.steer_err_x
                        if abs(err_x) > 215.0:
                            if walking:
                                adapter._up(fwd_b)
                                walking = False
                            dx = int(max(-260, min(260, round(err_x * 0.40))))
                            relative_camera(runtime.controller, dx, 0)
                            last_err_x = err_x
                            prev_motion_frame = None
                            runtime.sleep(0.10)
                            continue
                        if abs(err_x) > 38.0:
                            gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                            dx = int(max(-145, min(145, round(err_x * gain))))
                            if abs(dx) >= 12:
                                relative_camera(runtime.controller, dx, 0)
                        last_err_x = err_x

                # 绝不再按纯时间 `record_clean_walk` 清零 `bypass_stage`（顶着斜礁石滑行会误清零），
                # 改为仅在下方 ORB 里程计 `update_progress_anchor` 实证前进后清零。
                if not want_pier_bypass_now and not walking:
                    adapter._down(fwd_b)
                    walking = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0

                want_sprint = (
                    walking
                    and stall_ticks == 0
                    and (not seeking_item)
                    and (not near_item)
                    and (now >= sprint_unlock_at)
                )
                last_sprint_toggle_at = ensure_patrol_sprint(
                    runtime,
                    adapter,
                    frame,
                    now=now,
                    last_toggle_at=last_sprint_toggle_at,
                    want_sprint=want_sprint,
                    min_interval_s=0.35 if seeking_item else 1.8,
                )

                # 7. 严格优先级：木栈桥主动闭环绕过 > 主动秒判尽头巨石墙 > 双尺度卡阻检测。
                trigger_turnaround = False
                force_turnaround = False
                pier_already_tried = False
                pier_deadlock_turn = False
                fast_wall_triggered = False
                curr_feat = None
                if (
                    pier_seen_streak >= 2
                    and (now - last_pier_bypass_at) >= 10.0
                    and now >= bridge_state.bridge_glide_lock_until
                ):
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    pier_seen_streak = 0
                    fast_wall_streak = 0
                    runtime.log("【定时捡贝壳和珊瑚枝】识别到海边木栈桥（非海岸尽头），开始闭环向内陆绕过坡道端头……")
                    pier_ok, walking_pb = try_bypass_wooden_pier(
                        runtime,
                        adapter,
                        bridge_state,
                        ocean_side,
                        is_pier_fn=detect_pier_ramp_or_dock,
                        canopy_fn=detect_pier_umbrella_canopy,
                        segment_fn=segment_coastal_shore_water,
                        land_fn=segment_inland_edge_mask,
                        sand_fn=lambda im, wm, lm: segment_dry_sand_mask(im, ocean_mask=wm, land_mask=lm),
                        motion_fn=coastal_scene_motion,
                        jump_check_fn=has_jump_prompt,
                        auto_jump=config.auto_jump,
                        label="定时捡贝壳和珊瑚枝",
                    )
                    pier_already_tried = True
                    now_pb = task_time.monotonic()
                    last_pier_bypass_at = now_pb
                    if runtime.stopped:
                        break
                    if pier_ok:
                        walking = walking_pb
                        stall_ticks = 0
                        boulder_wall_streak = 0
                        place_history.clear()
                        place_warned = False
                        prev_motion_frame = None
                        last_loop_at = now_pb
                        stall_grace_until = max(stall_grace_until, now_pb + 2.0)
                        sprint_unlock_at = max(sprint_unlock_at, now_pb + 0.6)
                        continue
                    trigger_turnaround = True
                    force_turnaround = True
                    pier_deadlock_turn = True

                # 正常行走主动秒判海岸尽头巨石墙（每 0.35s 采检，连续 2 帧阻挡率 >=78% 立即 180° 掉头，不等 4.4s 卡死）。
                if (
                    not trigger_turnaround
                    and walking
                    and (not pier_hit_now)
                    and glide_action != "glide"
                    and now >= bridge_state.bridge_glide_lock_until
                    and now >= bridge_state.post_turn_grace_until
                ):
                    if (now - last_fast_wall_at) >= 0.35:
                        last_fast_wall_at = now
                        fw_hit, fw_blk = has_ahead_boulder_wall(
                            frame, ocean_mask=ocean, land_mask=land_mask,
                            sand_mask=sand_mask, deep_ocean_mask=deep_ocean,
                        )
                        if fw_hit and fw_blk >= 0.78:
                            fast_wall_streak += 1
                            if fast_wall_streak >= 2:
                                if walking:
                                    adapter._up(fwd_b)
                                    walking = False
                                runtime.log(
                                    f"【定时捡贝壳和珊瑚枝】前方识别到海岸尽头巨石墙（阻挡率 {fw_blk:.0%}），立即 180° 掉头。"
                                )
                                fast_wall_streak = 0
                                trigger_turnaround = True
                                force_turnaround = True
                                fast_wall_triggered = True
                        else:
                            fast_wall_streak = 0
                else:
                    fast_wall_streak = 0

                if trigger_turnaround:
                    pass
                elif now < stall_grace_until:
                    prev_motion_frame = frame
                    boulder_wall_streak = 0
                    prev_motion_at = now
                    place_history.clear()
                    last_place_sample_walk = walk_time
                    place_warned = False
                    stall_ticks = 0
                else:
                    if not place_history or (walk_time - last_place_sample_walk) >= 0.85:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                        if bridge_state.origin_feat is None and walk_time >= 2.5 and curr_feat.descriptors is not None:
                            bridge_state.origin_feat = curr_feat
                        elif check_origin_revisit(
                            bridge_state, walk_time, curr_feat, match_shore_progress, patrol_mode=config.patrol_mode
                        ):
                            stats.reason = "环岛全海岸巡逻一周"
                            runtime.log("已完成环岛全海岸线巡逻一周，本阶段正常结束。")
                            break
                        has_history_window = False
                        stagnant = False
                        for old_wt, old_feat in place_history:
                            dt_w = walk_time - old_wt
                            if dt_w < 2.4:
                                continue
                            has_history_window = True
                            matched, _, dy_px, _, _ = match_shore_progress(old_feat, curr_feat)
                            if matched and (dy_px / dt_w) <= 20.0:
                                stagnant = True
                                break
                        hard_stall, _ = update_progress_anchor(
                            bridge_state,
                            walk_time,
                            curr_feat,
                            match_shore_progress,
                            stagnant_now=stagnant,
                            has_history_window=has_history_window,
                        )
                        if hard_stall:
                            runtime.log(
                                f"【定时捡贝壳和珊瑚枝】长基线地标持续滞留原地（纯行走 {walk_time - bridge_state.progress_anchor_walk:.1f}s 未前进），直接掉头折返。",
                                detail=True,
                            )
                            trigger_turnaround = True
                            force_turnaround = True
                        elif stagnant:
                            if place_warned:
                                trigger_turnaround = True
                            else:
                                place_warned = True
                        else:
                            place_warned = False
                        place_history.append((walk_time, curr_feat))
                        place_history = [item for item in place_history if (walk_time - item[0]) <= 7.5]
                        last_place_sample_walk = walk_time

                    if not trigger_turnaround:
                        if prev_motion_frame is None:
                            prev_motion_frame = frame
                            prev_motion_at = now
                        elif (now - prev_motion_at) >= 0.40:
                            motion = coastal_scene_motion(
                                prev_motion_frame, frame, ocean_side=ocean_side, ocean_mask=ocean
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            if motion < 1.8 or (not coast.has_ahead_coast and motion < 2.8):
                                stall_ticks += 1
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                    # 非过桥态预判正前方巨型礁石横墙（复用已算好的掩码 <0.2ms）。
                    if glide_action == "glide":
                        boulder_wall_streak = 0
                    else:
                        wall_hit, wall_blk = has_ahead_boulder_wall(
                            frame, ocean_mask=ocean, land_mask=land_mask,
                            sand_mask=sand_mask, deep_ocean_mask=deep_ocean,
                        )
                        boulder_wall_streak = (boulder_wall_streak + 1) if wall_hit else 0
                        if not trigger_turnaround and boulder_wall_streak >= 4 and stall_ticks >= 2:
                            runtime.log(
                                f"【定时捡贝壳和珊瑚枝】正前方持续检测到巨型礁石横墙（阻挡率 {wall_blk:.0%}），跳过绕障直接掉头。",
                                detail=True,
                            )
                            trigger_turnaround = True
                            force_turnaround = True

                if trigger_turnaround:
                    is_pier_frame = bool(pier_hit_now or detect_pier_ramp_or_dock(frame)[0])
                    if (not is_pier_frame) and (not force_turnaround) and glide_action != "glide":
                        wall_hit, wall_blk = has_ahead_boulder_wall(
                            frame, ocean_mask=ocean, land_mask=land_mask,
                            sand_mask=sand_mask, deep_ocean_mask=deep_ocean,
                        )
                        if wall_hit:
                            runtime.log(
                                f"【定时捡贝壳和珊瑚枝】卡阻点正前方为巨型礁石横墙（阻挡率 {wall_blk:.0%}），跳过第 1 阶内陆绕障直接 180° 掉头。",
                                detail=True,
                            )
                            force_turnaround = True
                    if curr_feat is None:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                    if (not is_pier_frame) and (not force_turnaround) and should_skip_bypass_on_wall(
                        bridge_state, curr_feat, match_shore_progress
                    ):
                        runtime.log(
                            "【定时捡贝壳和珊瑚枝】第 1 阶绕障后仍停留在同一礁石/悬崖墙前（未产生有效纵向前进），直接 180° 掉头折返。",
                            detail=True,
                        )
                        force_turnaround = True
                    prev_probe_at = map_tracker.last_probe_at
                    prev_disabled_until = map_tracker.disabled_until
                    prev_vw_pk = bool(getattr(map_tracker, "visited_west_end", False))
                    force_turnaround, curr_map_xy = probe_map_stall_decision(
                        runtime, adapter, map_tracker, bridge_state, ocean_side,
                        now=task_time.monotonic(), force_turnaround=force_turnaround,
                        label="定时捡贝壳和珊瑚枝",
                        is_pier_frame=is_pier_frame,
                        allow_force_probe=(fast_wall_triggered and config.patrol_mode == "single_pass"),
                    )
                    if runtime.stopped:
                        break
                    map_probed_pk = (
                        not map_tracker.disabled_star_sea
                        and (
                            curr_map_xy is not None
                            or (
                                map_tracker.last_probe_at != prev_probe_at
                                and map_tracker.disabled_until <= prev_disabled_until
                            )
                        )
                    )
                    if map_probed_pk:
                        _pitch_to_top_down(runtime, adapter, relative_camera, steps=2, dy_step=160)
                        if runtime.stopped:
                            break
                    ci_turn = getattr(map_tracker, "last_coast_info", None) if curr_map_xy is not None else None
                    is_pier_map = bool(ci_turn is not None and getattr(ci_turn, "is_near_pier", False))
                    is_pier_zone = is_pier_frame or is_pier_map
                    if is_pier_zone and not prev_vw_pk and hasattr(map_tracker, "visited_west_end"):
                        map_tracker.visited_west_end = False
                    if ci_turn is not None and ci_turn.is_south_coast_visible:
                        if is_pier_zone:
                            runtime.log("【定时捡贝壳和珊瑚枝】卡阻点位于木栈桥区域（非海岸尽头），忽略尽头掉头与 dead_end 拦截。", detail=True)
                        else:
                            if ci_turn.near_west_end:
                                runtime.log("【定时捡贝壳和珊瑚枝】卡阻折返点确认（地图确认已达西尽头）。")
                            elif ci_turn.near_east_end:
                                runtime.log("【定时捡贝壳和珊瑚枝】卡阻折返点确认（地图确认已达东尽头）。")
                            if not force_turnaround and is_heading_into_coast_end(ocean_side, ci_turn):
                                runtime.log(
                                    "【定时捡贝壳和珊瑚枝】地图确认正朝海岸尽头墙前进，跳过绕桥直接 180° 掉头。",
                                    detail=True,
                                )
                                force_turnaround = True
                    if curr_map_xy is not None and map_tracker.last_probe_at != prev_probe_at:
                        if (
                            last_stall_map_xy is not None
                            and math.hypot(curr_map_xy[0] - last_stall_map_xy[0], curr_map_xy[1] - last_stall_map_xy[1]) < 26.0
                        ):
                            same_map_stall_streak += 1
                        else:
                            same_map_stall_streak = 1
                        last_stall_map_xy = curr_map_xy
                        if same_map_stall_streak >= 2:
                            pier_deadlock_turn = True
                            if not force_turnaround:
                                runtime.log(
                                    "【定时捡贝壳和珊瑚枝】同一地图坐标（<26px）连续 2 次卡阻未脱离，强制立即 180° 掉头。",
                                    detail=True,
                                )
                                force_turnaround = True
                    # 若已钻入遮阳伞或地图滩位 t_beach > 0.85（超出黄沙带南缘进入海/码头），
                    # 先向北撤离；若已触发保底掉头（同点死锁或朝尽头），撤离后继续 180° 掉头绝不死循环。
                    off_south_edge = (
                        ci_turn is not None
                        and ci_turn.is_south_coast_visible
                        and ci_turn.t_beach is not None
                        and ci_turn.t_beach > 0.85
                    )
                    if detect_pier_umbrella_canopy(frame)[0] or off_south_edge:
                        _retreat_from_pier(
                            "【定时捡贝壳和珊瑚枝】检测到误入栈桥遮阳伞或超出南缘（t_beach>0.85），跳过绕障直接向内陆干沙滩撤离。",
                            back_s=1.1,
                            walk_s=1.4,
                        )
                        if not (pier_deadlock_turn or (force_turnaround and not is_pier_zone)):
                            _cut_inland_to_land_edge(ocean_side, probe_map=False, reason_tag="南缘/码头撤回")
                            last_land_seen_at = task_time.monotonic()
                            last_loop_at = last_land_seen_at
                            place_history.clear()
                            place_warned = False
                            boulder_wall_streak = 0
                            fast_wall_streak = 0
                            continue
                    bypassed, walking_after = (False, False)
                    if is_pier_zone and (not pier_already_tried) and (not pier_deadlock_turn):
                        runtime.log("【定时捡贝壳和珊瑚枝】识别到海边木栈桥（非海岸尽头），开始闭环向内陆绕过坡道端头……")
                        bypassed, walking_after = try_bypass_wooden_pier(
                            runtime,
                            adapter,
                            bridge_state,
                            ocean_side,
                            is_pier_fn=detect_pier_ramp_or_dock,
                            canopy_fn=detect_pier_umbrella_canopy,
                            segment_fn=segment_coastal_shore_water,
                            land_fn=segment_inland_edge_mask,
                            sand_fn=lambda im, wm, lm: segment_dry_sand_mask(im, ocean_mask=wm, land_mask=lm),
                            motion_fn=coastal_scene_motion,
                            jump_check_fn=has_jump_prompt,
                            auto_jump=config.auto_jump,
                            label="定时捡贝壳和珊瑚枝",
                        )
                        last_pier_bypass_at = task_time.monotonic()
                        pier_seen_streak = 0
                    elif (not is_pier_zone) and (not force_turnaround):
                        if bridge_state.bypass_stage == 0 and getattr(curr_feat, "descriptors", None) is not None:
                            bridge_state.bypass_anchor_feat = curr_feat
                        bypassed, walking_after = try_bypass_coastal_obstacle(
                            runtime, adapter, bridge_state, ocean_side,
                            segment_fn=segment_coastal_shore_water, motion_fn=coastal_scene_motion,
                            jump_check_fn=has_jump_prompt, auto_jump=config.auto_jump,
                        )
                    stall_ticks = 0
                    boulder_wall_streak = 0
                    fast_wall_streak = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    if bypassed:
                        walking = walking_after
                        now_bp = task_time.monotonic()
                        stall_grace_until = now_bp + 1.4
                        sprint_unlock_at = now_bp + 0.5
                        continue
                    walking = False
                    escaped_pp = handle_turnaround_ping_pong(
                        runtime, adapter, map_tracker, bridge_state, ocean_side,
                        walk_time=walk_time, now=task_time.monotonic(), curr_xy=curr_map_xy,
                        segment_fn=segment_open_ocean, relative_camera_fn=relative_camera,
                        land_fn=segment_inland_edge_mask,
                        jump_check_fn=has_jump_prompt, auto_jump=config.auto_jump,
                        label="定时捡贝壳和珊瑚枝",
                        # 南海岸可见时仅真东西双端尽头写入 dead_ends，防止中段卡阻被误记为永久尽头。
                        record_dead_end=(not is_pier_zone) and (
                            bool(ci_turn.near_west_end or ci_turn.near_east_end)
                            if (ci_turn is not None and ci_turn.is_south_coast_visible)
                            else True
                        ),
                    )
                    if runtime.stopped:
                        break
                    next_offset = lane_offset_px(config.beach_offset_px, stats.turnarounds + 1)
                    ocean_side = _turn_around(
                        runtime, adapter, ocean_side, desired_offset_px=next_offset,
                        segment_open_ocean_fn=segment_coastal_shore_water,
                        analyze_coastline_fn=analyze_coastline,
                        relative_camera_fn=relative_camera,
                        corridor_mask_fn=segment_open_ocean,
                    )
                    stats.turnarounds += 1
                    now_ta = task_time.monotonic()
                    count_true_pk = (not escaped_pp) and (not is_pier_zone)
                    if _should_suppress_single_pass_turn(
                        count_true=count_true_pk,
                        patrol_mode=config.patrol_mode,
                        true_turnarounds=bridge_state.true_turnarounds,
                        coast_info=ci_turn,
                        visited_west_end=bool(getattr(map_tracker, "visited_west_end", False)),
                        visited_east_end=bool(getattr(map_tracker, "visited_east_end", False)),
                        suppressed_turns=map_suppressed_turns,
                    ):
                        count_true_pk = False
                        map_suppressed_turns += 1
                        runtime.log(
                            f"【定时捡贝壳和珊瑚枝】地图显示尚未完成东西双端覆盖（抑制 {map_suppressed_turns}/2），本次折返不计入往返完成次数。",
                            detail=True,
                        )
                    bridge_state.on_turn_around(now_ta, walk_time=walk_time, count_as_true=count_true_pk)
                    last_stall_map_xy = None
                    same_map_stall_streak = 0
                    pier_seen_streak = 0
                    rejected_item_spots.clear()
                    _clear_active_item()
                    stall_grace_until = now_ta + 3.0
                    sprint_unlock_at = now_ta + 0.5
                    continue

                runtime.sleep(0.08)
        finally:
            adapter.release()

        if runtime.stopped and not stats.reason:
            stats.stop_all = True
            stats.reason = "收到手动停止信号"
        return stats

    def run(self, context, argv):
        from daily.runtime import Runtime

        runtime = Runtime(context, allow_background=True)
        try:
            config = parse_coastal_pickup_params(argv.custom_action_param)
        except ValueError as err:
            runtime.log(f"【定时捡贝壳和珊瑚枝】参数无效：{err}")
            return False

        adapter = runtime._foreground_input()
        total = _CycleStats()
        cycle_idx = 0
        succeeded = True
        try:
            while not runtime.stopped:
                cycle_idx += 1
                cycle = _CycleStats()
                try:
                    self._run_patrol_cycle(runtime, adapter, config, cycle_idx, stats=cycle)
                finally:
                    # 即使在巡滩中途被 TaskStopped 手动停止，也先累加本轮已拾取数量再汇总日志。
                    total.shells += cycle.shells
                    total.corals += cycle.corals
                    total.others += cycle.others
                    total.turnarounds += cycle.turnarounds
                    adapter.release()

                runtime.log(
                    f"【定时捡贝壳和珊瑚枝】第 {cycle_idx} 轮结束（{cycle.reason or '完成'}）："
                    f"本轮 {cycle.format_brief()}；累计 {total.format_brief()}。"
                )

                if cycle.failed:
                    succeeded = False
                    break
                if cycle.stop_all or runtime.stopped:
                    succeeded = not runtime.stopped or (total.shells + total.corals + total.others) > 0
                    break
                if config.patrol_mode in ("single_pass", "one_way"):
                    runtime.log(f"【定时捡贝壳和珊瑚枝】单趟巡滩完成，跳过轮间等待交棒下一任务（累计：{total.format_brief()}）。")
                    break
                if config.patrol_minutes <= 0.0:
                    break
                if config.max_cycles > 0 and cycle_idx >= config.max_cycles:
                    runtime.log(f"【定时捡贝壳和珊瑚枝】已完成全部 {config.max_cycles} 轮巡滩（累计：{total.format_brief()}）。")
                    break

                if config.interval_minutes > 0.0:
                    runtime.log(
                        f"【定时捡贝壳和珊瑚枝】将在 {config.interval_minutes:g} 分钟后自动开始第 {cycle_idx + 1} 轮，"
                        "等待期间可切出窗口。"
                    )
                    # 轮间等待不要求游戏保持前台，仅轮询 runtime.stopped。
                    if not wait_pickup_interval(
                        config.interval_minutes,
                        is_stopped=lambda: runtime.stopped,
                        log_fn=runtime.log,
                    ):
                        runtime.log(f"【定时捡贝壳和珊瑚枝】等待期间收到停止信号（累计：{total.format_brief()}）。")
                        succeeded = (total.shells + total.corals + total.others) > 0
                        break
        except TaskStopped:
            adapter.release()
            runtime.log(f"【定时捡贝壳和珊瑚枝】已手动停止（累计：{total.format_brief()}）。")
            raise
        finally:
            adapter.release()

        return succeeded

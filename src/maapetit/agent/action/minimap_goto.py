"""小地图实时定点寻路动作（`maapetit.minimap_goto`）。

支持在小地图上任意点击目标坐标（或通过任务参数写入 `cache/runtime/minimap_nav_target.json`）：
1. 支持零 60 步拼接的纯缓存地图直启（`use_game_cache=True` / 无 `pano.png`），同时完整保留既有建图底图与实时预览 UI；
2. 自动打开 `M` 大地图通过 16×16 加载网格相位锁（热定位）/ 缓存地形轮廓（冷启动）闭环定位角色当前位置；
3. 具备本地 `NVDB` 时优先使用原生 3D 连续多边形对偶图 + SSFA 漏斗拉直 + 动态封边绕行（缺失时回退 2.5D 加权 A*）；
4. 默认固定视角 8 向 WASD（0 次高频转镜），接入 `SparseLkMotionMonitor` 撞墙/滑墙监督与 `[␣]` 视觉触发定时跨阶跳跃。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from maa.custom_action import CustomAction

from maapetit.agent.img_types import Frame
from maapetit.agent.game_view import horizontal_scale_of
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.jump_vision import has_jump_prompt
from maapetit.agent.navigation._panorama_spherical import clamp_reprobe_grid
from maapetit.agent.navigation.air_wall import AirWallAssessment, BarrierKind, DynamicAirWallTracker
from maapetit.agent.navigation.coordinates import IslandCoordinateMapper, IslandElevationProvider
from maapetit.agent.navigation.game_cache import WorldGrid, discover_game_cache
from maapetit.agent.navigation.game_cache_map import (
    AmbiguousGameCacheAccountError,
    account_cache_tag,
    build_cache_bundle,
    compute_btid_inland_water_mask,
    make_cache_island_id,
    resolve_active_cache_uid,
)
from maapetit.agent.navigation.island_cache import IslandCacheStore, load_player_name
from maapetit.agent.navigation.jump_edges import HeightTerrain, build_grid_terrain
from maapetit.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from maapetit.agent.navigation.map_session import MapViewSession, close_map_safe
from maapetit.agent.navigation.metric_field import MetricField
from maapetit.agent.navigation.minimap_bridge import MinimapStatePublisher, read_minimap_nav_target
from maapetit.agent.navigation.models import GameWindowClosed, MapCheckpointDensity
from maapetit.agent.navigation.motion import JumpThrottler, execute_timed_step_jump, pitch_to_top_down
from maapetit.agent.navigation.navmesh_planner import (
    NavMeshGraph,
    plan_navmesh_path,
    quantize_8way_camera_cmd,
)
from maapetit.agent.navigation.odometry import (
    MotionVerdict,
    OnlineSpeedEstimator,
    SparseLkMotionMonitor,
    StallDetector,
    VisualOdometry2D,
    scene_motion,
)
from maapetit.agent.navigation.positioning import resolve_map_checkpoint_density, resolve_position_calibration_mode
from maapetit.agent.navigation.pose_fusion import (
    PoseConfig,
    PoseEstimator2D,
    apply_checkpoint_density_to_pose_config,
    reprobe_player_on_map,
)
from maapetit.agent.navigation.terrain_cost import (
    TERRAIN_BUILDING,
    TERRAIN_CLIFF_1,
    TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW,
    TERRAIN_WATER_DEEP,
    _apply_hazard_soft_buffer,
)
from maapetit.agent.navigation.time_cost_planner import (
    ContinuousVectorModulator,
    DeadReckoningKinematics,
    MotionProfile,
)
from maapetit.agent.navigation.weighted_grid import WeightedPath, WeightedTraversableGrid, weighted_astar_plan
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped

from ._island_flat import attach_terrain_from_meta


@dataclass(frozen=True)
class MinimapGotoResult:
    """小地图定点寻路执行结果。"""

    succeeded: bool
    island_id: str = ""
    reached_targets: int = 0
    final_xy: tuple[float, float] | None = None
    reason: str = ""


def _angle_diff_deg(a: float, b: float) -> float:
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.degrees(math.atan2(float(x1) - float(x0), -(float(y1) - float(y0)))) % 360.0


def _cell_desc(
    grid: WeightedTraversableGrid, wg: WorldGrid | None, x: float, y: float,
) -> str:
    col, row = grid.world_to_cell(x, y)
    parts = [f"格({col},{row})"]
    if wg is not None:
        gx = wg.gx_min + col
        gz = wg.gz_min + wg.height - 1 - row
        parts.append(f"区块({gx},{gz})")
    if grid.terrain is not None:
        th, tw = grid.terrain.height.shape
        if 0 <= row < th and 0 <= col < tw:
            hv = float(grid.terrain.height[row, col])
            if math.isfinite(hv):
                parts.append(f"h={hv:+.2f}m")
    return " ".join(parts)


def _path_length_meters(path: WeightedPath, px_per_meter: float) -> float:
    wps = path.waypoints
    if len(wps) < 2:
        return 0.0
    px_len = sum(
        math.hypot(wps[i + 1].x - wps[i].x, wps[i + 1].y - wps[i].y)
        for i in range(len(wps) - 1)
    )
    return px_len / max(1e-3, float(px_per_meter))


def _remaining_meters(
    px: float, py: float, wps: tuple[Any, ...], wp_idx: int, px_per_meter: float,
) -> float:
    if not wps or wp_idx >= len(wps):
        return 0.0
    total_px = math.hypot(wps[wp_idx].x - px, wps[wp_idx].y - py)
    for i in range(wp_idx, len(wps) - 1):
        total_px += math.hypot(wps[i + 1].x - wps[i].x, wps[i + 1].y - wps[i].y)
    return total_px / max(1e-3, float(px_per_meter))


def _build_clearance_map_cells(grid: WeightedTraversableGrid) -> NDArray[np.float32]:
    """预计算可通行栅格到最近不可行障碍/深海/悬崖的欧氏净空距离图（单位：格）。"""
    walkable = np.isfinite(grid.cost) & (grid.terrain_code != TERRAIN_WATER_DEEP)
    if not np.any(walkable):
        return np.zeros(grid.shape, dtype=np.float32)
    return cv2.distanceTransform(walkable.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def _estimate_corridor_clearance_cells(
    clearance_map: NDArray[np.float32],
    grid: WeightedTraversableGrid,
    cur_x: float,
    cur_y: float,
    wps: tuple[Any, ...],
    wp_idx: int,
    *,
    lookahead_m: float = 12.0,
    px_per_m: float = 53.33,
) -> float:
    """沿前方 `lookahead_m` 路径采样障碍净空 25 分位数（格），避免单个绕角顶点把整条开阔走廊压成窄廊。"""
    gh, gw = clearance_map.shape[:2]
    if gh == 0 or gw == 0 or not wps or wp_idx >= len(wps):
        return 2.0
    samples: list[float] = []
    rem_px = max(1.0, float(lookahead_m) * max(1.0, float(px_per_m)))
    px0, py0 = float(cur_x), float(cur_y)
    step_px = max(4.0, float(grid.resolution_px) * 0.5)
    for idx in range(wp_idx, len(wps)):
        px1, py1 = float(wps[idx].x), float(wps[idx].y)
        seg = math.hypot(px1 - px0, py1 - py0)
        if seg <= 1e-6:
            continue
        take = min(seg, rem_px)
        n_steps = max(1, int(math.ceil(take / step_px)))
        for k in range(n_steps + 1):
            frac = (take * (k / n_steps)) / seg
            sx = px0 + (px1 - px0) * frac
            sy = py0 + (py1 - py0) * frac
            cc, cr = grid.world_to_cell(sx, sy)
            if 0 <= cr < gh and 0 <= cc < gw:
                val = float(clearance_map[cr, cc])
                if math.isfinite(val):
                    samples.append(max(0.0, val))
        rem_px -= take
        px0, py0 = px1, py1
        if rem_px <= 1e-3:
            break
    if not samples:
        return 2.0
    samples.sort()
    return samples[len(samples) // 4]


@dataclass(frozen=True)
class _ChordExecOutcome:
    """单段连续 ΔΣ 定时弦执行结果。"""

    executed_m: float
    effective_move_s: float
    elapsed_s: float
    stalled: bool = False
    stall_forward_m: float = 0.0
    wall_hits: int = 0
    prompt_seen: bool = False
    retarget_cmd: dict[str, Any] | None = None
    stopped: bool = False
    last_frame: Frame | None = None


def _execute_modulated_chord(
    runtime: Any,
    driver: Any,
    *,
    rel_yaw_deg: float,
    distance_m: float,
    speed_mps: float,
    turn_angle_deg: float,
    continuous: bool,
    release_on_finish: bool,
    lk_monitor: SparseLkMotionMonitor,
    stall_det: StallDetector,
    runtime_base: Path,
    active_seq: int,
    cid: str,
    watch_jump_prompt: bool = False,
) -> _ChordExecOutcome:
    """按国服实测死区与 25 Hz 主轴长按 ΔΣ 调制精确走完一条连续角度直弦。

    核心防漂移机制（对齐并超越 BPP `VectorMover` + `GroundMotion`）：
    - 40 ms `perf_counter` 紧节拍驱动 `ContinuousVectorModulator`，主轴全程不松、副轴精准占空比调制；
    - 截屏光流监督完全与按键定时解耦：仅在弦长 `>= 0.55 s` 且距收步 `>= 0.36 s` 时每 `0.24 s` 抽检一次，
      末段 360 ms 绝对零截屏阻塞，将停步定时抖动从 ±250 ms（±73 cm）压至 ±3 ms（±0.9 cm）；
    - 自动识别离线测试空 `sleep` 假桩，既保证真机毫秒墙钟精度又不拖慢单元测试。
    """
    mod = ContinuousVectorModulator(rel_yaw_deg)
    eff_v = max(1.0, float(speed_mps))
    hold_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
        distance_m,
        speed_mps=eff_v,
        modulator_speed_factor=mod.effective_speed_factor,
        turn_angle_deg=turn_angle_deg,
        continuous=continuous,
        min_hold_s=0.060,
    )
    if hold_s <= 0.0:
        return _ChordExecOutcome(0.0, 0.0, 0.0)

    tick_s = ContinuousVectorModulator.TICK_SECONDS
    sample_interval_s = 0.55
    # 距弦尾 360 ms 内禁止截屏（实测单帧截屏耗时 150~300 ms），杜绝截屏延迟拖长按住时长导致过冲。
    capture_tail_guard_s = 0.36
    allow_mid_capture = hold_s >= 0.75

    t0 = time.perf_counter()
    prev_wall = t0
    elapsed_s = 0.0
    prev_tick_elapsed = 0.0
    last_sample_elapsed = 0.0
    lk_blocked_streak = 0
    wall_hits = 0
    stalled = False
    stall_forward_m = 0.0
    prompt_seen = False
    retarget_cmd: dict[str, Any] | None = None
    last_frame: Frame | None = None
    aborted = False

    try:
        while not runtime.stopped:
            rem_s = hold_s - elapsed_s
            if rem_s <= 0.002:
                break
            dt_mod = max(0.0, elapsed_s - prev_tick_elapsed)
            prev_tick_elapsed = elapsed_s
            kf, kr = mod.tick(dt_mod if elapsed_s > 0.0 else None)
            driver.move(kf, kr)

            # 仅在远离弦尾且满足采样周期时做一次轻量视觉监督与新目标轮询。
            if allow_mid_capture and rem_s >= capture_tail_guard_s and (elapsed_s - last_sample_elapsed) >= sample_interval_s:
                last_sample_elapsed = elapsed_s
                latest = read_minimap_nav_target(runtime_base)
                if latest is not None and int(latest["seq"]) != active_seq:
                    if not latest["island_id"] or latest["island_id"] == cid:
                        retarget_cmd = latest
                        aborted = True
                        break
                cur_fr = runtime.capture()
                if cur_fr is not None:
                    last_frame = cur_fr
                    now_m = time.monotonic()
                    if watch_jump_prompt and has_jump_prompt(
                        cur_fr,
                        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                        horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                    ):
                        prompt_seen = True
                        aborted = True
                        break
                    rad_rel = math.radians(rel_yaw_deg)
                    lk_sample = lk_monitor.observe(
                        cur_fr,
                        now_m,
                        cmd_right=math.sin(rad_rel),
                        cmd_fwd=math.cos(rad_rel),
                        delta_elev_m=0.0,
                        expected_speed_mps=eff_v * mod.effective_speed_factor,
                    )
                    if lk_sample.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                        lk_blocked_streak += 1
                        wall_hits += 1
                        stall_forward_m = max(0.0, float(lk_sample.d_fwd_m))
                        if lk_blocked_streak >= 2:
                            stalled = True
                            aborted = True
                            break
                    elif lk_sample.verdict == MotionVerdict.FREE:
                        lk_blocked_streak = 0
                        stall_det.reset(frame=cur_fr, now=now_m, reset_ticks=True)
                    elif lk_sample.verdict == MotionVerdict.LOW_TEXTURE:
                        lk_blocked_streak = 0
                        st_low, _ = stall_det.update_frame(cur_fr, now_m, scene_motion)
                        if st_low:
                            stall_forward_m = 0.0
                            stalled = True
                            aborted = True
                            break
                now_after_cap = time.perf_counter()
                elapsed_s += max(0.0, now_after_cap - prev_wall)
                prev_wall = now_after_cap
                continue

            step_s = min(tick_s, max(0.0, hold_s - elapsed_s))
            if step_s > 0.0:
                t_before_sleep = time.perf_counter()
                runtime.sleep(step_s)
                t_after_sleep = time.perf_counter()
                real_dt = max(0.0, t_after_sleep - prev_wall)
                sleep_real = max(0.0, t_after_sleep - t_before_sleep)
                # 兼容离线测试无阻塞 FakeRuntime.sleep（空实现返回 <1ms），真机场景严格按真实 perf_counter 推进。
                if step_s >= 0.015 and sleep_real < step_s * 0.25:
                    elapsed_s += step_s
                else:
                    elapsed_s += real_dt
                prev_wall = t_after_sleep
            else:
                break
    finally:
        if release_on_finish or aborted or runtime.stopped:
            driver.release_all()

    if aborted or runtime.stopped:
        exec_m = min(
            float(distance_m),
            DeadReckoningKinematics.estimate_cn_chord_meters(
                elapsed_s,
                speed_mps=eff_v,
                modulator_speed_factor=mod.effective_speed_factor,
                turn_angle_deg=turn_angle_deg,
                continuous=continuous,
            ),
        )
    else:
        exec_m = float(distance_m)
    eff_move_s = exec_m / eff_v
    return _ChordExecOutcome(
        executed_m=exec_m,
        effective_move_s=eff_move_s,
        elapsed_s=elapsed_s,
        stalled=stalled,
        stall_forward_m=stall_forward_m,
        wall_hits=wall_hits,
        prompt_seen=prompt_seen,
        retarget_cmd=retarget_cmd,
        stopped=bool(runtime.stopped),
        last_frame=last_frame,
    )


def _sample_ahead_cache_terrain(
    grid: WeightedTraversableGrid,
    px: float,
    py: float,
    *,
    bearing_deg: float,
    px_per_m: float,
    cur_z: float | None,
    lookahead_m: float = 0.85,
) -> tuple[bool, float | None, int]:
    """查询缓存栅格前方 `lookahead_m` 处是否平地可走、相对高差与地形码，用于排除已知台阶/障碍。"""
    rad = math.radians(float(bearing_deg))
    ahead_x = float(px) + math.sin(rad) * float(lookahead_m) * max(1.0, float(px_per_m))
    ahead_y = float(py) - math.cos(rad) * float(lookahead_m) * max(1.0, float(px_per_m))
    gx, gy = grid.world_to_cell(ahead_x, ahead_y)
    ahead_walkable = grid.is_walkable(gx, gy)
    ahead_tc = int(grid.terrain_code[gy, gx])
    ahead_dh: float | None = None
    if grid.terrain is not None:
        h_ahead = float(grid.terrain.height[gy, gx])
        if math.isfinite(h_ahead):
            if cur_z is not None and math.isfinite(float(cur_z)):
                ahead_dh = h_ahead - float(cur_z)
            else:
                cx, cy = grid.world_to_cell(px, py)
                h_cur = float(grid.terrain.height[cy, cx])
                if math.isfinite(h_cur):
                    ahead_dh = h_ahead - h_cur
    return (ahead_walkable, ahead_dh, ahead_tc)


def _format_waypoints_detail(
    wps: tuple[Any, ...], grid: WeightedTraversableGrid, wg: WorldGrid | None, max_items: int = 18,
) -> str:
    tokens: list[str] = []
    limit = max(4, int(max_items))
    indices = list(range(len(wps))) if len(wps) <= limit else (
        list(range(limit - 2)) + [-1, len(wps) - 1]
    )
    for idx in indices:
        if idx == -1:
            tokens.append(f"…(省{len(wps) - (limit - 1)}点)…")
            continue
        wp = wps[idx]
        col, row = grid.world_to_cell(wp.x, wp.y)
        coord_tag = f"{wg.gx_min + col},{wg.gz_min + wg.height - 1 - row}" if wg is not None else f"{col},{row}"
        htag = ""
        if grid.terrain is not None and 0 <= row < grid.terrain.height.shape[0] and 0 <= col < grid.terrain.height.shape[1]:
            hv = float(grid.terrain.height[row, col])
            if math.isfinite(hv):
                htag = f"@{hv:+.1f}m"
        jtag = "[跳]" if getattr(wp, "jump", False) else ""
        tokens.append(f"#{idx}({wp.x:.0f},{wp.y:.0f}|g:{coord_tag}{htag}){jtag}")
    return " → ".join(tokens)


def _build_in_memory_pano_cache(
    pano_bgr: Frame, meta: dict[str, Any], tmp_dir: Path, runtime: Any | None = None,
) -> tuple[IslandPanoramaCache, Frame]:
    sc = float(meta.get("scale", 1.0) or 1.0)
    pc = IslandPanoramaCache(cache_dir=tmp_dir, config=ISLAND_2D_CONFIG, scale=sc)
    pc.restore_geometry(meta)
    if runtime is not None:
        # 全景几何来自建图时，裁切/定位必须用当前采集比例。
        pc.bind_runtime_scale(horizontal_scale_of(runtime))
    pc._set_pano_images(pano_bgr)
    md = dict(meta)
    md.setdefault("east_x", float(pano_bgr.shape[1]))
    md.setdefault("west_x", 0.0)
    md.setdefault("south_y", float(pano_bgr.shape[0]))
    md.setdefault("north_y", 0.0)
    pc.meta = md
    raw_h = meta.get("H_rect")
    if bool(meta.get("flat_rectified")) or not isinstance(raw_h, list):
        h_rect = np.eye(3, dtype=np.float64)
    else:
        try:
            arr = np.asarray(raw_h, dtype=np.float64)
            h_rect = arr if arr.shape == (3, 3) else np.eye(3, dtype=np.float64)
        except (TypeError, ValueError):
            h_rect = np.eye(3, dtype=np.float64)
    return pc, h_rect


def _try_build_motion_driver(runtime: Any) -> Any | None:
    try:
        from maapetit.agent.navigation.controller import ForegroundInput
        from maapetit.agent.navigation.motion import ForegroundMotionDriver
        return ForegroundMotionDriver(
            runtime,
            ForegroundInput(runtime.controller, lambda: runtime.stopped, bindings=getattr(runtime, "game_keys", None)),
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None


def _build_pose_config(
    cal: dict[str, Any],
    res_px: int,
    cell_m: float,
    *,
    checkpoint_density: str = "medium",
) -> PoseConfig:
    px_per_m = float(res_px) / max(0.1, float(cell_m))
    # 默认速度按当前底图每米像素数（32px/0.6m = 53.33 px/m）精确换算：walk=2.924 m/s, sprint=4.148 m/s。
    walk_default = 2.924 * px_per_m
    sprint_default = 4.148 * px_per_m
    slow_default = 0.857 * px_per_m
    cal_flagged = bool(cal.get("calibrated"))
    raw_walk = float(cal.get("v_walk_px_s") or 0.0)
    raw_sprint = float(cal.get("v_sprint_px_s") or 0.0)
    use_cal_speed = cal_flagged and (0.55 * walk_default <= raw_walk <= 1.65 * walk_default)
    v_walk = raw_walk if use_cal_speed else walk_default
    v_sprint = raw_sprint if (use_cal_speed and raw_sprint > raw_walk) else sprint_default
    dpp = float(cal.get("deg_per_mouse_px") or 0.046)
    dpp_src = str(cal.get("dpp_source") or "")
    cfg = PoseConfig(
        v_walk_px_s=v_walk,
        v_sprint_px_s=v_sprint,
        v_sprint_burst_px_s=v_sprint * 1.18,
        v_slow_walk_px_s=slow_default,
        deg_per_mouse_px=dpp,
        dpp_source=dpp_src,
        tile_px=float(res_px),
        sigma_xy_init=max(2.0, res_px * 0.20),
        sigma_xy_floor=max(1.5, res_px * 0.12),
    )
    return apply_checkpoint_density_to_pose_config(cfg, checkpoint_density, tile_px=float(res_px))


def _render_preview_from_grid(grid: WeightedTraversableGrid) -> Frame:
    """无 60 步拼接底图时，仅用本地缓存栅格合成轻量预览画布供实时小地图观察位置与轨迹。"""
    gh, gw = grid.shape
    res = max(1, int(grid.resolution_px))
    img = np.full((gh * res, gw * res, 3), (62, 58, 50), dtype=np.uint8)
    tc = grid.terrain_code
    if tc is not None and tc.shape == (gh, gw):
        color_map = np.full((gh, gw, 3), (86, 138, 86), dtype=np.uint8)
        color_map[tc == TERRAIN_WATER_DEEP] = (72, 92, 110)
        color_map[tc == TERRAIN_RIVER_NARROW] = (92, 132, 146)
        color_map[tc == TERRAIN_CLIFF_1] = (112, 112, 122)
        color_map[tc == TERRAIN_BUILDING] = (128, 116, 102)
        if grid.terrain is not None and grid.terrain.height.shape == (gh, gw):
            h_fin = np.isfinite(grid.terrain.height)
            color_map[~h_fin & (tc == TERRAIN_WATER_DEEP)] = (58, 76, 94)
        img = cv2.resize(color_map, (gw * res, gh * res), interpolation=cv2.INTER_NEAREST)
    for x in range(0, gw * res, 16 * res):
        cv2.line(img, (x, 0), (x, gh * res - 1), (45, 165, 60), 1)
    for y in range(0, gh * res, 16 * res):
        cv2.line(img, (0, y), (gw * res - 1, y), (45, 165, 60), 1)
    return img


def _try_load_navmesh_graph(meta: dict[str, Any]) -> NavMeshGraph | None:
    """按缓存元数据定位本地只读 NVDB 文件并构建原生 3D 连续多边形对偶图（缺失时静默回退栅格）。"""
    gc = meta.get("game_cache")
    if not isinstance(gc, dict):
        return None
    raw_root = gc.get("root")
    scene = gc.get("scene")
    map_id = gc.get("map_id")
    uid = str(gc.get("uid") or "")
    try:
        sets = discover_game_cache(Path(raw_root) if raw_root else None)
    except Exception:
        return None
    best = None
    for cs in sets:
        if cs.nav_path is None or not cs.nav_path.is_file():
            continue
        if scene is not None and cs.scene != int(scene):
            continue
        if map_id is not None and cs.map_id != int(map_id):
            continue
        if uid and cs.uid != uid:
            continue
        best = cs
        break
    if best is None or best.nav_path is None:
        return None
    try:
        blocked_mask = None
        wg = WorldGrid.from_meta(meta.get("world_grid"))
        if best.btid_paths:
            world = best.to_world_grid(grid=wg, samples=4)
            wg = world.grid
            water_masks = compute_btid_inland_water_mask(
                world.layers,
                (int(wg.height), int(wg.width)),
                heights=world.nav.height,
                coverage=world.nav.coverage,
            )
            blocked_mask = water_masks.blocked
        return NavMeshGraph.from_nvdb_path(
            best.nav_path,
            blocked_mask=blocked_mask,
            world_grid=wg,
        )
    except Exception:
        return None


def _build_grid_from_game_cache(
    cell_px: int = 32,
    *,
    cache_root: Path | str | None = None,
    uid: str = "",
    strict_multi_account: bool = True,
) -> tuple[Frame, WeightedTraversableGrid, dict[str, Any], NavMeshGraph | None] | None:
    """完全跳过 60 步全岛拼图：直接从当前账号的本地只读 NVDB+BTID 缓存构建导航栅格、预览底图与 3D 多边形图。"""
    try:
        bundle, world, chosen = build_cache_bundle(
            root=cache_root,
            uid=uid,
            cell_px=cell_px,
            nav_samples=4,
            strict_multi_account=strict_multi_account,
        )
    except AmbiguousGameCacheAccountError:
        raise
    except Exception:
        return None
    wg = world.grid
    gh, gw = int(wg.height), int(wg.width)
    cov = world.nav.coverage
    heights = world.nav.height
    water_masks = compute_btid_inland_water_mask(
        world.layers,
        (gh, gw),
        heights=heights,
        coverage=cov,
    )
    walkable = np.isfinite(heights) & (cov > 0.0) & (~water_masks.blocked)
    cost = np.where(walkable, 1.0, np.inf).astype(np.float32)
    # 完整利用缓存 BTID + NVDB 多层语义：精确区分外海、RiverBank 围合内陆水、低覆盖河岸崖唇、悬崖与建筑障碍，
    # 供零全景冷启动多通道匹配、3D NavMesh 过滤与 2.5D 回退避障软缓冲使用。
    pad_sea = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad_sea[1:-1, 1:-1] = (~walkable).astype(np.uint8)
    cv2.floodFill(pad_sea, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    outer_sea = pad_sea[1:-1, 1:-1] == 2
    inland_water = water_masks.inland_water
    inland_holes = (~walkable) & (~outer_sea) & (~inland_water)
    rb_layer = world.layers.get("RiverBank")
    cliff_layer = world.layers.get("Cliff")
    cliff_or_lip = water_masks.riverbank_lip_blocked.copy()
    if cliff_layer is not None and cliff_layer.mask.shape == (gh, gw):
        cliff_or_lip |= cliff_layer.mask & (~walkable) & (~inland_water)
    if rb_layer is not None and rb_layer.mask.shape == (gh, gw):
        # RiverBank 自身的 NVDB 空缝（非内陆水）属于崖唇物理缝，归入悬崖而非假河道。
        cliff_or_lip |= rb_layer.mask & (~walkable) & (~inland_water) & (~outer_sea)
    inland_building = inland_holes & (~cliff_or_lip)

    tc = np.where(walkable, TERRAIN_FLAT, TERRAIN_WATER_DEEP).astype(np.uint8)
    tc[inland_water] = TERRAIN_RIVER_NARROW
    tc[inland_building] = TERRAIN_BUILDING
    tc[cliff_or_lip] = TERRAIN_CLIFF_1
    terrain = build_grid_terrain(
        heights,
        walkable=walkable,
        grid_shape=(gh, gw),
        cell_meters=float(wg.meters_per_cell),
    )
    # 有 3D HeightTerrain 定向跳边时，jmask 必须保持全 0：严禁把 terrain.jumps.by_src 刷进 jmask，
    # 否则沿台地边缘平走（无高差）会把每个路过格全标成 jump=True 产生连续十跳鬼畜路线！
    jmask = np.zeros((gh, gw), dtype=np.uint8)
    _apply_hazard_soft_buffer(cost, jmask, tc)
    if terrain is None:
        terrain = HeightTerrain(height=heights, cell_meters=float(wg.meters_per_cell))
    wgrid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=jmask,
        terrain_code=tc,
        terrain=terrain,
        resolution_px=cell_px,
        pano_w=int(bundle.image.shape[1]),
        pano_h=int(bundle.image.shape[0]),
    )
    chosen_uid = str(getattr(chosen, "uid", "") or "")
    acct_tag = account_cache_tag(chosen_uid)
    cache_island_id = make_cache_island_id(chosen.prefix, chosen_uid)
    meta = dict(bundle.registration)
    meta.update(
        {
            "island_id": cache_island_id,
            "account_tag": acct_tag,
            "planet_name": f"缓存地图({chosen.prefix})",
            "flat_rectified": True,
            "pano_w": int(bundle.image.shape[1]),
            "pano_h": int(bundle.image.shape[0]),
            "tile_px": float(cell_px),
            "grid_resolution_px": int(cell_px),
            "map_source": "game_cache",
        }
    )
    nav_graph: NavMeshGraph | None = None
    if chosen.nav_path is not None and chosen.nav_path.is_file():
        try:
            nav_graph = NavMeshGraph.from_nvdb_path(
                chosen.nav_path,
                blocked_mask=water_masks.blocked,
                world_grid=wg,
            )
        except Exception:
            nav_graph = None
    return bundle.image, wgrid, meta, nav_graph


def _locate_player_anchor(
    runtime: Any,
    pano_cache: IslandPanoramaCache | None,
    h_rect: Frame | None,
    *,
    session: MapViewSession,
    self_name: str,
    planet_name: str,
    predicted_xy: tuple[float, float] | None = None,
    coord_mapper: IslandCoordinateMapper | None = None,
    cache_root: Path | str | None = None,
    island_id: str = "",
    calibration_mode: str | None = None,
) -> Any | None:
    meta = (pano_cache.meta or {}) if pano_cache is not None else {"map_source": "game_cache", "flat_rectified": True}
    eff_r, eff_c = clamp_reprobe_grid(meta, 4, 4) if pano_cache is not None else (4, 4)
    # WASD 平面拉正底图（flat_rectified）与纯缓存地图（game_cache / 无全景）均按最大倍率尺度对齐，不退回 min 缩放。
    is_flat_max = (
        pano_cache is None
        or bool(meta.get("flat_rectified"))
        or meta.get("stitch_mode") == "flat_wasd_rows"
        or meta.get("map_source") == "game_cache"
    )
    zoom_modes = ("max",) if is_flat_max else ("max", "min")
    ctx = getattr(runtime, "context", None) or getattr(runtime, "_context", None)
    eff_cal_mode = calibration_mode
    if eff_cal_mode is None and (pano_cache is None or meta.get("map_source") == "game_cache"):
        eff_cal_mode = "grid_diff"
    eff_cache_root = None if pano_cache is None else cache_root
    for zmode in zoom_modes:
        if runtime.stopped:
            return None
        anc = reprobe_player_on_map(
            runtime,
            pano_cache,
            h_rect,
            predicted_xy=predicted_xy,
            self_name=self_name or None,
            planet_name=planet_name or None,
            grid_rows=eff_r,
            grid_cols=eff_c,
            map_session=session,
            zoom_mode=zmode,
            calibration_mode=eff_cal_mode,
            coord_mapper=coord_mapper,
            context=ctx,
            cache_root=eff_cache_root,
            island_id=island_id,
        )
        if anc is not None:
            return anc
    return None


def run_minimap_goto(
    runtime: Any,
    *,
    island_id: str = "",
    target_x: float | None = None,
    target_y: float | None = None,
    target_world_xz: tuple[float, float] | None = None,
    target_cell: tuple[float, float] | None = None,
    standby_sec: float = 25.0,
    max_leg_sec: float = 150.0,
    cache_root: Path | str | None = None,
    game_cache_root: Path | str | None = None,
    account_uid: str = "",
    motion_driver: Any | None = None,
    map_session: MapViewSession | None = None,
    checkpoint_density: str | None = None,
    fixed_camera: bool = True,
    use_game_cache: bool = False,
    prefer_navmesh: bool = True,
    precision_final_approach: bool = True,
) -> MinimapGotoResult:
    """读取小地图定点目标并执行实时闭环寻路与路线日志输出。

    默认入口与坐标来源约定：
    - Pipeline 默认节点 `MaaPetit_MinimapGoto` 开启 `use_game_cache=True`：
      - 若请求携带指向既有拼接岛缓存的 `island_id` 且磁盘存在对应栅格，沿用该岛坐标空间；
      - 否则按当前活跃账号 UID（实时右下角 OCR 或 `account_state.json`，多账号未知时拒绝串号）
        直接从本地只读 BTID+NVDB 缓存直启，并以不可逆 8 位哈希 `cache_<tag>_<prefix>` 隔离账号；
    - 目标坐标支持三种来源：`minimap_nav_target.json` / 参数中的画布像素 `(target_x, target_y)`、
      世界米制 `(target_world_xz)` 或世界栅格 `(target_cell)`。
    """
    store = IslandCacheStore(cache_root)
    runtime_base = store.root.parent if store.root.name == "islands" else store.root
    nav_cmd = read_minimap_nav_target(runtime_base)
    active_seq = int(nav_cmd["seq"]) if nav_cmd is not None else 0

    raw_px_target: tuple[float, float] | None = None
    if target_x is not None and target_y is not None:
        raw_px_target = (float(target_x), float(target_y))
        cid = str(island_id or (nav_cmd["island_id"] if nav_cmd else "") or "").strip()
    elif target_world_xz is not None or target_cell is not None:
        cid = str(island_id or (nav_cmd["island_id"] if nav_cmd else "") or "").strip()
    elif nav_cmd is not None:
        raw_px_target = (float(nav_cmd["x"]), float(nav_cmd["y"]))
        cid = str(island_id or nav_cmd["island_id"] or "").strip()
    else:
        runtime.log("定点寻路中止：尚未在小地图上点击目标点（也未指定 target_x/target_y、target_world_xz 或 target_cell 参数）。")
        return MinimapGotoResult(False, reason="no_target")

    nav_graph: NavMeshGraph | None = None
    pano: Frame | None = None
    meta: dict[str, Any] = {}
    grid: WeightedTraversableGrid | None = None
    obj = None
    overrides: dict[str, Any] = {}
    cal: dict[str, Any] = {}

    is_cache_only = False
    explicit_store_hit = bool(cid) and cid != "game_cache" and store.load_grid(cid) is not None
    want_cache_direct = (not explicit_store_hit) and (
        use_game_cache or cid == "game_cache" or cid.startswith("cache_")
    )
    if want_cache_direct:
        active_uid = resolve_active_cache_uid(runtime, explicit_uid=account_uid)
        try:
            built = _build_grid_from_game_cache(
                cell_px=32,
                cache_root=game_cache_root,
                uid=active_uid,
                strict_multi_account=True,
            )
        except AmbiguousGameCacheAccountError:
            runtime.log("定点寻路中止：本地存在多个游戏账号缓存且未能确定当前账号，请先完成账号识别或指定账号。")
            return MinimapGotoResult(False, island_id=cid or "game_cache", reason="ambiguous_account_cache")
        if built is None:
            runtime.log("定点寻路中止：未能从当前账号的本地游戏缓存（NVDB/BTID）构建地图。")
            return MinimapGotoResult(False, island_id=cid or "game_cache", reason="no_game_cache")
        pano, grid, meta, nav_graph = built
        built_cid = str(meta.get("island_id") or "game_cache")
        if cid.startswith("cache_") and cid != built_cid:
            runtime.log(
                f"定点寻路中止：目标缓存标识「{cid}」与当前账号活跃缓存「{built_cid}」不匹配，已拦截跨账号目标。"
            )
            return MinimapGotoResult(False, island_id=built_cid, reason="account_cache_mismatch")
        cid = built_cid
        is_cache_only = True
    else:
        if not cid:
            cached_ids = store.list_island_ids()
            if not cached_ids:
                runtime.log("定点寻路中止：未找到任何岛屿地图缓存，请先执行「岛屿地图初始化」。")
                return MinimapGotoResult(False, reason="no_island_cache")
            if len(cached_ids) > 1:
                runtime.log("定点寻路中止：找到多个岛屿地图缓存，请指定 island_id。")
                return MinimapGotoResult(False, reason="ambiguous_island_cache")
            cid = cached_ids[0]

        pano = store.load_pano(cid)
        meta = store.load_meta(cid) or {}
        grid = store.load_grid(cid)
        obj = store.load_objects(cid)
        overrides = store.load_overrides(cid)
        cal = store.load_calibration(cid)
        if grid is None:
            runtime.log(f"定点寻路中止：岛屿缓存「{cid}」缺少底图或导航栅格文件。")
            return MinimapGotoResult(False, island_id=cid, reason="incomplete_cache")
        if pano is None:
            # 仅有缓存地图栅格、未执行 60 步拼接全景时，即时生成轻量地形底图供实时预览 UI 使用。
            pano = _render_preview_from_grid(grid)
            meta = dict(meta)
            meta["map_source"] = "game_cache"
            is_cache_only = True
            runtime.log(f"[缓存地图模式] 岛屿「{cid}」无 60 步拼接底图，已启用缓存地形预览 + 零全景相位锁。")
        if prefer_navmesh:
            nav_graph = _try_load_navmesh_graph(meta)

    if grid.terrain is None:
        attach_terrain_from_meta(runtime, grid, meta)

    planet_name = str(meta.get("planet_name") or cid)
    ph, pw = pano.shape[:2]
    res_px = int(grid.resolution_px)
    wg = WorldGrid.from_meta(meta.get("world_grid"))
    cell_m = float(wg.meters_per_cell) if wg is not None else 0.6
    px_per_m = float(res_px) / max(0.1, cell_m)
    active_trees = [t for t in (obj.trees if obj is not None else ()) if not t.removed]
    ov_rev = int(overrides.get("revision", 0) or 0)
    self_name = str(cal.get("self_player_name") or load_player_name(store.root) or "")

    session = map_session if map_session is not None else MapViewSession()
    driver = _try_build_motion_driver(runtime) if motion_driver is None else motion_driver
    if driver is None:
        runtime.log("定点寻路中止：无法初始化游戏输入控制器。")
        return MinimapGotoResult(False, island_id=cid, reason="no_motion_driver")

    pano_cache: IslandPanoramaCache | None
    h_rect: Frame | None
    if is_cache_only:
        # 零全景缓存模式完全跳过 IslandPanoramaCache 实例与 _tmp_nav 临时文件，直连 16×16 相位锁。
        pano_cache, h_rect = None, None
    else:
        pano_cache, h_rect = _build_in_memory_pano_cache(pano, meta, store.root / "_tmp_nav", runtime)
    eff_wg = wg if wg is not None else WorldGrid(width=max(1, int(grid.shape[1])), height=max(1, int(grid.shape[0])))
    if raw_px_target is not None:
        tx, ty = raw_px_target
    elif target_world_xz is not None:
        tu, tv = eff_wg.continuous_world_position(float(target_world_xz[0]), float(target_world_xz[1]))
        tx, ty = tu * float(res_px), tv * float(res_px)
    elif target_cell is not None:
        tx, ty = (float(target_cell[0]) + 0.5) * float(res_px), (float(target_cell[1]) + 0.5) * float(res_px)
    else:
        return MinimapGotoResult(False, island_id=cid, reason="no_target")
    coord_mapper = IslandCoordinateMapper(
        world_grid=eff_wg,
        cell_px=float(res_px),
        elevation_provider=IslandElevationProvider(
            terrain_height=(grid.terrain.height if grid.terrain is not None else None),
            terrain_code=grid.terrain_code,
            world_grid_shape=(eff_wg.height, eff_wg.width),
        ),
        island_id=cid,
        planet_name=planet_name,
        pano_size=(pw, ph),
    )
    pub = MinimapStatePublisher(cache_root=runtime_base)

    try:
        pub.publish(
            active=True, task_name="minimap_goto", phase="locating",
            status_text=f"正在打开 M 图定位起点 → ({tx:.0f}, {ty:.0f})",
            island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
            target_xy=(tx, ty), trees=active_trees, overrides_revision=ov_rev, force=True,
        )
        # 若入口时 M 大地图已打开，必须先关闭再做 3D 机身对齐，防止 W 0.26s 误平移大地图而角色未转向导致初始航向偏 180°。
        entry_fr = runtime.capture() if callable(getattr(runtime, "capture", None)) else None
        if entry_fr is not None and session.is_visible(entry_fr, runtime=runtime):
            close_map_safe(runtime)
            runtime.sleep(0.20)
        # 轻触前进 0.38s 让角色 3D 朝向完整跨越国服最坏 90° 转向死区（0.282s）并与当前第三人称相机航向对齐，
        # 使 M 图橙箭头直接代表相机航向（0.26s 在 90° 转身时仍会残留 ~23° 初始偏置）。
        try:
            pitch_to_top_down(runtime, driver.adapter, steps=4, dy_step=180)
            driver.move(1.0, 0.0)
            runtime.sleep(0.38)
        finally:
            driver.release_all()
        runtime.sleep(0.14)

        ctx = getattr(runtime, "context", None) or getattr(runtime, "_context", None)
        resolved_density = resolve_map_checkpoint_density(ctx, explicit_density=checkpoint_density)
        resolved_cal_mode = resolve_position_calibration_mode(ctx)

        anc0 = _locate_player_anchor(
            runtime, pano_cache, h_rect, session=session, self_name=self_name,
            planet_name=planet_name, coord_mapper=coord_mapper,
            cache_root=store.root, island_id=cid,
        )
        if anc0 is None or runtime.stopped:
            runtime.log("定点寻路中止：未能在 M 大地图上定位角色起点。")
            return MinimapGotoResult(False, island_id=cid, reason="locate_failed")

        pose_cfg = _build_pose_config(cal, res_px, cell_m, checkpoint_density=resolved_density.value)
        vo = VisualOdometry2D()
        pose = PoseEstimator2D(
            x=anc0.x, y=anc0.y, yaw_deg=anc0.yaw_deg, config=pose_cfg, odometry=vo,
            metric=MetricField.from_meta({**(meta or {}), **(cal or {})}),
            yaw_known=bool(anc0.yaw_known), coord_mapper=coord_mapper,
        )
        pose.apply_map_anchor(anc0.x, anc0.y, anc0.yaw_deg, allow_online_cal=False, yaw_known=bool(anc0.yaw_known))
        runtime.log(
            f"[起点定位] 角色位于 px=({anc0.x:.1f},{anc0.y:.1f}) [{_cell_desc(grid, wg, anc0.x, anc0.y)}]，"
            f"朝向={anc0.yaw_deg:.1f}°（yaw_known={anc0.yaw_known}，置信度={anc0.confidence:.2f}，"
            f"校准方式={resolved_cal_mode}，检查点密度={resolved_density.value}）"
        )

        blocked_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        blocked_poly_edges: set[tuple[int, int]] = set()
        edge_fail_counts: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
        air_wall_tracker = DynamicAirWallTracker()

        def _plan_route(goal_x: float, goal_y: float, tag: str = "路线规划") -> tuple[WeightedPath, tuple[float, float]]:
            gx_clamped = max(0.0, min(float(pw - 1), float(goal_x)))
            gy_clamped = max(0.0, min(float(ph - 1), float(goal_y)))
            path: WeightedPath | None = None
            planner_tag = "2.5D栅格A*"
            if prefer_navmesh and nav_graph is not None:
                sx_u, sy_v = coord_mapper.pano_to_cell(pose.x, pose.y)
                gx_u, gy_v = coord_mapper.pano_to_cell(gx_clamped, gy_clamped)
                swx, swz = coord_mapper.cell_to_world_xy(sx_u, sy_v)
                gwx, gwz = coord_mapper.cell_to_world_xy(gx_u, gy_v)
                nm_path = plan_navmesh_path(
                    nav_graph,
                    (swx, swz),
                    (gwx, gwz),
                    start_y_hint=pose.z,
                    blocked_edges=blocked_poly_edges,
                    blocked_barriers=air_wall_tracker.barriers,
                    max_snap_m=8.0,
                )
                if nm_path.reachable and nm_path.waypoints:
                    path = nm_path.to_weighted_path(coord_mapper)
                    planner_tag = "3D多边形SSFA"
                elif nm_path.start_snapped_m <= 2.5 and nm_path.goal_snapped_m <= 0.6:
                    # 起终点均落在真实 3D NavMesh 多边形上但处于不同连通域（如被河道/悬崖隔断的未开放北岸）：
                    # 直接判定不可达，严禁回退 2.5D 栅格吸附把目标拉回南岸。
                    path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
                    planner_tag = "3D多边形SSFA"
            if path is None:
                effective_grid = air_wall_tracker.stamp_onto_grid(grid, eff_wg)
                path = weighted_astar_plan(
                    effective_grid, (pose.x, pose.y), (gx_clamped, gy_clamped),
                    blocked_edges=blocked_edges, simplify=True, snap_radius=14,
                )
            snapped = (path.waypoints[-1].x, path.waypoints[-1].y) if path.waypoints else (gx_clamped, gy_clamped)
            if not path.reachable or not path.waypoints:
                runtime.log(
                    f"[{tag}] 无法规划路径：起点 ({pose.x:.0f},{pose.y:.0f}) [{_cell_desc(grid, wg, pose.x, pose.y)}] "
                    f"→ 目标 ({gx_clamped:.0f},{gy_clamped:.0f}) [{_cell_desc(grid, wg, gx_clamped, gy_clamped)}] 不可达（目标在深海/障碍内或高差超限）。"
                )
                pub.publish(
                    active=True, task_name="minimap_goto", phase="unreachable",
                    status_text=f"目标不可达 ({gx_clamped:.0f}, {gy_clamped:.0f})",
                    island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=(), target_xy=(gx_clamped, gy_clamped),
                    trees=active_trees, overrides_revision=ov_rev, force=True,
                )
                return path, snapped

            dist_m = _path_length_meters(path, px_per_m)
            jump_n = sum(1 for w in path.waypoints if w.jump)
            eta_s = dist_m / 3.4 + jump_n * 0.65
            runtime.log(
                f"[{tag}] ({planner_tag}) {planet_name} | 起点 px=({pose.x:.0f},{pose.y:.0f}) [{_cell_desc(grid, wg, pose.x, pose.y)}] "
                f"→ 终点 px=({snapped[0]:.0f},{snapped[1]:.0f}) [{_cell_desc(grid, wg, snapped[0], snapped[1])}]："
                f"共 {len(path.waypoints)} 个路点、全长 {dist_m:.1f} m、代价 {path.total_cost:.1f}、跳跃点 {jump_n} 处，预计 {eta_s:.1f}s"
            )
            runtime.log(f"[路线明细] {_format_waypoints_detail(path.waypoints, grid, wg)}")
            pub.publish(
                active=True, task_name="minimap_goto", phase="navigating",
                status_text=f"前往 ({snapped[0]:.0f},{snapped[1]:.0f}) · 剩余 {dist_m:.1f}m ({jump_n}跳)",
                island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                pose=pose.snapshot(), current_path=path.waypoints, target_xy=snapped,
                trees=active_trees, overrides_revision=ov_rev, force=True,
            )
            return path, snapped

        def _assess_and_probe_air_wall(
            *,
            pos_px: tuple[float, float],
            blocked_bearing_deg: float,
            hold_duration_s: float,
            actual_disp_m: float,
            last_fr: Frame | None,
        ) -> AirWallAssessment:
            prompt_seen_here = last_fr is not None and has_jump_prompt(
                last_fr,
                vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
            )
            ahead_walk, ahead_dh, ahead_tc = _sample_ahead_cache_terrain(
                grid,
                pos_px[0],
                pos_px[1],
                bearing_deg=blocked_bearing_deg,
                px_per_m=px_per_m,
                cur_z=pose.z,
            )
            pos_wx, pos_wz = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(pos_px[0], pos_px[1]))
            rad_b = math.radians(blocked_bearing_deg)
            dir_xz = (math.sin(rad_b), math.cos(rad_b))
            assessment = air_wall_tracker.assess_stall(
                pos_xz=(pos_wx, pos_wz),
                desired_dir_xz=dir_xz,
                hold_duration_s=hold_duration_s,
                actual_forward_disp_m=actual_disp_m,
                jump_prompt_visible=prompt_seen_here,
                ahead_walkable=ahead_walk,
                ahead_height_delta_m=ahead_dh,
                ahead_coverage=1.0 if ahead_walk else 0.0,
                ahead_terrain_code=ahead_tc,
            )
            if (
                assessment.kind == BarrierKind.SUSPECTED_AIR_WALL
                and fixed_camera
                and assessment.suggested_probe_bearings_deg
                and not runtime.stopped
            ):
                # 有界侧向探墙（横移 ~0.85 m 再沿原法向推进 ~0.55 m），区分点状树/家具与线性空气墙。
                probe_brg = assessment.suggested_probe_bearings_deg[0]
                probe_v = max(2.2, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
                lat_rel = _angle_diff_deg(pose.yaw_deg, probe_brg)
                lat_out = _execute_modulated_chord(
                    runtime,
                    driver,
                    rel_yaw_deg=lat_rel,
                    distance_m=0.85,
                    speed_mps=probe_v,
                    turn_angle_deg=abs(lat_rel),
                    continuous=False,
                    release_on_finish=True,
                    lk_monitor=lk_monitor,
                    stall_det=stall_det,
                    runtime_base=runtime_base,
                    active_seq=active_seq,
                    cid=cid,
                    watch_jump_prompt=True,
                )
                lat_rad = math.radians(probe_brg)
                lat_wx = pos_wx + math.sin(lat_rad) * lat_out.executed_m
                lat_wz = pos_wz + math.cos(lat_rad) * lat_out.executed_m
                if not runtime.stopped and not lat_out.prompt_seen and lat_out.executed_m >= 0.45:
                    push_rel = _angle_diff_deg(pose.yaw_deg, blocked_bearing_deg)
                    push_out = _execute_modulated_chord(
                        runtime,
                        driver,
                        rel_yaw_deg=push_rel,
                        distance_m=0.60,
                        speed_mps=probe_v,
                        turn_angle_deg=abs(_angle_diff_deg(probe_brg, blocked_bearing_deg)),
                        continuous=False,
                        release_on_finish=True,
                        lk_monitor=lk_monitor,
                        stall_det=stall_det,
                        runtime_base=runtime_base,
                        active_seq=active_seq,
                        cid=cid,
                        watch_jump_prompt=True,
                    )
                    push_wx = lat_wx + dir_xz[0] * (0.0 if push_out.stalled else push_out.executed_m)
                    push_wz = lat_wz + dir_xz[1] * (0.0 if push_out.stalled else push_out.executed_m)
                    assessment = air_wall_tracker.record_lateral_probe(
                        start_xz=(pos_wx, pos_wz),
                        after_lateral_xz=(lat_wx, lat_wz),
                        after_push_xz=(push_wx, push_wz),
                        blocked_dir_xz=dir_xz,
                        push_stalled=bool(push_out.stalled),
                        jump_prompt_visible=bool(lat_out.prompt_seen or push_out.prompt_seen),
                    )
                    if assessment.kind == BarrierKind.CONFIRMED_AIR_WALL:
                        runtime.log(
                            f"[空气墙确证] 侧向横移 {lat_out.executed_m:.2f}m 后沿 {blocked_bearing_deg:.0f}° 仍同线受阻且未亮跳跃键，"
                            f"已写入线性禁行封边（命中={assessment.same_wall_hits}）。"
                        )
                    elif assessment.kind == BarrierKind.POINT_OBSTACLE:
                        runtime.log(f"[点障识别] 侧向横移绕开障碍，保留局部窄封边继续重规划。")
            return assessment

        clearance_map = _build_clearance_map_cells(grid)
        cur_path, goal_xy = _plan_route(tx, ty, "路线规划")
        wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
        reached_count = 0
        leg_start_t: float = time.monotonic()
        last_tick_t: float = leg_start_t
        last_poll_t: float = leg_start_t
        last_progress_log_t: float = leg_start_t
        sprint_since: float | None = None
        jumper = JumpThrottler(cooldown_s=0.55)
        step_timing = MotionProfile().step_execution_timing()
        jump_prompt_latched = False
        stall_det = StallDetector(min_dt=0.35, threshold=1.45, max_ticks=4)
        lk_monitor = SparseLkMotionMonitor(downsample=0.5)
        speed_est = OnlineSpeedEstimator(initial_mps=float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
        anchor_ref_xy: tuple[float, float] = (float(pose.x), float(pose.y))
        anchor_walk_sec: float = 0.0
        anchor_sprint_sec: float = 0.0
        anchor_arc_m: float = 0.0
        anchor_cmd_fwd_m: float = 0.0
        anchor_cmd_right_m: float = 0.0
        anchor_wall_hits: int = 0
        anchor_had_jump: bool = False
        open_loop_dist_m: float = 0.0
        open_loop_unc_cells: float = 0.0
        yaw_vector_calibrated: bool = not fixed_camera
        last_body_yaw_deg: float = float(pose.yaw_deg)
        moving_continuously: bool = False
        lk_blocked_streak = 0
        last_lk_stall_fwd_m = 0.0
        prev_8way_sector: int | None = None
        final_refined_leg = False
        prev_elev_m: float | None = float(pose.z) if pose.z is not None else None
        prev_frame = runtime.capture()
        stall_det.reset(frame=prev_frame, now=leg_start_t, reset_ticks=True)
        lk_monitor.reset(now_s=leg_start_t, turn_loss_s=0.12)
        standby_until: float | None = (time.monotonic() + max(2.0, float(standby_sec))) if not cur_path.reachable else None

        while not runtime.stopped:
            now = time.monotonic()
            # 放宽 dt 上限至 1.20s，杜绝高延迟截屏帧被 0.25s 强行截断白丢 25% 真实步行时间导致冲过头。
            dt = max(0.01, min(1.20, now - last_tick_t))
            last_tick_t = now

            # 实时轮询小地图新点击目标：支持行走途中随时改点热重规划！
            if (now - last_poll_t) >= 0.14:
                last_poll_t = now
                latest = read_minimap_nav_target(runtime_base)
                if latest is not None and int(latest["seq"]) != active_seq:
                    if not latest["island_id"] or latest["island_id"] == cid:
                        active_seq = int(latest["seq"])
                        tx, ty = float(latest["x"]), float(latest["y"])
                        air_wall_tracker.reset_leg()
                        driver.move(0.0, 0.0)
                        cur_path, goal_xy = _plan_route(tx, ty, "路线重规划")
                        wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                        leg_start_t = now
                        final_refined_leg = False
                        anchor_ref_xy = (float(pose.x), float(pose.y))
                        anchor_walk_sec = 0.0
                        anchor_sprint_sec = 0.0
                        anchor_arc_m = 0.0
                        anchor_cmd_fwd_m = 0.0
                        anchor_cmd_right_m = 0.0
                        anchor_wall_hits = 0
                        anchor_had_jump = False
                        open_loop_dist_m = 0.0
                        open_loop_unc_cells = 0.0
                        moving_continuously = False
                        standby_until = (now + max(2.0, float(standby_sec))) if not cur_path.reachable else None
                        stall_det.reset(frame=prev_frame, now=now, reset_ticks=True)
                        lk_monitor.reset(now_s=now, turn_loss_s=0.12)
                        lk_blocked_streak = 0
                        prev_8way_sector = None

            if standby_until is not None:
                driver.release_all()
                moving_continuously = False
                prev_8way_sector = None
                rem_wait = standby_until - now
                if rem_wait <= 0.0:
                    break
                pub.publish(
                    active=True, task_name="minimap_goto", phase="standby",
                    status_text=f"已就绪（{rem_wait:.0f}s 内继续点击小地图可立即前往新目标）",
                    island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=(), target_xy=goal_xy,
                    trees=active_trees, overrides_revision=ov_rev,
                )
                runtime.sleep(0.12)
                continue

            if (now - leg_start_t) > float(max_leg_sec):
                driver.release_all()
                moving_continuously = False
                runtime.log(f"[定点超时] 单段寻路超过 {max_leg_sec:.0f}s，停止当前目标并进入待命。")
                standby_until = now + min(10.0, max(0.0, float(standby_sec)))
                continue

            wps = cur_path.waypoints
            dist_goal = math.hypot(goal_xy[0] - pose.x, goal_xy[1] - pose.y)
            goal_tol = max(6.0, res_px * 0.25)
            if not wps or wp_idx >= len(wps) or dist_goal <= goal_tol:
                driver.release_all()
                moving_continuously = False
                elapsed_leg = now - leg_start_t
                if (
                    precision_final_approach
                    and fixed_camera
                    and not final_refined_leg
                    and (elapsed_leg >= 1.2 or anchor_arc_m >= 1.2)
                    and not runtime.stopped
                ):
                    final_refined_leg = True
                    need_replan_fin = False
                    v_mps_fin = max(2.45, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
                    prev_step_hold = 0.0
                    prev_step_start_xy: tuple[float, float] | None = None
                    prev_rem_m: float | None = None
                    # 低开图密度下残余 <= 2.2m 单枪闭环收口（仅 1 次到点 M 图）；更大残余时才允许第 2 轮复核。
                    second_open_thresh_m = 2.20 if resolved_density == MapCheckpointDensity.LOW else 1.25
                    for refine_iter in range(2):
                        if runtime.stopped:
                            break
                        anc_fin = _locate_player_anchor(
                            runtime, pano_cache, h_rect, session=session, self_name=self_name,
                            planet_name=planet_name, predicted_xy=(pose.x, pose.y),
                            coord_mapper=coord_mapper, cache_root=store.root, island_id=cid,
                        )
                        if anc_fin is None or runtime.stopped:
                            break
                        if refine_iter == 0 and anchor_walk_sec >= 0.45:
                            actual_m = math.hypot(anc_fin.x - anchor_ref_xy[0], anc_fin.y - anchor_ref_xy[1]) / max(1.0, px_per_m)
                            cmd_m_fin = math.hypot(anchor_cmd_fwd_m, anchor_cmd_right_m)
                            straight_walk = (
                                anchor_sprint_sec <= 0.01
                                and anchor_wall_hits == 0
                                and anchor_arc_m >= 0.8
                                and (cmd_m_fin / max(1e-6, anchor_arc_m)) >= 0.95
                            )
                            if straight_walk and speed_est.update(actual_m, anchor_walk_sec):
                                pose.config.v_walk_px_s = round(speed_est.speed_mps * px_per_m, 3)
                                v_mps_fin = max(2.45, float(speed_est.speed_mps))
                            if fixed_camera and anchor_wall_hits == 0 and actual_m >= 1.4 and cmd_m_fin >= 1.4 and 0.50 <= (actual_m / cmd_m_fin) <= 1.75:
                                brg_true_f = _bearing_deg(anchor_ref_xy[0], anchor_ref_xy[1], anc_fin.x, anc_fin.y)
                                rel_cmd_f = math.degrees(math.atan2(anchor_cmd_right_m, anchor_cmd_fwd_m)) % 360.0
                                cam_yaw_f = (brg_true_f - rel_cmd_f) % 360.0
                                dyaw_f = _angle_diff_deg(pose.yaw_deg, cam_yaw_f)
                                # 含跨阶跳跃或大弯曲绕行段的净位移角自带 ±3~5° 几何误差：仅当无跳且较直(>=0.72)或偏差>=8°时才更新视角。
                                straight_enough = (not anchor_had_jump) and ((cmd_m_fin / max(1e-6, anchor_arc_m)) >= 0.72)
                                if (straight_enough or abs(dyaw_f) >= 8.0) and ((not yaw_vector_calibrated) or abs(dyaw_f) <= 25.0):
                                    blend_f = 1.0 if not yaw_vector_calibrated else 0.60
                                    old_yaw_f = pose.yaw_deg
                                    pose.yaw_deg = (old_yaw_f + dyaw_f * blend_f) % 360.0
                                    yaw_vector_calibrated = True
                                    runtime.log(
                                        f"[视角自标定] 末段双点实测位移={actual_m:.2f}m，修正锁定视角 "
                                        f"{old_yaw_f:.1f}° → {pose.yaw_deg:.1f}°（Δ={dyaw_f:+.1f}°）"
                                    )
                        elif refine_iter == 1 and prev_step_start_xy is not None and prev_step_hold >= 0.18:
                            step1_m = math.hypot(anc_fin.x - prev_step_start_xy[0], anc_fin.y - prev_step_start_xy[1]) / max(1.0, px_per_m)
                            if step1_m >= 0.20:
                                v_mps_fin = max(2.45, min(3.6, step1_m / max(0.08, prev_step_hold - 0.070)))
                        anchor_ref_xy = (float(anc_fin.x), float(anc_fin.y))
                        anchor_walk_sec = 0.0
                        anchor_sprint_sec = 0.0
                        anchor_arc_m = 0.0
                        anchor_cmd_fwd_m = 0.0
                        anchor_cmd_right_m = 0.0
                        anchor_wall_hits = 0
                        anchor_had_jump = False
                        open_loop_dist_m = 0.0
                        open_loop_unc_cells = 0.0
                        pose.apply_map_anchor(
                            anc_fin.x, anc_fin.y, anc_fin.yaw_deg,
                            allow_online_cal=False, now_sec=time.monotonic(),
                            yaw_known=bool(anc_fin.yaw_known), preserve_camera_yaw=True,
                        )
                        cur_wx, cur_wz = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(pose.x, pose.y))
                        gol_wx, gol_wz = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(goal_xy[0], goal_xy[1]))
                        dx_rem_m = gol_wx - cur_wx
                        dz_rem_m = gol_wz - cur_wz
                        rem_m_fin = math.hypot(dx_rem_m, dz_rem_m)
                        if rem_m_fin > 4.5:
                            runtime.log(f"[末段精近] 实测距目标尚余 {rem_m_fin:.2f} m，自动重规划继续逼近。")
                            cur_path, goal_xy = _plan_route(tx, ty, "末段重规划")
                            wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                            last_tick_t = time.monotonic()
                            lk_monitor.reset(now_s=last_tick_t, turn_loss_s=0.12)
                            need_replan_fin = True
                            break
                        # 实机证实正常步行最小迈步动画量子约 26~30cm：残余 <= 16cm 时立即收口，严禁轻点反冲过头！
                        if rem_m_fin <= 0.16:
                            dist_goal = rem_m_fin * px_per_m
                            break
                        if prev_rem_m is not None and rem_m_fin >= prev_rem_m * 1.10:
                            dist_goal = rem_m_fin * px_per_m
                            break
                        brg_rem = _bearing_deg(pose.x, pose.y, goal_xy[0], goal_xy[1])
                        rel_rem = _angle_diff_deg(pose.yaw_deg, brg_rem)
                        turn_rem = _angle_diff_deg(last_body_yaw_deg, brg_rem)
                        mod_fin = ContinuousVectorModulator(rel_rem)
                        hold_fin_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
                            rem_m_fin,
                            speed_mps=v_mps_fin,
                            modulator_speed_factor=mod_fin.effective_speed_factor,
                            turn_angle_deg=turn_rem,
                            continuous=False,
                            min_hold_s=0.075,
                        )
                        runtime.log(
                            f"[末段精近#{refine_iter + 1}] 实测残余 {rem_m_fin * 100.0:.1f} cm"
                            f"（v={v_mps_fin:.3f} m/s，turn={turn_rem:+.0f}°，duty={mod_fin.duty:.2f}），"
                            f"执行单段 CN-0.2 ΔΣ 精准微调 {hold_fin_s * 1000.0:.0f} ms。"
                        )
                        prev_step_start_xy = (float(pose.x), float(pose.y))
                        prev_rem_m = rem_m_fin
                        prev_step_hold = hold_fin_s
                        _execute_modulated_chord(
                            runtime,
                            driver,
                            rel_yaw_deg=rel_rem,
                            distance_m=rem_m_fin,
                            speed_mps=v_mps_fin,
                            turn_angle_deg=turn_rem,
                            continuous=False,
                            release_on_finish=True,
                            lk_monitor=lk_monitor,
                            stall_det=stall_det,
                            runtime_base=runtime_base,
                            active_seq=active_seq,
                            cid=cid,
                            watch_jump_prompt=False,
                        )
                        last_body_yaw_deg = brg_rem
                        runtime.sleep(0.10)
                        pose.x, pose.y = float(goal_xy[0]), float(goal_xy[1])
                        dist_goal = 0.0
                        if rem_m_fin <= second_open_thresh_m:
                            break
                    if need_replan_fin:
                        continue
                reached_count += 1
                elapsed_leg = time.monotonic() - leg_start_t
                runtime.log(
                    f"[定点到达] 已抵达目标 px=({goal_xy[0]:.0f},{goal_xy[1]:.0f}) [{_cell_desc(grid, wg, goal_xy[0], goal_xy[1])}]，"
                    f"当前估计位姿=({pose.x:.0f},{pose.y:.0f})，误差={dist_goal / px_per_m:.2f} m，耗时={elapsed_leg:.1f}s。"
                )
                if float(standby_sec) <= 0.0:
                    return MinimapGotoResult(True, island_id=cid, reached_targets=reached_count, final_xy=(pose.x, pose.y), reason="arrived")
                standby_until = now + float(standby_sec)
                pub.publish(
                    active=True, task_name="minimap_goto", phase="arrived",
                    status_text=f"已到达 ({goal_xy[0]:.0f},{goal_xy[1]:.0f}) · 点击小地图可继续导航",
                    island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=(), target_xy=goal_xy,
                    trees=active_trees, overrides_revision=ov_rev, force=True,
                )
                continue

            # 推进已跨过的中间路点：严禁在未完成起跳前跳过 `jump=True` 跨阶路点或其紧邻的崖沿入口点！
            wp_tol = max(14.0, res_px * 0.45) if fixed_camera else max(18.0, res_px * 0.92)
            while wp_idx < len(wps) - 1 and math.hypot(wps[wp_idx].x - pose.x, wps[wp_idx].y - pose.y) <= wp_tol:
                if bool(wps[wp_idx].jump) or (wp_idx + 1 < len(wps) and bool(wps[wp_idx + 1].jump)):
                    break
                wp_idx += 1
                prev_8way_sector = None

            wp = wps[wp_idx]
            prev_wp = wps[max(0, wp_idx - 1)]
            dist_wp = math.hypot(wp.x - pose.x, wp.y - pose.y)
            target_yaw = _bearing_deg(pose.x, pose.y, wp.x, wp.y)
            yaw_err = _angle_diff_deg(pose.yaw_deg, target_yaw)

            # 前瞻识别 3D SSFA 崖沿入口点 + 紧邻跨阶落点（如 #1 崖沿 → #2[跳] 落点）：
            # 一旦距跨阶落点 <= 2.2 格（~1.32m），直接进入防跳过 `execute_timed_step_jump` 状态机，绝不靠盲步跨过。
            lookahead_jump_idx: int | None = None
            if bool(wp.jump):
                lookahead_jump_idx = int(wp_idx)
            elif wp_idx + 1 < len(wps) and bool(wps[wp_idx + 1].jump):
                lookahead_jump_idx = int(wp_idx) + 1
            dist_to_jump_wp = (
                math.hypot(wps[lookahead_jump_idx].x - pose.x, wps[lookahead_jump_idx].y - pose.y)
                if lookahead_jump_idx is not None
                else float("inf")
            )

            need_jump_here = (
                (lookahead_jump_idx is not None and dist_to_jump_wp <= res_px * 2.2)
                or (bool(getattr(prev_wp, "jump", False)) and math.hypot(pose.x - prev_wp.x, pose.y - prev_wp.y) <= res_px * 1.5)
            )

            # 固定视角跨阶专属执行器：持续向跨阶落点推进并高频轮询 `[␣]`，命中即刻定时起跳收招，超时强制 M 图复核绝不跳过。
            if fixed_camera and lookahead_jump_idx is not None and dist_to_jump_wp <= res_px * 2.2:
                jump_wp = wps[lookahead_jump_idx]
                jump_brg = _bearing_deg(pose.x, pose.y, jump_wp.x, jump_wp.y)
                jump_rel = _angle_diff_deg(pose.yaw_deg, jump_brg)
                prev_8way_sector, j_fwd, j_right = quantize_8way_camera_cmd(
                    jump_rel, prev_sector=None, hysteresis_deg=0.0,
                )
                pose.lock_camera(True)
                jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")

                jump_approach_blocked_streak = 0
                jump_approach_last_frame: Frame | None = None
                jump_approach_lk_fwd_m = 0.0
                v_approach_mps = max(2.2, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))

                def _press_jump_dir() -> None:
                    driver.move(j_fwd, j_right)

                def _tap_jump_key() -> bool:
                    return jumper.try_jump(driver.adapter, jump_b, now=time.monotonic(), prompt_visible=True)

                def _check_jump_prompt() -> bool:
                    nonlocal jump_approach_blocked_streak, jump_approach_last_frame, jump_approach_lk_fwd_m
                    fr_j = runtime.capture()
                    if fr_j is None:
                        return False
                    jump_approach_last_frame = fr_j
                    if has_jump_prompt(
                        fr_j,
                        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                        horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                    ):
                        jump_approach_blocked_streak = 0
                        return True
                    # 画面未亮跳跃键时同步监控光流：若连续受阻停滞且始终无 `[␣]`，说明该处不可跳，提前停止硬怼。
                    lk_j = lk_monitor.observe(
                        fr_j,
                        time.monotonic(),
                        cmd_right=j_right,
                        cmd_fwd=j_fwd,
                        delta_elev_m=0.0,
                        expected_speed_mps=v_approach_mps,
                    )
                    if lk_j.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                        jump_approach_blocked_streak += 1
                        jump_approach_lk_fwd_m = max(0.0, float(lk_j.d_fwd_m))
                    elif lk_j.verdict == MotionVerdict.FREE:
                        jump_approach_blocked_streak = 0
                    return False

                moving_continuously = False
                outcome = execute_timed_step_jump(
                    press_dir=_press_jump_dir,
                    release_dir=driver.release_all,
                    tap_jump=_tap_jump_key,
                    has_prompt=_check_jump_prompt,
                    post_space_hold_s=step_timing.post_space_hold_seconds,
                    landing_settle_s=step_timing.landing_settle_seconds,
                    max_approach_s=2.8,
                    poll_interval_s=step_timing.poll_interval_seconds,
                    sleep_fn=runtime.sleep,
                    should_stop=lambda: bool(runtime.stopped),
                    should_abort_blocked=lambda: jump_approach_blocked_streak >= 3,
                )
                now_after_j = time.monotonic()
                if outcome.jumps_triggered > 0:
                    # 精确叠加「触发 `[␣]` 前的真实走近位移 + 固定 1.228m Root Motion 跨距」，并跳过重复落点标记。
                    v_j_mps = max(2.2, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
                    trig_s = float(outcome.triggered_at_s[0]) if outcome.triggered_at_s else 0.0
                    pre_walk_m = min(
                        max(0.0, dist_to_jump_wp / max(1.0, px_per_m)),
                        max(0.0, trig_s - 0.070) * v_j_mps,
                    )
                    dist_land_m = pre_walk_m + step_timing.expected_jump_meters
                    rel_j_rad = math.radians(jump_rel)
                    pose.predict_motion(
                        dist_land_m / v_j_mps,
                        move_forward=math.cos(rel_j_rad),
                        move_right=math.sin(rel_j_rad),
                        sprinting=False,
                        dx_mouse=0.0,
                    )
                    pose.lock_camera(True)
                    last_body_yaw_deg = jump_brg
                    anchor_had_jump = True
                    jump_prompt_latched = True
                    open_loop_dist_m = float(open_loop_dist_m) + dist_land_m
                    open_loop_unc_cells = float(open_loop_unc_cells) + 0.25
                    anchor_arc_m = float(anchor_arc_m) + dist_land_m
                    anchor_cmd_fwd_m = float(anchor_cmd_fwd_m) + dist_land_m * math.cos(rel_j_rad)
                    anchor_cmd_right_m = float(anchor_cmd_right_m) + dist_land_m * math.sin(rel_j_rad)
                    wp_idx = min(len(wps), lookahead_jump_idx + 1)
                    while wp_idx < len(wps) - 1 and math.hypot(wps[wp_idx].x - jump_wp.x, wps[wp_idx].y - jump_wp.y) <= 8.0:
                        wp_idx += 1
                    runtime.log(
                        f"[跨阶完成] 命中 `[␣]` 完成定时跳跃（跨距≈{dist_land_m:.2f}m），"
                        f"落点估计 px=({pose.x:.0f},{pose.y:.0f}) [{_cell_desc(grid, wg, pose.x, pose.y)}]。"
                    )
                else:
                    # 不能跳的地方不会亮起跳跃键：未检出 `[␣]` 即封禁该不可跳边并重定位重规划，绝不盲按 Space 或死循环重试。
                    u_j_cell = grid.world_to_cell(prev_wp.x, prev_wp.y)
                    v_j_cell = grid.world_to_cell(jump_wp.x, jump_wp.y)
                    if u_j_cell != v_j_cell:
                        blocked_edges.add((u_j_cell, v_j_cell))
                        if nav_graph is not None:
                            pu_j = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(prev_wp.x, prev_wp.y))
                            pv_j = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(jump_wp.x, jump_wp.y))
                            loc_uj = nav_graph.locate_point(pu_j[0], pu_j[1], y_hint=pose.z, max_snap_m=2.0)
                            loc_vj = nav_graph.locate_point(pv_j[0], pv_j[1], y_hint=pose.z, max_snap_m=2.0)
                            if loc_uj is not None and loc_vj is not None and loc_uj[0] != loc_vj[0]:
                                blocked_poly_edges.add((loc_uj[0], loc_vj[0]))
                    fail_tag = "受阻早退且无跳跃键" if outcome.aborted_blocked else "超时未检出跳跃键"
                    runtime.log(f"[跨阶失败] 逼近台阶{fail_tag}，已封禁不可跳边 {u_j_cell}→{v_j_cell} 并触发 M 图重定位重规划。")
                    anc_jf = _locate_player_anchor(
                        runtime, pano_cache, h_rect, session=session, self_name=self_name,
                        planet_name=planet_name,
                        predicted_xy=((pose.x, pose.y) if open_loop_dist_m < 4.0 else None),
                        coord_mapper=coord_mapper, cache_root=store.root, island_id=cid,
                    )
                    if anc_jf is not None:
                        anchor_ref_xy = (float(anc_jf.x), float(anc_jf.y))
                        anchor_walk_sec = anchor_sprint_sec = anchor_arc_m = anchor_cmd_fwd_m = anchor_cmd_right_m = 0.0
                        anchor_wall_hits = 0
                        anchor_had_jump = False
                        open_loop_dist_m = open_loop_unc_cells = 0.0
                        pose.apply_map_anchor(
                            anc_jf.x, anc_jf.y, anc_jf.yaw_deg,
                            allow_online_cal=False, now_sec=time.monotonic(),
                            yaw_known=bool(anc_jf.yaw_known), preserve_camera_yaw=True,
                        )
                        aw_jf: AirWallAssessment | None = None
                        if outcome.aborted_blocked:
                            aw_jf = _assess_and_probe_air_wall(
                                pos_px=(float(anc_jf.x), float(anc_jf.y)),
                                blocked_bearing_deg=jump_brg,
                                hold_duration_s=max(float(outcome.elapsed_s), 0.75),
                                actual_disp_m=jump_approach_lk_fwd_m,
                                last_fr=(jump_approach_last_frame if jump_approach_last_frame is not None else prev_frame),
                            )
                        cur_path, goal_xy = _plan_route(tx, ty, "跨阶重规划")
                        wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                        if aw_jf is not None and (
                            aw_jf.should_abort_unreachable
                            or (aw_jf.kind == BarrierKind.CONFIRMED_AIR_WALL and not cur_path.reachable)
                        ):
                            runtime.log(
                                f"[空气墙中止] 跨阶无跳跃键受阻并确证目标位于空气墙后方不可达（原因={aw_jf.reason}）。"
                            )
                            pub.publish(
                                active=True, task_name="minimap_goto", phase="unreachable",
                                status_text="目标位于空气墙/未开放边界后方不可达",
                                island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                                pose=pose.snapshot(), current_path=(), target_xy=goal_xy,
                                trees=active_trees, overrides_revision=ov_rev, force=True,
                            )
                            if float(standby_sec) <= 0.0:
                                return MinimapGotoResult(
                                    False,
                                    island_id=cid,
                                    reached_targets=reached_count,
                                    final_xy=(pose.x, pose.y),
                                    reason="target_unreachable_air_wall",
                                )
                            cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
                            standby_until = time.monotonic() + max(2.0, float(standby_sec))
                        else:
                            standby_until = (time.monotonic() + max(2.0, float(standby_sec))) if not cur_path.reachable else None
                prev_8way_sector = None
                lk_monitor.reset(now_s=now_after_j, turn_loss_s=0.15)
                lk_blocked_streak = 0
                stall_det.reset(frame=runtime.capture(), now=now_after_j, reset_ticks=True)
                if pose.z is not None:
                    prev_elev_m = float(pose.z)
                last_tick_t = time.monotonic()
                continue

            # 固定视角地面非跨阶弦段：走 25 Hz 主轴长按 ΔΣ 精准定时弦执行器（截屏与停步解耦 + 无缝连弦 + 走廊自适应开图预算）。
            if fixed_camera and not need_jump_here and dist_wp > max(4.0, res_px * 0.22):
                pose.lock_camera(True)
                v_walk_mps = max(2.2, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
                corridor_clr_c = _estimate_corridor_clearance_cells(
                    clearance_map, grid, pose.x, pose.y, wps, wp_idx, px_per_m=px_per_m,
                )
                base_dist_b, base_unc_b = DeadReckoningKinematics.compute_adaptive_reprobe_budget(
                    corridor_clr_c, yaw_vector_calibrated,
                )
                if resolved_density == MapCheckpointDensity.LOW:
                    # 极少开图档（对齐 BPP V2 内陆 45m / 海岸 80m 盲走策略）：36~56m 内零周期开图，仅异常卡滞触发复核。
                    budget_dist_m, budget_unc_c = max(36.0, base_dist_b * 2.0), max(6.0, base_unc_b * 2.2)
                elif resolved_density == MapCheckpointDensity.HIGH:
                    budget_dist_m, budget_unc_c = base_dist_b * 0.50, base_unc_b * 0.55
                else:
                    budget_dist_m, budget_unc_c = base_dist_b, base_unc_b

                chord_m_full = dist_wp / max(1.0, px_per_m)
                is_jump_approach = lookahead_jump_idx is not None
                # 逼近规划跨阶点或崖沿入口点前留出缓冲距离交给防跳过跨阶执行器，避免盲步冲过或撞停台阶边沿。
                chord_target_m = max(0.0, chord_m_full - (0.85 if bool(wp.jump) else 0.45)) if is_jump_approach else chord_m_full
                rem_route_m = _remaining_meters(pose.x, pose.y, wps, wp_idx, px_per_m)
                want_early_yaw_cal = (
                    not yaw_vector_calibrated
                    and (
                        (not bool(anc0.yaw_known))
                        or (resolved_density == MapCheckpointDensity.HIGH and rem_route_m >= 8.0)
                        or (
                            resolved_density == MapCheckpointDensity.MEDIUM
                            and rem_route_m >= 18.0
                            and corridor_clr_c < 2.2
                        )
                    )
                )
                cap_m = chord_target_m
                will_hit_budget = False
                if want_early_yaw_cal and open_loop_dist_m < 3.6:
                    early_rem = max(0.4, 3.6 - open_loop_dist_m)
                    if cap_m > early_rem and rem_route_m > 4.5:
                        cap_m = early_rem
                        will_hit_budget = True
                elif open_loop_dist_m + cap_m >= budget_dist_m and rem_route_m > 2.0:
                    rem_b = max(0.8, budget_dist_m - open_loop_dist_m)
                    if cap_m > rem_b:
                        cap_m = rem_b
                        will_hit_budget = True

                is_final_chord = (wp_idx == len(wps) - 1) and (not will_hit_budget) and (not is_jump_approach)
                next_is_ground = (
                    (wp_idx + 1 < len(wps))
                    and (not is_jump_approach)
                    and (not bool(wps[wp_idx + 1].jump))
                    and (not will_hit_budget)
                )
                turn_from_body = _angle_diff_deg(last_body_yaw_deg, target_yaw)
                # 只有到达终点、触发开图预算或无法无缝衔接下一段地面弦时才释放按键，彻底消除中间拐点启停抖动。
                release_after = is_final_chord or will_hit_budget or (not next_is_ground and not is_jump_approach)

                chord_out = _execute_modulated_chord(
                    runtime,
                    driver,
                    rel_yaw_deg=yaw_err,
                    distance_m=cap_m,
                    speed_mps=v_walk_mps,
                    turn_angle_deg=turn_from_body,
                    continuous=moving_continuously,
                    release_on_finish=release_after,
                    lk_monitor=lk_monitor,
                    stall_det=stall_det,
                    runtime_base=runtime_base,
                    active_seq=active_seq,
                    cid=cid,
                    watch_jump_prompt=is_jump_approach,
                )
                if chord_out.last_frame is not None:
                    prev_frame = chord_out.last_frame
                if chord_out.executed_m > 1e-4:
                    rel_rad = math.radians(yaw_err)
                    pose.predict_motion(
                        chord_out.effective_move_s,
                        move_forward=math.cos(rel_rad),
                        move_right=math.sin(rel_rad),
                        sprinting=False,
                        dx_mouse=0.0,
                    )
                    pose.lock_camera(True)
                    anchor_arc_m = float(anchor_arc_m) + chord_out.executed_m
                    anchor_cmd_fwd_m = float(anchor_cmd_fwd_m) + chord_out.executed_m * math.cos(rel_rad)
                    anchor_cmd_right_m = float(anchor_cmd_right_m) + chord_out.executed_m * math.sin(rel_rad)
                    anchor_walk_sec = float(anchor_walk_sec) + chord_out.effective_move_s
                    open_loop_dist_m = float(open_loop_dist_m) + chord_out.executed_m
                    open_loop_unc_cells = float(open_loop_unc_cells) + DeadReckoningKinematics.compute_uncertainty_delta_cells(
                        chord_out.executed_m, turn_from_body, yaw_vector_calibrated, meters_per_cell=cell_m,
                    )
                    last_body_yaw_deg = target_yaw
                anchor_wall_hits = int(anchor_wall_hits) + int(chord_out.wall_hits)
                moving_continuously = (
                    not release_after
                    and not chord_out.stalled
                    and not chord_out.prompt_seen
                    and chord_out.retarget_cmd is None
                    and not chord_out.stopped
                )
                now_after_chord = time.monotonic()
                last_tick_t = now_after_chord
                if pose.z is not None:
                    prev_elev_m = float(pose.z)

                if chord_out.retarget_cmd is not None:
                    latest = chord_out.retarget_cmd
                    active_seq = int(latest["seq"])
                    tx, ty = float(latest["x"]), float(latest["y"])
                    air_wall_tracker.reset_leg()
                    cur_path, goal_xy = _plan_route(tx, ty, "路线重规划")
                    wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                    leg_start_t = now_after_chord
                    final_refined_leg = False
                    anchor_ref_xy = (float(pose.x), float(pose.y))
                    anchor_walk_sec = anchor_sprint_sec = anchor_arc_m = anchor_cmd_fwd_m = anchor_cmd_right_m = 0.0
                    anchor_wall_hits = 0
                    anchor_had_jump = False
                    open_loop_dist_m = open_loop_unc_cells = 0.0
                    moving_continuously = False
                    standby_until = (now_after_chord + max(2.0, float(standby_sec))) if not cur_path.reachable else None
                    stall_det.reset(frame=prev_frame, now=now_after_chord, reset_ticks=True)
                    lk_monitor.reset(now_s=now_after_chord, turn_loss_s=0.12)
                    continue

                if chord_out.prompt_seen:
                    # 提前看到跨阶 `[␣]` 提示，立刻把控制权交回下方跨阶触发分支。
                    moving_continuously = False
                    continue

                rem_m_c = _remaining_meters(pose.x, pose.y, wps, wp_idx, px_per_m)
                rem_jumps_c = sum(1 for w in wps[max(0, wp_idx - 1):] if w.jump)
                pub.publish(
                    active=True, task_name="minimap_goto", phase="navigating",
                    status_text=f"路点 {wp_idx + 1}/{len(wps)} · 剩余 {rem_m_c:.1f}m ({rem_jumps_c}跳)",
                    island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=wps[max(0, wp_idx - 1):], target_xy=goal_xy,
                    trees=active_trees, overrides_revision=ov_rev,
                )
                if (now_after_chord - last_progress_log_t) >= 2.0 or is_final_chord or chord_out.stalled:
                    last_progress_log_t = now_after_chord
                    runtime.log(
                        f"[寻路进度] 当前 px=({pose.x:.0f},{pose.y:.0f}) [{_cell_desc(grid, wg, pose.x, pose.y)}], "
                        f"航向={pose.yaw_deg:.0f}° → 路点 #{wp_idx}/{len(wps) - 1} ({wp.x:.0f},{wp.y:.0f})，"
                        f"剩余 {rem_m_c:.1f} m（开环={open_loop_dist_m:.1f}/{budget_dist_m:.0f}m, 净空={corridor_clr_c:.1f}格）"
                    )

                need_reprobe_chord = False
                chord_reprobe_reason = ""
                if chord_out.stalled:
                    need_reprobe_chord = True
                    chord_reprobe_reason = "hard_stalled"
                elif want_early_yaw_cal and open_loop_dist_m >= 3.4 and rem_m_c > 2.2:
                    need_reprobe_chord = True
                    chord_reprobe_reason = "yaw_cal"
                elif (open_loop_dist_m >= budget_dist_m or open_loop_unc_cells >= budget_unc_c) and rem_m_c > 2.2:
                    need_reprobe_chord = True
                    chord_reprobe_reason = "adaptive_budget"

                if need_reprobe_chord:
                    driver.release_all()
                    moving_continuously = False
                    pose.mark_reprobe_attempt(now_sec=now_after_chord)
                    if chord_out.stalled:
                        u_cell = grid.world_to_cell(prev_wp.x, prev_wp.y)
                        v_cell = grid.world_to_cell(wp.x, wp.y)
                        if u_cell != v_cell:
                            edge_key = (u_cell, v_cell)
                            edge_fail_counts[edge_key] = edge_fail_counts.get(edge_key, 0) + 1
                            if edge_fail_counts[edge_key] >= 2:
                                blocked_edges.add(edge_key)
                                if nav_graph is not None:
                                    pu = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(prev_wp.x, prev_wp.y))
                                    pv = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(wp.x, wp.y))
                                    loc_u = nav_graph.locate_point(pu[0], pu[1], y_hint=pose.z, max_snap_m=2.0)
                                    loc_v = nav_graph.locate_point(pv[0], pv[1], y_hint=pose.z, max_snap_m=2.0)
                                    if loc_u is not None and loc_v is not None and loc_u[0] != loc_v[0]:
                                        blocked_poly_edges.add((loc_u[0], loc_v[0]))
                                runtime.log(f"[闭环避障] 边 {u_cell}→{v_cell} 连续受阻，已临时封边绕行。")
                    anc = _locate_player_anchor(
                        runtime, pano_cache, h_rect, session=session, self_name=self_name,
                        planet_name=planet_name,
                        predicted_xy=(None if chord_out.stalled else (pose.x, pose.y)),
                        coord_mapper=coord_mapper,
                        cache_root=store.root, island_id=cid,
                    )
                    if anc is not None:
                        actual_m = math.hypot(anc.x - anchor_ref_xy[0], anc.y - anchor_ref_xy[1]) / max(1.0, px_per_m)
                        cmd_disp_m = math.hypot(anchor_cmd_fwd_m, anchor_cmd_right_m)
                        straight_seg = (
                            not chord_out.stalled
                            and anchor_sprint_sec <= 0.01
                            and anchor_wall_hits == 0
                            and anchor_arc_m >= 0.8
                            and (cmd_disp_m / max(1e-6, anchor_arc_m)) >= 0.95
                        )
                        if straight_seg and anchor_walk_sec >= 0.45 and speed_est.update(actual_m, anchor_walk_sec):
                            pose.config.v_walk_px_s = round(speed_est.speed_mps * px_per_m, 3)
                        if (
                            not chord_out.stalled
                            and anchor_wall_hits == 0
                            and actual_m >= 1.4
                            and cmd_disp_m >= 1.4
                            and 0.50 <= (actual_m / cmd_disp_m) <= 1.75
                        ):
                            brg_true = _bearing_deg(anchor_ref_xy[0], anchor_ref_xy[1], anc.x, anc.y)
                            rel_cmd = math.degrees(math.atan2(anchor_cmd_right_m, anchor_cmd_fwd_m)) % 360.0
                            cam_yaw_meas = (brg_true - rel_cmd) % 360.0
                            dyaw = _angle_diff_deg(pose.yaw_deg, cam_yaw_meas)
                            if (not yaw_vector_calibrated) or abs(dyaw) <= 25.0:
                                blend = 1.0 if not yaw_vector_calibrated else 0.65
                                old_yaw = pose.yaw_deg
                                pose.yaw_deg = (old_yaw + dyaw * blend) % 360.0
                                yaw_vector_calibrated = True
                                runtime.log(
                                    f"[视角自标定] 双点实测位移={actual_m:.2f}m（真方位={brg_true:.1f}°, 指令角={rel_cmd:.1f}°），"
                                    f"修正锁定视角 {old_yaw:.1f}° → {pose.yaw_deg:.1f}°（Δ={dyaw:+.1f}°）"
                                )
                        pre_reset_arc_m = float(anchor_arc_m)
                        anchor_ref_xy = (float(anc.x), float(anc.y))
                        anchor_walk_sec = anchor_sprint_sec = anchor_arc_m = anchor_cmd_fwd_m = anchor_cmd_right_m = 0.0
                        anchor_wall_hits = 0
                        anchor_had_jump = False
                        open_loop_dist_m = open_loop_unc_cells = 0.0
                        pose.apply_map_anchor(
                            anc.x, anc.y, anc.yaw_deg,
                            allow_online_cal=False, now_sec=time.monotonic(),
                            yaw_known=bool(anc.yaw_known), preserve_camera_yaw=True,
                        )
                        runtime.log(
                            f"[闭环纠偏] 原因={chord_reprobe_reason}，M图重定位至 ({anc.x:.0f},{anc.y:.0f}) "
                            f"[{_cell_desc(grid, wg, anc.x, anc.y)}]，航向={pose.yaw_deg:.1f}°"
                        )
                        aw_eval: AirWallAssessment | None = None
                        if chord_out.stalled:
                            # 长距离开环末段才撞墙时，actual_m 包含前段自由行走里程，须使用 SparseLk 停滞帧前向位移避免漏判。
                            stall_disp_m = (
                                float(chord_out.stall_forward_m)
                                if pre_reset_arc_m > 1.8
                                else min(float(actual_m), float(chord_out.stall_forward_m))
                            )
                            aw_eval = _assess_and_probe_air_wall(
                                pos_px=(float(anc.x), float(anc.y)),
                                blocked_bearing_deg=target_yaw,
                                hold_duration_s=max(float(chord_out.elapsed_s), 0.75),
                                actual_disp_m=stall_disp_m,
                                last_fr=(chord_out.last_frame if chord_out.last_frame is not None else prev_frame),
                            )
                        cur_path, goal_xy = _plan_route(tx, ty, "纠偏重规划")
                        wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                        if aw_eval is not None and (
                            aw_eval.should_abort_unreachable
                            or (aw_eval.kind == BarrierKind.CONFIRMED_AIR_WALL and not cur_path.reachable)
                        ):
                            runtime.log(
                                f"[空气墙中止] 确证目标位于空气墙/未开放边界后方不可达（原因={aw_eval.reason}），立即停止撞墙。"
                            )
                            pub.publish(
                                active=True, task_name="minimap_goto", phase="unreachable",
                                status_text="目标位于空气墙/未开放边界后方不可达",
                                island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                                pose=pose.snapshot(), current_path=(), target_xy=goal_xy,
                                trees=active_trees, overrides_revision=ov_rev, force=True,
                            )
                            if float(standby_sec) <= 0.0:
                                return MinimapGotoResult(
                                    False,
                                    island_id=cid,
                                    reached_targets=reached_count,
                                    final_xy=(pose.x, pose.y),
                                    reason="target_unreachable_air_wall",
                                )
                            cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
                            standby_until = time.monotonic() + max(2.0, float(standby_sec))
                        else:
                            standby_until = (time.monotonic() + max(2.0, float(standby_sec))) if not cur_path.reachable else None
                    stall_det.reset(frame=runtime.capture(), now=time.monotonic(), reset_ticks=True)
                    lk_monitor.reset(now_s=time.monotonic(), turn_loss_s=0.12)
                    lk_blocked_streak = 0
                    if pose.z is not None:
                        prev_elev_m = float(pose.z)
                    last_tick_t = time.monotonic()
                continue

            turn_dx = 0
            if fixed_camera:
                # P2 默认固定视角优先：精确量化至 8 向 WASD 单位矢量（带 4° 滞回防界线抖动），
                # 保证按键方向、航位推算与 SparseLk 监督三者完全一致，消除 0.15 死区导致的 36° 偏航与假滑墙。
                prev_8way_sector, fwd_cmd, right_cmd = quantize_8way_camera_cmd(
                    yaw_err, prev_sector=prev_8way_sector, hysteresis_deg=4.0,
                )
                pose.lock_camera(True)
                want_sprint = dist_goal >= res_px * 3.5 and not need_jump_here
            else:
                dpp = max(0.03, float(pose.config.deg_per_mouse_px))
                if abs(yaw_err) >= 2.2:
                    gain = 0.72 if abs(yaw_err) > 28.0 else 0.50
                    turn_dx = int(max(-190, min(190, round((yaw_err / dpp) * gain))))
                pose.unlock_camera()
                if turn_dx != 0:
                    driver.turn(turn_dx, 0)
                fwd_cmd = 1.0 if abs(yaw_err) <= 58.0 else 0.0
                right_cmd = 0.0
                want_sprint = (
                    fwd_cmd > 0.5
                    and abs(yaw_err) <= 18.0
                    and dist_goal >= res_px * 3.5
                    and not need_jump_here
                )

            moving_now = math.hypot(fwd_cmd, right_cmd) > 0.25
            cur_frame = runtime.capture()
            driver.set_sprint(want_sprint, frame=cur_frame, now=now)
            sprinting_now = driver.sprint_controller.is_active(cur_frame) if cur_frame is not None else False
            if sprinting_now:
                if sprint_since is None:
                    sprint_since = float(now)
            else:
                sprint_since = None

            driver.move(fwd_cmd, right_cmd)
            prompt_visible = cur_frame is not None and has_jump_prompt(
                cur_frame,
                vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
            )
            if not prompt_visible:
                jump_prompt_latched = False
            elif moving_now and not jump_prompt_latched and jumper.can_jump(now):
                # 仅在视觉命中 `[␣]` 且已过跳跃冷却时触发起跳，避免未到台阶前盲按或在冷却期空等补跳。
                jump_prompt_latched = True
                jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                if need_jump_here:
                    def _press_step_dir() -> None:
                        driver.move(fwd_cmd, right_cmd)

                    def _tap_step_jump() -> bool:
                        return jumper.try_jump(driver.adapter, jump_b, now=time.monotonic(), prompt_visible=prompt_visible)

                    # 规划跨台阶段走实机标定定时抬键状态机：Space 后短持方向 0.20s 即抬键收招 0.80s，消除落地过冲。
                    outcome = execute_timed_step_jump(
                        press_dir=_press_step_dir,
                        release_dir=driver.release_all,
                        tap_jump=_tap_step_jump,
                        has_prompt=lambda: True,
                        post_space_hold_s=step_timing.post_space_hold_seconds,
                        landing_settle_s=step_timing.landing_settle_seconds,
                        sleep_fn=runtime.sleep,
                        should_stop=lambda: bool(runtime.stopped),
                    )
                    if outcome.jumps_triggered > 0:
                        step_dt = step_timing.expected_jump_meters / max(1.0, float(pose.config.v_walk_px_s) / max(1.0, px_per_m))
                        pose.predict_motion(
                            step_dt,
                            move_forward=fwd_cmd,
                            move_right=right_cmd,
                            sprinting=False,
                            dx_mouse=0.0,
                        )
                        last_body_yaw_deg = target_yaw
                        moving_continuously = False
                        open_loop_dist_m = float(open_loop_dist_m) + step_timing.expected_jump_meters
                        open_loop_unc_cells = float(open_loop_unc_cells) + 0.15
                        if wp.jump and wp_idx < len(wps) - 1:
                            wp_idx += 1
                        prev_8way_sector = None
                        now_after: float = time.monotonic()
                        lk_monitor.reset(now_s=now_after, turn_loss_s=0.15)
                        lk_blocked_streak = 0
                        stall_det.reset(frame=runtime.capture(), now=now_after, reset_ticks=True)
                        last_tick_t = now_after
                        continue
                else:
                    jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)

            if moving_now:
                step_v_mps = float(pose.config.v_sprint_px_s if sprinting_now else pose.config.v_walk_px_s) / max(1.0, px_per_m)
                step_ds_m = math.hypot(float(fwd_cmd), float(right_cmd)) * step_v_mps * float(dt)
                anchor_arc_m = float(anchor_arc_m) + step_ds_m
                anchor_cmd_fwd_m = float(anchor_cmd_fwd_m) + float(fwd_cmd) * step_v_mps * float(dt)
                anchor_cmd_right_m = float(anchor_cmd_right_m) + float(right_cmd) * step_v_mps * float(dt)
                if sprinting_now:
                    anchor_sprint_sec = float(anchor_sprint_sec) + float(dt)
                else:
                    anchor_walk_sec = float(anchor_walk_sec) + float(dt)
            pose.predict_motion(
                dt, move_forward=fwd_cmd, move_right=right_cmd, sprinting=sprinting_now,
                dx_mouse=float(turn_dx), sprint_age_s=(None if sprint_since is None else (now - sprint_since)),
            )
            if turn_dx == 0:
                pose.lock_camera(True)
            pose.observe_visual_frame(
                cur_frame, dt, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
            )

            stalled = False
            cur_elev_m: float | None = (
                float(pose.z)
                if pose.z is not None
                else (float(prev_elev_m) if prev_elev_m is not None else None)
            )
            delta_elev_m = (
                (cur_elev_m - float(prev_elev_m))
                if (cur_elev_m is not None and prev_elev_m is not None)
                else 0.0
            )
            prev_elev_m = cur_elev_m
            if moving_now and cur_frame is not None:
                if abs(turn_dx) >= 18:
                    # 大幅转镜帧的屏幕流由相机旋转主导，刷新稀疏 LK 宽限窗避免假撞墙。
                    lk_monitor.reset(now_s=now, turn_loss_s=0.12)
                    lk_blocked_streak = 0
                else:
                    exp_mps = (float(pose.config.v_sprint_px_s if sprinting_now else pose.config.v_walk_px_s) / max(1.0, px_per_m))
                    lk_sample = lk_monitor.observe(
                        cur_frame,
                        now,
                        cmd_right=right_cmd,
                        cmd_fwd=fwd_cmd,
                        delta_elev_m=delta_elev_m,
                        expected_speed_mps=exp_mps,
                    )
                    if lk_sample.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                        lk_blocked_streak += 1
                        anchor_wall_hits = int(anchor_wall_hits) + 1
                        last_lk_stall_fwd_m = max(0.0, float(lk_sample.d_fwd_m))
                        # 跳跃键只有在靠近可跳处才会亮起；画面未见 `[␣]` 时严禁盲按 Space，避免对平地/空气墙空跳。
                        if need_jump_here and prompt_visible and lk_blocked_streak == 1 and jumper.can_jump(now):
                            jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                            jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
                        if lk_blocked_streak >= 2:
                            stalled = True
                    elif lk_sample.verdict == MotionVerdict.FREE:
                        lk_blocked_streak = 0
                        stall_det.reset(frame=cur_frame, now=now, reset_ticks=True)
                    elif lk_sample.verdict == MotionVerdict.LOW_TEXTURE:
                        lk_blocked_streak = 0
                        stalled, mot = stall_det.update_frame(cur_frame, now, scene_motion)
                        if stalled:
                            last_lk_stall_fwd_m = 0.0
                        if need_jump_here and prompt_visible and mot is not None and mot < 1.6 and jumper.can_jump(now):
                            # 无纹理画面回退帧差停滞检测，同样必须以画面 `[␣]` 跳跃键亮起为前置门控。
                            jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                            jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
            else:
                stall_det.clear_frame()
                lk_monitor.reset(now_s=now, turn_loss_s=0.12)
                lk_blocked_streak = 0
            prev_frame = cur_frame

            rem_m = _remaining_meters(pose.x, pose.y, wps, wp_idx, px_per_m)
            rem_jumps = sum(1 for w in wps[max(0, wp_idx - 1):] if w.jump)
            pub.publish(
                active=True, task_name="minimap_goto", phase="navigating",
                status_text=f"路点 {wp_idx + 1}/{len(wps)} · 剩余 {rem_m:.1f}m ({rem_jumps}跳)",
                island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                pose=pose.snapshot(), current_path=wps[max(0, wp_idx - 1):], target_xy=goal_xy,
                trees=active_trees, overrides_revision=ov_rev,
            )
            if (now - last_progress_log_t) >= 2.0:
                last_progress_log_t = now
                runtime.log(
                    f"[寻路进度] 当前 px=({pose.x:.0f},{pose.y:.0f}) [{_cell_desc(grid, wg, pose.x, pose.y)}], "
                    f"航向={pose.yaw_deg:.0f}° → 路点 #{wp_idx}/{len(wps) - 1} ({wp.x:.0f},{wp.y:.0f})，剩余 {rem_m:.1f} m"
                )

            reprobe_dec = pose.should_reprobe_map(now_sec=now, hard_stalled=stalled)
            anchor_pred_disp_m = math.hypot(anchor_cmd_fwd_m, anchor_cmd_right_m)
            # 第一性原理双点视角自标定 + 16×16 区块安全边界护栏：
            # 1) 固定视角起跑后先在 ~3.2m（恒严格小于 4.8m 半区块解缠半径，即使初始箭头被悬崖/帽子遮挡偏差 60° 也能精准锁真块）
            #    执行一次双点相位锁，直接用真位移矢量标定真实相机航向至 ±0.8°；
            # 2) 已标定后按检查点密度限制最大开环位移（high=5.5m / medium=7.5m / low=11.0m），杜绝开环飘跨 8 格解缠错块。
            need_early_yaw_cal = (
                fixed_camera
                and not yaw_vector_calibrated
                and not bool(anc0.yaw_known)
                and anchor_pred_disp_m >= 3.4
                and anchor_wall_hits == 0
                and dist_goal > res_px * 1.8
            )
            max_open_loop_m = {"high": 10.0, "medium": 22.0, "low": 40.0}.get(resolved_density.value, 22.0)
            need_chunk_guard = (
                fixed_camera
                and not need_jump_here
                and open_loop_dist_m >= max_open_loop_m
                and dist_goal > res_px * 2.0
            )
            do_reprobe = bool(reprobe_dec.should_reprobe or need_early_yaw_cal or need_chunk_guard)
            reprobe_reason = (
                reprobe_dec.reason
                if reprobe_dec.should_reprobe
                else ("yaw_cal" if need_early_yaw_cal else "chunk_guard")
            )
            if do_reprobe:
                driver.release_all()
                pose.mark_reprobe_attempt(now_sec=now)
                if stalled:
                    u_cell = grid.world_to_cell(prev_wp.x, prev_wp.y)
                    v_cell = grid.world_to_cell(wp.x, wp.y)
                    if u_cell != v_cell:
                        edge_key = (u_cell, v_cell)
                        edge_fail_counts[edge_key] = edge_fail_counts.get(edge_key, 0) + 1
                        if edge_fail_counts[edge_key] >= 2:
                            blocked_edges.add(edge_key)
                            if nav_graph is not None:
                                pu = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(prev_wp.x, prev_wp.y))
                                pv = coord_mapper.cell_to_world_xy(*coord_mapper.pano_to_cell(wp.x, wp.y))
                                loc_u = nav_graph.locate_point(pu[0], pu[1], y_hint=pose.z, max_snap_m=2.0)
                                loc_v = nav_graph.locate_point(pv[0], pv[1], y_hint=pose.z, max_snap_m=2.0)
                                if loc_u is not None and loc_v is not None and loc_u[0] != loc_v[0]:
                                    blocked_poly_edges.add((loc_u[0], loc_v[0]))
                            runtime.log(f"[闭环避障] 边 {u_cell}→{v_cell} 连续受阻，已临时封边绕行。")
                anc = _locate_player_anchor(
                    runtime, pano_cache, h_rect, session=session, self_name=self_name,
                    planet_name=planet_name,
                    predicted_xy=(None if stalled else (pose.x, pose.y)),
                    coord_mapper=coord_mapper,
                    cache_root=store.root, island_id=cid,
                )
                if anc is not None:
                    actual_m = math.hypot(anc.x - anchor_ref_xy[0], anc.y - anchor_ref_xy[1]) / max(1.0, px_per_m)
                    straight_seg = (
                        not stalled
                        and anchor_sprint_sec <= 0.01
                        and anchor_wall_hits == 0
                        and anchor_arc_m >= 0.8
                        and (anchor_pred_disp_m / max(1e-6, anchor_arc_m)) >= 0.95
                    )
                    if straight_seg and anchor_walk_sec >= 0.45:
                        if speed_est.update(actual_m, anchor_walk_sec):
                            pose.config.v_walk_px_s = round(speed_est.speed_mps * px_per_m, 3)
                    if (
                        fixed_camera
                        and not stalled
                        and anchor_wall_hits == 0
                        and actual_m >= 1.4
                        and anchor_pred_disp_m >= 1.4
                        and 0.50 <= (actual_m / anchor_pred_disp_m) <= 1.75
                    ):
                        brg_true = _bearing_deg(anchor_ref_xy[0], anchor_ref_xy[1], anc.x, anc.y)
                        rel_cmd = math.degrees(math.atan2(anchor_cmd_right_m, anchor_cmd_fwd_m)) % 360.0
                        cam_yaw_meas = (brg_true - rel_cmd) % 360.0
                        dyaw = _angle_diff_deg(pose.yaw_deg, cam_yaw_meas)
                        if (not yaw_vector_calibrated) or abs(dyaw) <= 25.0:
                            blend = 1.0 if not yaw_vector_calibrated else 0.65
                            old_yaw = pose.yaw_deg
                            pose.yaw_deg = (old_yaw + dyaw * blend) % 360.0
                            yaw_vector_calibrated = True
                            runtime.log(
                                f"[视角自标定] 双点实测位移={actual_m:.2f}m（真方位={brg_true:.1f}°, 指令角={rel_cmd:.1f}°），"
                                f"修正锁定视角 {old_yaw:.1f}° → {pose.yaw_deg:.1f}°（Δ={dyaw:+.1f}°）"
                            )
                    pre_reset_hold_s = float(anchor_walk_sec + anchor_sprint_sec)
                    pre_reset_arc_m2 = float(anchor_arc_m)
                    anchor_ref_xy = (float(anc.x), float(anc.y))
                    anchor_walk_sec = 0.0
                    anchor_sprint_sec = 0.0
                    anchor_arc_m = 0.0
                    anchor_cmd_fwd_m = 0.0
                    anchor_cmd_right_m = 0.0
                    anchor_wall_hits = 0
                    anchor_had_jump = False
                    open_loop_dist_m = 0.0
                    open_loop_unc_cells = 0.0
                    moving_continuously = False
                    # 固定视角下角色橙箭头代表身向而非相机航向，仅校正 (x, y) 保留锁定（或刚自标定的）相机航向。
                    pose.apply_map_anchor(
                        anc.x,
                        anc.y,
                        anc.yaw_deg,
                        allow_online_cal=(not fixed_camera),
                        now_sec=time.monotonic(),
                        yaw_known=bool(anc.yaw_known),
                        preserve_camera_yaw=fixed_camera,
                    )
                    if pose.last_online_cal_updated:
                        cal.update(pose.calibration_dict())
                        try:
                            store.save_calibration(cid, cal)
                        except OSError:
                            pass
                    runtime.log(
                        f"[闭环纠偏] 原因={reprobe_reason}，M图重定位至 ({anc.x:.0f},{anc.y:.0f}) "
                        f"[{_cell_desc(grid, wg, anc.x, anc.y)}]，航向={pose.yaw_deg:.1f}°"
                    )
                    aw_eval2: AirWallAssessment | None = None
                    if stalled:
                        stall_disp_m2 = (
                            float(last_lk_stall_fwd_m)
                            if pre_reset_arc_m2 > 1.8
                            else min(float(actual_m), float(last_lk_stall_fwd_m))
                        )
                        aw_eval2 = _assess_and_probe_air_wall(
                            pos_px=(float(anc.x), float(anc.y)),
                            blocked_bearing_deg=target_yaw,
                            hold_duration_s=max(pre_reset_hold_s, 0.75),
                            actual_disp_m=stall_disp_m2,
                            last_fr=cur_frame,
                        )
                    cur_path, goal_xy = _plan_route(tx, ty, "纠偏重规划")
                    wp_idx = 1 if len(cur_path.waypoints) >= 2 else 0
                    if aw_eval2 is not None and (
                        aw_eval2.should_abort_unreachable
                        or (aw_eval2.kind == BarrierKind.CONFIRMED_AIR_WALL and not cur_path.reachable)
                    ):
                        runtime.log(
                            f"[空气墙中止] 确证目标位于空气墙/未开放边界后方不可达（原因={aw_eval2.reason}），立即停止撞墙。"
                        )
                        pub.publish(
                            active=True, task_name="minimap_goto", phase="unreachable",
                            status_text="目标位于空气墙/未开放边界后方不可达",
                            island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                            pose=pose.snapshot(), current_path=(), target_xy=goal_xy,
                            trees=active_trees, overrides_revision=ov_rev, force=True,
                        )
                        if float(standby_sec) <= 0.0:
                            return MinimapGotoResult(
                                False,
                                island_id=cid,
                                reached_targets=reached_count,
                                final_xy=(pose.x, pose.y),
                                reason="target_unreachable_air_wall",
                            )
                        cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
                        standby_until = time.monotonic() + max(2.0, float(standby_sec))
                    else:
                        standby_until = (time.monotonic() + max(2.0, float(standby_sec))) if not cur_path.reachable else None
                stall_det.reset(frame=runtime.capture(), now=time.monotonic(), reset_ticks=True)
                lk_monitor.reset(now_s=time.monotonic(), turn_loss_s=0.12)
                lk_blocked_streak = 0
                if pose.z is not None:
                    prev_elev_m = float(pose.z)
                last_tick_t = time.monotonic()
                continue

            runtime.sleep(0.055)

        return MinimapGotoResult(reached_count > 0, island_id=cid, reached_targets=reached_count, final_xy=(pose.x, pose.y), reason="ok" if reached_count > 0 else "standby_done")
    finally:
        driver.release_all()
        pub.close(phase="idle", status_text=f"{planet_name} (定点完成)")


@agent_action("maapetit.minimap_goto")
class MinimapGotoAction(CustomAction):
    """小地图点击定点寻路测试 CustomAction。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "小地图定点寻路参数")
        raw_x, raw_y = params.get("target_x"), params.get("target_y")
        tx = float(raw_x) if raw_x not in (None, "") else None
        ty = float(raw_y) if raw_y not in (None, "") else None
        raw_wx, raw_wz = params.get("target_world_x"), params.get("target_world_z")
        t_world_xz = (
            (float(raw_wx), float(raw_wz))
            if (raw_wx not in (None, "") and raw_wz not in (None, ""))
            else None
        )
        raw_col, raw_row = params.get("target_col"), params.get("target_row")
        t_cell = (
            (float(raw_col), float(raw_row))
            if (raw_col not in (None, "") and raw_row not in (None, ""))
            else None
        )
        standby = float(params.get("standby_sec", 25.0) if params.get("standby_sec") not in (None, "") else 25.0)
        raw_density = params.get("map_checkpoint_density") or params.get("checkpoint_density")
        density = str(raw_density).strip() if raw_density not in (None, "") else None
        raw_fixed = params.get("fixed_camera")
        fixed_cam = True if raw_fixed in (None, "") else str(raw_fixed).strip().lower() not in ("0", "false", "no", "off")
        raw_cache = params.get("use_game_cache")
        # 默认开启纯缓存直启，避免新用户未执行 60 步拼图时在默认入口直接返回 no_island_cache。
        use_cache = True if raw_cache in (None, "") else str(raw_cache).strip().lower() not in ("0", "false", "no", "off")
        runtime = Runtime(context)
        return run_minimap_goto(
            runtime,
            island_id=str(params.get("island_id") or ""),
            target_x=tx,
            target_y=ty,
            target_world_xz=t_world_xz,
            target_cell=t_cell,
            standby_sec=standby,
            account_uid=str(params.get("account_uid") or ""),
            checkpoint_density=density,
            fixed_camera=fixed_cam,
            use_game_cache=use_cache,
        ).succeeded


__all__ = ["MinimapGotoAction", "MinimapGotoResult", "run_minimap_goto"]

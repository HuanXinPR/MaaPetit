"""高保真离线单测：标定运动学、8 邻域防切角拓扑、多标签 Pareto A* 与路径编译。"""
from __future__ import annotations

import heapq
import math
import random
import subprocess
import sys
import unittest

import numpy as np

from maapetit.agent.navigation.jump_edges import HeightTerrain, JumpTable
from maapetit.agent.navigation.time_cost_planner import (
    AnchorPolicy,
    CellId,
    DeadReckoningKinematics,
    EdgeKind,
    FixReason,
    GridLink,
    GridPoint,
    GridSpec,
    KeyMask,
    MapKey,
    MapMetadata,
    MotionModel,
    MotionPhase,
    MotionProfile,
    NavCell,
    NavGoal,
    NavPlanError,
    NavTopology,
    ObstacleView,
    Region,
    RoutePolicy,
    RoutePreRehearsalPlanner,
    RouteRequest,
    SegmentKind,
    Suppression,
    Surface,
    TimeCostSearch,
    TravelMode,
    TwinFrame,
    TwinState,
    build_nav_topology,
    wrap_180,
    wrap_360,
)
from maapetit.agent.navigation.weighted_grid import (
    TERRAIN_CLIFF_1,
    TERRAIN_FLAT,
    TERRAIN_WATER_DEEP,
    WeightedTraversableGrid,
    build_topology_from_weighted_grid,
)


def _make_grid(
    width: int,
    height: int,
    *,
    blocked: set[tuple[int, int]] | None = None,
    elevations: dict[tuple[int, int], float] | None = None,
    risks: dict[tuple[int, int], float] | None = None,
    clearances: dict[tuple[int, int], float] | None = None,
    links: list[GridLink] | None = None,
    extra_cells: list[NavCell] | None = None,
    map_id: str = "test-map",
    meters_per_cell: float = 0.6,
) -> NavTopology:
    blocked_set = blocked or set()
    elev_map = elevations or {}
    risk_map = risks or {}
    clr_map = clearances or {}
    spec = GridSpec(width=width, height=height, meters_per_cell=meters_per_cell, level_meters=0.6, north_yaw_deg=0.0)
    meta = MapMetadata(key=MapKey(map_id, "init"), spec=spec)
    cells: list[NavCell] = []
    extra_ids = {c.id for c in (extra_cells or [])}
    for row in range(height):
        for col in range(width):
            cid = CellId(col, row, 0)
            if cid in extra_ids:
                continue
            if (col, row) in blocked_set:
                cells.append(NavCell(cid, elev_map.get((col, row), 0.0), Region.NONE, Surface.BLOCKED))
                continue
            r_sec = risk_map.get((col, row), 0.0)
            surf = Surface.BUFFER if r_sec > 0.0 else Surface.CLEAR
            cells.append(
                NavCell(
                    cid,
                    elev_map.get((col, row), 0.0),
                    Region.OPEN_AREA,
                    surf,
                    clearance_m=clr_map.get((col, row), 0.0),
                    risk_seconds=r_sec,
                )
            )
    if extra_cells:
        cells.extend(extra_cells)
    use_auto_clearance = not clr_map
    return build_nav_topology(
        meta,
        cells,
        links or [],
        compute_clearance="auto" if use_auto_clearance else False,
    )


def _brute_dijkstra_cost(
    grid: NavTopology,
    overlay: ObstacleView,
    policy: RoutePolicy,
    model: MotionModel,
    pose: TwinState,
    goal: NavGoal,
) -> float:
    """独立暴力状态空间 Dijkstra（零启发式、零 Pareto 截断，用于高精度对拍）。"""
    profile = model.profile
    gait = KeyMask.SHIFT if policy.mode == TravelMode.SPRINT else (KeyMask.CTRL if policy.mode == TravelMode.SLOW else KeyMask.NONE)
    speed, error = profile.gait(gait)
    search_helper = TimeCostSearch(grid, overlay, policy, model)
    start = CellId(int(round(pose.col)), int(round(pose.row)), pose.layer)

    def _norm(deg: float) -> float:
        v = round(wrap_360(deg), 6)
        return 0.0 if v >= 360.0 or abs(v) < 1e-9 else v

    # 状态与搜索器对齐，当 preserve_drift_until_fix=True 且无锚定清零时净空不受漂移分支影响；
    # 若存在净空赤字导致漂移相关，把漂移量化进状态键或直接关闭净空赤字测试纯权图对拍。
    init_state = (start, _norm(pose.body_yaw_deg), _norm(pose.camera_yaw_deg), True, False)
    dist: dict[tuple[CellId, float, float, bool, bool], float] = {init_state: 0.0}
    pq: list[tuple[float, int, tuple[CellId, float, float, bool, bool], float]] = [(0.0, 0, init_state, pose.estimated_drift_cells)]
    order = 1
    best = math.inf

    while pq:
        cur_cost, _, st, cur_drift = heapq.heappop(pq)
        if cur_cost > dist.get(st, math.inf) + 1e-12:
            continue
        if cur_cost > best + 1e-10:
            break
        cid, heading, cam, stopped, stair = st
        if cid == goal.cell:
            extra = profile.pulse_ms / 1000.0 if (goal.facing_deg is not None and abs(wrap_180(heading - goal.facing_deg)) > 1e-6) else 0.0
            if cur_cost + extra < best:
                best = cur_cost + extra
            continue
        for edge in grid.edges_from(cid):
            if not search_helper.allowed(edge, cur_drift):
                continue
            is_jump = edge.kind == EdgeKind.STEP
            is_stair = edge.kind == EdgeKind.STAIR
            is_turn = abs(wrap_180(heading - edge.bearing_deg)) > 1e-6
            continuous = (not stopped) and (not is_jump) and (not is_turn) and (stair == is_stair)
            use_direct_walk = (
                not is_jump
                and gait == KeyMask.NONE
                and bool(policy.direct_walk_turns)
                and MotionProfile.is_direct_walk_turn(heading, edge.bearing_deg)
            )
            need_pulse = is_turn and not use_direct_walk
            pulse = profile.pulse_ms if need_pulse else 0.0
            drift = cur_drift + (profile.walking.pulse_cells if need_pulse else 0.0)
            from_heading = edge.bearing_deg if need_pulse else heading
            loss = 0.0 if continuous else MotionProfile.loss_seconds(gait, from_heading, edge.bearing_deg)
            sec = edge.length_m / speed + loss + pulse / 1000.0
            drift += (
                (edge.length_m / speed) * error.speed_mps
                + (0.0 if continuous else speed * error.timing_seconds)
                + edge.length_m * math.sin(math.radians(error.yaw_deg))
            ) / model.scale
            step_cost = sec + (policy.turn_penalty_seconds if (not is_jump and not continuous) else 0.0) + search_helper.risk(edge, drift)
            nxt_st = (edge.dst, _norm(edge.bearing_deg), cam, is_jump, is_stair)
            nxt_cost = cur_cost + step_cost
            if nxt_cost < dist.get(nxt_st, math.inf) - 1e-12:
                dist[nxt_st] = nxt_cost
                heapq.heappush(pq, (nxt_cost, order, nxt_st, drift))
                order += 1
    return best


class TimeCostPlannerTests(unittest.TestCase):
    def test_pure_algorithm_import_boundary(self) -> None:
        """纯算法模块严禁引入 cv2 / ctypes / numpy / win32 强依赖。"""
        code = (
            "import sys; "
            "import maapetit.agent.navigation.time_cost_planner as m; "
            "bad = [k for k in ('cv2', 'ctypes', 'numpy', 'win32api') if k in sys.modules]; "
            "assert not bad, f'forbidden imports loaded: {bad}'; "
            "print(m.MotionProfile().walk_mps)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("2.9924", proc.stdout)

    def test_kinematics_constants_de_double_compensation_and_tick_invariance(self) -> None:
        profile = MotionProfile()
        self.assertAlmostEqual(profile.walk_mps, 2.9924, places=6)
        self.assertAlmostEqual(profile.sprint_mps, 4.339, places=6)
        self.assertAlmostEqual(profile.slow_mps, 0.875, places=6)
        self.assertAlmostEqual(profile.pulse_ms, 70.0, places=6)
        self.assertAlmostEqual(profile.deg_per_dx, 0.053618, places=6)
        self.assertAlmostEqual(profile.jump_seconds, 0.95, places=6)

        # 步行死区 [0.6m, 3.0m] 线性插值 95.0ms -> 167.1ms；冲刺满载 41.1ms
        self.assertAlmostEqual(DeadReckoningKinematics.interpolate_walk_dead_time_ms(0.3), 95.0, places=6)
        self.assertAlmostEqual(DeadReckoningKinematics.interpolate_walk_dead_time_ms(0.6), 95.0, places=6)
        self.assertAlmostEqual(DeadReckoningKinematics.interpolate_walk_dead_time_ms(1.8), 131.05, places=6)
        self.assertAlmostEqual(DeadReckoningKinematics.interpolate_walk_dead_time_ms(3.0), 167.1, places=6)
        self.assertAlmostEqual(DeadReckoningKinematics.interpolate_walk_dead_time_ms(5.0), 167.1, places=6)
        self.assertAlmostEqual(DeadReckoningKinematics.startup_loss_ms(2.0, TravelMode.SPRINT), 41.1, places=6)

        # 脉冲转向明显比直转更省时（90°: 0.070+0.0697=0.1397s < 0.2816s；180°: 0.070+0.0736=0.1436s < 0.1701s）
        direct_90 = MotionProfile.loss_seconds(KeyMask.W, 0.0, 90.0)
        pulsed_90 = profile.pulse_ms / 1000.0 + MotionProfile.loss_seconds(KeyMask.W, 90.0, 90.0)
        self.assertAlmostEqual(direct_90, 0.2816, places=6)
        self.assertAlmostEqual(pulsed_90, 0.1397, places=6)
        self.assertLess(pulsed_90, direct_90)

        direct_180 = MotionProfile.loss_seconds(KeyMask.W, 0.0, 180.0)
        pulsed_180 = profile.pulse_ms / 1000.0 + MotionProfile.loss_seconds(KeyMask.W, 180.0, 180.0)
        self.assertAlmostEqual(direct_180, 0.1701, places=6)
        self.assertAlmostEqual(pulsed_180, 0.1436, places=6)
        self.assertLess(pulsed_180, direct_180)

        # compute_hold_ms 去双重补偿：脉冲后或连续段不重复叠加转向/死区损耗
        hold_direct = DeadReckoningKinematics.compute_hold_ms(3.0, TravelMode.WALK, turn_from_prev_deg=90.0)
        hold_pulsed = DeadReckoningKinematics.compute_hold_ms(
            3.0, TravelMode.WALK, turn_from_prev_deg=90.0, pre_turn_pulsed=True
        )
        hold_cont = DeadReckoningKinematics.compute_hold_ms(
            3.0, TravelMode.WALK, turn_from_prev_deg=90.0, continuous=True
        )
        self.assertGreater(hold_direct, hold_pulsed)
        self.assertGreater(hold_pulsed, hold_cont)
        self.assertEqual(hold_cont, int(round(3.0 / 2.9924 * 1000.0)))

        # MotionModel.integrate 严格 tick 无关
        model = MotionModel(profile, meters_per_cell=0.6)
        s0 = TwinState(col=5.0, row=10.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=0.0)
        one_shot = model.integrate(s0, KeyMask.W, 0.0, 0.0, 2.4)
        cur = s0
        ticks = [0.0, 0.03, 0.05, 0.11, 0.25, 0.67, 1.33, 2.4]
        for t0, t1 in zip(ticks, ticks[1:]):
            cur = model.integrate(cur, KeyMask.W, 0.0, t0, t1)
        self.assertAlmostEqual(cur.col, one_shot.col, places=12)
        self.assertAlmostEqual(cur.row, one_shot.row, places=12)
        self.assertAlmostEqual(cur.body_yaw_deg, one_shot.body_yaw_deg, places=12)
        self.assertAlmostEqual(cur.estimated_drift_cells, one_shot.estimated_drift_cells, places=12)

        # 跳跃水平位移窗 [0.21, 0.54]s 精确门控且 tick 无关
        j_pre = model.jump(s0, 90.0, 1.2, 0.0, 0.21)
        self.assertAlmostEqual(j_pre.col, s0.col, places=12)
        j_mid = model.jump(j_pre, 90.0, 1.2, 0.21, 0.375)
        self.assertAlmostEqual(j_mid.col, s0.col + 1.0, places=12)
        j_end = model.jump(j_mid, 90.0, 1.2, 0.375, 0.54)
        self.assertAlmostEqual(j_end.col, s0.col + 2.0, places=12)
        j_post = model.jump(j_end, 90.0, 1.2, 0.54, 0.95)
        self.assertAlmostEqual(j_post.col, s0.col + 2.0, places=12)

    def test_topology_anti_corner_cutting_clearance_and_stable_revision(self) -> None:
        # 5x5 全平地：外圈净空 0.3m，次圈 0.9m，中心 1.5m
        topo_full = _make_grid(5, 5)
        self.assertAlmostEqual(topo_full.get(CellId(0, 0, 0)).clearance_m, 0.3, places=9)  # type: ignore[union-attr]
        self.assertAlmostEqual(topo_full.get(CellId(1, 1, 0)).clearance_m, 0.9, places=9)  # type: ignore[union-attr]
        self.assertAlmostEqual(topo_full.get(CellId(2, 2, 0)).clearance_m, 1.5, places=9)  # type: ignore[union-attr]

        # 缺角障碍：在 (1,0) 放阻断，禁止 (0,0) -> (1,1) 对角切角
        topo_wall = _make_grid(3, 3, blocked={(1, 0)})
        diag_from_origin = [e for e in topo_wall.edges_from(CellId(0, 0, 0)) if e.dst == CellId(1, 1, 0)]
        self.assertEqual(diag_from_origin, [])

        # 高差 >0.20m：把 (1,0) 抬高到 0.25m，同样禁止 (0,0) -> (1,1) 切角
        topo_slope = _make_grid(3, 3, elevations={(1, 0): 0.25})
        self.assertEqual([e for e in topo_slope.edges_from(CellId(0, 0, 0)) if e.dst == CellId(1, 1, 0)], [])

        # SHA-256 revision 与输入顺序无关，内容改动即变化
        spec = GridSpec(3, 3, 0.6, 0.6, 0.0)
        meta = MapMetadata(MapKey("rev-map", "raw"), spec)
        cells = [NavCell(CellId(c, r, 0), 0.0, Region.OPEN_AREA, Surface.CLEAR) for r in range(3) for c in range(3)]
        t1 = build_nav_topology(meta, cells)
        t2 = build_nav_topology(meta, list(reversed(cells)))
        self.assertEqual(len(t1.revision), 64)
        self.assertEqual(t1.revision, t2.revision)
        mutated = [NavCell(CellId(1, 1, 0), 0.0, Region.OPEN_AREA, Surface.BUFFER, risk_seconds=0.5) if c.id == CellId(1, 1, 0) else c for c in cells]
        t3 = build_nav_topology(meta, mutated)
        self.assertNotEqual(t1.revision, t3.revision)

    def test_random_weighted_graphs_match_brute_dijkstra_within_1e9(self) -> None:
        """12 张随机加权地形图与独立暴力 Dijkstra 对拍，精度 <= 1e-9。"""
        profile = MotionProfile(anchor_meters=1000.0)
        model = MotionModel(profile, meters_per_cell=0.6)
        checked = 0
        for seed in range(1, 20):
            rng = random.Random(seed * 97)
            w, h = 8, 8
            blocked: set[tuple[int, int]] = set()
            risks: dict[tuple[int, int], float] = {}
            clearances: dict[tuple[int, int], float] = {}
            for r in range(h):
                for c in range(w):
                    if (c, r) in ((0, 0), (w - 1, h - 1)):
                        clearances[(c, r)] = 3.0
                        continue
                    if rng.random() < 0.22:
                        blocked.add((c, r))
                    else:
                        clearances[(c, r)] = 3.0
                        if rng.random() < 0.35:
                            risks[(c, r)] = round(rng.uniform(0.05, 1.4), 4)
            topo = _make_grid(w, h, blocked=blocked, risks=risks, clearances=clearances, map_id=f"rand-{seed}")
            overlay_risk = {
                CellId(c, r, 0): round(rng.uniform(0.05, 0.8), 4)
                for r in range(h)
                for c in range(w)
                if (c, r) not in blocked and rng.random() < 0.2
            }
            overlay = ObstacleView(topo.metadata.key, version=0, risk_seconds=overlay_risk)
            # 交替验证默认全 8 向直转 (direct_walk_turns=True) 与传统脉冲转向 (direct_walk_turns=False) 与暴力 Dijkstra 对拍 <= 1e-9
            policy = RoutePolicy(
                allow_diagonal=True,
                mode=TravelMode.WALK,
                preserve_drift_until_fix=True,
                direct_walk_turns=(seed % 2 == 1),
            )
            search = TimeCostSearch(topo, overlay, policy, model)
            start_pose = TwinState(col=0.0, row=0.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=90.0)
            goal = NavGoal(CellId(w - 1, h - 1, 0), tolerance_cells=0.5, facing_deg=0.0 if seed % 2 == 0 else None)

            brute = _brute_dijkstra_cost(topo, overlay, policy, model, start_pose, goal)
            if not math.isfinite(brute):
                with self.assertRaises(NavPlanError):
                    search.find(start_pose, goal)
                continue

            astar_moves = search.find(start_pose, goal, dijkstra=False)
            dijk_moves = search.find(start_pose, goal, dijkstra=True)
            end_heading_a = astar_moves[-1].edges[-1].bearing_deg if astar_moves else start_pose.body_yaw_deg
            facing_a = profile.pulse_ms / 1000.0 if (goal.facing_deg is not None and TimeCostSearch.changed(end_heading_a, goal.facing_deg)) else 0.0
            astar_cost = sum(m.cost for m in astar_moves) + facing_a
            end_heading_d = dijk_moves[-1].edges[-1].bearing_deg if dijk_moves else start_pose.body_yaw_deg
            facing_d = profile.pulse_ms / 1000.0 if (goal.facing_deg is not None and TimeCostSearch.changed(end_heading_d, goal.facing_deg)) else 0.0
            dijk_cost = sum(m.cost for m in dijk_moves) + facing_d

            self.assertLessEqual(abs(astar_cost - brute), 1e-9, msg=f"seed={seed}: astar={astar_cost} brute={brute}")
            self.assertLessEqual(abs(dijk_cost - brute), 1e-9, msg=f"seed={seed}: dijk={dijk_cost} brute={brute}")
            checked += 1
            if checked >= 12:
                break
        self.assertGreaterEqual(checked, 12)

    def test_clearance_deficit_avoidance_and_preserve_drift_anti_cheat(self) -> None:
        """高漂移下动态净空赤字惩罚应引导绕行宽廊；preserve_drift_until_fix 禁止中途虚拟清零。"""
        # 行 1 为短窄通道（clearance=0.30m，上方 row=0 与下方 row=2 阻断）；下方行 3..5 为宽阔走廊（clearance=1.20m）
        w, h = 9, 6
        blocked = {(c, 0) for c in range(2, 7)} | {(c, 2) for c in range(2, 7)}
        clearances: dict[tuple[int, int], float] = {}
        for r in range(h):
            for c in range(w):
                if (c, r) in blocked:
                    continue
                clearances[(c, r)] = 0.30 if (r == 1 and 2 <= c <= 6) else 1.20
        topo = _make_grid(w, h, blocked=blocked, clearances=clearances, map_id="clearance-map")
        overlay = ObstacleView(topo.metadata.key, version=0)
        profile = MotionProfile(anchor_meters=2.0)
        model = MotionModel(profile, meters_per_cell=0.6)
        # 1) 默认策略启用普适障碍远离缓冲（preferred_clearance_m=0.90）：即使零漂移也拒绝主动钻双侧贴墙窄缝，走下方宽廊
        policy_default = RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, preserve_drift_until_fix=True)
        pose_clean = TwinState(col=1.0, row=1.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=90.0, estimated_drift_cells=0.0)
        goal = NavGoal(CellId(7, 1, 0))
        moves_default = TimeCostSearch(topo, overlay, policy_default, model).find(pose_clean, goal)
        rows_default = {e.dst.row for m in moves_default for e in m.edges}
        self.assertTrue(any(r >= 3 for r in rows_default), f"default obstacle buffer must repel narrow wall-hugging corridor, got {rows_default}")

        # 2) 显式关闭静缓冲（preferred_clearance_m=0.0）时验证动态漂移净空赤字与 preserve_drift_until_fix 防作弊机制
        policy_strict = RoutePolicy(
            allow_diagonal=True,
            mode=TravelMode.WALK,
            preserve_drift_until_fix=True,
            preferred_clearance_m=0.0,
        )
        moves_clean = TimeCostSearch(topo, overlay, policy_strict, model).find(pose_clean, goal)
        rows_clean = {e.dst.row for m in moves_clean for e in m.edges}
        self.assertEqual(rows_clean, {1})

        # 高漂移（1.2 格 -> required = 0.13 + 0.72 = 0.85m > 0.30m 窄道净空）触发 4.0*min(deficit, 0.5) 绕开窄道走下方宽廊
        pose_drifted = TwinState(col=1.0, row=1.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=90.0, estimated_drift_cells=1.2)
        moves_drifted = TimeCostSearch(topo, overlay, policy_strict, model).find(pose_drifted, goal)
        rows_drifted = {e.dst.row for m in moves_drifted for e in m.edges}
        self.assertTrue(any(r >= 3 for r in rows_drifted), f"expected wide corridor detour, got rows={rows_drifted}")

        # preserve_drift_until_fix=True 时即使超出 anchor_meters=2.0，终点累计漂移不归零
        self.assertGreater(moves_drifted[-1].drift, 1.2)
        policy_reset = RoutePolicy(
            allow_diagonal=True,
            mode=TravelMode.WALK,
            preserve_drift_until_fix=False,
            preferred_clearance_m=0.0,
        )
        moves_reset = TimeCostSearch(topo, overlay, policy_reset, model).find(pose_clean, goal)
        # 无 preserve 时长途超过 2.0m 会在中段重置漂移，使末段漂移低于 preserve=True 场景
        self.assertLess(moves_reset[-1].drift, moves_clean[-1].drift)

    def test_double_step_paired_camera_transaction_and_segment_compiler(self) -> None:
        """验证单格窄高台 DoubleStep 双跳、北向成对 Turn->DoubleStep->Restore 事务、同向合并与 70ms 脉冲转向。"""
        # 布局（行 0..2，列 0..9）：
        # - col 0..2, layer 0 (elev 0.0): 低层平台（从 (0,1) 先向东走 2 格合并同向段到 (2,1)）
        # - col 3, layer 0 (elev 0.0): 1 级前裙边 step_seam（同时充当窄台前侧干裙边与 step-up-1 跨缝）
        # - col 4, layer 1 (elev 0.6): 单格窄高台 (narrow=True)，上下 (4,0)/(4,2) 同高支撑
        # - col 5, layer 1 (elev 0.6): 2 级前裙边 step_seam（同时充当窄台后侧干裙边与 step-up-2 跨缝）
        # - col 6..8, layer 2 (elev 1.2): 高层平台，(6,1) 落点 + (7,1) 后侧支撑
        spec = GridSpec(width=9, height=3, meters_per_cell=0.6, level_meters=0.6, north_yaw_deg=0.0)
        meta = MapMetadata(MapKey("double-step-map", "raw"), spec, supports_map_ui=True)
        cells: list[NavCell] = []
        for r in range(3):
            for c in range(3):
                cells.append(NavCell(CellId(c, r, 0), 0.0, Region.OPEN_AREA, Surface.CLEAR, clearance_m=0.9))
            cells.append(NavCell(CellId(3, r, 0), 0.0, Region.OPEN_AREA, Surface.BLOCKED, clearance_m=0.0, step_seam=True))
            cells.append(
                NavCell(
                    CellId(4, r, 1),
                    0.6,
                    Region.OPEN_AREA,
                    Surface.CLEAR,
                    clearance_m=0.9,
                    narrow=(r == 1),
                )
            )
            cells.append(NavCell(CellId(5, r, 1), 0.6, Region.OPEN_AREA, Surface.BLOCKED, clearance_m=0.0, step_seam=True))
            for c in range(6, 9):
                cells.append(NavCell(CellId(c, r, 2), 1.2, Region.OPEN_AREA, Surface.CLEAR, clearance_m=0.9))

        links = [
            GridLink(CellId(2, 1, 0), CellId(4, 1, 1), EdgeKind.STEP, "step-up-1"),
            GridLink(CellId(4, 1, 1), CellId(6, 1, 2), EdgeKind.STEP, "step-up-2"),
        ]
        topo = build_nav_topology(meta, cells, links, compute_clearance=False)
        overlay = ObstacleView(topo.metadata.key, version=0)
        # 起点在 (0,1,0) 身向朝北 0°，需要 70ms 脉冲转向 90° 向东直行 2 格到 (2,1,0)，再东向双跳上 2 层到 (7,1,2)
        start_state = TwinState(
            col=0.0, row=1.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=0.0, camera_offset_from_north_deg=0.0
        )
        start_frame = TwinFrame(seq=0, mono_ms=0, state=start_state, phase=MotionPhase.IDLE, overlay_version=0)
        req = RouteRequest(
            start=start_frame,
            goals=(NavGoal(CellId(7, 1, 2), tolerance_cells=0.5, key_target=True),),
            policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK),
            profile_id="CN-0.2",
        )
        plan = RoutePreRehearsalPlanner().rehearse(topo, overlay, req)

        kinds = [seg.kind for seg in plan.segments]
        self.assertEqual(
            kinds,
            [SegmentKind.AXIS, SegmentKind.TURN, SegmentKind.DOUBLE_STEP, SegmentKind.RESTORE, SegmentKind.AXIS],
        )
        # 默认步行直转模式：第 1 段合并 (0,1)->(1,1)->(2,1) 并直接 90° 直转（pre_turn_ms=0）
        self.assertEqual(len(plan.segments[0].edges), 2)
        self.assertAlmostEqual(plan.segments[0].pre_turn_ms, 0.0, places=6)

        # 显式关闭 direct_walk_turns 时保留 70ms 原地转向脉冲
        req_pulse = RouteRequest(
            start=start_frame,
            goals=(NavGoal(CellId(7, 1, 2), tolerance_cells=0.5, key_target=True),),
            policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, direct_walk_turns=False),
            profile_id="CN-0.2",
        )
        plan_pulse = RoutePreRehearsalPlanner().rehearse(topo, overlay, req_pulse)
        self.assertAlmostEqual(plan_pulse.segments[0].pre_turn_ms, 70.0, places=6)

        # Turn(+90°) -> DoubleStep -> Restore(-90°) 共享同一 turn_pair_id，结束相机回到正北 0°
        turn_seg, step_seg, restore_seg = plan.segments[1], plan.segments[2], plan.segments[3]
        self.assertIsNotNone(turn_seg.turn_pair_id)
        self.assertEqual(turn_seg.turn_pair_id, step_seg.turn_pair_id)
        self.assertEqual(turn_seg.turn_pair_id, restore_seg.turn_pair_id)
        self.assertAlmostEqual(turn_seg.turn_deg, 90.0, places=6)
        self.assertAlmostEqual(restore_seg.turn_deg, -90.0, places=6)
        self.assertEqual(len(step_seg.edges), 2)
        self.assertFalse(turn_seg.can_anchor_after)
        self.assertFalse(step_seg.can_anchor_after)
        self.assertTrue(restore_seg.can_anchor_after)
        self.assertAlmostEqual(restore_seg.expected_end.camera_yaw_deg, 0.0, places=6)
        self.assertEqual(plan.segments[-1].expected_end.layer, 2)

    def test_anchor_policy_priority_and_suppression(self) -> None:
        policy = AnchorPolicy(uses_map=True, threshold_meters=25.0, anchored=False)
        # 初始 Start 锚定在抑制期（如转镜/台阶/窄台）被拦截
        for flag in (
            Suppression.BODY_TURN,
            Suppression.CAMERA_TRANSACTION,
            Suppression.SINGLE_STEP,
            Suppression.DOUBLE_STEP,
            Suppression.NARROW_LANDING,
            Suppression.RESTORE,
        ):
            self.assertIsNone(policy.evaluate(0.0, safe_stop=True, suppressed=flag))

        start_permit = policy.evaluate(0.0, safe_stop=True)
        self.assertIsNotNone(start_permit)
        assert start_permit is not None
        self.assertEqual(start_permit.reason, FixReason.START)
        policy.map_opened(start_permit)
        policy.complete(start_permit, accepted=True)
        self.assertEqual(policy.map_opens, 1)

        # 优先级验证：Start < LongDistance < KeyTarget < Recovery
        self.assertLess(FixReason.START, FixReason.LONG_DISTANCE)
        self.assertLess(FixReason.LONG_DISTANCE, FixReason.KEY_TARGET)
        self.assertLess(FixReason.KEY_TARGET, FixReason.RECOVERY)

        # 长途 + 关键目标 + 故障在同一抑制窗排队，解除抑制后签发最高优先级 Recovery
        self.assertIsNone(policy.evaluate(26.0, safe_stop=False))
        self.assertEqual(policy.pending_reason, FixReason.LONG_DISTANCE)
        self.assertIsNone(policy.evaluate(0.0, safe_stop=True, suppressed=Suppression.DOUBLE_STEP, key_target=CellId(3, 3, 0)))
        self.assertEqual(policy.pending_reason, FixReason.KEY_TARGET)
        self.assertIsNone(policy.evaluate(0.0, safe_stop=True, suppressed=Suppression.CAMERA_TRANSACTION, confirmed_fault=True))
        self.assertEqual(policy.pending_reason, FixReason.RECOVERY)

        rec_permit = policy.evaluate(0.0, safe_stop=True)
        self.assertIsNotNone(rec_permit)
        assert rec_permit is not None
        self.assertEqual(rec_permit.reason, FixReason.RECOVERY)
        policy.complete(rec_permit, accepted=True)
        self.assertEqual(policy.distance_m, 0.0)

    def test_bridge_from_weighted_grid_runs_time_cost_search(self) -> None:
        gh, gw = 6, 8
        cost = np.ones((gh, gw), dtype=np.float32)
        jump = np.zeros((gh, gw), dtype=np.uint8)
        tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        # 中间一列放深水墙（留最下方通路），并在 (2,2) 放高代价缓冲格
        cost[:4, 4] = np.inf
        tcode[:4, 4] = TERRAIN_WATER_DEEP
        cost[2, 2] = 3.0
        cost[5, 4] = 1.0
        # 再放一段 0->1 层高程台阶测试桥接
        height = np.zeros((gh, gw), dtype=np.float32)
        height[:, 6:] = 0.6
        tcode[:4, 4] = TERRAIN_CLIFF_1
        by_src = {4 * gw + 5: ((4 * gw + 6, 1.0, 0),)}
        jtable = JumpTable(by_src=by_src, edges=frozenset({(4 * gw + 5, 4 * gw + 6)}), kinds={"up": 1})
        wgrid = WeightedTraversableGrid(
            cost=cost,
            jump_mask=jump,
            terrain_code=tcode,
            resolution_px=6,
            terrain=HeightTerrain(height=height, cell_meters=0.6, jumps=jtable),
        )
        topo = build_topology_from_weighted_grid(wgrid, map_id="bridge-test")
        self.assertEqual(topo.metadata.key.map_id, "bridge-test")
        # 缓冲格风险 > 0，水/崖格为 BLOCKED
        self.assertGreater(topo.get(CellId(2, 2, 0)).risk_seconds, 0.0)  # type: ignore[union-attr]
        self.assertEqual(topo.get(CellId(4, 1, 0)).surface, Surface.BLOCKED)  # type: ignore[union-attr]
        # 桥接后可直接用 TimeCostSearch 跨越水域缺口并上 1 层台阶
        step_edges = [e for e in topo.edges_from(CellId(5, 4, 0)) if e.kind == EdgeKind.STEP]
        self.assertEqual(len(step_edges), 1)
        model = MotionModel(MotionProfile(), meters_per_cell=0.6)
        overlay = ObstacleView(topo.metadata.key, version=0)
        search = TimeCostSearch(topo, overlay, RoutePolicy(), model)
        moves = search.find(TwinState(col=1.0, row=1.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0), NavGoal(CellId(7, 4, 1)))
        self.assertTrue(any(e.kind == EdgeKind.STEP for m in moves for e in m.edges))
        self.assertEqual(moves[-1].edges[-1].dst, CellId(7, 4, 1))

    def test_goal_travel_policy_anchor_distance_override_in_rehearsal(self) -> None:
        """单目标 travel_policy.anchor_distance_m 在全局未覆写时也须于预演中生效。"""
        topo = _make_grid(10, 3, map_id="goal-anchor-map")
        overlay = ObstacleView(topo.metadata.key, version=0)
        start_state = TwinState(
            col=0.0, row=1.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=90.0, camera_offset_from_north_deg=0.0
        )
        start_frame = TwinFrame(seq=0, mono_ms=0, state=start_state, phase=MotionPhase.IDLE, overlay_version=0)
        # 全局 policy 未设 anchor_distance_m（profile 默认 25m），但单目标覆写为 1.2m（2 格）
        goal_policy = RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, anchor_distance_m=1.2)
        req = RouteRequest(
            start=start_frame,
            goals=(NavGoal(CellId(6, 1, 0), tolerance_cells=0.5, travel_policy=goal_policy),),
            policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, anchor_distance_m=None),
            profile_id="CN-0.2",
        )
        plan = RoutePreRehearsalPlanner().rehearse(topo, overlay, req)
        reasons = [fix.reason for fix in plan.anchors]
        self.assertIn(FixReason.LONG_DISTANCE, reasons)

    def test_obstacle_repulsion_avoids_wall_hugging_and_keeps_bottleneck_passable(self) -> None:
        """普适障碍远离惩罚应避免在开放场贴障碍边缘滑行，同时必经窄门仍沿中线 100% 可达。"""
        # 1) 开放场地中央放置 4x4 障碍，默认策略不应贴着障碍紧邻的第 1 圈（clearance=0.15m）滑行
        blocked = {(c, r) for c in range(7, 11) for r in range(7, 11)}
        topo = _make_grid(18, 18, blocked=blocked, meters_per_cell=0.3, map_id="open-repel")
        overlay = ObstacleView(topo.metadata.key, version=0)
        start = TwinFrame(
            seq=0,
            mono_ms=0,
            state=TwinState(col=4.0, row=9.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0),
            phase=MotionPhase.IDLE,
        )
        req = RouteRequest(
            start=start,
            goals=(NavGoal(CellId(13, 9, 0), tolerance_cells=0.5),),
            policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK),
        )
        plan = RoutePreRehearsalPlanner().rehearse(topo, overlay, req)
        visited_cells = [e.dst for seg in plan.segments for e in seg.edges]
        min_clr = min(topo.get(cid).clearance_m for cid in visited_cells)  # type: ignore[union-attr]
        # 紧邻障碍第一圈 clearance=0.15m、第二圈=0.45m、第三圈=0.75m；开放场地必须明显远离第一圈贴边
        self.assertGreaterEqual(min_clr, 0.70, f"expected path to keep comfortable clearance, got min_clr={min_clr}")

        # 2) 必经单格窄门（无其他绕路）：软惩罚绝不阻塞可达性
        wall = {(5, r) for r in range(11) if r != 5}
        topo_gate = _make_grid(11, 11, blocked=wall, meters_per_cell=0.6, map_id="gate-map")
        gate_overlay = ObstacleView(topo_gate.metadata.key, version=0)
        gate_start = TwinFrame(
            seq=0,
            mono_ms=0,
            state=TwinState(col=2.0, row=5.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0),
            phase=MotionPhase.IDLE,
        )
        gate_req = RouteRequest(
            start=gate_start,
            goals=(NavGoal(CellId(8, 5, 0), tolerance_cells=0.5),),
            policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK),
        )
        gate_plan = RoutePreRehearsalPlanner().rehearse(topo_gate, gate_overlay, gate_req)
        self.assertIn(CellId(5, 5, 0), [e.dst for seg in gate_plan.segments for e in seg.edges])

    def test_subcell_start_compensation_eliminates_arrival_tolerance_crash(self) -> None:
        """任意二维连续亚格起点（含对角最大偏移 ~0.70 格）在默认 tolerance_cells=0.5 下均稳定收敛。"""
        topo = _make_grid(16, 16, meters_per_cell=0.3, map_id="subcell-map")
        overlay = ObstacleView(topo.metadata.key, version=0)
        planner = RoutePreRehearsalPlanner()
        # 测试 4 个格角极值偏移（距最近格心欧氏距离 ~0.68 格 > 0.50 格）及单轴/双轴目标
        for dc, dr in ((0.49, 0.48), (-0.49, 0.48), (0.48, -0.49), (-0.49, -0.48)):
            for goal_cell in (CellId(10, 4, 0), CellId(10, 10, 0), CellId(4, 11, 0)):
                start = TwinFrame(
                    seq=0,
                    mono_ms=0,
                    state=TwinState(col=4.0 + dc, row=4.0 + dr, layer=0, elevation_m=0.0, body_yaw_deg=0.0),
                    phase=MotionPhase.IDLE,
                )
                req = RouteRequest(
                    start=start,
                    goals=(NavGoal(goal_cell, tolerance_cells=0.5, facing_deg=0.0),),
                    policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK),
                )
                plan = planner.rehearse(topo, overlay, req)
                end_st = plan.segments[-1].expected_end
                err = math.hypot(end_st.col - goal_cell.col, end_st.row - goal_cell.row)
                self.assertLessEqual(err, 0.5 + 1e-6, msg=f"offset=({dc},{dr}) goal={goal_cell} err={err}")

    def test_checkpoint_density_low_medium_high_anchor_scheduling(self) -> None:
        """寻路检查点密度 low/medium/high 应单调控制长途开图锚点数量，且 low 档禁用周期长途开图。"""
        # 50 格 * 0.6m = 30m 直线：high(12m) >= 2 次长途锚定；medium(45m) 0 次；low(zero_periodic) 0 次
        topo = _make_grid(60, 5, meters_per_cell=0.6, map_id="density-map")
        # 启用 supports_map_ui 才允许排程开图锚点
        topo = build_nav_topology(
            MapMetadata(MapKey("density-map", "init"), topo.metadata.spec, supports_map_ui=True),
            topo.cells,
            compute_clearance=False,
        )
        overlay = ObstacleView(topo.metadata.key, version=0)
        start = TwinFrame(
            seq=0,
            mono_ms=0,
            state=TwinState(col=2.0, row=2.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0),
            phase=MotionPhase.IDLE,
        )
        planner = RoutePreRehearsalPlanner()
        counts: dict[str, int] = {}
        for density in ("low", "medium", "high"):
            req = RouteRequest(
                start=start,
                goals=(NavGoal(CellId(56, 2, 0), tolerance_cells=0.5),),
                policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, checkpoint_density=density),
            )
            plan = planner.rehearse(topo, overlay, req)
            counts[density] = sum(1 for f in plan.anchors if f.reason == FixReason.LONG_DISTANCE)
        self.assertEqual(counts["low"], 0)
        self.assertGreaterEqual(counts["high"], 2)
        self.assertGreaterEqual(counts["high"], counts["medium"])
        self.assertGreaterEqual(counts["medium"], counts["low"])

    def test_45_and_135_degree_direct_walk_turns_calibrated(self) -> None:
        """全 8 向步行直转（0/45/90/135/180°）均已标定；非 45° 整数倍畸形角仍严格拒绝。"""
        self.assertAlmostEqual(MotionProfile.loss_seconds(KeyMask.W | KeyMask.D, 0.0, 45.0), 0.0701, places=6)
        self.assertAlmostEqual(MotionProfile.loss_seconds(KeyMask.S | KeyMask.D, 0.0, 135.0), 0.1748, places=6)
        with self.assertRaises(ValueError):
            MotionProfile.loss_seconds(KeyMask.W, 0.0, 27.0)

    def test_bridge_bidirectional_step_and_nvdb_elevation_tolerance(self) -> None:
        """真实 NVDB 1 层高差（0.56~0.66m）应支持双向（上跳+下跳）STEP 规划，且 1.2m 两层陡崖仍不可单步直跳。"""
        from maapetit.agent.navigation.jump_edges import build_grid_terrain

        gh, gw = 12, 16
        cost = np.ones((gh, gw), dtype=np.float32)
        jump = np.zeros((gh, gw), dtype=np.uint8)
        tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        # 左侧 0.00m 低地，中间 0.56m 实测 NVDB 1 层台地，右侧 1.80m 高崖（差 1.24m，不可 1 步上跳）
        height = np.zeros((gh, gw), dtype=np.float32)
        height[:, 6:12] = np.float32(0.56)
        height[:, 12:] = np.float32(1.80)
        walk = np.ones((gh, gw), dtype=bool)

        terrain = build_grid_terrain(height, walkable=walk, nav_walkable=walk, grid_shape=(gh, gw), cell_meters=0.6)
        self.assertIsNotNone(terrain)
        wgrid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=6, terrain=terrain)
        topo = build_topology_from_weighted_grid(wgrid, map_id="bidir-step")
        overlay = ObstacleView(topo.metadata.key, version=0)
        planner = RoutePreRehearsalPlanner()

        # 上跳：0.00m (layer 0) -> 0.56m (layer 1)
        up_start = TwinFrame(seq=0, mono_ms=0, state=TwinState(col=2.0, row=6.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0), phase=MotionPhase.IDLE)
        up_plan = planner.rehearse(
            topo,
            overlay,
            RouteRequest(
                start=up_start,
                goals=(NavGoal(CellId(9, 6, 1), tolerance_cells=0.5),),
                policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, keep_view_on_step=True),
            ),
        )
        self.assertTrue(any(seg.kind == SegmentKind.SINGLE_STEP for seg in up_plan.segments))
        self.assertEqual(up_plan.segments[-1].expected_end.layer, 1)

        # 下跳：0.56m (layer 1) -> 0.00m (layer 0)
        dn_start = TwinFrame(seq=0, mono_ms=0, state=TwinState(col=9.0, row=6.0, layer=1, elevation_m=0.56, body_yaw_deg=270.0), phase=MotionPhase.IDLE)
        dn_plan = planner.rehearse(
            topo,
            overlay,
            RouteRequest(
                start=dn_start,
                goals=(NavGoal(CellId(2, 6, 0), tolerance_cells=0.5),),
                policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, keep_view_on_step=True),
            ),
        )
        self.assertTrue(any(seg.kind == SegmentKind.SINGLE_STEP for seg in dn_plan.segments))
        self.assertEqual(dn_plan.segments[-1].expected_end.layer, 0)

        # 仅高程场（jumps=None）也应自动合成双向 1 层台阶边，且禁止直跳 1.80m（layer 3）高崖
        wgrid_raw = WeightedTraversableGrid(
            cost=cost,
            jump_mask=jump,
            terrain_code=tcode,
            resolution_px=6,
            terrain=HeightTerrain(height=height, cell_meters=0.6, jumps=None),
        )
        topo_raw = build_topology_from_weighted_grid(wgrid_raw, map_id="raw-height-step")
        self.assertTrue(any(e.kind == EdgeKind.STEP for e in topo_raw.edges_from(CellId(5, 6, 0))))
        self.assertTrue(any(e.kind == EdgeKind.STEP for e in topo_raw.edges_from(CellId(6, 6, 1))))
        self.assertFalse(any(e.kind == EdgeKind.STEP for e in topo_raw.edges_from(CellId(11, 6, 1))))

    def test_step_timed_release_and_root_motion_landing_compensation(self) -> None:
        """验证单跳精准定时释放参数、Root Motion 跨距扣减与执行器严格抬键顺序。"""
        from maapetit.agent.navigation.jump_edges import build_grid_terrain
        from maapetit.agent.navigation.motion import execute_timed_step_jump

        profile = MotionProfile()
        t_single = profile.step_execution_timing(1, up=True)
        self.assertLess(t_single.post_space_hold_seconds, profile.jump_seconds)
        self.assertAlmostEqual(t_single.expected_jump_meters, 1.228, places=3)
        self.assertEqual(t_single.inter_step_delay_seconds, 0.0)
        t_double = profile.step_execution_timing(2, up=True)
        self.assertGreater(t_double.inter_step_delay_seconds, 0.0)

        # 规划层验证：1 格上跳 (col 5 -> col 6) 后继续向东直走至 col 9，
        # SINGLE_STEP 按实测 Root Motion 推进至 col ~7.05，后续直行段自动扣减重叠距离且终态精准落点
        gh, gw = 10, 12
        cost = np.ones((gh, gw), dtype=np.float32)
        jump = np.zeros((gh, gw), dtype=np.uint8)
        tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        height = np.zeros((gh, gw), dtype=np.float32)
        height[:, 6:] = np.float32(0.60)
        walk = np.ones((gh, gw), dtype=bool)
        terrain = build_grid_terrain(height, walkable=walk, nav_walkable=walk, grid_shape=(gh, gw), cell_meters=0.6)
        wgrid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=6, terrain=terrain)
        topo = build_topology_from_weighted_grid(wgrid, map_id="step-rm-comp")
        overlay = ObstacleView(topo.metadata.key, version=0)
        planner = RoutePreRehearsalPlanner(profile=profile)
        start = TwinFrame(seq=0, mono_ms=0, state=TwinState(col=2.0, row=5.0, layer=0, elevation_m=0.0, body_yaw_deg=90.0), phase=MotionPhase.IDLE)
        plan = planner.rehearse(
            topo,
            overlay,
            RouteRequest(
                start=start,
                goals=(NavGoal(CellId(9, 5, 1), tolerance_cells=0.5),),
                policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK, keep_view_on_step=True),
            ),
        )
        step_idx = next(i for i, s in enumerate(plan.segments) if s.kind == SegmentKind.SINGLE_STEP)
        step_seg = plan.segments[step_idx]
        after_seg = plan.segments[step_idx + 1]
        # 跳过 col 5 -> col 6 后按 1.228m 推进，落点应接近 col 7.05 而非仅 col 6.0
        self.assertGreater(step_seg.expected_end.col, 6.8)
        # 后续直行段 (col 6 -> col 9 原本 1.80m ≈ 671ms) 扣减重叠 0.63m 后应明显缩短（< 520ms）且精确落到 col 9.0
        self.assertLess(after_seg.hold_ms, 520.0)
        self.assertAlmostEqual(plan.segments[-1].expected_end.col, 9.0, delta=0.08)

        # 执行器验证：模拟第 3 帧亮灯，确认 press_dir -> tap_jump -> sleep(0.20) -> release_dir -> sleep(0.80)
        clock = [0.0]
        events: list[tuple[str, float]] = []
        checks = [0]

        def _sleep(dt: float) -> None:
            events.append(("sleep", round(dt, 4)))
            clock[0] += dt

        def _has_prompt() -> bool:
            checks[0] += 1
            return checks[0] >= 3

        outcome = execute_timed_step_jump(
            press_dir=lambda: events.append(("press_dir", round(clock[0], 4))),
            release_dir=lambda: events.append(("release_dir", round(clock[0], 4))),
            tap_jump=lambda: events.append(("tap_jump", round(clock[0], 4))),
            has_prompt=_has_prompt,
            post_space_hold_s=0.20,
            landing_settle_s=0.80,
            poll_interval_s=0.05,
            sleep_fn=_sleep,
            monotonic_fn=lambda: clock[0],
        )
        self.assertEqual(outcome.jumps_triggered, 1)
        self.assertFalse(outcome.timed_out)
        # 确认 tap_jump 后仅按住 0.20s 即 release_dir，之后再静候 0.80s 落地
        tap_pos = next(i for i, e in enumerate(events) if e[0] == "tap_jump")
        self.assertEqual(events[tap_pos + 1], ("sleep", 0.2))
        self.assertEqual(events[tap_pos + 2][0], "release_dir")
        self.assertEqual(events[tap_pos + 3], ("sleep", 0.8))

        # 实机跳跃落地后可能带有非 45° 整数倍连续初始朝向（如 84.185°），规划器应通过 70ms 脉冲对齐而不抛 UnalignedDirection
        unaligned_start = TwinFrame(
            seq=0, mono_ms=0,
            state=TwinState(col=2.0, row=5.0, layer=0, elevation_m=0.0, body_yaw_deg=84.185),
            phase=MotionPhase.IDLE,
        )
        unaligned_plan = planner.rehearse(
            topo,
            overlay,
            RouteRequest(
                start=unaligned_start,
                goals=(NavGoal(CellId(4, 5, 0), tolerance_cells=0.5),),
                policy=RoutePolicy(allow_diagonal=True, mode=TravelMode.WALK),
            ),
        )
        self.assertGreater(unaligned_plan.segments[0].pre_turn_ms, 0.0)
        self.assertAlmostEqual(unaligned_plan.segments[-1].expected_end.col, 4.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import maapetit.agent.action.minimap_goto as mg_mod
from maapetit.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
from maapetit.agent.navigation.island_cache import IslandCacheStore
from maapetit.agent.navigation.map_objects import MapObjectResult
from maapetit.agent.navigation.terrain_cost import TERRAIN_FLAT
from maapetit.agent.navigation.weighted_grid import WeightedPath, WeightedTraversableGrid


def _setup_flat_island(tmp_path: Path, island_id: str = "fin_approach_island") -> tuple[Path, WeightedTraversableGrid]:
    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    gh, gw, res_px = 20, 20, 32
    pano = np.full((gh * res_px, gw * res_px, 3), (110, 155, 110), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res_px,
        pano_w=gw * res_px,
        pano_h=gh * res_px,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "终点精近测试星",
        "flat_rectified": True,
        "pano_w": gw * res_px,
        "pano_h": gh * res_px,
        "tile_px": float(res_px),
        "grid_resolution_px": res_px,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())
    return cache_root, grid


def _make_driver() -> object:
    class _FakeDriver:
        adapter = SimpleNamespace(bindings={"jump": "space"})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    return _FakeDriver()


def test_final_approach_handles_stopped_without_false_arrival(tmp_path: Path, monkeypatch) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 80.0, goal_px[1])  # 残余 1.5 m

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _Rt:
        stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, _s: float) -> None:
            pass

        def capture(self) -> np.ndarray:
            return fake_frame

    rt = _Rt()
    call_idx = [0]

    def _fake_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_idx[0] += 1
        if call_idx[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.5)
        rt.stopped = True
        return _ChordExecOutcome(executed_m=0.1, effective_move_s=0.03, elapsed_s=0.1, stopped=True)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _fake_chord)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "stopped"


def test_final_approach_handles_retarget_without_marking_old_goal_arrived(tmp_path: Path, monkeypatch) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    old_goal_px = grid.cell_to_world(10, 10)
    near_old_px = (old_goal_px[0] - 80.0, old_goal_px[1])
    new_goal_px = grid.cell_to_world(14, 10)

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_old_px[0], y=near_old_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=new_goal_px[0], y=new_goal_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    call_idx = [0]

    def _fake_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_idx[0] += 1
        if call_idx[0] == 2:
            # 末段精近中途收到小地图实时改点
            return _ChordExecOutcome(
                executed_m=0.2,
                effective_move_s=0.07,
                elapsed_s=0.15,
                retarget_cmd={"seq": 99, "island_id": "fin_approach_island", "x": new_goal_px[0], "y": new_goal_px[1]},
            )
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _fake_chord)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=old_goal_px[0],
        target_y=old_goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert res.final_xy is not None
    assert abs(res.final_xy[0] - new_goal_px[0]) <= 20.0


def test_final_approach_handles_stall_and_under_execution_without_teleport_or_false_arrival(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 96.0, goal_px[1])  # 残余 1.8 m

    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1. 末段精近受阻：绝不可直接赋 pose=goal_xy 误报抵达
    anchors_stall = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors_stall))

    call_n = [0]

    def _chord_stall(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_n[0] += 1
        if call_n[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)
        return _ChordExecOutcome(
            executed_m=0.04,
            effective_move_s=0.014,
            elapsed_s=0.95,
            stalled=True,
            stall_forward_m=0.02,
            wall_hits=2,
            last_frame=fake_frame,
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_stall)
    orig_astar = mg_mod.weighted_astar_plan
    plan_calls = [0]

    def _astar_fail_after_first(*a, **kw) -> WeightedPath:
        plan_calls[0] += 1
        if plan_calls[0] == 1:
            return orig_astar(*a, **kw)
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_fail_after_first)
    rt1 = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res_stall = run_minimap_goto(
        rt1,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res_stall.succeeded
    assert res_stall.reached_targets == 0
    assert res_stall.reason == "unreachable"
    assert res_stall.final_xy is not None
    assert abs(res_stall.final_xy[0] - goal_px[0]) > 60.0  # 绝未被强行瞬移到 goal_xy

    # 2. 末段精近执行距离严重不足（未 stall 但仅走了 0.15m / 1.8m），重规划失败后不可误报抵达
    anchors_short = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors_short))
    call_n2 = [0]

    def _chord_short(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_n2[0] += 1
        if call_n2[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)
        return _ChordExecOutcome(executed_m=0.15, effective_move_s=0.05, elapsed_s=0.12, stalled=False)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_short)
    plan_calls[0] = 0
    rt2 = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res_short = run_minimap_goto(
        rt2,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res_short.succeeded
    assert res_short.reached_targets == 0
    assert res_short.reason == "unreachable"
    assert res_short.final_xy is not None
    assert abs(res_short.final_xy[0] - goal_px[0]) > 50.0


def test_final_approach_failed_replan_empty_path_never_reports_arrived(tmp_path: Path, monkeypatch) -> None:
    """末段实测距目标 >4.5 m 触发重规划但返回不可达空路径时，绝不可被主循环空路径分支误判抵达。"""
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(15, 10)  # 距 start 约 6.6 m

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        # 末段实测 M 图发现实际还在起点（残余 6.6 m > 4.5 m -> 触发末段重规划）
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    orig_astar = mg_mod.weighted_astar_plan
    plan_n = [0]

    def _astar_second_unreachable(*a, **kw) -> WeightedPath:
        plan_n[0] += 1
        if plan_n[0] == 1:
            return orig_astar(*a, **kw)
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_second_unreachable)
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, distance_m, **_kw: _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=2.0
        ),
    )

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"


def test_final_approach_anchor_none_never_reports_arrived_when_far_or_unconfirmed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：末段精近 _locate_player_anchor 返回 None 时绝不可跳过距离校验直接返回 arrived。"""
    from maapetit.agent.navigation.coordinates import IslandCoordinateMapper
    from maapetit.agent.navigation.game_cache import WorldGrid
    from maapetit.agent.navigation.motion import JumpThrottler
    from maapetit.agent.navigation.motion_kinematics import MotionProfile
    from maapetit.agent.navigation.odometry import OnlineSpeedEstimator, SparseLkMotionMonitor, StallDetector
    from maapetit.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from maapetit.agent.navigation.models import MapCheckpointDensity

    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)

    # 1. 直接复现：当前 (0,0)、目标 (64,0)、容差 8px，且 _locate_player_anchor 返回 None -> 绝不可返回 arrived
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: None)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    pose = PoseEstimator2D(x=0.0, y=0.0, yaw_deg=90.0, config=PoseConfig(tile_px=32.0))
    ctx = mg_mod._GotoSession(
        runtime=rt,
        driver=_make_driver(),
        store=IslandCacheStore(cache_root / "islands"),
        runtime_base=tmp_path / "rt",
        pub=SimpleNamespace(publish=lambda **_: None),
        cid="fin_approach_island",
        planet_name="终点精近测试星",
        grid=grid,
        nav_graph=None,
        wg=wg,
        eff_wg=wg,
        coord_mapper=mapper,
        pano_cache=None,
        h_rect=None,
        session=SimpleNamespace(),
        self_name="",
        active_trees=[],
        ov_rev=0,
        pw=640,
        ph=640,
        res_px=32,
        cell_m=0.6,
        px_per_m=32.0 / 0.6,
        clearance_map=np.ones((20, 20), dtype=np.float32),
        pose=pose,
        resolved_density=MapCheckpointDensity.LOW,
        fixed_camera=True,
        prefer_navmesh=False,
        standby_sec=0.0,
        anc0_yaw_known=True,
        precision_final_approach=True,
        max_leg_sec=45.0,
        cal={},
    )
    st = mg_mod._GotoLegState(
        active_seq=0,
        tx=64.0,
        ty=0.0,
        cur_path=WeightedPath(waypoints=(), total_cost=0.0, reachable=True),
        goal_xy=(64.0, 0.0),
        wp_idx=0,
        reached_count=0,
        leg_start_t=0.0,
        last_tick_t=0.0,
        last_poll_t=0.0,
        last_progress_log_t=0.0,
        sprint_since=None,
        jumper=JumpThrottler(),
        step_timing=MotionProfile().step_execution_timing(),
        jump_prompt_latched=False,
        stall_det=StallDetector(),
        lk_monitor=SparseLkMotionMonitor(),
        speed_est=OnlineSpeedEstimator(),
        anchor_ref_xy=(0.0, 0.0),
        yaw_vector_calibrated=True,
        last_body_yaw_deg=90.0,
        prev_elev_m=None,
        prev_frame=fake_frame,
        standby_until=None,
    )
    outcome1, _ = mg_mod._run_precision_final_approach(ctx, st, goal_tol_px=8.0)
    assert outcome1.status != "arrived"
    assert outcome1.status in ("replanned", "unconfirmed", "unreachable")
    # 再次失败不得无限重规划，须落入 unconfirmed
    outcome2, _ = mg_mod._run_precision_final_approach(ctx, st, goal_tol_px=8.0)
    assert outcome2.status == "unconfirmed"

    # 2. 端到端：起点定位成功，走到终点进入精近后反复定位失败（始终返回 None）-> 返回 final_reprobe_failed 而非 arrived
    locate_calls = [0]

    def _locate_fail_on_final(*_a, **_kw):
        locate_calls[0] += 1
        if locate_calls[0] == 1:
            return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)
        return None

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_fail_on_final)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, distance_m, **_kw: _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4
        ),
    )

    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "final_reprobe_failed"
    assert locate_calls[0] >= 3


def test_waypoints_exhausted_far_from_goal_never_reports_arrived(tmp_path: Path, monkeypatch) -> None:
    """回归：路点索引耗尽（wp_idx >= len(wps)）但当前位姿距目标仍超容差时，绝不可直接判定 arrived。"""
    from maapetit.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)

    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    orig_plan = mg_mod._plan_goto_route
    replan_calls = [0]

    def _plan_and_count(ctx, st, gx, gy, tag="路线规划"):
        replan_calls[0] += 1
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_and_count)
    call_idx = [0]

    def _astar_exhaust(*a, **kw) -> WeightedPath:
        call_idx[0] += 1
        if call_idx[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(x=start_px[0], y=start_px[1], jump=False),
                    WeightedWaypoint(x=goal_px[0], y=goal_px[1], jump=False),
                ),
                total_cost=6.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_exhaust)
    # 模拟执行完把 wp_idx 推进到 len(wps) 耗尽，但 pose 仍留在距目标 > 64px 处
    monkeypatch.setattr(
        mg_mod,
        "_execute_fixed_camera_chord_phase",
        lambda _ctx, st, **_kw: (setattr(st, "wp_idx", len(st.cur_path.waypoints)), None)[1],
    )

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"
    assert replan_calls[0] >= 2


def test_short_chord_under_750ms_still_polls_retarget_without_capture(tmp_path: Path) -> None:
    """回归：短弦（hold_s < 0.75s）虽跳过截屏采样，但必须解耦实时改点轮询并立即中断。"""
    from maapetit.agent.file_io import write_json
    from maapetit.agent.navigation.minimap_bridge import default_minimap_nav_target_path
    from maapetit.agent.navigation.odometry import SparseLkMotionMonitor, StallDetector

    runtime_base = tmp_path / "rt"
    nav_target_path = default_minimap_nav_target_path(runtime_base)
    nav_target_path.parent.mkdir(parents=True, exist_ok=True)
    capture_calls = [0]
    sleep_calls = [0]

    class _ShortRt:
        stopped = False

        def sleep(self, _s: float) -> None:
            sleep_calls[0] += 1
            if sleep_calls[0] == 2:
                write_json(
                    nav_target_path,
                    {"seq": 42, "island_id": "fin_approach_island", "x": 400.0, "y": 300.0},
                )

        def capture(self) -> np.ndarray:
            capture_calls[0] += 1
            return np.zeros((720, 1280, 3), dtype=np.uint8)

    out = mg_mod._execute_modulated_chord(
        _ShortRt(),
        _make_driver(),
        rel_yaw_deg=0.0,
        distance_m=0.65,  # hold_s ≈ 0.29s < 0.75s
        speed_mps=2.99,
        turn_angle_deg=0.0,
        continuous=False,
        release_on_finish=True,
        lk_monitor=SparseLkMotionMonitor(),
        stall_det=StallDetector(),
        runtime_base=runtime_base,
        active_seq=0,
        cid="fin_approach_island",
        watch_jump_prompt=False,
    )
    assert out.retarget_cmd is not None
    assert int(out.retarget_cmd["seq"]) == 42
    assert float(out.retarget_cmd["x"]) == 400.0
    assert float(out.retarget_cmd["y"]) == 300.0
    assert capture_calls[0] == 0


def test_executor_waypoint_skip_preserves_safe_corner_and_never_cuts_air_wall(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：A -> B -> C 安全绕过动态空气墙时，即使 A 在 B 的 wp_tol 内也不得跳过 B 造成 A -> C 穿墙。"""
    from maapetit.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from maapetit.agent.navigation.coordinates import IslandCoordinateMapper
    from maapetit.agent.navigation.game_cache import WorldGrid
    from maapetit.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    # A=(100,320)，安全拐点 B=(100,308)（距 A 仅 12px <= wp_tol=14.4px），目标 C=(180,308)。
    # 动态空气墙放在 (140,318) 附近，使 A->C 直接穿墙而 A->B 和 B->C 均保持无碰撞安全余量！
    pt_a = (100.0, 320.0)
    pt_b = (100.0, 308.0)
    pt_c = (180.0, 308.0)
    a_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_a))
    b_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_b))
    c_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_c))
    wall_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(140.0, 319.5))
    barrier = DynamicBarrierSegment(
        center_xz=wall_xz,
        normal_xz=(0.0, 1.0),
        tangent_xz=(1.0, 0.0),
        half_width_m=0.14,
        thickness_m=0.06,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    assert barrier.intersects_segment(a_xz, c_xz, margin_m=0.08)
    assert not barrier.intersects_segment(a_xz, b_xz, margin_m=0.08)
    assert not barrier.intersects_segment(b_xz, c_xz, margin_m=0.08)

    orig_plan = mg_mod._plan_goto_route

    def _plan_with_barrier(ctx, st, gx, gy, tag="路线规划"):
        if barrier not in st.air_wall_tracker._barriers:
            st.air_wall_tracker._barriers.append(barrier)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_with_barrier)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a[0], y=pt_a[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *a, **kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(x=pt_a[0], y=pt_a[1], jump=False),
                WeightedWaypoint(x=pt_b[0], y=pt_b[1], jump=False),
                WeightedWaypoint(x=pt_c[0], y=pt_c[1], jump=False),
            ),
            total_cost=4.0,
            reachable=True,
        ),
    )

    executed_segments: list[tuple[float, float]] = []

    def _record_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        executed_segments.append((float(rel_yaw_deg), float(distance_m)))
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=0.3)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _record_chord)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=pt_c[0],
        target_y=pt_c[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert res.succeeded
    # 第一段必须朝正北（rel_yaw≈0°）先走到安全拐点 B，再朝正东（rel_yaw≈90°）走到 C，绝不跳过 B 直切 A->C
    assert len(executed_segments) >= 2
    assert abs(executed_segments[0][0]) < 15.0, f"expected first leg north to B, got {executed_segments}"
    assert abs(executed_segments[1][0] - 90.0) < 15.0, f"expected second leg east B->C, got {executed_segments}"


def test_final_approach_direct_chord_blocked_by_air_wall_replans_instead_of_cutting_through(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：终点精近实测位置直连目标穿越动态空气墙时，必须放弃直连微调并改由规划绕行或返回不可达。"""
    from maapetit.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from maapetit.agent.navigation.coordinates import IslandCoordinateMapper
    from maapetit.agent.navigation.game_cache import WorldGrid
    from maapetit.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 80.0, goal_px[1])  # 距目标 1.5 m，处于精近直连范围（<= 4.5 m）
    mid_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(goal_px[0] - 40.0, goal_px[1]))
    barrier = DynamicBarrierSegment(
        center_xz=mid_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=2.0,
        thickness_m=0.5,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )

    captured_states: list[mg_mod._GotoLegState] = []
    orig_plan = mg_mod._plan_goto_route

    def _plan_capture_state(ctx, st, gx, gy, tag="路线规划"):
        captured_states.append(st)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_capture_state)
    locate_n = [0]

    def _locate_inject_wall_on_final(*_a, **_kw):
        locate_n[0] += 1
        if locate_n[0] == 1:
            return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)
        # 进入精近阶段时已有动态空气墙横在 near_px -> goal_px 之间
        captured_states[-1].air_wall_tracker._barriers.append(barrier)
        return SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_inject_wall_on_final)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    chord_calls = [0]

    def _chord_counter(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        chord_calls[0] += 1
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.5)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_counter)

    plan_n = [0]

    def _astar_block_on_replan(*a, **kw) -> WeightedPath:
        plan_n[0] += 1
        if plan_n[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(x=start_px[0], y=start_px[1], jump=False),
                    WeightedWaypoint(x=goal_px[0], y=goal_px[1], jump=False),
                ),
                total_cost=6.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_block_on_replan)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"
    # 末段精近必须因直连穿墙而放弃直连发弦（仅初段发弦 1 次，绝不发出穿墙的第 2 次精近弦）
    assert chord_calls[0] == 1
    assert plan_n[0] >= 2


def test_planner_output_into_executor_detours_air_wall_with_zero_barrier_crossings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """集成回归：真实规划器输出绕墙路径直接进入 run_minimap_goto 执行器，全程零穿墙并成功抵达。"""
    from maapetit.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from maapetit.agent.navigation.coordinates import IslandCoordinateMapper
    from maapetit.agent.navigation.game_cache import WorldGrid

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(14, 10)
    # 在起点与终点正中间横放一道宽 2.4 m 的确证空气墙（可从南北两侧安全绕行）
    mid_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*grid.cell_to_world(9, 10)))
    barrier = DynamicBarrierSegment(
        center_xz=mid_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=1.2,
        thickness_m=0.5,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )

    orig_plan = mg_mod._plan_goto_route

    def _plan_with_seeded_wall(ctx, st, gx, gy, tag="路线规划"):
        if barrier not in st.air_wall_tracker._barriers:
            st.air_wall_tracker._barriers.append(barrier)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_with_seeded_wall)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    px_per_m = 32.0 / 0.6
    cur_pos = [start_px[0], start_px[1]]
    executed_world_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _exec_and_trace(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        p0_px = (cur_pos[0], cur_pos[1])
        rad = float(np.deg2rad(rel_yaw_deg))
        # yaw_deg=0（正北 -y，正东 +x）
        dx_px = float(np.sin(rad)) * distance_m * px_per_m
        dy_px = -float(np.cos(rad)) * distance_m * px_per_m
        p1_px = (p0_px[0] + dx_px, p0_px[1] + dy_px)
        cur_pos[0], cur_pos[1] = p1_px
        a_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*p0_px))
        b_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*p1_px))
        executed_world_segs.append((a_xz, b_xz))
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=0.4)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _exec_and_trace)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert len(executed_world_segs) >= 2
    for a_xz, b_xz in executed_world_segs:
        assert not barrier.intersects_segment(a_xz, b_xz, margin_m=0.0), (
            f"executor chord {a_xz} -> {b_xz} cut through dynamic air wall"
        )

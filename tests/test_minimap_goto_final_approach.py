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

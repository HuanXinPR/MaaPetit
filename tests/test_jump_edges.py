"""高度阶梯过滤 + 跳跃边（`jump_edges`）与生产 A* 集成的最小闭环测试。

覆盖：0.6 m 台阶必须跳、1.2 m 台阶不可跳（保守）、抽稀不能跨台阶、
高度不可用时优雅退回纯 2D、npz 往返保留高程与跳边。
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from maapetit.agent.navigation.jump_edges import (  # noqa: E402
    JUMP_DOWN_MAX, JUMP_UP_MAX, WALK_STEP_TOL, HeightTerrain, build_grid_terrain, build_jump_edges,
)
from maapetit.agent.navigation.weighted_grid import (  # noqa: E402
    TERRAIN_FLAT, WeightedTraversableGrid, weighted_astar_plan,
)


def _two_level_grid(level_m: float = 0.6, gh: int = 21, gw: int = 41) -> tuple[WeightedTraversableGrid, np.ndarray]:
    """左半低地、右半一个 `level_m` 高的台地，中间一条笔直台阶（0.6 m/格）。"""
    cost = np.ones((gh, gw), dtype=np.float32)
    grid = WeightedTraversableGrid(
        cost=cost, jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=1, pano_w=gw, pano_h=gh,
    )
    height = np.zeros((gh, gw), dtype=np.float32)
    height[:, gw // 2 :] = np.float32(level_m)
    return grid, height


def _attach(grid: WeightedTraversableGrid, height: np.ndarray) -> None:
    walk = np.isfinite(grid.cost)
    grid.terrain = build_grid_terrain(height, walkable=walk, nav_walkable=walk, grid_shape=grid.shape,
                                      cell_meters=0.6)


class JumpEdgeTests(unittest.TestCase):
    def test_single_level_step_becomes_jump(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        self.assertIsNotNone(grid.terrain)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=True)
        self.assertTrue(path.reachable)
        self.assertGreaterEqual(sum(1 for wp in path.waypoints if wp.jump), 1)
        # 跳边方向：仅上跳 1 层（0.33~0.93 m）
        ups = [e for e in grid.terrain.jumps.edges
               if float(height[e[1] // grid.shape[1], e[1] % grid.shape[1]]) >
               float(height[e[0] // grid.shape[1], e[0] % grid.shape[1]])]
        self.assertGreater(len(ups), 0)
        for u, v in ups:
            dh = float(height[v // grid.shape[1], v % grid.shape[1]]) - \
                 float(height[u // grid.shape[1], u % grid.shape[1]])
            self.assertLessEqual(dh, JUMP_UP_MAX + 1e-6)

    def test_single_level_step_down_becomes_jump(self) -> None:
        """实机验证 0.6m 跌落亦需按跳跃越过：下台阶应生成 _KIND_DOWN 跳边并标记 wp.jump。"""
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        self.assertIsNotNone(grid.terrain)
        path = weighted_astar_plan(grid, (35.5, 10.5), (5.5, 10.5), simplify=True)
        self.assertTrue(path.reachable)
        self.assertGreaterEqual(sum(1 for wp in path.waypoints if wp.jump), 1)
        downs = [
            e for e in grid.terrain.jumps.edges
            if float(height[e[1] // grid.shape[1], e[1] % grid.shape[1]]) <
            float(height[e[0] // grid.shape[1], e[0] % grid.shape[1]])
        ]
        self.assertGreater(len(downs), 0)
        for u, v in downs:
            dh = float(height[v // grid.shape[1], v % grid.shape[1]]) - \
                 float(height[u // grid.shape[1], u % grid.shape[1]])
            self.assertLess(dh, -WALK_STEP_TOL)
            self.assertGreaterEqual(dh, -JUMP_DOWN_MAX - 1e-6)

    def test_two_level_step_is_not_jumpable_up(self) -> None:
        grid, height = _two_level_grid(1.2)
        _attach(grid, height)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=False)
        self.assertFalse(path.reachable, "1.2 m 台地不允许上跳（jump_up_levels=1）")

    def test_no_terrain_reproduces_2d_walk_over_step(self) -> None:
        grid, _height = _two_level_grid(0.6)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=False)
        self.assertTrue(path.reachable)
        self.assertEqual(sum(1 for wp in path.waypoints if wp.jump), 0)

    def test_simplification_never_collapses_across_step(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        path = weighted_astar_plan(grid, (5.5, 8.5), (35.5, 8.5), simplify=True)
        self.assertTrue(path.reachable)
        cells = [grid.world_to_cell(wp.x, wp.y) for wp in path.waypoints]
        jumps = grid.terrain.jumps.edges
        gw = grid.shape[1]
        for a, b in zip(cells, cells[1:]):
            if (a[1] * gw + a[0], b[1] * gw + b[0]) in jumps:
                continue
            dh = float(height[b[1], b[0]]) - float(height[a[1], a[0]])
            self.assertLessEqual(abs(dh), WALK_STEP_TOL + 1e-6, f"抽稀跨台阶 {a}->{b} dh={dh}")

    def test_nan_heights_degrade_to_2d(self) -> None:
        grid, height = _two_level_grid(0.6)
        nan_h = np.full_like(height, np.nan)
        self.assertIsNone(
            build_grid_terrain(nan_h, walkable=np.isfinite(grid.cost), grid_shape=grid.shape, cell_meters=0.6)
        )
        grid.terrain = None
        self.assertTrue(weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5)).reachable)

    def test_world_jump_edges_are_conservative(self) -> None:
        height = np.zeros((30, 30), dtype=np.float32)
        height[:, 15:] = 0.6                    # 一层台地
        height[:3, :] = 2.4                     # 北侧高崖（2 层以上，禁止上跳）
        walk = np.ones((30, 30), dtype=bool)
        walk[10, :] = False                     # 一条 1 格缝（当前 gap_max=1 不产生跨缝边）
        edges = build_jump_edges(height, walk)
        dh = height[edges.v // 30, edges.v % 30] - height[edges.u // 30, edges.u % 30]
        self.assertGreater(len(edges), 0)
        self.assertTrue(np.all(dh <= JUMP_UP_MAX + 1e-6))
        self.assertTrue(np.all(dh >= -JUMP_DOWN_MAX - 1e-6))
        # 崖顶（2 层以上）不允许作为上跳落点
        self.assertFalse(np.any((dh > WALK_STEP_TOL) & (edges.v // 30 < 3)))

    def test_npz_roundtrip_keeps_terrain(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        with tempfile.TemporaryDirectory() as td:
            p = grid.save(Path(td) / "grid.npz")
            back = WeightedTraversableGrid.load(p)
        self.assertIsNotNone(back.terrain)
        self.assertTrue(np.array_equal(back.terrain.height, grid.terrain.height, equal_nan=True))
        self.assertEqual(back.terrain.jumps.edges, grid.terrain.jumps.edges)
        self.assertAlmostEqual(back.terrain.cell_meters, 0.6, places=6)

    def test_height_terrain_step_ok(self) -> None:
        t = HeightTerrain(np.zeros((2, 2), dtype=np.float32), 0.6)
        self.assertTrue(t.step_ok(0.0, WALK_STEP_TOL))
        self.assertTrue(t.step_ok(0.30, 0.0))        # 缓坡下落（<=0.33m）可直接走
        self.assertFalse(t.step_ok(0.0, 0.61))
        self.assertFalse(t.step_ok(0.6, 0.0))        # 实机确认：下落 1 层（0.6m）亦需跳跃，不可直接走下
        self.assertFalse(t.step_ok(1.2, 0.0))        # 下落 2 层不可走
        self.assertTrue(t.step_ok(np.nan, 0.6))      # 未知高度不阻塞

    def test_blocked_edges_exclude_terrain_jump_edges_and_detour(self) -> None:
        """临时封边必须同时过滤地形跳边：封禁中路台阶跳边后自动绕行邻行，全封禁则不可达。"""
        grid, height = _two_level_grid(0.6, gh=9, gw=16)
        _attach(grid, height)
        assert grid.terrain is not None and grid.terrain.jumps is not None
        step_x = 16 // 2  # 台阶位于 col 7 -> col 8
        p_direct = weighted_astar_plan(grid, (2.5, 4.5), (13.5, 4.5), simplify=False)
        self.assertTrue(p_direct.reachable)
        direct_cells = [grid.world_to_cell(w.x, w.y) for w in p_direct.waypoints]
        self.assertIn((step_x - 1, 4), direct_cells)
        self.assertIn((step_x, 4), direct_cells)

        # 封禁第 4 行的跨台阶跳边（含相邻对角跳边），规划必须绕道其他行
        blocked_row4 = {
            ((step_x - 1, 4), (step_x, r))
            for r in (3, 4, 5)
            if 0 <= r < 9
        }
        p_detour = weighted_astar_plan(
            grid, (2.5, 4.5), (13.5, 4.5), blocked_edges=blocked_row4, simplify=False
        )
        self.assertTrue(p_detour.reachable)
        detour_pairs = list(
            zip(
                [grid.world_to_cell(w.x, w.y) for w in p_detour.waypoints],
                [grid.world_to_cell(w.x, w.y) for w in p_detour.waypoints[1:]],
            )
        )
        for edge in blocked_row4:
            self.assertNotIn(edge, detour_pairs)

        # 封禁整条台阶上所有跳边，必须返回不可达
        gw = grid.shape[1]
        all_jump_edges = {
            ((u % gw, u // gw), (v % gw, v // gw))
            for (u, v) in grid.terrain.jumps.edges
        }
        p_none = weighted_astar_plan(
            grid, (2.5, 4.5), (13.5, 4.5), blocked_edges=all_jump_edges, simplify=False
        )
        self.assertFalse(p_none.reachable)

    def test_simplify_respects_blocked_diagonal_edges(self) -> None:
        """封禁对角边时，simplify=True 的视线抽稀不得把绕行路径重新拉直穿回被封禁斜边。"""
        from maapetit.agent.navigation.weighted_grid import _has_flat_los

        grid, _ = _two_level_grid(0.0, gh=8, gw=8)
        blocked_diag = {((2, 2), (3, 3))}
        self.assertFalse(_has_flat_los(grid, (1, 1), (4, 4), blocked_diag))
        self.assertFalse(_has_flat_los(grid, (2, 2), (3, 3), blocked_diag))
        path = weighted_astar_plan(
            grid,
            grid.cell_to_world(1, 1),
            grid.cell_to_world(5, 5),
            blocked_edges=blocked_diag,
            simplify=True,
        )
        self.assertTrue(path.reachable)
        # 抽稀后的每段直连视线都不应穿过被封禁斜边 ((2,2),(3,3))
        wp_cells = [grid.world_to_cell(w.x, w.y) for w in path.waypoints]
        for a_c, b_c in zip(wp_cells, wp_cells[1:]):
            self.assertTrue(_has_flat_los(grid, a_c, b_c, blocked_diag))


if __name__ == "__main__":
    unittest.main()

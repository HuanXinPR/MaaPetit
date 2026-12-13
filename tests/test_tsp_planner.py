"""离线验证 `agent/navigation/tsp_planner.py`（连通分量分区、双排果园 2-opt、不可达跳过与 60 树性能）。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from maapetit.agent.navigation.tsp_planner import plan_tree_route
from maapetit.agent.navigation.weighted_grid import TERRAIN_FLAT, TERRAIN_RIVER_NARROW, TERRAIN_WATER_DEEP, WeightedTraversableGrid


@dataclass
class _Tree:
    id: str
    x: float
    y: float
    approach_x: float
    approach_y: float
    species: str = "plain"
    removed: bool = False


def _make_grid(gh: int, gw: int, res: int = 6) -> WeightedTraversableGrid:
    cost = np.ones((gh, gw), dtype=np.float32)
    jump = np.zeros((gh, gw), dtype=np.uint8)
    terr = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
    return WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=terr, resolution_px=res)


class TspPlannerTests(unittest.TestCase):
    def test_connected_component_partition_finishes_same_bank_first(self) -> None:
        # 40x24 栅格：中间 x=20 为可跳窄河（cost=3.5, jump=1），将东西两岸分成两个平地连通分量。
        grid = _make_grid(24, 40, res=6)
        grid.cost[:, 20] = 3.5
        grid.jump_mask[:, 20] = 1
        grid.terrain_code[:, 20] = TERRAIN_RIVER_NARROW

        trees = [
            _Tree("west_1", 108, 30, 108, 30),
            _Tree("east_1", 132, 30, 132, 30),  # 欧氏离 west_1 很近但隔着窄河！
            _Tree("west_2", 96, 90, 96, 90),
            _Tree("east_2", 138, 90, 138, 90),
            _Tree("west_3", 60, 120, 60, 120),
        ]
        route = plan_tree_route(grid, (96.0, 24.0), trees)
        order = [t.id for t in route.ordered_trees]
        self.assertEqual(len(order), 5)
        self.assertEqual(route.unreachable_ids, ())
        # 必须先把西岸 3 棵全部扫完，再跨河去东岸 2 棵（仅跨河 1 次）。
        self.assertEqual(set(order[:3]), {"west_1", "west_2", "west_3"})
        self.assertEqual(set(order[3:]), {"east_1", "east_2"})

    def test_two_opt_reduces_or_matches_nn_on_double_row_orchard(self) -> None:
        grid = _make_grid(40, 60, res=6)
        trees = []
        idx = 1
        for col in range(6):
            for row in range(2):
                x = 40.0 + col * 42.0
                y = 60.0 + row * 90.0
                trees.append(_Tree(f"t_{idx:02d}", x, y, x, y, species="fruit"))
                idx += 1
        r_nn = plan_tree_route(grid, (36.0, 54.0), trees, use_2opt=False)
        r_opt = plan_tree_route(grid, (36.0, 54.0), trees, use_2opt=True)
        self.assertEqual(len(r_opt.ordered_trees), 12)
        self.assertLessEqual(r_opt.total_cost, r_nn.total_cost + 1e-3)

    def test_unreachable_blocked_edges_and_max_trees(self) -> None:
        grid = _make_grid(20, 36, res=6)
        # x=22 深海完全隔离东侧岛屿。
        grid.cost[:, 22] = np.inf
        grid.terrain_code[:, 22] = TERRAIN_WATER_DEEP
        trees = [
            _Tree("ok_1", 30, 30, 30, 30),
            _Tree("ok_2", 72, 30, 72, 30),
            _Tree("ok_3", 108, 60, 108, 60),
            _Tree("iso_1", 180, 60, 180, 60),
        ]
        r_all = plan_tree_route(grid, (18.0, 18.0), trees)
        self.assertEqual(r_all.unreachable_ids, ("iso_1",))
        self.assertEqual(len(r_all.ordered_trees), 3)

        r_lim = plan_tree_route(grid, (18.0, 18.0), trees, max_trees=2)
        self.assertEqual(len(r_lim.ordered_trees), 2)
        self.assertEqual(len(r_lim.segments), 2)

        # 用 blocked_edges 封死单格桥通道。
        g2 = _make_grid(5, 11, res=6)
        g2.cost[:, 5] = np.inf
        g2.cost[2, 5] = 1.0
        blocked = {((4, 2), (5, 2)), ((5, 2), (4, 2))}
        r_blk = plan_tree_route(g2, (12.0, 15.0), [_Tree("far", 54.0, 15.0, 54.0, 15.0)], blocked_edges=blocked)
        self.assertEqual(r_blk.ordered_trees, ())
        self.assertEqual(r_blk.unreachable_ids, ("far",))

    def test_sixty_trees_planning_fast(self) -> None:
        grid = _make_grid(90, 140, res=6)
        rng = np.random.default_rng(42)
        trees = []
        for i in range(60):
            x = float(rng.uniform(24, 810))
            y = float(rng.uniform(24, 510))
            trees.append(_Tree(f"t_{i:03d}", x, y, x, y))
        t0 = time.perf_counter()
        route = plan_tree_route(grid, (420.0, 270.0), trees)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(route.ordered_trees), 60)
        self.assertEqual(len(route.segments), 60)
        self.assertEqual(route.unreachable_ids, ())
        self.assertLess(elapsed_ms, 800.0, f"60-tree TSP too slow: {elapsed_ms:.1f}ms")

    def test_octile_lower_bound_admissible_with_subpixel_and_snap(self) -> None:
        from maapetit.agent.navigation.tsp_planner import _PairCostCache

        grid = _make_grid(12, 16, res=6)
        # 放一堵墙让外侧点经 nearest_walkable_cell 吸附到同一可走格。
        grid.cost[:, 0:2] = np.inf
        grid.cost[:, 6:8] = np.inf
        pts = [(0.2, 18.0), (11.8, 18.0), (12.2, 18.0), (23.8, 18.0), (35.8, 18.0), (47.8, 18.0)]
        cache = _PairCostCache(grid, pts, set(), snap_radius=6)
        for i in range(len(pts)):
            for j in range(len(pts)):
                lb = cache.lower_bound(i, j)
                ex = cache.exact(i, j)
                self.assertLessEqual(lb, ex + 1e-6, f"inadmissible lb({i},{j}): {lb} > {ex}")

        # 原先 euclid/res=11.6/6=1.933 > exact=1.0 的亚像素相邻格必须严格 <= 1.0。
        g_open = _make_grid(4, 4, res=6)
        c_open = _PairCostCache(g_open, [(0.2, 3.0), (11.8, 3.0)], set(), snap_radius=6)
        self.assertAlmostEqual(c_open.lower_bound(0, 1), 1.0, places=5)
        self.assertAlmostEqual(c_open.exact(0, 1), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

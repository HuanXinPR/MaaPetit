import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from maapetit.agent.navigation.flat_map import ChunkGrid, FlatMapBundle
from maapetit.agent.navigation.game_cache import (
    BtidLayerMask, NavGrid, WorldGrid,
)
from maapetit.agent.navigation.game_cache_map import (
    attach_game_cache, build_cache_bundle, compute_btid_inland_water_mask,
    flat_cell_to_world, world_grid_meta,
)


def _bundle() -> FlatMapBundle:
    # 13x9 个 chunk，正好对应 208x144 WorldGrid / 16；cell=1px 便于断言。
    xs = tuple(float(i * 16) for i in range(14))
    ys = tuple(float(i * 16) for i in range(10))
    grid = ChunkGrid(xs, ys, 16.0, 16.0, 16)
    return FlatMapBundle(np.zeros((144, 208, 3), np.uint8), grid, cell_meters=0.6)


class TestGameCacheMap(unittest.TestCase):
    def test_world_grid_meta_matches_208x144(self):
        meta = world_grid_meta(WorldGrid())
        self.assertEqual(meta["width"], 208)
        self.assertEqual(meta["height"], 144)
        self.assertEqual(meta["chunks_x"], 13)
        self.assertEqual(meta["chunks_y"], 9)
        self.assertEqual(meta["meters_per_cell"], 0.6)

    def test_flat_cell_to_world_uses_y_flip(self):
        grid = WorldGrid()
        x0, z0 = flat_cell_to_world(0, 0, grid)
        x1, z1 = flat_cell_to_world(207, 143, grid)
        self.assertAlmostEqual(x0, (320 - 416) * 0.6)
        self.assertAlmostEqual(z0, (128 + 144 - 1 - 208) * 0.6)
        self.assertAlmostEqual(x1, (320 + 207 - 416) * 0.6)
        self.assertAlmostEqual(z1, (128 + 144 - 1 - 143 - 208) * 0.6)

    def test_attach_rejects_chunk_count_mismatch(self):
        bundle = _bundle()
        fake_set = SimpleNamespace(
            root=Path("."), uid="1", scene=2, map_id=10000040, prefix="2_10000040",
            to_world_grid=lambda **_: SimpleNamespace(
                grid=WorldGrid(width=192, height=144), layers={}, polygon_count=0, nav_coverage=0.0,
            ),
        )
        with patch("maapetit.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set):
            with self.assertRaises(ValueError):
                attach_game_cache(bundle, "unused")

    def test_attach_writes_world_meta_and_mpp(self):
        bundle = _bundle()
        world = SimpleNamespace(
            grid=WorldGrid(), layers={"OpenArea": object()}, polygon_count=12, nav_coverage=0.5,
        )
        fake_set = SimpleNamespace(
            root=Path("C:/cache"), uid="1", scene=2, map_id=10000040, prefix="2_10000040",
            to_world_grid=lambda **_: world,
        )
        with patch("maapetit.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set):
            out, got_world, chosen = attach_game_cache(bundle, "unused")
        self.assertIs(out, bundle)
        self.assertIs(got_world, world)
        self.assertEqual(chosen.prefix, "2_10000040")
        self.assertEqual(out.registration["world_grid"]["width"], 208)
        self.assertEqual(out.registration["game_cache"]["layers"], ["OpenArea"])
        self.assertAlmostEqual(out.meters_per_pixel, 0.6 / 1.0, places=6)


    def test_build_cache_bundle_renders_terrain_and_grid(self):
        mask = np.zeros((16, 32), dtype=np.bool_)
        mask[4:12, 6:20] = True
        nav = NavGrid(
            height=np.zeros((16, 32), dtype=np.float32),
            flags=np.zeros((16, 32), dtype=np.uint16),
            coverage=np.zeros((16, 32), dtype=np.float32),
        )
        world = SimpleNamespace(
            grid=WorldGrid(width=32, height=16),
            layers={"OpenArea": BtidLayerMask("OpenArea", (), mask)},
            nav=nav, polygon_count=3, nav_coverage=0.0,
        )
        fake_set = SimpleNamespace(
            root=Path("C:/cache"), uid="1", scene=2, map_id=10000040, prefix="2_10000040",
            to_world_grid=lambda **_: world,
        )
        with patch("maapetit.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set):
            bundle, got_world, chosen = build_cache_bundle("unused", cell_px=16)
        self.assertIs(got_world, world)
        self.assertEqual(chosen.prefix, "2_10000040")
        self.assertEqual(bundle.image.shape[:2], (256, 512))
        self.assertEqual((bundle.grid.chunks_x, bundle.grid.chunks_y), (2, 1))
        self.assertEqual(bundle.registration["map_source"], "game_cache")
        self.assertAlmostEqual(bundle.meters_per_pixel, 0.6 / 16.0, places=6)
        self.assertEqual(tuple(bundle.image[128, 200]), (86, 138, 86))

    def test_compute_btid_inland_water_mask_blocks_river_and_lip_but_preserves_dry_highland(self):
        gh, gw = 20, 20
        river_bank = np.zeros((gh, gw), dtype=np.bool_)
        open_area = np.zeros((gh, gw), dtype=np.bool_)
        fishing = np.zeros((gh, gw), dtype=np.bool_)

        # 构造由 RiverBank 四面围合的北河（行 4..6, 列 4..14）
        river_bank[3, 3:16] = True
        river_bank[7, 3:16] = True
        river_bank[3:8, 3] = True
        river_bank[3:8, 15] = True
        # 河内放置刷鱼点
        fishing[5, 8] = True
        # 河外南侧主岛：包含 OpenArea 平地（行 10..13）和非 OpenArea 的干地广场/高台（行 15..18）
        open_area[10:14, 4:15] = True

        # Unity NVDB 不抠空内陆河：河面依旧有有限高度和 coverage=1.0；
        # 同时在南河岸崖唇 (r=7, c=8) 放置低覆盖低高程过渡格（y=0.06, cov=0.56），
        # 在 (r=7, c=9) 放置高台南岸台唇（y=0.62, cov=0.61）。
        heights = np.full((gh, gw), 0.60, dtype=np.float32)
        coverage = np.ones((gh, gw), dtype=np.float32)
        heights[4:7, 4:15] = 0.02
        heights[7, 8] = 0.06
        coverage[7, 8] = 0.56
        heights[7, 9] = 0.62
        coverage[7, 9] = 0.61
        # 紧邻河道的瀑布跌水潭（NVDB y=-0.45）
        heights[8, 6] = -0.45

        masks = compute_btid_inland_water_mask(
            {
                "RiverBank": BtidLayerMask("RiverBank", (), river_bank),
                "OpenArea": BtidLayerMask("OpenArea", (), open_area),
                "Fishing": BtidLayerMask("Fishing", (), fishing),
            },
            (gh, gw),
            heights=heights,
            coverage=coverage,
        )
        # 围合内陆河（含有限高度多边形区）与刷鱼点必须被标记为内陆水
        self.assertTrue(bool(masks.inland_water[5, 8]))
        self.assertTrue(bool(masks.inland_water[4, 5]))
        self.assertTrue(bool(masks.blocked[5, 8]))
        # 紧邻河道的低覆盖崖唇 (7, 8) 须被拦截，但高台南岸 (7, 9) 不得被误封
        self.assertTrue(bool(masks.riverbank_lip_blocked[7, 8]))
        self.assertTrue(bool(masks.blocked[7, 8]))
        self.assertFalse(bool(masks.riverbank_lip_blocked[7, 9]))
        self.assertFalse(bool(masks.blocked[7, 9]))
        # 河外非 OpenArea 的干地广场/二层高台（行 15..18）绝不能被误封
        self.assertFalse(bool(masks.inland_water[16, 10]))
        self.assertFalse(bool(masks.blocked[16, 10]))
        # 紧邻内陆水的跌水深潭被吸收进内陆水
        # (7, 6) 是 RiverBank 阻隔，若深潭在 (6, 6) 已在河内；再验证紧邻 Fishing 点的外部跌水潭
        fishing2 = np.zeros((gh, gw), dtype=np.bool_)
        fishing2[9, 6] = True
        masks2 = compute_btid_inland_water_mask(
            {"RiverBank": river_bank, "OpenArea": open_area, "Fishing": fishing2},
            (gh, gw),
            heights=heights,
            coverage=coverage,
        )
        self.assertTrue(bool(masks2.inland_water[8, 6]))


if __name__ == "__main__":
    unittest.main()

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
    AmbiguousGameCacheAccountError, account_cache_tag, attach_game_cache,
    build_cache_bundle, compute_btid_inland_water_mask, flat_cell_to_world,
    make_cache_island_id, resolve_active_cache_uid, select_cache_set, world_grid_meta,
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

    def test_multi_account_cache_isolation_prefers_bound_uid_and_hides_raw_uid(self):
        import json
        import os
        import tempfile

        from maapetit.agent.action.minimap_goto import run_minimap_goto
        from maapetit.agent.navigation.game_cache import GameCacheSet

        uid_old = "101111111"
        uid_new = "102222222"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 账号 A（旧账号）：图层多（3 层）但 navmesh 更旧
            nav_old = root / "Navmesh" / f"Uid_{uid_old}" / "navmesh_2_10000031_1.nav"
            nav_old.parent.mkdir(parents=True, exist_ok=True)
            nav_old.write_bytes(b"NVDB")
            os.utime(nav_old, (1700000000, 1700000000))
            btid_old_dir = root / "BlockTerrainInfo" / f"Uid_{uid_old}"
            btid_old_dir.mkdir(parents=True, exist_ok=True)
            btids_old = {}
            for lname in ("OpenArea", "Beach", "Farmland"):
                p = btid_old_dir / f"2_10000031_{lname}.bin"
                p.write_bytes(b"BTID")
                btids_old[lname] = p

            # 账号 B（当前活跃账号）：图层少（2 层）但 navmesh 更新
            nav_new = root / "Navmesh" / f"Uid_{uid_new}" / "navmesh_2_10000031_2.nav"
            nav_new.parent.mkdir(parents=True, exist_ok=True)
            nav_new.write_bytes(b"NVDB")
            os.utime(nav_new, (1800000000, 1800000000))
            btid_new_dir = root / "BlockTerrainInfo" / f"Uid_{uid_new}"
            btid_new_dir.mkdir(parents=True, exist_ok=True)
            btids_new = {}
            for lname in ("OpenArea", "Beach"):
                p = btid_new_dir / f"2_10000031_{lname}.bin"
                p.write_bytes(b"BTID")
                btids_new[lname] = p

            cs_old = GameCacheSet(root=root, uid=uid_old, scene=2, map_id=10000031, nav_path=nav_old, btid_paths=btids_old)
            cs_new = GameCacheSet(root=root, uid=uid_new, scene=2, map_id=10000031, nav_path=nav_new, btid_paths=btids_new)

            with patch("maapetit.agent.navigation.game_cache_map.discover_game_cache", return_value=[cs_old, cs_new]):
                # 1. 绑定当前账号 UID 时严格命中账号 B，绝不跨账号回退
                picked_new = select_cache_set(root, uid=f"CN:{uid_new}", strict_multi_account=True)
                self.assertIsNotNone(picked_new)
                assert picked_new is not None
                self.assertEqual(picked_new.uid, uid_new)
                self.assertIsNone(select_cache_set(root, uid="109999999", strict_multi_account=True))

                # 2. 严格多账号模式下未解析出 UID 时直接拒绝猜测，且异常消息不含原始 UID
                with self.assertRaises(AmbiguousGameCacheAccountError) as ctx:
                    select_cache_set(root, uid="", strict_multi_account=True)
                self.assertNotIn(uid_old, str(ctx.exception))
                self.assertNotIn(uid_new, str(ctx.exception))

                # 3. 非严格模式下优先最新 navmesh 修改时间而非旧账号图层数
                picked_latest = select_cache_set(root, uid="", strict_multi_account=False)
                self.assertIsNotNone(picked_latest)
                assert picked_latest is not None
                self.assertEqual(picked_latest.uid, uid_new)

            # 4. 合成缓存岛屿 ID 含账号隔离哈希，且不含原始 UID 明文
            cid_old = make_cache_island_id("2_10000031", uid_old)
            cid_new = make_cache_island_id("2_10000031", uid_new)
            self.assertNotEqual(cid_old, cid_new)
            self.assertEqual(len(account_cache_tag(uid_new)), 8)
            self.assertNotIn(uid_old, cid_old)
            self.assertNotIn(uid_new, cid_new)

            # 5. account_state.json 解析活跃账号 UID
            cfg_dir = root / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "account_state.json").write_text(
                json.dumps({"current_uid": f"CN:{uid_new}", "accounts": {}}),
                encoding="utf-8",
            )
            self.assertEqual(resolve_active_cache_uid(root=root), uid_new)

            # 6. 默认 Pipeline 配置已开启 use_game_cache=True
            pipeline = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
            self.assertTrue(bool(pipeline["MaaPetit_MinimapGoto"]["custom_action_param"].get("use_game_cache")))

            # 7. run_minimap_goto 在多账号未识别时返回 ambiguous_account_cache 且日志零原始 UID；
            #    传入另一账号的 cache_* 目标标识时返回 account_cache_mismatch。
            logs: list[str] = []
            fake_rt = SimpleNamespace(stopped=False, log=lambda m, **_: logs.append(str(m)), sleep=lambda _s: None)
            with patch("maapetit.agent.action.minimap_goto.resolve_active_cache_uid", return_value=""), patch(
                "maapetit.agent.navigation.game_cache_map.discover_game_cache", return_value=[cs_old, cs_new]
            ):
                res_amb = run_minimap_goto(
                    fake_rt,
                    target_cell=(8.0, 8.0),
                    cache_root=root / "islands",
                    game_cache_root=root,
                    use_game_cache=True,
                )
            self.assertFalse(res_amb.succeeded)
            self.assertEqual(res_amb.reason, "ambiguous_account_cache")
            self.assertTrue(all(uid_old not in m and uid_new not in m for m in logs))

            # 模拟账号 B 构建成功但收到账号 A 的 cache_* 目标 -> 拦截跨账号执行
            fake_grid = SimpleNamespace(
                shape=(16, 16), resolution_px=32, terrain=None, terrain_code=np.zeros((16, 16), dtype=np.uint8)
            )
            fake_built = (
                np.zeros((512, 512, 3), dtype=np.uint8),
                fake_grid,
                {"island_id": cid_new, "world_grid": {"width": 16, "height": 16, "meters_per_cell": 0.6}},
                None,
            )
            logs.clear()
            with patch("maapetit.agent.action.minimap_goto._build_grid_from_game_cache", return_value=fake_built):
                res_mis = run_minimap_goto(
                    fake_rt,
                    island_id=cid_old,
                    target_x=256.0,
                    target_y=256.0,
                    account_uid=uid_new,
                    cache_root=root / "islands",
                    use_game_cache=True,
                )
            self.assertFalse(res_mis.succeeded)
            self.assertEqual(res_mis.reason, "account_cache_mismatch")
            self.assertEqual(res_mis.island_id, cid_new)
            self.assertTrue(all(uid_old not in m and uid_new not in m for m in logs))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import struct

import cv2
import numpy as np

from maapetit.agent.action.minimap_goto import run_minimap_goto
from maapetit.agent.file_io import write_json
from maapetit.agent.navigation.flat_map import ChunkGrid, rectify_to_square_chunks
from maapetit.agent.navigation.game_cache import GameCacheSet, WorldGrid
from maapetit.agent.navigation.island_cache import IslandCacheStore
from maapetit.agent.navigation.map_objects import ClassicalVoxelObjectDetector, MapObjectResult
from maapetit.agent.navigation.minimap_bridge import (
    MinimapStatePublisher,
    default_minimap_nav_target_path,
    read_minimap_nav_target,
)
from maapetit.agent.navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid


def _make_btid_bytes(scene: int, map_id: int, cells: list[tuple[int, int]]) -> bytes:
    hdr = struct.pack("<4sIIIII", b"BTID", 2, scene, map_id, 0, 1)
    reg = struct.pack("<6I", 0, 0, 0, 0, 0, len(cells))
    body = b"".join(struct.pack("<hh", gx, gz) for gx, gz in cells)
    return hdr + reg + body


def test_infer_world_grid_preserves_northern_expanded_chunks(tmp_path: Path) -> None:
    btid = tmp_path / "2_10000040_OpenArea.bin"
    # 模拟扩建岛屿（如星海星）：北部延伸至 gz=310（超原硬编码 272），南部 gz=135，东西 gx=323..512。
    btid.write_bytes(_make_btid_bytes(2, 10000040, [(323, 135), (512, 200), (438, 310)]))
    cs = GameCacheSet(
        root=tmp_path,
        uid="101579547",
        scene=2,
        map_id=10000040,
        nav_path=None,
        btid_paths={"OpenArea": btid},
    )
    wg = cs.infer_world_grid()
    assert wg.gx_min == 320
    assert wg.gz_min == 128
    assert wg.width == 208
    assert wg.height == 192
    # 验证北部 gz=310 与南部 gz=135 全部落入栅格且 0 格越界丢失。
    c_north, r_north = wg.grid_position(438, 310)
    c_south, r_south = wg.grid_position(323, 135)
    assert wg.in_bounds(int(c_north), int(r_north))
    assert wg.in_bounds(int(c_south), int(r_south))
    assert WorldGrid.from_meta({"gx_min": 320, "gz_min": 128, "width": 208, "height": 192}) == wg


def test_rectify_out_of_bounds_eliminates_1d_barcode_streaks() -> None:
    src = np.full((128, 128, 3), (120, 130, 88), dtype=np.uint8)
    # 右边界最后一列故意放高频黑白条纹：旧纯 BORDER_REPLICATE 会把它拉成整片水平条形码。
    src[::2, -1] = (250, 250, 250)
    src[1::2, -1] = (10, 10, 10)
    cg = ChunkGrid((0.0, 96.0, 192.0), (0.0, 96.0), 96.0, 96.0, 16)
    rect, valid = rectify_to_square_chunks(src, cg, cell_px=8)
    assert rect.shape == (128, 256, 3)
    assert int(valid[:, 240].max()) == 0
    # 越界区域（x=220..255）行间标准差应已被平滑压低，不再有黑白交替条形码。
    row_diff = np.abs(rect[1:, 230:, :].astype(np.float32) - rect[:-1, 230:, :].astype(np.float32)).mean()
    assert row_diff < 8.0


def test_detector_32px_ignores_green_chunk_grid_lines() -> None:
    # 构造带荧光绿 16×16 区块网格线的 32 px/cell 合成雪地底图：绿线绝不可被误检为建筑。
    img = np.full((512 * 2, 512 * 2, 3), (215, 220, 225), dtype=np.uint8)
    for k in (0, 512, 1023):
        cv2.line(img, (k, 0), (k, 1023), (40, 220, 80), 3)
        cv2.line(img, (0, k), (1023, k), (40, 220, 80), 3)
    det = ClassicalVoxelObjectDetector()
    res = det.detect(img, meta={"tile_px": 32.0, "flat_rectified": True})
    assert len(res.buildings) == 0


def test_minimap_goto_plans_logs_and_arrives(tmp_path: Path, monkeypatch) -> None:
    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "test_island_1234abcd"
    pano = np.full((512, 512, 3), (90, 150, 90), dtype=np.uint8)
    cost = np.ones((16, 16), dtype=np.float32)
    jump = np.zeros((16, 16), dtype=np.uint8)
    tcode = np.full((16, 16), TERRAIN_FLAT, dtype=np.uint8)
    grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=32, pano_w=512, pano_h=512)
    meta = {
        "island_id": island_id,
        "planet_name": "测试星",
        "flat_rectified": True,
        "pano_w": 512,
        "pano_h": 512,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": 16, "height": 16, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    target_file = default_minimap_nav_target_path(cache_root)
    write_json(target_file, {"seq": 101, "island_id": island_id, "x": 300.0, "y": 80.0})
    assert read_minimap_nav_target(cache_root) == {"seq": 101, "island_id": island_id, "x": 300.0, "y": 80.0}

    monkeypatch.setattr(
        "maapetit.agent.action.minimap_goto._locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=80.0, y=80.0, yaw_deg=90.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr("maapetit.agent.action.minimap_goto.pitch_to_top_down", lambda *a, **kw: None)

    logs: list[str] = []
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class FakeRuntime:
        stopped = False

        def log(self, msg: str, **_: object) -> None:
            logs.append(msg)

        def sleep(self, _s: float) -> None:
            pass

        def capture(self) -> np.ndarray:
            return fake_frame

    class FakeDriver:
        adapter = SimpleNamespace(bindings={})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    pub = MinimapStatePublisher(cache_root=cache_root)
    pub.publish(active=True, task_name="minimap_goto", target_xy=(300.0, 80.0), force=True)

    res = run_minimap_goto(
        FakeRuntime(),
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=FakeDriver(),
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert any("[路线规划]" in m for m in logs)
    assert any("[路线明细]" in m for m in logs)
    assert any("[定点到达]" in m for m in logs)


def test_align_chunk_grid_lighting_invariant_sunset_sea() -> None:
    from maapetit.agent.navigation.flat_map import detect_chunk_grid
    from maapetit.agent.navigation.game_cache_map import align_chunk_grid_to_world

    # 6x5 区块 = 96x80 格，模拟黄昏暖光海面 BGR=(76,101,64) [HSV H=70 < 75] 与暖色雪陆 BGR=(63,160,195)。
    cx, cy, cs = 6, 5, 16
    gw, gh = cx * cs, cy * cs
    step_x, step_y = 200, 180
    ox, oy = 40, 30
    img = np.full((oy + cy * step_y + 30, ox + cx * step_x - 35, 3), (76, 101, 64), dtype=np.uint8)

    open_mask = np.zeros((gh, gw), dtype=bool)
    open_mask[16:64, 18:76] = True
    # 绘入黄昏陆地像素
    px0 = int(round(ox + (18 / cs) * step_x))
    px1 = int(round(ox + (76 / cs) * step_x))
    py0 = int(round(oy + (16 / cs) * step_y))
    py1 = int(round(oy + (64 / cs) * step_y))
    img[py0:py1, px0:px1] = (63, 160, 195)

    # 绘入 M 图 16x16 荧光绿网格线（东侧最末一条落在画布外，模拟第 13 列相机止点）
    for k in range(cx):
        x = ox + k * step_x
        if 0 <= x < img.shape[1]:
            img[:, max(0, x - 1) : min(img.shape[1], x + 2)] = (60, 235, 110)
    for m in range(cy + 1):
        y = oy + m * step_y
        if 0 <= y < img.shape[0]:
            img[max(0, y - 1) : min(img.shape[0], y + 2), :] = (60, 235, 110)

    wg = WorldGrid(gx_min=320, gz_min=128, width=gw, height=gh, meters_per_cell=0.6)
    nav_h = np.where(open_mask, 1.2, np.nan).astype(np.float32)
    nav_cov = np.where(open_mask, 1.0, 0.0).astype(np.float32)
    world = SimpleNamespace(
        grid=wg,
        nav=SimpleNamespace(height=nav_h, coverage=nav_cov),
        layers={"OpenArea": SimpleNamespace(mask=open_mask)},
    )
    base_cg = detect_chunk_grid(img)
    assert base_cg is not None
    aligned, (res_dc, res_dr), score = align_chunk_grid_to_world(img, base_cg, world)
    assert aligned.chunks_x == cx and aligned.chunks_y == cy
    assert abs(aligned.x_lines[0] - ox) <= 6.0
    assert abs(aligned.y_lines[0] - oy) <= 6.0
    assert abs(res_dc) <= 1 and abs(res_dr) <= 1
    assert score > 0.70

"""把游戏缓存（B）附加到平面 M 图（A）上，提供确定的世界栅格与米制尺度。

为什么不做成独立底图：BTID/NVDB 只有地形/导航，没有树木与可识别地标；单独用它
替换截图底图会让砍树识别失去目标。这里保留 A 的图像，只把 B 的 208×144、0.6m
世界栅格写进 meta，用于速度换算、地形校验和后续 A* 的精确不可通行区。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .flat_map import ChunkGrid, FlatMapBundle
from .game_cache import (
    GameCacheSet, GameCacheWorld, WorldGrid, default_game_cache_root,
    discover_game_cache,
)

_WORLD_CHUNK_SIZE = 16
_DEFAULT_SCENE = 2


def select_cache_set(
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
) -> GameCacheSet | None:
    """按显式 uid/scene/map 或“图层最多、文件最大”选一个缓存集。"""
    sets = discover_game_cache(default_game_cache_root() if root is None else root)
    candidates = [s for s in sets if s.nav_path is not None and s.btid_paths]
    if uid:
        candidates = [s for s in candidates if s.uid == str(uid)]
    if scene is not None:
        candidates = [s for s in candidates if s.scene == int(scene)]
    if map_id is not None:
        candidates = [s for s in candidates if s.map_id == int(map_id)]
    if not candidates:
        return None
    return max(candidates, key=lambda s: (len(s.btid_paths), s.summarize()["btid_bytes"], s.map_id))


def world_grid_meta(grid: WorldGrid) -> dict[str, Any]:
    return {
        "gx_min": int(grid.gx_min),
        "gz_min": int(grid.gz_min),
        "width": int(grid.width),
        "height": int(grid.height),
        "meters_per_cell": float(grid.meters_per_cell),
        "origin_gx": float(grid.origin_gx),
        "origin_gz": float(grid.origin_gz),
        "chunk_size": _WORLD_CHUNK_SIZE,
        "chunks_x": int(grid.width // _WORLD_CHUNK_SIZE),
        "chunks_y": int(grid.height // _WORLD_CHUNK_SIZE),
    }


def attach_game_cache(
    bundle: FlatMapBundle,
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
    grid: WorldGrid | None = None,
) -> tuple[FlatMapBundle, GameCacheWorld, GameCacheSet]:
    """读取缓存并附加到 bundle；网格 chunk 数不匹配时拒绝，避免错位。"""
    chosen = select_cache_set(root, uid=uid, scene=scene, map_id=map_id)
    if chosen is None:
        raise FileNotFoundError(f"未找到可用的 BTID/NVDB 缓存：{root or default_game_cache_root()}")
    world = chosen.to_world_grid(grid=grid, samples=1)
    expected_x = world.grid.width // _WORLD_CHUNK_SIZE
    expected_y = world.grid.height // _WORLD_CHUNK_SIZE
    got_x = bundle.grid.chunks_x if bundle.grid is not None else 0
    got_y = bundle.grid.chunks_y if bundle.grid is not None else 0
    if (got_x, got_y) != (expected_x, expected_y):
        raise ValueError(
            f"平面图区块 {got_x}×{got_y} 与缓存世界栅格 {expected_x}×{expected_y} 不一致；"
            "请确认扫描的是整岛且未裁掉边缘。"
        )
    bundle.cell_meters = float(world.grid.meters_per_cell)
    meta = world_grid_meta(world.grid)
    meta.update({
        "uid": chosen.uid,
        "scene": chosen.scene,
        "map_id": chosen.map_id,
        "prefix": chosen.prefix,
        "layers": sorted(world.layers),
        "polygons": world.polygon_count,
        "nav_coverage": round(world.nav_coverage, 6),
    })
    bundle.registration["world_grid"] = meta
    bundle.registration["game_cache"] = {
        "root": str(chosen.root), "uid": chosen.uid,
        "scene": chosen.scene, "map_id": chosen.map_id,
        "layers": sorted(world.layers),
    }
    mpp = float(world.grid.meters_per_cell) / max(bundle.grid.cell_width_px, 1e-6)
    bundle.registration["meters_per_pixel"] = mpp
    return bundle, world, chosen


def flat_cell_to_world(
    cell_x: float,
    cell_y: float,
    grid: WorldGrid,
    *,
    chunk_size: int = _WORLD_CHUNK_SIZE,
) -> tuple[float, float]:
    """平面图连续 cell → 世界米制 `(x, z)`；y 轴按 WorldGrid 的南向翻转。"""
    col = float(cell_x)
    row = float(cell_y)
    gx = float(grid.gx_min) + col
    gz = float(grid.gz_min + grid.height - 1) - row
    x = (gx - float(grid.origin_gx)) * float(grid.meters_per_cell)
    z = (gz - float(grid.origin_gz)) * float(grid.meters_per_cell)
    return x, z


def build_cache_bundle(
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
    cell_px: int = 16,
    grid: WorldGrid | None = None,
) -> tuple[FlatMapBundle, GameCacheWorld, GameCacheSet]:
    """仅用游戏缓存渲染一张世界栅格底图（B 的独立地图源）。

    缓存没有树木/地标，所以这张图只承担地形、不可通行区与米制坐标；树木识别
    仍由 A（截图平面图）负责。网格线按 16 cell 画，保持与 A 的 ChunkGrid 同构。
    """
    chosen = select_cache_set(root, uid=uid, scene=scene, map_id=map_id)
    if chosen is None:
        raise FileNotFoundError(f"未找到可用的 BTID/NVDB 缓存：{root or default_game_cache_root()}")
    world = chosen.to_world_grid(grid=grid, samples=1)
    px = max(1, int(cell_px))
    height, width = world.grid.height * px, world.grid.width * px
    image = np.full((height, width, 3), (62, 58, 50), dtype=np.uint8)
    # 图层按从大到小覆盖：先铺大区域，再用窄条带覆盖边缘。
    palette = {
        "OpenArea": (86, 138, 86),
        "Beach": (150, 205, 225),
        "Cliff": (112, 112, 122),
        "RiverBank": (166, 142, 102),
        "Fishing": (150, 130, 90),
        "SeaCatchingArea": (180, 190, 126),
    }
    for name, color in palette.items():
        layer = world.layers.get(name)
        if layer is None or not layer.mask.size:
            continue
        mask = np.repeat(np.repeat(layer.mask, px, axis=0), px, axis=1)
        image[mask] = color
    # 导航覆盖用一层很淡的提亮，便于区分“有地形但不可走”。
    cov = world.nav.coverage
    if cov.size and cov.shape == (world.grid.height, world.grid.width):
        cov_big = np.repeat(np.repeat(cov > 0.0, px, axis=0), px, axis=1)
        image[cov_big] = np.clip(image[cov_big].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    xs = tuple(float(i * _WORLD_CHUNK_SIZE * px) for i in range(grid_count_x(world.grid) + 1))
    ys = tuple(float(i * _WORLD_CHUNK_SIZE * px) for i in range(grid_count_y(world.grid) + 1))
    _draw_grid(image, xs, ys)
    chunk_grid = ChunkGrid(xs, ys, _WORLD_CHUNK_SIZE * px, _WORLD_CHUNK_SIZE * px, _WORLD_CHUNK_SIZE)
    meta = world_grid_meta(world.grid)
    meta.update({
        "uid": chosen.uid, "scene": chosen.scene, "map_id": chosen.map_id,
        "prefix": chosen.prefix, "layers": sorted(world.layers),
        "polygons": world.polygon_count, "nav_coverage": round(world.nav_coverage, 6),
    })
    bundle = FlatMapBundle(
        image, chunk_grid, float(world.grid.meters_per_cell),
        registration={
            "map_source": "game_cache", "world_grid": meta,
            "game_cache": {"root": str(chosen.root), "uid": chosen.uid,
                            "scene": chosen.scene, "map_id": chosen.map_id,
                            "layers": sorted(world.layers)},
            "meters_per_pixel": float(world.grid.meters_per_cell) / (chunk_grid.cell_width_px),
        },
        source=f"game_cache:{chosen.prefix}",
    )
    return bundle, world, chosen


def grid_count_x(grid: WorldGrid) -> int:
    return int(grid.width // _WORLD_CHUNK_SIZE)


def grid_count_y(grid: WorldGrid) -> int:
    return int(grid.height // _WORLD_CHUNK_SIZE)


def _draw_grid(image: np.ndarray, xs: tuple[float, ...], ys: tuple[float, ...]) -> None:
    h, w = image.shape[:2]
    for x in xs:
        cv2.line(image, (int(round(x)), 0), (int(round(x)), h - 1), (0, 210, 0), 1)
    for y in ys:
        cv2.line(image, (0, int(round(y))), (w - 1, int(round(y))), (0, 210, 0), 1)


__all__ = [
    "attach_game_cache", "build_cache_bundle", "flat_cell_to_world",
    "select_cache_set", "world_grid_meta",
]

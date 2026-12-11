"""平面 M 图（A）导入建图的独立执行块，避免 `island_map.py` 继续膨胀。

调用方传入 `refresh_approach` / `save_artifacts` / `result_cls`，本模块不反向
import `island_map`，以免初始化期循环依赖。
"""
from __future__ import annotations

from dataclasses import replace
import datetime as _dt
from pathlib import Path
from typing import Any, Callable
import zlib

import cv2
import numpy as np

from maapetit.agent.navigation.flat_map import FlatMapBundle
from maapetit.agent.navigation.island_cache import (
    IslandCacheStore, default_calibration, default_overrides,
)
from maapetit.agent.navigation.jump_edges import DEGRADE_NOTE, build_grid_terrain, resample_height
from maapetit.agent.navigation.map_objects import MapObjectDetector, MapObjectResult
from maapetit.agent.navigation.map_rectify import build_island_id, compute_center_dhash, match_existing_island_id
from maapetit.agent.navigation.terrain_cost import (
    HardMaskConfig, TERRAIN_BRIDGE, TERRAIN_CLIFF_1, TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW, TERRAIN_TREE_TRUNK, TERRAIN_WATER_DEEP, apply_hard_mask,
)
from maapetit.agent.navigation.weighted_grid import build_weighted_grid_from_panorama, decode_building_mask

# 海面 / navmesh 之外虚空的硬掩膜开关。
# 实测：生产栅格 29.8% 的"可走格"落在 navmesh 之外（高度 NaN，台阶过滤对它们无从判断），
# 开它会改变可行走域（一批格从可走变不可走），所以默认关闭，等主控看过
# `.build/pathfind2/REPORT.md §5` 的影响量化再决定。
HARD_MASK_ENABLED: bool = False


def resolve_flat_map_dir(store: IslandCacheStore, raw: str | Path | None) -> Path:
    """定位平面图目录：显式路径优先，否则用 `cache/flat_map`。"""
    if raw not in (None, ""):
        return Path(raw).expanduser()
    return store.root / "flat_map"


def filter_buildings_by_nav_world(
    obj_result: MapObjectResult, world: Any, resolution_px: int,
) -> MapObjectResult:
    """在 1:1 区块对齐的世界栅格上，用 Unity 3D 烘焙的 NVDB 碰撞孔洞过滤 2D 误检假建筑（雪地露草、木码头、彩色广场）。"""
    nav = getattr(world, "nav", None)
    wgrid = getattr(world, "grid", None)
    if nav is None or wgrid is None or not obj_result.buildings or resolution_px <= 0:
        return obj_result
    nav_cov = np.asarray(nav.coverage, dtype=np.float32)
    gh, gw = nav_cov.shape
    layers = getattr(world, "layers", {}) or {}
    sea_m = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros((gh, gw), dtype=bool)
    fish_m = layers["Fishing"].mask if "Fishing" in layers else np.zeros((gh, gw), dtype=bool)
    water_m = sea_m | fish_m

    kept = []
    for bd in obj_result.buildings:
        bx, by, bw, bh = bd.bbox
        c0, r0 = max(0, int(bx // resolution_px)), max(0, int(by // resolution_px))
        c1, r1 = min(gw, int((bx + bw) // resolution_px) + 1), min(gh, int((by + bh) // resolution_px) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        fg = decode_building_mask(bd.mask)
        if fg is not None and fg.size > 0:
            fg_cells = cv2.resize((fg > 0).astype(np.uint8), (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA) > 0.25
        else:
            fg_cells = np.ones((r1 - r0, c1 - c0), dtype=bool)
        land_fg = fg_cells & (~water_m[r0:r1, c0:c1])
        if not np.any(land_fg):
            continue
        hole_ratio = float((nav_cov[r0:r1, c0:c1][land_fg] < 0.45).mean())
        if hole_ratio >= 0.30:
            kept.append(bd)
    if len(kept) == len(obj_result.buildings):
        return obj_result
    for idx, bd in enumerate(kept, start=1):
        bd.id = f"bldg_{idx:04d}"
    new_meta = dict(obj_result.meta)
    new_meta["nvdb_filtered_buildings"] = len(obj_result.buildings) - len(kept)
    new_meta["building_count"] = len(kept)
    return replace(obj_result, buildings=kept, meta=new_meta)


def attach_terrain(
    runtime: Any, grid: Any, world: Any, cell_meters: float, cache_dir: Path | None = None,
    nav_path: Path | str | None = None, *, fuse_exact_cells: bool = False,
) -> bool:
    """把 world grid 高程 + 跳边挂到加权栅格；不可用时只告警、绝不阻断建图（纯 2D 退化）。"""
    nav = getattr(world, "nav", None)
    if nav is None or getattr(nav, "height", None) is None:
        runtime.log(f"[警告] {DEGRADE_NOTE}")
        return False
    layers = getattr(world, "layers", {}) or {}
    nav_h_raw = np.asarray(nav.height, dtype=np.float32)
    nav_cov_raw = np.asarray(nav.coverage, dtype=np.float32)
    exact_1to1 = bool(fuse_exact_cells) and nav_h_raw.shape == grid.shape
    if exact_1to1:
        sea_m = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros(grid.shape, dtype=bool)
        fish_m = layers["Fishing"].mask if "Fishing" in layers else np.zeros(grid.shape, dtype=bool)
        cliff_m = layers["Cliff"].mask if "Cliff" in layers else np.zeros(grid.shape, dtype=bool)
        dry_land = np.zeros(grid.shape, dtype=bool)
        for lname in ("OpenArea", "Beach", "RiverBank", "Farmland", "Cliff"):
            if lname in layers:
                dry_land |= layers[lname].mask
        # 1) 被 2D 雪影/木栈道误封但 NVDB 实测完全可走（且非池塘/树干）的格子按真实地形恢复通行。
        rescue = (
            (~np.isfinite(grid.cost))
            & (grid.terrain_code != TERRAIN_TREE_TRUNK)
            & (nav_cov_raw >= 0.60)
            & np.isfinite(nav_h_raw)
            & (~fish_m)
        )
        if np.any(rescue):
            grid.cost[rescue] = np.where(cliff_m[rescue], 2.2, 1.0).astype(np.float32)
            grid.terrain_code[rescue] = np.where(cliff_m[rescue], TERRAIN_CLIFF_1, TERRAIN_FLAT).astype(np.uint8)
        # 2) 用 NVDB 硬可行域封死深海、内陆池塘（Fishing）、无桥河道与 3D 建筑碰撞孔洞；
        #    保留有 NVDB 覆盖的北部延伸木码头（OpenArea, y≈-0.49m）及潮间带浅滩（高涉水代价 6.0，陆路寻路自动避开）。
        counts = apply_hard_mask(
            grid, nav_h_raw, coverage=nav_cov_raw, sea_layer=fish_m,
            cfg=HardMaskConfig(unmapped=True, sea=True, sea_height_m=-2.0, keep_codes=(TERRAIN_BRIDGE,)),
        )
        outer_sea = (~np.isfinite(grid.cost)) & (~dry_land) & ((~np.isfinite(nav_h_raw)) | sea_m)
        grid.terrain_code[outer_sea] = TERRAIN_WATER_DEEP
        wading = np.isfinite(grid.cost) & sea_m & (~dry_land) & (grid.terrain_code != TERRAIN_BRIDGE)
        if np.any(wading):
            grid.cost[wading] = np.maximum(grid.cost[wading], np.float32(6.0))
            grid.terrain_code[wading] = TERRAIN_RIVER_NARROW
        runtime.log(
            f"游戏缓存逐格融合完成：封禁深海/建筑/河道 {counts['blocked']} 格，浅滩涉水 {int(np.count_nonzero(wading))} 格，"
            f"可通行 {counts['walkable_after']} 格。"
        )
    elif HARD_MASK_ENABLED:
        # 必须在 build_grid_terrain 之前封格：跳边表按目标栅格的可走掩膜映射，先封才跳不进水里。
        sea = layers.get("SeaCatchingArea")
        counts = apply_hard_mask(
            grid, resample_height(nav_h_raw, grid.shape),
            coverage=resample_height(nav_cov_raw, grid.shape),
            sea_layer=None if sea is None else sea.mask,
            cfg=HardMaskConfig(),
        )
        runtime.log(
            f"地形硬掩膜已启用：封 {counts['blocked']} 格（海面 {counts['sea']} / "
            f"navmesh 外虚空 {counts['unmapped']}），可走 {counts['walkable_before']} -> {counts['walkable_after']}"
        )
    walkable = np.isfinite(grid.cost)
    walk_crc = zlib.crc32(np.packbits(np.ascontiguousarray(walkable).reshape(-1)).tobytes()) & 0xFFFFFFFF
    cell_m = float(cell_meters)
    key = f"{getattr(world, 'prefix', '')}:{grid.shape}:{cell_m:.4f}:{walk_crc:08x}"
    if nav_path is not None:
        try:
            st = Path(nav_path).stat()
            key = f"{nav_path}:{int(st.st_mtime)}:{st.st_size}:{grid.shape}:{cell_m:.4f}:{walk_crc:08x}"
        except OSError:
            pass
    try:
        terrain = build_grid_terrain(
            np.asarray(nav.height, dtype=np.float32), walkable=walkable, grid_shape=grid.shape,
            cell_meters=cell_m, nav_walkable=np.asarray(nav.coverage, dtype=np.float32) >= 0.45,
            cache_path=(Path(cache_dir) / "jump_edges.npz") if cache_dir else None, cache_key=key,
        )
    except (OSError, ValueError, TypeError) as exc:
        runtime.log(f"[警告] 高程场构建失败（{exc}），{DEGRADE_NOTE}")
        return False
    if terrain is None:
        runtime.log(f"[警告] {DEGRADE_NOTE}（NavGrid.height 不可用或 NaN 过多）")
        return False
    grid.terrain = terrain
    kinds = terrain.jumps.kinds if terrain.jumps is not None else {}
    runtime.log(
        f"高程导航已启用：{grid.shape[0]}×{grid.shape[1]} 栅格、{cell_m:.3f} m/格，"
        f"跳边 {terrain.jumps.count if terrain.jumps else 0} 条（上 {kinds.get('up', 0)} / 下 {kinds.get('down', 0)} / "
        f"跨缝 {kinds.get('gap', 0)}）；0.6 m 台阶必须跳，A* 不再直接翻台。"
    )
    return True


def attach_terrain_from_meta(runtime: Any, grid: Any, meta: dict[str, Any] | None) -> bool:
    """pano 建图/增量更新：按 meta 里的 `game_cache` + `world_grid` 回挂高程（失败只告警不改图）。"""
    info = (meta or {}).get("game_cache")
    wg = (meta or {}).get("world_grid")
    if not isinstance(info, dict) or not isinstance(wg, dict):
        runtime.log(f"[警告] {DEGRADE_NOTE}（meta 无 game_cache/world_grid）")
        return False
    try:
        from maapetit.agent.navigation.game_cache import WorldGrid
        from maapetit.agent.navigation.game_cache_map import select_cache_set
        # 米制格宽必须行列一致：不校验就会把全岛高度硬拉成残图的行数，高程错位。
        m_per_w = float(wg["meters_per_cell"]) * float(wg["width"])
        m_per_h = float(wg["meters_per_cell"]) * float(wg["height"])
        cell_m = m_per_w / max(1.0, float(grid.shape[1]))
        cell_m_y = m_per_h / max(1.0, float(grid.shape[0]))
        if abs(cell_m / cell_m_y - 1.0) > 0.20:
            runtime.log(
                f"[警告] M 图覆盖范围与全岛不符（横 {cell_m:.3f} m/格 vs 纵 {cell_m_y:.3f} m/格），"
                f"本次不挂接高程；请在 M 图里关闭「区域加载网格」后重新建图。{DEGRADE_NOTE}"
            )
            return False
        chosen = select_cache_set(info.get("root"), uid=str(info.get("uid") or ""),
                                  scene=info.get("scene"), map_id=info.get("map_id"))
        if chosen is None:
            raise FileNotFoundError("缓存集不存在或已被清理")
        wg_obj = WorldGrid.from_meta(wg)
        world = chosen.to_world_grid(grid=wg_obj, samples=2)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        runtime.log(f"[警告] 游戏缓存高程不可用（{exc}），{DEGRADE_NOTE}")
        return False
    exact = bool((meta or {}).get("flat_rectified")) and world.grid.height == grid.shape[0] and world.grid.width == grid.shape[1]
    return attach_terrain(runtime, grid, world, cell_m, nav_path=chosen.nav_path, fuse_exact_cells=exact)


def run_flat_map_import(
    runtime: Any,
    *,
    store: IslandCacheStore,
    detector: MapObjectDetector,
    bundle: FlatMapBundle,
    planet_name: str,
    resolution_px: int = 6,
    export_diagnostic: bool = True,
    refresh_approach: Callable[[Any, Any], Any],
    save_artifacts: Callable[..., str],
    result_cls: Callable[..., Any],
    detect_objects: bool = True,
    nav_world: Any = None,
    nav_path: Path | str | None = None,
) -> Any:
    """把 BPP 的 `live_stitched_square.png` 平面图导入为本地底图（A 的离线入口）。

    不重新跑 M 图采集，直接复用扫描产物里的 16×16 网格；同时把
    `meters_per_pixel` 写进 meta，后续速度标定可直接做 px/s→m/s。
    """
    clean_pano = bundle.image
    if clean_pano is None or clean_pano.size == 0:
        runtime.log("平面图导入失败：图像为空。")
        return result_cls(succeeded=False, reason="flat_map_empty")
    ph, pw = clean_pano.shape[:2]
    center_rect = (
        cv2.resize(clean_pano, (1280, 720), interpolation=cv2.INTER_AREA)
        if (pw, ph) != (1280, 720) else clean_pano.copy()
    )
    det_meta: dict[str, Any] = {
        "scale": 1.0, "unwarp": None, "flat_map": True,
        "chunk_grid": bundle.grid.to_dict() if bundle.grid is not None else None,
        "meters_per_pixel": bundle.meters_per_pixel,
    }
    obj_result = (
        detector.detect(clean_pano, meta=det_meta) if detect_objects
        else MapObjectResult(detector="game_cache", meta={"source": "game_cache"})
    )
    grid = build_weighted_grid_from_panorama(
        clean_pano, buildings=obj_result.buildings, trees=obj_result.trees,
        resolution_px=resolution_px, valid_mask=None,
    )
    obj_result = refresh_approach(obj_result, grid)
    existing_id = match_existing_island_id(store.root, planet_name, center_rect)
    island_id = existing_id or build_island_id(planet_name, center_rect)
    if nav_world is not None:
        attach_terrain(runtime, grid, nav_world, float(bundle.meters_per_pixel) * grid.resolution_px,
                       store.island_dir(island_id), nav_path=nav_path)
    else:
        runtime.log(f"[警告] {DEGRADE_NOTE}（本次建图未附加游戏缓存）")
    overrides = store.load_overrides(island_id) if existing_id else default_overrides()
    calibration = store.load_calibration(island_id) if existing_id else default_calibration()
    calibration["meters_per_pixel"] = round(float(bundle.meters_per_pixel), 8)
    calibration["cell_meters"] = round(float(bundle.cell_meters), 6)
    meta = dict(bundle.to_meta())
    meta.update({
        "island_id": island_id, "planet_name": planet_name,
        "center_dhash": compute_center_dhash(center_rect),
        "rectify": {"source": "flat_chunk_grid"},
        "H_rect": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "map_source": str(bundle.registration.get("map_source", "flat")), "grid_resolution_px": int(resolution_px),
        "tile_count": 1, "raw_tile_count": 1, "tile_w": pw, "tile_h": ph,
        "canvas_w": pw, "canvas_h": ph, "west_x": 0.0, "east_x": float(pw),
        "north_y": 0.0, "south_y": float(ph),
        "built_at": _dt.datetime.now().isoformat(timespec="seconds"),
    })
    diag_path = save_artifacts(
        store, island_id, clean_pano, center_rect, meta, grid, obj_result, overrides,
        calibration=calibration, export_diagnostic=export_diagnostic,
    )
    active = [t for t in obj_result.trees if not t.removed]
    fruit_n = sum(1 for t in active if t.species == "fruit")
    runtime.log(
        f"平面图导入完成：{island_id}（{planet_name}），尺寸={pw}×{ph}，"
        f"识别树木 {len(active)} 棵（果树 {fruit_n}）、建筑 {len(obj_result.buildings)} 处；"
        f"尺度={bundle.meters_per_pixel:.6f} m/px。"
    )
    return result_cls(
        True, island_id, planet_name, len(active), fruit_n, len(active) - fruit_n,
        len(obj_result.buildings), False, diag_path, "flat_map_imported",
    )


def try_flat_map_source(
    runtime: Any, *, store: IslandCacheStore, detector: MapObjectDetector,
    map_source: str, flat_map_dir: str | Path | None, resolution_px: int,
    export_diagnostic: bool, refresh_approach: Callable[[Any, Any], Any],
    save_artifacts: Callable[..., str], result_cls: Callable[..., Any],
    game_cache_root: str | Path | None = None,
) -> Any | None:
    """`map_source=flat*` 时读取平面图；非平面源返回 None 交给主流程。"""
    source = str(map_source or "pano").strip().lower()
    if source not in ("flat", "flat_scan", "flat_map", "game_cache", "flat_cache"):
        return None
    if source == "game_cache":
        try:
            from maapetit.agent.navigation.game_cache_map import build_cache_bundle
            bundle, world, chosen = build_cache_bundle(game_cache_root)
        except (OSError, ValueError) as exc:
            runtime.log(f"游戏缓存 B 读取失败：{game_cache_root or '自动探测'}（{exc}）。")
            return result_cls(succeeded=False, reason="game_cache_read_failed")
        runtime.log(f"游戏缓存 B：{chosen.prefix}，图层 {sorted(world.layers)}，多边形 {world.polygon_count}。")
        return run_flat_map_import(
            runtime, store=store, detector=detector, bundle=bundle, planet_name="home",
            resolution_px=resolution_px, export_diagnostic=export_diagnostic,
            refresh_approach=refresh_approach, save_artifacts=save_artifacts,
            result_cls=result_cls, detect_objects=False,
            nav_world=world, nav_path=chosen.nav_path,
        )
    flat_dir = resolve_flat_map_dir(store, flat_map_dir)
    try:
        bundle = FlatMapBundle.load(flat_dir)
    except (OSError, ValueError) as exc:
        runtime.log(
            f"平面图目录不可用：{flat_dir}（{exc}）；改为进入游戏自动扫描平面 M 图。"
        )
        return None
    nav_world, nav_path = None, None
    if source == "flat_cache":
        try:
            from maapetit.agent.navigation.game_cache_map import attach_game_cache
            bundle, nav_world, chosen = attach_game_cache(bundle, game_cache_root)
            nav_path = chosen.nav_path
            bundle.registration["map_source"] = "flat_cache"
            runtime.log(
                f"平面图 A + 缓存 B：{chosen.prefix}，图层 {sorted(nav_world.layers)}，"
                f"多边形 {nav_world.polygon_count}，尺度 {bundle.meters_per_pixel:.6f} m/px。"
            )
        except (OSError, ValueError) as exc:
            runtime.log(f"缓存 B 附加失败，继续使用平面图 A：{exc}")
    planet_name = str(bundle.registration.get("planet_name") or "home")
    return run_flat_map_import(
        runtime, store=store, detector=detector, bundle=bundle, planet_name=planet_name,
        resolution_px=resolution_px, export_diagnostic=export_diagnostic,
        refresh_approach=refresh_approach, save_artifacts=save_artifacts, result_cls=result_cls,
        nav_world=nav_world, nav_path=nav_path,
    )


from maapetit.agent.navigation.bundle_stitcher import largest_valid_rect as _largest_valid_rect


def _repair_black_holes(img: np.ndarray) -> tuple[np.ndarray, int]:
    """用最近有效像素填补未覆盖黑块；大洞比 inpaint 更不容易糊成色带。"""
    maxc = img.max(axis=2)
    raw = maxc <= 6
    if not np.any(raw):
        return img, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    if n > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 24
    holes = keep[labels]
    if not np.any(holes):
        return img, 0
    out = img.copy()
    valid_ys, valid_xs = np.nonzero(~holes)
    if valid_ys.size > 0:
        _dist, vlabels = cv2.distanceTransformWithLabels(
            holes.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        nearest_idx = np.clip(vlabels[holes] - 1, 0, valid_ys.size - 1)
        out[holes] = img[valid_ys[nearest_idx], valid_xs[nearest_idx]]
    else:
        out = cv2.inpaint(out, (holes.astype(np.uint8) * 255), 7, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(out, (0, 0), 1.2)
    out[holes] = soft[holes]
    return out, int(np.count_nonzero(holes))


def rectify_flat_pano(pano_cache: Any, log: Callable[[str], None] | None = None) -> bool:
    """把自动扫出的 M 图按 16×16 区块网格矫正；无网格时保留原图继续。"""
    from maapetit.agent.navigation.flat_map import detect_chunk_grid, rectify_to_square_chunks
    img = getattr(pano_cache, "pano_bgr", None)
    if img is None or img.size == 0:
        return False
    # 自动扫描可能因拖拽方向误差拼出超大画布；先限边，避免 4 亿像素图把识别拖死。
    max_dim = 4096
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        pano_cache._set_pano_images(img)
        if log is not None:
            log(f"自动平面扫描画布过大（{w}×{h}），已缩放到 {img.shape[1]}×{img.shape[0]} 后继续。")
    # 先裁掉扫描未覆盖的外围黑边，再做网格检测；否则黑边会被当成有效内容参与拼接。
    valid = img.max(axis=2) > 6
    rect = _largest_valid_rect(valid)
    if rect is not None:
        x, y, rw, rh = rect
        if rw >= 32 and rh >= 32 and (rw * rh) < (w * h):
            img = np.ascontiguousarray(img[y : y + rh, x : x + rw])
            pano_cache._set_pano_images(img)
            if log is not None:
                log(f"已裁掉外围未覆盖黑边：{w}×{h} → {rw}×{rh}。")
    grid = detect_chunk_grid(img)
    if grid is None:
        repaired, n_holes = _repair_black_holes(img)
        if n_holes:
            pano_cache._set_pano_images(repaired)
            if log is not None:
                log(f"未检测到区块网格，已用最近有效像素填补 {n_holes} 个黑块像素。")
        meta = dict(getattr(pano_cache, "meta", {}) or {})
        meta.update({"canvas_w": int(repaired.shape[1]), "canvas_h": int(repaired.shape[0]),
                     "east_x": float(repaired.shape[1]), "west_x": 0.0,
                     "south_y": float(repaired.shape[0]), "north_y": 0.0})
        pano_cache.meta = meta
        return False
    # 整岛世界栅格是 13×9 个 chunk；超过这个量级说明扫到了重复/错误网格，
    # 继续按它矫正会得到几万像素的假画布，直接拒绝并保留已限边的拼接图。
    if grid.chunks_x > 20 or grid.chunks_y > 16:
        if log is not None:
            log(f"网格异常（{grid.chunks_x}×{grid.chunks_y} chunk），跳过矫正。")
        return False
    cell_px = max(8, min(32, max_dim // max(grid.cells_x, grid.cells_y)))
    rectified, _valid = rectify_to_square_chunks(img, grid, cell_px=cell_px)
    rectified, n_holes = _repair_black_holes(rectified)
    if n_holes and log is not None:
        log(f"已填补 {n_holes} 个黑块像素。")
    pano_cache._set_pano_images(rectified)
    meta = dict(getattr(pano_cache, "meta", {}) or {})
    meta.update({
        "chunk_grid": grid.to_dict(), "flat_rectified": True,
        "unwarp": None, "meters_per_pixel": 0.6 / max(cell_px, 1),
        "east_x": float(rectified.shape[1]), "west_x": 0.0,
        "north_y": 0.0, "south_y": float(rectified.shape[0]),
    })
    pano_cache.meta = meta
    return True


__all__ = [
    "attach_terrain", "attach_terrain_from_meta", "filter_buildings_by_nav_world",
    "rectify_flat_pano", "resolve_flat_map_dir", "run_flat_map_import", "try_flat_map_source",
]

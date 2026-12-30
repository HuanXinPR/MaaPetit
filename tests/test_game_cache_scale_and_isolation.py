"""回归测试（第4轮项5、6）：多账号目录一致性、纯缓存默认落盘世界尺度、真实停止信号穿透与含空格路径脱敏。"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from maapetit.agent.action._island_flat import run_flat_map_import
from maapetit.agent.action.island_map import _refresh_approach_points, _save_island_artifacts
from maapetit.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
from maapetit.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment, stamp_barriers_onto_grid
from maapetit.agent.navigation.coordinates import IslandCoordinateMapper, resolve_world_cell_px
from maapetit.agent.navigation.flat_map import ChunkGrid, FlatMapBundle
from maapetit.agent.navigation.game_cache import BtidLayerMask, GameCacheWorld, MapKey, NavGrid, WorldGrid
from maapetit.agent.navigation.game_cache_map import (
    account_cache_tag,
    attach_game_cache,
    build_cache_bundle,
    check_existing_cache_account,
    make_cache_island_id,
    redact_sensitive_path_text,
    resolve_active_cache_uid,
)
from maapetit.agent.navigation.island_cache import IslandCacheStore
from maapetit.agent.navigation.map_objects import MapObjectResult
from maapetit.agent.navigation.models import GameWindowClosed
from maapetit.agent.stats_accounts import detect_account_key
from maapetit.agent.task_control import TaskStopped


def _make_fake_cache_world(wg: WorldGrid | None = None) -> GameCacheWorld:
    grid = wg if wg is not None else WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    gh, gw = grid.height, grid.width
    open_mask = np.zeros((gh, gw), dtype=bool)
    open_mask[4 : gh - 4, 4 : gw - 4] = True
    heights = np.full((gh, gw), np.nan, dtype=np.float32)
    heights[open_mask] = 0.0
    cov = np.zeros((gh, gw), dtype=np.float32)
    cov[open_mask] = 1.0
    return GameCacheWorld(
        grid=grid,
        key=MapKey(2, 10000040),
        uid="",
        polygons=(),
        nav=NavGrid(height=heights, coverage=cov, flags=open_mask.astype(np.uint16)),
        layers={"OpenArea": BtidLayerMask(name="OpenArea", cells=(), mask=open_mask)},
    )


def _touch_uid_cache_dir(root: Path, uid: str, prefix: str = "2_10000040") -> Path:
    nav_d = root / "Navmesh" / f"Uid_{uid}"
    btid_d = root / "BlockTerrainInfo" / f"Uid_{uid}"
    nav_d.mkdir(parents=True, exist_ok=True)
    btid_d.mkdir(parents=True, exist_ok=True)
    (nav_d / f"navmesh_{prefix}_0.nav").write_bytes(b"NVDB")
    (btid_d / f"{prefix}_OpenArea.bin").write_bytes(b"BTID")
    return nav_d


def test_existing_cache_of_account_a_rejected_when_only_account_b_exists_and_uid_unknown(tmp_path: Path) -> None:
    """活跃 UID 未识别时，本地岛屿缓存属账号 A 但游戏目录仅剩账号 B，必须拦截为 account_cache_mismatch。"""
    game_root = tmp_path / "game_cache"
    _touch_uid_cache_dir(game_root, "200000002")
    tag_a = account_cache_tag("100000001")
    meta_a = {
        "island_id": make_cache_island_id("2_10000040", "100000001"),
        "account_tag": tag_a,
        "map_source": "game_cache",
        "game_cache": {"root": str(game_root), "uid": "100000001", "account_tag": tag_a},
    }
    verdict = check_existing_cache_account(
        meta_a,
        island_id=meta_a["island_id"],
        active_uid="",
        cache_root=game_root,
    )
    assert verdict == "account_cache_mismatch"


def test_stale_account_a_flat_bundle_attaching_account_b_cache_never_reuses_old_dir(tmp_path: Path) -> None:
    """带旧账号 A island_id 的导入文件附加新账号 B 缓存时，不得复用旧账号 A 目录。"""
    store = IslandCacheStore(tmp_path / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    world = _make_fake_cache_world(wg)
    xs = tuple(float(i * 16 * 16) for i in range(3))
    ys = tuple(float(i * 16 * 16) for i in range(3))
    cgrid = ChunkGrid(xs, ys, 256.0, 256.0, 16)
    img = np.full((32 * 16, 32 * 16, 3), (95, 145, 95), dtype=np.uint8)

    id_a = make_cache_island_id("2_10000040", "100000001")
    tag_a = account_cache_tag("100000001")
    tag_b = account_cache_tag("200000002")

    # 先为账号 A 落盘一份缓存并写入独立校准
    bundle_a = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"island_id": id_a, "account_tag": tag_a, "map_source": "flat_cache"},
    )
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
    det = SimpleNamespace(detect=lambda *a, **kw: MapObjectResult())
    res_a = run_flat_map_import(
        rt,
        store=store,
        detector=det,
        bundle=bundle_a,
        planet_name="home",
        resolution_px=6,
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=world,
    )
    assert res_a.succeeded and res_a.island_id == id_a
    store.save_calibration(id_a, {"self_player_name": "AccountAOnly"})

    # 现在有一份残留了旧账号 A island_id 的 FlatMapBundle，经 attach_game_cache 附加账号 B 缓存
    stale_bundle = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"island_id": id_a, "account_tag": tag_a},
    )
    fake_set_b = SimpleNamespace(
        root=tmp_path / "game_b",
        uid="200000002",
        scene=2,
        map_id=10000040,
        prefix="2_10000040",
        nav_path=None,
        to_world_grid=lambda **_: world,
    )
    with patch("maapetit.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set_b):
        attached_b, got_world_b, _ = attach_game_cache(stale_bundle, tmp_path / "game_b", uid="200000002")

    assert "island_id" not in attached_b.registration
    assert attached_b.registration["account_tag"] == tag_b
    res_b = run_flat_map_import(
        rt,
        store=store,
        detector=det,
        bundle=attached_b,
        planet_name="home",
        resolution_px=6,
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=got_world_b,
    )
    assert res_b.succeeded
    assert res_b.island_id != id_a
    assert tag_b in res_b.island_id
    # 账号 A 的校准文件绝未被覆盖
    assert store.load_calibration(id_a).get("self_player_name") == "AccountAOnly"


def test_default_game_cache_save_reload_world_roundtrip_and_minimap_goto_planning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归（项5）：默认参数（cell_px=16, resolution_px=6）纯缓存落盘→重载→世界坐标往返、障壁写入与寻路尺度严格一致。"""
    import maapetit.agent.action.minimap_goto as mg_mod

    store = IslandCacheStore(tmp_path / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    world = _make_fake_cache_world(wg)
    fake_set = SimpleNamespace(
        root=tmp_path / "game_cache",
        uid="300000003",
        scene=2,
        map_id=10000040,
        prefix="2_10000040",
        nav_path=None,
        to_world_grid=lambda **_: world,
    )
    # 1. 默认 cell_px=16 建纯缓存 bundle，并以默认 resolution_px=6 落盘
    with patch("maapetit.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set):
        bundle, built_world, _ = build_cache_bundle(tmp_path / "game_cache", uid="300000003")
    assert bundle.image.shape[:2] == (32 * 16, 32 * 16)
    assert bundle.meters_per_pixel == pytest.approx(0.6 / 16.0, rel=1e-6)

    rt_imp = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
    imp = run_flat_map_import(
        rt_imp,
        store=store,
        detector=SimpleNamespace(detect=lambda *a, **kw: MapObjectResult()),
        bundle=bundle,
        planet_name="home",
        resolution_px=6,  # 默认导航栅格分辨率 6 px，与 16 px 世界格解耦
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=built_world,
    )
    assert imp.succeeded
    cid = imp.island_id

    # 2. 重载检查：meta/mapper 必须解析出 16.0 px/世界格（绝非 6.0 px/导航格）
    meta = store.load_meta(cid) or {}
    grid = store.load_grid(cid)
    assert grid is not None and grid.resolution_px == 6
    assert resolve_world_cell_px(meta, world_grid=wg, grid=grid, pano_size=(512, 512)) == pytest.approx(16.0, abs=1e-4)

    mapper = IslandCoordinateMapper.from_island_cache(store, cid)
    assert mapper.cell_px == pytest.approx(16.0, abs=1e-4)
    wx_in, wz_in = mapper.cell_to_world_xy(10.5, 12.5)
    px_map, py_map = mapper.cell_to_pano(10.5, 12.5)
    assert (px_map, py_map) == pytest.approx((10.5 * 16.0, 12.5 * 16.0), abs=1e-3)
    cu_back, cv_back = mapper.pano_to_cell(px_map, py_map)
    wx_back, wz_back = mapper.cell_to_world_xy(cu_back, cv_back)
    assert math.hypot(wx_back - wx_in, wz_back - wz_in) < 1e-4

    # 3. 动态空气墙写入 6 px 导航栅格时，须按比例精准封堵对应世界米制位置（而非错打到 2.67× 偏位）
    mid_wx, mid_wz = mapper.cell_to_world_xy(16.0, 16.0)
    bar = DynamicBarrierSegment(
        center_xz=(mid_wx, mid_wz),
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=0.8,
        thickness_m=0.6,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    stamped = stamp_barriers_onto_grid(grid, wg, [bar], margin_m=0.1)
    mid_nc, mid_nr = grid.world_to_cell(16.0 * 16.0, 16.0 * 16.0)
    assert not np.isfinite(stamped.cost[mid_nr, mid_nc])

    # 4. 重载后直接用 target_world_xz 调用 run_minimap_goto，验证下发弦长严格按 16 px/格 物理距离计算（4 格 = 2.4 m，而非 6.4 m）
    start_px = mapper.cell_to_pano(10.0, 16.0)
    goal_wx, goal_wz = mapper.cell_to_world_xy(14.0, 16.0)  # 东移恰好 4 格 = 2.4 m
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    seen_distances_m: list[float] = []

    def _rec_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        seen_distances_m.append(float(distance_m))
        return _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.95, elapsed_s=0.3, motion_verified=True
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _rec_chord)
    clock_t = [0.0]
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt_nav = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )
    drv = SimpleNamespace(
        adapter=SimpleNamespace(bindings={"jump": "space"}),
        sprint_controller=SimpleNamespace(is_active=lambda _f: False),
        move=lambda *a, **kw: None,
        turn=lambda *a, **kw: None,
        set_sprint=lambda *a, **kw: None,
        release_all=lambda: None,
    )
    res = run_minimap_goto(
        rt_nav,
        island_id=cid,
        target_world_xz=(goal_wx, goal_wz),
        standby_sec=0.0,
        cache_root=store.root,
        account_uid="300000003",
        motion_driver=drv,
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert seen_distances_m
    total_cmd_m = sum(seen_distances_m)
    assert 2.0 <= total_cmd_m <= 2.8, f"expected ~2.4m chord total (16px/cell), got {total_cmd_m:.2f}m"


@pytest.mark.parametrize("exc_cls", [TaskStopped, GameWindowClosed])
def test_runtime_control_flow_exceptions_propagate_through_real_detect_account_key(
    exc_cls: type[BaseException],
) -> None:
    """回归（项6）：不 mock detect_account_key，直接从 Runtime capture/ocr 注入停止异常，须原样向上穿透。"""
    class _StopOnCaptureRt:
        stopped = False

        def capture(self) -> np.ndarray:
            raise exc_cls("capture interrupted")

        def ocr(self, *, roi, frame=None):
            del roi, frame
            return ()

    with pytest.raises(exc_cls):
        detect_account_key(_StopOnCaptureRt())  # type: ignore[arg-type]
    with pytest.raises(exc_cls):
        resolve_active_cache_uid(_StopOnCaptureRt())

    class _StopOnOcrRt:
        stopped = False

        def capture(self) -> np.ndarray:
            return np.full((720, 1280, 3), 80, dtype=np.uint8)

        def ocr(self, *, roi, frame=None):
            del roi, frame
            raise exc_cls("ocr interrupted")

    with pytest.raises(exc_cls):
        detect_account_key(_StopOnOcrRt())  # type: ignore[arg-type]
    with pytest.raises(exc_cls):
        resolve_active_cache_uid(_StopOnOcrRt())


def test_redact_sensitive_path_text_masks_spaced_and_quoted_paths() -> None:
    """回归（项6）：含空格用户名、带引号异常文本与 POSIX/Windows 路径必须完整脱敏且不泄露 UID。"""
    samples = [
        r"FileNotFoundError: [Errno 2] No such file or directory: 'C:\Users\John Doe\AppData\LocalLow\MiHoYo\Uid_99887766\nav.bytes'",
        r'Failed reading "C:\Users\Jane Smith\My Game Files\Uid_11223344\scene 2.btid" right now',
        r"游戏缓存 B 读取失败：C:\Users\John Doe\AppData\LocalLow\Uid_99887766（权限不足）",
        r"Read error on /Users/John Doe/Library/Application Support/Uid_55667788/world.nav: denied",
    ]
    for raw in samples:
        out = redact_sensitive_path_text(raw)
        assert "John Doe" not in out
        assert "Jane Smith" not in out
        assert "AppData" not in out
        assert "Application Support" not in out
        assert "99887766" not in out
        assert "11223344" not in out
        assert "55667788" not in out
        assert "<path>/" in out

    p_out = redact_sensitive_path_text(Path(r"C:\Users\John Doe\AppData\Uid_77889900\island.nav"))
    assert p_out == "<path>/island.nav"

"""离线验证 P5 原型：Sim(2) 位姿图平差、方位等距投影与 `tools/rebuild_metric_pano.py`。"""
from __future__ import annotations

import contextlib
from pathlib import Path
import io
import json
import math
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from maapetit.agent.navigation._panorama_sim2 import (  # noqa: E402
    PanoChart,
    Sim2Measurement,
    ae_pixel_to_pano,
    ae_to_world,
    bundle_adjust_sim2,
    decompose_sim2,
    detect_tile_overlaps,
    pano_to_ae_pixel,
    project_sim2,
    refine_tile_sim2,
    resample_pano_to_ae,
    sim2_matrix,
    world_to_ae,
)
import rebuild_metric_pano as rebuild_cli  # noqa: E402

import os
CACHE = Path(os.environ.get("MAAPETIT_BENCH_ISLAND_CACHE", "__nonexistent_island_cache__"))


def _truth_grid(seed: int = 11, rows: int = 3, cols: int = 3,
                tile_w: float = 200.0, tile_h: float = 200.0, step: float = 120.0):
    """造 3x3 已知 Sim(2)：瓦片 0 为恒等（根 gauge 与真值一致）。"""
    rng = np.random.default_rng(seed)
    truth: dict[int, np.ndarray] = {}
    for r in range(rows):
        for c in range(cols):
            n = r * cols + c
            theta = 0.0 if n == 0 else math.radians(float(rng.uniform(-1.2, 1.2)))
            scale = 1.0 if n == 0 else 1.0 + float(rng.uniform(-0.02, 0.02))
            center = np.array([tile_w * 0.5 + c * step, tile_h * 0.5 + r * step])
            rot = np.array([[math.cos(theta), -math.sin(theta)],
                            [math.sin(theta), math.cos(theta)]], dtype=np.float64)
            t = center - scale * rot @ np.array([tile_w * 0.5, tile_h * 0.5])
            truth[n] = sim2_matrix(theta, scale, float(t[0]), float(t[1]))
    return truth, rng, tile_w, tile_h, step


def _noisy_measurements(truth: dict[int, np.ndarray], rng: np.random.Generator,
                        rot_noise_deg: float = 0.08, scale_noise: float = 0.0015,
                        trans_noise_px: float = 0.3):
    measurements = []
    for r in range(3):
        for c in range(3):
            i = r * 3 + c
            for dr, dc in ((0, 1), (1, 0), (1, 1)):
                rr, cc = r + dr, c + dc
                if rr >= 3 or cc >= 3:
                    continue
                j = rr * 3 + cc
                rel = np.linalg.inv(truth[j]) @ truth[i]
                theta, scale, tx, ty = decompose_sim2(rel)
                theta += math.radians(float(rng.normal(0.0, rot_noise_deg)))
                scale *= math.exp(float(rng.normal(0.0, scale_noise)))
                tx += float(rng.normal(0.0, trans_noise_px))
                ty += float(rng.normal(0.0, trans_noise_px))
                measurements.append(Sim2Measurement(i, j, theta, math.log(scale), tx, ty, 1.0))
    return measurements


def _initial_grid(truth: dict[int, np.ndarray], rng: np.random.Generator, trans_noise_px: float = 1.0):
    init = {}
    for n, mat in truth.items():
        _, _, tx, ty = decompose_sim2(mat)
        jx = 0.0 if n == 0 else float(rng.normal(0.0, trans_noise_px))
        jy = 0.0 if n == 0 else float(rng.normal(0.0, trans_noise_px))
        init[n] = sim2_matrix(0.0, 1.0, tx + jx, ty + jy)
    return init


def _errors_vs_truth(est: dict[int, np.ndarray], truth: dict[int, np.ndarray], step: float):
    worst_t = worst_s = worst_r = 0.0
    for n, mat in truth.items():
        theta, scale, tx, ty = decompose_sim2(mat)
        theta2, scale2, tx2, ty2 = decompose_sim2(est[n])
        worst_t = max(worst_t, math.hypot(tx2 - tx, ty2 - ty) / step)
        worst_s = max(worst_s, abs(scale2 / scale - 1.0))
        worst_r = max(worst_r, abs(theta2 - theta))
    return worst_t, worst_s, math.degrees(worst_r)


def _expect_similarity(test: unittest.TestCase, mat: np.ndarray) -> None:
    a = np.asarray(mat, dtype=np.float64)[:2, :2]
    test.assertGreater(float(np.linalg.det(a)), 0.0)
    sv = np.linalg.svd(a, compute_uv=False)
    test.assertLess(abs(float(sv[0] - sv[1])), 1e-9)


class Sim2SyntheticTests(unittest.TestCase):
    def test_recovers_known_sim2_from_noisy_relative_measurements(self) -> None:
        truth, rng, tw, th, step = _truth_grid()
        measurements = _noisy_measurements(truth, rng)
        init = _initial_grid(truth, rng)
        res = bundle_adjust_sim2(init, measurements, root=0, max_iterations=60)
        self.assertTrue(res.converged)
        self.assertGreater(res.iterations, 1)
        self.assertLess(res.rms_px, 1.0)
        worst_t, worst_s, worst_r = _errors_vs_truth(res.transforms, truth, step)
        self.assertLess(worst_t, 0.01, f"translation err {worst_t:.4%}")
        self.assertLess(worst_s, 0.01, f"scale err {worst_s:.4%}")
        self.assertLess(worst_r, 0.5, f"rotation err {worst_r:.4f} deg")
        self.assertTrue(np.allclose(res.transforms[0], init[0]))
        for mat in res.transforms.values():
            _expect_similarity(self, mat)
        self.assertEqual(len(res.transforms), 9)
        self.assertEqual(res.edge_count, len(measurements))

    def test_mean_scale_gauge_and_huber_outlier(self) -> None:
        truth, rng, tw, th, step = _truth_grid(seed=21)
        measurements = _noisy_measurements(truth, rng)
        # 插入一条 80px 的粗差观测：Huber 应把它压到近似零权，不拖垮其余图。
        measurements.append(Sim2Measurement(0, 8, 0.02, 0.01, 80.0, -60.0, 1.0))
        init = _initial_grid(truth, rng)
        res = bundle_adjust_sim2(init, measurements, root=0, gauge="mean", max_iterations=80)
        self.assertTrue(res.converged)
        mean_log_s = float(np.mean([p[1] for p in res.params.values()]))
        self.assertLess(abs(mean_log_s), 1e-6, "mean gauge must zero mean(log s)")
        worst_t, worst_s, _ = _errors_vs_truth(res.transforms, truth, step)
        self.assertLess(worst_t, 0.015)
        self.assertLess(worst_s, 0.015)
        # 根瓦片的旋转/平移仍被固定，只有尺度参与 mean gauge。
        self.assertTrue(np.allclose(res.transforms[0][:2, 2], init[0][:2, 2]))
        self.assertAlmostEqual(math.degrees(decompose_sim2(res.transforms[0])[0]), 0.0, places=6)
        self.assertGreater(res.rms_px, 1.0, "outlier should remain visible before Huber stats")

    def test_project_and_refine_keep_similarity_and_root(self) -> None:
        truth, _, tw, th, step = _truth_grid(seed=3)
        a = np.asarray(truth[1], dtype=np.float64).copy()
        a[:2, :2] = np.array([[1.02, 0.012], [0.02, 0.985]])
        proj = project_sim2(a)
        _expect_similarity(self, proj)
        self.assertGreater(float(proj[0, 0]), 0.0)
        overlaps = detect_tile_overlaps(truth, tw, th)
        self.assertGreaterEqual(len(overlaps), 12)
        self.assertLessEqual(len(overlaps), 36)
        for ov in overlaps:
            self.assertLessEqual(ov.area_px, tw * th + 1e-6)
            self.assertTrue(0.0 <= ov.center_i[0] <= tw and 0.0 <= ov.center_i[1] <= th)
            self.assertTrue(0.0 <= ov.center_j[0] <= tw and 0.0 <= ov.center_j[1] <= th)
        res = refine_tile_sim2(truth, tile_w=tw, tile_h=th, overlaps=overlaps, root=0)
        self.assertLess(res.rms_px, 1e-6)
        self.assertTrue(np.allclose(res.transforms[0], truth[0]))
        worst_t, worst_s, worst_r = _errors_vs_truth(res.transforms, truth, step)
        self.assertLess(worst_t, 1e-6)
        self.assertLess(worst_s, 1e-6)
        self.assertLess(worst_r, 1e-6)
        for mat in res.transforms.values():
            _expect_similarity(self, mat)


class AzimuthalEquidistantTests(unittest.TestCase):
    def test_world_ae_roundtrip_is_exact(self) -> None:
        center_lat, center_lon = -49.0, 12.0
        for lat in (-89.0, -60.0, -20.0, 0.0, 25.0, 70.0, 89.0):
            for lon in (-179.0, -120.0, -30.0, 0.0, 77.0, 179.0):
                x, y = world_to_ae(lat, lon, center_lat_deg=center_lat,
                                   center_lon_deg=center_lon, radius_px=3450.0)
                lat2, lon2 = ae_to_world(x, y, center_lat_deg=center_lat,
                                         center_lon_deg=center_lon, radius_px=3450.0)
                self.assertLess(abs(lat2 - lat), 1e-9)
                self.assertLess(abs(((lon2 - lon + 180.0) % 360.0) - 180.0), 1e-9)
        # 岛内随机点的像素级往返误差远小于 1e-6 px。
        rng = np.random.default_rng(5)
        lat = rng.uniform(-62.0, -35.0, size=200)
        lon = rng.uniform(-8.0, 31.0, size=200)
        x, y = world_to_ae(lat, lon, center_lat_deg=center_lat, center_lon_deg=center_lon, radius_px=3450.0)
        lat2, lon2 = ae_to_world(x, y, center_lat_deg=center_lat, center_lon_deg=center_lon, radius_px=3450.0)
        self.assertLess(float(np.max(np.abs(lat2 - lat))), 1e-9)
        self.assertLess(float(np.max(np.abs(((lon2 - lon + 180.0) % 360.0) - 180.0))), 1e-9)

    def test_tangential_scale_error_below_3_5_percent_at_25_deg(self) -> None:
        center_lat, center_lon, radius = -49.0, 12.0, 3450.0
        sigma = math.radians(25.0)
        p0 = math.radians(center_lat)
        worst = 0.0
        for bearing_deg in range(0, 360, 45):
            b = math.radians(bearing_deg)
            lat = math.degrees(math.asin(math.sin(p0) * math.cos(sigma) +
                                         math.cos(p0) * math.sin(sigma) * math.cos(b)))
            lon = center_lon + math.degrees(math.atan2(
                math.sin(b) * math.sin(sigma) * math.cos(p0),
                math.cos(sigma) - math.sin(p0) * math.sin(math.radians(lat))))
            eps = 1e-4
            x0, y0 = world_to_ae(lat, lon, center_lat_deg=center_lat,
                                 center_lon_deg=center_lon, radius_px=radius)
            xe, ye = world_to_ae(lat, lon + eps, center_lat_deg=center_lat,
                                 center_lon_deg=center_lon, radius_px=radius)
            xn, yn = world_to_ae(lat + eps, lon, center_lat_deg=center_lat,
                                 center_lon_deg=center_lon, radius_px=radius)
            # 物理东向步长 = R cosφ Δlon，北向步长 = R Δlat（R 取 1 只影响共同尺度）。
            px_e = math.hypot(xe - x0, ye - y0) / (math.cos(math.radians(lat)) * math.radians(eps))
            px_n = math.hypot(xn - x0, yn - y0) / math.radians(eps)
            ratio = px_e / px_n
            worst = max(worst, ratio, 1.0 / ratio)
        self.assertLess(worst, 1.035, f"EW/NS anisotropy {worst:.6f}")
        self.assertGreater(worst, 1.02, "AE should still be tangentially stretched at 25 deg")

    def test_pano_chart_and_ae_pixel_roundtrip(self) -> None:
        pano = np.zeros((320, 420, 3), dtype=np.uint8)
        pano[:] = (30, 90, 150)
        pano[:, :, 0] = np.linspace(0, 255, 420, dtype=np.uint8)[None, :]
        meta = {
            "canvas_w": 420, "canvas_h": 320, "tile_w": 140, "tile_h": 100,
            "walkable_bounds": [40, 30, 380, 290], "viewport_roi": [90, 72, 1120, 398],
            "unwarp": {"model": "spherical_pinhole_v2", "R_px": 3450.0, "phi0_deg": -40.0,
                       "h_rel": 0.3, "cam_pitch_deg": 22.0, "cx": 640.0, "cy": 360.0,
                       "y_stretch": 1.345},
        }
        chart = PanoChart.from_meta(meta)
        lon, lat = chart.pano_to_lonlat(200.0, 150.0)
        x, y = chart.lonlat_to_pano(lon, lat)
        self.assertLess(math.hypot(x - 200.0, y - 150.0), 1e-9)
        img, info = resample_pano_to_ae(pano, meta, max_side=600)
        self.assertEqual(img.dtype, np.uint8)
        self.assertEqual(img.shape[2], 3)
        self.assertGreaterEqual(min(img.shape[:2]), 64)
        self.assertLessEqual(max(img.shape[:2]), 600)
        self.assertGreater(float(np.count_nonzero(img)), 0)
        self.assertAlmostEqual(info.center_pixel_pano[0], 210.0, places=6)
        self.assertAlmostEqual(info.center_pixel_pano[1], 160.0, places=6)
        for px, py in ((0.0, 0.0), (419.0, 0.0), (0.0, 319.0), (419.0, 319.0), (210.0, 160.0)):
            col, row = pano_to_ae_pixel(px, py, info)
            x2, y2 = ae_pixel_to_pano(col, row, info)
            self.assertLess(math.hypot(x2 - px, y2 - py), 1e-6)
        # 序列化后的 meta 仍能近似反查（1e-3 px 级，足够离线工具消费）。
        data = json.loads(json.dumps(info.to_dict(), ensure_ascii=False))
        col, row = pano_to_ae_pixel(210.0, 160.0, data)
        x2, y2 = ae_pixel_to_pano(col, row, data)
        self.assertLess(math.hypot(x2 - 210.0, y2 - 160.0), 1e-3)


class RebuildMetricPanoCliTests(unittest.TestCase):
    def test_cli_on_author_cache_and_no_overwrite(self) -> None:
        if not CACHE.is_dir() or not (CACHE / "pano_rect.png").is_file():
            self.skipTest(f"author cache missing: {CACHE}")
        src_pano = (CACHE / "pano_rect.png").read_bytes()
        src_meta = (CACHE / "pano_meta.json").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = rebuild_cli.main(["--cache", str(CACHE), "--out-dir", tmp,
                                       "--max-side", "1200", "--quiet"])
            self.assertEqual(rc, 0)
            img_path, meta_path = out_dir / "pano_metric.png", out_dir / "pano_metric_meta.json"
            self.assertTrue(img_path.is_file())
            self.assertTrue(meta_path.is_file())
            img = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            h, w = img.shape[:2]
            self.assertGreaterEqual(min(h, w), 64)
            self.assertLessEqual(max(h, w), 1200)
            self.assertGreater(float(img.std()), 1.0)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "p5_metric_pano_ae_sim2")
            self.assertEqual(meta["tiles"]["count"], len(meta["tiles"]["sim2"]))
            self.assertGreaterEqual(meta["tiles"]["count"], 9)
            self.assertGreaterEqual(meta["tiles"]["sim2_stats"]["rms_px"], 0.0)
            self.assertLessEqual(meta["ae_metric_summary"]["anisotropy_max"], 1.035)
            self.assertGreaterEqual(meta["j_grid_summary"]["grid_w"], 2)
            self.assertLess(float(meta["projection"]["roundtrip_max_err_px"]), 1e-3)
            self.assertGreater(meta["projection"]["pano_size"][0], 0)
            self.assertEqual(meta["projection"]["pano_size"], meta["source"]["pano_size"])
            self.assertGreaterEqual(len(meta["assumptions"]), 3)
            # 原始 pano/meta 逐字节未变。
            self.assertEqual((CACHE / "pano_rect.png").read_bytes(), src_pano)
            self.assertEqual((CACHE / "pano_meta.json").read_bytes(), src_meta)
            # 无 --force 时拒绝覆盖已有派生输出。
            with contextlib.redirect_stderr(io.StringIO()):
                rc2 = rebuild_cli.main(["--cache", str(CACHE), "--out-dir", tmp,
                                       "--max-side", "600", "--quiet"])
            self.assertEqual(rc2, 1)
            # 显式把输出名指向原始缓存文件时必须拒绝。
            with self.assertRaises(ValueError):
                rebuild_cli.run_rebuild(CACHE, out_dir=tmp, out_pano_name="pano_rect.png", force=True)


if __name__ == "__main__":
    unittest.main()

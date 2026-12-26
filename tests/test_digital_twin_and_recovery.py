"""高保真离线单测：256 步时间回溯数字孪生、16 块去偏置光流、零相机偏航碰撞分类与防误封分层恢复。"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from maapetit.agent.navigation.ground_flow import GroundFlowEstimator
from maapetit.agent.navigation.digital_twin import (
    MotionEvent,
    MotionEventKind,
    NavigationDigitalTwin,
    TwinPositionFix,
)
from maapetit.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D, PoseFusionTracker
from maapetit.agent.navigation.recovery_policy import (
    CollisionAssessment,
    CollisionClassifier,
    CollisionClassifierOptions,
    CollisionState,
    Contact,
    GroundFlowObservation,
    GroundFlowOptions,
    MeasuredProgress,
    RecoveryActionKind,
    RecoveryPolicy,
    RecoveryPolicyOptions,
    SessionObstacleOverlay,
)
from maapetit.agent.navigation.time_cost_planner import (
    BlockScope,
    CellId,
    EdgeKind,
    GridLink,
    GridPoint,
    GridSpec,
    KeyMask,
    MapKey,
    MapMetadata,
    MotionPhase,
    MotionProfile,
    NavCell,
    NavTopology,
    Region,
    Surface,
    TwinFrame,
    TwinState,
    build_nav_topology,
)


def _make_flat_topology(
    width: int = 24,
    height: int = 24,
    *,
    map_id: str = "twin-map",
    links: list[GridLink] | None = None,
    extra_cells: list[NavCell] | None = None,
) -> NavTopology:
    spec = GridSpec(width=width, height=height, meters_per_cell=0.6, level_meters=0.6, north_yaw_deg=0.0)
    meta = MapMetadata(MapKey(map_id, "init"), spec, supports_map_ui=True, supports_rescue=True)
    extra_ids = {c.id for c in (extra_cells or [])}
    cells = [
        NavCell(CellId(c, r, 0), 0.0, Region.OPEN_AREA, Surface.CLEAR)
        for r in range(height)
        for c in range(width)
        if CellId(c, r, 0) not in extra_ids
    ]
    if extra_cells:
        cells.extend(extra_cells)
    return build_nav_topology(meta, cells, links or [], compute_clearance="auto")


def _make_textured_frame(height: int, width: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 230, size=(height, width, 3), dtype=np.uint8)
    return cv2.GaussianBlur(base, (3, 3), 0.8)


class DigitalTwinAndRecoveryTests(unittest.TestCase):
    def test_pure_algorithm_modules_do_not_import_cv2_or_ctypes(self) -> None:
        """digital_twin 与 recovery_policy 必须保持纯算法边界，严禁引入 cv2 / ctypes / win32。"""
        code = (
            "import sys; "
            "import maapetit.agent.navigation.digital_twin; "
            "import maapetit.agent.navigation.recovery_policy; "
            "bad = [k for k in ('cv2', 'ctypes', 'win32api') if k in sys.modules]; "
            "assert not bad, f'forbidden imports loaded: {bad}'; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_digital_twin_validation_bounded_window_and_atomic_replay(self) -> None:
        topo = _make_flat_topology(30, 30)
        profile = MotionProfile()
        init_state = TwinState(col=15.0, row=20.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=0.0)
        twin = NavigationDigitalTwin(topo, profile, TwinFrame(seq=0, mono_ms=1000, state=init_state), capacity=256)

        # 非连续 seq / 倒退 mono_ms / 错误 overlay_version 均拒绝且不污染当前态
        with self.assertRaises(ValueError):
            twin.apply(MotionEvent(seq=2, mono_ms=1010, kind=MotionEventKind.TICK))
        with self.assertRaises(ValueError):
            twin.apply(MotionEvent(seq=1, mono_ms=999, kind=MotionEventKind.TICK))
        with self.assertRaises(ValueError):
            twin.apply(MotionEvent(seq=1, mono_ms=1010, kind=MotionEventKind.TICK, overlay_version=99))
        self.assertEqual(twin.current.seq, 0)

        # 两段连续向北行走：t=1000..2000ms 与 t=2050..3050ms
        twin.apply(MotionEvent(seq=1, mono_ms=1000, kind=MotionEventKind.DOWN, keys=KeyMask.W))
        f_mid = twin.apply(MotionEvent(seq=2, mono_ms=2000, kind=MotionEventKind.UP, keys=KeyMask.W))
        twin.apply(MotionEvent(seq=3, mono_ms=2050, kind=MotionEventKind.DOWN, keys=KeyMask.W))
        f_end = twin.apply(MotionEvent(seq=4, mono_ms=3050, kind=MotionEventKind.UP, keys=KeyMask.W))
        seg2_drow = f_end.state.row - f_mid.state.row
        self.assertLess(seg2_drow, -4.0)  # 向北 (-row) 推进约 4.6 格

        # 收到滞后 captured_ms=2000 的位置锚定（实际当时在 col=16.0, row=17.0），回溯并原子重放 seq=3,4 后缀
        fix = TwinPositionFix(
            map_key=topo.metadata.key,
            point=GridPoint(16.0, 17.0),
            layer=0,
            elevation_m=0.0,
            body_yaw_deg=0.0,
            error_cells=0.2,
            score=0.98,
            captured_ms=2000,
            evidence_id="lag-fix-1",
        )
        replayed = twin.correct(fix)
        self.assertEqual(replayed.mono_ms, 3050)
        self.assertAlmostEqual(replayed.state.col, 16.0, places=9)
        self.assertAlmostEqual(replayed.state.row, 17.0 + seg2_drow, places=9)
        self.assertEqual(twin.history_len, 2)  # 仅保留 cut 之后的 seq=3,4

        # 行进中途插值回溯（captured_ms=2550 位于 2050..3050 正中）
        half_fix = TwinPositionFix(
            map_key=topo.metadata.key,
            point=GridPoint(16.0, 15.0),
            layer=0,
            elevation_m=0.0,
            body_yaw_deg=0.0,
            error_cells=0.1,
            score=0.99,
            captured_ms=2550,
            evidence_id="mid-leg-fix",
        )
        replayed_half = twin.correct(half_fix)
        # 2550..3050 持续 0.5s 稳态满速向北位移 0.5 * 2.9924 / 0.6 格
        self.assertAlmostEqual(replayed_half.state.row, 15.0 - 0.5 * profile.walk_mps / 0.6, places=9)

        # 构造有界容量 256 校验：再推 270 条 Tick，窗口上限精确截断为 256
        seq = twin.current.seq
        ts = twin.current.mono_ms
        for _ in range(270):
            seq += 1
            ts += 10
            twin.apply(MotionEvent(seq=seq, mono_ms=ts, kind=MotionEventKind.TICK))
        self.assertEqual(twin.history_len, 256)
        # 落在窗口之前的陈旧 fix 必须被拒绝
        with self.assertRaises(ValueError):
            twin.correct(
                TwinPositionFix(
                    topo.metadata.key,
                    GridPoint(16.0, 12.0),
                    0,
                    0.0,
                    0.0,
                    0.2,
                    0.9,
                    captured_ms=2000,
                    evidence_id="too-old",
                )
            )

    def test_digital_twin_atomic_rollback_on_invalid_suffix(self) -> None:
        """若后缀重放中任一事件非法，correct 必须整笔回滚、丝毫不污染当前态。"""
        topo = _make_flat_topology(20, 20)
        profile = MotionProfile()
        init = TwinFrame(seq=0, mono_ms=0, state=TwinState(col=10.0, row=10.0, layer=0, elevation_m=0.0))
        twin = NavigationDigitalTwin(topo, profile, init)

        # 在 t=100 停顿，随后 t=200..1150 发生一次跳跃并着陆在 (10, 9, 0)
        twin.apply(MotionEvent(seq=1, mono_ms=100, kind=MotionEventKind.TICK))
        twin.apply(MotionEvent(seq=2, mono_ms=200, kind=MotionEventKind.DOWN, keys=KeyMask.W))
        twin.apply(MotionEvent(seq=3, mono_ms=250, kind=MotionEventKind.JUMP_SEEN, forward_m=0.6))
        twin.apply(MotionEvent(seq=4, mono_ms=1200, kind=MotionEventKind.LANDED, landing=CellId(10, 9, 0)))
        before_frame = twin.current
        before_baseline = twin.baseline
        before_len = twin.history_len

        # 回溯至 t=100 把位置拉远至 (2.0, 2.0)，导致后缀 LANDED(10, 9, 0) 超过落点容差并抛出异常
        bad_fix = TwinPositionFix(
            map_key=topo.metadata.key,
            point=GridPoint(2.0, 2.0),
            layer=0,
            elevation_m=0.0,
            body_yaw_deg=0.0,
            error_cells=0.1,
            score=0.95,
            captured_ms=100,
            evidence_id="contradicting-fix",
        )
        with self.assertRaises(ValueError):
            twin.correct(bad_fix)

        # 验证 100% 原子回滚：当前态、基线和历史长度完全不变
        self.assertEqual(twin.current, before_frame)
        self.assertEqual(twin.baseline, before_baseline)
        self.assertEqual(twin.history_len, before_len)

    def test_digital_twin_waterline_compresses_perpendicular_drift_only(self) -> None:
        topo = _make_flat_topology(12, 12)
        init = TwinFrame(
            seq=0,
            mono_ms=0,
            state=TwinState(col=6.0, row=6.0, layer=0, elevation_m=0.0, estimated_drift_cells=2.0),
        )
        twin = NavigationDigitalTwin(topo, MotionProfile(), init)

        # 观测东向岸线法向 (normal_x=+1, normal_y=0 -> 90°)：压缩东西向漂移为 0，保留南北切向 2/sqrt(2)
        after_east = twin.observe_waterline(1.0, 0.0)
        expected_along = 2.0 / math.sqrt(2.0)
        self.assertAlmostEqual(after_east.state.shore_normal_deg or -1.0, 90.0, places=6)
        self.assertAlmostEqual(after_east.state.along_shore_cells, expected_along, places=9)
        self.assertAlmostEqual(after_east.state.drift_along(90.0), 0.0, places=9)
        self.assertAlmostEqual(after_east.state.drift_along(270.0), 0.0, places=9)
        self.assertAlmostEqual(after_east.state.drift_along(0.0), expected_along, places=9)
        self.assertAlmostEqual(after_east.state.drift_along(180.0), expected_along, places=9)

        # 再观测正交北向法向 (0, -1 -> 0°)：切向漂移进一步压缩为 0
        after_corner = twin.observe_waterline(0.0, -1.0)
        self.assertAlmostEqual(after_corner.state.estimated_drift_cells, 0.0, places=9)

    def test_pose_fusion_tracker_digital_twin_lag_replay_and_waterline(self) -> None:
        self.assertIs(PoseFusionTracker, PoseEstimator2D)
        topo = _make_flat_topology(30, 30)
        t_now = [10.0]
        init_frame = TwinFrame(
            seq=0,
            mono_ms=0,
            state=TwinState(col=15.0, row=20.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=0.0, estimated_drift_cells=1.5),
        )
        twin = NavigationDigitalTwin(topo, MotionProfile(), init_frame)
        tracker = PoseFusionTracker(
            x=150.0,
            y=200.0,
            yaw_deg=0.0,
            config=PoseConfig(tile_px=10.0, v_walk_px_s=50.0, sigma_xy_init=2.0),
            clock_fn=lambda: t_now[0],
            yaw_known=True,
            digital_twin=twin,
            twin_px_per_cell=10.0,
        )

        # 第 1 秒向北走（t=10->11s），第 2 秒继续向北走（t=11->12s）
        tracker.predict_motion(1.0, move_forward=1.0)
        t_now[0] = 11.0
        tracker.predict_motion(1.0, move_forward=1.0)
        t_now[0] = 12.0

        # 滞后 1 秒的 M 图锚点（captured_at=11.0 测得当时在 (160, 160) 即格 (16, 16)）
        est = tracker.apply_map_anchor(160.0, 160.0, 0.0, captured_at=11.0, error_cells=0.2)
        # 经过原子重放 11->12s 向北行走后，当前 y 应显著小于 160（约 160 - 46.3 = 113.7），不会倒退回 160！
        self.assertAlmostEqual(est.x, 160.0, places=4)
        self.assertLess(est.y, 125.0)
        self.assertGreater(est.y, 100.0)

        # 水线压缩应更新 sigma_xy 而不报错
        tracker.sigma_xy = 12.0
        tracker.observe_waterline(1.0, 0.0)
        self.assertLess(tracker.sigma_xy, 12.0)

    def test_lagged_anchor_does_not_corrupt_online_speed_calibration_and_syncs_yaw_and_clock(self) -> None:
        """滞后锚定不得拿旧时刻坐标污染在线 v_walk_px_s；动作后记账时钟与挂载相机偏航须对齐。"""
        topo = _make_flat_topology(30, 30)
        t_now = [10.0]
        # 1) 验证 attach_digital_twin 自动同步相机偏航避免双通道分叉
        twin_east = NavigationDigitalTwin(
            topo,
            MotionProfile(),
            TwinFrame(
                seq=0,
                mono_ms=0,
                state=TwinState(
                    col=10.0,
                    row=10.0,
                    layer=0,
                    elevation_m=0.0,
                    camera_yaw_deg=90.0,
                    body_yaw_deg=90.0,
                    camera_offset_from_north_deg=90.0,
                ),
            ),
        )
        est_sync = PoseFusionTracker(x=100.0, y=100.0, yaw_deg=0.0, clock_fn=lambda: t_now[0], digital_twin=twin_east)
        self.assertAlmostEqual(est_sync.yaw_deg, 90.0, places=6)
        self.assertTrue(est_sync.yaw_known)

        # 2) 验证“动作执行完后时钟推进再记账”模式 + 滞后锚定零污染在线速度标定
        t_now[0] = 10.0
        twin = NavigationDigitalTwin(
            topo,
            MotionProfile(),
            TwinFrame(
                seq=0,
                mono_ms=0,
                state=TwinState(col=15.0, row=22.0, layer=0, elevation_m=0.0, camera_yaw_deg=0.0, body_yaw_deg=0.0),
            ),
        )
        init_v = 50.0
        tracker = PoseFusionTracker(
            x=150.0,
            y=220.0,
            yaw_deg=0.0,
            config=PoseConfig(tile_px=10.0, v_walk_px_s=init_v, sigma_xy_init=2.0),
            clock_fn=lambda: t_now[0],
            yaw_known=True,
            digital_twin=twin,
            twin_px_per_cell=10.0,
        )
        # 建立基线锚点，激活在线速度标定路径
        tracker.apply_map_anchor(150.0, 220.0, 0.0, allow_online_cal=False, now_sec=10.0)

        # 动作完成后时钟已到 11.0s 再记账 dt=1.0 -> twin 应精确落在 1000ms（而非跳到 2000ms）
        t_now[0] = 11.0
        tracker.predict_motion(1.0, move_forward=1.0)
        self.assertEqual(twin.current.mono_ms, 1000)
        t_now[0] = 12.0
        tracker.predict_motion(1.0, move_forward=1.0)
        self.assertEqual(twin.current.mono_ms, 2000)

        # 在 t=12.0 收到滞后 1 秒（captured_at=11.0）的真实锚点并开启 allow_online_cal=True
        est = tracker.apply_map_anchor(150.0, 170.0, 0.0, allow_online_cal=True, captured_at=11.0, error_cells=0.15)
        self.assertAlmostEqual(tracker.config.v_walk_px_s, init_v, places=9)
        self.assertAlmostEqual(tracker.field.sy, 1.0, places=9)
        self.assertFalse(tracker.last_online_cal_updated)
        self.assertFalse(tracker.last_speed_cal_updated)
        # 位置被重放到 12.0s 当前时刻（y ≈ 170 - 46.3 = 123.7），不会停留在 170
        self.assertLess(est.y, 130.0)
        self.assertGreater(est.y, 115.0)

    def test_overlay_persistence_handles_corrupt_utf8_json_and_mkdir_oserror(self) -> None:
        """持久化文件出现非法 UTF-8、损坏 JSON 或父目录创建 OSError 时必须安全降级不抛异常。"""
        topo = _make_flat_topology(12, 12, map_id="corrupt-map")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) 非法 UTF-8 字节（versioned=True & False 两条加载分支均须捕获 UnicodeDecodeError）
            bad_utf8 = root / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x80\x81")
            ov1 = SessionObstacleOverlay(topo, persistence_path=bad_utf8, versioned=True)
            self.assertEqual(ov1.snapshot(1000).blocked, frozenset())
            ov2 = SessionObstacleOverlay(topo, persistence_path=bad_utf8, versioned=False)
            self.assertEqual(ov2.snapshot(1000).blocked, frozenset())

            # 2) 非法 JSON
            bad_json = root / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            ov3 = SessionObstacleOverlay(topo, persistence_path=bad_json, versioned=True)
            self.assertEqual(ov3.snapshot(1000).blocked, frozenset())
            ov4 = SessionObstacleOverlay(topo, persistence_path=bad_json, versioned=False)
            self.assertEqual(ov4.snapshot(1000).blocked, frozenset())

            # 3) 父路径为普通文件，触发 mkdir OSError：写盘须在 try 内安全告警回退而不崩溃，且日志不得泄露父路径
            blocker = root / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            unwritable = blocker / "sub" / "obs.json"
            ov5 = SessionObstacleOverlay(topo, persistence_path=unwritable, confirmation_count=2)
            c = CellId(3, 3, 0)
            ov5.record(Contact(c, 0, BlockScope.SESSION, 500_000, "e1"), frozenset(), now_ms=1000)
            with self.assertLogs("maapetit.agent.navigation.recovery_policy", level="WARNING") as cm:
                snap = ov5.record(Contact(c, 0, BlockScope.SESSION, 500_000, "e2"), frozenset(), now_ms=1100)
            self.assertIn(c, snap.blocked)
            joined_logs = "\n".join(cm.output)
            self.assertNotIn(str(root), joined_logs)
            self.assertNotIn("not_a_dir", joined_logs)

    def test_overlay_deduplicates_and_bounds_entries_and_unknown_timeout_fails(self) -> None:
        """验证覆盖层按 (hit, scope) 去重、有界淘汰及 UNKNOWN 超最大重试次返回 FAIL。"""
        topo = _make_flat_topology(16, 16, map_id="bounded-map")
        with tempfile.TemporaryDirectory() as td:
            persist = Path(td) / "bounded.json"
            overlay = SessionObstacleOverlay(topo, persistence_path=persist, confirmation_count=2, max_entries=3)

            # 同 (hit, SWEEP) 反复记录 10 次应去重为 1 条，并保留最大 soft_seconds 与最长 TTL
            c0 = CellId(2, 2, 0)
            for i in range(10):
                overlay.record(
                    Contact(c0, 0, BlockScope.SWEEP, 20_000 + i * 1000, f"sw-{i}", soft_seconds=18.0 if i == 0 else 10.0),
                    frozenset(),
                    now_ms=1000 + i,
                )
            self.assertEqual(overlay.active_entry_count, 1)
            snap_sw = overlay.snapshot(28_500)
            self.assertAlmostEqual(snap_sw.risk_seconds.get(c0, 0.0), 18.0, places=6)

            # 同 (hit, SESSION) 记录 2 次：活跃表仍去重只增 1 条，且独立确认计次达 2 触发持久化
            c1 = CellId(4, 4, 0)
            overlay.record(Contact(c1, 0, BlockScope.SESSION, 50_000, "s1"), frozenset(), now_ms=2000)
            overlay.record(Contact(c1, 0, BlockScope.SESSION, 60_000, "s2"), frozenset(), now_ms=2100)
            self.assertEqual(overlay.active_entry_count, 2)
            self.assertIn(c1, SessionObstacleOverlay(topo, persistence_path=persist).snapshot(3000).blocked)

            # 超出 max_entries=3 时淘汰最早过期的条目（c0 到期 29000 最早，优先被淘汰）
            overlay.record(Contact(CellId(5, 5, 0), 0, BlockScope.SWEEP, 80_000, "s3", soft_seconds=12.0), frozenset(), now_ms=2200)
            overlay.record(Contact(CellId(6, 6, 0), 0, BlockScope.SWEEP, 90_000, "s4", soft_seconds=12.0), frozenset(), now_ms=2300)
            self.assertEqual(overlay.active_entry_count, 3)
            snap_bounded = overlay.snapshot(2400)
            self.assertNotIn(c0, snap_bounded.risk_seconds)
            self.assertIn(CellId(6, 6, 0), snap_bounded.risk_seconds)

        # UNKNOWN 超 max_unknown_retries 返回 FAIL，且全程不写障碍、camera_yaw_delta_deg == 0.0
        policy = RecoveryPolicy(RecoveryPolicyOptions(max_unknown_retries=3))
        frame = TwinFrame(seq=1, mono_ms=1000, state=TwinState(col=5.0, row=5.0, layer=0, elevation_m=0.0))
        unk = CollisionAssessment(CollisionState.UNKNOWN, 0.0, 0.0, 0.0, None, 0, 0, 0, 1, "Unknown:LowTexture")
        v_before = overlay.version
        for i in range(3):
            dec = policy.decide(topo, overlay, frame, unk, CellId(5, 4, 0), [CellId(5, 6, 0)], "sig", now_ms=3000 + i)
            self.assertEqual(dec.action, RecoveryActionKind.RETRY_CAPTURE_OR_STOP)
            self.assertFalse(dec.overlay_updated)
            self.assertEqual(dec.camera_yaw_delta_deg, 0.0)
        dec_fail = policy.decide(topo, overlay, frame, unk, CellId(5, 4, 0), [CellId(5, 6, 0)], "sig", now_ms=3010)
        self.assertEqual(dec_fail.action, RecoveryActionKind.FAIL)
        self.assertFalse(dec_fail.overlay_updated)
        self.assertEqual(dec_fail.camera_yaw_delta_deg, 0.0)
        self.assertEqual(overlay.version, v_before)

    def test_ground_flow_estimator_eliminates_odd_dft_half_pixel_bias(self) -> None:
        # 1) 单块实测：验证裸 cv2.phaseCorrelate 在奇数最优 DFT 轴上确有 +0.5px 偏置，而封装输出精确 0.0
        patch_odd = _make_textured_frame(75, 75, seed=11)[:, :, 0]
        self.assertEqual(cv2.getOptimalDFTSize(75) % 2, 1)
        hann = cv2.createHanningWindow((75, 75), cv2.CV_32F)
        (raw_x, raw_y), _ = cv2.phaseCorrelate(patch_odd.astype(np.float32), patch_odd.astype(np.float32), hann)
        self.assertAlmostEqual(float(raw_x), 0.5, places=4)
        self.assertAlmostEqual(float(raw_y), 0.5, places=4)
        ux, uy, resp = GroundFlowEstimator.phase_correlate_unbiased(patch_odd, patch_odd)
        self.assertAlmostEqual(ux, 0.0, places=6)
        self.assertAlmostEqual(uy, 0.0, places=6)
        self.assertGreater(resp, 0.9)

        # 2) 整帧 16 块在会裁出奇数最优 DFT 轴的尺寸（675x882 -> 每块宽 75, 高 75，均为奇数 DFT=75！）上零位移必须精确为 0
        frame = _make_textured_frame(882, 675, seed=19)
        est = GroundFlowEstimator(GroundFlowOptions(meters_per_norm_unit=10.0))
        obs_still = est.estimate(frame, frame, dt_seconds=0.1, planned_world_bearing_deg=0.0)
        self.assertTrue(obs_still.is_known)
        self.assertEqual(obs_still.valid_blocks, 16)
        self.assertAlmostEqual(obs_still.bg_dx_norm, 0.0, places=6)
        self.assertAlmostEqual(obs_still.bg_dy_norm, 0.0, places=6)
        self.assertAlmostEqual(obs_still.forward_norm_per_sec, 0.0, places=6)
        self.assertAlmostEqual(obs_still.lateral_norm_per_sec, 0.0, places=6)

        # 3) 背景向下平移 +6px 对应角色向北（0°）前进，前向速度应为正、侧向近零
        shifted = np.roll(frame, shift=6, axis=0)
        obs_fwd = est.estimate(frame, shifted, dt_seconds=0.1, planned_world_bearing_deg=0.0, camera_yaw_deg=0.0)
        self.assertTrue(obs_fwd.is_known)
        self.assertGreater(obs_fwd.forward_norm_per_sec, 0.05)
        self.assertLess(abs(obs_fwd.lateral_norm_per_sec), 0.01)
        self.assertIsNotNone(obs_fwd.forward_mps)

        # 4) 纯色低纹理帧（std < 6.0）必须返回 Unknown("LowTexture")
        blank = np.full((720, 1280, 3), 180, dtype=np.uint8)
        obs_low = est.estimate(blank, blank, dt_seconds=0.1, planned_world_bearing_deg=0.0)
        self.assertFalse(obs_low.is_known)
        self.assertEqual(obs_low.reason, "LowTexture")

    def test_collision_classifier_thresholds_and_zero_camera_yaw_invariant(self) -> None:
        def _obs(fwd: float, lat: float = 0.0, dt: float = 0.1) -> GroundFlowObservation:
            return GroundFlowObservation(True, False, 0.0, 0.0, fwd, lat, None, None, 12, 16, 10.0, dt, "Ok")

        # 1) 默认 0.40s 启动宽限 & 内陆 0.26s 启动宽限
        clf = CollisionClassifier()
        a_grace = clf.observe(_obs(0.0), elapsed_moving_seconds=0.35)
        self.assertEqual(a_grace.state, CollisionState.UNKNOWN)
        self.assertEqual(a_grace.camera_yaw_delta_deg, 0.0)

        clf_inland = CollisionClassifier(CollisionClassifierOptions.inland())
        self.assertAlmostEqual(clf_inland.options.startup_grace_seconds, 0.26, places=6)
        self.assertEqual(clf_inland.observe(_obs(0.0), elapsed_moving_seconds=0.20).state, CollisionState.UNKNOWN)
        self.assertNotEqual(clf_inland.observe(_obs(0.10), elapsed_moving_seconds=0.30).state, CollisionState.UNKNOWN)

        # 2) 建立巡航峰值后，低前向比 (<0.20) 连 4 帧 -> WallStop，连 8 帧 -> Stuck
        a_free = clf.observe(_obs(0.10), elapsed_moving_seconds=0.50)
        self.assertEqual(a_free.state, CollisionState.FREE)
        self.assertEqual(a_free.camera_yaw_delta_deg, 0.0)
        states: list[CollisionState] = []
        for i in range(1, 9):
            res = clf.observe(_obs(0.005, 0.0), elapsed_moving_seconds=0.50 + i * 0.1)
            self.assertEqual(res.camera_yaw_delta_deg, 0.0)
            states.append(res.state)
        self.assertEqual(states[2], CollisionState.FREE)
        self.assertEqual(states[3], CollisionState.WALL_STOP)
        self.assertEqual(states[6], CollisionState.WALL_STOP)
        self.assertEqual(states[7], CollisionState.STUCK)

        # 3) 一致侧滑连续 3 帧 -> Slide，累计 >= 0.09 -> Stuck
        clf.reset()
        clf.observe(_obs(0.10), elapsed_moving_seconds=0.50)
        slide_states: list[CollisionState] = []
        for i in range(1, 6):
            res = clf.observe(_obs(0.002, 0.025, dt=1.0), elapsed_moving_seconds=0.50 + i * 0.1)
            self.assertEqual(res.camera_yaw_delta_deg, 0.0)
            slide_states.append(res.state)
        self.assertEqual(slide_states[2], CollisionState.SLIDE)  # 累计 0.075 < 0.09, 连 3 帧 -> Slide
        self.assertEqual(slide_states[3], CollisionState.STUCK)  # 累计 0.100 >= 0.09 -> Stuck

    def test_recovery_recalibrate_yaw_soft_hard_no_inflation_and_stair_immunity(self) -> None:
        # 构造含楼梯 (10,10,0) -> (10,9,0) 及台阶边 (15,10,0)->(16,10,1) 的拓扑
        spec = GridSpec(width=20, height=20, meters_per_cell=0.6, level_meters=0.6, north_yaw_deg=0.0)
        meta = MapMetadata(MapKey("rec-map", "init"), spec, supports_map_ui=True, supports_rescue=True)
        cells: list[NavCell] = []
        for r in range(20):
            for c in range(20):
                if c >= 16:
                    cells.append(NavCell(CellId(c, r, 1), 0.6, Region.OPEN_AREA, Surface.CLEAR, clearance_m=1.2))
                else:
                    cells.append(NavCell(CellId(c, r, 0), 0.0, Region.OPEN_AREA, Surface.CLEAR, clearance_m=1.2))
        links = [
            GridLink(CellId(10, 10, 0), CellId(10, 9, 0), EdgeKind.STAIR, "stair-1"),
            GridLink(CellId(15, 10, 0), CellId(16, 10, 1), EdgeKind.STEP, "step-1"),
        ]
        topo = build_nav_topology(meta, cells, links, compute_clearance=False)

        with tempfile.TemporaryDirectory() as td:
            persist_file = Path(td) / "learned_obstacles.json"
            overlay = SessionObstacleOverlay(topo, persistence_path=persist_file, confirmation_count=2)
            policy = RecoveryPolicy()
            wall_assess = CollisionAssessment(CollisionState.WALL_STOP, 0.05, 0.0, 0.0, None, 12, 4, 0, 0, "wall")
            frame = TwinFrame(seq=1, mono_ms=1000, state=TwinState(col=5.0, row=5.0, layer=0, elevation_m=0.0))

            # 1) 先定后判防幻影墙：实测走过 4.0 格且偏角 40° -> RecalibrateYaw，绝不写障碍
            dec_yaw = policy.decide(
                topo,
                overlay,
                frame,
                wall_assess,
                suspected_obstacle=CellId(5, 4, 0),
                verified_recent_cells=[CellId(5, 6, 0)],
                plan_signature="sig-a",
                now_ms=1000,
                measured_progress=MeasuredProgress(
                    planned_bearing_deg=0.0,
                    measured_d_col=4.0 * math.sin(math.radians(40.0)),
                    measured_d_row=-4.0 * math.cos(math.radians(40.0)),
                ),
            )
            self.assertEqual(dec_yaw.action, RecoveryActionKind.RECALIBRATE_YAW)
            self.assertFalse(dec_yaw.overlay_updated)
            self.assertEqual(dec_yaw.camera_yaw_delta_deg, 0.0)
            self.assertEqual(overlay.snapshot(1000).version, 0)

            # 2) 软→硬两级升级 + 玩家 1 格内强制 radius=0 禁 3×3 膨胀
            adj_hit = CellId(5, 4, 0)  # 紧邻玩家 (5,5,0)
            dec1 = policy.decide(topo, overlay, frame, wall_assess, adj_hit, [CellId(5, 6, 0)], "sig-1", now_ms=2000)
            self.assertTrue(dec1.overlay_updated)
            self.assertEqual(dec1.camera_yaw_delta_deg, 0.0)
            snap1 = overlay.snapshot(2000)
            self.assertNotIn(adj_hit, snap1.blocked)
            self.assertAlmostEqual(snap1.risk_seconds.get(adj_hit, 0.0), 18.0, places=6)
            # TTL=120s 后软障碍自动过期
            self.assertEqual(overlay.snapshot(2000 + 120_000).risk_seconds, {})

            # 第二次碰同一邻格升级为硬阻断（TTL=300s），因距玩家 <=1 格强制 radius=0，绝不膨胀污染 (4,4)/(6,4)
            dec2 = policy.decide(topo, overlay, frame, wall_assess, adj_hit, [CellId(5, 6, 0)], "sig-2", now_ms=3000)
            self.assertTrue(dec2.overlay_updated)
            snap2 = overlay.snapshot(3000)
            self.assertEqual(snap2.blocked, frozenset({adj_hit}))
            self.assertNotIn(CellId(4, 4, 0), snap2.blocked)
            self.assertNotIn(CellId(6, 4, 0), snap2.blocked)

            # 单接触点最多绕行 2 次 -> 第 3 次升级 UNSTUCK
            dec3 = policy.decide(topo, overlay, frame, wall_assess, adj_hit, [CellId(5, 6, 0)], "sig-3", now_ms=4000)
            self.assertEqual(dec3.action, RecoveryActionKind.UNSTUCK)
            self.assertEqual(dec3.camera_yaw_delta_deg, 0.0)

            # 58s 冷却门控验证
            policy.record_unstuck_completed(4000)
            dec_cool = policy.escalate_no_path(topo, overlay, now_ms=4000 + 57_999)
            self.assertEqual(dec_cool.action, RecoveryActionKind.FAIL)
            dec_ready = policy.escalate_no_path(topo, overlay, now_ms=4000 + 58_000)
            self.assertEqual(dec_ready.action, RecoveryActionKind.UNSTUCK)

            # 3) 远离玩家 (>=2 格) 宽阔处二次确认硬阻断允许 3×3 膨胀，但持久化只落单格中心！
            far_hit = CellId(2, 2, 0)
            policy.begin_new_leg()
            overlay.record(Contact(far_hit, 1, BlockScope.SESSION, 900_000, "far-1"), frozenset(), now_ms=5000)
            overlay.record(Contact(far_hit, 1, BlockScope.SESSION, 900_000, "far-2"), frozenset(), now_ms=5100)
            snap_far = overlay.snapshot(5100)
            self.assertGreater(len(snap_far.blocked), 1)  # 内存中 3x3 膨胀生效

            # 4) 楼梯口 3×3 永久免疫：直击楼梯口或在其旁 3×3 膨胀均绝不污染楼梯保护区
            stair_core = CellId(10, 10, 0)
            stair_adj = CellId(11, 10, 0)
            overlay.record(Contact(stair_core, 1, BlockScope.SESSION, 900_000, "stair-hit"), frozenset(), now_ms=5200)
            overlay.record(Contact(stair_adj, 1, BlockScope.SWEEP, 900_000, "stair-soft", soft_seconds=18.0), frozenset(), now_ms=5200)
            overlay.record(Contact(CellId(12, 10, 0), 1, BlockScope.SESSION, 900_000, "near-stair-inflate"), frozenset(), now_ms=5200)
            snap_stair = overlay.snapshot(5200)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for end in (CellId(10, 10, 0), CellId(10, 9, 0)):
                        protected = CellId(end.col + dx, end.row + dy, end.layer)
                        self.assertNotIn(protected, snap_stair.blocked)
                        self.assertNotIn(protected, snap_stair.risk_seconds)

            # 5) BlockStep 永久拉黑无提示阶跃边 + 原子落盘无 .tmp 残留 + revision 匹配重载
            step_edge = [e for e in topo.edges_from(CellId(15, 10, 0)) if e.kind == EdgeKind.STEP][0]
            overlay.block_step(step_edge)
            self.assertEqual([p for p in Path(td).iterdir() if p.suffix == ".tmp"], [])

            reloaded = SessionObstacleOverlay(topo, persistence_path=persist_file, confirmation_count=2)
            snap_reload = reloaded.snapshot(6000)
            # 仅单格中心 far_hit 被持久化（绝不持久化 3x3 膨胀圈），且拉黑的 step 边完整恢复
            self.assertEqual(snap_reload.blocked, frozenset({far_hit}))
            self.assertIn((step_edge.src, step_edge.dst), snap_reload.blocked_steps)

            # 不同 revision 拓扑加载同一持久化文件时必须安全忽略（不跨版本误污染）
            other_topo = _make_flat_topology(20, 20, map_id="rec-map")
            self.assertNotEqual(other_topo.revision, topo.revision)
            reloaded_other = SessionObstacleOverlay(other_topo, persistence_path=persist_file)
            self.assertEqual(reloaded_other.snapshot(6000).blocked, frozenset())

            # 6) 单航段恢复上限 5 次验证
            policy_leg = RecoveryPolicy(RecoveryPolicyOptions(max_detours_per_contact=2, max_recoveries_per_leg=5))
            for idx in range(5):
                d = policy_leg.decide(
                    topo,
                    overlay,
                    frame,
                    wall_assess,
                    CellId(1 + idx, 15, 0),
                    [CellId(5, 6, 0)],
                    f"leg-{idx}",
                    now_ms=10_000 + idx * 10,
                )
                self.assertNotEqual(d.action, RecoveryActionKind.UNSTUCK)
            d6 = policy_leg.decide(
                topo,
                overlay,
                frame,
                wall_assess,
                CellId(7, 15, 0),
                [CellId(5, 6, 0)],
                "leg-6",
                now_ms=10_100,
            )
            self.assertEqual(d6.action, RecoveryActionKind.UNSTUCK)
            self.assertEqual(d6.leg_recoveries, 5)


if __name__ == "__main__":
    unittest.main()

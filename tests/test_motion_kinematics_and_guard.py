"""精简生产运动学模块（`motion_kinematics.py`）边界与核心算法回归测试。"""
from __future__ import annotations

import math
import subprocess
import sys

import pytest

from maapetit.agent.navigation.motion_kinematics import (
    ContinuousVectorModulator,
    DeadReckoningKinematics,
    MotionProfile,
    TravelMode,
    wrap_180,
    wrap_360,
)


def test_motion_kinematics_stays_pure_stdlib() -> None:
    """`motion_kinematics` 必须保持零 cv2 / numpy / ctypes / win32 依赖。"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import maapetit.agent.navigation.motion_kinematics; "
                "bad = [m for m in ('cv2', 'numpy', 'ctypes', 'win32api', 'win32gui') if m in sys.modules]; "
                "assert not bad, f'unexpected heavy imports: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_angle_wrapping_and_profile_validation() -> None:
    assert wrap_360(360.0) == 0.0
    assert wrap_360(-90.0) == 270.0
    assert wrap_180(270.0) == -90.0
    assert wrap_180(180.0) == 180.0
    with pytest.raises(ValueError):
        wrap_360(float("nan"))

    profile = MotionProfile()
    profile.validate()
    single = profile.step_execution_timing(count=1, up=True)
    double_up = profile.step_execution_timing(count=2, up=True)
    double_down = profile.step_execution_timing(count=2, up=False)
    assert single.inter_step_delay_seconds == 0.0
    assert double_up.inter_step_delay_seconds > 0.0
    assert double_up.inter_step_delay_seconds > double_down.inter_step_delay_seconds
    assert single.expected_jump_meters == pytest.approx(profile.step_root_motion_m)

    with pytest.raises(ValueError):
        MotionProfile(walk_mps=0.0).validate()
    with pytest.raises(ValueError):
        MotionProfile(step_post_space_hold_seconds=2.0).validate()


def test_dead_reckoning_kinematics_double_compensation_and_inversion() -> None:
    # 1. 去双重补偿：连续态不叠加死区与转向损失；预脉冲态不叠加转向损失但保留起步死区
    hold_cold = DeadReckoningKinematics.compute_hold_ms(3.0, TravelMode.WALK, turn_from_prev_deg=90.0)
    hold_pulsed = DeadReckoningKinematics.compute_hold_ms(
        3.0, TravelMode.WALK, turn_from_prev_deg=90.0, pre_turn_pulsed=True,
    )
    hold_cont = DeadReckoningKinematics.compute_hold_ms(
        3.0, TravelMode.WALK, turn_from_prev_deg=90.0, continuous=True,
    )
    assert hold_cold > hold_pulsed > hold_cont >= 60

    # 2. 斜坡累计位移积分在两端单调、有界且无突跳
    m0 = DeadReckoningKinematics.estimate_held_meters(0.0, hold_cold, 3.0)
    m_mid = DeadReckoningKinematics.estimate_held_meters(hold_cold * 0.5, hold_cold, 3.0)
    m_end = DeadReckoningKinematics.estimate_held_meters(hold_cold, hold_cold, 3.0)
    assert m0 == 0.0
    assert 0.0 < m_mid < 3.0
    assert m_end == pytest.approx(3.0)

    # 3. CN-0.2 连续切弦时长计算与反算互逆
    hold_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
        4.2, speed_mps=2.99, modulator_speed_factor=0.96, turn_angle_deg=90.0, continuous=False,
    )
    est_m = DeadReckoningKinematics.estimate_cn_chord_meters(
        hold_s, speed_mps=2.99, modulator_speed_factor=0.96, turn_angle_deg=90.0, continuous=False,
    )
    assert est_m == pytest.approx(4.2, abs=1e-6)

    # 4. 不确定度与自适应重探预算随走廊净空与修偏状态单调变化
    u_trim = DeadReckoningKinematics.compute_uncertainty_delta_cells(6.0, 0.0, is_bearing_trimmed=True)
    u_untrim = DeadReckoningKinematics.compute_uncertainty_delta_cells(6.0, 90.0, is_bearing_trimmed=False)
    assert u_untrim > u_trim > 0.0
    wide = DeadReckoningKinematics.compute_adaptive_reprobe_budget(3.0, is_bearing_trimmed=True)
    narrow = DeadReckoningKinematics.compute_adaptive_reprobe_budget(1.0, is_bearing_trimmed=False)
    assert wide[0] > narrow[0] and wide[1] > narrow[1]


def test_continuous_vector_modulator_orthogonals_diagonals_and_jitter() -> None:
    # 正交与 45° 对角无需副轴调制
    for ang in (0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0):
        mod = ContinuousVectorModulator(ang)
        assert not mod.is_modulated
        assert mod.effective_speed_factor == pytest.approx(1.0)
        kf, kr = mod.tick(0.040)
        assert math.hypot(kf, kr) >= 0.99

    # 任意斜角保持平均方向准确，并支持 reset 重置赤字
    mod = ContinuousVectorModulator(22.5)
    assert mod.is_modulated
    sf, sr = 0.0, 0.0
    prev_dt: float | None = None
    for i in range(160):
        dt = 0.200 if (i % 10 == 4) else 0.040
        kf, kr = mod.tick(prev_dt)
        norm = math.hypot(kf, kr)
        sf += (kf / norm) * dt
        sr += (kr / norm) * dt
        prev_dt = dt
    bearing = math.degrees(math.atan2(sr, sf))
    assert abs(bearing - 22.5) < 0.7

    mod.reset()
    first = mod.tick(0.040)
    assert math.hypot(first[0], first[1]) >= 0.99

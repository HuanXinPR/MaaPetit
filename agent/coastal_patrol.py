"""Deterministic shared coastal patrol helpers (bridge glide, obstacle bypass, loop closure).

供 `coastal_fishing.py`、`coastal_pickup.py` 与 `river_fishing.py` 共用的纯确定性视觉控制与跨区回海辅助：
- 过桥盲走保持（Bridge Glide）+ 抗入海口 90° 内拐锁 + 掉头防乒乓保护窗口。
- 两阶向内陆平移上桥 / 绕障机动（仅 2 阶绕行均卡死才计入 `true_turnarounds`）。
- 环岛闭环起点 ORB 回访检测与 `patrol_mode`（`single_pass` / `one_way`）交棒判定。
- 内陆 → 海边自动寻路（经「艾莎莎尼」栈桥锚点，绝不按 F 对话）。
- 零随机抖动、零模拟真人伪装。
"""
from __future__ import annotations

from dataclasses import dataclass
import time as wall_time

import numpy as np

from task_control import TaskStopped, task_time

LOST_COAST_THRESHOLD = 14
BRIDGE_GLIDE_S = 3.0
BYPASS_GLIDE_S = 2.4
BYPASS_GLIDE_STAGE2_S = 3.6
BYPASS_GLIDE_LOCK_STAGE1_S = 0.9
BYPASS_GLIDE_LOCK_S = 1.8
GLIDE_RETRIGGER_COOLDOWN_S = 1.8
POST_TURN_GRACE_S = 2.2
INLAND_JUMP_THRESHOLD_PX = 165.0
# 正前方行走走廊（1280×720：x=540..740, y=230..410），深海占比超 0.35 提前结束盲走防下海。
AHEAD_CORRIDOR_X0, AHEAD_CORRIDOR_X1 = 540, 740
AHEAD_CORRIDOR_Y0, AHEAD_CORRIDOR_Y1 = 230, 410
AHEAD_WATER_ABORT_RATIO = 0.35
CLEAN_WALK_RESET_S = 4.5
PROGRESS_ADVANCE_DY_PX = 90.0
BYPASS_ADVANCE_DY_PX = 145.0
PROGRESS_ESCAPE_WALK_S = 6.0
BYPASS_ESCAPE_WALK_S = 14.0
PROGRESS_HARD_STALL_WALK_S = 8.5
PROGRESS_HARD_STALL_MAX_DY_PX = 55.0
BYPASS_MIN_BREAKTHROUGH_DY_PX = 95.0
PING_PONG_MIN_WALK_S = 11.0
PING_PONG_MAP_MAX_WALK_S = 22.0
ORIGIN_REVISIT_MIN_WALK_S = 75.0
ORIGIN_REVISIT_INTERVAL_S = 2.0
ORIGIN_REVISIT_MAX_DY_PX = 95.0
BYPASS_BACK_S = 0.42
BYPASS_BACK_STAGE2_S = 0.55
# Stage-1 增至 1.30s，确保从浪线 165px 可一次平顺越过 ~240px 的艾莎莎尼栈桥坡道端头，避免半途踩上坡道拐入遮阳伞下。
BYPASS_STRAFE_STAGE1_S = 1.30
BYPASS_STRAFE_STAGE2_S = 2.10
JUMP_COOLDOWN_S = 0.55


@dataclass
class CoastalBridgeState:
    """海岸巡逻的过桥保持、防乒乓、两阶绕障与闭环回访状态。"""

    stable_ahead_x: float | None = None
    bridge_glide_until: float = 0.0
    bridge_glide_lock_until: float = 0.0
    glide_cooldown_until: float = 0.0
    post_turn_grace_until: float = 0.0
    lost_coast_ticks: int = 0
    bypass_stage: int = 0
    clean_walk_time: float = 0.0
    origin_feat: object = None
    last_origin_check_walk: float = 0.0
    progress_anchor_feat: object = None
    progress_anchor_walk: float = 0.0
    bypass_anchor_feat: object = None
    cancelled_streak: int = 0
    true_turnarounds: int = 0
    last_turn_walk: float = -999.0
    ping_pong_streak: int = 0
    map_anchor_xy: tuple[float, float] | None = None
    bypass_map_xy: tuple[float, float] | None = None

    def on_turn_around(
        self,
        now: float,
        *,
        walk_time: float | None = None,
        count_as_true: bool = True,
    ) -> None:
        """海岸尽头折返后重置状态并开启 2.2s 防乒乓保护窗口；局部凹湾乒乓脱困可设 `count_as_true=False`。"""
        if count_as_true:
            self.true_turnarounds += 1
        self.lost_coast_ticks = 0
        self.bypass_stage = 0
        self.clean_walk_time = 0.0
        self.stable_ahead_x = None
        self.bridge_glide_until = 0.0
        self.bridge_glide_lock_until = 0.0
        self.glide_cooldown_until = 0.0
        self.progress_anchor_feat = None
        self.progress_anchor_walk = 0.0
        self.bypass_anchor_feat = None
        self.bypass_map_xy = None
        self.cancelled_streak = 0
        if walk_time is not None:
            self.last_turn_walk = float(walk_time)
        self.post_turn_grace_until = now + POST_TURN_GRACE_S

    def record_clean_walk(self, dt_walk: float) -> None:
        """累计连续正常前进纯行走时长，达到 4.5s 后重置绕障阶数。"""
        if dt_walk <= 0.0:
            return
        self.clean_walk_time += dt_walk
        if self.clean_walk_time >= CLEAN_WALK_RESET_S and self.bypass_stage > 0:
            self.bypass_stage = 0


def ahead_corridor_water_ratio(ocean_mask: np.ndarray | None) -> float:
    """计算角色正前方行走走廊（x=540..740, y=230..410）内的深海像素占比。"""
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y0, y1 = min(AHEAD_CORRIDOR_Y0, h), min(AHEAD_CORRIDOR_Y1, h)
    x0, x1 = min(AHEAD_CORRIDOR_X0, w), min(AHEAD_CORRIDOR_X1, w)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[y0:y1, x0:x1] > 0))


def is_inland_ahead_jump(
    ocean_side: str,
    stable_ahead_x: float | None,
    curr_ahead_x: float | None,
    *,
    threshold_px: float = INLAND_JUMP_THRESHOLD_PX,
) -> bool:
    """判断前瞻水线 `ahead_x` 是否相对稳定海岸向内陆单步突跳（入海口 90° 内拐）。"""
    if stable_ahead_x is None or curr_ahead_x is None:
        return False
    # 海在右时内陆在左（ahead_x 骤减）；海在左时内陆在右（ahead_x 骤增）。
    inland_delta = (stable_ahead_x - curr_ahead_x) if ocean_side == "right" else (curr_ahead_x - stable_ahead_x)
    return inland_delta > threshold_px


def evaluate_bridge_glide(
    state: CoastalBridgeState,
    coast,
    ocean_side: str,
    ocean_mask: np.ndarray | None,
    *,
    now: float,
    walking: bool,
) -> str:
    """确定性过桥保持与海岸丢失状态判定：返回 `"normal" | "glide" | "search" | "turn_around"`。"""
    corridor_water = ahead_corridor_water_ratio(ocean_mask)
    coast_lost = coast.ocean_ratio < 0.03 or coast.steer_err_x is None
    inland_jump = (not coast_lost) and is_inland_ahead_jump(ocean_side, state.stable_ahead_x, coast.ahead_x)

    # 1. 已在过桥盲走保持窗口内。
    if now < state.bridge_glide_until:
        if corridor_water > AHEAD_WATER_ABORT_RATIO:
            state.bridge_glide_until = 0.0
            state.bridge_glide_lock_until = 0.0
            state.glide_cooldown_until = now + GLIDE_RETRIGGER_COOLDOWN_S
        elif (
            now >= state.bridge_glide_lock_until
            and (not coast_lost)
            and coast.ocean_ratio >= 0.08
            and coast.ahead_x is not None
            and not inland_jump
        ):
            # 成功跨过桥梁/入海口（且已过绕障锁定期），重新稳定看到同侧海岸。
            state.bridge_glide_until = 0.0
            state.bridge_glide_lock_until = 0.0
            state.glide_cooldown_until = 0.0
            state.lost_coast_ticks = 0
            state.stable_ahead_x = (
                float(coast.ahead_x)
                if state.stable_ahead_x is None
                else (0.72 * state.stable_ahead_x + 0.28 * float(coast.ahead_x))
            )
            return "normal"
        else:
            return "glide"

    # 2. 海岸丢失（桥面遮挡或偏离水线）。
    if coast_lost:
        if now < state.post_turn_grace_until:
            return "search"
        if (
            walking
            and state.stable_ahead_x is not None
            and now >= state.glide_cooldown_until
            and corridor_water <= AHEAD_WATER_ABORT_RATIO
        ):
            state.bridge_glide_until = now + BRIDGE_GLIDE_S
            state.glide_cooldown_until = state.bridge_glide_until + GLIDE_RETRIGGER_COOLDOWN_S
            return "glide"
        state.lost_coast_ticks += 1
        return "turn_around" if state.lost_coast_ticks >= LOST_COAST_THRESHOLD else "search"

    # 3. 遇到入海口 90° 向内陆弯折：锁定直行跨过河口，不急转拐入内陆河道。
    if (
        inland_jump
        and walking
        and now >= state.glide_cooldown_until
        and corridor_water <= AHEAD_WATER_ABORT_RATIO
    ):
        state.bridge_glide_until = now + BRIDGE_GLIDE_S
        state.glide_cooldown_until = state.bridge_glide_until + GLIDE_RETRIGGER_COOLDOWN_S
        return "glide"

    # 4. 正常稳定海岸：仅当 ocean_ratio >= 0.06 时才重置丢海计数（防内陆雪地 2%~3.1% 边缘闪烁清零死锁），并平滑更新 stable_ahead_x。
    if coast.ocean_ratio >= 0.06:
        state.lost_coast_ticks = 0
    if coast.ocean_ratio >= 0.08 and coast.ahead_x is not None:
        if state.stable_ahead_x is None or not inland_jump:
            state.stable_ahead_x = (
                float(coast.ahead_x)
                if state.stable_ahead_x is None
                else (0.72 * state.stable_ahead_x + 0.28 * float(coast.ahead_x))
            )
            state.glide_cooldown_until = 0.0
    return "normal"


def tap_jump_key(adapter, jump_binding) -> None:
    """轻点跳跃键并在 finally 中确保释放，防止按键粘滞。"""
    if jump_binding is None:
        return
    adapter._down(jump_binding)
    try:
        wall_time.sleep(0.05)
    finally:
        adapter._up(jump_binding)


def should_patrol_sprint(
    *,
    walking: bool,
    err_x: float | None,
    ocean_ratio: float,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    pier_seen_streak: int = 0,
    want_pier_bypass: bool = False,
    fast_wall_streak: int = 0,
    near_coast_end: bool = False,
    near_pier: bool = False,
    now: float = 0.0,
    sprint_unlock_at: float = 0.0,
    stall_ticks: int = 0,
    glide_action: str = "normal",
    currently_sprinting: bool = False,
) -> bool:
    """判定海岸巡逻当前帧是否应开启无体力消耗疾跑（含 135/155px 转向滞回）。"""
    if (
        (not walking)
        or has_fish_candidate
        or fish_confirm_streak > 0
        or pier_seen_streak > 0
        or want_pier_bypass
        or fast_wall_streak > 0
        or near_coast_end
        or near_pier
        or now < sprint_unlock_at
        or stall_ticks > 0
        or glide_action == "glide"
        or float(ocean_ratio) < 0.14
    ):
        return False
    if err_x is None:
        return True
    err_limit = 155.0 if currently_sprinting else 135.0
    return abs(float(err_x)) <= err_limit


def ensure_patrol_sprint(
    runtime,
    adapter,
    frame: np.ndarray | None,
    *,
    now: float,
    last_toggle_at: float,
    want_sprint: bool,
    min_interval_s: float = 1.8,
) -> float:
    """按右下角金色冲刺光晕自动切换奔跑/步行（优先键盘绑定或 `VK_LSHIFT`，避开鼠标右键副作用，含 1.8s 节流）。"""
    if runtime.stopped or frame is None or (now - last_toggle_at) < min_interval_s:
        return last_toggle_at
    fg_fn = getattr(adapter, "foreground", None)
    if not callable(fg_fn):
        return last_toggle_at
    from game_keys import Binding
    from navigation.beacon_nav import VK_LSHIFT, _is_sprinting

    if bool(_is_sprinting(frame)) == bool(want_sprint):
        return last_toggle_at

    sprint_b = (getattr(adapter, "bindings", {}) or {}).get("sprint")
    use_binding = sprint_b is not None and getattr(sprint_b, "kind", "") == "key"
    vk = int(getattr(sprint_b, "code", VK_LSHIFT)) if use_binding else VK_LSHIFT

    if not fg_fn():
        bg_ok = getattr(adapter, "allow_background_input", None)
        click_bg = getattr(adapter, "click_window_key", None)
        if callable(bg_ok) and bg_ok() and callable(click_bg):
            click_bg(vk, seconds=0.04)
            return now
        return last_toggle_at

    bind = sprint_b if use_binding else Binding("key", vk)
    adapter._down(bind)
    try:
        wall_time.sleep(0.04)
    finally:
        adapter._up(bind)
    return now


def update_progress_anchor(
    state: CoastalBridgeState,
    walk_time: float,
    curr_feat,
    match_fn,
    *,
    stagnant_now: bool,
    has_history_window: bool = True,
) -> tuple[bool, bool]:
    """用长基线 ORB 视觉里程计判定真实推进与原地滞留硬超时。

    返回 `(hard_stall, advanced)`：
    - `advanced=True`：实证已向前推进 >= `PROGRESS_ADVANCE_DY_PX`（或已形成完整 `>=2.4s` 历史窗口、
      无停滞且未贴靠 `bypass_anchor_feat` 离开旧视野 >= 6s），安全重置 `bypass_stage`、
      `bypass_anchor_feat` 与 `cancelled_streak`（彻底杜绝原地顶墙空跑或绕障后空窗误清零）。
    - `hard_stall=True`：相对锚点累计纯行走 >= 8.5s 仍匹配原地且 `dy < 55px`，应跳过绕障直接 180° 折返。
    """
    if curr_feat is None or getattr(curr_feat, "descriptors", None) is None:
        return (False, False)
    if state.progress_anchor_feat is None:
        state.progress_anchor_feat = curr_feat
        state.progress_anchor_walk = walk_time
        return (False, False)

    dt_a = walk_time - state.progress_anchor_walk
    if dt_a < 1.2:
        return (False, False)

    matched, _, dy_px, _, _ = match_fn(state.progress_anchor_feat, curr_feat)
    if matched:
        req_dy = BYPASS_ADVANCE_DY_PX if state.bypass_stage > 0 else PROGRESS_ADVANCE_DY_PX
        if dy_px >= req_dy:
            state.progress_anchor_feat = curr_feat
            state.progress_anchor_walk = walk_time
            state.bypass_stage = 0
            state.clean_walk_time = 0.0
            state.bypass_anchor_feat = None
            state.bypass_map_xy = None
            state.cancelled_streak = 0
            state.ping_pong_streak = 0
            return (False, True)
        if dt_a >= PROGRESS_HARD_STALL_WALK_S and dy_px < PROGRESS_HARD_STALL_MAX_DY_PX:
            return (True, False)
        return (False, False)

    # 绕障/取消后前 2.4s 历史窗口尚未成型时绝不走失配刷新；
    # 当 `bypass_stage > 0` 时禁止 6s 失配逃逸清零绕障状态（第 1 阶横移/转向后旧锚点极易失配），
    # 仅在连续无停滞纯行走 >= 14.0s 且未贴靠 `bypass_anchor_feat` 时才允许兜底刷新。
    if not has_history_window or stagnant_now:
        return (False, False)
    if state.bypass_stage > 0:
        if dt_a < BYPASS_ESCAPE_WALK_S or should_skip_bypass_on_wall(state, curr_feat, match_fn):
            return (False, False)
    elif dt_a < PROGRESS_ESCAPE_WALK_S:
        return (False, False)
    state.progress_anchor_feat = curr_feat
    state.progress_anchor_walk = walk_time
    state.bypass_stage = 0
    state.clean_walk_time = 0.0
    state.bypass_anchor_feat = None
    state.bypass_map_xy = None
    state.cancelled_streak = 0
    state.ping_pong_streak = 0
    return (False, True)


def should_skip_bypass_on_wall(
    state: CoastalBridgeState,
    curr_feat,
    match_fn,
) -> bool:
    """第 1 阶绕障后若相对绕障起点 ORB 仍匹配且前进不足 `BYPASS_MIN_BREAKTHROUGH_DY_PX`（95px），直接掉头。"""
    if state.bypass_stage < 1 or state.bypass_anchor_feat is None or curr_feat is None:
        return False
    if getattr(curr_feat, "descriptors", None) is None:
        return False
    matched, _, dy_px, _, _ = match_fn(state.bypass_anchor_feat, curr_feat)
    return bool(matched and dy_px < BYPASS_MIN_BREAKTHROUGH_DY_PX)


def try_bypass_coastal_obstacle(
    runtime,
    adapter,
    state: CoastalBridgeState,
    ocean_side: str,
    *,
    segment_fn,
    motion_fn,
    jump_check_fn=None,
    auto_jump: bool = True,
) -> tuple[bool, bool]:
    """两阶向内陆平移上桥 / 绕障机动；返回 `(bypassed, walking_now)`。

    - 第 1 阶：后退 0.42s → 向内陆横移 1.30s（期间自动跳跃，足以从浪线 165px 绕过 ~240px 栈桥坡道端头）→ 按住 W 开启 2.4s 过桥保持（前 0.9s 锁直行）。
    - 第 2 阶：后退 0.55s → 向内陆横移 2.10s（每 0.40s 采样位移，连续 2 次 < 1.2 立即早停放弃）→
      按住 W 开启 3.6s 过桥保持（前 1.8s 锁直行，防木平台下残海提前拽回 L 型死角）。
    - 第 2 阶后再次卡死：返回 `(False, False)`，判定为真正的海岸尽头。
    """
    if state.bypass_stage >= 2:
        return (False, False)
    state.bypass_stage += 1
    state.clean_walk_time = 0.0
    stage = state.bypass_stage
    back_s = BYPASS_BACK_S if stage == 1 else BYPASS_BACK_STAGE2_S
    strafe_s = BYPASS_STRAFE_STAGE1_S if stage == 1 else BYPASS_STRAFE_STAGE2_S
    inland_name = "left" if ocean_side == "right" else "right"

    bindings = getattr(adapter, "bindings", {}) or {}
    back_b = bindings.get("backward")
    fwd_b = bindings.get("forward")
    inland_b = bindings.get(inland_name)
    jump_b = bindings.get("jump")

    adapter.release()
    before_frame = runtime.capture()

    if back_b is not None:
        adapter._down(back_b)
        try:
            adapter.wait(back_s, restore=False)
        finally:
            adapter._up(back_b)
    if runtime.stopped:
        return (False, False)

    last_jump = 0.0
    stalled_early = False
    if inland_b is not None:
        strafe_ref_frame = runtime.capture() if stage == 2 else before_frame
        last_motion_at = task_time.monotonic()
        low_motion_streak = 0
        adapter._down(inland_b)
        try:
            end_at = task_time.monotonic() + strafe_s
            while not runtime.stopped and task_time.monotonic() < end_at:
                step = min(0.12, max(0.02, end_at - task_time.monotonic()))
                runtime.sleep(step)
                now_loop = task_time.monotonic()
                sample_frame = None
                if auto_jump and jump_check_fn is not None and jump_b is not None:
                    if (now_loop - last_jump) >= JUMP_COOLDOWN_S:
                        sample_frame = runtime.capture()
                        if jump_check_fn(sample_frame):
                            tap_jump_key(adapter, jump_b)
                            last_jump = now_loop
                if stage == 2 and (now_loop - last_motion_at) >= (0.40 - 1e-6):
                    cur_frame = sample_frame if sample_frame is not None else runtime.capture()
                    cur_mask = segment_fn(cur_frame)
                    seg_motion = float(
                        motion_fn(strafe_ref_frame, cur_frame, ocean_side=ocean_side, ocean_mask=cur_mask)
                    )
                    strafe_ref_frame = cur_frame
                    last_motion_at = now_loop
                    if seg_motion < 1.2:
                        low_motion_streak += 1
                        if low_motion_streak >= 2:
                            stalled_early = True
                            break
                    else:
                        low_motion_streak = 0
        finally:
            adapter._up(inland_b)
    if runtime.stopped or stalled_early:
        return (False, False)

    after_frame = runtime.capture()
    after_mask = segment_fn(after_frame)
    strafe_motion = float(motion_fn(before_frame, after_frame, ocean_side=ocean_side, ocean_mask=after_mask))
    if strafe_motion < 1.2:
        return (False, False)

    now_after = task_time.monotonic()
    glide_s = BYPASS_GLIDE_S if stage == 1 else BYPASS_GLIDE_STAGE2_S
    lock_s = BYPASS_GLIDE_LOCK_STAGE1_S if stage == 1 else BYPASS_GLIDE_LOCK_S
    state.bridge_glide_until = now_after + glide_s
    state.bridge_glide_lock_until = now_after + lock_s
    state.glide_cooldown_until = state.bridge_glide_until + GLIDE_RETRIGGER_COOLDOWN_S
    state.lost_coast_ticks = 0
    walking_now = False
    if fwd_b is not None and ahead_corridor_water_ratio(after_mask) <= AHEAD_WATER_ABORT_RATIO:
        adapter._down(fwd_b)
        walking_now = True
    runtime.log(
        f"检测到桥头或岸边障碍，已向内陆平移上桥/绕行继续巡逻（第 {stage}/2 阶，位移={strafe_motion:.1f}）。",
        detail=True,
    )
    return (True, walking_now)


def is_heading_into_coast_end(ocean_side: str | None, coast_info) -> bool:
    """结合海侧朝向与 `M` 地图南海岸尽头标志，判断是否正朝海岸尽头墙前进。

    南海岸大海在南：`ocean_side=='left'` 为面向西（近西端即撞墙），`ocean_side=='right'` 为面向东（近东端即撞墙）；
    反之若身处西端附近但 `ocean_side=='right'`，说明正要向东巡逻主沙滩，应绕过栈桥而非掉头。
    """
    if coast_info is None or not getattr(coast_info, "is_south_coast_visible", False):
        return False
    if getattr(coast_info, "is_near_pier", False):
        return False
    return bool(
        (ocean_side == "left" and getattr(coast_info, "near_west_end", False))
        or (ocean_side == "right" and getattr(coast_info, "near_east_end", False))
    )


def try_bypass_wooden_pier(
    runtime,
    adapter,
    state: CoastalBridgeState,
    ocean_side: str,
    *,
    is_pier_fn,
    segment_fn,
    land_fn,
    sand_fn,
    motion_fn,
    canopy_fn=None,
    jump_check_fn=None,
    auto_jump: bool = True,
    back_s: float = 0.85,
    min_strafe_s: float = 1.8,
    max_strafe_s: float = 6.0,
    margin_strafe_s: float = 0.65,
    max_fwd_s: float = 3.5,
    max_escalations: int = 2,
    escalation_back_s: float = 0.40,
    escalation_strafe_s: float = 1.20,
    max_total_strafe_s: float = 8.0,
    label: str = "",
) -> tuple[bool, bool]:
    """闭环绕过艾莎莎尼木栈桥/坡道（严禁旋转镜头破坏平行朝向），返回 `(bypassed, walking_now)`。

    1. 后退 `0.85s` 脱离 L 形内角系船木桩与护沿；
    2. 按住 `inland_b`（`ocean_side=='right'` 按 `A`，`left` 按 `D`）最长 `6.0s`（至少 `1.8s`）：
       直到 `not is_pier_fn(cur) and ahead_sand >= 0.40 and ahead_water <= 0.18` 后再多按 `0.65s` 肩宽余量；
       连续 2 次 `0.45s` `motion < 1.0` 真卡墙或 `ahead_land >= 0.45` 顶到雪崖则提前停止；
    3. 按住 `W` 锁定直行最多 `3.5s`（遇 `ahead_water > 0.30`、遮阳伞或连续 2 次 `0.45s` `motion < 1.0` 提前中止）；
    4. 若 `t_strafe >= 2.2s` 且过桥后视野无桥/伞、水占比 `< 0.10`，向海侧闭环温和回贴最长 `min(2.8, t_strafe * 0.85)s`
       （遇桥面/遮阳伞/`ahead_water > 0.12` 或水占比 `>= 0.14` 立即停步；若 `<0.85s` 擦到桥尾/遮阳伞则补直行 `1.1s` 后二次回贴），
       并清空 `state.stable_ahead_x`，防双次绕桥叠推或西行急弯盲直行冲入内陆雪地池塘。
    """
    prefix = f"【{label}】" if label else ""
    inland_name = "left" if ocean_side == "right" else "right"
    bindings = getattr(adapter, "bindings", {}) or {}
    back_b = bindings.get("backward")
    fwd_b = bindings.get("forward")
    inland_b = bindings.get(inland_name)
    jump_b = bindings.get("jump")
    if inland_b is None or runtime.stopped:
        return (False, False)

    adapter.release()
    if back_b is not None and not runtime.stopped:
        adapter._down(back_b)
        try:
            adapter.wait(back_s, restore=False)
        finally:
            adapter._up(back_b)
    if runtime.stopped:
        return (False, False)

    def _is_pier(im) -> bool:
        res = is_pier_fn(im)
        return bool(res[0]) if isinstance(res, tuple) else bool(res)

    def _in_canopy(im) -> bool:
        if canopy_fn is None:
            return False
        res = canopy_fn(im)
        return bool(res[0]) if isinstance(res, tuple) else bool(res)

    strafe_t0 = task_time.monotonic()
    ref_frame = runtime.capture()
    last_mot_at = strafe_t0
    last_jump_at = -999.0
    low_mot_streak = 0
    cleared_pier = False
    stalled_strafe = False
    hit_cliff = False

    adapter._down(inland_b)
    try:
        while not runtime.stopped:
            now_s = task_time.monotonic()
            elapsed = now_s - strafe_t0
            if elapsed >= max_strafe_s:
                break
            runtime.sleep(min(0.20, max(0.02, max_strafe_s - elapsed)))
            if runtime.stopped:
                break
            now_s = task_time.monotonic()
            elapsed = now_s - strafe_t0
            cur = runtime.capture()
            cur_water = segment_fn(cur)
            cur_land = land_fn(cur)
            cur_sand = sand_fn(cur, cur_water, cur_land)
            ah_w = ahead_corridor_water_ratio(cur_water)
            ah_l = ahead_corridor_water_ratio(cur_land)
            ah_s = ahead_corridor_water_ratio(cur_sand)
            if auto_jump and jump_check_fn is not None and jump_b is not None:
                if (now_s - last_jump_at) >= JUMP_COOLDOWN_S and jump_check_fn(cur):
                    tap_jump_key(adapter, jump_b)
                    last_jump_at = now_s
            if elapsed >= min_strafe_s and (not _is_pier(cur)) and ah_s >= 0.40 and ah_w <= 0.18:
                cleared_pier = True
                if margin_strafe_s > 0.0 and not runtime.stopped:
                    adapter.wait(margin_strafe_s, restore=False)
                break
            if ah_l >= 0.45:
                hit_cliff = True
                break
            if (now_s - last_mot_at) >= 0.45:
                seg_m = float(motion_fn(ref_frame, cur, ocean_side=ocean_side, ocean_mask=cur_water))
                ref_frame = cur
                last_mot_at = now_s
                if seg_m < 1.0:
                    low_mot_streak += 1
                    if low_mot_streak >= 2:
                        stalled_strafe = True
                        break
                else:
                    low_mot_streak = 0
    finally:
        adapter._up(inland_b)

    t_strafe = max(0.0, task_time.monotonic() - strafe_t0)
    if runtime.stopped:
        return (False, False)

    def _check_strafe_still_blocked(chk_frame) -> tuple[bool, bool]:
        chk_w = segment_fn(chk_frame)
        chk_l = land_fn(chk_frame)
        chk_s = sand_fn(chk_frame, chk_w, chk_l)
        still_pier = _is_pier(chk_frame) or _in_canopy(chk_frame)
        ah_w_c = ahead_corridor_water_ratio(chk_w)
        ah_s_c = ahead_corridor_water_ratio(chk_s)
        blocked = (
            (t_strafe + 1e-6) < min_strafe_s
            or stalled_strafe
            or still_pier
            or ah_w_c > 0.25
            or (hit_cliff and ah_s_c < 0.25)
        )
        return (blocked, still_pier)

    def _run_fwd_pass() -> tuple[float, bool]:
        f_t0 = task_time.monotonic()
        f_ref = runtime.capture()
        f_mot_at = f_t0
        f_low_streak = 0
        blocked_early = False
        if fwd_b is not None and not runtime.stopped:
            adapter._down(fwd_b)
            try:
                while not runtime.stopped:
                    now_f = task_time.monotonic()
                    el_f = now_f - f_t0
                    if el_f >= max_fwd_s:
                        break
                    runtime.sleep(min(0.18, max(0.02, max_fwd_s - el_f)))
                    if runtime.stopped:
                        break
                    now_f = task_time.monotonic()
                    cur_f = runtime.capture()
                    fw_mask = segment_fn(cur_f)
                    if ahead_corridor_water_ratio(fw_mask) > 0.30 or _in_canopy(cur_f):
                        if (now_f - f_t0) < 0.60:
                            blocked_early = True
                        break
                    if (now_f - f_mot_at) >= 0.45:
                        fm = float(motion_fn(f_ref, cur_f, ocean_side=ocean_side, ocean_mask=fw_mask))
                        f_ref = cur_f
                        f_mot_at = now_f
                        if fm < 1.0:
                            f_low_streak += 1
                            if f_low_streak >= 2:
                                if (now_f - f_t0) < 1.0:
                                    blocked_early = True
                                break
                        else:
                            f_low_streak = 0
            finally:
                adapter._up(fwd_b)
        return (max(0.0, task_time.monotonic() - f_t0), blocked_early)

    def _run_escalation_strafe(attempt_idx: int) -> bool:
        nonlocal t_strafe, cleared_pier, stalled_strafe, hit_cliff, last_jump_at
        rem_budget = max(0.0, float(max_total_strafe_s) - t_strafe)
        seg_limit = min(float(escalation_strafe_s), rem_budget)
        if hit_cliff or seg_limit < 0.20 or runtime.stopped:
            return False
        if back_b is not None and escalation_back_s > 0.0 and not runtime.stopped:
            adapter._down(back_b)
            try:
                adapter.wait(float(escalation_back_s), restore=False)
            finally:
                adapter._up(back_b)
        if runtime.stopped:
            return False
        now_j = task_time.monotonic()
        if attempt_idx >= 2 and auto_jump and jump_b is not None and (now_j - last_jump_at) >= JUMP_COOLDOWN_S:
            tap_jump_key(adapter, jump_b)
            last_jump_at = now_j
        if runtime.stopped:
            return False

        seg_t0 = task_time.monotonic()
        seg_ref = runtime.capture()
        seg_mot_at = seg_t0
        seg_low_streak = 0
        stalled_strafe = False
        adapter._down(inland_b)
        try:
            while not runtime.stopped:
                now_e = task_time.monotonic()
                el_e = now_e - seg_t0
                if el_e >= seg_limit:
                    break
                runtime.sleep(min(0.20, max(0.02, seg_limit - el_e)))
                if runtime.stopped:
                    break
                now_e = task_time.monotonic()
                cur_e = runtime.capture()
                ew = segment_fn(cur_e)
                el = land_fn(cur_e)
                es = sand_fn(cur_e, ew, el)
                if auto_jump and jump_check_fn is not None and jump_b is not None:
                    if (now_e - last_jump_at) >= JUMP_COOLDOWN_S and jump_check_fn(cur_e):
                        tap_jump_key(adapter, jump_b)
                        last_jump_at = now_e
                if ahead_corridor_water_ratio(el) >= 0.45:
                    hit_cliff = True
                    break
                if (not cleared_pier) and (not _is_pier(cur_e)) and ahead_corridor_water_ratio(es) >= 0.40 and ahead_corridor_water_ratio(ew) <= 0.18:
                    cleared_pier = True
                    extra_margin = min(0.35, float(margin_strafe_s), max(0.0, float(max_total_strafe_s) - (t_strafe + (now_e - seg_t0))))
                    if extra_margin > 0.02 and not runtime.stopped:
                        adapter.wait(extra_margin, restore=False)
                    break
                if (now_e - seg_mot_at) >= 0.45:
                    em = float(motion_fn(seg_ref, cur_e, ocean_side=ocean_side, ocean_mask=ew))
                    seg_ref = cur_e
                    seg_mot_at = now_e
                    if em < 1.0:
                        seg_low_streak += 1
                        if seg_low_streak >= 2:
                            stalled_strafe = True
                            break
                    else:
                        seg_low_streak = 0
        finally:
            adapter._up(inland_b)
        t_strafe += max(0.0, task_time.monotonic() - seg_t0)
        return not runtime.stopped

    escalations_used = 0
    max_esc = max(0, int(max_escalations))
    if not cleared_pier:
        strafe_blocked, _ = _check_strafe_still_blocked(runtime.capture())
        # 若起步即顶到内陆草坡/悬崖（hit_cliff）或真卡墙（stalled_strafe），不再盲目加深平移，立即返回掉头。
        while (
            strafe_blocked
            and (not hit_cliff)
            and (not stalled_strafe)
            and (not runtime.stopped)
            and escalations_used < max_esc
            and (t_strafe + 1e-6) >= min_strafe_s
        ):
            next_idx = escalations_used + 1
            if not _run_escalation_strafe(next_idx):
                break
            escalations_used = next_idx
            if cleared_pier:
                strafe_blocked = False
                break
            strafe_blocked, _ = _check_strafe_still_blocked(runtime.capture())
        if runtime.stopped:
            return (False, False)
        if strafe_blocked:
            runtime.log(
                f"{prefix}闭环绕过木栈桥未脱离坡道（平移 {t_strafe:.1f}s/{min_strafe_s:.1f}s，stalled={stalled_strafe}，cliff={hit_cliff}），准备立即 180° 掉头。",
                detail=True,
            )
            return (False, False)

    t_fwd, fwd_blocked_early = _run_fwd_pass()
    while (
        fwd_blocked_early
        and (not hit_cliff)
        and (not runtime.stopped)
        and escalations_used < max_esc
    ):
        next_idx = escalations_used + 1
        runtime.log(
            f"{prefix}绕桥直行受阻（平移 {t_strafe:.1f}s / 直行 {t_fwd:.1f}s），执行第 {next_idx}/{max_esc} 次原地加深绕行（后退 {escalation_back_s:.1f}s + 内陆平移 +{escalation_strafe_s:.1f}s）。",
            detail=True,
        )
        if not _run_escalation_strafe(next_idx):
            break
        escalations_used = next_idx
        if hit_cliff or runtime.stopped:
            break
        t_fwd, fwd_blocked_early = _run_fwd_pass()

    if runtime.stopped or fwd_blocked_early:
        if not runtime.stopped:
            runtime.log(
                f"{prefix}绕桥后直行受阻（平移 {t_strafe:.1f}s / 直行 {t_fwd:.1f}s），准备立即 180° 掉头。",
                detail=True,
            )
        return (False, False)

    def _water_band_ratio(wmask) -> float:
        if wmask is None or getattr(wmask, "size", 0) == 0:
            return 0.0
        band = wmask[110:600, :] if wmask.shape[0] > 110 else wmask
        return float(np.mean(band > 0)) if band.size > 0 else 0.0

    sea_b = bindings.get("right" if ocean_side == "right" else "left")

    def _run_reapproach(limit_s: float) -> tuple[float, bool]:
        if limit_s <= 0.02 or sea_b is None or runtime.stopped:
            return (0.0, False)
        re_t0 = task_time.monotonic()
        hit_pier_or_canopy = False
        adapter._down(sea_b)
        try:
            while not runtime.stopped:
                el_r = task_time.monotonic() - re_t0
                if el_r >= limit_s:
                    break
                runtime.sleep(min(0.18, max(0.02, limit_s - el_r)))
                if runtime.stopped:
                    break
                cur_r = runtime.capture()
                rw_mask = segment_fn(cur_r)
                if _is_pier(cur_r) or _in_canopy(cur_r):
                    hit_pier_or_canopy = True
                    break
                if (
                    ahead_corridor_water_ratio(rw_mask) > 0.12
                    or _water_band_ratio(rw_mask) >= 0.14
                ):
                    break
        finally:
            adapter._up(sea_b)
        return (max(0.0, task_time.monotonic() - re_t0), hit_pier_or_canopy)

    t_reapproach = 0.0
    extra_fwd_s = 0.0
    if t_strafe >= 2.2 and sea_b is not None and not runtime.stopped:
        chk_re = runtime.capture()
        if (
            (not _is_pier(chk_re))
            and (not _in_canopy(chk_re))
            and _water_band_ratio(segment_fn(chk_re)) < 0.10
        ):
            max_re_s = min(2.8, t_strafe * 0.85)
            re_1, hit_tail = _run_reapproach(max_re_s)
            t_reapproach += re_1
            if runtime.stopped:
                return (False, False)
            # 若首次回贴因擦到桥尾/遮阳伞在 <0.85s 提前中断，补直行 1.1s 跨过坡道尾端后再执行剩余闭环回贴。
            if hit_tail and t_reapproach < 0.85 and fwd_b is not None and not runtime.stopped:
                ef_t0 = task_time.monotonic()
                adapter._down(fwd_b)
                try:
                    while not runtime.stopped:
                        el_ef = task_time.monotonic() - ef_t0
                        if el_ef >= 1.1:
                            break
                        runtime.sleep(min(0.18, max(0.02, 1.1 - el_ef)))
                        if runtime.stopped:
                            break
                        cur_ef = runtime.capture()
                        if ahead_corridor_water_ratio(segment_fn(cur_ef)) > 0.30 or _in_canopy(cur_ef):
                            break
                finally:
                    adapter._up(fwd_b)
                extra_fwd_s = max(0.0, task_time.monotonic() - ef_t0)
                if runtime.stopped:
                    return (False, False)
                rem_re_s = min(2.4, max(0.0, t_strafe * 0.85 - t_reapproach))
                chk_re2 = runtime.capture()
                if (
                    rem_re_s > 0.02
                    and (not _is_pier(chk_re2))
                    and (not _in_canopy(chk_re2))
                    and _water_band_ratio(segment_fn(chk_re2)) < 0.14
                    and ahead_corridor_water_ratio(segment_fn(chk_re2)) <= 0.12
                ):
                    re_2, _ = _run_reapproach(rem_re_s)
                    t_reapproach += re_2
                    if runtime.stopped:
                        return (False, False)

    now_done = task_time.monotonic()
    if t_reapproach > 0.0:
        state.bridge_glide_until = now_done + 2.0
        state.bridge_glide_lock_until = now_done + 1.8
    else:
        state.bridge_glide_until = now_done + 2.8
        state.bridge_glide_lock_until = now_done + 2.6
    state.glide_cooldown_until = state.bridge_glide_until + GLIDE_RETRIGGER_COOLDOWN_S
    state.stable_ahead_x = None
    state.lost_coast_ticks = 0
    state.clean_walk_time = 0.0
    esc_note = f"（含 {escalations_used} 次加深绕行）" if escalations_used > 0 else ""
    extra_note = f"（桥尾补直行 {extra_fwd_s:.1f}s）" if extra_fwd_s > 0.0 else ""
    re_note = f"，并向海回贴 {t_reapproach:.1f}s{extra_note}" if t_reapproach > 0.0 else ""
    runtime.log(
        f"{prefix}识别到木栈桥/坡道，已闭环向内陆平移 {t_strafe:.1f}s 绕过端头并直行 {t_fwd:.1f}s 通过{esc_note}{re_note}。"
    )
    return (True, False)


def try_deep_inland_escape(
    runtime,
    adapter,
    ocean_side: str,
    *,
    segment_fn,
    relative_camera_fn,
    land_fn=None,
    jump_check_fn=None,
    auto_jump: bool = True,
) -> bool:
    """双礁石凹湾乒乓脱困：后退 0.95s → 向内陆横移并斜转远离海浪 ~55° → 前进 1.1s（防下海/防进雪林）→ 回转。"""
    inland_name = "left" if ocean_side == "right" else "right"
    # 每 210px 水平位移约 28.7°；±400px 约 55°（海在右向左负转，海在左向右正转）。
    yaw_half = -200 if ocean_side == "right" else 200

    bindings = getattr(adapter, "bindings", {}) or {}
    back_b = bindings.get("backward")
    fwd_b = bindings.get("forward")
    inland_b = bindings.get(inland_name)
    jump_b = bindings.get("jump")

    adapter.release()
    if back_b is not None:
        adapter._down(back_b)
        try:
            adapter.wait(0.95, restore=False)
        finally:
            adapter._up(back_b)
    if runtime.stopped:
        return False

    if inland_b is not None:
        adapter._down(inland_b)
        try:
            adapter.wait(0.55, restore=False)
        finally:
            adapter._up(inland_b)
    if runtime.stopped:
        return False

    for _ in range(2):
        relative_camera_fn(runtime.controller, yaw_half, 0)
        runtime.sleep(0.06)
    if runtime.stopped:
        return False

    last_jump = 0.0
    if fwd_b is not None:
        adapter._down(fwd_b)
        try:
            end_at = task_time.monotonic() + 1.1
            while not runtime.stopped and task_time.monotonic() < end_at:
                step = min(0.12, max(0.02, end_at - task_time.monotonic()))
                runtime.sleep(step)
                chk = runtime.capture()
                if ahead_corridor_water_ratio(segment_fn(chk)) > AHEAD_WATER_ABORT_RATIO:
                    break
                if land_fn is not None and ahead_corridor_water_ratio(land_fn(chk)) > 0.45:
                    break
                if auto_jump and jump_check_fn is not None and jump_b is not None:
                    now_j = task_time.monotonic()
                    if (now_j - last_jump) >= JUMP_COOLDOWN_S and jump_check_fn(chk):
                        tap_jump_key(adapter, jump_b)
                        last_jump = now_j
        finally:
            adapter._up(fwd_b)
    if runtime.stopped:
        return False

    for _ in range(2):
        relative_camera_fn(runtime.controller, -yaw_half, 0)
        runtime.sleep(0.06)
    return not runtime.stopped


def probe_map_stall_decision(
    runtime,
    adapter,
    map_tracker,
    state: CoastalBridgeState,
    ocean_side: str,
    *,
    now: float,
    force_turnaround: bool,
    label: str = "",
    is_pier_frame: bool = False,
    allow_force_probe: bool = False,
) -> tuple[bool, tuple[float, float] | None]:
    """仅在卡阻/绕障触发时探测 `M` 地图坐标，判定已知死胡同或绕障后位移 < 16px 原地卡墙。

    木栈桥区域（`is_pier_frame` 或 `last_coast_info.is_near_pier`）豁免 `is_near_dead_end` 与 `<16px` 拦截，
    确保优先走闭环绕桥而非误判海岸尽头掉头。
    """
    if map_tracker is None or map_tracker.disabled_star_sea:
        return (force_turnaround, None)
    # 绕障后（bypass_stage >= 1）放宽至 >=4.0s 允许主动核对位移，首次卡阻遵循 8.5s 默认节流。
    allow_force = allow_force_probe or (
        state.bypass_stage >= 1
        and state.bypass_map_xy is not None
        and (now - map_tracker.last_probe_at) >= 4.0
    )
    ok_map, curr_xy = map_tracker.probe(runtime, adapter, now=now, force=allow_force)
    if not ok_map or curr_xy is None:
        return (force_turnaround, None)
    state.map_anchor_xy = curr_xy
    ci_now = getattr(map_tracker, "last_coast_info", None)
    if is_pier_frame or bool(ci_now is not None and getattr(ci_now, "is_near_pier", False)):
        return (force_turnaround, curr_xy)
    prefix = f"【{label}】" if label else ""
    if not force_turnaround and map_tracker.is_near_dead_end(curr_xy, ocean_side, now=now):
        runtime.log(
            f"{prefix}地图定位确认已抵达已知海岸尽头坐标 ({curr_xy[0]:+.0f},{curr_xy[1]:+.0f})，直接掉头折返。",
            detail=True,
        )
        return (True, curr_xy)
    if (
        not force_turnaround
        and state.bypass_stage >= 1
        and state.bypass_map_xy is not None
        and map_tracker.is_stalled_since(state.bypass_map_xy, curr_xy, min_move_px=16.0)
    ):
        runtime.log(
            f"{prefix}地图位移不足 16px（{state.bypass_map_xy[0]:+.0f},{state.bypass_map_xy[1]:+.0f} -> {curr_xy[0]:+.0f},{curr_xy[1]:+.0f}），确认原地卡墙，跳过第 2 阶直接掉头。",
            detail=True,
        )
        return (True, curr_xy)
    if not force_turnaround and state.bypass_stage == 0:
        state.bypass_map_xy = curr_xy
    return (force_turnaround, curr_xy)


def handle_turnaround_ping_pong(
    runtime,
    adapter,
    map_tracker,
    state: CoastalBridgeState,
    ocean_side: str,
    *,
    walk_time: float,
    now: float,
    curr_xy: tuple[float, float] | None,
    segment_fn,
    relative_camera_fn,
    land_fn=None,
    jump_check_fn=None,
    auto_jump: bool = True,
    label: str = "",
    record_dead_end: bool = True,
) -> bool:
    """真正掉头前登记死胡同坐标（木栈桥保底掉头时 `record_dead_end=False` 禁写）；仅连续 2 次短程乒乓才深度脱困。"""
    if record_dead_end and map_tracker is not None and curr_xy is not None:
        map_tracker.record_dead_end(curr_xy, ocean_side, now=now)
    has_prev_turn = state.last_turn_walk >= 0.0
    dt_turn = (walk_time - state.last_turn_walk) if has_prev_turn else 9999.0
    time_pp = has_prev_turn and dt_turn < PING_PONG_MIN_WALK_S
    map_pp = (
        has_prev_turn
        and dt_turn < PING_PONG_MAP_MAX_WALK_S
        and map_tracker is not None
        and curr_xy is not None
        and map_tracker.is_ping_pong_turn(curr_xy)
    )
    escaped = False
    if time_pp or map_pp:
        state.ping_pong_streak += 1
        if state.ping_pong_streak >= 2:
            prefix = f"【{label}】" if label else ""
            runtime.log(
                f"{prefix}检测到双礁石凹湾连续折返乒乓（streak={state.ping_pong_streak}，间隔 {dt_turn:.1f}s），执行深度向内陆脱困机动。",
                detail=True,
            )
            escaped = try_deep_inland_escape(
                runtime, adapter, ocean_side,
                segment_fn=segment_fn,
                relative_camera_fn=relative_camera_fn,
                land_fn=land_fn,
                jump_check_fn=jump_check_fn,
                auto_jump=auto_jump,
            )
    else:
        state.ping_pong_streak = 0
    if map_tracker is not None and curr_xy is not None:
        map_tracker.record_turn(curr_xy)
    return escaped


def normalize_patrol_mode(raw, *, default: str, allowed: tuple[str, ...]) -> str:
    """规范化 `patrol_mode` 字符串，非法值抛 ValueError。"""
    if raw is None or str(raw).strip() == "":
        return default
    val = str(raw).strip().lower()
    if val not in allowed:
        raise ValueError(f"不支持的巡逻模式「{val}」，仅支持 {' / '.join(allowed)}。")
    return val


def check_origin_revisit(
    state: CoastalBridgeState,
    walk_time: float,
    curr_feat,
    match_fn,
    *,
    patrol_mode: str,
) -> bool:
    """`single_pass` 模式下纯行走 >= 75s 且尚未折返时，每 ~2s 核对是否绕岛回到起点帧（已折返 >=1 次绝不提前结束）。"""
    if patrol_mode != "single_pass" or state.origin_feat is None or state.true_turnarounds > 0:
        return False
    if walk_time < ORIGIN_REVISIT_MIN_WALK_S:
        return False
    if (walk_time - state.last_origin_check_walk) < ORIGIN_REVISIT_INTERVAL_S:
        return False
    state.last_origin_check_walk = walk_time
    matched, _, dy_px, _, _ = match_fn(state.origin_feat, curr_feat)
    return bool(matched and abs(dy_px) <= ORIGIN_REVISIT_MAX_DY_PX)


def check_patrol_pass_done(
    patrol_mode: str,
    *,
    true_turnarounds: int,
    elapsed_s: float,
    patrol_minutes: float,
) -> str | None:
    """判断单程 / 单趟巡逻是否满足交棒退出条件，满足返回中文原因。"""
    if patrol_mode == "one_way" and true_turnarounds >= 1:
        return "已完成单程巡逻并抵达尽头"
    if patrol_mode == "single_pass" and true_turnarounds >= 2:
        return "已完成往返单趟全线巡逻"
    if patrol_mode in ("single_pass", "one_way") and patrol_minutes > 0.0 and elapsed_s >= patrol_minutes * 60.0:
        return f"已达到单趟限时兜底（{patrol_minutes:g} 分钟）"
    return None


def walk_off_pier_dock_to_beach(
    runtime,
    adapter,
    *,
    label: str,
    pitch_down_fn,
    scan_ocean_fn,
    relative_camera_fn,
    on_dock: bool = False,
) -> str | None:
    """站在「艾莎莎尼」木码头平台或被栈桥遮挡时，闭环背海寻坡走下木码头并东行进入开阔沙滩。"""
    bindings = getattr(adapter, "bindings", {}) or {}
    fwd_b = bindings.get("forward")
    jump_b = bindings.get("jump")
    if fwd_b is None or runtime.stopped:
        return None

    from coastal_vision import detect_pier_ramp_or_dock, segment_coastal_shore_water
    from jump_vision import has_jump_prompt

    scores: list[tuple[int, float]] = []
    for idx in range(8):
        if runtime.stopped:
            return None
        sf = runtime.capture()
        if (
            sf is not None
            and getattr(sf, "ndim", 0) == 3
            and sf.shape[0] >= 360
            and sf.shape[1] >= 640
        ):
            sw = segment_coastal_shore_water(sf)
            if sw is not None and getattr(sw, "size", 0) > 0:
                fh_s, fw_s = sw.shape[:2]
                ahead_w = int(
                    np.count_nonzero(
                        sw[int(0.08 * fh_s) : int(0.50 * fh_s), int(0.24 * fw_s) : int(0.76 * fw_s)]
                    )
                )
                behind_w = int(np.count_nonzero(sw[int(0.58 * fh_s) :, :]))
                scores.append((idx, float(behind_w) - 2.5 * float(ahead_w)))
        if idx < 7 and not runtime.stopped:
            relative_camera_fn(runtime.controller, 400, 0)
            runtime.sleep(0.10)

    if runtime.stopped:
        return None

    if scores and max(s for _, s in scores) > min(s for _, s in scores):
        best_idx = max(scores, key=lambda item: item[1])[0]
        rem = (best_idx - 7) * 400
        while rem != 0 and not runtime.stopped:
            step = max(-400, min(400, rem))
            relative_camera_fn(runtime.controller, step, 0)
            rem -= step
            runtime.sleep(0.08)
        runtime.log(
            f"【{label}】抵达艾莎莎尼木码头（on_dock={on_dock}），已对准背海上岸斜坡（idx={best_idx}/7）开始下桥入滩。",
            detail=True,
        )
    else:
        relative_camera_fn(runtime.controller, 320, 0)
        runtime.sleep(0.08)

    def _walk_fwd_with_jump(total_s: float, *, stop_when_off_dock: bool = False) -> None:
        last_jmp = -999.0
        elapsed = 0.0
        adapter._down(fwd_b)
        try:
            while elapsed + 1e-6 < total_s and not runtime.stopped:
                seg = min(0.25, total_s - elapsed)
                adapter.wait(seg, restore=False)
                elapsed += seg
                if runtime.stopped:
                    break
                now_j = task_time.monotonic()
                need_jmp = jump_b is not None and (now_j - last_jmp) >= 0.6
                need_off_dock = stop_when_off_dock and (elapsed + 1e-6) >= 1.5
                if not (need_jmp or need_off_dock):
                    continue
                jf = runtime.capture()
                if jf is None or getattr(jf, "ndim", 0) != 3:
                    continue
                if need_off_dock and jf.shape[0] >= 360 and jf.shape[1] >= 640 and int(jf.max()) > 0:
                    if not detect_pier_ramp_or_dock(jf)[0]:
                        runtime.log(
                            f"【{label}】北向离桥直行 {elapsed:.2f}s 已踏上沙滩离开木栈桥，提前结束下桥直行防过冲。",
                            detail=True,
                        )
                        break
                if need_jmp and jf.shape[0] >= 120 and jf.shape[1] >= 160 and has_jump_prompt(jf):
                    tap_jump_key(adapter, jump_b)
                    last_jmp = now_j
        finally:
            adapter._up(fwd_b)

    _walk_fwd_with_jump(3.8, stop_when_off_dock=on_dock)
    if runtime.stopped:
        return None
    for _ in range(2):
        if runtime.stopped:
            return None
        relative_camera_fn(runtime.controller, 340, 0)
        runtime.sleep(0.08)
    _walk_fwd_with_jump(2.2)
    if not runtime.stopped:
        pitch_down_fn()
        return scan_ocean_fn()
    return None


def navigate_return_to_coast(
    runtime,
    adapter,
    *,
    label: str,
    pitch_down_fn,
    scan_ocean_fn,
    relative_camera_fn,
    detector=None,
    allow_shoreline_shortcut: bool = True,
) -> str | None:
    """内陆启动未见海面时，经地图追踪海边栈桥「艾莎莎尼」自动返回海边（绝不按 F 对话）。"""
    from navigation.beacon_nav import BeaconNavigator, start_map_tracking
    from navigation.models import GameWindowClosed, NavigationError

    adapter.release()
    pre_f = runtime.capture()
    pre_f_valid = (
        pre_f is not None
        and getattr(pre_f, "ndim", 0) == 3
        and pre_f.shape[0] >= 360
        and pre_f.shape[1] >= 640
        and int(pre_f.max()) > 0
    )
    if pre_f_valid:
        from coastal_vision import detect_pier_ramp_or_dock, segment_coastal_shore_water

        pre_on_dock = bool(detect_pier_ramp_or_dock(pre_f)[0])
        if pre_on_dock:
            runtime.log(f"【{label}】当前已在木码头平台上，无需远距寻路，直接压低视角下桥入滩……")
            pitch_down_fn()
            if runtime.stopped:
                return None
            return walk_off_pier_dock_to_beach(
                runtime,
                adapter,
                label=label,
                pitch_down_fn=pitch_down_fn,
                scan_ocean_fn=scan_ocean_fn,
                relative_camera_fn=relative_camera_fn,
                on_dock=True,
            )
        if allow_shoreline_shortcut:
            pre_sw_mask = segment_coastal_shore_water(pre_f)
            pre_sw = int(np.count_nonzero(pre_sw_mask))
            if pre_sw >= 140_000:
                from coastal_vision import segment_dry_sand_mask, segment_inland_edge_mask
                from river_vision import is_coastal_beach_scene

                is_beach_ctx = bool(is_coastal_beach_scene(pre_f))
                if not is_beach_ctx:
                    # 兼容未知新色调海面（opx=0）：仅干沙滩充足且非草坡/雪岸高地时放行水线直扫。
                    pre_lm = segment_inland_edge_mask(pre_f)
                    pre_sm = segment_dry_sand_mask(
                        pre_f, ocean_mask=pre_sw_mask, land_mask=pre_lm
                    )
                    is_beach_ctx = (
                        int(np.count_nonzero(pre_sm)) >= 140_000
                        and int(np.count_nonzero(pre_lm)) < 180_000
                    )
                if is_beach_ctx:
                    runtime.log(f"【{label}】当前已在海边水线附近，无需远距寻路，直接压低视角扫视海岸……")
                    pitch_down_fn()
                    if runtime.stopped:
                        return None
                    side = scan_ocean_fn()
                    if side is not None or runtime.stopped:
                        return side
                    return walk_off_pier_dock_to_beach(
                        runtime,
                        adapter,
                        label=label,
                        pitch_down_fn=pitch_down_fn,
                        scan_ocean_fn=scan_ocean_fn,
                        relative_camera_fn=relative_camera_fn,
                        on_dock=False,
                    )

    runtime.log(f"【{label}】当前视野未见海面，自动通过地图追踪海边「艾莎莎尼」返回海岸……")
    # 先抬回常规平视导航俯角，避免最俯视看不到前方 3D 青色信标。
    for _ in range(3):
        if runtime.stopped:
            return None
        relative_camera_fn(runtime.controller, 0, -240)
        runtime.sleep(0.05)

    def _arrived_open_beach(frm: np.ndarray) -> bool:
        if (
            frm is None
            or getattr(frm, "ndim", 0) != 3
            or frm.shape[0] < 360
            or frm.shape[1] < 640
            or int(frm.max()) <= 0
        ):
            return False
        from coastal_vision import (
            coastal_scene_motion,
            detect_pier_ramp_or_dock,
            segment_open_ocean,
        )
        from river_vision import is_coastal_beach_scene

        if (
            not allow_shoreline_shortcut
            and pre_f_valid
            and pre_f.shape == frm.shape
            and float(coastal_scene_motion(pre_f, frm)) < 28.0
        ):
            return False
        if detect_pier_ramp_or_dock(frm)[0]:
            return False
        try:
            oc = segment_open_ocean(frm, include_teal_shelf=False)
        except TypeError:
            oc = segment_open_ocean(frm)
        if int(np.count_nonzero(oc)) < 70_000:
            return False
        return bool(is_coastal_beach_scene(frm, ocean_mask=oc))

    try:
        tracked = bool(start_map_tracking(runtime, "艾莎莎尼", category="友邻"))
        if not tracked:
            runtime.log(f"【{label}】未能在地图「友邻」中追踪到「艾莎莎尼」，无法自动返回海边。")
            return None
        ok = BeaconNavigator(runtime).navigate_to(
            "艾莎莎尼",
            timeout_s=45.0,
            arrival_check_fn=_arrived_open_beach,
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【{label}】自动返回海边寻路异常（{err}）。")
        return None
    finally:
        adapter.release()

    if runtime.stopped:
        return None
    # 绝不按 F 对话；若中途误入非选项气泡则按 skip 关闭。
    if detector is not None:
        dlg = detector.detect(runtime.capture())
        if dlg is not None and dlg.kind != "choice":
            runtime.press_key("skip", post_delay=0.4)

    runtime.log(
        f"【{label}】{'已抵达海边「艾莎莎尼」附近' if ok else '返回海边寻路超时'}，重新压低视角扫视海岸……",
        detail=True,
    )
    pitch_down_fn()
    if runtime.stopped:
        return None
    arr_f = runtime.capture()
    on_dock = False
    if (
        arr_f is not None
        and getattr(arr_f, "ndim", 0) == 3
        and arr_f.shape[0] >= 360
        and arr_f.shape[1] >= 640
        and int(arr_f.max()) > 0
    ):
        from coastal_vision import detect_pier_ramp_or_dock

        on_dock = bool(detect_pier_ramp_or_dock(arr_f)[0])

    side: str | None = None
    if not on_dock:
        side = scan_ocean_fn()
        if side is not None or runtime.stopped:
            return side

    # 站在「艾莎莎尼」木码头平台上或被栈桥遮挡未扫到深海：复用闭环背海下桥入滩辅助函数。
    return walk_off_pier_dock_to_beach(
        runtime,
        adapter,
        label=label,
        pitch_down_fn=pitch_down_fn,
        scan_ocean_fn=scan_ocean_fn,
        relative_camera_fn=relative_camera_fn,
        on_dock=on_dock,
    )


def track_first_house_slot(runtime) -> str | None:
    """备选内陆寻河锚点：打开地图「房屋」页签并追踪首个带可追踪按钮的非海边房屋槽位（无按钮返回 None）。"""
    from navigation.beacon_nav import (
        MAP_PORTRAIT_XS,
        MAP_PORTRAIT_Y,
        MAP_SELECTED_NAME_ROI,
        MAP_TABS_ROI,
        MAP_TRACK_BTN_ROI,
        _is_already_tracking_on_hud,
        _slot_has_portrait,
        open_map,
    )
    from navigation.map_river_nav import (
        _COASTAL_SKIP_NAMES,
        _TRACK_ACTIVE_LABELS,
        _TRACK_START_LABELS,
        _click_track_and_close,
        _close_map_with_verify,
    )

    if not open_map(runtime):
        return None
    map_closed = False
    raised = False
    try:
        frame = runtime.capture()
        if runtime.click_text("房屋", roi=MAP_TABS_ROI, post_delay=0.45, frame=frame) is None:
            map_closed = _close_map_with_verify(runtime)
            return None
        frame = runtime.capture()
        target_name = None
        for sx in MAP_PORTRAIT_XS:
            if runtime.stopped:
                return None
            if not _slot_has_portrait(frame, sx):
                continue
            runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.45)
            check = runtime.capture()
            ocr_hits = runtime.ocr(roi=MAP_SELECTED_NAME_ROI, frame=check)
            names = ["".join(str(getattr(h, "text", "")).split()) for h in ocr_hits if str(getattr(h, "text", "")).strip()]
            cand_name = names[0] if names else "家园"
            if any(skip in cand_name for skip in _COASTAL_SKIP_NAMES):
                continue
            if runtime.find_text(_TRACK_START_LABELS + _TRACK_ACTIVE_LABELS, roi=MAP_TRACK_BTN_ROI, frame=check) is None:
                continue
            target_name = cand_name
            break
        if not target_name:
            map_closed = _close_map_with_verify(runtime)
            return None
        ok_track = _click_track_and_close(runtime, "房屋")
        map_closed = True
        if not ok_track:
            return None
        if not runtime.stopped:
            hud_f = runtime.capture()
            if any(_is_already_tracking_on_hud(runtime, hud_f, skip) for skip in _COASTAL_SKIP_NAMES):
                return None
        return target_name
    except BaseException:
        raised = True
        raise
    finally:
        if not map_closed and not runtime.stopped:
            try:
                _close_map_with_verify(runtime)
            except Exception:
                if not raised:
                    raise

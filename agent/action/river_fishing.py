"""Top-down inland river / lake patrol auto-fishing task (`maapetit.river_fishing`).

Independent from `fishing_coastal` so deep-ocean heuristics stay untouched. Reuses shared
reel/stamina/harvest helpers, `aim_and_cast_reticle` (via injectable water/fish callbacks),
ORB visual odometry (`extract_shore_features` / `match_shore_progress`), and `beacon_nav`
for optional pre-patrol navigation to a riverside house / facility / resident.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time as wall_time

from maa.custom_action import CustomAction

from client_config import parse_custom_param
import daily.catalog as _daily_catalog
from registration import agent_action
from task_control import task_time


NAV_MODE_CATEGORIES: dict[str, str] = {"house": "房屋", "facility": "设施", "resident": "友邻"}
VALID_NAV_MODES = frozenset({"none", *NAV_MODE_CATEGORIES})
VALID_PATROL_MODES = ("by_catches", "single_pass", "one_way")


@dataclass(frozen=True)
class RiverFishingConfig:
    max_catches: int = 50
    bite_timeout: float = 18.0
    reel_timeout: float = 45.0
    auto_eat: bool = True
    record_harvest: bool = True
    river_offset_px: float = 120.0
    nav_mode: str = "none"
    nav_target: str = ""
    patrol_mode: str = "by_catches"
    patrol_minutes: float = 8.0
    auto_find_river: bool = True


def _parse_int(value, *, default: int, low: int, high: int, label: str) -> int:
    if value is None or value == "":
        return default
    err_msg = f"{label}必须是整数（{low}~{high}）。"
    if isinstance(value, bool) or (isinstance(value, float) and (not math.isfinite(value) or not value.is_integer())):
        raise ValueError(err_msg)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as err:
        raise ValueError(err_msg) from err
    if not low <= parsed <= high:
        raise ValueError(f"{label}必须在 {low}~{high} 之间。")
    return parsed


def _parse_float(value, *, default: float, low: float, high: float, label: str) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是数字（{low:g}~{high:g}）。")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{label}必须是数字（{low:g}~{high:g}）。") from err
    if not math.isfinite(parsed) or not low <= parsed <= high:
        raise ValueError(f"{label}必须在 {low:g}~{high:g} 之间。")
    return parsed


def _parse_bool(value, *, default: bool, label: str) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and (low := value.strip().lower()) in ("true", "1", "yes", "y", "on", "false", "0", "no", "n", "off"):
        return low in ("true", "1", "yes", "y", "on")
    raise ValueError(f"{label}必须是布尔值。")


def parse_river_fishing_params(raw) -> RiverFishingConfig:
    """解析并校验 `maapetit.river_fishing` 的动作参数。"""
    params = parse_custom_param(raw, "河流巡逻自动钓鱼参数")
    nav_mode = str(params.get("nav_mode") or "none").strip().lower()
    if nav_mode not in VALID_NAV_MODES:
        raise ValueError(f"不支持的出发定位模式「{nav_mode}」，仅支持 none / house / facility / resident。")
    patrol_mode = str(params.get("patrol_mode") or "by_catches").strip().lower()
    if patrol_mode not in VALID_PATROL_MODES:
        raise ValueError(f"不支持的巡逻模式「{patrol_mode}」，仅支持 by_catches / single_pass / one_way。")
    return RiverFishingConfig(
        max_catches=_parse_int(params.get("max_catches"), default=50, low=0, high=500, label="计划钓获条数"),
        bite_timeout=_parse_float(params.get("bite_timeout"), default=18.0, low=8.0, high=40.0, label="咬钩超时（秒）"),
        reel_timeout=_parse_float(params.get("reel_timeout"), default=45.0, low=15.0, high=60.0, label="收线超时（秒）"),
        auto_eat=_parse_bool(params.get("auto_eat"), default=True, label="自动吃食物"),
        record_harvest=_parse_bool(params.get("record_harvest"), default=True, label="记录渔获"),
        river_offset_px=_parse_float(params.get("river_offset_px"), default=120.0, low=70.0, high=220.0, label="河岸偏移像素"),
        nav_mode=nav_mode,
        nav_target=str(params.get("nav_target") or "").strip(),
        patrol_mode=patrol_mode,
        patrol_minutes=_parse_float(params.get("patrol_minutes"), default=8.0, low=0.0, high=180.0, label="单趟限时（分钟）"),
        auto_find_river=_parse_bool(params.get("auto_find_river"), default=True, label="自动向内陆寻河"),
    )


def _river_fish_cb(frame, ocean_mask=None):
    from river_vision import detect_river_fish_shadows
    return detect_river_fish_shadows(frame, water_mask=ocean_mask)


def _compute_far_river_fish_steer(fishes, ahead_water_ratio: float) -> int:
    """对 `460 < dist <= 610` 且 `105 <= cy <= 555` 的清晰远距河鱼给出温和靠岸偏转（前方水占比 >0.25 禁偏防下水）。"""
    if ahead_water_ratio > 0.25:
        return 0
    far_cands = [
        f for f in fishes
        if 105.0 <= f.cy <= 555.0 and 460.0 < f.dist_to_player <= 610.0
    ]
    if not far_cands:
        return 0
    tgt = min(far_cands, key=lambda f: f.dist_to_player)
    return int(max(-110, min(110, round((float(tgt.cx) - 640.0) * 0.20))))


def _should_count_river_turnaround(
    true_turnarounds: int,
    walk_time: float,
    last_true_turn_wt: float | None,
    *,
    min_first_walk_s: float = 5.0,
    min_interval_walk_s: float = 15.0,
) -> bool:
    """判定本次巡河折返是否计入有效往返次数，阻断起步原地或入海口短时乒乓连计 2 次折返。"""
    if true_turnarounds <= 0:
        return walk_time >= min_first_walk_s
    if last_true_turn_wt is None:
        return True
    return (walk_time - last_true_turn_wt) >= min_interval_walk_s


def _is_river_fish_ready_to_cast(f) -> bool:
    """判定河鱼影是否进入可停步抛竿区（收紧顶缘 y>=150 拦截屋后远端桥影/水波，保留 y>=165 真鱼影）。"""
    return f.cy >= 150.0 and (
        (f.cy >= 165.0 and f.dist_to_player <= 460.0)
        or f.dist_to_player <= 380.0
    )


def _navigate_to_anchor(runtime, config: RiverFishingConfig) -> None:
    """可选前置寻路：按房屋/设施/友邻追踪前往河边锚点，失败仅提示后继续原地扫视。"""
    if config.nav_mode == "none":
        return
    category = NAV_MODE_CATEGORIES[config.nav_mode]
    if not config.nav_target:
        runtime.log(f"【河流巡逻钓鱼】已选择先前往「{category}」附近，但未填写锚点名称，直接尝试原地扫视找河。")
        return

    from navigation.beacon_nav import BeaconNavigator, start_map_tracking
    from navigation.models import GameWindowClosed, NavigationError
    from task_control import TaskStopped

    # 友邻 OCR 别名表随 PR #33 合入 daily.catalog；存在时自动启用，缺失时退回原名称以解耦两 PR。
    candidates_fn = getattr(_daily_catalog, "resident_name_candidates", None)
    candidates = (
        tuple(candidates_fn(config.nav_target))
        if config.nav_mode == "resident" and callable(candidates_fn)
        else (config.nav_target,)
    )
    primary, aliases = candidates[0], candidates[1:]
    runtime.log(f"【河流巡逻钓鱼】通过地图「{category}」前往河边锚点「{primary}」……")
    try:
        try:
            tracked = bool(start_map_tracking(runtime, primary, category=category, **({"aliases": aliases} if aliases else {})))
        except TypeError:
            tracked = any(start_map_tracking(runtime, name, category=category) for name in candidates if not runtime.stopped)
        if not tracked:
            runtime.log(f"【河流巡逻钓鱼】未能在地图「{category}」追踪到「{primary}」，尝试原地扫视找河。")
            return
        nav = BeaconNavigator(runtime)
        try:
            ok = nav.navigate_to(primary, timeout_s=70.0, **({"aliases": aliases} if aliases else {}))
        except TypeError:
            ok = nav.navigate_to(primary, timeout_s=70.0)
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【河流巡逻钓鱼】前置寻路「{primary}」异常（{err}），降级为原地扫视找河。")
        return
    if ok:
        runtime.log(f"【河流巡逻钓鱼】已到达「{primary}」附近，开始压低视角寻找河面。")
    else:
        runtime.log(f"【河流巡逻钓鱼】前往「{primary}」超时未贴近，尝试就地扫视找河。")


def _scan_for_river_side(runtime, segment_fn, side_fn, relative_camera_fn, *, beach_check_fn=None) -> str | None:
    """当前视野未见内陆河面时执行 1 圈 360° 水平扫视（10 步 × dx=220），跳过海滩/大海画面。"""
    for step in range(11):
        if runtime.stopped:
            return None
        if step > 0:
            relative_camera_fn(runtime.controller, 220, 0)
            runtime.sleep(0.14)
        frame = runtime.capture()
        if beach_check_fn is not None and beach_check_fn(frame):
            continue
        if (side := side_fn(frame, water_mask=segment_fn(frame))) is not None:
            return side
    return None


def _auto_find_inland_river(
    runtime,
    adapter,
    *,
    relative_camera_fn,
    segment_fn,
    side_fn,
    beach_check_fn,
    pitch_down_fn,
    jump_check_fn,
) -> tuple[str | None, int]:
    """基于 `M` 大地图拓扑自动寻河（告别盲走 28s）；到达最近河岸锚点后再短距离补步扫河。

    流程：
    1. 抬回平视俯角，打开 `M` 大地图提取全季节内陆河道（剥离外圈大海），扫描 `房屋`/`友邻`
       槽位选出距真实河道最近的锚点（跳过海边栈桥「艾莎莎尼」），由 `BeaconNavigator` 导航过去。
    2. 到达后压低俯角 360° 扫河；若大地图暂未识别到河道，兜底追踪「房屋」首槽。
    3. 若抵达锚点后仍差几步被房/树遮挡（或大地图不可用），仅执行最多 12s 受控短距离背海推进扫河。
    返回 `(water_side_or_None, max_observed_map_river_px)`。
    """
    import numpy as np
    from coastal_patrol import tap_jump_key, track_first_house_slot
    from coastal_vision import detect_ocean_side
    from navigation.beacon_nav import BeaconNavigator
    from navigation.map_river_nav import navigate_to_nearest_river_anchor
    from navigation.models import GameWindowClosed, NavigationError
    from task_control import TaskStopped

    adapter.release()
    # 1. 优先通过大地图真实河道选点导航（绝不按 F 对话/进屋）。
    runtime.log("【河流巡逻钓鱼】当前视野未见内陆河面，打开大地图（M）定位最近河岸锚点……")
    for _ in range(3):
        if runtime.stopped:
            return (None, 0)
        relative_camera_fn(runtime.controller, 0, -240)
        runtime.sleep(0.05)

    max_map_river_px = 0
    nav_res = None
    nav_arrived = False
    try:
        nav_res, max_map_river_px = navigate_to_nearest_river_anchor(runtime, timeout_s=75.0)
        nav_arrived = nav_res is not None and bool(getattr(nav_res, "arrived", False))
        if not nav_arrived and not runtime.stopped:
            if nav_res is None:
                runtime.log(
                    f"【河流巡逻钓鱼】大地图未定位到可用河岸锚点（map_river_px={max_map_river_px}），"
                    "改试追踪地图「房屋」首槽前往岛屿中腹……"
                )
            else:
                runtime.log(
                    f"【河流巡逻钓鱼】前往大地图河岸锚点「{nav_res.candidate.name}」超时未到达，"
                    "改试追踪地图「房屋」首槽前往岛屿中腹……"
                )
            house_name = track_first_house_slot(runtime)
            if house_name and not runtime.stopped:
                BeaconNavigator(runtime).navigate_to(house_name, timeout_s=65.0)
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【河流巡逻钓鱼】大地图寻河异常（{err}），降级为短距离受控扫河。")
    finally:
        adapter.release()

    if runtime.stopped:
        return (None, max_map_river_px)
    pitch_down_fn()
    if (side := _scan_for_river_side(runtime, segment_fn, side_fn, relative_camera_fn, beach_check_fn=beach_check_fn)) is not None:
        if nav_arrived and nav_res is not None:
            runtime.log(
                f"【河流巡逻钓鱼】已通过大地图锚点「{nav_res.candidate.name}」抵达河边并识别到内陆河面。"
            )
        return (side, max_map_river_px)

    # 2. 锚点附近若仍被房屋/树冠略微遮挡，仅做最多 12s 受控补步推进（遇海滩立刻转向背海）。
    frame0 = runtime.capture()
    ocean_side = detect_ocean_side(frame0)
    if ocean_side is not None:
        turn_dx = -540 if ocean_side == "right" else 540
        relative_camera_fn(runtime.controller, turn_dx, 0)
        runtime.sleep(0.14)
        runtime.log(
            f"【河流巡逻钓鱼】检测到靠近海边（海面在{'右' if ocean_side == 'right' else '左'}侧），"
            "背海短距离补步寻河（最多 12s）……"
        )
    else:
        hint = f"（大地图提示河在{nav_res.candidate.direction_cn}侧）" if nav_res is not None else ""
        runtime.log(f"【河流巡逻钓鱼】锚点 360° 暂未直视河面{hint}，短距离补步寻河（最多 12s）……")

    bindings = getattr(adapter, "bindings", {}) or {}
    fwd_b, jump_b = bindings.get("forward"), bindings.get("jump")
    strafe_keys = (bindings.get("left"), bindings.get("right"))
    prev_f = runtime.capture()
    deadline = task_time.monotonic() + 12.0
    strafe_idx = 0
    if fwd_b is not None:
        adapter._down(fwd_b)
        try:
            while not runtime.stopped and task_time.monotonic() < deadline:
                runtime.sleep(0.95)
                if runtime.stopped:
                    return (None, max_map_river_px)
                curr_f = runtime.capture()
                if jump_check_fn(curr_f):
                    tap_jump_key(adapter, jump_b)
                if beach_check_fn(curr_f):
                    # 遇海滩立即停步掉头背海，避免往海岸/海里乱撞（右海向左负转、左海向右正转）。
                    adapter._up(fwd_b)
                    b_side = detect_ocean_side(curr_f)
                    relative_camera_fn(runtime.controller, -540 if b_side == "right" else 540, 0)
                    runtime.sleep(0.14)
                    prev_f = runtime.capture()
                    if not runtime.stopped:
                        adapter._down(fwd_b)
                    continue
                side = side_fn(curr_f, water_mask=segment_fn(curr_f))
                if side is not None:
                    runtime.log("【河流巡逻钓鱼】补步推进已识别到内陆河面，开始巡河钓鱼。")
                    return (side, max_map_river_px)
                diff = float(np.mean(np.abs(curr_f[180:560, 240:1040].astype(np.float32) - prev_f[180:560, 240:1040].astype(np.float32))))
                prev_f = curr_f
                if diff < 1.8:
                    adapter._up(fwd_b)
                    sb = strafe_keys[strafe_idx % 2]
                    strafe_idx += 1
                    if sb is not None:
                        adapter._down(sb)
                        try:
                            adapter.wait(0.80, restore=False)
                        finally:
                            adapter._up(sb)
                    if not runtime.stopped:
                        adapter._down(fwd_b)
        finally:
            adapter._up(fwd_b)

    if runtime.stopped:
        return (None, max_map_river_px)
    side = _scan_for_river_side(runtime, segment_fn, side_fn, relative_camera_fn, beach_check_fn=beach_check_fn)
    return (side, max_map_river_px)


@agent_action("maapetit.river_fishing")
class RiverFishingAction(CustomAction):
    """Autonomous top-down inland river / lake patrol auto-fishing loop."""

    def _pitch_to_top_down(self, runtime, adapter, relative_camera_fn, *, steps: int = 7, dy_step: int = 200) -> None:
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            relative_camera_fn(runtime.controller, 0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.12)

    def _verify_fish_multi_angle(self, runtime, adapter, water_side: str, relative_camera_fn, segment_fn, detect_fn):
        """向水侧轻偏 ±70 二次确认河鱼鱼影，抑制水面瞬时反光误抛。"""
        adapter.check()
        yaw = -70 if water_side == "left" else 70
        relative_camera_fn(runtime.controller, yaw, 0)
        runtime.sleep(0.12)
        frame = runtime.capture()
        fishes = [
            f for f in detect_fn(frame, water_mask=segment_fn(frame))
            if 105.0 <= f.cy <= 565.0 and f.dist_to_player <= 490.0
        ]
        if fishes:
            return (fishes[0], yaw)
        relative_camera_fn(runtime.controller, -yaw, 0)
        runtime.sleep(0.08)
        return (None, 0)

    def _turn_around(
        self,
        runtime,
        adapter,
        old_side: str,
        *,
        offset_px: float,
        relative_camera_fn,
        segment_fn,
        bank_fn,
        leaving_beach: bool = False,
        beach_check_fn=None,
        ocean_side_fn=None,
        ahead_water_fn=None,
    ) -> str:
        """遇桥梁 / 瀑布 / 尽头 / 入海口时后退并旋转折返巡河；`leaving_beach=True` 时严格背海限步并受控内陆脱离。"""
        adapter.release()
        back_b = adapter.bindings.get("backward")
        back_s = 0.90 if leaving_beach else 0.85
        if back_b is not None:
            adapter._down(back_b)
            try:
                adapter.wait(back_s, restore=False)
            finally:
                adapter._up(back_b)
        new_side = "right" if old_side == "left" else "left"
        if runtime.stopped:
            return new_side

        if not leaving_beach:
            turn_sign = -1 if old_side == "left" else 1
            for step in range(1, 11):
                if runtime.stopped:
                    return new_side
                relative_camera_fn(runtime.controller, turn_sign * 210, 0)
                runtime.sleep(0.085)
                if step >= 3:
                    frame = runtime.capture()
                    bank = bank_fn(frame, new_side, desired_offset_px=offset_px, water_mask=segment_fn(frame))
                    if bank.has_ahead_coast and bank.steer_err_x is not None and abs(bank.steer_err_x) <= 155.0:
                        break
            self._pitch_to_top_down(runtime, adapter, relative_camera_fn, steps=3, dy_step=160)
            runtime.log(f"【河流巡逻钓鱼】检测到河道尽头/桥梁/障碍，已掉头反向巡河（河面位于{'右侧' if new_side == 'right' else '左侧'}）。")
            return new_side

        # 入海口脱离：优先按动态海侧严格背海旋转；海侧未检出时顺沿 lost_ticks=1..3 的背水侧方向继续转，避免抵消前 3 步回到面海。
        oc_side = ocean_side_fn(runtime.capture()) if callable(ocean_side_fn) else None
        if oc_side == "left":
            turn_sign = 1
        elif oc_side == "right":
            turn_sign = -1
        else:
            turn_sign = 1 if old_side == "left" else -1

        used_steps = 0
        for step in range(1, 7):
            if runtime.stopped:
                return new_side
            relative_camera_fn(runtime.controller, turn_sign * 195, 0)
            used_steps = step
            runtime.sleep(0.085)
            if step >= 3:
                frame = runtime.capture()
                still_beach = bool(beach_check_fn(frame)) if callable(beach_check_fn) else False
                if not still_beach:
                    bank = bank_fn(frame, new_side, desired_offset_px=offset_px, water_mask=segment_fn(frame))
                    if bank.has_ahead_coast and bank.steer_err_x is not None and abs(bank.steer_err_x) <= 155.0:
                        break

        self._pitch_to_top_down(runtime, adapter, relative_camera_fn, steps=3, dy_step=160)
        fwd_b = adapter.bindings.get("forward")
        walked_s = 0.0
        cleared_beach_once = False
        if fwd_b is not None and not runtime.stopped:
            step_s = 0.45
            for _ in range(6):
                if runtime.stopped:
                    break
                wf = runtime.capture()
                if callable(ahead_water_fn) and float(ahead_water_fn(wf)) > 0.28:
                    break
                if walked_s >= (1.35 - 1e-6) and cleared_beach_once:
                    break
                if not (bool(beach_check_fn(wf)) if callable(beach_check_fn) else False):
                    cleared_beach_once = True
                adapter._down(fwd_b)
                try:
                    adapter.wait(step_s, restore=False)
                finally:
                    adapter._up(fwd_b)
                walked_s += step_s

        runtime.log(
            f"【河流巡逻钓鱼】已从海滩/入海口背海掉头（{used_steps} 步）并向内陆脱离 {walked_s:.2f}s，"
            f"反向巡河（河面位于{'右侧' if new_side == 'right' else '左侧'}）。"
        )
        return new_side

    def run(self, context, argv):
        from .coastal_fishing import CoastalFishingAction
        from coastal_vision import (
            CoastalVision,
            aim_and_cast_reticle,
            detect_ocean_side,
            extract_shore_features,
            match_shore_progress,
            segment_coastal_shore_water,
        )
        from daily.exploration import DialogueDetector
        from daily.runtime import Runtime
        from fishing_vision import BAG_FULL_KEYWORDS, CENTER_TOAST_ROI, FishingVision, ensure_fishing_rod_equipped, format_harvest_summary
        from food_vision import FoodVision
        from illuminant import TemporalIlluminantEMA
        from jump_vision import has_jump_prompt
        from navigation.controller import relative_camera
        from coastal_patrol import ahead_corridor_water_ratio, check_patrol_pass_done
        from river_vision import analyze_river_bank, describe_river_scene, detect_river_fish_shadows, detect_river_side, is_coastal_beach_scene, river_scene_motion, segment_river_water

        runtime = Runtime(context)
        try:
            config = parse_river_fishing_params(argv.custom_action_param)
        except ValueError as err:
            runtime.log(f"【河流巡逻钓鱼】参数无效：{err}")
            return False

        fishing_vision = FishingVision()
        coastal_vision = CoastalVision()
        if not fishing_vision.bite_ready or not coastal_vision.reticle_ready:
            runtime.log("【河流巡逻钓鱼】缺少咬钩或抛竿落点模板，无法启动。")
            return False

        detector, food_vision = DialogueDetector(), FoodVision()
        illuminant_ema = TemporalIlluminantEMA(alpha=0.08, max_step_ratio=0.15)
        helper = CoastalFishingAction.__new__(CoastalFishingAction)
        adapter = runtime._foreground_input()
        fwd_b, jump_b = adapter.bindings.get("forward"), adapter.bindings.get("jump")
        casts = catches = eats = exhausted_recoveries = turnarounds = true_turnarounds = stuck_spin_turns = stall_ticks = lost_ticks = fish_streak = fish_miss_grace = retract_attempts = 0
        last_true_turn_wt: float | None = None
        harvest_counts: Counter[str] = Counter()
        walking = place_warned = clamped_retry_used = mid_auto_find_used = False
        walk_time = last_turn_walk_time = prev_motion_at = last_bag_at = last_jump_at = skip_fish_until = last_err_x = bridge_glide_until = retract_cooldown_until = 0.0
        prev_motion_frame, place_history, last_place_wt = None, [], -1.0

        def _invoke_auto_find() -> tuple[str | None, int]:
            return _auto_find_inland_river(
                runtime, adapter, relative_camera_fn=relative_camera,
                segment_fn=segment_river_water, side_fn=detect_river_side,
                beach_check_fn=is_coastal_beach_scene,
                pitch_down_fn=lambda: self._pitch_to_top_down(runtime, adapter, relative_camera, steps=7, dy_step=200),
                jump_check_fn=has_jump_prompt,
            )

        def _log_no_river_abort(prefix: str, map_px: int) -> None:
            diag = describe_river_scene(runtime.capture())
            map_note = f", map_river_px={map_px}" if map_px >= 0 else ""
            runtime.log(
                f"{prefix}"
                f"（诊断：mode={diag.get('mode')}, cast={diag.get('cast_type')}({diag.get('cast_strength', 0):.2f}), "
                f"wb={diag.get('wb_applied')}, water={diag.get('water_ratio', 0)*100:.1f}%, "
                f"snow={diag.get('snow_ratio', 0)*100:.1f}%, grass={diag.get('grass_ratio', 0)*100:.1f}%, "
                f"sand={diag.get('sand_ratio', 0)*100:.1f}%, beach={diag.get('is_beach')}{map_note}）"
            )

        def _strafe_escape(attempt: int, delta_wt: float) -> None:
            """连续原地折返时向左右交替侧移 + 受控微步前移绕过房屋/障碍，全程 try/finally 释键且禁下水。"""
            if runtime.stopped:
                return
            s_dir = "right" if attempt == 1 else "left"
            s_dur, f_dur = (1.2, 1.6) if attempt == 1 else (1.4, 1.8)
            runtime.log(
                f"【河流巡逻钓鱼】连续原地折返（第 {attempt} 次，增量 {delta_wt:.1f}s < 1.5s），"
                f"尝试侧移绕过房屋/障碍贴近河岸（{'右' if s_dir == 'right' else '左'}移 {s_dur:.1f}s + 前移 {f_dur:.1f}s）。",
                detail=True,
            )
            sb = adapter.bindings.get(s_dir)
            if sb is not None and not runtime.stopped:
                adapter._down(sb)
                try:
                    adapter.wait(s_dur, restore=False)
                finally:
                    adapter._up(sb)
            if fwd_b is not None and not runtime.stopped:
                def _water_ahead() -> float:
                    ef = runtime.capture()
                    return max(
                        ahead_corridor_water_ratio(segment_river_water(ef, ref_bgr=illuminant_ema.ref_bgr)),
                        ahead_corridor_water_ratio(segment_coastal_shore_water(ef)),
                    )

                rem = f_dur
                if _water_ahead() <= 0.28 and not runtime.stopped:
                    adapter._down(fwd_b)
                    try:
                        while rem > 1e-6 and not runtime.stopped:
                            step_s = min(0.4, rem)
                            adapter.wait(step_s, restore=False)
                            rem -= step_s
                            if rem > 1e-6 and not runtime.stopped and _water_ahead() > 0.28:
                                break
                    finally:
                        adapter._up(fwd_b)

        def _do_turn(cur_side: str, *, leaving_beach: bool = False) -> str | None:
            nonlocal walking, turnarounds, true_turnarounds, stuck_spin_turns, last_true_turn_wt, last_turn_walk_time, mid_auto_find_used
            nonlocal lost_ticks, stall_ticks, place_warned, prev_motion_frame, stall_grace_until, bridge_glide_until, clamped_retry_used, last_pitch_at
            walking = False
            bridge_glide_until = 0.0
            clamped_retry_used = False
            turn_kwargs = {}
            if leaving_beach:
                turn_kwargs = {
                    "leaving_beach": True,
                    "beach_check_fn": lambda f: is_coastal_beach_scene(f, ref_bgr=illuminant_ema.ref_bgr),
                    "ocean_side_fn": lambda f: detect_ocean_side(f, ocean_mask=segment_coastal_shore_water(f)),
                    "ahead_water_fn": lambda f: max(
                        ahead_corridor_water_ratio(segment_river_water(f, ref_bgr=illuminant_ema.ref_bgr)),
                        ahead_corridor_water_ratio(segment_coastal_shore_water(f)),
                    ),
                }
            nxt = self._turn_around(
                runtime, adapter, cur_side, offset_px=config.river_offset_px,
                relative_camera_fn=relative_camera, segment_fn=segment_river_water, bank_fn=analyze_river_bank,
                **turn_kwargs,
            )
            turnarounds += 1
            if _should_count_river_turnaround(true_turnarounds, walk_time, last_true_turn_wt):
                true_turnarounds += 1
                last_true_turn_wt = walk_time
            elif true_turnarounds <= 0:
                runtime.log(
                    f"【河流巡逻钓鱼】起步累计仅步行 {walk_time:.1f}s < 5.0s，本次折返不计入往返完成次数。",
                    detail=True,
                )
            else:
                dt_wt = walk_time - (last_true_turn_wt if last_true_turn_wt is not None else 0.0)
                runtime.log(
                    f"【河流巡逻钓鱼】距上次有效折返仅步行 {dt_wt:.1f}s < 15.0s，本次折返不计入往返完成次数。",
                    detail=True,
                )
            lost_ticks = stall_ticks = 0
            place_history.clear()
            place_warned, prev_motion_frame = False, None
            stall_grace_until = task_time.monotonic() + 3.5
            walk_delta = walk_time - last_turn_walk_time
            last_turn_walk_time = walk_time
            if walk_time < 3.0 or walk_delta < 1.5:
                stuck_spin_turns += 1
            else:
                stuck_spin_turns = 0
            # 原地空转脱困与自动寻河兜底：
            # - 起步 walk_time < 3.0：连转 >= 2 次直接触发 1 次 M 地图自动寻河；
            # - 巡中 walk_time >= 3.0 且相邻折返增量 < 1.5s：第 1/2 次先左右侧移绕屋，第 3 次触发 1 次 M 地图寻河；
            # - 寻河已用过或未启用且连转 >= 5 次：记录诊断并安全退出，杜绝原地空转耗满限时。
            need_auto_find = (
                (walk_time < 3.0 and stuck_spin_turns >= 2)
                or (walk_time >= 3.0 and stuck_spin_turns >= 3)
            )
            if walk_time >= 3.0 and stuck_spin_turns in (1, 2) and not runtime.stopped:
                _strafe_escape(stuck_spin_turns, walk_delta)
                stall_grace_until = task_time.monotonic() + 3.5
            elif need_auto_find and config.auto_find_river and not mid_auto_find_used and not runtime.stopped:
                mid_auto_find_used = True
                runtime.log(
                    f"【河流巡逻钓鱼】累计步行 {walk_time:.1f}s（本次增量 {walk_delta:.1f}s）内已连续折返 {stuck_spin_turns} 次，"
                    "触发 M 地图自动寻河兜底前往最近内陆河岸锚点……"
                )
                new_side, mid_map_px = _invoke_auto_find()
                if runtime.stopped:
                    return None
                if new_side is not None:
                    illuminant_ema.update(runtime.capture())
                    lost_ticks = stall_ticks = stuck_spin_turns = 0
                    last_turn_walk_time = walk_time
                    place_history.clear()
                    place_warned, prev_motion_frame = False, None
                    now_after = task_time.monotonic()
                    stall_grace_until = now_after + 3.5
                    last_pitch_at = now_after
                    runtime.log(
                        f"【河流巡逻钓鱼】巡中自动寻河成功，河面位于{'左侧' if new_side == 'left' else '右侧'}，恢复正常巡河。"
                    )
                    return new_side
                _log_no_river_abort(
                    "【河流巡逻钓鱼】巡中自动寻河未定位到内陆河面，提前安全停止以避免原地空转。",
                    mid_map_px,
                )
                return None
            elif (mid_auto_find_used or not config.auto_find_river) and stuck_spin_turns >= 5 and not runtime.stopped:
                _log_no_river_abort(
                    f"【河流巡逻钓鱼】累计步行 {walk_time:.1f}s（增量 {walk_delta:.1f}s）连续原地折返 {stuck_spin_turns} 次未能脱困，提前安全停止。",
                    -1,
                )
                return None
            return nxt

        try:
            _navigate_to_anchor(runtime, config)
            if runtime.stopped:
                return False
            # 到达河边后再自动切钓竿（避免赶路阶段误呼出轮盘；模板缺失或已持竿时安全返回 True）。
            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False
            self._pitch_to_top_down(runtime, adapter, relative_camera, steps=7, dy_step=200)
            if runtime.stopped:
                return False
            map_river_px = -1
            water_side = _scan_for_river_side(
                runtime, segment_river_water, detect_river_side, relative_camera,
                beach_check_fn=is_coastal_beach_scene,
            )
            confirmed_frame = None
            if water_side is not None and not runtime.stopped:
                # 启动二次确认：用临时 EMA 试算 ref_bgr（未通过绝不污染主 illuminant_ema），
                # 同步校验 raw 与 ref_bgr 占比均 >= 2.5% 且非海滩，过滤单帧边缘误判与冷暮色偏回落。
                chk_frame = runtime.capture()
                probe_ema = TemporalIlluminantEMA(alpha=0.08, max_step_ratio=0.15)
                probe_ema.update(chk_frame)
                probe_ref = probe_ema.ref_bgr
                try:
                    chk_is_beach = bool(is_coastal_beach_scene(chk_frame, ref_bgr=probe_ref))
                except TypeError:
                    chk_is_beach = bool(is_coastal_beach_scene(chk_frame))
                raw_roi = segment_river_water(chk_frame)[110:600, :]
                raw_ratio = float((raw_roi > 0).mean()) if raw_roi.size else 0.0
                try:
                    ref_roi = segment_river_water(chk_frame, ref_bgr=probe_ref)[110:600, :]
                except TypeError:
                    ref_roi = raw_roi
                ref_ratio = float((ref_roi > 0).mean()) if ref_roi.size else 0.0
                if chk_is_beach or raw_ratio < 0.025 or ref_ratio < 0.025:
                    runtime.log(
                        f"【河流巡逻钓鱼】启动二次确认未通过（beach={chk_is_beach}, "
                        f"raw_ratio={raw_ratio*100:.1f}%, ref_ratio={ref_ratio*100:.1f}%，阈值>=2.5%），"
                        "放弃单帧边缘误判并转入自动寻河。",
                        detail=True,
                    )
                    water_side = None
                else:
                    confirmed_frame = chk_frame
            if water_side is None and config.auto_find_river and not runtime.stopped:
                water_side, map_river_px = _invoke_auto_find()
            if water_side is None:
                _log_no_river_abort(
                    "【河流巡逻钓鱼】未识别到内陆河面，请站在河流/湖泊岸边或填写河边房屋/设施/友邻名称后重试。",
                    map_river_px,
                )
                return False
            init_frame = confirmed_frame if confirmed_frame is not None else runtime.capture()
            illuminant_ema.update(init_frame)
            init_diag = describe_river_scene(init_frame, ref_bgr=illuminant_ema.ref_bgr)
            goal_note = "无限巡逻" if config.max_catches == 0 else f"目标 {config.max_catches} 条"
            mode_note = f"，模式={config.patrol_mode}" if config.patrol_mode != "by_catches" else ""
            runtime.log(
                f"【河流巡逻钓鱼】启动（{goal_note}{mode_note}，季节分支={init_diag.get('mode')}，"
                f"色温={init_diag.get('cast_type')}，河面位于{'左侧' if water_side == 'left' else '右侧'}，"
                f"占比 {init_diag.get('water_ratio', 0)*100:.1f}%，偏移 {config.river_offset_px:.0f}px）。"
            )
            patrol_start_at = task_time.monotonic()
            last_loop_at = last_pitch_at = patrol_start_at
            stall_grace_until = last_loop_at + 2.0

            while not runtime.stopped:
                if config.max_catches > 0 and catches >= config.max_catches:
                    break
                if (pass_reason := check_patrol_pass_done(
                    config.patrol_mode,
                    true_turnarounds=true_turnarounds,
                    elapsed_s=task_time.monotonic() - patrol_start_at,
                    patrol_minutes=config.patrol_minutes,
                )) is not None:
                    runtime.log(f"【河流巡逻钓鱼】{pass_reason}，正常交棒结束。")
                    break
                adapter.check()
                frame = runtime.capture()
                now = task_time.monotonic()
                if walking:
                    walk_time += max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now

                if now - last_bag_at >= 3.0:
                    last_bag_at = now
                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        runtime.log("【河流巡逻钓鱼】检测到背包已满，安全停止。")
                        break

                dlg = detector.detect(frame)
                if dlg is not None and dlg.kind != "choice":
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    continue

                can_cont, eat_inc, frame = helper._ensure_stamina(runtime, adapter, food_vision, frame, auto_eat=config.auto_eat)
                eats += eat_inc
                if not can_cont:
                    break
                if eat_inc > 0:
                    walking, prev_motion_frame, stall_ticks = False, None, 0
                    place_history.clear()
                # 鱼线残留防卡竿守卫：先关闭意外滞留的大地图，且仅当确认右移抛线钓竿轮廓时才点左键补收竿。
                if fishing_vision.tool_tab_ready and now >= retract_cooldown_until and not fishing_vision.is_tool_visible(frame):
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(0.18)
                    rechk = runtime.capture()
                    if not runtime.stopped:
                        from navigation.beacon_nav import VK_M, _is_map_open
                        from river_vision import is_map_overlay_frame as _is_map_bar

                        if _is_map_bar(rechk) and _is_map_open(runtime, rechk):
                            runtime.log("【河流巡逻钓鱼】检测到 M 地图意外滞留，先自动关闭地图恢复巡河。", detail=True)
                            # 优先按 VK_M 关图；仅当 OCR 明确确认仍在地图界面时才点 (1222, 40)，防误点 E 背包。
                            runtime.press_key(VK_M, post_delay=0.38)
                            after_m = runtime.capture() if not runtime.stopped else None
                            if (
                                after_m is not None
                                and _is_map_bar(after_m)
                                and _is_map_open(runtime, after_m)
                            ):
                                runtime.click(1222, 40, post_delay=0.32)
                            prev_motion_frame, stall_ticks, fish_streak = None, 0, 0
                            continue
                    cast_icon_ok = (
                        (not getattr(fishing_vision, "rod_action_ready", False))
                        or (
                            callable(getattr(fishing_vision, "is_line_cast_icon_visible", None))
                            and fishing_vision.is_line_cast_icon_visible(rechk)
                        )
                    )
                    if (
                        not runtime.stopped
                        and detector.detect(rechk) is None
                        and not fishing_vision.is_tool_visible(rechk)
                        and cast_icon_ok
                    ):
                        if retract_attempts < 2:
                            retract_attempts += 1
                            runtime.log("【河流巡逻钓鱼】检测到鱼线仍处于抛出状态，先自动收竿再继续巡河。", detail=True)
                            adapter.click_mouse(0, seconds=0.08)
                            wait_end = task_time.monotonic() + 1.80
                            while task_time.monotonic() < wait_end and not runtime.stopped:
                                runtime.sleep(0.15)
                                if fishing_vision.is_tool_visible(runtime.capture()):
                                    retract_attempts = 0
                                    break
                            prev_motion_frame, stall_ticks, fish_streak = None, 0, 0
                            continue
                        runtime.log("【河流巡逻钓鱼】连续 2 次补收竿后仍未见工具徽章，暂停 8s 检测继续巡逻。", detail=True)
                        retract_attempts = 0
                        retract_cooldown_until = task_time.monotonic() + 8.0
                elif fishing_vision.tool_tab_ready and fishing_vision.is_tool_visible(frame):
                    retract_attempts = 0
                if now - last_pitch_at >= 6.0:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_at = now
                if has_jump_prompt(frame) and now - last_jump_at >= 0.55:
                    adapter._down(jump_b)
                    try:
                        wall_time.sleep(0.05)
                    finally:
                        adapter._up(jump_b)
                    last_jump_at = now

                illuminant_ema.update(frame)
                cur_ref_bgr = illuminant_ema.ref_bgr
                if is_coastal_beach_scene(frame, ref_bgr=cur_ref_bgr):
                    # 巡河到达入海口海滩时拒绝把大海当成内陆河流，先松开前进键再计入丢失并折返回内陆。
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    fish_streak = 0
                    lost_ticks += 1
                    if lost_ticks >= 4:
                        runtime.log("【河流巡逻钓鱼】检测到已接近海滩/入海口，掉头返回内陆河段。", detail=True)
                        nxt_side = _do_turn(water_side, leaving_beach=True)
                        if nxt_side is None:
                            return False
                        water_side = nxt_side
                    else:
                        relative_camera(runtime.controller, 160 if water_side == "left" else -160, 0)
                        runtime.sleep(0.10)
                    continue

                water = segment_river_water(frame, ref_bgr=cur_ref_bgr)
                fishes = detect_river_fish_shadows(frame, water_mask=water, ref_bgr=cur_ref_bgr) if now >= skip_fish_until else []
                castable = [f for f in fishes if 105.0 <= f.cy <= 555.0 and f.dist_to_player <= 520.0]
                ready_to_cast = [f for f in castable if _is_river_fish_ready_to_cast(f)]
                if ready_to_cast:
                    fish_miss_grace = 0
                    fish_streak += 1
                    if fish_streak == 1 and walking:
                        # 首次发现河鱼先停步稳帧确认，防边走边漏掉贴岸/小鱼影（对齐上游 PR #16）。
                        adapter._up(fwd_b)
                        walking = False
                        prev_motion_frame = None
                        runtime.sleep(0.10)
                        continue
                    if fish_streak >= 2:
                        fish_streak = 0
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        def _seg_ema(f):
                            return segment_river_water(f, ref_bgr=illuminant_ema.ref_bgr)

                        def _det_ema(f, ocean_mask=None):
                            return detect_river_fish_shadows(f, water_mask=ocean_mask, ref_bgr=illuminant_ema.ref_bgr)

                        best_fish, verify_yaw = self._verify_fish_multi_angle(
                            runtime, adapter, water_side, relative_camera, _seg_ema,
                            lambda f, water_mask=None: detect_river_fish_shadows(f, water_mask=water_mask, ref_bgr=illuminant_ema.ref_bgr),
                        )
                        if best_fish is None:
                            skip_fish_until = task_time.monotonic() + 1.2
                            continue
                        aim_res = aim_and_cast_reticle(
                            runtime, adapter, coastal_vision, fishing_vision,
                            mode="strict", initial_target=best_fish, ocean_side=water_side,
                            water_segmenter=_seg_ema, fish_detector=_det_ema,
                            timeout_s=6.0,
                        )
                        if aim_res.status == "stopped" or runtime.stopped:
                            return False
                        if aim_res.status == "stamina":
                            cont, ate_ok, exhausted_recoveries = helper._try_fallback_eat(
                                runtime, food_vision, aim_res.frame, auto_eat=config.auto_eat,
                                exhausted_recoveries=exhausted_recoveries, reason="抛竿瞄准提示体力不足",
                            )
                            if ate_ok:
                                eats += 1
                                exhausted_recoveries = 0
                            if not cont:
                                break
                        elif aim_res.status in ("hit_cast", "fallback_cast"):
                            clamped_retry_used = False
                            casts += 1
                            stamina_state = [exhausted_recoveries]
                            # 传入 drop_xy=None 跳过 coastal_fishing.py 硬编码的
                            # segment_open_ocean 跑鱼检测，避免白天碧绿河面误判提前收竿。
                            outcome, eat_inc = helper._finish_cast_and_reel(
                                runtime, adapter, fishing_vision, detector, food_vision,
                                bite_timeout=config.bite_timeout, reel_timeout=config.reel_timeout,
                                auto_eat=config.auto_eat, record_harvest=config.record_harvest,
                                harvest_counts=harvest_counts, cast_idx=casts, drop_xy=None,
                                detect_reticle=(
                                    coastal_vision.detect_cast_reticle
                                    if coastal_vision.reticle_ready
                                    else None
                                ),
                                stamina_state=stamina_state,
                            )
                            exhausted_recoveries = stamina_state[0]
                            eats += eat_inc
                            if outcome == "stopped" or runtime.stopped:
                                return False
                            if outcome == "stop":
                                break
                            if outcome == "caught":
                                catches += 1
                                exhausted_recoveries = 0
                            else:
                                skip_fish_until = task_time.monotonic() + (0.45 if outcome == "escaped" else 1.8)
                        else:
                            if (
                                aim_res.status == "cancelled"
                                and fishing_vision.tool_tab_ready
                                and not runtime.stopped
                            ):
                                chk_c = getattr(aim_res, "frame", None)
                                if chk_c is None:
                                    chk_c = runtime.capture()
                                line_cast_fn = getattr(fishing_vision, "is_line_cast_icon_visible", None)
                                if (
                                    chk_c is not None
                                    and not runtime.stopped
                                    and not fishing_vision.is_tool_visible(chk_c)
                                    and callable(line_cast_fn)
                                    and line_cast_fn(chk_c)
                                ):
                                    runtime.log(
                                        "【河流巡逻钓鱼】取消瞄准后检测到鱼线仍已落水，立即补点左键收竿 1 次。",
                                        detail=True,
                                    )
                                    adapter.click_mouse(0, seconds=0.08)
                                    wait_end = task_time.monotonic() + 1.50
                                    while task_time.monotonic() < wait_end and not runtime.stopped:
                                        runtime.sleep(0.15)
                                        if fishing_vision.is_tool_visible(runtime.capture()):
                                            break
                            if (
                                getattr(aim_res, "cancel_reason", None) == "out_of_range"
                                or getattr(aim_res, "reason", "") == "clamped"
                            ) and not clamped_retry_used:
                                # 触达最大抛竿半径时先回正视角并朝河岸轻靠一小步重试 1 次（兼容无 reason 字段的 AimResult）。
                                clamped_retry_used = True
                                if verify_yaw:
                                    relative_camera(runtime.controller, -verify_yaw, 0)
                                    verify_yaw = 0
                                    runtime.sleep(0.08)
                                nudge_b = adapter.bindings.get("left" if water_side == "left" else "right")
                                if nudge_b is not None and not runtime.stopped:
                                    adapter._down(nudge_b)
                                    try:
                                        adapter.wait(0.28, restore=False)
                                    finally:
                                        adapter._up(nudge_b)
                                skip_fish_until = task_time.monotonic() + 0.25
                            else:
                                clamped_retry_used = False
                                skip_fish_until = task_time.monotonic() + 2.0
                        last_bag_at = 0.0
                        runtime.sleep(0.35)
                        if verify_yaw:
                            relative_camera(runtime.controller, -verify_yaw, 0)
                            runtime.sleep(0.08)
                        self._pitch_to_top_down(runtime, adapter, relative_camera, steps=3, dy_step=160)
                        prev_motion_frame, place_warned, stall_ticks = None, False, 0
                        place_history.clear()
                        stall_grace_until = task_time.monotonic() + 2.5
                        continue
                else:
                    if fish_streak > 0 and fish_miss_grace < 1:
                        fish_miss_grace += 1
                        runtime.sleep(0.08)
                        continue
                    fish_streak = 0
                    fish_miss_grace = 0
                    if now >= skip_fish_until and not castable:
                        clamped_retry_used = False

                bank = analyze_river_bank(frame, water_side, desired_offset_px=config.river_offset_px, water_mask=water)
                if bank.ocean_ratio < 0.02 or bank.steer_err_x is None:
                    # 经过窄桥/踏脚石遮挡河面时先保持直行最多 1.8s；到期先松前进键再原地搜河。
                    if walking and now < bridge_glide_until:
                        runtime.sleep(0.08)
                        continue
                    if walking and lost_ticks == 0 and bridge_glide_until == 0.0:
                        bridge_glide_until = now + 1.8
                        runtime.sleep(0.08)
                        continue
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                        prev_motion_frame = None
                    lost_ticks += 1
                    if lost_ticks >= 10:
                        nxt_side = _do_turn(water_side)
                        if nxt_side is None:
                            return False
                        water_side = nxt_side
                        continue
                    relative_camera(runtime.controller, -130 if water_side == "left" else 130, 0)
                    runtime.sleep(0.10)
                    continue
                lost_ticks = 0
                bridge_glide_until = 0.0

                err_x = bank.steer_err_x
                # 蜿蜒河道急弯门限 195px：原地转向对准河岸后再继续前走。
                if abs(err_x) > 195.0:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    relative_camera(runtime.controller, int(max(-260, min(260, round(err_x * 0.42)))), 0)
                    last_err_x = err_x
                    prev_motion_frame = None
                    runtime.sleep(0.10)
                    continue

                far_dx = _compute_far_river_fish_steer(fishes, ahead_corridor_water_ratio(water))
                if abs(far_dx) >= 12:
                    relative_camera(runtime.controller, far_dx, 0)
                elif abs(err_x) > 34.0:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 170.0) else 0.28
                    dx = int(max(-145, min(145, round(err_x * gain))))
                    if abs(dx) >= 12:
                        relative_camera(runtime.controller, dx, 0)
                last_err_x = err_x

                if not walking:
                    adapter._down(fwd_b)
                    walking, prev_motion_frame, prev_motion_at, stall_ticks = True, frame, now, 0
                # 巡河钓鱼保持普通步行（关闭自动奔跑），换取更高鱼影识别准确率与更少越界漏鱼。
                trigger_turn = False
                if now < stall_grace_until:
                    prev_motion_frame, prev_motion_at, last_place_wt = frame, now, walk_time
                    place_warned, stall_ticks = False, 0
                    place_history.clear()
                else:
                    if not place_history or (walk_time - last_place_wt) >= 0.85:
                        curr_feat = extract_shore_features(frame, ocean_mask=water)
                        stagnant = any(
                            (walk_time - ow) >= 2.4
                            and (m := match_shore_progress(of, curr_feat))[0]
                            and (m[2] / (walk_time - ow)) <= 20.0
                            for ow, of in place_history
                        )
                        if stagnant:
                            trigger_turn = place_warned
                            place_warned = True
                        else:
                            place_warned = False
                        place_history = [(ow, of) for ow, of in (*place_history, (walk_time, curr_feat)) if (walk_time - ow) <= 7.5]
                        last_place_wt = walk_time

                    if not trigger_turn and (now - prev_motion_at) >= 0.40:
                        motion = river_scene_motion(prev_motion_frame, frame, water_side=water_side, water_mask=water)
                        prev_motion_frame, prev_motion_at = frame, now
                        stall_ticks = stall_ticks + 1 if (motion < 1.8 or (not bank.has_ahead_coast and motion < 2.8)) else 0
                        trigger_turn = stall_ticks >= 5

                if trigger_turn:
                    nxt_side = _do_turn(water_side)
                    if nxt_side is None:
                        return False
                    water_side = nxt_side
                    continue

                runtime.sleep(0.08)
        finally:
            adapter.release()

        summary = format_harvest_summary(harvest_counts, catches) if (config.record_harvest and harvest_counts) else ""
        extra = f"；渔获：{summary}" if summary else ""
        runtime.log(f"【河流巡逻钓鱼】结束：抛竿 {casts} 次，钓获 {catches} 条，吃食物 {eats} 次，折返 {turnarounds} 次{extra}。")
        return True

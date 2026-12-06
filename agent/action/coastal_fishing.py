"""Top-down coastal patrol auto-fishing state machine for 《星布谷地》(Petit Planet).

Workflow:
1. Camera pitch lock (`最俯视视角`): Push camera pitch down to full top-down view and
   detect which side of the screen holds the deep ocean (`"left"` or `"right"`).
2. Coastline visual-servoing patrol (`沿海岸分界线巡逻`): Walk forward along the beach /
   shallow coral shoal while pure-pursuit camera yaw keeps the deep-water drop-off
   boundary aligned at a steady offset from screen center.
3. Fish spotting & closed-loop aiming (`鱼影发现与抛竿点闭环瞄准`):
   - Continuously scan open deep ocean for dark fish silhouettes and fish schools.
   - When a castable fish enters the mid-screen zone, stop walking and hold Left Mouse
     Button to reveal the 2D cast reticle (camera locks while aiming).
   - Steer the reticle onto the fish with self-calibrating proportional mouse deltas
     until the reticle transitions from dashed (`miss`) to solid glowing ring (`hit`),
     then release immediately to cast.
   - If the fish is out of cast range, drag the reticle onto land (`red`) to cancel
     cleanly (or retract immediately if cast), then continue patrolling.
4. Fishing takeover (`自动咬钩与红线防断线收线`): Hand off to shared `FishingVision` +
   `run_reel_loop` (using top-down water-band bounds), auto-dismiss new-catch dialogue,
   record OCR harvest counts, restore top-down pitch, and resume patrolling.
5. Stall turnaround & stamina guard (`卡阻自动掉头往返 + 零饥饿自动吃食物`):
   - Measure static-shore scrolling motion while walking; clear minor beach rocks with a
     short inland sidestep, and execute a clean 180-degree coastline turnaround (flipping
     `ocean_side`) when blocked by piers, cliffs, or beach ends for infinite patrol.
   - Reuse `FoodVision` zero-hunger auto-eat (`[Z]`) and stop safely on bag full or
     exhausted food.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from maa.custom_action import CustomAction

from client_config import parse_custom_param
from coastal_samples import CoastalSampleCollector
from coastal_vision import (
    COAST_RED_LINE_ROI,
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    ShoreFeatures,
    aim_and_cast_reticle,
    analyze_coastline,
    coastal_scene_motion,
    detect_fish_shadows,
    detect_ocean_side,
    detect_pier_ramp_or_dock,
    detect_pier_umbrella_canopy,
    extend_sunlit_teal_shelf,
    extract_shore_features,
    has_ahead_boulder_wall,
    match_shore_progress,
    normalize_fish_target_quality,
    segment_coastal_shore_water,
    segment_dry_sand_mask,
    segment_inland_edge_mask,
    segment_open_ocean,
    select_fish_shadows,
)
from daily.exploration import DialogueDetector
from daily.runtime import Runtime
from fishing_vision import (
    BAG_FULL_KEYWORDS,
    BiteHit,
    CATCH_TOAST_ROI,
    CENTER_TOAST_ROI,
    DIALOGUE_TEXT_ROI,
    FishingVision,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    REJECT_CAST_KEYWORDS,
    detect_incoming_call_popup,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    extract_catch_name,
    format_harvest_summary,
    retract_cast_and_wait,
    run_reel_loop,
)
from food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat
from jump_vision import has_jump_prompt
from coastal_patrol import (
    CoastalBridgeState,
    JUMP_COOLDOWN_S,
    ahead_corridor_water_ratio,
    check_origin_revisit,
    check_patrol_pass_done,
    evaluate_bridge_glide,
    handle_turnaround_ping_pong,
    is_heading_into_coast_end,
    navigate_return_to_coast,
    normalize_patrol_mode,
    probe_map_stall_decision,
    should_skip_bypass_on_wall,
    tap_jump_key,
    try_bypass_coastal_obstacle,
    try_bypass_wooden_pier,
    update_progress_anchor,
    walk_off_pier_dock_to_beach,
)
from navigation.controller import ForegroundInput, relative_camera
from navigation.map_player_loc import MapPositionTracker
from registration import agent_action
from task_control import TaskStopped, task_time


_DEFAULT_SEGMENT_OPEN_OCEAN = segment_open_ocean
_DEFAULT_DETECT_FISH_SHADOWS = detect_fish_shadows
_DEFAULT_AIM_AND_CAST_RETICLE = aim_and_cast_reticle


def _cancel_fish_cooldown_s(cancel_reason: str | None) -> float:
    """Return post-cancel patrol cooldown: fast rescan on transient reticle loss, walk past static misses."""
    if cancel_reason == "no_reticle":
        return 0.35
    if cancel_reason == "on_target_miss":
        return 1.5
    return 2.4


def _segment_ocean_nav(frame, *, tracker: CoastalAdaptiveTracker | None = None) -> np.ndarray:
    """Segment deep ocean WITHOUT sunlit nearshore teal-shelf expansion for coastline steering."""
    if segment_open_ocean is _DEFAULT_SEGMENT_OPEN_OCEAN:
        return segment_open_ocean(frame, tracker=tracker, include_teal_shelf=False)
    return segment_open_ocean(frame)


def _detect_fish(frame, *, ocean_mask=None, tracker: CoastalAdaptiveTracker | None = None) -> list[FishShadow]:
    if detect_fish_shadows is _DEFAULT_DETECT_FISH_SHADOWS:
        return detect_fish_shadows(frame, ocean_mask=ocean_mask, tracker=tracker)
    if ocean_mask is None:
        return detect_fish_shadows(frame)
    return detect_fish_shadows(frame, ocean_mask=ocean_mask)


@agent_action("maapetit.coastal_fishing")
class CoastalFishingAction(CustomAction):
    """Autonomous top-down coastal patrol fishing loop for 《星布谷地》."""

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    def _record_catch_ocr(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
    ) -> str | None:
        if dialogue_frame is not None:
            d_hits = runtime.ocr(roi=DIALOGUE_TEXT_ROI, frame=dialogue_frame)
            name = extract_catch_name((h.text for h in d_hits), dialogue_only=True)
            if name:
                counts[name] += 1
                return name
        toast_frame = runtime.capture()
        t_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=toast_frame)
        name = extract_catch_name(h.text for h in t_hits)
        if name:
            counts[name] += 1
            return name
        return None

    def _ensure_stamina(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        food_vision: FoodVision,
        frame,
        *,
        auto_eat: bool,
    ) -> tuple[bool, int, object]:
        """Ensure character is not at 0 hunger before continuing.

        Returns `(can_continue, eats_added, latest_frame)`.
        """
        if not food_vision.ready:
            return (True, 0, frame)
        food_st = food_vision.inspect(frame)
        if not (food_st.hud_visible and food_st.hunger_zero):
            return (True, 0, frame)

        adapter.release()
        if not auto_eat:
            runtime.log("检测到饥饿值为 0 且未开启自动吃食物，海岸巡逻钓鱼安全停止。")
            return (False, 0, frame)
        if not food_st.food_configured:
            runtime.log("检测到饥饿值为 0，但快捷栏未配置食物，海岸巡逻钓鱼安全停止。")
            return (False, 0, frame)

        ate_ok, eaten_now, latest = perform_safe_eat(
            runtime,
            food_vision,
            frame,
            max_attempts=MAX_EAT_ATTEMPTS,
        )
        if ate_ok:
            if eaten_now > 0:
                runtime.log("检测到饥饿值为 0，已自动按 Z 补充食物。", detail=True)
            return (True, eaten_now, latest)
        runtime.log("连续 2 次按 Z 后饥饿值仍为 0（餐食已耗尽或处于冷却），海岸巡逻钓鱼安全停止。")
        return (False, 0, latest)

    def _try_fallback_eat(
        self,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
    ) -> tuple[bool, bool, int]:
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}，海岸巡逻钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        st_now = food_vision.inspect(ref_frame) if food_vision.ready else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log("检测到角色没有力气且快捷栏未配置食物，海岸巡逻钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        next_recoveries = exhausted_recoveries + 1
        toast_chk = (
            (lambda f: runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f) is not None)
            if callable(getattr(runtime, "find_text", None))
            else None
        )
        ate_ok, _, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
        )
        return (True, ate_ok, next_recoveries)

    def _pitch_to_top_down(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        steps: int = 7,
        dy_step: int = 200,
    ) -> None:
        """Push third-person camera pitch smoothly down to the maximum top-down angle."""
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            relative_camera(runtime.controller, 0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.12)

    def _verify_fish_multi_angle(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        target_quality: str = "all",
        tracker: CoastalAdaptiveTracker | None = None,
    ) -> tuple[FishShadow | None, int]:
        """Confirm a fish shadow from a shifted camera angle before committing to cast.

        Briefly yaws slightly toward the ocean (which shifts specular reflections and wave
        shadows differently from a real submerged fish silhouette), checks that a real
        fish shadow persists in open deep ocean, and returns `(verified_fish, yaw_applied)`.
        """
        adapter.check()
        # 1. Confirm after walking momentum settles (1 retry tolerates single-frame wave glint).
        runtime.sleep(0.14)
        f1: list[FishShadow] = []
        for attempt in range(2):
            if runtime.stopped:
                return (None, 0)
            frame1 = runtime.capture()
            f1 = select_fish_shadows(
                [
                    f
                    for f in _detect_fish(frame1, tracker=tracker)
                    if 100.0 <= f.cy <= 605.0 and f.dist_to_player <= 485.0
                ],
                target_quality=target_quality,
            )
            if f1 or attempt == 1:
                break
            runtime.sleep(0.08)
        if not f1:
            return (None, 0)

        # 2. Shift viewing angle slightly toward the ocean side to confirm from a second angle.
        yaw_dx = -65 if ocean_side == "left" else 65
        relative_camera(runtime.controller, yaw_dx, 0)
        runtime.sleep(0.11)
        for attempt in range(2):
            if runtime.stopped:
                return (None, yaw_dx)
            frame2 = runtime.capture()
            f2 = select_fish_shadows(
                [
                    f
                    for f in _detect_fish(frame2, tracker=tracker)
                    if 95.0 <= f.cy <= 610.0 and f.dist_to_player <= 475.0
                ],
                target_quality=target_quality,
            )
            if f2:
                return (f2[0], yaw_dx)
            if attempt == 0:
                runtime.sleep(0.08)

        # No fish confirmed at second angle -> restore original coastline yaw.
        relative_camera(runtime.controller, -yaw_dx, 0)
        runtime.sleep(0.08)
        # 3. 强对比/大面积真鱼影若在偏转角被移出视野或遭波光遮挡，回正后复检 frame3（距离 <= 85px）防漏钓。
        anchor = f1[0]
        if not runtime.stopped and (anchor.area_px >= 320 or anchor.peak_contrast >= 45.0):
            frame3 = runtime.capture()
            f3 = select_fish_shadows(
                [
                    f
                    for f in _detect_fish(frame3, tracker=tracker)
                    if 100.0 <= f.cy <= 605.0 and f.dist_to_player <= 485.0
                ],
                target_quality=target_quality,
            )
            near_f3 = [
                f for f in f3 if math.hypot(f.cx - anchor.cx, f.cy - anchor.cy) <= 85.0
            ]
            if near_f3:
                best_f3 = min(
                    near_f3, key=lambda f: math.hypot(f.cx - anchor.cx, f.cy - anchor.cy)
                )
                return (best_f3, 0)
        return (None, 0)

    def _finish_cast_and_reel(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        *,
        bite_timeout: float,
        reel_timeout: float,
        auto_eat: bool,
        record_harvest: bool,
        harvest_counts: Counter[str],
        cast_idx: int,
        drop_xy: tuple[int, int] | None = None,
        tracker: CoastalAdaptiveTracker | None = None,
        detect_reticle=None,
        stamina_state: list[int] | None = None,
    ) -> tuple[str, int]:
        """Confirm cast, wait for golden hook bite, reel in, and dismiss catch dialogue.

        Returns `(outcome, eats_added)` where outcome is `"caught" | "miss" | "stop" | "stopped"`.
        """
        eats_added = 0
        # 1. Confirm cast entered fishing state (bottom-right Tab disappears).
        cast_confirm_deadline = task_time.monotonic() + 2.2
        cast_confirmed = not vision.tool_tab_ready
        exhausted_toast = False
        check_frame = runtime.capture()
        while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
            runtime.sleep(0.12)
            check_frame = runtime.capture()
            if vision.tool_tab_ready and not vision.is_tool_visible(check_frame):
                if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                    exhausted_toast = True
                else:
                    cast_confirmed = True
                break

        if runtime.stopped:
            return ("stopped", eats_added)

        if not exhausted_toast and not cast_confirmed:
            check_frame = runtime.capture()
            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                exhausted_toast = True

        if exhausted_toast:
            cur_rec = stamina_state[0] if stamina_state is not None else 0
            cont, ate_ok, next_rec = self._try_fallback_eat(
                runtime,
                food_vision,
                check_frame,
                auto_eat=auto_eat,
                exhausted_recoveries=cur_rec,
                reason="检测到角色没有力气无法抛竿",
            )
            if stamina_state is not None:
                stamina_state[0] = 0 if ate_ok else next_rec
            if not cont:
                return ("stop", eats_added)
            if ate_ok:
                eats_added += 1
            return ("miss", eats_added)

        if not cast_confirmed:
            if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                runtime.log("本次抛竿提示距离水面过远，恢复巡逻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 次抛竿未确认入水，恢复巡逻。", detail=True)
            runtime.sleep(0.45)
            return ("miss", eats_added)

        # 2. Wait for golden hook bite icon (with early retract if target fish clearly swam away).
        bite_deadline = task_time.monotonic() + bite_timeout
        bite_start = task_time.monotonic()
        bite_hit: BiteHit | None = None
        early_dialogue = False
        cast_cancelled = False
        cancelled_by_stamina = False
        escaped_retract = False
        tab_return_streak = 0
        no_nearby_fish_streak = 0
        last_escape_check_at = bite_start
        frame = check_frame

        while task_time.monotonic() < bite_deadline and not runtime.stopped:
            frame = runtime.capture()
            now_b = task_time.monotonic()
            hit = vision.detect_bite(frame)
            if hit is not None:
                bite_hit = hit
                break
            if detector.detect(frame) is not None:
                early_dialogue = True
                break
            if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                if vision.is_tool_visible(frame):
                    tab_return_streak += 1
                    if tab_return_streak >= 3:
                        cast_cancelled = True
                        if (
                            self._is_zero_hunger(food_vision, frame)
                            or runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None
                        ):
                            cancelled_by_stamina = True
                        break
                else:
                    tab_return_streak = 0

            # 放宽跑鱼提前收竿阈值（实测真鱼咬钩可达 13.3s）：>= 13.5s 后每 0.55s 连续 5 次在 230px 内无鱼影才收竿。
            if drop_xy is not None and (now_b - bite_start) >= 13.5 and (now_b - last_escape_check_at) >= 0.55:
                last_escape_check_at = now_b
                dx0, dy0 = drop_xy
                ocean_b = (
                    segment_open_ocean(frame, tracker=tracker)
                    if (tracker is not None and segment_open_ocean is _DEFAULT_SEGMENT_OPEN_OCEAN)
                    else segment_open_ocean(frame)
                )
                nearby = [
                    f
                    for f in _detect_fish(frame, ocean_mask=ocean_b, tracker=tracker)
                    if ((f.cx - dx0) ** 2 + (f.cy - dy0) ** 2) ** 0.5 <= 230.0
                ]
                if not nearby:
                    no_nearby_fish_streak += 1
                    if no_nearby_fish_streak >= 5:
                        escaped_retract = True
                        break
                else:
                    no_nearby_fish_streak = 0
            runtime.sleep(0.06)

        if runtime.stopped:
            return ("stopped", eats_added)

        if cast_cancelled:
            if cancelled_by_stamina:
                cur_rec = stamina_state[0] if stamina_state is not None else 0
                cont, ate_ok, next_rec = self._try_fallback_eat(
                    runtime,
                    food_vision,
                    frame,
                    auto_eat=auto_eat,
                    exhausted_recoveries=cur_rec,
                    reason="检测到角色没有力气导致抛竿中断",
                )
                if stamina_state is not None:
                    stamina_state[0] = 0 if ate_ok else next_rec
                if not cont:
                    return ("stop", eats_added)
                if ate_ok:
                    eats_added += 1
            return ("miss", eats_added)

        if bite_hit is None and not early_dialogue:
            if escaped_retract:
                runtime.log(f"第 {cast_idx} 竿落点附近鱼影已游走，提前收竿重寻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 竿等待 {bite_timeout:.0f}s 未咬钩，收竿继续巡逻。", detail=True)
            retract_cast_and_wait(runtime, adapter, vision)
            return ("escaped" if escaped_retract else "miss", eats_added)

        # 3. Reel in with top-down red-line bounds.
        reel_outcome = "new_catch" if early_dialogue else "timeout"
        red_pauses = 0
        dialogue_catch_frame = frame if early_dialogue else None
        if bite_hit is not None:
            runtime.log(
                f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），自动收线。",
                detail=True,
            )
            reel_result = run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=detect_reticle,
                reel_timeout=reel_timeout,
                allow_background=False,
                red_line_bounds=COAST_RED_LINE_ROI,
            )
            reel_outcome = reel_result.outcome
            red_pauses = reel_result.red_events
            if reel_result.dialogue_frame is not None:
                dialogue_catch_frame = reel_result.dialogue_frame

        if runtime.stopped or reel_outcome == "stopped":
            return ("stopped", eats_added)

        # 4. Dismiss new-catch dialogue & record harvest name.
        if reel_outcome == "new_catch":
            caught_name = (
                self._record_catch_ocr(runtime, harvest_counts, dialogue_frame=dialogue_catch_frame)
                if record_harvest
                else None
            )
            name_tag = f"「{caught_name}」" if caught_name else ""
            runtime.log(f"第 {cast_idx} 竿触发新图鉴/渔获气泡{name_tag}（红线控线 {red_pauses} 次）。", detail=True)
            for _ in range(8):
                if runtime.stopped:
                    return ("stopped", eats_added)
                runtime.press_key("skip", post_delay=0.45)
                after = runtime.capture()
                if vision.tool_tab_ready and vision.is_tool_visible(after):
                    break
                if detector.detect(after) is None:
                    runtime.sleep(0.35)
                    if detector.detect(runtime.capture()) is None:
                        break
            if record_harvest and caught_name is None:
                self._record_catch_ocr(runtime, harvest_counts)
            return ("caught", eats_added)

        if reel_outcome == "caught":
            caught_name = None
            if record_harvest:
                runtime.sleep(0.25)
                caught_name = self._record_catch_ocr(runtime, harvest_counts)
            name_tag = f"（{caught_name}）" if caught_name else ""
            runtime.log(f"第 {cast_idx} 竿成功收竿{name_tag}（红线控线 {red_pauses} 次）。", detail=True)
            return ("caught", eats_added)

        runtime.log(f"第 {cast_idx} 竿收线未完成（{reel_outcome}），恢复巡逻。", detail=True)
        return ("miss", eats_added)

    @staticmethod
    def _hold_keys_timed(
        adapter: ForegroundInput,
        key_names: tuple[str, ...],
        duration_s: float,
    ) -> None:
        """Hold one or more movement bindings simultaneously for `duration_s`, always releasing cleanly."""
        bindings = [b for name in key_names if (b := adapter.bindings.get(name)) is not None]
        if not bindings:
            return
        pressed = []
        try:
            for b in bindings:
                adapter._down(b)
                pressed.append(b)
            adapter.wait(duration_s, restore=False)
        finally:
            for b in reversed(pressed):
                adapter._up(b)

    def _turn_around(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        old_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        recovery_level: int = 0,
    ) -> str:
        """Back away from pier/end-of-beach obstacles and rotate ~180 deg onto the opposite coastline.

        Preserves upstream 3-level escalating clearance, hold-to-verify strict lock, and
        best-heading rewind while excluding sunlit nearshore teal shelves from coastline
        steering and self-healing `ocean_side` if the full sweep sees no valid coastline.
        """
        adapter.release()
        new_side = "right" if old_ocean_side == "left" else "left"
        inland_key = "right" if old_ocean_side == "left" else "left"
        turn_sign = -1 if old_ocean_side == "left" else 1
        step_dx = 175

        if recovery_level <= 0:
            self._hold_keys_timed(adapter, ("backward",), 0.85)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, (inland_key,), 0.35)
            min_steps = 4
        elif recovery_level == 1:
            self._hold_keys_timed(adapter, ("backward", inland_key), 1.15)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, (inland_key,), 0.65)
            min_steps = 4
        else:
            self._hold_keys_timed(adapter, ("backward", inland_key), 1.05)
            for _ in range(4):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, ("forward",), 1.25)
            for _ in range(3):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            min_steps = 1

        best_step: int | None = None
        best_score = float("inf")
        total_steps = 0
        locked = False
        max_steps = 18

        for step in range(1, max_steps + 1):
            if runtime.stopped:
                return new_side
            relative_camera(runtime.controller, turn_sign * step_dx, 0)
            total_steps = step
            runtime.sleep(0.085)
            if step >= min_steps:
                frame = runtime.capture()
                ocean = _segment_ocean_nav(frame, tracker=tracker)
                coast = analyze_coastline(
                    frame,
                    new_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=ocean,
                )
                if coast.has_ahead_coast and coast.steer_err_x is not None:
                    inland_r = float(getattr(coast, "inland_ocean_ratio", 0.0))
                    front_r = float(getattr(coast, "front_ocean_ratio", 0.0))
                    score = (
                        abs(coast.steer_err_x)
                        + 320.0 * max(0.0, inland_r - 0.10)
                        + 260.0 * max(0.0, front_r - 0.50)
                    )
                    if score < best_score:
                        best_score = score
                        best_step = step
                    if (
                        abs(coast.steer_err_x) <= 165.0
                        and front_r < 0.55
                        and inland_r < 0.14
                    ):
                        runtime.sleep(0.06)
                        if runtime.stopped:
                            return new_side
                        frame2 = runtime.capture()
                        ocean2 = _segment_ocean_nav(frame2, tracker=tracker)
                        coast2 = analyze_coastline(
                            frame2,
                            new_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=ocean2,
                        )
                        inland_r2 = float(getattr(coast2, "inland_ocean_ratio", 0.0))
                        front_r2 = float(getattr(coast2, "front_ocean_ratio", 0.0))
                        if (
                            coast2.has_ahead_coast
                            and coast2.steer_err_x is not None
                            and abs(coast2.steer_err_x) <= 185.0
                            and front_r2 < 0.58
                            and inland_r2 < 0.18
                        ):
                            locked = True
                            break

        if not locked and best_step is not None and best_step < total_steps:
            for _ in range(total_steps - best_step):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.06)

        self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
        if not locked and best_step is None and not runtime.stopped:
            chk_f = runtime.capture()
            if (
                chk_f is not None
                and getattr(chk_f, "ndim", 0) == 3
                and chk_f.size > 0
                and int(chk_f.max()) > 0
            ):
                obs_side = detect_ocean_side(chk_f, ocean_mask=_segment_ocean_nav(chk_f))
                if obs_side in ("left", "right"):
                    if obs_side != new_side:
                        obs_cn = "右侧" if obs_side == "right" else "左侧"
                        runtime.log(
                            f"掉头未精确对齐，按当前画面真实海面自愈纠正为{obs_cn}。",
                            detail=True,
                        )
                    new_side = obs_side

        side_cn = "右侧" if new_side == "right" else "左侧"
        if recovery_level > 0:
            runtime.log(f"检测到死角反复受阻，已升级脱困并掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        else:
            runtime.log(f"检测到海岸尽头或障碍，已掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        return new_side

    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision()
        coastal_vision = CoastalVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector()
        food_vision = FoodVision()
        sampler = CoastalSampleCollector()
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        max_catches = max(0, min(500, int(params.get("max_catches", 0))))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        desired_offset_px = max(80.0, min(260.0, float(params.get("coast_offset_px", 165.0))))
        try:
            patrol_mode = normalize_patrol_mode(
                params.get("patrol_mode"), default="unlimited", allowed=("unlimited", "single_pass", "one_way")
            )
        except ValueError as err:
            runtime.log(f"海岸巡逻自动钓鱼参数无效：{err}")
            return False
        patrol_minutes = max(0.0, min(180.0, float(params.get("patrol_minutes", 10.0))))
        auto_return_coast = bool(params.get("auto_return_coast", True))

        if not fishing_vision.bite_ready:
            runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动海岸巡逻钓鱼。")
            return False
        if not coastal_vision.reticle_ready:
            runtime.log("缺少抛竿落点模板 resource/image/fishing/cast_bobber_*.png，无法启动海岸巡逻钓鱼。")
            return False

        target_note = "无限巡逻" if max_catches == 0 else f"目标 {max_catches} 条"
        mode_note = (
            f" + 单趟全海岸（限时 {patrol_minutes:g}m）"
            if patrol_mode == "single_pass"
            else (f" + 单程到尽头（限时 {patrol_minutes:g}m）" if patrol_mode == "one_way" else "")
        )
        quality_note = (
            " + 仅钓金边高品质鱼"
            if target_quality == "gold_only"
            else (" + 优先金边高品质鱼" if target_quality == "gold_priority" else "")
        )
        eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
        runtime.log(f"开始海岸巡逻自动钓鱼（{target_note}{mode_note}，最俯视循海岸线 + 过桥绕障 + 落点闭环瞄准{quality_note}{eat_note}）……")

        fwd_b = adapter.bindings.get("forward")
        jump_b = adapter.bindings.get("jump")

        casts = 0
        catches = 0
        gold_catches = 0
        eats = 0
        exhausted_recoveries = 0
        turnarounds = 0
        aim_cancels = 0
        escaped = 0
        misses = 0
        turn_recovery_level = 0
        last_turn_walk_rec = -999.0
        cancel_reasons: Counter[str] = Counter()
        harvest_counts: Counter[str] = Counter()
        bridge_state = CoastalBridgeState()
        end_reason = ""
        patrol_started = False

        walking = False
        walk_time = 0.0
        last_loop_at = task_time.monotonic()
        stall_ticks = 0
        place_warned = False
        fish_confirm_streak = 0
        skip_fish_until = 0.0
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        stall_grace_until = 0.0
        last_bag_check_at = 0.0
        last_jump_at = 0.0
        last_sprint_toggle_at = -999.0
        sprint_unlock_at = 0.0
        last_pitch_keep_at = task_time.monotonic()
        last_err_x = 0.0
        retract_attempts = 0
        retract_cooldown_until = 0.0
        boulder_wall_streak = 0
        last_canopy_retreat_at = -999.0
        rejected_fish_spots: list[tuple[float, float, float]] = []  # (cx, cy, expire_at)
        sea_nudge_count = 0
        sea_nudge_xy: tuple[float, float] | None = None
        clamped_retry_spot: tuple[float, float, float] | None = None
        map_tracker = MapPositionTracker()

        def _is_valid_coast_scan(sf, sd) -> bool:
            if int(np.count_nonzero(sd)) >= 90_000:
                return True
            if getattr(sf, "ndim", 0) != 3 or sf.shape[0] < 360 or sf.shape[1] < 640:
                return True
            if int(sf.max()) == 0 or detect_pier_ramp_or_dock(sf)[0]:
                return True
            try:
                from river_vision import is_coastal_beach_scene

                return bool(is_coastal_beach_scene(sf))
            except Exception:
                return True

        def _is_clear_coast_heading(sf, sd, cand: str) -> bool:
            if (
                getattr(sf, "ndim", 0) != 3
                or sf.shape[0] < 360
                or sf.shape[1] < 640
                or int(sf.max()) == 0
                or sd is None
                or int(np.count_nonzero(sd)) == 0
            ):
                return True
            try:
                c_info = analyze_coastline(
                    sf, cand, desired_offset_px=desired_offset_px, ocean_mask=sd
                )
                if not bool(getattr(c_info, "has_ahead_coast", True)):
                    return False
                w_hit, _ = has_ahead_boulder_wall(sf, deep_ocean_mask=sd)
                return not bool(w_hit)
            except Exception:
                return True

        def _scan_ocean_side_360(prefer_side: str | None = None) -> str | None:
            prefer = prefer_side if prefer_side in ("left", "right") else None
            rejected_inland = False
            clear_other_cand: str | None = None
            clear_other_step_idx = 0
            fallback_cand: str | None = None
            fallback_step_idx = 0
            steps_taken = 0
            f0 = runtime.capture()
            sd0 = _segment_ocean_nav(f0, tracker=adaptive_tracker)
            s0 = detect_ocean_side(f0, ocean_mask=sd0)
            if s0 is not None:
                if _is_valid_coast_scan(f0, sd0):
                    if _is_clear_coast_heading(f0, sd0, s0):
                        if prefer is None or s0 == prefer:
                            return s0
                        clear_other_cand = s0
                        clear_other_step_idx = 0
                    else:
                        fallback_cand = s0
                        fallback_step_idx = 0
                else:
                    rejected_inland = True
            for step_idx in range(1, 11):
                if runtime.stopped:
                    return None
                adapter.check()
                relative_camera(runtime.controller, 320, 0)
                steps_taken = step_idx
                runtime.sleep(0.14)
                sf = runtime.capture()
                sd = _segment_ocean_nav(sf, tracker=adaptive_tracker)
                cand = detect_ocean_side(sf, ocean_mask=sd)
                if cand is not None:
                    if _is_valid_coast_scan(sf, sd):
                        if _is_clear_coast_heading(sf, sd, cand):
                            if prefer is None or cand == prefer:
                                if fallback_cand is not None:
                                    side_cn_ok = "左侧" if cand == "left" else "右侧"
                                    runtime.log(
                                        f"360° 找海避开前方阻挡/断岸朝向，已改锁前方畅通海岸（海面位于{side_cn_ok}）。",
                                        detail=True,
                                    )
                                elif clear_other_cand is not None:
                                    side_cn_ok = "左侧" if cand == "left" else "右侧"
                                    runtime.log(
                                        f"360° 找海已优选前方畅通海岸（海面位于{side_cn_ok}）。",
                                        detail=True,
                                    )
                                return cand
                            if clear_other_cand is None:
                                clear_other_cand = cand
                                clear_other_step_idx = step_idx
                        elif fallback_cand is None:
                            fallback_cand = cand
                            fallback_step_idx = step_idx
                    else:
                        rejected_inland = True
            if clear_other_cand is not None and not runtime.stopped:
                back_steps = steps_taken - clear_other_step_idx
                if back_steps > 0:
                    for _ in range(back_steps):
                        if runtime.stopped:
                            return None
                        relative_camera(runtime.controller, -320, 0)
                    runtime.sleep(0.14)
                side_cn_alt = "左侧" if clear_other_cand == "left" else "右侧"
                runtime.log(
                    f"360° 找海未见畅通优选方向，安全回退锁定畅通海岸（海面位于{side_cn_alt}）。",
                    detail=True,
                )
                return clear_other_cand
            if fallback_cand is not None and not runtime.stopped:
                back_steps = steps_taken - fallback_step_idx
                if back_steps > 0:
                    for _ in range(back_steps):
                        if runtime.stopped:
                            return None
                        relative_camera(runtime.controller, -320, 0)
                    runtime.sleep(0.14)
                return fallback_cand
            if rejected_inland:
                runtime.log("360° 找海仅检测到内陆窄河/非沙滩水体（deep<90k），跳过并准备导航返回海岸。", detail=True)
            return None

        try:
            # 启动若手持其他工具，自动呼出 Tab 工具轮盘切换为钓竿。
            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False

            # Lock camera down to full top-down angle and detect initial ocean side.
            self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            ocean_side: str | None = None
            if auto_return_coast and not runtime.stopped:
                init_f = runtime.capture()
                if (
                    init_f is not None
                    and getattr(init_f, "ndim", 0) == 3
                    and init_f.shape[0] >= 360
                    and init_f.shape[1] >= 640
                    and int(init_f.max()) > 0
                    and detect_pier_ramp_or_dock(init_f)[0]
                ):
                    runtime.log("启动时检测到位于「艾莎莎尼」木码头/栈桥上，先闭环背海下桥进入东侧开阔沙滩……")
                    ocean_side = walk_off_pier_dock_to_beach(
                        runtime,
                        adapter,
                        label="海岸巡逻自动钓鱼",
                        pitch_down_fn=lambda: self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200),
                        scan_ocean_fn=lambda: _scan_ocean_side_360(prefer_side="right"),
                        relative_camera_fn=relative_camera,
                        on_dock=True,
                    )
            if ocean_side is None and not runtime.stopped:
                ocean_side = _scan_ocean_side_360()
            if ocean_side is None and auto_return_coast and not runtime.stopped:
                ocean_side = navigate_return_to_coast(
                    runtime, adapter, label="海岸巡逻自动钓鱼", detector=detector,
                    pitch_down_fn=lambda: self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200),
                    scan_ocean_fn=lambda: _scan_ocean_side_360(prefer_side="right"),
                    relative_camera_fn=relative_camera,
                )
            if ocean_side is None:
                miss_f = runtime.capture()
                if miss_f is not None:
                    sampler.submit(miss_f, "ocean_not_found")
                runtime.log("未在视野中识别到海岸深水区，请站在海边浅滩或沙滩上、手持鱼竿后重试。")
                return False
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            runtime.log(f"已锁定最俯视视角，检测到海面位于画面{side_cn}（偏移 {desired_offset_px:.0f}px），开始沿海岸线巡逻。", detail=True)
            startup_snap = runtime.capture()
            if startup_snap is not None:
                sampler.submit(startup_snap, "startup_ocean")
            if map_tracker.check_star_sea(startup_snap):
                runtime.log("检测到右上角「回家」按钮（星海航行岛），自动降级为纯视觉海岸巡逻。", detail=True)
            patrol_started = True
            patrol_start_at = task_time.monotonic()
            last_healthy_ocean_at = patrol_start_at
            progress_wall_at = patrol_start_at
            progress_walk_anchor = 0.0
            last_incoming_call_check_at = -999.0
            in_place_steer_streak = 0

            def _defer_healthy_ocean(t_start: float, t_end: float | None = None) -> None:
                nonlocal last_healthy_ocean_at, progress_wall_at
                end_t = task_time.monotonic() if t_end is None else t_end
                dt_op = max(0.0, end_t - t_start)
                if dt_op > 0.0:
                    last_healthy_ocean_at = min(end_t, last_healthy_ocean_at + dt_op)
                    progress_wall_at = min(end_t, progress_wall_at + dt_op)

            last_fish_seen_at = patrol_start_at
            last_no_fish_hint_at = patrol_start_at
            rejected_verify_count = 0
            last_loop_at = patrol_start_at
            map_suppressed_turns = 0
            ever_saw_south_coast = False
            last_pier_bypass_at = -999.0
            recent_pier_times: list[float] = []

            def _consume_pier_bypass_budget(now_ts: float) -> bool:
                """50s 窗口内最多允许 2 次木栈桥绕行；第 3 次清空记录并返回 False 强制 180° 掉头。"""
                recent_pier_times[:] = [t for t in recent_pier_times if (now_ts - t) <= 50.0]
                if len(recent_pier_times) >= 2:
                    recent_pier_times.clear()
                    return False
                recent_pier_times.append(now_ts)
                return True

            pier_seen_streak = 0
            last_fast_wall_at = 0.0
            fast_wall_streak = 0
            last_stall_map_xy: tuple[float, float] | None = None
            same_map_stall_streak = 0
            stall_grace_until = last_loop_at + 2.0

            while not runtime.stopped:
                if max_catches > 0 and catches >= max_catches:
                    end_reason = f"已达成目标 {max_catches} 条"
                    break
                if (pass_reason := check_patrol_pass_done(
                    patrol_mode,
                    true_turnarounds=bridge_state.true_turnarounds,
                    elapsed_s=task_time.monotonic() - patrol_start_at,
                    patrol_minutes=patrol_minutes,
                )) is not None:
                    end_reason = pass_reason
                    runtime.log(f"海岸巡逻自动钓鱼：{pass_reason}，正常交棒结束。")
                    break

                adapter.check()
                frame = runtime.capture()
                now = task_time.monotonic()
                dt_loop = max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now
                if walking:
                    walk_time += dt_loop

                # 1. Periodic bag full / rod durability stop guard (scoped to toast ROI to avoid full-screen OCR stalls).
                if now - last_bag_check_at >= 3.0:
                    last_bag_check_at = now
                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        runtime.log("检测到背包已满或钓具状态提示，海岸巡逻钓鱼安全停止。")
                        break

                # 2. Dismiss lingering catch/dialogue bubble or "还不是很饿" overeat confirmation choice.
                d_hit = detector.detect(frame)
                if d_hit is not None:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_grace_until = task_time.monotonic() + 2.0
                        _defer_healthy_ocean(now)
                        continue
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    _defer_healthy_ocean(now)
                    continue

                # 2.1 巡逻中自动挂断右上角「友邻来电」浮窗（1.5s 节流，<0.1ms 纯 OpenCV 校验）。
                if (now - last_incoming_call_check_at) >= 1.5:
                    last_incoming_call_check_at = now
                    call_xy = detect_incoming_call_popup(frame)
                    if call_xy is not None:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log("检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断恢复巡逻。")
                        runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
                        if runtime.stopped:
                            return False
                        self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                        _defer_healthy_ocean(now)
                        prev_motion_frame = None
                        in_place_steer_streak = 0
                        continue

                # 3. Pre-patrol zero-hunger check.
                can_cont, eat_inc, frame = self._ensure_stamina(
                    runtime, adapter, food_vision, frame, auto_eat=auto_eat
                )
                eats += eat_inc
                if not can_cont:
                    break
                if eat_inc > 0:
                    walking = False
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    stall_ticks = 0
                    pier_seen_streak = 0
                    # Allow eating animation to finish before casting or checking stall;
                    # suppress pier trigger for 1.8s so food modal border does not false-positive.
                    now_after_eat = task_time.monotonic()
                    _defer_healthy_ocean(now, now_after_eat)
                    last_pier_bypass_at = max(last_pier_bypass_at, now_after_eat - 14.0 + 1.8)
                    stall_grace_until = now_after_eat + 3.2
                    skip_fish_until = max(skip_fish_until, now_after_eat + 0.65)

                # 3.5 鱼线残留防卡竿守卫：先拦截意外滞留的大地图并自动关闭，且仅当确认右移抛线钓竿轮廓
                # (`is_line_cast_icon_visible`) 时才点左键补收竿，绝不在地图/弹窗/失焦光标解锁态盲点左键。
                if fishing_vision.tool_tab_ready and now >= retract_cooldown_until and not fishing_vision.is_tool_visible(frame):
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(0.22)
                    rechk = runtime.capture()
                    if not runtime.stopped:
                        from navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open
                        from river_vision import is_map_overlay_frame as _is_map_bar

                        if _is_map_bar(rechk) and _is_map_open(runtime, rechk):
                            runtime.log("检测到 M 地图意外滞留（OCR 二次确认），优先按 M 键关闭恢复巡逻。", detail=True)
                            runtime.press_key(VK_M, post_delay=0.38)
                            if not runtime.stopped:
                                after_m = runtime.capture()
                                if _is_map_open(runtime, after_m):
                                    runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
                            prev_motion_frame = None
                            stall_ticks = 0
                            fish_confirm_streak = 0
                            _defer_healthy_ocean(now)
                            continue
                        # 清理 06:00 月卡每日福利 / 获得物品 / 残留过饱确认遮罩后再判断是否抛线卡竿。
                        if (
                            detector.detect(rechk) is None
                            and not fishing_vision.is_tool_visible(rechk)
                            and callable(getattr(runtime, "ocr", None))
                        ):
                            cleared, _ = dismiss_fishing_blocking_popup(runtime, rechk)
                            if cleared:
                                retract_attempts = 0
                                prev_motion_frame = None
                                place_history.clear()
                                place_warned = False
                                stall_grace_until = task_time.monotonic() + 2.5
                                _defer_healthy_ocean(now)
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
                        retract_attempts += 1
                        runtime.log("检测到鱼线仍处于抛出状态，先自动收竿再继续巡逻。", detail=True)
                        retracted = retract_cast_and_wait(
                            runtime, adapter, fishing_vision, timeout_s=2.6, retries=1
                        )
                        if retracted:
                            retract_attempts = 0
                        elif retract_attempts >= 2:
                            runtime.log("连续 2 次补收竿后仍未见工具徽章，暂停 8s 检测继续巡逻。", detail=True)
                            retract_attempts = 0
                            retract_cooldown_until = task_time.monotonic() + 8.0
                        prev_motion_frame = None
                        stall_ticks = 0
                        fish_confirm_streak = 0
                        _defer_healthy_ocean(now)
                        continue
                elif fishing_vision.tool_tab_ready and fishing_vision.is_tool_visible(frame):
                    retract_attempts = 0

                # 4. 自动跳跃低矮障碍/桥头台阶 + 每 6s 轻压俯角。
                if has_jump_prompt(frame) and (now - last_jump_at) >= JUMP_COOLDOWN_S:
                    tap_jump_key(adapter, jump_b)
                    last_jump_at = now
                if now - last_pitch_keep_at >= 6.0:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                # 4.5 艾莎莎尼木栈桥遮阳伞避让：若已钻到栈桥大遮阳伞下，立即停步后退并向内陆干沙滩撤离。
                if (now - last_canopy_retreat_at) >= 4.0:
                    in_canopy, canopy_r = detect_pier_umbrella_canopy(frame)
                    if in_canopy:
                        last_canopy_retreat_at = now
                        runtime.log(
                            f"检测到误入栈桥遮阳伞区域（覆盖率 {canopy_r:.0%}），自动后退并向内陆干沙滩撤离。"
                        )
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        back_b_cf = adapter.bindings.get("backward")
                        if back_b_cf is not None and not runtime.stopped:
                            adapter._down(back_b_cf)
                            try:
                                adapter.wait(1.1, restore=False)
                            finally:
                                adapter._up(back_b_cf)
                        if not runtime.stopped and fwd_b is not None:
                            away_yaw = -320 if ocean_side == "right" else 320
                            relative_camera(runtime.controller, away_yaw, 0)
                            runtime.sleep(0.08)
                            adapter._down(fwd_b)
                            try:
                                adapter.wait(1.2, restore=False)
                            finally:
                                adapter._up(fwd_b)
                            if not runtime.stopped:
                                relative_camera(runtime.controller, -away_yaw, 0)
                                runtime.sleep(0.08)
                        prev_motion_frame = None
                        stall_ticks = 0
                        fish_confirm_streak = 0
                        now_can = task_time.monotonic()
                        _defer_healthy_ocean(now, now_can)
                        stall_grace_until = now_can + 2.2
                        continue

                ocean = _segment_ocean_nav(frame, tracker=adaptive_tracker)
                if adaptive_tracker.last_ocean_mode == "ema_tracked" and adaptive_tracker.fallback_streak == 1:
                    runtime.log(
                        f"当前海面处于光照过渡带，已切换跨帧 EMA 连续追踪（V≈{adaptive_tracker.ema_v:.0f}）。",
                        detail=True,
                    )
                sampler.maybe_capture_lighting_shift(frame)

                # 5. Scan open ocean (extending bright sunlit static ocean into nearshore teal shelf
                # without re-running static segmentation, so EMA-tracked transitional masks never drop to 0);
                # keep `ocean` free of teal-shelf expansion so coastline steering never drifts inland.
                ocean_fish = (
                    extend_sunlit_teal_shelf(frame, ocean)
                    if (
                        now >= skip_fish_until
                        and adaptive_tracker.last_ocean_mode == "static"
                        and segment_open_ocean is _DEFAULT_SEGMENT_OPEN_OCEAN
                        and int(np.count_nonzero(ocean)) >= 12000
                    )
                    else ocean
                )
                raw_fishes = (
                    _detect_fish(frame, ocean_mask=ocean_fish, tracker=adaptive_tracker)
                    if now >= skip_fish_until
                    else []
                )
                fishes = select_fish_shadows(raw_fishes, target_quality=target_quality)
                rejected_fish_spots = [sp for sp in rejected_fish_spots if sp[2] > now]
                castable = [
                    f
                    for f in fishes
                    if 125.0 <= f.cy <= 575.0
                    and f.dist_to_player <= 490.0
                    and not any(
                        ((f.cx - rx) ** 2 + (f.cy - ry) ** 2) <= (85.0 ** 2)
                        for rx, ry, _ in rejected_fish_spots
                    )
                ]
                if castable:
                    best_fish = castable[0]
                    raw_fish_xy = (best_fish.cx, best_fish.cy)
                    if sea_nudge_xy is not None and math.hypot(raw_fish_xy[0] - sea_nudge_xy[0], raw_fish_xy[1] - sea_nudge_xy[1]) > 140.0:
                        sea_nudge_count = 0
                        sea_nudge_xy = None
                    corridor_water_cur = ahead_corridor_water_ratio(ocean)
                    ocean_ratio_cur = float(np.mean(ocean[110:600, :] > 0)) if ocean.size > 0 else 0.0
                    in_direct_range = (
                        best_fish.cy >= 165.0
                        and best_fish.dist_to_player <= 405.0
                        and abs(best_fish.cx - 640.0) <= 340.0
                    )
                    # 一旦贴靠 1 次或已在水边无法再靠海，直接停步试瞄，不闷头跳过 405..485px 的大鱼。
                    ready_after_nudge = (
                        (sea_nudge_count >= 1 or corridor_water_cur > 0.24 or ocean_ratio_cur >= 0.42)
                        and best_fish.cy >= 165.0
                        and best_fish.dist_to_player <= 485.0
                    )
                    if not in_direct_range and not ready_after_nudge:
                        fish_confirm_streak = 0
                        # 横向偏远且纵向已进入中区：向海侧轻靠一小步（同一鱼影最多 1 次、0.28s，严格防涉水）。
                        if (
                            best_fish.cy >= 165.0
                            and abs(best_fish.cx - 640.0) > 340.0
                            and sea_nudge_count < 1
                            and ocean_ratio_cur < 0.42
                            and corridor_water_cur <= 0.22
                        ):
                            sea_b = adapter.bindings.get("left" if ocean_side == "left" else "right")
                            if sea_b is not None:
                                if walking:
                                    adapter._up(fwd_b)
                                    walking = False
                                adapter._down(sea_b)
                                try:
                                    adapter.wait(0.28, restore=False)
                                finally:
                                    adapter._up(sea_b)
                                sea_nudge_count += 1
                                sea_nudge_xy = raw_fish_xy
                                prev_motion_frame = None
                                runtime.sleep(0.08)
                                _defer_healthy_ocean(now)
                                continue
                    else:
                        fish_confirm_streak += 1
                        required_streak = 1 if (best_fish.area_px >= 420 and best_fish.cy >= 250.0) else 2
                        if fish_confirm_streak >= required_streak:
                            fish_confirm_streak = 0
                            if walking:
                                adapter._up(fwd_b)
                                walking = False

                            t_fish_op = task_time.monotonic()
                            verified_fish, verify_yaw = self._verify_fish_multi_angle(
                                runtime,
                                adapter,
                                ocean_side,
                                target_quality=target_quality,
                                tracker=adaptive_tracker,
                            )
                            if runtime.stopped:
                                return False
                            verify_note = adaptive_tracker.record_verify_result(
                                verified=verified_fish is not None,
                                candidate=best_fish,
                                now=task_time.monotonic(),
                            )
                            if verify_note:
                                runtime.log(verify_note, detail=True)
                            if verified_fish is None:
                                rejected_verify_count += 1
                                runtime.log("换视角二次确认未见符合条件的鱼影（疑似水面反光或目标游走），继续沿海岸巡逻。", detail=True)
                                now_v = task_time.monotonic()
                                if best_fish.area_px < 260:
                                    rejected_fish_spots.append((best_fish.cx, best_fish.cy, now_v + 5.0))
                                    skip_fish_until = now_v + 0.55
                                else:
                                    # 大鱼影二次确认失手不进 5s 黑名单，仅短暂冷却 0.35s 避免把真大鱼拉黑略过。
                                    skip_fish_until = now_v + 0.35
                                sea_nudge_count = 0
                                sea_nudge_xy = None
                                in_place_steer_streak = 0
                                prev_motion_frame = None
                                _defer_healthy_ocean(now, now_v)
                                continue
                            best_fish = verified_fish
                            last_fish_seen_at = task_time.monotonic()
                            last_no_fish_hint_at = last_fish_seen_at
                            rejected_verify_count = 0
                            pre_aim_frame = runtime.capture()
                            if best_fish.is_gold and pre_aim_frame is not None:
                                sampler.submit(pre_aim_frame, "gold_fish")

                            gold_tag = "金边高品质" if best_fish.is_gold else ""
                            runtime.log(
                                f"多视角确认{gold_tag}鱼影（位置 {int(best_fish.cx)},{int(best_fish.cy)}，面积 {best_fish.area_px}），开始闭环瞄准抛竿。",
                                detail=True,
                            )
                            aim_kwargs = {
                                "mode": "strict",
                                "initial_target": best_fish,
                                "ocean_side": ocean_side,
                                "timeout_s": 5.5,
                                "target_quality": target_quality,
                            }
                            if aim_and_cast_reticle is _DEFAULT_AIM_AND_CAST_RETICLE:
                                aim_kwargs["tracker"] = adaptive_tracker
                            aim_res = aim_and_cast_reticle(
                                runtime,
                                adapter,
                                coastal_vision,
                                fishing_vision,
                                **aim_kwargs,
                            )
                            last_bag_check_at = 0.0
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_ticks = 0
                            bridge_state.lost_coast_ticks = 0
                            bridge_state.bridge_glide_until = 0.0

                            if aim_res.status == "stopped" or runtime.stopped:
                                return False
                            if aim_res.status != "stamina":
                                adapt_note = adaptive_tracker.record_aim_outcome(
                                    aim_res,
                                    candidate=best_fish,
                                    now=task_time.monotonic(),
                                )
                                if adapt_note:
                                    runtime.log(adapt_note, detail=True)
                                ring_diag = getattr(aim_res, "ring_diag", None)
                                cancel_r = getattr(aim_res, "cancel_reason", None)
                                gt_meta = {
                                    "target_xy": [round(float(best_fish.cx), 1), round(float(best_fish.cy), 1)],
                                    "box": [int(v) for v in best_fish.box],
                                    "area_px": int(best_fish.area_px),
                                    "source": str(getattr(aim_res, "target_source", None) or best_fish.source),
                                    "is_gold": bool(best_fish.is_gold),
                                    "target_quality": target_quality,
                                    "drop_xy": [int(aim_res.drop_xy[0]), int(aim_res.drop_xy[1])]
                                    if aim_res.drop_xy is not None
                                    else None,
                                    "ocean_side": ocean_side,
                                    "ocean_mode": adaptive_tracker.last_ocean_mode,
                                    "ring": (
                                        {
                                            "cov": round(float(ring_diag[0]), 3),
                                            "tr": int(ring_diag[1]),
                                            "ib": int(ring_diag[2]),
                                        }
                                        if ring_diag is not None
                                        else None
                                    ),
                                }
                                if (
                                    aim_res.status == "hit_cast"
                                    and pre_aim_frame is not None
                                    and not getattr(aim_res, "rejected_sources", ())
                                ):
                                    sampler.submit(pre_aim_frame, "reticle_hit", meta=gt_meta)
                                elif aim_res.status == "cancelled":
                                    gt_meta["cancel_reason"] = cancel_r or "timeout"
                                    if cancel_r == "on_target_miss" and pre_aim_frame is not None:
                                        sampler.submit(pre_aim_frame, "reticle_miss", meta=gt_meta)
                                    elif cancel_r in ("timeout", "no_reticle"):
                                        ret_frame = getattr(aim_res, "aim_frame", None)
                                        if ret_frame is None:
                                            ret_frame = getattr(aim_res, "frame", None)
                                        if ret_frame is not None:
                                            sampler.submit(ret_frame, "reticle_timeout", meta=gt_meta)
                            if aim_res.status == "stamina":
                                if verify_yaw:
                                    relative_camera(runtime.controller, -verify_yaw, 0)
                                cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                    runtime,
                                    food_vision,
                                    aim_res.frame,
                                    auto_eat=auto_eat,
                                    exhausted_recoveries=exhausted_recoveries,
                                    reason="抛竿时检测到角色没有力气",
                                )
                                if not cont:
                                    break
                                if ate_ok:
                                    eats += 1
                                    exhausted_recoveries = 0
                                    stall_grace_until = task_time.monotonic() + 3.2
                                _defer_healthy_ocean(t_fish_op)
                                continue
                            if aim_res.status == "cancelled":
                                aim_cancels += 1
                                cancel_reason = getattr(aim_res, "cancel_reason", None)
                                cancel_reasons[str(cancel_reason or "timeout")] += 1
                                if verify_yaw:
                                    relative_camera(runtime.controller, -verify_yaw, 0)
                                    runtime.sleep(0.08)
                                now_cancel = task_time.monotonic()
                                is_clamped = (
                                    cancel_reason == "out_of_range"
                                    or getattr(aim_res, "reason", "") == "clamped"
                                )
                                already_retried = (
                                    clamped_retry_spot is not None
                                    and now_cancel < clamped_retry_spot[2]
                                    and math.hypot(raw_fish_xy[0] - clamped_retry_spot[0], raw_fish_xy[1] - clamped_retry_spot[1]) <= 130.0
                                )
                                if is_clamped and not already_retried:
                                    # 达最大抛竿半径（clamped）：不直接 14s 拉黑，向海侧贴近（偏前同步前走）后复瞄重试 1 次。
                                    runtime.log("抛竿落点达最大半径，向海侧贴近一小步后立即复瞄重试。", detail=True)
                                    clamped_retry_spot = (raw_fish_xy[0], raw_fish_xy[1], now_cancel + 12.0)
                                    chk_ocean = _segment_ocean_nav(runtime.capture())
                                    chk_ocean_ratio = float(np.mean(chk_ocean[110:600, :] > 0)) if chk_ocean.size > 0 else 0.0
                                    if chk_ocean_ratio < 0.42 and ahead_corridor_water_ratio(chk_ocean) <= 0.22:
                                        sea_b = adapter.bindings.get("left" if ocean_side == "left" else "right")
                                        if sea_b is not None:
                                            adapter._down(sea_b)
                                            try:
                                                adapter.wait(0.35, restore=False)
                                            finally:
                                                adapter._up(sea_b)
                                        if best_fish.cy < 280.0 and not runtime.stopped and fwd_b is not None:
                                            if ahead_corridor_water_ratio(_segment_ocean_nav(runtime.capture())) <= 0.24:
                                                adapter._down(fwd_b)
                                                try:
                                                    adapter.wait(0.35, restore=False)
                                                finally:
                                                    adapter._up(fwd_b)
                                    sea_nudge_count = 1
                                    sea_nudge_xy = raw_fish_xy
                                    now_cl = task_time.monotonic()
                                    _defer_healthy_ocean(t_fish_op, now_cl)
                                    skip_fish_until = now_cl + 0.25
                                    continue
                                if is_clamped:
                                    expire_at = now_cancel + 8.0
                                    rejected_fish_spots.append((best_fish.cx, best_fish.cy, expire_at))
                                    if ((raw_fish_xy[0] - best_fish.cx) ** 2 + (raw_fish_xy[1] - best_fish.cy) ** 2) > (20.0 ** 2):
                                        rejected_fish_spots.append((raw_fish_xy[0], raw_fish_xy[1], expire_at))
                                    skip_fish_until = now_cancel + 1.8
                                    clamped_retry_spot = None
                                    sea_nudge_count = 0
                                    sea_nudge_xy = None
                                    _defer_healthy_ocean(t_fish_op, now_cancel)
                                    continue
                                # 假鱼影（on_target_miss / timeout / no_reticle）绝不清空 progress_anchor / bypass_anchor，
                                # 保持 14s 双坐标黑名单与分级阶梯冷却，防止在礁石尽头反复瞄准打断折返。
                                bridge_state.cancelled_streak += 1
                                base_cool = _cancel_fish_cooldown_s(cancel_reason)
                                cool_s = (
                                    base_cool
                                    if (cancel_reason == "no_reticle" and bridge_state.cancelled_streak == 1)
                                    else max(base_cool, min(12.0, 3.8 * bridge_state.cancelled_streak))
                                )
                                expire_at = now_cancel + 14.0
                                rejected_fish_spots.append((best_fish.cx, best_fish.cy, expire_at))
                                if ((raw_fish_xy[0] - best_fish.cx) ** 2 + (raw_fish_xy[1] - best_fish.cy) ** 2) > (20.0 ** 2):
                                    rejected_fish_spots.append((raw_fish_xy[0], raw_fish_xy[1], expire_at))
                                skip_fish_until = now_cancel + cool_s
                                clamped_retry_spot = None
                                sea_nudge_count = 0
                                sea_nudge_xy = None
                                _defer_healthy_ocean(t_fish_op, now_cancel)
                                continue

                            # 真正完成抛竿（非假鱼影取消）：重置连续取消计数与贴近重试状态。
                            bridge_state.cancelled_streak = 0
                            rejected_fish_spots.clear()
                            clamped_retry_spot = None
                            sea_nudge_count = 0
                            sea_nudge_xy = None
                            casts += 1
                            stamina_state = [exhausted_recoveries]
                            outcome, eat_inc = self._finish_cast_and_reel(
                                runtime,
                                adapter,
                                fishing_vision,
                                detector,
                                food_vision,
                                bite_timeout=bite_timeout,
                                reel_timeout=reel_timeout,
                                auto_eat=auto_eat,
                                record_harvest=record_harvest,
                                harvest_counts=harvest_counts,
                                cast_idx=casts,
                                drop_xy=aim_res.drop_xy,
                                tracker=adaptive_tracker,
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
                                matched_gold_target = (
                                    best_fish.is_gold
                                    and not getattr(aim_res, "rejected_sources", ())
                                    and (
                                        aim_res.drop_xy is None
                                        or math.hypot(
                                            aim_res.drop_xy[0] - best_fish.cx,
                                            aim_res.drop_xy[1] - best_fish.cy,
                                        )
                                        <= 110.0
                                    )
                                )
                                if matched_gold_target:
                                    gold_catches += 1
                                # 钓起真鱼后允许刷新长基线滞留起点，避免正常连钓多条鱼被误判滞留。
                                bridge_state.progress_anchor_feat = None
                                bridge_state.progress_anchor_walk = walk_time
                            elif outcome == "escaped":
                                escaped += 1
                                # Fish swam away: brief cooldown so if it is still nearby we can re-aim quickly.
                                skip_fish_until = task_time.monotonic() + 0.45
                            else:
                                misses += 1
                                skip_fish_until = task_time.monotonic() + 1.8

                            # Restore coastline yaw & top-down pitch after catch animation before resuming patrol.
                            runtime.sleep(0.45)
                            if verify_yaw:
                                relative_camera(runtime.controller, -verify_yaw, 0)
                                runtime.sleep(0.08)
                            self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
                            # 抛竿结束（起鱼/未咬钩/鱼游走/收线超时）后重置零鱼诊断锚点，避免刚钓完大鱼数秒就误报 60s 无鱼。
                            now_after_cast = task_time.monotonic()
                            last_healthy_ocean_at = now_after_cast
                            progress_wall_at = now_after_cast
                            progress_walk_anchor = walk_time
                            in_place_steer_streak = 0
                            last_fish_seen_at = now_after_cast
                            last_no_fish_hint_at = now_after_cast
                            rejected_verify_count = 0
                            pier_seen_streak = 0
                            fast_wall_streak = 0
                            stall_grace_until = now_after_cast + 2.5
                            continue
                else:
                    fish_confirm_streak = 0
                    sea_nudge_count = 0
                    sea_nudge_xy = None

                # 6. Coastline visual-servoing steering (含过桥盲走保持与抗入海口 90° 内拐锁).
                coast = analyze_coastline(
                    frame,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=ocean,
                )
                if coast.steer_err_x is not None and (
                    coast.ocean_ratio >= 0.16
                    or (coast.ocean_ratio >= 0.06 and abs(coast.steer_err_x) <= 200.0 and walking)
                ):
                    last_healthy_ocean_at = now

                # 6.1 偏离海岸自动返海守卫 + 草坡高地识别 + 22s 零有效行走全局看门狗。
                if auto_return_coast and now >= bridge_state.bridge_glide_until:
                    lost_ocean_s = now - last_healthy_ocean_at
                    inland_trigger = False
                    skip_rescan = False
                    return_log_msg = "检测到持续偏离海岸进入内陆，自动通过地图追踪海边「艾莎莎尼」返回海岸……"

                    if coast.ocean_ratio < 0.05 and lost_ocean_s >= 18.0:
                        inland_trigger = True

                    is_beach_cached: bool | None = None
                    need_beach_check = (
                        (coast.ocean_ratio < 0.04 and lost_ocean_s >= 10.0)
                        or (coast.ocean_ratio < 0.14 and lost_ocean_s >= 14.0)
                    )
                    if need_beach_check:
                        try:
                            from river_vision import is_coastal_beach_scene

                            is_beach_cached = bool(is_coastal_beach_scene(frame))
                        except Exception:
                            is_beach_cached = True
                        is_highland_grass = False
                        if is_beach_cached and coast.ocean_ratio < 0.14 and lost_ocean_s >= 14.0:
                            try:
                                lm_chk = segment_inland_edge_mask(frame)
                                if int(np.count_nonzero(lm_chk)) >= 180_000:
                                    sm_chk = segment_dry_sand_mask(frame, ocean_mask=ocean, land_mask=lm_chk)
                                    is_highland_grass = int(np.count_nonzero(sm_chk)) < 35_000
                            except Exception:
                                is_highland_grass = False
                        if (not is_beach_cached) or is_highland_grass:
                            inland_trigger = True
                            # 非沙滩/草坡高地跳过原地 360° 扫海，避免在悬崖顶重锁远处海面滞留草坡。
                            skip_rescan = True

                    if (now - progress_wall_at) >= 22.0:
                        walk_delta = walk_time - progress_walk_anchor
                        progress_wall_at = now
                        progress_walk_anchor = walk_time
                        if walk_delta < 2.0 and not inland_trigger:
                            inland_trigger = True
                            skip_rescan = True
                            return_log_msg = (
                                f"检测到连续 22s 零有效行走（累计步行 {walk_delta:.1f}s），"
                                "自动通过地图追踪海边「艾莎莎尼」返回海岸……"
                            )

                    if inland_trigger:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        adapter.release()
                        rescan_side = None if skip_rescan else _scan_ocean_side_360()
                        if runtime.stopped:
                            return False
                        if rescan_side is not None:
                            ocean_side = rescan_side
                            side_cn_r = "左侧" if ocean_side == "left" else "右侧"
                            runtime.log(
                                f"偏离海岸后 360° 扫描重新锁定{side_cn_r}海面，直接恢复巡逻。",
                                detail=True,
                            )
                        else:
                            runtime.log(return_log_msg)
                            ret_side = navigate_return_to_coast(
                                runtime,
                                adapter,
                                label="海岸巡逻自动钓鱼",
                                detector=detector,
                                pitch_down_fn=lambda: self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200),
                                scan_ocean_fn=lambda: _scan_ocean_side_360(prefer_side="right"),
                                relative_camera_fn=relative_camera,
                                allow_shoreline_shortcut=not skip_rescan,
                            )
                            if runtime.stopped:
                                return False
                            if ret_side is None:
                                end_reason = "偏离内陆返海失败"
                                runtime.log("自动通过地图返回海岸失败，结束本轮巡逻交由外层重试。")
                                break
                            ocean_side = ret_side
                            recent_pier_times.clear()
                        bridge_state = CoastalBridgeState(
                            origin_feat=bridge_state.origin_feat,
                            true_turnarounds=bridge_state.true_turnarounds,
                        )
                        now_rc = task_time.monotonic()
                        stall_ticks = 0
                        boulder_wall_streak = 0
                        fast_wall_streak = 0
                        pier_seen_streak = 0
                        in_place_steer_streak = 0
                        place_history.clear()
                        place_warned = False
                        prev_motion_frame = None
                        last_loop_at = now_rc
                        last_healthy_ocean_at = now_rc
                        progress_wall_at = now_rc
                        progress_walk_anchor = walk_time
                        stall_grace_until = now_rc + 2.5
                        skip_fish_until = max(skip_fish_until, now_rc + 1.5)
                        continue
                patrol_adapt_note = adaptive_tracker.record_patrol_tick(
                    now,
                    ocean_ratio=coast.ocean_ratio,
                    had_candidates=bool(raw_fishes) or (now < skip_fish_until),
                )
                if patrol_adapt_note:
                    runtime.log(patrol_adapt_note, detail=True)
                # 上游 c662fa7：长时间巡逻未确认可抛竿鱼影时输出可操作诊断提示（60s 节流）。
                if (now - last_fish_seen_at) >= 45.0 and (now - last_no_fish_hint_at) >= 60.0:
                    last_no_fish_hint_at = now
                    quality_label = {
                        "all": "全部鱼影",
                        "gold_priority": "优先金边",
                        "gold_only": "仅钓金边",
                    }.get(target_quality, "全部鱼影")
                    reject_note = (
                        f"，近段二次确认过滤 {rejected_verify_count} 次"
                        if rejected_verify_count > 0
                        else ""
                    )
                    adapt_tag = adaptive_tracker.diagnostic_tag()
                    adapt_note_h = f"，{adapt_tag}" if adapt_tag else ""
                    runtime.log(
                        f"已沿海岸巡逻 {int(now - last_fish_seen_at)}s 暂未确认可抛竿鱼影"
                        f"（当前深海占比 {coast.ocean_ratio * 100:.0f}%，目标策略：{quality_label}{reject_note}{adapt_note_h}）；"
                        "如附近明显有鱼却走过，请确认已关闭 HDR/画面滤镜、将视角滚轮拉远，并确保位于海边沙滩。"
                    )
                pier_hit_now, _ = detect_pier_ramp_or_dock(frame)
                pier_seen_streak = (pier_seen_streak + 1) if pier_hit_now else 0
                want_pier_bypass_cf = (
                    pier_seen_streak >= 2
                    and (now - last_pier_bypass_at) >= 14.0
                    and now >= bridge_state.bridge_glide_lock_until
                )
                glide_action = (
                    "normal"
                    if want_pier_bypass_cf
                    else evaluate_bridge_glide(bridge_state, coast, ocean_side, ocean, now=now, walking=walking)
                )
                if glide_action == "turn_around":
                    walking = False
                    sampler.submit(frame, "turnaround")
                    turn_recovery_level = (
                        min(2, turn_recovery_level + 1)
                        if (walk_time - last_turn_walk_rec) < 10.0
                        else 0
                    )
                    last_turn_walk_rec = walk_time
                    ocean_side = self._turn_around(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=adaptive_tracker,
                        recovery_level=turn_recovery_level,
                    )
                    turnarounds += 1
                    now_ta = task_time.monotonic()
                    _defer_healthy_ocean(now, now_ta)
                    last_t = max(0.0, bridge_state.last_turn_walk)
                    count_true = (walk_time - last_t) >= 18.0
                    if count_true and (now_ta - last_pier_bypass_at) < 25.0:
                        count_true = False
                        runtime.log(
                            f"距上次木栈桥绕行仅 {now_ta - last_pier_bypass_at:.1f}s（<25s），本次丢海掉头不计入往返完成次数。",
                            detail=True,
                        )
                    if count_true and patrol_mode == "single_pass" and map_suppressed_turns < 2:
                        last_ci_g = getattr(map_tracker, "last_coast_info", None)
                        has_seen_south = bool(
                            ever_saw_south_coast
                            or getattr(map_tracker, "visited_west_end", False)
                            or getattr(map_tracker, "visited_east_end", False)
                            or (last_ci_g is not None and getattr(last_ci_g, "is_south_coast_visible", False))
                        )
                        both_ends_g = bool(getattr(map_tracker, "visited_west_end", False)) and bool(
                            getattr(map_tracker, "visited_east_end", False)
                        )
                        if has_seen_south and not both_ends_g:
                            count_true = False
                            map_suppressed_turns += 1
                            runtime.log(
                                f"地图显示尚未完成东西双端覆盖（抑制 {map_suppressed_turns}/2），本次丢海掉头不计入往返完成次数。",
                                detail=True,
                            )
                    bridge_state.on_turn_around(now_ta, walk_time=walk_time, count_as_true=count_true)
                    progress_wall_at = now_ta
                    progress_walk_anchor = walk_time
                    in_place_steer_streak = 0
                    stall_ticks = 0
                    boulder_wall_streak = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    rejected_fish_spots.clear()
                    clamped_retry_spot = None
                    sea_nudge_count = 0
                    sea_nudge_xy = None
                    skip_fish_until = max(skip_fish_until, now_ta + 1.8)
                    stall_grace_until = now_ta + 3.0
                    sprint_unlock_at = now_ta + 0.5
                    continue
                if glide_action == "search":
                    in_place_steer_streak = 0
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    search_dx = -130 if ocean_side == "left" else 130
                    relative_camera(runtime.controller, search_dx, 0)
                    runtime.sleep(0.10)
                    continue
                if (not want_pier_bypass_cf) and glide_action == "normal":
                    err_x = coast.steer_err_x
                    if err_x is not None and abs(err_x) > 215.0 and in_place_steer_streak < 6:
                        in_place_steer_streak += 1
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        dx = int(max(-260, min(260, round(err_x * 0.40))))
                        relative_camera(runtime.controller, dx, 0)
                        last_err_x = err_x
                        prev_motion_frame = None
                        runtime.sleep(0.10)
                        continue
                    if err_x is None or abs(err_x) <= 215.0:
                        in_place_steer_streak = 0
                    if err_x is not None and abs(err_x) > 38.0:
                        gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                        dx = int(max(-145, min(145, round(err_x * gain))))
                        if abs(dx) >= 12:
                            relative_camera(runtime.controller, dx, 0)
                    if err_x is not None:
                        last_err_x = err_x
                else:
                    in_place_steer_streak = 0
                # glide_action == "glide" 时保持直行航向 dx=0 跨过桥梁/入海口。

                # 7. Hold forward key to patrol along the shoreline.
                # 注意：绝不再按纯时间 `record_clean_walk` 清零 `bypass_stage`（顶着斜礁石滑行会误清零），
                # 改为仅在下方 ORB 里程计 `update_progress_anchor` 实证前进 >= 90px 后清零。
                if (not want_pier_bypass_cf) and (not walking):
                    adapter._down(fwd_b)
                    walking = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0

                # 巡海钓鱼保持普通步行（关闭自动奔跑），换取更高鱼影识别准确率、更少越界漏鱼与瞄准超时。

                # 8. 严格优先级：木栈桥主动提前绕过（未在抛竿/瞄准中）> 主动秒判尽头巨石墙 > 双尺度卡阻检测。
                trigger_turnaround = False
                force_turnaround = False
                pier_already_tried = False
                pier_deadlock_turn = False
                pier_budget_recorded = False
                fast_wall_triggered = False
                curr_feat = None
                if want_pier_bypass_cf:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    pier_seen_streak = 0
                    fast_wall_streak = 0
                    t_pb0 = task_time.monotonic()
                    pier_already_tried = True
                    if not _consume_pier_bypass_budget(t_pb0):
                        runtime.log("木栈桥区域 50s 内连续绕行未脱离，强制 180° 掉头驶向开阔海滩。")
                        last_pier_bypass_at = t_pb0
                        trigger_turnaround = True
                        force_turnaround = True
                        pier_deadlock_turn = True
                    else:
                        pier_budget_recorded = True
                        runtime.log("识别到海边木栈桥（非海岸尽头），开始闭环向内陆绕过坡道端头……")
                        pier_ok, walking_pb = try_bypass_wooden_pier(
                            runtime,
                            adapter,
                            bridge_state,
                            ocean_side,
                            is_pier_fn=detect_pier_ramp_or_dock,
                            canopy_fn=detect_pier_umbrella_canopy,
                            segment_fn=segment_coastal_shore_water,
                            land_fn=segment_inland_edge_mask,
                            sand_fn=lambda im, wm, lm: segment_dry_sand_mask(im, ocean_mask=wm, land_mask=lm),
                            motion_fn=coastal_scene_motion,
                            jump_check_fn=has_jump_prompt,
                            auto_jump=True,
                        )
                        now_pb = task_time.monotonic()
                        _defer_healthy_ocean(t_pb0, now_pb)
                        last_pier_bypass_at = now_pb
                        if runtime.stopped:
                            return False
                        if pier_ok:
                            walking = walking_pb
                            stall_ticks = 0
                            boulder_wall_streak = 0
                            in_place_steer_streak = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            last_loop_at = now_pb
                            progress_wall_at = now_pb
                            progress_walk_anchor = walk_time
                            stall_grace_until = max(stall_grace_until, now_pb + 2.0)
                            skip_fish_until = max(skip_fish_until, now_pb + 3.0)
                            continue
                        trigger_turnaround = True
                        force_turnaround = True
                        pier_deadlock_turn = True

                # 正常行走主动秒判海岸尽头巨石墙（每 0.35s 采检，连续 2 帧阻挡率 >=78% 立即 180° 掉头，不等 4.4s 卡死）。
                if (
                    not trigger_turnaround
                    and walking
                    and (not pier_hit_now)
                    and glide_action != "glide"
                    and now >= bridge_state.bridge_glide_lock_until
                    and now >= bridge_state.post_turn_grace_until
                ):
                    if (now - last_fast_wall_at) >= 0.35:
                        last_fast_wall_at = now
                        fw_hit, fw_blk = has_ahead_boulder_wall(frame, deep_ocean_mask=ocean)
                        if fw_hit and fw_blk >= 0.78:
                            fast_wall_streak += 1
                            if fast_wall_streak >= 2:
                                if walking:
                                    adapter._up(fwd_b)
                                    walking = False
                                runtime.log(
                                    f"前方识别到海岸尽头巨石墙（阻挡率 {fw_blk:.0%}），立即 180° 掉头。"
                                )
                                fast_wall_streak = 0
                                trigger_turnaround = True
                                force_turnaround = True
                                fast_wall_triggered = True
                        else:
                            fast_wall_streak = 0
                else:
                    fast_wall_streak = 0

                if trigger_turnaround:
                    pass
                elif now < stall_grace_until:
                    prev_motion_frame = frame
                    prev_motion_at = now
                    place_history.clear()
                    last_place_sample_walk = walk_time
                    place_warned = False
                    stall_ticks = 0
                else:
                    if not place_history or walk_time - last_place_sample_walk >= 0.85:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                        if bridge_state.origin_feat is None and walk_time >= 2.5 and curr_feat.descriptors is not None:
                            bridge_state.origin_feat = curr_feat
                        elif check_origin_revisit(
                            bridge_state, walk_time, curr_feat, match_shore_progress, patrol_mode=patrol_mode
                        ):
                            end_reason = "环岛全海岸巡逻一周"
                            runtime.log("已完成环岛全海岸线巡逻一周，本阶段正常结束。")
                            break
                        has_history_window = False
                        stagnant_match: tuple[float, int, float, float] | None = None
                        for old_wt, old_feat in place_history:
                            dt_w = walk_time - old_wt
                            if dt_w < 2.4:
                                continue
                            has_history_window = True
                            matched, n_in, dy_px, dx_px, _ = match_shore_progress(old_feat, curr_feat)
                            if matched and (dy_px / dt_w) <= 20.0:
                                stagnant_match = (dt_w, n_in, dy_px, dx_px)
                                break
                        hard_stall, advanced = update_progress_anchor(
                            bridge_state, walk_time, curr_feat, match_shore_progress,
                            stagnant_now=(stagnant_match is not None),
                            has_history_window=has_history_window,
                        )
                        if advanced:
                            rejected_fish_spots.clear()
                        if hard_stall:
                            runtime.log(
                                f"长基线地标持续滞留原地（纯行走 {walk_time - bridge_state.progress_anchor_walk:.1f}s 未前进），直接掉头折返。",
                                detail=True,
                            )
                            trigger_turnaround = True
                            force_turnaround = True
                        elif stagnant_match is not None:
                            dt_w, n_in, dy_px, dx_px = stagnant_match
                            if place_warned:
                                runtime.log(
                                    f"视觉地标持续未前进（{dt_w:.1f}s 内纵向位移 {dy_px:+.0f}px，横向 {dx_px:+.0f}px，匹配 {n_in} 点），触发避障/掉头。",
                                    detail=True,
                                )
                                trigger_turnaround = True
                            else:
                                place_warned = True
                        else:
                            place_warned = False
                        place_history.append((walk_time, curr_feat))
                        place_history = [item for item in place_history if walk_time - item[0] <= 7.5]
                        last_place_sample_walk = walk_time

                    if not trigger_turnaround:
                        if prev_motion_frame is None:
                            prev_motion_frame = frame
                            prev_motion_at = now
                        elif now - prev_motion_at >= 0.40:
                            motion = coastal_scene_motion(
                                prev_motion_frame,
                                frame,
                                ocean_side=ocean_side,
                                ocean_mask=ocean,
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            if motion < 1.8 or (not coast.has_ahead_coast and motion < 2.8):
                                stall_ticks += 1
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                    # 非过桥态且低位移时连续 4 拍检测到正前方巨型礁石横墙，提前跳过绕障直接掉头。
                    if glide_action == "glide" or stall_ticks == 0:
                        boulder_wall_streak = 0
                    elif not trigger_turnaround and stall_ticks >= 2:
                        wall_hit, wall_blk = has_ahead_boulder_wall(frame, deep_ocean_mask=ocean)
                        boulder_wall_streak = (boulder_wall_streak + 1) if wall_hit else 0
                        if boulder_wall_streak >= 4:
                            runtime.log(
                                f"正前方持续检测到巨型礁石横墙（阻挡率 {wall_blk:.0%}），跳过绕障直接掉头。",
                                detail=True,
                            )
                            trigger_turnaround = True
                            force_turnaround = True

                if trigger_turnaround:
                    is_pier_frame = bool(pier_hit_now or detect_pier_ramp_or_dock(frame)[0])
                    if (not is_pier_frame) and (not force_turnaround) and glide_action != "glide":
                        wall_hit, wall_blk = has_ahead_boulder_wall(frame, deep_ocean_mask=ocean)
                        if wall_hit:
                            runtime.log(
                                f"卡阻点正前方为巨型礁石横墙（阻挡率 {wall_blk:.0%}），跳过第 1 阶内陆绕障直接 180° 掉头。",
                                detail=True,
                            )
                            force_turnaround = True
                    if curr_feat is None:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                    if (not is_pier_frame) and (not force_turnaround) and should_skip_bypass_on_wall(
                        bridge_state, curr_feat, match_shore_progress
                    ):
                        runtime.log(
                            "第 1 阶绕障后仍停留在同一礁石/悬崖墙前（未产生有效纵向前进），直接 180° 掉头折返。",
                            detail=True,
                        )
                        force_turnaround = True
                    t_stall_op = task_time.monotonic()
                    prev_probe_at = map_tracker.last_probe_at
                    prev_disabled_until = map_tracker.disabled_until
                    prev_vw_cf = bool(getattr(map_tracker, "visited_west_end", False))
                    force_turnaround, curr_map_xy = probe_map_stall_decision(
                        runtime, adapter, map_tracker, bridge_state, ocean_side,
                        now=task_time.monotonic(), force_turnaround=force_turnaround,
                        is_pier_frame=is_pier_frame,
                        allow_force_probe=(fast_wall_triggered and patrol_mode == "single_pass"),
                    )
                    if runtime.stopped:
                        return False
                    # 若本次确实打开并关闭过 M 地图，补压 2 步最俯视 pitch 防止镜头被地图退场拉平。
                    map_probed = (
                        not map_tracker.disabled_star_sea
                        and (
                            curr_map_xy is not None
                            or (
                                map_tracker.last_probe_at != prev_probe_at
                                and map_tracker.disabled_until <= prev_disabled_until
                            )
                        )
                    )
                    if map_probed:
                        self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                        if runtime.stopped:
                            return False
                    end_turn_from_side: str | None = None
                    ci_turn = getattr(map_tracker, "last_coast_info", None) if curr_map_xy is not None else None
                    is_pier_map = bool(ci_turn is not None and getattr(ci_turn, "is_near_pier", False))
                    if ci_turn is not None and ci_turn.is_south_coast_visible:
                        # 南海岸可见时以 M 地图真值判定栈桥区，防止开阔海滩中段视觉假阳性覆盖地图真值。
                        is_pier_zone = is_pier_map
                    else:
                        is_pier_zone = is_pier_frame or is_pier_map
                    if is_pier_zone and not prev_vw_cf and hasattr(map_tracker, "visited_west_end"):
                        map_tracker.visited_west_end = False
                    if ci_turn is not None and ci_turn.is_south_coast_visible:
                        ever_saw_south_coast = True
                        if is_pier_zone:
                            runtime.log("卡阻点位于木栈桥区域（非海岸尽头），忽略尽头掉头与 dead_end 拦截。", detail=True)
                        else:
                            if ci_turn.near_west_end:
                                runtime.log("海岸卡阻折返点确认（地图确认已达西尽头）。")
                                force_turnaround = True
                                end_turn_from_side = "left"
                            elif ci_turn.near_east_end:
                                runtime.log("海岸卡阻折返点确认（地图确认已达东尽头）。")
                                force_turnaround = True
                                end_turn_from_side = "right"
                            elif pier_already_tried and pier_deadlock_turn:
                                if pier_budget_recorded and recent_pier_times:
                                    recent_pier_times.pop()
                                force_turnaround = False
                                pier_deadlock_turn = False
                                runtime.log(
                                    "M 地图确认当前位于开阔海滩中段（非木栈桥/尽头），取消假栈桥强制掉头改走常规绕障。",
                                    detail=True,
                                )
                            if not force_turnaround and is_heading_into_coast_end(ocean_side, ci_turn):
                                runtime.log(
                                    "地图确认正朝海岸尽头墙前进，跳过绕桥直接 180° 掉头。",
                                    detail=True,
                                )
                                force_turnaround = True
                    if curr_map_xy is not None and map_tracker.last_probe_at != prev_probe_at:
                        if (
                            last_stall_map_xy is not None
                            and math.hypot(curr_map_xy[0] - last_stall_map_xy[0], curr_map_xy[1] - last_stall_map_xy[1]) < 26.0
                        ):
                            same_map_stall_streak += 1
                        else:
                            same_map_stall_streak = 1
                        last_stall_map_xy = curr_map_xy
                        if same_map_stall_streak >= 2:
                            pier_deadlock_turn = True
                            if not force_turnaround:
                                runtime.log(
                                    "同一地图坐标（<26px）连续 2 次卡阻未脱离，强制立即 180° 掉头。",
                                    detail=True,
                                )
                                force_turnaround = True
                    bypassed, walking_after = (False, False)
                    if is_pier_zone and (not pier_already_tried) and (not pier_deadlock_turn):
                        if not _consume_pier_bypass_budget(task_time.monotonic()):
                            runtime.log("木栈桥区域 50s 内连续绕行未脱离，强制 180° 掉头驶向开阔海滩。")
                            last_pier_bypass_at = task_time.monotonic()
                            force_turnaround = True
                            pier_deadlock_turn = True
                            pier_seen_streak = 0
                        else:
                            runtime.log("识别到海边木栈桥（非海岸尽头），开始闭环向内陆绕过坡道端头……")
                            bypassed, walking_after = try_bypass_wooden_pier(
                                runtime,
                                adapter,
                                bridge_state,
                                ocean_side,
                                is_pier_fn=detect_pier_ramp_or_dock,
                                canopy_fn=detect_pier_umbrella_canopy,
                                segment_fn=segment_coastal_shore_water,
                                land_fn=segment_inland_edge_mask,
                                sand_fn=lambda im, wm, lm: segment_dry_sand_mask(im, ocean_mask=wm, land_mask=lm),
                                motion_fn=coastal_scene_motion,
                                jump_check_fn=has_jump_prompt,
                                auto_jump=True,
                            )
                            last_pier_bypass_at = task_time.monotonic()
                            pier_seen_streak = 0
                    elif (not is_pier_zone) and (not force_turnaround):
                        if bridge_state.bypass_stage == 0 and getattr(curr_feat, "descriptors", None) is not None:
                            bridge_state.bypass_anchor_feat = curr_feat
                        bypassed, walking_after = try_bypass_coastal_obstacle(
                            runtime, adapter, bridge_state, ocean_side,
                            segment_fn=_segment_ocean_nav, motion_fn=coastal_scene_motion,
                            jump_check_fn=has_jump_prompt, auto_jump=True,
                        )
                    stall_ticks = 0
                    boulder_wall_streak = 0
                    fast_wall_streak = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    if bypassed:
                        walking = walking_after
                        now_bp = task_time.monotonic()
                        _defer_healthy_ocean(t_stall_op, now_bp)
                        progress_wall_at = now_bp
                        progress_walk_anchor = walk_time
                        in_place_steer_streak = 0
                        stall_grace_until = now_bp + 1.4
                        sprint_unlock_at = now_bp + 0.5
                        # 绕障后短暂忽略假鱼影，确保能验证是否真正通过障碍。
                        skip_fish_until = max(skip_fish_until, now_bp + 3.5)
                        continue
                    walking = False
                    escaped_pp = handle_turnaround_ping_pong(
                        runtime, adapter, map_tracker, bridge_state, ocean_side,
                        walk_time=walk_time, now=task_time.monotonic(), curr_xy=curr_map_xy,
                        segment_fn=_segment_ocean_nav, relative_camera_fn=relative_camera,
                        land_fn=segment_inland_edge_mask,
                        jump_check_fn=has_jump_prompt, auto_jump=True,
                        # 南海岸可见时仅真东西双端尽头写入 dead_ends，防止中段卡阻被误记为永久尽头。
                        record_dead_end=(not is_pier_zone) and (
                            bool(ci_turn.near_west_end or ci_turn.near_east_end)
                            if (ci_turn is not None and ci_turn.is_south_coast_visible)
                            else True
                        ),
                    )
                    if runtime.stopped:
                        return False
                    sampler.submit(frame, "turnaround")
                    turn_recovery_level = (
                        min(2, turn_recovery_level + 1)
                        if (walk_time - last_turn_walk_rec) < 10.0
                        else 0
                    )
                    last_turn_walk_rec = walk_time
                    ocean_side = self._turn_around(
                        runtime,
                        adapter,
                        end_turn_from_side or ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=adaptive_tracker,
                        recovery_level=turn_recovery_level,
                    )
                    turnarounds += 1
                    now_ta = task_time.monotonic()
                    _defer_healthy_ocean(t_stall_op, now_ta)
                    count_true_cf = (not escaped_pp) and (not is_pier_zone)
                    if (
                        count_true_cf
                        and patrol_mode == "single_pass"
                        and ci_turn is not None
                        and ci_turn.is_south_coast_visible
                        and ci_turn.dx_west is not None
                        and map_suppressed_turns < 2
                    ):
                        both_ends = bool(getattr(map_tracker, "visited_west_end", False)) and bool(
                            getattr(map_tracker, "visited_east_end", False)
                        )
                        first_mid = (
                            bridge_state.true_turnarounds == 0
                            and (not ci_turn.near_west_end)
                            and (not ci_turn.near_east_end)
                        )
                        later_incomplete = bridge_state.true_turnarounds >= 1 and not both_ends
                        if first_mid or later_incomplete:
                            count_true_cf = False
                            map_suppressed_turns += 1
                            runtime.log(
                                f"地图显示尚未完成东西双端覆盖（抑制 {map_suppressed_turns}/2），本次折返不计入往返完成次数。",
                                detail=True,
                            )
                    bridge_state.on_turn_around(now_ta, walk_time=walk_time, count_as_true=count_true_cf)
                    progress_wall_at = now_ta
                    progress_walk_anchor = walk_time
                    in_place_steer_streak = 0
                    last_stall_map_xy = None
                    same_map_stall_streak = 0
                    pier_seen_streak = 0
                    fast_wall_streak = 0
                    rejected_fish_spots.clear()
                    clamped_retry_spot = None
                    sea_nudge_count = 0
                    sea_nudge_xy = None
                    skip_fish_until = max(skip_fish_until, now_ta + 1.8)
                    stall_grace_until = now_ta + 3.0
                    sprint_unlock_at = now_ta + 0.5
                    continue

                runtime.sleep(0.08)
        except TaskStopped:
            if not end_reason:
                end_reason = "手动停止"
            raise
        finally:
            from telemetry import record_task_metrics

            record_task_metrics(
                mode="coastal",
                casts=casts,
                catches=catches,
                gold_catches=gold_catches,
                eats=eats,
                turnarounds=turnarounds,
                target_quality=target_quality,
                walk_s=round(walk_time, 1),
                aim_cancels=aim_cancels,
                cancel_reasons=dict(cancel_reasons),
                escaped=escaped,
                misses=misses,
            )
            adapter.release()
            if patrol_started or casts > 0 or catches > 0 or turnarounds > 0 or eats > 0:
                gold_note_end = f"（含金边 {gold_catches} 次）" if gold_catches > 0 else ""
                eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
                turn_note_end = f"，折返 {turnarounds} 次" if turnarounds > 0 else ""
                harvest_summary = format_harvest_summary(harvest_counts, catches)
                harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
                final_reason = end_reason or ("手动停止" if runtime.stopped else "")
                reason_note = f"（{final_reason}）" if final_reason else ""
                runtime.log(
                    f"海岸巡逻自动钓鱼结束{reason_note}：共抛竿 {casts} 次，完成收竿 {catches} 次{gold_note_end}{turn_note_end}{eat_note_end}{harvest_note}。"
                )
        return True

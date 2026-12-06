"""Offline regression tests for safe auto-eating and AFK fishing blocking-popup recovery."""
from __future__ import annotations

from dataclasses import dataclass
from unittest import mock
import unittest

import numpy as np

try:
    from tests._support import ensure_paths
except ImportError:
    from _support import ensure_paths

ensure_paths()
import fishing_vision as fv_mod
from fishing_vision import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    _matches_blocking_overlay_texts,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
)
from food_vision import (
    FOOD_SLOT_ROI,
    FOOD_Z_ROI,
    FoodStatus,
    FoodVision,
    LOW_STAMINA_STRIP_ROI,
    LOW_STAMINA_TOAST_CC_THRESHOLD,
    OVEREAT_BUBBLE_ROI,
    OVEREAT_CHOICE_ROI,
    VK_ESCAPE,
    VK_Z,
    dismiss_overeat_confirm,
    is_overeat_confirm_texts,
    perform_safe_eat,
)
from daily.exploration import (
    DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
    Exploration,
    match_dialogue_choice_blacklist,
)


@dataclass(frozen=True)
class _FakeOCRHit:
    text: str
    box: tuple[int, int, int, int] = (500, 420, 80, 32)


class _FakeRuntime:
    def __init__(self, frames: list[str], ocr_by_frame: dict[str, list[_FakeOCRHit]]):
        self._frames = list(frames)
        self._ocr_by_frame = ocr_by_frame
        self._idx = 0
        self.stopped = False
        self.keys: list[int] = []
        self.clicks: list[tuple[int, int]] = []
        self.clicked_boxes: list[tuple[int, int, int, int]] = []
        self.logs: list[str] = []

    def capture(self):
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f
        return self._frames[-1]

    def sleep(self, _seconds: float) -> None:
        return None

    def press_key(self, target, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.keys.append(target)
        return True

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.clicks.append((x, y))
        return True

    def click_box(self, box, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.clicked_boxes.append(tuple(box))
        return True

    def ocr(self, *, roi=None, frame=None):
        del roi
        return list(self._ocr_by_frame.get(str(frame), ()))

    def find_text(self, patterns, *, roi=None, frame=None):
        del roi
        hits = self._ocr_by_frame.get(str(frame), ())
        for pat in (patterns if isinstance(patterns, (list, tuple)) else (patterns,)):
            for hit in hits:
                if pat in hit.text:
                    return hit
        return None

    def log(self, text: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(text)


class _FakeFoodVision:
    def __init__(self, state_map: dict[str, tuple[bool, bool, bool]]):
        self._state_map = state_map

    def is_hud_visible(self, frame) -> bool:
        return self._state_map.get(str(frame), (False, False, False))[0]

    def inspect(self, frame) -> FoodStatus:
        hud, zero, cfg = self._state_map.get(str(frame), (False, False, False))
        if not zero:
            return FoodStatus(False, False, False)
        return FoodStatus(hud_visible=hud, hunger_zero=True, food_configured=cfg)


class _FakeFishingVision:
    rod_action_ready = True
    tool_tab_ready = True

    def __init__(self, *, equipped_frames: set[str], tab_visible_frames: set[str]):
        self._equipped = equipped_frames
        self._tab = tab_visible_frames

    def is_fishing_rod_equipped(self, frame) -> bool:
        return str(frame) in self._equipped

    def is_fishing_rod_active(self, frame) -> bool:
        return False

    def is_tool_visible(self, frame) -> bool:
        return str(frame) in self._tab


class TestSafeEatingAndOvereatRecovery(unittest.TestCase):
    def test_overeat_confirm_text_matching(self) -> None:
        self.assertTrue(is_overeat_confirm_texts(["现在似乎还不是很饿，", "需要吃饭吗？"]))
        self.assertTrue(is_overeat_confirm_texts(["角色还不是很饿，继续食用将无法完全恢复力气", "取消", "确认"]))
        self.assertTrue(is_overeat_confirm_texts(["当前饱食度已满，是否继续食用？"]))
        self.assertFalse(is_overeat_confirm_texts(["种星月卡每日福利", "点击任意处领取奖励"]))
        self.assertFalse(is_overeat_confirm_texts(["获得物品", "点击屏幕继续"]))

    def test_overeat_rois_cover_real_dialogue_bubble_and_choice_capsules(self) -> None:
        def _box_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
            ix, iy, iw, ih = inner
            ox, oy, ow, oh = outer
            return ix >= ox and iy >= oy and (ix + iw) <= (ox + ow) and (iy + ih) <= (oy + oh)

        # Real 1280x720 measurements from in-game overeat prompt screenshot:
        continue_pill = (862, 354, 125, 46)
        cancel_pill = (862, 410, 88, 47)
        bubble_text = (537, 574, 194, 58)
        self.assertTrue(_box_inside(continue_pill, OVEREAT_CHOICE_ROI))
        self.assertTrue(_box_inside(cancel_pill, OVEREAT_CHOICE_ROI))
        self.assertTrue(_box_inside(bubble_text, OVEREAT_BUBBLE_ROI))

    def test_dismiss_overeat_confirm_uses_choice_roi_and_clicks_cancel(self) -> None:
        continue_box = (862, 354, 125, 46)
        cancel_box = (862, 410, 88, 47)
        seen_rois: list[tuple[int, int, int, int]] = []

        class _RoiAwareRuntime(_FakeRuntime):
            def ocr(self, *, roi=None, frame=None):
                del frame
                seen_rois.append(tuple(roi))
                if tuple(roi) == OVEREAT_CHOICE_ROI:
                    return [
                        _FakeOCRHit("继续食用", box=continue_box),
                        _FakeOCRHit("取消", box=cancel_box),
                    ]
                if tuple(roi) == OVEREAT_BUBBLE_ROI:
                    return [_FakeOCRHit("现在似乎还不是很饿，需要吃饭吗？", box=(537, 574, 194, 58))]
                return []

        rt = _RoiAwareRuntime(frames=["prompt"], ocr_by_frame={})
        self.assertTrue(dismiss_overeat_confirm(rt, "prompt"))
        # Choice ROI alone suffices when `继续食用` + `取消` are both visible (1 OCR call).
        self.assertEqual(seen_rois, [OVEREAT_CHOICE_ROI])
        self.assertEqual(rt.clicked_boxes, [cancel_box])
        self.assertEqual(rt.keys, [])

    def test_dialogue_choice_blacklist_protects_continue_eating_option(self) -> None:
        matched = match_dialogue_choice_blacklist(
            ["继续食用", "取消"],
            DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
        )
        self.assertEqual(matched, "继续食用")

    def test_dual_track_low_stamina_toast_triggers_eat_when_hunger_nonzero(self) -> None:
        fv = FoodVision()
        self.assertTrue(fv.ready)
        self.assertTrue(fv.toast_ready)
        self.assertIsNotNone(fv._z_tpl)
        self.assertIsNotNone(fv._empty_gray)
        self.assertIsNotNone(fv._no_stamina_gray)

        def _make_frame(*, with_toast: bool, configured_food: bool, pill_dark_bgr=(66, 72, 79)):
            frame = np.full((720, 1280, 3), (210, 222, 220), dtype=np.uint8)
            # Place either empty placeholder or a colorful dish inside FOOD_SLOT_ROI first,
            # then overlay the bottom-edge [Z] keycap inside FOOD_Z_ROI (matching real HUD layering).
            fx, fy, fw, fh = FOOD_SLOT_ROI
            if configured_food:
                frame[fy : fy + fh, fx : fx + fw] = (40, 180, 210)
            else:
                eh, ew = fv._empty_gray.shape[:2]
                empty_bgr = np.repeat(fv._empty_gray[:, :, None], 3, axis=2)
                frame[fy + 4 : fy + 4 + eh, fx + 4 : fx + 4 + ew] = empty_bgr
            zx, zy, _, _ = FOOD_Z_ROI
            zh, zw = fv._z_tpl.shape[:2]
            frame[zy + 4 : zy + 4 + zh, zx + 4 : zx + 4 + zw] = fv._z_tpl
            if with_toast:
                # Paint the top-center dark toast pill and paste the "没有力气" glyphs.
                frame[162:208, 410:872] = pill_dark_bgr
                th, tw = fv._no_stamina_gray.shape[:2]
                toast_bgr = np.repeat(fv._no_stamina_gray[:, :, None], 3, axis=2)
                frame[173 : 173 + th, 432 : 432 + tw] = toast_bgr
            return frame

        # Non-zero hunger + low-stamina toast + configured food -> triggers Track 2!
        st_pos = fv.inspect(_make_frame(with_toast=True, configured_food=True))
        self.assertTrue(st_pos.hud_visible)
        self.assertFalse(st_pos.hunger_zero)
        self.assertTrue(st_pos.low_stamina_toast)
        self.assertTrue(st_pos.food_configured)
        self.assertTrue(st_pos.should_eat)
        self.assertGreaterEqual(st_pos.toast_score, LOW_STAMINA_TOAST_CC_THRESHOLD)

        # Non-zero hunger + low-stamina toast + EMPTY food slot -> must NOT press Z!
        st_empty = fv.inspect(_make_frame(with_toast=True, configured_food=False))
        self.assertTrue(st_empty.hud_visible)
        self.assertTrue(st_empty.low_stamina_toast)
        self.assertFalse(st_empty.food_configured)
        self.assertFalse(st_empty.should_eat)

        # Dark toast pill WITHOUT "没有力气" text (e.g. another toast) -> rejected!
        other_toast = _make_frame(with_toast=False, configured_food=True)
        other_toast[162:208, 410:872] = (66, 72, 79)
        sx, sy, sw, sh = LOW_STAMINA_STRIP_ROI
        self.assertEqual(other_toast[sy : sy + sh, sx : sx + sw].shape[:2], (sh, sw))
        st_other = fv.inspect(other_toast)
        self.assertFalse(st_other.low_stamina_toast)
        self.assertFalse(st_other.should_eat)

    def test_perform_safe_eat_waits_for_slow_animation_without_double_z(self) -> None:
        # Hunger stays 0 for 3 polls while chewing (~1.5-2.0s), then updates to >0 on poll 4.
        rt = _FakeRuntime(
            frames=["zero", "zero", "zero", "full"],
            ocr_by_frame={},
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "full": (True, False, True),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=3.6,
            poll_interval_s=0.01,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 1)
        self.assertEqual(latest, "full")
        # Must press Z exactly ONCE — no premature double-Z!
        self.assertEqual(rt.keys, [VK_Z])

    def test_perform_safe_eat_cancels_overeat_modal_and_stops_loop(self) -> None:
        cancel_box = (480, 460, 110, 38)
        rt = _FakeRuntime(
            frames=["modal", "full"],
            ocr_by_frame={
                "modal": [
                    _FakeOCRHit("现在还不是很饿，继续食用将无法恢复力气"),
                    _FakeOCRHit("取消", box=cancel_box),
                    _FakeOCRHit("确认", box=(680, 460, 110, 38)),
                ],
                "full": [],
            },
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "modal": (False, False, False),
            "full": (True, False, True),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.01,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(latest, "full")
        self.assertEqual(rt.keys, [VK_Z])
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    def test_dismiss_overeat_confirm_falls_back_to_escape(self) -> None:
        rt = _FakeRuntime(
            frames=["modal"],
            ocr_by_frame={
                "modal": [_FakeOCRHit("角色还不是很饿，无法完全恢复体力")],
            },
        )
        self.assertTrue(dismiss_overeat_confirm(rt, "modal"))
        self.assertEqual(rt.keys, [VK_ESCAPE])
        self.assertEqual(rt.clicked_boxes, [])


class TestMonthlyCardAndBlockingPopupRecovery(unittest.TestCase):
    def test_overlay_classifier_accepts_monthly_card_and_rejects_purchase(self) -> None:
        self.assertEqual(
            _matches_blocking_overlay_texts(["种星月卡每日福利", "有效期：28天", "点击任意处领取奖励"]),
            "monthly_card",
        )
        self.assertEqual(
            _matches_blocking_overlay_texts(["获得物品", "点击屏幕继续"]),
            "reward_overlay",
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["种星月卡", "立即购买", "点击任意处继续"])
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["确定退出游戏吗？"])
        )

    def test_ensure_fishing_rod_clears_monthly_card_then_reward_at_startup(self) -> None:
        rt = _FakeRuntime(
            frames=["reward", "hud_rod"],
            ocr_by_frame={
                "monthly_card": [
                    _FakeOCRHit("种星月卡每日福利"),
                    _FakeOCRHit("点击任意处领取奖励"),
                ],
                "reward": [
                    _FakeOCRHit("获得物品"),
                    _FakeOCRHit("点击屏幕继续"),
                ],
                "hud_rod": [],
            },
        )
        fv = _FakeFishingVision(
            equipped_frames={"hud_rod"},
            tab_visible_frames={"hud_rod"},
        )
        ok = ensure_fishing_rod_equipped(rt, adapter=object(), vision=fv, frame="monthly_card")
        self.assertTrue(ok)
        # Clicked twice: once to claim monthly card, once to dismiss 获得物品.
        self.assertEqual(len(rt.clicks), 2)

    def test_dismiss_fishing_blocking_popup_clears_overeat_dialog(self) -> None:
        cancel_box = (470, 455, 100, 36)
        rt = _FakeRuntime(
            frames=["hud_rod"],
            ocr_by_frame={
                "overeat": [
                    _FakeOCRHit("还不是很饿，继续食用将无法完全恢复力气"),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "hud_rod": [],
            },
        )
        cleared, latest = dismiss_fishing_blocking_popup(rt, "overeat")
        self.assertTrue(cleared)
        self.assertEqual(latest, "hud_rod")
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    def test_dismiss_blocking_popup_rejects_modal_forbid_keywords_even_with_safe_prompt(self) -> None:
        for forbid_kw in ("确认购买", "充值", "消耗"):
            class _RoiOCRRuntime(_FakeRuntime):
                def __init__(self, kw: str) -> None:
                    super().__init__(frames=["hud_rod"], ocr_by_frame={})
                    self._kw = kw

                def ocr(self, *, roi=None, frame=None):
                    del frame
                    if roi == BLOCKING_PROMPT_ROI:
                        return [_FakeOCRHit("点击屏幕继续")]
                    if roi == BLOCKING_MODAL_ROI:
                        return [_FakeOCRHit(f"是否{self._kw}解锁礼包")]
                    return []

            rt = _RoiOCRRuntime(forbid_kw)
            cleared, latest = dismiss_fishing_blocking_popup(rt, "purchase_modal")
            self.assertFalse(cleared, f"must refuse clicking modal containing {forbid_kw}")
            self.assertEqual(latest, "purchase_modal")
            self.assertEqual(rt.clicks, [])

    def test_dismiss_blocking_popup_returns_false_on_failed_click_or_unchanged_overlay(self) -> None:
        class _FailClickRT(_FakeRuntime):
            def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return False

        rt_fail = _FailClickRT(
            frames=["hud_rod"],
            ocr_by_frame={
                "reward": [_FakeOCRHit("获得物品"), _FakeOCRHit("点击屏幕继续")],
                "hud_rod": [],
            },
        )
        cleared_fail, _ = dismiss_fishing_blocking_popup(rt_fail, "reward")
        self.assertFalse(cleared_fail)
        self.assertEqual(len(rt_fail.clicks), 1)

        stuck_frame = np.full((32, 32, 3), 80, dtype=np.uint8)
        rt_stuck = _FakeRuntime(
            frames=[stuck_frame, stuck_frame],
            ocr_by_frame={},
        )
        rt_stuck.ocr = lambda *, roi=None, frame=None: (
            [_FakeOCRHit("获得物品"), _FakeOCRHit("点击屏幕继续")] if roi == BLOCKING_PROMPT_ROI else []
        )
        cleared_stuck, _ = dismiss_fishing_blocking_popup(rt_stuck, stuck_frame)
        self.assertFalse(cleared_stuck)
        self.assertEqual(len(rt_stuck.clicks), 1)

    def test_ensure_fishing_rod_skips_retract_and_returns_false_on_map_overlay(self) -> None:
        map_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        rt = _FakeRuntime(frames=[map_frame], ocr_by_frame={})
        retract_calls: list[str] = []

        class _ActiveRodVision:
            rod_action_ready = True
            tool_tab_ready = True

            def is_fishing_rod_equipped(self, _f) -> bool:
                return False

            def is_fishing_rod_active(self, _f) -> bool:
                return True

            def is_line_cast_icon_visible(self, _f) -> bool:
                return False

            def is_tool_visible(self, _f) -> bool:
                return False

        class _Adapter:
            buttons: set[int] = set()
            mouse_clicks = 0

            def click_mouse(self, *_a, **_kw) -> None:
                self.mouse_clicks += 1

        adapter = _Adapter()
        import river_vision
        import navigation.beacon_nav as beacon_nav

        with (
            mock.patch.object(river_vision, "is_map_overlay_frame", return_value=True),
            mock.patch.object(beacon_nav, "_is_map_open", return_value=True),
            mock.patch.object(fv_mod, "retract_cast_and_wait", side_effect=lambda *_a, **_kw: retract_calls.append("retract")),
        ):
            ok = ensure_fishing_rod_equipped(rt, adapter, _ActiveRodVision(), frame=map_frame)
        self.assertFalse(ok)
        self.assertEqual(retract_calls, [])
        self.assertEqual(adapter.mouse_clicks, 0)

    def test_overeat_cancel_failure_and_hidden_or_none_hud_after_cancel_return_false(self) -> None:
        cancel_box = (470, 455, 100, 36)
        overeat_ocr = {
            "overeat": [
                _FakeOCRHit("还不是很饿，继续食用将无法完全恢复力气"),
                _FakeOCRHit("取消", box=cancel_box),
            ],
            "overeat_no_btn": [_FakeOCRHit("还不是很饿，需要吃饭吗？")],
            "still_hidden": [],
        }

        class _FailInputRT(_FakeRuntime):
            def click_box(self, box, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.clicked_boxes.append(tuple(box))
                return False

            def press_key(self, target, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.keys.append(target)
                return False

        rt_btn_fail = _FailInputRT(frames=["still_hidden"], ocr_by_frame=overeat_ocr)
        self.assertFalse(dismiss_overeat_confirm(rt_btn_fail, "overeat"))
        rt_esc_fail = _FailInputRT(frames=["still_hidden"], ocr_by_frame=overeat_ocr)
        self.assertFalse(dismiss_overeat_confirm(rt_esc_fail, "overeat_no_btn"))

        # Cancel succeeds, but HUD remains hidden -> perform_safe_eat MUST return False (not True).
        rt_hidden = _FakeRuntime(frames=["overeat", "still_hidden"], ocr_by_frame=overeat_ocr)
        fv_hidden = _FakeFoodVision(
            {
                "hud_zero": (True, True, True),
                "overeat": (False, False, False),
                "still_hidden": (False, False, False),
            }
        )
        ok_h, eats_h, latest_h = perform_safe_eat(
            rt_hidden,
            fv_hidden,
            "hud_zero",
            max_attempts=1,
            settle_timeout_s=0.5,
            poll_interval_s=0.15,
        )
        self.assertFalse(ok_h)
        self.assertEqual(eats_h, 0)
        self.assertEqual(latest_h, "still_hidden")

        # Cancel succeeds, then capture() returns None -> MUST return False without crashing.
        class _NoneAfterCancelRT(_FakeRuntime):
            def capture(self):
                if self._idx < len(self._frames):
                    f = self._frames[self._idx]
                    self._idx += 1
                    return f
                return None

        rt_none = _NoneAfterCancelRT(frames=["overeat", None], ocr_by_frame=overeat_ocr)
        ok_n, eats_n, latest_n = perform_safe_eat(
            rt_none,
            fv_hidden,
            "hud_zero",
            max_attempts=1,
            settle_timeout_s=0.5,
            poll_interval_s=0.15,
        )
        self.assertFalse(ok_n)
        self.assertEqual(eats_n, 0)
        self.assertIsNone(latest_n)

    def test_perform_safe_eat_rejects_failed_z_and_persistent_low_stamina_toast(self) -> None:
        class _FailZRT(_FakeRuntime):
            def press_key(self, target, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.keys.append(target)
                return False

        fv_zero = _FakeFoodVision({"zero": (True, True, True), "ok": (True, False, True)})
        rt_fail_z = _FailZRT(frames=["ok"], ocr_by_frame={})
        ok_z, eats_z, latest_z = perform_safe_eat(rt_fail_z, fv_zero, "zero", max_attempts=2)
        self.assertFalse(ok_z)
        self.assertEqual(eats_z, 0)
        self.assertEqual(latest_z, "zero")
        self.assertEqual(rt_fail_z.keys, [VK_Z])

        class _ToastFoodVision:
            def __init__(self, states: dict[str, FoodStatus]) -> None:
                self._states = states

            def is_hud_visible(self, frame) -> bool:
                return self._states[str(frame)].hud_visible

            def inspect(self, frame) -> FoodStatus:
                return self._states[str(frame)]

        fv_toast = _ToastFoodVision(
            {
                "toast_on": FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True, low_stamina_toast=True),
                "toast_off": FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True, low_stamina_toast=False),
            }
        )
        rt_stuck_toast = _FakeRuntime(frames=["toast_on", "toast_on", "toast_on"], ocr_by_frame={})
        ok_st, eats_st, _ = perform_safe_eat(
            rt_stuck_toast,
            fv_toast,
            "toast_on",
            max_attempts=1,
            settle_timeout_s=0.5,
            poll_interval_s=0.25,
        )
        self.assertFalse(ok_st)
        self.assertEqual(eats_st, 0)

        rt_clear_toast = _FakeRuntime(frames=["toast_on", "toast_off"], ocr_by_frame={})
        ok_cl, eats_cl, latest_cl = perform_safe_eat(
            rt_clear_toast,
            fv_toast,
            "toast_on",
            max_attempts=1,
            settle_timeout_s=1.0,
            poll_interval_s=0.15,
        )
        self.assertTrue(ok_cl)
        self.assertEqual(eats_cl, 1)
        self.assertEqual(latest_cl, "toast_off")

    def test_dismiss_blocking_popup_guards_map_and_ignores_animation_shimmer(self) -> None:
        import navigation.beacon_nav as beacon_nav
        import river_vision

        map_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        rt_map = _FakeRuntime(frames=[map_frame], ocr_by_frame={})
        rt_map.ocr = lambda *, roi=None, frame=None: [_FakeOCRHit("点击屏幕继续")]
        with (
            mock.patch.object(river_vision, "is_map_overlay_frame", return_value=True),
            mock.patch.object(beacon_nav, "_is_map_open", return_value=True),
        ):
            cleared_map, _ = dismiss_fishing_blocking_popup(rt_map, map_frame)
        self.assertFalse(cleared_map)
        self.assertEqual(rt_map.clicks, [])

        # Background shimmer changes pixels (mean absdiff = 40) while OCR stays identical -> NOT progressed.
        f1 = np.full((32, 32, 3), 60, dtype=np.uint8)
        f2 = np.full((32, 32, 3), 100, dtype=np.uint8)
        rt_anim = _FakeRuntime(frames=[f2, f1, f2], ocr_by_frame={})
        rt_anim.ocr = lambda *, roi=None, frame=None: (
            [_FakeOCRHit("获得物品"), _FakeOCRHit("点击屏幕继续")] if roi == BLOCKING_PROMPT_ROI else []
        )
        cleared_anim, _ = dismiss_fishing_blocking_popup(rt_anim, f1, max_steps=4)
        self.assertFalse(cleared_anim)
        self.assertEqual(len(rt_anim.clicks), 1)

        # Transition from non-map curr -> map chk right before retract_cast_and_wait must also skip retract.
        world_frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
        rt_trans = _FakeRuntime(frames=[map_frame], ocr_by_frame={})
        retract_calls: list[str] = []

        class _ActiveRodVision:
            rod_action_ready = True
            tool_tab_ready = True

            def is_fishing_rod_equipped(self, _f) -> bool:
                return False

            def is_fishing_rod_active(self, _f) -> bool:
                return True

            def is_line_cast_icon_visible(self, _f) -> bool:
                return False

            def is_tool_visible(self, _f) -> bool:
                return False

        class _Adapter:
            buttons: set[int] = set()
            mouse_clicks = 0

            def click_mouse(self, *_a, **_kw) -> None:
                self.mouse_clicks += 1

        adapter = _Adapter()
        with (
            mock.patch.object(river_vision, "is_map_overlay_frame", side_effect=lambda f: f is map_frame),
            mock.patch.object(beacon_nav, "_is_map_open", return_value=True),
            mock.patch.object(fv_mod, "retract_cast_and_wait", side_effect=lambda *_a, **_kw: retract_calls.append("r")),
        ):
            ok = ensure_fishing_rod_equipped(rt_trans, adapter, _ActiveRodVision(), frame=world_frame)
        self.assertFalse(ok)
        self.assertEqual(retract_calls, [])
        self.assertEqual(adapter.mouse_clicks, 0)

    def test_dismiss_blocking_popup_rejects_same_kind_ocr_jitter_and_handles_two_layer_reward(self) -> None:
        # 1) Same stuck reward_overlay with single-char OCR digit jitter -> <=2 clicks and returns False.
        seq_jitter = [
            [_FakeOCRHit("获得物品 x1"), _FakeOCRHit("点击屏幕继续")],
            [_FakeOCRHit("获得物品 x2"), _FakeOCRHit("点击屏幕继续")],
            [_FakeOCRHit("获得物品 x3"), _FakeOCRHit("点击屏幕继续")],
            [_FakeOCRHit("获得物品 x4"), _FakeOCRHit("点击屏幕继续")],
        ]
        rt_jit = _FakeRuntime(frames=["f1", "f2", "f3", "f4"], ocr_by_frame={})
        call_idx = {"f0": 0, "f1": 1, "f2": 2, "f3": 3, "f4": 3}
        rt_jit.ocr = lambda *, roi=None, frame=None: (
            list(seq_jitter[call_idx[str(frame)]]) if roi == BLOCKING_PROMPT_ROI else []
        )
        cleared_jit, _ = dismiss_fishing_blocking_popup(rt_jit, "f0", max_steps=4)
        self.assertFalse(cleared_jit)
        self.assertLessEqual(len(rt_jit.clicks), 2)

        # 2) Genuine 2-layer same-kind reward popup that clears on 2nd click -> returns True.
        rt_two = _FakeRuntime(frames=["r2", "hud_rod"], ocr_by_frame={})
        two_map = {
            "r1": [_FakeOCRHit("获得物品 鲫鱼"), _FakeOCRHit("点击屏幕继续")],
            "r2": [_FakeOCRHit("获得物品 贝壳"), _FakeOCRHit("点击屏幕继续")],
            "hud_rod": [],
        }
        rt_two.ocr = lambda *, roi=None, frame=None: (
            list(two_map[str(frame)]) if roi == BLOCKING_PROMPT_ROI else []
        )
        cleared_two, latest_two = dismiss_fishing_blocking_popup(rt_two, "r1", max_steps=4)
        self.assertTrue(cleared_two)
        self.assertEqual(latest_two, "hud_rod")
        self.assertEqual(len(rt_two.clicks), 2)

    def test_perform_safe_eat_and_fishing_fallback_respect_ocr_stamina_toast_callback(self) -> None:
        from _support import ensure_runtime_stubs

        ensure_runtime_stubs()
        from action.fishing import FishingAction

        fv_miss_tpl = _FakeFoodVision(
            {
                "ocr_toast": (True, False, True),
                "clear": (True, False, True),
            }
        )
        fv_miss_tpl.ready = True

        rt_stuck = _FakeRuntime(
            frames=["ocr_toast", "ocr_toast"],
            ocr_by_frame={"ocr_toast": [_FakeOCRHit("没有力气时无法使用工具")]},
        )
        ok_s, eats_s, _ = perform_safe_eat(
            rt_stuck,
            fv_miss_tpl,
            "ocr_toast",
            max_attempts=1,
            settle_timeout_s=0.5,
            poll_interval_s=0.25,
            stamina_toast_active_fn=lambda f: str(f) == "ocr_toast",
        )
        self.assertFalse(ok_s)
        self.assertEqual(eats_s, 0)

        rt_ok = _FakeRuntime(frames=["ocr_toast", "clear"], ocr_by_frame={})
        ok_c, eats_c, latest_c = perform_safe_eat(
            rt_ok,
            fv_miss_tpl,
            "ocr_toast",
            max_attempts=1,
            settle_timeout_s=0.8,
            poll_interval_s=0.15,
            stamina_toast_active_fn=lambda f: str(f) == "ocr_toast",
        )
        self.assertTrue(ok_c)
        self.assertEqual(eats_c, 1)
        self.assertEqual(latest_c, "clear")

        # FishingAction._try_fallback_eat forwards OCR stamina toast check even when template misses.
        rt_fb = _FakeRuntime(
            frames=["ocr_toast", "ocr_toast"],
            ocr_by_frame={"ocr_toast": [_FakeOCRHit("没有力气时无法使用工具")]},
        )
        cont, ate_ok, next_rec = FishingAction._try_fallback_eat(
            rt_fb,
            fv_miss_tpl,
            "ocr_toast",
            auto_eat=True,
            exhausted_recoveries=0,
            reason="OCR 提示没有力气",
        )
        self.assertTrue(cont)
        self.assertFalse(ate_ok)
        self.assertEqual(next_rec, 1)

    def test_dismiss_blocking_popup_rejects_static_frame_ocr_typo_miss(self) -> None:
        static_frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        same_copy = static_frame.copy()
        ocr_calls = [0]

        rt_typo = _FakeRuntime(frames=[same_copy, same_copy], ocr_by_frame={})

        def _typo_ocr(*, roi=None, frame=None):
            del frame
            if roi != BLOCKING_PROMPT_ROI:
                return []
            ocr_calls[0] += 1
            if ocr_calls[0] == 1:
                return [_FakeOCRHit("获得物品"), _FakeOCRHit("点击继续")]
            # 画面像素完全未变，仅 OCR 把「点击继续」误识为「点击继读」导致漏检。
            return [_FakeOCRHit("点击继读")]

        rt_typo.ocr = _typo_ocr
        cleared, _ = dismiss_fishing_blocking_popup(rt_typo, static_frame, max_steps=4)
        self.assertFalse(cleared)
        self.assertEqual(len(rt_typo.clicks), 1)

        # Even if HUD corner was already visible before clicking (semi-transparent overlay, pre_hud=True),
        # static frame + single-frame OCR typo MUST NOT treat hud_visible_fn(nxt)==True as restored!
        ocr_calls[0] = 0
        rt_semi = _FakeRuntime(frames=[same_copy, same_copy], ocr_by_frame={})
        rt_semi.ocr = _typo_ocr
        cleared_semi, _ = dismiss_fishing_blocking_popup(
            rt_semi, static_frame, max_steps=4, hud_visible_fn=lambda _f: True
        )
        self.assertFalse(cleared_semi)
        self.assertEqual(len(rt_semi.clicks), 1)

        # When modal ROI pixels genuinely change AND OCR clears -> returns True.
        cleared_frame = static_frame.copy()
        rx, ry, rw, rh = BLOCKING_PROMPT_ROI
        cleared_frame[ry : ry + rh, rx : rx + rw] = 200
        rt_real = _FakeRuntime(frames=[cleared_frame], ocr_by_frame={})
        rt_real.ocr = lambda *, roi=None, frame=None: (
            [_FakeOCRHit("点击继续")] if (frame is static_frame and roi == BLOCKING_PROMPT_ROI) else []
        )
        ok_real, latest_real = dismiss_fishing_blocking_popup(rt_real, static_frame, max_steps=4)
        self.assertTrue(ok_real)
        self.assertIs(latest_real, cleared_frame)

    def test_perform_safe_eat_overeat_cancel_suppresses_double_z_while_toast_fades(self) -> None:
        cancel_box = (480, 460, 110, 38)
        overeat_ocr = {
            "modal": [
                _FakeOCRHit("现在似乎还不是很饿，需要吃饭吗？"),
                _FakeOCRHit("取消", box=cancel_box),
            ],
        }

        class _ToastFV:
            def __init__(self, states: dict[str, FoodStatus]) -> None:
                self._states = states

            def is_hud_visible(self, frame) -> bool:
                return self._states[str(frame)].hud_visible

            def inspect(self, frame) -> FoodStatus:
                return self._states[str(frame)]

        fv_states = _ToastFV(
            {
                "toast_on": FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True, low_stamina_toast=True),
                "modal": FoodStatus(hud_visible=False, hunger_zero=False, food_configured=False),
                "toast_off": FoodStatus(hud_visible=True, hunger_zero=False, food_configured=True, low_stamina_toast=False),
            }
        )

        # (a) 取消「还不是很饿」后旧低体力吐司先残留 1 帧再淡出 -> 等待消退返回 True，且全程仅按 1 次 Z。
        rt_fade = _FakeRuntime(frames=["modal", "toast_on", "toast_off"], ocr_by_frame=overeat_ocr)
        ok_f, eats_f, latest_f = perform_safe_eat(
            rt_fade,
            fv_states,
            "toast_on",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.15,
        )
        self.assertTrue(ok_f)
        self.assertEqual(eats_f, 0)
        self.assertEqual(latest_f, "toast_off")
        self.assertEqual(rt_fade.keys, [VK_Z])
        self.assertEqual(rt_fade.clicked_boxes, [cancel_box])

        # (b) 取消「还不是很饿」后旧吐司在冷却期内仍未淡出 -> 返回 False，但绝不触发二次按 Z！
        rt_persist = _FakeRuntime(frames=["modal"] + ["toast_on"] * 12, ocr_by_frame=overeat_ocr)
        ok_p, eats_p, latest_p = perform_safe_eat(
            rt_persist,
            fv_states,
            "toast_on",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.30,
        )
        self.assertFalse(ok_p)
        self.assertEqual(eats_p, 0)
        self.assertEqual(latest_p, "toast_on")
        self.assertEqual(rt_persist.keys, [VK_Z])
        self.assertEqual(rt_persist.clicked_boxes, [cancel_box])

    def test_ensure_fishing_rod_equipped_retry_presses_esc_only_when_tool_hidden(self) -> None:
        from _support import ensure_runtime_stubs

        ensure_runtime_stubs()

        class _WaitOK:
            succeeded = True

            def wait(self):
                return self

        class _FakeCtrl:
            def post_key_down(self, _vk):
                return _WaitOK()

            def post_move(self, _x, _y):
                return _WaitOK()

            def post_click_key(self, _vk):
                return _WaitOK()

        class _FakeAdapter:
            def __init__(self) -> None:
                self.controller = _FakeCtrl()
                self.held: set[int] = set()

            def check(self) -> None:
                pass

            def release_key(self, vk: int) -> None:
                self.held.discard(vk)

        def _run_case(*, tool_visible: bool) -> list[int]:
            pressed: list[int] = []

            class _RetryRT:
                stopped = False

                def __init__(self) -> None:
                    self.controller = _FakeCtrl()

                def capture(self):
                    return np.zeros((16, 16, 3), dtype=np.uint8)

                def sleep(self, _s: float) -> None:
                    pass

                def find_text(self, *_a, **_kw):
                    return None

                def press_key(self, key: int, *, post_delay: float = 0.0) -> bool:
                    del post_delay
                    pressed.append(int(key))
                    return True

                def log(self, *_a, **_kw) -> None:
                    pass

            class _RetryVision:
                rod_action_ready = True
                tool_tab_ready = True

                def is_fishing_rod_equipped(self, _f) -> bool:
                    return False

                def is_tool_visible(self, _f) -> bool:
                    return tool_visible

                def find_wheel_rod_slot(self, _f):
                    return None

                def is_wheel_slot_highlighted(self, _f, _xy) -> bool:
                    return False

            ok = ensure_fishing_rod_equipped(_RetryRT(), _FakeAdapter(), _RetryVision(), max_attempts=2)
            self.assertFalse(ok)
            return pressed

        # Tab 工具栏可见时重试不得误按 Esc（避免打开手机遮挡轮盘）。
        self.assertEqual(_run_case(tool_visible=True), [])
        # Tab 工具栏不可见时（可能被手机/弹窗遮挡）允许按 Esc (27) 清理一次。
        self.assertEqual(_run_case(tool_visible=False), [27])


if __name__ == "__main__":
    unittest.main()

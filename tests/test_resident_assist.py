"""Offline unit tests for resident assist performance optimizations & Footprints/Encyclopedia auto-claim."""
from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

try:
    from tests._support import ROOT, ensure_paths
except ImportError:
    from _support import ROOT, ensure_paths

ensure_paths()

from claim_assist import (
    CollectionAssistVision,
    ENCYCLOPEDIA_GROUP_GIFT_ROI,
    ENCYCLOPEDIA_HEADER_ROI,
    ENCYCLOPEDIA_MAIN_BADGE_ROI,
    ENCYCLOPEDIA_RETURN_PT,
    ENCYCLOPEDIA_TOP_PILL_ROI,
    FOOTPRINTS_CARDS_ROI,
    FOOTPRINTS_HEADER_KEYWORDS,
    FOOTPRINTS_HEADER_ROI,
    FOOTPRINTS_SCROLL_DURATION_MS,
    FOOTPRINTS_SCROLL_END,
    FOOTPRINTS_SCROLL_END_HOLD_MS,
    FOOTPRINTS_SCROLL_POST_DELAY,
    FOOTPRINTS_SCROLL_PT,
    FOOTPRINTS_SCROLL_START,
    FOOTPRINTS_SCROLL_WHEEL_DELTA,
    FOOTPRINTS_SCROLL_WHEEL_STEPS,
    FOOTPRINTS_SIDEBAR_ROI,
    claim_encyclopedia_category_page,
    claim_encyclopedia_collection_value_page,
    claim_footprints_current_page,
    encyclopedia_main_target,
    is_encyclopedia_main_header,
    is_encyclopedia_value_header,
    verify_footprints_claim_disappeared,
    viewport_scrolled_vertically,
)
from navigation.controller import scroll_controller, swipe_controller
from scheduling import PeriodicSchedule
from tongs_vision import BugNetVision, TongsVision, extract_yellow_catch_candidates


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


class TestResidentAssistSchedulingAndPerf(unittest.TestCase):
    def test_periodic_schedule_coalesces_nearby_deadlines(self) -> None:
        sched = PeriodicSchedule(
            {"fast": 0.10, "med": 0.20, "slow": 0.60},
            {"fast": 0.50, "med": 0.50, "slow": 1.00},
            now=0.0,
        )
        # Initial tick: all due at t=0.
        self.assertEqual(set(sched.due(0.0, coalesce_window=0.035)), {"fast", "med", "slow"})
        for name in ("fast", "med", "slow"):
            sched.checked(name, 0.0, acted=False)

        # Before earliest deadline (0.10): must never fire early even with coalesce_window.
        self.assertEqual(sched.due(0.08, coalesce_window=0.035), [])

        # Simulate slight drift on med (deadline 0.12) when fast is due at 0.10:
        sched.next_check["med"] = 0.125
        due = set(sched.due(0.10, coalesce_window=0.035))
        self.assertEqual(due, {"fast", "med"})
        # Coalesced check advances beyond its original deadline cleanly.
        sched.checked("fast", 0.10, acted=False)
        sched.checked("med", 0.10, acted=False)
        self.assertAlmostEqual(sched.next_check["fast"], 0.20, places=6)
        self.assertAlmostEqual(sched.next_check["med"], 0.20, places=6)

    def test_shared_yellow_candidates_detect_tongs_and_bug_net(self) -> None:
        tongs = TongsVision()
        bug = BugNetVision()
        if not tongs.ready or not bug.ready:
            self.skipTest("tongs/bug templates missing")

        # Dark blue frame -> zero yellow candidates -> zero masked matchTemplate work.
        blank = np.full((720, 1280, 3), (90, 50, 20), dtype=np.uint8)
        self.assertEqual(extract_yellow_catch_candidates(blank), [])
        self.assertIsNone(tongs.detect(blank, candidates=[]))
        self.assertIsNone(bug.detect(blank, candidates=[]))

        # Paste real tongs catch icon inside CATCH_SEARCH_ROI.
        tpl_dir = ROOT / "resource" / "image" / "exploration"
        tongs_rgba = cv2.imdecode(
            np.fromfile(str(tpl_dir / "tongs_catch_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        frame = np.full((720, 1280, 3), (110, 90, 75), dtype=np.uint8)
        _paste_rgba(frame, tongs_rgba, 620, 280)
        cands = extract_yellow_catch_candidates(frame)
        self.assertTrue(len(cands) >= 1)
        hit = tongs.detect(frame, candidates=cands)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertGreaterEqual(hit.icon_score, 0.82)
        # Cross-tool icon must stay rejected.
        self.assertIsNone(bug.detect(frame, candidates=cands))


class TestResidentCollectionClaimAssist(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CollectionAssistVision()

    def test_gift_badge_pre_screen_for_footprints_and_encyclopedia(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Blank frame: zero cues.
        blank = np.full((720, 1280, 3), (60, 70, 80), dtype=np.uint8)
        badges_blank = self.vision.scan_gift_badges(blank)
        self.assertEqual(badges_blank, [])
        self.assertFalse(self.vision.has_footprints_cue(blank, badges=badges_blank))
        self.assertFalse(self.vision.has_encyclopedia_cue(blank, badges=badges_blank))

        # Paste gift badge into Footprints sidebar ROI.
        fp_frame = blank.copy()
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 50
        fp_frame[sy : sy + th, sx : sx + tw] = tpl
        fp_badges = self.vision.scan_gift_badges(fp_frame)
        self.assertTrue(len(fp_badges) >= 1)
        self.assertTrue(self.vision.has_footprints_cue(fp_frame, badges=fp_badges))

        # Paste gift badge near Encyclopedia "植物" (584, 238) top-right corner.
        enc_frame = blank.copy()
        ex, ey = 615, 200
        enc_frame[ey : ey + th, ex : ex + tw] = tpl
        enc_badges = self.vision.scan_gift_badges(enc_frame)
        self.assertTrue(len(enc_badges) >= 1)
        self.assertTrue(self.vision.has_encyclopedia_cue(enc_frame, badges=enc_badges))
        name, tx, ty = encyclopedia_main_target(ex + tw // 2, ey + th // 2)
        self.assertEqual(name, "植物")
        self.assertEqual((tx, ty), (584, 238))

    def test_resident_footprints_claims_visible_cards_without_closing_page(self) -> None:
        blank = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)
        clicks: list[tuple[int, int]] = []
        remaining_cards = [2]

        class _FakeRuntime:
            stopped = False

            def log(self, _msg, **_kw):
                pass

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and keywords == "领取" and remaining_cards[0] > 0:
                    y = 240 if remaining_cards[0] == 2 else 340
                    return SimpleNamespace(text="领取", box=(900, y, 80, 36))
                return None

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if 900 <= x <= 980 and 240 <= y <= 376 and remaining_cards[0] > 0:
                remaining_cards[0] -= 1
            return True

        perm, daily = claim_footprints_current_page(
            _FakeRuntime(),
            None,
            resident_mode=True,
            capture_fn=lambda: blank,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(perm, 2)
        self.assertEqual(daily, 0)
        # Never clicked the top-right close X (1222, 40).
        self.assertNotIn((1222, 40), clicks)

    def test_resident_encyclopedia_category_stays_on_page(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Build an expanded milestone bar frame with 1 orange gift badge on the bar.
        frame_with_badge = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        bx, by = 520, 628
        frame_with_badge[by : by + th, bx : bx + tw] = tpl
        frame_clean = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)

        clicks: list[tuple[int, int]] = []
        claimed_flag = [False]

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, frame, exact
                return None

        def _capture():
            return frame_clean if claimed_flag[0] else frame_with_badge

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if 480 <= x <= 530 and 630 <= y <= 680:
                claimed_flag[0] = True
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        # Must NOT click top-right return arrow when running in category resident mode.
        self.assertNotIn(ENCYCLOPEDIA_RETURN_PT, clicks)

    def test_encyclopedia_skips_unbadged_capsule_and_switches_directly_to_badged_second_tab(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Tab 1 active (no badge on bottom-left capsule, bright light cream page -> bar collapsed),
        # Tab 2 carries an orange gift badge in ENCYCLOPEDIA_TOP_PILL_ROI.
        tab1_frame = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_bx, tab2_by = 650, 16
        tab1_frame[tab2_by : tab2_by + th, tab2_bx : tab2_bx + tw] = tpl

        # Tab 2 after clicking: bottom-left capsule carries an orange gift badge.
        tab2_collapsed = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        cap_bx, cap_by = 250, 620
        tab2_collapsed[cap_by : cap_by + th, cap_bx : cap_bx + tw] = tpl

        # Tab 2 after expanding bottom bar (dark brown strip at y=640..688, x=380..1160) with 1 milestone badge.
        tab2_expanded = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_expanded[640:688, 380:1160] = (35, 45, 55)
        bar_bx, bar_by = 520, 628
        tab2_expanded[bar_by : bar_by + th, bar_bx : bar_bx + tw] = tpl

        # Tab 2 after claiming milestone: expanded dark bar, zero badges remaining.
        tab2_done = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_done[640:688, 380:1160] = (35, 45, 55)

        stage = ["tab1"]
        clicks: list[tuple[int, int]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if keywords == "收集度":
                    return SimpleNamespace(text="水生生物收集度", box=(90, 635, 160, 40))
                return None

        def _capture():
            return {
                "tab1": tab1_frame,
                "tab2_collapsed": tab2_collapsed,
                "tab2_expanded": tab2_expanded,
                "tab2_done": tab2_done,
            }[stage[0]]

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if stage[0] == "tab1" and 620 <= x <= 670 and 30 <= y <= 65:
                stage[0] = "tab2_collapsed"
            elif stage[0] == "tab2_collapsed" and 140 <= x <= 220 and 630 <= y <= 680:
                stage[0] = "tab2_expanded"
            elif stage[0] == "tab2_expanded" and 480 <= x <= 530 and 630 <= y <= 680:
                stage[0] = "tab2_done"
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        # First click MUST switch straight to Tab 2 without needlessly expanding Tab 1's empty capsule.
        self.assertEqual(len(clicks), 3)
        self.assertTrue(620 <= clicks[0][0] <= 670 and 30 <= clicks[0][1] <= 65, f"unexpected first click: {clicks}")
        self.assertEqual(clicks[1], (180, 656))
        self.assertTrue(480 <= clicks[2][0] <= 530 and 630 <= clicks[2][1] <= 680)

    def test_collection_value_page_distinguishes_header_skips_claimed_and_returns_to_main(self) -> None:
        blank = np.full((720, 1280, 3), (200, 180, 110), dtype=np.uint8)
        state = ["value_claimable"]
        clicks: list[tuple[int, int]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    text = "万象收藏" if state[0] == "main" else "万象收藏值"
                    kws = (keywords,) if isinstance(keywords, str) else keywords
                    for kw in kws:
                        if (text == kw) if exact else (kw in text):
                            return SimpleNamespace(text=text, box=(70, 22, 130, 32))
                    return None
                if state[0] == "value_claimable":
                    # One claimable button ("领取") alongside already-claimed ("已领取").
                    if isinstance(keywords, tuple) and "领取" in keywords:
                        return SimpleNamespace(text="领取", box=(590, 540, 100, 44))
                elif state[0] == "value_done":
                    # Only "已领取" remains -> exact=True must NOT match!
                    if not exact and isinstance(keywords, tuple) and "领取" in keywords:
                        return SimpleNamespace(text="已领取", box=(590, 540, 100, 44))
                return None

        rt = _FakeRuntime()
        self.assertFalse(is_encyclopedia_main_header(rt, blank))
        self.assertTrue(is_encyclopedia_value_header(rt, blank))

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if state[0] == "value_claimable" and 590 <= x <= 690 and 540 <= y <= 584:
                state[0] = "value_done"
            elif state[0] == "value_done" and (x, y) == ENCYCLOPEDIA_RETURN_PT:
                state[0] = "main"
            return True

        got = claim_encyclopedia_collection_value_page(
            rt,
            None,
            return_to_main=True,
            capture_fn=lambda: blank,
            click_fn=_click,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(state[0], "main")
        self.assertEqual(clicks[-1], ENCYCLOPEDIA_RETURN_PT)
        self.assertTrue(is_encyclopedia_main_header(rt, blank))

    def test_footprints_and_encyclopedia_options_wired(self) -> None:
        exp_opts = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8"))
        exp_pipe = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8"))
        for opt_key, node_key in (
            ("AssistFootprints", "MaaPetit_Assist_Footprints"),
            ("AssistEncyclopedia", "MaaPetit_Assist_Encyclopedia"),
        ):
            self.assertIn(opt_key, exp_opts["option"])
            self.assertEqual(exp_opts["option"][opt_key]["default_case"], "No")
            self.assertIn(node_key, exp_pipe)
            self.assertEqual(exp_pipe[node_key]["custom_action_param"], {"value": False})

    def test_swipe_controller_fast_ease_out_and_end_hold_suppresses_scrollrect_inertia(self) -> None:
        import math

        clock = [0.0]
        events: list[tuple[str, float, int | None, int | None]] = []

        class _FakeJob:
            def __init__(self, succeeded: bool = True):
                self.succeeded = succeeded

            def wait(self):
                return self

        class _FakeController:
            def post_touch_down(self, x: int, y: int, contact: int = 0):
                del contact
                events.append(("down", clock[0], x, y))
                return _FakeJob(True)

            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del contact
                events.append(("move", clock[0], x, y))
                return _FakeJob(True)

            def post_touch_up(self, contact: int = 0):
                del contact
                events.append(("up", clock[0], None, None))
                return _FakeJob(True)

            def post_swipe(self, *_a):
                raise AssertionError("inertia-free drag should use touch_down/move/up with end_hold")

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        ok = swipe_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_START,
            FOOTPRINTS_SCROLL_END,
            duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
            end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS,
            now_fn=lambda: clock[0],
            sleep_fn=_sleep,
        )
        self.assertTrue(ok)
        self.assertEqual(events[0][0], "move")  # hover start point before press
        self.assertEqual(events[1][0], "down")
        self.assertEqual((events[1][2], events[1][3]), FOOTPRINTS_SCROLL_START)
        self.assertEqual(events[-1][0], "up")

        down_t = events[1][1]
        drag_moves = [ev for ev in events if ev[0] == "move" and ev[1] > down_t]
        self.assertGreaterEqual(len(drag_moves), 6)
        self.assertEqual((drag_moves[-1][2], drag_moves[-1][3]), FOOTPRINTS_SCROLL_END)

        # Drag finishes rapidly (~duration_ms + priming) and holds stationary for >= end_hold_ms before up.
        last_move_t = drag_moves[-1][1]
        up_t = events[-1][1]
        self.assertLessEqual(last_move_t - down_t, 0.22)
        self.assertGreaterEqual(up_t - last_move_t, (FOOTPRINTS_SCROLL_END_HOLD_MS - 10) / 1000.0)

        # Simulate Unity ScrollRect velocity integration (m_Velocity = Lerp(v, v_new, dt*10), decel=0.135) at 60 FPS.
        dt = 1.0 / 60.0
        sim_t = down_t
        ptr_y = float(FOOTPRINTS_SCROLL_START[1])
        dragging = False
        anchor_y = ptr_y
        content = 0.0
        prev_content = 0.0
        vel = 0.0
        ev_idx = 1
        while sim_t < up_t:
            sim_t += dt
            while ev_idx + 1 < len(events) and events[ev_idx + 1][1] <= sim_t:
                ev_idx += 1
                if events[ev_idx][3] is not None:
                    ptr_y = float(events[ev_idx][3])
            if not dragging and abs(ptr_y - FOOTPRINTS_SCROLL_START[1]) >= 10.0:
                dragging = True
                anchor_y = ptr_y
            if dragging:
                content = ptr_y - anchor_y
                new_vel = (content - prev_content) / dt
                vel += (new_vel - vel) * min(1.0, dt * 10.0)
                prev_content = content
        post_release_drift = abs(vel) / (-math.log(0.135))
        # Must scroll nearly the full requested distance while keeping inertial drift minimal (< 25 px).
        self.assertGreaterEqual(abs(content), 260.0)
        self.assertLess(post_release_drift, 25.0)

    def test_swipe_controller_releases_via_fallback_without_refocus_on_focus_loss(self) -> None:
        clock = [0.0]
        focused = [True]
        up_calls: list[str] = []

        class _FakeJob:
            succeeded = True

            def wait(self):
                return self

        class _FakeController:
            def __init__(self) -> None:
                self.moves = 0

            def post_touch_down(self, x: int, y: int, contact: int = 0):
                del x, y, contact
                return _FakeJob()

            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del x, y, contact
                self.moves += 1
                if self.moves >= 4:
                    focused[0] = False
                return _FakeJob()

            def post_touch_up(self, contact: int = 0):
                del contact
                up_calls.append("controller_up")
                return _FakeJob()

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        ok = swipe_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_START,
            FOOTPRINTS_SCROLL_END,
            duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
            end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS,
            ready=lambda: focused[0],
            now_fn=lambda: clock[0],
            sleep_fn=_sleep,
            release_fallback=lambda: up_calls.append("fallback_up"),
        )
        self.assertFalse(ok)
        self.assertEqual(up_calls, ["fallback_up"])

    def test_scroll_controller_hovers_viewport_and_sends_stepped_wheel_ticks(self) -> None:
        calls: list[tuple[str, int, int]] = []

        class _FakeJob:
            succeeded = True

            def wait(self):
                return self

        class _FakeController:
            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del contact
                calls.append(("move", x, y))
                return _FakeJob()

            def post_scroll(self, dx: int, dy: int):
                calls.append(("scroll", dx, dy))
                return _FakeJob()

        ok = scroll_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_PT[0],
            FOOTPRINTS_SCROLL_PT[1],
            0,
            FOOTPRINTS_SCROLL_WHEEL_DELTA,
            steps=FOOTPRINTS_SCROLL_WHEEL_STEPS,
            sleep_fn=lambda _s: True,
        )
        self.assertTrue(ok)
        self.assertEqual(calls[0], ("move", FOOTPRINTS_SCROLL_PT[0], FOOTPRINTS_SCROLL_PT[1]))
        self.assertEqual(
            calls[1:],
            [("scroll", 0, FOOTPRINTS_SCROLL_WHEEL_DELTA)] * FOOTPRINTS_SCROLL_WHEEL_STEPS,
        )

    def test_footprints_prefers_wheel_scroll_and_falls_back_to_fast_swipe(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Frame with a sidebar badge and no visible 领取 / jump button -> triggers Footprints scroll.
        frame = np.full((720, 1280, 3), (50, 55, 60), dtype=np.uint8)
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 80
        frame[sy : sy + th, sx : sx + tw] = tpl
        scrolls: list[tuple[int, int, int, int, float]] = []
        swipes: list[tuple[int, int, int, int, int, float]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                return None

        # Case 1: wheel scroll succeeds and moves cards viewport -> swipe fallback is never invoked.
        def _scrolled_frame(step: int) -> np.ndarray:
            img = frame.copy()
            bar_y = FOOTPRINTS_CARDS_ROI[1] + 40 + (step % 4) * 90
            img[bar_y : bar_y + 60, FOOTPRINTS_CARDS_ROI[0] + 40 : FOOTPRINTS_CARDS_ROI[0] + 840] = (185, 190, 200)
            return img

        claim_footprints_current_page(
            _FakeRuntime(),
            tpl,
            resident_mode=True,
            max_rounds=3,
            capture_fn=lambda: _scrolled_frame(len(scrolls)),
            click_fn=lambda *_a: True,
            scroll_fn=lambda x, y, dy, st, delay: (scrolls.append((x, y, dy, st, delay)), True)[1],
            swipe_fn=lambda x1, y1, x2, y2, dur, delay: (swipes.append((x1, y1, x2, y2, dur, delay)), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertGreaterEqual(len(scrolls), 1)
        self.assertEqual(
            scrolls[0],
            (
                FOOTPRINTS_SCROLL_PT[0],
                FOOTPRINTS_SCROLL_PT[1],
                FOOTPRINTS_SCROLL_WHEEL_DELTA,
                FOOTPRINTS_SCROLL_WHEEL_STEPS,
                FOOTPRINTS_SCROLL_POST_DELAY,
            ),
        )
        self.assertEqual(swipes, [])

        # Case 2: wheel scroll returns False -> falls back to fast upward drag.
        claim_footprints_current_page(
            _FakeRuntime(),
            tpl,
            resident_mode=True,
            max_rounds=3,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *_a: False,
            swipe_fn=lambda x1, y1, x2, y2, dur, delay: (swipes.append((x1, y1, x2, y2, dur, delay)), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertGreaterEqual(len(swipes), 1)
        self.assertEqual(
            swipes[0],
            (
                FOOTPRINTS_SCROLL_START[0],
                FOOTPRINTS_SCROLL_START[1],
                FOOTPRINTS_SCROLL_END[0],
                FOOTPRINTS_SCROLL_END[1],
                FOOTPRINTS_SCROLL_DURATION_MS,
                FOOTPRINTS_SCROLL_POST_DELAY,
            ),
        )

        # Case 3 (MEDIUM-2): wheel scroll returns True, but cards ROI is unchanged -> immediately fall back to drag.
        scrolls_c3: list[tuple[int, int, int, int, float]] = []
        swipes_c3: list[tuple[int, int, int, int, int, float]] = []
        claim_footprints_current_page(
            _FakeRuntime(),
            tpl,
            resident_mode=True,
            max_rounds=2,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            scroll_fn=lambda x, y, dy, st, delay: (scrolls_c3.append((x, y, dy, st, delay)), True)[1],
            swipe_fn=lambda x1, y1, x2, y2, dur, delay: (swipes_c3.append((x1, y1, x2, y2, dur, delay)), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertGreaterEqual(len(scrolls_c3), 1)
        self.assertGreaterEqual(len(swipes_c3), 1)
        self.assertEqual(
            swipes_c3[0],
            (
                FOOTPRINTS_SCROLL_START[0],
                FOOTPRINTS_SCROLL_START[1],
                FOOTPRINTS_SCROLL_END[0],
                FOOTPRINTS_SCROLL_END[1],
                FOOTPRINTS_SCROLL_DURATION_MS,
                FOOTPRINTS_SCROLL_POST_DELAY,
            ),
        )

    def test_claim_helpers_report_zero_on_failed_click_or_stuck_state(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]
        blank = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)

        class _StuckFootprintsRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and keywords == "领取":
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return None

        fail_clicks: list[tuple[int, int]] = []
        perm_fail, daily_fail = claim_footprints_current_page(
            _StuckFootprintsRT(),
            None,
            resident_mode=True,
            capture_fn=lambda: blank,
            click_fn=lambda x, y, _d: (fail_clicks.append((x, y)), False)[1],
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual((perm_fail, daily_fail), (0, 0))
        self.assertEqual(len(fail_clicks), 1)

        stuck_clicks: list[tuple[int, int]] = []
        perm_stuck, daily_stuck = claim_footprints_current_page(
            _StuckFootprintsRT(),
            None,
            resident_mode=True,
            max_rounds=10,
            capture_fn=lambda: blank,
            click_fn=lambda x, y, _d: (stuck_clicks.append((x, y)), True)[1],
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual((perm_stuck, daily_stuck), (0, 0))
        self.assertEqual(len(stuck_clicks), 2)

        class _StuckValueRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == ENCYCLOPEDIA_HEADER_ROI and keywords == "万象收藏":
                    return SimpleNamespace(text="万象收藏值", box=(70, 22, 130, 32))
                if isinstance(keywords, tuple) and "领取" in keywords:
                    return SimpleNamespace(text="领取", box=(590, 540, 100, 44))
                return None

        val_fail_clicks: list[tuple[int, int]] = []
        self.assertEqual(
            claim_encyclopedia_collection_value_page(
                _StuckValueRT(),
                None,
                return_to_main=False,
                capture_fn=lambda: blank,
                click_fn=lambda x, y, _d: (val_fail_clicks.append((x, y)), False)[1],
                is_stopped=lambda: False,
            ),
            0,
        )
        self.assertEqual(len(val_fail_clicks), 1)

        val_stuck_clicks: list[tuple[int, int]] = []
        self.assertEqual(
            claim_encyclopedia_collection_value_page(
                _StuckValueRT(),
                None,
                return_to_main=False,
                capture_fn=lambda: blank,
                click_fn=lambda x, y, _d: (val_stuck_clicks.append((x, y)), True)[1],
                is_stopped=lambda: False,
            ),
            0,
        )
        self.assertEqual(len(val_stuck_clicks), 2)

        cat_frame = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        cat_frame[628 : 628 + th, 520 : 520 + tw] = tpl

        class _EmptyOCRRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, frame, exact
                return None

        cat_fail_clicks: list[tuple[int, int]] = []
        self.assertEqual(
            claim_encyclopedia_category_page(
                _EmptyOCRRT(),
                tpl,
                return_to_main=False,
                capture_fn=lambda: cat_frame,
                click_fn=lambda x, y, _d: (cat_fail_clicks.append((x, y)), False)[1],
                swipe_fn=lambda *_a: True,
                is_stopped=lambda: False,
            ),
            0,
        )
        self.assertEqual(len(cat_fail_clicks), 1)

        cat_stuck_clicks: list[tuple[int, int]] = []
        self.assertEqual(
            claim_encyclopedia_category_page(
                _EmptyOCRRT(),
                tpl,
                return_to_main=False,
                capture_fn=lambda: cat_frame,
                click_fn=lambda x, y, _d: (cat_stuck_clicks.append((x, y)), True)[1],
                swipe_fn=lambda *_a: True,
                is_stopped=lambda: False,
            ),
            0,
        )
        self.assertEqual(len(cat_stuck_clicks), 2)

    def test_encyclopedia_helpers_abort_zero_clicks_on_unrelated_screen(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        unrelated = np.full((720, 1280, 3), (220, 225, 230), dtype=np.uint8)
        gx, gy = ENCYCLOPEDIA_GROUP_GIFT_ROI[0] + 20, ENCYCLOPEDIA_GROUP_GIFT_ROI[1] + 60
        tx, ty = ENCYCLOPEDIA_TOP_PILL_ROI[0] + 260, ENCYCLOPEDIA_TOP_PILL_ROI[1] + 10
        unrelated[gy : gy + th, gx : gx + tw] = tpl
        unrelated[ty : ty + th, tx : tx + tw] = tpl

        class _UnrelatedRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == (100, 90, 1080, 600) and isinstance(keywords, tuple) and "领取" in keywords:
                    return SimpleNamespace(text="领取", box=(590, 540, 100, 44))
                return None

        val_clicks: list[tuple[int, int]] = []
        got_val = claim_encyclopedia_collection_value_page(
            _UnrelatedRT(),
            tpl,
            return_to_main=True,
            capture_fn=lambda: unrelated,
            click_fn=lambda x, y, _d: (val_clicks.append((x, y)), True)[1],
            is_stopped=lambda: False,
        )
        self.assertEqual(got_val, 0)
        self.assertEqual(val_clicks, [])

        cat_clicks: list[tuple[int, int]] = []
        got_cat = claim_encyclopedia_category_page(
            _UnrelatedRT(),
            tpl,
            return_to_main=True,
            capture_fn=lambda: unrelated,
            click_fn=lambda x, y, _d: (cat_clicks.append((x, y)), True)[1],
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got_cat, 0)
        self.assertEqual(cat_clicks, [])

    def test_footprints_dropped_first_click_does_not_inflate_and_esc_to_world_has_zero_blind_clicks(self) -> None:
        blank = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)

        # 1) Dropped first click followed by successful second click must report 1 (never 2).
        remaining = [1]
        attempts = [0]

        class _DropFirstRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and keywords == "领取" and remaining[0] > 0:
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return None

        def _drop_first_click(_x: int, _y: int, _d: float) -> bool:
            attempts[0] += 1
            if attempts[0] >= 2 and remaining[0] > 0:
                remaining[0] -= 1
            return True

        perm, daily = claim_footprints_current_page(
            _DropFirstRT(),
            None,
            resident_mode=True,
            capture_fn=lambda: blank,
            click_fn=_drop_first_click,
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual((perm, daily), (1, 0))
        self.assertEqual(attempts[0], 2)

        # 2) Resident mode: user hits Esc to 3D world right after clicking 领取 -> 0 blind (640, 675) clicks & perm=0.
        in_footprints = [True]
        esc_clicks: list[tuple[int, int]] = []

        class _EscToWorldRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if not in_footprints[0]:
                    return None
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and keywords == "领取":
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return None

        def _click_then_esc(x: int, y: int, _d: float) -> bool:
            esc_clicks.append((x, y))
            in_footprints[0] = False
            return True

        perm_esc, daily_esc = claim_footprints_current_page(
            _EscToWorldRT(),
            None,
            resident_mode=True,
            capture_fn=lambda: blank,
            click_fn=_click_then_esc,
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual((perm_esc, daily_esc), (0, 0))
        self.assertEqual(esc_clicks, [(940, 258)])

    def test_footprints_wheel_local_shimmer_falls_back_to_swipe_and_page_exit_skips_drag(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        base = np.full((720, 1280, 3), (48, 52, 58), dtype=np.uint8)
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 80
        base[sy : sy + th, sx : sx + tw] = tpl
        # Draw stationary horizontal cards inside FOOTPRINTS_CARDS_ROI.
        for cy in (140, 280, 420, 560):
            base[cy : cy + 70, 200:1080] = (140, 145, 155)

        # Shimmer frame: identical card Y positions, only a bright local glow patch changes pixels (mean diff > 3.5).
        shimmer = base.copy()
        shimmer[288:342, 240:720] = (245, 245, 245)
        self.assertFalse(viewport_scrolled_vertically(base, shimmer, FOOTPRINTS_CARDS_ROI))

        # Genuine small vertical shift (8 px) must be accepted.
        shifted = np.full_like(base, (48, 52, 58))
        shifted[sy : sy + th, sx : sx + tw] = tpl
        for cy in (140, 280, 420, 560):
            shifted[cy + 8 : cy + 78, 200:1080] = (140, 145, 155)
        self.assertTrue(viewport_scrolled_vertically(base, shifted, FOOTPRINTS_CARDS_ROI))

        # Scrollbar thumb vertical displacement alone must also be accepted.
        sb_prev = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)
        sb_curr = sb_prev.copy()
        rx, ry, rw, _ = FOOTPRINTS_CARDS_ROI
        sb_prev[ry + 30 : ry + 110, rx + rw - 10 : rx + rw - 2] = (210, 210, 210)
        sb_curr[ry + 60 : ry + 140, rx + rw - 10 : rx + rw - 2] = (210, 210, 210)
        self.assertTrue(viewport_scrolled_vertically(sb_prev, sb_curr, FOOTPRINTS_CARDS_ROI))

        tick = [0]
        swipes_shimmer: list[tuple] = []

        class _FootprintsRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                return None

        claim_footprints_current_page(
            _FootprintsRT(),
            tpl,
            resident_mode=True,
            max_rounds=1,
            capture_fn=lambda: base if tick[0] == 0 else shimmer,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *_a: (tick.__setitem__(0, tick[0] + 1), True)[1],
            swipe_fn=lambda *a: (swipes_shimmer.append(a), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(len(swipes_shimmer), 1)

        # Page closed during wheel scroll -> MUST break immediately without triggering drag on unrelated screen.
        still_open = [True]
        swipes_left: list[tuple] = []

        class _ExitOnScrollRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if still_open[0] and roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                return None

        claim_footprints_current_page(
            _ExitOnScrollRT(),
            tpl,
            resident_mode=True,
            max_rounds=2,
            capture_fn=lambda: base,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *_a: (still_open.__setitem__(0, False), True)[1],
            swipe_fn=lambda *a: (swipes_left.append(a), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(swipes_left, [])

    def test_standalone_claim_encyclopedia_action_rejects_failed_clicks(self) -> None:
        from _support import ensure_runtime_stubs

        ensure_runtime_stubs()
        from action.claim_tasks import ClaimEncyclopediaAction

        blank = np.full((720, 1280, 3), (60, 60, 60), dtype=np.uint8)
        clicks: list[tuple[int, int]] = []

        class _FailRT:
            stopped = False

            def capture(self):
                return blank

            def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                clicks.append((x, y))
                return False

            def swipe(self, *_a, **_kw) -> bool:
                return False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == ENCYCLOPEDIA_HEADER_ROI and keywords == "万象收藏":
                    return SimpleNamespace(text="万象收藏值", box=(70, 22, 130, 32))
                if isinstance(keywords, tuple) and "领取" in keywords:
                    return SimpleNamespace(text="领取", box=(590, 540, 100, 44))
                return None

        act = ClaimEncyclopediaAction()
        self.assertEqual(act._claim_collection_value_page(_FailRT(), None), 0)
        # 1 failed claim click + 1 failed return click (never 8 phantom claims!).
        self.assertLessEqual(len(clicks), 2)
        clicks.clear()
        self.assertEqual(act._claim_category_page(_FailRT(), None), 0)
        self.assertEqual(clicks, [])

    def test_footprints_scroll_false_rechecks_page_and_card_shimmer_does_not_verify_claim(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # 1) scroll_fn returns False while user hits Esc -> re-captures and skips swipe fallback.
        frame = np.full((720, 1280, 3), (50, 55, 60), dtype=np.uint8)
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 80
        frame[sy : sy + th, sx : sx + tw] = tpl
        still_open = [True]
        swipes: list[tuple] = []

        class _EscOnScrollFalseRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if still_open[0] and roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                return None

        claim_footprints_current_page(
            _EscOnScrollFalseRT(),
            tpl,
            resident_mode=True,
            max_rounds=2,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *_a: (still_open.__setitem__(0, False), False)[1],
            swipe_fn=lambda *a: (swipes.append(a), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(swipes, [])

        # 2) Background glow/color changes sharply (frame_changed == True) while 领取 stays at same box -> perm == 0.
        f_dark = np.full((720, 1280, 3), (45, 45, 45), dtype=np.uint8)
        f_glow = np.full((720, 1280, 3), (185, 185, 185), dtype=np.uint8)
        cap_i = [0]
        glow_clicks: list[tuple[int, int]] = []

        class _GlowStuckRT:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and keywords == "领取":
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return None

        self.assertFalse(
            verify_footprints_claim_disappeared(_GlowStuckRT(), f_dark, f_glow, (900, 240, 80, 36))
        )
        perm, daily = claim_footprints_current_page(
            _GlowStuckRT(),
            None,
            resident_mode=True,
            max_rounds=6,
            capture_fn=lambda: (cap_i.__setitem__(0, cap_i[0] + 1), f_dark if cap_i[0] % 2 else f_glow)[1],
            click_fn=lambda x, y, _d: (glow_clicks.append((x, y)), True)[1],
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual((perm, daily), (0, 0))
        self.assertEqual(len(glow_clicks), 2)

        # 3) Stacked cards sliding into same box: OCR count drops 2 -> 1 verifies True.
        class _StackedCountDropRT:
            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, frame, exact
                return SimpleNamespace(text="领取", box=(900, 240, 80, 36))

            def ocr(self, *, roi=None, frame=None):
                del roi
                if frame is f_dark:
                    return [
                        SimpleNamespace(text="领取", box=(900, 240, 80, 36)),
                        SimpleNamespace(text="领取", box=(900, 340, 80, 36)),
                    ]
                return [SimpleNamespace(text="领取", box=(900, 240, 80, 36))]

        self.assertTrue(
            verify_footprints_claim_disappeared(_StackedCountDropRT(), f_dark, f_glow, (900, 240, 80, 36))
        )

        # 4) Reordered OCR hits with BOTH buttons still at their original boxes must return False
        #    (even though find_text's first hit flipped from y=240 to y=340!).
        class _ReorderedSameTwoRT:
            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, exact
                if frame is f_dark:
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return SimpleNamespace(text="领取", box=(900, 340, 80, 36))

            def ocr(self, *, roi=None, frame=None):
                del roi
                if frame is f_dark:
                    return [
                        SimpleNamespace(text="领取", box=(900, 240, 80, 36)),
                        SimpleNamespace(text="领取", box=(900, 340, 80, 36)),
                    ]
                # Order swapped, both buttons still un-claimed at same coordinates!
                return [
                    SimpleNamespace(text="领取", box=(900, 340, 80, 36)),
                    SimpleNamespace(text="领取", box=(900, 240, 80, 36)),
                ]

        self.assertFalse(
            verify_footprints_claim_disappeared(_ReorderedSameTwoRT(), f_dark, f_glow, (900, 240, 80, 36))
        )


if __name__ == "__main__":
    unittest.main()

"""Focused regression tests for selective upstream v0.1.11/v0.1.12 backend merges."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from _support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()


class TestUpstreamV12SelectiveMerge(unittest.TestCase):
    def test_json_configs_valid_and_contain_new_options(self):
        pipe = json.loads((ROOT / "resource/pipeline/exploration.json").read_text(encoding="utf-8"))
        self.assertIn("MaaPetit_Assist_Cooking", pipe)
        self.assertEqual(pipe["MaaPetit_Assist_Cooking"]["custom_action_param"]["value"], False)

        exp = json.loads((ROOT / "tasks/Exploration.json").read_text(encoding="utf-8"))
        self.assertIn("AssistCooking", exp["option"])

        fish = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        self.assertIn("BazaarFishing_AvoidCompetition", fish["option"])
        bazaar_task = next(t for t in fish["task"] if t["name"] == "fishing_bazaar_bridge")
        self.assertIn("BazaarFishing_AvoidCompetition", bazaar_task["option"])

        for png in (
            "cook_skip_esc.png",
            "cook_skip_icon.png",
            "cook_reward_title.png",
            "cook_reward_continue.png",
            "cook_showcase_leaves.png",
        ):
            p = ROOT / "resource/image/exploration" / png
            self.assertTrue(p.is_file() and p.stat().st_size > 0, png)

    def test_deae935_bag_full_toast_roi_and_active_rod_reset(self):
        import fishing_vision as fv

        self.assertEqual(fv.ROD_ACTION_ACTIVE_ROI, (1188, 632, 74, 80))
        for rel in (
            "agent/action/fishing.py",
            "agent/action/bazaar_bridge_fishing.py",
            "agent/action/coastal_pickup.py",
            "agent/action/coastal_fishing.py",
            "agent/action/river_fishing.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("find_text(BAG_FULL_KEYWORDS, frame=", src, rel)

        # ensure_fishing_rod_equipped: active rod releases LMB respecting runtime.allow_background
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        calls: list[tuple] = []
        state = {"cap": 0}

        class _Vision:
            rod_action_ready = True
            tool_tab_ready = True
            def is_fishing_rod_equipped(self, _f):
                return state["cap"] >= 1
            def is_fishing_rod_active(self, _f):
                return state["cap"] == 0
            def is_line_cast_icon_visible(self, _f):
                return False
            def is_tool_visible(self, _f):
                return state["cap"] >= 1

        class _RT:
            stopped = False
            allow_background = True
            def capture(self):
                state["cap"] += 1
                return dummy
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass

        ad = SimpleNamespace(buttons={0}, release_mouse=lambda b: calls.append(("rel", b)), bg_left_up=lambda: calls.append(("bg_up",)))
        with mock.patch.object(fv, "set_left_hold", side_effect=lambda a, h, allow_background=False: calls.append(("slh", h, allow_background))) as slh:
            self.assertTrue(fv.ensure_fishing_rod_equipped(_RT(), ad, _Vision(), frame=dummy))
            self.assertEqual(slh.call_args.kwargs.get("allow_background"), True)

    def test_cbb3c92_retract_cast_and_wait_and_unfocused_lmb_up(self):
        import fishing_vision as fv
        from navigation import controller as ctrl

        clicks = {"n": 0}
        caps = {"n": 0}
        clk = {"t": 0.0}

        class _RT:
            stopped = False
            def capture(self):
                caps["n"] += 1
                return np.zeros((10, 10, 3), dtype=np.uint8)
            def sleep(self, s):
                clk["t"] += float(s)

        ad = SimpleNamespace(click_mouse=lambda btn, seconds=0.08: clicks.__setitem__("n", clicks["n"] + 1))
        vis = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: caps["n"] >= 2)
        with mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])):
            self.assertTrue(fv.retract_cast_and_wait(_RT(), ad, vis, timeout_s=2.0, retries=2))
        self.assertEqual(clicks["n"], 1)

        # Unfocused release_mouse posts WM_LBUTTONUP to backgrounded game HWND
        posted: list[tuple] = []
        fi = ctrl.ForegroundInput.__new__(ctrl.ForegroundInput)
        fi._bg_held_buttons = set()
        fi._bg_left_held = False
        fi._bg_left_lparam = (120 << 16) | 240
        fi.buttons = {0}
        fi.hwnd = 12345
        fi.foreground = lambda: False
        fi.force_mouse_up = lambda _b: None
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: True,
            PostMessageW=lambda h, msg, wp, lp: (posted.append((h, msg, wp, lp)) or 1),
        )
        fi.release_mouse(0)
        self.assertEqual(fi.buttons, set())
        self.assertEqual(posted, [(12345, ctrl._WM_LBUTTONUP, 0, (120 << 16) | 240)])

    def test_coastal_vision_contracts_strict_ring_exclude_xy_and_abort_check(self):
        import cv2
        import coastal_vision as cvmod

        # 1. Signatures & strict 145.0 / 0.82 ring invariant preserved (no relaxation to 108 / 0.78)
        sig_aim = inspect.signature(cvmod.aim_and_cast_reticle)
        for param in ("water_segmenter", "fish_detector", "timeout_s", "cancel_direction", "abort_check"):
            self.assertIn(param, sig_aim.parameters)
        self.assertEqual(sig_aim.parameters["timeout_s"].default, 4.5)
        self.assertIn("exclude_xy", inspect.signature(cvmod.detect_fish_shadows).parameters)
        cv_src = (ROOT / "agent/coastal_vision.py").read_text(encoding="utf-8")
        self.assertIn("on = (contrast >= 32.0) & (vals >= 145.0)", cv_src)
        self.assertIn("is_hit = (cov >= 0.82 and tr <= 10)", cv_src)
        self.assertNotIn("val_floor = min(145.0, max(108.0", cv_src)

        # 2. exclude_xy filters YOLO/ONNX detections too
        ocean = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.full((720, 1280, 3), (120, 70, 12), dtype=np.uint8)
        yolo_near = cvmod.FishShadow(cx=505.0, cy=305.0, area_px=200, peak_contrast=20.0, box=(485, 285, 40, 40), dist_to_player=180.0)
        yolo_far = cvmod.FishShadow(cx=820.0, cy=300.0, area_px=200, peak_contrast=20.0, box=(800, 280, 40, 40), dist_to_player=220.0)
        with mock.patch("fish_onnx.detect_fish_onnx", return_value=[yolo_near, yolo_far]):
            got = cvmod.detect_fish_shadows(frame, ocean_mask=ocean, use_yolo=True, exclude_xy=(500.0, 300.0))
        self.assertEqual([(round(c.cx), round(c.cy)) for c in got], [(820, 300)])

        # 3. abort_check returns AimResult(status="cancelled", reason="other_player_cast") (preserving .reason!)
        clk = {"t": 0.0}
        class _RT:
            stopped = False
            allow_background = False
            controller = object()
            def capture(self): return frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        ad = SimpleNamespace(buttons=set(), release=lambda: None, check=lambda: None, foreground=lambda: True, mouse_down=lambda _b: None, release_mouse=lambda _b: None, click_mouse=lambda *_a, **_kw: None)
        red_ret = cvmod.CastReticle("red", 640, 500, 0.2, 0.9, 1, 400)
        coastal_stub = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: red_ret)
        fv_stub = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera"),
        ):
            res = cvmod.aim_and_cast_reticle(
                _RT(), ad, coastal_stub, fv_stub,
                mode="strict", ocean_side="left",
                abort_check=lambda _f, _r: "other_player_cast",
            )
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.reason, "other_player_cast")

        # 4. strict mode solid ring releases immediately with zero relative_camera lead_nudge
        cam_moves: list[tuple] = []
        hit_ret = cvmod.CastReticle("hit", 500, 300, 0.85, 0.94, 2, 220)
        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cam_moves.append((dx, dy))),
        ):
            res_hit = cvmod.aim_and_cast_reticle(
                _RT(), ad, SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: hit_ret), fv_stub,
                mode="strict", ocean_side="left",
                initial_target=cvmod.FishShadow(500.0, 300.0, 200, 20.0, (480, 280, 40, 40), 180.0),
            )
        self.assertEqual(res_hit.status, "hit_cast")
        self.assertEqual(res_hit.reason, "hit")
        self.assertEqual(cam_moves, [])

        # 5. 13bd855 + d82aff3: moonlit teal textured grass rejected while S>=230 night seagrass kept
        # Note: OpenCV Laplacian(ksize=3) uses diagonal stencil [[2,0,2],[0,-8,0],[2,0,2]]; use row stripes for non-zero texture.
        grass_img = np.full((720, 1280, 3), (38, 34, 34), dtype=np.uint8)
        yy, _ = np.indices((280, 420))
        stripe = (yy % 2) == 0
        # H≈95, S≈208 (<230), B-G≈16 (<=20), textured (Laplacian >> 2.5)
        patch = np.empty((280, 420, 3), dtype=np.uint8)
        patch[stripe] = (120, 104, 22)
        patch[~stripe] = (100, 84, 18)
        grass_img[200:480, 100:520] = patch
        self.assertEqual(int(np.count_nonzero(cvmod.segment_open_ocean(grass_img))), 0)

        seagrass_img = np.full((720, 1280, 3), (38, 34, 34), dtype=np.uint8)
        sp = np.empty((280, 420, 3), dtype=np.uint8)
        # H≈95, S>=245 (>=230), B-G≈16 (<=20) -> shallow underwater night seagrass preserved
        sp[stripe] = (120, 104, 2)
        sp[~stripe] = (102, 86, 2)
        seagrass_img[200:480, 100:520] = sp
        self.assertGreater(int(np.count_nonzero(cvmod.segment_open_ocean(seagrass_img))), 80_000)

        # 6. d82aff3: yellow overhead nameplate above player_xy excluded from search_gold
        gold_np = np.full((720, 1280, 3), (140, 90, 10), dtype=np.uint8)
        gold_np[290:312, 618:662] = (40, 220, 235)  # overhead nameplate at (640, 301)
        self.assertEqual(cvmod.detect_fish_shadows(gold_np, ocean_mask=ocean, use_yolo=False), [])

        # 7. 4eed07d: bazaar_fishing_vision exports competition avoidance helpers cleanly
        import bazaar_fishing_vision as bfv
        self.assertTrue(callable(bfv.build_bazaar_other_cast_cache))
        self.assertTrue(callable(bfv.detect_bazaar_other_player_cast))
        self.assertIsNone(bfv.detect_bazaar_other_player_cast(frame, active_side="north"))
        # Zero 2-channel whiteness_highpass regression
        hp = cvmod.whiteness_highpass(frame)
        self.assertEqual(hp.shape, (720, 1280))
        self.assertEqual(hp.dtype, np.uint8)

    def test_fix1_detect_bite_dim_small_and_sunset_pyramid_fallback(self):
        import cv2
        import fishing_vision as fv

        vis = fv.FishingVision()
        self.assertTrue(vis._bite_templates, "expected real bite templates loaded")
        tpl_1x = min(vis._bite_templates, key=lambda item: abs(item[0] - 1.0))[1]
        th, tw = tpl_1x.shape[:2]
        small = cv2.resize(
            tpl_1x,
            (max(8, int(round(tw * 0.72))), max(8, int(round(th * 0.72)))),
            interpolation=cv2.INTER_AREA,
        )
        dim_small = np.clip(small.astype(np.float32) * 0.82, 0, 255).astype(np.uint8)
        sh, sw = dim_small.shape[:2]

        # 1. 0.72x @ 0.82x 暗淡小咬钩图标（覆盖偶/奇相位）均可检出
        rx, ry, rw, rh = fv.BITE_SEARCH_ROI
        for ox, oy in ((180, 120), (181, 121)):
            ocean_frame = np.full((720, 1280, 3), (120, 70, 12), dtype=np.uint8)
            px, py = rx + ox, ry + oy
            ocean_frame[py : py + sh, px : px + sw] = dim_small
            hit = vis.detect_bite(ocean_frame)
            self.assertIsNotNone(hit, f"missed 0.72x@0.82x bite at ({ox},{oy})")
            self.assertLessEqual(abs(hit.box[0] - px), 6)
            self.assertLessEqual(abs(hit.box[1] - py), 6)

        # 2. 纯蓝海面快速预筛返回 None，不触发全分辨率模板匹配
        empty_ocean = np.full((720, 1280, 3), (120, 70, 12), dtype=np.uint8)
        with mock.patch.object(vis, "_match_bite_in_crop", wraps=vis._match_bite_in_crop) as spy:
            self.assertIsNone(vis.detect_bite(empty_ocean))
            self.assertEqual(spy.call_count, 0)

        # 3. 暖色晚霞铺屏触发 0.5x 金字塔分支，粗定位落空时回退全分辨率 _match_bite_in_crop
        sunset = np.full((720, 1280, 3), (95, 165, 225), dtype=np.uint8)
        px, py = rx + 420, ry + 210
        sunset[py : py + th, px : px + tw] = tpl_1x
        orig_half = vis._bite_templates_half
        try:
            vis._bite_templates_half = []  # 强制金字塔粗峰为空，验证全分辨率回退
            hit_fb = vis.detect_bite(sunset)
        finally:
            vis._bite_templates_half = orig_half
        self.assertIsNotNone(hit_fb)
        self.assertLessEqual(abs(hit_fb.box[0] - px), 4)
        self.assertLessEqual(abs(hit_fb.box[1] - py), 4)

    def test_fix2_slow_tab_recovery_retract_precheck_and_active_guard(self):
        import coastal_vision as cvmod
        import fishing_vision as fv

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 2a. retract_cast_and_wait 每次点击前先抓 pre 帧，Tab 或持竿已就绪时不点击
        clicks = {"n": 0}
        rt_pre = SimpleNamespace(stopped=False, capture=lambda: frame, sleep=lambda _s: None)
        ad_pre = SimpleNamespace(click_mouse=lambda *_a, **_kw: clicks.__setitem__("n", clicks["n"] + 1))
        vis_tab_ok = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
        self.assertTrue(fv.retract_cast_and_wait(rt_pre, ad_pre, vis_tab_ok))
        vis_rod_ok = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: False,
            is_fishing_rod_equipped=lambda _f: True,
        )
        self.assertTrue(fv.retract_cast_and_wait(rt_pre, ad_pre, vis_rod_ok))
        self.assertEqual(clicks["n"], 0)

        # 2b. 红圈取消后 Tab 在 0.80s 才慢恢复 -> 1.05s settle_wait 内早退，零左键误点
        clk = {"t": 0.0}
        release_t = {"t": None}
        aim_clicks = {"n": 0}
        logs: list[str] = []

        class _RT:
            stopped = False
            allow_background = False
            controller = object()
            def capture(self): return frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, msg, **_kw): logs.append(str(msg))

        def _rel_mouse(_b):
            if release_t["t"] is None:
                release_t["t"] = clk["t"]

        ad_aim = SimpleNamespace(
            buttons=set(),
            release=lambda: None,
            check=lambda: None,
            foreground=lambda: True,
            mouse_down=lambda _b: None,
            release_mouse=_rel_mouse,
            click_mouse=lambda *_a, **_kw: aim_clicks.__setitem__("n", aim_clicks["n"] + 1),
        )
        red_ret = cvmod.CastReticle("red", 640, 500, 0.2, 0.9, 1, 400)
        fv_slow = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: release_t["t"] is not None and (clk["t"] - release_t["t"]) >= 0.80,
            is_fishing_rod_equipped=lambda _f: False,
        )
        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera"),
            mock.patch("fishing_vision.set_left_hold", side_effect=lambda _a, h, **_kw: None if h else _rel_mouse(0)),
        ):
            res = cvmod.aim_and_cast_reticle(
                _RT(),
                ad_aim,
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: red_ret),
                fv_slow,
                mode="strict",
                ocean_side="left",
                timeout_s=0.30,
                abort_check=lambda _f, _r: "other_player_cast",
            )
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(aim_clicks["n"], 0)

        # 2b-ii. settle 后 Tab 未现但 retract 超时返回 False 时记录警告日志
        clk["t"] = 0.0
        logs.clear()
        fv_stuck = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: False,
            is_fishing_rod_equipped=lambda _f: False,
        )
        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera"),
            mock.patch("fishing_vision.retract_cast_and_wait", return_value=False) as mock_ret,
        ):
            res_stuck = cvmod.aim_and_cast_reticle(
                _RT(),
                ad_aim,
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: red_ret),
                fv_stuck,
                mode="strict",
                ocean_side="left",
                abort_check=lambda _f, _r: "other_player_cast",
            )
        self.assertEqual(res_stuck.status, "cancelled")
        self.assertEqual(mock_ret.call_count, 1)
        self.assertTrue(any("收竿等待超时" in m for m in logs))

        # 2b-iii. settle 后 Tab 仍未现但 is_fishing_rod_equipped(chk) 已 True -> 不误点收竿
        clk["t"] = 0.0
        fv_eq_ok = SimpleNamespace(
            tool_tab_ready=True,
            is_tool_visible=lambda _f: False,
            is_fishing_rod_equipped=lambda _f: True,
        )
        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera"),
            mock.patch("fishing_vision.retract_cast_and_wait", return_value=True) as mock_ret_skip,
        ):
            res_eq_ok = cvmod.aim_and_cast_reticle(
                _RT(),
                ad_aim,
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: red_ret),
                fv_eq_ok,
                mode="strict",
                ocean_side="left",
                abort_check=lambda _f, _r: "other_player_cast",
            )
        self.assertEqual(res_eq_ok.status, "cancelled")
        self.assertEqual(mock_ret_skip.call_count, 0)

        # 2c. ensure_fishing_rod_equipped: 双检测器可用且松手后不再 active 时禁止误点收竿
        eq_state = {"cap": 0}
        eq_logs: list[str] = []

        class _EqRT:
            stopped = False
            allow_background = False
            def capture(self):
                eq_state["cap"] += 1
                return frame
            def sleep(self, _s): pass
            def log(self, msg, **_kw): eq_logs.append(str(msg))

        vis_popup = SimpleNamespace(
            rod_action_ready=True,
            tool_tab_ready=True,
            is_fishing_rod_equipped=lambda _f: False,
            is_fishing_rod_active=lambda _f: eq_state["cap"] == 0,
            is_line_cast_icon_visible=lambda _f: False,
            is_tool_visible=lambda _f: False,
            is_tool_ring_open=lambda _f: False,
        )
        eq_rt_popup = _EqRT()
        orig_cap_popup = eq_rt_popup.capture
        def _cap_then_stop():
            out = orig_cap_popup()
            eq_rt_popup.stopped = True
            return out
        eq_rt_popup.capture = _cap_then_stop
        ad_eq = SimpleNamespace(buttons={0}, check=lambda: None, click_mouse=lambda *_a, **_kw: None)
        with (
            mock.patch.object(fv, "set_left_hold"),
            mock.patch.object(fv, "retract_cast_and_wait", return_value=False) as ret_spy,
            mock.patch.object(fv, "_resolve_tool_ring_vk", return_value=0x09),
        ):
            fv.ensure_fishing_rod_equipped(eq_rt_popup, ad_eq, vis_popup, frame=frame)
        self.assertEqual(ret_spy.call_count, 0)

        # 若 chk 仍 active 但收竿超时，记录提示日志
        eq_state["cap"] = 0
        eq_logs.clear()
        vis_still_cast = SimpleNamespace(
            rod_action_ready=True,
            tool_tab_ready=True,
            is_fishing_rod_equipped=lambda _f: False,
            is_fishing_rod_active=lambda _f: True,
            is_line_cast_icon_visible=lambda _f: True,
            is_tool_visible=lambda _f: False,
        )
        with (
            mock.patch.object(fv, "set_left_hold"),
            mock.patch.object(fv, "retract_cast_and_wait", return_value=False) as ret_spy2,
        ):
            self.assertTrue(fv.ensure_fishing_rod_equipped(_EqRT(), ad_eq, vis_still_cast, frame=frame))
        self.assertEqual(ret_spy2.call_count, 1)
        self.assertTrue(any("收竿等待超时" in m for m in eq_logs))

    def test_fix3_water_segmenter_not_cached_and_zero_ocean_not_frozen(self):
        import coastal_vision as cvmod

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        m1 = np.zeros((720, 1280), dtype=np.uint8)
        m1[200:260, 200:260] = 255
        m2 = np.zeros((720, 1280), dtype=np.uint8)
        m2[300:380, 400:480] = 255

        def _run_case(*, with_custom_seg: bool, with_fish_det: bool):
            clk = {"t": 0.0}
            tick = {"n": 0}
            seg_calls = {"n": 0}
            seen_sums: list[int] = []

            class _RT:
                stopped = False
                allow_background = False
                controller = object()
                def capture(self): return frame
                def sleep(self, s): clk["t"] += float(s)
                def find_text(self, *_a, **_kw): return None
                def log(self, *_a, **_kw): pass

            def _det_ret(_f, **_kw):
                tick["n"] += 1
                if tick["n"] >= 4:
                    return cvmod.CastReticle("hit", 500, 300, 0.9, 0.95, 2, 220)
                return cvmod.CastReticle("miss", 420, 300, 0.85, 0.45, 8, 120)

            def _seg(_f):
                seg_calls["n"] += 1
                if with_custom_seg:
                    return m1 if seg_calls["n"] == 1 else m2
                # 内置 segment_open_ocean：首帧全零不冻结，第 2 帧非空后第 3 帧复用缓存
                return np.zeros((720, 1280), dtype=np.uint8) if seg_calls["n"] == 1 else m1

            def _fdet(_f, ocean_mask=None, **_kw):
                seen_sums.append(int(np.count_nonzero(ocean_mask)))
                return [cvmod.FishShadow(650.0, 300.0, 220, 25.0, (630, 280, 40, 40), 200.0)]

            ad = SimpleNamespace(
                buttons=set(), release=lambda: None, check=lambda: None, foreground=lambda: True,
                mouse_down=lambda _b: None, release_mouse=lambda _b: None, click_mouse=lambda *_a, **_kw: None,
            )
            fv_stub = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
            with (
                mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
                mock.patch("navigation.controller.relative_camera"),
                mock.patch.object(cvmod, "segment_open_ocean", side_effect=_seg),
                mock.patch.object(cvmod, "detect_fish_shadows", side_effect=_fdet),
            ):
                res = cvmod.aim_and_cast_reticle(
                    _RT(), ad, SimpleNamespace(detect_cast_reticle=_det_ret), fv_stub,
                    mode="strict", ocean_side="left",
                    initial_target=cvmod.FishShadow(650.0, 300.0, 220, 25.0, (630, 280, 40, 40), 200.0),
                    water_segmenter=_seg if with_custom_seg else None,
                    fish_detector=_fdet if with_fish_det else None,
                )
            self.assertEqual(res.status, "hit_cast")
            return seg_calls["n"], seen_sums

        n_c1, sums_c1 = _run_case(with_custom_seg=True, with_fish_det=False)
        self.assertEqual(n_c1, 3)
        self.assertEqual(sums_c1[:2], [3600, 6400])

        n_c2, sums_c2 = _run_case(with_custom_seg=True, with_fish_det=True)
        self.assertEqual(n_c2, 3)
        self.assertEqual(sums_c2[:2], [3600, 6400])

        n_bi, sums_bi = _run_case(with_custom_seg=False, with_fish_det=False)
        self.assertEqual(n_bi, 2)
        self.assertEqual(sums_bi, [0, 3600, 3600])

    def test_fix4_bobber_half_res_distractor_fallback_and_odd_size(self):
        import cv2
        import coastal_vision as cvmod

        vis = cvmod.CoastalVision()
        self.assertTrue(vis._bobber_templates, "expected real bobber templates loaded")
        _, sc, tpl = vis._bobber_templates[len(vis._bobber_templates) // 2]
        th, tw = tpl.shape[:2]

        # 奇数尺寸帧（721x1281）：0.5x 粗峰被远处干扰块占满，验证回退全图 _match_bobber_in_crop
        h, w = 721, 1281
        bgr = np.full((h, w, 3), (120, 70, 12), dtype=np.uint8)
        hp_fake = np.zeros((h, w), dtype=np.uint8)
        real_x, real_y = 910, 340
        hp_fake[real_y : real_y + th, real_x : real_x + tw] = tpl
        # 在左侧放高分 0.5x 干扰峰（在 _match_bobber_in_crop 时仅在包含 real_x 的裁片或全图返回真峰）
        fake_ret = cvmod.CastReticle("hit", real_x + tw // 2, real_y + th // 2, 0.92, 0.95, 2, 220)
        seen_crops: list[tuple[int, int, int, int]] = []
        orig_match = vis._match_bobber_in_crop

        def _spy_match(sub, ox, oy, best=None):
            seen_crops.append((ox, oy, sub.shape[1], sub.shape[0]))
            return orig_match(sub, ox, oy, best)

        # 伪造 0.5x 模板只匹配左上角 (120, 120) 干扰点，触发精搜失败 -> 全图回退
        distractor = np.zeros((max(8, th // 2), max(8, tw // 2)), dtype=np.uint8)
        cv2.rectangle(distractor, (2, 2), (distractor.shape[1] - 3, distractor.shape[0] - 3), 255, 1)
        hp_fake[200 : 200 + distractor.shape[0] * 2, 220 : 220 + distractor.shape[1] * 2] = cv2.resize(
            distractor, (distractor.shape[1] * 2, distractor.shape[0] * 2), interpolation=cv2.INTER_NEAREST
        )
        orig_half = vis._bobber_templates_half
        try:
            vis._bobber_templates_half = [(0, sc, distractor)]
            with (
                mock.patch.object(cvmod, "whiteness_highpass", return_value=hp_fake),
                mock.patch.object(vis, "_match_bobber_in_crop", side_effect=_spy_match),
                mock.patch.object(vis, "_classify_bobber_ring", return_value=fake_ret) as cls_spy,
            ):
                got = vis.detect_cast_reticle(bgr)
        finally:
            vis._bobber_templates_half = orig_half

        self.assertIsNotNone(got)
        self.assertEqual(got.state, "hit")
        self.assertIn((0, 0, w, h), seen_crops, "expected full-frame fallback after 0.5x distractor miss")
        self.assertEqual(cls_spy.call_count, 1)

        # 验证奇数尺寸下 0.5x 峰使用 sx = w / hw_img, sy = h / hh_img 精确定位（避开右下 HUD 遮罩区）
        odd_x, odd_y = 980, 440
        hp_odd = np.zeros((h, w), dtype=np.uint8)
        hp_odd[odd_y : odd_y + th, odd_x : odd_x + tw] = tpl
        odd_crops: list[tuple[int, int, int, int]] = []
        with (
            mock.patch.object(cvmod, "whiteness_highpass", return_value=hp_odd),
            mock.patch.object(vis, "_match_bobber_in_crop", side_effect=lambda s, ox, oy, b=None: (odd_crops.append((ox, oy, s.shape[1], s.shape[0])) or orig_match(s, ox, oy, b))),
            mock.patch.object(vis, "_classify_bobber_ring", return_value=fake_ret),
        ):
            got_odd = vis.detect_cast_reticle(bgr)
        self.assertIsNotNone(got_odd)
        # 应直接在局部裁片命中，无需回退全图
        self.assertNotIn((0, 0, w, h), odd_crops)
        self.assertTrue(any(ox <= odd_x and oy <= odd_y and ox + cw >= odd_x + tw and oy + ch >= odd_y + th for ox, oy, cw, ch in odd_crops))

    def test_fix5_ocean_expansion_preserves_strict_deep_water(self):
        import coastal_vision as cvmod

        # 左侧暗夜 strict 深水（V=90<=125, S≈207, R/B=0.19, 面积=22,000）与右侧不连通的大片 muted 海面（面积=100,000）
        img_muted = np.full((720, 1280, 3), (42, 40, 40), dtype=np.uint8)
        img_muted[220:440, 80:180] = (90, 54, 17)     # strict 深水：220*100 = 22,000 px
        img_muted[180:480, 620:960] = (96, 66, 35)    # muted 海面：H≈105, S≈162, R/B≈0.36, B-G=30, 102,000 px
        mask_m = cvmod.segment_open_ocean(img_muted)
        self.assertGreater(int(np.count_nonzero(mask_m[220:440, 80:180])), 15_000, "strict left ocean must be preserved")
        self.assertGreater(int(np.count_nonzero(mask_m[180:480, 620:960])), 80_000, "muted right ocean must be kept")

        # dark_haze_ext 分支同样通过 bitwise_or 保留左侧已确认 strict 深水
        img_dh = np.full((720, 1280, 3), (42, 40, 40), dtype=np.uint8)
        img_dh[200:450, 60:220] = (90, 54, 17)        # strict 深水：250*160 = 40,000 px
        img_dh[180:480, 640:980] = (96, 60, 30)       # dark_haze：H≈106, S≈175, V=96<=100, R/B=0.3125, B-G=36, 102,000 px
        mask_dh = cvmod.segment_open_ocean(img_dh)
        self.assertGreater(int(np.count_nonzero(mask_dh[200:450, 60:220])), 30_000, "strict left ocean must survive dark_haze_ext")
        self.assertGreater(int(np.count_nonzero(mask_dh[180:480, 640:980])), 80_000, "dark_haze right ocean must be kept")

    def test_fix6_exclude_xy_filters_yolo_before_merge(self):
        import cv2
        import coastal_vision as cvmod

        ocean = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.full((720, 1280, 3), (140, 95, 22), dtype=np.uint8)
        # 在 (592, 300) 绘制真实深色 CV 鱼影：距 exclude_xy=(500, 300) 的 dx=92 > 78（椭圆外）
        cv2.ellipse(frame, (592, 300), (22, 10), 0.0, 0.0, 360.0, (70, 45, 10), -1)
        baseline_cv = cvmod.detect_fish_shadows(frame, ocean_mask=ocean, use_yolo=False, exclude_xy=(500.0, 300.0))
        self.assertTrue(any(abs(c.cx - 592.0) <= 8.0 and abs(c.cy - 300.0) <= 8.0 for c in baseline_cv))

        # 假 ONNX 框位于 (562, 300)：dx=62 < 78（椭圆内！），且距 (592, 300) 仅 30px <= dist_px(42)
        fake_yolo = cvmod.FishShadow(
            cx=562.0, cy=300.0, area_px=500, peak_contrast=40.0, box=(542, 285, 40, 30), dist_to_player=170.0
        )
        with mock.patch("fish_onnx.detect_fish_onnx", return_value=[fake_yolo]):
            got = cvmod.detect_fish_shadows(frame, ocean_mask=ocean, use_yolo=True, exclude_xy=(500.0, 300.0))
        self.assertTrue(
            any(abs(c.cx - 592.0) <= 8.0 and abs(c.cy - 300.0) <= 8.0 for c in got),
            f"real CV fish outside exclude_xy was swallowed by in-halo YOLO box: {got}",
        )

    def test_fix7_lead_nudge_stale_velocity_and_pullback_state_reset(self):
        import coastal_vision as cvmod

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ad = SimpleNamespace(
            buttons=set(), release=lambda: None, check=lambda: None, foreground=lambda: True,
            mouse_down=lambda _b: None, release_mouse=lambda _b: None, click_mouse=lambda *_a, **_kw: None,
        )
        fv_stub = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)

        # 7a. 过期速度（now_t - last_fish_at > 0.60）不得触发 lead_nudge
        clk = {"t": 0.0}
        step = {"n": 0}
        cam_moves: list[tuple[int, int]] = []

        class _RTStale:
            stopped = False
            allow_background = False
            controller = object()
            def capture(self):
                if step["n"] == 3:
                    clk["t"] += 0.75  # 在 tick 4 取 now_t 之前推进 0.75s > 0.60s
                return frame
            def sleep(self, s): clk["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        def _det_stale(_f, **_kw):
            step["n"] += 1
            if step["n"] <= 3:
                return cvmod.CastReticle("miss", 420, 300, 0.85, 0.45, 8, 120)
            return cvmod.CastReticle("hit", 545, 300, 0.90, 0.95, 2, 220)

        fish_seq = [
            [cvmod.FishShadow(515.0, 300.0, 220, 25.0, (495, 280, 40, 40), 190.0)],
            [cvmod.FishShadow(530.0, 300.0, 220, 25.0, (510, 280, 40, 40), 185.0)],
            [cvmod.FishShadow(545.0, 300.0, 220, 25.0, (525, 280, 40, 40), 180.0)],
        ]
        f_idx = {"i": 0}

        def _fdet_stale(_f):
            i = f_idx["i"]
            f_idx["i"] += 1
            if i < len(fish_seq):
                clk["t"] += 0.12
                return fish_seq[i]
            return []

        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk["t"])),
            mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cam_moves.append((dx, dy))),
        ):
            res_stale = cvmod.aim_and_cast_reticle(
                _RTStale(), ad, SimpleNamespace(detect_cast_reticle=_det_stale), fv_stub,
                mode="stationary", ocean_side="left",
                initial_target=cvmod.FishShadow(500.0, 300.0, 220, 25.0, (480, 280, 40, 40), 195.0),
                fish_detector=_fdet_stale,
            )
        self.assertEqual(res_stale.status, "hit_cast")
        self.assertEqual(len(cam_moves), 3, f"expected zero extra lead_nudge move on stale velocity, got {cam_moves}")

        # 7b. lead_nudge 失手回退后清 prev_move=None 且 prev_ret=back_ret
        clk2 = {"t": 0.0}
        seen_hints: list[tuple[float, float] | None] = []
        cam2: list[tuple[int, int]] = []
        ret_seq = [
            cvmod.CastReticle("miss", 420, 300, 0.85, 0.45, 8, 120),  # tick 1 -> vel sample 1
            cvmod.CastReticle("miss", 420, 300, 0.85, 0.45, 8, 120),  # tick 2 -> vel sample 2
            cvmod.CastReticle("hit", 528, 300, 0.90, 0.95, 2, 220),   # tick 3 -> triggers lead_nudge
            cvmod.CastReticle("miss", 580, 300, 0.85, 0.40, 8, 110),  # post_ret (miss)
            cvmod.CastReticle("miss", 522, 304, 0.85, 0.42, 8, 115),  # back_ret (miss)
            cvmod.CastReticle("hit", 522, 304, 0.92, 0.95, 2, 220),   # tick 4 -> hint must be (522.0, 304.0)!
        ]
        r_idx = {"i": 0}

        class _CoastalSpy(cvmod.CoastalVision):
            def __init__(self):
                pass
            def detect_cast_reticle(self, _f, hint_xy=None):
                seen_hints.append(hint_xy)
                i = min(r_idx["i"], len(ret_seq) - 1)
                r_idx["i"] += 1
                return ret_seq[i]

        class _RTFresh:
            stopped = False
            allow_background = False
            controller = object()
            def capture(self): return frame
            def sleep(self, s): clk2["t"] += float(s)
            def find_text(self, *_a, **_kw): return None
            def log(self, *_a, **_kw): pass

        f_idx2 = {"i": 0}
        f_seq2 = [
            [cvmod.FishShadow(520.0, 300.0, 220, 25.0, (500, 280, 40, 40), 190.0)],
            [cvmod.FishShadow(540.0, 300.0, 220, 25.0, (520, 280, 40, 40), 185.0)],
        ]

        def _fdet_fresh(_f):
            i = f_idx2["i"]
            f_idx2["i"] += 1
            clk2["t"] += 0.12
            return f_seq2[i] if i < len(f_seq2) else f_seq2[-1]

        with (
            mock.patch("task_control.task_time", SimpleNamespace(monotonic=lambda: clk2["t"])),
            mock.patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cam2.append((dx, dy))),
        ):
            res_fb = cvmod.aim_and_cast_reticle(
                _RTFresh(), ad, _CoastalSpy(), fv_stub,
                mode="stationary", ocean_side="left",
                initial_target=cvmod.FishShadow(500.0, 300.0, 220, 25.0, (480, 280, 40, 40), 195.0),
                fish_detector=_fdet_fresh,
            )
        self.assertEqual(res_fb.status, "hit_cast")
        # 第 3/4 次相机移动应是 lead_nudge 与等量反向回退
        self.assertGreaterEqual(abs(cam2[2][0]), 16)
        self.assertEqual(cam2[2][0], -cam2[3][0])
        self.assertEqual(cam2[2][1], -cam2[3][1])
        # tick 4（索引 5）的 hint_xy 必须直接锚定 back_ret (522.0, 304.0)，未叠加已撤回的 prev_move
        self.assertEqual(seen_hints[5], (522.0, 304.0))

    def test_fix8_bazaar_competition_guard_cache_retry_and_same_cast(self):
        import bazaar_fishing_vision as bfv
        bbf = sys.modules.get("agent.action.bazaar_bridge_fishing") or sys.modules.get("action.bazaar_bridge_fishing")
        if bbf is None:
            from action import bazaar_bridge_fishing as bbf

        action_obj = bbf.BazaarBridgeFishingAction.__new__(bbf.BazaarBridgeFishingAction)
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        rt = SimpleNamespace(stopped=False, sleep=lambda _s: None, capture=lambda: frame)
        fv_ok = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)

        h_bob1 = bfv.BazaarOtherCastHit("bobber", 400.0, 220.0, 30.0)
        h_line_same_xy = bfv.BazaarOtherCastHit("line", 400.0, 220.0, 80.0)
        h_bob_far = bfv.BazaarOtherCastHit("bobber", 521.0, 220.0, 30.0)
        h_bob_near = bfv.BazaarOtherCastHit("bobber", 480.0, 280.0, 32.0)  # hypot(80, 60) = 100 <= 120

        # _confirm_other_player_cast 两帧关联
        with mock.patch.object(bbf, "detect_bazaar_other_player_cast", side_effect=[h_bob1, h_line_same_xy]):
            self.assertIsNone(action_obj._confirm_other_player_cast(rt, fv_ok, frame, side="north"))
        with mock.patch.object(bbf, "detect_bazaar_other_player_cast", side_effect=[h_bob1, h_bob_far]):
            self.assertIsNone(action_obj._confirm_other_player_cast(rt, fv_ok, frame, side="north"))
        with mock.patch.object(bbf, "detect_bazaar_other_player_cast", side_effect=[h_bob1, h_bob_near]):
            self.assertEqual(action_obj._confirm_other_player_cast(rt, fv_ok, frame, side="north"), h_bob_near)

        # _make_aim_competition_guard: 首次建缓存返回 None 后重试，成功后复用 + 两帧关联校验
        sentinel_cache = object()
        guard = action_obj._make_aim_competition_guard(rt, side="north")
        with (
            mock.patch.object(bbf, "build_bazaar_other_cast_cache", side_effect=[None, sentinel_cache]) as cache_spy,
            mock.patch.object(
                bbf,
                "detect_bazaar_other_player_cast",
                side_effect=[h_bob1, h_line_same_xy, h_bob1, h_bob_far, h_bob1, h_bob_near],
            ),
        ):
            self.assertIsNone(guard(frame, None))                     # 第 1 次建缓存失败 -> None
            self.assertIsNone(guard(frame, None))                     # 第 2 次重试成功，kind 不匹配 -> None
            self.assertIsNone(guard(frame, None))                     # 第 3 次复用缓存，dist=121 > 120 -> None
            self.assertEqual(guard(frame, None), "other_player_cast") # 第 4 次复用缓存，同类且 100px -> 命中
            self.assertEqual(cache_spy.call_count, 2)

    def test_fix9_unfocused_release_mouse_logs_warning_on_postmessage_failure(self):
        from navigation import controller as ctrl

        fi = ctrl.ForegroundInput.__new__(ctrl.ForegroundInput)
        fi._bg_held_buttons = set()
        fi._bg_left_held = False
        fi._bg_left_lparam = (120 << 16) | 240
        fi.buttons = {0}
        fi.hwnd = 54321
        fi.foreground = lambda: False
        fi.force_mouse_up = lambda _b: None
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: True,
            PostMessageW=lambda *_a: 0,
        )
        with self.assertLogs(ctrl._LOGGER, level="WARNING") as cm:
            fi.release_mouse(0)
        self.assertEqual(fi.buttons, set())
        self.assertTrue(any("WM_LBUTTONUP" in line and "54321" in line for line in cm.output))


if __name__ == "__main__":
    unittest.main()

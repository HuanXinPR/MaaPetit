"""Round 6 behavioral regression tests: snow-free emerald dawn ocean (H=78..96), adaptive fish shadow recall, and shoreline/dock return-to-coast short-circuit."""
from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest import mock

import cv2
import numpy as np

from _support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()

_ENV_CAP = os.environ.get("MAAPETIT_MCP_CAPTURES_DIR", "").strip()
_CAP_DIR = Path(_ENV_CAP) if _ENV_CAP else (ROOT / "debug" / "mcp_captures")
_DS_DIR = _CAP_DIR / "coastal_goal_dataset"


def _load_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _find_capture(substr: str) -> Path | None:
    for root in (_DS_DIR, _CAP_DIR):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() == ".png" and substr in p.name:
                return p
    return None


def _make_emerald_beach_frame() -> np.ndarray:
    """合成 1280x720 无雪清晨暖沙滩 + 右侧翡翠青绿海面（H≈84, B-G=-24, B-R=+93）。"""
    img = np.full((720, 1280, 3), (95, 145, 185), dtype=np.uint8)  # 暖沙滩 R-B=90, R=185
    img[110:490, 680:1240] = (150, 174, 57)  # 翡翠青绿海 BGR=(150,174,57) -> H≈84, S≈172, V=174
    return img


class TestCoastalGoalRound6(unittest.TestCase):
    def test_r6_1_emerald_dawn_ocean_hole_fill_and_grass_river_guard(self):
        import coastal_vision as cvmod
        import river_vision as rv

        # 合成翡翠海 + 超出 25px 闭运算半径的内部暗洞（面积 ~6000 <= 28000），验证内孔填充生效
        syn = _make_emerald_beach_frame()
        hole_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(hole_mask, (960, 295), (60, 32), 0, 0, 360, 255, -1)
        syn[hole_mask > 0] = (24, 30, 8)  # V=30 < 52 且 B-R=16 < 48，确保 wc 种子中为真实孔洞

        oc = cvmod.segment_open_ocean(syn)
        opx = int(np.count_nonzero(oc))
        self.assertGreaterEqual(opx, 130_000)
        self.assertEqual(
            int(np.count_nonzero(oc[hole_mask > 0])),
            int(np.count_nonzero(hole_mask)),
            "expected <=28000 px interior hole inside emerald ocean to be filled",
        )
        self.assertEqual(cvmod.detect_ocean_side(syn), "right")
        self.assertTrue(bool(rv.is_coastal_beach_scene(syn)))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(syn))), 0)

        # 绿草河岸排除门控（day_grass_r >= 0.05，内陆暖光土岸无真金沙 true_sand_r=0.0）：
        # 背景 BGR=(80,118,124) -> warm_ctx>=0.45 但 R-G=6<15 非金沙；绿草 BGR=(40,130,50) -> H≈57, G-R=80
        grass_river = np.full((720, 1280, 3), (80, 118, 124), dtype=np.uint8)
        grass_river[110:490, 680:1240] = (150, 174, 57)
        grass_river[140:560, 80:460] = (40, 130, 50)  # ~159,600 px (~17% 全屏)
        self.assertEqual(
            int(np.count_nonzero(cvmod.segment_open_ocean(grass_river))),
            0,
            "green-grass riverbank (day_grass_r >= 0.05) must not expand into open ocean",
        )

        # 实拍 0723 无雪清晨翡翠海样本（缺失时显式 skipTest，避免静默 PASS）
        p0723 = _DS_DIR / "20261206_0723_emerald_dawn_nosnow_beach_fish.png"
        if not p0723.is_file():
            self.skipTest(f"missing private live capture: {p0723.name}")
        bgr = _load_bgr(p0723)
        oc_real = cvmod.segment_open_ocean(bgr)
        self.assertGreaterEqual(int(np.count_nonzero(oc_real)), 130_000)
        self.assertEqual(cvmod.detect_ocean_side(bgr), "right")
        self.assertTrue(bool(rv.is_coastal_beach_scene(bgr)))
        self.assertEqual(int(np.count_nonzero(rv.segment_river_water(bgr))), 0)

    def test_r6_2_emerald_fish_shadow_recall_and_blue_ocean_no_regression(self):
        import coastal_vision as cvmod

        # 合成无金边普通深色翡翠海鱼影：BGR=(72,81,14) -> H≈86, B-G=-9, B-R=+58, V=81
        syn = _make_emerald_beach_frame()
        cv2.ellipse(syn, (960, 295), (30, 14), 0, 0, 360, (72, 81, 14), -1)
        fishes_syn = cvmod.detect_fish_shadows(syn, use_yolo=False)
        self.assertGreaterEqual(len(fishes_syn), 1)
        self.assertGreaterEqual(max(int(f.area_px) for f in fishes_syn), 400)
        self.assertTrue(
            any(abs(f.cx - 960.0) <= 20.0 and abs(f.cy - 295.0) <= 20.0 for f in fishes_syn),
            f"unexpected fish centroids: {[(f.cx, f.cy, f.area_px) for f in fishes_syn]}",
        )

        # 实拍 0723 翡翠海大鱼影 (1051.4, 224.5) + 蓝海历史样本（先执行已存在样本，缺失时显式 skipTest）
        missing: list[str] = []
        p0723 = _DS_DIR / "20261206_0723_emerald_dawn_nosnow_beach_fish.png"
        if p0723.is_file():
            bgr = _load_bgr(p0723)
            fishes_real = cvmod.detect_fish_shadows(bgr, use_yolo=False)
            self.assertGreaterEqual(len(fishes_real), 1)
            self.assertGreaterEqual(max(int(f.area_px) for f in fishes_real), 500)
            self.assertTrue(
                any(
                    abs(f.cx - 1051.4) <= 45.0 and abs(f.cy - 224.5) <= 45.0 and f.area_px >= 500
                    for f in fishes_real
                ),
                f"expected 0723 fish near (1051, 225) area>=500, got {[(f.cx, f.cy, f.area_px) for f in fishes_real]}",
            )
        else:
            missing.append(p0723.name)

        # 蓝海历史样本鱼影数 0 退化
        for tag in ("r5_cp4", "192734", "175953"):
            p = _find_capture(tag)
            if p is not None:
                bgr_b = _load_bgr(p)
                oc_b = cvmod.segment_open_ocean(bgr_b)
                fishes_b = cvmod.detect_fish_shadows(bgr_b, ocean_mask=oc_b, use_yolo=False)
                self.assertGreaterEqual(len(fishes_b), 1, f"blue-ocean fish recall regressed on {p.name}")
            else:
                missing.append(f"*{tag}*")
        if missing:
            self.skipTest(f"missing private live capture(s): {', '.join(missing)}")

    def test_r6_3_navigate_return_to_coast_skips_beacon_at_shoreline(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        # 真暖沙滩 + 翡翠海合成帧，满足 is_beach_ctx == True（无需 mock 地形门控）
        valid_frame = _make_emerald_beach_frame()
        shore_mask = np.zeros((720, 1280), dtype=np.uint8)
        shore_mask[110:490, 680:1240] = 255  # 212,800 px >= 140,000

        def _make_env():
            logs: list[str] = []
            cam_moves: list[tuple[int, int]] = []
            pitch_calls: list[int] = []

            class _RT:
                stopped = False
                controller = object()
                def capture(self): return valid_frame
                def sleep(self, _s): pass
                def log(self, msg, **_kw): logs.append(str(msg))
                def press_key(self, *_a, **_kw): pass

            class _AD:
                bindings = {"forward": "W"}
                def release(self): pass

            return _RT(), _AD(), logs, cam_moves, pitch_calls

        # (a) 已在沙滩水线旁且初次压俯角扫海直接命中
        rt_a, ad_a, logs_a, cam_a, pitch_a = _make_env()
        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_mask),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach") as m_walk,
        ):
            side_a = cp.navigate_return_to_coast(
                rt_a,
                ad_a,
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_a.append(1),
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=lambda _c, dx, dy: cam_a.append((dx, dy)),
            )
        self.assertEqual(side_a, "right")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        m_walk.assert_not_called()
        self.assertEqual(cam_a, [])
        self.assertEqual(len(pitch_a), 1)
        self.assertTrue(any("当前已在海边水线附近，无需远距寻路" in m for m in logs_a))

        # (b) 已在沙滩水线旁但初次扫海 None -> 走 walk_off_pier_dock_to_beach(on_dock=False) 兜底，仍不跑信标寻路
        rt_b, ad_b, _, cam_b, pitch_b = _make_env()
        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_mask),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="left") as m_walk,
        ):
            side_b = cp.navigate_return_to_coast(
                rt_b,
                ad_b,
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_b.append(1),
                scan_ocean_fn=lambda: None,
                relative_camera_fn=lambda _c, dx, dy: cam_b.append((dx, dy)),
            )
        self.assertEqual(side_b, "left")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        m_walk.assert_called_once()
        self.assertFalse(bool(m_walk.call_args.kwargs.get("on_dock")))
        self.assertEqual(cam_b, [])
        self.assertEqual(len(pitch_b), 1)

    def test_r6_4_navigate_return_to_coast_skips_beacon_on_wooden_dock(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        valid_frame = np.full((720, 1280, 3), (90, 115, 145), dtype=np.uint8)
        cam_moves: list[tuple[int, int]] = []
        pitch_calls: list[int] = []
        scan_calls: list[int] = []

        class _RT:
            stopped = False
            controller = object()
            def capture(self): return valid_frame
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def press_key(self, *_a, **_kw): pass

        class _AD:
            bindings = {"forward": "W"}
            def release(self): pass

        with (
            mock.patch("navigation.beacon_nav.start_map_tracking") as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator") as m_nav,
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(True, 0.92)),
            mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="right") as m_walk,
        ):
            side = cp.navigate_return_to_coast(
                _RT(),
                _AD(),
                label="海岸钓鱼",
                pitch_down_fn=lambda: pitch_calls.append(1),
                scan_ocean_fn=lambda: (scan_calls.append(1), "left")[1],
                relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
            )
        self.assertEqual(side, "right")
        m_track.assert_not_called()
        m_nav.assert_not_called()
        self.assertEqual(scan_calls, [])
        self.assertEqual(cam_moves, [])
        self.assertEqual(len(pitch_calls), 1)
        m_walk.assert_called_once()
        self.assertTrue(bool(m_walk.call_args.kwargs.get("on_dock")))

    def test_r6_5_navigate_return_to_coast_inland_calls_beacon_with_45s_timeout(self):
        import coastal_patrol as cp
        import coastal_vision as cvmod

        inland_frame = np.full((720, 1280, 3), (85, 110, 90), dtype=np.uint8)
        small_water = np.zeros((720, 1280), dtype=np.uint8)
        small_water[0:200, 0:250] = 255  # 50,000 px < 140,000（内陆小水体/无近岸海）
        nav_calls: list[tuple[str, float | None]] = []
        cam_moves: list[tuple[int, int]] = []
        pressed: list[str] = []

        class _RT:
            stopped = False
            controller = object()
            def capture(self): return inland_frame
            def sleep(self, _s): pass
            def log(self, *_a, **_kw): pass
            def press_key(self, name, **_kw): pressed.append(name)

        class _AD:
            bindings = {"forward": "W"}
            def release(self): pass

        class _FakeNav:
            def __init__(self, _rt): pass
            def navigate_to(self, target, timeout_s=None, **_kw):
                nav_calls.append((target, timeout_s))
                return True

        with (
            mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True) as m_track,
            mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
            mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(False, 0.0)),
            mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=small_water),
        ):
            side = cp.navigate_return_to_coast(
                _RT(),
                _AD(),
                label="海岸钓鱼",
                pitch_down_fn=lambda: None,
                scan_ocean_fn=lambda: "right",
                relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
            )
        self.assertEqual(side, "right")
        m_track.assert_called_once()
        self.assertEqual(m_track.call_args.args[1], "艾莎莎尼")
        self.assertEqual(m_track.call_args.kwargs.get("category"), "友邻")
        self.assertEqual(nav_calls, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_moves, [(0, -240), (0, -240), (0, -240)])
        self.assertNotIn("interact", pressed)

    def test_r6_6_shoreline_shortcut_guards_grass_cliff_river_and_watchdog(self):
        import inspect
        import sys

        import coastal_patrol as cp
        import coastal_vision as cvmod

        def _run_case(frame: np.ndarray, *, allow_shortcut: bool = True, on_dock: bool | None = None, mock_sw_px: bool = False):
            nav_calls: list[tuple[str, float | None]] = []
            cam_moves: list[tuple[int, int]] = []
            shore_big = np.zeros((720, 1280), dtype=np.uint8)
            shore_big[100:460, 200:760] = 255  # 201,600 px >= 140,000

            class _RT:
                stopped = False
                controller = object()
                def capture(self): return frame
                def sleep(self, _s): pass
                def log(self, *_a, **_kw): pass
                def press_key(self, *_a, **_kw): pass

            class _AD:
                bindings = {"forward": "W"}
                def release(self): pass

            class _FakeNav:
                def __init__(self, _rt): pass
                def navigate_to(self, target, timeout_s=None, **_kw):
                    nav_calls.append((target, timeout_s))
                    return True

            ctx = [
                mock.patch("navigation.beacon_nav.start_map_tracking", return_value=True),
                mock.patch("navigation.beacon_nav.BeaconNavigator", _FakeNav),
                mock.patch.object(cp, "walk_off_pier_dock_to_beach", return_value="right"),
            ]
            if on_dock is not None:
                ctx.append(mock.patch.object(cvmod, "detect_pier_ramp_or_dock", return_value=(on_dock, 0.9 if on_dock else 0.0)))
            if mock_sw_px:
                ctx.append(mock.patch.object(cvmod, "segment_coastal_shore_water", return_value=shore_big))

            import contextlib
            with contextlib.ExitStack() as st:
                m_track = st.enter_context(ctx[0])
                st.enter_context(ctx[1])
                m_walk = st.enter_context(ctx[2])
                for c in ctx[3:]:
                    st.enter_context(c)
                side = cp.navigate_return_to_coast(
                    _RT(),
                    _AD(),
                    label="海岸钓鱼",
                    pitch_down_fn=lambda: None,
                    scan_ocean_fn=lambda: "right",
                    relative_camera_fn=lambda _c, dx, dy: cam_moves.append((dx, dy)),
                    allow_shoreline_shortcut=allow_shortcut,
                )
            return side, m_track.call_count, nav_calls, cam_moves, m_walk.call_count

        # ① 合成高草低沙帧：即使 pre_sw >= 140,000，也必须被地形门控拦截并走地图信标寻路
        grass_cliff = np.full((720, 1280, 3), (40, 130, 50), dtype=np.uint8)  # 绿草高地 lm>>180k, sm=0
        side_g, tc_g, nav_g, cam_g, _ = _run_case(grass_cliff, on_dock=False, mock_sw_px=True)
        self.assertEqual(side_g, "right")
        self.assertEqual(tc_g, 1)
        self.assertEqual(nav_g, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_g, [(0, -240), (0, -240), (0, -240)])

        # 实拍 0604 草坡悬崖与 s9_cp6 内陆窄雪河（真实分割 pre_sw >= 140,000，必须仍走地图信标寻路）
        for substr in ("0604_incoming_call_grass_slope", "s9_cp6_river"):
            p = _find_capture(substr)
            if p is not None:
                bgr = _load_bgr(p)
                self.assertGreaterEqual(
                    int(np.count_nonzero(cvmod.segment_coastal_shore_water(bgr))),
                    140_000,
                    f"expected real pre_sw >= 140k on {p.name}",
                )
                side_r, tc_r, nav_r, _, _ = _run_case(bgr)
                self.assertEqual(side_r, "right", p.name)
                self.assertEqual(tc_r, 1, f"{p.name} must NOT trigger shoreline shortcut")
                self.assertEqual(nav_r, [("艾莎莎尼", 45.0)], p.name)

        # 未知新色调海面兜底（is_coastal_beach_scene=False 但干沙滩 sm>=140k & lm<180k）仍放行免信标直扫
        beach_frame = _make_emerald_beach_frame()
        with mock.patch("river_vision.is_coastal_beach_scene", return_value=False):
            side_u, tc_u, nav_u, cam_u, _ = _run_case(beach_frame, on_dock=False, mock_sw_px=True)
        self.assertEqual(side_u, "right")
        self.assertEqual(tc_u, 0)
        self.assertEqual(nav_u, [])
        self.assertEqual(cam_u, [])

        # ② 22s 零有效行走看门狗 / 草坡 skip_rescan=True -> allow_shoreline_shortcut=False 强制信标脱困
        side_w, tc_w, nav_w, cam_w, _ = _run_case(
            beach_frame, allow_shortcut=False, on_dock=False, mock_sw_px=True
        )
        self.assertEqual(side_w, "right")
        self.assertEqual(tc_w, 1)
        self.assertEqual(nav_w, [("艾莎莎尼", 45.0)])
        self.assertEqual(cam_w, [(0, -240), (0, -240), (0, -240)])

        # 在木码头上（pre_on_dock=True）即使 allow_shoreline_shortcut=False 仍走下桥实质位移脱困
        side_d, tc_d, nav_d, _, wc_d = _run_case(beach_frame, allow_shortcut=False, on_dock=True)
        self.assertEqual(side_d, "right")
        self.assertEqual(tc_d, 0)
        self.assertEqual(nav_d, [])
        self.assertEqual(wc_d, 1)

        # 确认 coastal_fishing.py 6.1 节已透传 allow_shoreline_shortcut=not skip_rescan
        cf_mod = sys.modules.get("action.coastal_fishing") or sys.modules.get("agent.action.coastal_fishing")
        if cf_mod is None:
            from action import coastal_fishing as cf_mod
        self.assertIn("allow_shoreline_shortcut=not skip_rescan", inspect.getsource(cf_mod.CoastalFishingAction))


if __name__ == "__main__":
    unittest.main()

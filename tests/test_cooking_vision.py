"""Offline unit tests for resident cooking assist vision (`agent/cooking_vision.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import cv2
import numpy as np

try:
    from tests._support import ROOT, ensure_paths
except ImportError:
    from _support import ROOT, ensure_paths

ensure_paths()
from cooking_vision import CookingVision


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


class TestCookingVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CookingVision()
        cls.tpl_dir = ROOT / "resource" / "image" / "exploration"
        cls.esc_rgba = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_skip_esc.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.ico_rgba = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_skip_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.title_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_reward_title.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.cont_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_reward_continue.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.showcase_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_showcase_leaves.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

    def test_templates_loaded_and_ready(self) -> None:
        self.assertTrue(self.vision.skip_ready)
        self.assertTrue(self.vision.reward_ready)
        self.assertTrue(self.vision.showcase_ready)
        self.assertTrue(self.vision.ready)

    def test_skip_detection_across_backgrounds(self) -> None:
        for bg_bgr in ((250, 250, 250), (15, 20, 28), (50, 110, 230), (45, 130, 65)):
            frame = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
            _paste_rgba(frame, self.esc_rgba, 1127, 31)
            _paste_rgba(frame, self.ico_rgba, 1229, 30)
            hit = self.vision.detect(frame)
            self.assertIsNotNone(hit, f"expected skip hit over bg={bg_bgr}")
            assert hit is not None
            self.assertEqual(hit.kind, "skip")
            self.assertTrue(1165 <= hit.click_point[0] <= 1235)
            self.assertTrue(28 <= hit.click_point[1] <= 55)

    def test_skip_rejects_misaligned_or_single_element(self) -> None:
        # Esc badge alone without ⏭ icon must not trigger.
        frame = np.full((720, 1280, 3), (180, 130, 90), dtype=np.uint8)
        _paste_rgba(frame, self.esc_rgba, 1127, 31)
        self.assertIsNone(self.vision.detect(frame))

        # Misaligned vertical offset must not trigger.
        _paste_rgba(frame, self.ico_rgba, 1229, 50)
        self.assertIsNone(self.vision.detect(frame))

    def test_reward_detection_with_sparkle_and_faded_prompt(self) -> None:
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        # Simulate dimmed breathing opacity (~40%) on `点击屏幕继续`.
        bg_patch = frame[649 : 649 + ch, 590 : 590 + cw].astype(np.float32)
        faded = np.clip(bg_patch * 0.60 + self.cont_bgr.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
        frame[649 : 649 + ch, 590 : 590 + cw] = faded
        # Simulate a bright golden sparkle overlapping the middle character ('物').
        cv2.circle(frame, (654, 173), 9, (220, 250, 255), -1)

        hit = self.vision.detect(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "reward")
        self.assertTrue(625 <= hit.click_point[0] <= 660)
        self.assertTrue(648 <= hit.click_point[1] <= 672)
        # Disarmed reward detection must stay quiet outside the post-cutscene window.
        self.assertIsNone(self.vision.detect(frame, allow_reward=False))

    def test_reward_rejects_monochrome_title_or_missing_continue(self) -> None:
        # Title without `点击屏幕继续` must not trigger.
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        self.assertIsNone(self.vision.detect(frame))

        # Grayscale (non-gold) title + continue must not trigger.
        gray_title = cv2.cvtColor(cv2.cvtColor(self.title_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        frame[158 : 158 + th, 615 : 615 + tw] = gray_title
        frame[649 : 649 + ch, 590 : 590 + cw] = self.cont_bgr
        self.assertIsNone(self.vision.detect(frame))

    def test_showcase_detection_and_disarm_gate(self) -> None:
        frame = np.full((720, 1280, 3), (95, 110, 130), dtype=np.uint8)
        sh, sw = self.showcase_bgr.shape[:2]
        frame[676 : 676 + sh, 0:sw] = self.showcase_bgr
        hit = self.vision.detect(frame, allow_reward=False, allow_showcase=True)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "showcase")
        self.assertIsNone(self.vision.detect(frame, allow_reward=False, allow_showcase=False))

    def test_blank_and_invalid_frames_safe(self) -> None:
        self.assertIsNone(self.vision.detect(None))
        self.assertIsNone(self.vision.detect(np.zeros((100, 100, 3), dtype=np.uint8)))
        self.assertIsNone(self.vision.detect(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(self.vision.detect(np.full((720, 1280, 3), 255, dtype=np.uint8)))

    def test_assist_cooking_option_and_pipeline_wired(self) -> None:
        tasks = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8-sig"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8-sig"))
        self.assertIn("AssistCooking", tasks["option"])
        self.assertIn("MaaPetit_Assist_Cooking", pipeline)
        self.assertEqual(tasks["option"]["AssistCooking"]["default_case"], "No")


if __name__ == "__main__":
    unittest.main()

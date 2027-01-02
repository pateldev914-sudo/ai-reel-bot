"""Tests for the shared pre-render Reel face-quality gate."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import discover
import main


ROOT = Path(__file__).resolve().parents[1]


def good_face(pose=None):
    return SimpleNamespace(
        bbox=np.array([60.0, 40.0, 260.0, 300.0], dtype=np.float32),
        pose=np.array([0.0, 0.0, 0.0] if pose is None else pose, dtype=np.float32),
        kps=np.array([[110, 120], [190, 120], [150, 150], [120, 210], [180, 210]],
                     dtype=np.float32),
    )


def textured_frame(seed=0, blur=0.0):
    rng = np.random.default_rng(seed)
    frame = rng.integers(40, 220, (360, 360, 3), dtype=np.uint8)
    if blur > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    return frame


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.position = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return len(self.frames)
        return 0

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.position = int(value)
            return True
        return False

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame

    def release(self):
        pass


class FakeAnalyzer:
    def __init__(self, face_factory):
        self.face_factory = face_factory

    def get(self, frame):
        return self.face_factory(frame)


class QualityMetricTests(unittest.TestCase):
    def test_face_width_yaw_and_size_gates(self):
        self.assertEqual(discover.face_width(good_face()), 200.0)
        self.assertAlmostEqual(discover.estimate_yaw_degrees(good_face()), 0.0, places=5)
        self.assertAlmostEqual(
            discover.estimate_yaw_degrees(good_face(pose=(5.0, -41.5, 2.0))), 41.5, places=5)
        self.assertTrue(discover.is_extreme_yaw(good_face(pose=(0.0, 33.0, 0.0))))
        self.assertFalse(discover.is_extreme_yaw(good_face(pose=(0.0, 32.0, 0.0))))
        tiny = SimpleNamespace(bbox=np.array([0.0, 0.0, 109.0, 200.0], dtype=np.float32))
        self.assertTrue(discover.is_tiny_face(tiny))
        wide = SimpleNamespace(bbox=np.array([0.0, 0.0, 110.0, 200.0], dtype=np.float32))
        self.assertFalse(discover.is_tiny_face(wide))

    def test_kps_fallback_yaw_degrees(self):
        face = good_face()
        face.pose = None
        face.kps[2, 0] = 150.0 + 40.0  # nose displaced half an eye-span to the right
        self.assertAlmostEqual(discover.estimate_yaw_degrees(face), 90.0, places=4)

    def test_motion_blur_detected_on_smeared_face_crop(self):
        sharp = textured_frame(1)
        blurred = textured_frame(1, blur=6.0)
        face = good_face()
        self.assertFalse(discover.is_motion_blurred(sharp, face))
        self.assertTrue(discover.is_motion_blurred(blurred, face))
        accepted, reason, metrics = discover.assess_face_quality(blurred, face)
        self.assertFalse(accepted)
        self.assertEqual(reason, "motion_blur")
        self.assertIsNotNone(metrics["laplacian"])

    def test_occlusion_gate_rejects_hand_or_hair_covering_face(self):
        frame = textured_frame(2)
        face = good_face()
        accepted, reason, _ = discover.assess_face_quality(
            frame, face, occlusion_ratio=0.08)
        self.assertFalse(accepted)
        self.assertEqual(reason, "occlusion")
        accepted, reason, _ = discover.assess_face_quality(
            frame, face, occlusion_ratio=0.02)
        self.assertTrue(accepted)
        self.assertIsNone(reason)

    def test_summarise_quality_uses_35_percent_accepted_ratio(self):
        ratio, dominant = discover.summarise_quality(
            [(True, None)] * 7 + [(False, "extreme_yaw")] * 3)
        self.assertAlmostEqual(ratio, 0.7)
        self.assertEqual(dominant, "extreme_yaw")
        self.assertEqual(discover.summarise_quality([]), (0.0, "no_face"))

    def test_rejection_messages_are_classified_and_permanent(self):
        for reason, text in (
            ("extreme_yaw", "extreme head yaw"),
            ("tiny_face", "tiny distant face"),
            ("motion_blur", "heavy motion blur"),
            ("occlusion", "hand/hair face occlusion"),
        ):
            message = discover.source_rejection_message(reason)
            self.assertIn(text, message)
            self.assertTrue(discover.is_source_quality_rejection(message))
            self.assertEqual(discover.classify_rejection_reason(message), reason)
            error = main.PipelineError(message)
            self.assertTrue(main._is_permanent_content_rejection(error))
            history = {}
            main._record_swap_skip(
                history, {"id": f"reel-{reason}", "raw": {"url": "https://example.com/r"}}, error)
            self.assertEqual(history["skipped"][-1]["reason"], f"source_quality_{reason}")
        # Service errors stay retryable and are not written as skipped.
        history = {}
        main._record_swap_skip(history, {"id": "reel-service"}, RuntimeError("HTTP 503"))
        self.assertEqual(history, {})


class VideoQualityGateTests(unittest.TestCase):
    def test_sample_indices_cover_clip_evenly(self):
        self.assertEqual(discover._sample_indices(0), None)
        indices = discover._sample_indices(100, 5)
        self.assertEqual(indices, [0, 25, 50, 74, 99])

    def test_accepted_reel_passes_gate(self):
        frames = [textured_frame(3) for _ in range(20)]
        analyzer = FakeAnalyzer(lambda frame: [good_face()])
        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", analyzer, sample_count=18)
        self.assertTrue(verdict["accepted"])
        self.assertEqual(verdict["accepted_ratio"], 1.0)
        self.assertIsNone(verdict["reason"])
        self.assertEqual(verdict["sampled_frames"], 18)

    def test_extreme_yaw_reel_is_rejected_before_render(self):
        frames = [textured_frame(4) for _ in range(20)]
        analyzer = FakeAnalyzer(lambda frame: [good_face(pose=(0.0, 55.0, 0.0))])
        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", analyzer, sample_count=18)
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["reason"], "extreme_yaw")
        self.assertIn("extreme head yaw", verdict["message"])
        self.assertIn("Refusing to render", verdict["message"])

    def test_occlusion_and_tiny_face_reels_are_rejected(self):
        frames = [textured_frame(5) for _ in range(20)]
        tiny = SimpleNamespace(
            bbox=np.array([60.0, 40.0, 140.0, 240.0], dtype=np.float32),
            pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            kps=good_face().kps)
        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", FakeAnalyzer(lambda frame: [tiny]))
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["reason"], "tiny_face")

        analyzer = FakeAnalyzer(lambda frame: [good_face()])
        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", analyzer, occlusion_fn=lambda frame, face: 0.25)
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["reason"], "occlusion")

    def test_mixed_quality_frames_follow_accepted_ratio_threshold(self):
        frames = [textured_frame(6) for _ in range(20)]
        call_count = {"n": 0}

        def faces_for(frame):
            index = call_count["n"]
            call_count["n"] += 1
            return [good_face(pose=(0.0, 60.0, 0.0)) if index >= 13 else good_face()]

        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", FakeAnalyzer(faces_for), sample_count=18)
        # 13 accepted / 18 sampled = 72% >= 35% -> accepted, with bad frames logged.
        self.assertTrue(verdict["accepted"])
        self.assertGreaterEqual(verdict["accepted_ratio"], discover.MIN_QUALITY_FRAME_RATIO)

    def test_no_face_frames_are_rejected(self):
        frames = [textured_frame(7) for _ in range(20)]
        with patch("cv2.VideoCapture", return_value=FakeCapture(frames)):
            verdict = discover.assess_video_quality(
                "ignored.mp4", FakeAnalyzer(lambda frame: []))
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["reason"], "no_face")


class QualityGateWiringTests(unittest.TestCase):
    @staticmethod
    def _load_server_function(name, namespace):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        node = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == name)
        scope = dict(namespace)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), scope)
        return scope[name]

    def test_server_gate_runs_before_render_and_rejects_bad_reels(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("def _enforce_source_quality_gate(source, analysis):", source)
        self.assertIn("discover.assess_video_quality(", source)
        swap_body = source[source.index("def swap_video("):source.index("def _run_swap_files(")]
        idx_gate = swap_body.index("_enforce_source_quality_gate(source, analysis)")
        idx_loop = swap_body.index("while True:")
        self.assertLess(idx_gate, idx_loop)
        self.assertIn("allow_references=allow_references", swap_body)
        self.assertIn("FACE_REFERENCE_AVERAGING", swap_body)

        fake_discover = SimpleNamespace(
            QUALITY_SAMPLE_FRAMES=18,
            assess_video_quality=lambda *args, **kwargs: {
                "accepted": False,
                "reason": "extreme_yaw",
                "message": discover.source_rejection_message("extreme_yaw"),
            },
            source_rejection_message=discover.source_rejection_message,
        )
        gate = self._load_server_function(
            "_enforce_source_quality_gate",
            {"discover": fake_discover,
             "_source_face_occlusion_ratio": lambda frame, face: 0.0})
        with self.assertRaises(ValueError) as caught:
            gate("source.mp4", object())
        self.assertIn("extreme head yaw", str(caught.exception))

        accepted_discover = SimpleNamespace(
            QUALITY_SAMPLE_FRAMES=18,
            assess_video_quality=lambda *args, **kwargs: {
                "accepted": True, "reason": None, "message": ""},
            source_rejection_message=discover.source_rejection_message,
        )
        gate = self._load_server_function(
            "_enforce_source_quality_gate",
            {"discover": accepted_discover,
             "_source_face_occlusion_ratio": lambda frame, face: 0.0})
        verdict = gate("source.mp4", object())
        self.assertTrue(verdict["accepted"])

    def test_pre_render_gate_wired_in_main_swap_face(self):
        source = (ROOT / "main.py").read_text(encoding="utf-8")
        swap_body = source[source.index("def swap_face("):
                           source.index("def ", source.index("def swap_face(") + 1)]
        self.assertIn("quality = _source_reel_quality_gate(source_video)", swap_body)
        self.assertIn("discover.source_rejection_message(reason)", swap_body)
        self.assertIn("def _source_reel_quality_gate(source: Path | str)", source)
        self.assertIn("discover.assess_video_quality(", source)
        self.assertIn("discover.is_source_quality_rejection(message)", source)
        self.assertIn("import discover", source)


if __name__ == "__main__":
    unittest.main()

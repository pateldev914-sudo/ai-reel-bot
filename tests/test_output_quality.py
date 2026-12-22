import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2


ROOT = Path(__file__).resolve().parents[1]


class OutputQualityTests(unittest.TestCase):
    def test_local_worker_keeps_native_vertical_hd_and_uses_high_quality_encode(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"MAX_LONG_EDGE\s*=.*1920")
        self.assertIn("'-preset', 'medium'", source)
        self.assertIn("'-crf', '18'", source)
        self.assertIn("'-pix_fmt', 'yuv420p'", source)
        self.assertIn("'-c:a', 'aac', '-b:a', '192k'", source)

    def test_short_black_leading_fade_is_trimmed_and_long_black_opening_is_kept(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_leading_black_trim_frames")
        class Capture:
            def __init__(self, frames):
                self.frames, self.position, self.seek = frames, 0, None
            def read(self):
                if self.position >= len(self.frames):
                    return False, None
                frame = self.frames[self.position]
                self.position += 1
                return True, frame
            def set(self, prop, value):
                self.position, self.seek = int(value), int(value)
                return True
        namespace = {"cv2": cv2, "np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), namespace)
        black = np.zeros((20, 20, 3), dtype=np.uint8)
        visible = np.full((20, 20, 3), 80, dtype=np.uint8)
        cap = Capture([black, black, black, visible, visible])
        self.assertEqual(namespace["_leading_black_trim_frames"](cap, 30), 3)
        self.assertEqual(cap.position, 3)
        long_black = Capture([black] * 20 + [visible])
        self.assertEqual(namespace["_leading_black_trim_frames"](long_black, 30), 0)
        self.assertEqual(long_black.position, 0)

    def test_crispness_polish_preserves_native_hd_shape_and_audio_offset(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_polish_frame")
        namespace = {"cv2": cv2, "np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), namespace)
        frame = np.full((1920, 1080, 3), (50, 120, 200), dtype=np.uint8)
        polished = namespace["_polish_frame"](frame)
        self.assertEqual(polished.shape, (1920, 1080, 3))
        self.assertTrue(np.isfinite(polished).all())
        self.assertIn("audio_offset = trim_frames / fps", source)
        self.assertIn("'-ss', f'{audio_offset:.6f}'", source)
        self.assertIn("'-ac', '2'", source)
        self.assertIn("'-af', 'aresample=async=1:first_pts=0'", source)

    def test_workflow_is_dispatch_only_with_no_native_schedule(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        triggers = workflow.split("permissions:", 1)[0]
        self.assertIn("workflow_dispatch:", triggers)
        self.assertNotRegex(triggers, r"(?m)^\s*schedule:")
        self.assertNotRegex(workflow, r"github\.event_name\s*==\s*'schedule'")

    def test_face_detection_and_temporal_smoothing_are_enabled(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("det_size=(640, 640)", source)
        self.assertIn("def _smooth_face_keypoints(", source)
        self.assertIn("face.kps = alpha * old_points + (1.0 - alpha) * keypoints", source)
        self.assertIn("_smooth_face_keypoints(target_face, previous_tracks, used_tracks)", source)
        self.assertIn("_restore_face(swapped_frame, target_face, restorer)", source)
        self.assertIn("_protect_face_blend(frame, matched, target_face)", source)

    def test_temporal_keypoint_smoothing_uses_ema_for_a_nearby_tracked_face(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_face_iou", "_smooth_face_keypoints"}]
        namespace = {"np": np}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), namespace)
        old_box = np.array([0, 0, 100, 100], dtype=np.float32)
        old_points = np.full((5, 2), 10.0, dtype=np.float32)
        face = SimpleNamespace(bbox=np.array([2, 0, 102, 100], dtype=np.float32),
                               kps=np.full((5, 2), 14.0, dtype=np.float32))
        track = namespace["_smooth_face_keypoints"](face, [{"bbox": old_box, "kps": old_points}])
        self.assertTrue(np.allclose(face.kps, 13.0))
        self.assertTrue(np.array_equal(track["kps"], face.kps))

    def test_fast_motion_bypasses_ema(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_face_iou", "_smooth_face_keypoints"}]
        namespace = {"np": np}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), namespace)
        face = SimpleNamespace(bbox=np.array([20, 0, 120, 100], dtype=np.float32),
                               kps=np.full((5, 2), 30.0, dtype=np.float32))
        namespace["_smooth_face_keypoints"](face, [{"bbox": np.array([0, 0, 100, 100]),
                                                  "kps": np.zeros((5, 2))}])
        self.assertTrue(np.allclose(face.kps, 30.0))

    def blend_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {"_face_contour_mask", "_protect_face_blend"}]
        namespace = {"np": np, "cv2": cv2,
                     "FFHQ_512": np.array([[.3769,.4686],[.6229,.4691],[.5012,.6133],
                                           [.3931,.7254],[.6115,.7249]], dtype=np.float32)*512}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def test_dense_contour_follows_landmarks_and_five_point_fallback(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        points = np.stack([40+15*np.cos(angles), 40+24*np.sin(angles)], axis=1).astype(np.float32)
        face = SimpleNamespace(landmark_2d_106=points, kps=np.zeros((5, 2)))
        mask = helpers["_face_contour_mask"](face, (80, 80, 3))
        self.assertGreater(mask[40, 40], 0)
        self.assertEqual(mask[40, 60], 0)
        face.landmark_2d_106 = None
        face.kps = helpers["FFHQ_512"] / 8
        self.assertGreater(cv2.countNonZero(helpers["_face_contour_mask"](face, (80, 80, 3))), 0)

    def test_foreground_non_skin_edge_is_protected(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        face = SimpleNamespace(landmark_2d_106=np.stack([40+25*np.cos(angles), 40+28*np.sin(angles)], axis=1),
                               kps=np.array([[30,30],[50,30],[40,40],[33,52],[47,52]]))
        original = np.full((80,80,3), (100,140,180), dtype=np.uint8)
        original[35:45, 15:65] = (20,20,20)
        swapped = np.full_like(original, (110,150,190))
        result = helpers["_protect_face_blend"](original, swapped, face)
        self.assertTrue(np.allclose(result[40,40], original[40,40], atol=2))

    def test_clone_and_border_fallback_do_not_throw(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        original = np.full((80,80,3), (100,140,180), dtype=np.uint8)
        swapped = np.full_like(original, (110,150,190))
        for center in (40, 2):
            face = SimpleNamespace(landmark_2d_106=np.stack([center+20*np.cos(angles), 40+25*np.sin(angles)], axis=1),
                                   kps=np.array([[center-8,30],[center+8,30],[center,40],[center-5,52],[center+5,52]]))
            self.assertEqual(helpers["_protect_face_blend"](original, swapped, face).shape, original.shape)
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("cv2.seamlessClone(patch, target, contour", source)

    def test_restoration_model_is_pinned_cached_and_used(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("MODELS / 'GFPGANv1.4.onnx'", source)
        self.assertRegex(source, r"RESTORE_SHA = '[0-9a-f]{64}'")
        self.assertIn("digest(RESTORE_FILE) != RESTORE_SHA", source)
        self.assertIn("ort.InferenceSession(str(RESTORE_FILE)", source)
        self.assertIn("cv2.warpAffine(frame, matrix, (512, 512)", source)


if __name__ == "__main__":
    unittest.main()

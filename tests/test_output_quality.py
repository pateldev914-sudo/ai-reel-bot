import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class OutputQualityTests(unittest.TestCase):
    def test_local_worker_keeps_native_vertical_hd_and_uses_high_quality_encode(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"MAX_LONG_EDGE\s*=.*1920")
        self.assertIn("'-preset', 'medium'", source)
        self.assertIn("'-crf', '18'", source)
        self.assertIn("'-pix_fmt', 'yuv420p'", source)
        self.assertIn("'-c:a', 'aac', '-b:a', '192k'", source)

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

    def test_restoration_model_is_pinned_cached_and_used(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("MODELS / 'GFPGANv1.4.onnx'", source)
        self.assertRegex(source, r"RESTORE_SHA = '[0-9a-f]{64}'")
        self.assertIn("digest(RESTORE_FILE) != RESTORE_SHA", source)
        self.assertIn("ort.InferenceSession(str(RESTORE_FILE)", source)
        self.assertIn("cv2.warpAffine(frame, matrix, (512, 512)", source)


if __name__ == "__main__":
    unittest.main()

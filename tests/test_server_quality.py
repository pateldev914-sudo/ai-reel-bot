import unittest

from swap_quality import INSUFFICIENT_FACE_MESSAGE, require_face_swap_coverage


class FaceSwapCoverageTests(unittest.TestCase):
    def test_rejects_fewer_than_twenty_percent_swapped_frames(self):
        with self.assertRaisesRegex(ValueError, INSUFFICIENT_FACE_MESSAGE):
            require_face_swap_coverage(total_frames=100, swapped_frames=19)

    def test_rejects_zero_swapped_frames(self):
        with self.assertRaisesRegex(ValueError, INSUFFICIENT_FACE_MESSAGE):
            require_face_swap_coverage(total_frames=0, swapped_frames=0)

    def test_accepts_exactly_twenty_percent(self):
        self.assertEqual(require_face_swap_coverage(total_frames=100, swapped_frames=20), 0.2)


if __name__ == "__main__":
    unittest.main()

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class OutputQualityTests(unittest.TestCase):
    def test_local_worker_keeps_native_vertical_hd_and_uses_high_quality_encode(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"MAX_LONG_EDGE\s*=.*1920")
        self.assertIn("'-preset', 'medium'", source)
        self.assertIn("'-crf', '18'", source)
        self.assertIn("'-pix_fmt', 'yuv420p'", source)
        self.assertIn("'-c:a', 'aac', '-b:a', '192k'", source)

    def test_scheduled_runs_start_twenty_minutes_before_target_ist(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        crons = re.findall(r'^\s*- cron:\s*["\']([^"\']+)', workflow, flags=re.MULTILINE)
        self.assertEqual(crons[:2], ["40 2 * * *", "40 14 * * *"])


if __name__ == "__main__":
    unittest.main()

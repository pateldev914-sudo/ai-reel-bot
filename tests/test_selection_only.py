import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


ITEM = {
    "shortCode": "sel-001",
    "type": "Video",
    "videoUrl": "https://media.example.test/source.mp4?sig=secret",
    "videoDuration": 12.0,
    "caption": "Test caption",
    "videoPlayCount": 10,
}


def make_config() -> main.Config:
    return main.Config(
        "test-token", "apify~instagram-scraper", "hashtag", ("ootd",), 5,
        "local", "", "", "", "",
        "https://media.example.test/face.jpg", "123", "test-token", "v27.0",
    )


class SelectionOnlyTests(unittest.TestCase):
    def test_selects_without_swap_or_publishing_and_keeps_history(self):
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            original = json.dumps({"version": 1, "posted": []})
            history_path.write_text(original, encoding="utf-8")
            with (
                patch.object(main, "fetch_trending_reels", return_value=[ITEM]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "swap_face") as swap,
                patch.object(main, "create_ig_reel_container") as container,
                patch.object(main, "publish_ig_reel") as publish,
            ):
                result = main.selection_only(make_config(), history_path)
            self.assertEqual(
                result,
                {"id": "sel-001", "duration": 12.0,
                 "domain": "media.example.test", "reachable": True},
            )
            swap.assert_not_called()
            container.assert_not_called()
            publish.assert_not_called()
            self.assertEqual(history_path.read_text(encoding="utf-8"), original)

    def test_duplicate_in_history_is_rejected_without_publishing(self):
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(
                json.dumps({"version": 1, "posted": [{"source_id": "sel-001"}]}),
                encoding="utf-8",
            )
            with (
                patch.object(main, "fetch_trending_reels", return_value=[ITEM]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "publish_ig_reel") as publish,
                self.assertRaises(main.PipelineError),
            ):
                main.selection_only(make_config(), history_path)
            publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()

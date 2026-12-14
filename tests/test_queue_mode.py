import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


def queue_config():
    return main.Config(
        "", "apify~instagram-scraper", "reel", (), 5, "local", "", "", "", "",
        "", "ig-user", "ig-token", "v21.0",
        reel_usernames=main.DEFAULT_REEL_USERNAMES,
    )


class QueueModeTests(unittest.TestCase):
    def test_ready_queue_assets_filters_mp4_and_sorts_oldest_first(self):
        response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: {"assets": [
                {"id": 2, "name": "newer.mp4", "created_at": "2026-02-02", "browser_download_url": "https://github.com/download/newer.mp4"},
                {"id": 3, "name": "notes.txt", "created_at": "2026-01-01", "browser_download_url": "https://github.com/download/notes.txt"},
                {"id": 1, "name": "older.mp4", "created_at": "2026-01-01", "browser_download_url": "https://github.com/download/older.mp4"},
            ]},
        })()
        with patch.object(main.requests, "get", return_value=response) as get:
            assets = main._ready_queue_assets("gh-token")
        self.assertEqual([asset["name"] for asset in assets], ["older.mp4", "newer.mp4"])
        self.assertIn("/releases/tags/ready-queue", get.call_args.args[0])

    def test_queue_publish_records_history_and_deletes_asset(self):
        asset = {
            "id": 42,
            "name": "source-123.mp4",
            "browser_download_url": "https://github.com/download/source-123.mp4",
            "label": "An owned reel #reels",
        }
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "_ready_queue_assets", return_value=[asset]),
                patch.object(main, "create_ig_reel_container", return_value="container") as create,
                patch.object(main, "wait_for_ig_container") as wait,
                patch.object(main, "publish_ig_reel", return_value="ig-media-id") as publish,
                patch.object(main, "_delete_release_asset") as delete,
                patch.dict(os.environ, {"GITHUB_TOKEN": "gh-test"}),
            ):
                self.assertEqual(main.run_queue_pipeline(queue_config(), history_path), "ig-media-id")

            create.assert_called_once_with(queue_config(), asset["browser_download_url"], "An owned reel #reels")
            wait.assert_called_once_with(queue_config(), "container")
            publish.assert_called_once_with(queue_config(), "container")
            delete.assert_called_once_with("gh-test", 42)
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["posted"][0]["source_id"], "source-123")
            self.assertEqual(history["posted"][0]["instagram_media_id"], "ig-media-id")
            self.assertEqual(history["posted"][0]["queue_asset_id"], "42")

    def test_empty_queue_exits_cleanly_without_instagram_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "_ready_queue_assets", return_value=[]),
                patch.object(main, "create_ig_reel_container") as create,
                patch.dict(os.environ, {"GITHUB_TOKEN": "gh-test"}),
                self.assertLogs(main.log, level="INFO") as captured,
            ):
                result = main.run_queue_pipeline(queue_config(), Path(temp) / "history.json")
        self.assertEqual(result, "queue-empty")
        create.assert_not_called()
        self.assertTrue(any("Queue empty: run colab_batch_generator.ipynb" in line for line in captured.output))

    def test_colab_notebook_is_valid_nbformat_json(self):
        notebook = json.loads((main.BASE_DIR / "colab_batch_generator.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["nbformat_minor"], 5)
        self.assertEqual(len(notebook["cells"]), 5)
        self.assertTrue(all(isinstance(cell.get("source"), list) for cell in notebook["cells"]))
        text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        self.assertIn("GITHUB_TOKEN = getpass(", text)
        self.assertIn("ready-queue", text)


if __name__ == "__main__":
    unittest.main()

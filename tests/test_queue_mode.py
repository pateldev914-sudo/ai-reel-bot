import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


def queue_config():
    return main.Config(
        "local", "", "", "", "", "",
        "ig-user", "ig-token", "v21.0",
        reel_usernames=main.DEFAULT_REEL_USERNAMES,
    )


class QueueModeTests(unittest.TestCase):
    def test_eighth_to_second_ratio_uses_posts_five_and_ten_for_collabs(self):
        slots = [main.is_collab_post(post_number - 1) for post_number in range(1, 11)]
        self.assertEqual(slots, [False, False, False, False, True, False, False, False, False, True])

    def test_queue_selector_prioritizes_collab_assets_only_on_collab_slots(self):
        assets = [
            {"id": 1, "name": "viral-one.mp4"},
            {"id": 2, "name": "collab_brand.mp4"},
        ]
        self.assertEqual(main._select_ready_queue_asset(assets, {"posted": [], "published_count": 4}), assets[1])
        self.assertEqual(main._select_ready_queue_asset(assets, {"posted": [], "published_count": 0}), assets[0])
        self.assertEqual(main._select_ready_queue_asset([assets[0]], {"posted": [], "published_count": 4}), assets[0])

    def test_seo_caption_matches_vibe_discloses_virtual_creator_and_limits_hashtags(self):
        caption = main.build_seo_caption(True, "@brand festive saree styling", 5)
        lines = caption.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("festive", lines[0].casefold())
        self.assertTrue(any(term in lines[0].casefold() for term in ("saree", "festive", "ethnic")))
        self.assertIn("AI virtual creator styling showcase", lines[1])
        self.assertNotIn("@", caption)
        hashtags = [word for word in lines[-1].split() if word.startswith("#")]
        self.assertGreaterEqual(len(hashtags), 3)
        self.assertLessEqual(len(hashtags), 5)
        self.assertIn("#OOTDIndia", hashtags)
        self.assertNotIn("#VirtualCreator", hashtags)
        viral = main.build_seo_caption(False, "streetwear denim", 1)
        self.assertIn("streetwear", viral.casefold())
        self.assertNotIn("AI virtual creator styling showcase", viral)
        self.assertIn("#DenimStyle", viral)

    def test_reel_container_requests_feed_sharing_and_thumbnail_offset(self):
        response = type("Response", (), {"status_code": 200, "json": lambda self: {"id": "container-1"}})()
        with patch.dict(os.environ, {"IG_TOKEN_MODE": "facebook"}), patch.object(main.requests, "post", return_value=response) as post:
            result = main.create_ig_reel_container(
                queue_config(), "https://cdn.example.test/video.mp4", "caption"
            )
        self.assertEqual(result, "container-1")
        self.assertEqual(post.call_args.kwargs["data"]["share_to_feed"], "true")
        self.assertEqual(post.call_args.kwargs["data"]["thumb_offset"], "1500")

    def test_instagram_post_retries_explicit_transient_response(self):
        class Response:
            def __init__(self, status, media_id):
                self.status_code, self.media_id = status, media_id
            def json(self):
                return {"id": self.media_id}
        with patch.dict(os.environ, {"IG_TOKEN_MODE": "facebook"}), \
             patch.object(main.time, "sleep"), \
             patch.object(main.requests, "post", side_effect=[
                 Response(503, ""), Response(200, "container-ok")
             ]) as post:
            result = main.create_ig_reel_container(
                queue_config(), "https://cdn.example.test/video.mp4", "caption"
            )
        self.assertEqual(result, "container-ok")
        self.assertEqual(post.call_count, 2)

    def test_container_creation_retries_transient_network_failure(self):
        class Response:
            status_code = 200
            def json(self):
                return {"id": "container-after-retry"}
        with patch.object(main.time, "sleep") as sleep, \
             patch.object(main.requests, "post", side_effect=[
                 main.requests.ConnectionError("connection reset"), Response()
             ]) as post:
            result = main.create_ig_reel_container(
                queue_config(), "https://cdn.example.test/video.mp4", "caption"
            )
        self.assertEqual(result, "container-after-retry")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(3)

    def test_publish_retries_when_instagram_reports_media_not_ready(self):
        class Response:
            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload
            def json(self):
                return self.payload
        ready_later = Response(400, {"error": {"code": 100, "message": "Media is not ready to publish"}})
        published = Response(200, {"id": "published-id"})
        with patch.object(main.time, "sleep") as sleep, \
             patch.object(main.requests, "post", side_effect=[ready_later, published]) as post:
            result = main.publish_ig_reel(queue_config(), "container")
        self.assertEqual(result, "published-id")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(sleep.call_args.args[0], 10)

    def test_publish_handles_media_not_ready_error_code_once_per_retry(self):
        class Response:
            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload
            def json(self):
                return self.payload
        not_ready = Response(400, {"error": {"code": 9007, "message": "Media not ready"}})
        published = Response(200, {"id": "published-after-code-9007"})
        with patch.object(main.time, "sleep") as sleep, \
             patch.object(main.requests, "post", side_effect=[not_ready, published]) as post:
            result = main.publish_ig_reel(queue_config(), "container")
        self.assertEqual(result, "published-after-code-9007")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(10)

    def test_container_wait_continues_after_transient_status_poll_failure(self):
        with patch.object(main, "_fetch_container_status", side_effect=[
                 (None, "HTTP 503"), ({"status_code": "FINISHED"}, "")
             ]) as status, \
             patch.object(main.time, "sleep") as sleep, \
             patch.object(main.time, "monotonic", return_value=0.0):
            main.wait_for_ig_container(queue_config(), "container")
        self.assertEqual(status.call_count, 2)
        sleep.assert_called_once_with(10)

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
            "name": "collab_source-123.mp4",
            "browser_download_url": "https://github.com/download/collab_source-123.mp4",
            "label": "An owned reel #reels",
        }
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(json.dumps({
                "version": 1,
                "posted": [{"source_id": f"prior-{index}"} for index in range(1, 5)],
                "skipped": [],
                "published_count": 4,
            }), encoding="utf-8")
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "_ready_queue_assets", return_value=[
                    {"id": 41, "name": "viral-next.mp4", "browser_download_url": "https://github.com/download/viral-next.mp4"},
                    asset,
                ]),
                patch.object(main, "create_ig_reel_container", return_value="container") as create,
                patch.object(main, "wait_for_ig_container") as wait,
                patch.object(main, "publish_ig_reel", return_value="ig-media-id") as publish,
                patch.object(main, "_delete_release_asset") as delete,
                patch.dict(os.environ, {"GITHUB_TOKEN": "gh-test", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
            ):
                self.assertEqual(main.run_queue_pipeline(queue_config(), history_path), "ig-media-id")

            create.assert_called_once()
            self.assertEqual(create.call_args.args[1], asset["browser_download_url"])
            self.assertIn("AI virtual creator styling showcase", create.call_args.args[2])
            wait.assert_called_once_with(queue_config(), "container")
            publish.assert_called_once_with(queue_config(), "container")
            delete.assert_called_once_with("gh-test", 42)
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["posted"][-1]["source_id"], "source-123")
            self.assertEqual(history["posted"][-1]["instagram_media_id"], "ig-media-id")
            self.assertEqual(history["posted"][-1]["queue_asset_id"], "42")
            self.assertEqual(history["published_count"], 5)
            self.assertEqual(history["posted"][-1]["content_mode"], "brand_collab")
            caption_history_file = Path(temp) / "caption_history.json"
            self.assertTrue(caption_history_file.is_file())
            caption_history = json.loads(caption_history_file.read_text(encoding="utf-8"))
            self.assertEqual(len(caption_history["entries"]), 1)
            self.assertEqual(caption_history["entries"][0]["caption"], create.call_args.args[2])
            self.assertEqual(caption_history["entries"][0]["reel_id"], "source-123")
            self.assertNotIn("@", create.call_args.args[2])

    def test_empty_queue_falls_back_to_live_generation_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "_ready_queue_assets", return_value=[]),
                patch.object(main.Config, "from_env", return_value=queue_config()) as from_env,
                patch.object(main, "run_pipeline", return_value="published-id") as run_pipeline,
                patch.dict(os.environ, {"GITHUB_TOKEN": "gh-test", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
                self.assertLogs(main.log, level="INFO") as captured,
            ):
                result = main.run_queue_pipeline(queue_config(), Path(temp) / "history.json")
        self.assertEqual(result, "published-id")
        from_env.assert_called_once_with(live=True)
        run_pipeline.assert_called_once_with(queue_config(), Path(temp) / "history.json")
        self.assertTrue(any("falling back to automatic Reel discovery" in line for line in captured.output))

    def test_queued_asset_takes_precedence_over_automatic_generation(self):
        asset = {
            "id": 42, "name": "owned.mp4",
            "browser_download_url": "https://github.com/download/owned.mp4", "label": "Owned clip",
        }
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "_ready_queue_assets", return_value=[asset]),
                patch.object(main.Config, "from_env") as from_env,
                patch.object(main, "run_pipeline") as run_pipeline,
                patch.object(main, "create_ig_reel_container", return_value="container"),
                patch.object(main, "wait_for_ig_container"),
                patch.object(main, "publish_ig_reel", return_value="ig-id"),
                patch.object(main, "_delete_release_asset"),
                patch.dict(os.environ, {"GITHUB_TOKEN": "gh-test", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
            ):
                result = main.run_queue_pipeline(queue_config(), Path(temp) / "history.json")
        self.assertEqual(result, "ig-id")
        from_env.assert_not_called()
        run_pipeline.assert_not_called()

    def test_scheduled_window_guard_runs_before_queue_selection(self):
        from datetime import datetime, timedelta, timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        today = datetime.now(timezone.utc).astimezone(ist).date()
        posted_at = datetime(today.year, today.month, today.day, 8, 30, tzinfo=ist).isoformat()
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(json.dumps({
                "posted": [{"source_id": "morning", "instagram_media_id": "media-9",
                            "posted_at": posted_at}],
                "skipped": [],
            }), encoding="utf-8")
            original = history_path.read_text(encoding="utf-8")
            with patch.dict(os.environ, {"DAILY_IST_SLOT": "morning", "ACCOUNT_ID": "account_1"}), \
                 patch.object(main, "_validate_instagram_token_at_start"), \
                 patch.object(main, "_ready_queue_assets") as ready, \
                 patch.object(main, "run_pipeline") as pipeline, \
                 self.assertLogs(main.log, level="INFO") as logs:
                result = main.run_queue_pipeline(queue_config(), history_path)
            self.assertEqual(result, "media-9")
            ready.assert_not_called()
            pipeline.assert_not_called()
            self.assertEqual(history_path.read_text(encoding="utf-8"), original)
            self.assertTrue(any("skipping this scheduled window" in line for line in logs.output))

    def test_colab_notebook_is_valid_nbformat_json(self):
        notebook = json.loads((main.BASE_DIR / "colab_batch_generator.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["nbformat_minor"], 5)
        self.assertEqual(len(notebook["cells"]), 5)
        self.assertTrue(all(isinstance(cell.get("source"), list) for cell in notebook["cells"]))
        text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        self.assertIn("GITHUB_TOKEN = getpass(", text)
        self.assertIn("ready-queue", text)
        self.assertIn("collab_", text)
        self.assertIn("own or have permission to publish", text)
        self.assertIn("AI-generated", text)
        workflow = (main.BASE_DIR / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        trigger_block = workflow.split("permissions:", 1)[0]
        self.assertIn("workflow_dispatch:", trigger_block)
        self.assertIn("schedule:", trigger_block)
        self.assertIn('cron: "40 2 * * *"', trigger_block)
        self.assertIn('cron: "40 14 * * *"', trigger_block)


if __name__ == "__main__":
    unittest.main()

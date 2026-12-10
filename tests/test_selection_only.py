import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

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


class ApifyInputTests(unittest.TestCase):
    def test_reel_mode_uses_hashtag_search(self):
        payload = main.apify_input(dataclasses.replace(make_config(), search_mode="reel"))
        self.assertEqual(payload["searchType"], "hashtag")
        self.assertEqual(payload["resultsType"], "reels")
        self.assertNotIn("directUrls", payload)

    def test_hashtag_mode_uses_reel_search(self):
        payload = main.apify_input(make_config())
        self.assertEqual(payload["search"], "ootd")
        self.assertEqual(payload["searchType"], "hashtag")
        self.assertEqual(payload["resultsType"], "reels")
        self.assertNotIn("directUrls", payload)

    def test_feed_payloads_include_fallback_method(self):
        primary, fallback = main._feed_payloads(make_config())
        self.assertEqual(primary["resultsType"], "reels")
        self.assertEqual(primary["searchType"], "hashtag")
        self.assertIn("directUrls", fallback)
        self.assertEqual(fallback["resultsType"], "reels")

    def test_result_limit_is_not_capped_below_configured_value(self):
        config = dataclasses.replace(make_config(), result_limit=20)
        primary, fallback = main._feed_payloads(config)
        self.assertEqual(primary["resultsLimit"], 20)
        self.assertEqual(primary["searchLimit"], 20)
        self.assertEqual(fallback["resultsLimit"], 20)

    def test_direct_lookup_is_details_mode(self):
        payload = main.apify_input(make_config(), direct_urls=["https://www.instagram.com/reel/x/"])
        self.assertEqual(payload["resultsType"], "details")
        self.assertEqual(payload["resultsLimit"], 1)


class ApifyRetryTests(unittest.TestCase):
    def test_transient_http_408_is_retried(self):
        class Response:
            def __init__(self, status_code, data):
                self.status_code = status_code
                self._data = data

            def json(self):
                return self._data

        config = make_config()
        payload = main.apify_input(config)
        responses = [
            Response(408, {"type": "run-timeout-exceeded", "message": "Actor timed out"}),
            Response(200, [ITEM]),
        ]
        with (
            patch.object(main.requests, "post", side_effect=responses),
            patch.object(main.time, "sleep") as sleep,
        ):
            result = main._run_apify(config, payload)

        self.assertEqual(result, [ITEM])
        sleep.assert_called_once()

    def test_feed_fallback_is_used_after_primary_transient_error(self):
        config = make_config()
        with patch.object(
            main,
            "_run_apify",
            side_effect=[
                main.PipelineError("Apify HTTP 408: run-timeout-exceeded"),
                [ITEM],
            ],
        ):
            result = main.fetch_trending_reels(config)

        self.assertEqual(result, [ITEM])


if __name__ == "__main__":
    unittest.main()

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


def config():
    return main.Config(
        "apify-test", "apify~instagram-scraper", "reel", (), 5,
        "custom", "swap-key", "https://swap.example.test", "", "",
        "https://face.example.test/image.jpg", "ig-user", "ig-token", "v21.0",
        reel_usernames=main.DEFAULT_REEL_USERNAMES,
    )


def reel(code, plays, caption):
    return {
        "shortCode": code,
        "ownerUsername": main.DEFAULT_REEL_USERNAMES[0],
        "type": "Video",
        "url": f"https://www.instagram.com/reel/{code}/",
        "videoUrl": f"https://media.example.test/{code}.mp4",
        "videoDuration": 12,
        "caption": caption,
        "videoPlayCount": plays,
    }


class RetryAndCaptionTests(unittest.TestCase):
    def test_candidate_selection_is_bounded_to_five(self):
        items = [reel(f"candidate-{index}", 100 - index, "caption") for index in range(6)]
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True):
            selected = main.choose_reel_candidates(items, set())
        self.assertEqual(len(selected), 5)
        self.assertEqual(selected[0]["id"], "candidate-0")

    def test_main_candidate_picker_prioritizes_short_duration_tiers(self):
        items = [
            {**reel("long", 1000, "caption"), "videoDuration": 40},
            {**reel("mid", 100, "caption"), "videoDuration": 20},
            {**reel("short", 1, "caption"), "videoDuration": 12},
        ]
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True):
            selected = main.choose_reel_candidates(items, set())
        self.assertEqual([item["id"] for item in selected], ["short", "mid", "long"])

    def test_swap_failure_is_recorded_and_next_candidate_is_published(self):
        first = reel("face-fail", 100, "See @original.creator! #style")
        second = reel("face-pass", 90, "Follow @another.creator for more #reels")
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            identity_path = Path(temp) / "identity.png"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "fetch_trending_reels", return_value=[first, second]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "_prepare_identity_image", return_value=identity_path) as prepare_identity,
                patch.object(main, "swap_face", side_effect=[
                    ValueError("Insufficient human face detection in reel; refusing to publish unswapped video."),
                    "https://swap.example.test/output.mp4",
                ]) as swap,
                patch.object(main, "_upload_video_to_github_release", return_value="https://cdn.example.test/final.mp4"),
                patch.object(main, "create_ig_reel_container", return_value="container-id") as create,
                patch.object(main, "wait_for_ig_container"),
                patch.object(main, "publish_ig_reel", return_value="published-id"),
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}),
            ):
                result = main.run_pipeline(config(), history_path)

            self.assertEqual(result, "published-id")
            self.assertEqual(swap.call_count, 2)
            prepare_identity.assert_called_once()
            self.assertEqual(swap.call_args_list[0].kwargs["identity_image_path"], identity_path)
            self.assertEqual(swap.call_args_list[1].kwargs["identity_image_path"], identity_path)
            self.assertEqual(create.call_args.args[2], "Follow for more #reels")
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["skipped"][0]["source_id"], "face-fail")
            self.assertEqual(history["skipped"][0]["status"], "skipped_no_face")
            self.assertEqual(history["posted"][0]["source_id"], "face-pass")

    def test_transient_503_does_not_blacklist_reel(self):
        candidate = reel("temporary-503", 100, "A reel #style")
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            identity_path = Path(temp) / "identity.png"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "fetch_trending_reels", return_value=[candidate]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "_prepare_identity_image", return_value=identity_path),
                patch.object(main, "swap_face", side_effect=main.PipelineError(
                    "Identity image download failed: HTTP 503 Service Temporarily Unavailable"
                )),
            ):
                with self.assertRaisesRegex(main.PipelineError, "All 1 eligible"):
                    main.run_pipeline(config(), history_path)

            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["skipped"], [])
            self.assertNotIn(candidate["shortCode"], main._history_source_ids(history))
            with patch.object(main.reel_selection, "validate_public_mp4", return_value=True):
                eligible_again = main.choose_reel_candidates([candidate], main._history_source_ids(history))
            self.assertEqual([item["id"] for item in eligible_again], [candidate["shortCode"]])

    def test_hugging_face_quota_stops_candidate_retries_and_is_not_blacklisted(self):
        candidates = [reel(f"quota-{index}", 100 - index, "A reel #style") for index in range(3)]
        quota_error = main.hf_pipeline.HFSpaceQuotaError(
            "Hugging Face motion Space has insufficient ZeroGPU quota (225s requested vs. 211s left)"
        )
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "fetch_trending_reels", return_value=candidates),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "_prepare_identity_image", return_value=Path(temp) / "identity.png"),
                patch.object(main, "swap_face", side_effect=quota_error) as swap,
            ):
                with self.assertRaisesRegex(
                    main.PipelineError, "HF_TOKEN with enough ZeroGPU quota"
                ):
                    main.run_pipeline(config(), history_path)

            swap.assert_called_once()
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["skipped"], [])

    def test_caption_strips_mentions_preserves_safe_hashtags_and_falls_back(self):
        self.assertEqual(main.clean_caption("New look by @creator! #fashion #reels"),
                         "New look by #fashion #reels")
        self.assertEqual(main.clean_caption("@creator.one"), "New reel ✨ #reels")
        self.assertEqual(main.clean_caption("Contact jane@example.com #style"),
                         "Contact jane@example.com #style")


if __name__ == "__main__":
    unittest.main()

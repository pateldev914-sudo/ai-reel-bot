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
    "ownerUsername": "_.ri.ti.ka._",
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


class InstagramTokenNormalizationTests(unittest.TestCase):
    class Response:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self.payload = payload

        def json(self):
            return self.payload

    def test_config_removes_all_token_whitespace(self):
        token = "EAAfirst\n wrapped\tpart "
        with (
            patch.dict("os.environ", {"IG_ACCESS_TOKEN": token}, clear=True),
            patch.object(main, "load_dotenv"),
        ):
            config = main.Config.from_env(live=False)
        self.assertEqual(config.ig_access_token, "EAAfirstwrappedpart")

    def test_actions_refresh_uses_normalized_token(self):
        token = "EAAfirst\n wrapped\tpart "
        with (
            patch.dict("os.environ", {
                "IG_ACCESS_TOKEN": token,
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "secret",
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook") as detect,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "EAAfirstwrappedpart")
        detect.assert_called_once_with("EAAfirstwrappedpart", "123")

    def test_detect_validates_target_account_before_fallback(self):
        response = self.Response(200, {"id": "123", "username": "creator"})
        with patch.object(main.requests, "get", return_value=response) as get:
            family = main._detect_and_validate_token("token", "123")

        self.assertEqual(family, "facebook")
        get.assert_called_once_with(
            "https://graph.facebook.com/v21.0/123",
            params={"fields": "id,username", "access_token": "token"},
            timeout=20,
        )

    def test_detect_uses_instagram_login_me_after_target_fails(self):
        responses = [
            self.Response(400, {"error": {"message": "invalid", "code": 190}}),
            self.Response(200, {"id": "987", "username": "creator"}),
        ]
        with patch.object(main.requests, "get", side_effect=responses) as get:
            family = main._detect_and_validate_token("token", "123")

        self.assertEqual(family, "instagram_login")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(
            get.call_args_list[1].args[0],
            "https://graph.instagram.com/v21.0/me",
        )

    def test_short_app_secret_skips_exchange_and_keeps_directly_validated_token(self):
        response = self.Response(200, {"id": "123", "username": "creator"})
        with (
            patch.dict("os.environ", {
                "IG_ACCESS_TOKEN": "EAAvalid",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "short-secret",
            }, clear=True),
            patch.object(main.requests, "get", return_value=response),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_write_github_env"),
            patch.object(main.log, "warning") as warning,
        ):
            effective_token = main.refresh_instagram_token_for_actions()

        self.assertEqual(effective_token, "EAAvalid")
        exchange.assert_not_called()
        warning.assert_not_called()

    def test_failed_optional_exchange_keeps_validated_token(self):
        response = self.Response(200, {"id": "123", "username": "creator"})
        with (
            patch.dict("os.environ", {
                "IG_ACCESS_TOKEN": "EAAvalid",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main.requests, "get", return_value=response),
            patch.object(
                main, "_exchange_facebook_token",
                side_effect=main.PipelineError("exchange unavailable"),
            ),
            patch.object(main, "_write_github_env"),
        ):
            effective_token = main.refresh_instagram_token_for_actions()

        self.assertEqual(effective_token, "EAAvalid")

    def test_config_defaults_to_authorized_scraper_and_configures_usernames(self):
        with (
            patch.dict("os.environ", {
                "APIFY_REEL_USERNAMES": "_.ri.ti.ka._,only_nijuuu,__kashafk,nishh.versee,tarusheerai,gaurikakhuranaa,__vaishhnavi_,shagunvermaaa_",
            }, clear=True),
            patch.object(main, "load_dotenv"),
        ):
            config = main.Config.from_env(live=False)

        self.assertEqual(config.actor_id, "apify~instagram-scraper")
        self.assertEqual(config.reel_usernames, main.DEFAULT_REEL_USERNAMES)


class BusinessDiscoveryTests(unittest.TestCase):
    def test_normalization_and_private_creator_resilience(self):
        class Response:
            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload
            def json(self):
                return self.payload

        media = {"id": "123", "shortcode": "abc_1", "media_type": "VIDEO",
                 "media_product_type": "REELS", "media_url": "https://cdn.example/video",
                 "caption": "Style", "like_count": 12, "comments_count": 3, "timestamp": "2026-01-01"}
        responses = [Response(400, {"error": {"code": 100, "error_subcode": 2207013}}),
                     Response(200, {}), Response(200, {"business_discovery": {"media": {"data": [
                         media, {**media, "id": "124", "media_url": "http://cdn.example/bad"},
                         {**media, "id": "125", "media_type": "IMAGE", "media_product_type": "FEED"},
                     ]}}}), *([Response(200, {})] * 5)]
        with patch.object(main.requests, "get", side_effect=responses) as get, \
             patch.object(main, "_probe_reel_duration", return_value=12):
            items = main._fetch_business_discovery(make_config(), rotation_index=2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["ownerUsername"], main.DEFAULT_REEL_USERNAMES[4])
        self.assertEqual(items[0]["videoUrl"], media["media_url"])
        self.assertEqual(items[0]["videoDuration"], 12)
        self.assertEqual(items[0]["likesCount"], 12)
        self.assertEqual(get.call_count, 8)
        self.assertIn("business_discovery.username(", get.call_args_list[0].kwargs["params"]["fields"])

    def test_optional_apify_only_when_discovery_empty(self):
        config = dataclasses.replace(make_config(), apify_token="")
        with patch.dict("os.environ", {"APIFY_TOKEN": "", "APIFY_TOKENS": ""}), \
             patch.object(main, "_fetch_business_discovery", return_value=[]), \
             patch.object(main, "_fetch_apify_reels") as apify:
            self.assertEqual(main.fetch_trending_reels(config), [])
            apify.assert_not_called()
        with patch.dict("os.environ", {"APIFY_TOKENS": "fallback"}), \
             patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery, \
             patch.object(main, "_fetch_apify_reels", return_value=[ITEM]) as apify:
            self.assertEqual(main.fetch_trending_reels(config), [ITEM])
            apify.assert_called_once()
            discovery.return_value = [ITEM]
            self.assertEqual(main.fetch_trending_reels(config), [ITEM])
            apify.assert_called_once()

    def test_posted_ids_and_invalid_urls_do_not_probe(self):
        media = {"id": "123", "shortcode": "abc", "media_type": "VIDEO",
                 "media_url": "https://cdn.example/video"}
        class Response:
            status_code = 200
            def json(self):
                return {"business_discovery": {"media": {"data": [media]}}}
        with patch.object(main.requests, "get", return_value=Response()), \
             patch.object(main, "_probe_reel_duration") as probe:
            self.assertEqual(main._fetch_business_discovery(make_config(), posted_ids={"abc"}), [])
            probe.assert_not_called()

class ApifyInputTests(unittest.TestCase):
    def test_profile_discovery_requests_multiple_reels_per_creator(self):
        payloads = main._profile_payloads(make_config())
        self.assertEqual(len(payloads), 8)
        self.assertTrue(all(p['resultsLimit'] == main.APIFY_PROFILE_RESULTS_LIMIT for p in payloads))
        self.assertGreater(main.APIFY_PROFILE_RESULTS_LIMIT, 1)
    def test_exact_eight_creator_urls_no_search_or_hashtag_fallback(self):
        config = make_config()
        payload = main.apify_input(config)
        self.assertEqual(
            payload["directUrls"],
            [f"https://www.instagram.com/{name}/reels/" for name in main.DEFAULT_REEL_USERNAMES],
        )
        self.assertEqual(payload["resultsType"], "posts")
        self.assertFalse(any(key in payload for key in ("search", "searchType", "searchLimit")))
        self.assertEqual(main._hashtag_payloads(config), [])
        repo = Path(main.__file__).resolve().parent
        expected_line = "APIFY_REEL_USERNAMES: '" + ",".join(main.DEFAULT_REEL_USERNAMES) + "'"
        workflow = (repo / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        env_example = (repo / ".env.example").read_text(encoding="utf-8")
        # Live runs need the same fixed creator allowlist for empty-queue fallback.
        self.assertEqual(workflow.count(expected_line), 1)
        self.assertIn('QUEUE_MODE: "true"', workflow)
        self.assertIn("APIFY_REEL_USERNAMES=" + ",".join(main.DEFAULT_REEL_USERNAMES), env_example)
        self.assertNotIn("APIFY_SEARCH_MODE", workflow + env_example)
        self.assertNotIn("APIFY_KEYWORDS", workflow + env_example)

    def test_creator_rotation_changes_start_order(self):
        config = make_config()
        payload = main.apify_input(config, rotation_index=3)
        names = main.DEFAULT_REEL_USERNAMES
        self.assertEqual(payload["directUrls"],
                         [f"https://www.instagram.com/{name}/reels/" for name in names[3:] + names[:3]])

    def test_direct_lookup_uses_posts_mode(self):
        payload = main.apify_input(make_config(), direct_urls=["https://www.instagram.com/reel/x/"])
        self.assertEqual(payload["resultsType"], "posts")
        self.assertEqual(payload["resultsLimit"], len(payload["directUrls"]))


class ApifyRetryTests(unittest.TestCase):
    def test_failed_creator_is_skipped_without_hashtag_search(self):
        config = make_config()
        result = {**ITEM, "ownerUsername": main.DEFAULT_REEL_USERNAMES[1]}
        outcomes = [main.PipelineError("Apify HTTP 408"), [result], *([[]] * 6)]
        with patch.object(main, "_run_apify", side_effect=outcomes) as run:
            items = main._fetch_apify_reels(config)
        self.assertEqual(items, [result])
        self.assertEqual(run.call_count, 8)
        self.assertTrue(all("search" not in call.args[1] for call in run.call_args_list))

    def test_creator_names_are_fixed_and_unrelated_rows_are_filtered(self):
        self.assertEqual(main.DEFAULT_REEL_USERNAMES,
            ("_.ri.ti.ka._", "only_nijuuu", "__kashafk", "nishh.versee",
             "tarusheerai", "gaurikakhuranaa", "__vaishhnavi_", "shagunvermaaa_"))
        allowed = {**ITEM, "ownerUsername": main.DEFAULT_REEL_USERNAMES[0]}
        outsider = {**ITEM, "ownerUsername": "9gag"}
        self.assertEqual(main.filter_creator_reels([allowed, outsider], main.DEFAULT_REEL_USERNAMES), [allowed])
if __name__ == "__main__":
    unittest.main()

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
                "APIFY_REEL_USERNAMES": "@instagram, creators ,@voguemagazine",
            }, clear=True),
            patch.object(main, "load_dotenv"),
        ):
            config = main.Config.from_env(live=False)

        self.assertEqual(config.actor_id, "apify~instagram-scraper")
        self.assertEqual(config.reel_usernames, ("instagram", "creators", "voguemagazine"))


class ApifyInputTests(unittest.TestCase):
    def test_reel_mode_uses_hashtag_search(self):
        payload = main.apify_input(dataclasses.replace(make_config(), search_mode="reel"))
        self.assertEqual(payload["searchType"], "hashtag")
        self.assertEqual(payload["resultsType"], "posts")
        self.assertNotIn("directUrls", payload)

    def test_hashtag_mode_uses_reel_search(self):
        payload = main.apify_input(make_config())
        self.assertEqual(payload["search"], "ootd")
        self.assertEqual(payload["searchType"], "hashtag")
        self.assertEqual(payload["resultsType"], "posts")
        self.assertNotIn("directUrls", payload)

    def test_feed_payloads_search_each_keyword_with_recent_post_limit(self):
        config = dataclasses.replace(make_config(), keywords=("ootd", "grwm"))
        payloads = main._hashtag_payloads(config)
        self.assertEqual([payload["search"] for payload in payloads], ["ootd", "grwm"])
        for payload in payloads:
            self.assertEqual(payload["searchType"], "hashtag")
            self.assertEqual(payload["resultsType"], "posts")
            self.assertEqual(payload["onlyPostsNewerThan"], "3 days")
            self.assertEqual(payload["resultsLimit"], 5)

    def test_profile_payloads_use_reels_urls_for_configured_usernames(self):
        config = dataclasses.replace(
            make_config(),
            reel_usernames=("instagram", "9gag"),
        )
        self.assertEqual(
            main._feed_payloads(config),
            [
                {
                    "directUrls": ["https://www.instagram.com/instagram/reels/"],
                    "resultsType": "posts",
                    "resultsLimit": 10,
                },
                {
                    "directUrls": ["https://www.instagram.com/9gag/reels/"],
                    "resultsType": "posts",
                    "resultsLimit": 10,
                },
            ],
        )

    def test_result_limit_is_capped_at_ten_per_keyword(self):
        config = dataclasses.replace(make_config(), result_limit=20)
        payload = main._hashtag_payloads(config)[0]
        self.assertEqual(payload["resultsLimit"], 10)
        self.assertEqual(payload["searchLimit"], 10)

    def test_direct_lookup_uses_post_mode(self):
        payload = main.apify_input(make_config(), direct_urls=["https://www.instagram.com/reel/x/"])
        self.assertEqual(payload["resultsType"], "posts")
        self.assertEqual(payload["resultsLimit"], 1)


class ApifyRetryTests(unittest.TestCase):
    def test_http_408_is_not_retried_for_the_same_slow_query(self):
        class Response:
            def __init__(self, status_code, data):
                self.status_code = status_code
                self._data = data

            def json(self):
                return self._data

        config = make_config()
        payload = main.apify_input(config)
        responses = [Response(408, {"type": "run-timeout-exceeded", "message": "Actor timed out"})]
        with (
            patch.object(main.requests, "post", side_effect=responses) as post,
            patch.object(main.time, "sleep") as sleep,
            self.assertRaisesRegex(main.PipelineError, "Apify HTTP 408"),
        ):
            main._run_apify(config, payload)
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()

    def test_next_profile_is_used_after_primary_timeout(self):
        config = dataclasses.replace(make_config(), reel_usernames=("instagram", "creators"))
        with patch.object(
            main,
            "_run_apify",
            side_effect=[
                main.PipelineError("Apify HTTP 408: run-timeout-exceeded"),
                [ITEM],
            ],
        ) as run:
            result = main.fetch_trending_reels(config)

        self.assertEqual(result, [ITEM])
        self.assertEqual(run.call_count, 2)

    def test_next_profile_is_used_after_http400_actor_timeout(self):
        config = dataclasses.replace(make_config(), reel_usernames=("instagram", "creators"))
        timeout_message = (
            "Apify HTTP 400: {'type': 'run-failed', "
            "'message': 'Actor run did not succeed (status: TIMED-OUT).'}"
        )
        with patch.object(
            main,
            "_run_apify",
            side_effect=[main.PipelineError(timeout_message), [ITEM]],
        ) as run:
            result = main.fetch_trending_reels(config)

        self.assertEqual(result, [ITEM])
        self.assertEqual(run.call_count, 2)

    def test_hashtag_fallback_runs_only_after_all_profiles_are_checked(self):
        config = dataclasses.replace(
            make_config(),
            reel_usernames=("instagram", "creators"),
            keywords=("ootd", "grwm"),
        )
        with patch.object(
            main, "_run_apify",
            side_effect=[[{"type": "Image"}], [{"type": "Image"}], [ITEM]],
        ) as run:
            result = main.fetch_trending_reels(config)

        self.assertEqual(result, [ITEM])
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args_list[0].args[1]["directUrls"],
                         ["https://www.instagram.com/instagram/reels/"])
        self.assertEqual(run.call_args_list[1].args[1]["directUrls"],
                         ["https://www.instagram.com/creators/reels/"])
        self.assertEqual(run.call_args_list[2].args[1]["search"], "ootd")
        self.assertEqual(run.call_args_list[2].kwargs["actor_id"], main.FALLBACK_APIFY_ACTOR_ID)

    def test_stops_after_first_profile_yields_an_eligible_reel(self):
        config = dataclasses.replace(make_config(), reel_usernames=("instagram", "creators"))
        with patch.object(main, "_run_apify", return_value=[ITEM]) as run:
            result = main.fetch_trending_reels(config)

        self.assertEqual(result, [ITEM])
        self.assertEqual(run.call_count, 1)

    def test_apify_request_sets_bounded_runtime_and_memory(self):
        class Response:
            status_code = 200
            def json(self):
                return [ITEM]

        with patch.object(main.requests, "post", return_value=Response()) as post:
            main._run_apify(make_config(), main.apify_input(make_config()))
        self.assertEqual(post.call_args.kwargs["params"]["timeout"], 60)
        self.assertEqual(post.call_args.kwargs["params"]["memory"], 2048)
        self.assertEqual(post.call_args.kwargs["timeout"], (30, 90))


if __name__ == "__main__":
    unittest.main()

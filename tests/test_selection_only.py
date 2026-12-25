import base64
import dataclasses
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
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

    def test_actions_refresh_exports_normalized_token_outside_refresh_window(self):
        token = "EAAfirst\n wrapped\tpart "
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / "github_env"
            with (
                patch.dict("os.environ", {
                    "ACCOUNT_ID": "account_1",
                    "IG_ACCESS_TOKEN": token,
                    "IG_USER_ID": "123",
                    "IG_APP_ID": "123456",
                    "IG_APP_SECRET": "secret",
                    "GITHUB_ENV": str(env_path),
                }, clear=True),
                patch.object(main, "_detect_and_validate_token", return_value="facebook") as detect,
                patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 86400),
                patch.object(main, "_exchange_facebook_token") as exchange,
                patch.object(main, "_update_github_actions_secret") as update,
            ):
                refreshed = main.refresh_instagram_token_for_actions()
            exported = env_path.read_text(encoding="utf-8")
        self.assertEqual(refreshed, "EAAfirstwrappedpart")
        self.assertEqual(exported, "IG_TOKEN_MODE=facebook\nIG_ACCESS_TOKEN=EAAfirstwrappedpart\n")
        detect.assert_called_once_with("EAAfirstwrappedpart", "123")
        exchange.assert_not_called()
        update.assert_not_called()

    def test_token_below_15_days_exchanges_and_updates_master_secret(self):
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / "github_env"
            with (
                patch.dict("os.environ", {
                    "ACCOUNT_ID": "account_1",
                    "IG_ACCESS_TOKEN": "old-token",
                    "IG_USER_ID": "123",
                    "IG_APP_ID": "123456",
                    "IG_APP_SECRET": "s" * 32,
                    "GITHUB_ENV": str(env_path),
                    "REPO_PAT": "pat",
                }, clear=True),
                patch.object(main, "_detect_and_validate_token", side_effect=["facebook", "facebook"]) as detect,
                patch.object(main, "_instagram_token_remaining_seconds", return_value=10 * 86400),
                patch.object(
                    main, "_exchange_facebook_token", return_value=("new-token", 60 * 86400)
                ) as exchange,
                patch.object(main, "_update_github_actions_secret") as update,
            ):
                refreshed = main.refresh_instagram_token_for_actions()
            exported = env_path.read_text(encoding="utf-8")
        self.assertEqual(refreshed, "new-token")
        self.assertEqual([call.args for call in detect.call_args_list],
                         [("old-token", "123"), ("new-token", "123")])
        exchange.assert_called_once_with("old-token", "123456", "s" * 32)
        update.assert_called_once_with("IG_ACCESS_TOKEN", "new-token")
        self.assertIn("IG_TOKEN_MODE=facebook", exported)
        self.assertIn("IG_ACCESS_TOKEN=new-token", exported)

    def test_token_at_exact_15_day_threshold_skips_refresh(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "old-token",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds", return_value=15 * 86400),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_update_github_actions_secret") as update,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "old-token")
        exchange.assert_not_called()
        update.assert_not_called()

    def test_refresh_failure_inside_window_raises_actionable_error(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "old-token",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds", return_value=5 * 86400),
            patch.object(
                main, "_exchange_facebook_token",
                side_effect=main.PipelineError("Error validating client secret."),
            ),
            patch.object(main, "_write_github_env"),
        ):
            with self.assertRaises(main.PipelineError) as raised:
                main.refresh_instagram_token_for_actions()
        message = str(raised.exception)
        self.assertIn("5.0 days remaining", message)
        self.assertIn("fb_exchange_token", message)
        self.assertIn("Error validating client secret.", message)

    def test_malformed_app_secret_warns_but_keeps_valid_token_outside_window(self):
        response = self.Response(200, {"id": "123", "username": "creator"})
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "EAAvalid",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "short-secret",
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 86400),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_write_github_env"),
            patch.object(main.log, "warning") as warning,
        ):
            effective_token = main.refresh_instagram_token_for_actions()

        self.assertEqual(effective_token, "EAAvalid")
        exchange.assert_not_called()
        self.assertTrue(any(
            "IG_APP_SECRET is %d characters" in str(call.args[0])
            and len(call.args) > 1 and call.args[1] == 12
            for call in warning.call_args_list
        ))

    def test_expiring_token_with_malformed_app_secret_fails_with_hint(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "EAAvalid",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "short-secret",
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds", return_value=5 * 86400),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_write_github_env"),
            patch.object(main.log, "warning"),
        ):
            with self.assertRaises(main.PipelineError) as raised:
                main.refresh_instagram_token_for_actions()
        self.assertIn("12 characters", str(raised.exception))
        self.assertIn("32 characters", str(raised.exception))
        exchange.assert_not_called()

    def test_instagram_login_token_refreshes_with_ig_refresh_token(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "IGAAold",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token",
                         side_effect=["instagram_login", "instagram_login"]) as detect,
            patch.object(main, "_instagram_token_remaining_seconds", return_value=5 * 86400),
            patch.object(
                main, "_refresh_instagram_login_token", return_value=("IGAAnew", 60 * 86400)
            ) as refresh,
            patch.object(main, "_exchange_instagram_login_token") as exchange,
            patch.object(main, "_update_github_actions_secret") as update,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "IGAAnew")
        refresh.assert_called_once_with("IGAAold")
        exchange.assert_not_called()
        self.assertEqual([call.args for call in detect.call_args_list],
                         [("IGAAold", "123"), ("IGAAnew", "123")])
        update.assert_called_once_with("IG_ACCESS_TOKEN", "IGAAnew")

    def test_fallback_account_updates_master_secret_when_account_secret_is_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / "github_env"
            with (
                patch.dict("os.environ", {
                    "ACCOUNT_ID": "account_5",
                    "IG_USER_ID_5": "user5",
                    "IG_ACCESS_TOKEN_5": "",
                    "IG_ACCESS_TOKEN": "master-old",
                    "IG_APP_ID": "123456",
                    "IG_APP_SECRET": "s" * 32,
                    "GITHUB_ENV": str(env_path),
                }, clear=True),
                patch.object(main, "_detect_and_validate_token",
                             side_effect=["facebook", "facebook"]) as detect,
                patch.object(main, "_instagram_token_remaining_seconds", return_value=10 * 86400),
                patch.object(
                    main, "_exchange_facebook_token", return_value=("master-new", 60 * 86400)
                ),
                patch.object(main, "_update_github_actions_secret") as update,
            ):
                refreshed = main.refresh_instagram_token_for_actions()
            exported = env_path.read_text(encoding="utf-8")
        self.assertEqual(refreshed, "master-new")
        self.assertEqual(detect.call_args_list[0].args, ("master-old", "user5"))
        update.assert_called_once_with("IG_ACCESS_TOKEN", "master-new")
        self.assertIn("IG_ACCESS_TOKEN=master-new", exported)
        self.assertIn("IG_ACCESS_TOKEN_5=master-new", exported)

    def test_refresh_updates_configured_account_secret_when_present(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_2",
                "IG_USER_ID_2": "user2",
                "IG_ACCESS_TOKEN_2": "token-two",
                "IG_ACCESS_TOKEN": "master-old",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", side_effect=["facebook", "facebook"]),
            patch.object(main, "_instagram_token_remaining_seconds", return_value=10 * 86400),
            patch.object(
                main, "_exchange_facebook_token", return_value=("token-two-new", 60 * 86400)
            ),
            patch.object(main, "_update_github_actions_secret") as update,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "token-two-new")
        update.assert_called_once_with("IG_ACCESS_TOKEN_2", "token-two-new")

    def test_remaining_seconds_prefers_debug_token_expiry(self):
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)
        expires_at = int(now.timestamp()) + 9 * 86400
        with patch.object(main, "_facebook_token_debug_details",
                          return_value={"is_valid": True, "expires_at": expires_at}):
            remaining = main._instagram_token_remaining_seconds(
                "EAAx", "facebook", "app", "s" * 32, Path("unused.json"), now=now,
            )
        self.assertEqual(remaining, 9 * 86400)

    def test_remaining_seconds_falls_back_to_tracked_token_age(self):
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(json.dumps({
                "token_fingerprint": main._token_fingerprint("EAAold"),
                "token_first_seen_at": (now - timedelta(days=50)).isoformat(),
            }), encoding="utf-8")
            with patch.object(main, "_facebook_token_debug_details",
                              side_effect=main.PipelineError("debug unavailable")):
                remaining = main._instagram_token_remaining_seconds(
                    "EAAold", "facebook", "app", "bad", history_path, now=now,
                )
        self.assertAlmostEqual(remaining, 10 * 86400, delta=1)

    def test_remaining_seconds_is_unknown_without_expiry_or_matching_history(self):
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(json.dumps({
                "token_fingerprint": main._token_fingerprint("other-token"),
                "token_first_seen_at": (now - timedelta(days=50)).isoformat(),
            }), encoding="utf-8")
            with patch.object(main, "_facebook_token_debug_details",
                              side_effect=main.PipelineError("debug unavailable")):
                remaining = main._instagram_token_remaining_seconds(
                    "EAAold", "facebook", "app", "bad", history_path, now=now,
                )
        self.assertIsNone(remaining)

    def test_facebook_debug_details_falls_back_to_self_token(self):
        responses = [
            self.Response(400, {"error": {
                "message": "Error validating client secret.",
                "type": "OAuthException", "code": 1,
            }}),
            self.Response(200, {"data": {"is_valid": True, "expires_at": 123456}}),
        ]
        with patch.object(main.requests, "get", side_effect=responses) as get:
            details = main._facebook_token_debug_details("EAAuser", "123", "badsecret")
        self.assertEqual(details["expires_at"], 123456)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args_list[0].kwargs["params"]["access_token"], "123|badsecret")
        self.assertEqual(get.call_args_list[1].kwargs["params"]["access_token"], "EAAuser")

    def test_refresh_instagram_login_endpoint_uses_ig_refresh_token(self):
        response = self.Response(200, {"access_token": "IGAAnew", "expires_in": 5184000})
        with patch.object(main.requests, "get", return_value=response) as get:
            token, lifetime = main._refresh_instagram_login_token("IGAAold")
        self.assertEqual((token, lifetime), ("IGAAnew", 5184000))
        self.assertEqual(get.call_args.args[0], "https://graph.instagram.com/refresh_access_token")
        self.assertEqual(get.call_args.kwargs["params"],
                         {"grant_type": "ig_refresh_token", "access_token": "IGAAold"})

    def test_update_github_actions_secret_requires_repo_pat(self):
        with patch.dict("os.environ", {"REPO_PAT": ""}, clear=False):
            with self.assertRaises(main.PipelineError) as raised:
                main._update_github_actions_secret("IG_ACCESS_TOKEN", "new-token")
        self.assertIn("REPO_PAT", str(raised.exception))

    def test_update_github_actions_secret_encrypts_and_puts(self):
        from nacl.encoding import Base64Encoder
        from nacl.public import PrivateKey, SealedBox

        key = PrivateKey.generate()
        public_b64 = base64.b64encode(bytes(key.public_key)).decode("ascii")
        key_response = self.Response(200, {"key": public_b64, "key_id": "kid"})
        put_response = SimpleNamespace(status_code=201)
        with (
            patch.dict("os.environ", {"REPO_PAT": "pat"}, clear=False),
            patch.object(main.requests, "get", return_value=key_response) as get,
            patch.object(main.requests, "put", return_value=put_response) as put,
        ):
            main._update_github_actions_secret("IG_ACCESS_TOKEN", "new-token")
        self.assertEqual(get.call_args.args[0],
                         "https://api.github.com/repos/pateldev914-sudo/ai-reel-bot/actions/secrets/public-key")
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer pat")
        self.assertEqual(put.call_args.args[0],
                         "https://api.github.com/repos/pateldev914-sudo/ai-reel-bot/actions/secrets/IG_ACCESS_TOKEN")
        payload = put.call_args.kwargs["json"]
        self.assertEqual(payload["key_id"], "kid")
        decrypted = SealedBox(key).decrypt(Base64Encoder.decode(payload["encrypted_value"]))
        self.assertEqual(decrypted, b"new-token")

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

    def test_transient_business_discovery_http_retries_then_continues(self):
        class Response:
            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload
            def json(self):
                return self.payload
        media = {"id": "retry-id", "shortcode": "retry-code", "media_type": "VIDEO",
                 "media_url": "https://cdn.example.test/retry.mp4"}
        responses = [Response(503, {}), Response(200, {"business_discovery": {"media": {"data": [media]}}})]
        responses.extend(Response(200, {}) for _ in range(7))
        with patch.object(main.requests, "get", side_effect=responses) as get, \
             patch.object(main.time, "sleep"), patch.object(main, "_probe_reel_duration", return_value=9.0):
            items = main._fetch_business_discovery(make_config())
        self.assertEqual(len(items), 1)
        self.assertGreaterEqual(get.call_count, 9)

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

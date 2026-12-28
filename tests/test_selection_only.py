import base64
import json
import os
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

    def test_token_inside_48_hour_window_exchanges_and_updates_master_secret(self):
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
                patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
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

    def test_token_at_exact_48_hour_threshold_refreshes(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "old-token",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token",
                         side_effect=["facebook", "facebook"]),
            patch.object(main, "_instagram_token_remaining_seconds",
                         return_value=48 * 3600),
            patch.object(main, "_exchange_facebook_token",
                         return_value=("new-token", 60 * 86400)) as exchange,
            patch.object(main, "_update_github_actions_secret") as update,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "new-token")
        exchange.assert_called_once_with("old-token", "123456", "s" * 32)
        update.assert_called_once_with("IG_ACCESS_TOKEN", "new-token")

    def test_token_above_48_hour_threshold_skips_refresh(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "old-token",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds",
                         return_value=48 * 3600 + 1),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_update_github_actions_secret") as update,
            patch.object(main, "_write_github_env"),
        ):
            refreshed = main.refresh_instagram_token_for_actions()
        self.assertEqual(refreshed, "old-token")
        exchange.assert_not_called()
        update.assert_not_called()

    def test_token_expiry_check_logs_days_and_hours_remaining(self):
        with (
            patch.dict("os.environ", {
                "ACCOUNT_ID": "account_1",
                "IG_ACCESS_TOKEN": "old-token",
                "IG_USER_ID": "123",
                "IG_APP_ID": "123456",
                "IG_APP_SECRET": "s" * 32,
            }, clear=True),
            patch.object(main, "_detect_and_validate_token", return_value="facebook"),
            patch.object(main, "_instagram_token_remaining_seconds",
                         return_value=3 * 86400 + 5 * 3600),
            patch.object(main, "_exchange_facebook_token") as exchange,
            patch.object(main, "_write_github_env"),
            self.assertLogs(main.log, level="INFO") as captured,
        ):
            main.refresh_instagram_token_for_actions()
        exchange.assert_not_called()
        joined = "\n".join(captured.output)
        self.assertIn("3d 5.0h", joined)
        self.assertIn("77.0 hours", joined)
        self.assertIn("48-hour", joined)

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
            patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
            patch.object(
                main, "_exchange_facebook_token",
                side_effect=main.PipelineError("Error validating client secret."),
            ),
            patch.object(main, "_write_github_env"),
        ):
            with self.assertRaises(main.PipelineError) as raised:
                main.refresh_instagram_token_for_actions()
        message = str(raised.exception)
        self.assertIn("1.2 days", message)
        self.assertIn("30.0 hours remaining", message)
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
            patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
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
            patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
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
                patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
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
            patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 3600),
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

    def test_config_defaults_to_exact_creator_allowlist(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(main, "load_dotenv"),
        ):
            config = main.Config.from_env(live=False)

        self.assertEqual(config.reel_usernames, main.DEFAULT_REEL_USERNAMES)
        self.assertFalse(hasattr(config, "apify_token"))
        self.assertFalse(hasattr(config, "actor_id"))
        with self.assertRaises(main.PipelineError):
            main.Config(
                "local", "", "", "", "", "https://media.example.test/face.jpg",
                "123", "test-token", "v27.0", reel_usernames=("someone_else",),
            )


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
             patch.object(main, "_probe_reel_duration", return_value=12), \
             patch.object(main, "_probe_reel_audible", return_value=True):
            items = main._fetch_business_discovery(make_config(), rotation_index=2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["ownerUsername"], main.DEFAULT_REEL_USERNAMES[4])
        self.assertEqual(items[0]["videoUrl"], media["media_url"])
        self.assertEqual(items[0]["videoDuration"], 12)
        self.assertEqual(items[0]["likesCount"], 12)
        self.assertEqual(get.call_count, 8)
        self.assertIn("business_discovery.username(", get.call_args_list[0].kwargs["params"]["fields"])

    def test_fetch_trending_reels_has_no_secondary_scraper_fallback(self):
        config = make_config()
        with patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery:
            self.assertEqual(main.fetch_trending_reels(config), [])
            discovery.assert_called_once_with(config, 0, None)
        with patch.object(main, "_fetch_business_discovery", return_value=[ITEM]) as discovery:
            self.assertEqual(main.fetch_trending_reels(config), [ITEM])
            discovery.assert_called_once_with(config, 0, None)
        for name in ("_fetch_apify_reels", "_fetch_apify_reels_with_retry", "_run_apify",
                     "apify_input", "_profile_payloads", "_hashtag_payloads", "_feed_payloads",
                     "_apify_tokens", "_is_transient_apify_error"):
            self.assertFalse(hasattr(main, name), name)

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
             patch.object(main.time, "sleep"), patch.object(main, "_probe_reel_duration", return_value=9.0), \
             patch.object(main, "_probe_reel_audible", return_value=True):
            items = main._fetch_business_discovery(make_config())
        self.assertEqual(len(items), 1)
        self.assertGreaterEqual(get.call_count, 9)

    def test_silent_or_inaudible_reel_is_excluded_from_business_discovery(self):
        class Response:
            status_code = 200
            def json(self):
                data = [
                    {"id": "loud-id", "shortcode": "loud-code", "media_type": "VIDEO",
                     "media_url": "https://cdn.example.test/loud.mp4"},
                    {"id": "quiet-id", "shortcode": "quiet-code", "media_type": "VIDEO",
                     "media_url": "https://cdn.example.test/quiet.mp4"},
                ]
                return {"business_discovery": {"media": {"data": data}}}
        with patch.object(main.requests, "get", return_value=Response()), \
             patch.object(main, "_probe_reel_duration", return_value=10.0), \
             patch.object(main, "_probe_reel_audible",
                          side_effect=lambda url: "loud" in url) as audible:
            items = main._fetch_business_discovery(make_config())
        self.assertEqual([item["shortCode"] for item in items], ["loud-code"])
        self.assertEqual(audible.call_count, 2)

class CreatorAllowlistAndWorkflowTests(unittest.TestCase):
    def test_default_creator_allowlist_is_exact(self):
        self.assertEqual(main.DEFAULT_REEL_USERNAMES,
            ("_.ri.ti.ka._", "only_nijuuu", "__kashafk", "nishh.versee",
             "tarusheerai", "gaurikakhuranaa", "__vaishhnavi_", "shagunvermaaa_"))
        allowed = {**ITEM, "ownerUsername": main.DEFAULT_REEL_USERNAMES[0]}
        outsider = {**ITEM, "ownerUsername": "9gag"}
        self.assertEqual(main.filter_creator_reels([allowed, outsider], main.DEFAULT_REEL_USERNAMES), [allowed])

    def test_creator_rotation_changes_business_discovery_start_order(self):
        class Response:
            status_code = 200
            def json(self):
                return {}
        with patch.object(main.requests, "get", return_value=Response()) as get:
            main._fetch_business_discovery(make_config(), rotation_index=3)
        self.assertEqual(get.call_count, 8)
        names = main.DEFAULT_REEL_USERNAMES
        fields = get.call_args_list[0].kwargs["params"]["fields"]
        self.assertIn(f"business_discovery.username({names[3]})", fields)
        requested = [call.kwargs["params"]["fields"] for call in get.call_args_list]
        for name in names:
            self.assertEqual(sum(name in field for field in requested), 1)
        self.assertTrue(all("hashtag" not in field.casefold() for field in requested))

    def test_workflow_and_env_example_use_creator_allowlist_without_apify(self):
        repo = Path(main.__file__).resolve().parent
        workflow = (repo / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        env_example = (repo / ".env.example").read_text(encoding="utf-8")
        expected_line = "REEL_USERNAMES: '" + ",".join(main.DEFAULT_REEL_USERNAMES) + "'"
        self.assertEqual(workflow.count(expected_line), 1)
        self.assertIn('QUEUE_MODE: "true"', workflow)
        self.assertIn("REEL_USERNAMES=" + ",".join(main.DEFAULT_REEL_USERNAMES), env_example)
        self.assertNotIn("apify", (workflow + env_example).casefold())
        self.assertNotIn("APIFY_SEARCH_MODE", workflow + env_example)
        self.assertNotIn("APIFY_KEYWORDS", workflow + env_example)

    def test_daily_refresh_workflow_runs_on_schedule_and_updates_master_secret(self):
        repo = Path(main.__file__).resolve().parent
        workflow = (repo / ".github/workflows/refresh_token.yml").read_text(encoding="utf-8")
        script = (repo / "refresh_ig_token.py").read_text(encoding="utf-8")
        self.assertIn("schedule:", workflow)
        self.assertRegex(workflow, r'cron:\s*["\']\d+\s+\d+\s+\*\s+\*\s+\*["\']')
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("python refresh_ig_token.py", workflow)
        self.assertIn("IG_ACCESS_TOKEN: ${{ secrets.IG_ACCESS_TOKEN }}", workflow)
        self.assertIn("IG_APP_ID: ${{ secrets.IG_APP_ID }}", workflow)
        self.assertIn("IG_APP_SECRET: ${{ secrets.IG_APP_SECRET }}", workflow)
        self.assertIn("REPO_PAT: ${{ secrets.REPO_PAT }}", workflow)
        self.assertIn("/debug_token", script)
        self.assertIn("grant_type=fb_exchange_token", script)
        self.assertIn("IG_ACCESS_TOKEN", script)
        self.assertIn("TOKEN_REFRESH_THRESHOLD_HOURS = 48", script)
        self.assertEqual(main.TOKEN_REFRESH_THRESHOLD_DAYS, 2)
        self.assertEqual(main.TOKEN_REFRESH_THRESHOLD_SECONDS, 48 * 3600)

    def test_daily_refresh_script_delegates_to_48_hour_refresh(self):
        import refresh_ig_token
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / "github_env"
            with (
                patch.dict(os.environ, {
                    "ACCOUNT_ID": "account_1",
                    "IG_ACCESS_TOKEN": "old-token",
                    "GITHUB_ENV": str(env_path),
                }, clear=True),
                patch.object(refresh_ig_token, "load_dotenv"),
                patch.object(main, "refresh_instagram_token_for_actions",
                             return_value="new-token") as refresh,
            ):
                result = refresh_ig_token.run()
        self.assertEqual(result, "new-token")
        refresh.assert_called_once_with("account_1")

    def test_daily_refresh_script_requires_master_token_secret(self):
        import refresh_ig_token
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(refresh_ig_token, "load_dotenv"):
            with self.assertRaises(main.PipelineError):
                refresh_ig_token.run()
if __name__ == "__main__":
    unittest.main()

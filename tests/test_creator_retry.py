import json
import hashlib
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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
    def test_discovery_without_apify_credentials(self):
        from dataclasses import replace
        config_without_apify = replace(config(), apify_token="")
        with patch.dict(os.environ, {"APIFY_TOKEN": "", "APIFY_TOKENS": ""}), \
             patch.object(main, "_fetch_business_discovery", return_value=[reel("ok", 1, "caption")]), \
             patch.object(main, "_fetch_apify_reels") as apify:
            self.assertEqual(main.fetch_trending_reels(config_without_apify)[0]["shortCode"], "ok")
            apify.assert_not_called()

    def test_apify_hard_limit_stops_further_creator_requests(self):
        error = main.PipelineError("Apify HTTP 403: Monthly usage hard limit exceeded")
        with patch.object(main, "_run_apify", side_effect=error) as run:
            with self.assertRaisesRegex(main.PipelineError, "monthly usage hard limit exceeded"):
                main._fetch_apify_reels(config())
        run.assert_called_once()

    def test_apify_transient_failure_still_tries_other_creators(self):
        with patch.object(main, "_run_apify", side_effect=[
            main.PipelineError("Apify HTTP 408: timed out"), [reel("available", 1, "caption")], *([[]] * 6)
        ]) as run:
            self.assertEqual(len(main._fetch_apify_reels(config())), 1)
        self.assertEqual(run.call_count, 8)

    def test_apify_token_pool_fails_over_on_quota(self):
        class Response:
            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload
            def json(self):
                return self.payload

        for status in (402, 403):
            with self.subTest(status=status), patch.dict(os.environ, {"APIFY_TOKENS": "first,second"}, clear=False), \
                 patch.object(main, "_apify_exhausted", set()), \
                 patch.object(main.requests, "post", side_effect=[
                     Response(status, {"error": {"message": "Monthly usage hard limit exceeded"}}),
                     Response(200, [{"id": "ok"}]),
                     Response(200, [{"id": "again"}]),
                 ]) as post:
                self.assertEqual(main._run_apify(config(), {}), [{"id": "ok"}])
                self.assertEqual(main._run_apify(config(), {}), [{"id": "again"}])
                self.assertEqual([call.kwargs["headers"]["Authorization"] for call in post.call_args_list],
                                 ["Bearer first", "Bearer second", "Bearer second"])

    def test_non_quota_403_does_not_rotate(self):
        response = type("Response", (), {"status_code": 403, "json": lambda self: {"message": "permission denied"}})()
        with patch.dict(os.environ, {"APIFY_TOKENS": "first,second"}), \
             patch.object(main, "_apify_exhausted", set()), \
             patch.object(main.requests, "post", return_value=response) as post:
            with self.assertRaisesRegex(main.PipelineError, "HTTP 403"):
                main._run_apify(config(), {})
        post.assert_called_once()

    def test_failed_shared_discovery_does_not_repeat_apify_per_account(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(os.environ, {"SHARED_DISCOVERY_FAILED": "true", "DISCOVERED_REELS_PATH": ""}), \
             patch.object(main, "_validate_instagram_token_at_start"), \
             patch.object(main, "fetch_trending_reels") as fetch:
            with self.assertRaisesRegex(main.PipelineError, "refusing repeated"):
                main.run_pipeline(config(), Path(temp) / "history.json")
            fetch.assert_not_called()

    def test_consumed_shared_pool_refreshes_meta_for_account_without_apify(self):
        stale = reel("already-used", 100, "caption")
        fresh = reel("fresh-from-meta", 90, "caption")
        with patch.dict(os.environ, {"APIFY_TOKEN": "", "APIFY_TOKENS": ""}), \
             patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[fresh]) as discovery, \
             patch.object(main, "fetch_trending_reels") as apify_path:
            candidates = main._account_discovery_candidates(
                config(), [stale], {stale["shortCode"]}, rotation_index=3
            )
        self.assertEqual([item["id"] for item in candidates], [fresh["shortCode"]])
        discovery.assert_called_once_with(config(), 3, {stale["shortCode"]})
        apify_path.assert_not_called()

    def test_consumed_shared_pool_reuses_candidate_not_posted_by_this_account(self):
        shared = reel("shared-for-other-accounts", 100, "caption")
        with patch.dict(os.environ, {"APIFY_TOKEN": "", "APIFY_TOKENS": ""}), \
             patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery") as discovery:
            candidates = main._account_discovery_candidates(
                config(), [shared], {shared["shortCode"]}, rotation_index=0,
                local_posted=set(),
            )
        self.assertEqual([item["id"] for item in candidates], [shared["shortCode"]])
        discovery.assert_not_called()

    def test_consumed_shared_pool_falls_back_to_apify_when_meta_refresh_is_empty(self):
        stale = reel("already-used", 100, "caption")
        fresh = reel("fresh-from-apify", 90, "caption")
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery, \
             patch.object(main, "_fetch_apify_reels_with_retry", return_value=[fresh]) as apify:
            candidates = main._account_discovery_candidates(
                config(), [stale], {stale["shortCode"]}, rotation_index=3,
                local_posted={stale["shortCode"]},
            )
        self.assertEqual([item["id"] for item in candidates], [fresh["shortCode"]])
        discovery.assert_called_once_with(config(), 3, {stale["shortCode"]})
        apify.assert_called_once_with(config(), 3)

    def test_expired_shared_url_is_refreshed_through_apify_fallback(self):
        old = {**reel("reuse-me", 80, "caption"),
               "videoUrl": "https://media.example.test/expired-old.mp4"}
        fresh = {**reel("reuse-me", 80, "caption"),
                 "videoUrl": "https://media.example.test/fresh-new.mp4"}
        with patch.object(main.reel_selection, "validate_public_mp4",
                          side_effect=lambda url: "fresh-new" in url), \
             patch.object(main, "_fetch_business_discovery", return_value=[]), \
             patch.object(main, "_fetch_apify_reels_with_retry", return_value=[fresh]) as apify:
            candidates = main._account_discovery_candidates(
                config(), [old], set(), rotation_index=1, local_posted=set(),
            )
        self.assertEqual([item["url"] for item in candidates], [fresh["videoUrl"]])
        apify.assert_called_once_with(config(), 1)

    def test_consumed_shared_pool_never_reuses_reel_already_posted_by_account(self):
        from dataclasses import replace
        shared = reel("already-on-this-account", 100, "caption")
        no_apify = replace(config(), apify_token="")
        with patch.dict(os.environ, {"APIFY_TOKEN": "", "APIFY_TOKENS": ""}), \
             patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery:
            candidates = main._account_discovery_candidates(
                no_apify, [shared], {shared["shortCode"]}, rotation_index=0,
                local_posted={shared["shortCode"]},
            )
        self.assertEqual(candidates, [])
        discovery.assert_called_once()

    def test_meta_shortfall_is_supplemented_with_deduped_apify_results(self):
        meta = [reel("meta-one", 100, "caption")]
        duplicate = {**reel("meta-one", 100, "caption"),
                     "videoUrl": "https://media.example.test/duplicate.mp4"}
        apify = [duplicate, reel("apify-two", 90, "caption")]
        with patch.object(main, "_fetch_business_discovery", return_value=meta) as discovery, \
             patch.object(main, "_fetch_apify_reels", return_value=apify) as fetch:
            items = main.fetch_trending_reels(config(), supplement=True, min_candidates=5)
        self.assertEqual([item["shortCode"] for item in items], ["meta-one", "apify-two"])
        self.assertEqual(items[0]["videoUrl"], meta[0]["videoUrl"])
        discovery.assert_called_once_with(config(), 0, None)
        fetch.assert_called_once_with(config(), 0)

    def test_apify_fallback_retries_transient_error_with_rotated_order(self):
        with patch.object(main, "_fetch_apify_reels", side_effect=[
            main.PipelineError("Apify HTTP 408: timed out"),
            [reel("after-retry", 1, "caption")],
        ]) as fetch, patch.object(main.time, "sleep") as sleep:
            items = main._fetch_apify_reels_with_retry(config(), rotation_index=2)
        self.assertEqual([item["shortCode"] for item in items], ["after-retry"])
        self.assertEqual([call.args[1] for call in fetch.call_args_list], [2, 3])
        sleep.assert_called_once_with(main.APIFY_TRANSIENT_RETRY_DELAYS[0])

    def test_apify_fallback_does_not_retry_monthly_hard_limit(self):
        error = main.PipelineError("Apify monthly usage hard limit exceeded for all configured tokens.")
        with patch.object(main, "_fetch_apify_reels", side_effect=error) as fetch, \
             patch.object(main.time, "sleep") as sleep:
            with self.assertRaises(main.PipelineError):
                main._fetch_apify_reels_with_retry(config())
        fetch.assert_called_once()
        sleep.assert_not_called()

    def test_run_apify_retries_transport_timeout(self):
        class Response:
            status_code = 200
            def json(self):
                return [{"id": "ok"}]
        with patch.dict(os.environ, {"APIFY_TOKENS": ""}, clear=False), \
             patch.object(main, "_apify_exhausted", set()), \
             patch.object(main.requests, "post", side_effect=[
                 main.requests.Timeout("slow"), Response()
             ]) as post, patch.object(main.time, "sleep") as sleep:
            result = main._run_apify(config(), {
                "directUrls": ["https://www.instagram.com/example/reels/"],
                "resultsType": "posts",
            })
        self.assertEqual(result, [{"id": "ok"}])
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(main.APIFY_TRANSIENT_RETRY_DELAYS[0])

    def test_account_selection_rotates_and_validates_only_bounded_candidates(self):
        items = [reel(f"candidate-{index}", 100 - index, "caption") for index in range(8)]
        with patch.dict(os.environ, {"ACCOUNT_ID": "account_1"}), \
             patch.object(main.reel_selection, "validate_public_mp4", return_value=True) as validate_one:
            first = main._account_discovery_candidates(config(), items, set(), rotation_index=0)
        with patch.dict(os.environ, {"ACCOUNT_ID": "account_2"}), \
             patch.object(main.reel_selection, "validate_public_mp4", return_value=True) as validate_two:
            second = main._account_discovery_candidates(config(), items, set(), rotation_index=0)
        self.assertEqual([item["id"] for item in first],
                         ["candidate-0", "candidate-1", "candidate-2", "candidate-3", "candidate-4"])
        self.assertEqual([item["id"] for item in second],
                         ["candidate-1", "candidate-2", "candidate-3", "candidate-4", "candidate-5"])
        self.assertEqual(validate_one.call_count, main.MAX_SWAP_CANDIDATES)
        self.assertEqual(validate_two.call_count, main.MAX_SWAP_CANDIDATES)

    def test_shared_discovery_transient_failure_retries_then_writes_empty_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "discovered_reels.json"
            with patch.object(main.Config, "from_env", return_value=config()), \
                 patch.object(main, "_all_history_source_ids", return_value=set()), \
                 patch.object(main, "fetch_trending_reels", side_effect=main.PipelineError(
                     "Apify HTTP 503 Service Unavailable"
                 )) as fetch, \
                 patch.object(main.time, "sleep") as sleep:
                main.discover_reels(output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [])
            self.assertEqual(fetch.call_count, main.DISCOVERY_ATTEMPTS)
            self.assertEqual(sleep.call_count, main.DISCOVERY_ATTEMPTS - 1)

    def test_probe_reel_duration_retries_timeouts_and_reads_duration(self):
        from subprocess import TimeoutExpired
        completed = type("Completed", (), {
            "returncode": 0,
            "stdout": json.dumps({"streams": [{"codec_type": "video", "duration": "14.25"}],
                                  "format": {"duration": "14.25"}}),
        })()
        with patch.object(main.shutil, "which", return_value="ffprobe"), \
             patch.object(main.subprocess, "run", side_effect=[
                 TimeoutExpired("ffprobe", 30), TimeoutExpired("ffprobe", 25), completed
             ]) as run, \
             patch.object(main.time, "sleep") as sleep:
            duration = main._probe_reel_duration("https://media.example.test/reel.mp4")
        self.assertAlmostEqual(duration, 14.25)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_permalink_resolution_retries_canonical_post_path(self):
        with patch.object(main, "_resolve_permalink_video", side_effect=[
            main.PipelineError("rate limited"),
            main.PipelineError("rate limited"),
            "https://media.example.test/resolved.mp4",
        ]) as resolve, patch.object(main.time, "sleep"):
            url = main._resolve_permalink_or_empty("https://www.instagram.com/reel/DhLVjNwCmZQ/")
        self.assertEqual(url, "https://media.example.test/resolved.mp4")
        self.assertEqual(resolve.call_args_list[0].args[0], "https://www.instagram.com/reel/DhLVjNwCmZQ/")
        self.assertEqual(resolve.call_args_list[2].args[0], "https://www.instagram.com/p/DhLVjNwCmZQ/")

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
                patch.object(main, "_upload_video_to_github_release",
                             return_value=("https://cdn.example.test/final.mp4", 1234)),
                patch.object(main, "create_ig_reel_container", return_value="container-id") as create,
                patch.object(main, "wait_for_ig_container"),
                patch.object(main, "publish_ig_reel", return_value="published-id"),
                patch.object(main, "_delete_release_asset") as delete_asset,
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}),
            ):
                result = main.run_pipeline(config(), history_path)

            self.assertEqual(result, "published-id")
            delete_asset.assert_called_once_with("test-token", 1234)
            self.assertEqual(swap.call_count, 2)
            prepare_identity.assert_called_once()
            self.assertEqual(swap.call_args_list[0].kwargs["identity_image_path"], identity_path)
            self.assertEqual(swap.call_args_list[1].kwargs["identity_image_path"], identity_path)
            self.assertEqual(
                create.call_args.args[2],
                main.build_seo_caption(False, "Follow @another.creator for more #reels", 1),
            )
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["skipped"][0]["source_id"], "face-fail")
            self.assertEqual(history["skipped"][0]["status"], "skipped_no_face")
            self.assertEqual(history["posted"][0]["source_id"], "face-pass")

    def test_release_asset_delete_failure_does_not_fail_successful_publish(self):
        candidate = reel("delete-warning", 100, "A reel")
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "fetch_trending_reels", return_value=[candidate]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "_prepare_identity_image", return_value=Path(temp) / "identity.png"),
                patch.object(main, "swap_face", return_value=""),
                patch.object(main, "_upload_video_to_github_release",
                             return_value=("https://cdn.example.test/final.mp4", 77)),
                patch.object(main, "create_ig_reel_container", return_value="container"),
                patch.object(main, "wait_for_ig_container"),
                patch.object(main, "publish_ig_reel", return_value="published"),
                patch.object(main, "_delete_release_asset", side_effect=main.PipelineError("HTTP 403")),
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}),
            ):
                self.assertEqual(main.run_pipeline(config(), history_path), "published")

    def test_token_age_reminder_and_fingerprint_reset(self):
        token = "token-one"
        first_seen = datetime(2026, 1, 1, tzinfo=timezone.utc)
        history = {
            "token_fingerprint": hashlib.sha256(token.encode()).hexdigest()[:16],
            "token_first_seen_at": first_seen.isoformat(),
        }
        now = first_seen + timedelta(days=50)
        with tempfile.TemporaryDirectory() as temp:
            summary = Path(temp) / "summary.md"
            with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}):
                self.assertEqual(main.track_instagram_token_age(history, token, now), 50)
            self.assertIn("Your IG_ACCESS_TOKEN is 50 days old", summary.read_text(encoding="utf-8"))

        new_token = "token-two"
        reset_at = now + timedelta(minutes=1)
        self.assertEqual(main.track_instagram_token_age(history, new_token, reset_at), 0)
        self.assertEqual(history["token_fingerprint"], hashlib.sha256(new_token.encode()).hexdigest()[:16])
        self.assertEqual(history["token_first_seen_at"], reset_at.isoformat())

    def test_hf_token_list_rotates_and_quota_retries_next_token(self):
        self.assertEqual(main.hf_pipeline.parse_hf_tokens("hf_one, hf_two\nhf_three"),
                         ["hf_one", "hf_two", "hf_three"])
        quota = main.hf_pipeline.HFSpaceQuotaError("ZeroGPU quota exceeded")
        observed = []
        next_indices = []
        with tempfile.TemporaryDirectory() as temp:
            candidate = Path(temp) / "fixture.mp4"
            identity = Path(temp) / "fixture.png"
            candidate.write_bytes(b"video")
            identity.write_bytes(b"image")
            final_path = Path(temp) / "final.mp4"
            final_path.write_bytes(b"final")
            with patch.dict(os.environ, {"HF_TOKEN": "hf_one,\nhf_two"}), \
                 patch.object(main, "_download_hf_input", return_value=candidate), \
                 patch.object(main, "_require_audible_audio"), \
                 patch.object(main, "_local_worker_api_base", return_value="http://127.0.0.1:8000"), \
                 patch.object(main.hf_pipeline, "run_space_pipeline", side_effect=[
                     quota, (final_path, False)
                 ]) as run_space, \
                 patch.object(main.hf_pipeline, "copy_final_video", return_value=Path("static/output.mp4")):
                c = config()
                main.swap_face("https://media.example.test/source.mp4", "https://face.example.test/id.png",
                               c, identity_image_path=identity, hf_token_index=1,
                               hf_token_index_callback=next_indices.append)
        observed.extend(call.kwargs["token"] for call in run_space.call_args_list)
        self.assertEqual(observed, ["hf_two", "hf_one"])
        self.assertEqual(next_indices, [0, 1])

    def test_permalink_format_requires_video_and_audio_and_skips_dash_video_only(self):
        import sys
        import types
        captured = {}
        info_box = {}

        class FakeYDL:
            def __init__(self, options):
                self.options = options
                captured["options"] = options
            def __enter__(self): return self
            def __exit__(self, *exc): return False
            def extract_info(self, url, download=False): return info_box["info"]

        fake_module = types.SimpleNamespace(YoutubeDL=FakeYDL)
        with patch.dict(sys.modules, {"yt_dlp": fake_module}):
            info_box["info"] = {"formats": [
                {"url": "https://cdn.example.test/dash-video.mp4", "vcodec": "avc1",
                 "acodec": "none", "ext": "mp4"},
                {"url": "https://cdn.example.test/audio-only.m4a", "vcodec": "none",
                 "acodec": "mp4a", "ext": "m4a"},
                {"url": "https://cdn.example.test/progressive.mp4", "vcodec": "avc1",
                 "acodec": "mp4a", "ext": "mp4"},
            ]}
            resolved = main._resolve_permalink_video("https://www.instagram.com/reel/DhLVjNwCmZQ/")
            self.assertEqual(resolved, "https://cdn.example.test/progressive.mp4")
            self.assertEqual(
                captured["options"]["format"],
                "best[ext=mp4][vcodec!=none][acodec!=none]/best[vcodec!=none][acodec!=none]",
            )
            # A video-only DASH stream (acodec == "none") must never be selected.
            info_box["info"] = {
                "url": "https://cdn.example.test/dash-video.mp4",
                "vcodec": "avc1", "acodec": "none", "ext": "mp4",
                "formats": [{"url": "https://cdn.example.test/dash-video.mp4",
                             "vcodec": "avc1", "acodec": "none", "ext": "mp4"}],
            }
            with self.assertRaisesRegex(main.PipelineError, "no direct HTTPS video\\+audio URL"):
                main._resolve_permalink_video("https://www.instagram.com/reel/DhLVjNwCmZQ/")

    def test_audible_audio_requirement_rejects_missing_stream_and_silent_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            candidate = Path(temp) / "candidate.mp4"
            candidate.write_bytes(b"placeholder")
            with patch.object(main, "_require_audio_tools", return_value=("ffprobe", "ffmpeg")), \
                 patch.object(main, "_has_audio_stream", return_value=False) as has_audio, \
                 patch.object(main, "_mean_audio_volume_db") as volume:
                with self.assertRaisesRegex(main.PipelineError, "no audible audio track"):
                    main._require_audible_audio(candidate)
                has_audio.assert_called_once()
                volume.assert_not_called()
            for level in (-70.0, -65.0, float("nan"), None):
                with self.subTest(mean_volume=level), \
                     patch.object(main, "_require_audio_tools", return_value=("ffprobe", "ffmpeg")), \
                     patch.object(main, "_has_audio_stream", return_value=True), \
                     patch.object(main, "_mean_audio_volume_db", return_value=level):
                    with self.assertRaisesRegex(main.PipelineError, "no audible audio track"):
                        main._require_audible_audio(candidate)
            with patch.object(main, "_require_audio_tools", return_value=("ffprobe", "ffmpeg")), \
                 patch.object(main, "_has_audio_stream", return_value=True), \
                 patch.object(main, "_mean_audio_volume_db", return_value=-16.0):
                main._require_audible_audio(candidate)

    def test_audio_probes_parse_stream_type_and_mean_volume(self):
        class Completed:
            def __init__(self, returncode, stdout="", stderr=""):
                self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

        with patch.object(main.subprocess, "run", return_value=Completed(
            0, stdout=json.dumps({"streams": [{"codec_type": "video"}]})
        )) as run:
            self.assertFalse(main._has_audio_stream(Path("candidate.mp4"), ffprobe="ffprobe"))
            self.assertIn("-select_streams", run.call_args.args[0])
        with patch.object(main.subprocess, "run", return_value=Completed(
            0, stdout=json.dumps({"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]})
        )):
            self.assertTrue(main._has_audio_stream(Path("candidate.mp4"), ffprobe="ffprobe"))
        with patch.object(main.subprocess, "run", return_value=Completed(
            0, stderr="[Parsed_volumedetect_0] mean_volume: -70.5 dB\nmax_volume: -3.0 dB"
        )):
            self.assertAlmostEqual(
                main._mean_audio_volume_db(Path("candidate.mp4"), ffmpeg="ffmpeg"), -70.5)
        with patch.object(main.subprocess, "run", return_value=Completed(
            0, stderr="[Parsed_volumedetect_0] mean_volume: -inf dB"
        )):
            self.assertIsNone(main._mean_audio_volume_db(Path("candidate.mp4"), ffmpeg="ffmpeg"))

    def test_swap_face_validates_source_and_final_output_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            identity = root / "identity.png"
            identity.write_bytes(b"identity")
            c = replace(config(), swap_provider="local",
                        swap_api_url="http://127.0.0.1:8000/swap", swap_api_key="swap-key")
            with patch.object(main, "BASE_DIR", root), \
                 patch.object(main, "_download_hf_input", return_value=source), \
                 patch.object(main, "_require_audible_audio",
                              side_effect=main.PipelineError(main.NO_AUDIBLE_AUDIO_MESSAGE)) as check, \
                 patch.object(main.hf_pipeline, "run_space_pipeline") as run:
                with self.assertRaisesRegex(main.PipelineError, "no audible audio track"):
                    main.swap_face("https://media.example.test/source.mp4",
                                   "https://face.example.test/id.png", c,
                                   identity_image_path=identity)
                check.assert_called_once_with(source, "Source Reel")
                run.assert_not_called()

            static_output = root / "static" / "output.mp4"
            with patch.object(main, "BASE_DIR", root), \
                 patch.object(main, "_download_hf_input", return_value=source), \
                 patch.object(main, "_require_audible_audio", side_effect=[
                     None, main.PipelineError(main.NO_AUDIBLE_AUDIO_MESSAGE)
                 ]) as check, \
                 patch.object(main.hf_pipeline, "run_space_pipeline",
                              return_value=(static_output, False)) as run:
                with self.assertRaisesRegex(main.PipelineError, "no audible audio track"):
                    main.swap_face("https://media.example.test/source.mp4",
                                   "https://face.example.test/id.png", c,
                                   identity_image_path=identity)
                self.assertEqual(check.call_count, 2)
                self.assertEqual(check.call_args_list[0].args, (source, "Source Reel"))
                self.assertEqual(check.call_args_list[1].args, (static_output, "Swapped Reel"))
                run.assert_called_once()

    def test_audio_less_candidate_is_skipped_and_next_candidate_publishes(self):
        silent = reel("silent-reel", 100, "A reel #style")
        audible = reel("audible-reel", 90, "Another reel #style")
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            identity_path = Path(temp) / "identity.png"
            with (
                patch.object(main, "_validate_instagram_token_at_start"),
                patch.object(main, "fetch_trending_reels", return_value=[silent, audible]),
                patch.object(main.reel_selection, "validate_public_mp4", return_value=True),
                patch.object(main, "_prepare_identity_image", return_value=identity_path),
                patch.object(main, "swap_face", side_effect=[
                    main.PipelineError(main.NO_AUDIBLE_AUDIO_MESSAGE),
                    "https://swap.example.test/output.mp4",
                ]) as swap,
                patch.object(main, "_upload_video_to_github_release",
                             return_value=("https://cdn.example.test/final.mp4", 1234)),
                patch.object(main, "create_ig_reel_container", return_value="container-id"),
                patch.object(main, "wait_for_ig_container"),
                patch.object(main, "publish_ig_reel", return_value="published-id"),
                patch.object(main, "_delete_release_asset"),
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}),
            ):
                result = main.run_pipeline(config(), history_path)
            self.assertEqual(result, "published-id")
            self.assertEqual(swap.call_count, 2)
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history["skipped"][0]["source_id"], "silent-reel")
            self.assertEqual(history["skipped"][0]["status"], main.FACE_SWAP_FAILURE_STATUS)
            self.assertEqual(history["skipped"][0]["reason"], "no_audible_audio")
            self.assertEqual(history["posted"][0]["source_id"], "audible-reel")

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

    def test_dynamic_captions_follow_source_vibe_and_rotate_between_posts(self):
        festive = main.build_seo_caption(seed="Saree festive ethnic wear", post_number=21)
        festive_next = main.build_seo_caption(seed="Saree festive ethnic wear", post_number=22)
        street = main.build_seo_caption(seed="denim streetwear casual", post_number=23)
        beauty = main.build_seo_caption(seed="GRWM skincare makeup", post_number=24,
                                        persona="beauty lifestyle")
        self.assertNotEqual(festive, festive_next)
        self.assertNotEqual(festive_next, street)
        self.assertIn("saree", festive.casefold())
        self.assertIn("streetwear", street.casefold())
        self.assertIn("grwm", beauty.casefold())
        for caption in (festive, festive_next, street, beauty):
            tags = [word for word in caption.split() if word.startswith("#")]
            self.assertGreaterEqual(len(tags), 3)
            self.assertLessEqual(len(tags), 5)
            self.assertIn("#OOTDIndia", tags)
            self.assertNotIn("#VirtualCreator", tags)

    def test_caption_strips_mentions_preserves_safe_hashtags_and_falls_back(self):
        self.assertEqual(main.clean_caption("New look by @creator! #fashion #reels"),
                         "New look by #fashion #reels")
        self.assertEqual(main.clean_caption("@creator.one"), "New reel ✨ #reels")
        self.assertEqual(main.clean_caption("Contact jane@example.com #style"),
                         "Contact jane@example.com #style")


if __name__ == "__main__":
    unittest.main()

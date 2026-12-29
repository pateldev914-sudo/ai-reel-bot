import base64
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
    def test_discovery_uses_only_meta_business_discovery(self):
        with patch.object(main, "_fetch_business_discovery",
                          return_value=[reel("ok", 1, "caption")]) as discovery:
            items = main.fetch_trending_reels(config())
        self.assertEqual(items[0]["shortCode"], "ok")
        discovery.assert_called_once_with(config(), 0, None)

    def test_apify_integration_is_removed(self):
        source = (main.BASE_DIR / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("apify", source.casefold())
        for name in ("_run_apify", "_fetch_apify_reels", "_apify_tokens",
                     "apify_input", "APIFY_TOKEN"):
            self.assertFalse(hasattr(main, name), name)

    def test_failed_shared_discovery_does_not_repeat_discovery_per_account(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(os.environ, {"SHARED_DISCOVERY_FAILED": "true", "DISCOVERED_REELS_PATH": ""}), \
             patch.object(main, "_validate_instagram_token_at_start"), \
             patch.object(main, "fetch_trending_reels") as fetch:
            with self.assertRaisesRegex(main.PipelineError, "refusing repeated"):
                main.run_pipeline(config(), Path(temp) / "history.json")
            fetch.assert_not_called()

    def test_consumed_shared_pool_refreshes_meta_for_account(self):
        stale = reel("already-used", 100, "caption")
        fresh = reel("fresh-from-meta", 90, "caption")
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[fresh]) as discovery, \
             patch.object(main, "fetch_trending_reels") as feed_path:
            candidates = main._account_discovery_candidates(
                config(), [stale], {stale["shortCode"]}, rotation_index=3
            )
        self.assertEqual([item["id"] for item in candidates], [fresh["shortCode"]])
        discovery.assert_called_once_with(config(), 3, {stale["shortCode"]})
        feed_path.assert_not_called()

    def test_consumed_shared_pool_never_reuses_candidate_claimed_by_another_account(self):
        shared = reel("shared-for-other-accounts", 100, "caption")
        fresh = reel("fresh-global-only", 90, "caption")
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery",
                          return_value=[fresh, shared]) as discovery:
            candidates = main._account_discovery_candidates(
                config(), [shared], {shared["shortCode"]}, rotation_index=0,
            )
        self.assertEqual([item["id"] for item in candidates], [fresh["shortCode"]])
        discovery.assert_called_once_with(config(), 0, {shared["shortCode"]})

    def test_consumed_shared_pool_with_empty_meta_refresh_returns_no_candidates(self):
        stale = reel("already-used", 100, "caption")
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery, \
             patch.object(main, "fetch_trending_reels") as feed_path:
            candidates = main._account_discovery_candidates(
                config(), [stale], {stale["shortCode"]}, rotation_index=3,
            )
        self.assertEqual(candidates, [])
        discovery.assert_called_once_with(config(), 3, {stale["shortCode"]})
        feed_path.assert_not_called()

    def test_expired_shared_url_is_refreshed_through_meta_refresh(self):
        old = {**reel("reuse-me", 80, "caption"),
               "videoUrl": "https://media.example.test/expired-old.mp4"}
        fresh = {**reel("reuse-me", 80, "caption"),
                 "videoUrl": "https://media.example.test/fresh-new.mp4"}
        with patch.object(main.reel_selection, "validate_public_mp4",
                          side_effect=lambda url: "fresh-new" in url), \
             patch.object(main, "_fetch_business_discovery", return_value=[fresh]) as discovery:
            candidates = main._account_discovery_candidates(
                config(), [old], set(), rotation_index=1,
            )
        self.assertEqual([item["url"] for item in candidates], [fresh["videoUrl"]])
        discovery.assert_called_once_with(config(), 1, set())

    def test_consumed_shared_pool_never_reuses_reel_already_posted_by_account(self):
        shared = reel("already-on-this-account", 100, "caption")
        with patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
             patch.object(main, "_fetch_business_discovery", return_value=[]) as discovery:
            candidates = main._account_discovery_candidates(
                config(), [shared], {shared["shortCode"]}, rotation_index=0,
            )
        self.assertEqual(candidates, [])
        discovery.assert_called_once_with(config(), 0, {shared["shortCode"]})

    def test_meta_shortfall_returns_only_business_discovery_results(self):
        meta = [reel("meta-one", 100, "caption")]
        with patch.object(main, "_fetch_business_discovery", return_value=meta) as discovery:
            items = main.fetch_trending_reels(config(), supplement=True, min_candidates=5)
        self.assertEqual([item["shortCode"] for item in items], ["meta-one"])
        self.assertEqual(items[0]["videoUrl"], meta[0]["videoUrl"])
        discovery.assert_called_once_with(config(), 0, None)
        self.assertFalse(hasattr(main, "_fetch_apify_reels"))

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

    def test_shared_discovery_failure_writes_empty_snapshot_without_retries(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "discovered_reels.json"
            with patch.object(main.Config, "from_env", return_value=config()), \
                 patch.object(main, "_all_history_source_ids", return_value=set()), \
                 patch.object(main, "fetch_trending_reels", side_effect=main.PipelineError(
                     "Business Discovery failed"
                 )) as fetch, \
                 patch.object(main.time, "sleep") as sleep:
                main.discover_reels(output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [])
            self.assertEqual(fetch.call_count, 1)
            sleep.assert_not_called()

    def test_discover_reels_writes_up_to_32_globally_unposted_candidates(self):
        normalized = []
        for index in range(40):
            raw = {
                "id": f"id-{index}",
                "shortcode": f"code{index}",
                "permalink": f"https://www.instagram.com/reel/code{index}/",
                "media_type": "VIDEO",
                "media_product_type": "REELS",
                "media_url": f"https://media.example.test/code{index}.mp4",
                "caption": "Style",
                "like_count": 100 - index,
                "comments_count": 3,
                "timestamp": "2026-12-20T16:32:00+0000",
            }
            item = reel(f"code{index}", 100 - index, "Style")
            item.update({"id": raw["id"], "videoDuration": 12, "raw": raw})
            normalized.append(item)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "discovered_reels.json"
            with patch.object(main.Config, "from_env", return_value=config()), \
                 patch.object(main, "_all_history_source_ids", return_value={"code0"}), \
                 patch.object(main, "_load_claim_ids", return_value={"claimedcode"}), \
                 patch.object(main, "fetch_trending_reels", return_value=normalized) as fetch:
                main.discover_reels(output)
            stored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(main.DISCOVERY_TARGET_ITEMS, 32)
        self.assertEqual(len(stored), 32)
        codes = {item["shortCode"] for item in stored}
        self.assertEqual(len(codes), 32)
        self.assertNotIn("code0", codes)
        posted = fetch.call_args.kwargs["posted_ids"]
        self.assertIn("code0", posted)
        self.assertIn("claimedcode", posted)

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
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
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
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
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
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GITHUB_ACTIONS": "",
                                         "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}),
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

    def test_caption_engine_pools_personas_and_rotating_hashtags(self):
        hooks = [hook for persona in main.CAPTION_PERSONAS for hook in main.CAPTION_HOOKS[persona]]
        self.assertGreaterEqual(len(hooks), 50)
        self.assertEqual(len(hooks), len(set(hooks)))
        self.assertGreaterEqual(len(main.CAPTION_CTAS), 30)
        self.assertEqual(len(main.CAPTION_CTAS), len(set(main.CAPTION_CTAS)))
        self.assertGreaterEqual(len(main.INDIAN_HASHTAGS), 80)
        self.assertGreaterEqual(
            len({tag.casefold() for tag in main.INDIAN_HASHTAGS}), 80)
        self.assertNotIn("#VirtualCreator", main.INDIAN_HASHTAGS)
        self.assertEqual(main.CAPTION_HISTORY_FILENAME, "caption_history.json")
        for persona in ("ethnic", "dance", "ootd", "glam"):
            self.assertIn(persona, main.CAPTION_HOOKS)
            self.assertIn(persona, main.CAPTION_PERSONA_HASHTAGS)

        self.assertEqual(main.detect_caption_persona("festive saree lehenga"), "ethnic")
        self.assertEqual(main.detect_caption_persona("dance cover hookstep beat"), "dance")
        self.assertEqual(main.detect_caption_persona("streetwear denim aesthetic"), "ootd")
        self.assertEqual(main.detect_caption_persona("GRWM soft glam makeup"), "glam")
        self.assertEqual(main.detect_caption_persona("", "Desi Glam"), "glam")
        self.assertEqual(main.detect_caption_persona("", "Aesthetic OOTD"), "ootd")
        self.assertEqual(main.detect_caption_persona("", "Dance/Vibe"), "dance")
        self.assertEqual(main.detect_caption_persona("", "Ethnic/Traditional"), "ethnic")

        seeds = {
            "ethnic": "saree festive ethnic look",
            "dance": "dance cover trending beat vibe",
            "ootd": "streetwear denim casual outfit",
            "glam": "GRWM soft glam makeup skincare",
        }
        seen_hooks, seen_ctas, seen_sets, seen_captions = set(), set(), set(), set()
        for persona, seed in seeds.items():
            for attempt in range(12):
                package = main.build_caption_package(
                    is_collab=(attempt % 5 == 4), seed=seed, post_number=attempt + 1,
                    attempt=attempt,
                )
                self.assertEqual(package["persona"], persona)
                tags = package["hashtags"]
                self.assertGreaterEqual(len(tags), 4)
                self.assertLessEqual(len(tags), 5)
                self.assertEqual(len(tags), len({tag.casefold() for tag in tags}))
                self.assertIn("#OOTDIndia", tags)
                self.assertNotIn("#VirtualCreator", tags)
                self.assertNotIn("@", package["caption"])
                if attempt % 5 == 4:
                    self.assertIn("\nAI virtual creator styling showcase\n", package["caption"])
                seen_hooks.add(package["hook"])
                seen_ctas.add(package["cta"])
                seen_sets.add("|".join(sorted(tag.casefold() for tag in tags)))
                seen_captions.add(package["caption"])
        self.assertGreaterEqual(len(seen_hooks), 10)
        self.assertGreaterEqual(len(seen_ctas), 12)
        self.assertGreaterEqual(len(seen_sets), 30)
        self.assertGreaterEqual(len(seen_captions), 40)

    def test_caption_history_prevents_cross_account_duplicates_and_is_idempotent(self):
        seed = "streetwear denim aesthetic street style"
        pure = main.build_seo_caption(False, seed, 1)
        with tempfile.TemporaryDirectory() as temp:
            history_file = Path(temp) / "caption_history.json"
            env = {"GITHUB_ACTIONS": "", "REPO_PAT": "", "GITHUB_TOKEN": "",
                   "CAPTION_HISTORY_PATH": "", "ACCOUNT_ID": ""}
            with patch.dict(os.environ, env):
                captions, hashtag_sets = [], []
                for account_index in range(1, 11):
                    for post_index in range(2):
                        account = f"account_{account_index}"
                        caption = main.build_seo_caption(
                            False, seed, 1, account_id=account,
                            reel_id=f"reel-{account}-{post_index}",
                            history_path=history_file,
                        )
                        lines = caption.splitlines()
                        self.assertNotIn("@", caption)
                        self.assertNotIn("#VirtualCreator", caption)
                        tags = [word for word in lines[-1].split() if word.startswith("#")]
                        self.assertGreaterEqual(len(tags), 4)
                        self.assertLessEqual(len(tags), 5)
                        self.assertEqual(len(tags), len({tag.casefold() for tag in tags}))
                        self.assertIn("#OOTDIndia", tags)
                        captions.append(caption)
                        hashtag_sets.append("|".join(sorted(tag.casefold() for tag in tags)))
                self.assertEqual(captions[0], pure)
                self.assertEqual(len(set(captions)), len(captions))
                self.assertEqual(len(set(hashtag_sets)), len(hashtag_sets))
                stored = main.load_caption_history(history_file)
                self.assertEqual(len(stored["entries"]), 20)
                self.assertEqual(len(stored["captions"]), 20)
                self.assertEqual(len(stored["hashtag_sets"]), 20)
                # Same account + reel id is idempotent and never consumes a new slot.
                again = main.build_seo_caption(
                    False, seed, 1, account_id="account_1",
                    reel_id="reel-account_1-0", history_path=history_file,
                )
                self.assertEqual(again, captions[0])
                self.assertEqual(len(main.load_caption_history(history_file)["entries"]), 20)
                # CAPTION_HISTORY_PATH override selects the same shared local ledger.
                with patch.dict(os.environ, {"CAPTION_HISTORY_PATH": str(history_file)}):
                    via_env = main.build_seo_caption(
                        True, "festive saree styling", 6,
                        account_id="account_1", reel_id="queued-reel-1",
                    )
                    self.assertNotIn(via_env, captions)
                    self.assertNotIn("@", via_env)
                    self.assertIn("AI virtual creator styling showcase", via_env)
                self.assertEqual(len(main.load_caption_history(history_file)["entries"]), 21)
                self.assertTrue(history_file.is_file())

    def test_remote_caption_history_uses_contents_api_compare_and_swap(self):
        env = {"CAPTION_HISTORY_PATH": "", "GITHUB_ACTIONS": "true",
               "GITHUB_TOKEN": "test-token", "REPO_PAT": ""}

        def response(status, payload):
            item = type("Response", (), {"status_code": status, "payload": payload})()
            item.json = lambda: item.payload
            return item

        seed = "festive saree ethnic"
        store = {"content": None, "sha": None, "version": 0}
        race = {"armed": True}

        def fake_get(url, headers=None, params=None, timeout=None):
            self.assertTrue(url.endswith("/contents/caption_history.json"))
            self.assertEqual(params, {"ref": "main"})
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            if store["content"] is None:
                return response(404, {})
            encoded = base64.b64encode(store["content"].encode()).decode()
            return response(200, {"content": encoded, "sha": store["sha"]})

        def fake_put(url, headers=None, **kwargs):
            body = kwargs["json"]
            self.assertTrue(url.endswith("/contents/caption_history.json"))
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            self.assertEqual(body["branch"], "main")
            self.assertNotIn("test-token", str(body))
            if race["armed"]:
                race["armed"] = False
                other = main._empty_caption_history()
                package = main.build_caption_package(False, seed, 1, attempt=0)
                row = {
                    "account_id": "account_2", "reel_id": "race-reel",
                    "post_number": 1, "persona": package["persona"],
                    "caption": package["caption"], "hashtags": list(package["hashtags"]),
                    "caption_key": package["caption_key"], "hashtag_key": package["hashtag_key"],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                other["captions"][row["caption_key"]] = row
                other["hashtag_sets"][row["hashtag_key"]] = row
                other["entries"].append(row)
                store["content"] = json.dumps(other)
                store["version"] += 1
                store["sha"] = f"sha-{store['version']}"
                return response(409, {})
            decoded = json.loads(base64.b64decode(body["content"]).decode())
            if body.get("sha") != store["sha"]:
                return response(409, {})
            store["content"] = json.dumps(decoded)
            store["version"] += 1
            store["sha"] = f"sha-{store['version']}"
            return response(200, {})

        race_package = main.build_caption_package(False, seed, 1, attempt=0)
        with patch.dict(os.environ, env), \
             patch.object(main.requests, "get", side_effect=fake_get) as get, \
             patch.object(main.requests, "put", side_effect=fake_put) as put, \
             patch.object(main.time, "sleep"):
            caption = main.build_seo_caption(
                False, seed, 1, account_id="account_1", reel_id="reel-a")
            self.assertNotEqual(caption, race_package["caption"])
            self.assertGreaterEqual(get.call_count, 2)
            self.assertEqual(put.call_count, 2)
            stored = json.loads(store["content"])
            self.assertEqual(len(stored["entries"]), 2)
            self.assertEqual(len(stored["captions"]), 2)
            self.assertEqual(len(stored["hashtag_sets"]), 2)
            self.assertEqual(stored["entries"][0]["account_id"], "account_2")
            self.assertEqual(stored["entries"][1]["account_id"], "account_1")
            self.assertEqual(stored["entries"][1]["caption"], caption)
            # Same account + reel id returns the committed caption without writing.
            self.assertEqual(main.build_seo_caption(
                False, seed, 1, account_id="account_1", reel_id="reel-a"), caption)
            self.assertEqual(put.call_count, 2)
            # A different account still gets a distinct caption and hashtag set.
            other_caption = main.build_seo_caption(
                False, seed, 1, account_id="account_3", reel_id="reel-c")
            self.assertNotIn(other_caption, {caption, race_package["caption"]})
            final_entries = json.loads(store["content"])["entries"]
            self.assertEqual(len(final_entries), 3)
            self.assertEqual(len({row["caption"] for row in final_entries}), 3)
            self.assertEqual(len({row["hashtag_key"] for row in final_entries}), 3)

    def test_caption_strips_mentions_preserves_safe_hashtags_and_falls_back(self):
        self.assertEqual(main.clean_caption("New look by @creator! #fashion #reels"),
                         "New look by #fashion #reels")
        self.assertEqual(main.clean_caption("@creator.one"), "New reel ✨ #reels")
        self.assertEqual(main.clean_caption("Contact jane@example.com #style"),
                         "Contact jane@example.com #style")

    def test_claim_ledger_blocks_cross_account_reuse_and_releases_transient_claims(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "reel_claims.json"
            with patch.dict(os.environ, {"REEL_CLAIMS_PATH": str(ledger_path),
                                         "GITHUB_ACTIONS": "", "REPO_PAT": "", "GITHUB_TOKEN": ""}):
                aliases = {"abc_123", "999888", "https://www.instagram.com/reel/abc_123/"}
                self.assertTrue(main._claim_reel("abc_123", aliases=aliases, owner="account_1"))
                self.assertEqual(main._load_claim_ids(), {value.casefold() for value in aliases})
                self.assertFalse(main._claim_reel("abc_123", aliases={"abc_123"}, owner="account_2"))
                self.assertFalse(main._claim_reel("999888", aliases={"999888"}, owner="account_2"))
                # A different account can never release someone else's claim.
                main._release_reel_claim("abc_123", aliases=aliases, owner="account_2")
                self.assertIn("abc_123", main._load_claim_ids())
                # The owner releases a claim after a temporary swap failure.
                main._release_reel_claim("abc_123", aliases=aliases, owner="account_1")
                self.assertEqual(main._load_claim_ids(), set())
                self.assertTrue(main._claim_reel("abc_123", aliases={"abc_123"}, owner="account_2"))

    def test_expired_claim_ledger_entries_are_pruned_and_reusable(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "reel_claims.json"
            expired = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            ledger_path.write_text(json.dumps({"version": 1, "claims": {
                "old-reel": {"reel_id": "old-reel", "aliases": ["old-reel"],
                             "owner": "account_1", "expires_at": expired},
            }}), encoding="utf-8")
            with patch.dict(os.environ, {"REEL_CLAIMS_PATH": str(ledger_path),
                                         "GITHUB_ACTIONS": ""}):
                self.assertEqual(main._load_claim_ids(), set())
                self.assertTrue(main._claim_reel("old-reel", aliases={"old-reel"}, owner="account_2"))
                self.assertFalse(main._claim_reel("old-reel", aliases={"old-reel"}, owner="account_1"))
            stored = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["claims"]["old-reel"]["owner"], "account_2")

    def test_remote_claim_ledger_uses_contents_api_compare_and_swap(self):
        env = {"REEL_CLAIMS_PATH": "", "GITHUB_ACTIONS": "true",
               "GITHUB_TOKEN": "test-token", "REPO_PAT": ""}

        def response(status, payload):
            item = type("Response", (), {"status_code": status, "payload": payload})()
            item.json = lambda: item.payload
            return item

        store = {"content": None, "sha": None, "version": 0}
        race = {"armed": True}

        def fake_get(url, headers=None, params=None, timeout=None):
            self.assertTrue(url.endswith("/contents/reel_claims.json"))
            self.assertEqual(params, {"ref": "main"})
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            if store["content"] is None:
                return response(404, {})
            encoded = base64.b64encode(store["content"].encode()).decode()
            return response(200, {"content": encoded, "sha": store["sha"]})

        def fake_put(url, headers=None, **kwargs):
            body = kwargs["json"]
            self.assertTrue(url.endswith("/contents/reel_claims.json"))
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            self.assertEqual(body["branch"], "main")
            self.assertNotIn("test-token", str(body))
            if race["armed"]:
                race["armed"] = False
                other = main._empty_claims_ledger()
                other["claims"]["race-reel"] = {
                    "reel_id": "race-reel", "aliases": ["race-reel"], "owner": "account_2",
                    "expires_at": (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(),
                }
                store["content"] = json.dumps(other)
                store["version"] += 1
                store["sha"] = f"sha-{store['version']}"
            decoded = json.loads(base64.b64decode(body["content"]).decode())
            if store["content"] is None:
                if body.get("sha"):
                    return response(409, {})
                store["content"] = json.dumps(decoded)
                store["version"] += 1
                store["sha"] = f"sha-{store['version']}"
                return response(201, {})
            if body.get("sha") != store["sha"]:
                return response(409, {})
            store["content"] = json.dumps(decoded)
            store["version"] += 1
            store["sha"] = f"sha-{store['version']}"
            return response(200, {})

        with patch.dict(os.environ, env), \
             patch.object(main.requests, "get", side_effect=fake_get) as get, \
             patch.object(main.requests, "put", side_effect=fake_put) as put, \
             patch.object(main.time, "sleep"):
            # First create loses a race with account_2's concurrent claim, re-reads
            # the committed ledger and refuses to duplicate the Reel.
            self.assertFalse(main._claim_reel("race-reel", aliases={"race-reel"}, owner="account_1"))
            self.assertGreaterEqual(get.call_count, 2)
            self.assertEqual(put.call_count, 1)
            # A fresh Reel is claimed atomically, then blocked for other accounts.
            self.assertTrue(main._claim_reel("fresh-reel", aliases={"fresh-reel"}, owner="account_1"))
            self.assertFalse(main._claim_reel("fresh-reel", aliases={"fresh-reel"}, owner="account_2"))
            self.assertIn("fresh-reel", main._load_claim_ids())
            self.assertIn("race-reel", main._load_claim_ids())
            # Owner release writes back with the latest sha.
            main._release_reel_claim("fresh-reel", aliases={"fresh-reel"}, owner="account_1")
            self.assertNotIn("fresh-reel", main._load_claim_ids())
            self.assertIn("race-reel", main._load_claim_ids())

    def test_parallel_accounts_with_shared_discovery_never_publish_same_reel(self):
        first = reel("unique-alpha", 100, "Alpha look #style")
        second = reel("unique-beta", 90, "Beta look #style")
        swapped_reels = []
        published_captions = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifact = root / "discovered_reels.json"
            artifact.write_text(json.dumps([first, second]), encoding="utf-8")
            claims_path = root / "reel_claims.json"
            identity = root / "identity.png"
            for account in ("account_1", "account_2"):
                env = {"DISCOVERED_REELS_PATH": str(artifact),
                       "REEL_CLAIMS_PATH": str(claims_path),
                       "ACCOUNT_ID": account, "CAPTION_HISTORY_PATH": "",
                       "GITHUB_ACTIONS": "", "REPO_PAT": "", "GITHUB_TOKEN": "test-token"}
                with patch.dict(os.environ, env), \
                     patch.object(main, "_validate_instagram_token_at_start"), \
                     patch.object(main, "fetch_trending_reels") as fetch, \
                     patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
                     patch.object(main, "_prepare_identity_image", return_value=identity), \
                     patch.object(main, "swap_face", return_value="") as swap, \
                     patch.object(main, "_upload_video_to_github_release",
                                  return_value=("https://cdn.example.test/final.mp4", 1)), \
                     patch.object(main, "create_ig_reel_container", return_value="container") as create, \
                     patch.object(main, "wait_for_ig_container"), \
                     patch.object(main, "publish_ig_reel", return_value=f"media-{account}"), \
                     patch.object(main, "_delete_release_asset"):
                    result = main.run_pipeline(config(), root / f"history_{account}.json")
                self.assertEqual(result, f"media-{account}")
                fetch.assert_not_called()
                swap.assert_called_once()
                self.assertEqual(swap.call_args.kwargs["account_id"], account)
                swapped_reels.append(swap.call_args.kwargs["reel_id"])
                published_captions.append(create.call_args.args[2])
            self.assertEqual(swapped_reels, ["unique-alpha", "unique-beta"])
            self.assertEqual(len(set(published_captions)), 2)
            caption_history = json.loads((root / "caption_history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(caption_history["entries"]), 2)
            self.assertEqual({row["caption"] for row in caption_history["entries"]},
                             set(published_captions))
            self.assertEqual(len({row["hashtag_key"] for row in caption_history["entries"]}), 2)
            account_one = json.loads((root / "history_account_1.json").read_text(encoding="utf-8"))
            account_two = json.loads((root / "history_account_2.json").read_text(encoding="utf-8"))
            self.assertEqual(account_one["posted"][0]["source_id"], "unique-alpha")
            self.assertEqual(account_two["posted"][0]["source_id"], "unique-beta")
            claims = json.loads(claims_path.read_text(encoding="utf-8"))["claims"]
            self.assertEqual(claims["unique-alpha"]["owner"], "account_1")
            self.assertEqual(claims["unique-beta"]["owner"], "account_2")


if __name__ == "__main__":
    unittest.main()

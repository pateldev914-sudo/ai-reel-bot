import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import account_config
import main


ROOT = Path(__file__).resolve().parents[1]


class DiscoveryWorkflowTests(unittest.TestCase):
    def test_discovery_uses_master_instagram_credentials_without_apify(self):
        workflow = (Path(main.__file__).resolve().parent / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        discovery = workflow.split("  discover-reels:", 1)[1].split("  publish-reel:", 1)[0]
        self.assertIn("IG_USER_ID: ${{ secrets.IG_USER_ID }}", discovery)
        self.assertIn("IG_ACCESS_TOKEN: ${{ secrets.IG_ACCESS_TOKEN }}", discovery)
        self.assertIn("IG_GRAPH_API_VERSION:", discovery)
        self.assertNotIn("Missing GitHub Actions secret: APIFY", workflow)
        self.assertNotIn("apify", workflow.casefold())

    def test_live_config_requires_only_meta_swap_and_identity_settings(self):
        env = {"IG_USER_ID": "123",
               "IG_ACCESS_TOKEN": "EAAexample", "FACE_IMAGE_URL": "https://example.com/face.png",
               "SWAP_API_KEY": "example", "SWAP_API_URL": "https://example.com/swap",
               "ACCOUNT_ID": "account_1"}
        with patch.dict(os.environ, env, clear=True):
            config = main.Config.from_env(live=True)
        self.assertEqual(config.ig_user_id, "123")
        self.assertEqual(config.reel_usernames, main.DEFAULT_REEL_USERNAMES)
        self.assertFalse(hasattr(config, "apify_token"))


class AccountMatrixTests(unittest.TestCase):
    def test_accounts_schema_enables_all_ten_accounts(self):
        accounts = account_config.load_accounts()
        self.assertEqual(list(accounts), [f"account_{i}" for i in range(1, 11)])
        creators = list(main.DEFAULT_REEL_USERNAMES)
        for index, (account_id, config) in enumerate(accounts.items(), start=1):
            self.assertEqual(config["creators"], creators)
            self.assertEqual(config["enabled"], index <= 10)
            self.assertEqual(config["ig_user_id_env"], "IG_USER_ID" if index == 1 else f"IG_USER_ID_{index}")
            self.assertEqual(config["ig_access_token_env"], "IG_ACCESS_TOKEN" if index == 1 else f"IG_ACCESS_TOKEN_{index}")
            self.assertEqual(config["face_image_url_env"], "FACE_IMAGE_URL" if index == 1 else f"FACE_IMAGE_URL_{index}")
            self.assertEqual(config["history_file"], "history.json" if index == 1 else f"history_account_{index}.json")
            self.assertEqual(config["queue_tag"], "ready-queue" if index == 1 else f"ready-queue-{index}")
            self.assertEqual(config["stagger_seconds"], 0 if index == 1 else 30 * (index - 1))
        for index in (8, 9, 10):
            self.assertTrue(accounts[f"account_{index}"]["enabled"])

    def test_account_env_mapping_master_token_fallback_and_history_queue_isolation(self):
        with patch.dict(os.environ, {
            "ACCOUNT_ID": "account_2",
            "IG_USER_ID": "master-user",
            "IG_USER_ID_2": "account-two-user",
            "IG_ACCESS_TOKEN": "master-token",
            "IG_ACCESS_TOKEN_2": "",
            "FACE_IMAGE_URL": "https://example.test/master.png",
            "FACE_IMAGE_URL_2": "https://example.test/two.png",
        }, clear=False):
            selected, account = main.activate_account_environment()
            config = main.Config.from_env(live=False)
            self.assertEqual(selected, "account_2")
            self.assertEqual(config.ig_user_id, "account-two-user")
            self.assertEqual(config.ig_access_token, "master-token")
            self.assertEqual(config.face_image_url, "https://example.test/two.png")
            self.assertEqual(main.selected_history_path(account), ROOT / "history_account_2.json")
            self.assertEqual(os.environ["ACCOUNT_QUEUE_TAG"], "ready-queue-2")

        history_paths = [main.selected_history_path(config) for config in account_config.load_accounts().values()]
        self.assertEqual(len(set(history_paths)), 10)

    def test_queue_lookup_uses_selected_account_release_tag(self):
        response = type("Response", (), {"status_code": 404})()
        with patch.object(main.requests, "get", return_value=response) as get:
            self.assertEqual(main._ready_queue_assets("gh-token", "ready-queue-7"), [])
        self.assertTrue(get.call_args.args[0].endswith("/releases/tags/ready-queue-7"))

    def test_cross_account_history_excludes_posted_and_skipped_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "history_account_2.json").write_text(json.dumps({
                "posted": [{"source_id": "posted-2"}],
                "skipped": [{"source_id": "skipped-2"}],
            }), encoding="utf-8")
            ids = main._all_history_source_ids({"posted": [{"source_id": "posted-1"}]}, directory)
            self.assertEqual(ids, {"posted-1", "posted-2", "skipped-2"})
            assets = [{"id": 1, "name": "collab_posted-2.mp4"}, {"id": 2, "name": "fresh.mp4"}]
            self.assertEqual(main._select_ready_queue_asset(assets, {}, ids), assets[1])

    def test_invalid_other_history_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "history_account_3.json").write_text("{broken", encoding="utf-8")
            with self.assertRaises(main.PipelineError):
                main._all_history_source_ids({}, directory)

    def test_portrait_defaults_and_secret_override(self):
        accounts = account_config.load_accounts()
        self.assertNotIn("face_image_url_default", accounts["account_1"])
        for number in range(2, 11):
            expected = f"https://raw.githubusercontent.com/pateldev914-sudo/ai-reel-bot/main/assets/faces/face_{number}.png"
            self.assertEqual(accounts[f"account_{number}"]["face_image_url_default"], expected)
            self.assertTrue((ROOT / f"assets/faces/face_{number}.png").is_file())
            with patch.dict(os.environ, {f"FACE_IMAGE_URL_{number}": "", "FACE_IMAGE_URL": ""}, clear=False):
                main.activate_account_environment(f"account_{number}")
                self.assertEqual(os.environ["FACE_IMAGE_URL"], expected)
            with patch.dict(os.environ, {f"FACE_IMAGE_URL_{number}": "https://example.test/custom.png"}, clear=False):
                main.activate_account_environment(f"account_{number}")
                self.assertEqual(os.environ["FACE_IMAGE_URL"], "https://example.test/custom.png")

    def test_refresh_token_uses_selected_accounts_credentials_and_env_name(self):
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / "github_env"
            with patch.dict(os.environ, {
                "ACCOUNT_ID": "account_2",
                "IG_USER_ID": "master-user",
                "IG_USER_ID_2": "user-two",
                "IG_ACCESS_TOKEN": "master-token",
                "IG_ACCESS_TOKEN_2": "token-two",
                "FACE_IMAGE_URL_2": "https://example.test/two.png",
                "GITHUB_ENV": str(env_path),
                "IG_APP_ID": "",
                "IG_APP_SECRET": "",
            }, clear=False), \
                 patch.object(main, "_detect_and_validate_token", return_value="facebook") as validate, \
                 patch.object(main, "_instagram_token_remaining_seconds", return_value=30 * 86400):
                self.assertEqual(main.refresh_instagram_token_for_actions(), "token-two")
            validate.assert_called_once_with("token-two", "user-two")
            exported = env_path.read_text(encoding="utf-8")
            self.assertIn("IG_ACCESS_TOKEN=token-two", exported)
            self.assertIn("IG_ACCESS_TOKEN_2=token-two", exported)

    def test_publish_matrix_isolates_account_failures_and_wires_token_refresh(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        publish = workflow.split("  publish-reel:", 1)[1]
        strategy = publish.split("    strategy:", 1)[1].split("    env:", 1)[0]
        self.assertIn("fail-fast: false", strategy)
        self.assertIn("max-parallel: 2", strategy)
        self.assertIn("Pre-flight Instagram token validation & auto-refresh", publish)
        self.assertIn('--refresh-instagram-token --account-id "$ACCOUNT_ID"', publish)
        self.assertIn("REPO_PAT: ${{ secrets.REPO_PAT }}", publish)
        self.assertIn("IG_APP_ID: ${{ secrets.IG_APP_ID }}", publish)
        self.assertIn("IG_APP_SECRET: ${{ secrets.IG_APP_SECRET }}", publish)
        self.assertIn("timeout-minutes: 360", publish)

    def test_publish_jobs_install_ffmpeg_before_audio_verification_and_publish(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        publish = workflow.split("  publish-reel:", 1)[1]
        install = "Install FFmpeg for audio and video verification"
        self.assertIn(install, publish)
        install_position = publish.index(install)
        self.assertLess(
            install_position,
            publish.index("Pre-flight Instagram token validation & auto-refresh"),
        )
        self.assertLess(
            install_position,
            publish.index("Validate live-pipeline secrets before spending runner time"),
        )
        self.assertLess(
            install_position,
            publish.index("Publish queued Reel or automatically generate one"),
        )
        install_step = publish.split(install, 1)[1].split("- name:", 1)[0]
        self.assertIn("if: inputs.dry_run == false || inputs.selection_only", install_step)
        self.assertIn(
            "sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg",
            install_step,
        )
        preflight = publish.split("Validate live-pipeline secrets before spending runner time", 1)[1]
        preflight = preflight.split("- name:", 1)[0]
        self.assertIn('("ffmpeg", "ffprobe")', preflight)
        self.assertIn("shutil.which", preflight)
        selection_preflight = publish.split("Validate selection-only credentials and video probe", 1)[1]
        selection_preflight = selection_preflight.split("- name:", 1)[0]
        self.assertIn('("ffmpeg", "ffprobe")', selection_preflight)
        self.assertNotIn("sudo apt-get", selection_preflight)

    def test_history_commit_step_retries_fetch_rebase_and_push_for_parallel_accounts(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        publish = workflow.split("  publish-reel:", 1)[1]
        self.assertIn("max-parallel: 2", publish)
        self.assertIn("timeout-minutes: 360", publish)
        commit_step = publish.split("Commit account history with rebase retry", 1)[1]
        self.assertIn("git fetch origin main", commit_step)
        self.assertIn("git rebase origin/main", commit_step)
        self.assertIn("git rebase --abort", commit_step)
        self.assertIn("git push origin HEAD:main", commit_step)
        self.assertIn("for attempt in 1 2 3 4 5 6 7 8", commit_step)
        self.assertIn("RANDOM % 3", commit_step)
        self.assertIn("Failed to push account history after eight retries.", commit_step)

    def test_workflow_matrix_resolves_one_account_or_all_enabled_accounts(self):
        single = subprocess.check_output(
            ["python", str(ROOT / "account_config.py"), "--resolve", "account_1"], text=True
        )
        all_enabled = subprocess.check_output(
            ["python", str(ROOT / "account_config.py"), "--resolve", "all"], text=True
        )
        self.assertIn('account_matrix={"account_id":["account_1"]}', single)
        self.assertIn('account_matrix={"account_id":["account_1","account_2","account_3","account_4","account_5","account_6","account_7","account_8","account_9","account_10"]}', all_enabled)
        accounts = account_config.load_accounts()
        accounts["account_2"]["enabled"] = False
        accounts["account_4"]["enabled"] = False
        self.assertEqual(account_config.resolve_target_accounts("all", accounts),
                         ["account_1", "account_3", "account_5", "account_6", "account_7", "account_8", "account_9", "account_10"])
        self.assertEqual(account_config.resolve_target_accounts("account_2", accounts), [])
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        triggers = workflow.split("permissions:", 1)[0]
        self.assertIn("account_config.py --resolve", workflow)
        self.assertIn("--ist-slot", workflow)
        self.assertIn("fromJSON(needs.resolve-accounts.outputs.account_matrix)", workflow)
        self.assertIn("max-parallel: 2", workflow)
        self.assertIn("schedule:", triggers)
        self.assertIn("workflow_dispatch:", triggers)
        self.assertIn('cron: "40 2 * * *"', triggers)
        self.assertIn('cron: "40 5 * * *"', triggers)
        self.assertIn('cron: "40 14 * * *"', triggers)
        self.assertIn('cron: "10 16 * * *"', triggers)

    def test_scheduled_windows_isolate_accounts_and_support_ist_catch_up(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        triggers = workflow.split("permissions:", 1)[0]
        self.assertNotIn("group: auto-instagram-reels\n", workflow)
        publish = workflow.split("  publish-reel:", 1)[1]
        concurrency = publish.split("    concurrency:", 1)[1].split("    strategy:", 1)[0]
        self.assertIn("group: auto-instagram-reels-${{ matrix.account_id }}", concurrency)
        self.assertIn("cancel-in-progress: false", concurrency)
        self.assertIn("Resolve IST catch-up window", workflow)
        self.assertIn('"40 2 * * *"|"40 5 * * *") slot="morning"', workflow)
        self.assertIn('"40 14 * * *"|"10 16 * * *") slot="evening"', workflow)
        self.assertIn("DAILY_IST_SLOT: ${{ needs.resolve-accounts.outputs.ist_slot }}", publish)
        self.assertIn("github.event_name == 'schedule' || (inputs.dry_run == false && inputs.selection_only == false)", publish)
        self.assertIn("github.event_name == 'schedule' || (inputs.dry_run == false && inputs.selection_only == false)", workflow.split("  discover-reels:", 1)[1].split("  publish-reel:", 1)[0])

    def test_ist_catch_up_matrix_skips_accounts_that_already_posted_in_the_window(self):
        from datetime import datetime, timezone
        accounts = account_config.load_accounts()
        now = datetime(2026, 12, 31, 4, 0, tzinfo=timezone.utc)  # 09:30 IST
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "history.json").write_text(json.dumps({
                "posted": [{"source_id": "morning-1", "posted_at": "2026-12-31T03:00:00+00:00"}],
            }), encoding="utf-8")
            (root / "history_account_2.json").write_text(json.dumps({
                "posted": [{"source_id": "old-evening-2", "posted_at": "2026-12-30T16:00:00+00:00"}],
            }), encoding="utf-8")
            (root / "history_account_3.json").write_text(json.dumps({
                "posted": [{"source_id": "tonight-3", "posted_at": "2026-12-31T15:00:00+00:00"}],
            }), encoding="utf-8")
            morning = account_config.resolve_target_accounts("all", accounts, ist_slot="morning", now=now, root=root)
            evening = account_config.resolve_target_accounts("all", accounts, ist_slot="evening", now=now, root=root)
        self.assertNotIn("account_1", morning)
        self.assertIn("account_2", morning)
        self.assertIn("account_3", morning)
        self.assertEqual(len(morning), 9)
        self.assertIn("account_1", evening)
        self.assertNotIn("account_3", evening)
        self.assertEqual(len(evening), 9)

    def test_ist_slot_boundaries_use_the_ist_calendar_day_and_evening_cutoff(self):
        from datetime import datetime, timezone
        ca = account_config
        self.assertEqual(ca.ist_date_for_datetime(datetime(2026, 12, 30, 18, 29, tzinfo=timezone.utc)), "2026-12-30")
        self.assertEqual(ca.ist_date_for_datetime(datetime(2026, 12, 30, 18, 30, tzinfo=timezone.utc)), "2026-12-31")
        self.assertEqual(ca.ist_slot_for_datetime(datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc)), "morning")
        self.assertEqual(ca.ist_slot_for_datetime(datetime(2026, 12, 31, 10, 29, tzinfo=timezone.utc)), "morning")
        self.assertEqual(ca.ist_slot_for_datetime(datetime(2026, 12, 31, 10, 30, tzinfo=timezone.utc)), "evening")
        now = datetime(2026, 12, 31, 15, 0, tzinfo=timezone.utc)  # 20:30 IST
        history = {"posted": [
            {"source_id": "old", "posted_at": "2026-12-30T10:00:00+00:00"},
            {"source_id": "today", "posted_at": "2026-12-31T03:15:00+00:00"},
        ]}
        self.assertEqual(ca.posted_row_in_ist_slot(history, "morning", now)["source_id"], "today")
        self.assertIsNone(ca.posted_row_in_ist_slot(history, "evening", now))
        history["posted"].append({"source_id": "tonight", "posted_at": "2026-12-31T15:00:00+00:00"})
        self.assertEqual(ca.posted_row_in_ist_slot(history, "evening", now)["source_id"], "tonight")

    def test_discovery_backup_html_resolver_extracts_video_versions(self):
        html = (
            '<html><script>{"x":1,"video_versions":[{"type":101,"width":720,'
            '"url":"https:\\/\\/instagram.famd8-1.fna.fbcdn.net\\/o1\\/v\\/reel.mp4?efg=abc"},'
            '{"type":102,"url":"https:\\/\\/cdn.example.test\\/fallback.mp4"}]}</script></html>'
        )
        urls = main._video_urls_from_instagram_html(html)
        self.assertEqual(urls[0], "https://instagram.famd8-1.fna.fbcdn.net/o1/v/reel.mp4?efg=abc")
        self.assertEqual(urls[1], "https://cdn.example.test/fallback.mp4")
        self.assertEqual(main._video_urls_from_instagram_html("<html>login required</html>"), [])

    def test_discovery_falls_back_to_public_html_when_ytdlp_blocks_permalinks(self):
        class Response:
            def __init__(self, status_code, payload):
                self.status_code, self.payload = status_code, payload

            def json(self):
                return self.payload

        media = {
            "id": "18133806046926289",
            "permalink": "https://www.instagram.com/reel/DhLVjNwCmZQ/",
            "media_type": "VIDEO",
            "media_product_type": "REELS",
            "thumbnail_url": "https://scontent.cdninstagram.com/thumb.jpg",
            "caption": "Style",
            "like_count": 23157,
            "comments_count": 237,
            "timestamp": "2026-12-20T16:32:00+0000",
        }
        responses = [Response(200, {"business_discovery": {"media": {"data": [media]}}})] + [
            Response(200, {}) for _ in range(len(main.DEFAULT_REEL_USERNAMES) - 1)
        ]
        with patch.object(main.requests, "get", side_effect=responses), \
             patch.object(main, "_resolve_permalink_video", side_effect=main.PipelineError("yt-dlp blocked")) as ytdlp, \
             patch.object(main, "_resolve_permalink_video_html",
                          return_value="https://instagram.famd8-1.fna.fbcdn.net/o1/v/reel.mp4") as html_resolver, \
             patch.object(main, "_probe_reel_duration", return_value=18.0), \
             patch.object(main, "_probe_reel_audible", return_value=True), \
             patch.object(main.time, "sleep"):
            items = main._fetch_business_discovery(main.Config(
                "local", "", "", "", "", "https://example.test/face.jpg",
                "17841469217595419", "test-token", "v27.0",
            ))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["videoUrl"], "https://instagram.famd8-1.fna.fbcdn.net/o1/v/reel.mp4")
        self.assertEqual(items[0]["shortCode"], "DhLVjNwCmZQ")
        self.assertEqual(items[0]["videoDuration"], 18.0)
        self.assertGreaterEqual(ytdlp.call_count, 1)
        html_resolver.assert_called_once()

    def test_html_resolver_primes_anonymous_session_and_parses_reel_page(self):
        class FakeResponse:
            def __init__(self, status_code, text):
                self.status_code, self.text = status_code, text

        class FakeSession:
            def __init__(self):
                self.headers = {}
                self.cookies = {}
                self.urls = []

            def get(self, url, timeout=None):
                self.urls.append(url)
                if url == "https://www.instagram.com/":
                    self.cookies["csrftoken"] = "csrf-token"
                    return FakeResponse(200, "<html>home</html>")
                if url == "https://www.instagram.com/reel/DhLVjNwCmZQ/":
                    return FakeResponse(200, '<script>{"video_versions":[{"url":"https:\\/\\/cdn.example.test\\/v.mp4?x=1"}]}</script>')
                return FakeResponse(404, "")

        session = FakeSession()
        url = main._resolve_permalink_video_html("https://www.instagram.com/reel/DhLVjNwCmZQ/", session=session)
        self.assertEqual(url, "https://cdn.example.test/v.mp4?x=1")
        self.assertEqual(session.urls[0], "https://www.instagram.com/")
        self.assertEqual(session.urls[1], "https://www.instagram.com/reel/DhLVjNwCmZQ/")
        self.assertEqual(session.headers["x-csrftoken"], "csrf-token")
        self.assertIn("x-ig-app-id", session.headers)

    def test_scheduled_window_guard_skips_already_published_slot_and_allows_other_slot(self):
        from datetime import datetime, timezone
        from test_creator_retry import config, reel
        from datetime import timedelta
        ist = timezone(timedelta(hours=5, minutes=30))
        today_ist = datetime.now(timezone.utc).astimezone(ist).date()
        morning_post = datetime(today_ist.year, today_ist.month, today_ist.day, 9, 0, tzinfo=ist)
        history_row = {"source_id": "already", "source_media_id": "media-1",
                       "instagram_media_id": "media-1", "posted_at": morning_post.isoformat()}
        with tempfile.TemporaryDirectory() as temp:
            history_path = Path(temp) / "history.json"
            history_path.write_text(json.dumps({"posted": [history_row], "skipped": []}), encoding="utf-8")
            with patch.dict(os.environ, {"DAILY_IST_SLOT": "morning", "ACCOUNT_ID": "account_1"}), \
                 patch.object(main, "_validate_instagram_token_at_start"), \
                 patch.object(main, "fetch_trending_reels") as fetch, \
                 patch.object(main, "swap_face") as swap, \
                 self.assertLogs(main.log, level="INFO") as logs:
                result = main.run_pipeline(config(), history_path)
            self.assertEqual(result, "media-1")
            fetch.assert_not_called()
            swap.assert_not_called()
            self.assertTrue(any("skipping this scheduled window" in line for line in logs.output))
            # Another slot later the same IST day is still allowed to publish.
            candidate = reel("fresh-slot-reel", 100, "Alpha look #style")
            with patch.dict(os.environ, {"DAILY_IST_SLOT": "evening", "ACCOUNT_ID": "account_1"}), \
                 patch.object(main, "_validate_instagram_token_at_start"), \
                 patch.object(main, "fetch_trending_reels", return_value=[candidate]) as fetch, \
                 patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
                 patch.object(main, "_prepare_identity_image", return_value=Path(temp) / "identity.png"), \
                 patch.object(main, "swap_face", return_value="") as swap, \
                 patch.object(main, "_upload_video_to_github_release", return_value=("https://cdn.example.test/final.mp4", 1)), \
                 patch.object(main, "create_ig_reel_container", return_value="container"), \
                 patch.object(main, "wait_for_ig_container"), \
                 patch.object(main, "publish_ig_reel", return_value="media-2"), \
                 patch.object(main, "_delete_release_asset"), \
                 patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GITHUB_ACTIONS": "",
                                          "REPO_PAT": "", "CAPTION_HISTORY_PATH": ""}):
                result = main.run_pipeline(config(), history_path)
            self.assertEqual(result, "media-2")
            fetch.assert_called_once()
            swap.assert_called_once()

    def test_shared_discovery_consumption_and_workflow(self):
        import tempfile
        from unittest.mock import patch
        import main
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "discovered_reels.json"
            item = {"shortCode": "fresh", "ownerUsername": main.DEFAULT_REEL_USERNAMES[0],
                    "type": "Video", "videoUrl": "https://example.test/fresh.mp4", "duration": 12}
            path.write_text(json.dumps([item]), encoding="utf-8")
            with patch.dict(os.environ, {"DISCOVERED_REELS_PATH": str(path)}):
                self.assertEqual(main._load_shared_discovery(), [item])
                self.assertEqual(main.choose_reel_candidates(main._load_shared_discovery(), {"fresh"},
                                                              validate_url=False), [])
                self.assertEqual(main.choose_reel_candidates(main._load_shared_discovery(), set(),
                                                              validate_url=False)[0]["id"], "fresh")
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        self.assertIn("  discover-reels:", workflow)
        self.assertIn("actions/upload-artifact@v4", workflow)
        self.assertIn("actions/download-artifact@v4", workflow)
        self.assertIn("needs: [resolve-accounts, discover-reels]", workflow)

    def test_pipeline_uses_shared_candidates_without_live_discovery(self):
        import tempfile
        from unittest.mock import patch
        import main
        from test_creator_retry import config
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifact = root / "discovered_reels.json"
            item = {"shortCode": "fresh", "ownerUsername": main.DEFAULT_REEL_USERNAMES[0],
                    "type": "Video", "videoUrl": "https://example.test/fresh.mp4", "duration": 12}
            artifact.write_text(json.dumps([item]), encoding="utf-8")
            with patch.dict(os.environ, {"DISCOVERED_REELS_PATH": str(artifact)}), \
                 patch.object(main, "_validate_instagram_token_at_start"), \
                 patch.object(main, "fetch_trending_reels") as fetch, \
                 patch.object(main.reel_selection, "validate_public_mp4", return_value=True), \
                 patch.object(main, "_prepare_identity_image", return_value=root / "face.png"), \
                 patch.object(main, "swap_face", return_value=""), \
                 patch.object(main, "_upload_video_to_github_release", return_value=("https://example.test/v.mp4", 1)), \
                 patch.object(main, "create_ig_reel_container", return_value="container"), \
                 patch.object(main, "wait_for_ig_container"), \
                 patch.object(main, "publish_ig_reel", return_value="media"), \
                 patch.object(main, "_delete_release_asset"), \
                 patch.dict(os.environ, {"GITHUB_TOKEN": "test"}):
                self.assertEqual(main.run_pipeline(config(), root / "history.json"), "media")
            fetch.assert_not_called()
            self.assertEqual(json.loads((root / "history.json").read_text())["posted"][0]["source_id"], "fresh")

    def test_notebook_prompts_account_and_uploads_to_its_queue(self):
        notebook = json.loads((ROOT / "colab_batch_generator.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("ACCOUNT_ID = input('Account ID [account_1]: ')", source)
        self.assertIn("accounts.json", source)
        self.assertIn("queue_tag = account['queue_tag']", source)
        self.assertIn("releases/tags/{queue_tag}", source)


class BusinessDiscoveryPermalinkTests(unittest.TestCase):
    def make_config(self):
        return main.Config(
            "local", "", "", "", "",
            "https://example.test/face.jpg", "17841469217595419", "test-token", "v27.0",
        )

    def test_normalization_accepts_permalink_when_media_url_is_omitted(self):
        media = {
            "id": "18133806046926289",
            "permalink": "https://www.instagram.com/reel/DhLVjNwCmZQ/",
            "media_type": "VIDEO",
            "media_product_type": "REELS",
            "thumbnail_url": "https://scontent.cdninstagram.com/thumb.jpg",
            "caption": "Style",
            "like_count": 23157,
            "comments_count": 237,
            "timestamp": "2026-12-20T16:32:00+0000",
        }
        item = main._normalize_business_media(media, "_.ri.ti.ka._")
        self.assertIsNotNone(item)
        self.assertEqual(item["videoUrl"], "")
        self.assertEqual(item["shortCode"], "DhLVjNwCmZQ")
        self.assertEqual(item["url"], "https://www.instagram.com/reel/DhLVjNwCmZQ/")
        self.assertEqual(item["permalink"], "https://www.instagram.com/reel/DhLVjNwCmZQ/")
        self.assertEqual(item["id"], "18133806046926289")
        self.assertEqual(item["ownerUsername"], "_.ri.ti.ka._")

    def test_normalization_rejects_missing_media_url_without_instagram_permalink(self):
        self.assertIsNone(main._normalize_business_media(
            {"id": "1", "media_type": "VIDEO", "media_product_type": "REELS"}, "_.ri.ti.ka._"))
        self.assertIsNone(main._normalize_business_media(
            {"id": "1", "media_type": "VIDEO", "permalink": "https://example.test/reel/abc/"}, "_.ri.ti.ka._"))

    def test_fetch_resolves_omitted_media_url_from_permalink(self):
        class Response:
            def __init__(self, status_code, payload):
                self.status_code, self.payload = status_code, payload

            def json(self):
                return self.payload

        media = {
            "id": "18133806046926289",
            "permalink": "https://www.instagram.com/reel/DhLVjNwCmZQ/",
            "media_type": "VIDEO",
            "media_product_type": "REELS",
            "thumbnail_url": "https://scontent.cdninstagram.com/thumb.jpg",
            "caption": "Style",
            "like_count": 23157,
            "comments_count": 237,
            "timestamp": "2026-12-20T16:32:00+0000",
        }
        responses = [Response(200, {"business_discovery": {"media": {"data": [media]}}})] + [
            Response(200, {}) for _ in range(len(main.DEFAULT_REEL_USERNAMES) - 1)
        ]
        with patch.object(main.requests, "get", side_effect=responses) as get, \
             patch.object(main, "_resolve_permalink_video", return_value="https://scontent.cdninstagram.com/resolved.mp4") as resolve, \
             patch.object(main, "_probe_reel_duration", return_value=18.0), \
             patch.object(main, "_probe_reel_audible", return_value=True) as audible:
            items = main._fetch_business_discovery(self.make_config())
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["videoUrl"], "https://scontent.cdninstagram.com/resolved.mp4")
        self.assertEqual(items[0]["shortCode"], "DhLVjNwCmZQ")
        self.assertEqual(items[0]["videoDuration"], 18.0)
        resolve.assert_called_once_with("https://www.instagram.com/reel/DhLVjNwCmZQ/")
        audible.assert_called_once_with("https://scontent.cdninstagram.com/resolved.mp4")
        fields = get.call_args_list[0].kwargs["params"]["fields"]
        self.assertIn("permalink", fields)
        self.assertNotIn("shortcode", fields)
        self.assertIn("media.limit(50)", fields)

    def test_fetch_business_discovery_paginates_up_to_three_pages_per_creator(self):
        class Response:
            def __init__(self, status_code, payload):
                self.status_code, self.payload = status_code, payload

            def json(self):
                return self.payload

        def media(index):
            return {
                "id": f"id-{index}",
                "permalink": f"https://www.instagram.com/reel/code{index}/",
                "media_type": "VIDEO",
                "media_product_type": "REELS",
                "media_url": f"https://scontent.cdninstagram.com/reel-{index}.mp4",
                "caption": "Style",
                "like_count": 100 - index,
                "comments_count": 5,
                "timestamp": "2026-12-20T16:32:00+0000",
            }

        page_one = [media(index) for index in range(50)]
        posted_ids = {f"code{index}" for index in range(50)}
        fresh = media(60)
        responses = [
            Response(200, {"business_discovery": {"media": {
                "data": page_one,
                "paging": {"cursors": {"after": "cursor-one"}},
            }}}),
            Response(200, {"business_discovery": {"media": {
                "data": [fresh],
                "paging": {"cursors": {"after": "cursor-two"}},
            }}}),
            Response(200, {"business_discovery": {"media": {
                "data": [],
                "paging": {"cursors": {"after": "cursor-three"}},
            }}}),
        ] + [Response(200, {}) for _ in range(len(main.DEFAULT_REEL_USERNAMES))]
        with patch.object(main.requests, "get", side_effect=responses) as get, \
             patch.object(main, "_probe_reel_duration", return_value=12.0), \
             patch.object(main, "_probe_reel_audible", return_value=True):
            items = main._fetch_business_discovery(self.make_config(), posted_ids=posted_ids)
        self.assertEqual([item["shortCode"] for item in items], ["code60"])
        # Three pages for the first creator (the cap), then one fresh page for
        # each remaining creator: pagination never runs past the configured depth.
        self.assertEqual(get.call_count, 3 + len(main.DEFAULT_REEL_USERNAMES) - 1)
        fields = [call.kwargs["params"]["fields"] for call in get.call_args_list]
        creator = main.DEFAULT_REEL_USERNAMES[0]
        self.assertIn(f"business_discovery.username({creator}){{media.limit(50)", fields[0])
        self.assertIn("media.after(cursor-one).limit(50)", fields[1])
        self.assertIn("media.after(cursor-two).limit(50)", fields[2])
        self.assertNotIn("cursor-three", " ".join(fields))
        second_creator = main.DEFAULT_REEL_USERNAMES[1]
        self.assertIn(f"business_discovery.username({second_creator}){{media.limit(50)", fields[3])
        self.assertTrue(all("media.after" not in field for field in fields[3:]))

    def test_discovery_collects_32_distinct_unposted_audible_reels_across_creators(self):
        self.assertEqual(main.DISCOVERY_TARGET_ITEMS, 32)
        self.assertEqual(len(main.DEFAULT_REEL_USERNAMES), 8)

        class Response:
            def __init__(self, payload):
                self.status_code, self.payload = 200, payload
            def json(self):
                return self.payload

        def media(record_id, shortcode, *, media_id=None, audible=True):
            return {
                "id": media_id or f"id-{shortcode}",
                "shortcode": shortcode,
                "permalink": f"https://www.instagram.com/reel/{shortcode}/",
                "media_type": "VIDEO",
                "media_product_type": "REELS",
                "media_url": f"https://scontent.cdninstagram.com/{record_id}.mp4",
                "caption": "Style",
                "like_count": 100,
                "comments_count": 5,
                "timestamp": "2026-12-20T16:32:00+0000",
            }

        creator_zero = [media(f"r0-{index}", f"c0code{index}") for index in range(10)]
        # 3 duplicate shortcodes (different native ids), 1 already posted, 1 silent.
        creator_one = [
            media("dup-0", "c0code0"), media("dup-1", "c0code1"), media("dup-2", "c0code2"),
            media("posted-rec", "postedcode"),
            media("silent-rec", "silentcode"),
        ] + [media(f"r1-{index}", f"c1code{index}") for index in range(5)]
        creator_two = [media(f"r2-{index}", f"c2code{index}") for index in range(10)]
        creator_three = [media(f"r3-{index}", f"c3code{index}") for index in range(10)]

        def payload(records):
            return {"business_discovery": {"media": {"data": records}}}

        responses = [
            Response(payload(creator_zero)),
            Response(payload(creator_one)),
            Response(payload(creator_two)),
            Response(payload(creator_three)),
        ] + [Response(payload([])) for _ in range(len(main.DEFAULT_REEL_USERNAMES))]

        def audible(url):
            return "silent-rec" not in url

        with patch.object(main.requests, "get", side_effect=responses) as get, \
             patch.object(main, "_probe_reel_duration", return_value=14.0), \
             patch.object(main, "_probe_reel_audible", side_effect=audible) as probe:
            items = main._fetch_business_discovery(
                self.make_config(), posted_ids={"postedcode"})

        self.assertEqual(len(items), 32)
        codes = [item["shortCode"] for item in items]
        self.assertEqual(len(set(codes)), 32)
        self.assertNotIn("postedcode", codes)
        self.assertNotIn("silentcode", codes)
        self.assertTrue(all(item["videoDuration"] == 14.0 for item in items))
        self.assertTrue(set(codes).issuperset(
            {f"c0code{index}" for index in range(10)}
            | {f"c1code{index}" for index in range(5)}
            | {f"c2code{index}" for index in range(10)}
            | {f"c3code{index}" for index in range(7)}))
        # Discovery stops immediately once 32 backups exist; the fifth creator is untouched.
        self.assertEqual(get.call_count, 4)
        requested = [call.kwargs["params"]["fields"] for call in get.call_args_list]
        for username, field in zip(main.DEFAULT_REEL_USERNAMES[:4], requested):
            self.assertIn(f"business_discovery.username({username})", field)
        self.assertNotIn(main.DEFAULT_REEL_USERNAMES[4], " ".join(requested))
        # 10 + (6 fresh incl. silent) + 10 + 10 = 36 audible probes; duplicates
        # and the already-posted Reel are excluded before probing.
        self.assertEqual(probe.call_count, 36)

    def test_permalink_resolver_accepts_video_format_without_top_level_mp4_ext(self):
        info = {"ext": "unknown", "formats": [
            {"url": "https://cdn.example.test/video?sig=1", "vcodec": "h264",
             "acodec": "aac", "ext": "mp4"},
            {"url": "https://cdn.example.test/audio", "vcodec": "none", "acodec": "aac", "ext": "m4a"},
        ]}
        captured = {}

        class FakeYDL:
            def __init__(self, options):
                self.options = options
                captured["options"] = options
            def __enter__(self): return self
            def __exit__(self, *exc): return False
            def extract_info(self, url, download=False): return info
        with patch.dict(sys.modules, {"yt_dlp": types.SimpleNamespace(YoutubeDL=FakeYDL)}):
            self.assertEqual(
                main._resolve_permalink_video("https://www.instagram.com/reel/DhLVjNwCmZQ/"),
                "https://cdn.example.test/video?sig=1",
            )
            self.assertIn("best[ext=mp4][vcodec!=none][acodec!=none]",
                          captured["options"]["format"])

    def test_resolver_extracts_direct_mp4_from_ytdlp_and_rejects_bad_permalinks(self):
        info = {"ext": "mp4", "vcodec": "h264", "acodec": "aac",
                "url": "https://instagram.famd8-1.fna.fbcdn.net/v/video.mp4?sig=1",
                "requested_formats": []}

        class FakeYDL:
            def __init__(self, options):
                self.options = options

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def extract_info(self, url, download=False):
                return info

        fake_module = types.SimpleNamespace(YoutubeDL=FakeYDL)
        with patch.dict(sys.modules, {"yt_dlp": fake_module}):
            self.assertEqual(
                main._resolve_permalink_video("https://www.instagram.com/reel/DhLVjNwCmZQ/"), info["url"])
            with self.assertRaises(main.PipelineError):
                main._resolve_permalink_video("https://example.test/reel/DhLVjNwCmZQ/")


if __name__ == "__main__":
    unittest.main()

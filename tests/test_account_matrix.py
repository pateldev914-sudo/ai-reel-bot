import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import account_config
import main


ROOT = Path(__file__).resolve().parents[1]


class DiscoveryWorkflowTests(unittest.TestCase):
    def test_discovery_uses_master_instagram_credentials_without_required_apify(self):
        workflow = (Path(main.__file__).resolve().parent / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        discovery = workflow.split("  discover-reels:", 1)[1].split("  publish-reel:", 1)[0]
        self.assertIn("IG_USER_ID: ${{ secrets.IG_USER_ID }}", discovery)
        self.assertIn("IG_ACCESS_TOKEN: ${{ secrets.IG_ACCESS_TOKEN }}", discovery)
        self.assertIn("IG_GRAPH_API_VERSION:", discovery)
        self.assertNotIn("Missing GitHub Actions secret: APIFY", workflow)

    def test_live_config_does_not_require_apify(self):
        env = {"APIFY_TOKEN": "", "APIFY_TOKENS": "", "IG_USER_ID": "123",
               "IG_ACCESS_TOKEN": "EAAexample", "FACE_IMAGE_URL": "https://example.com/face.png",
               "SWAP_API_KEY": "example", "SWAP_API_URL": "https://example.com/swap",
               "ACCOUNT_ID": "account_1"}
        with patch.dict(os.environ, env, clear=True):
            config = main.Config.from_env(live=True)
        self.assertEqual(config.apify_token, "")


class AccountMatrixTests(unittest.TestCase):
    def test_accounts_schema_preserves_account_one_and_disables_accounts_two_to_ten(self):
        accounts = account_config.load_accounts()
        self.assertEqual(list(accounts), [f"account_{i}" for i in range(1, 11)])
        creators = list(main.DEFAULT_REEL_USERNAMES)
        for index, (account_id, config) in enumerate(accounts.items(), start=1):
            self.assertEqual(config["creators"], creators)
            self.assertEqual(config["enabled"], index <= 4)
            self.assertEqual(config["ig_user_id_env"], "IG_USER_ID" if index == 1 else f"IG_USER_ID_{index}")
            self.assertEqual(config["ig_access_token_env"], "IG_ACCESS_TOKEN" if index == 1 else f"IG_ACCESS_TOKEN_{index}")
            self.assertEqual(config["face_image_url_env"], "FACE_IMAGE_URL" if index == 1 else f"FACE_IMAGE_URL_{index}")
            self.assertEqual(config["history_file"], "history.json" if index == 1 else f"history_account_{index}.json")
            self.assertEqual(config["queue_tag"], "ready-queue" if index == 1 else f"ready-queue-{index}")
            self.assertEqual(config["stagger_seconds"], 0 if index == 1 else 30 * (index - 1))
        self.assertEqual(accounts["account_1"]["enabled"], True)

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
            }, clear=False), patch.object(main, "_detect_and_validate_token", return_value="facebook") as validate:
                self.assertEqual(main.refresh_instagram_token_for_actions(), "token-two")
            validate.assert_called_once_with("token-two", "user-two")
            exported = env_path.read_text(encoding="utf-8")
            self.assertIn("IG_ACCESS_TOKEN=token-two", exported)
            self.assertIn("IG_ACCESS_TOKEN_2=token-two", exported)

    def test_workflow_matrix_resolves_one_account_or_all_enabled_accounts(self):
        single = subprocess.check_output(
            ["python", str(ROOT / "account_config.py"), "--resolve", "account_1"], text=True
        )
        all_enabled = subprocess.check_output(
            ["python", str(ROOT / "account_config.py"), "--resolve", "all"], text=True
        )
        self.assertIn('account_matrix={"account_id":["account_1"]}', single)
        self.assertIn('account_matrix={"account_id":["account_1","account_2","account_3","account_4"]}', all_enabled)
        accounts = account_config.load_accounts()
        accounts["account_2"]["enabled"] = False
        accounts["account_4"]["enabled"] = False
        self.assertEqual(account_config.resolve_target_accounts("all", accounts), ["account_1", "account_3"])
        self.assertEqual(account_config.resolve_target_accounts("account_2", accounts), [])
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        self.assertIn("account_config.py --resolve", workflow)
        self.assertIn("fromJSON(needs.resolve-accounts.outputs.account_matrix)", workflow)
        self.assertIn("max-parallel: 1", workflow)
        self.assertNotIn("schedule:", workflow.split("permissions:", 1)[0])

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

    def test_pipeline_uses_shared_candidates_without_live_apify(self):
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


if __name__ == "__main__":
    unittest.main()

"""Static and wiring tests for the per-account multi-angle reference faces."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2

import account_config
import main


ROOT = Path(__file__).resolve().parents[1]
ACCOUNT_IDS = tuple(f"account_{number}" for number in range(1, 11))


class ReferenceFaceAssetTests(unittest.TestCase):
    def test_every_account_has_explicit_reference_directory_and_primary_face(self):
        accounts = account_config.load_accounts()
        for number, account_id in enumerate(ACCOUNT_IDS, start=1):
            expected = f"assets/reference_faces/{account_id}"
            self.assertEqual(accounts[account_id]["face_reference_dir"], expected)
            primary = ROOT / f"assets/faces/face_{number}.png"
            self.assertTrue(primary.is_file(), primary)
            self.assertGreater(primary.stat().st_size, 0)
            directory = ROOT / expected
            self.assertTrue(directory.is_dir(), directory)
            references = sorted(path for path in directory.iterdir() if path.is_file())
            self.assertGreaterEqual(len(references), 3, directory)
            self.assertLessEqual(len(references), main.MAX_REFERENCE_IMAGES, directory)
            for reference in references:
                self.assertIn(reference.suffix.lower(), main.REFERENCE_IMAGE_SUFFIXES)
                self.assertGreater(reference.stat().st_size, 0)
                image = cv2.imread(str(reference))
                self.assertIsNotNone(image, reference)
                self.assertGreaterEqual(min(image.shape[:2]), 512, reference)
        # Account 1 keeps the secret-driven primary while accounts 2..10 keep
        # their committed primary-image fallback URLs unchanged.
        self.assertNotIn("face_image_url_default", accounts["account_1"])
        self.assertEqual(accounts["account_1"]["face_image_url_env"], "FACE_IMAGE_URL")
        for number in range(2, 11):
            self.assertEqual(
                accounts[f"account_{number}"]["face_image_url_default"],
                f"https://raw.githubusercontent.com/pateldev914-sudo/ai-reel-bot/main/assets/faces/face_{number}.png",
            )

    def test_activation_and_discovery_use_each_account_reference_directory(self):
        accounts = account_config.load_accounts()
        for account_id in ACCOUNT_IDS:
            expected = accounts[account_id]["face_reference_dir"]
            with patch.dict(os.environ, {}, clear=True):
                main.activate_account_environment(account_id)
                self.assertEqual(os.environ["FACE_REFERENCE_DIR"], expected)
                references = main._discover_local_reference_images(
                    primary_path=ROOT / f"assets/faces/face_{account_id.split('_')[-1]}.png",
                    account_id=account_id,
                    assets_dir=ROOT / "assets",
                )
            self.assertGreaterEqual(len(references), 3, account_id)
            self.assertLessEqual(len(references), main.MAX_REFERENCE_IMAGES, account_id)
            for reference in references:
                self.assertEqual(reference.parent.resolve(), (ROOT / expected).resolve())

    def test_workflow_and_swap_plumbing_carry_reference_files(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        publish = workflow.split("  publish-reel:", 1)[1]
        self.assertIn("FACE_REFERENCE_DIR: assets/reference_faces/${{ matrix.account_id }}", publish)
        self.assertIn('python main.py --account-id "$ACCOUNT_ID"', publish)

        main_source = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("os.environ[\"FACE_REFERENCE_DIR\"]", main_source)
        self.assertIn('"reference_files"', main_source)
        self.assertIn('f"{api_base}/swap-files"', main_source)
        self.assertIn("reference_image_paths=reference_images", main_source)

        server_source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("reference_files: list[UploadFile] | None = File(default=None)", server_source)
        self.assertIn("reference_files=reference_paths", server_source)
        self.assertIn("reference_files=reference_files", server_source)
        self.assertIn("source_face = _build_source_face(analysis, image, reference_files)", server_source)


if __name__ == "__main__":
    unittest.main()

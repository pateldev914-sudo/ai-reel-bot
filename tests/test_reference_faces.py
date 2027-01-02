"""Static and wiring tests for the per-account multi-angle reference faces."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import account_config
import main


ROOT = Path(__file__).resolve().parents[1]
ACCOUNT_IDS = tuple(f"account_{number}" for number in range(1, 11))


class ReferenceFaceAssetTests(unittest.TestCase):
    def test_accounts_use_clean_primary_face_without_synthetic_reference_dirs(self):
        accounts = account_config.load_accounts()
        for number, account_id in enumerate(ACCOUNT_IDS, start=1):
            self.assertNotIn("face_reference_dir", accounts[account_id])
            primary = ROOT / f"assets/faces/face_{number}.png"
            self.assertTrue(primary.is_file(), primary)
            self.assertGreater(primary.stat().st_size, 0)
        # Account 1 keeps the secret-driven primary while accounts 2..10 keep
        # their committed primary-image fallback URLs unchanged.
        self.assertNotIn("face_image_url_default", accounts["account_1"])
        self.assertEqual(accounts["account_1"]["face_image_url_env"], "FACE_IMAGE_URL")
        for number in range(2, 11):
            self.assertEqual(
                accounts[f"account_{number}"]["face_image_url_default"],
                f"https://raw.githubusercontent.com/pateldev914-sudo/ai-reel-bot/main/assets/faces/face_{number}.png",
            )

    def test_activation_does_not_enable_synthetic_reference_sheets(self):
        for account_id in ACCOUNT_IDS:
            with patch.dict(os.environ, {}, clear=True):
                main.activate_account_environment(account_id)
                self.assertNotIn("FACE_REFERENCE_DIR", os.environ)
                references = main._discover_local_reference_images(
                    primary_path=ROOT / f"assets/faces/face_{account_id.split('_')[-1]}.png",
                    account_id=account_id,
                    assets_dir=ROOT / "assets",
                )
            self.assertEqual(references, [])

    def test_explicit_genuine_reference_dir_outside_synthetic_assets_is_used(self):
        with tempfile.TemporaryDirectory() as temp:
            reference_dir = Path(temp) / "genuine"
            reference_dir.mkdir()
            for index, name in enumerate(("a.png", "b.png", "c.png"), start=1):
                image = np.full((600, 600, 3), 40 * index, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(reference_dir / name), image))
            primary = ROOT / "assets/faces/face_1.png"
            with patch.dict(os.environ, {"FACE_REFERENCE_DIR": str(reference_dir)}, clear=True):
                references = main._discover_local_reference_images(
                    primary_path=primary, account_id="account_1",
                    assets_dir=ROOT / "assets",
                )
            self.assertEqual(len(references), 3)
            self.assertTrue(all(path.parent.resolve() == reference_dir.resolve()
                                for path in references))

    def test_synthetic_reference_directory_is_ignored(self):
        primary = ROOT / "assets/faces/face_1.png"
        with patch.dict(os.environ, {}, clear=True):
            references = main._discover_local_reference_images(
                primary_path=primary, account_id="account_1",
                assets_dir=ROOT / "assets",
            )
        self.assertEqual(references, [])
        # Even an explicit FACE_REFERENCE_DIR pointing at the synthetic sheets
        # must not feed averaged GFPGAN faces back into the identity embedding.
        synthetic = ROOT / "assets/reference_faces/account_1"
        with patch.dict(os.environ, {"FACE_REFERENCE_DIR": str(synthetic)}, clear=True):
            references = main._discover_local_reference_images(
                primary_path=primary, account_id="account_1",
                assets_dir=ROOT / "assets",
            )
        self.assertEqual(references, [])

    def test_workflow_and_swap_plumbing_carry_reference_files(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        publish = workflow.split("  publish-reel:", 1)[1]
        self.assertNotIn("FACE_REFERENCE_DIR: assets/reference_faces/${{ matrix.account_id }}", publish)
        self.assertIn('python main.py --account-id "$ACCOUNT_ID"', publish)

        main_source = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('"reference_files"', main_source)
        self.assertIn('f"{api_base}/swap-files"', main_source)
        self.assertIn("reference_image_paths=reference_images", main_source)

        server_source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("reference_files: list[UploadFile] | None = File(default=None)", server_source)
        self.assertIn("reference_files=reference_paths", server_source)
        self.assertIn("reference_files=reference_files", server_source)
        self.assertIn("allow_references=allow_references", server_source)
        self.assertIn("REFERENCE_AVERAGING_ENABLED_DEFAULT = False", server_source)


if __name__ == "__main__":
    unittest.main()

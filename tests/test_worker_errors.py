import ast
import requests
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main


ROOT = Path(__file__).resolve().parents[1]


class WorkerErrorTests(unittest.TestCase):
    def test_worker_response_includes_exact_json_detail_and_redacts_secrets(self):
        response = SimpleNamespace(
            status_code=503,
            json=lambda: {"detail": "model load failed; Bearer secret-worker-key"},
            text='{"detail":"ignored"}',
        )
        config = SimpleNamespace(swap_api_key="secret-worker-key", ig_access_token="secret-ig-token")
        detail = main.local_worker_error(response, "/validate-files", config)
        self.assertIn("HTTP 503", detail)
        self.assertIn("model load failed", detail)
        self.assertIn("/validate-files", detail)
        self.assertNotIn("secret-worker-key", detail)
        self.assertNotIn("secret-ig-token", detail)

    def test_uploaded_worker_route_does_not_require_external_or_tunnel_url(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        route = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "swap_files")
        argument_names = {arg.arg for arg in route.args.args + route.args.kwonlyargs}
        self.assertNotIn("public_base_url", argument_names)
        self.assertIn("video_file", argument_names)
        self.assertIn("image_file", argument_names)

    def test_pipeline_does_not_send_a_public_url_to_worker(self):
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        swap_face = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "swap_face")
        source = ast.get_source_segment((ROOT / "main.py").read_text(encoding="utf-8"), swap_face)
        self.assertNotIn("public_base_url", source)
        self.assertNotIn("SWAP_PUBLIC_BASE_URL", source)

    def test_source_asset_download_retries_transient_503(self):
        class FakeResponse:
            url = "https://assets.example.test/reel.mp4"

            def __init__(self, status, content=b""):
                self.status_code = status
                self.content = content
                self.text = "temporarily unavailable" if status == 503 else ""

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise requests.HTTPError(response=self)

            def json(self):
                raise ValueError("not JSON")

            def iter_content(self, _chunk_size):
                yield self.content

        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "reel.mp4"
            with (
                patch.object(main, "validate_https"),
                patch.object(main.requests, "get",
                    side_effect=[FakeResponse(503), FakeResponse(200, b"video")]) as get,
                patch.object(main.time, "sleep") as sleep,
            ):
                result = main._download_hf_input(
                    "https://assets.example.test/reel.mp4", destination, 100, "Source Reel"
                )
            self.assertEqual(result.read_bytes(), b"video")
            self.assertEqual(get.call_count, 2)
            sleep.assert_called_once_with(2)
            self.assertEqual(get.call_args.kwargs["headers"], main.DOWNLOAD_HEADERS)

    def test_identity_image_uses_bundled_fallback_after_download_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            assets.mkdir()
            fallback = assets / "model_identity.jpg"
            fallback.write_bytes(b"local-character-image")
            with patch.object(main, "_download_hf_input", side_effect=main.PipelineError("HTTP 503")):
                result = main._prepare_identity_image(
                    "https://images.example.test/identity.jpg", root / "cache", assets_dir=assets
                )
            self.assertEqual(result, fallback)
            self.assertEqual(result.read_bytes(), b"local-character-image")


if __name__ == "__main__":
    unittest.main()

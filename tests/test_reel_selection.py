import unittest
from unittest.mock import patch

import reel_selection as selector


class Response:
    status_code = 206
    url = "https://cdn.example.test/reel.mp4?signature=do-not-log"
    headers = {"Content-Type": "video/mp4"}
    def close(self):
        pass


class SelectionTests(unittest.TestCase):
    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_selects_nested_video_variants_and_duration(self, _validate):
        item = {
            "product_type": "clips",
            "shortcode": "abc123",
            "url": "https://www.instagram.com/reel/abc123/",
            "video_versions": [{"url": "https://cdn.example.test/reel.mp4?sig=secret"}],
            "video_duration": 12.5,
        }
        selected = selector.choose_reel([item], set())
        self.assertEqual(selected["id"], "abc123")
        self.assertEqual(selected["duration"], 12.5)
        self.assertTrue(selected["url"].startswith("https://"))

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_rejects_images_and_dedupes(self, _validate):
        image = {"type": "Image", "shortCode": "image", "videoUrl": "https://cdn.test/a.mp4", "duration": 3}
        video = {"type": "Video", "shortCode": "already", "videoUrl": "https://cdn.test/b.mp4", "duration": 3}
        with self.assertRaises(ValueError):
            selector.choose_reel([image, video], {"already"})

    @patch.object(selector.requests, "get", return_value=Response())
    def test_validates_with_range_and_does_not_read_body(self, get):
        self.assertTrue(selector.validate_public_mp4("https://cdn.example.test/reel.mp4?signature=secret"))
        self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=0-0")
        self.assertIn("User-Agent", get.call_args.kwargs["headers"])
        self.assertTrue(get.call_args.kwargs["stream"])

    @patch.object(selector, "validate_public_mp4", side_effect=lambda url: url.endswith(".mp4"))
    def test_thumbnail_src_does_not_outrank_nested_video(self, _validate):
        item = {"type": "Video", "shortCode": "nested1", "duration": 10,
                "src": "https://cdn.test/thumb.jpg",
                "video_versions": [{"url": "https://cdn.test/real.mp4"}]}
        selected = selector.choose_reel([item], set())
        self.assertEqual(selected["url"], "https://cdn.test/real.mp4")

    @patch.object(selector, "validate_public_mp4", side_effect=lambda url: "good" in url)
    def test_tries_next_candidate_when_first_unreachable(self, _validate):
        item = {"is_video": True, "pk": "77", "duration": 20,
                "videoUrl": "https://cdn.test/bad.mp4",
                "video_url_hd": "https://cdn.test/good.mp4"}
        selected = selector.choose_reel([item], set())
        self.assertTrue(selected["url"].endswith("good.mp4"))

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_rejects_out_of_range_duration_and_carousel(self, _validate):
        base = {"is_video": True, "pk": "1", "video_url": "https://cdn.test/v.mp4"}
        for bad_duration in (0.5, 46):
            with self.assertRaises(ValueError):
                selector.choose_reel([{**base, "duration": bad_duration}], set())
        carousel = {"type": "carousel", "id": "c1",
                    "videoUrl": "https://cdn.test/c.mp4", "duration": 10}
        with self.assertRaises(ValueError):
            selector.choose_reel([carousel], set())

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_duration_milliseconds(self, _validate):
        selected = selector.choose_reel([{"is_video": True, "pk": "42", "video_url": "https://cdn.test/v.mp4", "duration_ms": 15000}], set())
        self.assertEqual(selected["duration"], 15)


if __name__ == "__main__":
    unittest.main()

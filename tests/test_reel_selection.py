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
        for bad_duration in (0.5, 91):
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

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_candidate_order_prioritizes_5_to_15_then_15_to_25_then_longer(self, _validate):
        items = [
            {"type": "Video", "shortCode": "long-high", "videoUrl": "https://cdn.test/long-high.mp4", "duration": 40, "videoPlayCount": 1000},
            {"type": "Video", "shortCode": "mid-high", "videoUrl": "https://cdn.test/mid-high.mp4", "duration": 20, "videoPlayCount": 200},
            {"type": "Video", "shortCode": "short-low", "videoUrl": "https://cdn.test/short-low.mp4", "duration": 12, "videoPlayCount": 1},
            {"type": "Video", "shortCode": "mid-low", "videoUrl": "https://cdn.test/mid-low.mp4", "duration": 25, "videoPlayCount": 3},
            {"type": "Video", "shortCode": "short-high", "videoUrl": "https://cdn.test/short-high.mp4", "duration": 15, "videoPlayCount": 20},
            {"type": "Video", "shortCode": "tiny", "videoUrl": "https://cdn.test/tiny.mp4", "duration": 2, "videoPlayCount": 500},
            {"type": "Video", "shortCode": "long-low", "videoUrl": "https://cdn.test/long-low.mp4", "duration": 30, "videoPlayCount": 1},
        ]
        selected = selector.choose_reels(items, set(), limit=7)
        self.assertEqual([reel["id"] for reel in selected], [
            "short-high", "short-low", "mid-high", "mid-low", "tiny", "long-high", "long-low",
        ])

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_accepts_90_seconds_and_display_url_mp4(self, _validate):
        selected = selector.choose_reel([{
            "type": "Video", "shortCode": "ninety", "duration": 90,
            "displayUrl": "https://cdn.test/reel.mp4",
        }], set())
        self.assertEqual(selected["duration"], 90)
        self.assertEqual(selected["url"], "https://cdn.test/reel.mp4")

    @patch.object(selector, "validate_public_mp4", return_value=True)
    def test_selects_video_nested_in_sidecar_children(self, _validate):
        selected = selector.choose_reel([{
            "type": "Sidecar", "shortCode": "sidecar", "childPosts": [{
                "type": "Video", "video_url": "https://cdn.test/child.mp4", "duration": 22,
            }],
        }], set())
        self.assertEqual(selected["url"], "https://cdn.test/child.mp4")

    @patch.object(selector, "validate_public_mp4", side_effect=[False, True])
    def test_records_concise_rejection_reasons(self, _validate):
        counts = {}
        selected = selector.choose_reel([
            {"type": "Image", "shortCode": "image"},
            {"type": "Video", "shortCode": "long", "videoUrl": "https://cdn.test/long.mp4", "duration": 91},
            {"type": "Video", "shortCode": "dead", "videoUrl": "https://cdn.test/dead.mp4", "duration": 10},
            {"type": "Video", "shortCode": "good", "videoUrl": "https://cdn.test/good.mp4", "duration": 10},
        ], set(), rejection_counts=counts)
        self.assertEqual(selected["id"], "good")
        self.assertEqual(counts, {"non_video": 1, "duration>90s": 1, "unreachable_url": 1})


if __name__ == "__main__":
    unittest.main()

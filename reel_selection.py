"""Robust, side-effect-contained Apify reel normalization and selection helpers.

This module intentionally has no Instagram publishing behavior. Callers should
pass Apify records and the existing posted source IDs, then publish only after
selection succeeds.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any
from urllib.parse import urlparse

import requests

MAX_REEL_SECONDS = 45
TIMEOUT = (10, 30)


def _walk(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk(child)


def _first(item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return value
    return None


def _duration(item: dict[str, Any]) -> float | None:
    # Apify actors use seconds under these names; duration_ms is explicitly ms.
    for container in _walk(item):
        for key in ("videoDuration", "video_duration", "duration", "durationSeconds", "duration_seconds", "length"):
            value = container.get(key)
            if value in (None, ""):
                continue
            try:
                seconds = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(seconds) and seconds > 0:
                return seconds
        for key in ("durationMs", "duration_ms", "videoDurationMs", "video_duration_ms"):
            value = container.get(key)
            if value in (None, ""):
                continue
            try:
                seconds = float(value) / 1000.0
            except (TypeError, ValueError):
                continue
            if math.isfinite(seconds) and seconds > 0:
                return seconds
    return None


def _media_kind(item: dict[str, Any]) -> str:
    values = []
    for container in _walk(item):
        for key in ("type", "mediaType", "media_type", "productType", "product_type"):
            value = container.get(key)
            if value is not None:
                values.append(str(value).strip().lower())
        for key in ("isVideo", "is_video", "is_video_post"):
            if container.get(key) is False:
                return "image"
            if container.get(key) is True:
                values.append("video")
    if any(v in {"image", "photo", "carousel", "sidecar"} for v in values):
        return "image"
    if any("video" in v or "reel" in v for v in values):
        return "video"
    return "unknown"


def _candidate_urls(item: dict[str, Any]):
    preferred = ("videoUrl", "video_url", "video_url_hd", "videoUrlHd", "downloadUrl", "download_url", "src", "url")
    for container in _walk(item):
        for key in preferred:
            value = container.get(key)
            if isinstance(value, str):
                parsed = urlparse(value.strip())
                if parsed.scheme == "https" and parsed.hostname and (parsed.path.lower().endswith(".mp4") or key != "url"):
                    yield value.strip()
        for key in ("videoVersions", "video_versions", "videos"):
            versions = container.get(key)
            if isinstance(versions, list):
                for version in versions:
                    if isinstance(version, dict):
                        value = _first(version, ("url", "videoUrl", "video_url", "src"))
                        if isinstance(value, str):
                            parsed = urlparse(value.strip())
                            if parsed.scheme == "https" and parsed.hostname:
                                yield value.strip()


def video_url(item: dict[str, Any]) -> str:
    return next(iter(dict.fromkeys(_candidate_urls(item))), "")


def _permalink(item: dict[str, Any]) -> str:
    value = _first(item, ("url", "permalink", "postUrl", "post_url", "shortcodeUrl", "shortcode_url"))
    if isinstance(value, str):
        parsed = urlparse(value)
        if parsed.scheme == "https" and parsed.hostname in {"instagram.com", "www.instagram.com"}:
            return value
    return ""


def reel_id(item: dict[str, Any], media_url: str) -> str:
    shortcode = _first(item, ("shortCode", "shortcode", "short_code", "code"))
    if shortcode:
        return str(shortcode)
    permalink = _permalink(item)
    if permalink:
        path_parts = [p for p in urlparse(permalink).path.split("/") if p]
        if path_parts:
            return path_parts[-1]
    native_id = _first(item, ("id", "pk", "mediaId", "media_id"))
    if native_id:
        return str(native_id)
    return hashlib.sha256(urlparse(media_url).path.encode()).hexdigest()[:24]


def validate_public_mp4(media_url: str) -> bool:
    """Check reachability without downloading the media body; never log URL."""
    parsed = urlparse(media_url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    try:
        response = requests.get(media_url, headers={"Range": "bytes=0-0"}, stream=True,
                                allow_redirects=True, timeout=TIMEOUT)
        try:
            if response.status_code not in (200, 206):
                return False
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            return content_type == "video/mp4" or urlparse(response.url).path.lower().endswith(".mp4")
        finally:
            response.close()
    except requests.RequestException:
        return False


def choose_reel(items: list[dict[str, Any]], posted_ids: set[str], *, validate_url: bool = True) -> dict[str, Any]:
    choices = []
    for item in items:
        if not isinstance(item, dict) or _media_kind(item) == "image":
            continue
        media_url = video_url(item)
        duration = _duration(item)
        if not media_url or duration is None or not 1 <= duration <= MAX_REEL_SECONDS:
            continue
        rid = reel_id(item, media_url)
        permalink = _permalink(item)
        if rid in posted_ids or (permalink and permalink in posted_ids):
            continue
        # When actor metadata is ambiguous, duration plus a direct video URL is
        # necessary evidence of a video; image records are still explicitly rejected.
        if validate_url and not validate_public_mp4(media_url):
            continue
        score_value = _first(item, ("videoPlayCount", "playsCount", "playCount", "viewsCount", "likesCount"))
        try:
            score = float(score_value or 0)
        except (TypeError, ValueError):
            score = 0
        choices.append((score, rid, item, duration, media_url, permalink))
    if not choices:
        raise ValueError("No eligible, unposted reel (1-45 seconds) with a reachable public MP4 URL.")
    choices.sort(key=lambda row: row[0], reverse=True)
    _, rid, item, duration, media_url, permalink = choices[0]
    return {"id": rid, "raw": item, "duration": duration, "url": media_url,
            "permalink": permalink, "caption": str(item.get("caption") or "Trending reels")}

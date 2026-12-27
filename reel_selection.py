"""Robust, side-effect-contained Reel normalization and selection helpers.

This module intentionally has no Instagram publishing behavior. Callers should
pass discovered Reel records and the existing posted source IDs, then publish
only after selection succeeds.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any
from urllib.parse import urlparse

import requests

MAX_REEL_SECONDS = 90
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
    # Discovery payloads use seconds under these names; duration_ms is explicitly ms.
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


def duration_priority(duration: float) -> int:
    """Prefer 5–15s Reels, then 15–25s, then sub-5s, then longer clips."""
    if 5 <= duration <= 15:
        return 0
    if 15 < duration <= 25:
        return 1
    if duration < 5:
        return 2
    return 3


def _media_kind(item: dict[str, Any]) -> str:
    values = []
    explicit_video = False
    for container in _walk(item):
        for key in ("type", "mediaType", "media_type", "productType", "product_type"):
            value = container.get(key)
            if value is not None:
                values.append(str(value).strip().lower())
        for key in ("isVideo", "is_video", "is_video_post"):
            if container.get(key) is True:
                explicit_video = True
                values.append("video")
    if explicit_video or any("video" in v or "reel" in v for v in values):
        return "video"
    if any(v in {"image", "photo", "carousel", "sidecar"} for v in values):
        return "image"
    return "unknown"


_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def video_urls(item: dict[str, Any]) -> list[str]:
    """Video candidates in priority tiers, de-duplicated.

    Tier 1: explicit video keys. Tier 2: nested video version lists.
    Tier 3: src/url/displayUrl only when the path is an .mp4 (these often
    identify thumbnails and must never outrank a real nested video URL).
    """
    containers = list(_walk(item))
    found: list[str] = []

    def add(value: Any, *, require_mp4: bool = False) -> None:
        if not isinstance(value, str):
            return
        url = value.strip()
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            return
        if require_mp4 and not parsed.path.lower().endswith(".mp4"):
            return
        if url not in found:
            found.append(url)

    for container in containers:
        for key in ("videoUrl", "video_url", "video_url_hd", "videoUrlHd",
                    "downloadUrl", "download_url"):
            add(container.get(key))
    for container in containers:
        for key in ("videoVersions", "video_versions", "videos"):
            versions = container.get(key)
            if isinstance(versions, list):
                for version in versions:
                    if isinstance(version, dict):
                        add(_first(version, ("url", "videoUrl", "video_url", "src")))
                    else:
                        add(version)
    for container in containers:
        for key in ("src", "url", "displayUrl", "display_url"):
            add(container.get(key), require_mp4=True)
    return found


def _candidate_urls(item: dict[str, Any]):
    yield from video_urls(item)


def video_url(item: dict[str, Any]) -> str:
    urls = video_urls(item)
    return urls[0] if urls else ""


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
        response = requests.get(media_url, headers={"Range": "bytes=0-0", "User-Agent": _USER_AGENT},
                                stream=True, allow_redirects=True, timeout=TIMEOUT)
        try:
            if response.status_code not in (200, 206):
                return False
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            final_url = getattr(response, "url", "") or media_url
            return (content_type in {"video/mp4", "application/octet-stream", "binary/octet-stream"}
                    or urlparse(final_url).path.lower().endswith(".mp4"))
        finally:
            response.close()
    except requests.RequestException:
        return False


def choose_reels(
    items: list[dict[str, Any]],
    posted_ids: set[str],
    *,
    limit: int = 5,
    validate_url: bool = True,
    rejection_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("Candidate limit must be at least one.")
    counts = rejection_counts if rejection_counts is not None else {}

    def reject(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    choices = []
    for item in items:
        if not isinstance(item, dict) or _media_kind(item) == "image":
            reject("non_video")
            continue
        candidates = video_urls(item)
        duration = _duration(item)
        if not candidates:
            reject("non_video")
            continue
        if duration is None:
            reject("missing_duration")
            continue
        if duration < 1:
            reject("duration<1s")
            continue
        if duration > MAX_REEL_SECONDS:
            reject("duration>90s")
            continue
        rid = reel_id(item, candidates[0])
        permalink = _permalink(item)
        if rid in posted_ids or (permalink and permalink in posted_ids):
            reject("already_posted")
            continue
        # When actor metadata is ambiguous, duration plus a direct video URL is
        # necessary evidence of a video; image records are still explicitly rejected.
        # Try every candidate: a thumbnail/dead first URL must not reject an
        # item that has another reachable MP4 variant.
        media_url = ""
        for candidate in candidates:
            if not validate_url or validate_public_mp4(candidate):
                media_url = candidate
                break
        if not media_url:
            reject("unreachable_url")
            continue
        score_value = _first(item, ("videoPlayCount", "playsCount", "playCount", "viewsCount", "likesCount"))
        try:
            score = float(score_value or 0)
        except (TypeError, ValueError):
            score = 0
        choices.append((score, rid, item, duration, media_url, permalink))
    if not choices:
        raise ValueError("No eligible, unposted reel (1-90 seconds) with a reachable public MP4 URL.")
    # Duration tier comes before popularity so expensive long clips cannot
    # crowd short clips out of the bounded candidate list. Keep popularity
    # ordering within each tier.
    choices.sort(key=lambda row: (duration_priority(row[3]), -row[0]))
    return [
        {"id": rid, "raw": item, "duration": duration, "url": media_url,
         "permalink": permalink, "caption": str(item.get("caption") or "Trending reels")}
        for _, rid, item, duration, media_url, permalink in choices[:limit]
    ]


def choose_reel(
    items: list[dict[str, Any]], posted_ids: set[str], *, validate_url: bool = True,
    rejection_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    return choose_reels(items, posted_ids, limit=1, validate_url=validate_url,
                        rejection_counts=rejection_counts)[0]

from __future__ import annotations
import argparse, hashlib, json, logging, os, re, sys, time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse
import requests
from dotenv import load_dotenv
import reel_selection

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "history.json"
MAX_REEL_SECONDS = 45
SWAP_TIMEOUT_SECONDS = 1800
HTTP_TIMEOUT = (20, 120)
GRAPH_VERSION_DEFAULT = "v27.0"
DEFAULT_REPLICATE_MODEL_VERSION = "104b4a39315349db50880757bc8c1c996c5309e3aa11286b0a3c84dab81fd440"
log = logging.getLogger("ai_reel_bot")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(message)s")

class PipelineError(RuntimeError):
    pass

@dataclass(frozen=True)
class Config:
    apify_token: str
    actor_id: str
    search_mode: str
    keywords: tuple[str, ...]
    result_limit: int
    swap_provider: str
    swap_api_key: str
    swap_api_url: str
    swap_model_version: str
    swap_input_json: str
    face_image_url: str
    ig_user_id: str
    ig_access_token: str
    graph_version: str

    @classmethod
    def from_env(cls, live: bool) -> "Config":
        load_dotenv(BASE_DIR / ".env", override=False)
        provider = (os.getenv("SWAP_PROVIDER") or "local").strip().lower()
        c = cls(
            apify_token=os.getenv("APIFY_TOKEN", "").strip(),
            actor_id=(os.getenv("APIFY_ACTOR_ID") or "apify~instagram-scraper").strip(),
            search_mode=(os.getenv("APIFY_SEARCH_MODE") or "reel").strip().lower(),
            keywords=tuple(x.strip().lstrip("#") for x in (os.getenv("APIFY_KEYWORDS") or "ootd,grwm").split(",") if x.strip()),
            result_limit=int(os.getenv("APIFY_RESULT_LIMIT") or "5"),
            swap_provider=provider,
            swap_api_key=os.getenv("SWAP_API_KEY", "").strip(),
            swap_api_url=(os.getenv("SWAP_API_URL") or ("https://api.replicate.com/v1/predictions" if provider == "replicate" else "")).strip(),
            swap_model_version=(os.getenv("SWAP_MODEL_VERSION") or DEFAULT_REPLICATE_MODEL_VERSION).strip(),
            swap_input_json=os.getenv("SWAP_INPUT_JSON", "").strip(),
            face_image_url=os.getenv("FACE_IMAGE_URL", "").strip(),
            ig_user_id=os.getenv("IG_USER_ID", "").strip(),
            ig_access_token=os.getenv("IG_ACCESS_TOKEN", "").strip(),
            graph_version=os.getenv("IG_GRAPH_API_VERSION", GRAPH_VERSION_DEFAULT).strip(),
        )
        if c.search_mode not in {"reel", "hashtag"}:
            raise PipelineError("APIFY_SEARCH_MODE must be reel or hashtag.")
        if not c.keywords:
            raise PipelineError("APIFY_KEYWORDS must contain at least one term.")
        if not 1 <= c.result_limit <= 100:
            raise PipelineError("APIFY_RESULT_LIMIT must be between 1 and 100.")
        if c.swap_provider not in {"fal", "replicate", "custom", "local"}:
            raise PipelineError("SWAP_PROVIDER must be fal, replicate, custom, or local.")
        if live:
            values = {
                "APIFY_TOKEN": c.apify_token, "SWAP_API_KEY": c.swap_api_key,
                "SWAP_API_URL": c.swap_api_url, "FACE_IMAGE_URL": c.face_image_url,
                "IG_USER_ID": c.ig_user_id, "IG_ACCESS_TOKEN": c.ig_access_token,
            }
            missing = [k for k, v in values.items() if not v]
            if missing:
                raise PipelineError("Missing environment/GitHub secrets: " + ", ".join(missing))
            if c.swap_provider == "replicate" and not c.swap_model_version:
                raise PipelineError("SWAP_MODEL_VERSION is required for Replicate.")
            validate_https(c.face_image_url, "FACE_IMAGE_URL")
        return c

def validate_https(value: str, name: str) -> None:
    p = urlparse(value)
    if p.scheme != "https" or not p.hostname:
        raise PipelineError(f"{name} must be a public HTTPS URL.")

def response_detail(response: requests.Response) -> str:
    """Surface bounded API error detail while redacting signed URLs."""
    try:
        payload = response.json()
        detail = payload.get("detail") or payload.get("error") or payload.get("message") or payload
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False)
    except (ValueError, AttributeError):
        detail = response.text
    text = re.sub(r"https?://\S+", "<url>", " ".join(str(detail).split()))
    return text[:600] or "no error detail"

def is_mp4_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    p = urlparse(value.strip())
    return p.scheme == "https" and bool(p.hostname) and p.path.lower().endswith(".mp4")

def extract_mp4_url(payload: Any) -> str:
    found: list[str] = []
    def walk(x: Any) -> None:
        if isinstance(x, str) and is_mp4_url(x):
            found.append(x)
        elif isinstance(x, dict):
            for value in x.values():
                walk(value)
        elif isinstance(x, (list, tuple)):
            for value in x:
                walk(value)
    walk(payload)
    unique = list(dict.fromkeys(found))
    if not unique:
        raise PipelineError("Face-swap API response has no public HTTPS .mp4 URL.")
    return unique[0]

def apify_input(c: Config, direct_urls: list[str] | None = None) -> dict[str, Any]:
    if direct_urls:
        # A permalink lookup needs detail records with media URLs and duration.
        return {"directUrls": direct_urls, "resultsType": "details", "resultsLimit": len(direct_urls)}
    hashtag = c.keywords[0].lstrip("#")
    limit = min(c.result_limit, 10)
    if c.search_mode == "reel":
        # Actor search mode: find reels by hashtag search term.
        return {"search": hashtag, "searchType": "hashtag", "resultsType": "reels",
                "resultsLimit": limit, "searchLimit": limit}
    return {"directUrls": [f"https://www.instagram.com/explore/tags/{hashtag}/"],
            "resultsType": "reels", "resultsLimit": limit}

def _feed_payloads(c: Config) -> list[dict[str, Any]]:
    """Primary feed payload for the configured mode, plus the other method as fallback."""
    primary = apify_input(c)
    hashtag = c.keywords[0].lstrip("#")
    if c.search_mode == "reel":
        fallback = {"directUrls": [f"https://www.instagram.com/explore/tags/{hashtag}/"],
                    "resultsType": "reels", "resultsLimit": min(c.result_limit, 10)}
    else:
        fallback = {"search": hashtag, "searchType": "hashtag", "resultsType": "reels",
                    "resultsLimit": min(c.result_limit, 10), "searchLimit": min(c.result_limit, 10)}
    return [primary, fallback]

def _run_apify(c: Config, payload: dict[str, Any]) -> list[dict[str, Any]]:
    actor = quote(c.actor_id.replace("/", "~"), safe="~")
    url = f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"
    r = requests.post(url, params={"clean": "true", "format": "json"},
        headers={"Authorization": f"Bearer {c.apify_token}"},
        json=payload, timeout=(30, 330))
    if r.status_code >= 400:
        try:
            error_data = r.json()
            detail = error_data.get("error") or error_data.get("message") or error_data.get("type") or ""
        except (ValueError, AttributeError):
            detail = ""
        raise PipelineError(f"Apify HTTP {r.status_code}: {str(detail)[:400] or 'no error detail'}.")
    data = r.json()
    if isinstance(data, dict):
        data = data.get("items") or data.get("data") or []
    if not isinstance(data, list):
        raise PipelineError("Apify response was not a list.")
    return [x for x in data if isinstance(x, dict)]

def fetch_trending_reels(c: Config) -> list[dict[str, Any]]:
    if not c.apify_token:
        raise PipelineError("APIFY_TOKEN is required.")
    items: list[dict[str, Any]] = []
    for payload in _feed_payloads(c):
        items = _run_apify(c, payload)
        log.info("Apify returned %d feed candidates (search_mode=%s).", len(items), c.search_mode)
        if items:
            break
    if any(_has_eligible_video_metadata(x) for x in items):
        return items
    direct_urls = []
    for item in items:
        permalink = first(item, ("url", "permalink", "postUrl"))
        if not permalink:
            continue
        url = str(permalink)
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in {"instagram.com", "www.instagram.com"}:
            continue
        if url not in direct_urls:
            direct_urls.append(url)
        if len(direct_urls) >= min(c.result_limit, 10):
            break
    if direct_urls:
        details = _run_apify(c, apify_input(c, direct_urls=direct_urls))
        log.info("Direct Reel detail lookup returned %d item(s) for %d candidates.",
            len(details), len(direct_urls))
        for detail in details[:10]:
            log.info("Direct detail fields=%s media_type=%r product_type=%r duration=%r video_url_present=%s",
                sorted(detail.keys()), detail.get("type"), detail.get("productType"),
                first(detail, ("videoDuration", "video_duration", "duration")),
                bool(video_url(detail)))
        return details + items
    return items

def _has_eligible_video_metadata(item: dict[str, Any]) -> bool:
    try:
        reel_selection.choose_reel([item], set(), validate_url=False)
        return True
    except ValueError:
        return False

def first(item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    return next((item[k] for k in keys if item.get(k) not in (None, "")), None)

def video_url(item: dict[str, Any]) -> str:
    return reel_selection.video_url(item)

def reel_id(item: dict[str, Any], url: str) -> str:
    key = first(item, ("shortCode", "shortcode", "id", "pk"))
    if key:
        return str(key)
    permalink = first(item, ("url", "permalink", "postUrl"))
    if permalink:
        return str(permalink).rstrip("/").split("/")[-1]
    return hashlib.sha256(urlparse(url).path.encode()).hexdigest()[:24]

def choose_reel(items: list[dict[str, Any]], posted_ids: set[str], *, validate_url: bool = True) -> dict[str, Any]:
    try:
        return reel_selection.choose_reel(items, posted_ids, validate_url=validate_url)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc

def swap_headers(c: Config, provider: str) -> dict[str, str]:
    scheme = "Key" if provider == "fal" else "Bearer"
    return {"Authorization": f"{scheme} {c.swap_api_key}", "Content-Type": "application/json"}

def replicate_input(video: str, face: str) -> dict[str, Any]:
    # xrunda/hello extracts all source frames, keeps the input FPS, then reattaches source audio.
    return {"source": video, "target": face, "keep_fps": True, "keep_frames": False}

def swap_payload(c: Config, video: str, face: str, caption: str = "") -> dict[str, Any]:
    if c.swap_provider == "local":
        public_base_url = os.getenv("SWAP_PUBLIC_BASE_URL", "").strip()
        validate_https(public_base_url, "SWAP_PUBLIC_BASE_URL")
        return {"video_url": video, "image_url": face,
                "public_base_url": public_base_url, "caption": caption}
    if not c.swap_input_json:
        return {"video_url": video, "image_url": face}
    try:
        template = json.loads(c.swap_input_json)
    except json.JSONDecodeError as e:
        raise PipelineError("SWAP_INPUT_JSON must be valid JSON.") from e
    if not isinstance(template, dict):
        raise PipelineError("SWAP_INPUT_JSON must be an object.")
    rendered = json.dumps(template).replace("{{VIDEO_URL}}", video).replace("{{FACE_IMAGE_URL}}", face)
    return json.loads(rendered)

def poll_fal(c: Config, job: dict[str, Any]) -> Any:
    if not job.get("request_id"):
        return job
    base = c.swap_api_url.rstrip("/")
    status_url = job.get("status_url") or f"{base}/requests/{job['request_id']}/status"
    result_url = job.get("response_url") or f"{base}/requests/{job['request_id']}"
    deadline = time.monotonic() + SWAP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        r = requests.get(status_url, headers=swap_headers(c, "fal"), timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        status = str(data.get("status") or data.get("status_code") or "").upper()
        if status in {"COMPLETED", "SUCCEEDED", "FINISHED"}:
            result = requests.get(result_url, headers=swap_headers(c, "fal"), timeout=HTTP_TIMEOUT)
            result.raise_for_status()
            return result.json()
        if status in {"FAILED", "ERROR", "CANCELLED"}:
            raise PipelineError(f"fal job failed: {str(data.get('error', status))[:500]}")
        time.sleep(8)
    raise PipelineError("fal face-swap job timed out.")

def swap_replicate(c: Config, video: str, face: str) -> str:
    r = requests.post(c.swap_api_url, headers=swap_headers(c, "replicate"),
        json={"version": c.swap_model_version, "input": replicate_input(video, face)},
        timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    job = r.json()
    poll_url = (job.get("urls") or {}).get("get")
    if not poll_url:
        raise PipelineError("Replicate response did not include a poll URL.")
    deadline = time.monotonic() + SWAP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = str(job.get("status", "")).lower()
        if status == "succeeded":
            return extract_mp4_url(job.get("output"))
        if status in {"failed", "canceled"}:
            raise PipelineError(f"Replicate job {status}: {str(job.get('error', ''))[:500]}")
        time.sleep(8)
        r = requests.get(poll_url, headers=swap_headers(c, "replicate"), timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        job = r.json()
    raise PipelineError("Replicate face-swap job timed out.")

def swap_face(video_url: str, face_image_url: str, c: Config | None = None,
              caption: str = "") -> str:
    c = c or Config.from_env(live=True)
    validate_https(video_url, "source video URL")
    validate_https(face_image_url, "FACE_IMAGE_URL")
    if c.swap_provider == "replicate":
        return swap_replicate(c, video_url, face_image_url)
    if not c.swap_api_key or not c.swap_api_url:
        raise PipelineError("SWAP_API_KEY and SWAP_API_URL are required.")
    if c.swap_provider == "local":
        endpoint = urlparse(c.swap_api_url)
        if (endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path) != ("http", "127.0.0.1", 8000, "/swap"):
            raise PipelineError("Local swap endpoint must be http://127.0.0.1:8000/swap.")
    r = requests.post(c.swap_api_url, headers=swap_headers(c, c.swap_provider),
        json=swap_payload(c, video_url, face_image_url, caption),
        timeout=(20, 3600) if c.swap_provider == "local" else HTTP_TIMEOUT)
    if r.status_code >= 400:
        raise PipelineError(f"Face-swap API HTTP {r.status_code}: {response_detail(r)}")
    payload = r.json()
    if c.swap_provider == "fal":
        payload = poll_fal(c, payload)
    return extract_mp4_url(payload)

def graph_url(c: Config, path: str) -> str:
    return f"https://graph.facebook.com/{c.graph_version}/{path.lstrip('/')}"

def create_ig_reel_container(c: Config, output_url: str, caption: str) -> str:
    if not is_mp4_url(output_url):
        raise PipelineError("Instagram video_url must be a public HTTPS .mp4 URL.")
    r = requests.post(graph_url(c, f"{c.ig_user_id}/media"),
        data={"media_type": "REELS", "video_url": output_url,
              "caption": caption, "access_token": c.ig_access_token},
        timeout=HTTP_TIMEOUT)
    if r.status_code >= 400:
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram container HTTP {r.status_code}: {detail}")
    cid = r.json().get("id")
    if not cid:
        raise PipelineError("Instagram did not return a container id.")
    return str(cid)

def wait_for_ig_container(c: Config, container_id: str) -> None:
    time.sleep(75)
    deadline = time.monotonic() + 525
    while True:
        r = requests.get(graph_url(c, container_id),
            params={"fields": "status_code,status"},
            headers={"Authorization": f"Bearer {c.ig_access_token}"},
            timeout=HTTP_TIMEOUT)
        if r.status_code >= 400:
            detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
            raise PipelineError(f"Instagram status HTTP {r.status_code}: {detail}")
        data = r.json()
        status = str(data.get("status_code") or data.get("status") or "").upper()
        if status in {"FINISHED", "PUBLISHED"}:
            return
        if status in {"ERROR", "EXPIRED"}:
            raise PipelineError(f"Instagram container not publishable: {data}")
        if time.monotonic() >= deadline:
            raise PipelineError(f"Instagram container not ready after 600s: {data}")
        time.sleep(15)

def publish_ig_reel(c: Config, container_id: str) -> str:
    r = requests.post(graph_url(c, f"{c.ig_user_id}/media_publish"),
        data={"creation_id": container_id, "access_token": c.ig_access_token},
        timeout=HTTP_TIMEOUT)
    if r.status_code >= 400:
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram publish HTTP {r.status_code}: {detail}")
    post_id = r.json().get("id")
    if not post_id:
        raise PipelineError("Instagram publish response did not contain a media id.")
    return str(post_id)

def load_history(path: Path = HISTORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "posted": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as e:
        raise PipelineError(f"Could not read history.json: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("posted", []), list):
        raise PipelineError("history.json must contain a posted array.")
    data.setdefault("version", 1)
    data.setdefault("posted", [])
    return data

def save_history(history: dict[str, Any], path: Path = HISTORY_PATH) -> None:
    path.write_text(json.dumps(history, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

def dry_run() -> None:
    import tempfile
    sample = {"id": "dry-run-001", "shortCode": "dry-run-001",
        "videoUrl": "https://media.example.test/source.mp4", "videoDuration": 11.0,
        "caption": "Test caption", "videoPlayCount": 1200}
    model_input = replicate_input("https://media.example.test/source.mp4", "https://media.example.test/face.jpg")
    if model_input["keep_fps"] is not True or model_input["keep_frames"] is not False:
        raise PipelineError("Replicate FPS/audio-preservation settings failed validation.")
    cfg = Config("dry-token", "nologin~instagram-scraper", "reel", ("test",), 5,
        "custom", "dry-key", "https://swap.example.test/swap", "", "",
        "https://media.example.test/face.jpg", "123", "dry-token", "v27.0")

    class FakeResponse:
        def __init__(self, data: Any, url: str = "https://media.example.test/source.mp4"):
            self.data, self.status_code, self.text = data, 200, ""
            self.url = url
            self.headers = {"Content-Type": "video/mp4"}
        def json(self) -> Any:
            return self.data
        def close(self) -> None:
            pass
        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"mock HTTP {self.status_code}")

    real_post, real_get, real_sleep = requests.post, requests.get, time.sleep
    real_run_apify = globals()["_run_apify"]
    def fake_post(url: str, **kwargs: Any) -> FakeResponse:
        if "run-sync-get-dataset-items" in url:
            return FakeResponse([sample])
        if url == cfg.swap_api_url:
            return FakeResponse({"output": "https://media.example.test/swapped.mp4"})
        if url.endswith("/media_publish"):
            return FakeResponse({"id": "mock-instagram-media-id"})
        if url.endswith("/media"):
            return FakeResponse({"id": "mock-container-id"})
        raise PipelineError("Unexpected POST in dry-run.")
    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        return FakeResponse({"status_code": "FINISHED"}, url=url)
    def fake_run_apify(_cfg: Config, payload: dict[str, Any]) -> list[dict[str, Any]]:
        if payload.get("search") or payload.get("directUrls", [""])[0].startswith("https://www.instagram.com/explore/tags/"):
            return [
                {"type": "Image", "shortCode": "image-test",
                 "url": "https://www.instagram.com/p/image-test/"},
                {"type": "Video", "shortCode": "metadata-test",
                 "url": "https://www.instagram.com/reel/metadata-test/",
                 "videoUrl": sample["videoUrl"]},
            ]
        if payload["directUrls"] != [
            "https://www.instagram.com/p/image-test/",
            "https://www.instagram.com/reel/metadata-test/",
        ] or payload.get("resultsLimit") != 2:
            raise PipelineError("Direct lookup did not include all bounded feed candidates.")
        return [
            {"type": "Image", "shortCode": "image-test"},
            sample,
        ]
    requests.post, requests.get, time.sleep = fake_post, fake_get, lambda _seconds: None
    globals()["_run_apify"] = fake_run_apify
    try:
        fallback_items = fetch_trending_reels(cfg)
        if not choose_reel(fallback_items, set(), validate_url=False)["url"].endswith("source.mp4"):
            raise PipelineError("Direct Reel detail fallback did not recover the video candidate.")
        with tempfile.TemporaryDirectory(prefix="reels-dry-run-") as temp:
            history_path = Path(temp) / "history.json"
            post_id = run_pipeline(cfg, history_path)
            saved = load_history(history_path)
            if post_id != "mock-instagram-media-id" or len(saved["posted"]) != 1:
                raise PipelineError("Dry-run did not complete the mocked pipeline.")
            try:
                choose_reel([sample], {"dry-run-001"}, validate_url=False)
            except PipelineError:
                pass
            else:
                raise PipelineError("Duplicate source reel was not rejected.")
    finally:
        requests.post, requests.get, time.sleep = real_post, real_get, real_sleep
        globals()["_run_apify"] = real_run_apify
    log.info("DRY RUN PASS: mocked Apify -> face-swap -> IG container -> 75s wait/status -> publish -> history, plus duplicate rejection.")
    log.info("All HTTP calls were mocked; nothing was posted and the real history.json was unchanged.")

def selection_only(c: Config | None = None, history_path: Path = HISTORY_PATH) -> dict[str, Any]:
    """Real Apify fetch + selection + public-MP4 reachability only.

    No face-swap, Instagram container/publish, or history write. Logs only
    reel id, duration, media domain and reachability (never a signed URL).
    """
    c = c or Config.from_env(live=False)
    history = load_history(history_path)
    posted = {str(x["source_id"]) for x in history["posted"]
              if isinstance(x, dict) and x.get("source_id")}
    try:
        reel = choose_reel(fetch_trending_reels(c), posted)  # validate_url=True
    except PipelineError:
        log.info("selection_only reel_id=none duration=none domain=none reachable=false")
        raise
    domain = urlparse(reel["url"]).hostname or "unknown"
    log.info("selection_only reel_id=%s duration=%.2f domain=%s reachable=true",
             reel["id"], reel["duration"], domain)
    return {"id": reel["id"], "duration": reel["duration"], "domain": domain, "reachable": True}

def run_pipeline(c: Config, history_path: Path = HISTORY_PATH) -> str:
    history = load_history(history_path)
    posted = {str(x["source_id"]) for x in history["posted"]
        if isinstance(x, dict) and x.get("source_id")}
    reel = choose_reel(fetch_trending_reels(c), posted)
    log.info("Selected reel %s (%.2f seconds).", reel["id"], reel["duration"])
    swapped_url = swap_face(reel["url"], c.face_image_url, c, reel["caption"])
    container_id = create_ig_reel_container(c, swapped_url, reel["caption"])
    log.info("Container created. Waiting at least 75 seconds.")
    wait_for_ig_container(c, container_id)
    post_id = publish_ig_reel(c, container_id)
    history["posted"].append({
        "source_id": reel["id"],
        "source_reel_url": reel["raw"].get("url") or reel["raw"].get("permalink") or "",
        "instagram_media_id": post_id,
        "posted_at": datetime.now(timezone.utc).isoformat(),
    })
    save_history(history, history_path)
    log.info("Published Reel %s; duplicate history updated.", post_id)
    return post_id

def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch, face-swap, and publish one Instagram Reel.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate locally without APIs or publishing.")
    mode.add_argument("--selection-only", action="store_true",
                      help="Real Apify fetch + selection + public MP4 reachability; no swap or publishing.")
    args = parser.parse_args()
    try:
        if args.dry_run:
            Config.from_env(live=False)
            dry_run()
        elif args.selection_only:
            selection_only()
        else:
            run_pipeline(Config.from_env(live=True))
        return 0
    except (PipelineError, requests.RequestException, ValueError, json.JSONDecodeError) as e:
        log.error("%s", e)
        return 1

if __name__ == "__main__":
    sys.exit(main())

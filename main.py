from __future__ import annotations
import argparse, hashlib, json, logging, math, mimetypes, os, re, shutil, struct, subprocess, sys, tempfile, time, zlib
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlparse
import requests
from dotenv import load_dotenv
import reel_selection
import hf_pipeline
import account_config
from swap_quality import INSUFFICIENT_FACE_MESSAGE

# GitHub API helper constants
GITHUB_API_BASE = "https://api.github.com"
GITHUB_REPO_OWNER = "pateldev914-sudo"
GITHUB_REPO_NAME = "ai-reel-bot"

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "history.json"
MAX_REEL_SECONDS = 90
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,video/*,*/*;q=0.8",
}
DEFAULT_APIFY_ACTOR_ID = "apify~instagram-scraper"
FALLBACK_APIFY_ACTOR_ID = DEFAULT_APIFY_ACTOR_ID
DEFAULT_REEL_USERNAMES = (
    "_.ri.ti.ka._", "only_nijuuu", "__kashafk", "nishh.versee",
    "tarusheerai", "gaurikakhuranaa", "__vaishhnavi_", "shagunvermaaa_",
)
MAX_SWAP_CANDIDATES = 5
FACE_SWAP_FAILURE_STATUS = "skipped_no_face"
APIFY_TIMEOUT_SECONDS = 120
APIFY_MEMORY_MBYTES = 2048
APIFY_PROFILE_RESULTS_LIMIT = 30
APIFY_DIRECT_LOOKUP_LIMIT = 60
DISCOVERY_ATTEMPTS = 3
APIFY_TRANSIENT_RETRY_DELAYS = (3.0, 8.0)
YTDLP_FAILURE_LIMIT = 6
FFPROBE_TIMEOUT_SECONDS = 30
AUDIO_MEAN_VOLUME_MIN_DB = -65.0
NO_AUDIBLE_AUDIO_MESSAGE = "Candidate Reel has no audible audio track"
SWAP_TIMEOUT_SECONDS = 1800
# CPU InsightFace + GFPGAN can take over an hour on a 30s 1080p Reel; the
# local worker timeout must exceed a full slow-runner CPU render (and match
# the workflow job timeout headroom) or the first timeout leaves the worker
# lock held so every remaining candidate fails with HTTP 429.
LOCAL_WORKER_TIMEOUT_SECONDS = 14400
HTTP_TIMEOUT = (20, 120)
GRAPH_VERSION_DEFAULT = "v27.0"
TOKEN_VALIDATION_GRAPH_VERSION = "v21.0"
TOKEN_REFRESH_THRESHOLD_DAYS = 15
TOKEN_REFRESH_THRESHOLD_SECONDS = TOKEN_REFRESH_THRESHOLD_DAYS * 24 * 60 * 60
TOKEN_NOMINAL_LIFETIME_SECONDS = 60 * 24 * 60 * 60
DEFAULT_REPLICATE_MODEL_VERSION = "104b4a39315349db50880757bc8c1c996c5309e3aa11286b0a3c84dab81fd440"
log = logging.getLogger("ai_reel_bot")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(message)s")


def activate_account_environment(account_id: str | None = None) -> tuple[str, dict[str, Any]]:
    """Map the selected account's secret names to the legacy environment interface."""
    selected, account = account_config.resolve_account(account_id or os.getenv("ACCOUNT_ID", "account_1"))
    os.environ["ACCOUNT_ID"] = selected
    for base_name, account_key in (
        ("IG_USER_ID", "ig_user_id_env"),
        ("IG_ACCESS_TOKEN", "ig_access_token_env"),
        ("FACE_IMAGE_URL", "face_image_url_env"),
    ):
        value = os.getenv(account[account_key], "").strip()
        if base_name == "IG_ACCESS_TOKEN" and not value:
            value = os.getenv("IG_ACCESS_TOKEN", "").strip()
        if base_name == "FACE_IMAGE_URL" and not value:
            value = account.get("face_image_url_default", "")
        os.environ[base_name] = value
    os.environ["APIFY_REEL_USERNAMES"] = ",".join(account["creators"])
    os.environ["ACCOUNT_HISTORY_FILE"] = account["history_file"]
    os.environ["ACCOUNT_QUEUE_TAG"] = account["queue_tag"]
    return selected, account


def selected_history_path(account: dict[str, Any] | None = None) -> Path:
    if account is None:
        _, account = account_config.resolve_account(os.getenv("ACCOUNT_ID", "account_1"))
    return BASE_DIR / account["history_file"]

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
    reel_usernames: tuple[str, ...] = DEFAULT_REEL_USERNAMES

    def __post_init__(self) -> None:
        if len(self.reel_usernames) != 8 or {x.casefold() for x in self.reel_usernames} != {x.casefold() for x in DEFAULT_REEL_USERNAMES}:
            raise PipelineError("Reel discovery is restricted to the configured eight creators.")

    @classmethod
    def from_env(cls, live: bool) -> "Config":
        load_dotenv(BASE_DIR / ".env", override=False)
        activate_account_environment()
        provider = (os.getenv("SWAP_PROVIDER") or "local").strip().lower()
        raw_usernames = os.getenv("APIFY_REEL_USERNAMES", "").strip()
        reel_usernames = DEFAULT_REEL_USERNAMES
        if raw_usernames:
            requested = tuple(name.strip().lstrip("@") for name in raw_usernames.split(",") if name.strip())
            if len(requested) != len(DEFAULT_REEL_USERNAMES) or {x.casefold() for x in requested} != {x.casefold() for x in DEFAULT_REEL_USERNAMES}:
                raise PipelineError("APIFY_REEL_USERNAMES must match the exact eight-creator allowlist.")
        c = cls(
            apify_token=(_apify_tokens(os.getenv("APIFY_TOKENS", ""), os.getenv("APIFY_TOKEN", "")) or ("",))[0],
            actor_id=(os.getenv("APIFY_ACTOR_ID") or DEFAULT_APIFY_ACTOR_ID).strip(),
            search_mode="reel",
            keywords=(),
            result_limit=5,
            swap_provider=provider,
            swap_api_key=os.getenv("SWAP_API_KEY", "").strip(),
            swap_api_url=(os.getenv("SWAP_API_URL") or ("https://api.replicate.com/v1/predictions" if provider == "replicate" else "")).strip(),
            swap_model_version=(os.getenv("SWAP_MODEL_VERSION") or DEFAULT_REPLICATE_MODEL_VERSION).strip(),
            swap_input_json=os.getenv("SWAP_INPUT_JSON", "").strip(),
            face_image_url=os.getenv("FACE_IMAGE_URL", "").strip(),
            ig_user_id=os.getenv("IG_USER_ID", "").strip(),
            ig_access_token=_normalize_access_token(os.getenv("IG_ACCESS_TOKEN", "")),
            graph_version=_graph_version(),
            reel_usernames=reel_usernames,
        )
        if c.swap_provider not in {"fal", "replicate", "custom", "local"}:
            raise PipelineError("SWAP_PROVIDER must be fal, replicate, custom, or local.")
        if live:
            values = {
                "SWAP_API_KEY": c.swap_api_key,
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

def _meta_error_detail(response: requests.Response, credentials: tuple[str, ...] = ()) -> str:
    """Extract Meta's useful error fields while redacting all supplied secrets."""
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        return "no structured Meta error payload"
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return "no structured Meta error payload"

    detail: dict[str, Any] = {}
    for key in ("message", "type", "code", "error_subcode"):
        value = error.get(key)
        if value is not None:
            detail[key] = value
    safe = json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
    for secret in sorted((x for x in credentials if x), key=len, reverse=True):
        for spelling in {secret, quote(secret, safe=""), quote_plus(secret, safe="")}:
            safe = safe.replace(spelling, "<redacted>")
    safe = re.sub(r"(?i)(access_token|input_token|client_secret)=([^&\s\"']+)", r"\1=<redacted>", safe)
    return " ".join(safe.split())[:800] or "no structured Meta error payload"


def _meta_failure(operation: str, response: requests.Response, credentials: tuple[str, ...] = ()) -> PipelineError:
    return PipelineError(
        f"{operation} failed (HTTP {response.status_code}): "
        f"{_meta_error_detail(response, credentials)}"
    )


def _graph_version() -> str:
    version = os.getenv("IG_GRAPH_API_VERSION", "").strip() or GRAPH_VERSION_DEFAULT
    return version if re.fullmatch(r"v\d+\.0", version) else GRAPH_VERSION_DEFAULT


def _normalize_access_token(value: str) -> str:
    return "".join(value.split())


def _detect_and_validate_token(token: str, ig_user_id: str) -> str:
    """Validate the token against the configured Instagram account directly."""
    if not token:
        raise PipelineError("IG_ACCESS_TOKEN is required.")
    if not ig_user_id:
        raise PipelineError("IG_USER_ID is required to validate IG_ACCESS_TOKEN.")

    account_url = (
        f"https://graph.facebook.com/{TOKEN_VALIDATION_GRAPH_VERSION}/"
        f"{quote(ig_user_id, safe='')}"
    )
    try:
        response = requests.get(
            account_url,
            params={"fields": "id,username", "access_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        facebook_error = f"request failed ({type(exc).__name__})"
    else:
        if response.status_code == 200:
            try:
                account = response.json()
            except (ValueError, AttributeError):
                account = None
            if isinstance(account, dict) and account.get("id"):
                return "facebook"
            facebook_error = "HTTP 200 without a valid account ID"
        else:
            facebook_error = _meta_failure(
                "Target Instagram account token validation", response, (token,)
            )

    try:
        response = requests.get(
            f"https://graph.instagram.com/{TOKEN_VALIDATION_GRAPH_VERSION}/me",
            params={"fields": "id,username", "access_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        instagram_error = f"request failed ({type(exc).__name__})"
    else:
        if response.status_code == 200:
            try:
                account = response.json()
            except (ValueError, AttributeError):
                account = None
            if isinstance(account, dict) and account.get("id"):
                return "instagram_login"
            instagram_error = "HTTP 200 without a valid account ID"
        else:
            instagram_error = _meta_failure(
                "Instagram Login token validation", response, (token,)
            )

    raise PipelineError(
        f"Target Instagram account validation failed: Facebook endpoint: "
        f"{facebook_error}; Instagram endpoint: {instagram_error}."
    )


def _token_response(response: requests.Response, operation: str, credentials: tuple[str, ...]) -> tuple[str, int]:
    if response.status_code != 200:
        raise _meta_failure(operation, response, credentials)
    try:
        payload = response.json()
        new_token = str(payload.get("access_token") or "")
        expires_in = int(payload.get("expires_in") or 0)
    except (ValueError, AttributeError, TypeError):
        raise PipelineError(f"{operation} returned invalid JSON.") from None
    if not new_token or not expires_in or "\n" in new_token or "\r" in new_token:
        raise PipelineError(f"{operation} returned no valid token/lifetime.")
    return new_token, expires_in


def _exchange_facebook_token(token: str, app_id: str, app_secret: str) -> tuple[str, int]:
    credentials = (token, app_secret, f"{app_id}|{app_secret}")
    try:
        response = requests.get(
            f"https://graph.facebook.com/{_graph_version()}/oauth/access_token",
            params={"grant_type": "fb_exchange_token", "client_id": app_id,
                    "client_secret": app_secret, "fb_exchange_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise PipelineError(f"Meta Facebook token exchange request failed ({type(exc).__name__}).") from None
    return _token_response(response, "Meta Facebook token exchange", credentials)


def _exchange_instagram_login_token(token: str, app_secret: str) -> tuple[str, int]:
    credentials = (token, app_secret)
    try:
        response = requests.get(
            "https://graph.instagram.com/access_token",
            params={"grant_type": "ig_exchange_token", "client_secret": app_secret,
                    "access_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise PipelineError(f"Meta Instagram token exchange request failed ({type(exc).__name__}).") from None
    return _token_response(response, "Meta Instagram token exchange", credentials)


def _refresh_instagram_login_token(token: str) -> tuple[str, int]:
    try:
        response = requests.get(
            "https://graph.instagram.com/refresh_access_token",
            params={"grant_type": "ig_refresh_token", "access_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise PipelineError(f"Meta Instagram token refresh request failed ({type(exc).__name__}).") from None
    return _token_response(response, "Meta Instagram token refresh", (token,))


def _write_github_env(name: str, value: str) -> None:
    """Write a single-line value to the GitHub Actions environment file."""
    env_file = os.getenv("GITHUB_ENV", "")
    if not env_file:
        raise PipelineError("GITHUB_ENV is unavailable; run this command inside GitHub Actions.")
    if "\n" in value or "\r" in value:
        raise PipelineError("Refusing a multiline value for the GitHub Actions environment.")
    with open(env_file, "a", encoding="utf-8", newline="") as handle:
        handle.write(f"{name}={value}\n")


def _token_fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _facebook_token_debug_details(token: str, app_id: str, app_secret: str) -> dict[str, Any]:
    """Return Meta debug_token metadata, trying app credentials then the token itself."""
    url = f"https://graph.facebook.com/{_graph_version()}/debug_token"
    attempts: list[dict[str, str]] = []
    if app_id and app_secret:
        attempts.append({"input_token": token, "access_token": f"{app_id}|{app_secret}"})
    # debug_token also accepts an app developer's own user token, which lets
    # expiry checks keep working even when app credentials are misconfigured.
    attempts.append({"input_token": token, "access_token": token})
    app_token = f"{app_id}|{app_secret}" if app_id and app_secret else ""
    credentials = tuple(x for x in (token, app_secret, app_token) if x)
    errors: list[str] = []
    for params in attempts:
        try:
            response = requests.get(url, params=params, timeout=20)
        except requests.RequestException as exc:
            errors.append(f"request failed ({type(exc).__name__})")
            continue
        if response.status_code != 200:
            errors.append(str(_meta_failure("Meta Facebook token debug", response, credentials)))
            continue
        try:
            payload = response.json()
        except (ValueError, AttributeError):
            errors.append("invalid JSON response")
            continue
        details = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(details, dict) and details.get("is_valid"):
            return details
        errors.append("token reported invalid")
    raise PipelineError("; ".join(errors) or "Meta Facebook token debug failed")


def _history_token_age_seconds(token: str, history_path: Path, now: datetime) -> int | None:
    try:
        history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(history, dict) or history.get("token_fingerprint") != _token_fingerprint(token):
        return None
    try:
        first_seen = datetime.fromisoformat(str(history["token_first_seen_at"]).replace("Z", "+00:00"))
        if first_seen.tzinfo is None:
            first_seen = first_seen.replace(tzinfo=timezone.utc)
    except (KeyError, ValueError, TypeError):
        return None
    return max(0, int((now - first_seen.astimezone(timezone.utc)).total_seconds()))


def _instagram_token_remaining_seconds(
    token: str, family: str, app_id: str, app_secret: str,
    history_path: Path, now: datetime | None = None,
) -> float | None:
    """Best-effort token lifetime: Meta debug_token, then tracked token age."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if family == "facebook":
        try:
            details = _facebook_token_debug_details(token, app_id, app_secret)
        except PipelineError as exc:
            log.warning("Meta token expiry lookup failed; using tracked token age instead: %s", exc)
        else:
            try:
                expires_at = int(details.get("expires_at") or 0)
            except (TypeError, ValueError):
                expires_at = 0
            if not expires_at:
                return float("inf")
            return float(expires_at - int(now.timestamp()))
    age = _history_token_age_seconds(token, Path(history_path), now)
    if age is None:
        return None
    # Long-lived Meta tokens last 60 days; age since first_seen is a safe lower
    # bound on age, so this never overstates the remaining lifetime.
    return float(TOKEN_NOMINAL_LIFETIME_SECONDS - age)


def _refresh_instagram_token(
    token: str, family: str, app_id: str, app_secret: str, ig_user_id: str,
) -> str:
    """Renew a long-lived token through Meta's provider-specific refresh endpoint."""
    if family == "facebook":
        if not app_id or not app_secret:
            raise PipelineError(
                "Cannot refresh a Facebook Login token without IG_APP_ID and IG_APP_SECRET; "
                "add the 32-character Meta App Secret before the token expires."
            )
        if len(app_secret) != 32:
            raise PipelineError(
                f"IG_APP_SECRET is {len(app_secret)} characters but Meta App Secrets are 32 characters, "
                "so fb_exchange_token cannot renew the token until the GitHub secret is corrected."
            )
        try:
            candidate, lifetime = _exchange_facebook_token(token, app_id, app_secret)
        except PipelineError as error:
            raise PipelineError(f"Facebook token refresh via fb_exchange_token failed: {error}") from None
    elif family == "instagram_login":
        try:
            candidate, lifetime = _refresh_instagram_login_token(token)
        except PipelineError as error:
            message = str(error).casefold()
            if any(term in message for term in (
                "24 hour", "24-hour", "24hours", "at least 24", "older than 24",
            )):
                log.info("Instagram Login token is not yet old enough for ig_refresh_token; keeping it.")
                return token
            raise PipelineError(
                f"Instagram Login token refresh via ig_refresh_token failed: {error}"
            ) from None
    else:
        raise PipelineError(f"Unsupported token family for refresh: {family}")
    if lifetime < TOKEN_REFRESH_THRESHOLD_SECONDS:
        raise PipelineError(
            f"Meta returned a refreshed token with only {lifetime // 86400} days of lifetime "
            f"(minimum {TOKEN_REFRESH_THRESHOLD_DAYS} days)."
        )
    try:
        _detect_and_validate_token(candidate, ig_user_id)
    except PipelineError as error:
        raise PipelineError(f"Refreshed Instagram token failed account validation: {error}") from None
    return candidate


def _update_github_actions_secret(secret_name: str, value: str) -> None:
    """Persist a refreshed token to GitHub Actions secrets using REPO_PAT."""
    repo_pat = os.getenv("REPO_PAT", "").strip()
    if not repo_pat:
        raise PipelineError(
            f"REPO_PAT is required to persist the refreshed token to GitHub secret {secret_name}."
        )
    try:
        from nacl.encoding import Base64Encoder
        from nacl.public import PublicKey, SealedBox
    except ImportError as exc:
        raise PipelineError("PyNaCl is required to persist the refreshed token.") from exc

    base = f"https://api.github.com/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/actions/secrets"
    headers = {
        "Authorization": f"Bearer {repo_pat}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        key_response = requests.get(f"{base}/public-key", headers=headers, timeout=20)
        if key_response.status_code != 200:
            raise PipelineError(f"GitHub public-key request failed (HTTP {key_response.status_code}); check REPO_PAT permissions.")
        public_key_data = key_response.json()
        public_key = PublicKey(public_key_data["key"].encode("ascii"), encoder=Base64Encoder)
        encrypted = SealedBox(public_key).encrypt(value.encode("utf-8"))
        encrypted_value = Base64Encoder.encode(encrypted).decode("ascii")
        update_response = requests.put(
            f"{base}/{secret_name}",
            headers=headers,
            json={"encrypted_value": encrypted_value, "key_id": public_key_data["key_id"]},
            timeout=20,
        )
    except PipelineError:
        raise
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise PipelineError(f"GitHub secret update failed ({type(exc).__name__}).") from None
    if update_response.status_code not in (201, 204):
        raise PipelineError(f"GitHub secret update failed (HTTP {update_response.status_code}); check REPO_PAT permissions.")
    log.info("GitHub Actions secret %s was updated with the refreshed token.", secret_name)


def refresh_instagram_token_for_actions() -> str:
    """Validate the token, renew it inside the 15-day window, and export it.

    A refreshed token is persisted to the GitHub secret that supplied the
    current token (master IG_ACCESS_TOKEN for fallback accounts) using REPO_PAT.
    """
    configured_account_id = os.getenv("ACCOUNT_ID", "account_1")
    _, configured_account = account_config.resolve_account(configured_account_id)
    configured_token_env = configured_account["ig_access_token_env"]
    configured_token_value = os.getenv(configured_token_env, "").strip()
    _, account = activate_account_environment()
    token_env_name = account["ig_access_token_env"]
    source_secret_name = configured_token_env if configured_token_value else "IG_ACCESS_TOKEN"

    token = _normalize_access_token(os.getenv("IG_ACCESS_TOKEN", ""))
    app_id = os.getenv("IG_APP_ID", "").strip()
    app_secret = os.getenv("IG_APP_SECRET", "").strip()
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    effective_token = token
    family = _detect_and_validate_token(token, ig_user_id)
    _write_github_env("IG_TOKEN_MODE", family)

    if app_secret and len(app_secret) != 32:
        log.warning(
            "IG_APP_SECRET is %d characters; Meta App Secrets are 32 characters. "
            "Automatic token renewal will fail until the GitHub secret is corrected.",
            len(app_secret),
        )

    remaining = _instagram_token_remaining_seconds(
        token, family, app_id, app_secret, selected_history_path(account),
    )
    if remaining is None:
        log.warning(
            "Could not determine remaining token validity; skipping automatic refresh for this run. "
            "The token passed direct account validation."
        )
    elif remaining == float("inf"):
        log.info("Instagram token does not expire; skipping automatic refresh.")
    elif remaining < TOKEN_REFRESH_THRESHOLD_SECONDS:
        remaining_days = max(0.0, remaining / 86400)
        log.info(
            "Instagram token has %.1f days remaining (< %d-day refresh threshold); renewing it now.",
            remaining_days, TOKEN_REFRESH_THRESHOLD_DAYS,
        )
        try:
            effective_token = _refresh_instagram_token(
                token, family, app_id, app_secret, ig_user_id,
            )
        except PipelineError as error:
            raise PipelineError(
                f"Instagram token has {remaining_days:.1f} days remaining and automatic renewal failed: {error}"
            ) from None
        if effective_token == token:
            log.info("Instagram token was kept because it is newer than Meta's refresh eligibility window.")
        else:
            _update_github_actions_secret(source_secret_name, effective_token)
    else:
        log.info(
            "Instagram token has %.1f days remaining (>= %d-day refresh threshold); skipping refresh.",
            remaining / 86400, TOKEN_REFRESH_THRESHOLD_DAYS,
        )

    print(f"::add-mask::{effective_token}", flush=True)
    _write_github_env("IG_ACCESS_TOKEN", effective_token)
    if token_env_name != "IG_ACCESS_TOKEN":
        _write_github_env(token_env_name, effective_token)
    log.info("Instagram token pre-flight passed; the effective token is available to later workflow steps.")
    return effective_token

def response_detail(response: requests.Response) -> str:
    """Surface bounded API error detail while redacting signed URLs."""
    content_type = str(getattr(response, "headers", {}).get("Content-Type", "")).split(";", 1)[0].lower()
    if content_type and not (
        content_type.startswith("text/")
        or content_type in {"application/json", "application/problem+json", "application/xml"}
    ):
        return f"non-text response ({content_type})"
    try:
        payload = response.json()
        detail = payload.get("detail") or payload.get("error") or payload.get("message") or payload
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False)
    except (ValueError, AttributeError):
        detail = response.text
    text = re.sub(r"https?://\S+", "<url>", " ".join(str(detail).split()))
    return text[:600] or "no error detail"


def local_worker_error(response: requests.Response, endpoint: str, c: Config) -> str:
    """Return bounded JSON detail from the local worker, redacting credentials."""
    try:
        payload = response.json()
        detail: Any = payload.get("detail", payload) if isinstance(payload, dict) else payload
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False)
    except (ValueError, AttributeError):
        detail = response.text
    text = " ".join(str(detail).split()) or "no response body"
    for secret in (c.swap_api_key, c.ig_access_token):
        if secret:
            text = text.replace(secret, "<redacted>")
    text = re.sub(r"(?i)bearer\s+\S+", "Bearer <redacted>", text)
    return f"Local worker {endpoint} returned HTTP {response.status_code}; JSON detail: {text[:1200]}"


def _is_complete_identity_image(path: Path) -> bool:
    """Recognize complete image payloads that some CDNs return with HTTP 503."""
    try:
        with path.open("rb") as image:
            file_size = path.stat().st_size
            signature = image.read(8)
            if signature == b"\x89PNG\r\n\x1a\n":
                first_chunk = True
                has_image_data = False
                while True:
                    header = image.read(8)
                    if len(header) != 8:
                        return False
                    length, chunk_type = struct.unpack(">I4s", header)
                    is_header = first_chunk
                    if is_header and (chunk_type != b"IHDR" or length != 13):
                        return False
                    first_chunk = False
                    if length + 4 > file_size - image.tell():
                        return False
                    chunk = image.read(length)
                    crc_bytes = image.read(4)
                    if len(chunk) != length or len(crc_bytes) != 4:
                        return False
                    if is_header and not all(struct.unpack(">II", chunk[:8])):
                        return False
                    expected_crc, = struct.unpack(">I", crc_bytes)
                    if zlib.crc32(chunk_type + chunk) & 0xFFFFFFFF != expected_crc:
                        return False
                    if chunk_type == b"IDAT":
                        has_image_data = True
                    if chunk_type == b"IEND":
                        return has_image_data and length == 0 and not image.read(1)
            if signature[:2] == b"\xff\xd8":
                image.seek(0, os.SEEK_END)
                if image.tell() < 4:
                    return False
                image.seek(-2, os.SEEK_END)
                return image.read(2) == b"\xff\xd9"
            if signature[:4] == b"RIFF":
                image.seek(0, os.SEEK_END)
                size = image.tell()
                image.seek(8)
                return (
                    size >= 12
                    and image.read(4) == b"WEBP"
                    and struct.unpack("<I", signature[4:8])[0] + 8 == size
                )
    except (OSError, struct.error):
        return False
    return False


def _github_api(url: str, token: str, method: str = "GET", **kwargs) -> requests.Response:
    """Make a GitHub API request with error handling."""
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if method == "GET":
        resp = requests.get(url, headers=headers, **kwargs)
    elif method == "POST":
        resp = requests.post(url, headers=headers, **kwargs)
    elif method == "PATCH":
        resp = requests.patch(url, headers=headers, **kwargs)
    else:
        raise ValueError(f"Unsupported method: {method}")
    return resp

def _get_github_token() -> str:
    """Get the GITHUB_TOKEN from the environment."""
    return os.getenv("GITHUB_TOKEN", "")

def _create_or_get_release(token: str, tag_suffix: str = "") -> dict:
    """Create or get a GitHub Release for uploading the reel video."""
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    releases_url = f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases"
    resp = requests.get(releases_url, headers=headers)
    if resp.status_code != 200:
        raise PipelineError(f"Cannot list releases: {resp.status_code}")
    releases = resp.json()
    # Look for an existing release with our tag prefix
    for r in releases:
        tag = r.get("tag_name", "")
        if tag.startswith("reel-"):
            return r
    # Create a new release
    create_resp = requests.post(
        f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases",
        headers=headers,
        json={
            "tag_name": f"reel-{int(time.time())}",
            "name": f"Reel Upload {time.strftime('%Y-%m-%d')}",
            "body": "Auto-generated reel video upload",
            "draft": False,
            "prerelease": False,
        }
    )
    if create_resp.status_code != 201:
        raise PipelineError(f"Cannot create GitHub Release: {create_resp.status_code}")
    return create_resp.json()

def _upload_asset_to_release(token: str, release_id: int, video_path: Path) -> tuple[str, int | None]:
    """Upload a temporary video asset and return its public URL and asset ID."""
    upload_url = f"https://uploads.github.com/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases/{release_id}/assets"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "video/mp4",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    with open(video_path, "rb") as f:
        resp = requests.post(
            upload_url,
            params={"name": f"reel-{int(time.time())}.mp4"},
            headers=headers,
            data=f,
            timeout=(20, 300),
        )
    if resp.status_code != 201:
        raise PipelineError(f"Cannot upload video asset (HTTP {resp.status_code}).")
    asset = resp.json()
    return asset.get("browser_download_url", ""), asset.get("id")

def _delete_release_asset(token: str, asset_id: int | str) -> None:
    """Delete one temporary Release asset. Callers must treat failure as non-fatal."""
    url = f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases/assets/{asset_id}"
    response = requests.delete(url, headers={
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }, timeout=HTTP_TIMEOUT)
    if response.status_code != 204:
        raise PipelineError(f"GitHub Release asset deletion returned HTTP {response.status_code}.")


def _ready_queue_assets(token: str, queue_tag: str | None = None) -> list[dict[str, Any]]:
    """Return MP4 assets from one account's public queue release, oldest first."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    queue_tag = queue_tag or os.getenv("ACCOUNT_QUEUE_TAG", "ready-queue")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", queue_tag):
        raise PipelineError("Configured queue tag contains unsupported characters.")
    url = f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases/tags/{quote(queue_tag, safe='')}"
    response = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT)
    if response.status_code == 404:
        return []
    if response.status_code != 200:
        raise PipelineError(f"Cannot read ready-queue GitHub Release (HTTP {response.status_code}).")
    release = response.json()
    assets = release.get("assets", [])
    if not isinstance(assets, list):
        raise PipelineError("ready-queue release returned an invalid assets list.")
    return sorted(
        (asset for asset in assets
         if isinstance(asset, dict)
         and str(asset.get("name", "")).lower().endswith(".mp4")
         and asset.get("id") is not None
         and is_mp4_url(asset.get("browser_download_url"))),
        key=lambda asset: (asset.get("created_at", ""), asset.get("id", 0)),
    )


def _select_ready_queue_asset(assets: list[dict[str, Any]], history: dict[str, Any],
                              shared_ids: set[str] | None = None) -> dict[str, Any] | None:
    """Deduplicate queued items and prefer the filename class for the next ratio slot."""
    def source_id(asset: dict[str, Any]) -> str:
        stem = Path(str(asset.get("name", ""))).stem
        return stem[len("collab_"):] if stem.casefold().startswith("collab_") else stem

    already_posted = _history_source_ids(history) | (shared_ids or set())
    already_posted_asset_ids = {
        str(row.get("queue_asset_id")) for row in history.get("posted", [])
        if isinstance(row, dict) and row.get("queue_asset_id") is not None
    }
    eligible = [
        candidate for candidate in assets
        if source_id(candidate) not in already_posted
        and str(candidate.get("id")) not in already_posted_asset_ids
    ]
    if not eligible:
        return None
    prior_count = int(history.get("published_count", len(history.get("posted", []))))
    want_collab = is_collab_post(prior_count)
    preferred = [
        candidate for candidate in eligible
        if str(candidate.get("name", "")).casefold().startswith("collab_") == want_collab
    ]
    return preferred[0] if preferred else eligible[0]


def run_queue_pipeline(c: Config, history_path: Path = HISTORY_PATH) -> str:
    """Publish one pre-rendered, rights-cleared MP4 from the ready-queue release."""
    _validate_instagram_token_at_start(c)
    history = load_history(history_path)
    track_instagram_token_age(history, c.ig_access_token)
    save_history(history, history_path)

    github_token = _get_github_token().strip()
    if not github_token:
        raise PipelineError("GITHUB_TOKEN is required to read and remove ready-queue assets.")
    queue_tag = os.getenv("ACCOUNT_QUEUE_TAG", "ready-queue")
    assets = _ready_queue_assets(github_token, queue_tag)
    asset = _select_ready_queue_asset(assets, history, _all_history_source_ids(history))
    if asset is None:
        log.info("Queue empty for %s: falling back to automatic Reel discovery, face replacement, and publishing.", queue_tag)
        # Queue assets always take precedence. When none are available, require the
        # complete live configuration before discovering or processing source Reels.
        live_config = Config.from_env(live=True)
        return run_pipeline(live_config, history_path)

    source_id = Path(str(asset["name"])).stem
    if source_id.casefold().startswith("collab_"):
        source_id = source_id[len("collab_"):]
    video_url = str(asset["browser_download_url"])
    next_number = int(history.get("published_count", len(history.get("posted", [])))) + 1
    collab_slot = is_collab_post(next_number - 1)
    caption = build_seo_caption(
        is_collab=collab_slot, seed=str(asset.get("label") or ""), post_number=next_number,
        persona=os.getenv("ACCOUNT_PERSONA", "")
    )
    container_id = create_ig_reel_container(c, video_url, caption)
    wait_for_ig_container(c, container_id)
    post_id = publish_ig_reel(c, container_id)

    # Persist the published media ID before cleanup so a cleanup interruption
    # cannot make the same queued Reel eligible for another publication.
    history["posted"].append({
        "source_id": source_id,
        "source_reel_url": video_url,
        "instagram_media_id": post_id,
        "posted_at": datetime.now(timezone.utc).isoformat(),
        "queue_asset_id": str(asset["id"]),
        "content_mode": "brand_collab" if collab_slot else "viral_aesthetic",
    })
    history["published_count"] = next_number
    save_history(history, history_path)

    # Publish success is authoritative; cleanup is best-effort and never rolls it back.
    try:
        _delete_release_asset(github_token, asset["id"])
        log.info("Deleted ready-queue asset %s after publishing.", asset["id"])
    except Exception as exc:
        log.warning("Instagram publish succeeded, but ready-queue asset %s could not be deleted: %s",
                    asset["id"], exc)
    log.info("Published queued Reel %s from asset %s.", post_id, source_id)
    return post_id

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

def apify_input(c: Config, direct_urls: list[str] | None = None, rotation_index: int = 0) -> dict[str, Any]:
    if direct_urls:
        # Detail lookups are only formed from Reels returned by an allowlisted creator profile.
        return {"directUrls": direct_urls, "resultsType": "posts", "resultsLimit": len(direct_urls)}
    names = c.reel_usernames
    offset = rotation_index % len(names)
    rotated = names[offset:] + names[:offset]
    return {"directUrls": [f"https://www.instagram.com/{name}/reels/" for name in rotated],
            "resultsType": "posts", "resultsLimit": 1}

def _profile_payloads(c: Config, rotation_index: int = 0) -> list[dict[str, Any]]:
    names = c.reel_usernames
    offset = rotation_index % len(names)
    rotated = names[offset:] + names[:offset]
    return [
        {
            "directUrls": [f"https://www.instagram.com/{username}/reels/"],
            "resultsType": "posts",
            "resultsLimit": APIFY_PROFILE_RESULTS_LIMIT,
        }
        for username in rotated
    ]

def _hashtag_payloads(c: Config) -> list[dict[str, Any]]:
    # Deliberately disabled: discovery must never fall back to hashtags.
    return []

def _feed_payloads(c: Config, rotation_index: int = 0) -> list[dict[str, Any]]:
    """Build only allowlisted creator-profile inputs, in fair rotating order."""
    return _profile_payloads(c, rotation_index)

def _apify_tokens(pool: str, fallback: str = "") -> tuple[str, ...]:
    """Prefer the configured pool; never include credentials in diagnostics."""
    tokens = [part.strip() for part in re.split(r"[,\n]+", pool) if part.strip()]
    if not tokens and fallback.strip():
        tokens = [fallback.strip()]
    return tuple(dict.fromkeys(tokens))


# Avoid reusing a token that has already hit a hard quota in this process.
_apify_exhausted: set[str] = set()


def _apify_quota_error(status: int, detail: Any) -> bool:
    text = str(detail).casefold()
    return status == 402 or (status == 403 and any(
        phrase in text for phrase in ("quota", "usage hard limit", "usage limit", "credits exhausted")
    ))


def _run_apify(
    c: Config,
    payload: dict[str, Any],
    *,
    actor_id: str | None = None,
    timeout_seconds: int = APIFY_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    actor = quote((actor_id or c.actor_id).replace("/", "~"), safe="~")
    url = f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"
    tokens = _apify_tokens(os.getenv("APIFY_TOKENS", ""), c.apify_token or os.getenv("APIFY_TOKEN", ""))
    if not tokens:
        raise PipelineError("APIFY_TOKEN or APIFY_TOKENS is required.")
    for token_index, token in enumerate(tokens, start=1):
        fingerprint = hashlib.sha256(token.encode()).hexdigest()
        if fingerprint in _apify_exhausted:
            continue
        for attempt in range(3):
            try:
                r = requests.post(url, params={
                        "clean": "true", "format": "json", "timeout": timeout_seconds,
                        "memory": APIFY_MEMORY_MBYTES,
                    }, headers={"Authorization": f"Bearer {token}"},
                    json=payload, timeout=(30, timeout_seconds + 30))
            except requests.Timeout as exc:
                if attempt < 2:
                    delay = APIFY_TRANSIENT_RETRY_DELAYS[min(attempt, 1)]
                    log.warning("Apify request timed out on attempt %d/3; retrying in %.0fs.",
                                attempt + 1, delay)
                    time.sleep(delay)
                    continue
                raise PipelineError(f"Apify request timed out after {timeout_seconds} seconds.") from exc
            except requests.RequestException as exc:
                if attempt < 2:
                    delay = APIFY_TRANSIENT_RETRY_DELAYS[min(attempt, 1)]
                    log.warning("Apify transport attempt %d/3 failed (%s); retrying in %.0fs",
                                attempt + 1, type(exc).__name__, delay)
                    time.sleep(delay)
                    continue
                raise PipelineError("Apify request lost its connection after 3 attempts.") from exc

            if r.status_code >= 400:
                try:
                    detail = r.json()
                except ValueError:
                    detail = ""
                if _apify_quota_error(r.status_code, detail):
                    _apify_exhausted.add(fingerprint)
                    log.warning("Apify token %d/%d reached its quota (HTTP %d); trying remaining tokens.",
                                token_index, len(tokens), r.status_code)
                    break
                transient = r.status_code in {408, 425, 429} or r.status_code >= 500
                if transient and attempt < 2:
                    delay = APIFY_TRANSIENT_RETRY_DELAYS[min(attempt, 1)]
                    log.warning("Apify HTTP %d attempt %d/3 failed; retrying in %.0fs",
                                r.status_code, attempt + 1, delay)
                    time.sleep(delay)
                    continue
                # Do not expose response bodies that may contain credentials.
                raise PipelineError(f"Apify HTTP {r.status_code}: request rejected.")

            data = r.json()
            if isinstance(data, dict):
                data = data.get("items") or data.get("data") or []
            if not isinstance(data, list):
                raise PipelineError("Apify response was not a list.")
            return [x for x in data if isinstance(x, dict)]
    raise PipelineError("Apify monthly usage hard limit exceeded for all configured tokens.")


def _shared_discovery_path() -> Path | None:
    value = os.getenv("DISCOVERED_REELS_PATH", "").strip()
    return Path(value) if value else None


def _load_shared_discovery() -> list[dict[str, Any]] | None:
    path = _shared_discovery_path()
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineError("Shared discovery artifact could not be read.") from exc
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise PipelineError("Shared discovery artifact must contain a list of Reel records.")
    return data


def discover_reels(path: Path) -> None:
    """Write one allowlisted discovery snapshot for the current workflow run."""
    c = Config.from_env(live=False)
    posted = _all_history_source_ids({})
    candidates: list[dict[str, Any]] = []
    for attempt in range(DISCOVERY_ATTEMPTS):
        try:
            raw_items = fetch_trending_reels(
                c, rotation_index=attempt, posted_ids=posted,
                supplement=True, min_candidates=MAX_SWAP_CANDIDATES,
            )
            items = filter_creator_reels(_dedupe_discovery_items(raw_items), c.reel_usernames)
            candidates = choose_reel_candidates(
                items, posted, limit=max(1, len(items)), validate_url=False
            )
        except PipelineError as exc:
            if not _is_transient_apify_error(exc):
                raise
            if attempt + 1 >= DISCOVERY_ATTEMPTS:
                log.error("Shared discovery failed transiently after %d attempts; writing an "
                          "empty snapshot so accounts can retry discovery individually: %s",
                          DISCOVERY_ATTEMPTS, exc)
                candidates = []
                break
            delay = APIFY_TRANSIENT_RETRY_DELAYS[min(attempt, len(APIFY_TRANSIENT_RETRY_DELAYS) - 1)]
            log.warning("Shared discovery attempt %d/%d failed transiently (%s); retrying in %.0fs.",
                        attempt + 1, DISCOVERY_ATTEMPTS, exc, delay)
            time.sleep(delay)
            continue
        if candidates:
            break
        # A successful fetch with no eligible unposted Reel will return the same
        # creator window on retry, so stop rather than burning Apify quota.
        if raw_items:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([item["raw"] for item in candidates], ensure_ascii=False), encoding="utf-8")
    log.info("Shared discovery saved %d unposted Reel records.", len(candidates))


def _is_transient_apify_error(exc: PipelineError) -> bool:
    message = str(exc)
    return (
        ("Apify HTTP 400" in message and
         any(value in message for value in ("TIMED-OUT", "timed out", "run-failed")))
        or any(value in message for value in (
            "Apify HTTP 408", "Apify HTTP 425", "Apify HTTP 429", "Apify HTTP 5",
            "timed out", "lost its connection",
        ))
    )

def _probe_reel_duration(media_url: str) -> float | None:
    """Read the actual video duration. Graph business_discovery does not expose it."""
    executable = shutil.which("ffprobe")
    if not executable:
        raise PipelineError("ffprobe is required for Instagram discovery. Install FFmpeg.")
    last_error = "unavailable"
    for attempt in range(3):
        timeout_seconds = (FFPROBE_TIMEOUT_SECONDS, 25, 20)[attempt]
        try:
            result = subprocess.run(
                [executable, "-v", "error",
                 "-rw_timeout", str(int(timeout_seconds * 1_000_000)),
                 "-analyzeduration", "15000000", "-probesize", "5000000",
                 "-user_agent", DOWNLOAD_HEADERS["User-Agent"],
                 "-protocol_whitelist", "https,tls,tcp,crypto",
                 "-show_entries", "format=duration:stream=codec_type,duration", "-of", "json", media_url],
                capture_output=True, text=True, timeout=timeout_seconds + 5, check=False,
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                streams = data.get("streams") or []
                if any(stream.get("codec_type") == "video" for stream in streams):
                    value = float((data.get("format") or {}).get("duration") or
                                  next((stream.get("duration") for stream in streams
                                        if stream.get("codec_type") == "video" and stream.get("duration")), 0))
                    if math.isfinite(value) and value > 0:
                        return value
                last_error = "no video stream or duration"
            else:
                last_error = f"exit status {result.returncode}"
        except subprocess.TimeoutExpired:
            last_error = f"timed out after {timeout_seconds}s"
        except (OSError, ValueError, TypeError, KeyError) as exc:
            last_error = type(exc).__name__
        if attempt < 2:
            time.sleep((1.0, 2.0)[attempt])
    log.warning("ffprobe could not read Reel duration after 3 attempts (%s); skipping candidate.", last_error)
    return None


_INSTAGRAM_PERMALINK_PATH = re.compile(r"^/(?:reel|reels|p|tv)/([A-Za-z0-9_-]+)/?$")


def _instagram_shortcode_from_permalink(permalink: Any) -> str:
    """Return the Reel shortcode from a public Instagram permalink, or ''."""
    value = str(permalink or "").strip()
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname not in {"instagram.com", "www.instagram.com"}:
        return ""
    if parsed.username or parsed.password:
        return ""
    match = _INSTAGRAM_PERMALINK_PATH.fullmatch(parsed.path)
    return match.group(1) if match else ""


class _YtDlpQuietLogger:
    def debug(self, message: str) -> None:
        pass

    def info(self, message: str) -> None:
        pass

    def warning(self, message: str) -> None:
        pass

    def error(self, message: str) -> None:
        pass


def _require_audio_tools() -> tuple[str, str]:
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise PipelineError("ffmpeg and ffprobe are required to verify Reel audio. Install FFmpeg.")
    return ffprobe, ffmpeg


def _has_audio_stream(path: Path, ffprobe: str | None = None) -> bool:
    """Return True only when ffprobe reports an audio stream (codec_type == 'audio')."""
    executable = ffprobe or shutil.which("ffprobe")
    if not executable:
        raise PipelineError("ffprobe is required to verify Reel audio. Install FFmpeg.")
    try:
        result = subprocess.run(
            [executable, "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=codec_type", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False
    try:
        streams = (json.loads(result.stdout or "{}") or {}).get("streams") or []
    except (ValueError, TypeError, AttributeError):
        return False
    return any(isinstance(stream, dict) and stream.get("codec_type") == "audio"
               for stream in streams)


def _mean_audio_volume_db(path: Path, ffmpeg: str | None = None) -> float | None:
    """Read ffmpeg volumedetect mean_volume (dB), or None when it cannot be measured."""
    executable = ffmpeg or shutil.which("ffmpeg")
    if not executable:
        raise PipelineError("ffmpeg is required to verify Reel audio. Install FFmpeg.")
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-nostats", "-i", str(path),
             "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"mean_volume:\s*(-?(?:inf|\d+(?:\.\d+)?))\s*dB",
                      result.stderr or "", re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _require_audible_audio(path: Path, label: str = "Candidate Reel") -> None:
    """Reject audio-less or silent videos before and after face-swap."""
    ffprobe, ffmpeg = _require_audio_tools()
    if not _has_audio_stream(path, ffprobe=ffprobe):
        log.warning("%s has no audio stream; rejecting candidate.", label)
        raise PipelineError(NO_AUDIBLE_AUDIO_MESSAGE)
    mean_volume = _mean_audio_volume_db(path, ffmpeg=ffmpeg)
    if mean_volume is None or not math.isfinite(mean_volume) or mean_volume <= AUDIO_MEAN_VOLUME_MIN_DB:
        log.warning("%s audio is not audible (mean_volume=%s dB, minimum %.1f dB); rejecting candidate.",
                    label, mean_volume, AUDIO_MEAN_VOLUME_MIN_DB)
        raise PipelineError(NO_AUDIBLE_AUDIO_MESSAGE)


def _resolve_permalink_video(permalink: str) -> str:
    """Resolve a public Instagram Reel permalink to a direct HTTPS MP4 URL with yt-dlp."""
    if not _instagram_shortcode_from_permalink(permalink):
        raise PipelineError("Reel permalink is not a public Instagram URL.")
    try:
        import yt_dlp
    except ImportError:
        raise PipelineError("yt-dlp is required to resolve Reels from permalinks.") from None
    options = {
        "quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
        # Prefer a single progressive MP4 that already contains both video and
        # audio; never select a video-only DASH stream (acodec == "none").
        "format": "best[ext=mp4][vcodec!=none][acodec!=none]/best[vcodec!=none][acodec!=none]",
        "socket_timeout": 60, "retries": 5, "extractor_retries": 3,
        "fragment_retries": 5, "http_headers": DOWNLOAD_HEADERS,
        "logger": _YtDlpQuietLogger(),
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(permalink, download=False)
    except Exception as exc:
        raise PipelineError(f"yt-dlp could not resolve permalink ({type(exc).__name__}).") from None
    if isinstance(info, dict) and info.get("entries"):
        info = next((entry for entry in info["entries"] if isinstance(entry, dict)), None)
    if not isinstance(info, dict):
        raise PipelineError("yt-dlp did not return video metadata for permalink.")
    formats = []
    if isinstance(info.get("requested_formats"), list):
        formats.extend(info["requested_formats"])
    if isinstance(info.get("formats"), list):
        formats.extend(info["formats"])

    def has_video_and_audio(fmt: dict[str, Any]) -> bool:
        return (str(fmt.get("vcodec") or "none").lower() not in {"", "none"}
                and str(fmt.get("acodec") or "none").lower() not in {"", "none"})

    candidates = [str(fmt.get("url") or "") for fmt in formats
                  if isinstance(fmt, dict) and has_video_and_audio(fmt)]
    if has_video_and_audio(info):
        candidates.append(str(info.get("url") or ""))
    for candidate in candidates:
        parsed = urlparse(candidate.strip())
        if (parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password
                and not str(parsed.path).lower().endswith((".m3u8", ".mpd"))):
            return candidate.strip()
    raise PipelineError("yt-dlp returned no direct HTTPS video+audio URL for permalink.")


def _resolve_permalink_or_empty(permalink: str) -> str:
    last_error = "no direct video URL returned"
    shortcode = _instagram_shortcode_from_permalink(permalink)
    for attempt in range(4):
        target = permalink
        if shortcode and attempt >= 2:
            # Instagram sometimes rate-limits one permalink form; try the
            # equivalent canonical /p/<shortcode>/ path on later attempts.
            target = f"https://www.instagram.com/p/{shortcode}/"
        try:
            return _resolve_permalink_video(target)
        except PipelineError as exc:
            last_error = str(exc)
            if attempt < 3:
                time.sleep((1.5, 3.5, 7.0)[attempt])
    log.warning("yt-dlp could not resolve a public Reel after 4 attempts: %s", last_error)
    return ""


def _normalize_business_media(media: dict[str, Any], username: str) -> dict[str, Any] | None:
    if not isinstance(media, dict) or not (
        str(media.get("media_type", "")).upper() == "VIDEO" or
        str(media.get("media_product_type", "")).upper() == "REELS"
    ):
        return None
    media_url = str(media.get("media_url") or "").strip()
    permalink = str(media.get("permalink") or "").strip()
    permalink_shortcode = _instagram_shortcode_from_permalink(permalink)
    shortcode = permalink_shortcode or str(media.get("shortcode") or "").strip()
    if shortcode and not re.fullmatch(r"[A-Za-z0-9_-]+", shortcode):
        shortcode = ""
    if media_url:
        parsed = urlparse(media_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            return None
    elif not permalink_shortcode:
        # Meta omits media_url for Reels; accept a public permalink and resolve the MP4 later.
        return None
    native_id = str(media.get("id") or "").strip()
    if not native_id and not shortcode:
        return None
    item = {"id": native_id or shortcode, "shortCode": shortcode or native_id,
            "ownerUsername": username, "type": "Video", "productType": "clips",
            "videoUrl": media_url, "caption": str(media.get("caption") or ""),
            "likesCount": media.get("like_count") or 0,
            "commentsCount": media.get("comments_count") or 0,
            "timestamp": media.get("timestamp") or "",
            "thumbnailUrl": str(media.get("thumbnail_url") or "")}
    if shortcode:
        item["url"] = f"https://www.instagram.com/reel/{shortcode}/"
    if not media_url:
        item["permalink"] = item.get("url") or permalink
    return item


def _graph_error_is_transient(status_code: int, payload: Any) -> bool:
    if status_code in {408, 425, 429, 500, 502, 503, 504}:
        return True
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            try:
                code = int(error.get("code") or 0)
            except (TypeError, ValueError):
                code = 0
            try:
                subcode = int(error.get("error_subcode") or 0)
            except (TypeError, ValueError):
                subcode = 0
            if code in {4, 17, 32, 613} or subcode in {2207042, 2207051}:
                return True
    return False


def _fetch_business_discovery(c: Config, rotation_index: int = 0,
                              posted_ids: set[str] | None = None) -> list[dict[str, Any]]:
    if not c.ig_user_id or not c.ig_access_token:
        raise PipelineError("Instagram discovery requires IG_USER_ID and IG_ACCESS_TOKEN.")
    if c.ig_access_token.startswith("IGAA"):
        raise PipelineError("Business Discovery requires a Facebook Login token with Instagram permissions.")
    if not re.fullmatch(r"[0-9]+", c.ig_user_id):
        raise PipelineError("Instagram discovery requires a numeric IG_USER_ID.")
    posted_ids = posted_ids or set()
    names = c.reel_usernames
    start = rotation_index % len(names)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    ytdlp_state = {"consecutive_failures": 0, "disabled": False}
    for username in names[start:] + names[:start]:
        fields = (f"business_discovery.username({username})"
                  "{media.limit(25){id,permalink,media_type,media_product_type,media_url,"
                  "thumbnail_url,caption,like_count,comments_count,timestamp}}")
        response = None
        payload = {}
        for attempt in range(4):
            try:
                response = requests.get(
                    f"https://graph.facebook.com/{c.graph_version}/{c.ig_user_id}",
                    params={"fields": fields},
                    headers={"Authorization": f"Bearer {c.ig_access_token}"}, timeout=HTTP_TIMEOUT,
                )
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
            except requests.RequestException as exc:
                response = None
                payload = {}
                if attempt == 3:
                    log.warning("Business Discovery for %s failed after retries (%s); continuing.",
                                username, type(exc).__name__)
                    break
                time.sleep((2.0, 6.0, 12.0)[attempt])
                continue
            if response.status_code == 200:
                break
            if _graph_error_is_transient(response.status_code, payload) and attempt < 3:
                log.warning("Business Discovery for %s got transient HTTP %s; retrying (%d/3).",
                            username, response.status_code, attempt + 1)
                time.sleep((2.0, 6.0, 12.0)[attempt])
                continue
            break
        if response is None:
            continue
        if response.status_code != 200 or not isinstance(payload, dict):
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
            error = error if isinstance(error, dict) else {}
            message = str(error.get("message") or "no Meta error message")
            for secret in (c.ig_access_token,):
                if secret:
                    message = message.replace(secret, "<redacted>")
            message = re.sub(r"https?://\S+", "<url>", " ".join(message.split()))[:500]
            log.warning("Business Discovery for %s failed (HTTP %s, code=%s, subcode=%s): %s; continuing.",
                        username, response.status_code, error.get("code"), error.get("error_subcode"), message)
            continue
        discovery = payload.get("business_discovery")
        media = discovery.get("media") if isinstance(discovery, dict) else None
        records = media.get("data") if isinstance(media, dict) else None
        if not isinstance(records, list):
            log.warning("Business Discovery returned no media for %s; continuing.", username)
            continue
        normalized = []
        for record in records:
            item = _normalize_business_media(record, username)
            if not item:
                continue
            identifiers = {item["id"], item["shortCode"]}
            if identifiers & (posted_ids | seen):
                continue
            seen.update(identifiers)
            normalized.append(item)
        missing_video = [item for item in normalized if not item.get("videoUrl")]
        if missing_video and not ytdlp_state["disabled"]:
            # Meta omits media_url for Reels; resolve those from public permalinks in
            # small batches. If the runner is blocked from anonymous yt-dlp lookups,
            # stop early and let the Apify/permalink fallback handle the shortage.
            for start_index in range(0, len(missing_video), 3):
                if ytdlp_state["disabled"]:
                    break
                batch = missing_video[start_index:start_index + 3]
                with ThreadPoolExecutor(max_workers=3) as executor:
                    resolved_urls = list(executor.map(
                        _resolve_permalink_or_empty,
                        (item.get("permalink") or item.get("url") or "" for item in batch),
                    ))
                for item, url in zip(batch, resolved_urls):
                    if url:
                        item["videoUrl"] = url
                        ytdlp_state["consecutive_failures"] = 0
                    else:
                        ytdlp_state["consecutive_failures"] += 1
                        if (ytdlp_state["consecutive_failures"] >= YTDLP_FAILURE_LIMIT
                                and not ytdlp_state["disabled"]):
                            ytdlp_state["disabled"] = True
                            log.warning("yt-dlp failed %d consecutive Reels; deferring remaining "
                                        "permalinks to Apify/fallback.", YTDLP_FAILURE_LIMIT)
                            break
        if missing_video:
            for item in missing_video:
                if not item.get("videoUrl"):
                    log.warning("Business Discovery could not resolve Reel %s from its permalink; continuing.",
                                item["id"])
            normalized = [item for item in normalized if item.get("videoUrl")]
        count = 0
        # Probe concurrently with a small bound so one slow CDN cannot stall discovery.
        if normalized:
            with ThreadPoolExecutor(max_workers=4) as executor:
                durations = executor.map(_probe_reel_duration, (item["videoUrl"] for item in normalized))
                for item, duration in zip(normalized, durations):
                    if duration is None or duration < 1 or duration > MAX_REEL_SECONDS:
                        continue
                    item["videoDuration"] = duration
                    items.append(item)
                    count += 1
        log.info("Business Discovery found %d eligible videos for %s.", count, username)
    return items


def _discovery_item_key(item: dict[str, Any]) -> str:
    code = first(item, ("shortCode", "shortcode", "short_code", "code"))
    if code:
        return str(code).casefold()
    permalink = first(item, ("url", "permalink", "postUrl", "post_url"))
    if permalink:
        value = str(permalink).rstrip("/")
        shortcode = _instagram_shortcode_from_permalink(value)
        if shortcode:
            return shortcode.casefold()
        return value.casefold()
    native_id = first(item, ("id", "pk", "mediaId", "media_id"))
    return str(native_id).casefold() if native_id else ""


def _dedupe_discovery_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        key = _discovery_item_key(item)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(item)
    return unique


def _fetch_apify_reels_with_retry(c: Config, rotation_index: int = 0,
                                  attempts: int = DISCOVERY_ATTEMPTS) -> list[dict[str, Any]]:
    last_error: PipelineError | None = None
    attempts = max(1, int(attempts))
    for attempt in range(attempts):
        try:
            return _fetch_apify_reels(c, rotation_index + attempt)
        except PipelineError as exc:
            last_error = exc
            if ("monthly usage hard limit exceeded" in str(exc).casefold()
                    or not _is_transient_apify_error(exc) or attempt + 1 >= attempts):
                raise
            delay = APIFY_TRANSIENT_RETRY_DELAYS[min(attempt, len(APIFY_TRANSIENT_RETRY_DELAYS) - 1)]
            log.warning("Apify discovery attempt %d/%d failed transiently (%s); rotating creators and retrying in %.0fs.",
                        attempt + 1, attempts, exc, delay)
            time.sleep(delay)
    raise last_error or PipelineError("Apify discovery failed without an eligible creator.")


def fetch_trending_reels(c: Config, rotation_index: int = 0,
                         posted_ids: set[str] | None = None, *,
                         supplement: bool = False,
                         min_candidates: int = MAX_SWAP_CANDIDATES) -> list[dict[str, Any]]:
    meta_items: list[dict[str, Any]] = []
    meta_error: PipelineError | None = None
    has_apify = bool(_apify_tokens(os.getenv("APIFY_TOKENS", ""),
                                   c.apify_token or os.getenv("APIFY_TOKEN", "")))
    try:
        meta_items = _fetch_business_discovery(c, rotation_index, posted_ids)
    except PipelineError as exc:
        if not has_apify:
            raise
        meta_error = exc
        log.warning("Business Discovery failed (%s); trying optional Apify fallback.", exc)
    if meta_items and (not supplement or len(meta_items) >= max(1, int(min_candidates))):
        return meta_items
    if has_apify:
        if not meta_items:
            log.warning("Business Discovery returned no eligible videos; trying optional Apify fallback.")
        else:
            log.info("Business Discovery supplied only %d eligible videos; supplementing with Apify.",
                     len(meta_items))
        try:
            apify_items = _fetch_apify_reels_with_retry(c, rotation_index)
        except PipelineError as exc:
            if meta_items:
                log.warning("Apify fallback failed (%s); keeping %d Meta videos.", exc, len(meta_items))
                return meta_items
            if meta_error is not None and not _is_transient_apify_error(exc):
                raise meta_error
            raise
        return _dedupe_discovery_items(meta_items + apify_items)
    if meta_items:
        return meta_items
    if meta_error is not None:
        raise meta_error
    log.info("Business Discovery returned no eligible videos; Apify fallback is not configured.")
    return []


def _fetch_apify_reels(c: Config, rotation_index: int = 0) -> list[dict[str, Any]]:
    if not (c.apify_token or os.getenv("APIFY_TOKENS", "").strip()):
        raise PipelineError("APIFY_TOKEN or APIFY_TOKENS is required.")
    items: list[dict[str, Any]] = []
    last_apify_error: PipelineError | None = None
    owner_by_permalink: dict[str, str] = {}
    allowlisted = {name.casefold() for name in c.reel_usernames}
    for payload in _feed_payloads(c, rotation_index):
        source_url = payload["directUrls"][0]
        username = source_url.rstrip("/").split("/")[-2].casefold()
        try:
            results = _run_apify(c, payload, actor_id=c.actor_id, timeout_seconds=APIFY_TIMEOUT_SECONDS)
        except PipelineError as exc:
            if "monthly usage hard limit exceeded" in str(exc).casefold():
                raise PipelineError(
                    "Apify monthly usage hard limit exceeded. Replenish the account's quota "
                    "or add a ready-queue asset before the next run."
                ) from exc
            last_apify_error = exc
            log.warning("Apify creator source %s failed; trying the next allowlisted creator: %s", username, exc)
            continue
        for item in results:
            if not isinstance(item, dict):
                continue
            # Profile scrapes can expose a collaborator's ownerUsername; keep the
            # scraped allowlisted creator as the attribution when needed so valid
            # Reels are not silently dropped after the Apify call.
            if _creator_username(item) not in allowlisted:
                item["ownerUsername"] = username
            permalink = first(item, ("url", "permalink", "postUrl"))
            if permalink:
                owner_by_permalink[str(permalink)] = username
            items.append(item)
        log.info("Apify returned %d items from allowlisted creator %s.", len(results), username)

    if not items and last_apify_error is not None:
        raise last_apify_error

    # Enrich items missing usable metadata (for example a Sidecar without a
    # top-level duration) through one bounded direct detail lookup.
    direct_urls = []
    for item in items:
        if _has_eligible_video_metadata(item):
            continue
        permalink = first(item, ("url", "permalink", "postUrl"))
        if not permalink:
            continue
        url = str(permalink)
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.hostname in {"instagram.com", "www.instagram.com"} and any(
            parsed.path.lower().startswith(prefix) for prefix in ("/p/", "/reel/", "/reels/", "/tv/")
        ) and url not in direct_urls:
            direct_urls.append(url)
        if len(direct_urls) >= APIFY_DIRECT_LOOKUP_LIMIT:
            break
    if direct_urls:
        details: list[dict[str, Any]] = []
        try:
            details = _run_apify(c, apify_input(c, direct_urls=direct_urls), actor_id=c.actor_id,
                                 timeout_seconds=APIFY_TIMEOUT_SECONDS)
        except PipelineError as exc:
            log.warning("Direct Reel detail lookup failed (%s); keeping profile items.", exc)
        log.info("Direct Reel detail lookup returned %d item(s) for %d candidates.",
            len(details), len(direct_urls))
        for detail in details[:10]:
            log.info("Direct detail fields=%s media_type=%r product_type=%r duration=%r video_url_present=%s",
                sorted(detail.keys()), detail.get("type"), detail.get("productType"),
                first(detail, ("videoDuration", "video_duration", "duration")),
                bool(video_url(detail)))
        detail_by_permalink: dict[str, dict[str, Any]] = {}
        for detail in details:
            if not isinstance(detail, dict):
                continue
            permalink = first(detail, ("url", "permalink", "postUrl"))
            if permalink:
                owner = owner_by_permalink.get(str(permalink))
                if owner and _creator_username(detail) not in allowlisted:
                    detail["ownerUsername"] = owner
                detail_by_permalink[str(permalink)] = detail
        if detail_by_permalink:
            merged: list[dict[str, Any]] = []
            consumed: set[str] = set()
            for item in items:
                permalink = str(first(item, ("url", "permalink", "postUrl")) or "")
                detail = detail_by_permalink.get(permalink)
                if detail is not None and _has_eligible_video_metadata(detail):
                    merged.append(detail)
                    consumed.add(permalink)
                else:
                    merged.append(item)
            merged.extend(detail for permalink, detail in detail_by_permalink.items()
                          if permalink not in consumed)
            items = _dedupe_discovery_items(merged)
    return [item for item in items if _creator_username(item) in allowlisted]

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

def _creator_username(item: dict[str, Any]) -> str:
    direct = item.get("ownerUsername") or item.get("owner_username")
    if direct:
        return str(direct).lstrip("@").casefold()
    for key in ("owner", "user", "author"):
        owner = item.get(key)
        if isinstance(owner, dict):
            direct = owner.get("username") or owner.get("userName")
            if direct:
                return str(direct).lstrip("@").casefold()
    return str(item.get("username") or "").lstrip("@").casefold()

def filter_creator_reels(items: list[dict[str, Any]], usernames: tuple[str, ...]) -> list[dict[str, Any]]:
    allowed = {name.casefold() for name in usernames}
    return [item for item in items if _creator_username(item) in allowed]

def choose_reel(items: list[dict[str, Any]], posted_ids: set[str], *, validate_url: bool = True) -> dict[str, Any]:
    rejection_counts: dict[str, int] = {}
    try:
        selected = reel_selection.choose_reel(
            items, posted_ids, validate_url=validate_url,
            rejection_counts=rejection_counts,
        )
    except ValueError as exc:
        summary = ", ".join(f"{reason}={count}" for reason, count in sorted(rejection_counts.items()))
        log.warning("Reel candidate rejections: candidates=%d skipped: %s",
                    len(items), summary or "none")
        raise PipelineError(f"{exc} (candidate rejections: {summary or 'none'})") from exc
    if rejection_counts:
        summary = ", ".join(f"{reason}={count}" for reason, count in sorted(rejection_counts.items()))
        log.info("Reel candidate rejections: candidates=%d skipped: %s", len(items), summary)
    return selected

def choose_reel_candidates(items: list[dict[str, Any]], posted_ids: set[str], *,
                           limit: int = MAX_SWAP_CANDIDATES, validate_url: bool = True) -> list[dict[str, Any]]:
    rejection_counts: dict[str, int] = {}
    try:
        selected = reel_selection.choose_reels(items, posted_ids, limit=limit,
                                               validate_url=validate_url,
                                               rejection_counts=rejection_counts)
    except ValueError as exc:
        summary = ", ".join(f"{reason}={count}" for reason, count in sorted(rejection_counts.items()))
        if "No eligible" in str(exc):
            log.warning("No eligible Reel candidates among %d records: %s.", len(items), summary or "no records")
            return []
        raise PipelineError(f"{exc} (candidate rejections: {summary or 'none'})") from exc
    # Keep the run-level contract explicit: the five candidates sent into the
    # costly generation stages start with the ZeroGPU-friendly duration tiers.
    selected.sort(key=lambda reel: reel_selection.duration_priority(float(reel["duration"])))
    return selected

def _rotate_candidates_for_account(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spread concurrent accounts across the top candidates to avoid duplicate picks."""
    if len(candidates) < 2:
        return candidates
    match = re.search(r"(\d+)$", os.getenv("ACCOUNT_ID", "account_1"))
    index = int(match.group(1)) if match else 1
    offset = (max(1, index) - 1) % len(candidates)
    return candidates[offset:] + candidates[:offset] if offset else candidates


def _account_discovery_candidates(c: Config, shared_items: list[dict[str, Any]] | None,
                                  posted: set[str], rotation_index: int, *,
                                  local_posted: set[str] | None = None) -> list[dict[str, Any]]:
    """Use the shared pool first, then account-local reuse, Meta, and Apify retries."""
    def select(items: list[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
        normalized = filter_creator_reels(_dedupe_discovery_items(items), c.reel_usernames)
        # Metadata-rank without network first, start at this account's rotated
        # position, then verify only the URLs needed to fill five candidates.
        # This keeps a large shared pool cheap and spreads parallel accounts.
        ranked = choose_reel_candidates(
            normalized, excluded, limit=max(1, len(normalized)), validate_url=False
        )
        if not ranked:
            return []
        selected: list[dict[str, Any]] = []
        for candidate in _rotate_candidates_for_account(ranked):
            if len(selected) >= MAX_SWAP_CANDIDATES:
                break
            try:
                verified = reel_selection.choose_reels(
                    [candidate["raw"]], excluded, limit=1, validate_url=True
                )[0]
            except ValueError:
                continue
            selected.append(verified)
        return selected

    has_apify = bool(_apify_tokens(os.getenv("APIFY_TOKENS", ""),
                                   c.apify_token or os.getenv("APIFY_TOKEN", "")))

    def apify_fallback() -> list[dict[str, Any]]:
        if not has_apify:
            return []
        try:
            return _fetch_apify_reels_with_retry(c, rotation_index)
        except PipelineError as exc:
            log.warning("Per-account Apify fallback failed: %s", exc)
            return []

    def local_reuse(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if local_posted is None:
            return []
        reused = select(items, local_posted)
        if reused:
            # The global unposted pool can be smaller than ten accounts on an
            # eight-creator allowlist. Reuse is still unique per account.
            log.warning("Global Reel pool exhausted; selected %d candidate(s) unique to this account only.",
                        len(reused))
        return reused

    candidates: list[dict[str, Any]] = []
    if shared_items is not None:
        candidates = select(shared_items, posted)
        log.info("Shared discovery supplied %d eligible candidates.", len(candidates))
        if not candidates:
            candidates = local_reuse(shared_items)
        if not candidates:
            log.info("Shared discovery has no candidate left for this account; refreshing Meta Business Discovery.")
            fresh_items: list[dict[str, Any]] = []
            try:
                fresh_items = filter_creator_reels(
                    _dedupe_discovery_items(_fetch_business_discovery(c, rotation_index, posted)),
                    c.reel_usernames,
                )
            except PipelineError as exc:
                if not has_apify:
                    raise
                log.warning("Per-account Meta refresh failed (%s); trying Apify fallback.", exc)
            candidates = select(fresh_items, posted)
            log.info("Per-account Meta refresh supplied %d eligible candidates.", len(candidates))
            if not candidates:
                candidates = local_reuse(fresh_items)
            if not candidates:
                apify_items = apify_fallback()
                if apify_items:
                    candidates = select(apify_items, posted)
                    log.info("Per-account Apify fallback supplied %d eligible candidates.", len(candidates))
                    if not candidates:
                        candidates = local_reuse(apify_items)
        return candidates

    if os.getenv("SHARED_DISCOVERY_FAILED", "").lower() == "true":
        raise PipelineError("Shared discovery failed; refusing repeated per-account discovery requests.")
    feed_items = filter_creator_reels(
        _dedupe_discovery_items(
            fetch_trending_reels(c, rotation_index, posted, supplement=True)
        ),
        c.reel_usernames,
    )
    candidates = select(feed_items, posted)
    if not candidates:
        candidates = local_reuse(feed_items)
    return candidates

def clean_caption(caption: str, fallback: str = "New reel ✨ #reels") -> str:
    cleaned = re.sub(r"(?<![\w.])@[A-Za-z0-9._]+[!?,;:]?", "", str(caption or ""))
    cleaned = re.sub(r"\s+([,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n,;|-")
    return cleaned or fallback


def is_collab_post(published_count: int) -> bool:
    """Whether the next (1-indexed) post is slot 5 or 10 in its 10-post cycle."""
    next_number = max(0, int(published_count)) + 1
    return next_number % 10 in {0, 5}


def build_seo_caption(is_collab: bool = False, seed: str = "", post_number: int = 1,
                     persona: str = "") -> str:
    """Build a rotating caption from public source cues and optional account persona."""
    sequence = max(1, int(post_number))
    cues = f"{clean_caption(seed, fallback='')} {persona}".casefold()
    categories = (
        ("festive", ("saree", "sari", "ethnic", "festive", "lehenga", "kurta")),
        ("streetwear", ("streetwear", "denim", "sneaker", "casual", "jeans", "oversized")),
        ("party", ("party", "glam", "evening", "night out", "dress", "heels")),
        ("beauty", ("beauty", "grwm", "makeup", "skincare", "glow", "lipstick")),
        ("lifestyle", ("aesthetic", "lifestyle", "coffee", "travel", "morning", "vibe")),
    )
    category = next((name for name, terms in categories if any(term in cues for term in terms)), "fashion")
    hooks = {
        "festive": (
            "Indian festive fashion, styled for your next celebration ✨ Save this look for outfit inspo.",
            "Saree styling idea for festive season ✨ Save this Indian ethnic wear look.",
            "Indian ethnic wear with a festive finish ✨ Keep this styling inspo saved.",
            "Festive saree styling inspo ✨ Send this look to someone planning an outfit.",
            "A fresh Indian festive look ✨ Save it for your next celebration.",
        ),
        "streetwear": (
            "Modern streetwear outfit idea ✨ Save this casual look for later.",
            "Denim styling inspo for an easy everyday fit ✨ Save this look.",
            "Casual Indian street style ✨ Send this outfit idea to your style friend.",
            "Everyday streetwear with a clean finish ✨ Keep this fit inspo handy.",
            "A relaxed denim outfit idea ✨ Save it for your next styling day.",
        ),
        "party": (
            "Party outfit inspo with a glam finish ✨ Save this look for later.",
            "Evening wear styling idea ✨ Send this look to your going-out friend.",
            "A polished party look ✨ Save it for your next night out.",
            "Glam outfit inspiration for the evening ✨ Keep this look saved.",
            "Party styling with a little extra shine ✨ Save this outfit idea.",
        ),
        "beauty": (
            "GRWM beauty and outfit inspo ✨ Save this look for your next get-ready day.",
            "Everyday makeup with a soft glam finish ✨ Keep this beauty inspo saved.",
            "Beauty and lifestyle styling idea ✨ Send this GRWM look to a friend.",
            "A fresh makeup and outfit mood ✨ Save it for your next GRWM.",
            "Soft glam beauty inspo ✨ Keep this look handy for later.",
        ),
        "lifestyle": (
            "Aesthetic lifestyle and outfit inspo ✨ Save this mood for later.",
            "Everyday fashion with an easy lifestyle feel ✨ Send this look to a friend.",
            "A little style inspiration for your day ✨ Keep this look saved.",
            "Fashion and lifestyle moodboard inspo ✨ Save this idea for later.",
            "A soft aesthetic outfit moment ✨ Share this styling mood with a friend.",
        ),
        "fashion": (
            "Indian fashion and outfit styling inspo ✨ Save this look for later.",
            "A modern outfit idea with an aesthetic finish ✨ Send it to a style friend.",
            "Fashion creator styling inspiration ✨ Keep this look saved for later.",
            "A fresh Indian fashion mood ✨ Save this outfit idea for another day.",
            "Everyday style inspo with a polished finish ✨ Share this look with a friend.",
        ),
    }
    tag_sets = {
        "festive": ("#IndianFashion #SareeStyle #FestiveLook #OOTDIndia", "#EthnicWear #SareeInspo #FestiveStyle #OOTDIndia"),
        "streetwear": ("#StreetwearIndia #DenimStyle #CasualOutfit #OOTDIndia", "#OOTDIndia #StreetStyle #DenimInspo #IndianFashion"),
        "party": ("#PartyWear #GlamStyle #EveningLook #OOTDIndia", "#PartyOutfit #IndianFashion #StyleInspo #OOTDIndia"),
        "beauty": ("#GRWM #BeautyIndia #SoftGlam #OOTDIndia", "#MakeupInspo #BeautyCreator #OOTDIndia #IndianFashion"),
        "lifestyle": ("#AestheticReels #LifestyleIndia #StyleInspo #OOTDIndia", "#IndianFashion #DailyStyle #OOTDIndia #StyleInspo"),
        "fashion": ("#IndianFashion #OOTDIndia #StyleInspo #OutfitIdeas", "#OutfitIdeas #FashionCreator #AestheticReels #OOTDIndia"),
    }
    index = (sequence - 1) % len(hooks[category])
    lines = [hooks[category][index]]
    if is_collab:
        lines.append("AI virtual creator styling showcase.")
    lines.append(tag_sets[category][(sequence - 1) % 2])
    return "\n".join(lines)

def _history_source_ids(history: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    for key in ("posted", "skipped"):
        for row in history.get(key, []):
            if isinstance(row, dict) and row.get("source_id"):
                seen.add(str(row["source_id"]))
    return seen

def _all_history_source_ids(history: dict[str, Any], directory: Path = BASE_DIR) -> set[str]:
    """Collect source IDs across account histories without changing their counters."""
    seen = _history_source_ids(history)
    for path in sorted(directory.glob("history*.json")):
        seen.update(_history_source_ids(load_history(path)))
    return seen

def _record_swap_skip(history: dict[str, Any], reel: dict[str, Any], error: Exception) -> None:
    if not _is_permanent_content_rejection(error):
        return
    rid = str(reel["id"])
    if rid in _history_source_ids(history):
        return
    message = str(error).lower()
    if "audible audio" in message:
        reason = "no_audible_audio"
    elif "insufficient human face detection" in message:
        reason = "insufficient_face_detection"
    else:
        reason = "no_human_face_detected"
    raw = reel.get("raw") if isinstance(reel.get("raw"), dict) else {}
    history.setdefault("skipped", []).append({
        "source_id": rid, "source_reel_url": raw.get("url") or raw.get("permalink") or "",
        "status": FACE_SWAP_FAILURE_STATUS, "reason": reason,
        "skipped_at": datetime.now(timezone.utc).isoformat(),
    })


def _is_permanent_content_rejection(error: Exception) -> bool:
    """Only content-quality failures are permanent; service failures stay retryable."""
    message = str(error).casefold()
    if INSUFFICIENT_FACE_MESSAGE.casefold() in message:
        return True
    if "no audible audio track" in message:
        return True
    return "no human face" in message and any(word in message for word in ("reel", "video", "frames"))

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

def _download_hf_input(url: str, destination: Path, max_bytes: int, label: str) -> Path:
    validate_https(url, label)
    transient_statuses = {408, 425, 429, 500, 502, 503, 504}
    last_error = "unknown error"
    for attempt in range(4):
        size = 0
        destination.unlink(missing_ok=True)
        try:
            with requests.get(url, headers=DOWNLOAD_HEADERS, stream=True,
                              timeout=(20, 300), allow_redirects=True) as response:
                validate_https(response.url, f"{label} redirect")
                if response.status_code in transient_statuses:
                    last_error = f"HTTP {response.status_code}: {response_detail(response)}"
                    if attempt < 3:
                        delay = (2, 5, 12)[attempt]
                        log.warning("%s download got transient %s on attempt %d/4; retrying in %ds.",
                                    label, last_error, attempt + 1, delay)
                        time.sleep(delay)
                        continue
                    if label == "Identity image":
                        with destination.open("wb") as target:
                            for chunk in response.iter_content(1024 * 1024):
                                if not chunk:
                                    continue
                                size += len(chunk)
                                if size > max_bytes:
                                    destination.unlink(missing_ok=True)
                                    raise PipelineError(
                                        f"{label} exceeds the {max_bytes // 1024**2} MB limit."
                                    )
                                target.write(chunk)
                        if size and _is_complete_identity_image(destination):
                            log.warning(
                                "%s endpoint returned HTTP %d after retries; using its complete image payload.",
                                label, response.status_code,
                            )
                            return destination
                        destination.unlink(missing_ok=True)
                response.raise_for_status()
                with destination.open("wb") as target:
                    for chunk in response.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > max_bytes:
                            destination.unlink(missing_ok=True)
                            raise PipelineError(f"{label} exceeds the {max_bytes // 1024**2} MB limit.")
                        target.write(chunk)
            if size == 0:
                raise PipelineError(f"{label} download was empty.")
            log.info("Downloaded %s successfully (%d bytes).", label, size)
            return destination
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            last_error = (f"HTTP {status}: {response_detail(response)}" if response is not None
                          else type(exc).__name__)
            destination.unlink(missing_ok=True)
            if (status is None or status in transient_statuses) and attempt < 3:
                delay = (2, 5, 12)[attempt]
                log.warning("%s download failed on attempt %d/4 (%s); retrying in %ds.",
                            label, attempt + 1, last_error, delay)
                time.sleep(delay)
                continue
            raise PipelineError(f"{label} download failed: {last_error}") from None
        except Exception:
            destination.unlink(missing_ok=True)
            raise
    raise PipelineError(f"{label} download failed after 4 attempts: {last_error}")


def _prepare_identity_image(face_image_url: str, work_dir: Path,
                            assets_dir: Path | None = None) -> Path:
    """Fetch the identity image once, falling back only to a bundled local file."""
    suffix = Path(urlparse(face_image_url).path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        suffix = ".png"
    destination = work_dir / f"identity-image{suffix}"
    try:
        return _download_hf_input(face_image_url, destination, 30 * 1024**2, "Identity image")
    except PipelineError as exc:
        assets = assets_dir or (BASE_DIR / "assets")
        for name in ("model_identity.png", "model_identity.jpg", "model_identity.jpeg"):
            candidate = assets / name
            if candidate.is_file() and candidate.stat().st_size:
                log.warning("FACE_IMAGE_URL failed after retries; using bundled assets/%s.", name)
                return candidate
        raise PipelineError(
            f"Identity image download failed and no local assets/model_identity.png or .jpg fallback exists: {exc}"
        ) from exc


def _local_worker_api_base(c: Config) -> str:
    endpoint = urlparse(c.swap_api_url)
    if (endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path) != ("http", "127.0.0.1", 8000, "/swap"):
        raise PipelineError("Local CPU fallback must use http://127.0.0.1:8000/swap.")
    return f"{endpoint.scheme}://{endpoint.netloc}"


def swap_face(video_url: str, face_image_url: str, c: Config | None = None,
              caption: str = "", identity_image_path: Path | None = None,
              hf_token_index: int = 0, hf_token_index_callback: Any = None) -> str:
    """Run full-body generation, motion transfer, then face lock/fallback."""
    c = c or Config.from_env(live=True)
    validate_https(video_url, "source video URL")
    if identity_image_path is not None:
        identity_image_path = Path(identity_image_path)
        if not identity_image_path.is_file() or not identity_image_path.stat().st_size:
            raise PipelineError("Cached identity image is missing or empty.")
    else:
        validate_https(face_image_url, "FACE_IMAGE_URL")
    if not c.swap_api_key or not c.swap_api_url:
        raise PipelineError("The protected local CPU worker is required for face-stage fallback.")
    api_base = _local_worker_api_base(c)
    static_output = BASE_DIR / "static" / "output.mp4"
    static_output.parent.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "work").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hf-reel-stages-", dir=BASE_DIR / "work") as work:
        work_dir = Path(work)
        source_video = _download_hf_input(video_url, work_dir / "source.mp4", 400 * 1024**2, "Source Reel")
        _require_audible_audio(source_video, "Source Reel")
        identity_image = identity_image_path or _prepare_identity_image(face_image_url, work_dir)

        def local_cpu_fallback(motion_path: Path, face_path: Path) -> Path:
            with motion_path.open("rb") as video_file, face_path.open("rb") as image_file, source_video.open("rb") as audio_file:
                response = requests.post(
                    f"{api_base}/swap-files",
                    headers={"Authorization": f"Bearer {c.swap_api_key}"},
                    files={
                        "video_file": (motion_path.name, video_file, "video/mp4"),
                        "image_file": (face_path.name, image_file,
                                       mimetypes.guess_type(face_path.name)[0] or "application/octet-stream"),
                        "original_audio_file": (source_video.name, audio_file, "video/mp4"),
                    },
                    data={"caption": caption},
                    timeout=(30, LOCAL_WORKER_TIMEOUT_SECONDS),
                )
            if response.status_code >= 400:
                detail = local_worker_error(response, "/swap-files", c)
                log.error("%s", detail)
                raise PipelineError(detail)
            if not static_output.is_file() or not static_output.stat().st_size:
                raise PipelineError("Local CPU face-swap fallback did not create static/output.mp4.")
            return static_output

        def validate_remote_face_output(path: Path) -> Path:
            muxed = hf_pipeline.mux_original_audio(path, source_video, output_dir=work_dir)
            with muxed.open("rb") as video_file:
                response = requests.post(
                    f"{api_base}/validate-files",
                    headers={"Authorization": f"Bearer {c.swap_api_key}"},
                    files={"video_file": (muxed.name, video_file, "video/mp4")},
                    timeout=(30, LOCAL_WORKER_TIMEOUT_SECONDS),
                )
            if response.status_code >= 400:
                detail = local_worker_error(response, "/validate-files", c)
                log.error("%s", detail)
                raise PipelineError(detail)
            hf_pipeline.copy_final_video(muxed, static_output)
            return static_output

        hf_tokens = hf_pipeline.parse_hf_tokens(os.getenv("HF_TOKEN", "")) or [""]
        first_token_index = int(hf_token_index) % len(hf_tokens)
        last_quota_error: hf_pipeline.HFSpaceQuotaError | None = None
        for offset in range(len(hf_tokens)):
            token_index = (first_token_index + offset) % len(hf_tokens)
            token = hf_tokens[token_index]
            try:
                final_path, used_local_fallback = hf_pipeline.run_space_pipeline(
                    source_video,
                    identity_image,
                    outfit_space_id=(os.getenv("HF_OUTFIT_SPACE_ID") or hf_pipeline.DEFAULT_OUTFIT_SPACE_ID).strip(),
                    motion_space_id=(os.getenv("HF_MOTION_SPACE_ID") or hf_pipeline.DEFAULT_MOTION_SPACE_ID).strip(),
                    face_space_id=(os.getenv("HF_FACE_SPACE_ID") or hf_pipeline.DEFAULT_FACE_SPACE_ID).strip(),
                    token=token,
                    local_cpu_fallback=local_cpu_fallback,
                    output_validator=validate_remote_face_output,
                    output_dir=work_dir,
                    skip_heavy_stages=os.getenv("HF_SKIP_HEAVY_STAGES", "false").strip().lower()
                    in {"1", "true", "yes", "on"},
                )
                if callable(hf_token_index_callback):
                    hf_token_index_callback((token_index + 1) % len(hf_tokens))
                break
            except hf_pipeline.HFSpaceQuotaError as exc:
                last_quota_error = exc
                next_index = (token_index + 1) % len(hf_tokens)
                if offset + 1 == len(hf_tokens):
                    next_index = (first_token_index + 1) % len(hf_tokens)
                if callable(hf_token_index_callback):
                    hf_token_index_callback(next_index)
                if offset + 1 < len(hf_tokens):
                    log.warning("HF token %d/%d exhausted Space quota; retrying all stages with next token.",
                                offset + 1, len(hf_tokens))
                    continue
                raise
            except hf_pipeline.HFPipelineError as exc:
                # Preserve the local worker's specific rejection through the
                # HF wrapper so content failures can advance to the next Reel.
                cause = exc.__cause__
                if isinstance(cause, PipelineError):
                    raise PipelineError(str(cause)) from exc
                raise PipelineError(str(exc)) from exc
        else:
            if last_quota_error is not None:
                raise last_quota_error
        if final_path.resolve() != static_output.resolve():
            hf_pipeline.copy_final_video(final_path, static_output)
        _require_audible_audio(static_output, "Swapped Reel")
        log.info("Three-stage Hugging Face pipeline finished; local CPU fallback=%s.", used_local_fallback)
    # The runner uploads static/output.mp4 to a GitHub Release before Instagram reads it.
    return ""

def graph_url(c: Config, path: str) -> str:
    token_mode = (os.getenv("IG_TOKEN_MODE", "").strip()
                  or ("instagram_login" if c.ig_access_token.strip().upper().startswith("IGAA") else "facebook"))
    host = "graph.instagram.com" if token_mode == "instagram_login" else "graph.facebook.com"
    version = c.graph_version.strip() or GRAPH_VERSION_DEFAULT
    return f"https://{host}/{version}/{path.lstrip('/')}"

def _instagram_post_with_retry(url: str, *, data: dict[str, Any],
                               retry_network: bool = False) -> requests.Response:
    """Retry only explicit transient Graph responses, with bounded backoff.

    Network exceptions are not replayed for publish POSTs because the first
    request may have reached Meta even when its response was lost. Container
    creation opts into network retries because an orphaned container is safe.
    """
    transient = {408, 425, 429, 500, 502, 503, 504}
    for attempt in range(4):
        try:
            response = requests.post(url, data=data, timeout=HTTP_TIMEOUT)
        except requests.RequestException as exc:
            if not retry_network:
                raise
            if attempt == 3:
                raise PipelineError(
                    f"Instagram Graph POST network failure after 4 attempts ({type(exc).__name__})."
                ) from exc
            delay = (3, 8, 15)[attempt]
            log.warning("Instagram Graph POST network failure (%s); retrying in %ds (%d/3).",
                        type(exc).__name__, delay, attempt + 1)
            time.sleep(delay)
            continue
        payload: Any = {}
        if response.status_code >= 400:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
        if response.status_code in transient and attempt < 3:
            log.warning("Instagram Graph POST returned transient HTTP %s; retrying (%d/3).",
                        response.status_code, attempt + 1)
            time.sleep((2, 5, 12)[attempt])
            continue
        if response.status_code >= 400 and _graph_error_is_transient(response.status_code, payload) and attempt < 3:
            log.warning("Instagram Graph POST returned transient error (HTTP %s); retrying (%d/3).",
                        response.status_code, attempt + 1)
            time.sleep((2, 5, 12)[attempt])
            continue
        return response
    raise AssertionError("unreachable")

def create_ig_reel_container(c: Config, output_url: str, caption: str) -> str:
    if not is_mp4_url(output_url):
        raise PipelineError("Instagram video_url must be a public HTTPS .mp4 URL.")
    r = _instagram_post_with_retry(graph_url(c, f"{c.ig_user_id}/media"),
        data={"media_type": "REELS", "video_url": output_url,
              "caption": caption, "share_to_feed": "true", "thumb_offset": "1500",
              "access_token": c.ig_access_token},
        retry_network=True)
    if r.status_code >= 400:
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram container HTTP {r.status_code}: {detail}")
    cid = r.json().get("id")
    if not cid:
        raise PipelineError("Instagram did not return a container id.")
    return str(cid)

def _fetch_container_status(c: Config, container_id: str) -> tuple[dict[str, Any] | None, str]:
    transient = {408, 425, 429, 500, 502, 503, 504}
    last_error = "status request failed"
    for attempt in range(3):
        try:
            r = requests.get(graph_url(c, container_id),
                params={"fields": "status_code,status"},
                headers={"Authorization": f"Bearer {c.ig_access_token}"},
                timeout=HTTP_TIMEOUT)
        except requests.RequestException as exc:
            last_error = type(exc).__name__
            if attempt < 2:
                time.sleep((2, 5)[attempt])
                continue
            return None, last_error
        payload: Any = {}
        try:
            payload = r.json()
        except ValueError:
            payload = {}
        if r.status_code < 400:
            return payload if isinstance(payload, dict) else {}, ""
        if _graph_error_is_transient(r.status_code, payload) and attempt < 2:
            last_error = f"HTTP {r.status_code}"
            time.sleep((2, 5)[attempt])
            continue
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram status HTTP {r.status_code}: {detail}")
    return None, last_error

def wait_for_ig_container(c: Config, container_id: str) -> None:
    # Fixed polling: 10-second interval, max 3 minutes (18 iterations = 180 seconds)
    # This is shorter than the default 75s wait + 525s polling, but combined with
    # the GitHub Release URL being immediately available, the total time is reduced.
    deadline = time.monotonic() + 180  # 3 minutes maximum
    # Initial immediate check
    data, transient_error = _fetch_container_status(c, container_id)
    if data is None:
        log.warning("Instagram container initial status poll failed transiently (%s); continuing to poll.",
                    transient_error)
        status = ""
    else:
        status = str(data.get("status_code") or data.get("status") or "").upper()
    # Check immediately
    if status in {"FINISHED", "PUBLISHED"}:
        return
    if status in {"ERROR", "EXPIRED"}:
        raise PipelineError(f"Instagram container not publishable: {data}")
    # Then poll every 10 seconds
    while time.monotonic() < deadline:
        time.sleep(10)
        data, transient_error = _fetch_container_status(c, container_id)
        if data is None:
            log.warning("Instagram container status poll failed transiently (%s); continuing.", transient_error)
            continue
        status = str(data.get("status_code") or data.get("status") or "").upper()
        if status in {"FINISHED", "PUBLISHED"}:
            return
        if status in {"ERROR", "EXPIRED"}:
            raise PipelineError(f"Instagram container not publishable: {data}")
    raise PipelineError(f"Instagram container not ready after 3 minutes: checked every 10s")

def _instagram_media_not_ready(response: requests.Response) -> bool:
    if response.status_code not in {400, 409, 425, 429, 500, 502, 503, 504}:
        return False
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    error = payload.get("error") if isinstance(payload, dict) else None
    error = error if isinstance(error, dict) else {}
    try:
        code = int(error.get("code") or 0)
    except (TypeError, ValueError):
        code = 0
    try:
        subcode = int(error.get("error_subcode") or 0)
    except (TypeError, ValueError):
        subcode = 0
    message = str(error.get("message") or "").casefold()
    return (code == 9007 or subcode == 2207027
            or "not ready" in message or "still processing" in message)

def publish_ig_reel(c: Config, container_id: str) -> str:
    for attempt in range(5):
        r = _instagram_post_with_retry(graph_url(c, f"{c.ig_user_id}/media_publish"),
            data={"creation_id": container_id, "access_token": c.ig_access_token})
        if r.status_code < 400:
            try:
                payload = r.json()
            except ValueError:
                payload = {}
            post_id = payload.get("id") if isinstance(payload, dict) else None
            if not post_id:
                raise PipelineError("Instagram publish response did not contain a media id.")
            return str(post_id)
        if _instagram_media_not_ready(r) and attempt < 4:
            detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
            delay = (10, 20, 30, 45)[attempt]
            log.warning("Instagram publish reports media not ready (HTTP %s); waiting %ds and retrying "
                        "(%d/4): %s", r.status_code, delay, attempt + 1, detail)
            time.sleep(delay)
            continue
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram publish HTTP {r.status_code}: {detail}")
    raise PipelineError("Instagram publish failed after media-not-ready retries.")

def load_history(path: Path = HISTORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "posted": [], "skipped": [], "creator_rotation_index": 0,
                "hf_token_index": 0}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as e:
        raise PipelineError(f"Could not read history.json: {e}") from e
    if (not isinstance(data, dict) or not isinstance(data.get("posted", []), list)
            or not isinstance(data.get("skipped", []), list)):
        raise PipelineError("history.json must contain posted and skipped arrays.")
    data.setdefault("version", 1)
    data.setdefault("posted", [])
    data.setdefault("skipped", [])
    data.setdefault("creator_rotation_index", 0)
    data.setdefault("hf_token_index", 0)
    data.setdefault("published_count", len(data.get("posted", [])))
    return data

def track_instagram_token_age(history: dict[str, Any], token: str,
                              now: datetime | None = None) -> int:
    """Track token age without storing the credential; return age in whole days."""
    token = token.strip()
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    now = now or datetime.now(timezone.utc)
    now = now.astimezone(timezone.utc)
    if history.get("token_fingerprint") != fingerprint:
        history["token_fingerprint"] = fingerprint
        history["token_first_seen_at"] = now.isoformat()
        return 0
    try:
        first_seen = datetime.fromisoformat(str(history["token_first_seen_at"]).replace("Z", "+00:00"))
        if first_seen.tzinfo is None:
            first_seen = first_seen.replace(tzinfo=timezone.utc)
    except (KeyError, TypeError, ValueError):
        history["token_first_seen_at"] = now.isoformat()
        return 0
    days = max(0, int((now - first_seen.astimezone(timezone.utc)).total_seconds() // 86400))
    if days >= 50:
        warning = (f"⚠️ REMINDER: Your IG_ACCESS_TOKEN is {days} days old and will expire "
                   "around day 60. Please generate a fresh 60-day token soon.")
        log.warning("%s", warning)
        summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path:
            try:
                with open(summary_path, "a", encoding="utf-8") as summary:
                    summary.write(warning + "\n")
            except OSError as exc:
                log.warning("Could not write token reminder to GitHub Actions summary: %s", exc)
    return days

def save_history(history: dict[str, Any], path: Path = HISTORY_PATH) -> None:
    path.write_text(json.dumps(history, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

def dry_run() -> None:
    """Validate the creator-only configuration and caption handling offline."""
    payload = apify_input(Config.from_env(live=False))
    expected = [f"https://www.instagram.com/{name}/reels/" for name in DEFAULT_REEL_USERNAMES]
    if payload.get("directUrls") != expected:
        raise PipelineError("Dry-run creator allowlist does not match the required eight accounts.")
    if any(key in payload for key in ("search", "searchType", "searchLimit")):
        raise PipelineError("Dry-run found a hashtag fallback; discovery must use allowlisted profiles only.")
    if "@" in clean_caption("@creator Test caption"):
        raise PipelineError("Dry-run caption sanitizer left an @mention in the caption.")
    log.info("DRY RUN PASS: exact creator allowlist, no hashtag fallback, and safe caption cleanup; no network calls.")

def selection_only(c: Config | None = None, history_path: Path = HISTORY_PATH) -> dict[str, Any]:
    """Meta discovery + selection + public-MP4 reachability only.

    No face-swap, Instagram container/publish, or history write. Logs only
    reel id, duration, media domain and reachability (never a signed URL).
    """
    c = c or Config.from_env(live=False)
    history = load_history(history_path)
    posted = _all_history_source_ids(history)
    try:
        reel = choose_reel(filter_creator_reels(
            fetch_trending_reels(c, int(history.get("creator_rotation_index", 0)), posted), c.reel_usernames
        ), posted)  # validate_url=True
    except PipelineError:
        log.info("selection_only reel_id=none duration=none domain=none reachable=false")
        raise
    domain = urlparse(reel["url"]).hostname or "unknown"
    log.info("selection_only reel_id=%s duration=%.2f domain=%s reachable=true",
             reel["id"], reel["duration"], domain)
    return {"id": reel["id"], "duration": reel["duration"], "domain": domain, "reachable": True}

def _upload_video_to_github_release(token: str, video_path: Path) -> tuple[str, int | None]:
    """Upload a processed video and return its public download URL and asset ID."""
    # Create/get a release for reel uploads
    release = _create_or_get_release(token)
    release_id = release["id"]
    # Upload the video file
    browser_url, asset_id = _upload_asset_to_release(token, release_id, video_path)
    if not browser_url:
        raise PipelineError("Failed to get video download URL from GitHub Release")
    return browser_url, asset_id

def _validate_instagram_token_at_start(c: Config) -> None:
    """Validate the configured Instagram account before any processing."""
    token = c.ig_access_token.strip()
    user_id = c.ig_user_id.strip()

    if not token or not user_id:
        credentials = {
            "IG_ACCESS_TOKEN": token,
            "IG_USER_ID": user_id,
        }
        missing = [name for name, value in credentials.items() if not value]
        raise PipelineError(f"Missing required Instagram credentials: {', '.join(missing)}")

    family = _detect_and_validate_token(token, user_id)
    os.environ["IG_TOKEN_MODE"] = family

def run_pipeline(c: Config, history_path: Path = HISTORY_PATH) -> str:
    # Pre-flight: validate Instagram token before any processing (fails fast if expired)
    _validate_instagram_token_at_start(c)

    history = load_history(history_path)
    track_instagram_token_age(history, c.ig_access_token)
    save_history(history, history_path)
    configured_hf_tokens = hf_pipeline.parse_hf_tokens(os.getenv("HF_TOKEN", ""))
    token_count = max(1, len(configured_hf_tokens))
    hf_token_index = int(history.get("hf_token_index", 0)) % token_count
    history["hf_token_index"] = hf_token_index

    def persist_hf_token_index(next_index: int) -> None:
        history["hf_token_index"] = next_index % token_count
        save_history(history, history_path)

    rotation_index = int(history.get("creator_rotation_index", 0)) % len(c.reel_usernames)
    history["creator_rotation_index"] = (rotation_index + 1) % len(c.reel_usernames)
    save_history(history, history_path)
    local_posted = _history_source_ids(history)
    posted = _all_history_source_ids(history)
    shared_items = _load_shared_discovery()
    candidates = _account_discovery_candidates(
        c, shared_items, posted, rotation_index, local_posted=local_posted
    )
    if not candidates:
        raise PipelineError("No eligible unposted Reel from the eight selected creators.")

    selected: dict[str, Any] | None = None
    quota_error: hf_pipeline.HFSpaceQuotaError | None = None
    swapped_url = ""
    caption = ""
    work_root = BASE_DIR / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="identity-cache-", dir=work_root) as identity_dir:
        identity_image = _prepare_identity_image(c.face_image_url, Path(identity_dir))
        log.info("Identity image is cached for this run and will be reused across Reel candidates.")
        for index, reel in enumerate(candidates, start=1):
            caption = clean_caption(reel["caption"])
            log.info("Face-swap candidate %d/%d: Reel %s (%.2f seconds).",
                     index, len(candidates), reel["id"], reel["duration"])
            try:
                source_media_url = video_url(reel["raw"]) or reel["url"]
                swapped_url = swap_face(
                    source_media_url, c.face_image_url, c, caption, identity_image_path=identity_image,
                    hf_token_index=hf_token_index, hf_token_index_callback=persist_hf_token_index,
                )
            except (PipelineError, ValueError, RuntimeError, requests.RequestException) as exc:
                if isinstance(exc, hf_pipeline.HFSpaceQuotaError):
                    quota_error = exc
                    log.error(
                        "Hugging Face ZeroGPU quota is insufficient; stopping candidate retries: %s",
                        exc,
                    )
                    break
                if _is_permanent_content_rejection(exc):
                    _record_swap_skip(history, reel, exc)
                    posted.add(str(reel["id"]))
                    save_history(history, history_path)
                    log.warning("Reel %s permanently failed content quality; trying next candidate: %s",
                                reel["id"], exc)
                else:
                    log.warning("Reel %s face-swap had a temporary processing/service failure; "
                                "not recording it as skipped so it remains eligible next run: %s",
                                reel["id"], exc)
                continue
            selected = reel
            break
    if selected is None:
        if quota_error is not None:
            raise PipelineError(
                f"{quota_error}. No Reel was published. Use an HF_TOKEN with enough ZeroGPU quota "
                "for the motion Space, or configure HF_MOTION_SPACE_ID to a compatible Space."
            ) from quota_error
        raise PipelineError(f"All {len(candidates)} eligible Reel candidates failed face-swap; nothing was published.")
    reel = selected
    next_number = int(history.get("published_count", len(history.get("posted", [])))) + 1
    collab_slot = is_collab_post(next_number - 1)
    caption = build_seo_caption(
        is_collab=collab_slot, seed=caption, post_number=next_number,
        persona=os.getenv("ACCOUNT_PERSONA", "")
    )
    log.info("Face-swap passed. Output file: static/output.mp4")

    # Step 2: Upload processed video to GitHub Release (removes tunnel dependency)
    video_path = Path("static/output.mp4")
    github_token = os.getenv("GITHUB_TOKEN", "")
    if not github_token:
        raise PipelineError("GITHUB_TOKEN environment variable not set")
    release_asset_id: int | str | None = None
    try:
        upload_result = _upload_video_to_github_release(github_token, video_path)
        if isinstance(upload_result, tuple):
            public_video_url, release_asset_id = upload_result
        else:  # retain compatibility with customized upload adapters
            public_video_url = upload_result
        log.info("✅ Video uploaded to GitHub Release: %s", public_video_url)
    except PipelineError as e:
        log.error("❌ Failed to upload video to GitHub Release: %s", e)
        if not swapped_url:
            raise PipelineError("Could not upload the generated video to a public Reel URL.") from e
        # Legacy hosted swap providers may return a public URL directly.
        public_video_url = swapped_url
        log.warning("Using fallback swapped_url: %s", public_video_url)

    # Step 3: Create Instagram container using the (GitHub Release or fallback) video URL
    container_id = create_ig_reel_container(c, public_video_url, caption)
    log.info("Instagram container created.")

    # Step 4: Wait for Instagram container to be ready (fixed polling: 10s interval, max 3 min)
    log.info("Waiting for Instagram container to be processable (max 3 minutes)...")
    wait_for_ig_container(c, container_id)

    # Step 5: Publish the Instagram reel
    post_id = publish_ig_reel(c, container_id)
    log.info("Instagram publish successful.")
    if release_asset_id is not None:
        try:
            _delete_release_asset(github_token, release_asset_id)
            log.info("Deleted temporary GitHub Release video asset %s after Instagram publish.", release_asset_id)
        except Exception as exc:
            log.warning("Instagram publish succeeded, but temporary Release asset %s could not be deleted: %s",
                        release_asset_id, exc)

    history["posted"].append({
        "source_id": reel["id"],
        "source_reel_url": reel["raw"].get("url") or reel["raw"].get("permalink") or "",
        "instagram_media_id": post_id,
        "posted_at": datetime.now(timezone.utc).isoformat(),
        "content_mode": "brand_collab" if collab_slot else "viral_aesthetic",
    })
    history["published_count"] = next_number
    save_history(history, history_path)
    log.info("Published Reel %s; duplicate history updated.", post_id)
    return post_id

def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch, face-swap, and publish one Instagram Reel.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--discover-reels", type=Path, metavar="PATH",
                      help="Write a shared, non-publishing Reel discovery artifact.")
    mode.add_argument("--dry-run", action="store_true", help="Validate locally without APIs or publishing.")
    mode.add_argument("--selection-only", action="store_true",
                      help="Real Apify fetch + selection + public MP4 reachability; no swap or publishing.")
    mode.add_argument("--refresh-instagram-token", action="store_true",
                      help="Validate/refresh Meta token and export it for later GitHub Actions steps.")
    parser.add_argument("--account-id", default=None,
                        help="Account configuration to use (defaults to ACCOUNT_ID or account_1).")
    args = parser.parse_args()
    try:
        account_id, account = activate_account_environment(args.account_id)
        if not account["enabled"]:
            log.info("Skipping disabled account %s.", account_id)
            return 0
        history_path = selected_history_path(account)
        if args.discover_reels:
            discover_reels(args.discover_reels)
        elif args.dry_run:
            Config.from_env(live=False)
            dry_run()
        elif args.selection_only:
            selection_only(history_path=history_path)
        elif args.refresh_instagram_token:
            refresh_instagram_token_for_actions()
        elif os.getenv("QUEUE_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}:
            run_queue_pipeline(Config.from_env(live=False), history_path)
        else:
            run_pipeline(Config.from_env(live=True), history_path)
        return 0
    except (PipelineError, requests.RequestException, ValueError, json.JSONDecodeError) as e:
        log.error("%s", e)
        return 1

if __name__ == "__main__":
    sys.exit(main())

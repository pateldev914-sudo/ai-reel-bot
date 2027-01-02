from __future__ import annotations
import argparse, base64, hashlib, json, logging, math, mimetypes, os, re, shutil, struct, subprocess, sys, tempfile, time, zlib
from contextlib import ExitStack
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlparse
import requests
from dotenv import load_dotenv
import reel_selection
import hf_pipeline
import account_config
import discover
from swap_quality import INSUFFICIENT_FACE_MESSAGE

# GitHub API helper constants
GITHUB_API_BASE = "https://api.github.com"
GITHUB_REPO_OWNER = "pateldev914-sudo"
GITHUB_REPO_NAME = "ai-reel-bot"

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "history.json"
REFERENCE_FACES_DIR = BASE_DIR / "assets" / "reference_faces"
REFERENCE_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
MAX_REFERENCE_IMAGES = 4
MAX_REEL_SECONDS = 90
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,video/*,*/*;q=0.8",
}
DEFAULT_REEL_USERNAMES = (
    "_.ri.ti.ka._", "only_nijuuu", "__kashafk", "nishh.versee",
    "tarusheerai", "gaurikakhuranaa", "__vaishhnavi_", "shagunvermaaa_",
)
MAX_SWAP_CANDIDATES = 5
FACE_SWAP_FAILURE_STATUS = "skipped_no_face"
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
TOKEN_REFRESH_THRESHOLD_DAYS = 2
TOKEN_REFRESH_THRESHOLD_SECONDS = TOKEN_REFRESH_THRESHOLD_DAYS * 24 * 60 * 60
TOKEN_NOMINAL_LIFETIME_SECONDS = 60 * 24 * 60 * 60
DEFAULT_REPLICATE_MODEL_VERSION = "104b4a39315349db50880757bc8c1c996c5309e3aa11286b0a3c84dab81fd440"
# Deep Meta Business Discovery: up to 3 pages of 50 media per allowlisted
# creator until 32 distinct, unposted, audible Reels exist, giving every one of
# the 10 accounts multiple valid backups if a URL expires or fails quality gates.
DISCOVERY_PAGE_SIZE = 50
DISCOVERY_MAX_PAGES = 3
DISCOVERY_TARGET_ITEMS = 32
DISCOVERY_PROBE_BUFFER = 8
# Cross-account atomic claims prevent parallel account jobs from ever picking
# the same Reel. In GitHub Actions this ledger lives on main via the Contents
# API (compare-and-swap on its sha); local runs can opt into a shared file via
# REEL_CLAIMS_PATH and otherwise rely on the shared history*.json files.
REEL_CLAIMS_FILENAME = "reel_claims.json"
REEL_CLAIM_TTL_HOURS = 48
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
    if account.get("face_reference_urls"):
        os.environ["FACE_REFERENCE_URLS"] = ",".join(account["face_reference_urls"])
    account_reference_dir = account.get("face_reference_dir")
    if account_reference_dir and not _is_synthetic_reference_path(
            BASE_DIR / str(account_reference_dir)):
        os.environ["FACE_REFERENCE_DIR"] = str(account_reference_dir)
    os.environ["REEL_USERNAMES"] = ",".join(account["creators"])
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
        raw_usernames = os.getenv("REEL_USERNAMES", "").strip()
        reel_usernames = DEFAULT_REEL_USERNAMES
        if raw_usernames:
            requested = tuple(name.strip().lstrip("@") for name in raw_usernames.split(",") if name.strip())
            if len(requested) != len(DEFAULT_REEL_USERNAMES) or {x.casefold() for x in requested} != {x.casefold() for x in DEFAULT_REEL_USERNAMES}:
                raise PipelineError("REEL_USERNAMES must match the exact eight-creator allowlist.")
        c = cls(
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


def _format_remaining_token_lifetime(remaining_seconds: float) -> str:
    """Render a human-readable days/hours remaining label for token checks."""
    total_hours = max(0.0, float(remaining_seconds) / 3600.0)
    days = int(total_hours // 24)
    hours = total_hours - days * 24
    return f"{days}d {hours:.1f}h ({total_hours:.1f} hours)"


def refresh_instagram_token_for_actions(account_id: str | None = None) -> str:
    """Validate the token, renew it inside the 48-hour window, and export it.

    A refreshed token is persisted to the GitHub secret that supplied the
    current token (master IG_ACCESS_TOKEN for fallback accounts) using REPO_PAT.
    """
    configured_account_id = account_id or os.getenv("ACCOUNT_ID", "account_1")
    _, configured_account = account_config.resolve_account(configured_account_id)
    configured_token_env = configured_account["ig_access_token_env"]
    configured_token_value = os.getenv(configured_token_env, "").strip()
    _, account = activate_account_environment(configured_account_id)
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
    threshold_hours = TOKEN_REFRESH_THRESHOLD_SECONDS // 3600
    if remaining is None:
        log.warning(
            "Instagram token expiry check: remaining lifetime unknown "
            "(refresh threshold %d hours / %d days); skipping automatic refresh for this run. "
            "The token passed direct account validation.",
            threshold_hours, TOKEN_REFRESH_THRESHOLD_DAYS,
        )
    elif remaining == float("inf"):
        log.info(
            "Instagram token expiry check: token does not expire "
            "(refresh threshold %d hours / %d days); skipping automatic refresh.",
            threshold_hours, TOKEN_REFRESH_THRESHOLD_DAYS,
        )
    elif remaining <= TOKEN_REFRESH_THRESHOLD_SECONDS:
        remaining_days = max(0.0, remaining / 86400)
        log.info(
            "Instagram token expiry check: %s remaining, at or below the %d-hour (%d-day) "
            "refresh threshold; renewing it now.",
            _format_remaining_token_lifetime(remaining),
            threshold_hours, TOKEN_REFRESH_THRESHOLD_DAYS,
        )
        try:
            effective_token = _refresh_instagram_token(
                token, family, app_id, app_secret, ig_user_id,
            )
        except PipelineError as error:
            raise PipelineError(
                f"Instagram token has {remaining_days:.1f} days "
                f"({max(0.0, remaining) / 3600:.1f} hours remaining) and automatic renewal failed: {error}"
            ) from None
        if effective_token == token:
            log.info("Instagram token was kept because it is newer than Meta's refresh eligibility window.")
        else:
            _update_github_actions_secret(source_secret_name, effective_token)
    else:
        log.info(
            "Instagram token expiry check: %s remaining, above the %d-hour (%d-day) "
            "refresh threshold; skipping refresh.",
            _format_remaining_token_lifetime(remaining),
            threshold_hours, TOKEN_REFRESH_THRESHOLD_DAYS,
        )

    print(f"::add-mask::{effective_token}", flush=True)
    _write_github_env("IG_ACCESS_TOKEN", effective_token)
    if token_env_name != "IG_ACCESS_TOKEN":
        _write_github_env(token_env_name, effective_token)
    # Keep the current process in sync so a daily multi-account refresh sees
    # the rotated master token when later accounts fall back to it.
    os.environ[source_secret_name] = effective_token
    os.environ["IG_ACCESS_TOKEN"] = effective_token
    os.environ[token_env_name] = effective_token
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

    already_posted = {str(value).strip().casefold()
                      for value in (_history_source_ids(history) | (shared_ids or set()))
                      if str(value).strip()}
    already_posted_asset_ids = {
        str(row.get("queue_asset_id")) for row in history.get("posted", [])
        if isinstance(row, dict) and row.get("queue_asset_id") is not None
    }
    eligible = [
        candidate for candidate in assets
        if source_id(candidate).casefold() not in already_posted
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
    existing_today = _daily_ist_already_published(history, _claim_account_id())
    if existing_today is not None:
        return str(existing_today.get("instagram_media_id") or "")
    track_instagram_token_age(history, c.ig_access_token)
    save_history(history, history_path)

    github_token = _get_github_token().strip()
    if not github_token:
        raise PipelineError("GITHUB_TOKEN is required to read and remove ready-queue assets.")
    queue_tag = os.getenv("ACCOUNT_QUEUE_TAG", "ready-queue")
    assets = _ready_queue_assets(github_token, queue_tag)
    account_id = _claim_account_id()
    global_ids = set(_all_history_source_ids(history)) | _load_claim_ids()
    asset: dict[str, Any] | None = None
    source_id = ""
    while True:
        candidate = _select_ready_queue_asset(assets, history, global_ids)
        if candidate is None:
            break
        candidate_source_id = Path(str(candidate["name"])).stem
        if candidate_source_id.casefold().startswith("collab_"):
            candidate_source_id = candidate_source_id[len("collab_"):]
        if _claim_reel(candidate_source_id, aliases={candidate_source_id}, owner=account_id):
            asset, source_id = candidate, candidate_source_id
            break
        log.info("Queued Reel %s is already claimed by another account; trying the next asset.",
                 candidate_source_id)
        global_ids.add(candidate_source_id)
    if asset is None:
        log.info("Queue empty for %s: falling back to automatic Reel discovery, face replacement, and publishing.", queue_tag)
        # Queue assets always take precedence. When none are available, require the
        # complete live configuration before discovering or processing source Reels.
        live_config = Config.from_env(live=True)
        return run_pipeline(live_config, history_path)

    video_url = str(asset["browser_download_url"])
    next_number = int(history.get("published_count", len(history.get("posted", [])))) + 1
    collab_slot = is_collab_post(next_number - 1)
    caption = build_seo_caption(
        is_collab=collab_slot, seed=str(asset.get("label") or ""), post_number=next_number,
        persona=os.getenv("ACCOUNT_PERSONA", ""), account_id=account_id,
        reel_id=source_id, history_path=_caption_history_file_for(history_path),
    )
    publish_attempted = False
    try:
        container_id = create_ig_reel_container(c, video_url, caption)
        wait_for_ig_container(c, container_id)
        publish_attempted = True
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
    except Exception:
        if not publish_attempted:
            _release_reel_claim(source_id, aliases={source_id}, owner=account_id)
        raise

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
    posted = _exclusion_keys(_all_history_source_ids({}))
    try:
        posted |= _load_claim_ids()
    except PipelineError as exc:
        log.warning("Shared discovery could not read the claim ledger; continuing without it: %s", exc)
    candidates: list[dict[str, Any]] = []
    try:
        raw_items = fetch_trending_reels(c, rotation_index=0, posted_ids=posted)
        items = filter_creator_reels(_dedupe_discovery_items(raw_items), c.reel_usernames)
        candidates = choose_reel_candidates(
            items, posted, limit=max(1, min(len(items), int(DISCOVERY_TARGET_ITEMS))),
            validate_url=False,
        )
    except PipelineError as exc:
        log.error("Shared discovery failed; writing an empty snapshot so accounts can retry "
                  "discovery individually: %s", exc)
        candidates = []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([item["raw"] for item in candidates], ensure_ascii=False), encoding="utf-8")
    log.info("Shared discovery saved %d unposted Reel records.", len(candidates))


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


def _probe_reel_audible(media_url: str, ffmpeg: str | None = None) -> bool:
    """Return True only when a remote Reel has an audible mean audio level."""
    parsed = urlparse(str(media_url or "").strip())
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    executable = ffmpeg or shutil.which("ffmpeg")
    if not executable:
        raise PipelineError("ffmpeg is required to verify Reel audio. Install FFmpeg.")
    for attempt in range(2):
        try:
            result = subprocess.run(
                [executable, "-hide_banner", "-nostats",
                 "-user_agent", DOWNLOAD_HEADERS["User-Agent"],
                 "-rw_timeout", str(FFPROBE_TIMEOUT_SECONDS * 1_000_000),
                 "-protocol_whitelist", "https,tls,tcp,crypto",
                 "-i", str(media_url).strip(), "-vn", "-map", "0:a:0?",
                 "-af", "volumedetect", "-f", "null", "-"],
                capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_SECONDS + 20, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            if attempt == 0:
                time.sleep(1.0)
                continue
            return False
        match = re.search(r"mean_volume:\s*(-?(?:inf|\d+(?:\.\d+)?))\s*dB",
                          result.stderr or "", re.IGNORECASE)
        if match:
            try:
                value = float(match.group(1))
            except ValueError:
                value = float("nan")
            return math.isfinite(value) and value > AUDIO_MEAN_VOLUME_MIN_DB
        if attempt == 0:
            time.sleep(1.0)
    return False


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


INSTAGRAM_WEB_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
               "image/avif,image/webp,*/*;q=0.8"),
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Upgrade-Insecure-Requests": "1",
}
INSTAGRAM_WEB_APP_ID = "936619743392459"
HTML_RESOLVER_ATTEMPTS = 2


def _is_public_https_video_url(value: Any) -> bool:
    candidate = str(value or "").replace("\\/", "/").strip()
    parsed = urlparse(candidate)
    return (parsed.scheme == "https" and bool(parsed.hostname)
            and not parsed.username and not parsed.password
            and not parsed.path.lower().endswith((".m3u8", ".mpd")))


def _video_urls_from_instagram_html(html: str) -> list[str]:
    """Extract direct HTTPS MP4 URLs embedded in a public Instagram Reel page."""
    found: list[str] = []
    text = str(html or "")
    decoder = json.JSONDecoder()
    for marker in ('"video_versions":', '"video_versions" :'):
        start = 0
        while True:
            index = text.find(marker, start)
            if index < 0:
                break
            start = index + len(marker)
            array_start = text.find("[", start)
            if array_start < 0:
                break
            try:
                versions, _ = decoder.raw_decode(text, array_start)
            except ValueError:
                continue
            if not isinstance(versions, list):
                continue
            for version in versions:
                if not isinstance(version, dict):
                    continue
                candidate = str(version.get("url") or "").replace("\\/", "/").strip()
                if _is_public_https_video_url(candidate):
                    found.append(candidate)
    for pattern in (r'"video_url":"(https:[^"]+)"', r'"contentUrl":"(https:[^"]+\.mp4[^"]*)"'):
        for match in re.finditer(pattern, text):
            candidate = match.group(1).replace("\\/", "/").strip()
            if _is_public_https_video_url(candidate):
                found.append(candidate)
    return list(dict.fromkeys(found))


def _resolve_permalink_video_html(permalink: str,
                                  session: requests.Session | None = None) -> str:
    """Backup resolver: read the public Reel web page with a browser-like session.

    Meta Business Discovery omits ``media_url`` for Reels, and yt-dlp's
    Instagram extractor can be refused or rate-limited from CI IPs. A public
    Reel page still embeds ``video_versions`` for anonymous browser sessions,
    so this uses a fresh homepage visit plus the Reel permalink as a fallback
    source of the direct MP4 URL.
    """
    shortcode = _instagram_shortcode_from_permalink(permalink)
    if not shortcode:
        raise PipelineError("Reel permalink is not a public Instagram URL.")
    owned = session is None
    client = session or requests.Session()
    try:
        client.headers.update(INSTAGRAM_WEB_HEADERS)
        try:
            client.get("https://www.instagram.com/", timeout=HTTP_TIMEOUT)
        except requests.RequestException:
            pass
        csrf = client.cookies.get("csrftoken", "") if client.cookies is not None else ""
        headers = {
            "x-ig-app-id": INSTAGRAM_WEB_APP_ID,
            "x-asbd-id": "129477",
            "x-ig-www-claim": "0",
            "Referer": "https://www.instagram.com/",
        }
        if csrf:
            headers["x-csrftoken"] = csrf
        client.headers.update(headers)
        for target in (f"https://www.instagram.com/reel/{shortcode}/",
                       f"https://www.instagram.com/p/{shortcode}/"):
            try:
                response = client.get(target, timeout=HTTP_TIMEOUT)
            except requests.RequestException:
                continue
            if response.status_code != 200:
                continue
            urls = _video_urls_from_instagram_html(response.text or "")
            if urls:
                return urls[0]
    finally:
        if owned:
            client.close()
    raise PipelineError("Instagram public Reel page did not expose a direct video URL.")


def _resolve_permalink_html_or_empty(permalink: str) -> str:
    if not _instagram_shortcode_from_permalink(permalink):
        return ""
    last_error = "no direct video URL returned"
    for attempt in range(HTML_RESOLVER_ATTEMPTS):
        try:
            return _resolve_permalink_video_html(permalink)
        except PipelineError as exc:
            last_error = str(exc)
            if attempt < HTML_RESOLVER_ATTEMPTS - 1:
                time.sleep(1.5)
    log.warning("Backup HTML resolver could not resolve a public Reel after %d attempts: %s",
                HTML_RESOLVER_ATTEMPTS, last_error)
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


def _business_discovery_fields(username: str, cursor: str | None = None) -> str:
    media_fields = ("id,permalink,media_type,media_product_type,media_url,"
                    "thumbnail_url,caption,like_count,comments_count,timestamp")
    edge = f"media.after({cursor}).limit({DISCOVERY_PAGE_SIZE})" if cursor else f"media.limit({DISCOVERY_PAGE_SIZE})"
    return f"business_discovery.username({username}){{{edge}{{{media_fields}}}}}"


def _fetch_business_discovery(c: Config, rotation_index: int = 0,
                              posted_ids: set[str] | None = None) -> list[dict[str, Any]]:
    if not c.ig_user_id or not c.ig_access_token:
        raise PipelineError("Instagram discovery requires IG_USER_ID and IG_ACCESS_TOKEN.")
    if c.ig_access_token.startswith("IGAA"):
        raise PipelineError("Business Discovery requires a Facebook Login token with Instagram permissions.")
    if not re.fullmatch(r"[0-9]+", c.ig_user_id):
        raise PipelineError("Instagram discovery requires a numeric IG_USER_ID.")
    excluded_ids = {str(value).strip().casefold() for value in (posted_ids or set())
                    if str(value).strip()}
    names = c.reel_usernames
    start = rotation_index % len(names)
    target = max(1, int(DISCOVERY_TARGET_ITEMS))
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    ytdlp_state = {"consecutive_failures": 0, "disabled": False}
    for username in names[start:] + names[:start]:
        if len(items) >= target:
            break
        cursor = None
        used_cursors: set[str] = set()
        for page_index in range(DISCOVERY_MAX_PAGES):
            if len(items) >= target:
                break
            fields = _business_discovery_fields(username, cursor)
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
                break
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
                break
            discovery = payload.get("business_discovery")
            media = discovery.get("media") if isinstance(discovery, dict) else None
            records = media.get("data") if isinstance(media, dict) else None
            if not isinstance(records, list):
                log.warning("Business Discovery returned no media for %s; continuing.", username)
                break
            normalized = []
            for record in records:
                item = _normalize_business_media(record, username)
                if not item:
                    continue
                identifiers = _item_identifiers(item)
                if identifiers & (excluded_ids | seen):
                    continue
                seen.update(identifiers)
                normalized.append(item)
            # Stop probing beyond the remaining need plus a small buffer; the
            # next page/cursor continues if too many records are unusable.
            normalized = normalized[:max(0, target - len(items)) + DISCOVERY_PROBE_BUFFER]
            missing_video = [item for item in normalized if not item.get("videoUrl")]
            if missing_video and not ytdlp_state["disabled"]:
                # Meta omits media_url for Reels; resolve those from public permalinks in
                # small batches. If the runner is blocked from anonymous yt-dlp lookups,
                # stop early rather than retrying every remaining permalink.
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
                            if not ytdlp_state["disabled"]:
                                ytdlp_state["consecutive_failures"] = 0
                        else:
                            if not ytdlp_state["disabled"]:
                                ytdlp_state["consecutive_failures"] += 1
                                if ytdlp_state["consecutive_failures"] >= YTDLP_FAILURE_LIMIT:
                                    ytdlp_state["disabled"] = True
                                    log.warning("yt-dlp failed %d consecutive Reels; switching remaining "
                                                "permalinks to the backup HTML resolver for this discovery pass.",
                                                YTDLP_FAILURE_LIMIT)
            if missing_video:
                unresolved_video = [item for item in missing_video if not item.get("videoUrl")]
                if unresolved_video:
                    log.warning("yt-dlp resolved %d of %d permalink-only Reels; trying the backup public "
                                "HTML resolver for %d remaining Reels.",
                                len(missing_video) - len(unresolved_video), len(missing_video),
                                len(unresolved_video))
                    for start_index in range(0, len(unresolved_video), 3):
                        batch = unresolved_video[start_index:start_index + 3]
                        with ThreadPoolExecutor(max_workers=3) as executor:
                            backup_urls = list(executor.map(
                                _resolve_permalink_html_or_empty,
                                (item.get("permalink") or item.get("url") or "" for item in batch),
                            ))
                        for item, url in zip(batch, backup_urls):
                            if url:
                                item["videoUrl"] = url
                for item in missing_video:
                    if not item.get("videoUrl"):
                        log.warning("Business Discovery could not resolve Reel %s from its permalink; continuing.",
                                    item["id"])
                normalized = [item for item in normalized if item.get("videoUrl")]
            count = 0
            # Probe duration and audible audio concurrently with a small bound so
            # one slow CDN cannot stall deep paginated discovery.
            if normalized:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    durations = list(executor.map(
                        _probe_reel_duration, (item["videoUrl"] for item in normalized)))
                duration_ok = []
                for item, duration in zip(normalized, durations):
                    if duration is None or duration < 1 or duration > MAX_REEL_SECONDS:
                        continue
                    duration_ok.append((item, duration))
                audible_flags: list[bool] = []
                if duration_ok:
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        audible_flags = list(executor.map(
                            _probe_reel_audible, (item["videoUrl"] for item, _ in duration_ok)))
                for (item, duration), audible in zip(duration_ok, audible_flags):
                    if len(items) >= target:
                        break
                    if not audible:
                        log.info("Business Discovery skipped Reel %s: no audible audio track.", item["id"])
                        continue
                    item["videoDuration"] = duration
                    items.append(item)
                    count += 1
            if count:
                log.info("Business Discovery found %d eligible audible videos for %s (page %d).",
                         count, username, page_index + 1)
            paging = media.get("paging") if isinstance(media, dict) else None
            cursors = paging.get("cursors") if isinstance(paging, dict) else None
            after = str(cursors.get("after") or "").strip() if isinstance(cursors, dict) else ""
            if not after or after in used_cursors or not re.fullmatch(r"[A-Za-z0-9_\-+/=]+", after):
                break
            used_cursors.add(after)
            cursor = after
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


def _item_identifiers(item: dict[str, Any]) -> set[str]:
    """Return every canonical identifier for one discovery record (casefolded)."""
    if not isinstance(item, dict):
        return set()
    identifiers: set[str] = set()
    for key in ("shortCode", "shortcode", "short_code", "code",
                "id", "pk", "mediaId", "media_id"):
        value = item.get(key)
        if value not in (None, ""):
            text = str(value).strip().casefold()
            if text:
                identifiers.add(text)
    for key in ("url", "permalink", "postUrl", "post_url", "shortcodeUrl", "shortcode_url"):
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        shortcode = _instagram_shortcode_from_permalink(value)
        if shortcode:
            identifiers.add(shortcode.casefold())
            continue
        parsed = urlparse(value.strip())
        # Never store signed CDN/media URLs in the shared ledger; only public
        # Instagram permalinks are stable cross-account identifiers.
        if (parsed.hostname or "").casefold() in {"instagram.com", "www.instagram.com"}:
            direct = value.strip().split("?", 1)[0].rstrip("/").casefold()
            if direct:
                identifiers.add(direct)
    primary = _discovery_item_key(item)
    if primary:
        identifiers.add(primary)
    return identifiers


def _reel_aliases(reel: dict[str, Any]) -> set[str]:
    """Return every identifier a selected candidate could be known by."""
    aliases = _item_identifiers(reel.get("raw") if isinstance(reel.get("raw"), dict) else {})
    raw = reel.get("raw") if isinstance(reel.get("raw"), dict) else {}
    permalink = reel.get("permalink") or raw.get("permalink") or raw.get("url") or ""
    for value in (reel.get("id"), permalink):
        if value in (None, ""):
            continue
        text = str(value).strip()
        if not text:
            continue
        shortcode = _instagram_shortcode_from_permalink(text)
        if shortcode:
            aliases.add(shortcode.casefold())
        elif not text.lower().startswith(("http://", "https://")):
            aliases.add(text.rstrip("/").casefold())
    return {alias for alias in aliases if alias}


def _exclusion_keys(values: set[str] | None) -> set[str]:
    return {str(value).strip().casefold() for value in (values or ()) if str(value).strip()}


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


def fetch_trending_reels(c: Config, rotation_index: int = 0,
                         posted_ids: set[str] | None = None, *,
                         supplement: bool = False,
                         min_candidates: int = MAX_SWAP_CANDIDATES) -> list[dict[str, Any]]:
    """Discover allowlisted creator Reels through Meta Business Discovery.

    Meta supplies the allowlisted creator media records. Permalink-only Reels
    are resolved with yt-dlp first, then with a backup public-page HTML
    resolver when yt-dlp is blocked or rate-limited. There is no hashtag or
    third-party scraper source; the eight-creator allowlist is always enforced.
    """
    items = _fetch_business_discovery(c, rotation_index, posted_ids)
    if not items:
        log.info("Business Discovery returned no eligible videos for this creator window.")
    elif supplement and len(items) < max(1, int(min_candidates)):
        log.info("Business Discovery supplied %d eligible videos (%d requested for this window).",
                 len(items), max(1, int(min_candidates)))
    return items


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
                                  excluded: set[str] | None = None) -> list[dict[str, Any]]:
    """Select Reels never posted or claimed by any account; never reuse a Reel.

    ``posted`` carries IDs already posted/skipped globally (and any active
    cross-account claims). ``excluded`` adds extra exclusions for the current
    run, such as candidates already tried or lost to another account's claim.
    """
    def select(items: list[dict[str, Any]], excluded_ids: set[str]) -> list[dict[str, Any]]:
        excluded_keys = _exclusion_keys(excluded_ids)
        fresh = [item for item in (items or [])
                 if isinstance(item, dict) and not (_item_identifiers(item) & excluded_keys)]
        normalized = filter_creator_reels(_dedupe_discovery_items(fresh), c.reel_usernames)
        # Metadata-rank without network first, start at this account's rotated
        # position, then verify only the URLs needed to fill five candidates.
        # This keeps a large shared pool cheap and spreads parallel accounts.
        ranked = choose_reel_candidates(
            normalized, excluded_keys, limit=max(1, len(normalized)), validate_url=False
        )
        if not ranked:
            return []
        selected: list[dict[str, Any]] = []
        for candidate in _rotate_candidates_for_account(ranked):
            if len(selected) >= MAX_SWAP_CANDIDATES:
                break
            if _item_identifiers(candidate.get("raw") if isinstance(candidate.get("raw"), dict) else {}) & excluded_keys:
                continue
            try:
                verified = reel_selection.choose_reels(
                    [candidate["raw"]], excluded_keys, limit=1, validate_url=True
                )[0]
            except ValueError:
                continue
            if _reel_aliases(verified) & excluded_keys:
                continue
            selected.append(verified)
        return selected

    all_excluded = set(posted or ()) | set(excluded or ())
    candidates: list[dict[str, Any]] = []
    if shared_items is not None:
        candidates = select(shared_items, all_excluded)
        log.info("Shared discovery supplied %d eligible candidates.", len(candidates))
        if not candidates:
            log.info("Shared discovery has no globally unposted candidate left for this account; "
                     "refreshing Meta Business Discovery.")
            fresh_items = filter_creator_reels(
                _dedupe_discovery_items(
                    _fetch_business_discovery(c, rotation_index, _exclusion_keys(all_excluded))
                ),
                c.reel_usernames,
            )
            candidates = select(fresh_items, all_excluded)
            log.info("Per-account Meta refresh supplied %d eligible candidates.", len(candidates))
        return candidates

    if os.getenv("SHARED_DISCOVERY_FAILED", "").lower() == "true":
        raise PipelineError("Shared discovery failed; refusing repeated per-account discovery requests.")
    feed_items = filter_creator_reels(
        _dedupe_discovery_items(
            fetch_trending_reels(c, rotation_index, _exclusion_keys(all_excluded))
        ),
        c.reel_usernames,
    )
    return select(feed_items, all_excluded)

def clean_caption(caption: str, fallback: str = "New reel ✨ #reels") -> str:
    cleaned = re.sub(r"(?<![\w.])@[A-Za-z0-9._]+[!?,;:]?", "", str(caption or ""))
    cleaned = re.sub(r"\s+([,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n,;|-")
    return cleaned or fallback


def is_collab_post(published_count: int) -> bool:
    """Whether the next (1-indexed) post is slot 5 or 10 in its 10-post cycle."""
    next_number = max(0, int(published_count)) + 1
    return next_number % 10 in {0, 5}


# 100% free local Viral Indian Reel Caption & Hashtag Engine.
# Four context personas, 60 hooks (Hinglish + English), 32 engagement CTAs and
# 80+ rotating Indian fashion/dance/viral hashtags. Every post picks 4-5
# relevant tags (Meta's 3-5 best practice) and caption_history.json prevents
# any two posts/accounts from sharing a caption or a hashtag set.
CAPTION_PERSONAS = ("ethnic", "ootd", "glam", "dance")
CAPTION_PERSONA_CUES = {
    "ethnic": ("saree", "sari", "ethnic", "traditional", "festive", "lehenga",
               "kurta", "kurti", "dupatta", "bindi", "wedding", "shaadi",
               "navratri", "diwali", "anarkali", "jhumka", "ethnicwear"),
    "dance": ("dance", "dancing", "dancecover", "choreography", "choreo", "beat",
              "beats", "move", "moves", "hookstep", "trending", "vibe", "vibes",
              "groove", "energy", "song", "music", "bollywood", "hook", "step"),
    "glam": ("glam", "makeup", "grwm", "beauty", "skincare", "lipstick", "glow",
             "glamour", "party", "heels", "evening", "night", "glossy",
             "getready", "softglam", "desiglam"),
    "ootd": ("ootd", "outfit", "fashion", "style", "styling", "streetwear",
             "street", "denim", "casual", "aesthetic", "jeans", "sneaker",
             "sneakers", "coord", "blazer", "everyday", "look", "wear",
             "lifestyle", "minimal", "wardrobe"),
}
CAPTION_HOOKS = {
    "ethnic": (
        "Saree festive ethnic wear styling? Wait till you see how this drape turns out ✨",
        "Festive saree ethnic wear styling idea with a fresh twist — desi girls, save this look",
        "Ethnic saree look for festive season, styled in under 2 minutes",
        "This festive saree styling is giving pure ethnic queen energy",
        "Saree look for wedding season with a modern ethnic touch",
        "Festive ethnic wear, but make it effortless and royal",
        "Saree styling hacks for festive days that every desi girl needs",
        "Ethnic festive vibe with this saree drape and minimal glam",
        "Lehenga and ethnic festive look for your next shaadi function",
        "Kurta set ethnic wear for festive mornings with a clean finish",
        "Traditional saree look with a soft festive glow, save for later",
        "Desi festive outfit check: saree, bindi and golden hour magic",
        "Navratri festive ethnic wear styling that feels fresh every time",
        "Diwali ethnic look with a saree twist and subtle sparkle",
        "Wedding season ethnic wear: saree styling done the playful way",
    ),
    "dance": (
        "Dance reel energy that makes you want to hit replay",
        "This hookstep trending dance vibe is pure dopamine",
        "Dance cover with clean moves and full vibe check",
        "Trending dance reel you will want to learn tonight",
        "Beat drop dance reel with an effortless vibe",
        "Desi dance vibe for your next trending reel",
        "Hitting this dance trend with a Bollywood beat twist",
        "Dance practice turned into a full vibe reel",
        "This trending hookstep dance deserves a rewatch",
        "Dance reel with main character energy and desi beat",
        "Groove check: trending dance moves for your next reel",
        "POV: your favourite song comes on and the dance vibe starts",
        "Full energy dance reel that sets the trending mood",
        "Bollywood beat dance reel with clean choreography",
        "Turn up the music and let the dance vibe take over",
    ),
    "ootd": (
        "Streetwear outfit check with denim layers and casual cool",
        "Denim streetwear casual look that works for every plan",
        "Aesthetic OOTD with a clean streetwear finish",
        "Streetwear denim styling for an easy casual day",
        "Everyday casual outfit with a streetwear edge",
        "Aesthetic outfit inspo with denim and neutral tones",
        "Casual streetwear fit check that deserves a save",
        "Denim on denim streetwear look with an aesthetic vibe",
        "Minimal aesthetic OOTD for college and coffee runs",
        "Streetwear casual outfit idea with sneakers and denim",
        "Clean aesthetic look for your next outfit check",
        "Everyday streetwear styling with a relaxed fit",
        "Outfit of the day: casual denim with a streetwear touch",
        "Aesthetic OOTD styling for a simple yet standout look",
        "Streetwear layers and casual denim for the win",
    ),
    "glam": (
        "GRWM soft glam makeup and outfit for a night out",
        "GRWM beauty routine with skincare prep and soft makeup magic",
        "Desi glam makeup look that glows on camera",
        "GRWM golden hour glam with minimal makeup magic",
        "GRWM soft glam makeup with skincare prep and bold lipstick",
        "GRWM party glam: makeup, hair and outfit ready",
        "Desi glam outfit with glossy makeup and statement earrings",
        "Beauty GRWM for a wedding night with flawless base",
        "Skincare first, then soft glam makeup for the evening",
        "GRWM date night glam with dewy base and lipstick",
        "Glam makeup transition with a fresh beauty glow",
        "GRWM effortless desi glam for festive evenings",
        "Makeup and outfit GRWM with a luminous beauty finish",
        "Glossy desi glam look with soft curls and lipstick",
        "GRWM everyday beauty to evening glam in minutes",
    ),
}
CAPTION_CTAS = (
    "Save this for your next outfit plan!",
    "Comment your favourite look below!",
    "Send this to your style bestie right now!",
    "Follow for daily desi fashion inspo!",
    "Tag someone who needs this look!",
    "Double tap if you would wear this!",
    "Share this with your reel partner!",
    "Drop a fire emoji if you love this vibe!",
    "Save it, try it, and thank us later!",
    "Which look is your favourite? Tell us below!",
    "Comment SAVE if you want more styling ideas!",
    "Follow along for more viral Indian reels!",
    "Send this to the friend who steals your outfits!",
    "Share this on your story and tag us!",
    "Comment your next outfit request!",
    "Save this before your next shopping spree!",
    "Double tap for more looks like this!",
    "Tell us your vibe in the comments!",
    "Share this with someone planning their next look!",
    "Follow for your daily dose of desi glam!",
    "Comment a heart if this made you smile!",
    "Save this reel for later inspiration!",
    "Tag your dress-up partner in crime!",
    "Drop your city in the comments!",
    "Share this with your bestie group chat!",
    "Follow for more trending Indian fashion!",
    "Comment yes if you would style it this way!",
    "Save this look for your next big day!",
    "Send this to someone who loves ethnic fits!",
    "Double tap and share the love!",
    "Tell us which trend you want next!",
    "Follow and save so you never miss a look!",
)
CAPTION_CORE_HASHTAGS = (
    "#OOTDIndia", "#IndianFashion", "#ReelItFeelIt", "#ViralReels",
    "#ExplorePage", "#TrendingReels", "#DesiVibes", "#IndianCreator",
    "#FashionReels", "#StyleInspo", "#InstaFashion", "#IndianStyle",
)
CAPTION_PERSONA_HASHTAGS = {
    "ethnic": (
        "#SareeStyle", "#EthnicWear", "#FestiveLook", "#SareeInspo",
        "#IndianWear", "#DesiFashion", "#EthnicFashion", "#LehengaLove",
        "#KurtaStyle", "#SareeLove", "#TraditionalWear", "#FestiveFashion",
        "#WeddingSeason", "#DesiLook", "#BindiStyle", "#IndianWedding",
        "#EthnicStyle", "#SareeDraping", "#FestiveVibes", "#IndianOutfit",
        "#DesiStyle", "#SareeLook", "#EthnicVibes", "#FestiveSeason",
        "#TraditionalLook", "#IndianFestival",
    ),
    "dance": (
        "#DanceReels", "#DanceVideo", "#HookStep", "#BollywoodDance",
        "#DanceChallenge", "#ReelVibes", "#ViralDance", "#DanceTrend",
        "#Choreography", "#DanceCover", "#DancePractice", "#TrendingAudio",
        "#ReelsTrending", "#DesiDance", "#BollywoodBeats", "#DanceVibes",
        "#MoveWithMe", "#ReelTransition", "#DanceCommunity", "#ReelFamous",
        "#TrendingNow", "#DanceLife", "#GrooveOn", "#BeatDrop",
        "#ReelIndia", "#DancingQueen",
    ),
    "ootd": (
        "#DenimStyle", "#StreetwearIndia", "#CasualOutfit", "#AestheticOOTD",
        "#OutfitIdeas", "#OOTDStyle", "#StreetStyle", "#DailyStyle",
        "#EverydayFashion", "#LookBook", "#OutfitInspo", "#FashionInspo",
        "#CasualStyle", "#StreetwearLook", "#AestheticStyle", "#MinimalStyle",
        "#CollegeOutfit", "#CoffeeRunLook", "#EffortlessStyle", "#TrendyOutfit",
        "#StyleDiaries", "#OOTDInspo", "#FashionDaily", "#OutfitCheck",
        "#WardrobeIdeas", "#IndianStreetStyle", "#UrbanStyle",
    ),
    "glam": (
        "#DesiGlam", "#GRWM", "#SoftGlam", "#MakeupInspo",
        "#BeautyIndia", "#GlamLook", "#IndianMakeup", "#SkincareRoutine",
        "#LipstickLove", "#GlowUp", "#PartyMakeup", "#EveningGlam",
        "#BeautyCreator", "#MakeupArtist", "#DesiBeauty", "#FestiveGlam",
        "#WeddingMakeup", "#NaturalMakeup", "#BeautyReels", "#GetReadyWithMe",
        "#GlamVibes", "#MakeupLook", "#SkincareIndia", "#IndianBeauty",
        "#GlamReel", "#BridalGlam",
    ),
}
INDIAN_HASHTAGS = tuple(dict.fromkeys(
    CAPTION_CORE_HASHTAGS + tuple(
        tag for tags in CAPTION_PERSONA_HASHTAGS.values() for tag in tags
    )
))
CAPTION_HISTORY_FILENAME = "caption_history.json"
CAPTION_HISTORY_PATH = BASE_DIR / CAPTION_HISTORY_FILENAME
CAPTION_UNIQUE_ATTEMPTS = 256


def _caption_seed_words(seed: str) -> list[str]:
    cleaned = clean_caption(seed, fallback="")
    return [word for word in re.findall(r"[a-z0-9]+", cleaned.casefold()) if len(word) >= 3]


def detect_caption_persona(seed: str = "", persona: str = "") -> str:
    """Detect one of ethnic / dance / ootd / glam from source caption + account persona."""
    cues = f"{clean_caption(seed, fallback='')} {persona}".casefold()
    if not cues.strip():
        return "ootd"
    scores = {}
    for key in CAPTION_PERSONAS:
        scores[key] = sum(cues.count(term) for term in CAPTION_PERSONA_CUES[key])
    best = max(CAPTION_PERSONAS, key=lambda key: (scores[key], -CAPTION_PERSONAS.index(key)))
    if scores[best] <= 0:
        return "ootd"
    return best


def _select_caption_hook(persona: str, seed_words: list[str], post_number: int,
                         attempt: int) -> str:
    hooks = CAPTION_HOOKS[persona]
    unique_words = list(dict.fromkeys(seed_words))
    scored = [sum(1 for word in unique_words if word in hook.casefold()) for hook in hooks]
    top = max(scored) if scored else 0
    seed_hash = int(hashlib.sha256(
        clean_caption(" ".join(seed_words), fallback="").encode("utf-8")
    ).hexdigest()[:8], 16)
    if top > 0:
        # Attempt 0 always picks from the best keyword-matched hooks so a fresh
        # post stays tightly on-vibe. Collision retries then rotate outward
        # through the remaining hooks of the same persona for full variety.
        primary = [index for index, score in enumerate(scored) if score == top]
        rest = sorted((index for index, score in enumerate(scored) if score < top),
                      key=lambda index: (-scored[index], index))
        start = (int(post_number) - 1 + seed_hash) % len(primary)
        ordered = primary[start:] + primary[:start] + rest
    else:
        ordered = list(range(len(hooks)))
        start = (int(post_number) - 1 + seed_hash) % len(ordered)
        ordered = ordered[start:] + ordered[:start]
    return hooks[ordered[int(attempt) % len(ordered)]]


def _select_caption_hashtags(persona: str, seed_words: list[str], post_number: int,
                             attempt: int) -> list[str]:
    pool = list(dict.fromkeys(list(CAPTION_CORE_HASHTAGS)
                              + list(CAPTION_PERSONA_HASHTAGS[persona])))
    unique_words = list(dict.fromkeys(seed_words))
    matched = [tag for tag in pool
               if any(len(word) >= 3 and word in tag.casefold() for word in unique_words)]
    tag_count = 4 + ((int(post_number) + len(unique_words) + attempt) % 2)
    chosen = ["#OOTDIndia"]
    if matched:
        matched_pick = matched[(int(post_number) - 1 + attempt) % len(matched)]
        if matched_pick not in chosen:
            chosen.append(matched_pick)
    seed_hash = int(hashlib.sha256(
        clean_caption(" ".join(seed_words), fallback="").encode("utf-8")
    ).hexdigest()[:8], 16)
    cursor = (seed_hash + int(post_number) * 3 + attempt * 5) % len(pool)
    scanned = 0
    while len(chosen) < tag_count and scanned < len(pool) * 2:
        tag = pool[cursor % len(pool)]
        if tag not in chosen:
            chosen.append(tag)
        cursor += 1
        scanned += 1
    return chosen


def build_caption_package(is_collab: bool = False, seed: str = "", post_number: int = 1,
                          persona: str = "", attempt: int = 0) -> dict[str, Any]:
    """Build one deterministic caption package (hook + CTA + disclosure + 4-5 tags)."""
    sequence = max(1, int(post_number))
    cleaned_seed = clean_caption(seed, fallback="")
    words = _caption_seed_words(cleaned_seed)
    persona_key = detect_caption_persona(seed=seed, persona=persona)
    hook = _select_caption_hook(persona_key, words, sequence, attempt)
    seed_hash = int(hashlib.sha256(cleaned_seed.casefold().encode("utf-8")).hexdigest()[:8], 16)
    cta_index = (sequence - 1 + (seed_hash % len(CAPTION_CTAS)) + attempt * 7) % len(CAPTION_CTAS)
    cta = CAPTION_CTAS[cta_index]
    hashtags = _select_caption_hashtags(persona_key, words, sequence, attempt)
    lines = [f"{hook} {cta}"]
    if is_collab:
        lines.append("AI virtual creator styling showcase")
    lines.append(" ".join(hashtags))
    caption = "\n".join(lines)
    return {
        "caption": caption,
        "hook": hook,
        "cta": cta,
        "hashtags": hashtags,
        "persona": persona_key,
        "caption_key": hashlib.sha256(caption.encode("utf-8")).hexdigest(),
        "hashtag_key": "|".join(sorted(tag.casefold() for tag in hashtags)),
    }


def _empty_caption_history() -> dict[str, Any]:
    return {"version": 1, "captions": {}, "hashtag_sets": {}, "entries": []}


def _parse_caption_history(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return _empty_caption_history()
    raw_captions = raw.get("captions")
    raw_hashtag_sets = raw.get("hashtag_sets")
    raw_entries = raw.get("entries")
    captions = {
        str(key): dict(value) for key, value in (
            raw_captions.items() if isinstance(raw_captions, dict) else ())
        if isinstance(value, dict)
    }
    hashtag_sets = {
        str(key): dict(value) for key, value in (
            raw_hashtag_sets.items() if isinstance(raw_hashtag_sets, dict) else ())
        if isinstance(value, dict)
    }
    entries = [dict(row) for row in (
        raw_entries if isinstance(raw_entries, (list, tuple)) else ())
        if isinstance(row, dict)]
    for row in entries:
        caption_key = str(row.get("caption_key") or "")
        if caption_key and caption_key not in captions:
            captions[caption_key] = row
        hashtag_key = str(row.get("hashtag_key") or "")
        if hashtag_key and hashtag_key not in hashtag_sets:
            hashtag_sets[hashtag_key] = row
    return {
        "version": 1,
        "captions": captions,
        "hashtag_sets": hashtag_sets,
        "entries": entries,
    }


def _caption_history_env_path() -> Path | None:
    value = os.getenv("CAPTION_HISTORY_PATH", "").strip()
    return Path(value) if value else None


def _caption_history_token() -> str:
    return (os.getenv("REPO_PAT", "") or os.getenv("GITHUB_TOKEN", "")).strip()


def _caption_history_remote_enabled() -> bool:
    return (os.getenv("GITHUB_ACTIONS", "").strip().lower() == "true"
            and bool(_caption_history_token()))


def _caption_history_file_for(history_path: Path | None) -> Path | None:
    """Resolve the shared caption ledger: env override, Actions API, or local file."""
    env_path = _caption_history_env_path()
    if env_path is not None:
        return env_path
    if _caption_history_remote_enabled():
        return None
    base = Path(history_path).resolve().parent if history_path is not None else BASE_DIR
    return base / CAPTION_HISTORY_FILENAME


def load_caption_history(path: Path | str | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else (
        _caption_history_env_path() or CAPTION_HISTORY_PATH)
    if not target.is_file():
        return _empty_caption_history()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineError("Caption history is corrupt.") from exc
    return _parse_caption_history(raw)


def _save_caption_history_local(path: Path, history: dict[str, Any]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(history, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return True


def save_caption_history(history: dict[str, Any], path: Path | str | None = None) -> bool:
    target = Path(path) if path is not None else (
        _caption_history_env_path() or CAPTION_HISTORY_PATH)
    return _save_caption_history_local(target, _parse_caption_history(history))


def _caption_history_remote_url() -> str:
    return (f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}"
            f"/contents/{CAPTION_HISTORY_FILENAME}")


def _caption_history_api_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _read_caption_history_remote() -> tuple[dict[str, Any], str | None]:
    response = None
    for attempt in range(4):
        try:
            response = requests.get(
                _caption_history_remote_url(),
                headers=_caption_history_api_headers(_caption_history_token()),
                params={"ref": "main"}, timeout=HTTP_TIMEOUT,
            )
        except requests.RequestException as exc:
            if attempt == 3:
                raise PipelineError("Could not read caption history (network error).") from exc
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        if response.status_code in {500, 502, 503, 504} and attempt < 3:
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        break
    if response is None:
        raise PipelineError("Could not read caption history.")
    if response.status_code == 404:
        return _empty_caption_history(), None
    if response.status_code != 200:
        raise PipelineError(f"Could not read caption history (HTTP {response.status_code}).")
    payload = response.json()
    if not isinstance(payload, dict):
        raise PipelineError("Caption history response was invalid.")
    content = str(payload.get("content") or "").replace("\n", "")
    raw: Any = _empty_caption_history()
    if content:
        try:
            raw = json.loads(base64.b64decode(content).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise PipelineError("Caption history is corrupt.") from exc
    return _parse_caption_history(raw), (str(payload.get("sha") or "") or None)


def _write_caption_history_remote(history: dict[str, Any], sha: str | None) -> bool:
    body = json.dumps(history, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    payload: dict[str, Any] = {
        "message": "Update caption history",
        "content": base64.b64encode(body.encode("utf-8")).decode("ascii"),
        "branch": "main",
    }
    if sha:
        payload["sha"] = sha
    response = None
    for attempt in range(4):
        try:
            response = requests.put(
                _caption_history_remote_url(),
                headers=_caption_history_api_headers(_caption_history_token()),
                json=payload, timeout=HTTP_TIMEOUT,
            )
        except requests.RequestException as exc:
            if attempt == 3:
                raise PipelineError("Could not update caption history (network error).") from exc
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        if response.status_code in {500, 502, 503, 504} and attempt < 3:
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        break
    if response is None:
        raise PipelineError("Could not update caption history.")
    if response.status_code in (200, 201):
        return True
    if response.status_code in (404, 409, 422):
        return False
    raise PipelineError(f"Could not update caption history (HTTP {response.status_code}).")


def _select_caption_with_history(is_collab: bool, seed: str, post_number: int,
                                 persona: str, account_id: str, reel_id: str,
                                 history_file: Path | None, use_remote: bool) -> str:
    account_key = str(account_id or _claim_account_id() or "").strip()
    reel_key = str(reel_id or "").strip()
    for attempt in range(CAPTION_UNIQUE_ATTEMPTS):
        if use_remote:
            history, sha = _read_caption_history_remote()
        else:
            history = load_caption_history(history_file)
            sha = None
        if reel_key:
            for row in history.get("entries", []):
                if (str(row.get("account_id", "")) == account_key
                        and str(row.get("reel_id", "")) == reel_key
                        and row.get("caption")):
                    return str(row["caption"])
        package = build_caption_package(
            is_collab=is_collab, seed=seed, post_number=post_number,
            persona=persona, attempt=attempt,
        )
        caption_key = package["caption_key"]
        hashtag_key = package["hashtag_key"]
        if caption_key in history["captions"] or hashtag_key in history["hashtag_sets"]:
            continue
        row = {
            "account_id": account_key,
            "reel_id": reel_key,
            "post_number": int(post_number),
            "persona": package["persona"],
            "caption": package["caption"],
            "hashtags": list(package["hashtags"]),
            "caption_key": caption_key,
            "hashtag_key": hashtag_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        history["captions"][caption_key] = row
        history["hashtag_sets"][hashtag_key] = row
        history["entries"].append(row)
        if use_remote:
            if _write_caption_history_remote(history, sha):
                return package["caption"]
            time.sleep((0.2, 0.5, 1.0, 2.0)[min(attempt % 4, 3)])
            continue
        _save_caption_history_local(history_file, history)
        return package["caption"]
    raise PipelineError("Could not allocate a unique caption and hashtag set.")


def build_seo_caption(is_collab: bool = False, seed: str = "", post_number: int = 1,
                      persona: str = "", account_id: str = "", reel_id: str = "",
                      history_path: Path | str | None = None) -> str:
    """Build a viral caption; when history context is given, dedupe globally."""
    history_file: Path | None = None
    use_remote = False
    if history_path is not None:
        history_file = Path(history_path)
    else:
        env_path = _caption_history_env_path()
        if env_path is not None:
            history_file = env_path
        elif account_id or reel_id:
            if _caption_history_remote_enabled():
                use_remote = True
            else:
                history_file = CAPTION_HISTORY_PATH
    if not use_remote and history_file is None:
        return build_caption_package(
            is_collab=is_collab, seed=seed, post_number=post_number,
            persona=persona, attempt=0,
        )["caption"]
    return _select_caption_with_history(
        is_collab=is_collab, seed=seed, post_number=post_number, persona=persona,
        account_id=account_id, reel_id=reel_id, history_file=history_file,
        use_remote=use_remote,
    )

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

def _claim_account_id() -> str:
    return os.getenv("ACCOUNT_ID", "account_1").strip() or "account_1"


def _daily_ist_already_published(history: dict[str, Any], account_id: str) -> dict[str, Any] | None:
    """Skip a scheduled catch-up window when this account already posted in it.

    The window comes from ``DAILY_IST_SLOT`` (``morning`` or ``evening``), set
    only by scheduled workflow runs. Manual workflow_dispatch runs leave it
    empty and keep their explicit publish behavior.
    """
    slot = os.getenv("DAILY_IST_SLOT", "").strip().lower()
    if slot not in account_config.IST_SLOTS:
        return None
    now = datetime.now(timezone.utc)
    existing = account_config.posted_row_in_ist_slot(history, slot, now)
    if existing is not None:
        log.info("IST %s window already published for %s on %s at %s (media id %s); "
                 "skipping this scheduled window to avoid a double post.",
                 slot, account_id, account_config.ist_date_for_datetime(now),
                 existing.get("posted_at"), existing.get("instagram_media_id"))
    return existing


def _claims_local_path() -> Path | None:
    value = os.getenv("REEL_CLAIMS_PATH", "").strip()
    return Path(value) if value else None


def _claims_token() -> str:
    return (os.getenv("REPO_PAT", "") or os.getenv("GITHUB_TOKEN", "")).strip()


def _claims_remote_enabled() -> bool:
    return (os.getenv("GITHUB_ACTIONS", "").strip().lower() == "true"
            and bool(_claims_token()))


def _empty_claims_ledger() -> dict[str, Any]:
    return {"version": 1, "claims": {}}


def _parse_claims_ledger(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict) and isinstance(raw.get("claims"), dict):
        claims = {str(key).casefold(): dict(record) for key, record in raw["claims"].items()
                  if isinstance(record, dict)}
        return {"version": 1, "claims": claims}
    return _empty_claims_ledger()


def _prune_claims_ledger(ledger: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    active: dict[str, dict[str, Any]] = {}
    for key, record in (ledger.get("claims") or {}).items():
        if not isinstance(record, dict):
            continue
        try:
            expires = datetime.fromisoformat(str(record.get("expires_at", "")).replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        if expires > now:
            active[str(key).casefold()] = record
    return {"version": 1, "claims": active}


def _claims_api_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _claims_remote_url() -> str:
    return (f"{GITHUB_API_BASE}/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}"
            f"/contents/{REEL_CLAIMS_FILENAME}")


def _read_claims_remote() -> tuple[dict[str, Any], str | None]:
    response = None
    for attempt in range(4):
        try:
            response = requests.get(_claims_remote_url(), headers=_claims_api_headers(_claims_token()),
                                    params={"ref": "main"}, timeout=HTTP_TIMEOUT)
        except requests.RequestException as exc:
            if attempt == 3:
                raise PipelineError("Could not read Reel claim ledger (network error).") from exc
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        if response.status_code in {500, 502, 503, 504} and attempt < 3:
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        break
    if response is None:
        raise PipelineError("Could not read Reel claim ledger.")
    if response.status_code == 404:
        return _empty_claims_ledger(), None
    if response.status_code != 200:
        raise PipelineError(f"Could not read Reel claim ledger (HTTP {response.status_code}).")
    payload = response.json()
    if not isinstance(payload, dict):
        raise PipelineError("Reel claim ledger response was invalid.")
    content = str(payload.get("content") or "").replace("\n", "")
    raw: Any = _empty_claims_ledger()
    if content:
        try:
            raw = json.loads(base64.b64decode(content).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise PipelineError("Reel claim ledger is corrupt.") from exc
    return _parse_claims_ledger(raw), (str(payload.get("sha") or "") or None)


def _write_claims_remote(ledger: dict[str, Any], sha: str | None) -> bool:
    body = json.dumps(ledger, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    payload: dict[str, Any] = {
        "message": "Update Reel uniqueness claim ledger",
        "content": base64.b64encode(body.encode("utf-8")).decode("ascii"),
        "branch": "main",
    }
    if sha:
        payload["sha"] = sha
    response = None
    for attempt in range(4):
        try:
            response = requests.put(_claims_remote_url(), headers=_claims_api_headers(_claims_token()),
                                    json=payload, timeout=HTTP_TIMEOUT)
        except requests.RequestException as exc:
            if attempt == 3:
                raise PipelineError("Could not update Reel claim ledger (network error).") from exc
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        if response.status_code in {500, 502, 503, 504} and attempt < 3:
            time.sleep((0.5, 1.5, 3.0)[attempt])
            continue
        break
    if response is None:
        raise PipelineError("Could not update Reel claim ledger.")
    if response.status_code in (200, 201):
        return True
    if response.status_code in (404, 409, 422):
        # Another account changed the ledger between read and write.
        return False
    raise PipelineError(f"Could not update Reel claim ledger (HTTP {response.status_code}).")


def _read_claims_local(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _empty_claims_ledger()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineError("Reel claim ledger is corrupt.") from exc
    return _parse_claims_ledger(raw)


def _write_claims_local(path: Path, ledger: dict[str, Any]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(ledger, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)
    return True


def _read_claims_ledger() -> tuple[dict[str, Any], str | None]:
    path = _claims_local_path()
    if path is not None:
        return _prune_claims_ledger(_read_claims_local(path)), None
    if _claims_remote_enabled():
        ledger, sha = _read_claims_remote()
        return _prune_claims_ledger(ledger), sha
    return _empty_claims_ledger(), None


def _write_claims_ledger(ledger: dict[str, Any], sha: str | None) -> bool:
    path = _claims_local_path()
    if path is not None:
        return _write_claims_local(path, ledger)
    return _write_claims_remote(ledger, sha)


def _load_claim_ids() -> set[str]:
    """Return all active cross-account claim identifiers, or raise when unreadable."""
    ledger, _ = _read_claims_ledger()
    identifiers: set[str] = set()
    for key, record in (ledger.get("claims") or {}).items():
        identifiers.add(str(key).casefold())
        for alias in record.get("aliases", []) or []:
            if alias:
                identifiers.add(str(alias).casefold())
        if record.get("reel_id"):
            identifiers.add(str(record["reel_id"]).casefold())
    return identifiers


def _claim_reel(reel_id: str, aliases: set[str] | None = None,
                owner: str | None = None) -> bool:
    """Atomically claim a Reel for one account. Returns False if another owns it."""
    keys: list[str] = []
    for value in (reel_id, *(aliases or ())):
        text = str(value or "").strip().casefold()
        if text and text not in keys:
            keys.append(text)
    if not keys:
        raise PipelineError("Cannot claim a Reel without an identifier.")
    if _claims_local_path() is None and not _claims_remote_enabled():
        # Local single-process runs rely on the shared history files alone.
        return True
    owner = (owner or _claim_account_id()).strip() or "account_1"
    for attempt in range(10):
        ledger, sha = _read_claims_ledger()
        claims = ledger.setdefault("claims", {})
        existing = next((claims[key] for key in keys if key in claims), None)
        if existing is not None:
            if str(existing.get("owner") or "") == owner:
                return True
            return False
        now = datetime.now(timezone.utc)
        record = {
            "reel_id": str(reel_id),
            "aliases": keys,
            "owner": owner,
            "claimed_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=REEL_CLAIM_TTL_HOURS)).isoformat(),
        }
        for key in keys:
            claims[key] = record
        if _write_claims_ledger(ledger, sha):
            return True
        time.sleep((0.2, 0.5, 1.0, 2.0)[min(attempt, 3)])
    raise PipelineError("Could not record cross-account Reel claim after retries.")


def _release_reel_claim(reel_id: str, aliases: set[str] | None = None,
                        owner: str | None = None) -> None:
    """Best-effort release for Reels that failed transiently and were not posted."""
    keys = [str(value or "").strip().casefold() for value in (reel_id, *(aliases or ()))]
    keys = [key for key in dict.fromkeys(keys) if key]
    if not keys:
        return
    if _claims_local_path() is None and not _claims_remote_enabled():
        return
    owner = (owner or _claim_account_id()).strip() or "account_1"
    for attempt in range(5):
        try:
            ledger, sha = _read_claims_ledger()
            claims = ledger.get("claims") or {}
            record = next((claims[key] for key in keys if key in claims), None)
            if record is None:
                return
            if owner and str(record.get("owner") or "") != owner:
                return
            remove_keys = set(keys)
            remove_keys.update(str(alias).casefold() for alias in record.get("aliases", []) or [] if alias)
            if record.get("reel_id"):
                remove_keys.add(str(record["reel_id"]).casefold())
            for key in remove_keys:
                claims.pop(key, None)
            if _write_claims_ledger(ledger, sha):
                return
        except (PipelineError, OSError, ValueError, requests.RequestException) as exc:
            log.warning("Reel claim release attempt %d failed: %s", attempt + 1, exc)
        time.sleep((0.2, 0.5, 1.0, 2.0)[min(attempt, 3)])
    log.warning("Could not release Reel claim %s; it will expire automatically.", reel_id)


def _record_swap_skip(history: dict[str, Any], reel: dict[str, Any], error: Exception) -> None:
    if not _is_permanent_content_rejection(error):
        return
    rid = str(reel["id"])
    if rid in _history_source_ids(history):
        return
    message = str(error).lower()
    quality_reason = None
    if discover.is_source_quality_rejection(error):
        quality_reason = discover.classify_rejection_reason(error)
    if quality_reason:
        reason = f"source_quality_{quality_reason}"
    elif "audible audio" in message:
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
    if discover.is_source_quality_rejection(message):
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


def _account_reference_dir(account_id: str = "", assets_dir: Path | None = None) -> Path:
    assets = assets_dir or (BASE_DIR / "assets")
    folder = assets / "reference_faces"
    safe_account = re.sub(r"[^A-Za-z0-9_-]", "", str(account_id or ""))
    return folder / safe_account if safe_account else folder


def _is_synthetic_reference_path(path: Path) -> bool:
    """True when a reference folder is the committed synthetic/GFPGAN sheet."""
    try:
        resolved = Path(path).resolve()
        synthetic_root = (BASE_DIR / "assets" / "reference_faces").resolve()
        return resolved == synthetic_root or synthetic_root in resolved.parents
    except OSError:
        return False


def _discover_local_reference_images(primary_path: Path | None = None, account_id: str = "",
                                     assets_dir: Path | None = None) -> list[Path]:
    """List explicitly configured genuine multi-angle reference photos.

    Synthetic/GFPGAN reference sheets under ``assets/reference_faces`` are
    intentionally ignored: averaging them into the identity embedding makes
    the face look generic and plastic.  Each account uses its clean real
    primary face unless genuine unedited multi-angle photos are explicitly
    provided through ``FACE_REFERENCE_DIR``.
    """
    directories: list[Path] = []
    configured_dir = os.getenv("FACE_REFERENCE_DIR", "").strip()
    if configured_dir:
        candidate = Path(configured_dir).expanduser()
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.is_dir() and not _is_synthetic_reference_path(candidate):
            directories.append(candidate)
    primary_resolved = None
    if primary_path is not None:
        try:
            primary_resolved = Path(primary_path).resolve()
        except OSError:
            primary_resolved = None
    references: list[Path] = []
    seen: set[Path] = set()
    for directory in directories:
        try:
            entries = sorted(directory.iterdir(), key=lambda path: path.name.casefold())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file() or entry.suffix.lower() not in REFERENCE_IMAGE_SUFFIXES:
                continue
            try:
                resolved = entry.resolve()
            except OSError:
                continue
            if primary_resolved is not None and resolved == primary_resolved:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            references.append(entry)
            if len(references) >= MAX_REFERENCE_IMAGES:
                return references
    return references


_REEL_FACE_ANALYZER_CACHE: Any = "unloaded"


def _load_reel_face_analyzer():
    """Lazily load the CPU InsightFace analyzer for the pre-render gate.

    Returns ``None`` (so the server-side gate remains the final authority)
    when opencv/insightface or the cached model directory are unavailable,
    e.g. in the lightweight shared-discovery job.
    """
    global _REEL_FACE_ANALYZER_CACHE
    if _REEL_FACE_ANALYZER_CACHE != "unloaded":
        return _REEL_FACE_ANALYZER_CACHE
    analyzer = None
    try:
        import cv2  # noqa: F401
        from insightface.app import FaceAnalysis
        if not (BASE_DIR / "models").is_dir():
            raise RuntimeError("models directory is missing")
        analyzer = FaceAnalysis(
            name="buffalo_l", root=str(BASE_DIR),
            providers=["CPUExecutionProvider"],
        )
        analyzer.prepare(ctx_id=-1, det_size=(640, 640))
    except Exception as exc:
        log.info("Pre-render face quality gate unavailable in this job: %s", exc)
        analyzer = None
    _REEL_FACE_ANALYZER_CACHE = analyzer
    return analyzer


def _source_reel_quality_gate(source: Path | str) -> dict[str, Any] | None:
    """Run the shared pre-render face quality gate on a local video or URL.

    Rejects source Reels with extreme head yaw > 32 degrees, tiny distant
    faces < 110 px wide, heavy motion blur or hand/hair face occlusion before
    any face-swap/GFPGAN rendering begins.  Returns ``None`` when vision
    dependencies are not installed in the current job.
    """
    analyzer = _load_reel_face_analyzer()
    if analyzer is None:
        return None
    occlusion_fn = None
    temporary_key = None
    if not os.environ.get("REEL_API_KEY", "").strip():
        temporary_key = os.environ.get("SWAP_API_KEY", "").strip() or "quality-gate"
        os.environ["REEL_API_KEY"] = temporary_key
    try:
        import server as swap_server
        occlusion_fn = swap_server._source_face_occlusion_ratio
    except Exception:
        occlusion_fn = None
    finally:
        if temporary_key is not None:
            os.environ.pop("REEL_API_KEY", None)
    try:
        return discover.assess_video_quality(
            source, analyzer,
            sample_count=discover.QUALITY_SAMPLE_FRAMES,
            occlusion_fn=occlusion_fn,
        )
    except Exception as exc:
        log.warning("Source Reel face quality gate could not run (%s); deferring to worker gate.", exc)
        return None


def _parse_reference_urls(raw: str | None = None) -> list[str]:
    """Parse comma/newline separated extra reference image URLs."""
    text = os.getenv("FACE_REFERENCE_URLS", "") if raw is None else raw
    urls: list[str] = []
    for value in re.split(r"[\s,;]+", str(text or "")):
        value = value.strip()
        if not value:
            continue
        try:
            validate_https(value, "FACE_REFERENCE_URLS")
        except PipelineError:
            log.warning("Ignoring non-HTTPS reference image URL: %s", value)
            continue
        if value not in urls:
            urls.append(value)
    return urls


def _prepare_reference_images(primary_path: Path | None, work_dir: Path, account_id: str = "",
                              assets_dir: Path | None = None,
                              reference_urls: list[str] | str | None = None) -> list[Path]:
    """Collect account-folder and URL-list extra references, skipping bad ones.

    Primary identity image is handled separately; extra angles only enrich the
    averaged InsightFace embedding and never fail the render.
    """
    references = _discover_local_reference_images(primary_path, account_id, assets_dir)
    raw_urls = ",".join(reference_urls) if isinstance(reference_urls, (list, tuple)) else reference_urls
    urls = _parse_reference_urls(raw_urls)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    primary_resolved = None
    if primary_path is not None and Path(primary_path).is_file():
        try:
            primary_resolved = Path(primary_path).resolve()
        except OSError:
            primary_resolved = None
    seen = set()
    for reference in references:
        try:
            seen.add(reference.resolve())
        except OSError:
            seen.add(reference)
    for index, url in enumerate(urls):
        if len(references) >= MAX_REFERENCE_IMAGES:
            break
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix not in REFERENCE_IMAGE_SUFFIXES:
            suffix = ".png"
        destination = work_dir / f"identity-reference-{index}{suffix}"
        try:
            downloaded = _download_hf_input(url, destination, 30 * 1024**2, "Reference image")
        except Exception as exc:
            log.warning("Skipping reference image %s: %s", url, exc)
            continue
        try:
            resolved = Path(downloaded).resolve()
        except OSError:
            resolved = Path(downloaded)
        if primary_resolved is not None and resolved == primary_resolved:
            continue
        if resolved in seen or not Path(downloaded).is_file():
            continue
        seen.add(resolved)
        references.append(Path(downloaded))
    return references[:MAX_REFERENCE_IMAGES]


def _local_worker_api_base(c: Config) -> str:
    endpoint = urlparse(c.swap_api_url)
    if (endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path) != ("http", "127.0.0.1", 8000, "/swap"):
        raise PipelineError("Local CPU fallback must use http://127.0.0.1:8000/swap.")
    return f"{endpoint.scheme}://{endpoint.netloc}"


def swap_face(video_url: str, face_image_url: str, c: Config | None = None,
              caption: str = "", identity_image_path: Path | None = None,
              hf_token_index: int = 0, hf_token_index_callback: Any = None,
              account_id: str = "", reel_id: str = "",
              reference_image_paths: list[Path] | None = None) -> str:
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
        quality = _source_reel_quality_gate(source_video)
        if quality is not None and not quality.get("accepted", True):
            reason = quality.get("reason")
            message = quality.get("message") or discover.source_rejection_message(reason)
            log.warning("Skipping source Reel before rendering (%s): ratio=%.2f reason=%s",
                        video_url, float(quality.get("accepted_ratio", 0.0)), reason)
            raise PipelineError(message)
        identity_image = identity_image_path or _prepare_identity_image(face_image_url, work_dir)
        if reference_image_paths is None:
            reference_images = _prepare_reference_images(identity_image, work_dir, account_id=account_id)
        else:
            reference_images = []
            seen_reference_paths = set()
            for candidate in reference_image_paths:
                path = Path(candidate)
                if not path.is_file() or not path.stat().st_size:
                    continue
                try:
                    key = path.resolve()
                except OSError:
                    key = path
                if key in seen_reference_paths:
                    continue
                seen_reference_paths.add(key)
                reference_images.append(path)
                if len(reference_images) >= MAX_REFERENCE_IMAGES:
                    break

        def local_cpu_fallback(motion_path: Path, face_path: Path) -> Path:
            with ExitStack() as stack:
                video_file = stack.enter_context(motion_path.open("rb"))
                image_file = stack.enter_context(face_path.open("rb"))
                audio_file = stack.enter_context(source_video.open("rb"))
                files_payload = [
                    ("video_file", (motion_path.name, video_file, "video/mp4")),
                    ("image_file", (face_path.name, image_file,
                                    mimetypes.guess_type(face_path.name)[0] or "application/octet-stream")),
                    ("original_audio_file", (source_video.name, audio_file, "video/mp4")),
                ]
                for reference_path in reference_images:
                    reference_file = stack.enter_context(reference_path.open("rb"))
                    files_payload.append((
                        "reference_files",
                        (reference_path.name, reference_file,
                         mimetypes.guess_type(reference_path.name)[0] or "application/octet-stream"),
                    ))
                response = requests.post(
                    f"{api_base}/swap-files",
                    headers={"Authorization": f"Bearer {c.swap_api_key}"},
                    files=files_payload,
                    data={"caption": caption, "account_id": account_id, "reel_id": reel_id},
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
    c = Config.from_env(live=False)
    expected = tuple(name.casefold() for name in DEFAULT_REEL_USERNAMES)
    actual = tuple(name.casefold() for name in c.reel_usernames)
    if actual != expected:
        raise PipelineError("Dry-run creator allowlist does not match the required eight accounts.")
    if "@" in clean_caption("@creator Test caption"):
        raise PipelineError("Dry-run caption sanitizer left an @mention in the caption.")
    log.info("DRY RUN PASS: exact creator allowlist, Meta Business Discovery only, "
             "and safe caption cleanup; no network calls.")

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
    existing_today = _daily_ist_already_published(history, _claim_account_id())
    if existing_today is not None:
        return str(existing_today.get("instagram_media_id") or "")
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
    posted = _all_history_source_ids(history)
    shared_items = _load_shared_discovery()
    account_id = _claim_account_id()
    excluded_ids = _exclusion_keys(set(posted) | _load_claim_ids())
    candidates = _account_discovery_candidates(
        c, shared_items, excluded_ids, rotation_index
    )
    if not candidates:
        raise PipelineError("No eligible unposted Reel from the eight selected creators.")

    selected: dict[str, Any] | None = None
    quota_error: hf_pipeline.HFSpaceQuotaError | None = None
    swapped_url = ""
    caption = ""
    attempted_ids: set[str] = set()
    attempted_aliases: set[str] = set()
    work_root = BASE_DIR / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="identity-cache-", dir=work_root) as identity_dir:
        identity_image = _prepare_identity_image(c.face_image_url, Path(identity_dir))
        reference_images = _prepare_reference_images(
            identity_image, Path(identity_dir), account_id=account_id)
        if reference_images:
            log.info("Using %d extra identity reference image(s) for embedding averaging.",
                     len(reference_images))
        log.info("Identity image is cached for this run and will be reused across Reel candidates.")
        while candidates and selected is None and quota_error is None:
            for reel in candidates:
                if quota_error is not None:
                    break
                reel_key = str(reel["id"]).casefold()
                if reel_key in attempted_ids:
                    continue
                aliases = _reel_aliases(reel)
                if not _claim_reel(str(reel["id"]), aliases=aliases, owner=account_id):
                    log.info("Reel %s is already claimed by another account; advancing.", reel["id"])
                    excluded_ids.update(aliases)
                    attempted_aliases.update(aliases)
                    continue
                attempted_ids.add(reel_key)
                attempted_aliases.update(aliases)
                caption = clean_caption(reel["caption"])
                log.info("Face-swap candidate %d: Reel %s (%.2f seconds).",
                         len(attempted_ids), reel["id"], reel["duration"])
                try:
                    source_media_url = video_url(reel["raw"]) or reel["url"]
                    swapped_url = swap_face(
                        source_media_url, c.face_image_url, c, caption,
                        identity_image_path=identity_image,
                        hf_token_index=hf_token_index,
                        hf_token_index_callback=persist_hf_token_index,
                        account_id=account_id, reel_id=str(reel["id"]),
                        reference_image_paths=reference_images,
                    )
                except (PipelineError, ValueError, RuntimeError, requests.RequestException) as exc:
                    if isinstance(exc, hf_pipeline.HFSpaceQuotaError):
                        _release_reel_claim(str(reel["id"]), aliases=aliases, owner=account_id)
                        quota_error = exc
                        log.error(
                            "Hugging Face ZeroGPU quota is insufficient; stopping candidate retries: %s",
                            exc,
                        )
                        break
                    excluded_ids.update(aliases)
                    if _is_permanent_content_rejection(exc):
                        _record_swap_skip(history, reel, exc)
                        posted.add(str(reel["id"]))
                        save_history(history, history_path)
                        log.warning("Reel %s permanently failed content quality; trying next candidate: %s",
                                    reel["id"], exc)
                    else:
                        _release_reel_claim(str(reel["id"]), aliases=aliases, owner=account_id)
                        log.warning("Reel %s face-swap had a temporary processing/service failure; "
                                    "not recording it as skipped so it remains eligible next run: %s",
                                    reel["id"], exc)
                    continue
                selected = reel
                break
            if selected is not None or quota_error is not None:
                break
            # Every candidate in this batch was claimed by another account or
            # failed swap. Refresh against the live claim ledger and continue.
            refresh_excluded = (set(posted) | _load_claim_ids()
                                | excluded_ids | attempted_aliases)
            new_candidates = _account_discovery_candidates(
                c, shared_items, refresh_excluded, rotation_index
            )
            candidates = [item for item in new_candidates
                          if str(item["id"]).casefold() not in attempted_ids]
            if not candidates:
                break
    if selected is None:
        if quota_error is not None:
            raise PipelineError(
                f"{quota_error}. No Reel was published. Use an HF_TOKEN with enough ZeroGPU quota "
                "for the motion Space, or configure HF_MOTION_SPACE_ID to a compatible Space."
            ) from quota_error
        raise PipelineError(f"All {len(attempted_ids)} eligible Reel candidates failed face-swap; nothing was published.")
    reel = selected
    next_number = int(history.get("published_count", len(history.get("posted", [])))) + 1
    collab_slot = is_collab_post(next_number - 1)
    caption = build_seo_caption(
        is_collab=collab_slot, seed=caption, post_number=next_number,
        persona=os.getenv("ACCOUNT_PERSONA", ""), account_id=account_id,
        reel_id=str(reel["id"]), history_path=_caption_history_file_for(history_path),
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
                      help="Real Meta Business Discovery + selection + public MP4 reachability; no swap or publishing.")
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

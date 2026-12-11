from __future__ import annotations
import argparse, hashlib, json, logging, os, re, sys, time
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlparse
import requests
from dotenv import load_dotenv
import reel_selection

# GitHub API helper constants
GITHUB_API_BASE = "https://api.github.com"
GITHUB_REPO_OWNER = "pateldev914-sudo"
GITHUB_REPO_NAME = "ai-reel-bot"

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "history.json"
MAX_REEL_SECONDS = 90
DEFAULT_APIFY_ACTOR_ID = "apify~instagram-scraper"
FALLBACK_APIFY_ACTOR_ID = "apify~instagram-scraper"
DEFAULT_REEL_USERNAMES = ("instagram", "creators", "9gag", "pubity", "fashion")
APIFY_TIMEOUT_SECONDS = 60
APIFY_MEMORY_MBYTES = 2048
APIFY_MAX_RESULTS_PER_QUERY = 10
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
    reel_usernames: tuple[str, ...] = DEFAULT_REEL_USERNAMES

    @classmethod
    def from_env(cls, live: bool) -> "Config":
        load_dotenv(BASE_DIR / ".env", override=False)
        provider = (os.getenv("SWAP_PROVIDER") or "local").strip().lower()
        reel_usernames = tuple(
            name.strip().lstrip("@")
            for name in (os.getenv("APIFY_REEL_USERNAMES") or "").split(",")
            if name.strip().lstrip("@")
        ) or DEFAULT_REEL_USERNAMES
        c = cls(
            apify_token=os.getenv("APIFY_TOKEN", "").strip(),
            actor_id=(os.getenv("APIFY_ACTOR_ID") or DEFAULT_APIFY_ACTOR_ID).strip(),
            search_mode=(os.getenv("APIFY_SEARCH_MODE") or "reel").strip().lower(),
            keywords=tuple(x.strip().lstrip("#") for x in (os.getenv("APIFY_KEYWORDS") or "reels,trending,ootd,grwm").split(",") if x.strip()),
            result_limit=int(os.getenv("APIFY_RESULT_LIMIT") or "10"),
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


def _diagnostic_result(response: requests.Response) -> str:
    """Return a diagnostic status with no token, app secret, or response body."""
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        return f"HTTP {response.status_code}, invalid JSON"
    if not isinstance(payload, dict):
        return f"HTTP {response.status_code}, unexpected JSON"
    error = payload.get("error")
    if error:
        if not isinstance(error, dict):
            return f"HTTP {response.status_code}, Meta error"
        kind = str(error.get("type") or "MetaError")
        code = error.get("code")
        return f"HTTP {response.status_code}, {kind}, code={code}"
    if not response.ok:
        return f"HTTP {response.status_code}"
    return "valid"


def _run_facebook_token_diagnostics(token: str, app_id: str, app_secret: str) -> tuple[str, dict[str, Any] | None]:
    """Safely distinguish a bad user token from a bad app credential pair."""
    raw_token = os.getenv("IG_ACCESS_TOKEN", "")
    raw_app_id = os.getenv("IG_APP_ID", "")
    raw_app_secret = os.getenv("IG_APP_SECRET", "")
    token_family = "EAA" if token.upper().startswith("EAA") else "IGAA" if token.upper().startswith("IGAA") else "other"
    app_id_mask = f"{app_id[:4]}…{app_id[-4:]}" if len(app_id) > 8 else "<short-or-empty>"
    log.warning(
        "Safe Meta credential diagnostics: IG_ACCESS_TOKEN length=%d family=%s "
        "raw_boundary_whitespace=%s internal_whitespace=%s non_ascii=%s; "
        "IG_APP_ID length=%d masked=%s numeric=%s raw_boundary_whitespace=%s; "
        "IG_APP_SECRET length=%d raw_boundary_whitespace=%s",
        len(token), token_family,
        bool(raw_token and raw_token != raw_token.strip()),
        any(char.isspace() for char in raw_token),
        not token.isascii(),
        len(app_id), app_id_mask, app_id.isdigit(),
        bool(raw_app_id and raw_app_id != raw_app_id.strip()),
        len(app_secret), bool(raw_app_secret and raw_app_secret != raw_app_secret.strip()),
    )

    user_token_status = "not checked"
    user_data: dict[str, Any] | None = None
    try:
        user_response = requests.get(
            "https://graph.facebook.com/me",
            params={"fields": "id,name", "access_token": token},
            timeout=20,
        )
        user_token_status = _diagnostic_result(user_response)
        if user_response.ok:
            payload = user_response.json()
            if isinstance(payload, dict) and not payload.get("error") and payload.get("id"):
                user_data = payload
                user_token_status = "valid"
            else:
                user_token_status = "HTTP 200, missing account ID"
    except requests.RequestException as exc:
        user_token_status = f"request failed ({type(exc).__name__})"
    except (ValueError, AttributeError):
        user_token_status = "HTTP 200, invalid JSON"

    app_token_status = "skipped (IG_APP_ID must contain only digits)"
    if app_id.isascii() and app_id.isdigit() and app_secret:
        try:
            app_response = requests.get(
                f"https://graph.facebook.com/{app_id}",
                params={"access_token": f"{app_id}|{app_secret}"},
                timeout=20,
            )
            app_token_status = _diagnostic_result(app_response)
            if app_response.ok:
                try:
                    app_data = app_response.json()
                    app_token_status += f", app_id_matches={str(app_data.get('id', '')) == app_id}"
                except (ValueError, AttributeError):
                    pass
        except requests.RequestException as exc:
            app_token_status = f"request failed ({type(exc).__name__})"

    summary = f"diagnostics: user_token_me={user_token_status}; app_access_token={app_token_status}"
    log.warning("Meta Facebook token diagnostic checks: %s", summary)
    return summary, user_data


def _facebook_error_code(response: requests.Response | None) -> int | None:
    if response is None:
        return None
    try:
        error = response.json().get("error", {})
        return int(error.get("code")) if isinstance(error, dict) and error.get("code") is not None else None
    except (ValueError, AttributeError, TypeError):
        return None


def _validate_facebook_token(token: str, app_id: str, app_secret: str) -> dict[str, Any]:
    if not token:
        raise PipelineError("IG_ACCESS_TOKEN is required.")
    if not app_id or not app_secret:
        diagnostic, user_data = _run_facebook_token_diagnostics(token, app_id, app_secret)
        if user_data:
            log.warning("Facebook app credentials are missing; direct /me validated the user token.")
            return {
                "is_valid": True,
                "id": str(user_data.get("id", "")),
                "name": str(user_data.get("name", "")),
                "expires_at": 0,
                "validation_method": "me_fallback",
            }
        raise PipelineError(f"IG_APP_ID/IG_APP_SECRET are missing; {diagnostic}.")
    credentials = (token, app_secret, f"{app_id}|{app_secret}")
    url = f"https://graph.facebook.com/{_graph_version()}/debug_token"
    failure: PipelineError | None = None
    debug_response: requests.Response | None = None
    try:
        response = requests.get(
            url,
            params={"input_token": token, "access_token": f"{app_id}|{app_secret}"},
            timeout=20,
        )
        debug_response = response
    except requests.RequestException as exc:
        failure = PipelineError(f"Meta Facebook token validation request failed ({type(exc).__name__}).")
    else:
        if response.status_code != 200:
            failure = _meta_failure("Meta Facebook token validation", response, credentials)
        else:
            try:
                details = response.json().get("data", {})
            except (ValueError, AttributeError):
                failure = PipelineError("Meta Facebook token validation returned invalid JSON.")
            else:
                if isinstance(details, dict) and details.get("is_valid"):
                    return details
                failure = PipelineError("Instagram/Facebook access token is invalid or expired.")

    diagnostic, user_data = _run_facebook_token_diagnostics(token, app_id, app_secret)
    if _facebook_error_code(debug_response) == 190 and user_data:
        log.warning(
            "debug_token returned code 190, but Facebook /me validated the user token; "
            "continuing without debug_token expiry metadata."
        )
        return {
            "is_valid": True,
            "id": str(user_data.get("id", "")),
            "name": str(user_data.get("name", "")),
            "expires_at": 0,
            "validation_method": "me_fallback",
        }
    raise PipelineError(f"{failure} ({diagnostic}).") from None


def _validate_instagram_login_token(token: str) -> dict[str, Any]:
    """Instagram Login tokens use graph.instagram.com, not Facebook debug_token."""
    try:
        response = requests.get(
            "https://graph.instagram.com/me",
            params={"fields": "id,user_id,username", "access_token": token},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise PipelineError(f"Meta Instagram token validation request failed ({type(exc).__name__}).") from None
    if response.status_code != 200:
        raise _meta_failure("Meta Instagram token validation", response, (token,))
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        raise PipelineError("Meta Instagram token validation returned invalid JSON.") from None
    account: Any = payload
    if isinstance(payload, dict) and "data" in payload:
        account = payload.get("data")
        if isinstance(account, list):
            account = account[0] if account else {}
    if isinstance(account, dict):
        account = {**account, "id": account.get("id") or account.get("user_id")}
    if not isinstance(account, dict) or not account.get("id"):
        raise PipelineError("Meta Instagram token validation returned no account ID.")
    return account


def _detect_and_validate_token(token: str, app_id: str, app_secret: str) -> str:
    """Detect token family; valid EAA tokens can be accepted via Facebook /me fallback."""
    prefix = token.upper()
    if prefix.startswith("IGAA"):
        _validate_instagram_login_token(token)
        return "instagram_login"
    if prefix.startswith("EAA"):
        try:
            _validate_facebook_token(token, app_id, app_secret)
            # A /me fallback still proves this is a usable Facebook user token;
            # retain Facebook mode so the refresh step can attempt fb_exchange_token.
            return "facebook"
        except PipelineError as facebook_error:
            try:
                _validate_instagram_login_token(token)
                return "instagram_login"
            except PipelineError as instagram_error:
                raise PipelineError(
                    f"Facebook token validation failed: {facebook_error}; "
                    f"Instagram Login token validation failed: {instagram_error}"
                ) from None
    raise PipelineError("Unsupported IG_ACCESS_TOKEN prefix; expected EAA... or IGAA....")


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


def refresh_instagram_token_for_actions() -> str:
    """Validate/refresh the token and export it for later steps in this run.

    A refreshed token is persisted only when REPO_PAT is available. The PAT
    must have repository Actions secrets read/write permission.
    """
    token = _normalize_access_token(os.getenv("IG_ACCESS_TOKEN", ""))
    app_id = os.getenv("IG_APP_ID", "").strip()
    app_secret = os.getenv("IG_APP_SECRET", "").strip()
    now = int(datetime.now(timezone.utc).timestamp())
    effective_token = token
    refreshed_lifetime = 0
    family = _detect_and_validate_token(token, app_id, app_secret)
    _write_github_env("IG_TOKEN_MODE", family)
    if family == "facebook":
        details = _validate_facebook_token(token, app_id, app_secret)
        expires_at = int(details.get("expires_at") or 0)
        if expires_at and expires_at <= now:
            raise PipelineError("Facebook access token is expired and cannot be exchanged.")
        fallback_validation = details.get("validation_method") == "me_fallback"
        needs_exchange = fallback_validation or (expires_at and expires_at - now < 15 * 24 * 60 * 60)
        if needs_exchange and app_id and app_secret:
            try:
                candidate_token, refreshed_lifetime = _exchange_facebook_token(token, app_id, app_secret)
                refreshed = _validate_facebook_token(candidate_token, app_id, app_secret)
                refreshed_expiry = int(refreshed.get("expires_at") or 0)
                remaining = refreshed_expiry - now if refreshed_expiry else refreshed_lifetime
                if remaining < 15 * 24 * 60 * 60:
                    raise PipelineError("Meta Facebook exchange did not produce a token with at least 15 days remaining.")
                effective_token = candidate_token
            except PipelineError as exchange_error:
                log.warning(
                    "Optional Facebook token exchange failed; keeping the validated token for this run: %s",
                    exchange_error,
                )
                effective_token = token
        elif fallback_validation:
            log.warning("Facebook app credentials are unavailable; keeping the validated user token for this run.")
    elif family == "instagram_login":
        try:
            effective_token, refreshed_lifetime = _exchange_instagram_login_token(token, app_secret)
        except PipelineError as exchange_error:
            # ig_exchange_token accepts short-lived Instagram Login tokens;
            # already-long-lived tokens instead use the refresh endpoint.
            log.warning("Optional Instagram Login token exchange failed; trying refresh: %s", exchange_error)
            try:
                effective_token, refreshed_lifetime = _refresh_instagram_login_token(token)
            except PipelineError as refresh_error:
                log.warning("Optional Instagram Login refresh failed; keeping the validated token for this run: %s", refresh_error)
                effective_token = token
        if effective_token != token:
            try:
                _validate_instagram_login_token(effective_token)
                if refreshed_lifetime < 15 * 24 * 60 * 60:
                    raise PipelineError("Meta Instagram token response did not provide a 15-day-or-longer lifetime.")
            except PipelineError as refreshed_token_error:
                log.warning("Optional refreshed Instagram token was unusable; keeping the validated token for this run: %s", refreshed_token_error)
                effective_token = token

    if effective_token != token:
        print(f"::add-mask::{effective_token}", flush=True)

        repo_pat = os.getenv("REPO_PAT", "").strip()
        if not repo_pat:
            log.warning("REPO_PAT is not set; refreshed token will be used for this run but not saved to GitHub Secrets.")
        else:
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
                    raise PipelineError(f"GitHub public-key request failed (HTTP {key_response.status_code}).")
                public_key_data = key_response.json()
                public_key = PublicKey(public_key_data["key"].encode("ascii"), encoder=Base64Encoder)
                encrypted = SealedBox(public_key).encrypt(effective_token.encode("utf-8"))
                encrypted_value = Base64Encoder.encode(encrypted).decode("ascii")
                update_response = requests.put(
                    f"{base}/IG_ACCESS_TOKEN",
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
            log.info("GitHub Actions secret IG_ACCESS_TOKEN was updated.")

    print(f"::add-mask::{effective_token}", flush=True)
    _write_github_env("IG_ACCESS_TOKEN", effective_token)
    log.info("Instagram token pre-flight passed; the effective token is available to later workflow steps.")
    return effective_token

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

def _upload_asset_to_release(token: str, release_id: int, video_path: Path) -> str:
    """Upload a video file as a GitHub Release asset and return the download URL."""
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
    return asset.get("browser_download_url", "")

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
        # A post permalink lookup needs post records with media URLs and duration.
        return {"directUrls": direct_urls, "resultsType": "posts", "resultsLimit": len(direct_urls)}
    hashtag = c.keywords[0].lstrip("#")
    limit = min(c.result_limit, APIFY_MAX_RESULTS_PER_QUERY)
    # The Instagram scraper's documented post result type is "posts".
    # Reel eligibility is filtered locally by media, duration, and URL metadata.
    return {"search": hashtag, "searchType": "hashtag", "resultsType": "posts",
            "resultsLimit": limit, "searchLimit": limit, "onlyPostsNewerThan": "3 days"}

def _profile_payloads(c: Config) -> list[dict[str, Any]]:
    return [
        {
            "directUrls": [f"https://www.instagram.com/{username}/reels/"],
            "resultsType": "posts",
            "resultsLimit": APIFY_MAX_RESULTS_PER_QUERY,
        }
        for username in c.reel_usernames
    ]

def _hashtag_payloads(c: Config) -> list[dict[str, Any]]:
    return [
        apify_input(dataclass_replace(c, keywords=(keyword,)))
        for keyword in c.keywords
    ]

def _feed_payloads(c: Config) -> list[dict[str, Any]]:
    """Build primary profile sources or recent hashtag inputs for custom actors."""
    if c.actor_id == DEFAULT_APIFY_ACTOR_ID:
        return _profile_payloads(c)
    return _hashtag_payloads(c)

def _run_apify(
    c: Config,
    payload: dict[str, Any],
    *,
    actor_id: str | None = None,
    timeout_seconds: int = APIFY_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    actor = quote((actor_id or c.actor_id).replace("/", "~"), safe="~")
    url = f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"
    for attempt in range(3):
        try:
            r = requests.post(url, params={
                    "clean": "true",
                    "format": "json",
                    "timeout": timeout_seconds,
                    "memory": APIFY_MEMORY_MBYTES,
                },
                headers={"Authorization": f"Bearer {c.apify_token}"},
                json=payload, timeout=(30, timeout_seconds + 30))
        except requests.Timeout as exc:
            raise PipelineError(f"Apify request timed out after {timeout_seconds} seconds: {exc}")
        except requests.ConnectionError as exc:
            if attempt < 2:
                delay = (5, 15)[attempt]
                log.warning("Apify transport attempt %d/3 failed; retrying in %ds: %s",
                            attempt + 1, delay, exc)
                time.sleep(delay)
                continue
            raise PipelineError(f"Apify request timed out or lost its connection after 3 attempts: {exc}")

        if r.status_code >= 400:
            try:
                error_data = r.json()
                detail = error_data.get("error") or error_data.get("message") or error_data.get("type") or ""
            except (ValueError, AttributeError):
                detail = ""
            transient = r.status_code in {425, 429} or r.status_code >= 500
            if transient and attempt < 2:
                delay = (5, 15)[attempt]
                log.warning("Apify HTTP %d attempt %d/3 failed; retrying in %ds: %s",
                            r.status_code, attempt + 1, delay, detail)
                time.sleep(delay)
                continue
            raise PipelineError(f"Apify HTTP {r.status_code}: {str(detail)[:400] or 'no error detail'}.")

        data = r.json()
        if isinstance(data, dict):
            data = data.get("items") or data.get("data") or []
        if not isinstance(data, list):
            raise PipelineError("Apify response was not a list.")
        return [x for x in data if isinstance(x, dict)]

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

def fetch_trending_reels(c: Config) -> list[dict[str, Any]]:
    if not c.apify_token:
        raise PipelineError("APIFY_TOKEN is required.")
    items: list[dict[str, Any]] = []
    last_apify_error: PipelineError | None = None

    for payload in _feed_payloads(c):
        try:
            results = _run_apify(
                c, payload, actor_id=c.actor_id, timeout_seconds=APIFY_TIMEOUT_SECONDS
            )
        except PipelineError as exc:
            last_apify_error = exc
            source = payload["directUrls"][0] if "directUrls" in payload else payload["search"]
            log.warning("Apify source %s failed; trying the next source: %s", source, exc)
            continue
        if any(_has_eligible_video_metadata(item) for item in results):
            source = payload["directUrls"][0] if "directUrls" in payload else payload["search"]
            log.info("Apify returned %d candidates with an eligible Reel from %s.", len(results), source)
            return results
        items.extend(results)
        source = payload["directUrls"][0] if "directUrls" in payload else payload["search"]
        log.info("Apify returned %d candidates from %s; none were eligible Reels.", len(results), source)

    hashtag_config = dataclass_replace(c, actor_id=FALLBACK_APIFY_ACTOR_ID)
    for payload in _hashtag_payloads(hashtag_config):
        try:
            results = _run_apify(
                c, payload, actor_id=FALLBACK_APIFY_ACTOR_ID,
                timeout_seconds=APIFY_TIMEOUT_SECONDS,
            )
        except PipelineError as exc:
            if _is_transient_apify_error(exc):
                last_apify_error = exc
                log.warning("Apify hashtag fallback failed transiently; trying the next keyword: %s", exc)
                continue
            raise
        if any(_has_eligible_video_metadata(item) for item in results):
            log.info("Apify returned %d candidates with an eligible Reel for hashtag %s.",
                     len(results), payload["search"])
            return results
        items.extend(results)
        log.info("Apify returned %d candidates for hashtag %s; none were eligible Reels.",
                 len(results), payload["search"])
    if not items and last_apify_error is not None:
        raise last_apify_error
    direct_urls = []
    for item in items:
        permalink = first(item, ("url", "permalink", "postUrl"))
        if not permalink:
            continue
        url = str(permalink)
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in {"instagram.com", "www.instagram.com"}:
            continue
        path = parsed.path.rstrip("/").lower()
        if not any(path.startswith(prefix) for prefix in ("/p/", "/reel/", "/reels/", "/tv/")):
            continue
        if url not in direct_urls:
            direct_urls.append(url)
        if len(direct_urls) >= min(c.result_limit, 10):
            break
    if direct_urls:
        details = _run_apify(
            c, apify_input(hashtag_config, direct_urls=direct_urls),
            actor_id=FALLBACK_APIFY_ACTOR_ID, timeout_seconds=APIFY_TIMEOUT_SECONDS,
        )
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
    token_mode = (os.getenv("IG_TOKEN_MODE", "").strip()
                  or ("instagram_login" if c.ig_access_token.strip().upper().startswith("IGAA") else "facebook"))
    host = "graph.instagram.com" if token_mode == "instagram_login" else "graph.facebook.com"
    version = c.graph_version.strip() or GRAPH_VERSION_DEFAULT
    return f"https://{host}/{version}/{path.lstrip('/')}"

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
    # Fixed polling: 10-second interval, max 3 minutes (18 iterations = 180 seconds)
    # This is shorter than the default 75s wait + 525s polling, but combined with
    # the GitHub Release URL being immediately available, the total time is reduced.
    deadline = time.monotonic() + 180  # 3 minutes maximum
    # Initial immediate check
    r = requests.get(graph_url(c, container_id),
        params={"fields": "status_code,status"},
        headers={"Authorization": f"Bearer {c.ig_access_token}"},
        timeout=HTTP_TIMEOUT)
    if r.status_code >= 400:
        detail = response_detail(r).replace(c.ig_access_token, "<redacted>")
        raise PipelineError(f"Instagram status HTTP {r.status_code}: {detail}")
    data = r.json()
    status = str(data.get("status_code") or data.get("status") or "").upper()
    # Check immediately
    if status in {"FINISHED", "PUBLISHED"}:
        return
    if status in {"ERROR", "EXPIRED"}:
        raise PipelineError(f"Instagram container not publishable: {data}")
    # Then poll every 10 seconds
    while time.monotonic() < deadline:
        time.sleep(10)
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
    raise PipelineError(f"Instagram container not ready after 3 minutes: checked every 10s")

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

def _upload_video_to_github_release(token: str, video_path: Path) -> str:
    """Upload a processed video to a GitHub Release and return the public download URL."""
    # Create/get a release for reel uploads
    release = _create_or_get_release(token)
    release_id = release["id"]
    # Upload the video file
    browser_url = _upload_asset_to_release(token, release_id, video_path)
    if not browser_url:
        raise PipelineError("Failed to get video download URL from GitHub Release")
    return browser_url

def _validate_instagram_token_at_start(c: Config) -> None:
    """Pre-flight check: validate Instagram token before any processing.

    This fails fast (within 5 seconds) if the token is expired or invalid,
    preventing wasted time on Apify/face-swap processing with a bad token.
    """
    token = c.ig_access_token.strip()
    app_id = os.getenv("IG_APP_ID", "").strip()
    app_secret = os.getenv("IG_APP_SECRET", "").strip()
    user_id = c.ig_user_id.strip()

    if not token or not user_id:
        credentials = {
            "IG_ACCESS_TOKEN": token,
            "IG_USER_ID": user_id,
        }
        missing = [name for name, value in credentials.items() if not value]
        raise PipelineError(f"Missing required Instagram credentials: {', '.join(missing)}")

    family = _detect_and_validate_token(token, app_id, app_secret)
    os.environ["IG_TOKEN_MODE"] = family
    if family == "instagram_login":
        account = _validate_instagram_login_token(token)
        if str(account.get("id")) != user_id:
            raise PipelineError("IG_USER_ID does not match the Instagram Login token account ID.")
    else:
        details = _validate_facebook_token(token, app_id, app_secret)
        expires_at = int(details.get("expires_at") or 0)
        if expires_at and expires_at <= int(datetime.now(timezone.utc).timestamp()):
            raise PipelineError("Facebook access token is expired.")

def run_pipeline(c: Config, history_path: Path = HISTORY_PATH) -> str:
    # Pre-flight: validate Instagram token before any processing (fails fast if expired)
    _validate_instagram_token_at_start(c)

    history = load_history(history_path)
    posted = {str(x["source_id"]) for x in history["posted"]
        if isinstance(x, dict) and x.get("source_id")}
    reel = choose_reel(fetch_trending_reels(c), posted)
    log.info("Selected reel %s (%.2f seconds).", reel["id"], reel["duration"])

    # Step 1: Face-swap processing (produces static/output.mp4)
    swapped_url = swap_face(reel["url"], c.face_image_url, c, reel["caption"])
    log.info("Face-swap completed. Output file: static/output.mp4")

    # Step 2: Upload processed video to GitHub Release (removes tunnel dependency)
    video_path = Path("static/output.mp4")
    github_token = os.getenv("GITHUB_TOKEN", "")
    if not github_token:
        raise PipelineError("GITHUB_TOKEN environment variable not set")
    try:
        public_video_url = _upload_video_to_github_release(github_token, video_path)
        log.info("✅ Video uploaded to GitHub Release: %s", public_video_url)
    except PipelineError as e:
        log.error("❌ Failed to upload video to GitHub Release: %s", e)
        # Fallback: try using the swapped_url directly (may work if tunnel was running)
        public_video_url = swapped_url
        log.warning("Using fallback swapped_url: %s", public_video_url)

    # Step 3: Create Instagram container using the (GitHub Release or fallback) video URL
    container_id = create_ig_reel_container(c, public_video_url, reel["caption"])
    log.info("Instagram container created.")

    # Step 4: Wait for Instagram container to be ready (fixed polling: 10s interval, max 3 min)
    log.info("Waiting for Instagram container to be processable (max 3 minutes)...")
    wait_for_ig_container(c, container_id)

    # Step 5: Publish the Instagram reel
    post_id = publish_ig_reel(c, container_id)
    log.info("Instagram publish successful.")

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
    mode.add_argument("--refresh-instagram-token", action="store_true",
                      help="Validate/refresh Meta token and export it for later GitHub Actions steps.")
    args = parser.parse_args()
    try:
        if args.dry_run:
            Config.from_env(live=False)
            dry_run()
        elif args.selection_only:
            selection_only()
        elif args.refresh_instagram_token:
            refresh_instagram_token_for_actions()
        else:
            run_pipeline(Config.from_env(live=True))
        return 0
    except (PipelineError, requests.RequestException, ValueError, json.JSONDecodeError) as e:
        log.error("%s", e)
        return 1

if __name__ == "__main__":
    sys.exit(main())

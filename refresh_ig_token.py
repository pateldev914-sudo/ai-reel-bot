"""Daily proactive Instagram token renewal.

Checks ``IG_ACCESS_TOKEN`` expiry through Meta's ``/debug_token`` endpoint
(falling back to stored token-age metadata), logs days/hours remaining on every
run, and when 48 hours or less remain exchanges it with
``grant_type=fb_exchange_token`` for a new 60-day token and immediately updates
the GitHub Actions ``IG_ACCESS_TOKEN`` secret via ``REPO_PAT``.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency-free local fallback
    def load_dotenv(*args, **kwargs):
        return False

import main

TOKEN_REFRESH_THRESHOLD_HOURS = 48
TOKEN_REFRESH_THRESHOLD_SECONDS = TOKEN_REFRESH_THRESHOLD_HOURS * 60 * 60
TARGET_SECRET_NAME = "IG_ACCESS_TOKEN"
log = logging.getLogger("refresh_ig_token")


def _temporary_github_env() -> Path | None:
    """Allow local runs outside GitHub Actions without a pre-set GITHUB_ENV."""
    if os.getenv("GITHUB_ENV", "").strip():
        return None
    handle, raw_path = tempfile.mkstemp(prefix="refresh-ig-token-env-", suffix=".txt")
    os.close(handle)
    path = Path(raw_path)
    os.environ["GITHUB_ENV"] = str(path)
    return path


def run(account_id: str | None = None) -> str:
    """Inspect token expiry and renew inside the 48-hour window."""
    load_dotenv(ROOT / ".env", override=False)
    account_id = account_id or os.getenv("ACCOUNT_ID", "account_1")
    os.environ["ACCOUNT_ID"] = account_id
    if not os.getenv(TARGET_SECRET_NAME, "").strip():
        raise main.PipelineError(f"{TARGET_SECRET_NAME} is required for daily token renewal.")
    temp_env = _temporary_github_env()
    try:
        return main.refresh_instagram_token_for_actions(account_id)
    finally:
        if temp_env is not None:
            temp_env.unlink(missing_ok=True)
            os.environ.pop("GITHUB_ENV", None)


def main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account-id", default=None,
                        help="Account configuration to inspect (defaults to ACCOUNT_ID or account_1).")
    args = parser.parse_args(argv)
    try:
        run(args.account_id)
    except (main.PipelineError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())

"""Dependency-free account matrix configuration shared with GitHub Actions."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "accounts.json"
ACCOUNT_IDS = tuple(f"account_{number}" for number in range(1, 11))
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
# India has a single fixed UTC+05:30 offset with no daylight saving.
IST = timezone(timedelta(hours=5, minutes=30))
IST_SLOTS = ("morning", "evening")
# Posts before 16:00 IST belong to the morning window; posts from 16:00 IST
# onward belong to the evening window. This matches the two daily publishing
# windows (around 08:30 IST and 20:30 IST) without sharing a slot ledger.
IST_EVENING_CUTOFF_HOUR = 16


def _parse_ist_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(IST)


def ist_date_for_datetime(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(IST).date().isoformat()


def ist_slot_for_datetime(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return "evening" if value.astimezone(IST).hour >= IST_EVENING_CUTOFF_HOUR else "morning"


def posted_row_in_ist_slot(history: dict[str, Any], slot: str,
                           now: datetime | None = None) -> dict[str, Any] | None:
    """Return today's IST-window post from a history ledger, if one exists."""
    slot = (slot or "").strip().lower()
    if slot not in IST_SLOTS or not isinstance(history, dict):
        return None
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    today = now.astimezone(IST).date()
    posted_rows = history.get("posted", [])
    if not isinstance(posted_rows, list):
        return None
    for row in reversed(posted_rows):
        if not isinstance(row, dict):
            continue
        posted_at = _parse_ist_datetime(row.get("posted_at"))
        if posted_at is None or posted_at.date() != today:
            continue
        if ist_slot_for_datetime(posted_at) == slot:
            return row
    return None


def history_posted_in_ist_slot(path: Path, slot: str, now: datetime | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        history = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    return posted_row_in_ist_slot(history, slot, now) is not None


def load_accounts(path: Path = CONFIG_PATH) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read accounts.json: {exc}") from exc
    if not isinstance(data, dict) or tuple(data) != ACCOUNT_IDS:
        raise ValueError("accounts.json must define account_1 through account_10 in order.")
    required = {
        "enabled", "ig_user_id_env", "ig_access_token_env", "face_image_url_env",
        "history_file", "queue_tag", "stagger_seconds", "creators",
    }
    optional = {'face_image_url_default', 'face_reference_dir', 'face_reference_urls'}
    for account_id, config in data.items():
        if not isinstance(config, dict) or not required <= set(config) or set(config) - required - optional:
            raise ValueError(f"{account_id} has an invalid configuration schema.")
        if 'face_image_url_default' in config and not str(config['face_image_url_default']).startswith('https://'):
            raise ValueError(f"{account_id}.face_image_url_default must be HTTPS.")
        if 'face_reference_dir' in config:
            reference_dir = config['face_reference_dir']
            if not isinstance(reference_dir, str) or not reference_dir.strip() or Path(reference_dir).is_absolute() or '..' in Path(reference_dir).parts:
                raise ValueError(f"{account_id}.face_reference_dir must be a relative folder path.")
        if 'face_reference_urls' in config:
            reference_urls = config['face_reference_urls']
            if not isinstance(reference_urls, list) or not all(isinstance(url, str) and url.startswith('https://') for url in reference_urls):
                raise ValueError(f"{account_id}.face_reference_urls must be a list of HTTPS URLs.")
        if not isinstance(config["enabled"], bool):
            raise ValueError(f"{account_id}.enabled must be boolean.")
        if not isinstance(config["stagger_seconds"], int) or config["stagger_seconds"] < 0:
            raise ValueError(f"{account_id}.stagger_seconds must be a non-negative integer.")
        for key in ("ig_user_id_env", "ig_access_token_env", "face_image_url_env"):
            if not isinstance(config[key], str) or not ENV_NAME.fullmatch(config[key]):
                raise ValueError(f"{account_id}.{key} must be a valid environment variable name.")
        if not isinstance(config["history_file"], str) or Path(config["history_file"]).name != config["history_file"]:
            raise ValueError(f"{account_id}.history_file must be a root-level filename.")
        if not isinstance(config["queue_tag"], str) or not re.fullmatch(r"[A-Za-z0-9._-]+", config["queue_tag"]):
            raise ValueError(f"{account_id}.queue_tag contains unsupported characters.")
        if not isinstance(config["creators"], list) or len(config["creators"]) != 8 or not all(isinstance(x, str) and x for x in config["creators"]):
            raise ValueError(f"{account_id}.creators must contain exactly eight usernames.")
    if not data["account_1"]["enabled"] or data["account_1"]["history_file"] != "history.json" or data["account_1"]["queue_tag"] != "ready-queue":
        raise ValueError("account_1 must remain enabled and backward-compatible with history.json/ready-queue.")
    return data


def resolve_account(account_id: str | None = None, accounts: dict[str, dict[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    account_id = (account_id or "account_1").strip()
    accounts = accounts or load_accounts()
    if account_id not in accounts:
        raise ValueError(f"Unknown account_id: {account_id}")
    return account_id, accounts[account_id]


def resolve_target_accounts(selector: str, accounts: dict[str, dict[str, Any]] | None = None, *,
                            ist_slot: str = "", now: datetime | None = None,
                            root: Path = ROOT) -> list[str]:
    accounts = accounts or load_accounts()
    selector = (selector or "account_1").strip()
    if selector == "all":
        targets = [account_id for account_id in ACCOUNT_IDS if accounts[account_id]["enabled"]]
    else:
        account_id, config = resolve_account(selector, accounts)
        targets = [account_id] if config["enabled"] else []
    slot = (ist_slot or "").strip().lower()
    if not slot:
        return targets
    if slot not in IST_SLOTS:
        raise ValueError(f"Unknown IST window: {ist_slot}")
    # Scheduled catch-up windows only target accounts that have not published
    # in this IST window today. Accounts already posted stay out of the matrix,
    # so a late/retried window can never double-post them.
    return [
        account_id for account_id in targets
        if not history_posted_in_ist_slot(root / accounts[account_id]["history_file"], slot, now)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve enabled account IDs for an Actions matrix.")
    parser.add_argument("--resolve", metavar="ACCOUNT_ID", required=True)
    parser.add_argument("--ist-slot", default="", choices=("",) + IST_SLOTS,
                        help="Only include accounts without a post in this IST window today.")
    args = parser.parse_args()
    targets = resolve_target_accounts(args.resolve, ist_slot=args.ist_slot)
    print("account_matrix=" + json.dumps({"account_id": targets}, separators=(",", ":")))
    print("account_count=" + str(len(targets)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

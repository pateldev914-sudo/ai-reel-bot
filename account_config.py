"""Dependency-free account matrix configuration shared with GitHub Actions."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "accounts.json"
ACCOUNT_IDS = tuple(f"account_{number}" for number in range(1, 11))
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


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
    for account_id, config in data.items():
        if not isinstance(config, dict) or not required <= set(config) or set(config) - required - {'face_image_url_default'}:
            raise ValueError(f"{account_id} has an invalid configuration schema.")
        if 'face_image_url_default' in config and not str(config['face_image_url_default']).startswith('https://'):
            raise ValueError(f"{account_id}.face_image_url_default must be HTTPS.")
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


def resolve_target_accounts(selector: str, accounts: dict[str, dict[str, Any]] | None = None) -> list[str]:
    accounts = accounts or load_accounts()
    selector = (selector or "account_1").strip()
    if selector == "all":
        return [account_id for account_id in ACCOUNT_IDS if accounts[account_id]["enabled"]]
    account_id, config = resolve_account(selector, accounts)
    return [account_id] if config["enabled"] else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve enabled account IDs for an Actions matrix.")
    parser.add_argument("--resolve", metavar="ACCOUNT_ID", required=True)
    args = parser.parse_args()
    targets = resolve_target_accounts(args.resolve)
    print("account_matrix=" + json.dumps({"account_id": targets}, separators=(",", ":")))
    print("account_count=" + str(len(targets)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

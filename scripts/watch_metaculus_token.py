"""Zero-leak clipboard watcher for importing & verifying METACULUS_TOKEN, then launching GitHub Actions.

SECURITY:
- Never prints, logs, or exposes any character of any token or key.
- Ignores initial clipboard content and existing GEMINI_API_KEY via SHA-256 hash comparison.
- Clears macOS clipboard immediately upon capturing a valid Metaculus token.
- Refuses to launch using a personal human account token (is_bot == False).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values, set_key

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
GH_BIN = "/opt/homebrew/bin/gh"
REPO = "lb790129-600/metaculus-forecast-bot"
WORKFLOW_FILE = "forecast_bot.yml"
TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9._-]{20,80}$")
TIMEOUT_SECONDS = 180


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_clipboard() -> str:
    res = subprocess.run(["/usr/bin/pbpaste"], capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def _clear_clipboard() -> None:
    subprocess.run(["/usr/bin/pbcopy"], input="", text=True, check=False)


def _notify(title: str, message: str) -> None:
    script = f'display notification "{message}" with title "{title}"'
    subprocess.run(
        ["/usr/bin/osascript", "-e", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _save_env(token: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.touch(mode=0o600)
    set_key(str(ENV_PATH), "METACULUS_TOKEN", token, quote_mode="never")
    os.chmod(ENV_PATH, 0o600)


def _upload_gh_secret(token: str) -> bool:
    res = subprocess.run(
        [GH_BIN, "secret", "set", "METACULUS_TOKEN", "-R", REPO],
        input=token,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


def _trigger_workflow() -> bool:
    subprocess.run(
        [GH_BIN, "workflow", "enable", WORKFLOW_FILE, "-R", REPO],
        capture_output=True,
        text=True,
        check=False,
    )
    res = subprocess.run(
        [GH_BIN, "workflow", "run", WORKFLOW_FILE, "-R", REPO],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def _verify_metaculus_token(token: str) -> tuple[int, dict[str, Any]]:
    headers = {
        "Authorization": f"Token {token}",
        "Accept": "application/json",
        "User-Agent": "money-engine-metaculus-bot/1.0",
    }
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        for endpoint in (
            "https://www.metaculus.com/api/users/me/",
            "https://www.metaculus.com/api2/users/me/",
        ):
            try:
                resp = client.get(endpoint, headers=headers)
            except httpx.HTTPError:
                return 0, {}
            if resp.status_code == 404:
                continue
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    return 200, data if isinstance(data, dict) else {}
                except ValueError:
                    return 200, {}
            return resp.status_code, {}
    return 404, {}


def _is_candidate_token(text: str) -> bool:
    if not TOKEN_PATTERN.fullmatch(text):
        return False
    lower = text.lower()
    return not lower.startswith("http") and not lower.startswith("www.")


def main() -> int:
    ignored_hashes: set[str] = set()

    initial = _read_clipboard()
    if initial:
        ignored_hashes.add(_sha256(initial))

    existing_env = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    gemini_key = str(existing_env.get("GEMINI_API_KEY") or "").strip()
    if gemini_key:
        ignored_hashes.add(_sha256(gemini_key))

    deadline = time.time() + TIMEOUT_SECONDS
    while time.time() < deadline:
        text = _read_clipboard()
        if not text or not _is_candidate_token(text):
            time.sleep(1.0)
            continue

        h = _sha256(text)
        if h in ignored_hashes:
            time.sleep(1.0)
            continue

        status, user_data = _verify_metaculus_token(text)
        if status == 200:
            _clear_clipboard()
            username = str(user_data.get("username") or "unknown")
            raw_is_bot = user_data.get("is_bot")
            if raw_is_bot is False:
                print("TOKEN_VALID=True", flush=True)
                print("IS_BOT=False", flush=True)
                print(f"BOT_USERNAME={username}", flush=True)
                _notify("提示", "检测到个人账号令牌，请在「我的预测机器人」里复制机器人的令牌")
                return 2

            if raw_is_bot is None and username == "luban790129":
                print("TOKEN_VALID=True", flush=True)
                print("IS_BOT=False", flush=True)
                print(f"BOT_USERNAME={username}", flush=True)
                _notify("提示", "检测到个人账号令牌，请在「我的预测机器人」里复制机器人的令牌")
                return 2

            _save_env(text)
            gh_ok = _upload_gh_secret(text)
            wf_ok = _trigger_workflow() if gh_ok else False
            print("METACULUS_IMPORTED=True", flush=True)
            print("TOKEN_VALID=True", flush=True)
            print(f"IS_BOT={bool(raw_is_bot) if raw_is_bot is not None else True}", flush=True)
            print(f"BOT_USERNAME={username}", flush=True)
            print(f"GH_SECRET_SET={gh_ok}", flush=True)
            print(f"WORKFLOW_TRIGGERED={wf_ok}", flush=True)
            _notify("上线成功", "Metaculus 机器人密钥已导入，云端预测已启动！")
            return 0

        if status in (401, 403):
            # Ignore non-Metaculus text without disturbing clipboard
            ignored_hashes.add(h)
        elif status == 0:
            # Transient network glitch: retry later without blacklisting
            time.sleep(2.0)
            continue
        else:
            print(f"METACULUS_VERIFY_UNEXPECTED_STATUS={status}", flush=True)
            ignored_hashes.add(h)

        time.sleep(1.0)

    print("METACULUS_IMPORTED=False (timeout)", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""Zero-leak clipboard watcher for importing a cross-vendor 3rd-brain key (OpenRouter or Groq).

Supports:
- OpenRouter keys (`sk-or-...`) -> saved & uploaded as OPENROUTER_API_KEY (default model: `openrouter/free`)
- Groq keys (`gsk_...`) -> saved & uploaded as GROQ_API_KEY (default model: `openai/gpt-oss-120b`)

SECURITY:
- Never prints, logs, or exposes any character of any key.
- Clears macOS clipboard immediately upon capture.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from dotenv import set_key

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
GH_BIN = "/opt/homebrew/bin/gh"
REPO = "lb790129-600/metaculus-forecast-bot"
TIMEOUT_SECONDS = 180

OR_PATTERN = re.compile(r"^sk-or-[A-Za-z0-9._-]{20,160}$")
GROQ_PATTERN = re.compile(r"^gsk_[A-Za-z0-9._-]{20,160}$")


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


def _save_env(env_name: str, key: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.touch(mode=0o600)
    set_key(str(ENV_PATH), env_name, key, quote_mode="never")
    os.chmod(ENV_PATH, 0o600)


def _upload_gh_secret(env_name: str, key: str) -> bool:
    res = subprocess.run(
        [GH_BIN, "secret", "set", env_name, "-R", REPO],
        input=key,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


def main() -> int:
    deadline = time.time() + TIMEOUT_SECONDS
    env_name: str | None = None
    captured: str | None = None

    while time.time() < deadline:
        text = _read_clipboard()
        if OR_PATTERN.fullmatch(text):
            env_name, captured = "OPENROUTER_API_KEY", text
            _clear_clipboard()
            break
        if GROQ_PATTERN.fullmatch(text):
            env_name, captured = "GROQ_API_KEY", text
            _clear_clipboard()
            break
        time.sleep(1.0)

    if not captured or not env_name:
        print("THIRD_BRAIN_IMPORTED=False (timeout)", flush=True)
        return 1

    _save_env(env_name, captured)
    gh_ok = _upload_gh_secret(env_name, captured)
    print("THIRD_BRAIN_IMPORTED=True", flush=True)
    print(f"THIRD_BRAIN_SECRET={env_name}", flush=True)
    print(f"GH_SECRET_SET={gh_ok}", flush=True)
    if gh_ok:
        _notify("第三大脑已上线", f"{env_name} 已加密上传到 GitHub Secrets！")
    return 0


if __name__ == "__main__":
    sys.exit(main())

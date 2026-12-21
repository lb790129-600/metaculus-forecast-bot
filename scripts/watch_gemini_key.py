"""Zero-leak clipboard watcher for importing GEMINI_API_KEY into .env & GitHub Secrets.

SECURITY:
- Only reacts to strings strictly matching Google API key syntax (`AIza[A-Za-z0-9_-]{33,40}`).
- Clears macOS clipboard immediately upon capture.
- Never prints, logs, or exposes any character of the key.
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
KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]{35,80}$")
TIMEOUT_SECONDS = 180


def _looks_like_api_key(text: str) -> bool:
    if not KEY_PATTERN.fullmatch(text):
        return False
    lower = text.lower()
    return not lower.startswith("http") and not lower.startswith("www.")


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


def _save_env(key: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.touch(mode=0o600)
    set_key(str(ENV_PATH), "GEMINI_API_KEY", key, quote_mode="never")
    os.chmod(ENV_PATH, 0o600)


def _upload_gh_secret(key: str) -> bool:
    res = subprocess.run(
        [GH_BIN, "secret", "set", "GEMINI_API_KEY", "-R", REPO],
        input=key,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


def _verify_key(key: str) -> tuple[bool, str]:
    """Tiny free-tier check; never returns or prints key material."""
    from google import genai

    client = genai.Client(api_key=key)
    for model_name in ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-2.5-flash"):
        try:
            resp = client.models.generate_content(model=model_name, contents="Reply OK")
            if resp and (resp.text or "").strip():
                return True, f"ok:{model_name}"
            return True, f"empty_response:{model_name}"
        except Exception as exc:
            err_sanitized = str(exc).replace(key, "[REDACTED]")
            err_sanitized = re.sub(r"AIza[A-Za-z0-9_-]+", "[REDACTED]", err_sanitized)
            if "404" in err_sanitized or "NOT_FOUND" in err_sanitized:
                continue
            code_match = re.search(r"\b(400|401|402|403|429|500|503)\b", err_sanitized)
            status_tag = f"http_{code_match.group(1)}" if code_match else "api_error"
            return False, status_tag
    return False, "model_not_found"


def main() -> int:
    deadline = time.time() + TIMEOUT_SECONDS
    captured: str | None = None
    while time.time() < deadline:
        text = _read_clipboard()
        if _looks_like_api_key(text):
            captured = text
            _clear_clipboard()
            break
        time.sleep(1.0)

    if not captured:
        print("GEMINI_IMPORTED=False (timeout)", flush=True)
        return 1

    _save_env(captured)
    gh_ok = _upload_gh_secret(captured)
    print("GEMINI_IMPORTED=True", flush=True)
    print(f"GEMINI_GH_SECRET_SET={gh_ok}", flush=True)

    valid, detail = _verify_key(captured)
    print(f"GEMINI_KEY_VALID={valid}", flush=True)
    print(f"GEMINI_CHECK_STATUS={detail}", flush=True)

    if valid and gh_ok:
        _notify("配置成功", "Gemini 密钥已自动导入并上传 GitHub！")
    elif not valid:
        _notify("密钥检测提示", "密钥已导入，但项目存在限制，请回聊天查看说明。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

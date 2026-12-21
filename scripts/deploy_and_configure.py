"""Automated repo push, 1-click clipboard secret importer, and GitHub Actions launcher.

SECURITY GUARANTEE:
- Never prints, logs, or commits any API key or token value.
- Clears macOS clipboard immediately after importing each secret.
- Atomic .env updates preserve chmod 600 permissions.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, set_key

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
GH_BIN = "/opt/homebrew/bin/gh"
GIT_BIN = "/usr/bin/git"


def _run(
    args: list[str],
    *,
    cwd: Path | None = None,
    input_text: str | None = None,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        input=input_text,
        text=True,
        capture_output=capture,
        check=check,
    )


def _clipboard_read() -> str:
    res = _run(["/usr/bin/pbpaste"], check=False)
    return res.stdout if res.returncode == 0 else ""


def _clipboard_clear() -> None:
    _run(["/usr/bin/pbcopy"], input_text="", check=False)


def _sha256(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def _looks_like_secret(val: str, min_len: int) -> bool:
    if not val or len(val) < min_len:
        return False
    if any(ch.isspace() for ch in val):
        return False
    lower = val.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        return False
    return True


def _select_repo(preferred_owner: str = "lb790129-600") -> tuple[str, str, bool, str]:
    """Return (login, nameWithOwner, url, isPrivate) -> (login, name_with_owner, is_private, url)."""
    me_res = _run([GH_BIN, "api", "user", "--jq", ".login"])
    auth_login = me_res.stdout.strip()
    if not auth_login:
        raise RuntimeError("Could not determine authenticated GitHub login")

    def _list_for(owner: str) -> list[dict[str, Any]]:
        res = _run(
            [
                GH_BIN,
                "repo",
                "list",
                owner,
                "--limit",
                "20",
                "--json",
                "name,nameWithOwner,url,isPrivate,updatedAt",
            ],
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        try:
            data = json.loads(res.stdout)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    repos = _list_for(preferred_owner)
    if not repos and auth_login.lower() != preferred_owner.lower():
        repos = _list_for(auth_login)

    keywords = ("metaculus", "forecast", "bot", "money")
    chosen: dict[str, Any] | None = None
    for r in repos:
        name = str(r.get("name") or "").lower()
        if any(kw in name for kw in keywords):
            chosen = r
            break

    if chosen is None and len(repos) == 1:
        chosen = repos[0]

    if chosen is None and repos:
        # Pick most recently updated repo
        repos_sorted = sorted(repos, key=lambda x: str(x.get("updatedAt") or ""), reverse=True)
        chosen = repos_sorted[0]

    if chosen is None:
        # Create a clean public repo under the authenticated user
        target_name = f"{auth_login}/metaculus-forecast-bot"
        print(f"[INFO] No existing repo found; creating {target_name} (public)...", flush=True)
        _run([GH_BIN, "repo", "create", target_name, "--public", "--description", "Autonomous Metaculus AI forecasting bot & bounty scanner"])
        info_res = _run([GH_BIN, "repo", "view", target_name, "--json", "name,nameWithOwner,url,isPrivate"])
        chosen = json.loads(info_res.stdout)

    return (
        auth_login,
        str(chosen["nameWithOwner"]),
        bool(chosen.get("isPrivate", False)),
        str(chosen["url"]),
    )


def _commit_and_push(auth_login: str, name_with_owner: str, repo_url: str, is_private: bool) -> None:
    _run([GIT_BIN, "config", "user.name", auth_login], cwd=ROOT_DIR)
    _run([GIT_BIN, "config", "user.email", f"{auth_login}@users.noreply.github.com"], cwd=ROOT_DIR)

    # Hard safety check: verify .env is ignored and never staged/untracked as a file
    status_res = _run([GIT_BIN, "status", "--porcelain"], cwd=ROOT_DIR)
    for line in status_res.stdout.splitlines():
        path_part = line[3:].strip()
        if path_part == ".env" or path_part.endswith("/.env"):
            raise RuntimeError("SECURITY ABORT: .env is not properly ignored by git!")

    if status_res.stdout.strip():
        _run([GIT_BIN, "add", "-A"], cwd=ROOT_DIR)
        # Verify again after staging
        cached = _run([GIT_BIN, "diff", "--cached", "--name-only"], cwd=ROOT_DIR)
        for staged in cached.stdout.splitlines():
            if staged.strip() == ".env" or staged.strip().endswith("/.env"):
                raise RuntimeError("SECURITY ABORT: .env appeared in staged files!")
        _run(
            [GIT_BIN, "commit", "-m", "Initial commit: autonomous Metaculus forecast bot & bounty scanner"],
            cwd=ROOT_DIR,
            check=False,
        )

    remote_url = f"https://github.com/{name_with_owner}.git"
    remotes = _run([GIT_BIN, "remote"], cwd=ROOT_DIR).stdout.splitlines()
    if "origin" in remotes:
        _run([GIT_BIN, "remote", "set-url", "origin", remote_url], cwd=ROOT_DIR)
    else:
        _run([GIT_BIN, "remote", "add", "origin", remote_url], cwd=ROOT_DIR)

    # Ensure branch is named main
    _run([GIT_BIN, "branch", "-M", "main"], cwd=ROOT_DIR)

    push_res = _run([GIT_BIN, "push", "-u", "origin", "main"], cwd=ROOT_DIR, check=False)
    if push_res.returncode != 0:
        # Handle case where remote was initialized with a README/LICENSE on GitHub
        print("[INFO] Remote has initial commit; merging safely before push...", flush=True)
        _run([GIT_BIN, "fetch", "origin", "main"], cwd=ROOT_DIR)
        merge_res = _run(
            [GIT_BIN, "merge", "--allow-unrelated-histories", "--no-edit", "-X", "ours", "origin/main"],
            cwd=ROOT_DIR,
            check=False,
        )
        if merge_res.returncode != 0:
            raise RuntimeError(f"git merge failed: {merge_res.stderr.strip()}")
        _run([GIT_BIN, "push", "-u", "origin", "main"], cwd=ROOT_DIR)

    print(f"REPO_PUSHED={repo_url} (private={is_private})", flush=True)


def prompt_clipboard_secret(
    step_title: str,
    open_url: str,
    instructions: str,
    min_len: int = 20,
) -> str | None:
    """Open URL and let the user copy once -> click native macOS dialog to import."""
    initial_clip = _clipboard_read().strip()
    initial_hash = _sha256(initial_clip)

    _run(["/usr/bin/open", open_url], check=False)

    current_msg = instructions
    for _attempt in range(3):
        escaped_msg = current_msg.replace("\\", "\\\\").replace('"', '\\"')
        escaped_title = step_title.replace("\\", "\\\\").replace('"', '\\"')
        applescript = f"""
use framework "AppKit"
use scripting additions
current application's NSApplication's sharedApplication()'s activateIgnoringOtherApps:true
with timeout of 600 seconds
    set dlgResult to display dialog "{escaped_msg}" buttons {{"稍后再填", "我已复制，一键导入"}} default button "我已复制，一键导入" with title "{escaped_title}"
    return button returned of dlgResult
end timeout
"""
        res = _run(["/usr/bin/osascript", "-e", applescript], check=False)
        if res.returncode != 0:
            return None
        clicked = res.stdout.strip()
        if clicked != "我已复制，一键导入":
            return None

        val = _clipboard_read().strip()
        val_hash = _sha256(val)
        is_new_or_valid_key = _looks_like_secret(val, min_len) and (
            val_hash != initial_hash or len(val) >= min_len
        )
        if is_new_or_valid_key:
            _clipboard_clear()
            return val

        current_msg = (
            "剪贴板里还没有检测到有效的密钥。\n"
            "请先在刚打开的网页上点击【复制 / Copy】按钮，\n"
            "然后再点击【我已复制，一键导入】："
        )

    return None


def _save_env_key(key_name: str, secret_val: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.touch(mode=0o600)
    set_key(str(ENV_PATH), key_name, secret_val, quote_mode="never")
    os.chmod(ENV_PATH, 0o600)


def _upload_gh_secret(name_with_owner: str, key_name: str, secret_val: str) -> None:
    _run([GH_BIN, "secret", "set", key_name, "-R", name_with_owner], input_text=secret_val)


def main() -> int:
    print("[INFO] Detecting target GitHub repository...", flush=True)
    auth_login, name_with_owner, is_private, repo_url = _select_repo("lb790129-600")
    print(f"[INFO] Target repo: {name_with_owner} (auth={auth_login}, private={is_private})", flush=True)

    _commit_and_push(auth_login, name_with_owner, repo_url, is_private)

    existing_env = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    configured: dict[str, bool] = {}

    secret_specs = [
        (
            "GEMINI_API_KEY",
            "第 1/2 步：导入 Gemini 密钥",
            "https://aistudio.google.com/apikey",
            "已为你打开 Google AI Studio 密钥页面。\n\n"
            "1. 在网页点【Create API key】或点击已有密钥旁的复制图标；\n"
            "2. 回到这里点【我已复制，一键导入】。\n\n"
            "导入后会自动加密上传到 GitHub 并清空剪贴板，不会显示在聊天中。",
            25,
        ),
        (
            "METACULUS_TOKEN",
            "第 2/2 步：导入 Metaculus 机器人密钥",
            "https://www.metaculus.com/accounts/settings/",
            "已为你打开 Metaculus 账户设置页面。\n\n"
            "1. 确保登录的是你的 Metaculus 机器人账号，滚到页面底部复制 API Token；\n"
            "2. 回到这里点【我已复制，一键导入】。\n\n"
            "导入后会自动加密上传到 GitHub 并清空剪贴板，不会显示在聊天中。",
            20,
        ),
    ]

    for key_name, title, url, desc, min_len in secret_specs:
        current = str(existing_env.get(key_name) or "").strip()
        if _looks_like_secret(current, min_len):
            _upload_gh_secret(name_with_owner, key_name, current)
            configured[key_name] = True
            print(f"[OK] {key_name} configured=True (from local .env)", flush=True)
            continue

        imported = prompt_clipboard_secret(title, url, desc, min_len=min_len)
        if imported:
            _save_env_key(key_name, imported)
            _upload_gh_secret(name_with_owner, key_name, imported)
            configured[key_name] = True
            print(f"[OK] {key_name} configured=True", flush=True)
        else:
            configured[key_name] = False
            print(f"[SKIP] {key_name} configured=False (skipped by user)", flush=True)

    # List uploaded secret names (safe: no values)
    sec_list = _run([GH_BIN, "secret", "list", "-R", name_with_owner], check=False)
    if sec_list.returncode == 0 and sec_list.stdout.strip():
        print("GH_SECRETS_LIST:", flush=True)
        for line in sec_list.stdout.splitlines():
            print(f"  {line}", flush=True)

    # Enable workflow (ignore error if already enabled or freshly pushed)
    _run([GH_BIN, "workflow", "enable", "forecast_bot.yml", "-R", name_with_owner], check=False)

    if configured.get("GEMINI_API_KEY") and configured.get("METACULUS_TOKEN"):
        trig = _run([GH_BIN, "workflow", "run", "forecast_bot.yml", "-R", name_with_owner], check=False)
        if trig.returncode == 0:
            print("WORKFLOW_TRIGGERED=True", flush=True)
        else:
            print(f"WORKFLOW_TRIGGERED=False ({trig.stderr.strip()})", flush=True)
    else:
        print("WORKFLOW_TRIGGERED=False (missing one or more secrets)", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

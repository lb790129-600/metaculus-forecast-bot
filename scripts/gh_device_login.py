"""One-click GitHub CLI web device login helper for macOS."""

from __future__ import annotations

import re
import subprocess
import sys

GH_BIN = "/opt/homebrew/bin/gh"
CODE_PATTERN = re.compile(r"one-time code[:\s\(]+([A-Z0-9]{4}-[A-Z0-9]{4})", re.IGNORECASE)
URL_PATTERN = re.compile(r"(https://github\.com/(?:login/oauth/authorize\?\S+|login/device\S*))")


def _copy_to_clipboard(text: str) -> None:
    try:
        subprocess.run(["/usr/bin/pbcopy"], input=text, text=True, check=False)
    except OSError:
        pass


def _notify(title: str, message: str) -> None:
    script = f'display notification "{message}" with title "{title}"'
    try:
        subprocess.run(["/usr/bin/osascript", "-e", script], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def main() -> int:
    # Check if already authenticated
    check = subprocess.run([GH_BIN, "auth", "status"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check.returncode == 0:
        print("ALREADY_AUTHENTICATED", flush=True)
        subprocess.run([GH_BIN, "auth", "setup-git"], check=False)
        print("GH_AUTH_SUCCESS", flush=True)
        return 0

    proc = subprocess.Popen(
        [GH_BIN, "auth", "login", "--hostname", "github.com", "--git-protocol", "https", "--web", "--scopes", "repo,workflow"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None

    # Press Enter immediately so gh opens the browser without hanging on stdin
    try:
        proc.stdin.write("\n")
        proc.stdin.flush()
    except OSError:
        pass

    code_announced = False
    url_opened = False
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        if line:
            print(line, flush=True)
        url_match = URL_PATTERN.search(line)
        if url_match and not url_opened:
            auth_url = url_match.group(1)
            try:
                subprocess.run(["/usr/bin/open", auth_url], check=False)
            except OSError:
                pass
            _notify(
                "GitHub 一键授权",
                "已自动打开授权网页，直接点击绿色 Authorize github 即可！",
            )
            print(f"OAUTH_URL={auth_url}", flush=True)
            url_opened = True
        match = CODE_PATTERN.search(line)
        if match and not code_announced:
            device_code = match.group(1).upper()
            _copy_to_clipboard(device_code)
            _notify(
                "GitHub 一键授权",
                "8位授权码已自动复制，请在打开的网页按 Command+V 粘贴并点 Authorize",
            )
            print(f"DEVICE_CODE={device_code}", flush=True)
            code_announced = True

    rc = proc.wait()
    if rc == 0:
        subprocess.run([GH_BIN, "auth", "setup-git"], check=False)
        print("GH_AUTH_SUCCESS", flush=True)
        return 0

    print(f"GH_AUTH_FAILED_CODE={rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

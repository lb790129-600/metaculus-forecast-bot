#!/opt/homebrew/bin/python3.12
"""Zero-token watcher for alwaystrueio/devx-bounties gate-open signals (stdlib only)."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Singapore")
REPO = "alwaystrueio/devx-bounties"
STATE_PATH = Path("/Users/luban/.gemini/antigravity/scratch/money-engine/data/devx_watch_state.json")
DASHBOARD_PATH = Path("/Users/luban/Desktop/Google文件/Cardano_DevX_悬赏开闸监控面板.md")
REPORT_PATH = Path("/Users/luban/Desktop/Google文件/Metaculus与代码悬赏自动战报.md")
GH_BIN = "/opt/homebrew/bin/gh"
OSASCRIPT_BIN = "/usr/bin/osascript"

MIN_HIGHLIGHT_USD = 1500
_REWARD_RE = re.compile(r"###\s*Proposed reward\s*\n+\s*([^\n]+)", re.IGNORECASE)
_USD_NUM_RE = re.compile(r"([1-9]\d{0,2}(?:,\d{3})+|\d+)")
_UPSTREAM_SECTION_RE = re.compile(r"###\s*Upstream issue\s*\n+(.*?)(?:\n###\s|\Z)", re.IGNORECASE | re.DOTALL)
_READINESS_SECTION_RE = re.compile(r"###\s*Readiness\s*\n+(.*?)(?:\n###\s|\Z)", re.IGNORECASE | re.DOTALL)
_GITHUB_ISSUE_URL_RE = re.compile(r"https://github\.com/[^/\s]+/[^/\s]+/issues/\d+")
_GITHONEY_REWARD_RE = re.compile(r"Reward:\s*\*\*([^*]+)\*\*", re.IGNORECASE)


def _now_sg() -> datetime:
    return datetime.now(TZ)


def _as_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def _notify(title: str, message: str) -> None:
    script = f'display notification "{_as_escape(message)}" with title "{_as_escape(title)}"'
    subprocess.run(
        [OSASCRIPT_BIN, "-e", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=10,
    )


def _append_report(line: str) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not REPORT_PATH.exists():
        REPORT_PATH.write_text("# Metaculus 预测与代码悬赏自动战报\n\n", encoding="utf-8")
    with REPORT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _get_gh_token() -> str:
    env_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        res = subprocess.run(
            [GH_BIN, "auth", "token"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _http_get_json(url: str, headers: dict[str, str], timeout: int = 15, max_attempts: int = 3):
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _parse_reward_usd(body: str) -> int:
    m = _REWARD_RE.search(body or "")
    if not m:
        return 0
    line = m.group(1).strip()
    if "_no response_" in line.lower():
        return 0
    nm = _USD_NUM_RE.search(line)
    if not nm:
        return 0
    try:
        return int(nm.group(1).replace(",", ""))
    except ValueError:
        return 0


def evaluate_devx_issue_gates(issue: dict, comments: list[dict]) -> dict:
    """Evaluate 4 gate-open signals for a single alwaystrueio/devx-bounties issue."""
    body = str(issue.get("body") or "")
    locked = bool(issue.get("locked"))
    unlocked = not locked

    readiness_checked = 0
    readiness_total = 0
    rm = _READINESS_SECTION_RE.search(body)
    if rm:
        sec = rm.group(1)
        readiness_checked = len(re.findall(r"^\s*-\s*\[x\]", sec, flags=re.IGNORECASE | re.MULTILINE))
        readiness_total = len(re.findall(r"^\s*-\s*\[[ xX]\]", sec, flags=re.MULTILINE))

    upstream_url = ""
    upstream_linked = False
    um = _UPSTREAM_SECTION_RE.search(body)
    if um:
        usec = um.group(1).strip()
        url_match = _GITHUB_ISSUE_URL_RE.search(usec)
        if url_match and "pending" not in usec.lower():
            upstream_linked = True
            upstream_url = url_match.group(0)

    githoney_reward = ""
    githoney_funded = False
    githoney_deposit_pending = False
    for cm in comments or []:
        cbody = str(cm.get("body") or "")
        cl = cbody.lower()
        rm_gh = _GITHONEY_REWARD_RE.search(cbody)
        if rm_gh:
            githoney_reward = rm_gh.group(1).strip()
        if "the next step is to deposit the reward" in cl:
            githoney_deposit_pending = True
        if "reward deposited" in cl or "bounty funded" in cl:
            githoney_funded = True
            githoney_deposit_pending = False
    if githoney_reward and githoney_reward.upper() != "10 ADA":
        if not githoney_deposit_pending:
            githoney_funded = True

    assignees = issue.get("assignees") if isinstance(issue.get("assignees"), list) else []
    reward_usd = _parse_reward_usd(body)

    return {
        "number": int(issue.get("number") or 0),
        "title": str(issue.get("title") or "").strip(),
        "url": str(issue.get("html_url") or f"https://github.com/{REPO}/issues/{issue.get('number')}"),
        "updated_at": str(issue.get("updated_at") or ""),
        "reward_usd": reward_usd,
        "assignees_count": len(assignees),
        "locked": locked,
        "unlocked": unlocked,
        "readiness_checked": readiness_checked,
        "readiness_total": readiness_total,
        "upstream_linked": upstream_linked,
        "upstream_url": upstream_url,
        "githoney_reward": githoney_reward or "-",
        "githoney_deposit_pending": githoney_deposit_pending,
        "githoney_funded": githoney_funded,
    }


def _detect_gate_transitions(prev: dict | None, curr: dict) -> list[str]:
    if not prev:
        return []
    changes: list[str] = []
    if not prev.get("unlocked") and curr.get("unlocked"):
        changes.append("Issue 已解锁评论")
    if int(curr.get("readiness_checked") or 0) > int(prev.get("readiness_checked") or 0):
        changes.append(
            f"Readiness 勾选增加 ({prev.get('readiness_checked', 0)}→{curr.get('readiness_checked', 0)})"
        )
    if not prev.get("upstream_linked") and curr.get("upstream_linked"):
        changes.append(f"已绑定上游正式 Issue ({curr.get('upstream_url')})")
    if not prev.get("githoney_funded") and curr.get("githoney_funded"):
        changes.append(f"GitHoney 已出现真实赏金/入金 ({curr.get('githoney_reward')})")
    elif (
        str(prev.get("githoney_reward") or "-") in ("-", "10 ADA")
        and str(curr.get("githoney_reward") or "-") not in ("-", "10 ADA")
        and prev.get("githoney_reward") != curr.get("githoney_reward")
    ):
        changes.append(f"GitHoney 赏金更新 ({prev.get('githoney_reward')}→{curr.get('githoney_reward')})")
    return changes


def _load_state() -> dict:
    if not STATE_PATH.exists():
        return {"last_checked_at": None, "issues": {}, "comments_cache": {}}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"last_checked_at": None, "issues": {}, "comments_cache": {}}
        return {
            "last_checked_at": data.get("last_checked_at"),
            "issues": data.get("issues") if isinstance(data.get("issues"), dict) else {},
            "comments_cache": data.get("comments_cache") if isinstance(data.get("comments_cache"), dict) else {},
        }
    except (OSError, json.JSONDecodeError, ValueError):
        return {"last_checked_at": None, "issues": {}, "comments_cache": {}}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def _render_dashboard(now: datetime, evaluated: list[dict], transitions: list[dict]) -> str:
    ts = now.strftime("%Y-%m-%d %H:%M")
    highlighted = [
        e for e in evaluated if e["number"] == 25 or e["reward_usd"] >= MIN_HIGHLIGHT_USD
    ]
    highlighted.sort(key=lambda e: (0 if e["number"] == 25 else 1, -e["reward_usd"], e["number"]))
    others = [e for e in evaluated if e not in highlighted]
    others.sort(key=lambda e: (-e["reward_usd"], e["number"]))

    ready_count = sum(
        1 for e in evaluated if e["readiness_checked"] > 0 or e["upstream_linked"] or e["githoney_funded"]
    )
    lines = [
        "# Cardano DevX (`alwaystrueio/devx-bounties`) 悬赏开闸监控面板",
        "",
        f"- **最后检查时间**：{ts} (Asia/Singapore)",
        f"- **监控范围**：共 `{len(evaluated)}` 个 Open 悬赏（重点追踪 `#25` 及 `≥ ${MIN_HIGHLIGHT_USD:,}` 工程单共 `{len(highlighted)}` 个）",
        f"- **已出现开闸信号数量**：`{ready_count}`",
        "- **运行机制**：零 LLM Token 双重监控 —— 云端 GitHub Actions（bounty_radar.yml）每 2 小时自动巡检全部 ≥ $1,000 悬赏的 4 项开闸信号，触发即推送 🚨 [DevX Gate Open] GitHub 提醒；本机随时运行 uv run python scripts/watch_devx_bounties.py 即可刷新本面板并触发 macOS 桌面通知。",
        "",
        "## 一、重点追踪（`#25` + `≥ $1,500` 高价值工程单）",
        "",
        "| Issue | 标称赏金 | 锁定 | Readiness | 上游 Issue | GitHoney 状态 | 标题 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for e in highlighted:
        lock_s = "🔓已解锁" if e["unlocked"] else "🔒锁定"
        ready_s = f"{e['readiness_checked']}/{e['readiness_total'] or 3}"
        up_s = f"[已绑定]({e['upstream_url']})" if e["upstream_linked"] else "待定"
        if e["githoney_funded"]:
            gh_s = f"✅ {e['githoney_reward']}"
        elif e["githoney_deposit_pending"]:
            gh_s = f"⏳ {e['githoney_reward']} (未入金)"
        else:
            gh_s = e["githoney_reward"]
        reward_s = f"${e['reward_usd']:,}" if e["reward_usd"] else "-"
        title_s = e["title"].replace("|", "\\|").replace("[Bounty] ", "")[:58]
        star = "⭐ " if e["number"] == 25 else ""
        lines.append(
            f"| {star}[#{e['number']}]({e['url']}) | {reward_s} | {lock_s} | {ready_s} | {up_s} | {gh_s} | {title_s} |"
        )

    lines.extend([
        "",
        "## 二、其他 Open 悬赏速览",
        "",
        "| Issue | 标称赏金 | 锁定 | Readiness | 上游 Issue | GitHoney 状态 |",
        "|---|---:|---:|---:|---|---|",
    ])
    for e in others:
        lock_s = "🔓" if e["unlocked"] else "🔒"
        ready_s = f"{e['readiness_checked']}/{e['readiness_total'] or 3}"
        up_s = "已绑定" if e["upstream_linked"] else "待定"
        gh_s = f"{e['githoney_reward']} (未入金)" if e["githoney_deposit_pending"] else e["githoney_reward"]
        reward_s = f"${e['reward_usd']:,}" if e["reward_usd"] else "-"
        lines.append(f"| [#{e['number']}]({e['url']}) | {reward_s} | {lock_s} | {ready_s} | {up_s} | {gh_s} |")

    lines.extend(["", "## 三、最近一次巡检开闸变动", ""])
    if not transitions:
        lines.append("- 本次巡检无新增开闸信号变化（保持基线观察中）。")
    else:
        for tr in transitions:
            lines.append(f"- **[#{tr['number']}]({tr['url']})（${tr['reward_usd']:,}）**：{'；'.join(tr['changes'])}")
    lines.append("")
    return "\n".join(lines)


def run_watch(init_baseline: bool = False, dry_run: bool = False) -> dict:
    now = _now_sg()
    had_state = STATE_PATH.exists()
    state = _load_state()
    baseline_mode = init_baseline or (not had_state)

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "money-engine-devx-watch/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = _get_gh_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    issues_url = f"https://api.github.com/repos/{REPO}/issues?state=open&per_page=50"
    raw_issues = _http_get_json(issues_url, headers=headers, timeout=15)
    if not isinstance(raw_issues, list):
        raise RuntimeError("Unexpected GitHub API response when fetching devx-bounties issues")

    only_issues = [i for i in raw_issues if isinstance(i, dict) and "pull_request" not in i]
    prev_issues = state["issues"]
    comments_cache = state["comments_cache"]

    evaluated: list[dict] = []
    transitions: list[dict] = []
    comment_fetches = 0

    for issue in only_issues:
        num = int(issue.get("number") or 0)
        key = str(num)
        updated_at = str(issue.get("updated_at") or "")
        cached = comments_cache.get(key)
        if isinstance(cached, dict) and cached.get("updated_at") == updated_at and isinstance(cached.get("comments"), list):
            comments = cached["comments"]
        else:
            comments_url = f"https://api.github.com/repos/{REPO}/issues/{num}/comments?per_page=50"
            try:
                cdata = _http_get_json(comments_url, headers=headers, timeout=15)
                comments = [
                    {"body": str(c.get("body") or ""), "created_at": str(c.get("created_at") or "")}
                    for c in (cdata if isinstance(cdata, list) else [])
                    if isinstance(c, dict)
                ]
                comment_fetches += 1
            except urllib.error.HTTPError:
                comments = cached.get("comments", []) if isinstance(cached, dict) else []
            comments_cache[key] = {"updated_at": updated_at, "comments": comments}

        info = evaluate_devx_issue_gates(issue, comments)
        evaluated.append(info)

        if not baseline_mode:
            changes = _detect_gate_transitions(prev_issues.get(key), info)
            if changes:
                transitions.append({"number": num, "url": info["url"], "reward_usd": info["reward_usd"], "changes": changes})

    new_issues_map = {str(e["number"]): e for e in evaluated}
    dashboard_md = _render_dashboard(now, evaluated, transitions)

    if not dry_run:
        DASHBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
        DASHBOARD_PATH.write_text(dashboard_md, encoding="utf-8")
        state["last_checked_at"] = now.isoformat()
        state["issues"] = new_issues_map
        state["comments_cache"] = comments_cache
        _save_state(state)

        if not baseline_mode and transitions:
            ts = now.strftime("%Y-%m-%d %H:%M")
            for tr in transitions:
                msg = f"#{tr['number']} (${tr['reward_usd']:,})：{'；'.join(tr['changes'])}"
                _append_report(
                    f"- **[{ts}] 🚨 Cardano DevX 悬赏开闸提醒**：[alwaystrueio/devx-bounties#{tr['number']}]({tr['url']})（${tr['reward_usd']:,}）— {'；'.join(tr['changes'])}\n"
                )
                _notify("🚨 Cardano DevX 悬赏开闸提醒", msg[:120])

    return {
        "checked_at": now.isoformat(),
        "baseline_mode": baseline_mode,
        "dry_run": dry_run,
        "issues_tracked": len(evaluated),
        "comment_fetches": comment_fetches,
        "transitions": transitions,
        "issue_25": new_issues_map.get("25"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor alwaystrueio/devx-bounties for gate-open signals.")
    parser.add_argument("--init-baseline", action="store_true", help="Write baseline state & dashboard without alerting.")
    parser.add_argument("--dry-run", action="store_true", help="Check status without updating state or notifying.")
    args = parser.parse_args()

    res = run_watch(init_baseline=bool(args.init_baseline), dry_run=bool(args.dry_run))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

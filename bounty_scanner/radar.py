"""Cloud bounty alert radar: scans fresh maintainer bounties and opens notification Issues."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from bounty_scanner.scan import BountyScanner

ROOT_DIR = Path(__file__).resolve().parent.parent
TRUSTED_ROLES = {"OWNER", "MEMBER", "COLLABORATOR"}


def is_actionable_alert(cand: dict[str, Any]) -> bool:
    """Return True only for fresh, funded, unassigned, 0-PR trusted bounties."""
    comp = cand.get("competition") or {}
    if int(comp.get("open_pr_count") or 0) > 0:
        return False
    if int(comp.get("assignee_count") or 0) > 0:
        return False
    if int(comp.get("attempt_count") or 0) > 2:
        return False

    assoc = str(cand.get("author_association") or "").upper()
    source = str(cand.get("source") or "")
    if assoc not in TRUSTED_ROLES and source != "opire_api":
        return False

    body_preview = str(cand.get("body_preview") or "")
    if "Proposed bounty" in body_preview and "_No response_" in body_preview:
        return False

    reward = cand.get("reward_usd")
    if isinstance(reward, (int, float)) and reward >= 40:
        return True

    # Allow fresh (< 7 days) tscircuit founder-opened 0-PR issues under monthly sponsorship program
    repo_name = str(cand.get("repo") or "").lower()
    if repo_name.startswith("tscircuit/") and assoc in TRUSTED_ROLES:
        created_raw = str(cand.get("created_at") or "")
        if created_raw:
            try:
                created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                age_days = (datetime.now(timezone.utc) - created_dt).total_seconds() / 86400.0
                if age_days <= 7.0:
                    return True
            except ValueError:
                return False

    return False


def _open_alert_issue(
    client: httpx.Client,
    repo: str,
    headers: dict[str, str],
    cand: dict[str, Any],
) -> bool:
    reward = cand.get("reward_usd")
    reward_label = f"${reward}" if isinstance(reward, (int, float)) else "Sponsorship ($5-$400/mo)"
    target_repo = cand.get("repo")
    issue_num = cand.get("issue_number")
    url = cand.get("url")
    title = f"🎯 [Bounty Alert] {reward_label} — {target_repo}#{issue_num} (0 PR)"
    comp = cand.get("competition") or {}
    body = (
        f"## 发现低竞争真实代码悬赏\n\n"
        f"- **原始链接**：{url}\n"
        f"- **标题**：{cand.get('title')}\n"
        f"- **奖金**：`{reward_label}`（来源：`{cand.get('reward_source')}`）\n"
        f"- **语言**：`{cand.get('language') or '-'}`\n"
        f"- **作者身份**：`{cand.get('author_association') or cand.get('source')}`\n"
        f"- **当前竞争**：Open PR `{comp.get('open_pr_count', 0)}` ｜ Attempt `{comp.get('attempt_count', 0)}` ｜ 评分 `{cand.get('score')}`\n\n"
        f"> 请核实上游确认情况后尽快认领。回复我「查 `{target_repo}#{issue_num}`」即可立即开始分析与编码。"
    )
    resp = client.post(
        f"https://api.github.com/repos/{repo}/issues",
        headers=headers,
        json={"title": title, "body": body},
    )
    return resp.status_code in (200, 201)


def run_radar(repo: str, token: str, dry_run: bool = False) -> int:
    scanner = BountyScanner(github_token=token)
    try:
        summary = scanner.run(top_inspect=15)
    finally:
        scanner.close()

    candidates = summary.get("candidates") or []
    actionable = [c for c in candidates if is_actionable_alert(c)]
    print(f"[INFO] Radar scanned {len(candidates)} candidates; actionable alerts: {len(actionable)}")

    for c in actionable:
        print(f"  - ${c.get('reward_usd')} | {c.get('repo')}#{c.get('issue_number')} | score={c.get('score')} | {c.get('url')}")

    if dry_run or not repo or not token or not actionable:
        return 0

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "money-engine-bounty-radar/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    created = 0
    with httpx.Client(timeout=20.0, headers=headers, transport=httpx.HTTPTransport(retries=3)) as client:
        existing_resp = client.get(f"https://api.github.com/repos/{repo}/issues?state=all&per_page=100")
        existing_bodies = ""
        if existing_resp.status_code == 200 and isinstance(existing_resp.json(), list):
            existing_bodies = "\n".join(
                str(i.get("body") or "") for i in existing_resp.json() if "[Bounty Alert]" in str(i.get("title") or "")
            )
        for cand in actionable:
            url = str(cand.get("url") or "")
            if url and url in existing_bodies:
                print(f"[SKIP] Alert already exists for {url}")
                continue
            if _open_alert_issue(client, repo, headers, cand):
                created += 1
                print(f"[OK] Opened alert issue for {url}")
            else:
                print(f"[WARN] Failed to open alert issue for {url}")
    print(f"[DONE] New bounty alert issues opened: {created}")
    return 0


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Automated 2-hour GitHub bounty alert radar")
    parser.add_argument("--repo", default="", help="GitHub repo (owner/name) to post alert Issues into")
    parser.add_argument("--dry-run", action="store_true", help="Print actionable alerts without creating Issues")
    args = parser.parse_args()

    token = os.getenv("GITHUB_TOKEN", "").strip()
    raise SystemExit(run_radar(repo=args.repo.strip(), token=token, dry_run=bool(args.dry_run)))


if __name__ == "__main__":
    main()

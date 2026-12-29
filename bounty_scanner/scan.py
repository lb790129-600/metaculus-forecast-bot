"""Read-only GitHub & Algora bounty scanner with disk caching and rate-limit safety."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

from bounty_scanner.scoring import (
    BountyCandidate,
    CompetitionStats,
    analyze_competition,
    detect_bounty_hold_reason,
    parse_reward_usd,
    score_bounty,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"

CACHE_TTL_SECONDS = 1800  # 30 minutes

ALGORA_ORGS = [
    "remotion-dev",
    "calcom",
    "twentyhq",
    "triggerdotdev",
    "medusajs",
    "keephq",
    "activepieces",
    "coollabsio",
    "capsoftware",
    "formbricks",
    "tscircuit",
    "antiwork",
    "zio",
    "golemcloud",
    "screenpipe",
]

SPAM_REPO_SUBSTRINGS = (
    "bounty-plaza",
    "floky-board",
    "bountyscout",
    "bounty-board",
    "bounty-hub",
    "bountyboard",
    "bounty-list",
    "misakanet",
    "corps-jobs",
    "daily-digest",
    "radar-digest",
    "securebananalabs/bug-bounty",
    "unsafelabs/bounty-hunters",
    "alfrexo95/bounty-bot",
)

GITHUB_SEARCH_QUERIES = [
    ("algora_bot_low_comp", "commenter:algora-pbc[bot] state:open is:issue sort:created-desc comments:<20"),
    ("algora_bot_recent", "commenter:algora-pbc[bot] state:open is:issue sort:updated-desc"),
    ("tenstorrent_bounty", "repo:tenstorrent/tt-metal label:bounty state:open"),
    ("cardano_devx", "repo:alwaystrueio/devx-bounties state:open is:issue"),
    ("tscircuit_founder", "org:tscircuit author:seveibar state:open is:issue no:assignee sort:created-desc"),
]


def _cache_path(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.json"


def _read_cache(key: str, ttl: int = CACHE_TTL_SECONDS) -> Any | None:
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ts = float(payload.get("_cached_at", 0))
        if time.time() - ts <= ttl:
            return payload.get("data")
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return None


def _write_cache(key: str, data: Any) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(key)
    try:
        path.write_text(
            json.dumps({"_cached_at": time.time(), "key": key, "data": data}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


class BountyScanner:
    def __init__(self, github_token: str | None = None, github_username: str = "lb790129-600") -> None:
        self.github_username = github_username
        token_val = (github_token or "").strip()
        if not token_val:
            try:
                res = subprocess.run(
                    ["/opt/homebrew/bin/gh", "auth", "token"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                if res.returncode == 0:
                    token_val = res.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
        self.github_token = token_val
        self.gh_headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "money-engine-scanner/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.github_token:
            self.gh_headers["Authorization"] = f"Bearer {self.github_token}"

        self.generic_headers = {
            "Accept": "application/json, text/html;q=0.9",
            "User-Agent": "money-engine-scanner/1.0",
        }
        transport = httpx.HTTPTransport(retries=3)
        self.client = httpx.Client(timeout=20.0, follow_redirects=True, transport=transport)
        self.gh_calls = 0
        self.rate_limit_remaining: int | None = None

    def close(self) -> None:
        self.client.close()

    def _gh_get(self, url: str, use_cache: bool = True) -> dict[str, Any] | list[Any] | None:
        if use_cache:
            cached = _read_cache(f"gh:{url}")
            if cached is not None:
                return cached
        try:
            self.gh_calls += 1
            resp = self.client.get(url, headers=self.gh_headers)
            rem = resp.headers.get("X-RateLimit-Remaining")
            if rem is not None and rem.isdigit():
                self.rate_limit_remaining = int(rem)
            if resp.status_code == 200:
                data = resp.json()
                if use_cache:
                    _write_cache(f"gh:{url}", data)
                return data
            if resp.status_code in (403, 429):
                print(f"[WARN] GitHub rate limit / forbidden ({resp.status_code}) on {url}")
                return None
            if resp.status_code == 404:
                return None
            print(f"[WARN] GitHub HTTP {resp.status_code} on {url}")
            return None
        except httpx.HTTPError as exc:
            print(f"[WARN] GitHub request failed on {url}: {exc}")
            return None

    def check_github_user(self) -> dict[str, Any]:
        url = f"https://api.github.com/users/{quote(self.github_username)}"
        data = self._gh_get(url)
        if not isinstance(data, dict):
            return {
                "username": self.github_username,
                "exists": False,
                "status": "not_found_or_unavailable",
            }
        repos_url = f"https://api.github.com/users/{quote(self.github_username)}/repos?per_page=30&sort=updated"
        repos = self._gh_get(repos_url)
        languages: dict[str, int] = {}
        repo_names: list[str] = []
        if isinstance(repos, list):
            for r in repos:
                if isinstance(r, dict):
                    repo_names.append(str(r.get("name") or ""))
                    lang = r.get("language")
                    if lang:
                        languages[lang] = languages.get(lang, 0) + 1
        return {
            "username": self.github_username,
            "exists": True,
            "html_url": data.get("html_url"),
            "public_repos": data.get("public_repos", 0),
            "followers": data.get("followers", 0),
            "created_at": data.get("created_at"),
            "languages": languages,
            "recent_repos": repo_names[:10],
        }

    def scan_opire_rewards(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Fetch live funded bounties from Opire's public JSON API."""
        url = "https://api.opire.dev/rewards?page=1&size=40"
        stats = {"status": None, "items_found": 0}
        cached = _read_cache(f"opire:{url}")
        payload = cached
        if payload is None:
            try:
                resp = self.client.get(url, headers=self.generic_headers)
                stats["status"] = resp.status_code
                if resp.status_code == 200 and "application/json" in resp.headers.get("content-type", ""):
                    payload = resp.json()
                    _write_cache(f"opire:{url}", payload)
                else:
                    return [], stats
            except (httpx.HTTPError, ValueError):
                return [], stats
        else:
            stats["status"] = 200
        if isinstance(payload, list):
            items = [i for i in payload if isinstance(i, dict)]
            stats["items_found"] = len(items)
            return items, stats
        return [], stats

    def _normalize_opire_item(self, item: dict[str, Any]) -> BountyCandidate | None:
        url = str(item.get("url") or "")
        repo_match = re.match(r"https://github\.com/([^/]+/[^/]+)/issues/(\d+)", url)
        if not repo_match:
            return None
        repo, issue_num_str = repo_match.group(1), repo_match.group(2)
        pending = item.get("pendingPrice") or {}
        val = pending.get("value")
        unit = str(pending.get("unit") or "USD_CENT")
        reward_usd: int | None = None
        if isinstance(val, (int, float)) and val > 0:
            reward_usd = int(round(val / 100)) if "CENT" in unit.upper() else int(round(val))
        langs = item.get("programmingLanguages") or []
        language = str(langs[0]) if isinstance(langs, list) and langs else None
        created_ms = item.get("createdAt")
        created_iso: str | None = None
        if isinstance(created_ms, (int, float)) and created_ms > 0:
            created_iso = datetime.fromtimestamp(created_ms / 1000.0, tz=timezone.utc).isoformat()
        trying = item.get("tryingUsers") or []
        claimers = item.get("claimerUsers") or []
        users = sorted({str(u.get("username") or "") for u in (trying + claimers) if isinstance(u, dict) and u.get("username")})
        return BountyCandidate(
            source="opire_api",
            url=url,
            repo=repo,
            issue_number=int(issue_num_str),
            title=str(item.get("title") or ""),
            reward_usd=reward_usd,
            reward_source="opire_api" if reward_usd else "none",
            labels=["opire"],
            language=language,
            created_at=created_iso,
            competition=CompetitionStats(
                attempt_count=len(users),
                attempt_users=users[:10],
                algora_confirmed=False,
            ),
        )

    @staticmethod
    def _is_spam_repo(repo: str) -> bool:
        rl = repo.lower()
        return any(s in rl for s in SPAM_REPO_SUBSTRINGS)

    def scan_algora_orgs(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        results: list[dict[str, Any]] = []
        stats = {"orgs_probed": 0, "orgs_ok": 0, "items_found": 0, "errors": 0}
        for org in ALGORA_ORGS:
            url = f"https://algora.io/api/orgs/{org}/bounties?status=open"
            cached = _read_cache(f"algora:{url}")
            payload = cached
            stats["orgs_probed"] += 1
            if payload is None:
                try:
                    resp = self.client.get(url, headers=self.generic_headers)
                    if resp.status_code == 200 and "application/json" in resp.headers.get("content-type", ""):
                        payload = resp.json()
                        _write_cache(f"algora:{url}", payload)
                    else:
                        if resp.status_code != 404:
                            stats["errors"] += 1
                        continue
                except (httpx.HTTPError, ValueError):
                    stats["errors"] += 1
                    continue
            stats["orgs_ok"] += 1
            items = payload if isinstance(payload, list) else payload.get("items") or payload.get("bounties") or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        item["_algora_org"] = org
                        results.append(item)
                        stats["items_found"] += 1
        return results, stats

    def scan_algora_public_board(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Attempt to fetch open bounties from Algora's public tRPC or HTML board."""
        stats = {"trpc_status": None, "items_found": 0}
        urls = [
            "https://console.algora.io/api/trpc/bounty.list?batch=1&input=%7B%220%22%3A%7B%22json%22%3A%7B%22limit%22%3A50%2C%22status%22%3A%22OPEN%22%7D%7D%7D",
            "https://algora.io/api/bounties?status=open&limit=50",
        ]
        found: list[dict[str, Any]] = []
        for url in urls:
            cached = _read_cache(f"algora_board:{url}")
            if cached is not None:
                if isinstance(cached, list) and cached:
                    found.extend(cached)
                    stats["items_found"] = len(found)
                    return found, stats
                continue
            try:
                resp = self.client.get(url, headers=self.generic_headers)
                stats["trpc_status"] = resp.status_code
                if resp.status_code == 200 and "application/json" in resp.headers.get("content-type", ""):
                    data = resp.json()
                    items: list[dict[str, Any]] = []
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        inner = data[0].get("result", {}).get("data", {}).get("json", {})
                        if isinstance(inner, dict):
                            items = inner.get("items") or inner.get("bounties") or []
                        elif isinstance(inner, list):
                            items = inner
                    elif isinstance(data, dict):
                        items = data.get("items") or data.get("bounties") or []
                    _write_cache(f"algora_board:{url}", items)
                    if items:
                        found.extend(items)
                        stats["items_found"] = len(found)
                        return found, stats
            except (httpx.HTTPError, ValueError):
                pass
        return found, stats

    def scan_github_search(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        stats: dict[str, Any] = {"queries": []}
        for idx, (label, q) in enumerate(GITHUB_SEARCH_QUERIES):
            if idx > 0:
                time.sleep(2.5)
            url = f"https://api.github.com/search/issues?q={quote(q)}&per_page=40"
            data = self._gh_get(url)
            count = 0
            if isinstance(data, dict):
                items = data.get("items") or []
                for item in items:
                    if isinstance(item, dict) and "/issues/" in str(item.get("html_url") or ""):
                        item["_query_label"] = label
                        issues.append(item)
                        count += 1
            stats["queries"].append({"label": label, "query": q, "returned": count})
        return issues, stats

    @staticmethod
    def _repo_from_issue_url(html_url: str) -> str:
        m = re.match(r"https://github\.com/([^/]+/[^/]+)/issues/\d+", html_url)
        return m.group(1) if m else ""

    def _normalize_algora_item(self, item: dict[str, Any]) -> BountyCandidate | None:
        task = item.get("task") if isinstance(item.get("task"), dict) else item
        url = str(task.get("url") or item.get("url") or "")
        if not url or "github.com" not in url:
            return None
        repo_match = re.match(r"https://github\.com/([^/]+/[^/]+)/issues/(\d+)", url)
        if not repo_match:
            return None
        repo, issue_num_str = repo_match.group(1), repo_match.group(2)
        reward_raw = item.get("reward")
        reward_usd: int | None = None
        if isinstance(reward_raw, dict):
            amount = reward_raw.get("amount")
            if isinstance(amount, (int, float)):
                # Algora typically stores amount in cents when > 10000 or check formatted
                fmt = str(reward_raw.get("formatted") or "")
                parsed, _ = parse_reward_usd(fmt, "", [fmt])
                reward_usd = parsed if parsed else (int(amount // 100) if amount >= 1000 else int(amount))
        elif isinstance(reward_raw, (int, float)):
            reward_usd = int(reward_raw // 100) if reward_raw >= 10000 else int(reward_raw)
        elif isinstance(item.get("reward_formatted"), str):
            reward_usd, _ = parse_reward_usd(item["reward_formatted"], "", [])

        title = str(task.get("title") or item.get("title") or "")
        body = str(task.get("body") or "")
        if reward_usd is None:
            reward_usd, reward_src = parse_reward_usd(title, body, [])
        else:
            reward_src = "algora_api"

        return BountyCandidate(
            source="algora_api",
            url=url,
            repo=repo,
            issue_number=int(issue_num_str),
            title=title,
            reward_usd=reward_usd,
            reward_source=reward_src,
            labels=[str(l.get("name") if isinstance(l, dict) else l) for l in (task.get("labels") or [])],
            created_at=str(item.get("created_at") or task.get("created_at") or "") or None,
            updated_at=str(item.get("updated_at") or task.get("updated_at") or "") or None,
            body_preview=body[:400].replace("\r\n", " ").replace("\n", " "),
            author_association=str(item.get("author_association") or "") or None,
            competition=CompetitionStats(algora_confirmed=True),
        )

    def _normalize_gh_issue(self, item: dict[str, Any]) -> BountyCandidate | None:
        html_url = str(item.get("html_url") or "")
        repo = self._repo_from_issue_url(html_url)
        if not repo:
            return None
        title = str(item.get("title") or "")
        body = str(item.get("body") or "")
        labels = [str(l.get("name") or "") for l in (item.get("labels") or []) if isinstance(l, dict)]
        reward_usd, reward_src = parse_reward_usd(title, body, labels)
        locked = bool(item.get("locked"))
        hold_reason = detect_bounty_hold_reason(body, None, reward_usd, locked=locked)
        return BountyCandidate(
            source=f"github:{item.get('_query_label', 'search')}",
            url=html_url,
            repo=repo,
            issue_number=int(item.get("number") or 0),
            title=title,
            reward_usd=reward_usd,
            reward_source=reward_src,
            labels=labels,
            created_at=item.get("created_at"),
            updated_at=item.get("updated_at"),
            body_preview=body[:400].replace("\r\n", " ").replace("\n", " "),
            author_association=str(item.get("author_association") or "") or None,
            locked=locked,
            hold_reason=hold_reason,
            competition=CompetitionStats(
                assignee_count=len(item.get("assignees") or []),
                comment_count=int(item.get("comments") or 0),
            ),
        )

    def run(self, top_inspect: int = 25) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc).isoformat()
        print(f"[INFO] Checking GitHub profile: {self.github_username}")
        github_user = self.check_github_user()

        print("[INFO] Fetching Opire public rewards API...")
        opire_items, opire_stats = self.scan_opire_rewards()

        print("[INFO] Probing Algora public bounty endpoints...")
        algora_board, algora_board_stats = self.scan_algora_public_board()
        algora_orgs, algora_org_stats = self.scan_algora_orgs()

        print("[INFO] Running GitHub Search API queries (rate-limit safe)...")
        gh_issues, gh_stats = self.scan_github_search()

        by_url: dict[str, BountyCandidate] = {}
        raw_gh_by_url: dict[str, dict[str, Any]] = {}
        spam_filtered = 0

        for raw in opire_items:
            cand = self._normalize_opire_item(raw)
            if cand:
                if self._is_spam_repo(cand.repo):
                    spam_filtered += 1
                    continue
                by_url[cand.url] = cand

        for raw in algora_board + algora_orgs:
            cand = self._normalize_algora_item(raw)
            if cand:
                if self._is_spam_repo(cand.repo):
                    spam_filtered += 1
                    continue
                by_url[cand.url] = cand

        for raw in gh_issues:
            cand = self._normalize_gh_issue(raw)
            if cand:
                if self._is_spam_repo(cand.repo):
                    spam_filtered += 1
                    continue
                raw_gh_by_url[cand.url] = raw
                if cand.url in by_url:
                    # Merge Algora API + GitHub metadata
                    existing = by_url[cand.url]
                    if existing.reward_usd is None and cand.reward_usd is not None:
                        existing.reward_usd = cand.reward_usd
                        existing.reward_source = cand.reward_source
                    if not existing.labels:
                        existing.labels = cand.labels
                    existing.competition.assignee_count = cand.competition.assignee_count
                    existing.competition.comment_count = cand.competition.comment_count
                else:
                    by_url[cand.url] = cand

        candidates = list(by_url.values())
        for c in candidates:
            score_bounty(c)
        candidates.sort(key=lambda c: (c.score, c.reward_usd or 0), reverse=True)

        # Deep-inspect top candidates (comments + open PRs + repo metadata cached per repo)
        to_inspect = candidates[:top_inspect]
        repo_meta_cache: dict[str, dict[str, Any] | None] = {}
        repo_prs_cache: dict[str, list[dict[str, Any]]] = {}

        print(f"[INFO] Deep-inspecting top {len(to_inspect)} candidates (remaining GH quota: {self.rate_limit_remaining})")
        closed_filtered = 0
        closed_urls: set[str] = set()
        for cand in to_inspect:
            if self.rate_limit_remaining is not None and self.rate_limit_remaining <= 5:
                print("[WARN] Stopping deep inspection to preserve GitHub rate limit.")
                break

            # Verify live open status and issue/PR type for non-search items (e.g., Opire/Algora ghosts)
            if cand.url not in raw_gh_by_url:
                issue_obj = self._gh_get(f"https://api.github.com/repos/{cand.repo}/issues/{cand.issue_number}")
            else:
                issue_obj = raw_gh_by_url[cand.url]
            if isinstance(issue_obj, dict):
                if "pull_request" in issue_obj or str(issue_obj.get("state") or "open").lower() != "open":
                    kind = "PR" if "pull_request" in issue_obj else "closed issue"
                    print(f"[FILTER] Dropping {kind}: {cand.repo}#{cand.issue_number}")
                    closed_urls.add(cand.url)
                    closed_filtered += 1
                    continue
                cand.locked = bool(issue_obj.get("locked"))
                if not cand.author_association:
                    cand.author_association = str(issue_obj.get("author_association") or "") or None
                html_url = str(issue_obj.get("html_url") or "")
                if html_url and html_url != cand.url:
                    cand.url = html_url
                    new_repo = self._repo_from_issue_url(html_url)
                    if new_repo:
                        cand.repo = new_repo

            if cand.repo not in repo_meta_cache:
                meta = self._gh_get(f"https://api.github.com/repos/{cand.repo}")
                repo_meta_cache[cand.repo] = meta if isinstance(meta, dict) else None
            meta = repo_meta_cache[cand.repo]
            if meta:
                cand.language = meta.get("language")
                cand.repo_pushed_at = meta.get("pushed_at")
                cand.repo_stars = meta.get("stargazers_count")

            if cand.repo not in repo_prs_cache:
                prs = self._gh_get(f"https://api.github.com/repos/{cand.repo}/pulls?state=open&per_page=50")
                repo_prs_cache[cand.repo] = prs if isinstance(prs, list) else []

            comments_data = self._gh_get(
                f"https://api.github.com/repos/{cand.repo}/issues/{cand.issue_number}/comments?per_page=30"
            )
            comments = comments_data if isinstance(comments_data, list) else []

            # Re-parse reward including comments (catches algora-pbc[bot] or /bounty $X comments)
            comment_bodies = [str(cm.get("body") or "") for cm in comments if isinstance(cm, dict)]
            raw_issue = issue_obj if isinstance(issue_obj, dict) else {
                "number": cand.issue_number,
                "assignees": [{}] * cand.competition.assignee_count,
                "body": cand.body_preview,
            }
            full_body = str(raw_issue.get("body") or cand.body_preview)
            if cand.reward_usd is None or cand.reward_source == "body":
                r_usd, r_src = parse_reward_usd(
                    cand.title,
                    full_body,
                    cand.labels,
                    comment_bodies,
                )
                if r_usd is not None:
                    cand.reward_usd = r_usd
                    cand.reward_source = r_src

            comp = analyze_competition(raw_issue, comments, repo_prs_cache[cand.repo])
            if cand.source == "algora_api":
                comp.algora_confirmed = True
            cand.competition = comp
            cand.hold_reason = detect_bounty_hold_reason(
                full_body,
                comment_bodies,
                cand.reward_usd,
                locked=cand.locked,
            )
            cand.deep_inspected = True
            score_bounty(cand)

        if closed_urls:
            candidates = [c for c in candidates if c.url not in closed_urls]
        candidates.sort(key=lambda c: (c.score, c.reward_usd or 0), reverse=True)

        summary = {
            "generated_at": started_at,
            "github_user": github_user,
            "stats": {
                "opire_api": opire_stats,
                "algora_board": algora_board_stats,
                "algora_orgs": algora_org_stats,
                "github_search": gh_stats,
                "spam_repos_filtered": spam_filtered,
                "closed_opire_filtered": closed_filtered,
                "total_unique_candidates": len(candidates),
                "deep_inspected": len(to_inspect),
                "github_api_calls": self.gh_calls,
                "github_rate_limit_remaining": self.rate_limit_remaining,
                "high_competition_filtered": sum(
                    1 for c in to_inspect if c.competition.open_pr_count >= 2
                ),
            },
            "candidates": [asdict(c) for c in candidates],
        }

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = DATA_DIR / "bounties_latest.json"
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        report_md = self._render_markdown(summary, candidates[:15])
        out_md = REPORTS_DIR / "bounties_latest.md"
        out_md.write_text(report_md, encoding="utf-8")

        print(f"[OK] Saved {len(candidates)} unique candidates to {out_json}")
        print(f"[OK] Saved report to {out_md}")
        return summary

    @staticmethod
    def _render_markdown(summary: dict[str, Any], top_list: list[BountyCandidate]) -> str:
        st = summary["stats"]
        gh_u = summary["github_user"]
        lines = [
            f"# 代码悬赏扫描报告（{summary['generated_at'][:10]}）",
            "",
            f"- GitHub 账号：`{gh_u.get('username')}`（存在：{gh_u.get('exists')}，公开仓库：{gh_u.get('public_repos', 'N/A')}）",
            f"- 唯一候选总数：{st['total_unique_candidates']}（深度核验前 {st['deep_inspected']} 条）",
            f"- GitHub API 调用次数：{st['github_api_calls']}（剩余配额：{st['github_rate_limit_remaining']}）",
            f"- 高竞争（≥2 个 open PR）数量：{st['high_competition_filtered']}",
            "",
            "| 排名 | 评分 | 奖金(USD) | 语言 | Open PR | Attempt | 确认方式 | 项目 / Issue |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for idx, c in enumerate(top_list, start=1):
            reward_str = f"${c.reward_usd}" if c.reward_usd is not None else "待核实"
            lang_str = c.language or "-"
            confirm_str = "Algora✓" if c.competition.algora_confirmed else c.reward_source
            safe_title = c.title.replace("|", "\\|")[:60]
            lines.append(
                f"| {idx} | {c.score} | {reward_str} | {lang_str} | {c.competition.open_pr_count} | {c.competition.attempt_count} | {confirm_str} | [{c.repo}#{c.issue_number}: {safe_title}]({c.url}) |"
            )
        lines.append("")
        return "\n".join(lines)


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    token = os.getenv("GITHUB_TOKEN") or ""
    username = os.getenv("GITHUB_USERNAME") or "lb790129-600"
    scanner = BountyScanner(github_token=token, github_username=username)
    try:
        scanner.run(top_inspect=25)
    finally:
        scanner.close()


if __name__ == "__main__":
    main()

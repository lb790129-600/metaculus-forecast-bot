"""Reward parsing, competition analysis, and ranking heuristics for open bounties."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


PREFERRED_LANGUAGES = {"Python", "TypeScript", "JavaScript", "Go", "Rust"}

_AMOUNT = r"([1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{1,4})"

# Patterns specifically geared toward real bounty amounts, avoiding $PATH, $1, etc.
_REWARD_PATTERNS = [
    # Emoji bounty format: "💎 $500", "💰 $1,200", "🏆$250"
    re.compile(rf"[💎💰🏆💵💸]\s*\$\s*{_AMOUNT}(?:\.\d{{1,2}})?(?!\d)"),
    # Slash command: "/bounty $250", "/bounty 500"
    re.compile(rf"/bounty\s+\$?\s*{_AMOUNT}(?:\.\d{{1,2}})?(?!\d)", re.IGNORECASE),
    # Explicit wording: "$500 bounty", "bounty: $1,000", "reward of $250", "Bounty - $300"
    re.compile(rf"\$\s*{_AMOUNT}(?:\.\d{{1,2}})?\s*(?:USD\s*)?(?:bounty|reward)\b", re.IGNORECASE),
    re.compile(rf"(?:bounty|reward|prize)(?:\s*[:=\-–—]\s*|\s+of\s+|\s+)\$\s*{_AMOUNT}(?:\.\d{{1,2}})?(?!\d)", re.IGNORECASE),
    # Brackets like "[$500]" or "($250)" in titles/labels
    re.compile(rf"[\[\(]\s*\$\s*{_AMOUNT}(?:\.\d{{1,2}})?\s*[\]\)]"),
    # Standalone label format: "$200" or "$1,000"
    re.compile(rf"^\s*\$\s*{_AMOUNT}(?:\.\d{{1,2}})?\s*$"),
    # USD suffix: "500 USD bounty" or "bounty: 500 USD"
    re.compile(rf"(?:bounty|reward)\s*[:=\-–—]?\s*{_AMOUNT}\s*USD\b", re.IGNORECASE),
    re.compile(rf"\b{_AMOUNT}\s*USD\s*(?:bounty|reward)\b", re.IGNORECASE),
]

_ATTEMPT_PATTERN = re.compile(r"(?:^|\s)/attempt\b|\b/claim\b|\bi['’]?d\s+like\s+to\s+(?:take|work\s+on|claim)\b", re.IGNORECASE)
_PR_CLOSING_PATTERN_TEMPLATE = r"(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?|ref(?:s|erences)?|#|\bissues/)\s*#?{issue_num}\b"


@dataclass
class CompetitionStats:
    attempt_count: int = 0
    attempt_users: list[str] = field(default_factory=list)
    last_attempt_at: str | None = None
    last_attempt_days_ago: float | None = None
    assignee_count: int = 0
    open_pr_count: int = 0
    open_pr_urls: list[str] = field(default_factory=list)
    algora_confirmed: bool = False
    comment_count: int = 0
    latest_comment_at: str | None = None


@dataclass
class BountyCandidate:
    source: str
    url: str
    repo: str
    issue_number: int
    title: str
    reward_usd: int | None
    reward_source: str
    labels: list[str] = field(default_factory=list)
    language: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    body_preview: str = ""
    competition: CompetitionStats = field(default_factory=CompetitionStats)
    repo_pushed_at: str | None = None
    repo_stars: int | None = None
    author_association: str | None = None
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)


def _extract_amounts(text: str) -> list[int]:
    if not text:
        return []
    found: list[int] = []
    for pat in _REWARD_PATTERNS:
        for match in pat.finditer(text):
            raw = match.group(1).replace(",", "")
            try:
                val = int(raw)
            except ValueError:
                continue
            # Filter improbable outliers ($1-$9 or >$50,000)
            if 10 <= val <= 50_000:
                found.append(val)
    return found


def parse_reward_usd(
    title: str,
    body: str,
    labels: list[str],
    comments: list[str] | None = None,
) -> tuple[int | None, str]:
    """Extract USD bounty reward from issue metadata and comments.

    Priority order:
      1. Explicit label (e.g., "$500", "💎 $250")
      2. Title
      3. Bot/command comments (e.g., algora-pbc[bot] or /bounty $X)
      4. Body
    Returns (reward_usd, reward_source).
    """
    for label in labels:
        amounts = _extract_amounts(label)
        if amounts:
            return max(amounts), f"label:{label}"

    title_amounts = _extract_amounts(title)
    if title_amounts:
        return max(title_amounts), "title"

    if comments:
        for c in comments:
            if not c:
                continue
            # Prioritize explicit Algora / slash bounty lines in comments
            if "/bounty" in c.lower() or "algora" in c.lower() or "💎" in c:
                c_amounts = _extract_amounts(c)
                if c_amounts:
                    return max(c_amounts), "comment"

    body_amounts = _extract_amounts(body)
    if body_amounts:
        return max(body_amounts), "body"

    # Last fallback: generic bounty amount mention in any comment
    if comments:
        for c in comments:
            c_amounts = _extract_amounts(c)
            if c_amounts:
                return max(c_amounts), "comment_fallback"

    return None, "none"


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def analyze_competition(
    issue: dict[str, Any],
    comments: list[dict[str, Any]],
    repo_prs: list[dict[str, Any]],
    now: datetime | None = None,
) -> CompetitionStats:
    """Inspect issue comments, assignees, and open repo PRs for real competition."""
    now = now or datetime.now(timezone.utc)
    stats = CompetitionStats()
    stats.assignee_count = len(issue.get("assignees") or [])
    stats.comment_count = len(comments)

    issue_num = int(issue.get("number") or 0)
    pr_pattern = re.compile(
        _PR_CLOSING_PATTERN_TEMPLATE.format(issue_num=issue_num),
        re.IGNORECASE,
    ) if issue_num > 0 else None

    attempt_users: set[str] = set()
    last_attempt_dt: datetime | None = None
    latest_comment_dt: datetime | None = None

    for c in comments:
        user_obj = c.get("user") or {}
        login = str(user_obj.get("login") or "")
        body = str(c.get("body") or "")
        created_dt = _parse_iso(c.get("created_at"))
        if created_dt and (latest_comment_dt is None or created_dt > latest_comment_dt):
            latest_comment_dt = created_dt

        lower_login = login.lower()
        lower_body = body.lower()
        if "algora" in lower_login and ("bounty" in lower_body or "💎" in body or "$" in body):
            stats.algora_confirmed = True
        if "💎" in body and "algora.io" in lower_body:
            stats.algora_confirmed = True

        # Ignore bots when counting human attempts
        if lower_login.endswith("[bot]") or "algora" in lower_login:
            continue

        if _ATTEMPT_PATTERN.search(body):
            attempt_users.add(login or "unknown")
            if created_dt and (last_attempt_dt is None or created_dt > last_attempt_dt):
                last_attempt_dt = created_dt

    stats.attempt_count = len(attempt_users)
    stats.attempt_users = sorted(attempt_users)
    if last_attempt_dt:
        stats.last_attempt_at = last_attempt_dt.isoformat()
        stats.last_attempt_days_ago = round((now - last_attempt_dt).total_seconds() / 86400.0, 1)
    if latest_comment_dt:
        stats.latest_comment_at = latest_comment_dt.isoformat()

    if pr_pattern and repo_prs:
        matched_urls: list[str] = []
        for pr in repo_prs:
            pr_title = str(pr.get("title") or "")
            pr_body = str(pr.get("body") or "")
            combined = f"{pr_title}\n{pr_body}"
            # Avoid matching unrelated substring numbers by checking word boundary in pr_pattern
            if pr_pattern.search(combined):
                url = str(pr.get("html_url") or "")
                if url and url not in matched_urls:
                    matched_urls.append(url)
        stats.open_pr_count = len(matched_urls)
        stats.open_pr_urls = matched_urls

    return stats


def score_bounty(candidate: BountyCandidate, now: datetime | None = None) -> float:
    """Compute composite ranking score (higher = better solo winnable opportunity)."""
    now = now or datetime.now(timezone.utc)
    breakdown: dict[str, float] = {}

    # 1. Reward score (sweet spot: $100 - $1,500)
    reward = candidate.reward_usd
    if reward is None:
        breakdown["reward"] = -20.0
    elif reward < 50:
        breakdown["reward"] = 5.0
    elif reward < 100:
        breakdown["reward"] = 18.0
    elif reward <= 500:
        breakdown["reward"] = 35.0
    elif reward <= 1500:
        breakdown["reward"] = 42.0
    elif reward <= 5000:
        breakdown["reward"] = 32.0  # Often harder / higher competition
    else:
        breakdown["reward"] = 15.0  # Very large bounties are usually multi-week epics

    # 2. Funding confirmation bonus
    if candidate.source == "algora_api" or candidate.competition.algora_confirmed:
        breakdown["funding_confirmed"] = 20.0
    elif candidate.reward_source.startswith("label:") or candidate.reward_source == "title":
        breakdown["funding_confirmed"] = 10.0
    else:
        breakdown["funding_confirmed"] = 2.0

    # 3. Competition penalty / uncontested bonus (biggest win-rate driver!)
    comp = candidate.competition
    if comp.open_pr_count == 0:
        breakdown["open_prs"] = 35.0
    elif comp.open_pr_count == 1:
        breakdown["open_prs"] = -15.0
    elif comp.open_pr_count == 2:
        breakdown["open_prs"] = -30.0
    else:
        breakdown["open_prs"] = -50.0

    if comp.assignee_count > 0:
        breakdown["assignees"] = -20.0
    else:
        breakdown["assignees"] = 5.0

    if comp.attempt_count == 0:
        breakdown["attempts"] = 15.0
    elif comp.attempt_count <= 2:
        # Stale attempts (>7 days) are much less threatening
        if comp.last_attempt_days_ago is not None and comp.last_attempt_days_ago > 7:
            breakdown["attempts"] = 8.0
        else:
            breakdown["attempts"] = -2.0
    else:
        if comp.last_attempt_days_ago is not None and comp.last_attempt_days_ago > 14:
            breakdown["attempts"] = -5.0
        else:
            breakdown["attempts"] = -18.0

    # 4. Language fit
    if candidate.language in PREFERRED_LANGUAGES:
        breakdown["language"] = 12.0
    elif candidate.language is None:
        breakdown["language"] = 2.0
    else:
        breakdown["language"] = -5.0

    # 5. Freshness (issue age & repo activity)
    created_dt = _parse_iso(candidate.created_at)
    if created_dt:
        age_days = (now - created_dt).total_seconds() / 86400.0
        if age_days <= 7:
            breakdown["freshness"] = 15.0
        elif age_days <= 30:
            breakdown["freshness"] = 10.0
        elif age_days <= 90:
            breakdown["freshness"] = 4.0
        else:
            breakdown["freshness"] = -10.0

    pushed_dt = _parse_iso(candidate.repo_pushed_at)
    if pushed_dt:
        pushed_days = (now - pushed_dt).total_seconds() / 86400.0
        if pushed_days <= 14:
            breakdown["repo_activity"] = 10.0
        elif pushed_days <= 30:
            breakdown["repo_activity"] = 5.0
        elif pushed_days > 180:
            breakdown["repo_activity"] = -15.0

    # 6. Author trust (prioritize maintainer-posted bounties, penalize external AI proposals)
    assoc = (candidate.author_association or "").upper()
    if assoc in {"OWNER", "MEMBER", "COLLABORATOR"}:
        breakdown["author_trust"] = 25.0
    elif "proposal" in candidate.title.lower():
        breakdown["author_trust"] = -30.0
    else:
        breakdown["author_trust"] = 0.0

    total = round(sum(breakdown.values()), 1)
    candidate.score = total
    candidate.score_breakdown = breakdown
    return total

"""Metaculus API client with hard rule-compliance guardrails."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx


METACULUS_BASE_URL = "https://www.metaculus.com/api"

# Fields that MUST be stripped before any question object is passed to an LLM prompt
# so the bot can never violate Metaculus's "No Copying Community Prediction" rule.
FORBIDDEN_CP_KEYS = {
    "aggregations",
    "community_prediction",
    "metaculus_prediction",
    "my_forecasts",
    "nr_forecasters",
    "forecasts_count",
}


@dataclass
class SanitizedQuestion:
    post_id: int
    question_id: int
    title: str
    question_type: str  # binary | multiple_choice | numeric | date
    description: str
    resolution_criteria: str
    fine_print: str
    open_time: str | None = None
    scheduled_close_time: str | None = None
    scheduled_resolve_time: str | None = None
    options: list[str] = field(default_factory=list)
    scaling: dict[str, Any] = field(default_factory=dict)
    open_lower_bound: bool = True
    open_upper_bound: bool = True
    url: str = ""


def strip_community_predictions(obj: Any) -> Any:
    """Recursively remove community prediction / aggregation keys from any Metaculus payload."""
    if isinstance(obj, dict):
        return {
            k: strip_community_predictions(v)
            for k, v in obj.items()
            if k not in FORBIDDEN_CP_KEYS
        }
    if isinstance(obj, list):
        return [strip_community_predictions(item) for item in obj]
    return obj


def has_existing_forecast(post: dict[str, Any]) -> bool:
    """Return True if the bot already has a latest forecast on this raw post.

    MUST be called on the raw API payload *before* strip_community_predictions() removes `my_forecasts`.
    """
    q = post.get("question")
    if not isinstance(q, dict):
        return False
    my_f = q.get("my_forecasts")
    if not isinstance(my_f, dict):
        return False
    return bool(my_f.get("latest"))


def _parse_iso_ts(raw_ts: Any) -> float | None:
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    try:
        return datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def should_skip_forecast(
    post: dict[str, Any],
    now_ts: float | None = None,
    refresh_days: float = 7.0,
    closing_soon_refresh_days: float = 2.0,
) -> tuple[bool, str]:
    """Return (should_skip, reason) for rolling time-decay forecast refreshes.

    - Fresh forecasts (< 7 days old, or < 2 days when question closes within 5 days) are skipped (0 tokens).
    - Stale forecasts are refreshed so the bot adapts to breaking news and improves time-averaged score.
    """
    q = post.get("question")
    if not isinstance(q, dict):
        return False, "no_question_object"
    my_f = q.get("my_forecasts")
    latest = my_f.get("latest") if isinstance(my_f, dict) else None
    if not latest or not isinstance(latest, dict):
        return False, "no_existing_forecast"

    start_raw = latest.get("start_time")
    try:
        start_ts = float(start_raw)
    except (TypeError, ValueError):
        return True, "existing_forecast_unknown_age"

    now = now_ts if now_ts is not None else time.time()
    age_days = max(0.0, (now - start_ts) / 86400.0)

    threshold = refresh_days
    close_ts = _parse_iso_ts(q.get("scheduled_close_time") or post.get("scheduled_close_time"))
    if close_ts is not None:
        days_to_close = (close_ts - now) / 86400.0
        if 0.0 < days_to_close <= 5.0:
            threshold = closing_soon_refresh_days

    if age_days < threshold:
        return True, f"fresh_{age_days:.1f}d"
    return False, f"stale_{age_days:.1f}d_refresh"


def extract_sanitized_question(post: dict[str, Any]) -> SanitizedQuestion | None:
    """Convert a raw Metaculus /api/posts/ item into a community-prediction-free object."""
    clean_post = strip_community_predictions(post)
    q = clean_post.get("question")
    if not isinstance(q, dict):
        return None
    q_type = str(q.get("type") or "")
    if q_type not in {"binary", "multiple_choice", "numeric", "date"}:
        return None

    post_id = int(clean_post.get("id") or 0)
    question_id = int(q.get("id") or post_id)
    if post_id <= 0 or question_id <= 0:
        return None

    options_raw = q.get("options") or []
    options = [str(o) for o in options_raw] if isinstance(options_raw, list) else []

    scaling = q.get("scaling") if isinstance(q.get("scaling"), dict) else {}
    return SanitizedQuestion(
        post_id=post_id,
        question_id=question_id,
        title=str(q.get("title") or clean_post.get("title") or ""),
        question_type=q_type,
        description=str(q.get("description") or ""),
        resolution_criteria=str(q.get("resolution_criteria") or ""),
        fine_print=str(q.get("fine_print") or ""),
        open_time=q.get("open_time") or clean_post.get("open_time"),
        scheduled_close_time=q.get("scheduled_close_time") or clean_post.get("scheduled_close_time"),
        scheduled_resolve_time=q.get("scheduled_resolve_time") or clean_post.get("scheduled_resolve_time"),
        options=options,
        scaling=scaling,
        open_lower_bound=bool(q.get("open_lower_bound", True)),
        open_upper_bound=bool(q.get("open_upper_bound", True)),
        url=f"https://www.metaculus.com/questions/{post_id}/",
    )


class MetaculusClient:
    def __init__(self, token: str | None = None, base_url: str = METACULUS_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = (token or "").strip()
        headers = {
            "Accept": "application/json",
            "User-Agent": "money-engine-metaculus-bot/1.0",
        }
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        transport = httpx.HTTPTransport(retries=3)
        self.client = httpx.Client(timeout=30.0, headers=headers, follow_redirects=True, transport=transport)

    def close(self) -> None:
        self.client.close()

    def _get_with_backoff(self, url: str, params: dict[str, Any] | None = None, max_retries: int = 4) -> httpx.Response:
        delay = 2.0
        for attempt in range(max_retries):
            resp = self.client.get(url, params=params)
            if resp.status_code != 429:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else delay
            wait_s = min(max(wait_s, 1.5), 30.0)
            print(f"[INFO] Metaculus 429 rate-limit; backing off {wait_s:.1f}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait_s)
            delay *= 2.0
        resp.raise_for_status()
        return resp

    def discover_active_bot_tournaments(self) -> list[str]:
        """Auto-discover ongoing bot-eligible tournaments (plus rolling minibench)."""
        slugs = ["minibench"]
        try:
            resp = self._get_with_backoff(f"{self.base_url}/projects/tournaments/")
            data = resp.json()
            items = data if isinstance(data, list) else data.get("results", [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("is_ongoing") is not True:
                    continue
                if item.get("bot_leaderboard_status") not in {"bots_only", "include"}:
                    continue
                key = str(item.get("slug") or item.get("id") or "").strip()
                if key and key not in slugs:
                    slugs.append(key)
        except Exception as exc:
            print(f"[WARN] Tournament discovery fallback used: {exc}")
            if "fall-futureeval-2026" not in slugs:
                slugs.append("fall-futureeval-2026")
        return slugs

    def list_tournament_posts(
        self,
        tournament_slug: str = "minibench",
        status: str = "open",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "tournaments": tournament_slug,
            "statuses": status,
            "forecast_type": "binary,multiple_choice,numeric,date",
            "limit": limit,
            "order_by": "-open_time",
        }
        resp = self._get_with_backoff(f"{self.base_url}/posts/", params=params)
        data = resp.json()
        results = data.get("results") if isinstance(data, dict) else data
        if not isinstance(results, list):
            return []
        return [r for r in results if isinstance(r, dict)]

    def get_post(self, post_id: int) -> dict[str, Any]:
        resp = self._get_with_backoff(f"{self.base_url}/posts/{post_id}/")
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected response for post {post_id}")
        return data

    def submit_forecast(
        self,
        question_id: int,
        prediction_payload: dict[str, Any],
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Submit a forecast to POST /api/questions/forecast/.

        Defaults to dry_run=True so accidental live submissions cannot occur during testing.
        """
        body: dict[str, Any] = {
            "question": question_id,
            "probability_yes": prediction_payload.get("probability_yes"),
            "probability_yes_per_category": prediction_payload.get("probability_yes_per_category"),
            "continuous_cdf": prediction_payload.get("continuous_cdf"),
        }
        if dry_run:
            return {"dry_run": True, "endpoint": "/questions/forecast/", "payload": body}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for live forecast submission")
        resp = self.client.post(f"{self.base_url}/questions/forecast/", json=[body])
        resp.raise_for_status()
        return {"dry_run": False, "status_code": resp.status_code, "response": resp.json() if resp.text else {}}

    def post_rationale_comment(
        self,
        post_id: int,
        comment_markdown: str,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Post mandatory reasoning comment to POST /api/comments/create/."""
        if not comment_markdown.strip():
            raise ValueError("Metaculus AIB rules require a non-empty rationale comment")
        body = {
            "on_post": post_id,
            "text": comment_markdown,
            "is_private": True,
            "included_forecast": True,
        }
        if dry_run:
            return {"dry_run": True, "endpoint": "/comments/create/", "on_post": post_id, "chars": len(comment_markdown)}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for live comment submission")
        resp = self.client.post(f"{self.base_url}/comments/create/", json=body)
        resp.raise_for_status()
        return {"dry_run": False, "status_code": resp.status_code, "response": resp.json() if resp.text else {}}

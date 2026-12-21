"""CLI entry point for the autonomous Metaculus forecasting bot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from metaculus_bot.client import (
    FORBIDDEN_CP_KEYS,
    MetaculusClient,
    extract_sanitized_question,
    strip_community_predictions,
)
from metaculus_bot.forecaster import AutonomousForecaster

ROOT_DIR = Path(__file__).resolve().parent.parent


def _has_forbidden_key(obj: object) -> bool:
    if isinstance(obj, dict):
        return any(k in FORBIDDEN_CP_KEYS or _has_forbidden_key(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_forbidden_key(x) for x in obj)
    return False


def verify_public(tournament_slug: str = "minibench", max_questions: int = 3) -> int:
    """Read-only verification against Metaculus public API without requiring tokens or LLM calls."""
    client = MetaculusClient(token=None)
    try:
        posts = client.list_tournament_posts(tournament_slug=tournament_slug, status="open", limit=max_questions)
        source_slug = tournament_slug
        if not posts:
            # Fallback to general open posts so schema parsing is still verified
            print(f"[INFO] No open posts returned for tournament='{tournament_slug}'; trying general open posts.")
            resp = client.client.get(
                f"{client.base_url}/posts/",
                params={"statuses": "open", "forecast_type": "binary,multiple_choice,numeric", "limit": max_questions},
            )
            resp.raise_for_status()
            data = resp.json()
            posts = data.get("results") if isinstance(data, dict) else []
            source_slug = "general_open"

        print(f"[OK] Fetched {len(posts)} posts from Metaculus API (source={source_slug}).")
        verified = []
        for raw in posts[:max_questions]:
            raw_had_cp = _has_forbidden_key(raw)
            sanitized_dict = strip_community_predictions(raw)
            still_has_cp = _has_forbidden_key(sanitized_dict)
            if still_has_cp:
                raise AssertionError("Community prediction key leaked after stripping!")
            sq = extract_sanitized_question(raw)
            if sq is None:
                continue
            verified.append(
                {
                    "post_id": sq.post_id,
                    "question_id": sq.question_id,
                    "type": sq.question_type,
                    "title": sq.title,
                    "close_time": sq.scheduled_close_time,
                    "url": sq.url,
                    "raw_had_cp_keys": raw_had_cp,
                    "cp_keys_after_strip": still_has_cp,
                }
            )
        print(json.dumps({"source": source_slug, "verified_questions": verified}, ensure_ascii=False, indent=2))
        return 0 if verified else 1
    finally:
        client.close()


def run_bot(tournament_slug: str, live: bool, max_questions: int) -> int:
    load_dotenv(ROOT_DIR / ".env")
    token = os.getenv("METACULUS_TOKEN", "")
    client = MetaculusClient(token=token)
    forecaster = AutonomousForecaster(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
    )
    try:
        posts = client.list_tournament_posts(tournament_slug=tournament_slug, status="open", limit=max_questions)
        print(f"[INFO] Found {len(posts)} open posts in tournament '{tournament_slug}' (live={live}).")
        for raw in posts[:max_questions]:
            sq = extract_sanitized_question(raw)
            if sq is None:
                continue
            print(f"[INFO] Forecasting [{sq.question_type}] #{sq.post_id}: {sq.title}")
            result = forecaster.forecast(sq)
            f_res = client.submit_forecast(sq.question_id, result.prediction_payload, dry_run=not live)
            c_res = client.post_rationale_comment(sq.post_id, result.rationale_markdown, dry_run=not live)
            print(f"[OK] Post #{sq.post_id} forecast={f_res.get('dry_run', False)} comment={c_res.get('dry_run', False)}")
        return 0
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Metaculus AI Forecasting Bot")
    parser.add_argument("--tournament", default=os.getenv("METACULUS_TOURNAMENT", "minibench"))
    parser.add_argument("--max-questions", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="Do not submit live forecasts or comments")
    parser.add_argument("--live", action="store_true", help="Submit forecasts & mandatory rationales live")
    parser.add_argument("--verify-public", action="store_true", help="Read-only public API connectivity check")
    args = parser.parse_args()

    if args.verify_public:
        raise SystemExit(verify_public(tournament_slug=args.tournament, max_questions=min(args.max_questions, 5)))
    if args.live and args.dry_run:
        raise SystemExit("Cannot pass both --live and --dry-run")
    raise SystemExit(run_bot(tournament_slug=args.tournament, live=bool(args.live), max_questions=args.max_questions))


if __name__ == "__main__":
    main()

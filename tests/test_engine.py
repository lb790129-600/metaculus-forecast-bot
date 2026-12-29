"""Unit tests for Track A bounty scanner and Track B Metaculus forecasting bot."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from bounty_scanner.radar import is_actionable_alert
from bounty_scanner.scan import BountyScanner
from bounty_scanner.scoring import (
    BountyCandidate,
    CompetitionStats,
    analyze_competition,
    detect_bounty_hold_reason,
    parse_reward_usd,
    score_bounty,
)
from metaculus_bot.calibration import (
    build_numeric_cdf_201,
    clamp_binary_prob,
    extremize_or_shrink,
    normalize_multiple_choice,
)
from metaculus_bot.client import (
    FORBIDDEN_CP_KEYS,
    extract_sanitized_question,
    has_existing_forecast,
    should_skip_forecast,
    strip_community_predictions,
)
from metaculus_bot.forecaster import _extract_json_block
from metaculus_bot.research import build_search_queries, parse_google_news_rss


def test_parse_reward_usd_variants() -> None:
    assert parse_reward_usd("💎 $500 Fix OAuth callback", "", ["bounty"]) == (500, "title")
    assert parse_reward_usd("Fix bug", "Please fix $PATH handling", ["$250"]) == (250, "label:$250")
    assert parse_reward_usd("Bug report", "Reward of $1,200 for a clean PR", []) == (1200, "body")
    assert parse_reward_usd("Bug", "No money here $1 only $PATH", [], ["/bounty $350"]) == (350, "comment")
    assert parse_reward_usd("Bug", "Just chatting about $PATH and $1", []) == (None, "none")


def test_analyze_competition_and_scoring() -> None:
    now = datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc)
    issue = {"number": 42, "assignees": []}
    comments = [
        {
            "user": {"login": "algora-pbc[bot]"},
            "body": "💎 $400 bounty created at https://algora.io/org/repo",
            "created_at": "2026-12-18T10:00:00Z",
        },
        {
            "user": {"login": "alice"},
            "body": "/attempt #42",
            "created_at": "2026-12-10T10:00:00Z",  # > 7 days ago (stale)
        },
    ]
    prs_empty: list[dict] = []
    stats_open = analyze_competition(issue, comments, prs_empty, now=now)
    assert stats_open.algora_confirmed is True
    assert stats_open.attempt_count == 1
    assert stats_open.open_pr_count == 0
    assert stats_open.last_attempt_days_ago is not None and stats_open.last_attempt_days_ago > 10

    prs_busy = [
        {"title": "Fixes #42", "body": "", "html_url": "https://github.com/org/repo/pull/99"},
        {"title": "Alt fix", "body": "Closes #42", "html_url": "https://github.com/org/repo/pull/100"},
    ]
    stats_busy = analyze_competition(issue, comments, prs_busy, now=now)
    assert stats_busy.open_pr_count == 2

    c_good = BountyCandidate(
        source="github:algora",
        url="https://github.com/org/repo/issues/42",
        repo="org/repo",
        issue_number=42,
        title="Fix bug",
        reward_usd=400,
        reward_source="title",
        language="TypeScript",
        created_at="2026-12-18T00:00:00Z",
        repo_pushed_at="2026-12-20T00:00:00Z",
        competition=stats_open,
    )
    c_busy = BountyCandidate(
        source="github:algora",
        url="https://github.com/org/repo/issues/43",
        repo="org/repo",
        issue_number=43,
        title="Fix bug",
        reward_usd=400,
        reward_source="title",
        language="TypeScript",
        created_at="2026-12-18T00:00:00Z",
        repo_pushed_at="2026-12-20T00:00:00Z",
        competition=stats_busy,
    )
    assert score_bounty(c_good, now=now) > score_bounty(c_busy, now=now) + 50


def test_strip_community_predictions() -> None:
    raw = {
        "id": 12345,
        "title": "Will X happen?",
        "aggregations": {"recency_weighted": {"latest": {"centers": [0.72]}}},
        "nr_forecasters": 99,
        "question": {
            "id": 67890,
            "type": "binary",
            "title": "Will X happen?",
            "description": "Details",
            "resolution_criteria": "Criteria",
            "fine_print": "",
            "community_prediction": 0.72,
            "metaculus_prediction": 0.75,
            "my_forecasts": {"latest": 0.5},
            "forecasts_count": 120,
        },
    }
    stripped = strip_community_predictions(raw)
    for k in FORBIDDEN_CP_KEYS:
        assert k not in stripped
        assert k not in stripped["question"]
    sq = extract_sanitized_question(raw)
    assert sq is not None
    assert sq.post_id == 12345
    assert sq.question_id == 67890
    assert sq.question_type == "binary"


def test_calibration_binary_and_mc() -> None:
    assert clamp_binary_prob(0.0) == 0.01
    assert clamp_binary_prob(1.0) == 0.99
    pooled = extremize_or_shrink([0.8, 0.9], shrink_toward_base=0.1, base_rate=0.5)
    assert 0.7 < pooled < 0.9

    mc = normalize_multiple_choice({"A": 2, "B": 1, "C": 0}, ["A", "B", "C"])
    assert len(mc) == 3
    assert abs(sum(mc) - 1.0) < 1e-6
    assert all(p >= 0.004 for p in mc)
    assert mc[0] > mc[1] > mc[2]


def test_numeric_cdf_201_strictly_monotonic() -> None:
    cdf = build_numeric_cdf_201(
        {10: 100, 25: 150, 50: 200, 75: 260, 90: 350},
        range_min=0,
        range_max=500,
        open_lower=True,
        open_upper=True,
    )
    assert len(cdf) == 201
    assert 0.001 <= cdf[0] < cdf[-1] <= 0.999
    for i in range(1, len(cdf)):
        assert cdf[i] > cdf[i - 1], f"Non-monotonic at index {i}: {cdf[i-1]} >= {cdf[i]}"

    cdf_closed = build_numeric_cdf_201(
        {10: 10, 50: 50, 90: 90},
        range_min=0,
        range_max=100,
        open_lower=False,
        open_upper=False,
    )
    assert cdf_closed[0] == 0.0
    assert cdf_closed[-1] == 1.0
    for i in range(1, len(cdf_closed)):
        assert cdf_closed[i] > cdf_closed[i - 1]


def test_extract_json_block() -> None:
    txt = "Some reasoning...\n```json\n{\"probability_yes\": 0.62, \"rationale\": \"ok\"}\n```"
    parsed = _extract_json_block(txt)
    assert parsed["probability_yes"] == 0.62


def test_spam_and_honeypot_filter() -> None:
    assert BountyScanner._is_spam_repo("UnsafeLabs/Bounty-Hunters") is True
    assert BountyScanner._is_spam_repo("zhangjiayang6835-cyber/bounty-plaza") is True
    assert BountyScanner._is_spam_repo("alfrexo95/bounty-bot") is True
    assert BountyScanner._is_spam_repo("tenstorrent/tt-metal") is False
    assert BountyScanner._is_spam_repo("agent402-dev/agent402-toolkit") is False


def test_has_existing_forecast_and_author_trust() -> None:
    raw_new = {"id": 1, "question": {"id": 10, "my_forecasts": {"latest": None}}}
    raw_done = {"id": 2, "question": {"id": 20, "my_forecasts": {"latest": {"centers": [0.55]}}}}
    assert has_existing_forecast(raw_new) is False
    assert has_existing_forecast(raw_done) is True

    now = datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc)
    c_owner = BountyCandidate(
        source="github:test",
        url="https://github.com/org/repo/issues/1",
        repo="org/repo",
        issue_number=1,
        title="[Bounty] Real task",
        reward_usd=100,
        reward_source="title",
        author_association="OWNER",
    )
    c_proposal = BountyCandidate(
        source="github:test",
        url="https://github.com/org/repo/issues/2",
        repo="org/repo",
        issue_number=2,
        title="Proposal: do something for $100",
        reward_usd=100,
        reward_source="title",
        author_association="NONE",
    )
    assert score_bounty(c_owner, now=now) > score_bounty(c_proposal, now=now) + 40


def test_build_search_queries_and_rss_parse() -> None:
    qs = build_search_queries("How many additional US states will enact bans on cultivated meat before July 2027?")
    assert len(qs) >= 1
    assert "cultivated" in qs[0].lower()
    assert "meat" in qs[0].lower()

    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>USDA urges states to review cultivated meat rules - Food Dive</title>
        <pubDate>Tue, 15 Dec 2026 14:51:10 GMT</pubDate>
        <source>Food Dive</source>
      </item>
      <item>
        <title>Lab-grown meat update</title>
        <pubDate>Thu, 17 Dec 2026 05:04:04 GMT</pubDate>
      </item>
    </channel></rss>"""
    parsed = parse_google_news_rss(sample_xml, max_items=5)
    assert len(parsed) == 2
    assert parsed[0]["source"] == "Food Dive"
    assert "cultivated meat" in parsed[0]["title"].lower()


def test_should_skip_forecast_rolling_refresh() -> None:
    now_ts = 1_800_000_000.0
    far_close = datetime.fromtimestamp(now_ts + 30 * 86400, tz=timezone.utc).isoformat()
    soon_close = datetime.fromtimestamp(now_ts + 3 * 86400, tz=timezone.utc).isoformat()

    p_fresh = {
        "id": 1,
        "question": {
            "scheduled_close_time": far_close,
            "my_forecasts": {"latest": {"start_time": now_ts - 1.0 * 86400}},
        },
    }
    p_stale = {
        "id": 2,
        "question": {
            "scheduled_close_time": far_close,
            "my_forecasts": {"latest": {"start_time": now_ts - 8.0 * 86400}},
        },
    }
    p_closing_soon = {
        "id": 3,
        "question": {
            "scheduled_close_time": soon_close,
            "my_forecasts": {"latest": {"start_time": now_ts - 2.5 * 86400}},
        },
    }
    assert should_skip_forecast(p_fresh, now_ts=now_ts)[0] is True
    assert should_skip_forecast(p_stale, now_ts=now_ts)[0] is False
    assert should_skip_forecast(p_closing_soon, now_ts=now_ts)[0] is False

    # Radar filter sanity check
    assert is_actionable_alert({
        "reward_usd": 200,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Real funded fix",
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is True
    assert is_actionable_alert({
        "reward_usd": 200,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Proposed bounty ... _No response_",
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is False


def test_cross_vendor_openai_compat_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from metaculus_bot.forecaster import AutonomousForecaster

    called_urls: list[str] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"choices": [{"message": {"content": '{"probability_yes": 0.4, "rationale": "ok"}'}}]}

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def post(self, url, *args, **kwargs):
            called_urls.append(str(url))
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    f = AutonomousForecaster(gemini_api_key="", openrouter_api_key="or_dummy", groq_api_key="gq_dummy")
    assert "probability_yes" in f._call_openrouter("test")
    assert "probability_yes" in f._call_groq("test")
    assert "openrouter.ai" in called_urls[0]
    assert "api.groq.com" in called_urls[1]


def test_builtin_three_brain_ensemble(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from metaculus_bot import forecaster as forecaster_mod
    from metaculus_bot.client import SanitizedQuestion
    from metaculus_bot.forecaster import AutonomousForecaster

    called_models: list[str] = []
    probs_by_model = {
        "gemini-3.5-flash-lite": 0.30,
        "gemini-3.6-flash": 0.40,
        "gemini-4-helium": 0.50,
    }

    monkeypatch.setattr(forecaster_mod, "gather_free_research", lambda *a, **kw: "- Test headline")
    monkeypatch.setattr(time, "sleep", lambda *a, **kw: None)

    def _fake_call_gemini(self, prompt, use_search=True, preferred_model=None, temperature=0.3, fallbacks=None):
        called_models.append(str(preferred_model))
        p = probs_by_model[str(preferred_model)]
        return (
            f'```json\n{{"base_rate": 0.35, "probability_yes": {p}, "key_factors": ["f1"], "rationale": "ok"}}\n```',
            str(preferred_model),
        )

    monkeypatch.setattr(AutonomousForecaster, "_call_gemini", _fake_call_gemini)

    q = SanitizedQuestion(
        post_id=999,
        question_id=999,
        title="Will test event occur?",
        question_type="binary",
        description="Test description",
        resolution_criteria="Test criteria",
        fine_print="",
    )
    f = AutonomousForecaster(gemini_api_key="dummy_key", openrouter_api_key="", groq_api_key="")
    res = f.forecast(q)

    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-helium"]
    assert len(res.models_used) == 3
    assert "gen4-arbiter:gemini-4-helium" in res.models_used
    assert 0.30 <= res.prediction_payload["probability_yes"] <= 0.50


def test_hold_reason_and_radar_guards() -> None:
    assert detect_bounty_hold_reason("Normal bug fix", [], 500, locked=True) == "locked"
    assert detect_bounty_hold_reason("Open call. Funding and start are pending approval.", [], 6000) == "pending_approval"
    assert detect_bounty_hold_reason("Wait for confirmation before starting funded work.", [], 2000) == "wait_for_confirmation"
    assert detect_bounty_hold_reason(
        "Real body",
        ["/githoney create-bounty --tokens ADA=10", "The next step is to deposit the reward."],
        6000,
    ) == "githoney_unfunded"
    assert detect_bounty_hold_reason(
        "Real body",
        ["/githoney create-bounty --tokens ADA=10", "Reward deposited successfully!"],
        6000,
    ) is None
    assert detect_bounty_hold_reason("Normal bug fix", [], 500) is None

    # Radar rejects locked, hold_reason, and uninspected scanner dicts
    assert is_actionable_alert({
        "reward_usd": 500,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Clean bug",
        "deep_inspected": False,
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is False
    assert is_actionable_alert({
        "reward_usd": 500,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Clean bug",
        "locked": True,
        "deep_inspected": True,
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is False
    assert is_actionable_alert({
        "reward_usd": 500,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Clean bug",
        "hold_reason": "githoney_unfunded",
        "deep_inspected": True,
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is False
    assert is_actionable_alert({
        "reward_usd": 500,
        "author_association": "OWNER",
        "source": "github:test",
        "body_preview": "Clean bug",
        "locked": False,
        "hold_reason": None,
        "deep_inspected": True,
        "competition": {"open_pr_count": 0, "assignee_count": 0, "attempt_count": 0},
    }) is True

    # Hold penalty reduces candidate score significantly
    now = datetime(2026, 12, 29, 4, 0, 0, tzinfo=timezone.utc)
    c_clean = BountyCandidate(
        source="github:test",
        url="https://github.com/org/repo/issues/1",
        repo="org/repo",
        issue_number=1,
        title="Real fix",
        reward_usd=500,
        reward_source="title",
        author_association="OWNER",
    )
    c_held = BountyCandidate(
        source="github:test",
        url="https://github.com/org/repo/issues/2",
        repo="org/repo",
        issue_number=2,
        title="Real fix",
        reward_usd=500,
        reward_source="title",
        author_association="OWNER",
        locked=True,
        hold_reason="locked",
    )
    assert score_bounty(c_clean, now=now) > score_bounty(c_held, now=now) + 40


def test_devx_gate_signal_parser() -> None:
    from bounty_scanner.scoring import evaluate_devx_issue_gates, get_devx_open_gate_signals
    from scripts.watch_devx_bounties import evaluate_devx_issue_gates as local_eval

    locked_issue = {
        "number": 25,
        "title": "[Bounty] Cardano Deployment Manager",
        "html_url": "https://github.com/alwaystrueio/devx-bounties/issues/25",
        "locked": True,
        "assignees": [],
        "updated_at": "2026-12-28T21:10:40Z",
        "body": (
            "### Upstream issue\n\nPending selection of the host repository.\n\n"
            "### Proposed reward\n\n6000 USD\n\n"
            "### Readiness\n\n- [ ] A maintainer has confirmed\n- [ ] Spend approved\n"
        ),
    }
    locked_comments = [
        {"body": "> Reward: **10 ADA**\nThe next step is to deposit the reward."}
    ]
    g_locked = evaluate_devx_issue_gates(locked_issue, locked_comments)
    assert g_locked == local_eval(locked_issue, locked_comments)
    assert g_locked["reward_usd"] == 6000
    assert g_locked["unlocked"] is False
    assert g_locked["readiness_checked"] == 0
    assert g_locked["upstream_linked"] is False
    assert g_locked["githoney_funded"] is False
    assert g_locked["githoney_deposit_pending"] is True
    assert get_devx_open_gate_signals(g_locked, min_reward_usd=1000) == []

    open_issue = {
        "number": 25,
        "title": "[Bounty] Cardano Deployment Manager",
        "html_url": "https://github.com/alwaystrueio/devx-bounties/issues/25",
        "locked": False,
        "assignees": [],
        "updated_at": "2027-01-05T10:00:00Z",
        "body": (
            "### Upstream issue\n\nhttps://github.com/input-output-hk/cardano-init/issues/99\n\n"
            "### Proposed reward\n\n6000 USD\n\n"
            "### Readiness\n\n- [x] A maintainer has confirmed\n- [x] Spend approved\n"
        ),
    }
    open_comments = [
        {"body": "> Reward: **6000 USDCx**\nBounty funded on-chain."}
    ]
    g_open = evaluate_devx_issue_gates(open_issue, open_comments)
    assert g_open["unlocked"] is True
    assert g_open["readiness_checked"] == 2
    assert g_open["upstream_linked"] is True
    assert g_open["githoney_funded"] is True
    assert g_open["githoney_deposit_pending"] is False
    sigs = get_devx_open_gate_signals(g_open, min_reward_usd=1000)
    assert len(sigs) == 4

    # Small (< $1,000) issues are ignored by the cloud gate-open monitor
    small_issue = {**open_issue, "number": 5, "body": open_issue["body"].replace("6000 USD", "475 USD")}
    g_small = evaluate_devx_issue_gates(small_issue, open_comments)
    assert get_devx_open_gate_signals(g_small, min_reward_usd=1000) == []







# metaculus-forecast-bot

Autonomous forecasting bot for **Metaculus FutureEval / AI Forecasting Benchmark** tournaments, paired with an open-source bounty scanner & evaluator.

## Architecture

### 1. Autonomous Metaculus Forecasting Bot (`metaculus_bot/`)
- **Multi-Tournament Auto-Discovery**: Automatically detects ongoing bot-eligible tournaments (`bots_only` / `include`) plus rolling `minibench` cycles via the Metaculus API.
- **Strict Tournament Rule Compliance**:
  - Recursively strips `aggregations`, `community_prediction`, `metaculus_prediction`, `my_forecasts`, `nr_forecasters`, and `forecasts_count` *before* any question enters the LLM prompt.
  - Posts a mandatory structured rationale comment alongside every live forecast.
  - Runs 100% autonomously on GitHub Actions (`cron: "*/30 * * * *"`).
- **Calibration & Distribution Math (`calibration.py`)**:
  - Binary questions: log-odds pooling + median blend with base-rate shrinkage and tail clamping to protect log score.
  - Multiple-choice questions: post-normalization floor enforcement summing cleanly to `1.000000`.
  - Numeric / date questions: strictly monotonic 201-point CDF respecting Metaculus open/closed boundary rules and log scaling (`zero_point`).
- **Token-Saver Deduplication & Resilience**:
  - Queries question detail payloads (0 LLM tokens) to skip already-forecasted posts accurately.
  - Polite request pacing with exponential backoff on HTTP `429`.
  - Supports a **3-brain cross-vendor ensemble** at `$0.00`: **Gemini 3.5 Flash-Lite** (outside-view base-rate analyst) + **Gemini 3.1 Flash-Lite** (news catalyst & red-team critic) + **OpenAI GPT-4.1 / GPT-4o (or DeepSeek R1) via GitHub Models** (`permissions: models: read`), plus optional **OpenRouter** (`openrouter/free` or Claude/DeepSeek) 4th brain.
  - Free live news & background retrieval via **Google News RSS + Wikipedia API** before every forecast.

### 2. Read-Only Bounty Scanner (`bounty_scanner/`)
- Scans live public bounty sources (GitHub Search API + Opire API).
- Filters out aggregator mirrors, known AI-bot honeypots, closed/renamed Opire ghosts, and external unsolicited proposals.
- Ranks maintainer-posted, low-competition opportunities by reward, freshness, language fit, and open PR contention.

## Local Usage

```bash
uv sync
uv run pytest -v
uv run python -m metaculus_bot.main --verify-public
uv run python -m bounty_scanner.scan
```

## Security

Secrets (`METACULUS_TOKEN`, `GEMINI_API_KEY`, optional `OPENROUTER_API_KEY` / `GITHUB_TOKEN`) are stored exclusively in local `.env` (gitignored, `chmod 600`) and encrypted GitHub Actions Secrets. Never commit credentials.

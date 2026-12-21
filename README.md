# money-engine

Two-track legal earning engine for `lb790129-600`:

1. **Track A (`bounty_scanner/`)**: Read-only GitHub & Algora open bounty scanner, competition analyzer, and reward evaluator.
2. **Track B (`metaculus_bot/`)**: Autonomous Metaculus AI Forecasting Benchmark / MiniBench bot with strict tournament-rule compliance (strips community predictions before reasoning, requires rationale comment, supports Gemini Search Grounding + optional OpenRouter ensemble, scheduled via GitHub Actions).

## Quick Start

```bash
cd /Users/luban/.gemini/antigravity/scratch/money-engine
/opt/homebrew/bin/uv run pytest
/opt/homebrew/bin/uv run python -m bounty_scanner.scan
/opt/homebrew/bin/uv run python -m metaculus_bot.main --verify-public
```

Never commit `.env` or share secrets in chat.

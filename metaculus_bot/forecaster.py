"""Autonomous 3-step superforecasting pipeline using Gemini Search Grounding (+ optional OpenRouter)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from metaculus_bot.calibration import (
    build_numeric_cdf_201,
    clamp_binary_prob,
    extremize_or_shrink,
    normalize_multiple_choice,
)
from metaculus_bot.client import SanitizedQuestion


@dataclass
class ForecastResult:
    question_id: int
    post_id: int
    question_type: str
    prediction_payload: dict[str, Any]
    summary_value: Any
    rationale_markdown: str
    models_used: list[str]


def _extract_json_block(text: str) -> dict[str, Any]:
    """Robustly extract the last JSON object from model output."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = list(reversed(fenced))
    if not candidates:
        m = re.search(r"(\{[\s\S]*\})", text)
        if m:
            candidates = [m.group(1)]
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("Could not parse structured JSON forecast from LLM response")


class AutonomousForecaster:
    def __init__(
        self,
        gemini_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        gemini_model: str = "gemini-3.5-flash-lite",
        openrouter_model: str = "anthropic/claude-sonnet-4",
    ) -> None:
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.openrouter_api_key = (
            openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.gemini_model = gemini_model
        self.openrouter_model = openrouter_model
        self._search_grounding_available = True

    def _build_prompt(self, q: SanitizedQuestion, research_notes: str = "") -> str:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        extra_spec = ""
        json_schema = ""
        if q.question_type == "binary":
            extra_spec = "Return a probability between 0.01 and 0.99 for YES."
            json_schema = '{"base_rate": 0.30, "probability_yes": 0.42, "key_factors": ["..."], "rationale": "..."}'
        elif q.question_type == "multiple_choice":
            opts = json.dumps(q.options, ensure_ascii=False)
            extra_spec = f"Options (exact strings required): {opts}. Probabilities must sum to 1.0."
            json_schema = '{"probabilities": {"Option A": 0.5, "Option B": 0.5}, "key_factors": ["..."], "rationale": "..."}'
        else:
            range_min = q.scaling.get("range_min")
            range_max = q.scaling.get("range_max")
            extra_spec = (
                f"Numeric/date range: [{range_min}, {range_max}]. "
                "Provide 5 percentiles (10, 25, 50, 75, 90) as raw numbers in the question's unit."
            )
            json_schema = '{"percentiles": {"10": 0.0, "25": 0.0, "50": 0.0, "75": 0.0, "90": 0.0}, "key_factors": ["..."], "rationale": "..."}'

        research_section = f"\n## Latest Research Notes\n{research_notes}\n" if research_notes else ""
        return f"""You are an autonomous superforecaster competing in a Metaculus AI Benchmark tournament.
Today's date (UTC): {today}.
Do NOT rely on or guess any Metaculus community prediction. Reason strictly from first principles and verifiable facts.

## Question ({q.question_type})
Title: {q.title}
Scheduled close: {q.scheduled_close_time}
Scheduled resolve: {q.scheduled_resolve_time}

### Background
{q.description[:2500]}

### Resolution Criteria
{q.resolution_criteria[:2000]}

### Fine Print
{q.fine_print[:1500]}
{research_section}
## Required 3-Step Reasoning
1. **Outside View**: Identify the reference class and historical base rate before checking specific news.
2. **Inside View**: Weigh current facts, catalysts, timelines, and concrete failure modes / opposing evidence.
3. **Calibration**: Avoid extreme overconfidence (don't output 0.001 or 0.999 unless virtually mathematically resolved).

{extra_spec}

Finish with a single fenced ```json block matching:
```json
{json_schema}
```
"""

    def _call_gemini(self, prompt: str, use_search: bool = True) -> str:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        candidates = [self.gemini_model]
        for fallback in ("gemini-3.5-flash", "gemini-3.8-flash"):
            if fallback not in candidates:
                candidates.append(fallback)
        last_exc: Exception | None = None
        for model_name in candidates:
            attempt_search = use_search and self._search_grounding_available
            while True:
                config_kwargs: dict[str, Any] = {"temperature": 0.3}
                if attempt_search:
                    config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    return resp.text or ""
                except Exception as exc:
                    last_exc = exc
                    err_text = str(exc)
                    # Free-tier keys often have 0 quota for Google Search grounding (429/403).
                    # Fall back cleanly to non-grounded reasoning on the same model.
                    if attempt_search and any(
                        tok in err_text
                        for tok in ("429", "RESOURCE_EXHAUSTED", "PERMISSION_DENIED", "403")
                    ):
                        print("[INFO] Google Search grounding unavailable on current tier; switching to zero-cost reasoning mode.")
                        self._search_grounding_available = False
                        attempt_search = False
                        continue
                    if any(
                        tok in err_text
                        for tok in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "DEADLINE_EXCEEDED", "timeout")
                    ):
                        break
                    raise
        assert last_exc is not None
        raise last_exc

    def _call_openrouter(self, prompt: str) -> str:
        if not self.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.openrouter_model,
                    "temperature": 0.3,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])

    def forecast(self, q: SanitizedQuestion) -> ForecastResult:
        if not self.gemini_api_key and not self.openrouter_api_key:
            raise RuntimeError("Configure GEMINI_API_KEY or OPENROUTER_API_KEY before running live forecasts")

        research_notes = ""
        parsed_outputs: list[dict[str, Any]] = []
        models_used: list[str] = []

        if self.gemini_api_key:
            if self._search_grounding_available:
                research_prompt = (
                    f"Gather concise, up-to-date factual evidence (dates, official stats, news) relevant to resolving:\n"
                    f"Question: {q.title}\nResolution criteria: {q.resolution_criteria[:1000]}\n"
                    f"Provide bullet points with dates and sources."
                )
                research_notes = self._call_gemini(research_prompt, use_search=True)
            prompt = self._build_prompt(q, research_notes=research_notes)
            out1 = self._call_gemini(prompt, use_search=self._search_grounding_available)
            parsed_outputs.append(_extract_json_block(out1))
            models_used.append(f"gemini:{self.gemini_model}")
        else:
            prompt = self._build_prompt(q)

        if self.openrouter_api_key:
            out2 = self._call_openrouter(prompt)
            parsed_outputs.append(_extract_json_block(out2))
            models_used.append(f"openrouter:{self.openrouter_model}")

        if q.question_type == "binary":
            probs = [clamp_binary_prob(float(o["probability_yes"])) for o in parsed_outputs if "probability_yes" in o]
            base_rates = [float(o["base_rate"]) for o in parsed_outputs if "base_rate" in o]
            base_rate = clamp_binary_prob(sum(base_rates) / len(base_rates)) if base_rates else 0.5
            final_prob = extremize_or_shrink(probs, shrink_toward_base=0.05, base_rate=base_rate)
            payload = {"probability_yes": final_prob}
            summary_val: Any = final_prob
            header = f"**Final Prediction (YES):** {final_prob:.1%} (raw samples: {[round(p, 3) for p in probs]}, base rate: {base_rate:.1%})"
        elif q.question_type == "multiple_choice":
            option_sums = {opt: 0.0 for opt in q.options}
            count = 0
            for o in parsed_outputs:
                pmap = o.get("probabilities")
                if isinstance(pmap, dict):
                    count += 1
                    for opt in q.options:
                        option_sums[opt] += float(pmap.get(opt, 0.0))
            avg_map = {opt: (v / count if count else 1.0) for opt, v in option_sums.items()}
            norm_list = normalize_multiple_choice(avg_map, q.options)
            payload = {"probability_yes_per_category": dict(zip(q.options, norm_list))}
            summary_val = payload["probability_yes_per_category"]
            header = "**Final Prediction (Multiple Choice):**\n" + "\n".join(
                f"- {opt}: {p:.1%}" for opt, p in zip(q.options, norm_list)
            )
        else:
            range_min = float(q.scaling["range_min"])
            range_max = float(q.scaling["range_max"])
            zero_point = q.scaling.get("zero_point")
            zero_point_f = float(zero_point) if zero_point is not None else None
            pct_keys = [10, 25, 50, 75, 90]
            avg_pcts: dict[int, float] = {}
            for k in pct_keys:
                vals = [
                    float(o["percentiles"][str(k)])
                    for o in parsed_outputs
                    if isinstance(o.get("percentiles"), dict) and str(k) in o["percentiles"]
                ]
                if vals:
                    avg_pcts[k] = sum(vals) / len(vals)
            cdf = build_numeric_cdf_201(
                avg_pcts,
                range_min=range_min,
                range_max=range_max,
                open_lower=q.open_lower_bound,
                open_upper=q.open_upper_bound,
                zero_point=zero_point_f,
            )
            payload = {"continuous_cdf": cdf}
            summary_val = avg_pcts
            header = f"**Final Percentiles:** {avg_pcts} (201-pt CDF generated)"

        factors = []
        rationales = []
        for idx, o in enumerate(parsed_outputs, start=1):
            kf = o.get("key_factors")
            if isinstance(kf, list):
                factors.extend(str(x) for x in kf[:5])
            if o.get("rationale"):
                rationales.append(f"### Model Pass {idx}\n{o['rationale']}")

        rationale_md = "\n\n".join(
            [
                header,
                f"*Models used: {', '.join(models_used)} | Community prediction stripped prior to reasoning.*",
                "### Key Factors\n" + "\n".join(f"- {f}" for f in factors[:8]),
                "\n\n".join(rationales),
            ]
        )
        return ForecastResult(
            question_id=q.question_id,
            post_id=q.post_id,
            question_type=q.question_type,
            prediction_payload=payload,
            summary_value=summary_val,
            rationale_markdown=rationale_md,
            models_used=models_used,
        )

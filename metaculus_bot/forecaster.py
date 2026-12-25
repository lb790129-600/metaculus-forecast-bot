"""Autonomous 3-step superforecasting pipeline using Gemini Search Grounding (+ optional OpenRouter)."""

from __future__ import annotations

import json
import os
import re
import time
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
from metaculus_bot.research import gather_free_research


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
        groq_api_key: str | None = None,
        gemini_model: str = "gemini-3.5-flash-lite",
        secondary_gemini_model: str = "gemini-3.6-flash",
        arbiter_model: str = "gemini-4-helium",
        groq_model: str | None = None,
        openrouter_model: str | None = None,
    ) -> None:
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.openrouter_api_key = (
            openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.groq_api_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.gemini_model = gemini_model
        self.secondary_gemini_model = secondary_gemini_model
        self.arbiter_model = arbiter_model
        resolved_groq = groq_model if groq_model is not None else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.groq_model = resolved_groq.strip() or "openai/gpt-oss-120b"
        resolved_or = openrouter_model if openrouter_model is not None else os.getenv("OPENROUTER_MODEL", "openrouter/free")
        self.openrouter_model = resolved_or.strip() or "openrouter/free"
        self._search_grounding_available = True

    def _build_prompt(
        self,
        q: SanitizedQuestion,
        research_notes: str = "",
        role_instruction: str = "",
    ) -> str:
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
        role_section = f"\n## Your Specific Analytical Lens\n{role_instruction}\n" if role_instruction else ""
        return f"""You are an autonomous superforecaster competing in a Metaculus AI Benchmark tournament.
Today's date (UTC): {today}.
Do NOT rely on or guess any Metaculus community prediction. Reason strictly from first principles and verifiable facts.
{role_section}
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

    def _call_gemini(
        self,
        prompt: str,
        use_search: bool = True,
        preferred_model: str | None = None,
        temperature: float = 0.3,
        fallbacks: tuple[str, ...] | None = None,
    ) -> tuple[str, str]:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        primary = preferred_model or self.gemini_model
        candidates = [primary]
        default_fallbacks = (
            fallbacks
            if fallbacks is not None
            else (self.gemini_model, "gemini-3.6-flash", "gemini-3.1-flash-lite")
        )
        for fallback in default_fallbacks:
            if fallback not in candidates:
                candidates.append(fallback)
        last_exc: Exception | None = None
        for model_name in candidates:
            attempt_search = use_search and self._search_grounding_available
            while True:
                config_kwargs: dict[str, Any] = {"temperature": temperature}
                if attempt_search:
                    config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    return (resp.text or ""), model_name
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
                        for tok in ("404", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "DEADLINE_EXCEEDED", "timeout")
                    ):
                        break
                    raise
        assert last_exc is not None
        raise last_exc

    def _call_openai_compat(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        prompt: str,
        temperature: float = 0.3,
    ) -> str:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])

    def _call_openrouter(self, prompt: str) -> str:
        if not self.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")
        return self._call_openai_compat(
            "https://openrouter.ai/api/v1/chat/completions",
            self.openrouter_api_key,
            self.openrouter_model,
            prompt,
            temperature=0.3,
        )

    def _call_groq(self, prompt: str) -> str:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        return self._call_openai_compat(
            "https://api.groq.com/openai/v1/chat/completions",
            self.groq_api_key,
            self.groq_model,
            prompt,
            temperature=0.3,
        )

    def forecast(self, q: SanitizedQuestion) -> ForecastResult:
        if not self.gemini_api_key and not self.openrouter_api_key and not self.groq_api_key:
            raise RuntimeError("Configure GEMINI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY before running live forecasts")

        # Step 0: Free live news & Wikipedia background retrieval ($0, 0 LLM tokens)
        free_web_notes = gather_free_research(q.title, q.resolution_criteria)
        research_notes = free_web_notes
        parsed_outputs: list[dict[str, Any]] = []
        models_used: list[str] = []

        if self.gemini_api_key:
            # Pass 1: Outside-view base-rate & historical calibration analyst
            role_1 = (
                "Focus on the OUTSIDE VIEW: historical base rates, reference classes, institutional inertia, "
                "delays/bureaucracy, and regression toward the mean. Guard strongly against overconfidence."
            )
            prompt_1 = self._build_prompt(q, research_notes=research_notes, role_instruction=role_1)
            out_1, used_1 = self._call_gemini(
                prompt_1,
                use_search=self._search_grounding_available,
                preferred_model=self.gemini_model,
                temperature=0.25,
                fallbacks=("gemini-3.1-flash-lite",),
            )
            parsed_outputs.append(_extract_json_block(out_1))
            models_used.append(f"gemini:{used_1}(outside-view)")

            # Pass 2: Independent inside-view breaking-news catalyst & red-team critic
            if self.secondary_gemini_model:
                time.sleep(3.5)  # Respect free-tier 15 RPM limit cleanly
                role_2 = (
                    "Focus on the INSIDE VIEW & RED-TEAM CRITIQUE: carefully weigh the latest dated news headlines "
                    "above, structural breaks, recent policy/regulatory momentum, and concrete ways the base rate "
                    "could be wrong in either direction. Produce an independent probability estimate."
                )
                prompt_2 = self._build_prompt(q, research_notes=research_notes, role_instruction=role_2)
                try:
                    out_2, used_2 = self._call_gemini(
                        prompt_2,
                        use_search=False,
                        preferred_model=self.secondary_gemini_model,
                        temperature=0.4,
                        fallbacks=("gemini-3.1-flash-lite",),
                    )
                    parsed_outputs.append(_extract_json_block(out_2))
                    models_used.append(f"gemini:{used_2}(news-redteam)")
                except Exception as exc:
                    print(f"[WARN] Secondary ensemble pass skipped cleanly: {exc.__class__.__name__}")
            prompt = prompt_1
        else:
            prompt = self._build_prompt(q, research_notes=research_notes)

        # Cross-vendor 3rd brain (OpenRouter free/paid or Groq free tier)
        role_3 = (
            "Act as an independent NON-GOOGLE cross-vendor superforecaster and synthesis arbiter: "
            "critically audit both historical base rates and the latest dated news headlines above, "
            "watch for model-specific blind spots or framing bias, and produce a well-calibrated "
            "independent probability estimate."
        )
        prompt_3 = self._build_prompt(q, research_notes=research_notes, role_instruction=role_3)

        external_third_brain_ok = False
        if self.openrouter_api_key:
            try:
                out_or = self._call_openrouter(prompt_3)
                parsed_outputs.append(_extract_json_block(out_or))
                models_used.append(f"openrouter:{self.openrouter_model}(cross-vendor)")
                external_third_brain_ok = True
                print(f"[OK] Cross-vendor OpenRouter brain ({self.openrouter_model}) succeeded.")
            except Exception as exc:
                print(f"[INFO] OpenRouter pass skipped: {exc.__class__.__name__}")

        if self.groq_api_key:
            try:
                out_gq = self._call_groq(prompt_3)
                parsed_outputs.append(_extract_json_block(out_gq))
                models_used.append(f"groq:{self.groq_model}(cross-vendor)")
                external_third_brain_ok = True
                print(f"[OK] Cross-vendor Groq brain ({self.groq_model}) succeeded.")
            except Exception as exc:
                print(f"[INFO] Groq pass skipped: {exc.__class__.__name__}")

        if self.gemini_api_key and self.arbiter_model and not external_third_brain_ok:
            time.sleep(3.5)
            role_arbiter = (
                "Act as an independent GENERATION-4 CHIEF ARBITER & SUPERFORECASTER: "
                "critically audit both historical base rates and the latest dated news headlines above, "
                "check for cognitive biases, anchoring, or blind spots, and produce a distinct, "
                "rigorously calibrated probability estimate."
            )
            prompt_arbiter = self._build_prompt(q, research_notes=research_notes, role_instruction=role_arbiter)
            try:
                out_3, used_3 = self._call_gemini(
                    prompt_arbiter,
                    use_search=False,
                    preferred_model=self.arbiter_model,
                    temperature=0.3,
                    fallbacks=("gemma-4-31b-it",),
                )
                parsed_outputs.append(_extract_json_block(out_3))
                models_used.append(f"gen4-arbiter:{used_3}")
                print(f"[OK] Built-in 3rd brain ({used_3}) succeeded.")
            except Exception as exc:
                print(f"[INFO] Built-in 3rd brain skipped cleanly: {exc.__class__.__name__}")

        if not parsed_outputs:
            raise RuntimeError("All configured forecasting model passes failed")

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

        news_digest_lines = [
            ln for ln in free_web_notes.splitlines() if ln.startswith("- ") and not ln.startswith("- **")
        ][:4]
        news_digest_md = (
            "### Live News Digest Used\n" + "\n".join(news_digest_lines)
            if news_digest_lines
            else "### Live News Digest Used\n- No recent RSS headlines matched; relied on background knowledge and base rates."
        )

        rationale_md = "\n\n".join(
            [
                header,
                f"*Models used: {', '.join(models_used)} | Community prediction stripped prior to reasoning.*",
                news_digest_md,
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

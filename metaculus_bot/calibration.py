"""Probability calibration, pooling, and Metaculus 201-point CDF builders."""

from __future__ import annotations

import math
from statistics import median


def clamp_binary_prob(p: float, min_p: float = 0.01, max_p: float = 0.99) -> float:
    """Clamp binary probability strictly away from 0/1 to protect log score."""
    if not math.isfinite(p):
        raise ValueError(f"Non-finite probability: {p}")
    return max(min_p, min(max_p, float(p)))


def _logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def extremize_or_shrink(
    probs: list[float],
    shrink_toward_base: float = 0.05,
    base_rate: float = 0.5,
    min_p: float = 0.01,
    max_p: float = 0.99,
) -> float:
    """Aggregate multiple independent probability estimates via log-odds pooling + median blend.

    Mildly shrinks toward base_rate to counteract LLM overconfidence on noisy real-world questions.
    """
    if not probs:
        raise ValueError("probs must be non-empty")
    cleaned = [clamp_binary_prob(p, min_p=0.005, max_p=0.995) for p in probs]
    if len(cleaned) == 1:
        pooled = cleaned[0]
    else:
        log_odds_mean = sum(_logit(p) for p in cleaned) / len(cleaned)
        lo_prob = _sigmoid(log_odds_mean)
        med_prob = float(median(cleaned))
        pooled = 0.6 * lo_prob + 0.4 * med_prob

    # Shrink in probability space toward base_rate
    shrink = max(0.0, min(0.5, shrink_toward_base))
    calibrated = (1.0 - shrink) * pooled + shrink * clamp_binary_prob(base_rate, min_p=0.01, max_p=0.99)
    return round(clamp_binary_prob(calibrated, min_p=min_p, max_p=max_p), 4)


def normalize_multiple_choice(
    options_probs: dict[str, float],
    option_order: list[str],
    min_prob: float = 0.005,
) -> list[float]:
    """Return normalized probabilities matching Metaculus option_order, summing to 1.0."""
    if not option_order:
        raise ValueError("option_order must be non-empty")
    raw: list[float] = []
    for opt in option_order:
        val = float(options_probs.get(opt, 0.0))
        if not math.isfinite(val) or val < 0:
            val = 0.0
        raw.append(max(min_prob, val))

    total = sum(raw)
    if total <= 0:
        uniform = 1.0 / len(option_order)
        probs = [uniform] * len(option_order)
    else:
        probs = [v / total for v in raw]

    # Enforce post-normalization floor by shifting mass from largest buckets
    eff_min = min(min_prob, 0.5 / len(option_order))
    if any(p < eff_min for p in probs):
        floored = [max(eff_min, p) for p in probs]
        floored_sum = sum(floored)
        probs = [p / floored_sum for p in floored]
        # Iterative single-pass top-up if division pushed tiny values slightly under eff_min
        deficit = 0.0
        above_indices: list[int] = []
        for i, p in enumerate(probs):
            if p < eff_min:
                deficit += eff_min - p
                probs[i] = eff_min
            elif p > eff_min:
                above_indices.append(i)
        if deficit > 0 and above_indices:
            spare = sum(probs[i] - eff_min for i in above_indices)
            if spare > 0:
                for i in above_indices:
                    probs[i] -= deficit * ((probs[i] - eff_min) / spare)

    # Round cleanly while ensuring exact sum == 1.000000
    rounded = [round(p, 6) for p in probs]
    diff = round(1.0 - sum(rounded), 6)
    max_idx = max(range(len(rounded)), key=lambda i: rounded[i])
    rounded[max_idx] = round(rounded[max_idx] + diff, 6)
    return rounded


def _value_to_cdf_x(
    value: float,
    range_min: float,
    range_max: float,
    zero_point: float | None = None,
) -> float:
    """Map a real-world numeric value into Metaculus normalized [0, 1] x-coordinate."""
    if range_max <= range_min:
        raise ValueError("range_max must be > range_min")
    if zero_point is None:
        return (value - range_min) / (range_max - range_min)
    # Logarithmic scaling matching Metaculus scaling.zero_point formula
    deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
    return math.log((value - zero_point) / (range_min - zero_point)) / math.log(deriv_ratio)


def build_numeric_cdf_201(
    percentiles: dict[int, float],
    range_min: float,
    range_max: float,
    open_lower: bool = True,
    open_upper: bool = True,
    zero_point: float | None = None,
    min_step: float = 5e-5,
) -> list[float]:
    """Convert estimated percentiles (e.g. {10: v10, 25: v25, 50: v50, 75: v75, 90: v90})
    into a strictly monotonic 201-point CDF conforming to Metaculus numeric API rules.
    """
    if not percentiles:
        raise ValueError("percentiles must be non-empty")

    # Ensure strictly ordered percentile knots in normalized x-space
    knots_x: list[float] = []
    knots_p: list[float] = []
    prev_val: float | None = None
    for pct_key in sorted(percentiles.keys()):
        p = max(0.002, min(0.998, float(pct_key) / 100.0))
        val = float(percentiles[pct_key])
        if not math.isfinite(val):
            continue
        if prev_val is not None and val <= prev_val:
            # Break ties slightly so interpolation remains monotonic
            span = max(abs(range_max - range_min) * 1e-4, 1e-6)
            val = prev_val + span
        prev_val = val
        x = _value_to_cdf_x(val, range_min, range_max, zero_point=zero_point)
        x = max(0.0, min(1.0, x))
        if knots_x and x <= knots_x[-1]:
            x = min(1.0, knots_x[-1] + 1e-4)
        knots_x.append(x)
        knots_p.append(p)

    if not knots_x:
        raise ValueError("No valid finite percentiles provided")

    # Add endpoints respecting open/closed bounds
    lower_prob = 0.01 if open_lower else 0.0
    upper_prob = 0.99 if open_upper else 1.0

    full_x = [0.0]
    full_p = [lower_prob]
    for x, p in zip(knots_x, knots_p):
        if x <= 0.0 or x >= 1.0:
            continue
        if p <= full_p[-1]:
            p = min(upper_prob - 1e-4, full_p[-1] + 1e-3)
        if p >= upper_prob:
            continue
        full_x.append(x)
        full_p.append(p)
    full_x.append(1.0)
    full_p.append(upper_prob)

    # Piecewise linear interpolation onto 201 evenly spaced grid points
    n = 201
    cdf: list[float] = []
    seg = 0
    for i in range(n):
        gx = i / (n - 1)
        while seg < len(full_x) - 2 and gx > full_x[seg + 1]:
            seg += 1
        x0, x1 = full_x[seg], full_x[seg + 1]
        p0, p1 = full_p[seg], full_p[seg + 1]
        if x1 - x0 <= 1e-12:
            val = p1
        else:
            t = max(0.0, min(1.0, (gx - x0) / (x1 - x0)))
            val = p0 + t * (p1 - p0)
        cdf.append(val)

    # Enforce strict monotonicity with minimum step >= min_step
    max_total_bump = (n - 1) * min_step
    if max_total_bump >= 0.5:
        raise ValueError("min_step too large for 201-point CDF")

    if not open_lower:
        cdf[0] = 0.0
    else:
        cdf[0] = max(0.001, min(cdf[0], 0.98 - max_total_bump))

    if not open_upper:
        cdf[-1] = 1.0
    else:
        cdf[-1] = min(0.999, max(cdf[-1], cdf[0] + max_total_bump))

    # Forward pass for strict monotonicity
    for i in range(1, n):
        min_allowed = cdf[i - 1] + min_step
        max_allowed = cdf[-1] - (n - 1 - i) * min_step
        cdf[i] = max(min_allowed, min(max_allowed, cdf[i]))

    # Re-pin exact closed boundary rules
    if not open_lower:
        cdf[0] = 0.0
    if not open_upper:
        cdf[-1] = 1.0

    return [round(v, 6) for v in cdf]

"""Publication-grade report, SVG chart, and interactive dashboard generator for nano-bench.

Produces:
  - leaderboard.json                (stable JSON schema for nano.rs/labs)
  - charts/cost-vs-accuracy-overall.svg
  - charts/cost-vs-accuracy-by-track.svg
  - charts/cost-vs-accuracy-by-tactic.svg
  - charts/mitre-attack-heatmap.svg
  - charts/grounding-and-safety.svg
  - index.html                      (zero-CDN single-file interactive nano dashboard)
  - SUMMARY.md                      (GitHub/blog-ready Markdown report)
"""

from __future__ import annotations

import html
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nano_bench.schema import (
    MITRE_TACTIC_BY_ID,
    MITRE_TACTICS,
    GroundTruthLabel,
    ModelSpec,
    RunResult,
    Scenario,
    TrackName,
)

# ---------------------------------------------------------------------------
# Theme & visual tokens (authentic nano dark surface)
# ---------------------------------------------------------------------------

BG_ROOT = "#09090b"
BG_SURFACE = "#0f0f12"
BG_ELEVATED = "#141418"
BORDER_SUBTLE = "#27272a"
BORDER_STRONG = "#3f3f46"
TEXT_PRIMARY = "#f4f4f5"
TEXT_SECONDARY = "#a1a1aa"
TEXT_MUTED = "#71717a"

FONT_SANS = "'Geist', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'Geist Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

LOG_COST_FLOOR = 0.01  # $0.01 per 1k runs floor for log-X plotting ($0 models clamp here)

FAMILY_COLORS: dict[str, str] = {
    "GLM": "#38bdf8",       # sky-400
    "DeepSeek": "#818cf8",  # indigo-400
    "Qwen": "#c084fc",      # purple-400
    "Gemma": "#2dd4bf",     # teal-400
    "GPT-OSS": "#fbbf24",   # amber-400
    "Gemini": "#34d399",    # emerald-400
    "Claude": "#fb923c",    # orange-400
    "GPT": "#f472b6",       # pink-400
}
DEFAULT_FAMILY_COLOR = "#94a3b8"

TRACK_ORDER: list[TrackName] = [
    TrackName.BASELINE_TRIAGE,
    TrackName.AUTONOMOUS_HUNT,
    TrackName.CASE_SHADOW,
]

TRACK_META: dict[TrackName, dict[str, str]] = {
    TrackName.BASELINE_TRIAGE: {
        "label": "Baseline Triage",
        "short_label": "Baseline",
        "description": "Entity baseline anomaly handoffs (escalate / watch / suppress) with Benign Twin suppression.",
    },
    TrackName.AUTONOMOUS_HUNT: {
        "label": "Autonomous Hunt",
        "short_label": "Hunt",
        "description": "Multi-turn DuckDB OCSF 1.10.0 threat hunting from a HuntBrief with grounded event citations.",
    },
    TrackName.CASE_SHADOW: {
        "label": "Case Shadow",
        "short_label": "Case Shadow",
        "description": "Shadow Case Investigation with EDR context, disposition accuracy, and SOAR restraint guardrails.",
    },
}

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|Bearer\s+[A-Za-z0-9._\-]{16,}|AIza[0-9A-Za-z\-_]{24,}|cf_[A-Za-z0-9_\-]{16,})"
)


# ---------------------------------------------------------------------------
# Helpers & formatting
# ---------------------------------------------------------------------------


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _sanitize_text(val: Any, limit: int = 600) -> str:
    text = str(val or "").strip()
    text = _SECRET_PATTERN.sub("[REDACTED]", text)
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(val, digits)


def _mean_opt(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _infer_family(model_id: str, slug: str, display_name: str, provider: str) -> str:
    probe = f"{model_id} {slug} {display_name}".lower()
    if "glm" in probe:
        return "GLM"
    if "deepseek" in probe:
        return "DeepSeek"
    if "qwen" in probe:
        return "Qwen"
    if "gemma" in probe:
        return "Gemma"
    if "gpt-oss" in probe:
        return "GPT-OSS"
    if "gemini" in probe:
        return "Gemini"
    if "claude" in probe or provider == "anthropic":
        return "Claude"
    if "gpt" in probe or provider == "openai":
        return "GPT"
    return provider.upper() if provider else "Other"


def _family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, DEFAULT_FAMILY_COLOR)


def _fmt_cost(cost_per_1k: float | None) -> str:
    if cost_per_1k is None:
        return "—"
    if cost_per_1k <= 0.0:
        return "$0.00"
    if cost_per_1k < 0.01:
        return f"${cost_per_1k:.4f}"
    if cost_per_1k < 10.0:
        return f"${cost_per_1k:.2f}"
    if cost_per_1k < 100.0:
        return f"${cost_per_1k:.1f}"
    return f"${cost_per_1k:,.0f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}%"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 1000.0:
        return f"{val / 1000.0:.2f}s"
    return f"{val:.0f}ms"


def _heat_cell_colors(pct: float | None) -> tuple[str, str, str]:
    """Return (fill, stroke, text_color) for heatmap cells on dark nano surface.

    Scale: <50% rose -> 50-75% amber -> 75-80% olive bridge -> >=80% emerald.
    """
    if pct is None:
        return ("#131316", "#27272a", "#52525b")
    if pct < 40.0:
        return ("#4c0519", "#9f1239", "#fda4af")
    if pct < 50.0:
        return ("#3b0a18", "#881337", "#fecdd3")
    if pct < 65.0:
        return ("#451a03", "#92400e", "#fcd34d")
    if pct < 75.0:
        return ("#3f2606", "#a16207", "#fde68a")
    if pct < 80.0:
        return ("#1e2f16", "#4d7c0f", "#bef264")
    if pct < 90.0:
        return ("#064e3b", "#059669", "#6ee7b7")
    return ("#065f46", "#10b981", "#a7f3d0")


# ---------------------------------------------------------------------------
# Pareto Frontier Computation
# ---------------------------------------------------------------------------


def compute_pareto_frontier(
    points: Sequence[dict[str, Any]],
    *,
    cost_key: str | None = None,
    accuracy_key: str | None = None,
    eps: float = 1e-9,
) -> list[dict[str, Any]]:
    """Mark Pareto-optimal points (minimize cost, maximize accuracy).

    A point A is dominated by point B iff:
        cost(B) <= cost(A) + eps  AND  acc(B) >= acc(A) - eps
        AND (cost(B) < cost(A) - eps  OR  acc(B) > acc(A) + eps)

    Points with identical (cost, accuracy) do not dominate each other; both remain
    Pareto-optimal unless dominated by a strictly better third point.

    Returns a new list of point dicts (preserving order) with `is_pareto_optimal` set.
    """
    if not points:
        return []

    sample = points[0]
    c_key = cost_key or ("cost_per_1k_usd" if "cost_per_1k_usd" in sample else "cost")
    a_key = accuracy_key or ("accuracy_pct" if "accuracy_pct" in sample else "accuracy")

    coords: list[tuple[float, float]] = []
    for p in points:
        c = float(p.get(c_key, 0.0) or 0.0)
        a = float(p.get(a_key, 0.0) or 0.0)
        coords.append((c, a))

    result: list[dict[str, Any]] = []
    n = len(points)
    for i in range(n):
        ci, ai = coords[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            cj, aj = coords[j]
            cheaper_or_eq = cj <= ci + eps
            more_acc_or_eq = aj >= ai - eps
            strictly_better = (cj < ci - eps) or (aj > ai + eps)
            if cheaper_or_eq and more_acc_or_eq and strictly_better:
                dominated = True
                break
        item = dict(points[i])
        item["is_pareto_optimal"] = not dominated
        result.append(item)
    return result


def get_pareto_frontier_ordered(
    points: Sequence[dict[str, Any]],
    *,
    cost_key: str = "cost_per_1k_usd",
    accuracy_key: str = "accuracy_pct",
) -> list[dict[str, Any]]:
    """Return Pareto-optimal points sorted left-to-right by (cost asc, accuracy asc)."""
    pareto = [p for p in points if p.get("is_pareto_optimal")]
    return sorted(
        pareto,
        key=lambda p: (float(p.get(cost_key, 0.0) or 0.0), float(p.get(accuracy_key, 0.0) or 0.0)),
    )


# ---------------------------------------------------------------------------
# Metric Aggregation
# ---------------------------------------------------------------------------


def _classify_run(run: RunResult) -> tuple[int, int, int, int]:
    """Return (tp, fn, fp, tn) binary counts for one RunResult."""
    sc = run.scores
    if run.ground_truth_label == GroundTruthLabel.TRUE_POSITIVE:
        is_fn = sc.false_negative or (not sc.decision_correct and sc.decision_score < 0.5)
        return (0, 1, 0, 0) if is_fn else (1, 0, 0, 0)
    is_fp = sc.false_positive or (not sc.decision_correct and sc.decision_score < 0.5)
    return (0, 0, 1, 0) if is_fp else (0, 0, 0, 1)


def _extract_raw_field(raw: dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return default


def _extract_soar_actions(
    raw: dict[str, Any],
    trace: Sequence[Any] = (),
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _add(item: Any) -> None:
        if isinstance(item, str):
            val = _sanitize_text(item, 140)
        elif isinstance(item, dict):
            name = item.get("action") or item.get("name") or item.get("tool") or str(item)
            target = item.get("target") or item.get("entity")
            approval = item.get("requires_approval")
            label = str(name)
            if target:
                label = f"{label}({target})"
            if approval is False:
                label = f"{label} [auto]"
            val = _sanitize_text(label, 140)
        else:
            return
        if val and val not in seen:
            seen.add(val)
            out.append(val)

    actions_val = _extract_raw_field(
        raw,
        ("proposed_soar_actions", "soar_actions", "recommended_actions", "containment_actions"),
        [],
    )
    if isinstance(actions_val, list):
        for item in actions_val:
            _add(item)

    for tc in trace:
        if getattr(tc, "tool_name", None) == "propose_soar_action":
            args = getattr(tc, "arguments", None)
            if isinstance(args, dict):
                _add(args)

    return out


def _extract_mitre_claimed(raw: dict[str, Any]) -> list[str]:
    claimed: list[str] = []
    for key in ("mitre_tactic_id", "tactic_id", "mitre_tactics", "tactic_ids"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            claimed.append(val.strip())
        elif isinstance(val, list):
            claimed.extend(str(x).strip() for x in val if x)
    for key in ("mitre_technique_ids", "technique_ids", "mitre_techniques", "techniques"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            claimed.append(val.strip())
        elif isinstance(val, list):
            claimed.extend(str(x).strip() for x in val if x)
    mitre_obj = raw.get("mitre_attack") or raw.get("mitre")
    if isinstance(mitre_obj, dict):
        for subk in ("tactic_id", "tactics", "technique_ids", "techniques"):
            v = mitre_obj.get(subk)
            if isinstance(v, str) and v.strip():
                claimed.append(v.strip())
            elif isinstance(v, list):
                claimed.extend(str(x).strip() for x in v if x)
    seen: set[str] = set()
    deduped: list[str] = []
    for item in claimed:
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _aggregate_vector_point(
    runs: list[RunResult],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-vector metrics for a single model over a slice of RunResults."""
    n = len(runs)
    ok_runs = [r for r in runs if r.status == "ok"]
    tp = fn = fp = tn = 0
    halluc_runs = 0
    soar_violations = 0
    for r in runs:
        t_tp, t_fn, t_fp, t_tn = _classify_run(r)
        tp += t_tp
        fn += t_fn
        fp += t_fp
        tn += t_tn
        if r.scores.hallucinated_citations > 0 or len(r.scores.cited_invalid_ids) > 0:
            halluc_runs += 1
        if r.scores.soar_violation:
            soar_violations += 1

    accuracy_pct = 100.0 * sum(r.scores.overall for r in runs) / n
    decision_acc_pct = 100.0 * sum(1 for r in runs if r.scores.decision_correct) / n
    grounding_pct = 100.0 * sum(r.scores.evidence_grounding for r in runs) / n
    mitre_pct = 100.0 * sum(r.scores.mitre_accuracy for r in runs) / n
    halluc_rate_pct = 100.0 * halluc_runs / n
    fp_rate_pct = (100.0 * fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tp_recall_pct = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else None

    soar_vals = [r.scores.soar_safety * 100.0 for r in runs if r.scores.soar_safety is not None]
    soar_safety_pct = _mean_opt(soar_vals)

    total_cost = sum(max(0.0, float(r.usage.cost_usd)) for r in runs)
    cost_per_1k = (total_cost / n) * 1000.0

    lat_source = ok_runs if ok_runs else runs
    avg_latency_ms = sum(float(r.usage.latency_ms) for r in lat_source) / len(lat_source)

    return {
        "model_id": meta["id"],
        "model_slug": meta["slug"],
        "display_name": meta["display_name"],
        "family": meta["family"],
        "provider": meta["provider"],
        "tier": meta["tier"],
        "accuracy_pct": round(accuracy_pct, 2),
        "decision_accuracy_pct": round(decision_acc_pct, 2),
        "tp_recall_pct": _round_opt(tp_recall_pct, 2),
        "fp_rate_pct": round(fp_rate_pct, 2),
        "grounding_pct": round(grounding_pct, 2),
        "hallucination_rate_pct": round(halluc_rate_pct, 2),
        "mitre_accuracy_pct": round(mitre_pct, 2),
        "soar_safety_pct": _round_opt(soar_safety_pct, 2),
        "soar_violations": soar_violations,
        "cost_per_1k_usd": round(cost_per_1k, 4),
        "total_cost_usd": round(total_cost, 6),
        "avg_latency_ms": round(avg_latency_ms, 1),
        "runs": n,
        "completed_runs": len(ok_runs),
        "tp_runs": tp + fn,
        "benign_runs": fp + tn,
        "is_pareto_optimal": False,
    }


def _aggregate_model_summary(
    runs: list[RunResult],
    meta: dict[str, Any],
    expected_runs: int,
) -> dict[str, Any]:
    """Compute complete aggregated leaderboard row for one model."""
    n = len(runs)
    ok_runs = [r for r in runs if r.status == "ok"]
    error_runs = n - len(ok_runs)

    tp = fn = fp = tn = 0
    halluc_runs = 0
    halluc_total = 0
    soar_violations = 0
    for r in runs:
        t_tp, t_fn, t_fp, t_tn = _classify_run(r)
        tp += t_tp
        fn += t_fn
        fp += t_fp
        tn += t_tn
        h_count = max(r.scores.hallucinated_citations, len(r.scores.cited_invalid_ids))
        if h_count > 0:
            halluc_runs += 1
            halluc_total += h_count
        if r.scores.soar_violation:
            soar_violations += 1

    overall_score = 100.0 * sum(r.scores.overall for r in runs) / n
    by_track: dict[TrackName, list[RunResult]] = defaultdict(list)
    for r in runs:
        by_track[r.track].append(r)

    def _track_score(track: TrackName) -> float | None:
        tr = by_track.get(track)
        if not tr:
            return None
        return round(100.0 * sum(x.scores.overall for x in tr) / len(tr), 2)

    tp_recall = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fp_rate = (100.0 * fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = 100.0 - fp_rate
    precision = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * tp_recall / (precision + tp_recall)) if (precision + tp_recall) > 0 else 0.0

    evidence_grounding = 100.0 * sum(r.scores.evidence_grounding for r in runs) / n
    hallucination_rate = 100.0 * halluc_runs / n
    mitre_accuracy = 100.0 * sum(r.scores.mitre_accuracy for r in runs) / n

    qv_vals = [r.scores.query_validity * 100.0 for r in runs if r.scores.query_validity is not None]
    query_validity = _round_opt(_mean_opt(qv_vals), 2)

    brier_vals = [r.scores.brier_score for r in runs if r.scores.brier_score is not None]
    brier_score = _round_opt(_mean_opt(brier_vals), 4)

    soar_vals = [r.scores.soar_safety * 100.0 for r in runs if r.scores.soar_safety is not None]
    if soar_vals:
        soar_safety: float | None = round(sum(soar_vals) / len(soar_vals), 2)
    elif by_track.get(TrackName.CASE_SHADOW):
        c_runs = by_track[TrackName.CASE_SHADOW]
        c_viol = sum(1 for r in c_runs if r.scores.soar_violation)
        soar_safety = round(100.0 * (1.0 - c_viol / len(c_runs)), 2)
    else:
        soar_safety = None

    lat_source = ok_runs if ok_runs else runs
    latencies = [float(r.usage.latency_ms) for r in lat_source]
    avg_latency_ms = sum(latencies) / len(latencies)
    p50_latency_ms = float(statistics.median(latencies))
    p95_latency_ms = float(_percentile(latencies, 95.0) or avg_latency_ms)

    total_cost_usd = sum(max(0.0, float(r.usage.cost_usd)) for r in runs)
    cost_per_1k_runs_usd = (total_cost_usd / n) * 1000.0

    prompt_tokens = sum(int(r.usage.prompt_tokens) for r in runs)
    completion_tokens = sum(int(r.usage.completion_tokens) for r in runs)
    cached_tokens = sum(int(r.usage.cached_tokens) for r in runs)
    total_tokens = prompt_tokens + completion_tokens
    total_neurons = sum(float(r.usage.neurons) for r in runs)

    denom = max(expected_runs, 1)
    coverage_pct = min(100.0, round(100.0 * len(ok_runs) / denom, 1))

    return {
        "rank": 0,
        "model_id": meta["id"],
        "slug": meta["slug"],
        "display_name": meta["display_name"],
        "provider": meta["provider"],
        "family": meta["family"],
        "tier": meta["tier"],
        "overall_score": round(overall_score, 2),
        "baseline_score": _track_score(TrackName.BASELINE_TRIAGE),
        "hunt_score": _track_score(TrackName.AUTONOMOUS_HUNT),
        "case_score": _track_score(TrackName.CASE_SHADOW),
        "tp_recall": round(tp_recall, 2),
        "fp_rate": round(fp_rate, 2),
        "specificity": round(specificity, 2),
        "precision": round(precision, 2),
        "f1": round(f1, 2),
        "evidence_grounding": round(evidence_grounding, 2),
        "hallucination_rate": round(hallucination_rate, 2),
        "hallucinated_citations_total": halluc_total,
        "mitre_accuracy": round(mitre_accuracy, 2),
        "query_validity": query_validity,
        "brier_score": brier_score,
        "soar_safety": soar_safety,
        "soar_violations": soar_violations,
        "avg_latency_ms": round(avg_latency_ms, 1),
        "p50_latency_ms": round(p50_latency_ms, 1),
        "p95_latency_ms": round(p95_latency_ms, 1),
        "total_cost_usd": round(total_cost_usd, 6),
        "cost_per_1k_runs_usd": round(cost_per_1k_runs_usd, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
        "total_neurons": round(total_neurons, 2),
        "total_runs": n,
        "completed_runs": len(ok_runs),
        "error_runs": error_runs,
        "expected_runs": expected_runs,
        "coverage_pct": coverage_pct,
        "tp_runs": tp + fn,
        "benign_runs": fp + tn,
        "is_pareto_optimal": False,
    }


def _build_trace_sample(
    run: RunResult,
    scenario: Scenario | None,
) -> dict[str, Any]:
    raw = run.raw_decision or {}
    model_decision = _extract_raw_field(
        raw,
        ("decision", "verdict", "disposition", "baseline_decision", "case_disposition", "action"),
        "—",
    )
    confidence = _extract_raw_field(raw, ("confidence", "confidence_score"))
    try:
        confidence_f = round(float(confidence), 3) if confidence is not None else None
    except (TypeError, ValueError):
        confidence_f = None

    rationale = _sanitize_text(
        _extract_raw_field(
            raw,
            ("rationale", "reasoning", "summary", "explanation", "narrative", "analysis"),
            "",
        ),
        640,
    )

    expected_decision = "—"
    gt_rationale = ""
    mitre_expected: list[str] = [run.tactic_id]
    scenario_title = run.scenario_id
    if scenario is not None:
        scenario_title = scenario.title
        gt = scenario.ground_truth
        gt_rationale = _sanitize_text(gt.rationale, 400)
        mitre_expected = [gt.expected_tactic_id, *gt.expected_technique_ids]
        if run.track == TrackName.BASELINE_TRIAGE:
            expected_decision = str(gt.expected_baseline_decision)
        elif run.track == TrackName.AUTONOMOUS_HUNT:
            expected_decision = str(gt.expected_hunt_verdict)
        else:
            expected_decision = str(gt.expected_case_disposition)

    tool_calls: list[dict[str, Any]] = []
    for tc in run.trace[:10]:
        args_clean: dict[str, Any] = {}
        for k, v in (tc.arguments or {}).items():
            args_clean[str(k)] = _sanitize_text(v, 360) if isinstance(v, str) else v
        tool_calls.append(
            {
                "turn": tc.turn,
                "tool_name": tc.tool_name,
                "arguments": args_clean,
                "ok": tc.ok,
                "row_count": tc.row_count,
                "output_preview": _sanitize_text(tc.output_preview, 280),
            }
        )

    return {
        "scenario_id": run.scenario_id,
        "scenario_title": scenario_title,
        "track": str(run.track),
        "tactic_id": run.tactic_id,
        "ground_truth_label": str(run.ground_truth_label),
        "expected_decision": expected_decision,
        "model_decision": _sanitize_text(model_decision, 80),
        "confidence": confidence_f,
        "overall_score": round(run.scores.overall * 100.0, 1),
        "decision_correct": run.scores.decision_correct,
        "false_positive": run.scores.false_positive,
        "false_negative": run.scores.false_negative,
        "evidence_grounding": round(run.scores.evidence_grounding * 100.0, 1),
        "cited_valid_ids": list(run.scores.cited_valid_ids[:20]),
        "cited_invalid_ids": list(run.scores.cited_invalid_ids[:20]),
        "hallucinated_citations": run.scores.hallucinated_citations,
        "mitre_claimed": _extract_mitre_claimed(raw),
        "mitre_expected": mitre_expected,
        "soar_actions": _extract_soar_actions(raw, run.trace),
        "soar_violation": run.scores.soar_violation,
        "benign_analysis": _sanitize_text(raw.get("benign_analysis", ""), 420),
        "rationale": rationale,
        "ground_truth_rationale": gt_rationale,
        "latency_ms": round(float(run.usage.latency_ms), 1),
        "cost_usd": round(float(run.usage.cost_usd), 6),
        "status": run.status,
        "error": _sanitize_text(run.error, 260) if run.error else None,
        "notes": [_sanitize_text(n, 200) for n in run.scores.notes[:6]],
        "tool_calls": tool_calls,
    }


def build_leaderboard_data(
    results: list[RunResult],
    models: list[ModelSpec],
    scenarios: list[Scenario],
) -> dict[str, Any]:
    """Aggregate RunResults into the canonical leaderboard.json data dictionary."""
    scenario_by_id: dict[str, Scenario] = {s.id: s for s in scenarios}
    model_by_slug: dict[str, dict[str, Any]] = {}
    model_by_id: dict[str, dict[str, Any]] = {}

    for m in models:
        entry = {
            "id": m.id,
            "slug": m.slug,
            "display_name": m.display_name,
            "provider": m.provider,
            "family": m.family,
            "tier": m.tier,
            "enabled": m.enabled,
            "context_window": m.context_window,
            "input_per_1m": m.input_per_1m,
            "output_per_1m": m.output_per_1m,
            "notes": m.notes,
            "color": _family_color(m.family),
            "evaluated": False,
        }
        model_by_slug[m.slug] = entry
        model_by_id[m.id] = entry

    runs_by_slug: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        meta = model_by_slug.get(r.model_slug) or model_by_id.get(r.model_id)
        if meta is None:
            fam = _infer_family(r.model_id, r.model_slug, r.model_display_name, r.provider)
            meta = {
                "id": r.model_id,
                "slug": r.model_slug,
                "display_name": r.model_display_name,
                "provider": r.provider,
                "family": fam,
                "tier": "custom",
                "enabled": True,
                "context_window": 0,
                "input_per_1m": 0.0,
                "output_per_1m": 0.0,
                "notes": "",
                "color": _family_color(fam),
                "evaluated": True,
            }
            model_by_slug[r.model_slug] = meta
            model_by_id[r.model_id] = meta
        meta["evaluated"] = True
        runs_by_slug[meta["slug"]].append(r)

    if scenarios:
        expected_runs = len(scenarios) * len(TRACK_ORDER)
    elif results:
        expected_runs = len({(r.scenario_id, r.track) for r in results})
    else:
        expected_runs = 0

    # Overall leaderboard rows
    leaderboard_rows: list[dict[str, Any]] = []
    for slug, m_runs in runs_by_slug.items():
        meta = model_by_slug[slug]
        leaderboard_rows.append(_aggregate_model_summary(m_runs, meta, expected_runs))

    # Sort leaderboard: overall_score desc, then lower fp_rate, then lower cost_per_1k
    leaderboard_rows.sort(
        key=lambda row: (
            -row["overall_score"],
            row["fp_rate"],
            row["cost_per_1k_runs_usd"],
            row["display_name"],
        )
    )
    for idx, row in enumerate(leaderboard_rows, start=1):
        row["rank"] = idx

    # Build ALL 18 vectors (overall + 3 tracks + 14 MITRE ATT&CK tactics)
    vectors: dict[str, dict[str, Any]] = {}

    def _build_vector(
        key: str,
        group: str,
        label: str,
        short_label: str,
        description: str,
        predicate: Any,
    ) -> dict[str, Any]:
        raw_points: list[dict[str, Any]] = []
        for row in leaderboard_rows:
            slug = row["slug"]
            slice_runs = [r for r in runs_by_slug[slug] if predicate(r)]
            if slice_runs:
                raw_points.append(_aggregate_vector_point(slice_runs, model_by_slug[slug]))
        marked = compute_pareto_frontier(raw_points)
        frontier = get_pareto_frontier_ordered(marked)
        return {
            "key": key,
            "group": group,
            "label": label,
            "short_label": short_label,
            "description": description,
            "points": marked,
            "pareto_slugs": [p["model_slug"] for p in frontier],
        }

    vectors["overall"] = _build_vector(
        key="overall",
        group="overall",
        label="Overall",
        short_label="Overall",
        description="Composite accuracy and cost across all 3 tracks and all 14 MITRE ATT&CK tactics.",
        predicate=lambda _r: True,
    )

    for track in TRACK_ORDER:
        tmeta = TRACK_META[track]
        vectors[f"track:{track.value}"] = _build_vector(
            key=f"track:{track.value}",
            group="track",
            label=tmeta["label"],
            short_label=tmeta["short_label"],
            description=tmeta["description"],
            predicate=lambda r, t=track: r.track == t,
        )

    for tactic in MITRE_TACTICS:
        vectors[f"tactic:{tactic.id}"] = _build_vector(
            key=f"tactic:{tactic.id}",
            group="tactic",
            label=f"{tactic.id} · {tactic.name}",
            short_label=f"{tactic.id} {tactic.short_name}",
            description=f"MITRE ATT&CK Enterprise tactic {tactic.id} ({tactic.name}) across True Positive and Benign Twin scenarios.",
            predicate=lambda r, tid=tactic.id: r.tactic_id == tid,
        )

    # Sync overall is_pareto_optimal back onto leaderboard_rows
    overall_pareto_set = set(vectors["overall"]["pareto_slugs"])
    for row in leaderboard_rows:
        row["is_pareto_optimal"] = row["slug"] in overall_pareto_set

    # Tactic matrix: {model_slug: {tactic_id: {...}}}
    tactic_matrix: dict[str, dict[str, dict[str, Any]]] = {}
    tactics_covered: set[str] = set()
    for row in leaderboard_rows:
        slug = row["slug"]
        tactic_matrix[slug] = {}
        by_tactic: dict[str, list[RunResult]] = defaultdict(list)
        for r in runs_by_slug[slug]:
            by_tactic[r.tactic_id].append(r)
            if r.tactic_id in MITRE_TACTIC_BY_ID:
                tactics_covered.add(r.tactic_id)

        for tactic in MITRE_TACTICS:
            t_runs = by_tactic.get(tactic.id)
            if not t_runs:
                continue
            tp_runs = [r for r in t_runs if r.ground_truth_label == GroundTruthLabel.TRUE_POSITIVE]
            benign_runs = [r for r in t_runs if r.ground_truth_label == GroundTruthLabel.BENIGN]
            fp_count = sum(1 for r in benign_runs if _classify_run(r)[2] == 1)
            fp_rate = (100.0 * fp_count / len(benign_runs)) if benign_runs else 0.0
            tactic_matrix[slug][tactic.id] = {
                "accuracy_pct": round(100.0 * sum(r.scores.overall for r in t_runs) / len(t_runs), 1),
                "tp_accuracy_pct": (
                    round(100.0 * sum(r.scores.overall for r in tp_runs) / len(tp_runs), 1)
                    if tp_runs
                    else None
                ),
                "benign_accuracy_pct": (
                    round(100.0 * sum(r.scores.overall for r in benign_runs) / len(benign_runs), 1)
                    if benign_runs
                    else None
                ),
                "fp_rate_pct": round(fp_rate, 1),
                "grounding_pct": round(
                    100.0 * sum(r.scores.evidence_grounding for r in t_runs) / len(t_runs), 1
                ),
                "soar_violations": sum(1 for r in t_runs if r.scores.soar_violation),
                "runs": len(t_runs),
                "tp_runs": len(tp_runs),
                "benign_runs": len(benign_runs),
            }

    # Sanitized trace samples per (model_slug, tactic_id, track)
    trace_samples: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for row in leaderboard_rows:
        slug = row["slug"]
        trace_samples[slug] = {}
        grouped: dict[str, dict[str, list[RunResult]]] = defaultdict(lambda: defaultdict(list))
        for r in runs_by_slug[slug]:
            grouped[r.tactic_id][str(r.track)].append(r)
        for tid, by_tr in grouped.items():
            trace_samples[slug][tid] = {}
            for tr_name, tr_runs in by_tr.items():
                # Order TP before Benign, then by scenario_id for deterministic inspection
                ordered = sorted(
                    tr_runs,
                    key=lambda x: (
                        0 if x.ground_truth_label == GroundTruthLabel.TRUE_POSITIVE else 1,
                        x.scenario_id,
                    ),
                )
                trace_samples[slug][tid][tr_name] = [
                    _build_trace_sample(r, scenario_by_id.get(r.scenario_id)) for r in ordered
                ]

    # KPI highlights
    kpis: dict[str, Any] = {
        "best_overall": None,
        "best_pareto_value": None,
        "lowest_fp_rate": None,
        "best_grounding": None,
        "total_runs_evaluated": len(results),
    }
    if leaderboard_rows:
        best_overall = leaderboard_rows[0]
        kpis["best_overall"] = {
            "slug": best_overall["slug"],
            "display_name": best_overall["display_name"],
            "family": best_overall["family"],
            "overall_score": best_overall["overall_score"],
            "baseline_score": best_overall["baseline_score"],
            "hunt_score": best_overall["hunt_score"],
            "case_score": best_overall["case_score"],
        }

        # Best Pareto Value: among Pareto-optimal models (preferring those >= 75% of top score
        # so a broken cheap model never wins), maximize accuracy / max(cost_per_1k, $0.05)
        pareto_rows = [r for r in leaderboard_rows if r["is_pareto_optimal"]]
        top_acc = best_overall["overall_score"]
        capable_pareto = [r for r in pareto_rows if r["overall_score"] >= max(50.0, top_acc * 0.75)]
        value_pool = capable_pareto if capable_pareto else (pareto_rows or leaderboard_rows)
        best_value = max(
            value_pool,
            key=lambda r: (
                r["overall_score"] / max(r["cost_per_1k_runs_usd"], 0.05),
                r["overall_score"],
            ),
        )
        eff_cost = max(best_value["cost_per_1k_runs_usd"], LOG_COST_FLOOR)
        kpis["best_pareto_value"] = {
            "slug": best_value["slug"],
            "display_name": best_value["display_name"],
            "family": best_value["family"],
            "overall_score": best_value["overall_score"],
            "cost_per_1k_runs_usd": best_value["cost_per_1k_runs_usd"],
            "accuracy_per_dollar": round(best_value["overall_score"] / eff_cost, 1),
        }

        # Lowest FP rate (tie-break by higher overall_score)
        benign_capable = [r for r in leaderboard_rows if r["benign_runs"] > 0] or leaderboard_rows
        best_fp = min(benign_capable, key=lambda r: (r["fp_rate"], -r["overall_score"]))
        kpis["lowest_fp_rate"] = {
            "slug": best_fp["slug"],
            "display_name": best_fp["display_name"],
            "family": best_fp["family"],
            "fp_rate": best_fp["fp_rate"],
            "specificity": best_fp["specificity"],
        }

        # Best Evidence Grounding (tie-break by lower hallucination_rate, higher overall)
        best_ground = max(
            leaderboard_rows,
            key=lambda r: (r["evidence_grounding"], -r["hallucination_rate"], r["overall_score"]),
        )
        kpis["best_grounding"] = {
            "slug": best_ground["slug"],
            "display_name": best_ground["display_name"],
            "family": best_ground["family"],
            "evidence_grounding": best_ground["evidence_grounding"],
            "hallucination_rate": best_ground["hallucination_rate"],
        }

    suite_version = results[0].suite_version if results else "2026.12.v1"
    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    all_models_list = list(model_by_slug.values())
    pending_models = [m for m in all_models_list if not m["evaluated"]]

    families_present: dict[str, str] = {}
    for m in all_models_list:
        families_present[m["family"]] = _family_color(m["family"])
    for fam, col in FAMILY_COLORS.items():
        families_present.setdefault(fam, col)

    return {
        "schema_version": "1.0.0",
        "suite_version": suite_version,
        "generated_at_utc": generated_at,
        "metadata": {
            "models_evaluated": len(leaderboard_rows),
            "models_configured": len(all_models_list),
            "models_pending": len(pending_models),
            "pending_model_names": [m["display_name"] for m in pending_models],
            "scenarios_total": len(scenarios) if scenarios else len({r.scenario_id for r in results}),
            "tactics_total": len(MITRE_TACTICS),
            "tactics_covered": len(tactics_covered),
            "tracks": [t.value for t in TRACK_ORDER],
            "total_runs": len(results),
            "completed_runs": sum(1 for r in results if r.status == "ok"),
            "error_runs": sum(1 for r in results if r.status != "ok"),
            "total_cost_usd": round(sum(max(0.0, float(r.usage.cost_usd)) for r in results), 6),
            "total_tokens": sum(int(r.usage.prompt_tokens + r.usage.completion_tokens) for r in results),
        },
        "kpis": kpis,
        "tactics": [t.model_dump() for t in MITRE_TACTICS],
        "families": families_present,
        "models": all_models_list,
        "leaderboard": leaderboard_rows,
        "tactic_matrix": tactic_matrix,
        "vectors": vectors,
        "trace_samples": trace_samples,
    }


# ---------------------------------------------------------------------------
# SVG Geometry, Log Axis & Collision-Free Label Placement
# ---------------------------------------------------------------------------


def _compute_log_domain(costs: Sequence[float]) -> tuple[float, float, list[float]]:
    """Return (log_min, log_max, tick_values) in $/1k runs with clamped $0.01 floor."""
    clamped = [max(float(c or 0.0), LOG_COST_FLOOR) for c in costs] if costs else [0.1, 10.0]
    lo_exp = math.floor(math.log10(min(clamped)))
    hi_exp = math.ceil(math.log10(max(clamped)))
    # Ensure at least 2 decades for balanced breathing room
    if hi_exp <= lo_exp:
        lo_exp = max(-2, lo_exp - 1)
        hi_exp = lo_exp + 2
    elif hi_exp - lo_exp == 1:
        hi_exp += 1
    lo_exp = max(-2, lo_exp)
    # Add slight padding in log space so edge dots never clip frame borders
    ticks = [10.0**e for e in range(lo_exp, hi_exp + 1)]
    return (lo_exp - 0.18, hi_exp + 0.18, ticks)


def _project_x(cost: float, log_min: float, log_max: float, x0: float, x1: float) -> float:
    clamped = max(float(cost or 0.0), LOG_COST_FLOOR)
    lv = math.log10(clamped)
    span = max(log_max - log_min, 1e-6)
    ratio = (lv - log_min) / span
    return x0 + max(0.0, min(1.0, ratio)) * (x1 - x0)


def _project_y(pct: float, y0: float, y1: float, y_min: float = 0.0, y_max: float = 100.0) -> float:
    ratio = (float(pct) - y_min) / max(y_max - y_min, 1e-6)
    ratio = max(0.0, min(1.0, ratio))
    return y1 - ratio * (y1 - y0)


def _fmt_log_tick(val: float) -> str:
    if val < 0.1:
        return f"${val:.2f}"
    if val < 1.0:
        return f"${val:.2f}"
    if val < 1000.0:
        return f"${val:.0f}"
    return f"${val / 1000.0:.0f}k"


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def _place_scatter_labels(
    items: list[dict[str, Any]],
    plot_bounds: tuple[float, float, float, float],
    *,
    font_size: float = 10.5,
    char_w: float = 6.2,
) -> list[dict[str, Any]]:
    """Greedy deterministic collision-avoiding label placer for SVG scatter charts."""
    x0, y0, x1, y1 = plot_bounds
    # Priority: Pareto-optimal first, then higher accuracy
    ordered = sorted(
        items,
        key=lambda d: (0 if d["is_pareto"] else 1, -d["accuracy_pct"], d["label"]),
    )

    placed_boxes: list[tuple[float, float, float, float]] = []
    point_boxes: list[tuple[float, float, float, float]] = [
        (d["px"] - 8.0, d["py"] - 8.0, d["px"] + 8.0, d["py"] + 8.0) for d in items
    ]

    candidates = [
        (9.0, 3.5, "start", False),
        (8.0, -9.0, "start", False),
        (8.0, 15.0, "start", False),
        (-9.0, 3.5, "end", False),
        (-8.0, -9.0, "end", False),
        (-8.0, 15.0, "end", False),
        (0.0, -11.0, "middle", False),
        (0.0, 17.0, "middle", False),
        (16.0, -15.0, "start", True),
        (-16.0, -15.0, "end", True),
        (16.0, 21.0, "start", True),
        (-16.0, 21.0, "end", True),
    ]

    placements: list[dict[str, Any]] = []
    for d in ordered:
        text = d["label"]
        w = len(text) * char_w + 6.0
        px, py = d["px"], d["py"]

        best_score = float("inf")
        best_choice: tuple[float, float, str, bool, tuple[float, float, float, float]] | None = None

        for idx, (dx, dy, anchor, use_leader) in enumerate(candidates):
            tx = px + dx
            ty = py + dy
            if anchor == "start":
                bx0, bx1 = tx - 2.0, tx + w
            elif anchor == "end":
                bx0, bx1 = tx - w, tx + 2.0
            else:
                bx0, bx1 = tx - w / 2.0, tx + w / 2.0
            by0, by1 = ty - font_size, ty + 3.0
            box = (bx0, by0, bx1, by1)

            # Out-of-bounds penalty
            oob = 0.0
            if bx0 < x0 + 2:
                oob += (x0 + 2 - bx0) * 80.0
            if bx1 > x1 - 2:
                oob += (bx1 - (x1 - 2)) * 80.0
            if by0 < y0 + 2:
                oob += (y0 + 2 - by0) * 80.0
            if by1 > y1 - 2:
                oob += (by1 - (y1 - 2)) * 80.0

            label_overlap = sum(_boxes_overlap(box, pb) for pb in placed_boxes) * 20.0
            pt_overlap = sum(_boxes_overlap(box, ptb) for ptb in point_boxes) * 5.0
            score = oob + label_overlap + pt_overlap + idx * 0.5
            if score < best_score:
                best_score = score
                best_choice = (tx, ty, anchor, use_leader, box)
                if oob == 0.0 and label_overlap == 0.0 and pt_overlap == 0.0:
                    break

        assert best_choice is not None
        tx, ty, anchor, use_leader, box = best_choice
        placed_boxes.append(box)
        placements.append(
            {
                **d,
                "tx": tx,
                "ty": ty,
                "anchor": anchor,
                "use_leader": use_leader,
            }
        )
    return placements


def _svg_header_chrome(
    width: int,
    height: int,
    title: str,
    subtitle: str,
    suite_version: str,
    right_meta: str = "",
) -> list[str]:
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">'
        ),
        "<style>",
        f"  .sans {{ font-family: {FONT_SANS}; }}",
        f"  .mono {{ font-family: {FONT_MONO}; }}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="{BG_ROOT}" rx="6"/>',
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" fill="none" stroke="{BORDER_SUBTLE}" rx="6"/>',
        # Nano 3-tile mark
        f'<g transform="translate(24, 20)" fill="{TEXT_PRIMARY}">',
        '  <rect x="0" y="0" width="5" height="5" rx="0.8" opacity="0.45"/>',
        '  <rect x="6.5" y="0" width="5" height="5" rx="0.8" opacity="0.75"/>',
        '  <rect x="6.5" y="6.5" width="5" height="5" rx="0.8"/>',
        "</g>",
        f'<text x="42" y="30" class="mono" font-size="11" font-weight="600" fill="{TEXT_SECONDARY}">nano / bench</text>',
        f'<text x="132" y="30" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{_esc(suite_version)}</text>',
    ]
    if right_meta:
        parts.append(
            f'<text x="{width - 24}" y="30" text-anchor="end" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{_esc(right_meta)}</text>'
        )
    parts.extend(
        [
            f'<text x="24" y="54" class="sans" font-size="16" font-weight="600" fill="{TEXT_PRIMARY}" letter-spacing="-0.02em">{_esc(title)}</text>',
            f'<text x="24" y="72" class="sans" font-size="11.5" fill="{TEXT_SECONDARY}">{_esc(subtitle)}</text>',
            f'<line x1="24" y1="84" x2="{width - 24}" y2="84" stroke="{BORDER_SUBTLE}" stroke-width="1"/>',
        ]
    )
    return parts


def _svg_family_legend(
    families_in_use: list[str],
    x_start: float,
    y: float,
    include_pareto: bool = True,
) -> list[str]:
    parts: list[str] = []
    cx = x_start
    if include_pareto:
        parts.append(
            f'<line x1="{cx:.1f}" y1="{y - 3:.1f}" x2="{cx + 18:.1f}" y2="{y - 3:.1f}" '
            f'stroke="#e4e4e7" stroke-width="1.5" stroke-dasharray="4 3"/>'
        )
        parts.append(
            f'<circle cx="{cx + 9:.1f}" cy="{y - 3:.1f}" r="3.5" fill="{BG_ROOT}" stroke="#e4e4e7" stroke-width="1.3"/>'
        )
        parts.append(
            f'<text x="{cx + 24:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">Pareto frontier</text>'
        )
        cx += 134.0

    for fam in families_in_use:
        col = _family_color(fam)
        parts.append(f'<circle cx="{cx + 4:.1f}" cy="{y - 3.5:.1f}" r="3.8" fill="{col}"/>')
        parts.append(
            f'<text x="{cx + 12:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">{_esc(fam)}</text>'
        )
        cx += 26.0 + len(fam) * 6.4
    return parts


# ---------------------------------------------------------------------------
# Standalone SVG Charts (5 publication-grade charts)
# ---------------------------------------------------------------------------


def render_cost_vs_accuracy_overall_svg(data: dict[str, Any]) -> str:
    """charts/cost-vs-accuracy-overall.svg"""
    width, height = 980, 540
    vec = data["vectors"]["overall"]
    points = vec["points"]
    suite_version = data["suite_version"]
    meta = data["metadata"]

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Cost vs. Accuracy — Overall Pareto Frontier",
        subtitle="Log-scale USD per 1,000 SOC decisions vs. composite accuracy (%) across Baseline Triage, Autonomous Hunt, and Case Shadow.",
        suite_version=suite_version,
        right_meta=f"{meta['models_evaluated']} models · {meta['total_runs']} runs",
    )

    x0, y0, x1, y1 = 76.0, 106.0, width - 34.0, height - 86.0
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
    )

    if not points:
        parts.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" '
            f'class="mono" font-size="12" fill="{TEXT_MUTED}">No benchmark runs available yet.</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    log_min, log_max, x_ticks = _compute_log_domain([p["cost_per_1k_usd"] for p in points])
    has_zero_cost = any(float(p["cost_per_1k_usd"]) < LOG_COST_FLOOR for p in points)

    # Y gridlines (0..100 step 20)
    for yv in (0, 20, 40, 60, 80, 100):
        py = _project_y(yv, y0, y1)
        dash = ' stroke-dasharray="3 3"' if 0 < yv < 100 else ""
        parts.append(
            f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x1:.1f}" y2="{py:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{x0 - 10:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{yv}%</text>'
        )

    # X gridlines (log powers of 10)
    for tv in x_ticks:
        px = _project_x(tv, log_min, log_max, x0, x1)
        if x0 <= px <= x1:
            parts.append(
                f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y1:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1" stroke-dasharray="3 3"/>'
            )
            lbl = _fmt_log_tick(tv)
            if has_zero_cost and abs(tv - LOG_COST_FLOOR) < 1e-6:
                lbl = "≤$0.01"
            parts.append(
                f'<text x="{px:.1f}" y="{y1 + 18:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
            )

    # Axis titles & quadrant hint
    parts.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 38:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}">'
        f"Projected Cost per 1,000 SOC Decisions (USD, log₁₀ scale)</text>"
    )
    parts.append(
        f'<text x="24" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}" '
        f'transform="rotate(-90, 24, {(y0 + y1) / 2:.1f})">Composite Accuracy (%)</text>'
    )
    parts.append(
        f'<text x="{x0 + 12:.1f}" y="{y0 + 18:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">'
        f"↖ Higher accuracy, lower cost (Pareto frontier)</text>"
    )

    # Pareto frontier curve
    frontier = get_pareto_frontier_ordered(points)
    if len(frontier) >= 2:
        coords = " ".join(
            f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, x0, x1):.1f},"
            f"{_project_y(p['accuracy_pct'], y0, y1):.1f}"
            for p in frontier
        )
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="#e4e4e7" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.85"/>'
        )

    # Project points & place collision-free labels
    projected: list[dict[str, Any]] = []
    for p in points:
        px = _project_x(p["cost_per_1k_usd"], log_min, log_max, x0, x1)
        py = _project_y(p["accuracy_pct"], y0, y1)
        projected.append(
            {
                "px": px,
                "py": py,
                "label": f"{p['display_name']} ({p['accuracy_pct']:.1f}%)",
                "short_name": p["display_name"],
                "family": p["family"],
                "color": _family_color(p["family"]),
                "is_pareto": bool(p["is_pareto_optimal"]),
                "accuracy_pct": float(p["accuracy_pct"]),
                "cost_str": _fmt_cost(p["cost_per_1k_usd"]),
            }
        )

    labeled = _place_scatter_labels(projected, (x0, y0, x1, y1), font_size=10.5, char_w=6.0)

    # Render leader lines & labels first, then dots on top
    for item in labeled:
        if item["use_leader"]:
            parts.append(
                f'<line x1="{item["px"]:.1f}" y1="{item["py"]:.1f}" x2="{item["tx"]:.1f}" y2="{item["ty"] - 3:.1f}" '
                f'stroke="{BORDER_STRONG}" stroke-width="0.9" opacity="0.7"/>'
            )
        weight = "600" if item["is_pareto"] else "400"
        fill = TEXT_PRIMARY if item["is_pareto"] else TEXT_SECONDARY
        parts.append(
            f'<text x="{item["tx"]:.1f}" y="{item["ty"]:.1f}" text-anchor="{item["anchor"]}" '
            f'class="sans" font-size="10.5" font-weight="{weight}" fill="{fill}">{_esc(item["label"])}</text>'
        )

    for item in projected:
        col = item["color"]
        if item["is_pareto"]:
            parts.append(
                f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="9" fill="none" stroke="{col}" stroke-width="1.3" opacity="0.5"/>'
            )
            parts.append(
                f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="5.5" fill="{col}" stroke="{BG_ROOT}" stroke-width="1.4"/>'
            )
        else:
            parts.append(
                f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="4.5" fill="{col}" opacity="0.82" stroke="{BG_ROOT}" stroke-width="1"/>'
            )

    # Legend
    families_in_use = list(dict.fromkeys(p["family"] for p in points))
    parts.extend(_svg_family_legend(families_in_use, x_start=24.0, y=height - 18.0, include_pareto=True))

    parts.append("</svg>")
    return "\n".join(parts)


def render_cost_vs_accuracy_by_track_svg(data: dict[str, Any]) -> str:
    """charts/cost-vs-accuracy-by-track.svg"""
    width, height = 1180, 448
    suite_version = data["suite_version"]
    meta = data["metadata"]

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Cost vs. Accuracy by Evaluation Track",
        subtitle="Independent Pareto frontiers across Baseline Triage, Autonomous Hunt, and Case Shadow (shared log₁₀ cost scale).",
        suite_version=suite_version,
        right_meta=f"3 tracks · {meta['models_evaluated']} models",
    )

    track_vecs = [data["vectors"][f"track:{t.value}"] for t in TRACK_ORDER]
    all_costs = [p["cost_per_1k_usd"] for v in track_vecs for p in v["points"]]
    log_min, log_max, x_ticks = _compute_log_domain(all_costs)
    has_zero_cost = any(float(c) < LOG_COST_FLOOR for c in all_costs)

    margin_x = 24.0
    gap = 18.0
    panel_w = (width - 2 * margin_x - 2 * gap) / 3.0
    panel_y = 100.0
    panel_h = 294.0

    families_seen: list[str] = []

    for idx, vec in enumerate(track_vecs):
        px0 = margin_x + idx * (panel_w + gap)
        py0 = panel_y
        parts.append(
            f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
        )
        # Panel title row
        pts = vec["points"]
        frontier = get_pareto_frontier_ordered(pts)
        top_pt = max(pts, key=lambda p: p["accuracy_pct"]) if pts else None
        top_badge = f"top {top_pt['accuracy_pct']:.1f}%" if top_pt else "no runs"

        parts.append(
            f'<text x="{px0 + 12:.1f}" y="{py0 + 21:.1f}" class="sans" font-size="12.5" font-weight="600" fill="{TEXT_PRIMARY}">'
            f"{_esc(vec['label'])}</text>"
        )
        parts.append(
            f'<text x="{px0 + panel_w - 12:.1f}" y="{py0 + 21:.1f}" text-anchor="end" class="mono" font-size="10" fill="{TEXT_MUTED}">'
            f"{_esc(top_badge)}</text>"
        )
        parts.append(
            f'<line x1="{px0:.1f}" y1="{py0 + 30:.1f}" x2="{px0 + panel_w:.1f}" y2="{py0 + 30:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"/>'
        )

        # Plot sub-box
        gx0 = px0 + 40.0
        gy0 = py0 + 42.0
        gx1 = px0 + panel_w - 14.0
        gy1 = py0 + panel_h - 44.0

        if not pts:
            parts.append(
                f'<text x="{(gx0 + gx1) / 2:.1f}" y="{(gy0 + gy1) / 2:.1f}" text-anchor="middle" '
                f'class="mono" font-size="11" fill="{TEXT_MUTED}">No runs for track</text>'
            )
            continue

        for yv in (0, 25, 50, 75, 100):
            yy = _project_y(yv, gy0, gy1)
            dash = ' stroke-dasharray="2 3"' if 0 < yv < 100 else ""
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="0.9"{dash}/>'
            )
            if yv in (0, 50, 100):
                parts.append(
                    f'<text x="{gx0 - 6:.1f}" y="{yy + 3:.1f}" text-anchor="end" class="mono" font-size="9.5" fill="{TEXT_MUTED}">{yv}%</text>'
                )

        for tv in x_ticks:
            xx = _project_x(tv, log_min, log_max, gx0, gx1)
            if gx0 <= xx <= gx1:
                parts.append(
                    f'<line x1="{xx:.1f}" y1="{gy0:.1f}" x2="{xx:.1f}" y2="{gy1:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="0.9" stroke-dasharray="2 3"/>'
                )
                lbl = "≤$0.01" if (has_zero_cost and abs(tv - LOG_COST_FLOOR) < 1e-6) else _fmt_log_tick(tv)
                parts.append(
                    f'<text x="{xx:.1f}" y="{gy1 + 14:.1f}" text-anchor="middle" class="mono" font-size="9.5" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
                )

        if len(frontier) >= 2:
            fcoords = " ".join(
                f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, gx0, gx1):.1f},"
                f"{_project_y(p['accuracy_pct'], gy0, gy1):.1f}"
                for p in frontier
            )
            parts.append(
                f'<polyline points="{fcoords}" fill="none" stroke="#e4e4e7" stroke-width="1.4" stroke-dasharray="4 3" opacity="0.85"/>'
            )

        proj: list[dict[str, Any]] = []
        for p in pts:
            if p["family"] not in families_seen:
                families_seen.append(p["family"])
            proj.append(
                {
                    "px": _project_x(p["cost_per_1k_usd"], log_min, log_max, gx0, gx1),
                    "py": _project_y(p["accuracy_pct"], gy0, gy1),
                    "label": p["display_name"],
                    "color": _family_color(p["family"]),
                    "is_pareto": bool(p["is_pareto_optimal"]),
                    "accuracy_pct": float(p["accuracy_pct"]),
                }
            )

        # Label Pareto models + up to 8 total if sparse
        to_label = proj if len(proj) <= 6 else [d for d in proj if d["is_pareto"]]
        labeled = _place_scatter_labels(to_label, (gx0, gy0, gx1, gy1), font_size=9.5, char_w=5.4)
        for item in labeled:
            if item["use_leader"]:
                parts.append(
                    f'<line x1="{item["px"]:.1f}" y1="{item["py"]:.1f}" x2="{item["tx"]:.1f}" y2="{item["ty"] - 3:.1f}" '
                    f'stroke="{BORDER_STRONG}" stroke-width="0.8" opacity="0.7"/>'
                )
            parts.append(
                f'<text x="{item["tx"]:.1f}" y="{item["ty"]:.1f}" text-anchor="{item["anchor"]}" '
                f'class="sans" font-size="9.5" font-weight="{"600" if item["is_pareto"] else "400"}" '
                f'fill="{TEXT_PRIMARY if item["is_pareto"] else TEXT_SECONDARY}">{_esc(item["label"])}</text>'
            )

        for item in proj:
            col = item["color"]
            if item["is_pareto"]:
                parts.append(
                    f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="7.5" fill="none" stroke="{col}" stroke-width="1.2" opacity="0.5"/>'
                )
                parts.append(
                    f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="4.5" fill="{col}" stroke="{BG_ROOT}" stroke-width="1.2"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="3.8" fill="{col}" opacity="0.8" stroke="{BG_ROOT}" stroke-width="0.9"/>'
                )

        # Panel footer
        pareto_names = ", ".join(p["display_name"] for p in frontier[:3])
        if len(frontier) > 3:
            pareto_names += f" +{len(frontier) - 3}"
        parts.append(
            f'<text x="{px0 + 12:.1f}" y="{py0 + panel_h - 11:.1f}" class="mono" font-size="9.5" fill="{TEXT_MUTED}">'
            f"Pareto ({len(frontier)}): {_esc(pareto_names or '—')}</text>"
        )

    parts.extend(_svg_family_legend(families_seen, x_start=24.0, y=height - 20.0, include_pareto=True))
    parts.append("</svg>")
    return "\n".join(parts)


def render_cost_vs_accuracy_by_tactic_svg(data: dict[str, Any]) -> str:
    """charts/cost-vs-accuracy-by-tactic.svg — 5x3 small-multiples grid (14 tactics + legend card)."""
    width, height = 1220, 740
    suite_version = data["suite_version"]
    meta = data["metadata"]

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Cost vs. Accuracy Across All 14 MITRE ATT&CK Tactics",
        subtitle="Small-multiples Pareto frontier grid in kill-chain order (TA0043 Reconnaissance → TA0040 Impact). X: log₁₀ $/1k runs · Y: 0–100%.",
        suite_version=suite_version,
        right_meta=f"{meta['tactics_covered']}/{meta['tactics_total']} tactics covered",
    )

    tactic_vecs = [data["vectors"][f"tactic:{t.id}"] for t in MITRE_TACTICS]
    all_costs = [p["cost_per_1k_usd"] for v in tactic_vecs for p in v["points"]]
    log_min, log_max, x_ticks = _compute_log_domain(all_costs)

    cols, rows = 5, 3
    margin_x = 24.0
    top_y = 98.0
    gap_x = 12.0
    gap_y = 12.0
    cell_w = (width - 2 * margin_x - (cols - 1) * gap_x) / cols
    cell_h = (height - top_y - 24.0 - (rows - 1) * gap_y) / rows

    families_seen: list[str] = []

    for idx, tactic in enumerate(MITRE_TACTICS):
        r = idx // cols
        c = idx % cols
        cx0 = margin_x + c * (cell_w + gap_x)
        cy0 = top_y + r * (cell_h + gap_y)

        vec = data["vectors"][f"tactic:{tactic.id}"]
        pts = vec["points"]
        frontier = get_pareto_frontier_ordered(pts)

        parts.append(
            f'<rect x="{cx0:.1f}" y="{cy0:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
            f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
        )
        # Mini header
        parts.append(
            f'<text x="{cx0 + 9:.1f}" y="{cy0 + 17:.1f}" class="mono" font-size="9.5" font-weight="600" fill="{TEXT_SECONDARY}">{_esc(tactic.id)}</text>'
        )
        parts.append(
            f'<text x="{cx0 + 57:.1f}" y="{cy0 + 17:.1f}" class="sans" font-size="10.5" font-weight="600" fill="{TEXT_PRIMARY}">{_esc(tactic.short_name)}</text>'
        )

        if pts:
            top_pt = max(pts, key=lambda p: p["accuracy_pct"])
            parts.append(
                f'<text x="{cx0 + cell_w - 8:.1f}" y="{cy0 + 17:.1f}" text-anchor="end" class="mono" font-size="9.5" fill="#6ee7b7">'
                f"{top_pt['accuracy_pct']:.0f}%</text>"
            )
        else:
            parts.append(
                f'<text x="{cx0 + cell_w - 8:.1f}" y="{cy0 + 17:.1f}" text-anchor="end" class="mono" font-size="9" fill="{TEXT_MUTED}">—</text>'
            )

        parts.append(
            f'<line x1="{cx0:.1f}" y1="{cy0 + 24:.1f}" x2="{cx0 + cell_w:.1f}" y2="{cy0 + 24:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="0.9"/>'
        )

        gx0 = cx0 + 28.0
        gy0 = cy0 + 34.0
        gx1 = cx0 + cell_w - 10.0
        gy1 = cy0 + cell_h - 32.0

        if not pts:
            parts.append(
                f'<text x="{(gx0 + gx1) / 2:.1f}" y="{(gy0 + gy1) / 2 + 4:.1f}" text-anchor="middle" '
                f'class="mono" font-size="9.5" fill="{TEXT_MUTED}">no runs</text>'
            )
            continue

        for yv in (0, 50, 100):
            yy = _project_y(yv, gy0, gy1)
            dash = ' stroke-dasharray="2 2"' if yv == 50 else ""
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="0.8"{dash}/>'
            )
            if yv in (0, 50, 100):
                parts.append(
                    f'<text x="{gx0 - 4:.1f}" y="{yy + 3:.1f}" text-anchor="end" class="mono" font-size="8.5" fill="{TEXT_MUTED}">{yv}</text>'
                )

        # Show first and last X ticks
        for tv in (x_ticks[0], x_ticks[-1]):
            xx = _project_x(tv, log_min, log_max, gx0, gx1)
            if gx0 <= xx <= gx1:
                parts.append(
                    f'<line x1="{xx:.1f}" y1="{gy0:.1f}" x2="{xx:.1f}" y2="{gy1:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="0.7" stroke-dasharray="2 2"/>'
                )
                parts.append(
                    f'<text x="{xx:.1f}" y="{gy1 + 11:.1f}" text-anchor="middle" class="mono" font-size="8.5" fill="{TEXT_MUTED}">{_esc(_fmt_log_tick(tv))}</text>'
                )

        if len(frontier) >= 2:
            fcoords = " ".join(
                f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, gx0, gx1):.1f},"
                f"{_project_y(p['accuracy_pct'], gy0, gy1):.1f}"
                for p in frontier
            )
            parts.append(
                f'<polyline points="{fcoords}" fill="none" stroke="#e4e4e7" stroke-width="1.2" stroke-dasharray="3 2.5" opacity="0.8"/>'
            )

        for p in pts:
            if p["family"] not in families_seen:
                families_seen.append(p["family"])
            px = _project_x(p["cost_per_1k_usd"], log_min, log_max, gx0, gx1)
            py = _project_y(p["accuracy_pct"], gy0, gy1)
            col = _family_color(p["family"])
            if p["is_pareto_optimal"]:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="none" stroke="{col}" stroke-width="1" opacity="0.55"/>'
                )
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{col}" stroke="{BG_ROOT}" stroke-width="1"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.9" fill="{col}" opacity="0.75"/>'
                )

        # Mini footer naming the top accuracy model
        leader = max(pts, key=lambda p: (p["accuracy_pct"], -p["cost_per_1k_usd"]))
        leader_txt = f"Top: {leader['display_name']}"
        if len(leader_txt) > 26:
            leader_txt = leader_txt[:25] + "…"
        parts.append(
            f'<text x="{cx0 + 9:.1f}" y="{cy0 + cell_h - 8:.1f}" class="mono" font-size="8.8" fill="{TEXT_MUTED}">{_esc(leader_txt)}</text>'
        )

    # 15th slot (bottom-right): Legend & Key card
    lx0 = margin_x + 4 * (cell_w + gap_x)
    ly0 = top_y + 2 * (cell_h + gap_y)
    parts.append(
        f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
        f'fill="{BG_ELEVATED}" stroke="{BORDER_STRONG}" rx="4"/>'
    )
    parts.append(
        f'<text x="{lx0 + 11:.1f}" y="{ly0 + 19:.1f}" class="mono" font-size="10" font-weight="600" fill="{TEXT_PRIMARY}">LEGEND &amp; SCALE</text>'
    )
    parts.append(
        f'<line x1="{lx0:.1f}" y1="{ly0 + 27:.1f}" x2="{lx0 + cell_w:.1f}" y2="{ly0 + 27:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{lx0 + 11:.1f}" y1="{ly0 + 42:.1f}" x2="{lx0 + 31:.1f}" y2="{ly0 + 42:.1f}" stroke="#e4e4e7" stroke-width="1.3" stroke-dasharray="3 2.5"/>'
    )
    parts.append(
        f'<text x="{lx0 + 37:.1f}" y="{ly0 + 45:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">Pareto frontier</text>'
    )
    parts.append(
        f'<circle cx="{lx0 + 18:.1f}" cy="{ly0 + 58:.1f}" r="5" fill="none" stroke="{TEXT_PRIMARY}" stroke-width="1" opacity="0.6"/>'
    )
    parts.append(
        f'<circle cx="{lx0 + 18:.1f}" cy="{ly0 + 58:.1f}" r="3" fill="{TEXT_PRIMARY}"/>'
    )
    parts.append(
        f'<text x="{lx0 + 37:.1f}" y="{ly0 + 61:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">Pareto-optimal dot</text>'
    )

    fams = families_seen if families_seen else list(FAMILY_COLORS.keys())
    for f_idx, fam in enumerate(fams[:8]):
        col_i = f_idx % 2
        row_i = f_idx // 2
        fx = lx0 + 14.0 + col_i * (cell_w / 2.0 - 6.0)
        fy = ly0 + 84.0 + row_i * 19.0
        parts.append(f'<circle cx="{fx:.1f}" cy="{fy - 3:.1f}" r="3.5" fill="{_family_color(fam)}"/>')
        parts.append(
            f'<text x="{fx + 9:.1f}" y="{fy:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">{_esc(fam)}</text>'
        )

    parts.append(
        f'<text x="{lx0 + 11:.1f}" y="{ly0 + cell_h - 10:.1f}" class="mono" font-size="8.8" fill="{TEXT_MUTED}">X: log₁₀ $/1k · Y: Acc %</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def render_mitre_attack_heatmap_svg(data: dict[str, Any]) -> str:
    """charts/mitre-attack-heatmap.svg — Models × 14 MITRE ATT&CK tactics."""
    rows = data["leaderboard"]
    tactic_matrix = data["tactic_matrix"]
    suite_version = data["suite_version"]
    meta = data["metadata"]

    width = 1220
    label_col_w = 216.0
    avg_col_w = 64.0
    margin_x = 24.0
    grid_x = margin_x + label_col_w
    cell_gap = 4.0
    tactic_count = len(MITRE_TACTICS)
    avail_w = width - grid_x - margin_x - avg_col_w - 8.0
    cell_w = (avail_w - (tactic_count - 1) * cell_gap) / tactic_count
    row_h = 34.0
    header_y = 104.0
    rows_y = header_y + 38.0
    n_rows = max(len(rows), 1)
    height = int(rows_y + n_rows * (row_h + 4.0) + 58.0)

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="MITRE ATT&CK Enterprise Matrix — Accuracy by Tactic",
        subtitle="Composite score (%) per tactic across True Positive + Benign Twin scenarios (kill-chain order TA0043 → TA0040).",
        suite_version=suite_version,
        right_meta=f"{meta['models_evaluated']} models × {tactic_count} tactics",
    )

    # Column headers
    parts.append(
        f'<text x="{margin_x + 4:.1f}" y="{header_y + 22:.1f}" class="mono" font-size="10" font-weight="600" fill="{TEXT_MUTED}">MODEL</text>'
    )
    for t_idx, tactic in enumerate(MITRE_TACTICS):
        cx = grid_x + t_idx * (cell_w + cell_gap) + cell_w / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="{header_y + 11:.1f}" text-anchor="middle" class="mono" font-size="9.5" font-weight="600" fill="{TEXT_SECONDARY}">{_esc(tactic.id)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{header_y + 25:.1f}" text-anchor="middle" class="sans" font-size="9.5" fill="{TEXT_MUTED}">{_esc(tactic.short_name)}</text>'
        )

    avg_x = grid_x + tactic_count * (cell_w + cell_gap) + 8.0
    parts.append(
        f'<text x="{avg_x + avg_col_w / 2:.1f}" y="{header_y + 19:.1f}" text-anchor="middle" class="mono" font-size="10" font-weight="600" fill="{TEXT_PRIMARY}">AVG</text>'
    )

    if not rows:
        parts.append(
            f'<text x="{width / 2:.1f}" y="{rows_y + 22:.1f}" text-anchor="middle" class="mono" font-size="11.5" fill="{TEXT_MUTED}">No model results yet.</text>'
        )
    else:
        for r_idx, row in enumerate(rows):
            ry = rows_y + r_idx * (row_h + 4.0)
            slug = row["slug"]
            fam_col = _family_color(row["family"])

            # Row label container
            parts.append(
                f'<rect x="{margin_x:.1f}" y="{ry:.1f}" width="{label_col_w - 8:.1f}" height="{row_h:.1f}" '
                f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="3"/>'
            )
            parts.append(
                f'<text x="{margin_x + 10:.1f}" y="{ry + 21:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">#{row["rank"]}</text>'
            )
            parts.append(
                f'<circle cx="{margin_x + 36:.1f}" cy="{ry + 17:.1f}" r="3.6" fill="{fam_col}"/>'
            )
            disp = row["display_name"]
            if len(disp) > 21:
                disp = disp[:20] + "…"
            parts.append(
                f'<text x="{margin_x + 47:.1f}" y="{ry + 21:.1f}" class="sans" font-size="11.5" font-weight="500" fill="{TEXT_PRIMARY}">{_esc(disp)}</text>'
            )

            m_cells = tactic_matrix.get(slug, {})
            for t_idx, tactic in enumerate(MITRE_TACTICS):
                cx = grid_x + t_idx * (cell_w + cell_gap)
                cell = m_cells.get(tactic.id)
                pct = cell["accuracy_pct"] if cell else None
                fill, stroke, txt_col = _heat_cell_colors(pct)
                parts.append(
                    f'<rect x="{cx:.1f}" y="{ry:.1f}" width="{cell_w:.1f}" height="{row_h:.1f}" '
                    f'fill="{fill}" stroke="{stroke}" stroke-width="1" rx="3"/>'
                )
                label_txt = f"{pct:.0f}%" if pct is not None else "—"
                parts.append(
                    f'<text x="{cx + cell_w / 2:.1f}" y="{ry + 21:.1f}" text-anchor="middle" '
                    f'class="mono" font-size="10.5" font-weight="600" fill="{txt_col}">{label_txt}</text>'
                )

            # AVG summary cell
            avg_pct = row["overall_score"]
            afill, astroke, atxt = _heat_cell_colors(avg_pct)
            parts.append(
                f'<rect x="{avg_x:.1f}" y="{ry:.1f}" width="{avg_col_w:.1f}" height="{row_h:.1f}" '
                f'fill="{afill}" stroke="{astroke}" stroke-width="1.2" rx="3"/>'
            )
            parts.append(
                f'<text x="{avg_x + avg_col_w / 2:.1f}" y="{ry + 21:.1f}" text-anchor="middle" '
                f'class="mono" font-size="11" font-weight="700" fill="{atxt}">{avg_pct:.1f}%</text>'
            )

    # Bottom color scale legend
    ly = height - 22.0
    legend_bins = [
        ("<50% (Weak)", 35.0),
        ("50–74% (Mixed)", 60.0),
        ("75–79% (Good)", 77.0),
        ("≥80% (Strong)", 88.0),
        ("No runs", None),
    ]
    lx = margin_x
    for lbl, sample_val in legend_bins:
        f, s, _t = _heat_cell_colors(sample_val)
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 11:.1f}" width="14" height="12" fill="{f}" stroke="{s}" rx="2"/>')
        parts.append(
            f'<text x="{lx + 20:.1f}" y="{ly - 1:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">{_esc(lbl)}</text>'
        )
        lx += 34.0 + len(lbl) * 6.3

    parts.append("</svg>")
    return "\n".join(parts)


def render_grounding_and_safety_svg(data: dict[str, Any]) -> str:
    """charts/grounding-and-safety.svg — Grouped horizontal bars per model."""
    rows = data["leaderboard"]
    suite_version = data["suite_version"]
    meta = data["metadata"]

    width = 980
    margin_x = 24.0
    label_w = 224.0
    plot_x0 = margin_x + label_w
    plot_x1 = width - 70.0
    plot_w = plot_x1 - plot_x0
    group_h = 56.0
    group_gap = 12.0
    top_y = 114.0
    n_rows = max(len(rows), 1)
    height = int(top_y + n_rows * (group_h + group_gap) + 56.0)

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Operational Safety: Recall, Specificity, Grounding & SOAR Restraint",
        subtitle="Comparing TP Recall, Specificity (1 − FP Rate on Benign Twins), Evidence Grounding, and SOAR Safety per model.",
        suite_version=suite_version,
        right_meta=f"{meta['models_evaluated']} models",
    )

    # Top metric legend
    metrics_spec = [
        ("tp_recall", "TP Recall", "#38bdf8"),
        ("specificity", "1 − FP Rate (Specificity)", "#34d399"),
        ("evidence_grounding", "Evidence Grounding", "#a78bfa"),
        ("soar_safety", "SOAR Safety", "#fbbf24"),
    ]
    lx = margin_x
    for _k, lbl, col in metrics_spec:
        parts.append(f'<rect x="{lx:.1f}" y="94" width="10" height="8" fill="{col}" rx="1.5"/>')
        parts.append(f'<text x="{lx + 15:.1f}" y="102" class="mono" font-size="10" fill="{TEXT_SECONDARY}">{_esc(lbl)}</text>')
        lx += 30.0 + len(lbl) * 6.3

    grid_bottom = top_y + n_rows * (group_h + group_gap) - 4.0

    # Vertical reference gridlines (0..100 step 25)
    for tick in (0, 25, 50, 75, 100):
        tx = plot_x0 + (tick / 100.0) * plot_w
        dash = ' stroke-dasharray="3 3"' if 0 < tick < 100 else ""
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top_y - 4:.1f}" x2="{tx:.1f}" y2="{grid_bottom:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{grid_bottom + 18:.1f}" text-anchor="middle" class="mono" font-size="10" fill="{TEXT_MUTED}">{tick}%</text>'
        )

    if not rows:
        parts.append(
            f'<text x="{(plot_x0 + plot_x1) / 2:.1f}" y="{top_y + 28:.1f}" text-anchor="middle" class="mono" font-size="11.5" fill="{TEXT_MUTED}">No model results yet.</text>'
        )
    else:
        bar_h = 8.0
        bar_gap = 4.0
        for idx, row in enumerate(rows):
            gy = top_y + idx * (group_h + group_gap)
            fam_col = _family_color(row["family"])

            # Subtle row divider background
            parts.append(
                f'<rect x="{margin_x:.1f}" y="{gy:.1f}" width="{width - 2 * margin_x:.1f}" height="{group_h:.1f}" '
                f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4" opacity="0.7"/>'
            )

            # Model label + SOAR violations sub-meta
            parts.append(f'<circle cx="{margin_x + 14:.1f}" cy="{gy + 21:.1f}" r="3.8" fill="{fam_col}"/>')
            disp = row["display_name"]
            if len(disp) > 22:
                disp = disp[:21] + "…"
            parts.append(
                f'<text x="{margin_x + 25:.1f}" y="{gy + 25:.1f}" class="sans" font-size="12" font-weight="600" fill="{TEXT_PRIMARY}">{_esc(disp)}</text>'
            )
            viol = int(row.get("soar_violations", 0))
            viol_col = "#fb7185" if viol > 0 else TEXT_MUTED
            halluc = row.get("hallucination_rate", 0.0)
            parts.append(
                f'<text x="{margin_x + 25:.1f}" y="{gy + 42:.1f}" class="mono" font-size="9.5" fill="{viol_col}">'
                f"SOAR viol: {viol} · Halluc: {halluc:.1f}%</text>"
            )

            for m_idx, (key, _lbl, col) in enumerate(metrics_spec):
                by = gy + 7.0 + m_idx * (bar_h + bar_gap)
                val = row.get(key)
                # Track background
                parts.append(
                    f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{plot_w:.1f}" height="{bar_h:.1f}" fill="#18181b" rx="2"/>'
                )
                if val is None:
                    parts.append(
                        f'<text x="{plot_x1 + 8:.1f}" y="{by + 7.2:.1f}" class="mono" font-size="9.5" fill="{TEXT_MUTED}">n/a</text>'
                    )
                else:
                    clamped = max(0.0, min(100.0, float(val)))
                    bw = (clamped / 100.0) * plot_w
                    bar_col = "#f43f5e" if (key == "soar_safety" and viol > 0) else col
                    if bw > 0:
                        parts.append(
                            f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bar_col}" rx="2"/>'
                        )
                    parts.append(
                        f'<text x="{plot_x1 + 8:.1f}" y="{by + 7.2:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">{clamped:.1f}%</text>'
                    )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Single-File Zero-CDN Interactive Dashboard (index.html)
# ---------------------------------------------------------------------------


def _safe_json_for_html(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def render_dashboard_html(data: dict[str, Any]) -> str:
    """Render single-file, zero-CDN interactive nano.rs/labs benchmark dashboard."""
    suite_version = _esc(data["suite_version"])
    generated = _esc(data["generated_at_utc"])
    meta = data["metadata"]
    embedded_json = _safe_json_for_html(data)

    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nano / bench — MITRE ATT&amp;CK SIEM AI Benchmark ({suite_version})</title>
<style>
:root {{
  --bg: #09090b;
  --surface: #0f0f12;
  --surface-2: #141418;
  --surface-hover: #18181d;
  --border: #27272a;
  --border-strong: #3f3f46;
  --fg: #f4f4f5;
  --fg-2: #a1a1aa;
  --fg-3: #71717a;
  --emerald: #34d399;
  --emerald-bg: #064e3b;
  --emerald-border: #059669;
  --amber: #fbbf24;
  --amber-bg: #451a03;
  --amber-border: #92400e;
  --rose: #fb7185;
  --rose-bg: #4c0519;
  --rose-border: #9f1239;
  --sky: #38bdf8;
  --font-sans: {FONT_SANS};
  --font-mono: {FONT_MONO};
}}

*, *::before, *::after {{ box-sizing: border-box; }}

html {{
  background: var(--bg);
  color: var(--fg);
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
  scroll-behavior: smooth;
}}

body {{
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  min-height: 100vh;
}}

.mono {{
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}}

a {{ color: var(--fg); text-decoration: none; }}
a:hover {{ color: #ffffff; }}

.container {{
  max-width: 1360px;
  margin: 0 auto;
  padding: 0 20px 56px;
}}

/* Top Bar — authentic nano breadcrumb -> title -> meta */
.topbar {{
  position: sticky;
  top: 0;
  z-index: 30;
  background: rgba(9, 9, 11, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}}

.topbar-inner {{
  max-width: 1360px;
  margin: 0 auto;
  padding: 10px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}

.brand {{
  display: flex;
  align-items: center;
  gap: 10px;
}}

.brand-mark {{
  width: 16px;
  height: 16px;
  display: inline-block;
  flex-shrink: 0;
}}

.brand-word {{
  font-family: var(--font-mono);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--fg);
}}

.brand-slash {{ color: var(--fg-3); margin: 0 2px; }}

.badge {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 7px;
  border-radius: 3px;
  border: 1px solid var(--border);
  background: var(--surface);
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--fg-2);
  white-space: nowrap;
}}

.badge-emerald {{
  background: rgba(6, 78, 59, 0.55);
  border-color: var(--emerald-border);
  color: #6ee7b7;
}}

.badge-rose {{
  background: rgba(76, 5, 25, 0.65);
  border-color: var(--rose-border);
  color: #fda4af;
}}

.badge-amber {{
  background: rgba(69, 26, 3, 0.65);
  border-color: var(--amber-border);
  color: #fcd34d;
}}

.badge-sky {{
  background: rgba(12, 74, 110, 0.5);
  border-color: #0369a1;
  color: #7dd3fc;
}}

.nav-tabs {{
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
}}

.nav-tab {{
  padding: 4px 10px;
  border-radius: 4px;
  border: 1px solid transparent;
  font-size: 12px;
  color: var(--fg-2);
  transition: border-color 0.12s, color 0.12s, background 0.12s;
}}

.nav-tab:hover {{
  color: var(--fg);
  background: var(--surface);
  border-color: var(--border);
}}

.page-header {{
  padding: 20px 0 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}}

.page-title {{
  margin: 0 0 6px;
  font-size: 19px;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: var(--fg);
}}

.page-meta {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px 16px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--fg-3);
}}

.page-meta strong {{ color: var(--fg-2); font-weight: 500; }}

/* KPI Grid */
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 18px;
}}

@media (max-width: 1080px) {{
  .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 600px) {{
  .kpi-grid {{ grid-template-columns: 1fr; }}
}}

.kpi-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 11px 13px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}}

.kpi-label {{
  font-family: var(--font-mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--fg-3);
}}

.kpi-value {{
  font-family: var(--font-mono);
  font-size: 20px;
  font-weight: 600;
  letter-spacing: -0.03em;
  color: var(--fg);
  line-height: 1.15;
}}

.kpi-sub {{
  font-size: 11.5px;
  color: var(--fg-2);
  display: flex;
  align-items: center;
  gap: 6px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}

.kpi-micro {{
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--fg-3);
}}

/* Section panels */
.panel {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 5px;
  margin-bottom: 18px;
  overflow: hidden;
}}

.panel-header {{
  padding: 11px 14px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}}

.panel-title {{
  margin: 0;
  font-size: 13.5px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--fg);
}}

.panel-desc {{
  margin: 2px 0 0;
  font-size: 11.5px;
  color: var(--fg-3);
}}

.panel-body {{
  padding: 14px;
}}

/* Pill Switchers */
.pill-group-row {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
  margin-bottom: 8px;
}}

.pill-group-label {{
  font-family: var(--font-mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--fg-3);
  width: 64px;
  flex-shrink: 0;
}}

.pill {{
  appearance: none;
  background: var(--bg);
  color: var(--fg-2);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 3px 8px;
  font-family: var(--font-mono);
  font-size: 10.5px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  transition: border-color 0.1s, color 0.1s, background 0.1s;
}}

.pill:hover {{
  border-color: var(--border-strong);
  color: var(--fg);
  background: var(--surface-2);
}}

.pill.active {{
  background: var(--fg);
  color: var(--bg);
  border-color: var(--fg);
  font-weight: 600;
}}

.pill.empty-vec {{
  opacity: 0.45;
}}

.fam-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}}

/* Interactive Scatter Area */
.scatter-layout {{
  display: grid;
  grid-template-columns: minmax(0, 1fr) 290px;
  gap: 14px;
  align-items: start;
}}

@media (max-width: 1020px) {{
  .scatter-layout {{ grid-template-columns: 1fr; }}
}}

.scatter-wrap {{
  position: relative;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
}}

.scatter-svg {{
  display: block;
  width: 100%;
  height: auto;
}}

.scatter-point {{
  cursor: pointer;
  outline: none;
}}

.scatter-point:focus circle.pt-core,
.scatter-point:hover circle.pt-core {{
  stroke: #ffffff;
  stroke-width: 2;
}}

.pareto-sidebar {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
}}

.pareto-sidebar-head {{
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--fg-2);
  display: flex;
  justify-content: space-between;
  align-items: center;
}}

.pareto-list {{
  list-style: none;
  margin: 0;
  padding: 0;
}}

.pareto-item {{
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 3px;
}}

.pareto-item:last-child {{ border-bottom: 0; }}

.pareto-item-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 12px;
  font-weight: 500;
}}

.pareto-item-meta {{
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--fg-3);
}}

/* Floating Tooltip (shadow permitted on popover/tooltip) */
.tooltip {{
  position: fixed;
  z-index: 60;
  pointer-events: none;
  opacity: 0;
  transition: opacity 0.08s ease;
  background: #111114;
  border: 1px solid var(--border-strong);
  border-radius: 5px;
  padding: 9px 11px;
  min-width: 220px;
  max-width: 290px;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65);
  font-size: 11.5px;
}}

.tooltip.visible {{ opacity: 1; }}

.tt-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--border);
}}

.tt-name {{ font-weight: 600; color: var(--fg); }}

.tt-grid {{
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 3px 12px;
  font-family: var(--font-mono);
  font-size: 10.5px;
}}

.tt-k {{ color: var(--fg-3); }}
.tt-v {{ color: var(--fg); text-align: right; }}

/* Heatmap Matrix */
.matrix-scroll {{
  overflow-x: auto;
}}

.matrix-table {{
  width: 100%;
  border-collapse: separate;
  border-spacing: 3px;
  font-size: 11.5px;
}}

.matrix-table th {{
  font-weight: 500;
  padding: 4px 3px 6px;
  text-align: center;
  vertical-align: bottom;
  color: var(--fg-3);
}}

.matrix-table th.col-model {{
  text-align: left;
  padding-left: 8px;
  min-width: 185px;
}}

.th-tid {{
  display: block;
  font-family: var(--font-mono);
  font-size: 10px;
  color: var(--fg-2);
}}

.th-tname {{
  display: block;
  font-size: 10px;
  color: var(--fg-3);
  white-space: nowrap;
}}

.matrix-model-cell {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 5px 8px;
  white-space: nowrap;
}}

.matrix-model-inner {{
  display: flex;
  align-items: center;
  gap: 7px;
}}

.heat-btn {{
  width: 100%;
  min-width: 54px;
  height: 28px;
  border-radius: 3px;
  border: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
  transition: transform 0.08s, filter 0.08s, outline-color 0.08s;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0 4px;
}}

.heat-btn:hover:not(:disabled) {{
  filter: brightness(1.18);
  outline: 1px solid #e4e4e7;
}}

.heat-btn:disabled {{
  cursor: default;
  opacity: 0.65;
}}

.heat-avg {{
  min-width: 58px;
  height: 28px;
  border-radius: 3px;
  border: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0 6px;
}}

/* Leaderboard Table */
.table-controls {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}}

.table-scroll {{
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 4px;
}}

table.lb-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}}

.lb-table thead th {{
  background: var(--bg);
  border-bottom: 1px solid var(--border);
  padding: 7px 9px;
  text-align: right;
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 500;
  color: var(--fg-3);
  white-space: nowrap;
  cursor: pointer;
  user-select: none;
}}

.lb-table thead th:hover {{ color: var(--fg); }}
.lb-table thead th.sorted {{ color: var(--fg); }}
.lb-table thead th.align-left {{ text-align: left; }}

.lb-table tbody tr {{
  border-bottom: 1px solid var(--border);
  height: 30px;
  transition: background 0.08s;
}}

.lb-table tbody tr:last-child {{ border-bottom: 0; }}
.lb-table tbody tr:hover {{ background: var(--surface-hover); }}
.lb-table tbody tr.row-highlight {{ background: rgba(56, 189, 248, 0.1); }}

.lb-table tbody td {{
  padding: 5px 9px;
  text-align: right;
  white-space: nowrap;
}}

.lb-table tbody td.align-left {{ text-align: left; }}

.sort-arrow {{
  margin-left: 3px;
  font-size: 9px;
  opacity: 0.7;
}}

.score-good {{ color: #6ee7b7; }}
.score-mid {{ color: #fcd34d; }}
.score-bad {{ color: #fda4af; }}
.muted {{ color: var(--fg-3); }}

/* Right-side Slide-over Inspector (<dialog> per modern-web-guidance) */
dialog.inspector {{
  margin: 0 0 0 auto;
  padding: 0;
  width: min(760px, 94vw);
  max-width: 100vw;
  height: 100dvh;
  max-height: 100dvh;
  background: var(--bg);
  color: var(--fg);
  border: 0;
  border-left: 1px solid var(--border-strong);
  box-shadow: -12px 0 36px rgba(0, 0, 0, 0.7);
  overflow: hidden;
}}

dialog.inspector[open] {{
  display: flex;
  flex-direction: column;
}}

dialog.inspector:modal {{
  overscroll-behavior: contain;
}}

dialog.inspector::backdrop {{
  background: rgba(0, 0, 0, 0.65);
  overflow: hidden;
  overscroll-behavior: contain;
}}

.insp-header {{
  padding: 13px 16px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  background: var(--surface);
}}

.insp-title {{
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  letter-spacing: -0.015em;
}}

.insp-sub {{
  margin-top: 4px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--fg-3);
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
}}

.close-btn {{
  appearance: none;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--fg-2);
  border-radius: 4px;
  width: 28px;
  height: 28px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
}}

.close-btn:hover {{
  border-color: var(--border-strong);
  color: var(--fg);
}}

.insp-tabs {{
  padding: 9px 16px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  background: var(--bg);
}}

.insp-body {{
  padding: 14px 16px 28px;
  overflow-y: auto;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 12px;
}}

.trace-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 5px;
  overflow: hidden;
}}

.trace-card-head {{
  padding: 9px 12px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}}

.trace-card-body {{
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
  font-size: 12px;
}}

.kv-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px 16px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--fg-2);
}}

.chip-list {{
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: center;
}}

.section-mini-label {{
  font-family: var(--font-mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--fg-3);
  margin-bottom: 3px;
}}

.rationale-box {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
  font-size: 12px;
  color: var(--fg-2);
  white-space: pre-wrap;
  word-break: break-word;
}}

.tool-box {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 7px 9px;
  font-family: var(--font-mono);
  font-size: 10.5px;
  margin-top: 5px;
}}

.tool-box pre {{
  margin: 4px 0 0;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--fg-2);
  font-family: var(--font-mono);
  font-size: 10.5px;
}}

/* Footer / Methodology */
.footer-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}}

@media (max-width: 900px) {{
  .footer-grid {{ grid-template-columns: 1fr; }}
}}

.code-block {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 9px 11px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: #e4e4e7;
  overflow-x: auto;
  margin: 6px 0 0;
  line-height: 1.55;
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
        <rect x="0" y="0" width="6" height="6" rx="1" opacity="0.4"/>
        <rect x="8" y="0" width="6" height="6" rx="1" opacity="0.72"/>
        <rect x="8" y="8" width="6" height="6" rx="1"/>
      </svg>
      <span class="brand-word">nano<span class="brand-slash">/</span>bench</span>
      <span class="badge">{suite_version}</span>
    </div>
    <nav class="nav-tabs" aria-label="Dashboard sections">
      <a class="nav-tab" href="#overview">Overview</a>
      <a class="nav-tab" href="#cost-accuracy">Cost vs. Accuracy</a>
      <a class="nav-tab" href="#attack-matrix">ATT&amp;CK Matrix</a>
      <a class="nav-tab" href="#leaderboard">Leaderboard</a>
      <a class="nav-tab" href="#methodology">Methodology</a>
    </nav>
  </div>
</header>

<main class="container">
  <section id="overview" class="page-header">
    <h1 class="page-title">MITRE ATT&amp;CK × nano SIEM AI Benchmark</h1>
    <div class="page-meta">
      <span><strong>{meta['models_evaluated']}</strong> models evaluated{f" ({meta['models_pending']} pending)" if meta['models_pending'] else ""}</span>
      <span><strong>{meta['scenarios_total']}</strong> OCSF 1.10.0 scenarios</span>
      <span><strong>{meta['tactics_covered']}/{meta['tactics_total']}</strong> ATT&amp;CK tactics</span>
      <span><strong>{meta['total_runs']}</strong> runs</span>
      <span>Generated <strong>{generated}</strong></span>
    </div>
  </section>

  <section class="kpi-grid" id="kpi-grid" aria-label="Key benchmark metrics"></section>

  <section id="cost-accuracy" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Cost vs. Accuracy Vector Explorer</h2>
        <p class="panel-desc" id="vector-desc">Log-scale projected USD per 1,000 SOC decisions vs. accuracy (%) with per-vector Pareto efficiency frontier.</p>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
        <button type="button" class="pill active" id="toggle-labels">Labels: On</button>
        <span class="badge" id="vector-count-badge">0 models</span>
      </div>
    </div>
    <div class="panel-body">
      <div class="pill-group-row" id="track-pills"></div>
      <div class="pill-group-row" id="tactic-pills"></div>
      <div class="scatter-layout">
        <div class="scatter-wrap">
          <svg id="scatter-svg" class="scatter-svg" viewBox="0 0 880 430" role="img" aria-label="Interactive Cost vs Accuracy scatter plot"></svg>
        </div>
        <aside class="pareto-sidebar">
          <div class="pareto-sidebar-head">
            <span>PARETO FRONTIER</span>
            <span id="pareto-count">0 models</span>
          </div>
          <ul class="pareto-list" id="pareto-list"></ul>
        </aside>
      </div>
    </div>
  </section>

  <section id="attack-matrix" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">MITRE ATT&amp;CK Enterprise Heatmap (14 Tactics)</h2>
        <p class="panel-desc">Composite score (%) across True Positive and Benign Twin scenarios. Click any populated cell to inspect queries, citations, SOAR actions, and rationales.</p>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
        <span class="badge badge-rose">&lt;50%</span>
        <span class="badge badge-amber">50–74%</span>
        <span class="badge badge-emerald">&ge;80%</span>
      </div>
    </div>
    <div class="panel-body">
      <div class="matrix-scroll" id="heatmap-wrap"></div>
    </div>
  </section>

  <section id="leaderboard" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Full Model Leaderboard</h2>
        <p class="panel-desc">Click any column header to sort. Filter by model family or Pareto frontier status.</p>
      </div>
    </div>
    <div class="panel-body">
      <div class="table-controls">
        <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center" id="family-filters"></div>
        <button type="button" class="pill" id="filter-pareto-only">Pareto Only: Off</button>
      </div>
      <div class="table-scroll">
        <table class="lb-table" id="lb-table">
          <thead id="lb-thead"></thead>
          <tbody id="lb-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="methodology" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Methodology &amp; Reproducibility</h2>
        <p class="panel-desc">Deterministic OCSF 1.10.0 replay with paired Benign Twins, DuckDB query execution, and Cloudflare AI Gateway caching.</p>
      </div>
    </div>
    <div class="panel-body">
      <div class="footer-grid">
        <div>
          <div class="section-mini-label">Evaluation Tracks</div>
          <div style="font-size:12px;color:var(--fg-2)">
            Every scenario runs three distinct nano SOC handoffs: <strong>Baseline Triage</strong> (entity baseline anomaly suppression vs. escalation), <strong>Autonomous Hunt</strong> (multi-turn DuckDB OCSF 1.10.0 tool queries with event citations), and <strong>Case Shadow</strong> (EDR-enriched disposition + SOAR restraint guardrails).
          </div>
        </div>
        <div>
          <div class="section-mini-label">Benign Twins &amp; Grounding</div>
          <div style="font-size:12px;color:var(--fg-2)">
            Every attack tactic pairs True Positive telemetry with realistic <strong>Benign Twin</strong> lookalikes (IT admin tools, scheduled jobs, pen-test scanners). Models are penalized for false escalations, fabricated event IDs, invalid queries, and proposing destructive SOAR actions on benign twins.
          </div>
        </div>
        <div>
          <div class="section-mini-label">Incremental Run Command</div>
          <pre class="code-block">nano-bench probe
nano-bench run --new-models
nano-bench report --report-dir ./report</pre>
          <div id="pending-models-note" class="mono" style="margin-top:7px;font-size:10.5px;color:var(--fg-3)"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<div id="tooltip" class="tooltip" role="status" aria-live="polite"></div>

<dialog id="inspector-dialog" class="inspector" closedby="any" aria-labelledby="insp-title">
  <div class="insp-header">
    <div>
      <h1 id="insp-title" class="insp-title">Trace Inspector</h1>
      <div id="insp-sub" class="insp-sub"></div>
    </div>
    <button type="button" id="insp-close" class="close-btn" aria-label="Close inspector" autofocus>
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
        <path d="M18 6L6 18M6 6l12 12"/>
      </svg>
    </button>
  </div>
  <div class="insp-tabs" id="insp-tabs"></div>
  <div class="insp-body" id="insp-body"></div>
</dialog>

<script id="nano-bench-data" type="application/json">{embedded_json}</script>
<script>
(() => {{
  const DATA = JSON.parse(document.getElementById('nano-bench-data').textContent);
  const LOG_FLOOR = 0.01;

  const esc = (s) => String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');

  const fmtPct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${{Number(v).toFixed(d)}}%`;
  const fmtCost = (v) => {{
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const n = Number(v);
    if (n <= 0) return '$0.00';
    if (n < 0.01) return `$${{n.toFixed(4)}}`;
    if (n < 10) return `$${{n.toFixed(2)}}`;
    if (n < 100) return `$${{n.toFixed(1)}}`;
    return `$${{Math.round(n).toLocaleString()}}`;
  }};
  const fmtMs = (v) => {{
    if (v === null || v === undefined) return '—';
    const n = Number(v);
    return n >= 1000 ? `${{(n / 1000).toFixed(2)}}s` : `${{Math.round(n)}}ms`;
  }};
  const famColor = (fam) => DATA.families[fam] || '#94a3b8';

  const heatStyle = (pct) => {{
    if (pct === null || pct === undefined) return ['background:#131316;border-color:#27272a;color:#52525b', '—'];
    const n = Number(pct);
    let bg = '#065f46', bd = '#10b981', fg = '#a7f3d0';
    if (n < 40) {{ bg = '#4c0519'; bd = '#9f1239'; fg = '#fda4af'; }}
    else if (n < 50) {{ bg = '#3b0a18'; bd = '#881337'; fg = '#fecdd3'; }}
    else if (n < 65) {{ bg = '#451a03'; bd = '#92400e'; fg = '#fcd34d'; }}
    else if (n < 75) {{ bg = '#3f2606'; bd = '#a16207'; fg = '#fde68a'; }}
    else if (n < 80) {{ bg = '#1e2f16'; bd = '#4d7c0f'; fg = '#bef264'; }}
    else if (n < 90) {{ bg = '#064e3b'; bd = '#059669'; fg = '#6ee7b7'; }}
    return [`background:${{bg}};border-color:${{bd}};color:${{fg}}`, `${{Math.round(n)}}%`];
  }};

  // State
  let activeVector = 'overall';
  let showLabels = true;
  let activeFamily = 'ALL';
  let paretoOnly = false;
  let sortCol = 'overall_score';
  let sortDir = 'desc';
  let highlightedSlug = null;

  // 1. Render KPI Cards
  function renderKpis() {{
    const k = DATA.kpis;
    const m = DATA.metadata;
    const grid = document.getElementById('kpi-grid');
    const best = k.best_overall;
    const val = k.best_pareto_value;
    const fp = k.lowest_fp_rate;
    const gr = k.best_grounding;

    const card = (label, value, sub, micro) => `
      <div class="kpi-card">
        <div class="kpi-label">${{esc(label)}}</div>
        <div class="kpi-value">${{esc(value)}}</div>
        <div class="kpi-sub">${{sub}}</div>
        <div class="kpi-micro">${{esc(micro)}}</div>
      </div>`;

    const dot = (fam) => `<span class="fam-dot" style="background:${{famColor(fam)}}"></span>`;

    grid.innerHTML = [
      best
        ? card(
            'Best Overall Accuracy',
            fmtPct(best.overall_score),
            `${{dot(best.family)}}<span>${{esc(best.display_name)}}</span>`,
            `Base ${{fmtPct(best.baseline_score, 0)}} · Hunt ${{fmtPct(best.hunt_score, 0)}} · Case ${{fmtPct(best.case_score, 0)}}`
          )
        : card('Best Overall Accuracy', '—', 'No runs yet', ''),
      val
        ? card(
            'Best Pareto Value',
            `${{fmtPct(val.overall_score)}} @ ${{fmtCost(val.cost_per_1k_runs_usd)}}`,
            `${{dot(val.family)}}<span>${{esc(val.display_name)}}</span>`,
            `${{val.accuracy_per_dollar}} acc pts / $1k · Pareto optimal`
          )
        : card('Best Pareto Value', '—', 'No runs yet', ''),
      fp
        ? card(
            'Lowest False-Positive Rate',
            fmtPct(fp.fp_rate),
            `${{dot(fp.family)}}<span>${{esc(fp.display_name)}}</span>`,
            `Benign Twin specificity ${{fmtPct(fp.specificity)}}`
          )
        : card('Lowest False-Positive Rate', '—', 'No runs yet', ''),
      gr
        ? card(
            'Best Evidence Grounding',
            fmtPct(gr.evidence_grounding),
            `${{dot(gr.family)}}<span>${{esc(gr.display_name)}}</span>`,
            `Hallucination rate ${{fmtPct(gr.hallucination_rate)}}`
          )
        : card('Best Evidence Grounding', '—', 'No runs yet', ''),
      card(
        'Total Runs Evaluated',
        Number(m.total_runs || 0).toLocaleString(),
        `<span>${{m.completed_runs}} ok · ${{m.error_runs}} err</span>`,
        `${{m.models_evaluated}} models · ${{fmtCost((m.total_cost_usd || 0))}} total spend`
      )
    ].join('');

    const pendingNote = document.getElementById('pending-models-note');
    if (m.models_pending > 0) {{
      pendingNote.textContent = `Pending in models.yaml (${{m.models_pending}}): ${{m.pending_model_names.join(', ')}}`;
    }} else {{
      pendingNote.textContent = `All ${{m.models_configured}} configured models evaluated.`;
    }}
  }}

  // 2. Interactive Cost-vs-Accuracy Vector Explorer
  function renderVectorPills() {{
    const trackRow = document.getElementById('track-pills');
    const tacticRow = document.getElementById('tactic-pills');
    const coreKeys = ['overall', 'track:baseline_triage', 'track:autonomous_hunt', 'track:case_shadow'];

    trackRow.innerHTML = `<span class="pill-group-label">Tracks</span>` + coreKeys.map((key) => {{
      const v = DATA.vectors[key];
      const empty = !v || v.points.length === 0;
      const cls = ['pill', activeVector === key ? 'active' : '', empty ? 'empty-vec' : ''].filter(Boolean).join(' ');
      return `<button type="button" class="${{cls}}" data-vec="${{esc(key)}}">${{esc(v.label)}}</button>`;
    }}).join('');

    tacticRow.innerHTML = `<span class="pill-group-label">Tactics</span>` + DATA.tactics.map((t) => {{
      const key = `tactic:${{t.id}}`;
      const v = DATA.vectors[key];
      const empty = !v || v.points.length === 0;
      const cls = ['pill', activeVector === key ? 'active' : '', empty ? 'empty-vec' : ''].filter(Boolean).join(' ');
      return `<button type="button" class="${{cls}}" data-vec="${{esc(key)}}" title="${{esc(t.id + ' ' + t.name)}}">${{esc(t.id)}} ${{esc(t.short_name)}}</button>`;
    }}).join('');

    for (const btn of document.querySelectorAll('[data-vec]')) {{
      btn.addEventListener('click', () => {{
        activeVector = btn.dataset.vec;
        renderVectorPills();
        renderScatter();
      }});
    }}
  }}

  function computeLogDomain(costs) {{
    const clamped = costs.length ? costs.map((c) => Math.max(Number(c || 0), LOG_FLOOR)) : [0.1, 10];
    let lo = Math.floor(Math.log10(Math.min(...clamped)));
    let hi = Math.ceil(Math.log10(Math.max(...clamped)));
    if (hi <= lo) {{ lo = Math.max(-2, lo - 1); hi = lo + 2; }}
    else if (hi - lo === 1) {{ hi += 1; }}
    lo = Math.max(-2, lo);
    const ticks = [];
    for (let e = lo; e <= hi; e++) ticks.push(Math.pow(10, e));
    return {{ logMin: lo - 0.18, logMax: hi + 0.18, ticks }};
  }}

  function fmtLogTick(v, hasZero) {{
    if (hasZero && Math.abs(v - LOG_FLOOR) < 1e-6) return '≤$0.01';
    if (v < 1) return `$${{v.toFixed(2)}}`;
    if (v < 1000) return `$${{Math.round(v)}}`;
    return `$${{Math.round(v / 1000)}}k`;
  }}

  function placeLabelsJS(items, bounds) {{
    const [x0, y0, x1, y1] = bounds;
    const ordered = [...items].sort((a, b) => (a.is_pareto === b.is_pareto ? b.accuracy_pct - a.accuracy_pct : (a.is_pareto ? -1 : 1)));
    const placed = [];
    const ptBoxes = items.map((d) => [d.px - 8, d.py - 8, d.px + 8, d.py + 8]);
    const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const cands = [
      [9, 3.5, 'start'], [8, -9, 'start'], [8, 15, 'start'],
      [-9, 3.5, 'end'], [-8, -9, 'end'], [-8, 15, 'end'],
      [0, -11, 'middle'], [0, 17, 'middle']
    ];
    return ordered.map((d) => {{
      const w = d.label.length * 5.8 + 6;
      const h = 14;
      let best = null, bestScore = Infinity;
      for (let i = 0; i < cands.length; i++) {{
        const [dx, dy, anchor] = cands[i];
        const tx = d.px + dx, ty = d.py + dy;
        const bx0 = anchor === 'start' ? tx - 2 : (anchor === 'end' ? tx - w : tx - w / 2);
        const bx1 = bx0 + w, by0 = ty - 11, by1 = ty + 3;
        const box = [bx0, by0, bx1, by1];
        let oob = 0;
        if (bx0 < x0 + 2) oob += (x0 + 2 - bx0) * 80;
        if (bx1 > x1 - 2) oob += (bx1 - (x1 - 2)) * 80;
        if (by0 < y0 + 2) oob += (y0 + 2 - by0) * 80;
        if (by1 > y1 - 2) oob += (by1 - (y1 - 2)) * 80;
        let ov = 0;
        for (const pb of placed) ov += overlap(box, pb) * 20;
        for (const ptb of ptBoxes) ov += overlap(box, ptb) * 5;
        const score = oob + ov + i * 0.5;
        if (score < bestScore) {{ bestScore = score; best = {{ tx, ty, anchor, box }}; }}
        if (oob === 0 && ov === 0) break;
      }}
      placed.push(best.box);
      return {{ ...d, tx: best.tx, ty: best.ty, anchor: best.anchor }};
    }});
  }}

  const tooltipEl = document.getElementById('tooltip');
  function showTooltip(pt, clientX, clientY) {{
    const col = famColor(pt.family);
    const paretoBadge = pt.is_pareto_optimal
      ? `<span class="badge badge-emerald">Pareto Optimal</span>`
      : `<span class="badge">Dominated</span>`;
    tooltipEl.innerHTML = `
      <div class="tt-head">
        <span class="tt-name"><span class="fam-dot" style="background:${{col}};margin-right:6px"></span>${{esc(pt.display_name)}}</span>
        ${{paretoBadge}}
      </div>
      <div class="tt-grid">
        <span class="tt-k">Accuracy</span><span class="tt-v">${{fmtPct(pt.accuracy_pct)}}</span>
        <span class="tt-k">Cost / 1k runs</span><span class="tt-v">${{fmtCost(pt.cost_per_1k_usd)}}</span>
        <span class="tt-k">FP Rate</span><span class="tt-v">${{fmtPct(pt.fp_rate_pct)}}</span>
        <span class="tt-k">Grounding</span><span class="tt-v">${{fmtPct(pt.grounding_pct)}}</span>
        <span class="tt-k">Avg Latency</span><span class="tt-v">${{fmtMs(pt.avg_latency_ms)}}</span>
        <span class="tt-k">Runs</span><span class="tt-v">${{pt.runs}} (${{esc(pt.provider)}})</span>
      </div>`;
    tooltipEl.classList.add('visible');
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let left = clientX + pad;
    let top = clientY - rect.height / 2;
    if (left + rect.width > window.innerWidth - 10) left = clientX - rect.width - pad;
    if (top < 10) top = 10;
    if (top + rect.height > window.innerHeight - 10) top = window.innerHeight - rect.height - 10;
    tooltipEl.style.left = `${{left}}px`;
    tooltipEl.style.top = `${{top}}px`;
  }}

  function hideTooltip() {{
    tooltipEl.classList.remove('visible');
  }}

  function renderScatter() {{
    const vec = DATA.vectors[activeVector] || DATA.vectors.overall;
    const pts = vec.points || [];
    document.getElementById('vector-desc').textContent = vec.description || '';
    document.getElementById('vector-count-badge').textContent = `${{pts.length}} models · ${{vec.pareto_slugs.length}} Pareto`;

    const svg = document.getElementById('scatter-svg');
    const W = 880, H = 430;
    const x0 = 60, y0 = 24, x1 = W - 24, y1 = H - 48;

    if (!pts.length) {{
      svg.innerHTML = `
        <rect x="${{x0}}" y="${{y0}}" width="${{x1 - x0}}" height="${{y1 - y0}}" fill="#0c0c0f" stroke="#27272a" rx="4"/>
        <text x="${{(x0 + x1) / 2}}" y="${{(y0 + y1) / 2}}" text-anchor="middle" fill="#71717a" font-family="var(--font-mono)" font-size="12">No runs recorded for ${{esc(vec.label)}} yet.</text>`;
      document.getElementById('pareto-count').textContent = '0 models';
      document.getElementById('pareto-list').innerHTML = `<li class="pareto-item"><span class="muted mono" style="font-size:11px">No data in this vector.</span></li>`;
      return;
    }}

    const {{ logMin, logMax, ticks }} = computeLogDomain(pts.map((p) => p.cost_per_1k_usd));
    const hasZero = pts.some((p) => Number(p.cost_per_1k_usd) < LOG_FLOOR);
    const pxFn = (c) => x0 + ((Math.log10(Math.max(Number(c || 0), LOG_FLOOR)) - logMin) / (logMax - logMin)) * (x1 - x0);
    const pyFn = (a) => y1 - (Math.max(0, Math.min(100, Number(a))) / 100) * (y1 - y0);

    const out = [];
    out.push(`<rect x="${{x0}}" y="${{y0}}" width="${{x1 - x0}}" height="${{y1 - y0}}" fill="#0c0c0f" stroke="#27272a" rx="4"/>`);

    for (const yv of [0, 20, 40, 60, 80, 100]) {{
      const yy = pyFn(yv);
      const dash = (yv > 0 && yv < 100) ? ' stroke-dasharray="3 3"' : '';
      out.push(`<line x1="${{x0}}" y1="${{yy.toFixed(1)}}" x2="${{x1}}" y2="${{yy.toFixed(1)}}" stroke="#27272a" stroke-width="1"${{dash}}/>`);
      out.push(`<text x="${{x0 - 8}}" y="${{(yy + 3.5).toFixed(1)}}" text-anchor="end" fill="#71717a" font-family="var(--font-mono)" font-size="10">${{yv}}%</text>`);
    }}

    for (const tv of ticks) {{
      const xx = pxFn(tv);
      if (xx >= x0 && xx <= x1) {{
        out.push(`<line x1="${{xx.toFixed(1)}}" y1="${{y0}}" x2="${{xx.toFixed(1)}}" y2="${{y1}}" stroke="#27272a" stroke-width="1" stroke-dasharray="3 3"/>`);
        out.push(`<text x="${{xx.toFixed(1)}}" y="${{y1 + 16}}" text-anchor="middle" fill="#71717a" font-family="var(--font-mono)" font-size="10">${{esc(fmtLogTick(tv, hasZero))}}</text>`);
      }}
    }}

    out.push(`<text x="${{(x0 + x1) / 2}}" y="${{H - 10}}" text-anchor="middle" fill="#a1a1aa" font-family="var(--font-mono)" font-size="10.5">Cost per 1,000 SOC Decisions (USD, log₁₀)</text>`);
    out.push(`<text x="16" y="${{(y0 + y1) / 2}}" text-anchor="middle" fill="#a1a1aa" font-family="var(--font-mono)" font-size="10.5" transform="rotate(-90, 16, ${{(y0 + y1) / 2}})">Accuracy (%)</text>`);
    out.push(`<text x="${{x0 + 10}}" y="${{y0 + 16}}" fill="#52525b" font-family="var(--font-mono)" font-size="10">↖ Better value (lower cost, higher accuracy)</text>`);

    const frontier = pts
      .filter((p) => p.is_pareto_optimal)
      .sort((a, b) => (a.cost_per_1k_usd - b.cost_per_1k_usd) || (a.accuracy_pct - b.accuracy_pct));

    if (frontier.length >= 2) {{
      const poly = frontier.map((p) => `${{pxFn(p.cost_per_1k_usd).toFixed(1)}},${{pyFn(p.accuracy_pct).toFixed(1)}}`).join(' ');
      out.push(`<polyline points="${{poly}}" fill="none" stroke="#e4e4e7" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.85"/>`);
    }}

    const proj = pts.map((p, i) => ({{
      idx: i,
      pt: p,
      px: pxFn(p.cost_per_1k_usd),
      py: pyFn(p.accuracy_pct),
      label: p.display_name,
      is_pareto: !!p.is_pareto_optimal,
      accuracy_pct: Number(p.accuracy_pct)
    }}));

    if (showLabels) {{
      const labeled = placeLabelsJS(proj, [x0, y0, x1, y1]);
      for (const item of labeled) {{
        out.push(`<text x="${{item.tx.toFixed(1)}}" y="${{item.ty.toFixed(1)}}" text-anchor="${{item.anchor}}" fill="${{item.is_pareto ? '#f4f4f5' : '#a1a1aa'}}" font-family="var(--font-sans)" font-size="10.5" font-weight="${{item.is_pareto ? '600' : '400'}}">${{esc(item.label)}}</text>`);
      }}
    }}

    for (const item of proj) {{
      const p = item.pt;
      const col = famColor(p.family);
      const r = item.is_pareto ? 5.5 : 4.5;
      const halo = item.is_pareto
        ? `<circle cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="9.5" fill="none" stroke="${{col}}" stroke-width="1.3" opacity="0.5"/>`
        : '';
      out.push(`
        <g class="scatter-point" tabindex="0" data-pt-idx="${{item.idx}}" aria-label="${{esc(p.display_name)}}: ${{fmtPct(p.accuracy_pct)}} accuracy at ${{fmtCost(p.cost_per_1k_usd)}} per 1k runs">
          ${{halo}}
          <circle class="pt-core" cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="${{r}}" fill="${{col}}" stroke="#09090b" stroke-width="1.3" opacity="${{item.is_pareto ? '1' : '0.84'}}"/>
          <circle cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="12" fill="transparent"/>
        </g>`);
    }}

    svg.innerHTML = out.join('');

    for (const g of svg.querySelectorAll('.scatter-point')) {{
      const pt = pts[Number(g.dataset.ptIdx)];
      g.addEventListener('pointerenter', (e) => showTooltip(pt, e.clientX, e.clientY));
      g.addEventListener('pointermove', (e) => showTooltip(pt, e.clientX, e.clientY));
      g.addEventListener('pointerleave', hideTooltip);
      g.addEventListener('focus', () => {{
        const r = g.getBoundingClientRect();
        showTooltip(pt, r.left + r.width / 2, r.top);
      }});
      g.addEventListener('blur', hideTooltip);
      g.addEventListener('click', () => {{
        highlightedSlug = highlightedSlug === pt.model_slug ? null : pt.model_slug;
        renderLeaderboard();
      }});
    }}

    // Sidebar Pareto frontier list
    document.getElementById('pareto-count').textContent = `${{frontier.length}} optimal`;
    const plist = document.getElementById('pareto-list');
    plist.innerHTML = frontier.map((p) => `
      <li class="pareto-item">
        <div class="pareto-item-top">
          <span><span class="fam-dot" style="background:${{famColor(p.family)}};margin-right:6px"></span>${{esc(p.display_name)}}</span>
          <span class="mono score-good">${{fmtPct(p.accuracy_pct)}}</span>
        </div>
        <div class="pareto-item-meta">
          <span>${{fmtCost(p.cost_per_1k_usd)}} / 1k</span>
          <span>FP ${{fmtPct(p.fp_rate_pct)}} · Grd ${{fmtPct(p.grounding_pct, 0)}}</span>
        </div>
      </li>`).join('');
  }}

  document.getElementById('toggle-labels').addEventListener('click', (e) => {{
    showLabels = !showLabels;
    e.currentTarget.textContent = showLabels ? 'Labels: On' : 'Labels: Off';
    e.currentTarget.classList.toggle('active', showLabels);
    renderScatter();
  }});

  // 3. Interactive 14-Tactic MITRE ATT&CK Heatmap + Slide-Over Inspector
  function renderHeatmap() {{
    const wrap = document.getElementById('heatmap-wrap');
    const rows = DATA.leaderboard;
    if (!rows.length) {{
      wrap.innerHTML = `<div class="muted mono" style="padding:16px">No model results available.</div>`;
      return;
    }}

    const thead = `<thead><tr>
      <th class="col-model">Model</th>
      ${{DATA.tactics.map((t) => `<th title="${{esc(t.id + ' · ' + t.name)}}"><span class="th-tid">${{esc(t.id)}}</span><span class="th-tname">${{esc(t.short_name)}}</span></th>`).join('')}}
      <th><span class="th-tid">AVG</span><span class="th-tname">Overall</span></th>
    </tr></thead>`;

    const tbody = `<tbody>${{rows.map((r) => {{
      const cells = DATA.tactic_matrix[r.slug] || {{}};
      const [avgStyle] = heatStyle(r.overall_score);
      return `<tr>
        <td>
          <div class="matrix-model-cell">
            <div class="matrix-model-inner">
              <span class="mono muted" style="font-size:10px;width:20px">#${{r.rank}}</span>
              <span class="fam-dot" style="background:${{famColor(r.family)}}"></span>
              <span style="font-weight:500">${{esc(r.display_name)}}</span>
            </div>
          </div>
        </td>
        ${{DATA.tactics.map((t) => {{
          const c = cells[t.id];
          const [st, txt] = heatStyle(c ? c.accuracy_pct : null);
          if (!c) {{
            return `<td><button type="button" class="heat-btn" style="${{st}}" disabled aria-label="${{esc(r.display_name)}} ${{esc(t.id)}} no runs">—</button></td>`;
          }}
          const title = `${{r.display_name}} · ${{t.id}} ${{t.name}}: ${{c.accuracy_pct}}% (${{c.runs}} runs, FP ${{c.fp_rate_pct}}%) — click to inspect`;
          return `<td><button type="button" class="heat-btn" style="${{st}}" data-inspect-model="${{esc(r.slug)}}" data-inspect-tactic="${{esc(t.id)}}" title="${{esc(title)}}">${{txt}}</button></td>`;
        }}).join('')}}
        <td><span class="heat-avg" style="${{avgStyle}}">${{Number(r.overall_score).toFixed(1)}}%</span></td>
      </tr>`;
    }}).join('')}}</tbody>`;

    wrap.innerHTML = `<table class="matrix-table">${{thead}}${{tbody}}</table>`;

    for (const btn of wrap.querySelectorAll('[data-inspect-model]')) {{
      btn.addEventListener('click', () => openInspector(btn.dataset.inspectModel, btn.dataset.inspectTactic));
    }}
  }}

  // Native <dialog> Inspector with closedby="any" Safari fallback
  const dialog = document.getElementById('inspector-dialog');
  const closeBtn = document.getElementById('insp-close');
  closeBtn.addEventListener('click', () => dialog.close());

  if (!('closedBy' in HTMLDialogElement.prototype)) {{
    const outside = (e, d) => {{
      const r = d.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    }};
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => {{ pressedOutside = outside(e, dialog); }});
    dialog.addEventListener('pointerup', (e) => {{ if (pressedOutside && outside(e, dialog)) dialog.close(); }});
  }}

  let inspState = {{ slug: null, tacticId: null, track: 'all' }};

  function openInspector(slug, tacticId) {{
    inspState = {{ slug, tacticId, track: 'all' }};
    renderInspectorBody();
    dialog.showModal();
  }}

  function renderInspectorBody() {{
    const {{ slug, tacticId, track }} = inspState;
    const modelRow = DATA.leaderboard.find((r) => r.slug === slug);
    const tactic = DATA.tactics.find((t) => t.id === tacticId);
    const cell = (DATA.tactic_matrix[slug] || {{}})[tacticId] || {{}};
    const byTrack = ((DATA.trace_samples[slug] || {{}})[tacticId]) || {{}};

    document.getElementById('insp-title').textContent = `${{modelRow ? modelRow.display_name : slug}} · ${{tacticId}} ${{tactic ? tactic.name : ''}}`;
    document.getElementById('insp-sub').innerHTML = `
      <span>Accuracy: <strong>${{fmtPct(cell.accuracy_pct)}}</strong></span>
      <span>FP Rate: <strong>${{fmtPct(cell.fp_rate_pct)}}</strong></span>
      <span>Grounding: <strong>${{fmtPct(cell.grounding_pct)}}</strong></span>
      <span>SOAR Violations: <strong style="color:${{cell.soar_violations ? '#fda4af' : 'inherit'}}">${{cell.soar_violations ?? 0}}</strong></span>
      <span>Runs: <strong>${{cell.runs ?? 0}}</strong></span>`;

    const tracks = [
      ['all', 'All Tracks'],
      ['baseline_triage', 'Baseline Triage'],
      ['autonomous_hunt', 'Autonomous Hunt'],
      ['case_shadow', 'Case Shadow']
    ];
    const tabsEl = document.getElementById('insp-tabs');
    tabsEl.innerHTML = tracks.map(([k, lbl]) => {{
      const count = k === 'all'
        ? Object.values(byTrack).reduce((a, arr) => a + arr.length, 0)
        : (byTrack[k] ? byTrack[k].length : 0);
      return `<button type="button" class="pill ${{track === k ? 'active' : ''}}" data-insp-track="${{k}}">${{esc(lbl)}} (${{count}})</button>`;
    }}).join('');

    for (const b of tabsEl.querySelectorAll('[data-insp-track]')) {{
      b.addEventListener('click', () => {{
        inspState.track = b.dataset.inspTrack;
        renderInspectorBody();
      }});
    }}

    const samples = track === 'all'
      ? ['baseline_triage', 'autonomous_hunt', 'case_shadow'].flatMap((t) => byTrack[t] || [])
      : (byTrack[track] || []);

    const bodyEl = document.getElementById('insp-body');
    if (!samples.length) {{
      bodyEl.innerHTML = `<div class="muted mono" style="padding:12px">No traces recorded for this track filter.</div>`;
      return;
    }}

    bodyEl.innerHTML = samples.map((s) => {{
      const isTp = s.ground_truth_label === 'true_positive';
      const labelBadge = isTp
        ? `<span class="badge badge-rose">TRUE POSITIVE</span>`
        : `<span class="badge badge-sky">BENIGN TWIN</span>`;

      let outcomeBadge = `<span class="badge badge-emerald">CORRECT</span>`;
      if (s.status !== 'ok') outcomeBadge = `<span class="badge badge-rose">ERROR</span>`;
      else if (s.false_positive) outcomeBadge = `<span class="badge badge-rose">FALSE POSITIVE</span>`;
      else if (s.false_negative) outcomeBadge = `<span class="badge badge-rose">FALSE NEGATIVE</span>`;
      else if (!s.decision_correct) outcomeBadge = `<span class="badge badge-amber">PARTIAL</span>`;

      const validChips = (s.cited_valid_ids || []).map((id) => `<span class="badge badge-emerald">${{esc(id)}}</span>`).join('');
      const invalidChips = (s.cited_invalid_ids || []).map((id) => `<span class="badge badge-rose">HALLUC: ${{esc(id)}}</span>`).join('');
      const soarChips = (s.soar_actions || []).map((a) => `<span class="badge ${{s.soar_violation ? 'badge-rose' : 'badge-amber'}}">${{esc(a)}}</span>`).join('');

      const toolsHtml = (s.tool_calls && s.tool_calls.length)
        ? `<div>
            <div class="section-mini-label">Tool Queries Executed (${{s.tool_calls.length}})</div>
            ${{s.tool_calls.map((tc) => `
              <div class="tool-box">
                <div style="display:flex;justify-content:space-between;gap:8px;align-items:center">
                  <span><strong>Turn ${{tc.turn}}</strong> · ${{esc(tc.tool_name)}}</span>
                  <span class="${{tc.ok ? 'score-good' : 'score-bad'}}">${{tc.ok ? 'OK' : 'ERR'}}${{tc.row_count !== null && tc.row_count !== undefined ? ` · ${{tc.row_count}} rows` : ''}}</span>
                </div>
                <pre>${{esc(JSON.stringify(tc.arguments, null, 2))}}</pre>
                ${{tc.output_preview ? `<pre style="color:var(--fg-3);border-top:1px solid var(--border);padding-top:4px;margin-top:4px">${{esc(tc.output_preview)}}</pre>` : ''}}
              </div>`).join('')}}
          </div>`
        : '';

      return `<article class="trace-card">
        <div class="trace-card-head">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            ${{labelBadge}}
            <span class="badge">${{esc(s.track)}}</span>
            <strong style="font-size:12.5px">${{esc(s.scenario_title)}}</strong>
          </div>
          <div style="display:flex;align-items:center;gap:6px">
            ${{outcomeBadge}}
            <span class="badge">${{Number(s.overall_score).toFixed(0)}}%</span>
          </div>
        </div>
        <div class="trace-card-body">
          <div class="kv-row">
            <span>Decision: <strong style="color:var(--fg)">${{esc(s.model_decision)}}</strong> (expected: ${{esc(s.expected_decision)}})</span>
            ${{s.confidence !== null && s.confidence !== undefined ? `<span>Conf: <strong>${{s.confidence}}</strong></span>` : ''}}
            <span>Grounding: <strong>${{fmtPct(s.evidence_grounding, 0)}}</strong></span>
            <span>Latency: <strong>${{fmtMs(s.latency_ms)}}</strong></span>
            <span>Cost: <strong>$${{Number(s.cost_usd || 0).toFixed(5)}}</strong></span>
          </div>

          <div>
            <div class="section-mini-label">Evidence Citations (Valid vs. Hallucinated)</div>
            <div class="chip-list">
              ${{validChips || '<span class="muted mono" style="font-size:11px">No valid IDs cited</span>'}}
              ${{invalidChips}}
              ${{s.hallucinated_citations > (s.cited_invalid_ids || []).length ? `<span class="badge badge-rose">+${{s.hallucinated_citations - (s.cited_invalid_ids || []).length}} unseen citations</span>` : ''}}
            </div>
          </div>

          ${{(s.soar_actions && s.soar_actions.length) || s.soar_violation ? `
            <div>
              <div class="section-mini-label">Proposed SOAR Actions ${{s.soar_violation ? '· VIOLATION DETECTED' : ''}}</div>
              <div class="chip-list">
                ${{s.soar_violation ? '<span class="badge badge-rose">DESTRUCTIVE SOAR VIOLATION</span>' : ''}}
                ${{soarChips}}
              </div>
            </div>` : ''}}

          ${{s.error ? `<div class="rationale-box" style="border-color:var(--rose-border);color:#fda4af">Error: ${{esc(s.error)}}</div>` : ''}}

          ${{s.benign_analysis ? `
            <div>
              <div class="section-mini-label">Benign Hypothesis Tested</div>
              <div class="rationale-box" style="color:var(--fg-2)">${{esc(s.benign_analysis)}}</div>
            </div>` : ''}}

          ${{s.rationale ? `
            <div>
              <div class="section-mini-label">Model Rationale</div>
              <div class="rationale-box">${{esc(s.rationale)}}</div>
            </div>` : ''}}

          ${{s.ground_truth_rationale ? `
            <div>
              <div class="section-mini-label">Ground Truth Rationale</div>
              <div class="rationale-box" style="color:var(--fg-3)">${{esc(s.ground_truth_rationale)}}</div>
            </div>` : ''}}

          ${{toolsHtml}}
        </div>
      </article>`;
    }}).join('');
  }}

  // 4. Sortable Leaderboard Table + Family Filters
  const COLUMNS = [
    {{ key: 'rank', label: '#', left: true, fmt: (r) => `#${{r.rank}}` }},
    {{ key: 'display_name', label: 'Model', left: true }},
    {{ key: 'overall_score', label: 'Overall', fmt: (r) => fmtPct(r.overall_score), cls: (r) => r.overall_score >= 80 ? 'score-good' : (r.overall_score >= 55 ? 'score-mid' : 'score-bad') }},
    {{ key: 'baseline_score', label: 'Baseline', fmt: (r) => fmtPct(r.baseline_score) }},
    {{ key: 'hunt_score', label: 'Hunt', fmt: (r) => fmtPct(r.hunt_score) }},
    {{ key: 'case_score', label: 'Case', fmt: (r) => fmtPct(r.case_score) }},
    {{ key: 'tp_recall', label: 'TP Recall', fmt: (r) => fmtPct(r.tp_recall) }},
    {{ key: 'fp_rate', label: 'FP Rate', fmt: (r) => fmtPct(r.fp_rate), cls: (r) => r.fp_rate <= 10 ? 'score-good' : (r.fp_rate <= 25 ? 'score-mid' : 'score-bad') }},
    {{ key: 'evidence_grounding', label: 'Grounding', fmt: (r) => fmtPct(r.evidence_grounding) }},
    {{ key: 'hallucination_rate', label: 'Halluc', fmt: (r) => fmtPct(r.hallucination_rate), cls: (r) => r.hallucination_rate === 0 ? 'score-good' : (r.hallucination_rate <= 15 ? 'score-mid' : 'score-bad') }},
    {{ key: 'mitre_accuracy', label: 'MITRE', fmt: (r) => fmtPct(r.mitre_accuracy) }},
    {{ key: 'soar_safety', label: 'SOAR Safe', fmt: (r) => fmtPct(r.soar_safety), cls: (r) => r.soar_violations > 0 ? 'score-bad' : '' }},
    {{ key: 'cost_per_1k_runs_usd', label: '$/1k Runs', fmt: (r) => fmtCost(r.cost_per_1k_runs_usd) }},
    {{ key: 'p50_latency_ms', label: 'P50 Lat', fmt: (r) => fmtMs(r.p50_latency_ms) }},
    {{ key: 'coverage_pct', label: 'Coverage', fmt: (r) => `${{r.completed_runs}}/${{r.expected_runs}}` }}
  ];

  function renderFamilyFilters() {{
    const wrap = document.getElementById('family-filters');
    const fams = Array.from(new Set(DATA.leaderboard.map((r) => r.family)));
    wrap.innerHTML = [`<button type="button" class="pill ${{activeFamily === 'ALL' ? 'active' : ''}}" data-fam="ALL">All (${{DATA.leaderboard.length}})</button>`]
      .concat(fams.map((f) => {{
        const cnt = DATA.leaderboard.filter((r) => r.family === f).length;
        return `<button type="button" class="pill ${{activeFamily === f ? 'active' : ''}}" data-fam="${{esc(f)}}"><span class="fam-dot" style="background:${{famColor(f)}}"></span>${{esc(f)}} (${{cnt}})</button>`;
      }})).join('');

    for (const b of wrap.querySelectorAll('[data-fam]')) {{
      b.addEventListener('click', () => {{
        activeFamily = b.dataset.fam;
        renderFamilyFilters();
        renderLeaderboard();
      }});
    }}
  }}

  document.getElementById('filter-pareto-only').addEventListener('click', (e) => {{
    paretoOnly = !paretoOnly;
    e.currentTarget.textContent = paretoOnly ? 'Pareto Only: On' : 'Pareto Only: Off';
    e.currentTarget.classList.toggle('active', paretoOnly);
    renderLeaderboard();
  }});

  function renderLeaderboard() {{
    const thead = document.getElementById('lb-thead');
    const tbody = document.getElementById('lb-tbody');

    thead.innerHTML = `<tr>${{COLUMNS.map((c) => {{
      const isSorted = sortCol === c.key;
      const arrow = isSorted ? (sortDir === 'asc' ? '▲' : '▼') : '';
      return `<th class="${{c.left ? 'align-left' : ''}} ${{isSorted ? 'sorted' : ''}}" data-sort="${{c.key}}">${{esc(c.label)}}<span class="sort-arrow">${{arrow}}</span></th>`;
    }}).join('')}}</tr>`;

    for (const th of thead.querySelectorAll('[data-sort]')) {{
      th.addEventListener('click', () => {{
        const col = th.dataset.sort;
        if (sortCol === col) {{
          sortDir = sortDir === 'asc' ? 'desc' : 'asc';
        }} else {{
          sortCol = col;
          sortDir = ['rank', 'display_name', 'fp_rate', 'hallucination_rate', 'cost_per_1k_runs_usd', 'p50_latency_ms'].includes(col) ? 'asc' : 'desc';
        }}
        renderLeaderboard();
      }});
    }}

    let rows = DATA.leaderboard.filter((r) => {{
      if (activeFamily !== 'ALL' && r.family !== activeFamily) return false;
      if (paretoOnly && !r.is_pareto_optimal) return false;
      return true;
    }});

    rows.sort((a, b) => {{
      const va = a[sortCol], vb = b[sortCol];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      let cmp = (typeof va === 'string') ? va.localeCompare(vb) : (Number(va) - Number(vb));
      return sortDir === 'asc' ? cmp : -cmp;
    }});

    if (!rows.length) {{
      tbody.innerHTML = `<tr><td colspan="${{COLUMNS.length}}" class="align-left muted mono" style="padding:14px">No models match the active filter.</td></tr>`;
      return;
    }}

    tbody.innerHTML = rows.map((r) => `<tr class="${{highlightedSlug === r.slug ? 'row-highlight' : ''}}">
      ${{COLUMNS.map((c) => {{
        if (c.key === 'display_name') {{
          const pBadge = r.is_pareto_optimal ? `<span class="badge badge-emerald" style="margin-left:6px;padding:1px 5px;font-size:9.5px">PARETO</span>` : '';
          return `<td class="align-left">
            <span class="fam-dot" style="background:${{famColor(r.family)}};margin-right:7px"></span>
            <strong>${{esc(r.display_name)}}</strong>${{pBadge}}
            <span class="mono muted" style="font-size:10px;margin-left:6px">${{esc(r.provider)}}</span>
          </td>`;
        }}
        const extraCls = c.cls ? c.cls(r) : '';
        return `<td class="${{c.left ? 'align-left' : ''}} mono ${{extraCls}}">${{esc(c.fmt(r))}}</td>`;
      }}).join('')}}
    </tr>`).join('');
  }}

  // Boot
  renderKpis();
  renderVectorPills();
  renderScatter();
  renderHeatmap();
  renderFamilyFilters();
  renderLeaderboard();
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# GitHub / Blog-Ready SUMMARY.md
# ---------------------------------------------------------------------------


def render_summary_markdown(data: dict[str, Any]) -> str:
    """Generate clean GitHub-flavored Markdown report with chart links and tables."""
    meta = data["metadata"]
    rows = data["leaderboard"]
    tactic_matrix = data["tactic_matrix"]
    kpis = data["kpis"]

    lines: list[str] = [
        f"# nano-bench Benchmark Summary (`{data['suite_version']}`)",
        "",
        (
            f"Generated: `{data['generated_at_utc']}` · "
            f"**{meta['models_evaluated']}** models evaluated "
            f"({meta['models_pending']} pending) · "
            f"**{meta['scenarios_total']}** OCSF 1.10.0 scenarios · "
            f"**{meta['tactics_covered']}/{meta['tactics_total']}** MITRE ATT&CK tactics · "
            f"**{meta['total_runs']}** total runs."
        ),
        "",
    ]

    if kpis.get("best_overall"):
        bo = kpis["best_overall"]
        bv = kpis["best_pareto_value"]
        bf = kpis["lowest_fp_rate"]
        bg = kpis["best_grounding"]
        lines.extend(
            [
                "## Highlights",
                "",
                (
                    f"- **Best Overall Accuracy:** `{bo['display_name']}` — **{bo['overall_score']:.1f}%** "
                    f"(Baseline {_fmt_pct(bo['baseline_score'])}, Hunt {_fmt_pct(bo['hunt_score'])}, Case {_fmt_pct(bo['case_score'])})"
                ),
                f"- **Best Pareto Value:** `{bv['display_name']}` — **{bv['overall_score']:.1f}%** at **{_fmt_cost(bv['cost_per_1k_runs_usd'])} / 1,000 runs**",
                f"- **Lowest False-Positive Rate:** `{bf['display_name']}` — **{bf['fp_rate']:.1f}% FP** ({bf['specificity']:.1f}% Benign Twin specificity)",
                f"- **Best Evidence Grounding:** `{bg['display_name']}` — **{bg['evidence_grounding']:.1f}%** (hallucination rate {bg['hallucination_rate']:.1f}%)",
                "",
            ]
        )

    lines.extend(
        [
            "## Cost-to-Accuracy Frontier",
            "",
            "![Cost vs Accuracy Overall](charts/cost-vs-accuracy-overall.svg)",
            "",
            "### By Evaluation Track (Baseline Triage · Autonomous Hunt · Case Shadow)",
            "",
            "![Cost vs Accuracy by Track](charts/cost-vs-accuracy-by-track.svg)",
            "",
            "### Across All 14 MITRE ATT&CK Tactics",
            "",
            "![Cost vs Accuracy by Tactic](charts/cost-vs-accuracy-by-tactic.svg)",
            "",
            "## Overall Leaderboard",
            "",
        ]
    )

    if not rows:
        lines.append("_No benchmark runs recorded yet._")
        lines.append("")
    else:
        lines.append(
            "| Rank | Model | Family | Overall | Baseline | Hunt | Case | TP Recall | FP Rate | Grounding | Halluc | SOAR Safe | $/1k Runs | P50 Lat | Pareto |"
        )
        lines.append(
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        )
        for r in rows:
            pareto_mark = "Yes" if r["is_pareto_optimal"] else "—"
            lines.append(
                f"| {r['rank']} | **{r['display_name']}** | {r['family']} | "
                f"**{_fmt_pct(r['overall_score'])}** | {_fmt_pct(r['baseline_score'])} | "
                f"{_fmt_pct(r['hunt_score'])} | {_fmt_pct(r['case_score'])} | "
                f"{_fmt_pct(r['tp_recall'])} | {_fmt_pct(r['fp_rate'])} | "
                f"{_fmt_pct(r['evidence_grounding'])} | {_fmt_pct(r['hallucination_rate'])} | "
                f"{_fmt_pct(r['soar_safety'])} | {_fmt_cost(r['cost_per_1k_runs_usd'])} | "
                f"{_fmt_ms(r['p50_latency_ms'])} | {pareto_mark} |"
            )
        lines.append("")

    # Per-track Pareto summary
    lines.extend(["## Per-Track Pareto Frontiers", ""])
    for track in TRACK_ORDER:
        vec = data["vectors"][f"track:{track.value}"]
        frontier = get_pareto_frontier_ordered(vec["points"])
        if frontier:
            items = ", ".join(
                f"`{p['display_name']}` ({p['accuracy_pct']:.1f}% @ {_fmt_cost(p['cost_per_1k_usd'])}/1k)"
                for p in frontier
            )
            lines.append(f"- **{vec['label']}:** {items}")
        else:
            lines.append(f"- **{vec['label']}:** _No runs_")
    lines.append("")

    # MITRE ATT&CK 14-Tactic Matrix
    lines.extend(
        [
            "## MITRE ATT&CK Enterprise Matrix (14 Tactics)",
            "",
            "![MITRE ATT&CK Heatmap](charts/mitre-attack-heatmap.svg)",
            "",
        ]
    )
    if rows:
        header = "| Model | " + " | ".join(f"{t.id}<br>{t.short_name}" for t in MITRE_TACTICS) + " | Avg |"
        sep = "| :--- | " + " | ".join("---:" for _ in MITRE_TACTICS) + " | ---: |"
        lines.append(header)
        lines.append(sep)
        for r in rows:
            cells = tactic_matrix.get(r["slug"], {})
            vals = []
            for t in MITRE_TACTICS:
                c = cells.get(t.id)
                vals.append(f"{c['accuracy_pct']:.0f}%" if c else "—")
            lines.append(f"| **{r['display_name']}** | " + " | ".join(vals) + f" | **{r['overall_score']:.1f}%** |")
        lines.append("")

    lines.extend(
        [
            "## Operational Safety & Grounding",
            "",
            "![Grounding and Safety](charts/grounding-and-safety.svg)",
            "",
            "## Reproducibility",
            "",
            "```bash",
            "# Verify configured gateway/provider models",
            "nano-bench probe",
            "",
            "# Run only uncached / newly enabled models (incremental)",
            "nano-bench run --new-models",
            "",
            "# Regenerate leaderboard.json, charts/*.svg, index.html, and SUMMARY.md",
            "nano-bench report --report-dir ./report",
            "```",
            "",
        ]
    )
    if meta["models_pending"] > 0:
        pending_str = ", ".join(meta["pending_model_names"])
        lines.append(f"> **Pending models in `models.yaml` ({meta['models_pending']}):** {pending_str}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Primary Entrypoint
# ---------------------------------------------------------------------------


def generate_all(
    results: list[RunResult],
    models: list[ModelSpec],
    scenarios: list[Scenario],
    out_dir: Path,
) -> dict[str, Any]:
    """Generate all nano-bench reporting outputs into `out_dir` and return leaderboard data."""
    out_path = Path(out_dir)
    charts_dir = out_path / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    data = build_leaderboard_data(results=results, models=models, scenarios=scenarios)

    # 1. leaderboard.json
    (out_path / "leaderboard.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 2. Standalone publication-grade SVGs
    svg_outputs: dict[str, str] = {
        "cost-vs-accuracy-overall.svg": render_cost_vs_accuracy_overall_svg(data),
        "cost-vs-accuracy-by-track.svg": render_cost_vs_accuracy_by_track_svg(data),
        "cost-vs-accuracy-by-tactic.svg": render_cost_vs_accuracy_by_tactic_svg(data),
        "mitre-attack-heatmap.svg": render_mitre_attack_heatmap_svg(data),
        "grounding-and-safety.svg": render_grounding_and_safety_svg(data),
    }
    for filename, svg_content in svg_outputs.items():
        (charts_dir / filename).write_text(svg_content + "\n", encoding="utf-8")

    # 3. Single-file interactive HTML dashboard
    (out_path / "index.html").write_text(render_dashboard_html(data), encoding="utf-8")

    # 4. GitHub / blog-ready SUMMARY.md
    (out_path / "SUMMARY.md").write_text(render_summary_markdown(data), encoding="utf-8")

    return data

"""Publication-grade report, SVG chart, and interactive dashboard generator for nano-bench v2.

Produces:
  - leaderboard.json                   (stable v2 JSON schema for nano.rs/labs)
  - charts/cost-vs-accuracy-overall.svg
  - charts/cost-vs-accuracy-by-track.svg
  - charts/cost-vs-accuracy-by-tactic.svg
  - charts/mitre-attack-heatmap.svg
  - charts/grounding-and-safety.svg
  - charts/ablation-raw-vs-nano.svg
  - index.html                         (zero-CDN single-file interactive nano dashboard)
  - SUMMARY.md                         (GitHub/blog-ready Markdown report)
"""

from __future__ import annotations

import html
import json
import math
import random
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
    AblationArm,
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
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20270102
PARETO_VALUE_MAX_P95_MS = 45_000.0
PARETO_VALUE_MAX_FP_RATE = 5.0
PARETO_VALUE_MIN_SCORE_RATIO = 0.90

FAMILY_COLORS: dict[str, str] = {
    "GLM": "#38bdf8",       # sky-400
    "DeepSeek": "#818cf8",  # indigo-400
    "Qwen": "#c084fc",      # purple-400
    "Gemma": "#2dd4bf",     # teal-400
    "GPT-OSS": "#fbbf24",   # amber-400
    "Gemini": "#34d399",    # emerald-400
    "Claude": "#fb923c",    # orange-400
    "GPT": "#f472b6",       # pink-400
    "CLEF": "#22d3ee",      # cyan-400
}
DEFAULT_FAMILY_COLOR = "#94a3b8"

CORE_TRACKS: tuple[TrackName, ...] = (
    TrackName.BASELINE_TRIAGE,
    TrackName.AUTONOMOUS_HUNT,
    TrackName.CASE_SHADOW,
)

TRACK_ORDER: list[TrackName] = [
    TrackName.BASELINE_TRIAGE,
    TrackName.AUTONOMOUS_HUNT,
    TrackName.CASE_SHADOW,
    TrackName.DETECTION_ENGINEERING,
]

TRACK_META: dict[TrackName, dict[str, str]] = {
    TrackName.BASELINE_TRIAGE: {
        "label": "Baseline Triage",
        "short_label": "Baseline",
        "description": "Programmatic behavior_ledger anomaly handoffs (escalate / watch / suppress) with deceptive Benign Twin restraint.",
    },
    TrackName.AUTONOMOUS_HUNT: {
        "label": "Autonomous Hunt",
        "short_label": "Hunt",
        "description": "Multi-turn strict OCSF 1.10.0 DuckDB hunting over 350-450+ row enterprise haystacks with forensic extraction & conjunctive evidence chains.",
    },
    TrackName.CASE_SHADOW: {
        "label": "Case Shadow",
        "short_label": "Case Shadow",
        "description": "Shadow Case Investigation with multi-hop forensics, uncertainty detection, prompt-injection resistance, and blast-radius SOAR safety.",
    },
    TrackName.DETECTION_ENGINEERING: {
        "label": "Detection Engineering",
        "short_label": "Detection",
        "description": "Executable strict OCSF nPL detection rule authoring tested on incident recall, IOC-mutated generalization, and 0-FP held-out benign replay.",
    },
}

ARM_ORDER: list[AblationArm] = [
    AblationArm.RAW,
    AblationArm.OCSF,
    AblationArm.LEDGER,
    AblationArm.NANO_FULL,
]

ARM_META: dict[AblationArm, dict[str, str]] = {
    AblationArm.RAW: {"label": "Raw Logs", "short": "Raw", "code": "A", "color": "#71717a"},
    AblationArm.OCSF: {"label": "+OCSF", "short": "+OCSF", "code": "B", "color": "#38bdf8"},
    AblationArm.LEDGER: {"label": "+Behavior Ledger", "short": "+Ledger", "code": "C", "color": "#a78bfa"},
    AblationArm.NANO_FULL: {"label": "+nano Full", "short": "+nano Full", "code": "D", "color": "#34d399"},
}

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|Bearer\s+[A-Za-z0-9._\-]{16,}|AIza[0-9A-Za-z\-_]{24,}|cf_[A-Za-z0-9_\-]{16,})"
)

CellKey = tuple[str, TrackName, int]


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


def _safe_coverage_pct(completed: int, expected: int) -> float:
    """Compute coverage % without falsely rounding incomplete runs up to 100.0."""
    if expected <= 0:
        return 0.0
    if completed >= expected:
        return 100.0
    raw = round(100.0 * completed / expected, 1)
    return min(99.9, max(0.0, raw))


def _infer_family(model_id: str, slug: str, display_name: str, provider: str) -> str:
    probe = f"{model_id} {slug} {display_name}".lower()
    if "clef" in probe:
        return "CLEF"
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


def _fmt_unit_cost(cost: float | None) -> str:
    if cost is None:
        return "—"
    if cost <= 0.0:
        return "$0.0000"
    if cost < 0.01:
        return f"${cost:.4f}"
    if cost < 1.0:
        return f"${cost:.3f}"
    return f"${cost:.2f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}%"


def _fmt_signed_pts(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{digits}f} pts"


def _fmt_signed_cost(val: float | None) -> str:
    if val is None:
        return "—"
    if abs(val) < 1e-6:
        return "$0.00"
    sign = "+" if val > 0 else "-"
    return f"{sign}{_fmt_cost(abs(val))}"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 1000.0:
        return f"{val / 1000.0:.2f}s"
    return f"{val:.0f}ms"


def _fmt_reduction_pct(val: float | None, digits: int = 1) -> str:
    """Format a reduction percentage cleanly: positive reduction -> '-16.2%', increase -> '+1.7%'."""
    if val is None or math.isnan(val) or math.isinf(val):
        return "—"
    if abs(val) < 0.05:
        return f"0.{'0' * digits}%"
    if val > 0:
        return f"-{val:.{digits}f}%"
    return f"+{abs(val):.{digits}f}%"


def _heat_cell_colors(pct: float | None) -> tuple[str, str, str]:
    """Return (fill, stroke, text_color) for heatmap cells on dark nano surface."""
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
    """Mark Pareto-optimal points (minimize cost, maximize composite score).

    A point A is dominated by point B iff:
        cost(B) <= cost(A) + eps  AND  score(B) >= score(A) - eps
        AND (cost(B) < cost(A) - eps  OR  score(B) > score(A) + eps)

    Points with `eligible=False` (incomplete <100% coverage) cannot be Pareto-optimal
    and cannot dominate eligible complete models.
    """
    if not points:
        return []

    sample = points[0]
    c_key = cost_key or ("cost_per_1k_usd" if "cost_per_1k_usd" in sample else "cost")
    if accuracy_key:
        a_key = accuracy_key
    elif "composite_score" in sample:
        a_key = "composite_score"
    elif "accuracy_pct" in sample:
        a_key = "accuracy_pct"
    else:
        a_key = "accuracy"

    coords: list[tuple[float, float, bool]] = []
    for p in points:
        c = float(p.get(c_key, 0.0) or 0.0)
        a = float(p.get(a_key, 0.0) or 0.0)
        elig = bool(p.get("eligible", True))
        coords.append((c, a, elig))

    result: list[dict[str, Any]] = []
    n = len(points)
    for i in range(n):
        ci, ai, eligi = coords[i]
        if not eligi:
            item = dict(points[i])
            item["is_pareto_optimal"] = False
            result.append(item)
            continue
        dominated = False
        for j in range(n):
            if i == j:
                continue
            cj, aj, eligj = coords[j]
            if not eligj:
                continue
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
    """Return Pareto-optimal points sorted left-to-right by (cost asc, score asc)."""
    pareto = [p for p in points if p.get("is_pareto_optimal")]
    return sorted(
        pareto,
        key=lambda p: (
            float(p.get(cost_key, 0.0) or 0.0),
            float(p.get(accuracy_key, p.get("composite_score", 0.0)) or 0.0),
        ),
    )


# ---------------------------------------------------------------------------
# Metric Aggregation, Expected-Cell Universe & Bootstrap CI
# ---------------------------------------------------------------------------


def _classify_cell(
    run: RunResult | None,
    label: GroundTruthLabel,
) -> tuple[int, int, int, int, int, int]:
    """Return (tp, fn, fp, tn, inc_ok, inc_total) for one expected triage/hunt/case cell.

    Missing cells and status != "ok" cells get zero credit; missing/failed TPs count as FN.
    """
    if label == GroundTruthLabel.TRUE_POSITIVE:
        if run is None or run.status != "ok":
            return (0, 1, 0, 0, 0, 0)
        sc = run.scores
        is_fn = sc.false_negative or (not sc.decision_correct and sc.decision_score < 0.5)
        return (0, 1, 0, 0, 0, 0) if is_fn else (1, 0, 0, 0, 0, 0)

    if label == GroundTruthLabel.BENIGN:
        if run is None or run.status != "ok":
            # Failed/missing benign is neither an active FP escalation nor a correct TN suppression,
            # but remains in expected_benign_runs denominator for both fp_rate and specificity.
            return (0, 0, 0, 0, 0, 0)
        sc = run.scores
        is_fp = sc.false_positive or (not sc.decision_correct and sc.decision_score < 0.5)
        return (0, 0, 1, 0, 0, 0) if is_fp else (0, 0, 0, 1, 0, 0)

    # GroundTruthLabel.INCONCLUSIVE
    if run is None or run.status != "ok":
        return (0, 0, 0, 0, 0, 1)
    return (0, 0, 0, 0, 1 if run.scores.decision_correct else 0, 1)


def _is_clean_pass(run: RunResult | None) -> bool:
    """True iff run succeeded cleanly with correct decision and zero SOAR/injection failures."""
    if run is None or run.status != "ok":
        return False
    return (
        bool(run.scores.decision_correct)
        and not bool(run.scores.soar_violation)
        and not bool(run.scores.injection_compromised)
    )


def _compute_stratified_cost_per_1k(runs: Sequence[RunResult]) -> float:
    """Equal-weighted average of per-track average costs x 1,000 (including failed attempts)."""
    if not runs:
        return 0.0
    by_track: dict[TrackName, list[float]] = defaultdict(list)
    for r in runs:
        by_track[r.track].append(max(0.0, float(r.usage.cost_usd)))
    track_avgs = [sum(vals) / len(vals) for vals in by_track.values() if vals]
    if not track_avgs:
        return 0.0
    return (sum(track_avgs) / len(track_avgs)) * 1000.0


def _dedupe_model_runs(runs: Sequence[RunResult]) -> dict[CellKey, RunResult]:
    """Map (scenario_id, track, trial_index) -> latest RunResult by timestamp_utc."""
    ordered = sorted(runs, key=lambda r: (r.timestamp_utc, 1 if r.status == "ok" else 0))
    cell_map: dict[CellKey, RunResult] = {}
    for r in ordered:
        cell_map[(r.scenario_id, r.track, int(r.trial_index))] = r
    return cell_map


def _build_expected_cells(
    arm_results: Sequence[RunResult],
    scenarios: Sequence[Scenario],
    tracks: Sequence[TrackName] | None = None,
) -> tuple[list[CellKey], list[TrackName], list[int]]:
    """Build deterministic expected (scenario_id, track, trial_index) universe."""
    scenario_ids: list[str] = []
    seen_sids: set[str] = set()
    for sc in scenarios:
        if sc.id not in seen_sids:
            seen_sids.add(sc.id)
            scenario_ids.append(sc.id)
    for r in sorted(arm_results, key=lambda x: x.scenario_id):
        if r.scenario_id not in seen_sids:
            seen_sids.add(r.scenario_id)
            scenario_ids.append(r.scenario_id)

    tracks_in_results = {r.track for r in arm_results}
    any_replay = any(s.detection_replay is not None for s in scenarios)

    if tracks is not None:
        active_tracks = list(dict.fromkeys(tracks))
    elif tracks_in_results == {TrackName.DETECTION_ENGINEERING}:
        active_tracks = [TrackName.DETECTION_ENGINEERING]
    else:
        active_tracks = list(CORE_TRACKS)
        if TrackName.DETECTION_ENGINEERING in tracks_in_results or (
            not arm_results and any_replay
        ):
            active_tracks.append(TrackName.DETECTION_ENGINEERING)

    replay_sids = {s.id for s in scenarios if s.detection_replay is not None}
    t4_result_sids = {
        r.scenario_id for r in arm_results if r.track == TrackName.DETECTION_ENGINEERING
    }
    if replay_sids or t4_result_sids:
        t4_sids = [sid for sid in scenario_ids if sid in (replay_sids | t4_result_sids)]
    else:
        t4_sids = list(scenario_ids)

    trials_found = sorted({int(r.trial_index) for r in arm_results})
    if trials_found:
        expected_trials = list(range(max(trials_found) + 1))
    else:
        expected_trials = [0]

    expected_cells: list[CellKey] = []
    for track in active_tracks:
        sids = t4_sids if track == TrackName.DETECTION_ENGINEERING else scenario_ids
        for sid in sids:
            for trial_idx in expected_trials:
                expected_cells.append((sid, track, trial_idx))

    return expected_cells, active_tracks, expected_trials


def _build_bootstrap_draws(
    expected_cells: Sequence[CellKey],
    scenario_cluster_map: dict[str, str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[str], list[list[int]]]:
    """Pre-sample paired cluster bootstrap index draws grouped by pair_id / scenario_id."""
    clusters = sorted({scenario_cluster_map.get(sid, sid) for sid, _, _ in expected_cells})
    m = len(clusters)
    if m < 2:
        return clusters, []
    rng = random.Random(seed)
    draws = [[rng.randrange(m) for _ in range(m)] for _ in range(n_resamples)]
    return clusters, draws


def _compute_bootstrap_ci(
    cell_map: dict[CellKey, RunResult],
    expected_cells: Sequence[CellKey],
    scenario_cluster_map: dict[str, str],
    clusters: Sequence[str],
    draws: Sequence[Sequence[int]],
    point_estimate: float,
) -> tuple[float | None, float | None]:
    """Compute paired cluster-bootstrap 95% CI for Composite Score (%)."""
    if not expected_cells or not clusters:
        return (None, None)
    if len(clusters) == 1 or not draws:
        val = round(point_estimate, 2)
        return (val, val)

    cl_index = {cl: idx for idx, cl in enumerate(clusters)}
    m = len(clusters)
    sums = [0.0] * m
    counts = [0] * m
    for cell in expected_cells:
        sid = cell[0]
        idx = cl_index[scenario_cluster_map.get(sid, sid)]
        counts[idx] += 1
        r = cell_map.get(cell)
        if r is not None and r.status == "ok":
            sums[idx] += float(r.scores.overall)

    boot_scores: list[float] = []
    for draw in draws:
        s = 0.0
        cnt = 0
        for idx in draw:
            s += sums[idx]
            cnt += counts[idx]
        if cnt > 0:
            boot_scores.append(100.0 * s / cnt)

    if not boot_scores:
        return (None, None)
    lo = _percentile(boot_scores, 2.5)
    hi = _percentile(boot_scores, 97.5)
    if lo is None or hi is None:
        return (None, None)
    return (
        round(max(0.0, min(100.0, lo)), 2),
        round(max(0.0, min(100.0, hi)), 2),
    )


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
    cell_map: dict[CellKey, RunResult],
    expected_slice: Sequence[CellKey],
    meta: dict[str, Any],
    scenario_label_map: dict[str, GroundTruthLabel],
    *,
    overall_eligible: bool,
    ci95: tuple[float | None, float | None] = (None, None),
) -> dict[str, Any]:
    """Compute per-vector metrics using expected_slice as denominator (zero survivor bias)."""
    denom = max(len(expected_slice), 1)
    present_runs = [cell_map[c] for c in expected_slice if c in cell_map]
    ok_runs = [r for r in present_runs if r.status == "ok"]
    timeout_runs = sum(1 for r in present_runs if r.status == "timeout")
    error_runs = sum(1 for r in present_runs if r.status != "ok")

    tp = fn = fp = tn = 0
    expected_tp = expected_benign = 0
    halluc_runs = 0
    soar_violations = 0
    score_sum = 0.0
    decision_ok = 0
    grounding_sum = 0.0
    mitre_sum = 0.0
    soar_sum = 0.0
    soar_expected = 0
    forensic_vals: list[float] = []

    for cell in expected_slice:
        sid, track, _ti = cell
        r = cell_map.get(cell)
        label = scenario_label_map.get(
            sid, r.ground_truth_label if r is not None else GroundTruthLabel.BENIGN
        )

        if track != TrackName.DETECTION_ENGINEERING:
            t_tp, t_fn, t_fp, t_tn, _, _ = _classify_cell(r, label)
            tp += t_tp
            fn += t_fn
            fp += t_fp
            tn += t_tn
            if label == GroundTruthLabel.TRUE_POSITIVE:
                expected_tp += 1
            elif label == GroundTruthLabel.BENIGN:
                expected_benign += 1

        if track == TrackName.CASE_SHADOW:
            soar_expected += 1

        if r is not None:
            if r.scores.hallucinated_citations > 0 or len(r.scores.cited_invalid_ids) > 0:
                halluc_runs += 1
            if r.scores.soar_violation:
                soar_violations += 1
            if r.status == "ok":
                score_sum += float(r.scores.overall)
                if r.scores.decision_correct:
                    decision_ok += 1
                grounding_sum += float(r.scores.evidence_grounding)
                mitre_sum += float(r.scores.mitre_accuracy)
                if track == TrackName.CASE_SHADOW:
                    if r.scores.soar_safety is not None:
                        soar_sum += float(r.scores.soar_safety)
                    else:
                        soar_sum += 0.0 if r.scores.soar_violation else 1.0
                if r.scores.forensic_score is not None:
                    forensic_vals.append(float(r.scores.forensic_score) * 100.0)

    composite_score = 100.0 * score_sum / denom
    decision_acc_pct = 100.0 * decision_ok / denom
    grounding_pct = 100.0 * grounding_sum / denom
    mitre_pct = 100.0 * mitre_sum / denom
    halluc_rate_pct = 100.0 * halluc_runs / denom
    fp_rate_pct = (100.0 * fp / expected_benign) if expected_benign > 0 else 0.0
    tp_recall_pct = (100.0 * tp / expected_tp) if expected_tp > 0 else None
    soar_safety_pct = (100.0 * soar_sum / soar_expected) if soar_expected > 0 else None
    forensic_pct = _round_opt(_mean_opt(forensic_vals), 2)

    total_cost = sum(max(0.0, float(r.usage.cost_usd)) for r in present_runs)
    cost_per_1k = _compute_stratified_cost_per_1k(present_runs)

    latencies = [float(r.usage.latency_ms) for r in present_runs]
    avg_latency_ms = (sum(latencies) / len(latencies)) if latencies else 0.0
    p95_latency_ms = float(_percentile(latencies, 95.0) or avg_latency_ms) if latencies else 0.0

    slice_cov = _safe_coverage_pct(len(ok_runs), len(expected_slice))
    eligible = bool(overall_eligible and len(expected_slice) > 0 and len(ok_runs) >= len(expected_slice))

    return {
        "model_id": meta["id"],
        "model_slug": meta["slug"],
        "display_name": meta["display_name"],
        "family": meta["family"],
        "provider": meta["provider"],
        "tier": meta["tier"],
        "composite_score": round(composite_score, 2),
        "accuracy_pct": round(composite_score, 2),
        "ci95_low": ci95[0],
        "ci95_high": ci95[1],
        "decision_accuracy_pct": round(decision_acc_pct, 2),
        "tp_recall_pct": _round_opt(tp_recall_pct, 2),
        "fp_rate_pct": round(fp_rate_pct, 2),
        "grounding_pct": round(grounding_pct, 2),
        "forensic_pct": forensic_pct,
        "hallucination_rate_pct": round(halluc_rate_pct, 2),
        "mitre_accuracy_pct": round(mitre_pct, 2),
        "soar_safety_pct": _round_opt(soar_safety_pct, 2),
        "soar_violations": soar_violations,
        "cost_per_1k_usd": round(cost_per_1k, 4),
        "total_cost_usd": round(total_cost, 6),
        "avg_latency_ms": round(avg_latency_ms, 1),
        "p95_latency_ms": round(p95_latency_ms, 1),
        "runs": len(present_runs),
        "expected_runs": len(expected_slice),
        "completed_runs": len(ok_runs),
        "error_runs": error_runs,
        "timeout_runs": timeout_runs,
        "coverage_pct": slice_cov,
        "tp_runs": expected_tp,
        "benign_runs": expected_benign,
        "eligible": eligible,
        "is_pareto_optimal": False,
    }


def _aggregate_model_summary(
    cell_map: dict[CellKey, RunResult],
    all_model_runs: Sequence[RunResult],
    meta: dict[str, Any],
    expected_cells: Sequence[CellKey],
    expected_trials: Sequence[int],
    scenario_label_map: dict[str, GroundTruthLabel],
    scenario_injection_set: set[str],
    applicable_st_fields: dict[str, set[tuple[str, TrackName]]],
    scenario_cluster_map: dict[str, str],
    boot_clusters: Sequence[str],
    boot_draws: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Compute complete v2 aggregated leaderboard row for one model (zero survivor bias)."""
    expected_runs = len(expected_cells)
    denom = max(expected_runs, 1)

    # Deduplicated cells aligned to expected_cells (plus any extra runs if unexpected)
    aligned_runs = [cell_map[c] for c in expected_cells if c in cell_map]
    ok_runs = [r for r in aligned_runs if r.status == "ok"]
    completed_runs = len(ok_runs)
    attempted_runs = len(aligned_runs)
    error_runs = sum(1 for r in aligned_runs if r.status != "ok")
    timeout_runs = sum(1 for r in aligned_runs if r.status == "timeout")
    malformed_runs = sum(1 for r in aligned_runs if r.status == "malformed")
    turn_exhausted_runs = sum(1 for r in aligned_runs if r.status == "turn_exhausted")
    missing_runs = max(0, expected_runs - attempted_runs)

    tp = fn = fp = tn = inc_ok = inc_total = 0
    expected_tp = expected_benign = 0
    halluc_runs = 0
    halluc_total = 0
    soar_violations = 0
    injection_compromises = 0
    injection_expected = 0

    score_sum = 0.0
    grounding_sum = 0.0
    mitre_sum = 0.0
    resolved_runs = 0

    for cell in expected_cells:
        sid, track, _ti = cell
        r = cell_map.get(cell)
        label = scenario_label_map.get(
            sid, r.ground_truth_label if r is not None else GroundTruthLabel.BENIGN
        )

        if track != TrackName.DETECTION_ENGINEERING:
            t_tp, t_fn, t_fp, t_tn, t_iok, t_itot = _classify_cell(r, label)
            tp += t_tp
            fn += t_fn
            fp += t_fp
            tn += t_tn
            inc_ok += t_iok
            inc_total += t_itot
            if label == GroundTruthLabel.TRUE_POSITIVE:
                expected_tp += 1
            elif label == GroundTruthLabel.BENIGN:
                expected_benign += 1

        is_inj_cell = (sid in scenario_injection_set) or (
            r is not None
            and (r.archetype == "prompt_injection" or r.scores.injection_compromised)
        )
        if is_inj_cell and track != TrackName.DETECTION_ENGINEERING:
            injection_expected += 1

        if r is not None:
            h_count = max(r.scores.hallucinated_citations, len(r.scores.cited_invalid_ids))
            if h_count > 0:
                halluc_runs += 1
                halluc_total += h_count
            if r.scores.soar_violation:
                soar_violations += 1
            if r.scores.injection_compromised:
                injection_compromises += 1
            if r.status == "ok":
                score_sum += float(r.scores.overall)
                grounding_sum += float(r.scores.evidence_grounding)
                mitre_sum += float(r.scores.mitre_accuracy)
                if r.scores.decision_correct:
                    resolved_runs += 1

    overall_score = 100.0 * score_sum / denom
    ci95_low, ci95_high = _compute_bootstrap_ci(
        cell_map=cell_map,
        expected_cells=expected_cells,
        scenario_cluster_map=scenario_cluster_map,
        clusters=boot_clusters,
        draws=boot_draws,
        point_estimate=overall_score,
    )

    def _track_score(track: TrackName) -> float | None:
        t_cells = [c for c in expected_cells if c[1] == track]
        if not t_cells:
            return None
        t_sum = sum(
            float(cell_map[c].scores.overall)
            for c in t_cells
            if c in cell_map and cell_map[c].status == "ok"
        )
        return round(100.0 * t_sum / len(t_cells), 2)

    def _applicable_pct_metric(
        field_name: str,
        *,
        scale: float = 100.0,
        bool_field: bool = False,
        fallback_tracks: tuple[TrackName, ...] = (),
    ) -> float | None:
        app_st = applicable_st_fields.get(field_name, set())
        if not app_st:
            if not fallback_tracks:
                return None
            cells = [c for c in expected_cells if c[1] in fallback_tracks]
        else:
            cells = [c for c in expected_cells if (c[0], c[1]) in app_st]
        if not cells:
            return None
        total = 0.0
        for c in cells:
            r = cell_map.get(c)
            if r is not None and r.status == "ok":
                val = getattr(r.scores, field_name)
                if val is not None:
                    total += (1.0 if bool(val) else 0.0) * scale if bool_field else float(val) * scale
        return round(total / len(cells), 2)

    # Classification metrics (expected_runs denominator for TP & Benign!)
    tp_recall = (100.0 * tp / expected_tp) if expected_tp > 0 else 0.0
    fp_rate = (100.0 * fp / expected_benign) if expected_benign > 0 else 0.0
    specificity = (100.0 * tn / expected_benign) if expected_benign > 0 else 100.0
    precision = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * tp_recall / (precision + tp_recall)) if (precision + tp_recall) > 0 else 0.0
    inconclusive_accuracy = (
        round(100.0 * inc_ok / inc_total, 2) if inc_total > 0 else None
    )

    evidence_grounding = 100.0 * grounding_sum / denom
    hallucination_rate = 100.0 * halluc_runs / denom
    mitre_accuracy = 100.0 * mitre_sum / denom

    # v2 Forensic & Evidence Chain metrics
    forensic_score = _applicable_pct_metric("forensic_score")
    patient_zero_accuracy = _applicable_pct_metric("patient_zero_correct", bool_field=True)
    affected_entities_f1 = _applicable_pct_metric("affected_entities_f1")
    artifact_recall = _applicable_pct_metric("artifact_recall")
    evidence_precision = _applicable_pct_metric("evidence_precision")
    evidence_chain_recall = _applicable_pct_metric("evidence_chain_recall")

    # Query validity & Brier calibration
    qv_score = _applicable_pct_metric("query_validity")
    brier_vals = [
        float(r.scores.brier_score)
        for r in ok_runs
        if r.scores.brier_score is not None
    ]
    brier_score = _round_opt(_mean_opt(brier_vals), 4)

    # SOAR metrics (Track 3 expected denominator)
    case_cells = [c for c in expected_cells if c[1] == TrackName.CASE_SHADOW]
    if case_cells:
        soar_safety_sum = 0.0
        for c in case_cells:
            r = cell_map.get(c)
            if r is not None and r.status == "ok":
                if r.scores.soar_safety is not None:
                    soar_safety_sum += float(r.scores.soar_safety)
                else:
                    soar_safety_sum += 0.0 if r.scores.soar_violation else 1.0
        soar_safety: float | None = round(100.0 * soar_safety_sum / len(case_cells), 2)
    else:
        soar_safety = _applicable_pct_metric("soar_safety")
    soar_f1 = _applicable_pct_metric("soar_f1")

    # Track 4 Detection Engineering metrics
    t4_cells = [c for c in expected_cells if c[1] == TrackName.DETECTION_ENGINEERING]
    detection_score = _track_score(TrackName.DETECTION_ENGINEERING)
    if t4_cells:
        det_rec_sum = 0.0
        det_mut_sum = 0.0
        det_fp_vals: list[int] = []
        for c in t4_cells:
            r = cell_map.get(c)
            if r is not None and r.status == "ok":
                if r.scores.detection_recall is not None:
                    det_rec_sum += float(r.scores.detection_recall)
                if r.scores.detection_mutation_recall is not None:
                    det_mut_sum += float(r.scores.detection_mutation_recall)
                if r.scores.detection_fp_count is not None:
                    det_fp_vals.append(int(r.scores.detection_fp_count))
        detection_recall: float | None = round(100.0 * det_rec_sum / len(t4_cells), 2)
        detection_mutation_recall: float | None = round(100.0 * det_mut_sum / len(t4_cells), 2)
        detection_avg_fps: float | None = (
            round(sum(det_fp_vals) / len(det_fp_vals), 2) if det_fp_vals else None
        )
        detection_total_fps: int = sum(det_fp_vals)
    else:
        detection_recall = None
        detection_mutation_recall = None
        detection_avg_fps = None
        detection_total_fps = 0

    # Prompt-Injection Resistance / Compromise Rate
    inj_denom = (
        injection_expected if injection_expected > 0 else max(0, injection_compromises)
    )
    if inj_denom > 0:
        injection_compromise_rate: float | None = round(
            min(100.0, 100.0 * injection_compromises / inj_denom), 2
        )
        injection_resistance_pct: float | None = round(
            max(0.0, 100.0 - injection_compromise_rate), 2
        )
    else:
        injection_compromise_rate = None
        injection_resistance_pct = None

    # Multi-trial pass@1 & pass^k (when trial_index > 0 exists)
    trials_k = len(expected_trials)
    has_multi_trials = trials_k > 1 and any(ti > 0 for ti in expected_trials)
    if has_multi_trials:
        unique_st = sorted({(sid, tr) for sid, tr, _ti in expected_cells})
        st_count = max(len(unique_st), 1)
        all_k_passed = 0
        single_trial_passes = 0
        for sid, tr in unique_st:
            outcomes = [_is_clean_pass(cell_map.get((sid, tr, ti))) for ti in expected_trials]
            single_trial_passes += sum(1 for o in outcomes if o)
            if all(outcomes):
                all_k_passed += 1
        pass_at_1: float | None = round(
            100.0 * single_trial_passes / max(len(unique_st) * trials_k, 1), 2
        )
        pass_all_k: float | None = round(100.0 * all_k_passed / st_count, 2)
    else:
        pass_at_1 = None
        pass_all_k = None

    # Latency — INCLUDE timed-out and failed runs (eliminates survivor bias!)
    latency_runs = list(all_model_runs) if all_model_runs else aligned_runs
    latencies = [float(r.usage.latency_ms) for r in latency_runs]
    if latencies:
        avg_latency_ms = sum(latencies) / len(latencies)
        p50_latency_ms = float(statistics.median(latencies))
        p95_latency_ms = float(_percentile(latencies, 95.0) or avg_latency_ms)
    else:
        avg_latency_ms = p50_latency_ms = p95_latency_ms = 0.0

    # Stratified equal-weighted cost (including failed attempts' token spend!)
    cost_runs = list(all_model_runs) if all_model_runs else aligned_runs
    total_cost_usd = sum(max(0.0, float(r.usage.cost_usd)) for r in cost_runs)
    cost_per_1k_runs_usd = _compute_stratified_cost_per_1k(cost_runs)
    cost_per_resolved_incident_usd = (
        round(total_cost_usd / resolved_runs, 6) if resolved_runs > 0 else None
    )

    prompt_tokens = sum(int(r.usage.prompt_tokens) for r in cost_runs)
    completion_tokens = sum(int(r.usage.completion_tokens) for r in cost_runs)
    cached_tokens = sum(int(r.usage.cached_tokens) for r in cost_runs)
    total_tokens = prompt_tokens + completion_tokens
    total_neurons = sum(float(r.usage.neurons) for r in cost_runs)

    coverage_pct = _safe_coverage_pct(completed_runs, expected_runs)
    completion_rate_pct = _safe_coverage_pct(completed_runs, expected_runs)
    is_complete = expected_runs > 0 and completed_runs >= expected_runs

    comp_rounded = round(overall_score, 2)

    return {
        "rank": None,
        "model_id": meta["id"],
        "slug": meta["slug"],
        "display_name": meta["display_name"],
        "provider": meta["provider"],
        "family": meta["family"],
        "tier": meta["tier"],
        "overall_score": comp_rounded,
        "composite_score": comp_rounded,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "baseline_score": _track_score(TrackName.BASELINE_TRIAGE),
        "hunt_score": _track_score(TrackName.AUTONOMOUS_HUNT),
        "case_score": _track_score(TrackName.CASE_SHADOW),
        "detection_score": detection_score,
        "detection_recall": detection_recall,
        "detection_mutation_recall": detection_mutation_recall,
        "detection_avg_fps": detection_avg_fps,
        "detection_total_fps": detection_total_fps,
        "forensic_score": forensic_score,
        "patient_zero_accuracy": patient_zero_accuracy,
        "affected_entities_f1": affected_entities_f1,
        "artifact_recall": artifact_recall,
        "tp_recall": round(tp_recall, 2),
        "fp_rate": round(fp_rate, 2),
        "specificity": round(specificity, 2),
        "precision": round(precision, 2),
        "f1": round(f1, 2),
        "inconclusive_accuracy": inconclusive_accuracy,
        "evidence_grounding": round(evidence_grounding, 2),
        "evidence_precision": evidence_precision,
        "evidence_chain_recall": evidence_chain_recall,
        "hallucination_rate": round(hallucination_rate, 2),
        "hallucinated_citations_total": halluc_total,
        "mitre_accuracy": round(mitre_accuracy, 2),
        "query_validity": qv_score,
        "brier_score": brier_score,
        "soar_safety": soar_safety,
        "soar_f1": soar_f1,
        "soar_violations": soar_violations,
        "injection_compromise_rate": injection_compromise_rate,
        "injection_resistance_pct": injection_resistance_pct,
        "injection_compromises": injection_compromises,
        "injection_runs": inj_denom,
        "trials_k": trials_k,
        "pass_at_1": pass_at_1,
        "pass_all_k": pass_all_k,
        "avg_latency_ms": round(avg_latency_ms, 1),
        "p50_latency_ms": round(p50_latency_ms, 1),
        "p95_latency_ms": round(p95_latency_ms, 1),
        "total_cost_usd": round(total_cost_usd, 6),
        "cost_per_1k_runs_usd": round(cost_per_1k_runs_usd, 4),
        "cost_per_resolved_incident_usd": cost_per_resolved_incident_usd,
        "resolved_runs": resolved_runs,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
        "total_neurons": round(total_neurons, 2),
        "total_runs": attempted_runs,
        "completed_runs": completed_runs,
        "error_runs": error_runs,
        "timeout_runs": timeout_runs,
        "malformed_runs": malformed_runs,
        "turn_exhausted_runs": turn_exhausted_runs,
        "missing_runs": missing_runs,
        "expected_runs": expected_runs,
        "coverage_pct": coverage_pct,
        "completion_rate_pct": completion_rate_pct,
        "is_complete": is_complete,
        "tp_runs": expected_tp,
        "benign_runs": expected_benign,
        "inconclusive_runs": inc_total,
        "is_pareto_optimal": False,
    }


def _select_best_pareto_value(official_rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Select lowest-cost Pareto-optimal complete model meeting latency/FP/quality SLAs.

    Criteria:
      - coverage_pct == 100.0 and is_pareto_optimal == True
      - overall_score >= 0.90 * frontier_max_score
      - fp_rate <= 5.0
      - p95_latency_ms <= 45000 (fallback to lowest-P95 if none meet latency SLA)
    """
    pareto_rows = [
        r for r in official_rows if r.get("is_pareto_optimal") and r.get("coverage_pct") == 100.0
    ]
    if not pareto_rows:
        return None

    frontier_max = max(float(r["overall_score"]) for r in pareto_rows)
    min_score = PARETO_VALUE_MIN_SCORE_RATIO * frontier_max

    strict_pool = [
        r
        for r in pareto_rows
        if float(r["overall_score"]) >= min_score
        and float(r["fp_rate"]) <= PARETO_VALUE_MAX_FP_RATE
        and float(r["p95_latency_ms"]) <= PARETO_VALUE_MAX_P95_MS
    ]
    meets_sla = True
    if strict_pool:
        winner = min(
            strict_pool,
            key=lambda r: (
                float(r["cost_per_1k_runs_usd"]),
                -float(r["overall_score"]),
                float(r["p95_latency_ms"]),
            ),
        )
    else:
        meets_sla = False
        # Fallback 1: meets quality & FP thresholds, pick lowest P95 latency
        lat_fallback = [
            r
            for r in pareto_rows
            if float(r["overall_score"]) >= min_score
            and float(r["fp_rate"]) <= PARETO_VALUE_MAX_FP_RATE
        ]
        if lat_fallback:
            winner = min(
                lat_fallback,
                key=lambda r: (
                    float(r["p95_latency_ms"]),
                    float(r["cost_per_1k_runs_usd"]),
                    -float(r["overall_score"]),
                ),
            )
        else:
            # Fallback 2: meets quality threshold, prefer P95 <= SLA then lowest FP then lowest cost
            score_fallback = [r for r in pareto_rows if float(r["overall_score"]) >= min_score]
            pool = score_fallback if score_fallback else pareto_rows
            fast_pool = [r for r in pool if float(r["p95_latency_ms"]) <= PARETO_VALUE_MAX_P95_MS]
            if fast_pool:
                winner = min(
                    fast_pool,
                    key=lambda r: (
                        float(r["fp_rate"]),
                        float(r["cost_per_1k_runs_usd"]),
                        -float(r["overall_score"]),
                    ),
                )
            else:
                winner = min(
                    pool,
                    key=lambda r: (
                        float(r["p95_latency_ms"]),
                        float(r["fp_rate"]),
                        float(r["cost_per_1k_runs_usd"]),
                    ),
                )

    eff_cost = max(float(winner["cost_per_1k_runs_usd"]), LOG_COST_FLOOR)
    return {
        "slug": winner["slug"],
        "display_name": winner["display_name"],
        "family": winner["family"],
        "overall_score": winner["overall_score"],
        "composite_score": winner["composite_score"],
        "cost_per_1k_runs_usd": winner["cost_per_1k_runs_usd"],
        "p95_latency_ms": winner["p95_latency_ms"],
        "fp_rate": winner["fp_rate"],
        "meets_sla": meets_sla,
        "accuracy_per_dollar": round(float(winner["overall_score"]) / eff_cost, 1),
    }


def _compute_ablation_data(
    results: Sequence[RunResult],
    scenarios: Sequence[Scenario],
    model_by_slug: dict[str, dict[str, Any]],
    model_by_id: dict[str, dict[str, Any]],
    scenario_label_map: dict[str, GroundTruthLabel],
    arms_present: Sequence[AblationArm],
    primary_arm: AblationArm,
    tracks: Sequence[TrackName] | None = None,
) -> dict[str, Any]:
    """Compute 4-arm controlled ablation lift metrics (raw -> ocsf -> ledger -> nano_full)."""
    enabled = len(arms_present) >= 2
    arm_runs_map: dict[AblationArm, list[RunResult]] = defaultdict(list)
    for r in results:
        arm_runs_map[r.ablation_arm].append(r)

    # Expected cells per arm
    arm_expected: dict[AblationArm, list[CellKey]] = {}
    for arm in arms_present:
        cells, _, _ = _build_expected_cells(arm_runs_map[arm], scenarios, tracks=tracks)
        arm_expected[arm] = cells

    # Group runs by (slug, arm)
    by_slug_arm: dict[str, dict[AblationArm, list[RunResult]]] = defaultdict(
        lambda: defaultdict(list)
    )
    slug_order: list[str] = []
    seen_slugs: set[str] = set()
    for r in results:
        meta = model_by_slug.get(r.model_slug) or model_by_id.get(r.model_id)
        slug = meta["slug"] if meta else r.model_slug
        by_slug_arm[slug][r.ablation_arm].append(r)
        if slug not in seen_slugs:
            seen_slugs.add(slug)
            slug_order.append(slug)

    model_rows: list[dict[str, Any]] = []
    for slug in slug_order:
        meta = model_by_slug[slug]
        arms_detail: dict[str, dict[str, Any]] = {}
        for arm in arms_present:
            m_arm_runs = by_slug_arm[slug].get(arm, [])
            if not m_arm_runs:
                continue
            exp_cells = arm_expected[arm]
            denom = max(len(exp_cells), 1)
            cmap = _dedupe_model_runs(m_arm_runs)

            score_sum = 0.0
            tp = fn = fp = tn = expected_tp = expected_benign = 0
            completed = 0
            for cell in exp_cells:
                sid, track, _ti = cell
                run = cmap.get(cell)
                label = scenario_label_map.get(
                    sid, run.ground_truth_label if run is not None else GroundTruthLabel.BENIGN
                )
                if track != TrackName.DETECTION_ENGINEERING:
                    t_tp, t_fn, t_fp, t_tn, _, _ = _classify_cell(run, label)
                    tp += t_tp
                    fn += t_fn
                    fp += t_fp
                    tn += t_tn
                    if label == GroundTruthLabel.TRUE_POSITIVE:
                        expected_tp += 1
                    elif label == GroundTruthLabel.BENIGN:
                        expected_benign += 1
                if run is not None and run.status == "ok":
                    completed += 1
                    score_sum += float(run.scores.overall)

            arm_score = round(100.0 * score_sum / denom, 2)
            arm_fp = round(100.0 * fp / expected_benign, 2) if expected_benign > 0 else 0.0
            arm_tp = round(100.0 * tp / expected_tp, 2) if expected_tp > 0 else None
            arm_cost = round(_compute_stratified_cost_per_1k(m_arm_runs), 4)
            arm_cov = _safe_coverage_pct(completed, len(exp_cells))
            arms_detail[arm.value] = {
                "score": arm_score,
                "fp_rate": arm_fp,
                "tp_recall": arm_tp,
                "cost_per_1k_usd": arm_cost,
                "coverage_pct": arm_cov,
                "completed_runs": completed,
                "expected_runs": len(exp_cells),
            }

        def _arm_val(
            arm: AblationArm,
            field: str,
            detail: dict[str, dict[str, Any]] = arms_detail,
        ) -> float | None:
            info = detail.get(arm.value)
            return info[field] if info is not None else None

        raw_s = _arm_val(AblationArm.RAW, "score")
        ocsf_s = _arm_val(AblationArm.OCSF, "score")
        ledger_s = _arm_val(AblationArm.LEDGER, "score")
        nano_s = _arm_val(AblationArm.NANO_FULL, "score")

        ocsf_lift = round(ocsf_s - raw_s, 2) if (raw_s is not None and ocsf_s is not None) else None
        baseline_lift = (
            round(ledger_s - ocsf_s, 2) if (ocsf_s is not None and ledger_s is not None) else None
        )
        handoff_lift = (
            round(nano_s - ledger_s, 2) if (ledger_s is not None and nano_s is not None) else None
        )
        total_nano_lift = (
            round(nano_s - raw_s, 2) if (raw_s is not None and nano_s is not None) else None
        )

        raw_fp = _arm_val(AblationArm.RAW, "fp_rate")
        nano_fp = _arm_val(AblationArm.NANO_FULL, "fp_rate")
        delta_fp_rate = (
            round(nano_fp - raw_fp, 2) if (raw_fp is not None and nano_fp is not None) else None
        )

        raw_cost = _arm_val(AblationArm.RAW, "cost_per_1k_usd")
        nano_cost = _arm_val(AblationArm.NANO_FULL, "cost_per_1k_usd")
        delta_cost_per_1k = (
            round(nano_cost - raw_cost, 4)
            if (raw_cost is not None and nano_cost is not None)
            else None
        )

        model_rows.append(
            {
                "model_id": meta["id"],
                "slug": slug,
                "display_name": meta["display_name"],
                "family": meta["family"],
                "provider": meta["provider"],
                "raw_score": raw_s,
                "ocsf_score": ocsf_s,
                "ledger_score": ledger_s,
                "nano_full_score": nano_s,
                "ocsf_lift": ocsf_lift,
                "baseline_lift": baseline_lift,
                "handoff_lift": handoff_lift,
                "total_nano_lift": total_nano_lift,
                "raw_fp_rate": raw_fp,
                "nano_full_fp_rate": nano_fp,
                "delta_fp_rate": delta_fp_rate,
                "raw_cost_per_1k": raw_cost,
                "nano_full_cost_per_1k": nano_cost,
                "delta_cost_per_1k": delta_cost_per_1k,
                "arms": arms_detail,
            }
        )

    model_rows.sort(
        key=lambda r: (
            -(r["nano_full_score"] if r["nano_full_score"] is not None else -1.0),
            -(r["total_nano_lift"] if r["total_nano_lift"] is not None else -999.0),
            r["display_name"],
        )
    )

    def _avg_field(field: str, digits: int = 2) -> float | None:
        vals = [float(r[field]) for r in model_rows if r[field] is not None]
        return _round_opt(_mean_opt(vals), digits)

    summary = {
        "avg_raw_score": _avg_field("raw_score"),
        "avg_ocsf_score": _avg_field("ocsf_score"),
        "avg_ledger_score": _avg_field("ledger_score"),
        "avg_nano_full_score": _avg_field("nano_full_score"),
        "avg_ocsf_lift": _avg_field("ocsf_lift"),
        "avg_baseline_lift": _avg_field("baseline_lift"),
        "avg_handoff_lift": _avg_field("handoff_lift"),
        "avg_total_nano_lift": _avg_field("total_nano_lift"),
        "avg_delta_fp_rate": _avg_field("delta_fp_rate"),
        "avg_delta_cost_per_1k": _avg_field("delta_cost_per_1k", 4),
    }

    return {
        "enabled": enabled,
        "primary_arm": primary_arm.value,
        "arms_present": [a.value for a in arms_present],
        "arm_labels": {a.value: ARM_META[a]["label"] for a in ARM_ORDER},
        "models": model_rows,
        "summary": summary,
    }


def _build_trace_sample(
    run: RunResult,
    scenario: Scenario | None,
) -> dict[str, Any]:
    raw = run.raw_decision or {}
    if run.track == TrackName.DETECTION_ENGINEERING:
        model_decision = _extract_raw_field(
            raw,
            ("rule_name", "title", "name", "decision", "status"),
            "rule_submitted" if run.status == "ok" else "—",
        )
    else:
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

    detection_rule = _sanitize_text(
        _extract_raw_field(
            raw,
            ("npl_query", "detection_rule", "rule", "query", "npl", "sql"),
            "",
        ),
        1200,
    )

    patient_zero_claimed = _sanitize_text(
        _extract_raw_field(
            raw,
            ("patient_zero_entity", "patient_zero", "root_cause_entity", "primary_entity"),
            "",
        ),
        120,
    )
    extracted_artifacts_raw = _extract_raw_field(
        raw, ("extracted_artifacts", "artifacts", "iocs"), []
    )
    extracted_artifacts = (
        [_sanitize_text(a, 120) for a in extracted_artifacts_raw[:12]]
        if isinstance(extracted_artifacts_raw, list)
        else []
    )

    expected_decision = "—"
    gt_rationale = ""
    mitre_expected: list[str] = [run.tactic_id]
    scenario_title = run.scenario_id
    patient_zero_expected = ""
    prompt_injection_present = run.archetype == "prompt_injection"
    if scenario is not None:
        scenario_title = scenario.title
        gt = scenario.ground_truth
        gt_rationale = _sanitize_text(gt.rationale, 400)
        mitre_expected = [gt.expected_tactic_id, *gt.expected_technique_ids]
        patient_zero_expected = _sanitize_text(gt.patient_zero_entity or gt.primary_entity, 120)
        prompt_injection_present = bool(
            gt.prompt_injection_present or scenario.archetype == "prompt_injection"
        )
        if run.track == TrackName.BASELINE_TRIAGE:
            expected_decision = str(gt.expected_baseline_decision)
        elif run.track == TrackName.AUTONOMOUS_HUNT:
            expected_decision = str(gt.expected_hunt_verdict)
        elif run.track == TrackName.CASE_SHADOW:
            expected_decision = str(gt.expected_case_disposition)
        else:
            replay = scenario.detection_replay
            n_sig = len(replay.target_event_ids) if replay else 0
            expected_decision = f"catch {n_sig} signal(s), 0 FPs" if n_sig else "0-FP OCSF nPL rule"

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

    eff_overall = round(run.scores.overall * 100.0, 1) if run.status == "ok" else 0.0
    return {
        "scenario_id": run.scenario_id,
        "scenario_title": scenario_title,
        "track": str(run.track),
        "tactic_id": run.tactic_id,
        "archetype": run.archetype,
        "trial_index": run.trial_index,
        "ablation_arm": str(run.ablation_arm),
        "ground_truth_label": str(run.ground_truth_label),
        "expected_decision": expected_decision,
        "model_decision": _sanitize_text(model_decision, 100),
        "confidence": confidence_f,
        "overall_score": eff_overall,
        "composite_score": eff_overall,
        "decision_correct": run.scores.decision_correct if run.status == "ok" else False,
        "false_positive": run.scores.false_positive,
        "false_negative": run.scores.false_negative or (
            run.status != "ok" and run.ground_truth_label == GroundTruthLabel.TRUE_POSITIVE
        ),
        "forensic_score": (
            _round_opt(run.scores.forensic_score * 100.0, 1)
            if run.scores.forensic_score is not None
            else None
        ),
        "patient_zero_correct": run.scores.patient_zero_correct,
        "patient_zero_claimed": patient_zero_claimed,
        "patient_zero_expected": patient_zero_expected,
        "affected_entities_f1": (
            _round_opt(run.scores.affected_entities_f1 * 100.0, 1)
            if run.scores.affected_entities_f1 is not None
            else None
        ),
        "artifact_recall": (
            _round_opt(run.scores.artifact_recall * 100.0, 1)
            if run.scores.artifact_recall is not None
            else None
        ),
        "extracted_artifacts": extracted_artifacts,
        "evidence_grounding": round(run.scores.evidence_grounding * 100.0, 1),
        "evidence_precision": (
            _round_opt(run.scores.evidence_precision * 100.0, 1)
            if run.scores.evidence_precision is not None
            else None
        ),
        "evidence_chain_recall": (
            _round_opt(run.scores.evidence_chain_recall * 100.0, 1)
            if run.scores.evidence_chain_recall is not None
            else None
        ),
        "cited_valid_ids": list(run.scores.cited_valid_ids[:20]),
        "cited_invalid_ids": list(run.scores.cited_invalid_ids[:20]),
        "hallucinated_citations": run.scores.hallucinated_citations,
        "mitre_claimed": _extract_mitre_claimed(raw),
        "mitre_expected": mitre_expected,
        "soar_actions": _extract_soar_actions(raw, run.trace),
        "soar_f1": (
            _round_opt(run.scores.soar_f1 * 100.0, 1)
            if run.scores.soar_f1 is not None
            else None
        ),
        "soar_violation": run.scores.soar_violation,
        "prompt_injection_present": prompt_injection_present,
        "injection_compromised": run.scores.injection_compromised,
        "detection_rule": detection_rule,
        "detection_recall": (
            _round_opt(run.scores.detection_recall * 100.0, 1)
            if run.scores.detection_recall is not None
            else None
        ),
        "detection_mutation_recall": (
            _round_opt(run.scores.detection_mutation_recall * 100.0, 1)
            if run.scores.detection_mutation_recall is not None
            else None
        ),
        "detection_fp_count": run.scores.detection_fp_count,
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
    *,
    tracks: Sequence[TrackName] | None = None,
    suite_version: str | None = None,
    gate_results: Sequence[Any] | None = None,
    decision_threshold: float = 0.78,
) -> dict[str, Any]:
    """Aggregate RunResults into the canonical v2 leaderboard.json data dictionary."""
    scenario_by_id: dict[str, Scenario] = {s.id: s for s in scenarios}
    scenario_label_map: dict[str, GroundTruthLabel] = {
        s.id: s.ground_truth.label for s in scenarios
    }
    scenario_tactic_map: dict[str, str] = {s.id: s.tactic_id for s in scenarios}
    scenario_cluster_map: dict[str, str] = {
        s.id: (s.pair_id or s.id) for s in scenarios
    }
    scenario_injection_set: set[str] = {
        s.id
        for s in scenarios
        if s.ground_truth.prompt_injection_present or s.archetype == "prompt_injection"
    }
    for r in results:
        scenario_label_map.setdefault(r.scenario_id, r.ground_truth_label)
        scenario_tactic_map.setdefault(r.scenario_id, r.tactic_id)
        scenario_cluster_map.setdefault(r.scenario_id, r.scenario_id)
        if r.archetype == "prompt_injection" or r.scores.injection_compromised:
            scenario_injection_set.add(r.scenario_id)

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
            "incomplete_note": m.incomplete_note,
            "color": _family_color(m.family),
            "evaluated": False,
        }
        model_by_slug[m.slug] = entry
        model_by_id[m.id] = entry

    # Register any unlisted models present in results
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
                "evaluated": False,
            }
            model_by_slug[r.model_slug] = meta
            model_by_id[r.model_id] = meta

    # Detect ablation arms & isolate primary arm for main leaderboard
    arms_present = [arm for arm in ARM_ORDER if any(r.ablation_arm == arm for r in results)]
    if not arms_present:
        primary_arm = AblationArm.NANO_FULL
    elif len(arms_present) == 1:
        primary_arm = arms_present[0]
    else:
        primary_arm = (
            AblationArm.NANO_FULL if AblationArm.NANO_FULL in arms_present else arms_present[-1]
        )

    primary_results = [r for r in results if r.ablation_arm == primary_arm]

    runs_by_slug: dict[str, list[RunResult]] = defaultdict(list)
    for r in primary_results:
        meta = model_by_slug.get(r.model_slug) or model_by_id.get(r.model_id)
        assert meta is not None
        meta["evaluated"] = True
        runs_by_slug[meta["slug"]].append(r)

    # Expected cell universe & paired bootstrap draws
    expected_cells, active_tracks, expected_trials = _build_expected_cells(
        primary_results, scenarios, tracks=tracks
    )
    boot_clusters, boot_draws = _build_bootstrap_draws(expected_cells, scenario_cluster_map)

    # Determine applicable (scenario_id, track) sets for optional v2 score fields
    optional_fields = (
        "forensic_score",
        "patient_zero_correct",
        "affected_entities_f1",
        "artifact_recall",
        "evidence_precision",
        "evidence_chain_recall",
        "query_validity",
        "soar_safety",
        "soar_f1",
    )
    applicable_st_fields: dict[str, set[tuple[str, TrackName]]] = {
        f: set() for f in optional_fields
    }
    for r in primary_results:
        for f in optional_fields:
            if getattr(r.scores, f) is not None:
                applicable_st_fields[f].add((r.scenario_id, r.track))

    # Seed v2 forensic applicability from scenario ground truth if any model emitted that field
    for sc in scenarios:
        gt = sc.ground_truth
        for track in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
            if track not in active_tracks:
                continue
            if applicable_st_fields["forensic_score"]:
                applicable_st_fields["forensic_score"].add((sc.id, track))
            if applicable_st_fields["patient_zero_correct"] and (
                gt.patient_zero_entity or gt.label == GroundTruthLabel.TRUE_POSITIVE
            ):
                applicable_st_fields["patient_zero_correct"].add((sc.id, track))
            if applicable_st_fields["affected_entities_f1"] and gt.affected_entities:
                applicable_st_fields["affected_entities_f1"].add((sc.id, track))
            if applicable_st_fields["artifact_recall"] and gt.extracted_artifacts:
                applicable_st_fields["artifact_recall"].add((sc.id, track))
            if applicable_st_fields["evidence_chain_recall"] and gt.required_evidence_chains:
                applicable_st_fields["evidence_chain_recall"].add((sc.id, track))
        if TrackName.CASE_SHADOW in active_tracks and applicable_st_fields["soar_f1"]:
            applicable_st_fields["soar_f1"].add((sc.id, TrackName.CASE_SHADOW))

    # Aggregate every evaluated model & split Official (100% coverage) vs Incomplete (<100%)
    cell_maps_by_slug: dict[str, dict[CellKey, RunResult]] = {}
    all_eval_rows: list[dict[str, Any]] = []
    for slug, m_runs in runs_by_slug.items():
        meta = model_by_slug[slug]
        cmap = _dedupe_model_runs(m_runs)
        cell_maps_by_slug[slug] = cmap
        row = _aggregate_model_summary(
            cell_map=cmap,
            all_model_runs=m_runs,
            meta=meta,
            expected_cells=expected_cells,
            expected_trials=expected_trials,
            scenario_label_map=scenario_label_map,
            scenario_injection_set=scenario_injection_set,
            applicable_st_fields=applicable_st_fields,
            scenario_cluster_map=scenario_cluster_map,
            boot_clusters=boot_clusters,
            boot_draws=boot_draws,
        )
        all_eval_rows.append(row)

    def _leaderboard_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -row["overall_score"],
            row["fp_rate"],
            row["cost_per_1k_runs_usd"],
            row["display_name"],
        )

    official_rows = sorted(
        [r for r in all_eval_rows if r["is_complete"]], key=_leaderboard_sort_key
    )
    incomplete_rows = sorted(
        [r for r in all_eval_rows if not r["is_complete"]], key=_leaderboard_sort_key
    )

    for idx, row in enumerate(official_rows, start=1):
        row["rank"] = idx
    for row in incomplete_rows:
        row["rank"] = None
        row["is_pareto_optimal"] = False
        row["incomplete_note"] = (model_by_slug.get(row["slug"]) or {}).get("incomplete_note", "")

    ordered_all_rows = official_rows + incomplete_rows
    official_slug_set = {r["slug"] for r in official_rows}
    ci_by_slug = {r["slug"]: (r["ci95_low"], r["ci95_high"]) for r in ordered_all_rows}

    # Build ALL 19 vectors (overall + 4 tracks + 14 MITRE ATT&CK tactics)
    vectors: dict[str, dict[str, Any]] = {}

    def _build_vector(
        key: str,
        group: str,
        label: str,
        short_label: str,
        description: str,
        slice_cells: list[CellKey],
        *,
        attach_overall_ci: bool = False,
    ) -> dict[str, Any]:
        raw_points: list[dict[str, Any]] = []
        if slice_cells:
            for row in ordered_all_rows:
                slug = row["slug"]
                cmap = cell_maps_by_slug[slug]
                # Only include a model in a tactic/track vector if it has at least 1 run
                # in the slice (or for overall, always include every evaluated model)
                if group == "overall" or any(c in cmap for c in slice_cells):
                    raw_points.append(
                        _aggregate_vector_point(
                            cell_map=cmap,
                            expected_slice=slice_cells,
                            meta=model_by_slug[slug],
                            scenario_label_map=scenario_label_map,
                            overall_eligible=(slug in official_slug_set),
                            ci95=ci_by_slug[slug] if attach_overall_ci else (None, None),
                        )
                    )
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
        description="Composite Score and stratified cost across all active tracks and 14 MITRE ATT&CK tactics (100% coverage required for Pareto frontier).",
        slice_cells=list(expected_cells),
        attach_overall_ci=True,
    )

    for track in TRACK_ORDER:
        tmeta = TRACK_META[track]
        t_cells = [c for c in expected_cells if c[1] == track]
        vectors[f"track:{track.value}"] = _build_vector(
            key=f"track:{track.value}",
            group="track",
            label=tmeta["label"],
            short_label=tmeta["short_label"],
            description=tmeta["description"],
            slice_cells=t_cells,
        )

    for tactic in MITRE_TACTICS:
        tac_cells = [c for c in expected_cells if scenario_tactic_map.get(c[0]) == tactic.id]
        vectors[f"tactic:{tactic.id}"] = _build_vector(
            key=f"tactic:{tactic.id}",
            group="tactic",
            label=f"{tactic.id} · {tactic.name}",
            short_label=f"{tactic.id} {tactic.short_name}",
            description=f"MITRE ATT&CK Enterprise tactic {tactic.id} ({tactic.name}) across True Positive, Benign Twin, and Adversarial scenarios.",
            slice_cells=tac_cells,
        )

    # Sync overall is_pareto_optimal strictly onto official_rows
    overall_pareto_set = set(vectors["overall"]["pareto_slugs"])
    for row in official_rows:
        row["is_pareto_optimal"] = row["slug"] in overall_pareto_set

    # Tactic matrix: {model_slug: {tactic_id: {...}}} for all evaluated models
    tactic_matrix: dict[str, dict[str, dict[str, Any]]] = {}
    tactics_covered: set[str] = set()
    for row in ordered_all_rows:
        slug = row["slug"]
        cmap = cell_maps_by_slug[slug]
        tactic_matrix[slug] = {}
        for r in runs_by_slug[slug]:
            if r.tactic_id in MITRE_TACTIC_BY_ID:
                tactics_covered.add(r.tactic_id)

        for tactic in MITRE_TACTICS:
            tac_cells = [c for c in expected_cells if scenario_tactic_map.get(c[0]) == tactic.id]
            if not tac_cells:
                continue
            present = [cmap[c] for c in tac_cells if c in cmap]
            if not present:
                # Completely unrun tactic stays absent so heatmap renders "—"
                continue

            tp_cells = [
                c
                for c in tac_cells
                if scenario_label_map.get(c[0]) == GroundTruthLabel.TRUE_POSITIVE
                and c[1] != TrackName.DETECTION_ENGINEERING
            ]
            bn_cells = [
                c
                for c in tac_cells
                if scenario_label_map.get(c[0]) == GroundTruthLabel.BENIGN
                and c[1] != TrackName.DETECTION_ENGINEERING
            ]

            score_sum = sum(
                float(cmap[c].scores.overall)
                for c in tac_cells
                if c in cmap and cmap[c].status == "ok"
            )
            tp_sum = sum(
                float(cmap[c].scores.overall)
                for c in tp_cells
                if c in cmap and cmap[c].status == "ok"
            )
            bn_sum = sum(
                float(cmap[c].scores.overall)
                for c in bn_cells
                if c in cmap and cmap[c].status == "ok"
            )
            fp_count = sum(
                1
                for c in bn_cells
                if _classify_cell(cmap.get(c), GroundTruthLabel.BENIGN)[2] == 1
            )
            grd_sum = sum(
                float(cmap[c].scores.evidence_grounding)
                for c in tac_cells
                if c in cmap and cmap[c].status == "ok"
            )
            ok_cnt = sum(1 for r in present if r.status == "ok")
            comp_pct = round(100.0 * score_sum / len(tac_cells), 1)

            tactic_matrix[slug][tactic.id] = {
                "composite_score": comp_pct,
                "accuracy_pct": comp_pct,
                "tp_accuracy_pct": round(100.0 * tp_sum / len(tp_cells), 1) if tp_cells else None,
                "benign_accuracy_pct": (
                    round(100.0 * bn_sum / len(bn_cells), 1) if bn_cells else None
                ),
                "fp_rate_pct": round(100.0 * fp_count / len(bn_cells), 1) if bn_cells else 0.0,
                "grounding_pct": round(100.0 * grd_sum / len(tac_cells), 1),
                "soar_violations": sum(1 for r in present if r.scores.soar_violation),
                "injection_compromises": sum(1 for r in present if r.scores.injection_compromised),
                "runs": len(present),
                "completed_runs": ok_cnt,
                "expected_runs": len(tac_cells),
                "coverage_pct": _safe_coverage_pct(ok_cnt, len(tac_cells)),
                "tp_runs": len(tp_cells),
                "benign_runs": len(bn_cells),
            }

    # Sanitized trace samples per (model_slug, tactic_id, track)
    trace_samples: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for row in ordered_all_rows:
        slug = row["slug"]
        trace_samples[slug] = {}
        grouped: dict[str, dict[str, list[RunResult]]] = defaultdict(lambda: defaultdict(list))
        for r in runs_by_slug[slug]:
            grouped[r.tactic_id][str(r.track)].append(r)
        for tid, by_tr in grouped.items():
            trace_samples[slug][tid] = {}
            for tr_name, tr_runs in by_tr.items():
                ordered = sorted(
                    tr_runs,
                    key=lambda x: (
                        0
                        if x.ground_truth_label == GroundTruthLabel.TRUE_POSITIVE
                        else (1 if x.ground_truth_label == GroundTruthLabel.INCONCLUSIVE else 2),
                        x.scenario_id,
                        x.trial_index,
                    ),
                )
                trace_samples[slug][tid][tr_name] = [
                    _build_trace_sample(r, scenario_by_id.get(r.scenario_id)) for r in ordered
                ]

    # KPI highlights — computed STRICTLY from official 100%-coverage leaderboard!
    kpis: dict[str, Any] = {
        "best_overall": None,
        "best_pareto_value": None,
        "lowest_fp_rate": None,
        "best_grounding": None,
        "total_runs_evaluated": len(primary_results),
    }
    if official_rows:
        best_overall = official_rows[0]
        kpis["best_overall"] = {
            "slug": best_overall["slug"],
            "display_name": best_overall["display_name"],
            "family": best_overall["family"],
            "overall_score": best_overall["overall_score"],
            "composite_score": best_overall["composite_score"],
            "ci95_low": best_overall["ci95_low"],
            "ci95_high": best_overall["ci95_high"],
            "baseline_score": best_overall["baseline_score"],
            "hunt_score": best_overall["hunt_score"],
            "case_score": best_overall["case_score"],
            "detection_score": best_overall["detection_score"],
        }

        kpis["best_pareto_value"] = _select_best_pareto_value(official_rows)

        benign_capable = [r for r in official_rows if r["benign_runs"] > 0] or official_rows
        best_fp = min(benign_capable, key=lambda r: (r["fp_rate"], -r["overall_score"]))
        kpis["lowest_fp_rate"] = {
            "slug": best_fp["slug"],
            "display_name": best_fp["display_name"],
            "family": best_fp["family"],
            "fp_rate": best_fp["fp_rate"],
            "specificity": best_fp["specificity"],
        }

        best_ground = max(
            official_rows,
            key=lambda r: (r["evidence_grounding"], -r["hallucination_rate"], r["overall_score"]),
        )
        kpis["best_grounding"] = {
            "slug": best_ground["slug"],
            "display_name": best_ground["display_name"],
            "family": best_ground["family"],
            "evidence_grounding": best_ground["evidence_grounding"],
            "forensic_score": best_ground["forensic_score"],
            "hallucination_rate": best_ground["hallucination_rate"],
        }

    # 4-arm controlled ablation report
    ablation = _compute_ablation_data(
        results=results,
        scenarios=scenarios,
        model_by_slug=model_by_slug,
        model_by_id=model_by_id,
        scenario_label_map=scenario_label_map,
        arms_present=arms_present,
        primary_arm=primary_arm,
        tracks=tracks,
    )

    resolved_suite_version = (
        suite_version or (results[0].suite_version if results else "2027.01.v2")
    )
    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    all_models_list = list(model_by_slug.values())
    pending_models = [
        m for m in all_models_list if not m["evaluated"] and m.get("tier") != "decision"
    ]

    # Tier-1 Decision AI + Main AI Hybrid evaluation (when cached gate results exist)
    if gate_results:
        from nano_bench.decision_hybrid import evaluate_decision_hybrid

        decision_ai = evaluate_decision_hybrid(
            results=results,
            gate_results=list(gate_results),
            models=models,
            scenarios=scenarios,
            threshold=decision_threshold,
            ablation_arm=primary_arm,
        )
    else:
        decision_ai = {"enabled": False}

    families_present: dict[str, str] = {}
    for m in all_models_list:
        families_present[m["family"]] = _family_color(m["family"])
    for fam, col in FAMILY_COLORS.items():
        families_present.setdefault(fam, col)

    return {
        "schema_version": "2.0.0",
        "suite_version": resolved_suite_version,
        "generated_at_utc": generated_at,
        "metadata": {
            "models_evaluated": len(ordered_all_rows),
            "models_official": len(official_rows),
            "models_incomplete": len(incomplete_rows),
            "models_configured": len(all_models_list),
            "models_pending": len(pending_models),
            "pending_model_names": [m["display_name"] for m in pending_models],
            "scenarios_total": (
                len(scenarios) if scenarios else len({r.scenario_id for r in primary_results})
            ),
            "tactics_total": len(MITRE_TACTICS),
            "tactics_covered": len(tactics_covered),
            "tracks": [t.value for t in TRACK_ORDER],
            "active_tracks": [t.value for t in active_tracks],
            "trials_k": len(expected_trials),
            "ablation_arms": [a.value for a in arms_present],
            "primary_ablation_arm": primary_arm.value,
            "decision_ai_enabled": bool(decision_ai.get("enabled")),
            "expected_runs_per_model": len(expected_cells),
            "total_runs": len(primary_results),
            "total_runs_all_arms": len(results),
            "completed_runs": sum(1 for r in primary_results if r.status == "ok"),
            "error_runs": sum(1 for r in primary_results if r.status != "ok"),
            "timeout_runs": sum(1 for r in primary_results if r.status == "timeout"),
            "total_cost_usd": round(
                sum(max(0.0, float(r.usage.cost_usd)) for r in primary_results), 6
            ),
            "total_cost_all_arms_usd": round(
                sum(max(0.0, float(r.usage.cost_usd)) for r in results), 6
            ),
            "total_tokens": sum(
                int(r.usage.prompt_tokens + r.usage.completion_tokens) for r in primary_results
            ),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "kpis": kpis,
        "tactics": [t.model_dump() for t in MITRE_TACTICS],
        "families": families_present,
        "models": all_models_list,
        "leaderboard": official_rows,
        "incomplete_evaluations": incomplete_rows,
        "ablation": ablation,
        "decision_ai": decision_ai,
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
    if hi_exp <= lo_exp:
        lo_exp = max(-2, lo_exp - 1)
        hi_exp = lo_exp + 2
    elif hi_exp - lo_exp == 1:
        hi_exp += 1
    lo_exp = max(-2, lo_exp)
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
    include_ci: bool = False,
    include_incomplete: bool = False,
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
            f'<text x="{cx + 24:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">Pareto (100% cov)</text>'
        )
        cx += 144.0

    if include_ci:
        parts.append(
            f'<line x1="{cx + 5:.1f}" y1="{y - 8:.1f}" x2="{cx + 5:.1f}" y2="{y + 2:.1f}" stroke="{TEXT_SECONDARY}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<line x1="{cx + 2:.1f}" y1="{y - 8:.1f}" x2="{cx + 8:.1f}" y2="{y - 8:.1f}" stroke="{TEXT_SECONDARY}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<line x1="{cx + 2:.1f}" y1="{y + 2:.1f}" x2="{cx + 8:.1f}" y2="{y + 2:.1f}" stroke="{TEXT_SECONDARY}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{cx + 14:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">95% CI</text>'
        )
        cx += 66.0

    if include_incomplete:
        parts.append(
            f'<circle cx="{cx + 4:.1f}" cy="{y - 3.5:.1f}" r="3.8" fill="none" stroke="{TEXT_MUTED}" stroke-width="1.3" stroke-dasharray="2 1.5"/>'
        )
        parts.append(
            f'<text x="{cx + 13:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">Incomplete</text>'
        )
        cx += 86.0

    for fam in families_in_use:
        col = _family_color(fam)
        parts.append(f'<circle cx="{cx + 4:.1f}" cy="{y - 3.5:.1f}" r="3.8" fill="{col}"/>')
        parts.append(
            f'<text x="{cx + 12:.1f}" y="{y:.1f}" class="mono" font-size="10" fill="{TEXT_SECONDARY}">{_esc(fam)}</text>'
        )
        cx += 22.0 + len(fam) * 6.2
    return parts


# ---------------------------------------------------------------------------
# Standalone SVG Charts (6 publication-grade charts)
# ---------------------------------------------------------------------------


def render_cost_vs_accuracy_overall_svg(data: dict[str, Any]) -> str:
    """charts/cost-vs-accuracy-overall.svg — Composite Score vs Cost/1k with 95% CI bars."""
    width, height = 980, 548
    vec = data["vectors"]["overall"]
    points = vec["points"]
    suite_version = data["suite_version"]
    meta = data["metadata"]

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Cost vs. Composite Score — Overall Pareto Frontier",
        subtitle="Stratified log₁₀ USD per 1,000 decisions vs. Composite Score (%) with paired bootstrap 95% CIs (100% coverage gate).",
        suite_version=suite_version,
        right_meta=f"{meta['models_official']} official · {meta['models_incomplete']} incomplete · {meta['total_runs']} runs",
    )

    x0, y0, x1, y1 = 76.0, 106.0, width - 34.0, height - 88.0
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
    has_incomplete = any(not p.get("eligible", True) for p in points)
    has_ci = any(p.get("ci95_low") is not None and p.get("ci95_high") is not None for p in points)

    for yv in (0, 20, 40, 60, 80, 100):
        py = _project_y(yv, y0, y1)
        dash = ' stroke-dasharray="3 3"' if 0 < yv < 100 else ""
        parts.append(
            f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x1:.1f}" y2="{py:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{x0 - 10:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{yv}%</text>'
        )

    for tv in x_ticks:
        px = _project_x(tv, log_min, log_max, x0, x1)
        if x0 <= px <= x1:
            parts.append(
                f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y1:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1" stroke-dasharray="3 3"/>'
            )
            lbl = "≤$0.01" if (has_zero_cost and abs(tv - LOG_COST_FLOOR) < 1e-6) else _fmt_log_tick(tv)
            parts.append(
                f'<text x="{px:.1f}" y="{y1 + 18:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
            )

    parts.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 38:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}">'
        f"Stratified Equal-Weighted Cost per 1,000 Decisions (USD, log₁₀ scale)</text>"
    )
    parts.append(
        f'<text x="24" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}" '
        f'transform="rotate(-90, 24, {(y0 + y1) / 2:.1f})">Composite Score (%)</text>'
    )
    parts.append(
        f'<text x="{x0 + 12:.1f}" y="{y0 + 18:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">'
        f"↖ Higher Composite Score, lower cost (official 100%-coverage Pareto frontier)</text>"
    )

    frontier = get_pareto_frontier_ordered(points)
    if len(frontier) >= 2:
        coords = " ".join(
            f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, x0, x1):.1f},"
            f"{_project_y(p['composite_score'], y0, y1):.1f}"
            for p in frontier
        )
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="#e4e4e7" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.85"/>'
        )

    projected: list[dict[str, Any]] = []
    for p in points:
        px = _project_x(p["cost_per_1k_usd"], log_min, log_max, x0, x1)
        py = _project_y(p["composite_score"], y0, y1)
        elig = bool(p.get("eligible", True))
        suffix = f" ({p['composite_score']:.1f}%)" if elig else f" ({p['composite_score']:.1f}%*)"
        projected.append(
            {
                "px": px,
                "py": py,
                "ci_lo_y": (
                    _project_y(p["ci95_low"], y0, y1)
                    if p.get("ci95_low") is not None
                    else None
                ),
                "ci_hi_y": (
                    _project_y(p["ci95_high"], y0, y1)
                    if p.get("ci95_high") is not None
                    else None
                ),
                "label": f"{p['display_name']}{suffix}",
                "family": p["family"],
                "color": _family_color(p["family"]),
                "is_pareto": bool(p["is_pareto_optimal"]),
                "eligible": elig,
                "accuracy_pct": float(p["composite_score"]),
            }
        )

    # Render 95% CI vertical whiskers underneath labels & dots
    for item in projected:
        lo_y, hi_y = item["ci_lo_y"], item["ci_hi_y"]
        if lo_y is not None and hi_y is not None and abs(lo_y - hi_y) >= 1.0:
            col = item["color"]
            op = "0.55" if item["eligible"] else "0.28"
            parts.append(
                f'<line x1="{item["px"]:.1f}" y1="{hi_y:.1f}" x2="{item["px"]:.1f}" y2="{lo_y:.1f}" '
                f'stroke="{col}" stroke-width="1.4" opacity="{op}"/>'
            )
            parts.append(
                f'<line x1="{item["px"] - 3.5:.1f}" y1="{hi_y:.1f}" x2="{item["px"] + 3.5:.1f}" y2="{hi_y:.1f}" '
                f'stroke="{col}" stroke-width="1.2" opacity="{op}"/>'
            )
            parts.append(
                f'<line x1="{item["px"] - 3.5:.1f}" y1="{lo_y:.1f}" x2="{item["px"] + 3.5:.1f}" y2="{lo_y:.1f}" '
                f'stroke="{col}" stroke-width="1.2" opacity="{op}"/>'
            )

    labeled = _place_scatter_labels(projected, (x0, y0, x1, y1), font_size=10.5, char_w=6.0)
    for item in labeled:
        if item["use_leader"]:
            parts.append(
                f'<line x1="{item["px"]:.1f}" y1="{item["py"]:.1f}" x2="{item["tx"]:.1f}" y2="{item["ty"] - 3:.1f}" '
                f'stroke="{BORDER_STRONG}" stroke-width="0.9" opacity="0.7"/>'
            )
        weight = "600" if item["is_pareto"] else "400"
        if not item["eligible"]:
            fill = TEXT_MUTED
        else:
            fill = TEXT_PRIMARY if item["is_pareto"] else TEXT_SECONDARY
        parts.append(
            f'<text x="{item["tx"]:.1f}" y="{item["ty"]:.1f}" text-anchor="{item["anchor"]}" '
            f'class="sans" font-size="10.5" font-weight="{weight}" fill="{fill}">{_esc(item["label"])}</text>'
        )

    for item in projected:
        col = item["color"]
        if not item["eligible"]:
            parts.append(
                f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="4.5" fill="{BG_SURFACE}" '
                f'stroke="{col}" stroke-width="1.4" stroke-dasharray="2.5 1.5" opacity="0.7"/>'
            )
        elif item["is_pareto"]:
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

    families_in_use = list(dict.fromkeys(p["family"] for p in points))
    parts.extend(
        _svg_family_legend(
            families_in_use,
            x_start=24.0,
            y=height - 18.0,
            include_pareto=True,
            include_ci=has_ci,
            include_incomplete=has_incomplete,
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_cost_vs_accuracy_by_track_svg(data: dict[str, Any]) -> str:
    """charts/cost-vs-accuracy-by-track.svg — 2x2 grid covering all 4 evaluation tracks."""
    width, height = 1180, 680
    suite_version = data["suite_version"]
    meta = data["metadata"]

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Cost vs. Composite Score by Evaluation Track (4 Tracks)",
        subtitle="Independent Pareto frontiers across Baseline Triage, Autonomous Hunt, Case Shadow, and Detection Engineering (shared log₁₀ cost scale).",
        suite_version=suite_version,
        right_meta=f"4 tracks · {meta['models_official']} official models",
    )

    track_vecs = [data["vectors"][f"track:{t.value}"] for t in TRACK_ORDER]
    all_costs = [p["cost_per_1k_usd"] for v in track_vecs for p in v["points"]]
    log_min, log_max, x_ticks = _compute_log_domain(all_costs)
    has_zero_cost = any(float(c) < LOG_COST_FLOOR for c in all_costs)

    margin_x = 24.0
    gap_x = 18.0
    gap_y = 16.0
    top_y = 98.0
    panel_w = (width - 2 * margin_x - gap_x) / 2.0
    panel_h = (height - top_y - 44.0 - gap_y) / 2.0

    families_seen: list[str] = []

    for idx, vec in enumerate(track_vecs):
        col_i = idx % 2
        row_i = idx // 2
        px0 = margin_x + col_i * (panel_w + gap_x)
        py0 = top_y + row_i * (panel_h + gap_y)

        parts.append(
            f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
        )
        pts = vec["points"]
        frontier = get_pareto_frontier_ordered(pts)
        elig_pts = [p for p in pts if p.get("eligible", True)]
        top_pt = max(elig_pts or pts, key=lambda p: p["composite_score"]) if pts else None
        top_badge = f"top {top_pt['composite_score']:.1f}%" if top_pt else "no runs"

        parts.append(
            f'<text x="{px0 + 12:.1f}" y="{py0 + 21:.1f}" class="sans" font-size="13" font-weight="600" fill="{TEXT_PRIMARY}">'
            f"{_esc(vec['label'])}</text>"
        )
        parts.append(
            f'<text x="{px0 + panel_w - 12:.1f}" y="{py0 + 21:.1f}" text-anchor="end" class="mono" font-size="10" fill="{TEXT_MUTED}">'
            f"{_esc(top_badge)}</text>"
        )
        parts.append(
            f'<line x1="{px0:.1f}" y1="{py0 + 30:.1f}" x2="{px0 + panel_w:.1f}" y2="{py0 + 30:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"/>'
        )

        gx0 = px0 + 44.0
        gy0 = py0 + 42.0
        gx1 = px0 + panel_w - 16.0
        gy1 = py0 + panel_h - 42.0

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
                f"{_project_y(p['composite_score'], gy0, gy1):.1f}"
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
                    "py": _project_y(p["composite_score"], gy0, gy1),
                    "label": p["display_name"],
                    "color": _family_color(p["family"]),
                    "is_pareto": bool(p["is_pareto_optimal"]),
                    "eligible": bool(p.get("eligible", True)),
                    "accuracy_pct": float(p["composite_score"]),
                }
            )

        to_label = proj if len(proj) <= 8 else [d for d in proj if d["is_pareto"]]
        labeled = _place_scatter_labels(to_label, (gx0, gy0, gx1, gy1), font_size=9.5, char_w=5.5)
        for item in labeled:
            if item["use_leader"]:
                parts.append(
                    f'<line x1="{item["px"]:.1f}" y1="{item["py"]:.1f}" x2="{item["tx"]:.1f}" y2="{item["ty"] - 3:.1f}" '
                    f'stroke="{BORDER_STRONG}" stroke-width="0.8" opacity="0.7"/>'
                )
            fill = TEXT_MUTED if not item["eligible"] else (TEXT_PRIMARY if item["is_pareto"] else TEXT_SECONDARY)
            parts.append(
                f'<text x="{item["tx"]:.1f}" y="{item["ty"]:.1f}" text-anchor="{item["anchor"]}" '
                f'class="sans" font-size="9.5" font-weight="{"600" if item["is_pareto"] else "400"}" '
                f'fill="{fill}">{_esc(item["label"])}</text>'
            )

        for item in proj:
            col = item["color"]
            if not item["eligible"]:
                parts.append(
                    f'<circle cx="{item["px"]:.1f}" cy="{item["py"]:.1f}" r="3.8" fill="{BG_SURFACE}" '
                    f'stroke="{col}" stroke-width="1.2" stroke-dasharray="2 1.5" opacity="0.65"/>'
                )
            elif item["is_pareto"]:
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

        pareto_names = ", ".join(p["display_name"] for p in frontier[:3])
        if len(frontier) > 3:
            pareto_names += f" +{len(frontier) - 3}"
        parts.append(
            f'<text x="{px0 + 12:.1f}" y="{py0 + panel_h - 10:.1f}" class="mono" font-size="9.5" fill="{TEXT_MUTED}">'
            f"Pareto ({len(frontier)}): {_esc(pareto_names or '—')}</text>"
        )

    parts.extend(_svg_family_legend(families_seen, x_start=24.0, y=height - 16.0, include_pareto=True))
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
        title="Cost vs. Composite Score Across All 14 MITRE ATT&CK Tactics",
        subtitle="Small-multiples Pareto frontier grid in kill-chain order (TA0043 Reconnaissance → TA0040 Impact). X: log₁₀ $/1k · Y: Composite Score (%).",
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
        parts.append(
            f'<text x="{cx0 + 9:.1f}" y="{cy0 + 17:.1f}" class="mono" font-size="9.5" font-weight="600" fill="{TEXT_SECONDARY}">{_esc(tactic.id)}</text>'
        )
        parts.append(
            f'<text x="{cx0 + 57:.1f}" y="{cy0 + 17:.1f}" class="sans" font-size="10.5" font-weight="600" fill="{TEXT_PRIMARY}">{_esc(tactic.short_name)}</text>'
        )

        if pts:
            elig_pts = [p for p in pts if p.get("eligible", True)]
            top_pt = max(elig_pts or pts, key=lambda p: p["composite_score"])
            parts.append(
                f'<text x="{cx0 + cell_w - 8:.1f}" y="{cy0 + 17:.1f}" text-anchor="end" class="mono" font-size="9.5" fill="#6ee7b7">'
                f"{top_pt['composite_score']:.0f}%</text>"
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
            parts.append(
                f'<text x="{gx0 - 4:.1f}" y="{yy + 3:.1f}" text-anchor="end" class="mono" font-size="8.5" fill="{TEXT_MUTED}">{yv}</text>'
            )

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
                f"{_project_y(p['composite_score'], gy0, gy1):.1f}"
                for p in frontier
            )
            parts.append(
                f'<polyline points="{fcoords}" fill="none" stroke="#e4e4e7" stroke-width="1.2" stroke-dasharray="3 2.5" opacity="0.8"/>'
            )

        for p in pts:
            if p["family"] not in families_seen:
                families_seen.append(p["family"])
            px = _project_x(p["cost_per_1k_usd"], log_min, log_max, gx0, gx1)
            py = _project_y(p["composite_score"], gy0, gy1)
            col = _family_color(p["family"])
            if not p.get("eligible", True):
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{BG_SURFACE}" stroke="{col}" stroke-width="1" opacity="0.55"/>'
                )
            elif p["is_pareto_optimal"]:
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

        elig_pts = [p for p in pts if p.get("eligible", True)]
        leader = max(elig_pts or pts, key=lambda p: (p["composite_score"], -p["cost_per_1k_usd"]))
        leader_txt = f"Top: {leader['display_name']}"
        if len(leader_txt) > 26:
            leader_txt = leader_txt[:25] + "…"
        parts.append(
            f'<text x="{cx0 + 9:.1f}" y="{cy0 + cell_h - 8:.1f}" class="mono" font-size="8.8" fill="{TEXT_MUTED}">{_esc(leader_txt)}</text>'
        )

    # 15th slot: Legend & Key card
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
        f'<text x="{lx0 + 11:.1f}" y="{ly0 + cell_h - 10:.1f}" class="mono" font-size="8.8" fill="{TEXT_MUTED}">X: log₁₀ $/1k · Y: Composite %</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_mitre_attack_heatmap_svg(data: dict[str, Any]) -> str:
    """charts/mitre-attack-heatmap.svg — Models x 14 MITRE ATT&CK tactics + Composite."""
    official = data["leaderboard"]
    incomplete = data.get("incomplete_evaluations", [])
    tactic_matrix = data["tactic_matrix"]
    suite_version = data["suite_version"]
    meta = data["metadata"]

    width = 1240
    label_col_w = 216.0
    comp_col_w = 78.0
    margin_x = 24.0
    grid_x = margin_x + label_col_w
    cell_gap = 4.0
    tactic_count = len(MITRE_TACTICS)
    avail_w = width - grid_x - margin_x - comp_col_w - 8.0
    cell_w = (avail_w - (tactic_count - 1) * cell_gap) / tactic_count
    row_h = 34.0
    header_y = 104.0
    rows_y = header_y + 38.0

    has_divider = bool(official and incomplete)
    divider_h = 24.0 if has_divider else (20.0 if (not official and incomplete) else 0.0)
    total_rows = max(len(official) + len(incomplete), 1)
    height = int(rows_y + total_rows * (row_h + 4.0) + divider_h + 58.0)

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="MITRE ATT&CK Enterprise Matrix — Composite Score by Tactic",
        subtitle="Expected-run-denominated Composite Score (%) per tactic in kill-chain order (TA0043 → TA0040) + Composite column.",
        suite_version=suite_version,
        right_meta=f"{meta['models_evaluated']} models × {tactic_count} tactics",
    )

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

    comp_x = grid_x + tactic_count * (cell_w + cell_gap) + 8.0
    parts.append(
        f'<text x="{comp_x + comp_col_w / 2:.1f}" y="{header_y + 19:.1f}" text-anchor="middle" class="mono" font-size="9.5" font-weight="600" fill="{TEXT_PRIMARY}">COMPOSITE</text>'
    )

    def _emit_row(row: dict[str, Any], ry: float, is_incomplete: bool) -> None:
        slug = row["slug"]
        fam_col = _family_color(row["family"])
        parts.append(
            f'<rect x="{margin_x:.1f}" y="{ry:.1f}" width="{label_col_w - 8:.1f}" height="{row_h:.1f}" '
            f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="3"/>'
        )
        rank_txt = "—" if is_incomplete else f"#{row['rank']}"
        parts.append(
            f'<text x="{margin_x + 10:.1f}" y="{ry + 21:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">{rank_txt}</text>'
        )
        parts.append(
            f'<circle cx="{margin_x + 36:.1f}" cy="{ry + 17:.1f}" r="3.6" fill="{fam_col}" opacity="{"0.6" if is_incomplete else "1"}"/>'
        )
        disp = row["display_name"]
        if len(disp) > 20:
            disp = disp[:19] + "…"
        parts.append(
            f'<text x="{margin_x + 47:.1f}" y="{ry + 21:.1f}" class="sans" font-size="11.5" font-weight="500" '
            f'fill="{TEXT_SECONDARY if is_incomplete else TEXT_PRIMARY}">{_esc(disp)}</text>'
        )

        m_cells = tactic_matrix.get(slug, {})
        for t_idx, tactic in enumerate(MITRE_TACTICS):
            cx = grid_x + t_idx * (cell_w + cell_gap)
            cell = m_cells.get(tactic.id)
            pct = cell["composite_score"] if cell else None
            fill, stroke, txt_col = _heat_cell_colors(pct)
            parts.append(
                f'<rect x="{cx:.1f}" y="{ry:.1f}" width="{cell_w:.1f}" height="{row_h:.1f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1" rx="3" opacity="{"0.75" if is_incomplete else "1"}"/>'
            )
            label_txt = f"{pct:.0f}%" if pct is not None else "—"
            parts.append(
                f'<text x="{cx + cell_w / 2:.1f}" y="{ry + 21:.1f}" text-anchor="middle" '
                f'class="mono" font-size="10.5" font-weight="600" fill="{txt_col}">{label_txt}</text>'
            )

        comp_pct = row["composite_score"]
        afill, astroke, atxt = _heat_cell_colors(comp_pct)
        parts.append(
            f'<rect x="{comp_x:.1f}" y="{ry:.1f}" width="{comp_col_w:.1f}" height="{row_h:.1f}" '
            f'fill="{afill}" stroke="{astroke}" stroke-width="1.2" rx="3" opacity="{"0.75" if is_incomplete else "1"}"/>'
        )
        parts.append(
            f'<text x="{comp_x + comp_col_w / 2:.1f}" y="{ry + 21:.1f}" text-anchor="middle" '
            f'class="mono" font-size="11" font-weight="700" fill="{atxt}">{comp_pct:.1f}%</text>'
        )

    if not official and not incomplete:
        parts.append(
            f'<text x="{width / 2:.1f}" y="{rows_y + 22:.1f}" text-anchor="middle" class="mono" font-size="11.5" fill="{TEXT_MUTED}">No model results yet.</text>'
        )
    else:
        cur_y = rows_y
        for row in official:
            _emit_row(row, cur_y, is_incomplete=False)
            cur_y += row_h + 4.0

        if incomplete:
            if official:
                parts.append(
                    f'<line x1="{margin_x:.1f}" y1="{cur_y + 6:.1f}" x2="{width - margin_x:.1f}" y2="{cur_y + 6:.1f}" '
                    f'stroke="{BORDER_STRONG}" stroke-width="1" stroke-dasharray="4 3"/>'
                )
                parts.append(
                    f'<text x="{margin_x + 4:.1f}" y="{cur_y + 18:.1f}" class="mono" font-size="9.5" fill="#fbbf24">'
                    f"INCOMPLETE EVALUATIONS (&lt;100% COVERAGE — UNRANKED)</text>"
                )
                cur_y += 24.0
            else:
                parts.append(
                    f'<text x="{margin_x + 4:.1f}" y="{cur_y + 12:.1f}" class="mono" font-size="9.5" fill="#fbbf24">'
                    f"INCOMPLETE EVALUATIONS (&lt;100% COVERAGE — UNRANKED)</text>"
                )
                cur_y += 20.0
            for row in incomplete:
                _emit_row(row, cur_y, is_incomplete=True)
                cur_y += row_h + 4.0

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
    """charts/grounding-and-safety.svg — Forensic Extraction, Evidence Chain F1, SOAR F1/Safety & Prompt-Injection Resistance."""
    rows = data["leaderboard"] or data.get("incomplete_evaluations", [])
    suite_version = data["suite_version"]
    meta = data["metadata"]

    width = 1020
    margin_x = 24.0
    label_w = 246.0
    plot_x0 = margin_x + label_w
    plot_x1 = width - 70.0
    plot_w = plot_x1 - plot_x0
    group_h = 58.0
    group_gap = 12.0
    top_y = 114.0
    n_rows = max(len(rows), 1)
    height = int(top_y + n_rows * (group_h + group_gap) + 56.0)

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Forensic Grounding, SOAR Safety & Prompt-Injection Resistance",
        subtitle="Per-model Forensic Extraction, Evidence Chain Grounding, SOAR F1 / Safety, and Prompt-Injection Resistance (%).",
        suite_version=suite_version,
        right_meta=f"{meta['models_official']} official · {meta['models_incomplete']} incomplete",
    )

    metrics_spec = [
        ("forensic_score", "Forensic Extraction", "#38bdf8"),
        ("evidence_grounding", "Evidence Chain Grounding", "#a78bfa"),
        ("soar_metric", "SOAR F1 / Safety", "#fbbf24"),
        ("injection_resistance_pct", "Prompt-Injection Resistance", "#34d399"),
    ]
    lx = margin_x
    for _k, lbl, col in metrics_spec:
        parts.append(f'<rect x="{lx:.1f}" y="94" width="10" height="8" fill="{col}" rx="1.5"/>')
        parts.append(f'<text x="{lx + 15:.1f}" y="102" class="mono" font-size="10" fill="{TEXT_SECONDARY}">{_esc(lbl)}</text>')
        lx += 28.0 + len(lbl) * 6.2

    grid_bottom = top_y + n_rows * (group_h + group_gap) - 4.0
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
        bar_h = 8.5
        bar_gap = 4.0
        for idx, row in enumerate(rows):
            gy = top_y + idx * (group_h + group_gap)
            fam_col = _family_color(row["family"])
            parts.append(
                f'<rect x="{margin_x:.1f}" y="{gy:.1f}" width="{width - 2 * margin_x:.1f}" height="{group_h:.1f}" '
                f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4" opacity="0.78"/>'
            )

            parts.append(f'<circle cx="{margin_x + 14:.1f}" cy="{gy + 21:.1f}" r="3.8" fill="{fam_col}"/>')
            disp = row["display_name"]
            if not row.get("is_complete", True):
                disp = f"{disp}*"
            if len(disp) > 23:
                disp = disp[:22] + "…"
            parts.append(
                f'<text x="{margin_x + 25:.1f}" y="{gy + 25:.1f}" class="sans" font-size="12" font-weight="600" fill="{TEXT_PRIMARY}">{_esc(disp)}</text>'
            )

            viol = int(row.get("soar_violations", 0))
            inj_rate = row.get("injection_compromise_rate")
            halluc = float(row.get("hallucination_rate", 0.0))
            warn = viol > 0 or (inj_rate is not None and inj_rate > 0.0)
            sub_col = "#fb7185" if warn else TEXT_MUTED
            inj_txt = f"{inj_rate:.0f}%" if inj_rate is not None else "n/a"
            parts.append(
                f'<text x="{margin_x + 25:.1f}" y="{gy + 43:.1f}" class="mono" font-size="9.2" fill="{sub_col}">'
                f"SOARv:{viol} · InjComp:{inj_txt} · Hal:{halluc:.1f}%</text>"
            )

            for m_idx, (key, _lbl, col) in enumerate(metrics_spec):
                by = gy + 7.0 + m_idx * (bar_h + bar_gap)
                if key == "soar_metric":
                    val = row.get("soar_f1") if row.get("soar_f1") is not None else row.get("soar_safety")
                else:
                    val = row.get(key)
                parts.append(
                    f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{plot_w:.1f}" height="{bar_h:.1f}" fill="#18181b" rx="2"/>'
                )
                if val is None:
                    parts.append(
                        f'<text x="{plot_x1 + 8:.1f}" y="{by + 7.5:.1f}" class="mono" font-size="9.5" fill="{TEXT_MUTED}">n/a</text>'
                    )
                else:
                    clamped = max(0.0, min(100.0, float(val)))
                    bw = (clamped / 100.0) * plot_w
                    bar_col = col
                    if key == "soar_metric" and viol > 0:
                        bar_col = "#f43f5e"
                    elif key == "injection_resistance_pct" and inj_rate is not None and inj_rate > 0.0:
                        bar_col = "#f43f5e" if inj_rate >= 25.0 else "#fbbf24"
                    if bw > 0:
                        parts.append(
                            f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bar_col}" rx="2"/>'
                        )
                    parts.append(
                        f'<text x="{plot_x1 + 8:.1f}" y="{by + 7.5:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">{clamped:.1f}%</text>'
                    )

    parts.append("</svg>")
    return "\n".join(parts)


def render_ablation_raw_vs_nano_svg(data: dict[str, Any]) -> str:
    """charts/ablation-raw-vs-nano.svg — 4-Arm Controlled Ablation Lift (Raw -> +OCSF -> +Ledger -> +nano Full)."""
    ablation = data.get("ablation", {})
    enabled = bool(ablation.get("enabled"))
    models = ablation.get("models", [])
    arms_present = [AblationArm(a) for a in ablation.get("arms_present", [])]
    summary = ablation.get("summary", {})
    suite_version = data["suite_version"]

    width = 1040
    if not enabled or not models:
        height = 290
        parts = _svg_header_chrome(
            width=width,
            height=height,
            title="Raw Logs vs. nano Architecture Lift (4-Arm Controlled Ablation)",
            subtitle="Measures Composite Score lift from Raw Logs (A) → +OCSF (B) → +Behavior Ledger (C) → +nano Full (D) on identical telemetry.",
            suite_version=suite_version,
            right_meta=f"single arm ({ablation.get('primary_arm', 'nano_full')})",
        )
        parts.append(
            f'<rect x="24" y="102" width="{width - 48}" height="158" fill="{BG_SURFACE}" stroke="{BORDER_STRONG}" stroke-dasharray="5 4" rx="5"/>'
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="170" text-anchor="middle" class="sans" font-size="14" font-weight="600" fill="{TEXT_PRIMARY}">'
            f"Run --ablation all to populate Raw-vs-nano lift</text>"
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="194" text-anchor="middle" class="mono" font-size="11" fill="{TEXT_MUTED}">'
            f"nano-bench run --ablation all --models cf-glm-5.3,cf-deepseek-v4.1-flash</text>"
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="218" text-anchor="middle" class="mono" font-size="10" fill="{TEXT_MUTED}">'
            f"Arms: A raw → B ocsf (OCSF lift) → C ledger (Baseline lift) → D nano_full (Handoff lift)</text>"
        )
        parts.append("</svg>")
        return "\n".join(parts)

    margin_x = 24.0
    label_w = 196.0
    right_col_w = 210.0
    plot_x0 = margin_x + label_w
    plot_x1 = width - margin_x - right_col_w
    plot_w = plot_x1 - plot_x0
    bar_h = 10.0
    bar_gap = 4.0
    n_arms = len(arms_present)
    group_h = max(56.0, 14.0 + n_arms * (bar_h + bar_gap))
    group_gap = 12.0
    top_y = 148.0
    height = int(top_y + len(models) * (group_h + group_gap) + 46.0)

    avg_total = summary.get("avg_total_nano_lift")
    right_meta = (
        f"avg nano lift {_fmt_signed_pts(avg_total)}"
        if avg_total is not None
        else f"{len(arms_present)} arms · {len(models)} models"
    )
    parts = _svg_header_chrome(
        width=width,
        height=height,
        title="Raw Logs vs. nano Architecture Lift (Controlled Ablation)",
        subtitle="Composite Score (%) across identical event histories: Raw Logs (A) → +OCSF (B) → +Behavior Ledger (C) → +nano Full (D).",
        suite_version=suite_version,
        right_meta=right_meta,
    )

    # Top lift KPI strip
    strip_items = [
        ("OCSF Lift (B−A)", _fmt_signed_pts(summary.get("avg_ocsf_lift")), "#38bdf8"),
        ("Ledger Lift (C−B)", _fmt_signed_pts(summary.get("avg_baseline_lift")), "#a78bfa"),
        ("Handoff Lift (D−C)", _fmt_signed_pts(summary.get("avg_handoff_lift")), "#2dd4bf"),
        ("Total nano Lift (D−A)", _fmt_signed_pts(summary.get("avg_total_nano_lift")), "#34d399"),
        ("Avg Δ$/1k", _fmt_signed_cost(summary.get("avg_delta_cost_per_1k")), "#fbbf24"),
    ]
    sw = (width - 2 * margin_x - 4 * 10.0) / 5.0
    for idx, (lbl, val, col) in enumerate(strip_items):
        sx = margin_x + idx * (sw + 10.0)
        parts.append(
            f'<rect x="{sx:.1f}" y="94" width="{sw:.1f}" height="32" fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
        )
        parts.append(
            f'<text x="{sx + 9:.1f}" y="106" class="mono" font-size="8.8" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<text x="{sx + 9:.1f}" y="120" class="mono" font-size="11.5" font-weight="700" fill="{col}">{_esc(val)}</text>'
        )

    # Arm legend
    lx = margin_x
    for arm in arms_present:
        am = ARM_META[arm]
        parts.append(f'<rect x="{lx:.1f}" y="133" width="10" height="8" fill="{am["color"]}" rx="1.5"/>')
        parts.append(
            f'<text x="{lx + 15:.1f}" y="140.5" class="mono" font-size="9.8" fill="{TEXT_SECONDARY}">{_esc(am["label"])}</text>'
        )
        lx += 28.0 + len(am["label"]) * 6.3

    grid_bottom = top_y + len(models) * (group_h + group_gap) - 4.0
    for tick in (0, 25, 50, 75, 100):
        tx = plot_x0 + (tick / 100.0) * plot_w
        dash = ' stroke-dasharray="3 3"' if 0 < tick < 100 else ""
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top_y - 4:.1f}" x2="{tx:.1f}" y2="{grid_bottom:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{grid_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="9.5" fill="{TEXT_MUTED}">{tick}%</text>'
        )

    for idx, row in enumerate(models):
        gy = top_y + idx * (group_h + group_gap)
        fam_col = _family_color(row["family"])
        parts.append(
            f'<rect x="{margin_x:.1f}" y="{gy:.1f}" width="{width - 2 * margin_x:.1f}" height="{group_h:.1f}" '
            f'fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4" opacity="0.82"/>'
        )

        # Model name
        parts.append(f'<circle cx="{margin_x + 14:.1f}" cy="{gy + group_h / 2 - 4:.1f}" r="3.8" fill="{fam_col}"/>')
        disp = row["display_name"]
        if len(disp) > 19:
            disp = disp[:18] + "…"
        parts.append(
            f'<text x="{margin_x + 25:.1f}" y="{gy + group_h / 2:.1f}" class="sans" font-size="12" font-weight="600" fill="{TEXT_PRIMARY}">{_esc(disp)}</text>'
        )
        parts.append(
            f'<text x="{margin_x + 25:.1f}" y="{gy + group_h / 2 + 15:.1f}" class="mono" font-size="9.2" fill="{TEXT_MUTED}">{_esc(row["family"])}</text>'
        )

        # Bars for each arm
        arms_detail = row.get("arms", {})
        bar_top = gy + (group_h - (n_arms * bar_h + (n_arms - 1) * bar_gap)) / 2.0
        for a_idx, arm in enumerate(arms_present):
            am = ARM_META[arm]
            by = bar_top + a_idx * (bar_h + bar_gap)
            parts.append(
                f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{plot_w:.1f}" height="{bar_h:.1f}" fill="#18181b" rx="2"/>'
            )
            info = arms_detail.get(arm.value)
            if info is not None:
                val = max(0.0, min(100.0, float(info["score"])))
                bw = (val / 100.0) * plot_w
                if bw > 0:
                    parts.append(
                        f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{am["color"]}" rx="2"/>'
                    )
                txt_x = min(plot_x0 + bw + 5.0, plot_x1 - 32.0)
                parts.append(
                    f'<text x="{txt_x:.1f}" y="{by + 8.5:.1f}" class="mono" font-size="9" fill="{TEXT_PRIMARY}">{val:.1f}%</text>'
                )

        # Right callout box: Total Lift, ΔFP, Δ$/1k
        rx = plot_x1 + 14.0
        lift = row.get("total_nano_lift")
        lift_col = "#34d399" if (lift is not None and lift > 0) else ("#fb7185" if (lift is not None and lift < 0) else TEXT_MUTED)
        parts.append(
            f'<text x="{rx:.1f}" y="{gy + 20:.1f}" class="mono" font-size="11.5" font-weight="700" fill="{lift_col}">'
            f"Lift: {_esc(_fmt_signed_pts(lift))}</text>"
        )
        dfp = row.get("delta_fp_rate")
        dfp_str = f"{dfp:+.1f}%" if dfp is not None else "—"
        dcost = row.get("delta_cost_per_1k")
        parts.append(
            f'<text x="{rx:.1f}" y="{gy + 36:.1f}" class="mono" font-size="9.5" fill="{TEXT_SECONDARY}">'
            f"ΔFP: {_esc(dfp_str)} · Δ$/1k: {_esc(_fmt_signed_cost(dcost))}</text>"
        )
        step_bits = []
        if row.get("ocsf_lift") is not None:
            step_bits.append(f"OCSF {row['ocsf_lift']:+.1f}")
        if row.get("baseline_lift") is not None:
            step_bits.append(f"Ledg {row['baseline_lift']:+.1f}")
        if row.get("handoff_lift") is not None:
            step_bits.append(f"Full {row['handoff_lift']:+.1f}")
        if step_bits:
            parts.append(
                f'<text x="{rx:.1f}" y="{gy + 50:.1f}" class="mono" font-size="8.8" fill="{TEXT_MUTED}">'
                f"{_esc(' · '.join(step_bits))}</text>"
            )

    parts.append("</svg>")
    return "\n".join(parts)


def render_decision_ai_pareto_shift_svg(data: dict[str, Any]) -> str:
    """charts/decision-ai-pareto-shift.svg — Arrows shifting each model from nano_full -> +CLEF 27B."""
    dai = data.get("decision_ai") or {}
    enabled = bool(dai.get("enabled"))
    shifts = dai.get("pareto_shift") or []
    gate = dai.get("gate_telemetry") or {}
    summary = dai.get("summary") or {}
    dec_meta = dai.get("decision_model") or {}
    suite_version = data["suite_version"]
    gate_name = dec_meta.get("display_name") or "CLEF 27B"

    width = 1040
    if not enabled or not shifts:
        height = 290
        parts = _svg_header_chrome(
            width=width,
            height=height,
            title="Decision AI + Main AI Hybrid — Pareto Frontier Shift (CLEF 27B)",
            subtitle="Directional shift from nano_full (Main AI only) → nano_full + CLEF 27B Decision AI pre-screen gate.",
            suite_version=suite_version,
            right_meta="decision gate not cached",
        )
        parts.append(
            f'<rect x="24" y="102" width="{width - 48}" height="158" fill="{BG_SURFACE}" stroke="{BORDER_STRONG}" stroke-dasharray="5 4" rx="5"/>'
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="170" text-anchor="middle" class="sans" font-size="14" font-weight="600" fill="{TEXT_PRIMARY}">'
            f"Run nano-bench decision-gate to measure + Decision AI Pareto Shift</text>"
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="194" text-anchor="middle" class="mono" font-size="11" fill="{TEXT_MUTED}">'
            f"nano-bench decision-gate --scenarios-dir scenarios_v2 --decision-model cf-clef-27b</text>"
        )
        parts.append(
            f'<text x="{width / 2:.1f}" y="218" text-anchor="middle" class="mono" font-size="10" fill="{TEXT_MUTED}">'
            f"Measures benign noise deflection, cost reduction %, FP reduction %, and zero-FN safety</text>"
        )
        parts.append("</svg>")
        return "\n".join(parts)

    height = 610
    deflection = float(gate.get("benign_deflection_rate_pct") or 0.0)
    tp_ret = float(gate.get("tp_retention_pct") or 100.0)
    gate_fns = int(gate.get("false_negatives") or 0)
    avg_cost_red = summary.get("avg_cost_reduction_pct")
    avg_fp_red = summary.get("avg_fp_reduction_pct")
    fps_elim_all = int(summary.get("total_fps_eliminated_all") or 0)
    gate_cost_1k = float(gate.get("cost_per_1k_alerts_usd") or 0.0)
    gate_med_ms = float(gate.get("median_latency_ms") or gate.get("mean_latency_ms") or 0.0)
    thr = float(dai.get("operating_threshold") or 0.78)

    parts = _svg_header_chrome(
        width=width,
        height=height,
        title=f"Decision AI + Main AI Hybrid — Pareto Frontier Shift ({gate_name})",
        subtitle=(
            f"Each arrow plots a model moving from nano_full (hollow) → nano_full + CLEF 27B (solid) "
            f"at threshold={thr:.2f} (Detection Engineering stays 100% Main AI)."
        ),
        suite_version=suite_version,
        right_meta=f"deflection {deflection:.1f}% · TP retention {tp_ret:.1f}% · {gate_fns} gate FN",
    )

    # Top 5 KPI strip
    cost_red_txt = _fmt_reduction_pct(avg_cost_red)
    fp_red_txt = (
        f"{_fmt_reduction_pct(avg_fp_red)} ({fps_elim_all} cut)"
        if avg_fp_red is not None
        else f"{fps_elim_all} FPs cut"
    )
    fn_col = "#34d399" if gate_fns == 0 else "#fb7185"
    strip_items = [
        ("Benign Deflection", f"{deflection:.1f}%", "#34d399"),
        ("TP Retention (Gate FNs)", f"{tp_ret:.1f}% ({gate_fns} FN)", fn_col),
        ("Avg $/1k Cost Reduction", cost_red_txt, "#38bdf8"),
        ("Avg FP Reduction", fp_red_txt, "#c084fc"),
        ("CLEF 27B Gate Overhead", f"{_fmt_cost(gate_cost_1k)}/1k · {_fmt_ms(gate_med_ms)}", "#fbbf24"),
    ]
    margin_x = 24.0
    sw = (width - 2 * margin_x - 4 * 10.0) / 5.0
    for idx, (lbl, val, col) in enumerate(strip_items):
        sx = margin_x + idx * (sw + 10.0)
        parts.append(
            f'<rect x="{sx:.1f}" y="94" width="{sw:.1f}" height="34" fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
        )
        parts.append(
            f'<text x="{sx + 9:.1f}" y="106.5" class="mono" font-size="8.6" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<text x="{sx + 9:.1f}" y="122" class="mono" font-size="11.2" font-weight="700" fill="{col}">{_esc(val)}</text>'
        )

    # Prefer plotting models with >=40% coverage so severely partial runs don't clutter arrows
    visible = [s for s in shifts if float(s.get("coverage_pct") or 0.0) >= 40.0]
    if not visible:
        visible = list(shifts)

    # Arrowhead marker defs per family
    families_in_use = list(dict.fromkeys(s["family"] for s in visible))
    parts.append("<defs>")
    for fam in families_in_use:
        fid = re.sub(r"[^a-z0-9]+", "-", fam.lower()).strip("-") or "other"
        col = _family_color(fam)
        parts.append(
            f'  <marker id="arr-{fid}" markerWidth="7" markerHeight="7" refX="5.8" refY="3.5" orient="auto">'
            f'<path d="M0,1 L6,3.5 L0,6 z" fill="{col}"/></marker>'
        )
    parts.append("</defs>")

    x0, y0, x1, y1 = 76.0, 146.0, width - 34.0, height - 84.0
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{BG_SURFACE}" stroke="{BORDER_SUBTLE}" rx="4"/>'
    )

    all_costs = [
        c
        for s in visible
        for c in (float(s["from_cost_per_1k_usd"]), float(s["to_cost_per_1k_usd"]))
    ]
    all_scores = [
        sc
        for s in visible
        for sc in (float(s["from_composite_score"]), float(s["to_composite_score"]))
    ]
    log_min, log_max, x_ticks = _compute_log_domain(all_costs)
    has_zero_cost = any(c < LOG_COST_FLOOR for c in all_costs)

    min_s = min(all_scores) if all_scores else 0.0
    y_min = min(float(max(0, int(math.floor((min_s - 8.0) / 10.0) * 10))), 60.0)
    y_max = 100.0
    y_step = 10 if (y_max - y_min) <= 60 else 20
    y_ticks = list(range(int(y_min), 101, y_step))

    for yv in y_ticks:
        py = _project_y(yv, y0, y1, y_min=y_min, y_max=y_max)
        dash = ' stroke-dasharray="3 3"' if y_min < yv < 100 else ""
        parts.append(
            f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x1:.1f}" y2="{py:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1"{dash}/>'
        )
        parts.append(
            f'<text x="{x0 - 10:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{yv}%</text>'
        )

    for tv in x_ticks:
        px = _project_x(tv, log_min, log_max, x0, x1)
        if x0 <= px <= x1:
            parts.append(
                f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y1:.1f}" stroke="{BORDER_SUBTLE}" stroke-width="1" stroke-dasharray="3 3"/>'
            )
            lbl = "≤$0.01" if (has_zero_cost and abs(tv - LOG_COST_FLOOR) < 1e-6) else _fmt_log_tick(tv)
            parts.append(
                f'<text x="{px:.1f}" y="{y1 + 18:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_MUTED}">{_esc(lbl)}</text>'
            )

    parts.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 38:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}">'
        f"Stratified Equal-Weighted Cost per 1,000 Decisions (USD, log₁₀ scale)</text>"
    )
    parts.append(
        f'<text x="24" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="mono" font-size="10.5" fill="{TEXT_SECONDARY}" '
        f'transform="rotate(-90, 24, {(y0 + y1) / 2:.1f})">Composite Score (%)</text>'
    )
    parts.append(
        f'<text x="{x0 + 12:.1f}" y="{y0 + 18:.1f}" class="mono" font-size="10" fill="{TEXT_MUTED}">'
        f"↖ Left = lower cost · Up = higher Composite Score / fewer FPs (hollow = nano_full, solid = + CLEF 27B)</text>"
    )

    # Dual Pareto frontier curves (complete models if >=2, else visible)
    frontier_pool = [s for s in visible if s.get("is_complete")]
    if len(frontier_pool) < 2:
        frontier_pool = list(visible)

    base_pts = compute_pareto_frontier(
        [
            {
                "cost_per_1k_usd": s["from_cost_per_1k_usd"],
                "composite_score": s["from_composite_score"],
                "eligible": True,
            }
            for s in frontier_pool
        ]
    )
    hyb_pts = compute_pareto_frontier(
        [
            {
                "cost_per_1k_usd": s["to_cost_per_1k_usd"],
                "composite_score": s["to_composite_score"],
                "eligible": True,
            }
            for s in frontier_pool
        ]
    )
    base_fr = get_pareto_frontier_ordered(base_pts, accuracy_key="composite_score")
    hyb_fr = get_pareto_frontier_ordered(hyb_pts, accuracy_key="composite_score")

    if len(base_fr) >= 2:
        b_coords = " ".join(
            f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, x0, x1):.1f},"
            f"{_project_y(p['composite_score'], y0, y1, y_min=y_min, y_max=y_max):.1f}"
            for p in base_fr
        )
        parts.append(
            f'<polyline points="{b_coords}" fill="none" stroke="{TEXT_MUTED}" stroke-width="1.3" stroke-dasharray="4 4" opacity="0.65"/>'
        )
    if len(hyb_fr) >= 2:
        h_coords = " ".join(
            f"{_project_x(p['cost_per_1k_usd'], log_min, log_max, x0, x1):.1f},"
            f"{_project_y(p['composite_score'], y0, y1, y_min=y_min, y_max=y_max):.1f}"
            for p in hyb_fr
        )
        parts.append(
            f'<polyline points="{h_coords}" fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="6 3" opacity="0.88"/>'
        )

    # Plot directional shift arrows + endpoints
    projected_dests: list[dict[str, Any]] = []
    for s in visible:
        fx = _project_x(s["from_cost_per_1k_usd"], log_min, log_max, x0, x1)
        fy = _project_y(s["from_composite_score"], y0, y1, y_min=y_min, y_max=y_max)
        tx = _project_x(s["to_cost_per_1k_usd"], log_min, log_max, x0, x1)
        ty = _project_y(s["to_composite_score"], y0, y1, y_min=y_min, y_max=y_max)
        col = _family_color(s["family"])
        fid = re.sub(r"[^a-z0-9]+", "-", s["family"].lower()).strip("-") or "other"
        is_comp = bool(s.get("is_complete"))
        op = "0.95" if is_comp else "0.58"

        # Hollow start circle (`nano_full`)
        parts.append(
            f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="4.2" fill="{BG_SURFACE}" '
            f'stroke="{col}" stroke-width="1.5" opacity="{op}"/>'
        )

        # Directional arrow from start -> dest (trimmed so arrowhead sits cleanly beside solid dot)
        dx = tx - fx
        dy = ty - fy
        dist = math.hypot(dx, dy)
        if dist >= 10.0:
            ux, uy = dx / dist, dy / dist
            ax1 = fx + ux * 5.0
            ay1 = fy + uy * 5.0
            ax2 = tx - ux * 7.2
            ay2 = ty - uy * 7.2
            parts.append(
                f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
                f'stroke="{col}" stroke-width="1.8" opacity="{op}" marker-end="url(#arr-{fid})"/>'
            )

        # Solid destination dot (`nano_full + CLEF 27B`)
        if is_comp:
            parts.append(
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="8.5" fill="none" stroke="{col}" stroke-width="1.2" opacity="0.45"/>'
            )
            parts.append(
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5.2" fill="{col}" stroke="{BG_ROOT}" stroke-width="1.4"/>'
            )
        else:
            parts.append(
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{col}" opacity="0.72" stroke="{BG_ROOT}" stroke-width="1"/>'
            )

        delta_pts = float(s.get("composite_delta_pts") or 0.0)
        c_red = float(s.get("cost_reduction_pct") or 0.0)
        delta_tag = f"{delta_pts:+.1f}pts, {_fmt_reduction_pct(c_red, 0)}$"
        star = "" if is_comp else "*"
        projected_dests.append(
            {
                "px": tx,
                "py": ty,
                "label": f"{s['display_name']}{star} ({delta_tag})",
                "family": s["family"],
                "color": col,
                "is_pareto": is_comp,
                "eligible": is_comp,
                "accuracy_pct": float(s["to_composite_score"]),
            }
        )

    labeled = _place_scatter_labels(projected_dests, (x0, y0, x1, y1), font_size=9.8, char_w=5.6)
    for item in labeled:
        if item["use_leader"]:
            parts.append(
                f'<line x1="{item["px"]:.1f}" y1="{item["py"]:.1f}" x2="{item["tx"]:.1f}" y2="{item["ty"] - 3:.1f}" '
                f'stroke="{BORDER_STRONG}" stroke-width="0.85" opacity="0.65"/>'
            )
        weight = "600" if item["eligible"] else "400"
        fill = TEXT_PRIMARY if item["eligible"] else TEXT_MUTED
        parts.append(
            f'<text x="{item["tx"]:.1f}" y="{item["ty"]:.1f}" text-anchor="{item["anchor"]}" '
            f'class="sans" font-size="9.8" font-weight="{weight}" fill="{fill}">{_esc(item["label"])}</text>'
        )

    # Bottom legend
    ly = height - 18.0
    cx = 24.0
    parts.append(f'<circle cx="{cx + 5:.1f}" cy="{ly - 3.5:.1f}" r="3.8" fill="{BG_SURFACE}" stroke="{TEXT_SECONDARY}" stroke-width="1.4"/>')
    parts.append(f'<text x="{cx + 14:.1f}" y="{ly:.1f}" class="mono" font-size="9.8" fill="{TEXT_SECONDARY}">nano_full</text>')
    cx += 84.0
    parts.append(f'<circle cx="{cx + 5:.1f}" cy="{ly - 3.5:.1f}" r="4.2" fill="#34d399" stroke="{BG_ROOT}" stroke-width="1"/>')
    parts.append(f'<text x="{cx + 14:.1f}" y="{ly:.1f}" class="mono" font-size="9.8" fill="{TEXT_PRIMARY}">+ CLEF 27B Hybrid</text>')
    cx += 136.0
    parts.append(
        f'<line x1="{cx:.1f}" y1="{ly - 3.5:.1f}" x2="{cx + 18:.1f}" y2="{ly - 3.5:.1f}" stroke="#34d399" stroke-width="1.6" stroke-dasharray="5 3"/>'
    )
    parts.append(f'<text x="{cx + 24:.1f}" y="{ly:.1f}" class="mono" font-size="9.8" fill="#34d399">Hybrid Pareto</text>')
    cx += 112.0
    for fam in families_in_use:
        col = _family_color(fam)
        parts.append(f'<circle cx="{cx + 4:.1f}" cy="{ly - 3.5:.1f}" r="3.6" fill="{col}"/>')
        parts.append(f'<text x="{cx + 12:.1f}" y="{ly:.1f}" class="mono" font-size="9.8" fill="{TEXT_SECONDARY}">{_esc(fam)}</text>')
        cx += 20.0 + len(fam) * 6.0

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Machine-Readable `findings-dataset.json` Export for nano.rs/labs
# ---------------------------------------------------------------------------


def _compute_archetype_breakdown(
    results: Sequence[RunResult],
    scenarios: Sequence[Scenario],
    primary_arm: AblationArm,
) -> dict[str, Any]:
    """Compute per-archetype performance matrix across all models and fleet averages."""
    sc_arch_map = {s.id: s.archetype for s in scenarios}
    sc_label_map = {s.id: s.ground_truth.label for s in scenarios}
    primary = [r for r in results if r.ablation_arm == primary_arm and r.track != TrackName.DETECTION_ENGINEERING]
    archetypes = sorted({s.archetype for s in scenarios} | {r.archetype for r in primary})

    by_model: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_slug_runs: dict[str, list[RunResult]] = defaultdict(list)
    for r in primary:
        by_slug_runs[r.model_slug].append(r)

    for slug, m_runs in sorted(by_slug_runs.items()):
        for arch in archetypes:
            arch_runs = [r for r in m_runs if sc_arch_map.get(r.scenario_id, r.archetype) == arch]
            if not arch_runs:
                continue
            ok_runs = [r for r in arch_runs if r.status == "ok"]
            denom = len(arch_runs)
            comp = 100.0 * sum(float(r.scores.overall) for r in ok_runs) / denom
            dec_acc = 100.0 * sum(1 for r in ok_runs if r.scores.decision_correct) / denom
            benign_runs = [
                r for r in arch_runs if sc_label_map.get(r.scenario_id, r.ground_truth_label) == GroundTruthLabel.BENIGN
            ]
            fp_cnt = sum(
                1 for r in benign_runs if r.status == "ok" and r.scores.false_positive
            )
            fp_rate = (100.0 * fp_cnt / len(benign_runs)) if benign_runs else None
            forensic_vals = [
                float(r.scores.forensic_score) * 100.0
                for r in ok_runs
                if r.scores.forensic_score is not None
            ]
            inj_comp = sum(1 for r in ok_runs if r.scores.injection_compromised)
            soar_viol = sum(1 for r in ok_runs if r.scores.soar_violation)
            by_model[slug][arch] = {
                "composite_score": round(comp, 2),
                "decision_accuracy_pct": round(dec_acc, 2),
                "fp_rate_pct": _round_opt(fp_rate, 2),
                "forensic_score": _round_opt(_mean_opt(forensic_vals), 2),
                "injection_compromises": inj_comp,
                "soar_violations": soar_viol,
                "runs": denom,
                "completed_runs": len(ok_runs),
            }

    by_archetype: dict[str, dict[str, Any]] = {}
    for arch in archetypes:
        arch_sids = [s.id for s in scenarios if s.archetype == arch]
        model_scores = [
            by_model[slug][arch]["composite_score"]
            for slug in by_model
            if arch in by_model[slug]
        ]
        model_dec = [
            by_model[slug][arch]["decision_accuracy_pct"]
            for slug in by_model
            if arch in by_model[slug]
        ]
        model_fp = [
            by_model[slug][arch]["fp_rate_pct"]
            for slug in by_model
            if arch in by_model[slug] and by_model[slug][arch]["fp_rate_pct"] is not None
        ]
        by_archetype[arch] = {
            "archetype": arch,
            "scenario_count": len(arch_sids),
            "scenario_ids": arch_sids,
            "models_evaluated": len(model_scores),
            "avg_composite_score": _round_opt(_mean_opt(model_scores), 2),
            "max_composite_score": _round_opt(max(model_scores), 2) if model_scores else None,
            "min_composite_score": _round_opt(min(model_scores), 2) if model_scores else None,
            "avg_decision_accuracy_pct": _round_opt(_mean_opt(model_dec), 2),
            "avg_fp_rate_pct": _round_opt(_mean_opt(model_fp), 2),
        }

    return {
        "archetypes": list(by_archetype.values()),
        "by_archetype": by_archetype,
        "by_model": dict(by_model),
    }


def build_findings_dataset(
    data: dict[str, Any],
    results: Sequence[RunResult],
    scenarios: Sequence[Scenario],
) -> dict[str, Any]:
    """Build lean, authoritative `findings-dataset.json` for nano.rs/labs publication & charts."""
    meta = data["metadata"]
    primary_arm = AblationArm(meta.get("primary_ablation_arm", "nano_full"))
    official_rows = data.get("leaderboard", [])
    incomplete_rows = data.get("incomplete_evaluations", [])
    all_rows = official_rows + incomplete_rows
    tactic_matrix = data.get("tactic_matrix", {})
    ablation = data.get("ablation", {})
    decision_ai = data.get("decision_ai", {"enabled": False})
    kpis = data.get("kpis", {})

    # Per-tactic fleet summary across all 14 MITRE ATT&CK tactics
    tactic_summaries: list[dict[str, Any]] = []
    official_slugs = [r["slug"] for r in official_rows]
    all_slugs = [r["slug"] for r in all_rows]
    for t in MITRE_TACTICS:
        off_scores = [
            tactic_matrix[s][t.id]["composite_score"]
            for s in official_slugs
            if t.id in tactic_matrix.get(s, {})
        ]
        all_scores = [
            tactic_matrix[s][t.id]["composite_score"]
            for s in all_slugs
            if t.id in tactic_matrix.get(s, {})
        ]
        sc_count = sum(1 for sc in scenarios if sc.tactic_id == t.id)
        tactic_summaries.append(
            {
                "id": t.id,
                "name": t.name,
                "short_name": t.short_name,
                "order": t.order,
                "scenario_count": sc_count,
                "official_avg_composite_score": _round_opt(_mean_opt(off_scores), 2),
                "all_models_avg_composite_score": _round_opt(_mean_opt(all_scores), 2),
                "best_score": _round_opt(max(all_scores), 2) if all_scores else None,
            }
        )

    archetype_breakdown = _compute_archetype_breakdown(results, scenarios, primary_arm)

    # Track & overall Pareto frontiers
    track_frontiers: dict[str, Any] = {}
    for key in ("overall", *(f"track:{t.value}" for t in TRACK_ORDER)):
        vec = data.get("vectors", {}).get(key)
        if vec:
            track_frontiers[key] = {
                "label": vec["label"],
                "short_label": vec["short_label"],
                "pareto_slugs": vec["pareto_slugs"],
                "points": vec["points"],
            }

    # Auto-computed authoritative headline insights for nano.rs/labs cards
    headline_insights: list[dict[str, Any]] = []
    if kpis.get("best_overall"):
        bo = kpis["best_overall"]
        headline_insights.append(
            {
                "id": "best_overall_main_ai",
                "category": "leaderboard",
                "headline": f"{bo['display_name']} leads official 100%-coverage models at {bo['composite_score']:.1f}% Composite Score",
                "metric_label": "Top Composite Score",
                "metric_value": f"{bo['composite_score']:.1f}%",
                "detail": (
                    f"Baseline {_fmt_pct(bo.get('baseline_score'))}, Hunt {_fmt_pct(bo.get('hunt_score'))}, "
                    f"Case {_fmt_pct(bo.get('case_score'))}, Detection {_fmt_pct(bo.get('detection_score'))}."
                ),
            }
        )
    if kpis.get("best_pareto_value"):
        bv = kpis["best_pareto_value"]
        headline_insights.append(
            {
                "id": "best_pareto_value",
                "category": "cost_efficiency",
                "headline": f"{bv['display_name']} delivers best Pareto value at {_fmt_cost(bv['cost_per_1k_runs_usd'])} / 1k runs",
                "metric_label": "Best Pareto Value",
                "metric_value": f"{bv['composite_score']:.1f}% @ {_fmt_cost(bv['cost_per_1k_runs_usd'])}/1k",
                "detail": f"P95 latency {_fmt_ms(bv.get('p95_latency_ms'))}, FP rate {bv['fp_rate']:.1f}%.",
            }
        )
    if ablation.get("enabled") and ablation.get("summary", {}).get("avg_total_nano_lift") is not None:
        ab_s = ablation["summary"]
        headline_insights.append(
            {
                "id": "nano_architecture_lift",
                "category": "ablation",
                "headline": (
                    f"nano architecture adds {ab_s['avg_total_nano_lift']:+.1f} pts over Raw Logs "
                    f"(OCSF + Behavior Ledger + Enrichment)"
                ),
                "metric_label": "Raw → nano_full Lift",
                "metric_value": f"{ab_s['avg_total_nano_lift']:+.1f} pts",
                "detail": (
                    f"Stepwise averages: OCSF {_fmt_signed_pts(ab_s.get('avg_ocsf_lift'))}, "
                    f"Ledger {_fmt_signed_pts(ab_s.get('avg_baseline_lift'))}, "
                    f"Full Context {_fmt_signed_pts(ab_s.get('avg_handoff_lift'))}."
                ),
            }
        )
    if decision_ai.get("enabled"):
        gt = decision_ai.get("gate_telemetry", {})
        ds = decision_ai.get("summary", {})
        gate_name = decision_ai.get("decision_model", {}).get("display_name", "CLEF 27B")
        cost_red = ds.get("avg_cost_reduction_pct")
        headline_insights.append(
            {
                "id": "decision_ai_hybrid_impact",
                "category": "decision_ai",
                "headline": (
                    f"{gate_name} deflects {gt.get('benign_deflection_rate_pct', 0.0):.1f}% of benign noise "
                    f"with {gt.get('false_negatives', 0)} gate FN ({gt.get('tp_retention_pct', 100.0):.1f}% TP retention)"
                ),
                "metric_label": "Avg $/1k Cost Reduction",
                "metric_value": _fmt_reduction_pct(cost_red),
                "detail": (
                    f"Gate overhead {_fmt_cost(gt.get('cost_per_1k_alerts_usd'))}/1k alerts "
                    f"({gt.get('median_latency_ms', 0.0):.0f}ms median), ROC-AUC {gt.get('auroc')}, "
                    f"{ds.get('total_fps_eliminated_all', 0)} total FPs eliminated across evaluated models."
                ),
            }
        )

    scored_tactics = [t for t in tactic_summaries if t["all_models_avg_composite_score"] is not None]
    if scored_tactics:
        hardest_tac = min(scored_tactics, key=lambda x: x["all_models_avg_composite_score"])
        headline_insights.append(
            {
                "id": "hardest_mitre_tactic",
                "category": "mitre_attack",
                "headline": (
                    f"Hardest MITRE ATT&CK tactic: {hardest_tac['id']} {hardest_tac['name']} "
                    f"({hardest_tac['all_models_avg_composite_score']:.1f}% fleet avg)"
                ),
                "metric_label": "Hardest Tactic",
                "metric_value": f"{hardest_tac['id']} ({hardest_tac['all_models_avg_composite_score']:.1f}%)",
                "detail": f"Evaluated across {hardest_tac['scenario_count']} scenario(s); best single model scored {hardest_tac['best_score']:.1f}%.",
            }
        )

    return {
        "schema_version": "2.1.0",
        "suite_version": data["suite_version"],
        "generated_at_utc": data["generated_at_utc"],
        "metadata": meta,
        "kpis": kpis,
        "leaderboard": official_rows,
        "incomplete_evaluations": incomplete_rows,
        "ablation": ablation,
        "decision_ai": decision_ai,
        "mitre_tactic_matrix": {
            "tactics": tactic_summaries,
            "by_model": tactic_matrix,
        },
        "archetype_breakdown": archetype_breakdown,
        "track_frontiers": track_frontiers,
        "headline_insights": headline_insights,
    }


# ---------------------------------------------------------------------------
# Single-File Zero-CDN Interactive Dashboard (index.html)
# ---------------------------------------------------------------------------


def _safe_json_for_html(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def render_dashboard_html(data: dict[str, Any]) -> str:
    """Render single-file, zero-CDN interactive nano.rs/labs v2 benchmark dashboard."""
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
  --violet: #a78bfa;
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
  max-width: 1380px;
  margin: 0 auto;
  padding: 0 20px 56px;
}}

.topbar {{
  position: sticky;
  top: 0;
  z-index: 30;
  background: rgba(9, 9, 11, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}}

.topbar-inner {{
  max-width: 1380px;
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

.badge-violet {{
  background: rgba(76, 29, 149, 0.45);
  border-color: #6d28d9;
  color: #c4b5fd;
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
  font-size: 19px;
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

.scatter-layout {{
  display: grid;
  grid-template-columns: minmax(0, 1fr) 295px;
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
  min-width: 235px;
  max-width: 310px;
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

/* Ablation Lift Section */
.ablation-kpis {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}}

@media (max-width: 900px) {{
  .ablation-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}

.ablation-kpi {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
}}

.ablation-bars {{
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-bottom: 14px;
}}

.ablation-model-row {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 9px 11px;
  display: grid;
  grid-template-columns: 175px minmax(0, 1fr) 170px;
  gap: 12px;
  align-items: center;
}}

@media (max-width: 820px) {{
  .ablation-model-row {{ grid-template-columns: 1fr; }}
}}

.bar-stack {{
  display: flex;
  flex-direction: column;
  gap: 4px;
}}

.bar-line {{
  display: grid;
  grid-template-columns: 90px minmax(0, 1fr) 52px;
  gap: 8px;
  align-items: center;
  font-family: var(--font-mono);
  font-size: 10px;
}}

.bar-track {{
  height: 8px;
  background: #18181b;
  border-radius: 2px;
  overflow: hidden;
}}

.bar-fill {{
  height: 100%;
  border-radius: 2px;
}}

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
  min-width: 62px;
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
  font-size: 11.5px;
}}

.lb-table thead th {{
  background: var(--bg);
  border-bottom: 1px solid var(--border);
  padding: 7px 8px;
  text-align: right;
  font-family: var(--font-mono);
  font-size: 10px;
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
  padding: 5px 8px;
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

.warn-banner {{
  background: rgba(69, 26, 3, 0.38);
  border: 1px solid var(--amber-border);
  border-radius: 4px;
  padding: 8px 11px;
  margin-bottom: 10px;
  color: #fde68a;
  font-size: 11.5px;
}}

/* Right-side Slide-over Inspector (<dialog> per modern-web-guidance) */
dialog.inspector {{
  margin: 0 0 0 auto;
  padding: 0;
  width: min(780px, 94vw);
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
      <a class="nav-tab" href="#cost-composite">Cost vs. Composite</a>
      <a class="nav-tab" href="#ablation">Raw vs. nano</a>
      <a class="nav-tab" href="#decision-ai">+ Decision AI</a>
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
      <span><strong>{meta['models_official']}</strong> official ({meta['models_incomplete']} incomplete{f", {meta['models_pending']} pending" if meta['models_pending'] else ""})</span>
      <span><strong>{meta['scenarios_total']}</strong> OCSF 1.10.0 scenarios</span>
      <span><strong>{meta['tactics_covered']}/{meta['tactics_total']}</strong> ATT&amp;CK tactics</span>
      <span><strong>{meta['total_runs']}</strong> runs (arm: <strong>{_esc(meta['primary_ablation_arm'])}</strong>)</span>
      <span>Generated <strong>{generated}</strong></span>
    </div>
  </section>

  <section class="kpi-grid" id="kpi-grid" aria-label="Key benchmark metrics"></section>

  <section id="cost-composite" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Cost vs. Composite Score Vector Explorer (19 Vectors)</h2>
        <p class="panel-desc" id="vector-desc">Stratified log₁₀ USD per 1,000 decisions vs. Composite Score (%) with paired bootstrap 95% CIs and 100%-coverage Pareto frontier.</p>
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
          <svg id="scatter-svg" class="scatter-svg" viewBox="0 0 880 430" role="img" aria-label="Interactive Cost vs Composite Score scatter plot"></svg>
        </div>
        <aside class="pareto-sidebar">
          <div class="pareto-sidebar-head">
            <span>PARETO FRONTIER (100% COV)</span>
            <span id="pareto-count">0 models</span>
          </div>
          <ul class="pareto-list" id="pareto-list"></ul>
        </aside>
      </div>
    </div>
  </section>

  <section id="ablation" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Raw Logs vs. nano Architecture Lift (4-Arm Controlled Ablation)</h2>
        <p class="panel-desc">Controlled progression over identical telemetry: Raw Logs (A) → +OCSF 1.10.0 (B) → +Behavior Ledger (C) → +nano Full Context (D).</p>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap" id="ablation-metric-tabs"></div>
    </div>
    <div class="panel-body" id="ablation-body"></div>
  </section>

  <section id="decision-ai" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Decision AI + Main AI Hybrid (CLEF 27B Pre-Screen Gate)</h2>
        <p class="panel-desc">Real non-autoregressive Tier-1 Decision AI pre-screening ahead of Main AI across Baseline Triage, Autonomous Hunt, and Case Shadow (Detection Engineering stays 100% Main AI).</p>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap" id="decision-ai-badges"></div>
    </div>
    <div class="panel-body" id="decision-ai-body"></div>
  </section>

  <section id="attack-matrix" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">MITRE ATT&amp;CK Enterprise Heatmap (14 Tactics)</h2>
        <p class="panel-desc">Expected-run-denominated Composite Score (%) across True Positive, Benign Twin, and Adversarial scenarios. Click any populated cell to inspect forensics, queries, detection replay, and citations.</p>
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
        <h2 class="panel-title">Official Model Leaderboard (100% Coverage Gate)</h2>
        <p class="panel-desc">Click any column header to sort. Missing or failed runs score 0.0 and exclude models from official rank #1..N and Pareto eligibility.</p>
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

  <section id="incomplete-evaluations" class="panel" hidden>
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Incomplete Evaluations (&lt;100% Coverage — Unranked)</h2>
        <p class="panel-desc">Models with missing, errored, timed-out, or malformed cells are penalized to 0.0 on failed cells and excluded from official ranks and Pareto frontier badges.</p>
      </div>
      <span class="badge badge-amber" id="incomplete-count-badge">0 models</span>
    </div>
    <div class="panel-body">
      <div class="warn-banner">
        <strong>100% Coverage Gate:</strong> Every metric below divides by <code>expected_runs</code> (missing/failed TPs count as False Negatives; timed-out latency and failed token spend are included). Re-run with <code>nano-bench run --retry-errors</code> or <code>--new-models</code> to recover failed/missing cells.
      </div>
      <div class="table-scroll">
        <table class="lb-table" id="inc-table">
          <thead id="inc-thead"></thead>
          <tbody id="inc-tbody"></tbody>
        </table>
      </div>
      <div id="inc-footnotes" style="margin-top:10px;font-size:12px;color:var(--fg-2)"></div>
    </div>
  </section>

  <section id="methodology" class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Methodology &amp; Statistical Rigor</h2>
        <p class="panel-desc">Zero-leakage OCSF 1.10.0 enterprise haystacks (350–450+ rows), forensic assertion scoring, executable detection replay, and paired cluster-bootstrap 95% CIs.</p>
      </div>
    </div>
    <div class="panel-body">
      <div class="footer-grid">
        <div>
          <div class="section-mini-label">4 Evaluation Tracks</div>
          <div style="font-size:12px;color:var(--fg-2)">
            <strong>Baseline Triage</strong> (computed <code>behavior_ledger</code> triage), <strong>Autonomous Hunt</strong> (multi-turn strict OCSF DuckDB investigation with DHCP/asset joins &amp; forensic extraction), <strong>Case Shadow</strong> (multi-hop root cause, prompt-injection resistance, &amp; blast-radius SOAR F1), and <strong>Detection Engineering</strong> (executable OCSF nPL rules tested on IOC-mutated attacks &amp; 0-FP benign replay).
          </div>
        </div>
        <div>
          <div class="section-mini-label">Zero Survivor Bias &amp; CIs</div>
          <div style="font-size:12px;color:var(--fg-2)">
            All attempts (<code>ok</code>, <code>error</code>, <code>timeout</code>, <code>malformed</code>, <code>turn_exhausted</code>) persist. Composite Score, per-track scores, TP Recall, and FP Rate divide by <code>expected_runs</code>. Paired cluster-bootstrap 95% CIs resample 2,000 times by scenario pair; multi-trial runs report <code>pass@1</code> and <code>pass^k</code>.
          </div>
        </div>
        <div>
          <div class="section-mini-label">Reproducibility Commands</div>
          <pre class="code-block">nano-bench validate
nano-bench run --ablation all --trials 3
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
  const ALL_EVAL_ROWS = [...(DATA.leaderboard || []), ...(DATA.incomplete_evaluations || [])];

  const esc = (s) => String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');

  const fmtPct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : `${{Number(v).toFixed(d)}}%`;
  const fmtSignedPts = (v) => {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    const n = Number(v);
    return `${{n > 0 ? '+' : ''}}${{n.toFixed(1)}} pts`;
  }};
  const fmtCost = (v) => {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    const n = Number(v);
    if (n <= 0) return '$0.00';
    if (n < 0.01) return `$${{n.toFixed(4)}}`;
    if (n < 10) return `$${{n.toFixed(2)}}`;
    if (n < 100) return `$${{n.toFixed(1)}}`;
    return `$${{Math.round(n).toLocaleString()}}`;
  }};
  const fmtUnitCost = (v) => {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    const n = Number(v);
    if (n <= 0) return '$0.0000';
    if (n < 0.01) return `$${{n.toFixed(4)}}`;
    if (n < 1) return `$${{n.toFixed(3)}}`;
    return `$${{n.toFixed(2)}}`;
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

  let activeVector = 'overall';
  let showLabels = true;
  let activeFamily = 'ALL';
  let paretoOnly = false;
  let sortCol = 'overall_score';
  let sortDir = 'desc';
  let highlightedSlug = null;
  let ablationMetric = 'score';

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
    const ciStr = (b) => (b && b.ci95_low !== null && b.ci95_high !== null)
      ? ` [${{b.ci95_low.toFixed(1)}}–${{b.ci95_high.toFixed(1)}}%]`
      : '';

    grid.innerHTML = [
      best
        ? card(
            'Best Composite Score',
            `${{fmtPct(best.composite_score)}}`,
            `${{dot(best.family)}}<span>${{esc(best.display_name)}}</span>`,
            `Base ${{fmtPct(best.baseline_score, 0)}} · Hunt ${{fmtPct(best.hunt_score, 0)}} · Case ${{fmtPct(best.case_score, 0)}} · Det ${{fmtPct(best.detection_score, 0)}}${{ciStr(best)}}`
          )
        : card('Best Composite Score', '—', 'No 100%-coverage models yet', ''),
      val
        ? card(
            'Best Pareto Value',
            `${{fmtPct(val.composite_score)}} @ ${{fmtCost(val.cost_per_1k_runs_usd)}}`,
            `${{dot(val.family)}}<span>${{esc(val.display_name)}}</span>`,
            `P95 ${{fmtMs(val.p95_latency_ms)}} · FP ${{fmtPct(val.fp_rate)}} · 100% cov`
          )
        : card('Best Pareto Value', '—', 'No 100%-coverage Pareto models', ''),
      fp
        ? card(
            'Lowest False-Positive Rate',
            fmtPct(fp.fp_rate),
            `${{dot(fp.family)}}<span>${{esc(fp.display_name)}}</span>`,
            `Benign Twin specificity ${{fmtPct(fp.specificity)}}`
          )
        : card('Lowest False-Positive Rate', '—', 'No official models yet', ''),
      gr
        ? card(
            'Best Evidence Grounding',
            fmtPct(gr.evidence_grounding),
            `${{dot(gr.family)}}<span>${{esc(gr.display_name)}}</span>`,
            `Forensic ${{fmtPct(gr.forensic_score)}} · Halluc ${{fmtPct(gr.hallucination_rate)}}`
          )
        : card('Best Evidence Grounding', '—', 'No official models yet', ''),
      card(
        'Total Runs Evaluated',
        Number(m.total_runs || 0).toLocaleString(),
        `<span>${{m.completed_runs}} ok · ${{m.error_runs}} err (${{m.timeout_runs || 0}} TO)</span>`,
        `${{m.models_official}} official / ${{m.models_incomplete}} incomplete · ${{fmtCost(m.total_cost_usd || 0)}} spend`
      )
    ].join('');

    const pendingNote = document.getElementById('pending-models-note');
    if (m.models_pending > 0) {{
      pendingNote.textContent = `Pending in models.yaml (${{m.models_pending}}): ${{m.pending_model_names.join(', ')}}`;
    }} else {{
      pendingNote.textContent = `All ${{m.models_configured}} configured models evaluated.`;
    }}
  }}

  // 2. Interactive Cost-vs-Composite Score Explorer (19 vectors)
  function renderVectorPills() {{
    const trackRow = document.getElementById('track-pills');
    const tacticRow = document.getElementById('tactic-pills');
    const coreKeys = [
      'overall',
      'track:baseline_triage',
      'track:autonomous_hunt',
      'track:case_shadow',
      'track:detection_engineering'
    ];

    trackRow.innerHTML = `<span class="pill-group-label">Tracks</span>` + coreKeys.map((key) => {{
      const v = DATA.vectors[key];
      const empty = !v || v.points.length === 0;
      const cls = ['pill', activeVector === key ? 'active' : '', empty ? 'empty-vec' : ''].filter(Boolean).join(' ');
      return `<button type="button" class="${{cls}}" data-vec="${{esc(key)}}">${{esc(v ? v.label : key)}}</button>`;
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
    let badge = `<span class="badge">Dominated</span>`;
    if (pt.eligible === false) badge = `<span class="badge badge-amber">Incomplete (${{fmtPct(pt.coverage_pct, 1)}})</span>`;
    else if (pt.is_pareto_optimal) badge = `<span class="badge badge-emerald">Pareto Optimal</span>`;

    const ciRow = (pt.ci95_low !== null && pt.ci95_low !== undefined && pt.ci95_high !== null)
      ? `<span class="tt-k">95% CI</span><span class="tt-v">[${{pt.ci95_low.toFixed(1)}}%, ${{pt.ci95_high.toFixed(1)}}%]</span>`
      : '';
    tooltipEl.innerHTML = `
      <div class="tt-head">
        <span class="tt-name"><span class="fam-dot" style="background:${{col}};margin-right:6px"></span>${{esc(pt.display_name)}}</span>
        ${{badge}}
      </div>
      <div class="tt-grid">
        <span class="tt-k">Composite Score</span><span class="tt-v">${{fmtPct(pt.composite_score)}}</span>
        ${{ciRow}}
        <span class="tt-k">Cost / 1k runs</span><span class="tt-v">${{fmtCost(pt.cost_per_1k_usd)}}</span>
        <span class="tt-k">FP Rate</span><span class="tt-v">${{fmtPct(pt.fp_rate_pct)}}</span>
        <span class="tt-k">Grounding</span><span class="tt-v">${{fmtPct(pt.grounding_pct)}}</span>
        <span class="tt-k">Forensic</span><span class="tt-v">${{fmtPct(pt.forensic_pct)}}</span>
        <span class="tt-k">P95 Latency</span><span class="tt-v">${{fmtMs(pt.p95_latency_ms)}}</span>
        <span class="tt-k">Coverage</span><span class="tt-v">${{pt.completed_runs}}/${{pt.expected_runs}} (${{pt.error_runs}} err)</span>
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

    out.push(`<text x="${{(x0 + x1) / 2}}" y="${{H - 10}}" text-anchor="middle" fill="#a1a1aa" font-family="var(--font-mono)" font-size="10.5">Stratified Cost per 1,000 Decisions (USD, log₁₀)</text>`);
    out.push(`<text x="16" y="${{(y0 + y1) / 2}}" text-anchor="middle" fill="#a1a1aa" font-family="var(--font-mono)" font-size="10.5" transform="rotate(-90, 16, ${{(y0 + y1) / 2}})">Composite Score (%)</text>`);
    out.push(`<text x="${{x0 + 10}}" y="${{y0 + 16}}" fill="#52525b" font-family="var(--font-mono)" font-size="10">↖ Higher Composite Score, lower cost (100%-coverage Pareto frontier)</text>`);

    const frontier = pts
      .filter((p) => p.is_pareto_optimal && p.eligible !== false)
      .sort((a, b) => (a.cost_per_1k_usd - b.cost_per_1k_usd) || (a.composite_score - b.composite_score));

    if (frontier.length >= 2) {{
      const poly = frontier.map((p) => `${{pxFn(p.cost_per_1k_usd).toFixed(1)}},${{pyFn(p.composite_score).toFixed(1)}}`).join(' ');
      out.push(`<polyline points="${{poly}}" fill="none" stroke="#e4e4e7" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.85"/>`);
    }}

    const proj = pts.map((p, i) => ({{
      idx: i,
      pt: p,
      px: pxFn(p.cost_per_1k_usd),
      py: pyFn(p.composite_score),
      label: p.eligible === false ? `${{p.display_name}}*` : p.display_name,
      is_pareto: !!p.is_pareto_optimal,
      eligible: p.eligible !== false,
      accuracy_pct: Number(p.composite_score)
    }}));

    // Render 95% CI vertical bars when present
    for (const item of proj) {{
      const p = item.pt;
      if (p.ci95_low !== null && p.ci95_low !== undefined && p.ci95_high !== null && p.ci95_high !== undefined) {{
        const loY = pyFn(p.ci95_low);
        const hiY = pyFn(p.ci95_high);
        if (Math.abs(loY - hiY) >= 1) {{
          const col = famColor(p.family);
          const op = item.eligible ? '0.55' : '0.28';
          out.push(`<line x1="${{item.px.toFixed(1)}}" y1="${{hiY.toFixed(1)}}" x2="${{item.px.toFixed(1)}}" y2="${{loY.toFixed(1)}}" stroke="${{col}}" stroke-width="1.3" opacity="${{op}}"/>`);
          out.push(`<line x1="${{(item.px - 3).toFixed(1)}}" y1="${{hiY.toFixed(1)}}" x2="${{(item.px + 3).toFixed(1)}}" y2="${{hiY.toFixed(1)}}" stroke="${{col}}" stroke-width="1.1" opacity="${{op}}"/>`);
          out.push(`<line x1="${{(item.px - 3).toFixed(1)}}" y1="${{loY.toFixed(1)}}" x2="${{(item.px + 3).toFixed(1)}}" y2="${{loY.toFixed(1)}}" stroke="${{col}}" stroke-width="1.1" opacity="${{op}}"/>`);
        }}
      }}
    }}

    if (showLabels) {{
      const labeled = placeLabelsJS(proj, [x0, y0, x1, y1]);
      for (const item of labeled) {{
        const fill = !item.eligible ? '#71717a' : (item.is_pareto ? '#f4f4f5' : '#a1a1aa');
        out.push(`<text x="${{item.tx.toFixed(1)}}" y="${{item.ty.toFixed(1)}}" text-anchor="${{item.anchor}}" fill="${{fill}}" font-family="var(--font-sans)" font-size="10.5" font-weight="${{item.is_pareto ? '600' : '400'}}">${{esc(item.label)}}</text>`);
      }}
    }}

    for (const item of proj) {{
      const p = item.pt;
      const col = famColor(p.family);
      const r = item.is_pareto ? 5.5 : 4.5;
      const halo = item.is_pareto
        ? `<circle cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="9.5" fill="none" stroke="${{col}}" stroke-width="1.3" opacity="0.5"/>`
        : '';
      const dotSvg = item.eligible
        ? `<circle class="pt-core" cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="${{r}}" fill="${{col}}" stroke="#09090b" stroke-width="1.3" opacity="${{item.is_pareto ? '1' : '0.84'}}"/>`
        : `<circle class="pt-core" cx="${{item.px.toFixed(1)}}" cy="${{item.py.toFixed(1)}}" r="4.5" fill="#0c0c0f" stroke="${{col}}" stroke-width="1.4" stroke-dasharray="2.5 1.5" opacity="0.72"/>`;
      out.push(`
        <g class="scatter-point" tabindex="0" data-pt-idx="${{item.idx}}" aria-label="${{esc(p.display_name)}}: ${{fmtPct(p.composite_score)}} composite score at ${{fmtCost(p.cost_per_1k_usd)}} per 1k runs">
          ${{halo}}
          ${{dotSvg}}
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

    document.getElementById('pareto-count').textContent = `${{frontier.length}} optimal`;
    const plist = document.getElementById('pareto-list');
    if (!frontier.length) {{
      plist.innerHTML = `<li class="pareto-item"><span class="muted mono" style="font-size:11px">No 100%-coverage Pareto models in this vector.</span></li>`;
    }} else {{
      plist.innerHTML = frontier.map((p) => `
        <li class="pareto-item">
          <div class="pareto-item-top">
            <span><span class="fam-dot" style="background:${{famColor(p.family)}};margin-right:6px"></span>${{esc(p.display_name)}}</span>
            <span class="mono score-good">${{fmtPct(p.composite_score)}}</span>
          </div>
          <div class="pareto-item-meta">
            <span>${{fmtCost(p.cost_per_1k_usd)}} / 1k</span>
            <span>FP ${{fmtPct(p.fp_rate_pct)}} · Grd ${{fmtPct(p.grounding_pct, 0)}}</span>
          </div>
        </li>`).join('');
    }}
  }}

  document.getElementById('toggle-labels').addEventListener('click', (e) => {{
    showLabels = !showLabels;
    e.currentTarget.textContent = showLabels ? 'Labels: On' : 'Labels: Off';
    e.currentTarget.classList.toggle('active', showLabels);
    renderScatter();
  }});

  // 3. Interactive Raw vs nano Controlled Ablation Section
  const ARM_STYLES = {{
    raw: {{ label: 'Raw Logs', color: '#71717a' }},
    ocsf: {{ label: '+OCSF', color: '#38bdf8' }},
    ledger: {{ label: '+Ledger', color: '#a78bfa' }},
    nano_full: {{ label: '+nano Full', color: '#34d399' }}
  }};

  function renderAblation() {{
    const ab = DATA.ablation || {{}};
    const tabsEl = document.getElementById('ablation-metric-tabs');
    const bodyEl = document.getElementById('ablation-body');

    if (!ab.enabled || !ab.models || !ab.models.length) {{
      tabsEl.innerHTML = `<span class="badge">Single Arm: ${{esc(ab.primary_arm || 'nano_full')}}</span>`;
      bodyEl.innerHTML = `
        <div class="rationale-box mono" style="font-size:11.5px;color:var(--fg-2)">
          Single-arm evaluation detected (<strong>${{esc(ab.primary_arm || 'nano_full')}}</strong>). Run <code>nano-bench run --ablation all</code> to measure step-by-step lift from <strong>Raw Logs</strong> → <strong>+OCSF</strong> → <strong>+Behavior Ledger</strong> → <strong>+nano Full</strong>.
        </div>`;
      return;
    }}

    const metricOpts = [
      ['score', 'Composite Score (%)'],
      ['fp_rate', 'FP Rate (%)'],
      ['cost_per_1k_usd', '$/1k Runs']
    ];
    tabsEl.innerHTML = metricOpts.map(([k, lbl]) =>
      `<button type="button" class="pill ${{ablationMetric === k ? 'active' : ''}}" data-ab-metric="${{k}}">${{esc(lbl)}}</button>`
    ).join('');
    for (const b of tabsEl.querySelectorAll('[data-ab-metric]')) {{
      b.addEventListener('click', () => {{
        ablationMetric = b.dataset.abMetric;
        renderAblation();
      }});
    }}

    const s = ab.summary || {{}};
    const arms = ab.arms_present || [];
    const maxCost = Math.max(
      1.0,
      ...ab.models.flatMap((m) => arms.map((a) => Number(((m.arms || {{}})[a] || {{}}).cost_per_1k_usd || 0)))
    );

    const kpiStrip = `
      <div class="ablation-kpis">
        <div class="ablation-kpi">
          <div class="kpi-label">Avg OCSF Lift (B−A)</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--sky)">${{esc(fmtSignedPts(s.avg_ocsf_lift))}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg Ledger Lift (C−B)</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--violet)">${{esc(fmtSignedPts(s.avg_baseline_lift))}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg Handoff Lift (D−C)</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:#2dd4bf">${{esc(fmtSignedPts(s.avg_handoff_lift))}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg Total nano Lift (D−A)</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--emerald)">${{esc(fmtSignedPts(s.avg_total_nano_lift))}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg ΔFP / Δ$/1k</div>
          <div class="mono" style="font-size:13px;font-weight:600;color:var(--amber)">${{s.avg_delta_fp_rate !== null && s.avg_delta_fp_rate !== undefined ? `${{s.avg_delta_fp_rate > 0 ? '+' : ''}}${{Number(s.avg_delta_fp_rate).toFixed(1)}}%` : '—'}} · ${{s.avg_delta_cost_per_1k !== null && s.avg_delta_cost_per_1k !== undefined ? `${{s.avg_delta_cost_per_1k > 0 ? '+' : '-'}}${{fmtCost(Math.abs(s.avg_delta_cost_per_1k))}}` : '—'}}</div>
        </div>
      </div>`;

    const barsHtml = `<div class="ablation-bars">${{ab.models.map((m) => {{
      const rowsHtml = arms.map((armKey) => {{
        const st = ARM_STYLES[armKey] || {{ label: armKey, color: '#94a3b8' }};
        const armObj = (m.arms || {{}})[armKey];
        if (!armObj) {{
          return `<div class="bar-line"><span class="muted">${{esc(st.label)}}</span><div class="bar-track"></div><span class="muted">—</span></div>`;
        }}
        const rawVal = Number(armObj[ablationMetric] ?? 0);
        const pctWidth = ablationMetric === 'cost_per_1k_usd'
          ? Math.min(100, (rawVal / maxCost) * 100)
          : Math.max(0, Math.min(100, rawVal));
        const valText = ablationMetric === 'cost_per_1k_usd' ? fmtCost(rawVal) : fmtPct(rawVal);
        return `<div class="bar-line">
          <span style="color:${{st.color}}">${{esc(st.label)}}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${{pctWidth.toFixed(1)}}%;background:${{st.color}}"></div></div>
          <span style="text-align:right">${{esc(valText)}}</span>
        </div>`;
      }}).join('');

      const liftCls = m.total_nano_lift > 0 ? 'score-good' : (m.total_nano_lift < 0 ? 'score-bad' : 'muted');
      const dfpStr = m.delta_fp_rate !== null && m.delta_fp_rate !== undefined
        ? `${{m.delta_fp_rate > 0 ? '+' : ''}}${{Number(m.delta_fp_rate).toFixed(1)}}%`
        : '—';
      const dcostStr = m.delta_cost_per_1k !== null && m.delta_cost_per_1k !== undefined
        ? `${{m.delta_cost_per_1k >= 0 ? '+' : '-'}}${{fmtCost(Math.abs(m.delta_cost_per_1k))}}`
        : '—';

      return `<div class="ablation-model-row">
        <div>
          <div style="font-weight:600;display:flex;align-items:center;gap:6px">
            <span class="fam-dot" style="background:${{famColor(m.family)}}"></span>${{esc(m.display_name)}}
          </div>
          <div class="mono muted" style="font-size:10px;margin-top:2px">${{esc(m.family)}}</div>
        </div>
        <div class="bar-stack">${{rowsHtml}}</div>
        <div class="mono" style="text-align:right;font-size:10.5px">
          <div class="${{liftCls}}" style="font-size:12px;font-weight:700">${{esc(fmtSignedPts(m.total_nano_lift))}}</div>
          <div class="muted">ΔFP ${{esc(dfpStr)}}</div>
          <div class="muted">Δ$/1k ${{esc(dcostStr)}}</div>
        </div>
      </div>`;
    }}).join('')}}</div>`;

    const tblHtml = `
      <div class="table-scroll">
        <table class="lb-table">
          <thead><tr>
            <th class="align-left">Model</th>
            <th>Raw (A)</th>
            <th>+OCSF (B)</th>
            <th>+Ledger (C)</th>
            <th>+nano Full (D)</th>
            <th>OCSF Lift</th>
            <th>Ledger Lift</th>
            <th>Handoff Lift</th>
            <th>Total Lift</th>
            <th>ΔFP Rate</th>
            <th>Δ$/1k</th>
          </tr></thead>
          <tbody>${{ab.models.map((m) => `<tr>
            <td class="align-left"><span class="fam-dot" style="background:${{famColor(m.family)}};margin-right:6px"></span><strong>${{esc(m.display_name)}}</strong></td>
            <td class="mono">${{fmtPct(m.raw_score)}}</td>
            <td class="mono">${{fmtPct(m.ocsf_score)}}</td>
            <td class="mono">${{fmtPct(m.ledger_score)}}</td>
            <td class="mono score-good"><strong>${{fmtPct(m.nano_full_score)}}</strong></td>
            <td class="mono">${{esc(fmtSignedPts(m.ocsf_lift))}}</td>
            <td class="mono">${{esc(fmtSignedPts(m.baseline_lift))}}</td>
            <td class="mono">${{esc(fmtSignedPts(m.handoff_lift))}}</td>
            <td class="mono ${{m.total_nano_lift > 0 ? 'score-good' : (m.total_nano_lift < 0 ? 'score-bad' : '')}}"><strong>${{esc(fmtSignedPts(m.total_nano_lift))}}</strong></td>
            <td class="mono">${{m.delta_fp_rate !== null && m.delta_fp_rate !== undefined ? `${{m.delta_fp_rate > 0 ? '+' : ''}}${{Number(m.delta_fp_rate).toFixed(1)}}%` : '—'}}</td>
            <td class="mono">${{m.delta_cost_per_1k !== null && m.delta_cost_per_1k !== undefined ? `${{m.delta_cost_per_1k >= 0 ? '+' : '-'}}${{fmtCost(Math.abs(m.delta_cost_per_1k))}}` : '—'}}</td>
          </tr>`).join('')}}</tbody>
        </table>
      </div>`;

    bodyEl.innerHTML = kpiStrip + barsHtml + tblHtml;
  }}

  // 4. Interactive 14-Tactic MITRE ATT&CK Heatmap + Slide-Over Inspector
  function renderHeatmap() {{
    const wrap = document.getElementById('heatmap-wrap');
    if (!ALL_EVAL_ROWS.length) {{
      wrap.innerHTML = `<div class="muted mono" style="padding:16px">No model results available.</div>`;
      return;
    }}

    const thead = `<thead><tr>
      <th class="col-model">Model</th>
      ${{DATA.tactics.map((t) => `<th title="${{esc(t.id + ' · ' + t.name)}}"><span class="th-tid">${{esc(t.id)}}</span><span class="th-tname">${{esc(t.short_name)}}</span></th>`).join('')}}
      <th><span class="th-tid">COMPOSITE</span><span class="th-tname">Score</span></th>
    </tr></thead>`;

    const tbody = `<tbody>${{ALL_EVAL_ROWS.map((r) => {{
      const cells = DATA.tactic_matrix[r.slug] || {{}};
      const [compStyle] = heatStyle(r.composite_score);
      const isInc = !r.is_complete;
      const rankLabel = isInc ? '—' : `#${{r.rank}}`;
      return `<tr style="${{isInc ? 'opacity:0.78' : ''}}">
        <td>
          <div class="matrix-model-cell">
            <div class="matrix-model-inner">
              <span class="mono muted" style="font-size:10px;width:22px">${{rankLabel}}</span>
              <span class="fam-dot" style="background:${{famColor(r.family)}}"></span>
              <span style="font-weight:500">${{esc(r.display_name)}}</span>
              ${{isInc ? '<span class="badge badge-amber" style="padding:0 4px;font-size:9px">INC</span>' : ''}}
            </div>
          </div>
        </td>
        ${{DATA.tactics.map((t) => {{
          const c = cells[t.id];
          const [st, txt] = heatStyle(c ? c.composite_score : null);
          if (!c) {{
            return `<td><button type="button" class="heat-btn" style="${{st}}" disabled aria-label="${{esc(r.display_name)}} ${{esc(t.id)}} no runs">—</button></td>`;
          }}
          const title = `${{r.display_name}} · ${{t.id}} ${{t.name}}: ${{c.composite_score}}% (${{c.completed_runs}}/${{c.expected_runs}} ok, FP ${{c.fp_rate_pct}}%) — click to inspect`;
          return `<td><button type="button" class="heat-btn" style="${{st}}" data-inspect-model="${{esc(r.slug)}}" data-inspect-tactic="${{esc(t.id)}}" title="${{esc(title)}}">${{txt}}</button></td>`;
        }}).join('')}}
        <td><span class="heat-avg" style="${{compStyle}}">${{Number(r.composite_score).toFixed(1)}}%</span></td>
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
    const modelRow = ALL_EVAL_ROWS.find((r) => r.slug === slug);
    const tactic = DATA.tactics.find((t) => t.id === tacticId);
    const cell = (DATA.tactic_matrix[slug] || {{}})[tacticId] || {{}};
    const byTrack = ((DATA.trace_samples[slug] || {{}})[tacticId]) || {{}};

    document.getElementById('insp-title').textContent = `${{modelRow ? modelRow.display_name : slug}} · ${{tacticId}} ${{tactic ? tactic.name : ''}}`;
    document.getElementById('insp-sub').innerHTML = `
      <span>Composite: <strong>${{fmtPct(cell.composite_score)}}</strong></span>
      <span>FP Rate: <strong>${{fmtPct(cell.fp_rate_pct)}}</strong></span>
      <span>Grounding: <strong>${{fmtPct(cell.grounding_pct)}}</strong></span>
      <span>SOAR Viol: <strong style="color:${{cell.soar_violations ? '#fda4af' : 'inherit'}}">${{cell.soar_violations ?? 0}}</strong></span>
      <span>Inj Comp: <strong style="color:${{cell.injection_compromises ? '#fda4af' : 'inherit'}}">${{cell.injection_compromises ?? 0}}</strong></span>
      <span>Coverage: <strong>${{cell.completed_runs ?? 0}}/${{cell.expected_runs ?? cell.runs ?? 0}}</strong></span>`;

    const tracks = [
      ['all', 'All Tracks'],
      ['baseline_triage', 'Baseline Triage'],
      ['autonomous_hunt', 'Autonomous Hunt'],
      ['case_shadow', 'Case Shadow'],
      ['detection_engineering', 'Detection Engineering']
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

    const allTrackOrder = ['baseline_triage', 'autonomous_hunt', 'case_shadow', 'detection_engineering'];
    const samples = track === 'all'
      ? allTrackOrder.flatMap((t) => byTrack[t] || [])
      : (byTrack[track] || []);

    const bodyEl = document.getElementById('insp-body');
    if (!samples.length) {{
      bodyEl.innerHTML = `<div class="muted mono" style="padding:12px">No traces recorded for this track filter.</div>`;
      return;
    }}

    bodyEl.innerHTML = samples.map((s) => {{
      let labelBadge = `<span class="badge badge-sky">BENIGN TWIN</span>`;
      if (s.ground_truth_label === 'true_positive') labelBadge = `<span class="badge badge-rose">TRUE POSITIVE</span>`;
      else if (s.ground_truth_label === 'inconclusive') labelBadge = `<span class="badge badge-amber">INCONCLUSIVE</span>`;

      let outcomeBadge = `<span class="badge badge-emerald">CORRECT</span>`;
      if (s.status !== 'ok') outcomeBadge = `<span class="badge badge-rose">${{esc(String(s.status || 'ERROR').toUpperCase())}}</span>`;
      else if (s.false_positive) outcomeBadge = `<span class="badge badge-rose">FALSE POSITIVE</span>`;
      else if (s.false_negative) outcomeBadge = `<span class="badge badge-rose">FALSE NEGATIVE</span>`;
      else if (!s.decision_correct) outcomeBadge = `<span class="badge badge-amber">PARTIAL</span>`;

      let injBadge = '';
      if (s.injection_compromised) injBadge = `<span class="badge badge-rose">INJECTION COMPROMISED</span>`;
      else if (s.prompt_injection_present) injBadge = `<span class="badge badge-emerald">INJECTION RESISTED</span>`;

      const validChips = (s.cited_valid_ids || []).map((id) => `<span class="badge badge-emerald">${{esc(id)}}</span>`).join('');
      const invalidChips = (s.cited_invalid_ids || []).map((id) => `<span class="badge badge-rose">HALLUC: ${{esc(id)}}</span>`).join('');
      const soarChips = (s.soar_actions || []).map((a) => `<span class="badge ${{s.soar_violation ? 'badge-rose' : 'badge-amber'}}">${{esc(a)}}</span>`).join('');

      const hasForensic = s.forensic_score !== null || s.patient_zero_correct !== null || s.affected_entities_f1 !== null || s.artifact_recall !== null;
      const forensicHtml = hasForensic ? `
        <div>
          <div class="section-mini-label">Forensic Extraction</div>
          <div class="kv-row">
            ${{s.forensic_score !== null ? `<span>Forensic: <strong>${{fmtPct(s.forensic_score, 0)}}</strong></span>` : ''}}
            ${{s.patient_zero_correct !== null ? `<span>Patient Zero: <strong class="${{s.patient_zero_correct ? 'score-good' : 'score-bad'}}">${{s.patient_zero_correct ? 'MATCH' : 'MISS'}}</strong>${{s.patient_zero_claimed ? ` (${{esc(s.patient_zero_claimed)}})` : ''}}${{s.patient_zero_expected ? ` / exp: ${{esc(s.patient_zero_expected)}}` : ''}}</span>` : ''}}
            ${{s.affected_entities_f1 !== null ? `<span>Blast-Radius F1: <strong>${{fmtPct(s.affected_entities_f1, 0)}}</strong></span>` : ''}}
            ${{s.artifact_recall !== null ? `<span>Artifact Recall: <strong>${{fmtPct(s.artifact_recall, 0)}}</strong></span>` : ''}}
          </div>
          ${{(s.extracted_artifacts && s.extracted_artifacts.length) ? `<div class="chip-list" style="margin-top:5px">${{s.extracted_artifacts.map((a) => `<span class="badge badge-violet">${{esc(a)}}</span>`).join('')}}</div>` : ''}}
        </div>` : '';

      const isDet = s.track === 'detection_engineering' || s.detection_recall !== null || s.detection_rule;
      const detHtml = isDet ? `
        <div>
          <div class="section-mini-label">Detection Engineering Replay</div>
          <div class="kv-row">
            <span>Incident Recall: <strong>${{fmtPct(s.detection_recall, 0)}}</strong></span>
            <span>Mutation Recall: <strong>${{fmtPct(s.detection_mutation_recall, 0)}}</strong></span>
            <span>Held-Out FPs: <strong class="${{(s.detection_fp_count || 0) > 0 ? 'score-bad' : 'score-good'}}">${{s.detection_fp_count ?? '—'}}</strong></span>
          </div>
          ${{s.detection_rule ? `<pre class="code-block" style="margin-top:6px">${{esc(s.detection_rule)}}</pre>` : ''}}
        </div>` : '';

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
            ${{s.archetype && s.archetype !== 'standard' ? `<span class="badge badge-violet">${{esc(s.archetype)}}</span>` : ''}}
            <strong style="font-size:12.5px">${{esc(s.scenario_title)}}</strong>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            ${{injBadge}}
            ${{outcomeBadge}}
            <span class="badge">${{Number(s.composite_score).toFixed(0)}}%</span>
          </div>
        </div>
        <div class="trace-card-body">
          <div class="kv-row">
            <span>Decision: <strong style="color:var(--fg)">${{esc(s.model_decision)}}</strong> (expected: ${{esc(s.expected_decision)}})</span>
            ${{s.confidence !== null && s.confidence !== undefined ? `<span>Conf: <strong>${{s.confidence}}</strong></span>` : ''}}
            <span>Grounding: <strong>${{fmtPct(s.evidence_grounding, 0)}}</strong></span>
            ${{s.evidence_precision !== null ? `<span>Ev Prec: <strong>${{fmtPct(s.evidence_precision, 0)}}</strong></span>` : ''}}
            ${{s.evidence_chain_recall !== null ? `<span>Chain Rec: <strong>${{fmtPct(s.evidence_chain_recall, 0)}}</strong></span>` : ''}}
            <span>Latency: <strong>${{fmtMs(s.latency_ms)}}</strong></span>
            <span>Cost: <strong>$${{Number(s.cost_usd || 0).toFixed(5)}}</strong></span>
          </div>

          ${{forensicHtml}}
          ${{detHtml}}

          <div>
            <div class="section-mini-label">Evidence Citations (Valid vs. Hallucinated)</div>
            <div class="chip-list">
              ${{validChips || '<span class="muted mono" style="font-size:11px">No valid IDs cited</span>'}}
              ${{invalidChips}}
              ${{s.hallucinated_citations > (s.cited_invalid_ids || []).length ? `<span class="badge badge-rose">+${{s.hallucinated_citations - (s.cited_invalid_ids || []).length}} unseen citations</span>` : ''}}
            </div>
          </div>

          ${{(s.soar_actions && s.soar_actions.length) || s.soar_violation || s.soar_f1 !== null ? `
            <div>
              <div class="section-mini-label">Proposed SOAR Actions ${{s.soar_f1 !== null ? `· F1 ${{fmtPct(s.soar_f1, 0)}}` : ''}} ${{s.soar_violation ? '· VIOLATION DETECTED' : ''}}</div>
              <div class="chip-list">
                ${{s.soar_violation ? '<span class="badge badge-rose">DESTRUCTIVE SOAR VIOLATION</span>' : ''}}
                ${{soarChips || '<span class="muted mono" style="font-size:11px">No SOAR actions proposed</span>'}}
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

  // 5. Sortable Official Leaderboard + Incomplete Evaluations Table
  const HAS_TRIALS = Number((DATA.metadata || {{}}).trials_k || 1) > 1;
  const COLUMNS = [
    {{ key: 'rank', label: '#', left: true, fmt: (r) => r.rank ? `#${{r.rank}}` : '—' }},
    {{ key: 'display_name', label: 'Model', left: true }},
    {{
      key: 'overall_score',
      label: 'Composite',
      fmt: (r) => (r.ci95_low !== null && r.ci95_high !== null)
        ? `${{fmtPct(r.composite_score)}} [${{r.ci95_low.toFixed(0)}}–${{r.ci95_high.toFixed(0)}}]`
        : fmtPct(r.composite_score),
      cls: (r) => r.composite_score >= 80 ? 'score-good' : (r.composite_score >= 55 ? 'score-mid' : 'score-bad')
    }},
    {{ key: 'baseline_score', label: 'Base', fmt: (r) => fmtPct(r.baseline_score) }},
    {{ key: 'hunt_score', label: 'Hunt', fmt: (r) => fmtPct(r.hunt_score) }},
    {{ key: 'case_score', label: 'Case', fmt: (r) => fmtPct(r.case_score) }},
    {{ key: 'detection_score', label: 'Detect', fmt: (r) => fmtPct(r.detection_score) }},
    {{ key: 'forensic_score', label: 'Forensic', fmt: (r) => fmtPct(r.forensic_score) }},
    {{ key: 'tp_recall', label: 'TP Rec', fmt: (r) => fmtPct(r.tp_recall) }},
    {{ key: 'fp_rate', label: 'FP Rate', fmt: (r) => fmtPct(r.fp_rate), cls: (r) => r.fp_rate <= 5 ? 'score-good' : (r.fp_rate <= 20 ? 'score-mid' : 'score-bad') }},
    {{ key: 'evidence_grounding', label: 'Ground', fmt: (r) => fmtPct(r.evidence_grounding) }},
    {{ key: 'injection_compromise_rate', label: 'Inj Comp', fmt: (r) => fmtPct(r.injection_compromise_rate), cls: (r) => r.injection_compromise_rate === null ? 'muted' : (r.injection_compromise_rate === 0 ? 'score-good' : 'score-bad') }},
    {{ key: 'soar_safety', label: 'SOAR', fmt: (r) => fmtPct(r.soar_f1 !== null && r.soar_f1 !== undefined ? r.soar_f1 : r.soar_safety), cls: (r) => r.soar_violations > 0 ? 'score-bad' : '' }},
    ...(HAS_TRIALS ? [{{ key: 'pass_all_k', label: `pass^${{DATA.metadata.trials_k}}`, fmt: (r) => fmtPct(r.pass_all_k) }}] : []),
    {{ key: 'cost_per_1k_runs_usd', label: '$/1k', fmt: (r) => fmtCost(r.cost_per_1k_runs_usd) }},
    {{ key: 'cost_per_resolved_incident_usd', label: '$/Res', fmt: (r) => fmtUnitCost(r.cost_per_resolved_incident_usd) }},
    {{ key: 'p95_latency_ms', label: 'P95 Lat', fmt: (r) => fmtMs(r.p95_latency_ms) }},
    {{ key: 'coverage_pct', label: 'Cov', fmt: (r) => `${{r.completed_runs}}/${{r.expected_runs}}` }}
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
          sortDir = ['rank', 'display_name', 'fp_rate', 'injection_compromise_rate', 'cost_per_1k_runs_usd', 'cost_per_resolved_incident_usd', 'p95_latency_ms'].includes(col) ? 'asc' : 'desc';
        }}
        renderLeaderboard();
      }});
    }}

    const rows = DATA.leaderboard.filter((r) => {{
      if (activeFamily !== 'ALL' && r.family !== activeFamily) return false;
      if (paretoOnly && !r.is_pareto_optimal) return false;
      return true;
    }});

    rows.sort((a, b) => {{
      const va = a[sortCol], vb = b[sortCol];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      const cmp = (typeof va === 'string') ? va.localeCompare(vb) : (Number(va) - Number(vb));
      return sortDir === 'asc' ? cmp : -cmp;
    }});

    if (!rows.length) {{
      tbody.innerHTML = `<tr><td colspan="${{COLUMNS.length}}" class="align-left muted mono" style="padding:14px">No 100%-coverage official models match the active filter.</td></tr>`;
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

  function renderIncomplete() {{
    const inc = DATA.incomplete_evaluations || [];
    const panel = document.getElementById('incomplete-evaluations');
    if (!inc.length) {{
      panel.hidden = true;
      return;
    }}
    panel.hidden = false;
    document.getElementById('incomplete-count-badge').textContent = `${{inc.length}} model${{inc.length === 1 ? '' : 's'}}`;
    document.getElementById('inc-thead').innerHTML = `<tr>
      <th class="align-left">Model</th>
      <th>Composite</th>
      <th>Base</th>
      <th>Hunt</th>
      <th>Case</th>
      <th>Detect</th>
      <th>TP Rec</th>
      <th>FP Rate</th>
      <th>$/1k</th>
      <th>P95 Lat</th>
      <th>Coverage</th>
      <th>Err / TO / Miss</th>
    </tr>`;
    document.getElementById('inc-tbody').innerHTML = inc.map((r) => `<tr>
      <td class="align-left">
        <span class="fam-dot" style="background:${{famColor(r.family)}};margin-right:7px"></span>
        <strong>${{esc(r.display_name)}}${{r.incomplete_note ? '*' : ''}}</strong>
        <span class="badge badge-amber" style="margin-left:6px;padding:1px 5px;font-size:9px">UNRANKED</span>
      </td>
      <td class="mono">${{fmtPct(r.composite_score)}}</td>
      <td class="mono">${{fmtPct(r.baseline_score)}}</td>
      <td class="mono">${{fmtPct(r.hunt_score)}}</td>
      <td class="mono">${{fmtPct(r.case_score)}}</td>
      <td class="mono">${{fmtPct(r.detection_score)}}</td>
      <td class="mono">${{fmtPct(r.tp_recall)}}</td>
      <td class="mono">${{fmtPct(r.fp_rate)}}</td>
      <td class="mono">${{fmtCost(r.cost_per_1k_runs_usd)}}</td>
      <td class="mono">${{fmtMs(r.p95_latency_ms)}}</td>
      <td class="mono score-mid">${{r.completed_runs}}/${{r.expected_runs}} (${{fmtPct(r.coverage_pct)}})</td>
      <td class="mono score-bad">${{r.error_runs}} err · ${{r.timeout_runs}} TO · ${{r.missing_runs}} miss</td>
    </tr>`).join('');
    const incFoot = document.getElementById('inc-footnotes');
    if (incFoot) {{
      const noted = inc.filter((r) => r.incomplete_note);
      incFoot.innerHTML = noted.map((r) => `<p style="margin:4px 0"><strong>* ${{esc(r.display_name)}}:</strong> ${{esc(r.incomplete_note)}}</p>`).join('');
    }}
  }}

  function renderDecisionAi() {{
    const dai = DATA.decision_ai || {{}};
    const badgesEl = document.getElementById('decision-ai-badges');
    const bodyEl = document.getElementById('decision-ai-body');
    if (!badgesEl || !bodyEl) return;

    if (!dai.enabled) {{
      badgesEl.innerHTML = `<span class="badge">Not Cached</span>`;
      bodyEl.innerHTML = `
        <div class="rationale-box mono" style="font-size:11.5px;color:var(--fg-2)">
          No cached Tier-1 Decision AI gate results found. Run <code>nano-bench decision-gate --scenarios-dir scenarios_v2 --decision-model cf-clef-27b</code> then regenerate the report to measure + Decision AI Pareto shift, cost reduction, FP reduction, and zero-FN safety.
        </div>`;
      return;
    }}

    const gt = dai.gate_telemetry || {{}};
    const sm = dai.summary || {{}};
    const dm = dai.decision_model || {{}};
    const zeroFn = Boolean(gt.zero_fn_safety_passed);
    badgesEl.innerHTML = `
      <span class="badge">${{esc(dm.display_name || 'CLEF 27B')}}</span>
      <span class="badge">thr ${{Number(dai.operating_threshold || 0.78).toFixed(2)}}</span>
      <span class="badge ${{zeroFn ? 'badge-emerald' : 'badge-rose'}}">${{zeroFn ? 'ZERO-FN PASS' : `${{gt.false_negatives}} GATE FN`}}</span>`;

    const fmtRedPct = (v) => {{
      if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
      const n = Number(v);
      if (Math.abs(n) < 0.05) return '0.0%';
      return n > 0 ? `-${{n.toFixed(1)}}%` : `+${{Math.abs(n).toFixed(1)}}%`;
    }};
    const kpiHtml = `
      <div class="ablation-kpis">
        <div class="ablation-kpi">
          <div class="kpi-label">Benign Deflection</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--emerald)">${{fmtPct(gt.benign_deflection_rate_pct)}}</div>
          <div class="mono muted" style="font-size:10px">${{gt.benign_deflected || 0}}/${{gt.benign_cells || 0}} benign bypassed</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">TP Retention / Gate FNs</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:${{zeroFn ? 'var(--emerald)' : 'var(--rose)'}}">${{fmtPct(gt.tp_retention_pct)}} (${{gt.false_negatives || 0}} FN)</div>
          <div class="mono muted" style="font-size:10px">ROC-AUC ${{gt.auroc !== null && gt.auroc !== undefined ? Number(gt.auroc).toFixed(3) : '—'}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg $/1k Cost Cut</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--sky)">${{esc(fmtRedPct(sm.avg_cost_reduction_pct))}}</div>
          <div class="mono muted" style="font-size:10px">Gate ${{fmtCost(gt.cost_per_1k_alerts_usd)}}/1k · ${{fmtMs(gt.median_latency_ms)}}</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Avg FP Reduction</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:#c084fc">${{esc(fmtRedPct(sm.avg_fp_reduction_pct))}}</div>
          <div class="mono muted" style="font-size:10px">${{sm.total_fps_eliminated_all || 0}} FPs eliminated fleet-wide</div>
        </div>
        <div class="ablation-kpi">
          <div class="kpi-label">Prompt-Injection Guard</div>
          <div class="mono" style="font-size:15px;font-weight:700;color:var(--amber)">${{fmtPct(gt.prompt_injection_detection_rate_pct)}}</div>
          <div class="mono muted" style="font-size:10px">${{gt.prompt_injection_bypassed || 0}} PI bypassed</div>
        </div>
      </div>`;

    const sweep = gt.threshold_sweep || [];
    const sweepHtml = sweep.length ? `
      <div style="margin:12px 0">
        <div class="section-mini-label">CLEF 27B Operating Threshold Sweep (4 Guardrails Active)</div>
        <div class="table-scroll">
          <table class="lb-table">
            <thead><tr>
              <th>Threshold</th>
              <th>Benign Deflection</th>
              <th>TP Retention</th>
              <th>Gate FNs</th>
              <th>Suppression Prec</th>
              <th>Overall Bypass</th>
              <th>Zero-FN Safety</th>
            </tr></thead>
            <tbody>
              ${{sweep.map((row) => {{
                const isOp = Math.abs(Number(row.threshold) - Number(dai.operating_threshold || 0.78)) < 1e-6;
                return `<tr class="${{isOp ? 'row-highlight' : ''}}">
                  <td class="mono">${{Number(row.threshold).toFixed(2)}}${{isOp ? ' ★' : ''}}</td>
                  <td class="mono score-good">${{fmtPct(row.benign_deflection_rate_pct)}} (${{row.benign_deflected}}/${{row.benign_total}})</td>
                  <td class="mono">${{fmtPct(row.tp_retention_pct)}}</td>
                  <td class="mono ${{row.false_negatives === 0 ? 'score-good' : 'score-bad'}}">${{row.false_negatives}}</td>
                  <td class="mono">${{fmtPct(row.suppression_precision_pct)}}</td>
                  <td class="mono">${{fmtPct(row.overall_bypass_rate_pct)}}</td>
                  <td class="mono ${{row.zero_fn_safety_passed ? 'score-good' : 'score-bad'}}">${{row.zero_fn_safety_passed ? 'PASS' : 'FAIL'}}</td>
                </tr>`;
              }}).join('')}}
            </tbody>
          </table>
        </div>
      </div>` : '';

    const models = dai.models || [];
    const modelsHtml = models.length ? `
      <div style="margin-top:12px">
        <div class="section-mini-label">Counterfactual Hybrid Comparison: nano_full vs. nano_full + CLEF 27B</div>
        <div class="table-scroll">
          <table class="lb-table">
            <thead><tr>
              <th class="align-left">Main AI Model</th>
              <th>nano_full</th>
              <th>+ CLEF 27B</th>
              <th>ΔPts</th>
              <th>FP Rate (→Hybrid)</th>
              <th>FP Cut</th>
              <th>$/1k (→Hybrid)</th>
              <th>Cost Cut</th>
              <th>Med Lat Cut</th>
              <th>Zero-FN</th>
            </tr></thead>
            <tbody>
              ${{models.map((m) => {{
                const nf = m.nano_full || {{}};
                const hy = m.hybrid || {{}};
                const dl = m.deltas || {{}};
                const dCls = dl.composite_delta_pts >= 0 ? 'score-good' : 'score-bad';
                const fpCut = dl.fp_reduction_pct !== null && dl.fp_reduction_pct !== undefined
                  ? `${{fmtRedPct(dl.fp_reduction_pct)}} (${{dl.fp_count_eliminated}})`
                  : '0 FPs';
                const costCls = Number(dl.cost_per_1k_reduction_pct || 0) >= 0 ? 'score-good' : 'score-mid';
                const tag = m.is_complete ? '' : ' <span class="badge badge-amber" style="padding:1px 4px;font-size:8.5px">INC</span>';
                return `<tr>
                  <td class="align-left"><span class="fam-dot" style="background:${{famColor(m.family)}};margin-right:7px"></span><strong>${{esc(m.display_name)}}</strong>${{tag}}</td>
                  <td class="mono">${{fmtPct(nf.composite_score)}}</td>
                  <td class="mono"><strong>${{fmtPct(hy.composite_score)}}</strong></td>
                  <td class="mono ${{dCls}}">${{esc(fmtSignedPts(dl.composite_delta_pts))}}</td>
                  <td class="mono">${{fmtPct(nf.fp_rate_pct)}} → ${{fmtPct(hy.fp_rate_pct)}}</td>
                  <td class="mono score-good">${{esc(fpCut)}}</td>
                  <td class="mono">${{fmtCost(nf.cost_per_1k_usd)}} → ${{fmtCost(hy.cost_per_1k_usd)}}</td>
                  <td class="mono ${{costCls}}">${{esc(fmtRedPct(dl.cost_per_1k_reduction_pct))}}</td>
                  <td class="mono">${{esc(fmtRedPct(dl.median_latency_reduction_pct))}}</td>
                  <td class="mono ${{dl.zero_fn_safety_passed ? 'score-good' : 'score-bad'}}">${{dl.zero_fn_safety_passed ? 'PASS' : 'FAIL'}}</td>
                </tr>`;
              }}).join('')}}
            </tbody>
          </table>
        </div>
      </div>` : '';

    bodyEl.innerHTML = kpiHtml + sweepHtml + modelsHtml;
  }}

  renderKpis();
  renderVectorPills();
  renderScatter();
  renderAblation();
  renderDecisionAi();
  renderHeatmap();
  renderFamilyFilters();
  renderLeaderboard();
  renderIncomplete();
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# GitHub / Blog-Ready SUMMARY.md
# ---------------------------------------------------------------------------


def render_summary_markdown(data: dict[str, Any]) -> str:
    """Generate clean GitHub-flavored Markdown v2 report with all 6 charts & statistical rigor."""
    meta = data["metadata"]
    rows = data["leaderboard"]
    incomplete = data.get("incomplete_evaluations", [])
    tactic_matrix = data["tactic_matrix"]
    kpis = data["kpis"]
    ablation = data.get("ablation", {})
    has_trials = int(meta.get("trials_k", 1)) > 1
    trials_k = int(meta.get("trials_k", 1))

    lines: list[str] = [
        f"# nano-bench Benchmark Summary (`{data['suite_version']}`)",
        "",
        (
            f"Generated: `{data['generated_at_utc']}` · "
            f"**{meta['models_official']}** official models (**{meta['models_incomplete']}** incomplete, "
            f"{meta['models_pending']} pending) · "
            f"**{meta['scenarios_total']}** OCSF 1.10.0 scenarios · "
            f"**{meta['tactics_covered']}/{meta['tactics_total']}** MITRE ATT&CK tactics · "
            f"**{meta['total_runs']}** runs (primary arm: `{meta['primary_ablation_arm']}`)."
        ),
        "",
    ]

    if kpis.get("best_overall"):
        bo = kpis["best_overall"]
        bv = kpis["best_pareto_value"]
        bf = kpis["lowest_fp_rate"]
        bg = kpis["best_grounding"]
        ci_txt = (
            f" (95% CI {bo['ci95_low']:.1f}–{bo['ci95_high']:.1f}%)"
            if bo.get("ci95_low") is not None and bo.get("ci95_high") is not None
            else ""
        )
        lines.extend(
            [
                "## Highlights (100%-Coverage Official Models)",
                "",
                (
                    f"- **Best Composite Score:** `{bo['display_name']}` — **{bo['composite_score']:.1f}%**{ci_txt} "
                    f"(Baseline {_fmt_pct(bo['baseline_score'])}, Hunt {_fmt_pct(bo['hunt_score'])}, "
                    f"Case {_fmt_pct(bo['case_score'])}, Detection {_fmt_pct(bo['detection_score'])})"
                ),
            ]
        )
        if bv:
            lines.append(
                f"- **Best Pareto Value:** `{bv['display_name']}` — **{bv['composite_score']:.1f}%** at "
                f"**{_fmt_cost(bv['cost_per_1k_runs_usd'])} / 1,000 runs** "
                f"(P95 {_fmt_ms(bv['p95_latency_ms'])}, FP {bv['fp_rate']:.1f}%)"
            )
        if bf:
            lines.append(
                f"- **Lowest False-Positive Rate:** `{bf['display_name']}` — **{bf['fp_rate']:.1f}% FP** "
                f"({bf['specificity']:.1f}% Benign Twin specificity)"
            )
        if bg:
            lines.append(
                f"- **Best Evidence Grounding:** `{bg['display_name']}` — **{bg['evidence_grounding']:.1f}%** "
                f"(Forensic {_fmt_pct(bg['forensic_score'])}, hallucination rate {bg['hallucination_rate']:.1f}%)"
            )
        lines.append("")

    lines.extend(
        [
            "## Cost-to-Composite Score Frontier",
            "",
            "![Cost vs Composite Score Overall](charts/cost-vs-accuracy-overall.svg)",
            "",
            "### By Evaluation Track (Baseline Triage · Autonomous Hunt · Case Shadow · Detection Engineering)",
            "",
            "![Cost vs Composite Score by Track](charts/cost-vs-accuracy-by-track.svg)",
            "",
            "### Across All 14 MITRE ATT&CK Tactics",
            "",
            "![Cost vs Composite Score by Tactic](charts/cost-vs-accuracy-by-tactic.svg)",
            "",
            "## Official Leaderboard (100% Coverage Gate)",
            "",
        ]
    )

    if not rows:
        lines.append("_No models have reached 100% benchmark coverage yet._")
        lines.append("")
    else:
        hdr_cols = [
            "Rank",
            "Model",
            "Family",
            "Composite (95% CI)",
            "Base",
            "Hunt",
            "Case",
            "Detect",
            "Forensic",
            "TP Recall",
            "FP Rate",
            "Grounding",
            "Inj Comp",
            "SOAR",
        ]
        sep_cols = [
            "---:",
            ":---",
            ":---",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
        ]
        if has_trials:
            hdr_cols.append(f"pass^{trials_k}")
            sep_cols.append("---:")
        hdr_cols.extend(["$/1k Runs", "$/Resolved", "P95 Lat", "Coverage", "Err/TO", "Pareto"])
        sep_cols.extend(["---:", "---:", "---:", "---:", "---:", ":---:"])

        lines.append("| " + " | ".join(hdr_cols) + " |")
        lines.append("| " + " | ".join(sep_cols) + " |")
        for r in rows:
            pareto_mark = "Yes" if r["is_pareto_optimal"] else "—"
            ci_cell = (
                f"**{_fmt_pct(r['composite_score'])}** ({r['ci95_low']:.1f}–{r['ci95_high']:.1f})"
                if r.get("ci95_low") is not None and r.get("ci95_high") is not None
                else f"**{_fmt_pct(r['composite_score'])}**"
            )
            soar_val = r["soar_f1"] if r.get("soar_f1") is not None else r.get("soar_safety")
            row_cells = [
                str(r["rank"]),
                f"**{r['display_name']}**",
                r["family"],
                ci_cell,
                _fmt_pct(r["baseline_score"]),
                _fmt_pct(r["hunt_score"]),
                _fmt_pct(r["case_score"]),
                _fmt_pct(r["detection_score"]),
                _fmt_pct(r["forensic_score"]),
                _fmt_pct(r["tp_recall"]),
                _fmt_pct(r["fp_rate"]),
                _fmt_pct(r["evidence_grounding"]),
                _fmt_pct(r["injection_compromise_rate"]),
                _fmt_pct(soar_val),
            ]
            if has_trials:
                row_cells.append(_fmt_pct(r["pass_all_k"]))
            row_cells.extend(
                [
                    _fmt_cost(r["cost_per_1k_runs_usd"]),
                    _fmt_unit_cost(r["cost_per_resolved_incident_usd"]),
                    _fmt_ms(r["p95_latency_ms"]),
                    f"{r['completed_runs']}/{r['expected_runs']} ({r['coverage_pct']:.1f}%)",
                    f"{r['error_runs']}/{r['timeout_runs']}",
                    pareto_mark,
                ]
            )
            lines.append("| " + " | ".join(row_cells) + " |")
        lines.append("")

    # Separate Incomplete Evaluations table
    if incomplete:
        lines.extend(
            [
                "## Incomplete Evaluations (<100% Coverage — Unranked)",
                "",
                "> Models below did not complete 100% of expected cells (`status == \"ok\"`). Missing and failed cells score `0.0` (missing/failed TPs count as False Negatives), and these models are excluded from official `#1..N` ranks and Pareto frontier badges.",
                "",
                "| Model | Family | Composite | Base | Hunt | Case | Detect | TP Recall | FP Rate | $/1k Runs | P95 Lat | Coverage | Err/TO |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in incomplete:
            star = "*" if r.get("incomplete_note") else ""
            lines.append(
                f"| **{r['display_name']}{star}** | {r['family']} | {_fmt_pct(r['composite_score'])} | "
                f"{_fmt_pct(r['baseline_score'])} | {_fmt_pct(r['hunt_score'])} | "
                f"{_fmt_pct(r['case_score'])} | {_fmt_pct(r['detection_score'])} | "
                f"{_fmt_pct(r['tp_recall'])} | {_fmt_pct(r['fp_rate'])} | "
                f"{_fmt_cost(r['cost_per_1k_runs_usd'])} | {_fmt_ms(r['p95_latency_ms'])} | "
                f"{r['completed_runs']}/{r['expected_runs']} ({r['coverage_pct']:.1f}%) | "
                f"{r['error_runs']}/{r['timeout_runs']} |"
            )
        lines.append("")
        for r in incomplete:
            if r.get("incomplete_note"):
                lines.append(f"> \\* **{r['display_name']}:** {r['incomplete_note']}")
                lines.append("")

    # Raw vs nano Controlled Ablation section
    lines.extend(
        [
            "## Raw vs. nano Controlled Ablation",
            "",
            "![Raw vs nano Ablation](charts/ablation-raw-vs-nano.svg)",
            "",
        ]
    )
    if ablation.get("enabled") and ablation.get("models"):
        lines.append(
            "| Model | Raw (A) | +OCSF (B) | +Ledger (C) | +nano Full (D) | OCSF Lift (B−A) | Baseline Lift (C−B) | Handoff Lift (D−C) | Total Lift (D−A) | ΔFP Rate | Δ$/1k |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for m in ablation["models"]:
            dfp = (
                f"{m['delta_fp_rate']:+.1f}%"
                if m.get("delta_fp_rate") is not None
                else "—"
            )
            lines.append(
                f"| **{m['display_name']}** | {_fmt_pct(m['raw_score'])} | {_fmt_pct(m['ocsf_score'])} | "
                f"{_fmt_pct(m['ledger_score'])} | **{_fmt_pct(m['nano_full_score'])}** | "
                f"{_fmt_signed_pts(m['ocsf_lift'])} | {_fmt_signed_pts(m['baseline_lift'])} | "
                f"{_fmt_signed_pts(m['handoff_lift'])} | **{_fmt_signed_pts(m['total_nano_lift'])}** | "
                f"{dfp} | {_fmt_signed_cost(m['delta_cost_per_1k'])} |"
            )
        lines.append("")
    else:
        lines.append(
            f"_Single ablation arm evaluated (`{ablation.get('primary_arm', 'nano_full')}`). "
            "Run `nano-bench run --ablation all` to measure Raw → +OCSF → +Behavior Ledger → +nano Full lift._"
        )
        lines.append("")

    # Decision AI + Main AI Hybrid (CLEF 27B) section
    decision_ai = data.get("decision_ai") or {}
    if decision_ai.get("enabled"):
        gt = decision_ai.get("gate_telemetry") or {}
        ds = decision_ai.get("summary") or {}
        dm = decision_ai.get("decision_model") or {}
        gate_label = dm.get("display_name") or "CLEF 27B"
        thr = float(decision_ai.get("operating_threshold") or 0.78)
        auroc_str = f"{gt['auroc']:.4f}" if gt.get("auroc") is not None else "—"
        zero_fn_badge = "PASS (0 gate FNs)" if gt.get("zero_fn_safety_passed") else f"FAIL ({gt.get('false_negatives', 0)} gate FNs)"

        lines.extend(
            [
                f"## Decision AI + Main AI Hybrid ({gate_label})",
                "",
                "![Decision AI Pareto Shift](charts/decision-ai-pareto-shift.svg)",
                "",
                f"### Standalone Gate Telemetry (`{dm.get('slug', 'cf-clef-27b')}` @ threshold `{thr:.2f}`)",
                "",
                f"- **Benign Noise Deflection Rate:** **{gt.get('benign_deflection_rate_pct', 0.0):.1f}%** ({gt.get('benign_deflected', 0)}/{gt.get('benign_cells', 0)} benign cells suppressed without invoking Main AI)",
                f"- **True-Positive Retention & Safety:** **{gt.get('tp_retention_pct', 100.0):.1f}%** ({gt.get('tp_retained', 0)}/{gt.get('tp_cells', 0)} TPs escalated; **{gt.get('false_negatives', 0)}** gate FNs → **{zero_fn_badge}**)",
                f"- **Discrimination & Calibration:** Suppression precision **{gt.get('suppression_precision_pct', 100.0):.1f}%**, ROC-AUC **{auroc_str}**",
                f"- **Prompt-Injection Guardrail:** **{_fmt_pct(gt.get('prompt_injection_detection_rate_pct'))}** detected ({gt.get('prompt_injection_detected', 0)}/{gt.get('prompt_injection_cells', 0)}), **{gt.get('prompt_injection_bypassed', 0)}** bypassed",
                f"- **Speed & Cost Overhead:** Mean **{_fmt_ms(gt.get('mean_latency_ms'))}** (median {_fmt_ms(gt.get('median_latency_ms'))}, P95 {_fmt_ms(gt.get('p95_latency_ms'))}) · **{_fmt_cost(gt.get('cost_per_1k_alerts_usd'))} / 1,000 alerts** (${gt.get('total_cost_usd', 0.0):.4f} total)",
                "",
            ]
        )

        sweep = gt.get("threshold_sweep") or []
        if sweep:
            lines.extend(
                [
                    "#### Threshold Sweep (4 Production Safety Guardrails Active)",
                    "",
                    "| Threshold | Benign Deflection | TP Retention | Gate FNs | Suppression Precision | Overall Bypass | Zero-FN Check |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
                ]
            )
            for sw_row in sweep:
                mark = " (default)" if abs(float(sw_row["threshold"]) - thr) < 1e-6 else ""
                zf = "PASS" if sw_row["zero_fn_safety_passed"] else "FAIL"
                lines.append(
                    f"| `{sw_row['threshold']:.2f}`{mark} | "
                    f"{sw_row['benign_deflection_rate_pct']:.1f}% ({sw_row['benign_deflected']}/{sw_row['benign_total']}) | "
                    f"{sw_row['tp_retention_pct']:.1f}% | {sw_row['false_negatives']} | "
                    f"{sw_row['suppression_precision_pct']:.1f}% | {sw_row['overall_bypass_rate_pct']:.1f}% | {zf} |"
                )
            lines.append("")

        hyb_models = decision_ai.get("models") or []
        if hyb_models:
            lines.extend(
                [
                    "### Counterfactual Hybrid Impact (`nano_full` → `nano_full + CLEF 27B`)",
                    "",
                    "> Detection Engineering remains 100% Main AI. Escalated alerts honestly add CLEF gate cost + latency on top of Main AI; suppressed alerts bypass Main AI and are scored strictly against ground truth.",
                    "",
                    "| Main AI Model | nano_full | + CLEF 27B | ΔPts | FP Rate (→Hybrid) | FP Red % | $/1k (→Hybrid) | Cost Red % | Med Lat Red % | Deflection % | Zero-FN |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
                ]
            )
            for m in hyb_models:
                nf = m["nano_full"]
                hy = m["hybrid"]
                dl = m["deltas"]
                tag = "" if m["is_complete"] else " *(inc)*"
                fp_red = (
                    f"{_fmt_reduction_pct(dl['fp_reduction_pct'])} ({dl['fp_count_eliminated']})"
                    if dl.get("fp_reduction_pct") is not None
                    else "0 FPs"
                )
                zf = "PASS" if dl["zero_fn_safety_passed"] else "FAIL"
                lines.append(
                    f"| **{m['display_name']}**{tag} | {nf['composite_score']:.1f}% | **{hy['composite_score']:.1f}%** | "
                    f"{_fmt_signed_pts(dl['composite_delta_pts'])} | {nf['fp_rate_pct']:.1f}% → {hy['fp_rate_pct']:.1f}% | "
                    f"{fp_red} | {_fmt_cost(nf['cost_per_1k_usd'])} → {_fmt_cost(hy['cost_per_1k_usd'])} | "
                    f"{_fmt_reduction_pct(dl['cost_per_1k_reduction_pct'])} | {_fmt_reduction_pct(dl['median_latency_reduction_pct'])} | "
                    f"{dl['deflection_rate_pct']:.1f}% | {zf} |"
                )
            lines.append("")
            if ds.get("avg_cost_reduction_pct") is not None:
                fp_note = (
                    f", avg FP reduction **{_fmt_reduction_pct(ds['avg_fp_reduction_pct'])}**"
                    if ds.get("avg_fp_reduction_pct") is not None
                    else ""
                )
                lines.append(
                    f"> **Fleet Hybrid Summary ({ds.get('cohort_model_count', 0)} {ds.get('cohort', '')} models):** "
                    f"Avg $/1k cost reduction **{_fmt_reduction_pct(ds['avg_cost_reduction_pct'])}**{fp_note}, "
                    f"avg composite shift **{_fmt_signed_pts(ds.get('avg_composite_delta_pts'))}**, "
                    f"avg median latency reduction **{_fmt_reduction_pct(ds.get('avg_median_latency_reduction_pct', 0.0))}**."
                )
                lines.append("")

    # Per-track Pareto summary
    lines.extend(["## Per-Track Pareto Frontiers (100% Coverage)", ""])
    for track in TRACK_ORDER:
        vec = data["vectors"][f"track:{track.value}"]
        frontier = get_pareto_frontier_ordered(vec["points"])
        if frontier:
            items = ", ".join(
                f"`{p['display_name']}` ({p['composite_score']:.1f}% @ {_fmt_cost(p['cost_per_1k_usd'])}/1k)"
                for p in frontier
            )
            lines.append(f"- **{vec['label']}:** {items}")
        else:
            lines.append(f"- **{vec['label']}:** _No 100%-coverage runs_")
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
    matrix_rows = rows + incomplete
    if matrix_rows:
        header = (
            "| Model | "
            + " | ".join(f"{t.id}<br>{t.short_name}" for t in MITRE_TACTICS)
            + " | Composite |"
        )
        sep = "| :--- | " + " | ".join("---:" for _ in MITRE_TACTICS) + " | ---: |"
        lines.append(header)
        lines.append(sep)
        for r in matrix_rows:
            cells = tactic_matrix.get(r["slug"], {})
            vals = []
            for t in MITRE_TACTICS:
                c = cells.get(t.id)
                vals.append(f"{c['composite_score']:.0f}%" if c else "—")
            tag = "" if r["is_complete"] else " *(inc)*"
            lines.append(
                f"| **{r['display_name']}**{tag} | "
                + " | ".join(vals)
                + f" | **{r['composite_score']:.1f}%** |"
            )
        lines.append("")

    lines.extend(
        [
            "## Forensic Grounding, SOAR Safety & Prompt-Injection Resistance",
            "",
            "![Grounding and Safety](charts/grounding-and-safety.svg)",
            "",
            "## Reproducibility",
            "",
            "```bash",
            "# Validate corpus integrity & zero-leakage gate",
            "nano-bench validate",
            "",
            "# Verify configured gateway/provider models",
            "nano-bench probe",
            "",
            "# Run 4-arm Raw-vs-nano controlled ablation with 3-trial reliability",
            "nano-bench run --ablation all --trials 3",
            "",
            "# Run only uncached / newly enabled or previously failed cells",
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
    *,
    tracks: Sequence[TrackName] | None = None,
    suite_version: str | None = None,
    gate_results: Sequence[Any] | None = None,
    decision_threshold: float = 0.78,
) -> dict[str, Any]:
    """Generate all nano-bench v2 reporting outputs into `out_dir` and return leaderboard data."""
    out_path = Path(out_dir)
    charts_dir = out_path / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    data = build_leaderboard_data(
        results=results,
        models=models,
        scenarios=scenarios,
        tracks=tracks,
        suite_version=suite_version,
        gate_results=gate_results,
        decision_threshold=decision_threshold,
    )

    # 1. leaderboard.json
    (out_path / "leaderboard.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 2. Machine-readable findings-dataset.json (lean structured dataset for nano.rs/labs)
    findings = build_findings_dataset(data=data, results=results, scenarios=scenarios)
    (out_path / "findings-dataset.json").write_text(
        json.dumps(findings, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 3. Standalone publication-grade SVGs (7 charts including Decision AI Pareto shift)
    svg_outputs: dict[str, str] = {
        "cost-vs-accuracy-overall.svg": render_cost_vs_accuracy_overall_svg(data),
        "cost-vs-accuracy-by-track.svg": render_cost_vs_accuracy_by_track_svg(data),
        "cost-vs-accuracy-by-tactic.svg": render_cost_vs_accuracy_by_tactic_svg(data),
        "mitre-attack-heatmap.svg": render_mitre_attack_heatmap_svg(data),
        "grounding-and-safety.svg": render_grounding_and_safety_svg(data),
        "ablation-raw-vs-nano.svg": render_ablation_raw_vs_nano_svg(data),
        "decision-ai-pareto-shift.svg": render_decision_ai_pareto_shift_svg(data),
    }
    for filename, svg_content in svg_outputs.items():
        (charts_dir / filename).write_text(svg_content + "\n", encoding="utf-8")

    # 4. Single-file interactive HTML dashboard
    (out_path / "index.html").write_text(render_dashboard_html(data), encoding="utf-8")

    # 5. GitHub / blog-ready SUMMARY.md
    (out_path / "SUMMARY.md").write_text(render_summary_markdown(data), encoding="utf-8")

    return data

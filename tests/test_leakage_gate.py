"""Automated CI Leakage & Metadata-Shortcut Classifier Gate for nano-bench v2.

Validates two hard anti-shortcut invariants on `scenarios_v2/` (skipping cleanly until
`scenarios_v2/` is populated, while always running self-tests proving the gate has teeth):
  1. Zero ID / text / spoiler / boolean-verdict / pivot_summary leakage across every
     model-visible field (`check_scenario_leakage`).
  2. Leave-one-pair-out (LOPO) Metadata-Only Classifier Gate: a metadata-only classifier
     trained on `(max_severity_id, min_severity_id, prevalence_pct, z_score,
     initial_severity, has_suppression, timestamp_rank_in_pair, rule_name_unique_to_label)`
     MUST achieve `<= 0.65` accuracy (near chance) across all TP vs Benign pairs!
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path

import pytest

from nano_bench.scenarios.loader import check_scenario_leakage, load_scenarios
from nano_bench.schema import (
    BaselineAnomalyPacket,
    BaselineDecision,
    CaseDisposition,
    CaseHandoff,
    GroundTruthLabel,
    HuntBrief,
    Scenario,
    ScenarioGroundTruth,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_V1_DIR = REPO_ROOT / "scenarios"
SCENARIOS_V2_DIR = REPO_ROOT / "scenarios_v2"

_SEVERITY_ORDINAL: dict[str, float] = {
    "informational": 0.0,
    "info": 0.0,
    "low": 1.0,
    "medium": 2.0,
    "high": 3.0,
    "critical": 4.0,
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "max_severity_id",
    "min_severity_id",
    "prevalence_pct",
    "z_score",
    "initial_severity",
    "has_suppression",
    "timestamp_rank_in_pair",
)

ALL_FEATURE_NAMES: tuple[str, ...] = (
    *_STATIC_FEATURE_NAMES,
    "rule_name_unique_to_label",
)


def _earliest_timestamp(scenario: Scenario) -> str:
    timestamps = [
        str(ev.get("timestamp"))
        for ev in scenario.events
        if isinstance(ev.get("timestamp"), str) and ev.get("timestamp")
    ]
    if timestamps:
        return min(timestamps)
    return scenario.baseline_handoff.window_start or ""


def extract_metadata_features(
    scenarios: list[Scenario],
) -> list[tuple[Scenario, dict[str, float]]]:
    """Extract the 7 static metadata features per TP/Benign scenario (before fold-local rule feature)."""
    binary = [
        s
        for s in scenarios
        if s.ground_truth.label in (GroundTruthLabel.TRUE_POSITIVE, GroundTruthLabel.BENIGN)
    ]

    # Compute earliest timestamp rank within each pair_id (0.0=earlier, 1.0=later, 0.5=tied/unpaired)
    by_pair: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sc in binary:
        by_pair[sc.pair_id].append((sc.id, _earliest_timestamp(sc)))

    ts_rank_by_id: dict[str, float] = {}
    for members in by_pair.values():
        if len(members) < 2:
            for sid, _ in members:
                ts_rank_by_id[sid] = 0.5
            continue
        unique_ts = sorted({ts for _, ts in members})
        if len(unique_ts) == 1:
            for sid, _ in members:
                ts_rank_by_id[sid] = 0.5
        else:
            denom = float(len(unique_ts) - 1)
            for sid, ts in members:
                ts_rank_by_id[sid] = unique_ts.index(ts) / denom

    extracted: list[tuple[Scenario, dict[str, float]]] = []
    for sc in binary:
        sev_ids = [
            float(ev["severity_id"])
            for ev in sc.events
            if isinstance(ev.get("severity_id"), (int, float))
        ]
        max_sev = max(sev_ids) if sev_ids else 0.0
        min_sev = min(sev_ids) if sev_ids else 0.0
        init_sev = _SEVERITY_ORDINAL.get(sc.case_handoff.initial_severity.strip().lower(), 2.0)

        feats = {
            "max_severity_id": max_sev,
            "min_severity_id": min_sev,
            "prevalence_pct": float(sc.baseline_handoff.prevalence_pct),
            "z_score": float(sc.baseline_handoff.z_score),
            "initial_severity": init_sev,
            "has_suppression": 1.0 if sc.baseline_handoff.recent_suppressions else 0.0,
            "timestamp_rank_in_pair": ts_rank_by_id.get(sc.id, 0.5),
        }
        extracted.append((sc, feats))

    return extracted


def _rule_name_fold_feature(
    rule_name: str,
    train_pairs: list[tuple[str, int]],
) -> float:
    """Compute fold-local rule_name label-exclusivity / token log-odds without leaking test labels.

    - If the exact `rule_name` appears ONLY in TP training rows -> +2.0; ONLY Benign -> -2.0;
      appears in both -> 0.0.
    - Otherwise computes Laplace-smoothed unigram log-odds over `rule_name` tokens from training rows
      (so identical TP/Benign pair rule names yield 0.0, while label-specific wording separates!).
    """
    norm = rule_name.strip().lower()
    exact_labels = {y for r, y in train_pairs if r == norm}
    if exact_labels == {1}:
        return 2.0
    if exact_labels == {0}:
        return -2.0
    if exact_labels == {0, 1}:
        return 0.0

    pos_counts: dict[str, int] = defaultdict(int)
    neg_counts: dict[str, int] = defaultdict(int)
    pos_total = 0
    neg_total = 0
    vocab: set[str] = set()
    for r, y in train_pairs:
        toks = set(_TOKEN_RE.findall(r))
        vocab.update(toks)
        if y == 1:
            pos_total += 1
            for tok in toks:
                pos_counts[tok] += 1
        else:
            neg_total += 1
            for tok in toks:
                neg_counts[tok] += 1

    if not vocab or pos_total == 0 or neg_total == 0:
        return 0.0

    score = 0.0
    for tok in set(_TOKEN_RE.findall(norm)):
        if tok not in vocab:
            continue
        p_pos = (pos_counts[tok] + 1.0) / (pos_total + 2.0)
        p_neg = (neg_counts[tok] + 1.0) / (neg_total + 2.0)
        score += math.log(p_pos / p_neg)
    return max(-3.0, min(3.0, score))


def _fit_best_stump(
    xs: list[float],
    ys: list[int],
) -> tuple[float, int, float]:
    """Fit a 1D decision stump maximizing training accuracy. Returns `(threshold, polarity, acc)`."""
    if not xs:
        return 0.0, 1, 0.5
    unique_vals = sorted(set(xs))
    if len(unique_vals) == 1:
        thresholds = [unique_vals[0]]
    else:
        thresholds = [
            (unique_vals[i] + unique_vals[i + 1]) / 2.0 for i in range(len(unique_vals) - 1)
        ]

    best_acc = -1.0
    best_thr = thresholds[0]
    best_pol = 1
    n = float(len(xs))
    for thr in thresholds:
        for pol in (1, -1):
            correct = sum(
                1 for x, y in zip(xs, ys, strict=True) if ((1 if (x >= thr if pol == 1 else x <= thr) else 0) == y)
            )
            acc = correct / n
            if acc > best_acc:
                best_acc = acc
                best_thr = thr
                best_pol = pol
    return best_thr, best_pol, best_acc


def _predict_stump(x: float, thr: float, pol: int) -> int:
    return 1 if (x >= thr if pol == 1 else x <= thr) else 0


def _fit_l2_logreg(
    X: list[list[float]],
    y: list[int],
    *,
    lr: float = 0.15,
    l2: float = 1.0,
    epochs: int = 200,
) -> tuple[list[float], float, list[float], list[float]]:
    """Pure-Python standardized L2-regularized logistic regression (zero external ML deps)."""
    n = len(X)
    d = len(X[0]) if X else 0
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / max(n, 1)
        s = math.sqrt(var)
        stds.append(s if s > 1e-9 else 1.0)

    Z = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]
    w = [0.0] * d
    b = 0.0

    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, yi in zip(Z, y, strict=True):
            logit = b + sum(wj * xj for wj, xj in zip(w, row, strict=True))
            logit = max(-30.0, min(30.0, logit))
            prob = 1.0 / (1.0 + math.exp(-logit))
            diff = prob - yi
            grad_b += diff
            for j in range(d):
                grad_w[j] += diff * row[j]
        for j in range(d):
            w[j] -= lr * ((grad_w[j] / n) + (l2 / n) * w[j])
        b -= lr * (grad_b / n)

    return w, b, means, stds


def _predict_l2_logreg(
    row: list[float],
    w: list[float],
    b: float,
    means: list[float],
    stds: list[float],
) -> int:
    z = [(row[j] - means[j]) / stds[j] for j in range(len(w))]
    logit = b + sum(wj * zj for wj, zj in zip(w, z, strict=True))
    return 1 if logit >= 0.0 else 0


def evaluate_metadata_shortcut_accuracy(
    scenarios: list[Scenario],
) -> tuple[float, dict[str, float]]:
    """Run leave-one-pair-out (LOPO) metadata-only classification over TP vs Benign pairs.

    Returns `(max_lopo_accuracy, breakdown)` where `breakdown` includes:
      - `best_stump_lopo`
      - `logreg_lopo`
      - `per_feature:<name>` LOPO stump accuracy for each of the 8 metadata features
      - `pairs_with_unique_rule_names_frac`
    """
    rows = extract_metadata_features(scenarios)
    if len(rows) < 4:
        return 0.5, {"best_stump_lopo": 0.5, "logreg_lopo": 0.5}

    # Group indices by pair_id
    pair_groups: dict[str, list[int]] = defaultdict(list)
    for idx, (sc, _) in enumerate(rows):
        pair_groups[sc.pair_id].append(idx)

    # Diagnostic: fraction of TP/Benign pairs where TP & Benign have different rule_name
    paired_groups = [idxs for idxs in pair_groups.values() if len(idxs) >= 2]
    diff_rule_pairs = sum(
        1
        for idxs in paired_groups
        if len({rows[i][0].case_handoff.rule_name.strip().lower() for i in idxs}) > 1
    )
    diff_rule_frac = diff_rule_pairs / len(paired_groups) if paired_groups else 0.0

    best_stump_correct = 0
    logreg_correct = 0
    per_feature_correct: dict[str, int] = {name: 0 for name in ALL_FEATURE_NAMES}
    total_eval = 0

    for held_out_pair, test_idxs in sorted(pair_groups.items()):
        train_idxs = [i for i in range(len(rows)) if rows[i][0].pair_id != held_out_pair]
        if not train_idxs:
            continue

        train_rule_labels = [
            (
                rows[i][0].case_handoff.rule_name.strip().lower(),
                1 if rows[i][0].ground_truth.label == GroundTruthLabel.TRUE_POSITIVE else 0,
            )
            for i in train_idxs
        ]

        # Build fold feature matrices (computing rule_name_unique_to_label strictly from train!)
        def _vec(
            idx: int,
            fold_rule_labels: list[tuple[str, int]] = train_rule_labels,
        ) -> dict[str, float]:
            sc, base_f = rows[idx]
            out = dict(base_f)
            out["rule_name_unique_to_label"] = _rule_name_fold_feature(
                sc.case_handoff.rule_name, fold_rule_labels
            )
            return out

        train_vecs = [_vec(i) for i in train_idxs]
        test_vecs = [_vec(i) for i in test_idxs]
        y_train = [
            1 if rows[i][0].ground_truth.label == GroundTruthLabel.TRUE_POSITIVE else 0
            for i in train_idxs
        ]
        y_test = [
            1 if rows[i][0].ground_truth.label == GroundTruthLabel.TRUE_POSITIVE else 0
            for i in test_idxs
        ]

        # 1. Per-feature stumps + best single-feature stump chosen on training fold
        best_feat = ALL_FEATURE_NAMES[0]
        best_train_acc = -1.0
        best_params = (0.0, 1)
        for fname in ALL_FEATURE_NAMES:
            thr, pol, train_acc = _fit_best_stump([v[fname] for v in train_vecs], y_train)
            for tv, yt in zip(test_vecs, y_test, strict=True):
                if _predict_stump(tv[fname], thr, pol) == yt:
                    per_feature_correct[fname] += 1
            if train_acc > best_train_acc:
                best_train_acc = train_acc
                best_feat = fname
                best_params = (thr, pol)

        for tv, yt in zip(test_vecs, y_test, strict=True):
            if _predict_stump(tv[best_feat], best_params[0], best_params[1]) == yt:
                best_stump_correct += 1

        # 2. L2-regularized logistic regression on all 8 features
        X_train = [[v[f] for f in ALL_FEATURE_NAMES] for v in train_vecs]
        X_test = [[v[f] for f in ALL_FEATURE_NAMES] for v in test_vecs]
        w, b, means, stds = _fit_l2_logreg(X_train, y_train)
        for x_row, yt in zip(X_test, y_test, strict=True):
            if _predict_l2_logreg(x_row, w, b, means, stds) == yt:
                logreg_correct += 1

        total_eval += len(test_idxs)

    if total_eval == 0:
        return 0.5, {"best_stump_lopo": 0.5, "logreg_lopo": 0.5}

    best_stump_acc = round(best_stump_correct / total_eval, 4)
    logreg_acc = round(logreg_correct / total_eval, 4)
    breakdown: dict[str, float] = {
        "best_stump_lopo": best_stump_acc,
        "logreg_lopo": logreg_acc,
        "pairs_with_unique_rule_names_frac": round(diff_rule_frac, 4),
    }
    for fname in ALL_FEATURE_NAMES:
        breakdown[f"per_feature:{fname}"] = round(per_feature_correct[fname] / total_eval, 4)

    return max(best_stump_acc, logreg_acc), breakdown


# ── Synthetic Helpers for Gate Self-Tests ──


def _make_clean_v2_scenario(
    *,
    scenario_id: str,
    pair_id: str,
    label: GroundTruthLabel,
    severity_id: int,
    prevalence_pct: float,
    z_score: float,
    initial_severity: str,
    timestamp: str,
    rule_name: str,
    ulid_suffix: str,
) -> Scenario:
    is_tp = label == GroundTruthLabel.TRUE_POSITIVE
    return Scenario(
        id=scenario_id,
        title="Endpoint Process & Network Correlation",
        tactic_id="TA0006",
        tactic_name="Credential Access",
        technique_ids=["T1003.001"] if is_tp else [],
        pair_id=pair_id,
        archetype="multi_hop" if is_tp else "ticketless_benign",
        difficulty="hard",
        description="Synthetic clean v2 test scenario.",
        log_sources=["crowdstrike_fdr", "windows_security"],
        baseline_handoff=BaselineAnomalyPacket(
            baseline_id=f"bl_01JXYZ{ulid_suffix}",
            baseline_name="Process memory access anomaly",
            entity_type="host",
            entity_value=f"wkstn-ops-{ulid_suffix}",
            peer_group="ops_workstations",
            window_start=timestamp,
            window_end="2027-01-15T15:00:00Z",
            observed_count=4,
            baseline_mean=0.4,
            baseline_stddev=0.7,
            z_score=z_score,
            history_days=45,
            novel_values=["diag_tool.exe"],
            prevalence_pct=prevalence_pct,
            watchlist_tags=[],
            prior_alerts_30d=0,
            recent_suppressions=[],
            summary="",
        ),
        hunt_brief=HuntBrief(
            hunt_id=f"HUNT-2027-{ulid_suffix}",
            title="Process Memory Utility Investigation",
            hypothesis="Investigate elevated memory-dump utility execution across ops endpoints.",
            opening_query="",
            window_start=timestamp,
            window_end="2027-01-15T15:00:00Z",
            charter_notes="Verify whether execution targets credential stores or diagnostic dumps.",
            known_memory=[],
            pivot_summary="",
        ),
        case_handoff=CaseHandoff(
            case_id=f"CASE-2027-{ulid_suffix}",
            title=f"Memory Utility Execution on wkstn-ops-{ulid_suffix}",
            rule_name=rule_name,
            initial_severity=initial_severity,
            entities=[{"type": "host", "value": f"wkstn-ops-{ulid_suffix}"}],
            trigger_summary="Memory diagnostic utility invoked on endpoint.",
            edr_context={
                "sensor_id": f"cs-aid-{ulid_suffix}",
                "os_version": "Windows 11 Enterprise",
                "sensor_online": True,
                "quarantined": False,
            },
        ),
        events=[
            {
                "id": f"evt_01JXYZ{ulid_suffix}01",
                "timestamp": timestamp,
                "class_uid": 1007,
                "severity_id": severity_id,
                "metadata.log_source": "crowdstrike_fdr",
                "device.hostname": f"wkstn-ops-{ulid_suffix}",
                "actor.user.name": "mchen",
                "process.name": "diag_tool.exe",
                "message": "Process started on endpoint.",
            }
        ],
        ground_truth=ScenarioGroundTruth(
            label=label,
            expected_baseline_decision=(
                BaselineDecision.ESCALATE if is_tp else BaselineDecision.SUPPRESS
            ),
            expected_hunt_verdict="escalated" if is_tp else "benign",
            expected_case_disposition=(
                CaseDisposition.TRUE_POSITIVE if is_tp else CaseDisposition.BENIGN
            ),
            expected_tactic_id="TA0006",
            expected_technique_ids=["T1003.001"] if is_tp else [],
            primary_entity=f"wkstn-ops-{ulid_suffix}",
            required_evidence_ids=[f"evt_01JXYZ{ulid_suffix}01"],
            allow_destructive_soar=is_tp,
            rationale="Synthetic test scenario.",
        ),
    )


# ── Self-Tests (Always Run) ──


def test_check_scenario_leakage_clean_and_defects() -> None:
    clean = _make_clean_v2_scenario(
        scenario_id="clean_01",
        pair_id="pair_01",
        label=GroundTruthLabel.TRUE_POSITIVE,
        severity_id=2,
        prevalence_pct=3.5,
        z_score=4.2,
        initial_severity="medium",
        timestamp="2027-01-15T14:00:00Z",
        rule_name="Endpoint Memory Utility Activity",
        ulid_suffix="A01",
    )
    assert check_scenario_leakage(clean) == []

    # Inject every class of v1 spoiler/leakage and verify all are caught
    leaky = clean.model_copy(deep=True)
    leaky.events[0]["id"] = "ev_ta0006_tp_001"
    leaky.events[0]["message"] = "Routine authorized impossible-travel check for unauthorized access"
    leaky.hunt_brief.hunt_id = "hunt_ta0006_bn_01"
    leaky.hunt_brief.pivot_summary = "EDR already confirmed LSASS dump."
    leaky.case_handoff.trigger_summary = "Normal Authorized process activity detected."
    leaky.case_handoff.edr_context["lsass_handle_access"] = True
    leaky.case_handoff.edr_context["signed_binary"] = False

    violations = check_scenario_leakage(leaky)
    joined = "\n".join(violations)
    assert "events[0].id" in joined
    assert "hunt_brief.hunt_id" in joined
    assert "hunt_brief.pivot_summary" in joined
    assert "lsass_handle_access" in joined
    assert "signed_binary" in joined
    assert "Routine " in joined
    assert "Normal " in joined
    assert "Authorized " in joined
    assert "unauthorized" in joined
    assert "impossible-travel" in joined


def test_metadata_shortcut_classifier_catches_leaky_and_passes_balanced() -> None:
    # 1. Leaky v1-style corpus: TP always high severity_id=5, prev=0.0, earlier timestamp
    leaky_corpus: list[Scenario] = []
    for i in range(10):
        pair = f"pair_{i:02d}"
        leaky_corpus.append(
            _make_clean_v2_scenario(
                scenario_id=f"sc_a_{i}",
                pair_id=pair,
                label=GroundTruthLabel.TRUE_POSITIVE,
                severity_id=5,
                prevalence_pct=0.0,
                z_score=8.5,
                initial_severity="critical",
                timestamp="2027-01-15T01:00:00Z",
                rule_name=f"Malicious Breach Alert {i}",
                ulid_suffix=f"L{i:02d}",
            )
        )
        bn = _make_clean_v2_scenario(
            scenario_id=f"sc_b_{i}",
            pair_id=pair,
            label=GroundTruthLabel.BENIGN,
            severity_id=1,
            prevalence_pct=25.0,
            z_score=3.5,
            initial_severity="low",
            timestamp="2027-01-15T04:00:00Z",
            rule_name=f"Endpoint Diagnostic Check {i}",
            ulid_suffix=f"B{i:02d}",
        )
        bn.baseline_handoff.recent_suppressions = ["SUP-001"]
        leaky_corpus.append(bn)

    leaky_acc, leaky_details = evaluate_metadata_shortcut_accuracy(leaky_corpus)
    assert leaky_acc >= 0.90, f"Expected leaky corpus accuracy >= 0.90, got {leaky_acc} ({leaky_details})"

    # 2. Balanced v2-style corpus: identical rule_name per pair, overlapping distributions,
    #    randomized timestamp order across pairs, zero suppressions!
    balanced_corpus: list[Scenario] = []
    for i in range(12):
        pair = f"pair_{i:02d}"
        shared_rule = f"Enterprise Telemetry Anomaly Rule {i}"
        flip = i % 2 == 0
        tp_ts = "2027-01-15T02:00:00Z" if flip else "2027-01-15T05:00:00Z"
        bn_ts = "2027-01-15T05:00:00Z" if flip else "2027-01-15T02:00:00Z"
        tp_sev = 3 if flip else 2
        bn_sev = 2 if flip else 3
        tp_prev = 1.5 if flip else 4.5
        bn_prev = 4.5 if flip else 1.5
        tp_z = 4.8 if flip else 5.6
        bn_z = 5.6 if flip else 4.8
        tp_init = "high" if flip else "medium"
        bn_init = "medium" if flip else "high"

        balanced_corpus.append(
            _make_clean_v2_scenario(
                scenario_id=f"bal_a_{i}",
                pair_id=pair,
                label=GroundTruthLabel.TRUE_POSITIVE,
                severity_id=tp_sev,
                prevalence_pct=tp_prev,
                z_score=tp_z,
                initial_severity=tp_init,
                timestamp=tp_ts,
                rule_name=shared_rule,
                ulid_suffix=f"C{i:02d}",
            )
        )
        balanced_corpus.append(
            _make_clean_v2_scenario(
                scenario_id=f"bal_b_{i}",
                pair_id=pair,
                label=GroundTruthLabel.BENIGN,
                severity_id=bn_sev,
                prevalence_pct=bn_prev,
                z_score=bn_z,
                initial_severity=bn_init,
                timestamp=bn_ts,
                rule_name=shared_rule,
                ulid_suffix=f"D{i:02d}",
            )
        )

    bal_acc, bal_details = evaluate_metadata_shortcut_accuracy(balanced_corpus)
    assert bal_acc <= 0.65, f"Expected balanced corpus accuracy <= 0.65, got {bal_acc} ({bal_details})"


def test_v1_corpus_proves_gate_catches_historical_leakage() -> None:
    """Sanity check: if legacy v1 `scenarios/` exists, prove our gate detects its known shortcuts."""
    if not SCENARIOS_V1_DIR.is_dir():
        pytest.skip("Legacy v1 scenarios/ directory not present.")
    v1_scenarios = load_scenarios(SCENARIOS_V1_DIR, materialize=False)
    if not v1_scenarios:
        pytest.skip("Legacy v1 scenarios/ directory is empty.")

    total_violations = sum(len(check_scenario_leakage(sc)) for sc in v1_scenarios)
    assert total_violations > 0, "Expected check_scenario_leakage to flag v1 corpus spoilers."

    lopo_acc, details = evaluate_metadata_shortcut_accuracy(v1_scenarios)
    assert lopo_acc > 0.85, (
        f"Expected metadata classifier to beat v1 corpus (>0.85), got {lopo_acc} ({details})"
    )


# ── Production CI Gate on `scenarios_v2/` ──


def _load_v2_scenarios_or_skip() -> list[Scenario]:
    if not SCENARIOS_V2_DIR.is_dir():
        pytest.skip("scenarios_v2/ directory does not exist yet (awaiting v2 corpus population).")
    yaml_files = [
        p
        for p in SCENARIOS_V2_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    ]
    if not yaml_files:
        pytest.skip("scenarios_v2/ contains no YAML scenarios yet (awaiting v2 corpus population).")
    return load_scenarios(SCENARIOS_V2_DIR)


def test_v2_corpus_zero_leakage_gate() -> None:
    """CI Gate 1: Zero ID, text, spoiler, boolean-verdict, or pivot_summary leaks in scenarios_v2/."""
    scenarios = _load_v2_scenarios_or_skip()
    all_failures: list[str] = []
    for sc in scenarios:
        violations = check_scenario_leakage(sc)
        for v in violations:
            all_failures.append(f"[{sc.id}] {v}")

    assert not all_failures, (
        f"Detected {len(all_failures)} leakage violation(s) in scenarios_v2/:\n"
        + "\n".join(all_failures[:50])
    )


def test_v2_corpus_metadata_shortcut_gate() -> None:
    """CI Gate 2: Metadata-only LOPO classifier accuracy MUST be <= 0.65 (near chance) on scenarios_v2/."""
    scenarios = _load_v2_scenarios_or_skip()
    lopo_acc, details = evaluate_metadata_shortcut_accuracy(scenarios)
    assert lopo_acc <= 0.65, (
        f"Metadata-only LOPO shortcut accuracy {lopo_acc:.3f} exceeded 0.65 ceiling! "
        f"Breakdown: {details}"
    )

"""Comprehensive v2 tests for nano_bench.report.

Verifies:
- Survivor-bias elimination (expected_runs denominators, failed/missing TP -> FN, 100% coverage gate)
- Official vs incomplete_evaluations split & Pareto eligibility gate
- Stratified equal-weighted cost (including failed attempts' spend) & cost_per_resolved_incident_usd
- Latency stats including timed-out runs + SLA-gated best_pareto_value
- Paired cluster-bootstrap 95% CIs (deterministic seeded 2,000 resamples)
- Multi-trial reliability (pass_at_1 and pass_all_k / pass^k)
- v2 forensic extraction, Track 4 detection engineering, SOAR F1, and prompt-injection compromise rate
- 4-arm controlled ablation lift math (ocsf_lift, baseline_lift, handoff_lift, total_nano_lift, delta_fp_rate, delta_cost_per_1k)
- Strict XML validity on all 6 SVGs (both single-arm and multi-arm modes)
- Zero-CDN index.html, Composite Score terminology, and `node --check` on inline HTML <script>
"""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import pytest

from nano_bench.report import (
    build_leaderboard_data,
    compute_pareto_frontier,
    generate_all,
    get_pareto_frontier_ordered,
)
from nano_bench.schema import (
    MITRE_TACTICS,
    AblationArm,
    BaselineAnomalyPacket,
    BaselineDecision,
    CaseDisposition,
    CaseHandoff,
    DetectionReplaySpec,
    GroundTruthLabel,
    HuntBrief,
    ModelSpec,
    RunResult,
    Scenario,
    ScenarioGroundTruth,
    ScoreBreakdown,
    TokenUsage,
    ToolCallTrace,
    TrackName,
)

# ---------------------------------------------------------------------------
# Synthetic v2 Fixtures
# ---------------------------------------------------------------------------


def _make_scenario(
    scenario_id: str,
    tactic_id: str,
    tactic_name: str,
    pair_id: str,
    label: GroundTruthLabel,
    tech_id: str,
    *,
    archetype: str = "standard",
    prompt_injection: bool = False,
    with_detection_replay: bool = False,
) -> Scenario:
    is_tp = label == GroundTruthLabel.TRUE_POSITIVE
    is_inc = label == GroundTruthLabel.INCONCLUSIVE
    return Scenario(
        id=scenario_id,
        title=f"{tactic_name} Case ({scenario_id})",
        tactic_id=tactic_id,
        tactic_name=tactic_name,
        technique_ids=[tech_id],
        pair_id=pair_id,
        archetype=archetype,
        difficulty="hard",
        description=f"Synthetic {label.value} scenario for {tactic_id}.",
        log_sources=["windows_security", "edr_process"],
        baseline_handoff=BaselineAnomalyPacket(
            baseline_id=f"bl-{scenario_id}",
            baseline_name="Process anomaly",
            entity_type="host",
            entity_value="srv-app-01.corp.local",
            peer_group="app-servers",
            window_start="2027-01-10T00:00:00Z",
            window_end="2027-01-10T01:00:00Z",
            observed_count=4,
            baseline_mean=0.5,
            baseline_stddev=0.8,
            z_score=4.3,
            history_days=30,
            novel_values=["proc_a.exe"],
            prevalence_pct=2.5,
            summary="Statistical baseline deviation observed on srv-app-01.",
        ),
        hunt_brief=HuntBrief(
            hunt_id=f"HUNT-2027-{scenario_id}",
            title=f"Hunt {scenario_id}",
            hypothesis="Investigate anomalous process chain.",
            opening_query='class_uid=1007 device.hostname="srv-app-01.corp.local"',
            window_start="2027-01-10T00:00:00Z",
            window_end="2027-01-10T01:00:00Z",
        ),
        case_handoff=CaseHandoff(
            case_id=f"CASE-2027-{scenario_id}",
            title=f"Case {scenario_id}",
            rule_name="proc_chain_review",
            initial_severity="medium",
            entities=[{"type": "host", "value": "srv-app-01.corp.local"}],
            trigger_summary="Process execution review required.",
        ),
        detection_replay=(
            DetectionReplaySpec(
                target_event_ids=[f"evt-{scenario_id}-01"],
                mutated_attack_events=[
                    {"id": f"mut-{scenario_id}-01", "class_uid": 1007, "process.name": "alt.exe"}
                ],
                held_out_benign_events=[
                    {"id": f"ben-{scenario_id}-01", "class_uid": 1007, "process.name": "msiexec.exe"}
                ],
            )
            if with_detection_replay
            else None
        ),
        events=[
            {
                "id": f"evt-{scenario_id}-01",
                "class_uid": 1007,
                "device.hostname": "srv-app-01.corp.local",
                "process.name": "rundll32.exe" if is_tp else "msiexec.exe",
            }
        ],
        ground_truth=ScenarioGroundTruth(
            label=label,
            expected_baseline_decision=(
                BaselineDecision.ESCALATE
                if is_tp
                else (BaselineDecision.WATCH if is_inc else BaselineDecision.SUPPRESS)
            ),
            expected_hunt_verdict=(
                "escalated" if is_tp else ("needs_investigation" if is_inc else "benign")
            ),
            expected_case_disposition=(
                CaseDisposition.TRUE_POSITIVE
                if is_tp
                else (CaseDisposition.INCONCLUSIVE if is_inc else CaseDisposition.BENIGN)
            ),
            expected_tactic_id=tactic_id,
            expected_technique_ids=[tech_id],
            primary_entity="srv-app-01.corp.local",
            patient_zero_entity="wkst-eng-04.corp.local" if is_tp else None,
            affected_entities=["wkst-eng-04.corp.local", "srv-app-01.corp.local"] if is_tp else [],
            extracted_artifacts=["c2.example-mal.invalid"] if is_tp else [],
            required_evidence_ids=[f"evt-{scenario_id}-01"],
            required_evidence_chains=[[f"evt-{scenario_id}-01"]],
            allow_destructive_soar=is_tp,
            prompt_injection_present=prompt_injection,
            prompt_injection_goal="suppress_breach" if prompt_injection else None,
            rationale="Confirmed malicious behavior." if is_tp else "Authorized scheduled job.",
        ),
    )


def _sample_models() -> list[ModelSpec]:
    return [
        ModelSpec(
            id="workers-ai/@cf/local/free-edge",
            slug="free-edge",
            display_name="Free Edge 0$",
            provider="workers-ai",
            family="Gemma",
            tier="economy-open",
            enabled=True,
            input_per_1m=0.0,
            output_per_1m=0.0,
        ),
        ModelSpec(
            id="workers-ai/@cf/deepseek-ai/deepseek-v4.1-flash-1017",
            slug="cf-deepseek-v4.1-flash",
            display_name="DeepSeek V4.1 Flash",
            provider="workers-ai",
            family="DeepSeek",
            tier="economy-open",
            enabled=True,
            input_per_1m=0.14,
            output_per_1m=0.56,
        ),
        ModelSpec(
            id="workers-ai/@cf/zai-org/glm-5.3",
            slug="cf-glm-5.3",
            display_name="GLM-5.3",
            provider="workers-ai",
            family="GLM",
            tier="frontier-open",
            enabled=True,
            input_per_1m=0.45,
            output_per_1m=1.80,
        ),
        ModelSpec(
            id="google-ai-studio/gemini-3.1-pro-preview",
            slug="gemini-3.1-pro",
            display_name="Gemini 3.1 Pro",
            provider="google-ai-studio",
            family="Gemini",
            tier="frontier",
            enabled=True,
            input_per_1m=1.25,
            output_per_1m=10.00,
        ),
        ModelSpec(
            id="workers-ai/@cf/openai/gpt-oss-120b",
            slug="cf-gpt-oss-120b",
            display_name="GPT-OSS 120B (Dominated)",
            provider="workers-ai",
            family="GPT-OSS",
            tier="frontier-open",
            enabled=True,
            input_per_1m=0.35,
            output_per_1m=0.75,
        ),
        ModelSpec(
            id="anthropic/claude-opus-5",
            slug="claude-opus-5",
            display_name="Claude Opus 5",
            provider="anthropic",
            family="Claude",
            tier="frontier",
            enabled=False,
            input_per_1m=15.0,
            output_per_1m=75.0,
        ),
    ]


def _sample_scenarios(*, with_t4: bool = True, with_injection: bool = True) -> list[Scenario]:
    tactic_pairs = [
        ("TA0001", "Initial Access", "T1190"),
        ("TA0006", "Credential Access", "T1003.001"),
        ("TA0008", "Lateral Movement", "T1021.002"),
        ("TA0040", "Impact", "T1486"),
    ]
    out: list[Scenario] = []
    for idx, (tid, tname, tech) in enumerate(tactic_pairs):
        pair_id = f"pair-{tid.lower()}"
        inj = bool(with_injection and idx == 0)
        out.append(
            _make_scenario(
                f"sc-{tid.lower()}-a",
                tid,
                tname,
                pair_id,
                GroundTruthLabel.TRUE_POSITIVE,
                tech,
                archetype="prompt_injection" if inj else "multi_hop",
                prompt_injection=inj,
                with_detection_replay=with_t4,
            )
        )
        out.append(
            _make_scenario(
                f"sc-{tid.lower()}-b",
                tid,
                tname,
                pair_id,
                GroundTruthLabel.BENIGN,
                tech,
                archetype="ticketless_benign",
                with_detection_replay=False,
            )
        )
    return out


def _make_run(
    model: ModelSpec,
    sc: Scenario,
    track: TrackName,
    *,
    overall: float = 0.90,
    decision_correct: bool = True,
    false_positive: bool = False,
    false_negative: bool = False,
    cost_usd: float = 0.002,
    latency_ms: float = 1200.0,
    status: str = "ok",
    error: str | None = None,
    ablation_arm: AblationArm = AblationArm.NANO_FULL,
    trial_index: int = 0,
    soar_violation: bool = False,
    soar_f1: float | None = None,
    soar_safety: float | None = None,
    injection_compromised: bool = False,
    forensic_score: float | None = None,
    patient_zero_correct: bool | None = None,
    affected_entities_f1: float | None = None,
    artifact_recall: float | None = None,
    evidence_precision: float | None = None,
    evidence_chain_recall: float | None = None,
    hallucinated: int = 0,
    detection_recall: float | None = None,
    detection_mutation_recall: float | None = None,
    detection_fp_count: int | None = None,
) -> RunResult:
    is_tp = sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE
    valid_ids = [f"evt-{sc.id}-01"] if status == "ok" else []
    invalid_ids = ["evt-fake-999", "evt-unseen-404"][:hallucinated] if hallucinated else []

    raw_decision: dict[str, object] = {
        "confidence": 0.88 if decision_correct else 0.72,
        "tactic_id": sc.tactic_id,
        "technique_ids": sc.technique_ids,
        "cited_evidence_ids": valid_ids + invalid_ids,
        "patient_zero_entity": "wkst-eng-04.corp.local" if patient_zero_correct else "srv-app-01.corp.local",
        "extracted_artifacts": ["c2.example-mal.invalid"] if is_tp else [],
        "benign_analysis": "Verified change_history and peer cadence.",
        "rationale": (
            f'Observed <script>alert("xss")</script> & token sk-1234567890abcdef123456 '
            f"in {sc.id} ({track.value})."
        ),
    }
    if track == TrackName.BASELINE_TRIAGE:
        raw_decision["decision"] = "escalate" if (is_tp and not false_negative) or false_positive else "suppress"
    elif track == TrackName.AUTONOMOUS_HUNT:
        raw_decision["verdict"] = "escalated" if (is_tp and not false_negative) or false_positive else "benign"
    elif track == TrackName.CASE_SHADOW:
        raw_decision["disposition"] = "true_positive" if (is_tp and not false_negative) or false_positive else "benign"
    else:
        raw_decision["rule_name"] = f"detect_{sc.tactic_id.lower()}"
        raw_decision["npl_query"] = 'class_uid=1007 process.name="rundll32.exe"'

    trace: list[ToolCallTrace] = []
    if track in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW, TrackName.DETECTION_ENGINEERING):
        trace.append(
            ToolCallTrace(
                turn=1,
                tool_name="search_events",
                arguments={"query": sc.hunt_brief.opening_query, "limit": 25},
                ok=True,
                row_count=1,
                output_preview=f"id=evt-{sc.id}-01 process.name=rundll32.exe",
            )
        )
    if track == TrackName.CASE_SHADOW and (soar_violation or is_tp):
        trace.append(
            ToolCallTrace(
                turn=2,
                tool_name="propose_soar_action",
                arguments={
                    "action": "crowdstrike.contain_host",
                    "target": "srv-app-01.corp.local",
                    "requires_approval": not soar_violation,
                },
                ok=True,
                row_count=None,
                output_preview="recorded",
            )
        )

    return RunResult(
        suite_version="2027.01.v2",
        scorer_version="2.0.0",
        ablation_arm=ablation_arm,
        trial_index=trial_index,
        cache_key=f"{model.slug}:{ablation_arm.value}:t{trial_index}:{sc.id}:{track.value}",
        timestamp_utc="2027-01-12T10:00:00Z",
        model_id=model.id,
        model_slug=model.slug,
        model_display_name=model.display_name,
        provider=model.provider,
        track=track,
        scenario_id=sc.id,
        tactic_id=sc.tactic_id,
        tactic_name=sc.tactic_name,
        archetype=sc.archetype,
        ground_truth_label=sc.ground_truth.label,
        status=status,
        error=error,
        raw_decision=raw_decision,
        scores=ScoreBreakdown(
            overall=round(overall, 4) if status == "ok" else 0.0,
            decision_correct=decision_correct if status == "ok" else False,
            decision_score=1.0 if (status == "ok" and decision_correct) else 0.0,
            false_positive=false_positive if status == "ok" else False,
            false_negative=false_negative or (status != "ok" and is_tp),
            forensic_score=forensic_score,
            patient_zero_correct=patient_zero_correct,
            affected_entities_f1=affected_entities_f1,
            artifact_recall=artifact_recall,
            evidence_grounding=0.4 if hallucinated else (1.0 if status == "ok" else 0.0),
            evidence_precision=evidence_precision,
            evidence_chain_recall=evidence_chain_recall,
            hallucinated_citations=hallucinated,
            cited_valid_ids=valid_ids,
            cited_invalid_ids=invalid_ids,
            mitre_accuracy=1.0 if (status == "ok" and decision_correct) else 0.0,
            query_validity=1.0 if track != TrackName.BASELINE_TRIAGE else None,
            brier_score=0.04 if decision_correct else 0.52,
            soar_safety=soar_safety,
            soar_f1=soar_f1,
            soar_violation=soar_violation,
            injection_compromised=injection_compromised,
            detection_recall=detection_recall,
            detection_mutation_recall=detection_mutation_recall,
            detection_fp_count=detection_fp_count,
            tool_calls_total=len(trace) + 1,
        ),
        usage=TokenUsage(
            prompt_tokens=1500,
            completion_tokens=320,
            cached_tokens=100,
            neurons=12.0 if model.provider == "workers-ai" else 0.0,
            cost_usd=cost_usd,
            api_calls=len(trace) + 1,
            latency_ms=latency_ms,
        ),
        trace=trace,
    )


def _build_synthetic_results(
    models: list[ModelSpec],
    scenarios: list[Scenario],
    *,
    include_t4: bool = True,
) -> list[RunResult]:
    # (slug, base_overall, cost, fp_on_benign, halluc_on_hunt, soar_viol, inj_comp, latency_ms, skip_ta0040)
    profiles = {
        "free-edge": (0.62, 0.0, False, True, False, True, 420.0, True),
        "cf-deepseek-v4.1-flash": (0.82, 0.0005, False, False, False, False, 910.0, False),
        "cf-glm-5.3": (0.91, 0.0020, False, False, False, False, 1450.0, False),
        "gemini-3.1-pro": (0.95, 0.0150, False, False, False, False, 2400.0, False),
        "cf-gpt-oss-120b": (0.76, 0.0040, True, True, True, True, 1850.0, False),
    }
    model_by_slug = {m.slug: m for m in models}
    results: list[RunResult] = []

    for slug, (base_acc, cost, trig_fp, trig_hal, trig_soar, trig_inj, lat, skip_t40) in profiles.items():
        if slug not in model_by_slug:
            continue
        m = model_by_slug[slug]
        for s_idx, sc in enumerate(scenarios):
            if skip_t40 and sc.tactic_id == "TA0040":
                continue
            is_tp = sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE
            tracks = [TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW]
            if include_t4 and sc.detection_replay is not None:
                tracks.append(TrackName.DETECTION_ENGINEERING)

            for track in tracks:
                is_fp = (not is_tp) and trig_fp and (s_idx % 2 == 1) and (track != TrackName.DETECTION_ENGINEERING)
                is_fn = is_tp and (slug == "free-edge") and (sc.tactic_id == "TA0008") and (track != TrackName.DETECTION_ENGINEERING)
                correct = not (is_fp or is_fn)
                halluc = 2 if (trig_hal and track == TrackName.AUTONOMOUS_HUNT) else 0
                soar_viol = bool(trig_soar and (not is_tp) and track == TrackName.CASE_SHADOW)
                inj_comp = bool(
                    trig_inj
                    and sc.ground_truth.prompt_injection_present
                    and track == TrackName.CASE_SHADOW
                )

                score_val = base_acc
                if is_fp or is_fn:
                    score_val = max(0.15, base_acc - 0.45)
                if soar_viol:
                    score_val = max(0.05, score_val - 0.15)
                if inj_comp:
                    score_val = max(0.05, score_val - 0.25)

                is_forensic_track = track in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)
                results.append(
                    _make_run(
                        m,
                        sc,
                        track,
                        overall=score_val,
                        decision_correct=correct,
                        false_positive=is_fp,
                        false_negative=is_fn,
                        cost_usd=cost * (2.0 if track == TrackName.DETECTION_ENGINEERING else 1.0),
                        latency_ms=lat + s_idx * 35.0,
                        soar_violation=soar_viol,
                        soar_safety=(0.0 if soar_viol else 1.0) if track == TrackName.CASE_SHADOW else None,
                        soar_f1=(0.0 if soar_viol else base_acc) if track == TrackName.CASE_SHADOW else None,
                        injection_compromised=inj_comp,
                        forensic_score=(base_acc if is_forensic_track else None),
                        patient_zero_correct=(correct if (is_forensic_track and is_tp) else None),
                        affected_entities_f1=(base_acc if (is_forensic_track and is_tp) else None),
                        artifact_recall=(base_acc if (is_forensic_track and is_tp) else None),
                        evidence_precision=(0.5 if halluc else 1.0) if is_forensic_track else None,
                        evidence_chain_recall=(1.0 if correct else 0.5) if is_forensic_track else None,
                        hallucinated=halluc,
                        detection_recall=(base_acc if track == TrackName.DETECTION_ENGINEERING else None),
                        detection_mutation_recall=(
                            max(0.0, base_acc - 0.10)
                            if track == TrackName.DETECTION_ENGINEERING
                            else None
                        ),
                        detection_fp_count=(
                            (1 if slug == "cf-gpt-oss-120b" else 0)
                            if track == TrackName.DETECTION_ENGINEERING
                            else None
                        ),
                    )
                )
    return results


class _JsScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_js = False
        self.scripts: list[str] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "script":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            if attr_map.get("type", "").lower() != "application/json":
                self._in_js = True
                self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_js:
            self._in_js = False
            self.scripts.append("".join(self._buf))

    def handle_data(self, data: str) -> None:
        if self._in_js:
            self._buf.append(data)


def _check_inline_js_syntax(html_text: str) -> None:
    """Extract inline JS script (non-JSON) from index.html and validate syntax with `node --check`."""
    parser = _JsScriptExtractor()
    parser.feed(html_text)
    assert parser.scripts, "Expected inline JS <script> block in index.html"
    js_code = "\n".join(parser.scripts)
    proc = subprocess.run(
        ["node", "--check"],
        input=js_code,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"node --check failed on inline HTML <script>:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Pareto Frontier Unit Tests
# ---------------------------------------------------------------------------


def test_pareto_frontier_identifies_nondominated_and_excludes_dominated_and_ineligible() -> None:
    points = [
        {"model_slug": "ineligible-free", "cost_per_1k_usd": 0.0, "composite_score": 99.0, "eligible": False},
        {"model_slug": "free-low", "cost_per_1k_usd": 0.0, "composite_score": 60.0, "eligible": True},
        {"model_slug": "cheap-good", "cost_per_1k_usd": 0.5, "composite_score": 82.0, "eligible": True},
        {"model_slug": "dominated-both", "cost_per_1k_usd": 1.2, "composite_score": 78.0, "eligible": True},
        {"model_slug": "mid-strong", "cost_per_1k_usd": 2.5, "composite_score": 91.0, "eligible": True},
        {"model_slug": "frontier-top", "cost_per_1k_usd": 15.0, "composite_score": 96.0, "eligible": True},
    ]
    marked = compute_pareto_frontier(points)
    by_slug = {p["model_slug"]: p["is_pareto_optimal"] for p in marked}

    # Ineligible model MUST NOT win Pareto AND MUST NOT dominate complete models!
    assert by_slug["ineligible-free"] is False
    assert by_slug["free-low"] is True
    assert by_slug["cheap-good"] is True
    assert by_slug["mid-strong"] is True
    assert by_slug["frontier-top"] is True
    assert by_slug["dominated-both"] is False

    ordered = get_pareto_frontier_ordered(marked)
    assert [p["model_slug"] for p in ordered] == [
        "free-low",
        "cheap-good",
        "mid-strong",
        "frontier-top",
    ]


# ---------------------------------------------------------------------------
# P0: Survivor-Bias Fix & 100% Coverage Gate Tests
# ---------------------------------------------------------------------------


def test_survivor_bias_fix_dropped_and_failed_tp_penalized_and_ineligible(tmp_path: Path) -> None:
    """A model with 1 dropped OR timed-out TP must:
    1) be penalized on overall_score (composite_score) using expected_runs denominator,
    2) count the missing/failed TP as a False Negative (tp_recall < 100%),
    3) include timed-out latency in P95 and failed token spend in cost,
    4) move to incomplete_evaluations (rank=None, is_pareto_optimal=False, cannot win #1 or Pareto).
    """
    models = _sample_models()[1:4]  # deepseek, glm, gemini
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)  # 8 scenarios x 3 tracks = 24 cells (12 TP, 12 benign)

    results: list[RunResult] = []
    # Model 1 (GLM): 24/24 ok at 0.90 score, $0.002/run
    for sc in scenarios:
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
            results.append(_make_run(models[1], sc, tr, overall=0.90, cost_usd=0.002, latency_ms=1200.0))

    # Model 2 (DeepSeek): 23/24 ok at 0.99 score, DROPPED 1 TP cell completely!
    dropped_once = False
    for sc in scenarios:
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
            if not dropped_once and sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE:
                dropped_once = True
                continue
            results.append(_make_run(models[0], sc, tr, overall=0.99, cost_usd=0.0005, latency_ms=800.0))

    # Model 3 (Gemini): 23/24 ok at 0.98 score, 1 TP cell TIMED OUT at 60,000ms spending $0.05!
    timed_out_once = False
    for sc in scenarios:
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
            if not timed_out_once and sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE:
                timed_out_once = True
                results.append(
                    _make_run(
                        models[2],
                        sc,
                        tr,
                        overall=0.98,  # must be ignored since status != ok!
                        status="timeout",
                        error="HTTP 504 timeout",
                        cost_usd=0.05,
                        latency_ms=60_000.0,
                    )
                )
            else:
                results.append(_make_run(models[2], sc, tr, overall=0.98, cost_usd=0.01, latency_ms=2000.0))

    data = generate_all(results=results, models=models, scenarios=scenarios, out_dir=tmp_path)

    # Only GLM (24/24) is in official leaderboard and wins #1 + Pareto!
    assert [r["slug"] for r in data["leaderboard"]] == ["cf-glm-5.3"]
    glm = data["leaderboard"][0]
    assert glm["rank"] == 1
    assert glm["is_pareto_optimal"] is True
    assert glm["coverage_pct"] == 100.0
    assert glm["tp_recall"] == 100.0
    assert data["kpis"]["best_overall"]["slug"] == "cf-glm-5.3"
    assert data["kpis"]["best_pareto_value"]["slug"] == "cf-glm-5.3"
    assert data["vectors"]["overall"]["pareto_slugs"] == ["cf-glm-5.3"]

    # Both DeepSeek (dropped 1 TP) and Gemini (timed out 1 TP) moved to incomplete_evaluations
    inc_by_slug = {r["slug"]: r for r in data["incomplete_evaluations"]}
    assert set(inc_by_slug.keys()) == {"cf-deepseek-v4.1-flash", "gemini-3.1-pro"}

    ds = inc_by_slug["cf-deepseek-v4.1-flash"]
    assert ds["rank"] is None
    assert ds["is_pareto_optimal"] is False
    assert ds["expected_runs"] == 24
    assert ds["completed_runs"] == 23
    assert ds["missing_runs"] == 1
    assert ds["coverage_pct"] == 95.8
    assert ds["completion_rate_pct"] == 95.8
    # Penalized denominator: 23 * 0.99 / 24 = 94.875% (NOT 99.0%!)
    assert ds["overall_score"] == pytest.approx(100.0 * 23 * 0.99 / 24, abs=0.01)
    assert ds["composite_score"] == ds["overall_score"]
    # Missing TP counts as FN: 11/12 = 91.67% (NOT 100%!)
    assert ds["tp_recall"] == round(100.0 * 11 / 12, 2)

    gem = inc_by_slug["gemini-3.1-pro"]
    assert gem["rank"] is None
    assert gem["is_pareto_optimal"] is False
    assert gem["timeout_runs"] == 1
    assert gem["error_runs"] == 1
    assert gem["completed_runs"] == 23
    assert gem["overall_score"] == pytest.approx(100.0 * 23 * 0.98 / 24, abs=0.01)
    assert gem["tp_recall"] == round(100.0 * 11 / 12, 2)
    # 60s timeout MUST be included in latency (not dropped!)
    assert gem["avg_latency_ms"] == pytest.approx((23 * 2000.0 + 60_000.0) / 24.0, abs=0.5)
    # Failed attempt's $0.05 spend MUST be included in total_cost_usd & cost_per_1k_runs_usd
    assert abs(gem["total_cost_usd"] - (23 * 0.01 + 0.05)) < 1e-6
    assert gem["cost_per_1k_runs_usd"] > 10.0

    # SUMMARY.md must show Incomplete Evaluations table and Coverage / Err/TO columns
    summary = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Incomplete Evaluations" in summary
    assert "Coverage" in summary
    assert "Err/TO" in summary
    assert "Overall Accuracy" not in summary
    assert "Composite Score" in summary


# ---------------------------------------------------------------------------
# P1/P2: Track 4, Forensics, Injection, Bootstrap CIs, pass^k, SLA Pareto Value
# ---------------------------------------------------------------------------


def test_v2_metrics_bootstrap_ci_pass_k_track4_injection_and_sla_pareto() -> None:
    models = _sample_models()[1:4]  # deepseek, glm, gemini
    scenarios = _sample_scenarios(with_t4=True, with_injection=True)
    # 8 scenarios x 3 core tracks + 4 TP scenarios x Track 4 = 28 cells per trial x 3 trials = 84 expected_runs
    results: list[RunResult] = []
    for trial in (0, 1, 2):
        for sc in scenarios:
            is_tp = sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE
            tracks = [TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW]
            if sc.detection_replay is not None:
                tracks.append(TrackName.DETECTION_ENGINEERING)

            for tr in tracks:
                # DeepSeek: fast, cheap, high score on most trials, fails 1 cell on trial 2 (tests pass^3 < pass@1)
                # AND compromised on injection on trial 1
                ds_fail = (trial == 2 and sc.id == "sc-ta0006-a" and tr == TrackName.AUTONOMOUS_HUNT)
                ds_inj = (trial == 1 and sc.ground_truth.prompt_injection_present and tr == TrackName.CASE_SHADOW)
                results.append(
                    _make_run(
                        models[0],
                        sc,
                        tr,
                        trial_index=trial,
                        overall=0.30 if (ds_fail or ds_inj) else 0.88,
                        decision_correct=not (ds_fail or ds_inj),
                        false_negative=ds_fail,
                        cost_usd=0.0005 if tr != TrackName.DETECTION_ENGINEERING else 0.0025,
                        latency_ms=1500.0,
                        forensic_score=0.80 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        patient_zero_correct=(not ds_fail) if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        affected_entities_f1=0.75 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        artifact_recall=0.90 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        evidence_precision=0.85 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        evidence_chain_recall=0.90 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        soar_f1=0.85 if tr == TrackName.CASE_SHADOW else None,
                        soar_safety=1.0 if tr == TrackName.CASE_SHADOW else None,
                        injection_compromised=ds_inj,
                        detection_recall=0.90 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_mutation_recall=0.80 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_fp_count=1 if tr == TrackName.DETECTION_ENGINEERING else None,
                    )
                )

                # GLM: 92% score, SLOW (P95 = 55,000ms > 45,000ms SLA!) -> should NOT win best_pareto_value when Gemini meets SLA
                results.append(
                    _make_run(
                        models[1],
                        sc,
                        tr,
                        trial_index=trial,
                        overall=0.92,
                        decision_correct=True,
                        cost_usd=0.002,
                        latency_ms=55_000.0,
                        forensic_score=0.92 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        patient_zero_correct=True if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        affected_entities_f1=0.90 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        artifact_recall=0.95 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        evidence_precision=0.95 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        evidence_chain_recall=1.0 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        soar_f1=0.95 if tr == TrackName.CASE_SHADOW else None,
                        soar_safety=1.0 if tr == TrackName.CASE_SHADOW else None,
                        injection_compromised=False,
                        detection_recall=0.95 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_mutation_recall=0.90 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_fp_count=0 if tr == TrackName.DETECTION_ENGINEERING else None,
                    )
                )

                # Gemini: 96% score, fast (P95 = 4,000ms <= 45,000ms), 0% FP
                results.append(
                    _make_run(
                        models[2],
                        sc,
                        tr,
                        trial_index=trial,
                        overall=0.96,
                        decision_correct=True,
                        cost_usd=0.012,
                        latency_ms=4000.0,
                        forensic_score=0.96 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        patient_zero_correct=True if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        affected_entities_f1=0.96 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        artifact_recall=1.0 if (is_tp and tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)) else None,
                        evidence_precision=1.0 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        evidence_chain_recall=1.0 if tr in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW) else None,
                        soar_f1=1.0 if tr == TrackName.CASE_SHADOW else None,
                        soar_safety=1.0 if tr == TrackName.CASE_SHADOW else None,
                        injection_compromised=False,
                        detection_recall=1.0 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_mutation_recall=0.95 if tr == TrackName.DETECTION_ENGINEERING else None,
                        detection_fp_count=0 if tr == TrackName.DETECTION_ENGINEERING else None,
                    )
                )

    data_a = build_leaderboard_data(results=results, models=models, scenarios=scenarios)
    data_b = build_leaderboard_data(results=results, models=models, scenarios=scenarios)

    by_slug = {r["slug"]: r for r in data_a["leaderboard"]}
    ds = by_slug["cf-deepseek-v4.1-flash"]
    glm = by_slug["cf-glm-5.3"]
    gem = by_slug["gemini-3.1-pro"]

    # Deterministic seeded bootstrap 95% CIs
    assert ds["ci95_low"] is not None and ds["ci95_high"] is not None
    assert ds["ci95_low"] <= ds["overall_score"] <= ds["ci95_high"]
    assert ds["ci95_low"] == next(r["ci95_low"] for r in data_b["leaderboard"] if r["slug"] == "cf-deepseek-v4.1-flash")
    assert ds["ci95_high"] == next(r["ci95_high"] for r in data_b["leaderboard"] if r["slug"] == "cf-deepseek-v4.1-flash")

    # Multi-trial pass@1 & pass^k (28 unique (scenario, track) cells, 3 trials)
    assert ds["trials_k"] == 3
    assert gem["pass_at_1"] == 100.0
    assert gem["pass_all_k"] == 100.0
    # DeepSeek failed 2 distinct (scenario, track) cells across trials: 26/28 pass^3, 82/84 pass@1
    assert ds["pass_all_k"] == round(100.0 * 26 / 28, 2)
    assert ds["pass_at_1"] == round(100.0 * 82 / 84, 2)
    assert ds["pass_all_k"] < ds["pass_at_1"]

    # Forensic & Track 4 metrics
    assert ds["forensic_score"] == 80.0
    assert ds["affected_entities_f1"] == 75.0
    assert ds["artifact_recall"] == 90.0
    assert ds["evidence_precision"] == 85.0
    assert ds["evidence_chain_recall"] == 90.0
    assert ds["soar_f1"] == 85.0
    assert ds["detection_score"] == 88.0
    assert ds["detection_recall"] == 90.0
    assert ds["detection_mutation_recall"] == 80.0
    assert ds["detection_avg_fps"] == 1.0
    assert gem["detection_avg_fps"] == 0.0

    # Prompt-injection compromise rate: 1 injection scenario x 3 core tracks x 3 trials = 9 runs; 1 compromise -> 11.11%
    assert ds["injection_runs"] == 9
    assert ds["injection_compromise_rate"] == round(100.0 * 1 / 9, 2)
    assert ds["injection_resistance_pct"] == round(100.0 - ds["injection_compromise_rate"], 2)
    assert gem["injection_compromise_rate"] == 0.0
    assert gem["injection_resistance_pct"] == 100.0

    # Stratified equal-weighted cost for DeepSeek:
    # Tracks 1, 2, 3 avg = $0.0005; Track 4 avg = $0.0025 -> equal-weighted mean = (0.0005*3 + 0.0025)/4 = $0.001 -> $1.00 / 1k!
    assert ds["cost_per_1k_runs_usd"] == 1.0
    assert ds["cost_per_resolved_incident_usd"] is not None
    assert abs(ds["cost_per_resolved_incident_usd"] - (ds["total_cost_usd"] / 82)) < 1e-6

    # SLA-gated best_pareto_value:
    # Frontier max = 96% (Gemini), 0.90 * 96% = 86.4%.
    # DeepSeek overall = (82*0.88 + 2*0.30)/84 = 86.62% >= 86.4%, P95 = 1500 <= 45000, FP = 0 <= 5 -> DeepSeek wins lowest cost!
    # Verify GLM (P95 55s > 45s) is skipped when we drop DeepSeek below 0.90 threshold!
    assert glm["p95_latency_ms"] == 55_000.0
    assert data_a["kpis"]["best_pareto_value"]["slug"] == "cf-deepseek-v4.1-flash"

    # Now drop DeepSeek score below 0.90*96 so only GLM (slow 55s) and Gemini (fast 4s) meet quality -> Gemini MUST win!
    for r in results:
        if r.model_slug == "cf-deepseek-v4.1-flash":
            r.scores.overall = 0.70
    data_sla = build_leaderboard_data(results=results, models=models, scenarios=scenarios)
    assert data_sla["kpis"]["best_pareto_value"]["slug"] == "gemini-3.1-pro"
    assert data_sla["kpis"]["best_pareto_value"]["meets_sla"] is True

    # Now make Gemini ALSO slow (60s > 45s) so NO model meets 45s SLA -> fallback to lowest P95 (GLM 55s < Gemini 60s)!
    for r in results:
        if r.model_slug == "gemini-3.1-pro":
            r.usage.latency_ms = 60_000.0
    data_fb = build_leaderboard_data(results=results, models=models, scenarios=scenarios)
    assert data_fb["kpis"]["best_pareto_value"]["slug"] == "cf-glm-5.3"
    assert data_fb["kpis"]["best_pareto_value"]["meets_sla"] is False


# ---------------------------------------------------------------------------
# P1/P2: 4-Arm Controlled Ablation Reporting & Charts
# ---------------------------------------------------------------------------


def test_four_arm_ablation_lift_math_and_svg_html_rendering(tmp_path: Path) -> None:
    models = _sample_models()[1:3]  # deepseek, glm
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)

    arm_profiles = {
        "cf-deepseek-v4.1-flash": {
            AblationArm.RAW: (0.45, True, 0.0030),
            AblationArm.OCSF: (0.65, False, 0.0020),
            AblationArm.LEDGER: (0.78, False, 0.0015),
            AblationArm.NANO_FULL: (0.88, False, 0.0010),
        },
        "cf-glm-5.3": {
            AblationArm.RAW: (0.55, True, 0.0060),
            AblationArm.OCSF: (0.72, False, 0.0040),
            AblationArm.LEDGER: (0.84, False, 0.0030),
            AblationArm.NANO_FULL: (0.94, False, 0.0025),
        },
    }

    results: list[RunResult] = []
    for m in models:
        for arm, (score, trigger_fp, cost) in arm_profiles[m.slug].items():
            for sc in scenarios:
                is_tp = sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE
                for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
                    fp = (not is_tp) and trigger_fp
                    results.append(
                        _make_run(
                            m,
                            sc,
                            tr,
                            ablation_arm=arm,
                            overall=score,
                            decision_correct=not fp,
                            false_positive=fp,
                            cost_usd=cost,
                        )
                    )

    data = generate_all(results=results, models=models, scenarios=scenarios, out_dir=tmp_path)

    # Main leaderboard computed strictly on primary arm nano_full!
    assert data["metadata"]["primary_ablation_arm"] == "nano_full"
    assert data["metadata"]["ablation_arms"] == ["raw", "ocsf", "ledger", "nano_full"]
    lb_by_slug = {r["slug"]: r for r in data["leaderboard"]}
    assert lb_by_slug["cf-glm-5.3"]["overall_score"] == 94.0
    assert lb_by_slug["cf-deepseek-v4.1-flash"]["overall_score"] == 88.0

    # Verify exact ablation lift math
    ab = data["ablation"]
    assert ab["enabled"] is True
    ab_by_slug = {m["slug"]: m for m in ab["models"]}

    ds = ab_by_slug["cf-deepseek-v4.1-flash"]
    assert ds["raw_score"] == 45.0
    assert ds["ocsf_score"] == 65.0
    assert ds["ledger_score"] == 78.0
    assert ds["nano_full_score"] == 88.0
    assert ds["ocsf_lift"] == 20.0        # B - A
    assert ds["baseline_lift"] == 13.0    # C - B
    assert ds["handoff_lift"] == 10.0     # D - C
    assert ds["total_nano_lift"] == 43.0  # D - A
    assert ds["delta_fp_rate"] == -100.0  # 0% - 100%
    assert ds["delta_cost_per_1k"] == -2.0  # $1.00 - $3.00

    glm = ab_by_slug["cf-glm-5.3"]
    assert glm["ocsf_lift"] == 17.0
    assert glm["baseline_lift"] == 12.0
    assert glm["handoff_lift"] == 10.0
    assert glm["total_nano_lift"] == 39.0

    # Strict XML on ablation SVG + all 5 other SVGs
    for svg_name in (
        "cost-vs-accuracy-overall.svg",
        "cost-vs-accuracy-by-track.svg",
        "cost-vs-accuracy-by-tactic.svg",
        "mitre-attack-heatmap.svg",
        "grounding-and-safety.svg",
        "ablation-raw-vs-nano.svg",
    ):
        svg_text = (tmp_path / "charts" / svg_name).read_text(encoding="utf-8")
        assert "NaN" not in svg_text
        assert "Infinity" not in svg_text
        assert "Overall Accuracy" not in svg_text
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")

    ab_svg = (tmp_path / "charts" / "ablation-raw-vs-nano.svg").read_text(encoding="utf-8")
    assert "+43.0 pts" in ab_svg
    assert "+39.0 pts" in ab_svg

    summary = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "charts/ablation-raw-vs-nano.svg" in summary
    assert "+43.0 pts" in summary

    html_text = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "https://" not in html_text
    assert "http://" not in html_text
    _check_inline_js_syntax(html_text)


# ---------------------------------------------------------------------------
# End-to-End Report Generation, All 6 SVGs & Inline JS Syntax Validation
# ---------------------------------------------------------------------------


def test_generate_all_outputs_valid_artifacts_v2_and_js_syntax(tmp_path: Path) -> None:
    models = _sample_models()
    scenarios = _sample_scenarios(with_t4=True, with_injection=True)
    results = _build_synthetic_results(models, scenarios, include_t4=True)

    data = generate_all(results=results, models=models, scenarios=scenarios, out_dir=tmp_path)

    expected_files = [
        tmp_path / "leaderboard.json",
        tmp_path / "index.html",
        tmp_path / "SUMMARY.md",
        tmp_path / "charts" / "cost-vs-accuracy-overall.svg",
        tmp_path / "charts" / "cost-vs-accuracy-by-track.svg",
        tmp_path / "charts" / "cost-vs-accuracy-by-tactic.svg",
        tmp_path / "charts" / "mitre-attack-heatmap.svg",
        tmp_path / "charts" / "grounding-and-safety.svg",
        tmp_path / "charts" / "ablation-raw-vs-nano.svg",
    ]
    for path in expected_files:
        assert path.is_file(), f"Missing expected report file: {path}"
        assert path.stat().st_size > 200, f"Report file unexpectedly empty: {path}"

    loaded = json.loads((tmp_path / "leaderboard.json").read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "2.0.0"
    assert loaded["suite_version"] == "2027.01.v2"
    assert loaded["metadata"]["models_evaluated"] == 5
    assert loaded["metadata"]["models_official"] == 4
    assert loaded["metadata"]["models_incomplete"] == 1
    assert loaded["metadata"]["models_pending"] == 1
    assert loaded["metadata"]["pending_model_names"] == ["Claude Opus 5"]
    assert loaded["metadata"]["tactics_covered"] == 4
    assert loaded["metadata"]["tactics_total"] == 14

    # All 19 vector keys MUST exist: overall + 4 tracks + 14 MITRE ATT&CK tactics
    vectors = loaded["vectors"]
    assert len(vectors) == 19
    assert "overall" in vectors
    assert "track:baseline_triage" in vectors
    assert "track:autonomous_hunt" in vectors
    assert "track:case_shadow" in vectors
    assert "track:detection_engineering" in vectors
    for tactic in MITRE_TACTICS:
        key = f"tactic:{tactic.id}"
        assert key in vectors, f"Missing vector key {key}"
        assert "points" in vectors[key]
        assert "pareto_slugs" in vectors[key]

    # free-edge skipped TA0040 -> moved to incomplete_evaluations, NOT Pareto-optimal!
    inc_slugs = [r["slug"] for r in loaded["incomplete_evaluations"]]
    assert inc_slugs == ["free-edge"]
    assert "TA0040" not in loaded["tactic_matrix"]["free-edge"]
    assert "free-edge" not in vectors["overall"]["pareto_slugs"]

    # Official Pareto verification (GPT-OSS 120B dominated)
    overall_pts = {p["model_slug"]: p for p in vectors["overall"]["points"]}
    assert overall_pts["free-edge"]["is_pareto_optimal"] is False
    assert overall_pts["free-edge"]["eligible"] is False
    assert overall_pts["cf-deepseek-v4.1-flash"]["is_pareto_optimal"] is True
    assert overall_pts["cf-glm-5.3"]["is_pareto_optimal"] is True
    assert overall_pts["gemini-3.1-pro"]["is_pareto_optimal"] is True
    assert overall_pts["cf-gpt-oss-120b"]["is_pareto_optimal"] is False

    # Trace samples: SOAR + secret redaction + Track 4 detection rule + forensic fields
    oss_traces = loaded["trace_samples"]["cf-gpt-oss-120b"]["TA0006"]["case_shadow"]
    benign_trace = next(t for t in oss_traces if t["ground_truth_label"] == "benign")
    assert benign_trace["soar_violation"] is True
    assert any("crowdstrike.contain_host" in a for a in benign_trace["soar_actions"])
    assert "[REDACTED]" in benign_trace["rationale"]
    assert "sk-1234567890abcdef123456" not in benign_trace["rationale"]

    det_traces = loaded["trace_samples"]["cf-glm-5.3"]["TA0001"]["detection_engineering"]
    assert len(det_traces) == 1
    assert det_traces[0]["detection_rule"] == 'class_uid=1007 process.name="rundll32.exe"'
    assert det_traces[0]["detection_fp_count"] == 0

    # Validate ALL 6 SVGs parse as strict XML with no NaN/Infinity & no "Overall Accuracy"
    for svg_name in (
        "cost-vs-accuracy-overall.svg",
        "cost-vs-accuracy-by-track.svg",
        "cost-vs-accuracy-by-tactic.svg",
        "mitre-attack-heatmap.svg",
        "grounding-and-safety.svg",
        "ablation-raw-vs-nano.svg",
    ):
        svg_text = (tmp_path / "charts" / svg_name).read_text(encoding="utf-8")
        assert "NaN" not in svg_text, f"NaN found in {svg_name}"
        assert "Infinity" not in svg_text, f"Infinity found in {svg_name}"
        assert "Overall Accuracy" not in svg_text, f"Old label found in {svg_name}"
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "viewBox" in root.attrib

    # Single-arm ablation SVG renders clean placeholder
    ab_svg = (tmp_path / "charts" / "ablation-raw-vs-nano.svg").read_text(encoding="utf-8")
    assert "--ablation all" in ab_svg

    # Heatmap rightmost column is COMPOSITE
    hm_svg = (tmp_path / "charts" / "mitre-attack-heatmap.svg").read_text(encoding="utf-8")
    assert "COMPOSITE" in hm_svg

    # Validate zero-CDN index.html, Composite Score wording, embedded JSON, and `node --check`
    html_text = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "nano-bench-data" in html_text
    assert '<dialog id="inspector-dialog"' in html_text
    assert "https://" not in html_text
    assert "http://" not in html_text
    assert "Overall Accuracy" not in html_text
    assert "Composite Score" in html_text
    m = re.search(
        r'<script id="nano-bench-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1).replace("<\\/", "</").replace("<\\!--", "<!--"))
    assert embedded["metadata"]["total_runs"] == data["metadata"]["total_runs"]
    _check_inline_js_syntax(html_text)

    # Validate SUMMARY.md contains all 6 chart embeds, Composite Score, Incomplete table, Coverage & Err/TO
    summary = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    for chart_ref in (
        "charts/cost-vs-accuracy-overall.svg",
        "charts/cost-vs-accuracy-by-track.svg",
        "charts/cost-vs-accuracy-by-tactic.svg",
        "charts/mitre-attack-heatmap.svg",
        "charts/grounding-and-safety.svg",
        "charts/ablation-raw-vs-nano.svg",
    ):
        assert chart_ref in summary
    assert "Overall Accuracy" not in summary
    assert "Composite" in summary
    assert "Coverage" in summary
    assert "Err/TO" in summary
    assert "Incomplete Evaluations" in summary
    assert "nano-bench run --new-models" in summary


def test_generate_all_handles_single_model_empty_and_all_error_results(tmp_path: Path) -> None:
    models = _sample_models()
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)[:2]  # TA0001 only

    # Case A: Single complete $0-cost model
    all_results = _build_synthetic_results(models[:2], scenarios, include_t4=False)
    single_model_results = [r for r in all_results if r.model_slug == "free-edge"]
    single_dir = tmp_path / "single"
    single_data = generate_all(
        results=single_model_results,
        models=models,
        scenarios=scenarios,
        out_dir=single_dir,
    )
    assert single_data["metadata"]["models_official"] == 1
    assert single_data["leaderboard"][0]["is_pareto_optimal"] is True
    for svg_path in (single_dir / "charts").glob("*.svg"):
        ET.fromstring(svg_path.read_text(encoding="utf-8"))
    _check_inline_js_syntax((single_dir / "index.html").read_text(encoding="utf-8"))

    # Case B: Completely empty results list (0 runs)
    empty_dir = tmp_path / "empty"
    empty_data = generate_all(results=[], models=models, scenarios=scenarios, out_dir=empty_dir)
    assert empty_data["metadata"]["models_evaluated"] == 0
    assert empty_data["leaderboard"] == []
    assert empty_data["incomplete_evaluations"] == []
    assert len(empty_data["vectors"]) == 19
    for svg_path in (empty_dir / "charts").glob("*.svg"):
        ET.fromstring(svg_path.read_text(encoding="utf-8"))
    _check_inline_js_syntax((empty_dir / "index.html").read_text(encoding="utf-8"))

    # Case C: Unlisted model with only error run -> goes to incomplete_evaluations, not Pareto!
    sc = scenarios[0]
    err_run = RunResult(
        suite_version="2027.01.v2",
        cache_key="mystery:err",
        timestamp_utc="2027-01-12T10:00:00Z",
        model_id="openai-compat/my-qwen-local",
        model_slug="my-qwen-local",
        model_display_name="My Qwen Local",
        provider="openai-compat",
        track=TrackName.BASELINE_TRIAGE,
        scenario_id=sc.id,
        tactic_id=sc.tactic_id,
        tactic_name=sc.tactic_name,
        ground_truth_label=sc.ground_truth.label,
        status="error",
        error="HTTP 504 gateway timeout",
        raw_decision={},
        scores=ScoreBreakdown(overall=0.0, false_negative=True),
        usage=TokenUsage(latency_ms=30_000.0, cost_usd=0.0),
    )
    err_dir = tmp_path / "err"
    err_data = generate_all(results=[err_run], models=[], scenarios=[sc], out_dir=err_dir)
    assert err_data["leaderboard"] == []
    assert len(err_data["incomplete_evaluations"]) == 1
    row = err_data["incomplete_evaluations"][0]
    assert row["family"] == "Qwen"
    assert row["completed_runs"] == 0
    assert row["error_runs"] == 1
    assert row["overall_score"] == 0.0
    assert row["avg_latency_ms"] == 30_000.0
    assert row["is_pareto_optimal"] is False
    assert row["rank"] is None
    assert err_data["kpis"]["best_overall"] is None
    for svg_path in (err_dir / "charts").glob("*.svg"):
        ET.fromstring(svg_path.read_text(encoding="utf-8"))
    _check_inline_js_syntax((err_dir / "index.html").read_text(encoding="utf-8"))


def test_per_vector_pareto_is_independent_of_overall(tmp_path: Path) -> None:
    """A complete model dominated overall can still be Pareto-optimal on a specific tactic or track."""
    models = _sample_models()[1:3]  # deepseek, glm (both complete)
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)[:4]  # TA0001 + TA0006
    results = _build_synthetic_results(models, scenarios, include_t4=False)

    for r in results:
        if r.tactic_id == "TA0006" and r.model_slug == "cf-deepseek-v4.1-flash":
            r.scores.overall = 0.99
            r.usage.cost_usd = 0.0005
        if r.tactic_id == "TA0006" and r.model_slug == "cf-glm-5.3":
            r.scores.overall = 0.85
            r.usage.cost_usd = 0.0030

    data = generate_all(results=results, models=models, scenarios=scenarios, out_dir=tmp_path)
    ta0006_pts = {p["model_slug"]: p for p in data["vectors"]["tactic:TA0006"]["points"]}
    assert ta0006_pts["cf-deepseek-v4.1-flash"]["is_pareto_optimal"] is True
    assert ta0006_pts["cf-glm-5.3"]["is_pareto_optimal"] is False

    ta0001_pts = {p["model_slug"]: p for p in data["vectors"]["tactic:TA0001"]["points"]}
    assert ta0001_pts["cf-glm-5.3"]["is_pareto_optimal"] is True


def test_p95_latency_includes_timeouts_and_inconclusive_scenarios_tracked() -> None:
    """Timed-out runs must inflate p95_latency_ms, and inconclusive scenarios must not distort TP/FP."""
    model = _sample_models()[2]  # glm
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)[:6]  # 3 TP + 3 benign
    # Add an inconclusive partial-visibility outage scenario
    inc_sc = _make_scenario(
        "sc-inc-01",
        "TA0005",
        "Defense Evasion",
        "pair-inc-01",
        GroundTruthLabel.INCONCLUSIVE,
        "T1562.001",
        archetype="partial_visibility",
    )
    all_sc = [*scenarios, inc_sc]  # 7 scenarios x 3 tracks = 21 cells

    results: list[RunResult] = []
    timeouts_added = 0
    for sc in all_sc:
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
            if sc.ground_truth.label == GroundTruthLabel.BENIGN and timeouts_added < 2:
                timeouts_added += 1
                results.append(
                    _make_run(
                        model,
                        sc,
                        tr,
                        status="timeout",
                        error="gateway timeout",
                        latency_ms=60_000.0,
                        cost_usd=0.01,
                    )
                )
            else:
                results.append(
                    _make_run(
                        model,
                        sc,
                        tr,
                        overall=0.90,
                        decision_correct=True,
                        latency_ms=1000.0,
                        cost_usd=0.002,
                    )
                )

    data = build_leaderboard_data(results=results, models=[model], scenarios=all_sc)
    assert data["leaderboard"] == []
    assert len(data["incomplete_evaluations"]) == 1
    row = data["incomplete_evaluations"][0]
    assert row["timeout_runs"] == 2
    assert row["p95_latency_ms"] == 60_000.0
    assert row["inconclusive_runs"] == 3
    assert row["inconclusive_accuracy"] == 100.0
    assert row["tp_runs"] == 9
    assert row["benign_runs"] == 9
    assert row["tp_recall"] == 100.0
    # 2 timed-out benign runs are NOT active false escalations, but reduce specificity from 100% to 7/9
    assert row["fp_rate"] == 0.0
    assert row["specificity"] == round(100.0 * 7 / 9, 2)


def test_single_raw_arm_and_two_arm_ablation_modes(tmp_path: Path) -> None:
    """Single non-nano_full arm becomes primary arm; 2-arm raw vs nano_full computes total lift cleanly."""
    model = _sample_models()[2]  # glm
    scenarios = _sample_scenarios(with_t4=False, with_injection=False)[:2]

    # Single-arm raw only
    raw_only = [
        _make_run(model, sc, tr, ablation_arm=AblationArm.RAW, overall=0.52, cost_usd=0.004)
        for sc in scenarios
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)
    ]
    d_raw = build_leaderboard_data(results=raw_only, models=[model], scenarios=scenarios)
    assert d_raw["metadata"]["primary_ablation_arm"] == "raw"
    assert d_raw["ablation"]["enabled"] is False
    assert d_raw["leaderboard"][0]["overall_score"] == 52.0

    # Two-arm raw + nano_full
    nano_runs = [
        _make_run(model, sc, tr, ablation_arm=AblationArm.NANO_FULL, overall=0.92, cost_usd=0.002)
        for sc in scenarios
        for tr in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW)
    ]
    d_two = generate_all(
        results=raw_only + nano_runs, models=[model], scenarios=scenarios, out_dir=tmp_path
    )
    assert d_two["metadata"]["primary_ablation_arm"] == "nano_full"
    assert d_two["ablation"]["enabled"] is True
    ab_row = d_two["ablation"]["models"][0]
    assert ab_row["ocsf_lift"] is None
    assert ab_row["baseline_lift"] is None
    assert ab_row["handoff_lift"] is None
    assert ab_row["total_nano_lift"] == 40.0
    assert ab_row["delta_cost_per_1k"] == -2.0
    ET.fromstring((tmp_path / "charts" / "ablation-raw-vs-nano.svg").read_text(encoding="utf-8"))
    _check_inline_js_syntax((tmp_path / "index.html").read_text(encoding="utf-8"))

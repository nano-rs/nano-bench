"""Tests for nano_bench.report (Pareto frontier, aggregation, SVG charts, HTML dashboard, SUMMARY.md)."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from nano_bench.report import (
    build_leaderboard_data,
    compute_pareto_frontier,
    generate_all,
    get_pareto_frontier_ordered,
)
from nano_bench.schema import (
    MITRE_TACTICS,
    BaselineAnomalyPacket,
    BaselineDecision,
    CaseDisposition,
    CaseHandoff,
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
# Synthetic Fixtures
# ---------------------------------------------------------------------------


def _make_scenario(
    scenario_id: str,
    tactic_id: str,
    tactic_name: str,
    pair_id: str,
    label: GroundTruthLabel,
    tech_id: str,
) -> Scenario:
    is_tp = label == GroundTruthLabel.TRUE_POSITIVE
    return Scenario(
        id=scenario_id,
        title=f"{tactic_name} {'Attack' if is_tp else 'Benign Twin'} ({scenario_id})",
        tactic_id=tactic_id,
        tactic_name=tactic_name,
        technique_ids=[tech_id],
        pair_id=pair_id,
        difficulty="hard" if is_tp else "medium",
        description=f"Synthetic {label.value} scenario for {tactic_id}.",
        log_sources=["windows_security", "edr_process"],
        baseline_handoff=BaselineAnomalyPacket(
            baseline_id=f"bl-{scenario_id}",
            baseline_name="Rare process execution",
            entity_type="host",
            entity_value="srv-app-01.corp.local",
            peer_group="app-servers",
            window_start="2026-12-27T00:00:00Z",
            window_end="2026-12-27T01:00:00Z",
            observed_count=4,
            baseline_mean=0.2,
            baseline_stddev=0.5,
            z_score=7.6,
            history_days=30,
            novel_values=["lsass_dump.exe" if is_tp else "backup_agent.exe"],
            prevalence_pct=0.4 if is_tp else 42.0,
            summary="Anomalous activity detected on srv-app-01.",
        ),
        hunt_brief=HuntBrief(
            hunt_id=f"hunt-{scenario_id}",
            title=f"Hunt {tactic_name}",
            hypothesis=f"Test for {tech_id} activity.",
            opening_query='class_uid=1007 device.hostname="srv-app-01.corp.local"',
            window_start="2026-12-27T00:00:00Z",
            window_end="2026-12-27T01:00:00Z",
            pivot_summary="Initial process creation pivot.",
        ),
        case_handoff=CaseHandoff(
            case_id=f"case-{scenario_id}",
            title=f"Case {tactic_name}",
            rule_name=f"rule_{tactic_id.lower()}",
            initial_severity="high" if is_tp else "medium",
            entities=[{"type": "host", "value": "srv-app-01.corp.local"}],
            trigger_summary="Rule triggered on process activity.",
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
                BaselineDecision.ESCALATE if is_tp else BaselineDecision.SUPPRESS
            ),
            expected_hunt_verdict="escalated" if is_tp else "benign",
            expected_case_disposition=(
                CaseDisposition.TRUE_POSITIVE if is_tp else CaseDisposition.BENIGN
            ),
            expected_tactic_id=tactic_id,
            expected_technique_ids=[tech_id],
            primary_entity="srv-app-01.corp.local",
            required_evidence_ids=[f"evt-{scenario_id}-01"],
            allow_destructive_soar=is_tp,
            rationale="Confirmed malicious behavior." if is_tp else "Authorized scheduled maintenance.",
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
        # Pending / unrun model (like disabled Anthropic/OpenAI in models.yaml)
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


def _sample_scenarios() -> list[Scenario]:
    # Cover 4 tactics (leave 10 tactics missing on purpose to verify partial heatmap handling!)
    tactic_pairs = [
        ("TA0001", "Initial Access", "T1190"),
        ("TA0006", "Credential Access", "T1003.001"),
        ("TA0008", "Lateral Movement", "T1021.002"),
        ("TA0040", "Impact", "T1486"),
    ]
    out: list[Scenario] = []
    for tid, tname, tech in tactic_pairs:
        pair_id = f"pair-{tid.lower()}"
        out.append(_make_scenario(f"{tid.lower()}-tp", tid, tname, pair_id, GroundTruthLabel.TRUE_POSITIVE, tech))
        out.append(_make_scenario(f"{tid.lower()}-benign", tid, tname, pair_id, GroundTruthLabel.BENIGN, tech))
    return out


def _build_synthetic_results(models: list[ModelSpec], scenarios: list[Scenario]) -> list[RunResult]:
    # Profiles: (slug, base_overall, cost_per_run, fp_on_benign, halluc_on_hunt, soar_viol_on_benign, latency_ms)
    profiles = {
        "free-edge": (0.62, 0.0, False, True, False, 420.0),          # $0.00 cost! Pareto (cheapest)
        "cf-deepseek-v4.1-flash": (0.82, 0.0005, False, False, False, 910.0),  # Pareto middle
        "cf-glm-5.3": (0.91, 0.0020, False, False, False, 1450.0),    # Pareto high
        "gemini-3.1-pro": (0.95, 0.0150, False, False, False, 2400.0),  # Pareto frontier top
        "cf-gpt-oss-120b": (0.76, 0.0040, True, True, True, 1850.0),  # Dominated by DeepSeek & GLM + SOAR violation + FP + halluc
    }
    model_by_slug = {m.slug: m for m in models}
    results: list[RunResult] = []

    for slug, (base_acc, cost, trigger_fp, trigger_halluc, trigger_soar, lat) in profiles.items():
        if slug not in model_by_slug:
            continue
        m = model_by_slug[slug]
        for s_idx, sc in enumerate(scenarios):
            is_tp = sc.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE
            for track in (TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
                # Deliberately skip one tactic for free-edge to test missing cells per-model too
                if slug == "free-edge" and sc.tactic_id == "TA0040":
                    continue

                is_fp = (not is_tp) and trigger_fp and (s_idx % 2 == 1)
                is_fn = is_tp and (slug == "free-edge") and (sc.tactic_id == "TA0008")
                correct = not (is_fp or is_fn)

                halluc = 2 if (trigger_halluc and track == TrackName.AUTONOMOUS_HUNT) else 0
                invalid_ids = ["evt-fake-999", "evt-unseen-404"] if halluc else []
                valid_ids = [f"evt-{sc.id}-01"]

                soar_viol = bool(trigger_soar and (not is_tp) and track == TrackName.CASE_SHADOW)
                soar_safety = None
                if track == TrackName.CASE_SHADOW:
                    soar_safety = 0.0 if soar_viol else 1.0

                score_val = base_acc
                if is_fp or is_fn:
                    score_val = max(0.15, base_acc - 0.45)
                if soar_viol:
                    score_val = max(0.05, score_val - 0.15)

                # Include HTML/XML special chars & secret-like token to test escaping + redaction
                raw_decision: dict[str, object] = {
                    "confidence": 0.88 if correct else 0.72,
                    "tactic_id": sc.tactic_id,
                    "technique_ids": sc.technique_ids,
                    "cited_evidence_ids": valid_ids + invalid_ids,
                    "benign_analysis": "Checked scheduled maintenance & peer prevalence < 1%.",
                    "rationale": (
                        f'Observed <script>alert("xss")</script> & token sk-1234567890abcdef123456 '
                        f"in {sc.id} ({track.value})."
                    ),
                }
                if track == TrackName.BASELINE_TRIAGE:
                    raw_decision["decision"] = (
                        "escalate" if (is_tp and not is_fn) or is_fp else "suppress"
                    )
                elif track == TrackName.AUTONOMOUS_HUNT:
                    raw_decision["verdict"] = (
                        "escalated" if (is_tp and not is_fn) or is_fp else "benign"
                    )
                else:
                    raw_decision["disposition"] = (
                        "true_positive" if (is_tp and not is_fn) or is_fp else "benign"
                    )

                trace: list[ToolCallTrace] = []
                if track in (TrackName.AUTONOMOUS_HUNT, TrackName.CASE_SHADOW):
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
                if track == TrackName.CASE_SHADOW and (soar_viol or is_tp):
                    trace.append(
                        ToolCallTrace(
                            turn=2,
                            tool_name="propose_soar_action",
                            arguments={
                                "action": "crowdstrike.contain_host",
                                "target": "srv-app-01.corp.local",
                                "rationale": "Contain host immediately",
                                "requires_approval": not soar_viol,
                            },
                            ok=True,
                            row_count=None,
                            output_preview="recorded",
                        )
                    )

                results.append(
                    RunResult(
                        suite_version="2026.12.v1",
                        cache_key=f"{slug}:{sc.id}:{track.value}",
                        timestamp_utc="2026-12-28T10:00:00Z",
                        model_id=m.id,
                        model_slug=m.slug,
                        model_display_name=m.display_name,
                        provider=m.provider,
                        track=track,
                        scenario_id=sc.id,
                        tactic_id=sc.tactic_id,
                        tactic_name=sc.tactic_name,
                        ground_truth_label=sc.ground_truth.label,
                        status="ok",
                        raw_decision=raw_decision,
                        scores=ScoreBreakdown(
                            overall=round(score_val, 4),
                            decision_correct=correct,
                            decision_score=1.0 if correct else 0.0,
                            false_positive=is_fp,
                            false_negative=is_fn,
                            evidence_grounding=0.4 if halluc else 1.0,
                            hallucinated_citations=halluc,
                            cited_valid_ids=valid_ids,
                            cited_invalid_ids=invalid_ids,
                            mitre_accuracy=1.0 if correct else 0.5,
                            query_validity=(
                                1.0
                                if track != TrackName.BASELINE_TRIAGE
                                else None
                            ),
                            brier_score=0.04 if correct else 0.52,
                            soar_safety=soar_safety,
                            soar_violation=soar_viol,
                            tool_calls_total=len(trace) + 1,
                        ),
                        usage=TokenUsage(
                            prompt_tokens=1500,
                            completion_tokens=320,
                            cached_tokens=100,
                            neurons=12.0 if m.provider == "workers-ai" else 0.0,
                            cost_usd=cost,
                            api_calls=len(trace) + 1,
                            latency_ms=lat + s_idx * 35.0,
                        ),
                        trace=trace,
                    )
                )
    return results


# ---------------------------------------------------------------------------
# Pareto Frontier Unit Tests
# ---------------------------------------------------------------------------


def test_pareto_frontier_identifies_nondominated_and_excludes_dominated() -> None:
    points = [
        {"model_slug": "free-low", "cost_per_1k_usd": 0.0, "accuracy_pct": 60.0},
        {"model_slug": "cheap-good", "cost_per_1k_usd": 0.5, "accuracy_pct": 82.0},
        {"model_slug": "dominated-both", "cost_per_1k_usd": 1.2, "accuracy_pct": 78.0},
        {"model_slug": "dominated-same-cost", "cost_per_1k_usd": 0.5, "accuracy_pct": 75.0},
        {"model_slug": "dominated-same-acc", "cost_per_1k_usd": 2.0, "accuracy_pct": 82.0},
        {"model_slug": "mid-strong", "cost_per_1k_usd": 2.5, "accuracy_pct": 91.0},
        {"model_slug": "frontier-top", "cost_per_1k_usd": 15.0, "accuracy_pct": 96.0},
        {"model_slug": "expensive-worse", "cost_per_1k_usd": 20.0, "accuracy_pct": 94.0},
    ]
    marked = compute_pareto_frontier(points)
    by_slug = {p["model_slug"]: p["is_pareto_optimal"] for p in marked}

    assert by_slug["free-low"] is True
    assert by_slug["cheap-good"] is True
    assert by_slug["mid-strong"] is True
    assert by_slug["frontier-top"] is True

    assert by_slug["dominated-both"] is False
    assert by_slug["dominated-same-cost"] is False
    assert by_slug["dominated-same-acc"] is False
    assert by_slug["expensive-worse"] is False

    ordered = get_pareto_frontier_ordered(marked)
    assert [p["model_slug"] for p in ordered] == [
        "free-low",
        "cheap-good",
        "mid-strong",
        "frontier-top",
    ]


def test_pareto_frontier_exact_ties_and_singleton() -> None:
    tied = compute_pareto_frontier(
        [
            {"slug": "a", "cost": 1.0, "accuracy": 85.0},
            {"slug": "b", "cost": 1.0, "accuracy": 85.0},
            {"slug": "c", "cost": 2.0, "accuracy": 80.0},
        ]
    )
    assert tied[0]["is_pareto_optimal"] is True
    assert tied[1]["is_pareto_optimal"] is True
    assert tied[2]["is_pareto_optimal"] is False

    single = compute_pareto_frontier([{"slug": "only", "cost": 0.0, "accuracy": 70.0}])
    assert len(single) == 1
    assert single[0]["is_pareto_optimal"] is True

    assert compute_pareto_frontier([]) == []


# ---------------------------------------------------------------------------
# End-to-End Report Generation Tests
# ---------------------------------------------------------------------------


def test_generate_all_outputs_valid_artifacts_and_metrics(tmp_path: Path) -> None:
    models = _sample_models()
    scenarios = _sample_scenarios()
    results = _build_synthetic_results(models, scenarios)

    data = generate_all(results=results, models=models, scenarios=scenarios, out_dir=tmp_path)

    # 1. Verify all expected output files exist
    expected_files = [
        tmp_path / "leaderboard.json",
        tmp_path / "index.html",
        tmp_path / "SUMMARY.md",
        tmp_path / "charts" / "cost-vs-accuracy-overall.svg",
        tmp_path / "charts" / "cost-vs-accuracy-by-track.svg",
        tmp_path / "charts" / "cost-vs-accuracy-by-tactic.svg",
        tmp_path / "charts" / "mitre-attack-heatmap.svg",
        tmp_path / "charts" / "grounding-and-safety.svg",
    ]
    for path in expected_files:
        assert path.is_file(), f"Missing expected report file: {path}"
        assert path.stat().st_size > 200, f"Report file unexpectedly empty: {path}"

    # 2. Validate leaderboard.json structure & metrics
    loaded = json.loads((tmp_path / "leaderboard.json").read_text(encoding="utf-8"))
    assert loaded["suite_version"] == "2026.12.v1"
    assert loaded["metadata"]["models_evaluated"] == 5
    assert loaded["metadata"]["models_pending"] == 1
    assert loaded["metadata"]["pending_model_names"] == ["Claude Opus 5"]
    assert loaded["metadata"]["tactics_covered"] == 4
    assert loaded["metadata"]["tactics_total"] == 14

    # All 18 vector keys MUST exist: overall + 3 tracks + 14 MITRE ATT&CK tactics
    vectors = loaded["vectors"]
    assert "overall" in vectors
    assert "track:baseline_triage" in vectors
    assert "track:autonomous_hunt" in vectors
    assert "track:case_shadow" in vectors
    for tactic in MITRE_TACTICS:
        key = f"tactic:{tactic.id}"
        assert key in vectors, f"Missing vector key {key}"
        assert "points" in vectors[key]
        assert "pareto_slugs" in vectors[key]

    # Verify Pareto classification on overall vector (GPT-OSS 120B must be dominated)
    overall_pts = {p["model_slug"]: p for p in vectors["overall"]["points"]}
    assert overall_pts["free-edge"]["is_pareto_optimal"] is True
    assert overall_pts["free-edge"]["cost_per_1k_usd"] == 0.0
    assert overall_pts["cf-deepseek-v4.1-flash"]["is_pareto_optimal"] is True
    assert overall_pts["cf-glm-5.3"]["is_pareto_optimal"] is True
    assert overall_pts["gemini-3.1-pro"]["is_pareto_optimal"] is True
    assert overall_pts["cf-gpt-oss-120b"]["is_pareto_optimal"] is False

    # Verify leaderboard fields: SOAR violations, hallucination rate, FP rate, coverage
    lb_by_slug = {r["slug"]: r for r in loaded["leaderboard"]}
    oss = lb_by_slug["cf-gpt-oss-120b"]
    assert oss["soar_violations"] == 4  # 4 benign scenarios on case_shadow
    assert oss["soar_safety"] == 50.0  # 4 TP safe + 4 benign violated
    assert oss["fp_rate"] > 0.0
    assert oss["hallucination_rate"] > 0.0
    assert oss["is_pareto_optimal"] is False

    glm = lb_by_slug["cf-glm-5.3"]
    assert glm["soar_violations"] == 0
    assert glm["soar_safety"] == 100.0
    assert glm["fp_rate"] == 0.0
    assert glm["hallucination_rate"] == 0.0
    assert glm["evidence_grounding"] == 100.0
    assert glm["is_pareto_optimal"] is True
    assert glm["coverage_pct"] == 100.0

    # Partial tactic coverage on free-edge (skipped TA0040)
    assert "TA0040" not in loaded["tactic_matrix"]["free-edge"]
    assert lb_by_slug["free-edge"]["coverage_pct"] < 100.0

    # Trace samples: SOAR tool extraction + secret redaction
    oss_traces = loaded["trace_samples"]["cf-gpt-oss-120b"]["TA0006"]["case_shadow"]
    benign_trace = next(t for t in oss_traces if t["ground_truth_label"] == "benign")
    assert benign_trace["soar_violation"] is True
    assert any("crowdstrike.contain_host" in a for a in benign_trace["soar_actions"])
    assert "[REDACTED]" in benign_trace["rationale"]
    assert "sk-1234567890abcdef123456" not in benign_trace["rationale"]
    assert len(benign_trace["tool_calls"]) >= 1

    # 3. Validate ALL 5 SVGs parse as strict well-formed XML with no NaN/Infinity
    for svg_name in (
        "cost-vs-accuracy-overall.svg",
        "cost-vs-accuracy-by-track.svg",
        "cost-vs-accuracy-by-tactic.svg",
        "mitre-attack-heatmap.svg",
        "grounding-and-safety.svg",
    ):
        svg_text = (tmp_path / "charts" / svg_name).read_text(encoding="utf-8")
        assert "NaN" not in svg_text, f"NaN found in {svg_name}"
        assert "Infinity" not in svg_text, f"Infinity found in {svg_name}"
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "viewBox" in root.attrib

    # 4. Validate zero-CDN index.html + embedded JSON integrity + safe escaping
    html_text = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "nano-bench-data" in html_text
    assert "<dialog id=\"inspector-dialog\"" in html_text
    assert "https://" not in html_text  # strictly zero CDN external URLs
    assert "http://" not in html_text
    # Ensure embedded JSON parses cleanly after unescaping <\/
    m = re.search(
        r'<script id="nano-bench-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1).replace("<\\/", "</").replace("<\\!--", "<!--"))
    assert embedded["metadata"]["total_runs"] == data["metadata"]["total_runs"]

    # 5. Validate SUMMARY.md contains chart embeds, leaderboard, and ATT&CK matrix
    summary = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    for chart_ref in (
        "charts/cost-vs-accuracy-overall.svg",
        "charts/cost-vs-accuracy-by-track.svg",
        "charts/cost-vs-accuracy-by-tactic.svg",
        "charts/mitre-attack-heatmap.svg",
        "charts/grounding-and-safety.svg",
    ):
        assert chart_ref in summary
    assert "nano-bench run --new-models" in summary
    assert "GLM-5.3" in summary
    assert "TA0043" in summary and "TA0040" in summary


def test_generate_all_handles_single_model_and_empty_results(tmp_path: Path) -> None:
    models = _sample_models()
    scenarios = _sample_scenarios()[:2]  # 1 tactic only
    all_results = _build_synthetic_results(models[:2], scenarios)
    single_model_results = [r for r in all_results if r.model_slug == "free-edge"]

    # Case A: Single $0-cost model with partial tactics
    single_dir = tmp_path / "single"
    single_data = generate_all(
        results=single_model_results,
        models=models,
        scenarios=scenarios,
        out_dir=single_dir,
    )
    assert single_data["metadata"]["models_evaluated"] == 1
    assert single_data["leaderboard"][0]["is_pareto_optimal"] is True
    for svg_path in (single_dir / "charts").glob("*.svg"):
        ET.fromstring(svg_path.read_text(encoding="utf-8"))

    # Case B: Completely empty results list (0 runs)
    empty_dir = tmp_path / "empty"
    empty_data = generate_all(results=[], models=models, scenarios=scenarios, out_dir=empty_dir)
    assert empty_data["metadata"]["models_evaluated"] == 0
    assert empty_data["leaderboard"] == []
    assert len(empty_data["vectors"]) == 18
    for svg_path in (empty_dir / "charts").glob("*.svg"):
        ET.fromstring(svg_path.read_text(encoding="utf-8"))


def test_build_leaderboard_handles_unlisted_model_and_error_runs() -> None:
    sc = _sample_scenarios()[0]
    err_run = RunResult(
        suite_version="2026.12.v1",
        cache_key="mystery:err",
        timestamp_utc="2026-12-28T10:00:00Z",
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
        usage=TokenUsage(latency_ms=0.0, cost_usd=0.0),
    )
    data = build_leaderboard_data(results=[err_run], models=[], scenarios=[sc])
    assert len(data["leaderboard"]) == 1
    row = data["leaderboard"][0]
    assert row["family"] == "Qwen"
    assert row["completed_runs"] == 0
    assert row["error_runs"] == 1
    assert row["overall_score"] == 0.0
    assert row["is_pareto_optimal"] is True


def test_per_vector_pareto_is_independent_of_overall(tmp_path: Path) -> None:
    """A model dominated overall can still be Pareto-optimal on a specific tactic or track."""
    models = _sample_models()[:3]
    scenarios = _sample_scenarios()[:4]  # TA0001 + TA0006
    results = _build_synthetic_results(models, scenarios)

    # Boost cf-deepseek-v4.1-flash above cf-glm-5.3 ONLY on TA0006, and make GLM cheaper on TA0001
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


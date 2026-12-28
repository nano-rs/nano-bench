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
)
from nano_bench.cli import _select_models, _select_tracks, build_parser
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
from nano_bench.query_engine import OcsfQueryEngine, validate_readonly_sql
from nano_bench.schema import (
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
    suite_version: str = "2026.12.v1",
    status: str = "ok",
    error: str | None = None,
) -> RunResult:
    return RunResult(
        suite_version=suite_version,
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
        raw_decision={"decision": "escalate"},
        scores=ScoreBreakdown(overall=0.95, decision_correct=True, decision_score=1.0),
        usage=TokenUsage(prompt_tokens=500, completion_tokens=150, cost_usd=0.001, api_calls=1),
    )


# ── 1. Cache Tests ──────────────────────────────────────────────────────────────


class TestResultCache:
    def test_compute_cache_key_deterministic_and_sensitive(self) -> None:
        k1 = compute_cache_key("2026.12.v1", "m1", TrackName.BASELINE_TRIAGE, "sc1", "ph1", "sh1")
        k2 = compute_cache_key("2026.12.v1", "m1", "baseline_triage", "sc1", "ph1", "sh1")
        assert k1 == k2
        assert len(k1) == 16
        assert all(c in "0123456789abcdef" for c in k1)

        assert k1 != compute_cache_key("2026.12.v2", "m1", "baseline_triage", "sc1", "ph1", "sh1")
        assert k1 != compute_cache_key("2026.12.v1", "m2", "baseline_triage", "sc1", "ph1", "sh1")
        assert k1 != compute_cache_key("2026.12.v1", "m1", "autonomous_hunt", "sc1", "ph1", "sh1")
        assert k1 != compute_cache_key("2026.12.v1", "m1", "baseline_triage", "sc1", "ph2", "sh1")
        assert k1 != compute_cache_key("2026.12.v1", "m1", "baseline_triage", "sc1", "ph1", "sh2")

    def test_atomic_put_get_and_path_layout(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        scenario = _make_scenario()
        key = compute_cache_key("2026.12.v1", model.id, TrackName.CASE_SHADOW, scenario.id, "p", "s")
        rr = _make_run_result(model, TrackName.CASE_SHADOW, scenario, key)

        saved_path = cache.put(rr)
        expected_path = (
            tmp_path / "results" / "2026.12.v1" / "cf-glm-5.3" / "case_shadow" / "ta0006-tp-01.json"
        )
        assert saved_path == expected_path
        assert expected_path.is_file()
        # No stray temp files left behind
        assert list(expected_path.parent.glob("*.tmp")) == []

        loaded = cache.get("2026.12.v1", model.slug, TrackName.CASE_SHADOW, scenario.id, key)
        assert loaded is not None
        assert loaded.cache_key == key
        assert loaded.scores.overall == 0.95

        # Mismatched cache key returns None
        assert cache.get("2026.12.v1", model.slug, TrackName.CASE_SHADOW, scenario.id, "deadbeef") is None

    def test_failed_runs_retry_and_are_not_reused(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        scenario = _make_scenario()
        prompt_hashes = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v1")}
        scenario_hashes = {scenario.id: hash_scenario(scenario)}
        key = compute_cache_key(
            "2026.12.v1",
            model.id,
            TrackName.BASELINE_TRIAGE,
            scenario.id,
            prompt_hashes[TrackName.BASELINE_TRIAGE],
            scenario_hashes[scenario.id],
        )

        failed = _make_run_result(
            model, TrackName.BASELINE_TRIAGE, scenario, key, status="error", error="HTTP 503"
        )
        cache.put(failed)

        # Direct get rejects non-ok status
        assert cache.get("2026.12.v1", model.slug, TrackName.BASELINE_TRIAGE, scenario.id, key) is None

        # plan_pending schedules failed cell for retry (both normal and new_models_only)
        pending, cached = cache.plan_pending(
            models=[model],
            tracks=[TrackName.BASELINE_TRIAGE],
            scenarios=[scenario],
            suite_version="2026.12.v1",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            new_models_only=True,
            force=False,
        )
        assert len(pending) == 1
        assert len(cached) == 0

    def test_new_models_only_skips_cached_and_runs_only_new_and_failed(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        m_existing = _make_model(model_id="workers-ai/@cf/zai-org/glm-5.3", slug="cf-glm-5.3")
        m_partial = _make_model(model_id="workers-ai/@cf/qwen/qwen3.8-27b", slug="cf-qwen-3.8-27b")
        m_new_claude = _make_model(
            model_id="anthropic/claude-sonnet-5",
            slug="claude-sonnet-5",
            display_name="Claude Sonnet 5",
            provider="anthropic",
            family="Claude",
        )
        sc1 = _make_scenario("sc-1")
        sc2 = _make_scenario("sc-2")
        tracks = [TrackName.BASELINE_TRIAGE, TrackName.AUTONOMOUS_HUNT]
        prompt_hashes = {t: hash_text(f"p-{t.value}") for t in tracks}
        scenario_hashes = {sc.id: hash_scenario(sc) for sc in (sc1, sc2)}

        # Fully cache m_existing (4 ok cells)
        for t in tracks:
            for sc in (sc1, sc2):
                k = compute_cache_key(
                    "2026.12.v1", m_existing.id, t, sc.id, prompt_hashes[t], scenario_hashes[sc.id]
                )
                cache.put(_make_run_result(m_existing, t, sc, k, status="ok"))

        # Partially cache m_partial: sc1 baseline ok, sc2 baseline error, hunt missing
        k_ok = compute_cache_key(
            "2026.12.v1",
            m_partial.id,
            TrackName.BASELINE_TRIAGE,
            sc1.id,
            prompt_hashes[TrackName.BASELINE_TRIAGE],
            scenario_hashes[sc1.id],
        )
        cache.put(_make_run_result(m_partial, TrackName.BASELINE_TRIAGE, sc1, k_ok, status="ok"))
        k_err = compute_cache_key(
            "2026.12.v1",
            m_partial.id,
            TrackName.BASELINE_TRIAGE,
            sc2.id,
            prompt_hashes[TrackName.BASELINE_TRIAGE],
            scenario_hashes[sc2.id],
        )
        cache.put(
            _make_run_result(
                m_partial, TrackName.BASELINE_TRIAGE, sc2, k_err, status="error", error="timeout"
            )
        )

        # Plan with new_models_only=True
        pending, cached = cache.plan_pending(
            models=[m_existing, m_partial, m_new_claude],
            tracks=tracks,
            scenarios=[sc1, sc2],
            suite_version="2026.12.v1",
            prompt_hashes=prompt_hashes,
            scenario_hashes=scenario_hashes,
            new_models_only=True,
            force=False,
        )

        # 5 valid ok cached cells (4 for m_existing + 1 for m_partial)
        assert len(cached) == 5
        assert {c.model_slug for c in cached} == {"cf-glm-5.3", "cf-qwen-3.8-27b"}
        # Pending: 0 for m_existing, 3 for m_partial (1 failed + 2 missing), 4 for m_new_claude = 7
        assert len(pending) == 7
        assert all(w.model.slug != "cf-glm-5.3" for w in pending)
        assert sum(1 for w in pending if w.model.slug == "claude-sonnet-5") == 4
        assert sum(1 for w in pending if w.model.slug == "cf-qwen-3.8-27b") == 3

    def test_cache_invalidates_on_prompt_or_scenario_hash_change(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        scenario = _make_scenario()
        p1 = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v1")}
        s1 = {scenario.id: hash_text("scenario-v1")}

        k1 = compute_cache_key(
            "2026.12.v1",
            model.id,
            TrackName.BASELINE_TRIAGE,
            scenario.id,
            p1[TrackName.BASELINE_TRIAGE],
            s1[scenario.id],
        )
        cache.put(_make_run_result(model, TrackName.BASELINE_TRIAGE, scenario, k1))

        # Prompt hash changed -> cache invalidated
        p2 = {TrackName.BASELINE_TRIAGE: hash_text("prompt-v2")}
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2026.12.v1", p2, s1
        )
        assert len(pending) == 1
        assert len(cached) == 0

        # Scenario hash changed -> cache invalidated
        s2 = {scenario.id: hash_text("scenario-v2")}
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2026.12.v1", p1, s2
        )
        assert len(pending) == 1
        assert len(cached) == 0

        # force=True bypasses cache even when hashes match
        pending, cached = cache.plan_pending(
            [model], [TrackName.BASELINE_TRIAGE], [scenario], "2026.12.v1", p1, s1, force=True
        )
        assert len(pending) == 1
        assert len(cached) == 0

    def test_load_all_filters_suite_version_and_ignores_corrupt_json(self, tmp_path: Path) -> None:
        cache = ResultCache(tmp_path / "results")
        model = _make_model()
        sc = _make_scenario()
        cache.put(_make_run_result(model, TrackName.BASELINE_TRIAGE, sc, "a" * 16, suite_version="v1"))
        cache.put(_make_run_result(model, TrackName.BASELINE_TRIAGE, sc, "b" * 16, suite_version="v2"))

        corrupt = tmp_path / "results" / "v1" / "cf-glm-5.3" / "baseline_triage" / "corrupt.json"
        corrupt.write_text("{not valid json", encoding="utf-8")

        assert len(cache.load_all("v1")) == 1
        assert len(cache.load_all("v2")) == 1
        assert len(cache.load_all(None)) == 2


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

            # OR + parentheses + numeric port
            res_or = eng.search_npl("(dst_port=53 OR dst_port=443) AND actor.user.name=jdoe")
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

            # table
            res_table = eng.search_npl('actor.user.name="jdoe" | sort -timestamp | table id, metadata.log_source, dst_port')
            assert res_table.ok
            assert list(res_table.rows[0].keys()) == ["id", "metadata.log_source", "dst_port"]
            assert res_table.rows[0]["id"] == "evt-003"
            assert res_table.rows[0]["dst_port"] == 443

            # Unsupported pipe returns clean error
            res_bad = eng.search_npl("* | eval foo=1")
            assert not res_bad.ok
            assert "Unsupported" in (res_bad.error or "")

            # Empty query matches all events; stats without `by`; multi-agg with dc()
            res_empty = eng.search_npl("")
            assert res_empty.ok
            assert res_empty.total_matched == 5

            res_total = eng.search_npl("* | stats count")
            assert res_total.ok
            assert res_total.rows == [{"count": 5}]

            res_dc = eng.search_npl("* | stats count, dc(src_ip) as unique_ips by metadata.log_source | sort -count")
            assert res_dc.ok
            cs_row = next(r for r in res_dc.rows if r["metadata.log_source"] == "crowdstrike")
            assert cs_row["count"] == 2
            assert cs_row["unique_ips"] == 2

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
            # Verify table integrity untouched
            check = eng.run_sql("SELECT COUNT(*) AS n FROM ocsf_events")
            assert check.ok and check.rows[0]["n"] == 5

        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)

    def test_seen_event_ids_grounding_and_context_tools(self) -> None:
        edr = {"host": "wkst-fin-04", "sensor_status": "online", "isolated": False}
        with OcsfQueryEngine(_sample_events(), edr_context=edr) as eng:
            assert eng.valid_event_ids == {"evt-001", "evt-002", "evt-003", "evt-004", "evt-005"}
            assert eng.seen_event_ids == set()

            # Query only evt-001 via nPL
            r1 = eng.search_npl("process.name=powershell.exe")
            assert r1.ok
            assert eng.seen_event_ids == {"evt-001"}

            # Query evt-004 via SQL
            r2 = eng.run_sql('SELECT id FROM events WHERE "api.operation" = \'AssumeRole\'')
            assert r2.ok
            assert eng.seen_event_ids == {"evt-001", "evt-004"}

            # Prevalence check for jdoe (3/5 = 60%)
            prev = eng.get_prevalence("actor.user.name", "jdoe")
            assert prev["count"] == 3
            assert prev["total_events"] == 5
            assert prev["percentage"] == 60.0
            assert prev["prevalence_pct"] == 60.0
            assert set(prev["sample_event_ids"]) == {"evt-001", "evt-002", "evt-003"}
            assert {"evt-001", "evt-002", "evt-003"}.issubset(eng.seen_event_ids)
            assert "evt-005" not in eng.seen_event_ids

            # Entity history for asmith records evt-005
            hist = eng.get_entity_history("asmith")
            assert hist["event_count"] == 1
            assert hist["event_ids"] == ["evt-005"]
            assert hist["log_sources"] == ["crowdstrike"]
            assert "evt-005" in eng.seen_event_ids

            # EDR context snapshot
            ctx = eng.get_edr_context()
            assert ctx == edr
            ctx["isolated"] = True
            assert eng.get_edr_context()["isolated"] is False  # returns defensive copy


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
        assert "reasoning_effort" not in payload_g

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

        # 2. Anthropic & OpenAI via CF GW BYOK (no provider key -> /compat/chat/completions, no Authorization)
        byok_gw = GatewayClient(
            ProviderConfig(
                cloudflare_ai_gateway_url="https://gateway.ai.cloudflare.com/v1/acc/gw",
                cf_aig_auth_token="cf-tok",
            )
        )
        r_ant_byok = byok_gw._resolve_route(claude)
        assert r_ant_byok.url == "https://gateway.ai.cloudflare.com/v1/acc/gw/compat/chat/completions"
        assert r_ant_byok.wire_model == "anthropic/claude-sonnet-5"
        assert "Authorization" not in r_ant_byok.headers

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
    def test_models_yaml_loads_and_cli_parses_subcommands(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        models_yaml = repo_root / "models.yaml"
        reg = load_model_registry(models_yaml)
        assert reg.suite_version == "2026.12.v1"
        assert len(reg.models) >= 15

        enabled = _select_models(reg.models, None, include_disabled=False)
        all_models = _select_models(reg.models, None, include_disabled=True)
        assert len(enabled) < len(all_models)

        explicit_disabled = _select_models(reg.models, "claude-opus-5", include_disabled=False)
        assert [m.slug for m in explicit_disabled] == ["claude-opus-5"]

        assert _select_tracks("baseline_triage,case_shadow") == [
            TrackName.BASELINE_TRIAGE,
            TrackName.CASE_SHADOW,
        ]

        parser = build_parser()
        ns = parser.parse_args(["run", "--new-models", "--auto-probe", "--mock", "--no-report"])
        assert ns.command == "run"
        assert ns.new_models is True
        assert ns.auto_probe is True
        assert ns.mock is True
        assert ns.no_report is True

        rc = cli_main(["list-models", "--models-file", str(models_yaml)])
        assert rc == 0

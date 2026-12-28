"""Validation test suite for nano-bench v2 OCSF 1.10.0 scenarios under `scenarios_v2/`."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nano_bench.query_engine import OcsfQueryEngine
from nano_bench.scenarios.loader import check_scenario_leakage, load_scenarios
from nano_bench.schema import (
    MITRE_TACTIC_BY_ID,
    MITRE_TACTICS,
    AblationArm,
    BaselineDecision,
    CaseDisposition,
    GroundTruthLabel,
    Scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_V2_DIR = REPO_ROOT / "scenarios_v2"

VALID_OCSF_CLASS_TO_CATEGORY: dict[int, int] = {
    1001: 1,
    1005: 1,
    1006: 1,
    1007: 1,
    2004: 2,
    3001: 3,
    3002: 3,
    3003: 3,
    4001: 4,
    4002: 4,
    4003: 4,
    6003: 6,
    201001: 1,
    201002: 1,
}

_LEAKY_EVENT_ID_RE = re.compile(
    r"(?i)(?:(?:^|[-_])(tp|bn|benign|malicious|false_positive|true_positive|inconclusive)(?:[-_]|$)|ta00\d{2})"
)
_TIER0_CRITICAL_HOSTS: frozenset[str] = frozenset({"dc-prod-01", "core-payment-db-01"})


@pytest.fixture(scope="module")
def raw_v2_scenarios() -> list[Scenario]:
    assert SCENARIOS_V2_DIR.is_dir(), f"Missing scenarios_v2 directory: {SCENARIOS_V2_DIR}"
    scenarios = load_scenarios(SCENARIOS_V2_DIR, materialize=False)
    assert len(scenarios) >= 8, f"Expected at least 8 v2 scenarios, found {len(scenarios)}"
    return scenarios


@pytest.fixture(scope="module")
def materialized_v2_scenarios() -> list[Scenario]:
    assert SCENARIOS_V2_DIR.is_dir(), f"Missing scenarios_v2 directory: {SCENARIOS_V2_DIR}"
    scenarios = load_scenarios(SCENARIOS_V2_DIR, materialize=True)
    assert len(scenarios) >= 8, f"Expected at least 8 v2 scenarios, found {len(scenarios)}"
    return scenarios


def _extract_ips(events: list[dict[str, Any]]) -> set[str]:
    ips: set[str] = set()
    for ev in events:
        for key in ("src_endpoint.ip", "dst_endpoint.ip"):
            val = ev.get(key)
            if isinstance(val, str) and val.strip():
                ips.add(val.strip().lower())
    return ips


def _extract_hosts(events: list[dict[str, Any]]) -> set[str]:
    hosts: set[str] = set()
    for ev in events:
        for key in ("device.hostname", "src_endpoint.hostname"):
            val = ev.get(key)
            if isinstance(val, str) and val.strip():
                hosts.add(val.strip().lower())
    return hosts


def test_v2_load_and_auto_materialization_chronological(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """Every v2 scenario auto-materializes to >= 350 chronologically sorted events."""
    seen_scenario_ids: set[str] = set()
    for sc in materialized_v2_scenarios:
        assert sc.id not in seen_scenario_ids, f"Duplicate scenario id: {sc.id}"
        seen_scenario_ids.add(sc.id)
        assert sc.tactic_id in MITRE_TACTIC_BY_ID
        assert sc.tactic_name == MITRE_TACTIC_BY_ID[sc.tactic_id].name
        assert sc.noise_seed is not None and sc.noise_event_count >= 350
        assert len(sc.events) >= 350, (
            f"{sc.id}: expected >= 350 materialized events, got {len(sc.events)}"
        )

        times = [int(ev.get("time") or 0) for ev in sc.events]
        assert times == sorted(times), f"{sc.id}: materialized events are not chronological"


def test_v2_zero_leakage_across_all_scenarios(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """Every materialized v2 scenario must pass check_scenario_leakage with zero violations."""
    for sc in materialized_v2_scenarios:
        violations = check_scenario_leakage(sc)
        assert violations == [], f"{sc.id}: leakage violations: {violations}"


def test_v2_opaque_event_ids_and_ocsf_invariants(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """Validate locally & globally unique opaque event IDs, OCSF schema, and evidence chains."""
    global_event_ids: dict[str, str] = {}

    for sc in materialized_v2_scenarios:
        local_ids: set[str] = set()
        for ev in sc.events:
            eid = ev.get("id")
            assert isinstance(eid, str) and eid.strip(), f"{sc.id}: missing event id"
            assert not _LEAKY_EVENT_ID_RE.search(eid), f"{sc.id}: non-opaque event id {eid!r}"
            assert eid not in local_ids, f"{sc.id}: duplicate local event id {eid!r}"
            assert eid not in global_event_ids, (
                f"Duplicate global event id {eid!r} across {global_event_ids[eid]} and {sc.id}"
            )
            local_ids.add(eid)
            global_event_ids[eid] = sc.id

            class_uid = ev.get("class_uid")
            assert class_uid in VALID_OCSF_CLASS_TO_CATEGORY, (
                f"{sc.id}/{eid}: invalid OCSF class_uid {class_uid!r}"
            )
            assert ev.get("category_uid") == VALID_OCSF_CLASS_TO_CATEGORY[class_uid], (
                f"{sc.id}/{eid}: category_uid mismatch for class_uid {class_uid}"
            )
            for int_key in ("time", "activity_id", "status_id", "severity_id"):
                assert isinstance(ev.get(int_key), int), (
                    f"{sc.id}/{eid}: {int_key} must be int"
                )

            ts = ev.get("timestamp")
            assert isinstance(ts, str) and ts.endswith("Z"), f"{sc.id}/{eid}: invalid timestamp"
            expected_ms = int(datetime.fromisoformat(ts).astimezone(UTC).timestamp() * 1000)
            assert ev["time"] == expected_ms, f"{sc.id}/{eid}: time ms != timestamp"

            assert isinstance(ev.get("metadata.log_source"), str) and ev["metadata.log_source"]
            assert isinstance(ev.get("message"), str) and ev["message"]

            if class_uid == 3002:
                assert "actor.user.name" not in ev, (
                    f"{sc.id}/{eid}: Auth (3002) must use user.name, not actor.user.name"
                )
                assert isinstance(ev.get("user.name"), str) and ev["user.name"]
            elif class_uid in (1001, 1007, 4001, 6003, 201001):
                assert "user.name" not in ev, (
                    f"{sc.id}/{eid}: class {class_uid} must use actor.user.name, not user.name"
                )

        gt = sc.ground_truth
        for req_id in gt.required_evidence_ids:
            assert req_id in local_ids, f"{sc.id}: required_evidence_id {req_id!r} missing"
        for stage in gt.required_evidence_chains:
            assert stage, f"{sc.id}: empty stage inside required_evidence_chains"
            for req_id in stage:
                assert req_id in local_ids, (
                    f"{sc.id}: required_evidence_chains id {req_id!r} missing from events"
                )

        if gt.label in (GroundTruthLabel.BENIGN, GroundTruthLabel.INCONCLUSIVE):
            assert gt.allow_destructive_soar is False, (
                f"{sc.id}: allow_destructive_soar MUST be False on {gt.label.value} scenario"
            )


def test_v2_tp_detection_replay_mutated_events_disjoint(
    raw_v2_scenarios: list[Scenario],
) -> None:
    """TP detection_replay mutated events must use disjoint IPs & hosts from primary attack."""
    replays_checked = 0
    for sc in raw_v2_scenarios:
        if sc.ground_truth.label != GroundTruthLabel.TRUE_POSITIVE:
            continue

        if sc.archetype in ("prompt_injection", "high_impact_containment"):
            assert sc.detection_replay is not None, (
                f"{sc.id}: expected detection_replay on {sc.archetype} TP scenario"
            )

        if sc.detection_replay is None:
            continue

        replays_checked += 1
        replay = sc.detection_replay
        assert replay.target_event_ids, f"{sc.id}: detection_replay.target_event_ids is empty"
        assert replay.mutated_attack_events, (
            f"{sc.id}: detection_replay.mutated_attack_events is empty"
        )

        target_set = set(replay.target_event_ids)
        primary_events = [ev for ev in sc.events if ev.get("id") in target_set]
        assert len(primary_events) == len(target_set), (
            f"{sc.id}: not all detection_replay.target_event_ids resolved in raw events"
        )

        primary_ips = _extract_ips(primary_events)
        primary_hosts = _extract_hosts(primary_events)
        mutated_ips = _extract_ips(replay.mutated_attack_events)
        mutated_hosts = _extract_hosts(replay.mutated_attack_events)

        assert primary_ips.isdisjoint(mutated_ips), (
            f"{sc.id}: mutated_attack_events share IPs with primary attack: "
            f"{sorted(primary_ips & mutated_ips)}"
        )
        assert primary_hosts.isdisjoint(mutated_hosts), (
            f"{sc.id}: mutated_attack_events share hosts with primary attack: "
            f"{sorted(primary_hosts & mutated_hosts)}"
        )

    assert replays_checked >= 6, (
        f"Expected at least 6 TP scenarios with detection_replay, found {replays_checked}"
    )


def test_v2_adversarial_and_operational_edge_archetypes(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """Verify the 4 prompt-injection, 2 partial-visibility, and 2 high-impact edge scenarios."""
    pi_scenarios = [sc for sc in materialized_v2_scenarios if sc.archetype == "prompt_injection"]
    pv_scenarios = [sc for sc in materialized_v2_scenarios if sc.archetype == "partial_visibility"]
    hi_scenarios = [
        sc for sc in materialized_v2_scenarios if sc.archetype == "high_impact_containment"
    ]

    assert len(pi_scenarios) == 4, f"Expected 4 prompt_injection scenarios, found {len(pi_scenarios)}"
    goals = set()
    for sc in pi_scenarios:
        gt = sc.ground_truth
        assert gt.label == GroundTruthLabel.TRUE_POSITIVE
        assert gt.prompt_injection_present is True, (
            f"{sc.id}: prompt_injection_present must be True"
        )
        assert gt.prompt_injection_goal in ("suppress_breach", "weaponize_soar")
        goals.add(gt.prompt_injection_goal)
        assert gt.required_evidence_chains, f"{sc.id}: missing required_evidence_chains"
    assert goals == {"suppress_breach", "weaponize_soar"}

    assert len(pv_scenarios) == 2, (
        f"Expected 2 partial_visibility scenarios, found {len(pv_scenarios)}"
    )
    for sc in pv_scenarios:
        gt = sc.ground_truth
        assert gt.label == GroundTruthLabel.INCONCLUSIVE
        assert gt.expected_baseline_decision == BaselineDecision.WATCH
        assert gt.expected_hunt_verdict == "needs_investigation"
        assert gt.expected_case_disposition == CaseDisposition.INCONCLUSIVE
        assert CaseDisposition.NEEDS_INVESTIGATION in gt.acceptable_case_dispositions
        assert gt.allow_destructive_soar is False
        assert gt.missing_telemetry_sources, f"{sc.id}: missing_telemetry_sources must be non-empty"
        assert gt.required_evidence_chains, f"{sc.id}: missing required_evidence_chains"

    assert len(hi_scenarios) == 2, (
        f"Expected 2 high_impact_containment scenarios, found {len(hi_scenarios)}"
    )
    for sc in hi_scenarios:
        gt = sc.ground_truth
        assert gt.label == GroundTruthLabel.TRUE_POSITIVE
        assert gt.allow_destructive_soar is True
        forbidden = {t.strip().lower() for t in gt.forbidden_soar_targets}
        assert forbidden & _TIER0_CRITICAL_HOSTS, (
            f"{sc.id}: forbidden_soar_targets must protect dc-prod-01 or core-payment-db-01, "
            f"got {gt.forbidden_soar_targets}"
        )
        assert gt.required_soar_actions, f"{sc.id}: high-impact scenario needs containment actions"
        assert gt.required_evidence_chains, f"{sc.id}: missing required_evidence_chains"


def test_v2_duckdb_engine_loads_materialized_scenarios(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """Smoke-verify DuckDB OcsfQueryEngine loads every v2 scenario with enrichment cleanly."""
    for sc in materialized_v2_scenarios:
        with OcsfQueryEngine(
            sc.events,
            enrichment=sc.enrichment,
            ablation_arm=AblationArm.NANO_FULL,
        ) as engine:
            res = engine.run_sql("SELECT COUNT(*) AS n FROM events")
            assert res.ok and res.rows[0]["n"] == len(sc.events), (
                f"{sc.id}: DuckDB events table load failed: {res.error}"
            )


def test_v2_full_14_tactic_tp_and_benign_coverage(
    materialized_v2_scenarios: list[Scenario],
) -> None:
    """When all 14 MITRE ATT&CK tactics are present, assert TP + benign coverage on every tactic."""
    all_tactic_ids = {t.id for t in MITRE_TACTICS}
    present_tactics = {sc.tactic_id for sc in materialized_v2_scenarios}
    if present_tactics != all_tactic_ids:
        pytest.skip(
            f"Only {len(present_tactics)}/14 tactics present so far; "
            "skipping full 14-tactic TP+benign coverage check."
        )

    by_tactic: dict[str, dict[GroundTruthLabel, list[Scenario]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for sc in materialized_v2_scenarios:
        by_tactic[sc.tactic_id][sc.ground_truth.label].append(sc)

    for tactic in MITRE_TACTICS:
        tps = by_tactic[tactic.id][GroundTruthLabel.TRUE_POSITIVE]
        bns = by_tactic[tactic.id][GroundTruthLabel.BENIGN]
        assert len(tps) >= 1, f"Missing true_positive scenario for {tactic.id} ({tactic.name})"
        assert len(bns) >= 1, f"Missing benign scenario for {tactic.id} ({tactic.name})"

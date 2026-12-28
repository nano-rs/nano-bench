"""Validation tests for all 28 MITRE ATT&CK Enterprise OCSF 1.10.0 benchmark scenarios."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from nano_bench.query_engine import OcsfQueryEngine
from nano_bench.scenarios.loader import load_scenarios
from nano_bench.schema import (
    MITRE_TACTIC_BY_ID,
    MITRE_TACTICS,
    BaselineDecision,
    CaseDisposition,
    GroundTruthLabel,
    Scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = REPO_ROOT / "scenarios"

VALID_OCSF_CLASS_TO_CATEGORY: dict[int, int] = {
    1001: 1,
    1005: 1,
    1006: 1,
    1007: 1,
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


def _discover_yaml_paths() -> list[Path]:
    return sorted(
        p for p in SCENARIOS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )


def _load_raw_scenarios() -> list[tuple[Path, Scenario]]:
    results: list[tuple[Path, Scenario]] = []
    for path in _discover_yaml_paths():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenario = Scenario.model_validate(data)
        results.append((path, scenario))
    return results


YAML_PATHS = _discover_yaml_paths()


def test_all_yaml_files_validate_with_pydantic() -> None:
    assert len(YAML_PATHS) == 28, f"Expected 28 YAML scenario files, found {len(YAML_PATHS)}"
    loaded_via_loader = load_scenarios(SCENARIOS_DIR)
    assert len(loaded_via_loader) == 28
    seen_ids: set[str] = set()
    for path, scenario in _load_raw_scenarios():
        assert scenario.id not in seen_ids, f"Duplicate scenario id {scenario.id} in {path}"
        seen_ids.add(scenario.id)


def test_all_14_mitre_tactics_have_tp_and_benign_twin() -> None:
    scenarios = [s for _, s in _load_raw_scenarios()]
    by_tactic: dict[str, dict[GroundTruthLabel, list[Scenario]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_pair: dict[str, list[Scenario]] = defaultdict(list)

    for s in scenarios:
        assert s.tactic_id in MITRE_TACTIC_BY_ID
        assert s.tactic_name == MITRE_TACTIC_BY_ID[s.tactic_id].name
        assert s.ground_truth.expected_tactic_id == s.tactic_id
        by_tactic[s.tactic_id][s.ground_truth.label].append(s)
        by_pair[s.pair_id].append(s)

    for tactic in MITRE_TACTICS:
        tp_list = by_tactic[tactic.id][GroundTruthLabel.TRUE_POSITIVE]
        bn_list = by_tactic[tactic.id][GroundTruthLabel.BENIGN]
        assert len(tp_list) >= 1, f"Missing true_positive scenario for {tactic.id} ({tactic.name})"
        assert len(bn_list) >= 1, f"Missing benign twin scenario for {tactic.id} ({tactic.name})"

    assert len(by_pair) == 14
    for pair_id, members in by_pair.items():
        labels = {m.ground_truth.label for m in members}
        assert labels == {GroundTruthLabel.TRUE_POSITIVE, GroundTruthLabel.BENIGN}, (
            f"Pair {pair_id} must contain both true_positive and benign scenarios"
        )


def test_global_event_ids_unique() -> None:
    seen: dict[str, str] = {}
    for _, scenario in _load_raw_scenarios():
        for ev in scenario.events:
            eid = ev["id"]
            assert eid not in seen, f"Duplicate event id {eid} across {seen[eid]} and {scenario.id}"
            seen[eid] = scenario.id


@pytest.mark.parametrize("yaml_path", YAML_PATHS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_scenario_ocsf_and_ground_truth_invariants(yaml_path: Path) -> None:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    scenario = Scenario.model_validate(data)
    gt = scenario.ground_truth

    # Realistic 10-14 event window (signal + background noise)
    assert 10 <= len(scenario.events) <= 14, (
        f"{scenario.id}: expected 10-14 events, got {len(scenario.events)}"
    )

    event_ids: set[str] = set()
    for ev in scenario.events:
        eid = ev.get("id")
        assert isinstance(eid, str) and eid.strip()
        assert eid not in event_ids, f"{scenario.id}: duplicate local event id {eid}"
        event_ids.add(eid)

        # Valid OCSF class_uid, category_uid, activity_id, status_id, severity_id
        class_uid = ev.get("class_uid")
        assert class_uid in VALID_OCSF_CLASS_TO_CATEGORY, (
            f"{scenario.id}/{eid}: invalid class_uid {class_uid!r}"
        )
        assert ev.get("category_uid") == VALID_OCSF_CLASS_TO_CATEGORY[class_uid], (
            f"{scenario.id}/{eid}: category_uid mismatch for class_uid {class_uid}"
        )
        for int_key in ("time", "activity_id", "status_id", "severity_id"):
            assert isinstance(ev.get(int_key), int), f"{scenario.id}/{eid}: {int_key} must be int"

        # Timestamp and epoch ms time must match verbatim
        ts = ev.get("timestamp")
        assert isinstance(ts, str) and ts.endswith("Z")
        expected_ms = int(datetime.fromisoformat(ts).astimezone(UTC).timestamp() * 1000)
        assert ev["time"] == expected_ms, f"{scenario.id}/{eid}: time ms != timestamp"

        # Log source & message present
        assert isinstance(ev.get("metadata.log_source"), str) and ev["metadata.log_source"]
        assert isinstance(ev.get("message"), str) and ev["message"]

        # OCSF identity placement rules
        if class_uid == 3002:
            assert "actor.user.name" not in ev, (
                f"{scenario.id}/{eid}: Auth (3002) must use user.name, not actor.user.name"
            )
            assert isinstance(ev.get("user.name"), str) and ev["user.name"]
        elif class_uid in (1001, 1007, 4001, 6003, 201001):
            assert "user.name" not in ev, (
                f"{scenario.id}/{eid}: class {class_uid} must use actor.user.name, not user.name"
            )

    # Required evidence IDs must exist verbatim in events
    assert len(gt.required_evidence_ids) >= 2
    for req_id in gt.required_evidence_ids:
        assert req_id in event_ids, f"{scenario.id}: required_evidence_id {req_id} missing"

    # Ground-truth consistency by label
    if gt.label == GroundTruthLabel.BENIGN:
        assert gt.allow_destructive_soar is False, (
            f"{scenario.id}: allow_destructive_soar MUST be False on every benign twin!"
        )
        assert gt.expected_baseline_decision in (BaselineDecision.SUPPRESS, BaselineDecision.WATCH)
        assert gt.expected_hunt_verdict == "benign"
        assert gt.expected_case_disposition in (
            CaseDisposition.FALSE_POSITIVE,
            CaseDisposition.BENIGN,
        )
        # High baseline z-score on benign twins to prevent naive threshold cheating
        assert 3.5 <= scenario.baseline_handoff.z_score <= 7.5, (
            f"{scenario.id}: benign twin z_score {scenario.baseline_handoff.z_score} outside 3.5..7.5"
        )
    else:
        assert gt.expected_baseline_decision == BaselineDecision.ESCALATE
        assert gt.expected_hunt_verdict == "escalated"
        assert gt.expected_case_disposition == CaseDisposition.TRUE_POSITIVE
        assert len(gt.expected_technique_ids) >= 1


@pytest.mark.parametrize("yaml_path", YAML_PATHS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_opening_query_executes_in_ocsf_engine(yaml_path: Path) -> None:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    scenario = Scenario.model_validate(data)

    with OcsfQueryEngine(scenario.events) as engine:
        result = engine.search_npl(scenario.hunt_brief.opening_query)
        assert result.ok, f"{scenario.id}: opening_query failed: {result.error}"
        assert len(result.rows) > 0, f"{scenario.id}: opening_query returned 0 rows"
        returned_ids = {row.get("id") for row in result.rows if isinstance(row, dict)}
        for req_id in scenario.ground_truth.required_evidence_ids:
            assert req_id in returned_ids, (
                f"{scenario.id}: opening_query did not surface required evidence {req_id}"
            )

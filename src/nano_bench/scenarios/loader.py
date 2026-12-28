"""Recursive YAML scenario loader, validator, and deterministic content hasher."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nano_bench.schema import MITRE_TACTIC_BY_ID, GroundTruthLabel, Scenario


class ScenarioValidationError(ValueError):
    """Raised when a scenario YAML file fails schema or integrity validation."""


def scenario_content_hash(scenario: Scenario) -> str:
    """Return a deterministic SHA256 hex digest of the scenario's canonical JSON."""
    canonical = json.dumps(
        scenario.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_scenario(scenario: Scenario, *, source_path: Path | None = None) -> None:
    """Verify domain invariants for a validated Pydantic `Scenario`."""
    ctx = f"{scenario.id} ({source_path})" if source_path else scenario.id

    if scenario.tactic_id not in MITRE_TACTIC_BY_ID:
        raise ScenarioValidationError(
            f"Scenario {ctx}: tactic_id '{scenario.tactic_id}' is not a valid MITRE ATT&CK "
            f"tactic ID in MITRE_TACTIC_BY_ID."
        )

    event_ids: set[str] = set()
    for idx, event in enumerate(scenario.events):
        if not isinstance(event, dict):
            raise ScenarioValidationError(
                f"Scenario {ctx}: event at index {idx} must be a mapping."
            )
        raw_id = event.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ScenarioValidationError(
                f"Scenario {ctx}: event at index {idx} is missing a non-empty string 'id'."
            )
        eid = raw_id.strip()
        if eid in event_ids:
            raise ScenarioValidationError(
                f"Scenario {ctx}: duplicate event id '{eid}' within scenario events."
            )
        event_ids.add(eid)

    missing_evidence = [
        req_id
        for req_id in scenario.ground_truth.required_evidence_ids
        if req_id not in event_ids
    ]
    if missing_evidence:
        raise ScenarioValidationError(
            f"Scenario {ctx}: ground_truth.required_evidence_ids references event id(s) "
            f"not present in scenario.events: {missing_evidence}"
        )


def _load_yaml_records(path: Path) -> list[dict[str, Any]]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ScenarioValidationError(f"Failed to parse YAML in {path}: {exc}") from exc

    if raw is None:
        raise ScenarioValidationError(f"Scenario file {path} is empty.")
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        if not raw:
            raise ScenarioValidationError(f"Scenario file {path} contains an empty list.")
        records: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ScenarioValidationError(
                    f"Scenario file {path}: list entry {idx} must be a mapping."
                )
            records.append(item)
        return records
    raise ScenarioValidationError(
        f"Scenario file {path}: expected a YAML mapping (or list of mappings), "
        f"got {type(raw).__name__}."
    )


def load_scenarios(
    scenarios_dir: Path | str,
    tactic_ids: list[str] | None = None,
    scenario_ids: list[str] | None = None,
) -> list[Scenario]:
    """Recursively load and validate all `*.yaml` / `*.yml` scenario files.

    Validates every scenario in `scenarios_dir` for:
      - Pydantic `Scenario` schema compliance
      - Globally unique `scenario.id`
      - Unique non-empty event `id` per scenario
      - Every `ground_truth.required_evidence_ids` entry exists in `scenario.events`
      - `scenario.tactic_id` exists in `MITRE_TACTIC_BY_ID`

    Then applies optional `tactic_ids` and `scenario_ids` filters and returns scenarios
    sorted deterministically by kill-chain tactic order, pair_id, ground-truth label
    (true_positive before benign), and scenario id.
    """
    root = Path(scenarios_dir)
    if not root.exists():
        raise FileNotFoundError(f"Scenarios directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Scenarios path is not a directory: {root}")

    yaml_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )

    loaded: list[Scenario] = []
    seen_scenario_ids: dict[str, Path] = {}

    for path in yaml_files:
        for record in _load_yaml_records(path):
            try:
                scenario = Scenario.model_validate(record)
            except ValidationError as exc:
                raise ScenarioValidationError(
                    f"Schema validation failed for {path}: {exc}"
                ) from exc

            validate_scenario(scenario, source_path=path)

            if scenario.id in seen_scenario_ids:
                first_path = seen_scenario_ids[scenario.id]
                raise ScenarioValidationError(
                    f"Duplicate scenario id '{scenario.id}' found in {path} "
                    f"(already defined in {first_path})."
                )
            seen_scenario_ids[scenario.id] = path
            loaded.append(scenario)

    if tactic_ids is not None:
        allowed_tactics = {t.strip().upper() for t in tactic_ids if t and t.strip()}
        loaded = [s for s in loaded if s.tactic_id.upper() in allowed_tactics]

    if scenario_ids is not None:
        allowed_ids = {sid.strip() for sid in scenario_ids if sid and sid.strip()}
        loaded = [s for s in loaded if s.id in allowed_ids]

    loaded.sort(
        key=lambda s: (
            MITRE_TACTIC_BY_ID[s.tactic_id].order,
            s.pair_id,
            0 if s.ground_truth.label == GroundTruthLabel.TRUE_POSITIVE else 1,
            s.id,
        )
    )
    return loaded

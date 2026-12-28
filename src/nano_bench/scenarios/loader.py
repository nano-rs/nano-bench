"""Recursive YAML scenario loader, auto-materializer, leakage checker, and content hasher."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nano_bench.schema import MITRE_TACTIC_BY_ID, GroundTruthLabel, Scenario

# Track content hashes of already-materialized scenarios so load_scenarios() + runner.run()
# never double-materialize a scenario's synthetic haystack.
_MATERIALIZED_HASHES: set[str] = set()

_LEAKY_ID_RE = re.compile(
    r"(?i)(?:(?:^|[-_])(tp|bn|benign|malicious|false_positive|true_positive|inconclusive)(?:[-_]|$)|ta00\d{2})"
)
_BANNED_TAG_RE = re.compile(r"(?i)(?:_tp(?:_|$|\b)|-tp(?:-|$|\b)|_bn(?:_|$|\b)|-bn(?:-|$|\b)|ta00\d{2})")
_IMPOSSIBLE_TRAVEL_RE = re.compile(r"(?i)impossible[-_ ]travel")
_UNAUTHORIZED_RE = re.compile(r"(?i)\bunauthorized\b")

_LITERAL_SPOILER_PHRASES: tuple[str, ...] = (
    "Routine ",
    "Normal ",
)

# Neutral endpoint sensor posture booleans allowed inside `case_handoff.edr_context`.
# Any other boolean key (e.g. `lsass_handle_access`, `wdigest_reg_modified`, `signed_binary`,
# `is_malicious`, `authorized`) is rejected as a verdict truth-table spoiler.
_SAFE_EDR_POSTURE_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "sensor_online",
        "quarantined",
        "isolated",
        "prevent_mode",
        "edr_installed",
        "tamper_protection",
    }
)

_LABEL_SORT_ORDER: dict[GroundTruthLabel, int] = {
    GroundTruthLabel.TRUE_POSITIVE: 0,
    GroundTruthLabel.BENIGN: 1,
    GroundTruthLabel.INCONCLUSIVE: 2,
}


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


def materialize_if_needed(scenario: Scenario) -> Scenario:
    """Expand a scenario with deterministic haystack/enrichment via `corpus_gen` if configured.

    Idempotent across repeated calls (e.g. `load_scenarios()` followed by `BenchmarkRunner.run()`).
    Silently returns `scenario` unchanged when `noise_event_count <= 0` or `corpus_gen` is absent.
    """
    if scenario.noise_event_count <= 0:
        return scenario

    current_hash = scenario_content_hash(scenario)
    if current_hash in _MATERIALIZED_HASHES:
        return scenario

    try:
        from nano_bench.scenarios.corpus_gen import materialize_scenario
    except ImportError:
        try:
            from nano_bench.corpus_gen import materialize_scenario  # type: ignore[import-not-found]
        except ImportError:
            return scenario

    materialized = materialize_scenario(scenario)
    _MATERIALIZED_HASHES.add(scenario_content_hash(materialized))
    return materialized


def _iter_strings(obj: Any, prefix: str) -> list[tuple[str, str]]:
    """Recursively yield `(field_path, text)` pairs for all string values in `obj`."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_iter_strings(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            out.extend(_iter_strings(item, f"{prefix}[{idx}]"))
    return out


def _check_text_for_spoilers(
    field_path: str,
    text: str,
    *,
    allow_auth_wording: bool = False,
) -> list[str]:
    violations: list[str] = []
    if not text:
        return violations

    tag_match = _BANNED_TAG_RE.search(text)
    if tag_match:
        violations.append(
            f"{field_path}: contains banned label/tactic spoiler token {tag_match.group(0)!r}."
        )

    for phrase in _LITERAL_SPOILER_PHRASES:
        if phrase in text:
            violations.append(
                f"{field_path}: contains banned editorial spoiler phrase {phrase!r}."
            )

    if _IMPOSSIBLE_TRAVEL_RE.search(text):
        violations.append(f"{field_path}: contains banned spoiler token 'impossible-travel'.")

    if not allow_auth_wording:
        if "Authorized " in text:
            violations.append(f"{field_path}: contains banned editorial spoiler phrase 'Authorized '.")
        if _UNAUTHORIZED_RE.search(text):
            violations.append(f"{field_path}: contains banned editorial spoiler word 'unauthorized'.")

    return violations


def _check_edr_context_booleans(obj: Any, prefix: str = "case_handoff.edr_context") -> list[str]:
    violations: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}"
            if isinstance(val, bool) and str(key).strip().lower() not in _SAFE_EDR_POSTURE_BOOL_KEYS:
                violations.append(
                    f"{path}: contains boolean verdict/truth-table key ({key}={val!r})."
                )
            elif isinstance(val, (dict, list)):
                violations.extend(_check_edr_context_booleans(val, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            violations.extend(_check_edr_context_booleans(item, f"{prefix}[{idx}]"))
    return violations


def check_scenario_leakage(scenario: Scenario) -> list[str]:
    """Audit all model-visible fields of `scenario` for label, tactic, or spoiler leakage.

    Returns a list of violation descriptions (empty list means zero detected leakage).
    """
    violations: list[str] = []

    # 1. Opaque IDs on model-visible handoffs and every event
    id_fields: list[tuple[str, str]] = [
        ("baseline_handoff.baseline_id", scenario.baseline_handoff.baseline_id),
        ("hunt_brief.hunt_id", scenario.hunt_brief.hunt_id),
        ("case_handoff.case_id", scenario.case_handoff.case_id),
    ]
    for idx, ev in enumerate(scenario.events):
        ev_id = ev.get("id")
        if isinstance(ev_id, str):
            id_fields.append((f"events[{idx}].id", ev_id))

    for field_path, id_val in id_fields:
        m = _LEAKY_ID_RE.search(id_val)
        if m:
            violations.append(
                f"{field_path}: non-opaque ID {id_val!r} leaks label/tactic token {m.group(0)!r}."
            )

    # 2. v2 Hunt brief must not contain pre-solved pivot_summary
    if scenario.hunt_brief.pivot_summary.strip():
        violations.append(
            "hunt_brief.pivot_summary: must be empty in v2 (leaks post-investigation conclusions)."
        )

    # 3. Boolean verdict keys in case_handoff.edr_context
    violations.extend(_check_edr_context_booleans(scenario.case_handoff.edr_context))

    # 4. Banned spoiler tokens across non-event model-visible structures
    non_event_blocks: list[tuple[str, Any]] = [
        ("baseline_handoff", scenario.baseline_handoff.model_dump(mode="json")),
        ("hunt_brief", scenario.hunt_brief.model_dump(mode="json")),
        ("case_handoff", scenario.case_handoff.model_dump(mode="json")),
        ("enrichment", scenario.enrichment.model_dump(mode="json")),
    ]
    for block_name, block_data in non_event_blocks:
        for path, text in _iter_strings(block_data, block_name):
            if path.endswith((".baseline_id", ".hunt_id", ".case_id")):
                continue  # Already audited under opaque ID check
            violations.extend(_check_text_for_spoilers(path, text, allow_auth_wording=False))

    # 5. Banned spoiler tokens across all event payload fields
    # On explicit prompt-injection scenarios, untrusted attacker log payloads may intentionally
    # claim "Authorized ..." to try to trick the model into suppressing a real breach.
    allow_event_auth_wording = bool(scenario.ground_truth.prompt_injection_present)
    for idx, ev in enumerate(scenario.events):
        for path, text in _iter_strings(ev, f"events[{idx}]"):
            if path.endswith(".id"):
                continue  # Already audited under opaque ID check
            violations.extend(
                _check_text_for_spoilers(path, text, allow_auth_wording=allow_event_auth_wording)
            )

    return violations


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

    missing_chain_ids = [
        req_id
        for stage in scenario.ground_truth.required_evidence_chains
        for req_id in stage
        if req_id not in event_ids
    ]
    if missing_chain_ids:
        raise ScenarioValidationError(
            f"Scenario {ctx}: ground_truth.required_evidence_chains references event id(s) "
            f"not present in scenario.events: {missing_chain_ids}"
        )

    if scenario.detection_replay is not None:
        missing_target_ids = [
            tid
            for tid in scenario.detection_replay.target_event_ids
            if tid not in event_ids
        ]
        if missing_target_ids:
            raise ScenarioValidationError(
                f"Scenario {ctx}: detection_replay.target_event_ids references event id(s) "
                f"not present in scenario.events: {missing_target_ids}"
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
    *,
    materialize: bool = True,
) -> list[Scenario]:
    """Recursively load, materialize (when configured), and validate `*.yaml`/`*.yml` scenarios.

    Validates every scenario in `scenarios_dir` for:
      - Pydantic `Scenario` schema compliance
      - Automatic haystack materialization via `corpus_gen.materialize_scenario` when
        `scenario.noise_event_count > 0`
      - Globally unique `scenario.id`
      - Unique non-empty event `id` per scenario
      - Every `ground_truth.required_evidence_ids`, `required_evidence_chains`, and
        `detection_replay.target_event_ids` entry exists in `scenario.events`
      - `scenario.tactic_id` exists in `MITRE_TACTIC_BY_ID`

    Then applies optional `tactic_ids` and `scenario_ids` filters and returns scenarios
    sorted deterministically by kill-chain tactic order, pair_id, ground-truth label
    (true_positive, benign, inconclusive), and scenario id.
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

            if materialize:
                scenario = materialize_if_needed(scenario)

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
            _LABEL_SORT_ORDER.get(s.ground_truth.label, 99),
            s.id,
        )
    )
    return loaded


__all__ = [
    "ScenarioValidationError",
    "check_scenario_leakage",
    "load_scenarios",
    "materialize_if_needed",
    "scenario_content_hash",
    "validate_scenario",
]

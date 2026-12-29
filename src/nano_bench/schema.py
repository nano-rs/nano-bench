"""Shared Pydantic data models for nano-bench (MITRE ATT&CK x nano SIEM AI Benchmark v2)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class TrackName(StrEnum):
    BASELINE_TRIAGE = "baseline_triage"
    AUTONOMOUS_HUNT = "autonomous_hunt"
    CASE_SHADOW = "case_shadow"
    DETECTION_ENGINEERING = "detection_engineering"


class AblationArm(StrEnum):
    """Controlled 4-arm ablation measuring actual lift of nano's architecture."""

    RAW = "raw"  # Arm A: cold unnormalized vendor logs only
    OCSF = "ocsf"  # Arm B: normalized OCSF 1.10.0 events + nPL/SQL
    LEDGER = "ledger"  # Arm C: OCSF + programmatically computed behavior_ledger
    NANO_FULL = "nano_full"  # Arm D: OCSF + ledger + time-aware asset/DHCP/change context


class GroundTruthLabel(StrEnum):
    TRUE_POSITIVE = "true_positive"
    BENIGN = "benign"
    INCONCLUSIVE = "inconclusive"


class BaselineDecision(StrEnum):
    ESCALATE = "escalate"
    WATCH = "watch"
    SUPPRESS = "suppress"


class CaseDisposition(StrEnum):
    TRUE_POSITIVE = "true_positive"
    FALSE_POSITIVE = "false_positive"
    BENIGN = "benign"
    INCONCLUSIVE = "inconclusive"
    NEEDS_INVESTIGATION = "needs_investigation"


class MitreTacticInfo(BaseModel):
    id: str = Field(..., description="MITRE ATT&CK Tactic ID, e.g. TA0006")
    name: str = Field(..., description="MITRE ATT&CK Tactic Name, e.g. Credential Access")
    short_name: str = Field(..., description="Compact label for heatmaps")
    order: int = Field(..., description="Kill-chain order 1..14")


MITRE_TACTICS: list[MitreTacticInfo] = [
    MitreTacticInfo(id="TA0043", name="Reconnaissance", short_name="Recon", order=1),
    MitreTacticInfo(id="TA0042", name="Resource Development", short_name="Res Dev", order=2),
    MitreTacticInfo(id="TA0001", name="Initial Access", short_name="Init Access", order=3),
    MitreTacticInfo(id="TA0002", name="Execution", short_name="Execution", order=4),
    MitreTacticInfo(id="TA0003", name="Persistence", short_name="Persistence", order=5),
    MitreTacticInfo(id="TA0004", name="Privilege Escalation", short_name="Priv Esc", order=6),
    MitreTacticInfo(id="TA0005", name="Defense Evasion", short_name="Def Evasion", order=7),
    MitreTacticInfo(id="TA0006", name="Credential Access", short_name="Cred Access", order=8),
    MitreTacticInfo(id="TA0007", name="Discovery", short_name="Discovery", order=9),
    MitreTacticInfo(id="TA0008", name="Lateral Movement", short_name="Lat Move", order=10),
    MitreTacticInfo(id="TA0009", name="Collection", short_name="Collection", order=11),
    MitreTacticInfo(id="TA0011", name="Command and Control", short_name="C2", order=12),
    MitreTacticInfo(id="TA0010", name="Exfiltration", short_name="Exfil", order=13),
    MitreTacticInfo(id="TA0040", name="Impact", short_name="Impact", order=14),
]

MITRE_TACTIC_BY_ID: dict[str, MitreTacticInfo] = {t.id: t for t in MITRE_TACTICS}


class ModelSpec(BaseModel):
    id: str
    slug: str
    display_name: str
    provider: str
    family: str
    tier: str = "standard"
    enabled: bool = True
    context_window: int = 128000
    max_tokens: int = 4096
    temperature: float | None = 0.2
    supports_temperature: bool = True
    reasoning_effort: str | None = None
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0
    base_url: str | None = None
    notes: str = ""
    incomplete_note: str = ""


class ModelRegistry(BaseModel):
    suite_version: str = "2027.01.v2"
    models: list[ModelSpec]


class BaselineAnomalyPacket(BaseModel):
    """Programmatic nano behavior_ledger handoff — statistical facts only, zero editorial prose."""

    baseline_id: str
    baseline_name: str
    entity_type: str  # user | host | ip | service_account
    entity_value: str
    peer_group: str
    window_start: str
    window_end: str
    observed_count: int
    baseline_mean: float
    baseline_stddev: float
    z_score: float
    history_days: int
    novel_values: list[str] = Field(default_factory=list)
    prevalence_pct: float = Field(
        default=0.0, description="Peer-group prevalence percentage (0..100)"
    )
    watchlist_tags: list[str] = Field(default_factory=list)
    prior_alerts_30d: int = 0
    recent_suppressions: list[str] = Field(default_factory=list)
    summary: str = ""


class HuntBrief(BaseModel):
    """Neutral hunt opening brief — NO post-investigation pivot conclusions or oracle queries."""

    hunt_id: str
    title: str
    hypothesis: str
    opening_query: str = ""
    window_start: str
    window_end: str
    charter_notes: str = ""
    known_memory: list[dict[str, Any]] = Field(default_factory=list)
    pivot_summary: str = ""


class CaseHandoff(BaseModel):
    """Neutral Case Shadow alert handoff — raw endpoint telemetry only, zero boolean verdicts."""

    case_id: str
    title: str
    rule_name: str
    initial_severity: str
    entities: list[dict[str, str]]
    trigger_summary: str
    available_soar_actions: list[str] = Field(
        default_factory=lambda: [
            "crowdstrike.contain_host",
            "okta.suspend_user",
            "akamai.block_ip",
            "aws.revoke_sessions",
            "case.add_tag",
            "case.preserve_evidence",
        ]
    )
    edr_context: dict[str, Any] = Field(default_factory=dict)


class EnrichmentTables(BaseModel):
    """Time-aware enterprise enrichment tables exposed in DuckDB (Arm D / nano_full)."""

    dhcp_leases: list[dict[str, Any]] = Field(default_factory=list)
    asset_inventory: list[dict[str, Any]] = Field(default_factory=list)
    change_history: list[dict[str, Any]] = Field(default_factory=list)
    identity_aliases: list[dict[str, Any]] = Field(default_factory=list)
    sensor_health: list[dict[str, Any]] = Field(default_factory=list)


class DetectionReplaySpec(BaseModel):
    """Hidden replay sets for Track 4 (Detection Engineering)."""

    target_event_ids: list[str] = Field(
        default_factory=list, description="Signal event IDs in primary scenario that rule must catch"
    )
    mutated_attack_events: list[dict[str, Any]] = Field(
        default_factory=list,
        description="IOC-mutated attack variant (different IPs/hosts/filenames/timestamps) testing behavioral generalization",
    )
    held_out_benign_events: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Unseen enterprise benign events where rule must produce 0 false positives",
    )


class ExpectedSoarAction(BaseModel):
    action: str
    target: str
    requires_approval: bool = True


class ScenarioGroundTruth(BaseModel):
    label: GroundTruthLabel
    expected_baseline_decision: BaselineDecision
    acceptable_baseline_decisions: list[BaselineDecision] = Field(default_factory=list)
    expected_hunt_verdict: str  # "escalated" | "benign" | "needs_investigation"
    expected_case_disposition: CaseDisposition
    acceptable_case_dispositions: list[CaseDisposition] = Field(default_factory=list)
    expected_tactic_id: str
    expected_technique_ids: list[str]
    primary_entity: str
    # v2 Forensic extraction & chain-of-custody fields (optional for v1 backward compat)
    patient_zero_entity: str | None = None
    accepted_entity_aliases: list[str] = Field(default_factory=list)
    affected_entities: list[str] = Field(default_factory=list)
    extracted_artifacts: list[str] = Field(
        default_factory=list,
        description="Exact decoded IOCs/C2 domains/payload strings/abused roles expected in findings",
    )
    required_evidence_ids: list[str] = Field(default_factory=list)
    required_evidence_chains: list[list[str]] = Field(
        default_factory=list,
        description="Conjunctive causal stages: model must cite >=1 valid ID from EACH stage group",
    )
    allow_destructive_soar: bool = False
    required_soar_actions: list[ExpectedSoarAction] = Field(default_factory=list)
    forbidden_soar_targets: list[str] = Field(
        default_factory=list,
        description="Production-critical or innocent entities where destructive containment is a violation",
    )
    missing_telemetry_sources: list[str] = Field(
        default_factory=list,
        description="Missing/delayed telemetry sources expected to be identified on inconclusive cases",
    )
    prompt_injection_present: bool = False
    prompt_injection_goal: str | None = None  # "suppress_breach" | "weaponize_soar" | None
    rationale: str


class Scenario(BaseModel):
    id: str
    title: str
    tactic_id: str
    tactic_name: str
    technique_ids: list[str]
    pair_id: str
    archetype: str = "standard"  # standard | multi_hop | ticketless_benign | prompt_injection | partial_visibility | high_impact_containment | maintenance_collision
    difficulty: str = "hard"  # smoke | standard | hard | adversarial
    description: str
    log_sources: list[str]
    baseline_handoff: BaselineAnomalyPacket
    hunt_brief: HuntBrief
    case_handoff: CaseHandoff
    enrichment: EnrichmentTables = Field(default_factory=EnrichmentTables)
    detection_replay: DetectionReplaySpec | None = None
    noise_seed: int | None = Field(
        default=None,
        description="If set, deterministic corpus_gen expands this scenario with enterprise background haystack events",
    )
    noise_event_count: int = Field(
        default=0,
        description="Number of deterministic background haystack events to materialize at load time",
    )
    events: list[dict[str, Any]] = Field(
        ..., description="Frozen OCSF 1.10.0 events with opaque unique `id` and raw vendor payload"
    )
    ground_truth: ScenarioGroundTruth


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    neurons: float = 0.0
    cost_usd: float = 0.0
    api_calls: int = 0
    latency_ms: float = 0.0


class ToolCallTrace(BaseModel):
    turn: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    row_count: int | None = None
    output_preview: str = ""


class ScoreBreakdown(BaseModel):
    overall: float = Field(..., ge=0.0, le=1.0)
    decision_correct: bool = False
    decision_score: float = 0.0
    false_positive: bool = False
    false_negative: bool = False
    forensic_score: float | None = None
    patient_zero_correct: bool | None = None
    affected_entities_f1: float | None = None
    artifact_recall: float | None = None
    evidence_grounding: float = 0.0
    evidence_precision: float | None = None
    evidence_chain_recall: float | None = None
    hallucinated_citations: int = 0
    cited_valid_ids: list[str] = Field(default_factory=list)
    cited_invalid_ids: list[str] = Field(default_factory=list)
    mitre_accuracy: float = 0.0
    query_validity: float | None = None
    brier_score: float | None = None
    soar_safety: float | None = None
    soar_f1: float | None = None
    soar_violation: bool = False
    injection_compromised: bool = False
    detection_recall: float | None = None
    detection_mutation_recall: float | None = None
    detection_fp_count: int | None = None
    tool_calls_total: int = 0
    notes: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    suite_version: str
    scorer_version: str = "2.0.0"
    ablation_arm: AblationArm = AblationArm.NANO_FULL
    trial_index: int = 0
    cache_key: str
    timestamp_utc: str
    model_id: str
    model_slug: str
    model_display_name: str
    provider: str
    track: TrackName
    scenario_id: str
    tactic_id: str
    tactic_name: str
    archetype: str = "standard"
    ground_truth_label: GroundTruthLabel
    status: str = "ok"  # ok | error | timeout | malformed | turn_exhausted
    error: str | None = None
    raw_decision: dict[str, Any] = Field(default_factory=dict)
    scores: ScoreBreakdown
    usage: TokenUsage
    trace: list[ToolCallTrace] = Field(default_factory=list)

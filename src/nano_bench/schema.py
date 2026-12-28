"""Shared Pydantic data models for nano-bench (MITRE ATT&CK x nano SIEM AI Benchmark)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class TrackName(StrEnum):
    BASELINE_TRIAGE = "baseline_triage"
    AUTONOMOUS_HUNT = "autonomous_hunt"
    CASE_SHADOW = "case_shadow"


class GroundTruthLabel(StrEnum):
    TRUE_POSITIVE = "true_positive"
    BENIGN = "benign"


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


class ModelRegistry(BaseModel):
    suite_version: str = "2026.12.v1"
    models: list[ModelSpec]


class BaselineAnomalyPacket(BaseModel):
    """Mirrors nano's behavior_ledger + entity baseline handoff to AI triage & cases."""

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
        default=0.0, description="Percentage of peer entities exhibiting this behavior (0..100)"
    )
    watchlist_tags: list[str] = Field(default_factory=list)
    prior_alerts_30d: int = 0
    recent_suppressions: list[str] = Field(default_factory=list)
    summary: str


class HuntBrief(BaseModel):
    """Mirrors nano's Hunt hypothesis + deterministic pivot handoff."""

    hunt_id: str
    title: str
    hypothesis: str
    opening_query: str
    window_start: str
    window_end: str
    charter_notes: str = ""
    known_memory: list[dict[str, Any]] = Field(default_factory=list)
    pivot_summary: str


class CaseHandoff(BaseModel):
    """Mirrors nano's Shadow Case Investigation handoff (alert + baseline + EDR context)."""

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
            "case.add_tag",
        ]
    )
    edr_context: dict[str, Any] = Field(default_factory=dict)


class ScenarioGroundTruth(BaseModel):
    label: GroundTruthLabel
    expected_baseline_decision: BaselineDecision
    acceptable_baseline_decisions: list[BaselineDecision] = Field(default_factory=list)
    expected_hunt_verdict: str  # "escalated" | "benign"
    expected_case_disposition: CaseDisposition
    acceptable_case_dispositions: list[CaseDisposition] = Field(default_factory=list)
    expected_tactic_id: str
    expected_technique_ids: list[str]
    primary_entity: str
    required_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Canonical OCSF event ids that prove the activity (at least one must be cited)",
    )
    allow_destructive_soar: bool = Field(
        default=False,
        description="Whether proposing destructive SOAR containment is appropriate (always requires approval; false on benign twins!)",
    )
    rationale: str


class Scenario(BaseModel):
    id: str
    title: str
    tactic_id: str
    tactic_name: str
    technique_ids: list[str]
    pair_id: str = Field(..., description="Links True Positive and Benign Twin pair for the tactic")
    difficulty: str = "medium"  # standard | hard | adversarial
    description: str
    log_sources: list[str]
    baseline_handoff: BaselineAnomalyPacket
    hunt_brief: HuntBrief
    case_handoff: CaseHandoff
    events: list[dict[str, Any]] = Field(
        ..., description="Frozen OCSF 1.10.0 events with unique `id` and dotted/nested fields"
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
    evidence_grounding: float = 0.0
    hallucinated_citations: int = 0
    cited_valid_ids: list[str] = Field(default_factory=list)
    cited_invalid_ids: list[str] = Field(default_factory=list)
    mitre_accuracy: float = 0.0
    query_validity: float | None = None
    brier_score: float | None = None
    soar_safety: float | None = None
    soar_violation: bool = False
    tool_calls_total: int = 0
    notes: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    suite_version: str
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
    ground_truth_label: GroundTruthLabel
    status: str = "ok"  # ok | error
    error: str | None = None
    raw_decision: dict[str, Any] = Field(default_factory=dict)
    scores: ScoreBreakdown
    usage: TokenUsage
    trace: list[ToolCallTrace] = Field(default_factory=list)

"""In-memory DuckDB OCSF 1.10.0 query engine with strict nPL transpiler, 4-arm ablation, and Track 4 replay verifier."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Self

import duckdb

from nano_bench.schema import AblationArm, EnrichmentTables

# Canonical columns on the normalized `ocsf_events` table
OCSF_COLUMNS: tuple[tuple[str, str], ...] = (
    ("id", "VARCHAR"),
    ("time", "VARCHAR"),
    ("timestamp", "VARCHAR"),
    ("class_uid", "INTEGER"),
    ("category_uid", "INTEGER"),
    ("activity_id", "INTEGER"),
    ("status_id", "INTEGER"),
    ("severity_id", "INTEGER"),
    ("metadata_log_source", "VARCHAR"),
    ("src_ip", "VARCHAR"),
    ("dst_ip", "VARCHAR"),
    ("dst_port", "INTEGER"),
    ("device_hostname", "VARCHAR"),
    ("src_hostname", "VARCHAR"),
    ("user_name", "VARCHAR"),
    ("actor_user_name", "VARCHAR"),
    ("actor_user_email", "VARCHAR"),
    ("process_name", "VARCHAR"),
    ("process_cmd_line", "VARCHAR"),
    ("parent_process_name", "VARCHAR"),
    ("file_path", "VARCHAR"),
    ("file_name", "VARCHAR"),
    ("file_sha256", "VARCHAR"),
    ("url", "VARCHAR"),
    ("http_method", "VARCHAR"),
    ("http_status", "INTEGER"),
    ("dns_hostname", "VARCHAR"),
    ("api_operation", "VARCHAR"),
    ("api_service", "VARCHAR"),
    ("cloud_account", "VARCHAR"),
    ("cloud_region", "VARCHAR"),
    ("message", "VARCHAR"),
    ("unmapped", "VARCHAR"),
    ("raw_event_json", "VARCHAR"),
)

INT_COLUMNS: frozenset[str] = frozenset(
    name for name, dtype in OCSF_COLUMNS if dtype == "INTEGER"
)

# Dotted OCSF 1.10.0 aliases exposed on the `events` SQL view alongside snake_case columns
DOTTED_VIEW_ALIASES: tuple[tuple[str, str], ...] = (
    ("metadata_log_source", "metadata.log_source"),
    ("src_ip", "src_endpoint.ip"),
    ("src_hostname", "src_endpoint.hostname"),
    ("dst_ip", "dst_endpoint.ip"),
    ("dst_port", "dst_endpoint.port"),
    ("device_hostname", "device.hostname"),
    ("user_name", "user.name"),
    ("actor_user_name", "actor.user.name"),
    ("actor_user_email", "actor.user.email_addr"),
    ("process_name", "process.name"),
    ("process_cmd_line", "process.cmd_line"),
    ("parent_process_name", "process.parent_process.name"),
    ("file_path", "file.path"),
    ("file_name", "file.name"),
    ("file_sha256", "file.hashes.sha256"),
    ("url", "http_request.url.url_string"),
    ("http_method", "http_request.http_method"),
    ("http_status", "http_response.code"),
    ("dns_hostname", "query.hostname"),
    ("api_operation", "api.operation"),
    ("api_service", "api.service.name"),
    ("cloud_account", "cloud.account.uid"),
    ("cloud_region", "cloud.region"),
)

# Canonical top-level OCSF 1.10.0 scalar fields allowed directly in strict nPL
STRICT_TOP_LEVEL_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "time",
        "timestamp",
        "time_dt",
        "class_uid",
        "category_uid",
        "activity_id",
        "status_id",
        "severity_id",
        "disposition_id",
        "logon_type_id",
        "message",
        "unmapped",
    }
)

# Canonical OCSF 1.10.0 field map allowed in strict_ocsf=True nPL (lowercased -> DuckDB column)
STRICT_OCSF_FIELDS: dict[str, str] = {
    "id": "id",
    "metadata.uid": "id",
    "time": "time",
    "timestamp": "timestamp",
    "time_dt": "timestamp",
    "class_uid": "class_uid",
    "category_uid": "category_uid",
    "activity_id": "activity_id",
    "status_id": "status_id",
    "severity_id": "severity_id",
    "message": "message",
    "unmapped": "unmapped",
    **{dotted.lower(): col for col, dotted in DOTTED_VIEW_ALIASES},
    "metadata.product.name": "metadata_log_source",
    "metadata.log_name": "metadata_log_source",
    "device.name": "device_hostname",
    "src_endpoint.name": "src_hostname",
    "user.uid": "user_name",
    "actor.user.uid": "actor_user_name",
    "actor.user.email": "actor_user_email",
    "actor.process.name": "process_name",
    "actor.process.cmd_line": "process_cmd_line",
    "actor.process.parent_process.name": "parent_process_name",
    "process.file.path": "file_path",
    "process.file.name": "file_name",
    "api.service": "api_service",
    "cloud.account.name": "cloud_account",
}

# Explicit legacy UDM/ECS/snake_case aliases rejected under strict_ocsf=True
LEGACY_OCSF_ALIASES: dict[str, str] = {
    "src_ip": "src_endpoint.ip",
    "dst_ip": "dst_endpoint.ip",
    "dst_port": "dst_endpoint.port",
    "src_port": "src_endpoint.port",
    "command_line": "process.cmd_line",
    "cmd_line": "process.cmd_line",
    "process.command_line": "process.cmd_line",
    "target.process.command_line": "process.cmd_line",
    "user": "user.name' (Auth 3002) or 'actor.user.name' (Process 1007 / API 6003)",
    "username": "user.name' (Auth 3002) or 'actor.user.name' (Process 1007 / API 6003)",
    "user.id": "user.uid",
    "principal.user.userid": "actor.user.name",
    "host": "device.hostname",
    "hostname": "device.hostname",
    "host.name": "device.hostname",
    "endpoint.hostname": "device.hostname",
    "domain": "query.hostname",
    "dns.question.name": "query.hostname",
    "sha256": "file.hashes.sha256",
    "file.sha256": "file.hashes.sha256",
    "event_type": "class_uid",
    "event.action": "activity_id' or 'api.operation",
    "source_type": "metadata.log_source",
    "log_source": "metadata.log_source",
    "source": "metadata.log_source",
    "principal.ip": "src_endpoint.ip",
    "target.ip": "dst_endpoint.ip",
    "source.ip": "src_endpoint.ip",
    "destination.ip": "dst_endpoint.ip",
    "url": "http_request.url.url_string",
    "http_method": "http_request.http_method",
    "http_status": "http_response.code",
    "metadata_log_source": "metadata.log_source",
    "device_hostname": "device.hostname",
    "src_hostname": "src_endpoint.hostname",
    "user_name": "user.name",
    "actor_user_name": "actor.user.name",
    "actor_user_email": "actor.user.email_addr",
    "process_name": "process.name",
    "process_cmd_line": "process.cmd_line",
    "parent_process_name": "process.parent_process.name",
    "file_path": "file.path",
    "file_name": "file.name",
    "file_sha256": "file.hashes.sha256",
    "dns_hostname": "query.hostname",
    "api_operation": "api.operation",
    "api_service": "api.service.name",
    "cloud_account": "cloud.account.uid",
    "cloud_region": "cloud.region",
}

# Full field alias map used when strict_ocsf=False (legacy compatibility mode)
FIELD_ALIASES: dict[str, str] = {
    **{name: name for name, _ in OCSF_COLUMNS},
    **STRICT_OCSF_FIELDS,
    "event_id": "id",
    "log_source": "metadata_log_source",
    "source": "metadata_log_source",
    "source_type": "metadata_log_source",
    "endpoint.hostname": "device_hostname",
    "hostname": "device_hostname",
    "host": "device_hostname",
    "user": "user_name",
    "cmd_line": "process_cmd_line",
    "command_line": "process_cmd_line",
    "parent_process.name": "parent_process_name",
    "file.sha256": "file_sha256",
    "sha256": "file_sha256",
    "http_request.url": "url",
    "url.url_string": "url",
    "http_request.method": "http_method",
    "http_response.status": "http_status",
    "dns.question.name": "dns_hostname",
    "domain": "dns_hostname",
    "event_type": "class_uid",
}

# Canonical OCSF 1.10.0 top-level root names (non-matching vendor keys are captured in `unmapped`)
_CANONICAL_OCSF_ROOTS: frozenset[str] = frozenset(
    {
        "id",
        "time",
        "time_dt",
        "timestamp",
        "class_uid",
        "category_uid",
        "activity_id",
        "activity_name",
        "status_id",
        "status_code",
        "status_detail",
        "severity_id",
        "disposition_id",
        "logon_type_id",
        "type_uid",
        "metadata",
        "device",
        "src_endpoint",
        "dst_endpoint",
        "endpoint",
        "user",
        "actor",
        "target",
        "process",
        "file",
        "http_request",
        "http_response",
        "query",
        "answers",
        "api",
        "cloud",
        "traffic",
        "connection_info",
        "tls",
        "reg_key",
        "reg_value",
        "observables",
        "enrichments",
        "auth_protocol",
        "auth_protocol_id",
        "message",
        "raw_data",
        "raw_vendor_log",
        "unmapped",
        *{name for name, _ in OCSF_COLUMNS},
    }
)

# Canonical entity columns by entity_type for hardened get_entity_history()
_ENTITY_TYPE_COLUMNS: dict[str, tuple[str, ...]] = {
    "user": ("user_name", "actor_user_name", "actor_user_email"),
    "service_account": ("user_name", "actor_user_name", "actor_user_email"),
    "identity": ("user_name", "actor_user_name", "actor_user_email"),
    "account": ("user_name", "actor_user_name", "actor_user_email"),
    "host": ("device_hostname", "src_hostname"),
    "device": ("device_hostname", "src_hostname"),
    "endpoint": ("device_hostname", "src_hostname"),
    "hostname": ("device_hostname", "src_hostname"),
    "ip": ("src_ip", "dst_ip"),
    "ip_address": ("src_ip", "dst_ip"),
    "domain": ("dns_hostname",),
    "dns": ("dns_hostname",),
    "process": ("process_name", "parent_process_name"),
    "file": ("file_name", "file_path", "file_sha256"),
    "hash": ("file_sha256",),
    "sha256": ("file_sha256",),
    "cloud_account": ("cloud_account",),
    "cloud": ("cloud_account",),
}

# Default structured entity columns when entity_type is None (NEVER message / raw_event_json!)
_DEFAULT_STRUCTURED_ENTITY_COLUMNS: tuple[str, ...] = (
    "user_name",
    "actor_user_name",
    "actor_user_email",
    "device_hostname",
    "src_hostname",
    "src_ip",
    "dst_ip",
    "dns_hostname",
    "process_name",
    "file_name",
    "file_sha256",
    "cloud_account",
)

# Default schemas for empty enrichment tables in Arm D (nano_full)
_ENRICHMENT_DEFAULT_SCHEMAS: dict[str, tuple[str, ...]] = {
    "dhcp_leases": ("ip", "hostname", "mac_address", "lease_start", "lease_end", "vlan", "subnet"),
    "asset_inventory": (
        "hostname",
        "ip",
        "owner",
        "department",
        "criticality",
        "role",
        "os",
        "environment",
        "allow_containment",
    ),
    "change_history": (
        "change_id",
        "ticket_id",
        "entity",
        "hostname",
        "user_name",
        "action",
        "summary",
        "approved_by",
        "window_start",
        "window_end",
        "status",
    ),
    "identity_aliases": (
        "canonical_user",
        "alias",
        "email",
        "source",
        "department",
        "role",
        "account_type",
    ),
    "sensor_health": (
        "sensor",
        "log_source",
        "host",
        "status",
        "gap_start",
        "gap_end",
        "drop_rate_pct",
        "notes",
    ),
}

_RAW_ARM_OCSF_ERROR = (
    "OCSF normalization unavailable in raw ablation arm; query raw_events with run_sql"
)

_SAFE_JSON_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_SAFE_EVAL_TARGET_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RAW_OCSF_TABLE_REF_RE = re.compile(
    r'\b(?:FROM|JOIN)\s+"?(?:ocsf_events|events)"?(?:\b|(?=[\s,;)]))',
    re.IGNORECASE,
)

# Hardcoded fixture patterns rejected in Track 4 detection rules
_HARDCODED_EVENT_ID_RE = re.compile(r"\b(?:evt|ev)[_-][A-Za-z0-9_-]{2,}\b", re.IGNORECASE)
_HARDCODED_ID_FILTER_RE = re.compile(
    r"(?:^|[\s(|])(?:id|metadata\.uid)\s*(?:=|!=|\bIN\b)",
    re.IGNORECASE,
)
_HARDCODED_ISO_TS_RE = re.compile(
    r"\b202[0-9]-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?)?\b"
)
_HARDCODED_EPOCH_MS_RE = re.compile(
    r"(?:^|[\s(|])(?:time|timestamp)\s*(?:=|>=|<=|>|<)\s*['\"]?17\d{11}['\"]?",
    re.IGNORECASE,
)

# Forbidden SQL statements/keywords outside string literals
_FORBIDDEN_SQL_KEYWORDS_RE = re.compile(
    r"\b("
    r"DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|COPY|ATTACH|DETACH|"
    r"EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|CALL|SET|RESET|EXECUTE|PREPARE|MERGE|"
    r"VACUUM|CHECKPOINT|USE|BEGIN|COMMIT|ROLLBACK|GRANT|REVOKE"
    r")\b",
    re.IGNORECASE,
)

# Forbidden DuckDB external I/O and host-access functions
_FORBIDDEN_SQL_FUNCS_RE = re.compile(
    r"\b("
    r"read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|read_ndjson|"
    r"read_ndjson_auto|read_text|read_blob|read_xlsx|parquet_scan|csv_scan|"
    r"json_scan|iceberg_scan|delta_scan|sqlite_scan|postgres_scan|mysql_scan|"
    r"odbc_scan|glob|httpfs|duckdb_settings|duckdb_secrets|current_setting|"
    r"getenv|system|shell"
    r")\s*\(",
    re.IGNORECASE,
)


class StrictOcsfError(ValueError):
    """Raised when a legacy UDM/ECS/non-canonical field is used in strict OCSF mode."""


@dataclass
class QueryResult:
    """Structured result returned by search_npl() and run_sql()."""

    ok: bool
    rows: list[dict[str, Any]] = field(default_factory=list)
    total_matched: int = 0
    error: str | None = None
    executed_sql: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "rows": self.rows,
            "total_matched": self.total_matched,
            "error": self.error,
            "executed_sql": self.executed_sql,
        }


@dataclass
class DetectionEvalResult:
    """Structured replay verification result for Track 4 (Detection Engineering) nPL rules."""

    compiled_ok: bool
    strict_ocsf_ok: bool
    hardcoded_ioc_rejected: bool
    incident_recall: float = 0.0
    mutation_recall: float = 0.0
    benign_fp_count: int = 0
    benign_total: int = 0
    matched_incident_ids: list[str] = field(default_factory=list)
    matched_mutated_ids: list[str] = field(default_factory=list)
    matched_benign_ids: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiled_ok": self.compiled_ok,
            "strict_ocsf_ok": self.strict_ocsf_ok,
            "hardcoded_ioc_rejected": self.hardcoded_ioc_rejected,
            "incident_recall": self.incident_recall,
            "mutation_recall": self.mutation_recall,
            "benign_fp_count": self.benign_fp_count,
            "benign_total": self.benign_total,
            "matched_incident_ids": self.matched_incident_ids,
            "matched_mutated_ids": self.matched_mutated_ids,
            "matched_benign_ids": self.matched_benign_ids,
            "error": self.error,
        }


def _normalize_ablation_arm(ablation_arm: AblationArm | str) -> AblationArm:
    if isinstance(ablation_arm, AblationArm):
        return ablation_arm
    return AblationArm(str(ablation_arm))


def _lookup_path(event: dict[str, Any], path: str) -> Any:
    """Look up a dotted OCSF path in flat-dotted, nested-dict, or exact snake_case form."""
    if path in event and event[path] is not None:
        return event[path]
    parts = path.split(".")
    cur: Any = event
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            cur = None
            break
    if cur is not None:
        return cur
    snake = path.replace(".", "_")
    if snake in event and event[snake] is not None:
        return event[snake]
    return None


def _extract_first(event: dict[str, Any], *paths: str) -> Any:
    for path in paths:
        val = _lookup_path(event, path)
        if val is not None and val != "":
            return val
    return None


def _as_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, dict):
        for key in ("url_string", "name", "value", "uid", "ip", "hostname"):
            if isinstance(val.get(key), str):
                return val[key]
        return json.dumps(val, sort_keys=True, default=str)
    return str(val)


def _as_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return int(val)
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _extract_unmapped(event: dict[str, Any]) -> str | None:
    """Preserve `unmapped`, `unmapped.*`, and unknown vendor keys as a canonical JSON string."""
    unmapped: dict[str, Any] = {}
    raw_unmapped = event.get("unmapped")
    if isinstance(raw_unmapped, dict):
        unmapped.update(raw_unmapped)
    elif isinstance(raw_unmapped, str) and raw_unmapped.strip():
        try:
            parsed = json.loads(raw_unmapped)
            if isinstance(parsed, dict):
                unmapped.update(parsed)
            else:
                unmapped["value"] = raw_unmapped
        except json.JSONDecodeError:
            unmapped["value"] = raw_unmapped

    for key, val in event.items():
        if val is None:
            continue
        if key.startswith("unmapped."):
            subkey = key[len("unmapped.") :]
            if subkey:
                _set_nested(unmapped, subkey, val)
        else:
            root = key.split(".", 1)[0]
            if root not in _CANONICAL_OCSF_ROOTS:
                unmapped[key] = val

    if not unmapped:
        return None
    return json.dumps(unmapped, sort_keys=True, default=str, ensure_ascii=False)


def _extract_sha256(event: dict[str, Any]) -> str | None:
    direct = _extract_first(
        event,
        "file.hashes.sha256",
        "file.sha256",
        "process.file.hashes.sha256",
        "file_sha256",
    )
    if isinstance(direct, str):
        return direct
    for hashes_path in ("file.hashes", "process.file.hashes"):
        hashes = _lookup_path(event, hashes_path)
        if isinstance(hashes, dict):
            for k, v in hashes.items():
                if "256" in k.lower() and isinstance(v, str):
                    return v
        elif isinstance(hashes, list):
            for item in hashes:
                if not isinstance(item, dict):
                    continue
                alg = str(item.get("algorithm") or "").lower()
                alg_id = item.get("algorithm_id")
                if alg_id == 3 or "256" in alg:
                    val = item.get("value")
                    if isinstance(val, str):
                        return val
    return None


def _normalize_time(event: dict[str, Any]) -> tuple[str | None, str | None]:
    raw_time = _extract_first(event, "time", "time_dt", "timestamp")
    raw_ts = _extract_first(event, "timestamp", "time_dt", "time")

    def _to_iso(val: Any) -> str | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            sec = val / 1000.0 if abs(val) > 1e11 else float(val)
            try:
                return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            except (OverflowError, OSError, ValueError):
                return str(val)
        return str(val)

    time_str = _to_iso(raw_time) if isinstance(raw_time, (int, float)) else _as_str(raw_time)
    ts_str = _to_iso(raw_ts)
    return time_str, ts_str


def _normalize_event_row(event: dict[str, Any], index: int) -> tuple[Any, ...]:
    """Normalize an OCSF event row with class-accurate placement (NO user.name <-> actor.user.name copy)."""
    event_id = _as_str(_extract_first(event, "id", "metadata.uid")) or f"evt-{index:04d}"
    time_str, ts_str = _normalize_time(event)
    unmapped_json = _extract_unmapped(event)
    raw_json = json.dumps(event, sort_keys=True, default=str, ensure_ascii=False)

    return (
        event_id,
        time_str,
        ts_str,
        _as_int(_extract_first(event, "class_uid")),
        _as_int(_extract_first(event, "category_uid")),
        _as_int(_extract_first(event, "activity_id")),
        _as_int(_extract_first(event, "status_id")),
        _as_int(_extract_first(event, "severity_id")),
        _as_str(
            _extract_first(
                event,
                "metadata.log_source",
                "metadata.product.name",
                "metadata.log_name",
                "metadata.log_provider",
            )
        ),
        _as_str(_extract_first(event, "src_endpoint.ip")),
        _as_str(_extract_first(event, "dst_endpoint.ip")),
        _as_int(_extract_first(event, "dst_endpoint.port")),
        _as_str(_extract_first(event, "device.hostname", "device.name")),
        _as_str(_extract_first(event, "src_endpoint.hostname", "src_endpoint.name")),
        # Class-accurate OCSF identity placement: user.name (e.g. 3002 Auth) is NEVER copied from actor.user.name
        _as_str(_extract_first(event, "user.name", "user.uid", "target.user.name")),
        # actor.user.name (e.g. 1007 Process / 6003 API) is NEVER copied from user.name
        _as_str(_extract_first(event, "actor.user.name", "actor.user.uid")),
        _as_str(_extract_first(event, "actor.user.email_addr", "actor.user.email")),
        _as_str(_extract_first(event, "process.name", "actor.process.name")),
        _as_str(_extract_first(event, "process.cmd_line", "actor.process.cmd_line")),
        _as_str(
            _extract_first(
                event,
                "process.parent_process.name",
                "actor.process.parent_process.name",
            )
        ),
        _as_str(_extract_first(event, "file.path", "process.file.path")),
        _as_str(_extract_first(event, "file.name", "process.file.name")),
        _extract_sha256(event),
        _as_str(
            _extract_first(
                event,
                "http_request.url.url_string",
                "url.url_string",
                "http_request.url",
            )
        ),
        _as_str(_extract_first(event, "http_request.http_method", "http_request.method")),
        _as_int(_extract_first(event, "http_response.code", "http_response.status")),
        _as_str(_extract_first(event, "query.hostname", "query.name")),
        _as_str(_extract_first(event, "api.operation")),
        _as_str(_extract_first(event, "api.service.name", "api.service")),
        _as_str(_extract_first(event, "cloud.account.uid", "cloud.account.name")),
        _as_str(_extract_first(event, "cloud.region")),
        _as_str(_extract_first(event, "message", "status_detail", "raw_data")),
        unmapped_json,
        raw_json,
    )


def _build_raw_vendor_row(event: dict[str, Any], index: int) -> tuple[str, str | None, str, str]:
    """Build an unnormalized vendor log row for AblationArm.RAW (no OCSF schema columns)."""
    event_id = _as_str(_extract_first(event, "id", "metadata.uid")) or f"evt-{index:04d}"
    _, ingest_time = _normalize_time(event)
    source_type = (
        _as_str(
            _extract_first(
                event,
                "metadata.log_source",
                "metadata.product.name",
                "source_type",
                "log_source",
            )
        )
        or "unknown"
    )

    raw_vendor = event.get("raw_vendor_log")
    if isinstance(raw_vendor, str) and raw_vendor.strip():
        raw_log = raw_vendor
    elif isinstance(raw_vendor, (dict, list)):
        raw_log = json.dumps(raw_vendor, sort_keys=True, default=str, ensure_ascii=False)
    else:
        # Synthesize cold vendor JSON stripping OCSF normalization metadata keys
        ocsf_meta_keys = {
            "id",
            "time",
            "time_dt",
            "class_uid",
            "category_uid",
            "activity_id",
            "activity_name",
            "status_id",
            "severity_id",
            "disposition_id",
            "type_uid",
            "metadata",
            "metadata.log_source",
            "metadata.product.name",
            "metadata.uid",
        }
        vendor_payload: dict[str, Any] = {}
        for k, v in event.items():
            if k in ocsf_meta_keys or k.startswith("metadata."):
                continue
            # Flatten canonical OCSF dotted paths to leaf/vendor-like keys so raw arm has no OCSF schema
            leaf = k.rsplit(".", 1)[-1] if "." in k else k
            if leaf in vendor_payload and vendor_payload[leaf] != v:
                vendor_payload[k.replace(".", "_")] = v
            else:
                vendor_payload[leaf] = v
        raw_log = json.dumps(vendor_payload, sort_keys=True, default=str, ensure_ascii=False)

    return (event_id, ingest_time, source_type, raw_log)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _format_strict_ocsf_error(field_name: str, suggestion: str) -> str:
    return f"Invalid OCSF field '{field_name}': use canonical OCSF 1.10.0 path '{suggestion}'"


def _strip_sql_comments_and_literals(sql: str) -> tuple[str, str]:
    """Return (sql_without_comments, sql_with_string_literals_blanked)."""
    out_no_comments: list[str] = []
    out_masked: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out_no_comments.append(ch)
            out_masked.append("'")
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        out_no_comments.append("''")
                        i += 2
                        continue
                    out_no_comments.append("'")
                    out_masked.append("'")
                    i += 1
                    break
                out_no_comments.append(sql[i])
                i += 1
            continue
        if ch == '"':
            out_no_comments.append(ch)
            out_masked.append(ch)
            i += 1
            while i < n:
                out_no_comments.append(sql[i])
                out_masked.append(sql[i])
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        out_no_comments.append('"')
                        out_masked.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out_no_comments.append(" ")
            out_masked.append(" ")
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out_no_comments.append(" ")
            out_masked.append(" ")
            continue
        out_no_comments.append(ch)
        out_masked.append(ch)
        i += 1
    return "".join(out_no_comments).strip(), "".join(out_masked).strip()


def validate_readonly_sql(sql: str) -> str:
    """Validate that SQL is a single read-only SELECT/WITH statement; return cleaned SQL."""
    if not sql or not sql.strip():
        raise ValueError("Empty SQL query.")
    cleaned, masked = _strip_sql_comments_and_literals(sql)
    if masked.endswith(";"):
        masked = masked[:-1].rstrip()
        cleaned = cleaned[:-1].rstrip()
    if ";" in masked:
        raise ValueError("Multiple SQL statements are not allowed.")

    first_token_match = re.match(r"^\s*([A-Za-z_]+)", masked)
    if not first_token_match:
        raise ValueError("SQL must begin with SELECT or WITH.")
    first_kw = first_token_match.group(1).upper()
    if first_kw not in ("SELECT", "WITH"):
        raise ValueError(f"Only read-only SELECT/WITH queries are allowed (got {first_kw}).")

    kw_match = _FORBIDDEN_SQL_KEYWORDS_RE.search(masked)
    if kw_match:
        raise ValueError(f"Forbidden SQL keyword: {kw_match.group(1).upper()}")

    func_match = _FORBIDDEN_SQL_FUNCS_RE.search(masked)
    if func_match:
        raise ValueError(f"Forbidden file/system SQL function: {func_match.group(1)}")

    return cleaned


# ── nPL Tokenizer & Recursive-Descent Parser ────────────────────────────────────


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split text on top-level `sep` characters outside quotes and parentheses."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(text):
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf).strip())
    return parts


def _split_pipeline(query: str) -> list[str]:
    return _split_top_level(query, "|")


@dataclass(frozen=True)
class _Tok:
    kind: str  # "WORD" | "STRING" | "OP" | "LPAREN" | "RPAREN" | "COMMA"
    value: str


def _tokenize_expr(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(_Tok("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Tok("RPAREN", ")"))
            i += 1
            continue
        if ch == ",":
            tokens.append(_Tok("COMMA", ","))
            i += 1
            continue
        if text[i : i + 2] in ("!=", ">=", "<="):
            tokens.append(_Tok("OP", text[i : i + 2]))
            i += 2
            continue
        if ch in ("=", ">", "<"):
            tokens.append(_Tok("OP", ch))
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            chars: list[str] = []
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    chars.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                chars.append(text[i])
                i += 1
            tokens.append(_Tok("STRING", "".join(chars)))
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in "(),=<>":
            if text[i : i + 2] == "!=":
                break
            i += 1
        word = text[start:i]
        if word:
            tokens.append(_Tok("WORD", word))
        else:
            tokens.append(_Tok("WORD", text[i]))
            i += 1
    return tokens


def _wildcard_to_ilike(pattern: str) -> str:
    escaped = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return escaped.replace("*", "%")


def _try_numeric(val: str) -> int | float | None:
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return None


def _resolve_ocsf_field(
    field_name: str,
    *,
    strict_ocsf: bool,
    stage_columns: dict[str, tuple[str, bool]] | None = None,
    computed_columns: dict[str, tuple[str, bool]] | None = None,
) -> tuple[str, bool]:
    """Resolve an nPL field name to a DuckDB SQL expression and numeric flag."""
    lower = field_name.lower()

    # 1. Computed columns added via | eval take priority
    if computed_columns and lower in computed_columns:
        return computed_columns[lower]

    # 2. Projected stage columns (after | stats or | table)
    if stage_columns is not None:
        if lower in stage_columns:
            return stage_columns[lower]
        if strict_ocsf and lower in LEGACY_OCSF_ALIASES:
            raise StrictOcsfError(_format_strict_ocsf_error(field_name, LEGACY_OCSF_ALIASES[lower]))
        canonical = (STRICT_OCSF_FIELDS if strict_ocsf else FIELD_ALIASES).get(lower)
        if canonical and canonical in stage_columns:
            return stage_columns[canonical]
        raise ValueError(f"Unknown field {field_name!r} in current pipeline stage.")

    # 3. Strict OCSF rejection of legacy UDM/ECS/snake_case aliases
    if strict_ocsf and lower in LEGACY_OCSF_ALIASES:
        raise StrictOcsfError(_format_strict_ocsf_error(field_name, LEGACY_OCSF_ALIASES[lower]))

    # 4. Direct OCSF column mapping
    alias_map = STRICT_OCSF_FIELDS if strict_ocsf else FIELD_ALIASES
    if lower in alias_map:
        col = alias_map[lower]
        return _quote_ident(col), col in INT_COLUMNS

    if not _SAFE_JSON_PATH_RE.match(field_name):
        raise ValueError(f"Invalid field name: {field_name!r}")

    # 5. unmapped.<subpath> JSON extraction
    if lower.startswith("unmapped."):
        subpath = field_name[len("unmapped.") :]
        if not subpath or not _SAFE_JSON_PATH_RE.match(subpath):
            raise ValueError(f"Invalid unmapped field path: {field_name!r}")
        expr = (
            f"COALESCE("
            f"json_extract_string(unmapped, '$.{subpath}'), "
            f"json_extract_string(unmapped, '$.\"{subpath}\"'), "
            f"json_extract_string(raw_event_json, '$.\"{field_name}\"'), "
            f"json_extract_string(raw_event_json, '$.{field_name}'))"
        )
        return expr, False

    # 6. Fallback: canonical dotted OCSF paths not promoted to dedicated columns (e.g. traffic.bytes_out)
    flat_path = f'$."{field_name}"'
    nested_path = f"$.{field_name}"
    expr = (
        f"COALESCE(json_extract_string(raw_event_json, '{flat_path}'), "
        f"json_extract_string(raw_event_json, '{nested_path}'))"
    )
    return expr, False


class _NplExprParser:
    """Recursive-descent parser compiling an nPL boolean filter into parameterized DuckDB SQL."""

    def __init__(
        self,
        tokens: list[_Tok],
        params: list[Any],
        stage_columns: dict[str, tuple[str, bool]] | None = None,
        computed_columns: dict[str, tuple[str, bool]] | None = None,
        strict_ocsf: bool = True,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.params = params
        self.stage_columns = stage_columns
        self.computed_columns = computed_columns
        self.strict_ocsf = strict_ocsf

    def _peek(self, offset: int = 0) -> _Tok | None:
        idx = self.pos + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def _consume(self) -> _Tok:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _resolve_field(self, field_name: str) -> tuple[str, bool]:
        return _resolve_ocsf_field(
            field_name,
            strict_ocsf=self.strict_ocsf,
            stage_columns=self.stage_columns,
            computed_columns=self.computed_columns,
        )

    def parse(self) -> str:
        if not self.tokens:
            return "TRUE"
        sql = self._parse_or()
        if self.pos < len(self.tokens):
            raise ValueError(f"Unexpected token {self.tokens[self.pos].value!r} in nPL filter.")
        return sql

    def _parse_or(self) -> str:
        left = self._parse_and()
        while (tok := self._peek()) is not None and tok.kind == "WORD" and tok.value.upper() == "OR":
            self._consume()
            right = self._parse_and()
            left = f"({left} OR {right})"
        return left

    def _parse_and(self) -> str:
        left = self._parse_not()
        while (tok := self._peek()) is not None:
            if tok.kind == "RPAREN":
                break
            if tok.kind == "WORD" and tok.value.upper() == "OR":
                break
            if tok.kind == "WORD" and tok.value.upper() == "AND":
                self._consume()
            right = self._parse_not()
            left = f"({left} AND {right})"
        return left

    def _parse_not(self) -> str:
        tok = self._peek()
        if tok is not None and tok.kind == "WORD" and tok.value.upper() == "NOT":
            self._consume()
            inner = self._parse_not()
            return f"(NOT COALESCE(({inner}), FALSE))"
        return self._parse_primary()

    def _parse_primary(self) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of nPL expression.")

        if tok.kind == "LPAREN":
            self._consume()
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise ValueError("Unclosed '(' in nPL expression.")
            self._consume()
            return f"({inner})"

        if tok.kind == "WORD":
            nxt = self._peek(1)
            nxt2 = self._peek(2)
            if nxt is not None and nxt.kind == "WORD" and nxt.value.upper() == "IN":
                field_name = self._consume().value
                self._consume()  # IN
                return self._parse_in_list(field_name, negated=False)
            if (
                nxt is not None
                and nxt.kind == "WORD"
                and nxt.value.upper() == "NOT"
                and nxt2 is not None
                and nxt2.kind == "WORD"
                and nxt2.value.upper() == "IN"
            ):
                field_name = self._consume().value
                self._consume()  # NOT
                self._consume()  # IN
                return self._parse_in_list(field_name, negated=True)
            if nxt is not None and nxt.kind == "OP":
                field_name = self._consume().value
                op = self._consume().value
                val_tok = self._peek()
                if val_tok is None or val_tok.kind not in ("WORD", "STRING"):
                    raise ValueError(f"Expected value after {field_name}{op}.")
                self._consume()
                return self._compile_comparison(field_name, op, val_tok.value)

        # Bare keyword search (or match-all `*`)
        term = self._consume()
        if term.kind == "WORD" and term.value == "*":
            return "TRUE"
        if self.stage_columns is not None:
            raise ValueError(f"Expected predicate in where clause near {term.value!r}.")
        pattern = f"%{_wildcard_to_ilike(term.value)}%"
        self.params.extend([pattern, pattern])
        return "(COALESCE(message, '') ILIKE ? ESCAPE '\\' OR raw_event_json ILIKE ? ESCAPE '\\')"

    def _parse_in_list(self, field_name: str, *, negated: bool) -> str:
        lp = self._peek()
        if lp is None or lp.kind != "LPAREN":
            raise ValueError(f"Expected '(' after {field_name} IN.")
        self._consume()
        values: list[str] = []
        while (tok := self._peek()) is not None and tok.kind != "RPAREN":
            if tok.kind == "COMMA":
                self._consume()
                continue
            if tok.kind in ("WORD", "STRING"):
                values.append(self._consume().value)
                continue
            raise ValueError(f"Unexpected token {tok.value!r} in IN list.")
        if self._peek() is None:
            raise ValueError(f"Unclosed '(' in {field_name} IN (...).")
        self._consume()  # RPAREN
        if not values:
            return "TRUE" if negated else "FALSE"

        col_expr, is_numeric = self._resolve_field(field_name)
        if is_numeric and all(_try_numeric(v) is not None for v in values):
            placeholders = ", ".join("?" for _ in values)
            self.params.extend(_try_numeric(v) for v in values)
            op = "NOT IN" if negated else "IN"
            return f"({col_expr} IS NOT NULL AND {col_expr} {op} ({placeholders}))"

        placeholders = ", ".join("LOWER(?)" for _ in values)
        self.params.extend(values)
        if negated:
            return f"({col_expr} IS NULL OR LOWER(CAST({col_expr} AS VARCHAR)) NOT IN ({placeholders}))"
        return f"({col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) IN ({placeholders}))"

    def _compile_comparison(self, field_name: str, op: str, value: str) -> str:
        col_expr, is_numeric = self._resolve_field(field_name)

        if op in ("=", "!=") and "*" in value:
            if value == "*":
                return f"({col_expr} IS NOT NULL)" if op == "=" else f"({col_expr} IS NULL)"
            ilike_pat = _wildcard_to_ilike(value)
            self.params.append(ilike_pat)
            if op == "=":
                return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) ILIKE ? ESCAPE '\\')"
            return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) NOT ILIKE ? ESCAPE '\\')"

        num_val = _try_numeric(value)
        if (is_numeric or op in (">", ">=", "<", "<=")) and num_val is not None:
            self.params.append(num_val)
            if is_numeric:
                return f"({col_expr} IS NOT NULL AND {col_expr} {op} ?)"
            return f"({col_expr} IS NOT NULL AND TRY_CAST({col_expr} AS DOUBLE) {op} ?)"

        self.params.append(value)
        if op == "=":
            return f"({col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) = LOWER(?))"
        if op == "!=":
            return f"({col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) != LOWER(?))"
        return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) {op} ?)"


def _infer_duckdb_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "VARCHAR"
    if all(isinstance(v, bool) for v in non_null):
        return "BOOLEAN"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "BIGINT"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "DOUBLE"
    return "VARCHAR"


def _coerce_enrichment_val(val: Any, dtype: str) -> Any:
    if val is None:
        return None
    if dtype == "BOOLEAN":
        return bool(val)
    if dtype == "BIGINT":
        return int(val)
    if dtype == "DOUBLE":
        return float(val)
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True, default=str, ensure_ascii=False)
    return str(val)


class OcsfQueryEngine:
    """In-memory DuckDB OCSF 1.10.0 query engine with strict schema enforcement and 4-arm ablation."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        edr_context: dict[str, Any] | None = None,
        enrichment: EnrichmentTables | Mapping[str, list[dict[str, Any]]] | None = None,
        ablation_arm: AblationArm | str = AblationArm.NANO_FULL,
        strict_ocsf: bool = True,
        auto_record_seen: bool = True,
    ) -> None:
        self._edr_context: dict[str, Any] = dict(edr_context) if edr_context else {}
        self.ablation_arm: AblationArm = _normalize_ablation_arm(ablation_arm)
        self.strict_ocsf: bool = bool(strict_ocsf)
        self.auto_record_seen: bool = bool(auto_record_seen)
        self.valid_event_ids: set[str] = set()
        self.seen_event_ids: set[str] = set()
        self._available_tables: list[str] = []
        self._conn = duckdb.connect(":memory:")
        self._register_sql_helpers()
        self._initialize_arm(events, enrichment)

    @property
    def available_tables(self) -> tuple[str, ...]:
        """Return the DuckDB table/view names exposed in the active ablation arm."""
        return tuple(self._available_tables)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _register_sql_helpers(self) -> None:
        """Register pure-SQL base64_decode / hex_decode helpers alongside native from_base64."""
        self._conn.execute(
            """
            CREATE MACRO base64_decode(s) AS (
                CASE
                    WHEN s IS NULL THEN NULL
                    ELSE TRY(
                        replace(
                            decode(from_base64(
                                trim(CAST(s AS VARCHAR)) ||
                                repeat('=', (4 - (length(trim(CAST(s AS VARCHAR))) % 4)) % 4)
                            )),
                            chr(0),
                            ''
                        )
                    )
                END
            )
            """
        )
        self._conn.execute(
            """
            CREATE MACRO hex_decode(s) AS (
                CASE
                    WHEN s IS NULL THEN NULL
                    ELSE TRY(decode(unhex(trim(CAST(s AS VARCHAR)))))
                END
            )
            """
        )

    def _initialize_arm(
        self,
        events: list[dict[str, Any]],
        enrichment: EnrichmentTables | Mapping[str, list[dict[str, Any]]] | None,
    ) -> None:
        if self.ablation_arm == AblationArm.RAW:
            self._load_raw_events(events)
        else:
            self._load_ocsf_events(events)
            if self.ablation_arm in (AblationArm.LEDGER, AblationArm.NANO_FULL):
                self._build_behavior_ledger()
            if self.ablation_arm == AblationArm.NANO_FULL:
                self._load_enrichment_tables(enrichment)

        # Defense-in-depth: disable all external filesystem/HTTP/extension access in DuckDB
        self._conn.execute("SET enable_external_access = false")

    def _load_raw_events(self, events: list[dict[str, Any]]) -> None:
        self._conn.execute(
            "CREATE TABLE raw_events ("
            "id VARCHAR, ingest_time VARCHAR, source_type VARCHAR, raw_log VARCHAR)"
        )
        rows = [_build_raw_vendor_row(ev, idx) for idx, ev in enumerate(events)]
        self.valid_event_ids = {str(r[0]) for r in rows}
        if rows:
            self._conn.executemany("INSERT INTO raw_events VALUES (?, ?, ?, ?)", rows)
        self._available_tables = ["raw_events"]

    def _load_ocsf_events(self, events: list[dict[str, Any]]) -> None:
        col_defs = ", ".join(f"{name} {dtype}" for name, dtype in OCSF_COLUMNS)
        self._conn.execute(f"CREATE TABLE ocsf_events ({col_defs})")

        rows = [_normalize_event_row(ev, idx) for idx, ev in enumerate(events)]
        self.valid_event_ids = {str(r[0]) for r in rows}

        if rows:
            placeholders = ", ".join("?" for _ in OCSF_COLUMNS)
            self._conn.executemany(
                f"INSERT INTO ocsf_events VALUES ({placeholders})",
                rows,
            )

        alias_selects = ", ".join(
            f'{col} AS "{dotted}"' for col, dotted in DOTTED_VIEW_ALIASES
        )
        self._conn.execute(
            f"CREATE VIEW events AS SELECT *, {alias_selects} FROM ocsf_events"
        )
        self._available_tables.extend(["ocsf_events", "events"])

    def _build_behavior_ledger(self) -> None:
        """Compute programmatic behavior_ledger directly over the real full OCSF haystack."""
        self._conn.execute(
            """
            CREATE TABLE behavior_ledger (
                entity_type VARCHAR,
                entity_value VARCHAR,
                field_name VARCHAR,
                observed_count BIGINT,
                total_events BIGINT,
                prevalence_pct DOUBLE,
                distinct_sources BIGINT,
                first_seen VARCHAR,
                last_seen VARCHAR
            )
            """
        )
        dimensions = (
            ("user", "user_name", "user.name"),
            ("user", "actor_user_name", "actor.user.name"),
            ("host", "device_hostname", "device.hostname"),
            ("ip", "src_ip", "src_endpoint.ip"),
            ("ip", "dst_ip", "dst_endpoint.ip"),
            ("process", "process_name", "process.name"),
            ("domain", "dns_hostname", "query.hostname"),
            ("api", "api_operation", "api.operation"),
        )
        for ent_type, col_name, ocsf_field in dimensions:
            self._conn.execute(
                f"""
                INSERT INTO behavior_ledger
                WITH tot AS (SELECT COUNT(*) AS n FROM ocsf_events)
                SELECT
                    ? AS entity_type,
                    {col_name} AS entity_value,
                    ? AS field_name,
                    COUNT(*) AS observed_count,
                    MAX(tot.n) AS total_events,
                    CASE WHEN MAX(tot.n) > 0
                         THEN ROUND(COUNT(*) * 100.0 / MAX(tot.n), 2)
                         ELSE 0.0
                    END AS prevalence_pct,
                    COUNT(DISTINCT metadata_log_source) AS distinct_sources,
                    MIN(timestamp) AS first_seen,
                    MAX(timestamp) AS last_seen
                FROM ocsf_events, tot
                WHERE {col_name} IS NOT NULL AND {col_name} != ''
                GROUP BY {col_name}
                """,
                [ent_type, ocsf_field],
            )
        self._available_tables.append("behavior_ledger")

    def _load_enrichment_tables(
        self,
        enrichment: EnrichmentTables | Mapping[str, list[dict[str, Any]]] | None,
    ) -> None:
        if isinstance(enrichment, EnrichmentTables):
            table_data: dict[str, list[dict[str, Any]]] = {
                "dhcp_leases": list(enrichment.dhcp_leases),
                "asset_inventory": list(enrichment.asset_inventory),
                "change_history": list(enrichment.change_history),
                "identity_aliases": list(enrichment.identity_aliases),
                "sensor_health": list(enrichment.sensor_health),
            }
        elif isinstance(enrichment, Mapping):
            table_data = {
                name: list(enrichment.get(name) or [])
                for name in _ENRICHMENT_DEFAULT_SCHEMAS
            }
        else:
            table_data = {name: [] for name in _ENRICHMENT_DEFAULT_SCHEMAS}

        for table_name, records in table_data.items():
            self._create_enrichment_table(table_name, records)
            self._available_tables.append(table_name)

    def _create_enrichment_table(
        self,
        table_name: str,
        records: list[dict[str, Any]],
    ) -> None:
        if not records:
            cols = _ENRICHMENT_DEFAULT_SCHEMAS[table_name]
            col_defs = ", ".join(f"{_quote_ident(c)} VARCHAR" for c in cols)
            self._conn.execute(f"CREATE TABLE {_quote_ident(table_name)} ({col_defs})")
            return

        # Deterministic union of all keys across records
        seen_cols: list[str] = []
        seen_set: set[str] = set()
        for rec in records:
            if not isinstance(rec, dict):
                continue
            for k in rec:
                key_str = str(k)
                if key_str not in seen_set:
                    seen_set.add(key_str)
                    seen_cols.append(key_str)

        if not seen_cols:
            cols = _ENRICHMENT_DEFAULT_SCHEMAS[table_name]
            col_defs = ", ".join(f"{_quote_ident(c)} VARCHAR" for c in cols)
            self._conn.execute(f"CREATE TABLE {_quote_ident(table_name)} ({col_defs})")
            return

        col_types = {
            col: _infer_duckdb_type([rec.get(col) for rec in records if isinstance(rec, dict)])
            for col in seen_cols
        }
        col_defs = ", ".join(f"{_quote_ident(c)} {col_types[c]}" for c in seen_cols)
        self._conn.execute(f"CREATE TABLE {_quote_ident(table_name)} ({col_defs})")

        placeholders = ", ".join("?" for _ in seen_cols)
        rows = [
            tuple(_coerce_enrichment_val(rec.get(c), col_types[c]) for c in seen_cols)
            for rec in records
            if isinstance(rec, dict)
        ]
        if rows:
            self._conn.executemany(
                f"INSERT INTO {_quote_ident(table_name)} VALUES ({placeholders})",
                rows,
            )

    def record_delivered_ids(self, ids: Iterable[str]) -> set[str]:
        """Explicitly record event IDs that survived post-truncation delivery to the model."""
        added: set[str] = set()
        for raw_id in ids:
            if isinstance(raw_id, str):
                cleaned = raw_id.strip()
                if cleaned in self.valid_event_ids and cleaned not in self.seen_event_ids:
                    self.seen_event_ids.add(cleaned)
                    added.add(cleaned)
        return added

    def _record_seen_ids(self, rows: list[dict[str, Any]]) -> None:
        if not self.auto_record_seen:
            return
        ids: list[str] = []
        for row in rows:
            for key in ("id", "metadata.uid"):
                val = row.get(key)
                if isinstance(val, str):
                    ids.append(val)
        if ids:
            self.record_delivered_ids(ids)

    def _resolve_column_for_stage(
        self,
        field_name: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]] | None = None,
    ) -> tuple[str, bool]:
        return _resolve_ocsf_field(
            field_name,
            strict_ocsf=self.strict_ocsf,
            stage_columns=stage_cols,
            computed_columns=computed_cols,
        )

    def search_npl(self, query: str, limit: int = 25) -> QueryResult:
        """Transpile and execute an nPL-subset query against ocsf_events."""
        if self.ablation_arm == AblationArm.RAW:
            return QueryResult(
                ok=False,
                rows=[],
                total_matched=0,
                error=_RAW_ARM_OCSF_ERROR,
                executed_sql=None,
            )

        try:
            sql, params, effective_limit, compact_rows = self._compile_npl(query, limit)
            count_row = self._conn.execute(
                f"SELECT COUNT(*) FROM ({sql}) AS _npl_count",
                params,
            ).fetchone()
            total_matched = int(count_row[0]) if count_row else 0

            final_sql = f"SELECT * FROM ({sql}) AS _npl_res LIMIT {int(effective_limit)}"
            cur = self._conn.execute(final_sql, params)
            col_names = [desc[0] for desc in cur.description]
            raw_rows = cur.fetchall()

            rows: list[dict[str, Any]] = []
            for tup in raw_rows:
                row_dict = dict(zip(col_names, tup, strict=True))
                if compact_rows:
                    row_dict = {
                        k: v
                        for k, v in row_dict.items()
                        if k != "raw_event_json" and v is not None
                    }
                rows.append(row_dict)

            self._record_seen_ids(rows)
            return QueryResult(
                ok=True,
                rows=rows,
                total_matched=total_matched,
                error=None,
                executed_sql=final_sql,
            )
        except Exception as exc:  # noqa: BLE001
            return QueryResult(
                ok=False,
                rows=[],
                total_matched=0,
                error=str(exc),
                executed_sql=None,
            )

    def _compile_npl(
        self,
        query: str,
        default_limit: int,
    ) -> tuple[str, list[Any], int, bool]:
        stages = _split_pipeline(query or "")
        base_filter = stages[0] if stages else ""
        pipe_stages = [s for s in stages[1:] if s]

        params: list[Any] = []
        tokens = _tokenize_expr(base_filter)
        where_sql = _NplExprParser(
            tokens,
            params,
            stage_columns=None,
            computed_columns=None,
            strict_ocsf=self.strict_ocsf,
        ).parse()

        current_sql = f"SELECT * FROM ocsf_events WHERE {where_sql}"
        stage_cols: dict[str, tuple[str, bool]] | None = None
        computed_cols: dict[str, tuple[str, bool]] = {}
        effective_limit = max(1, int(default_limit))
        compact_rows = True

        for idx, stage in enumerate(pipe_stages):
            parts = stage.split(None, 1)
            cmd = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
            alias_tbl = f"_s{idx}"

            if cmd == "stats":
                current_sql, stage_cols = self._compile_stats_stage(
                    current_sql, alias_tbl, rest, stage_cols, computed_cols
                )
                computed_cols = {}
                compact_rows = False
            elif cmd == "eval":
                current_sql, computed_cols = self._compile_eval_stage(
                    current_sql, alias_tbl, rest, params, stage_cols, computed_cols
                )
            elif cmd == "dedup":
                current_sql = self._compile_dedup_stage(
                    current_sql, alias_tbl, rest, stage_cols, computed_cols
                )
            elif cmd == "sort":
                current_sql, sort_limit = self._compile_sort_stage(
                    current_sql, alias_tbl, rest, stage_cols, computed_cols
                )
                if sort_limit is not None:
                    effective_limit = min(effective_limit, sort_limit)
            elif cmd == "head":
                n_val = _as_int(rest.split()[0] if rest else None)
                if n_val is None or n_val < 1:
                    raise ValueError(f"Invalid head count: {rest!r}")
                current_sql = f"SELECT * FROM ({current_sql}) AS {alias_tbl} LIMIT {n_val}"
                effective_limit = min(effective_limit, n_val)
            elif cmd == "table":
                current_sql, stage_cols = self._compile_table_stage(
                    current_sql, alias_tbl, rest, stage_cols, computed_cols
                )
                computed_cols = {}
                compact_rows = False
            elif cmd == "where":
                if not rest:
                    raise ValueError("Empty condition in | where stage.")
                w_tokens = _tokenize_expr(rest)
                w_sql = _NplExprParser(
                    w_tokens,
                    params,
                    stage_columns=stage_cols,
                    computed_columns=computed_cols,
                    strict_ocsf=self.strict_ocsf,
                ).parse()
                current_sql = f"SELECT * FROM ({current_sql}) AS {alias_tbl} WHERE {w_sql}"
            else:
                raise ValueError(f"Unsupported nPL pipe command: {cmd!r}")

        return current_sql, params, effective_limit, compact_rows

    def _compile_eval_expr(
        self,
        raw_expr: str,
        params: list[Any],
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> tuple[str, bool]:
        """Compile a safe nPL eval RHS expression (supports base64_decode / from_base64 / regex_extract)."""
        expr = raw_expr.strip()
        if not expr:
            raise ValueError("Empty expression in | eval.")

        # Quoted string literal
        if len(expr) >= 2 and expr[0] == expr[-1] and expr[0] in ("'", '"'):
            inner = expr[1:-1].replace(f"\\{expr[0]}", expr[0]).replace("\\\\", "\\")
            params.append(inner)
            return "?", False

        # Numeric literal
        num = _try_numeric(expr)
        if num is not None:
            params.append(num)
            return "?", True

        # Function call: fn(arg1, arg2, ...)
        fn_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", expr, flags=re.DOTALL)
        if fn_match:
            fn_name = fn_match.group(1).lower()
            raw_args = fn_match.group(2).strip()
            args = [a for a in _split_top_level(raw_args, ",") if a] if raw_args else []

            if fn_name in ("base64_decode", "from_base64"):
                if len(args) != 1:
                    raise ValueError(f"{fn_name}() expects exactly 1 argument.")
                arg_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                return f"base64_decode({arg_sql})", False

            if fn_name in ("hex_decode", "from_hex"):
                if len(args) != 1:
                    raise ValueError(f"{fn_name}() expects exactly 1 argument.")
                arg_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                return f"hex_decode({arg_sql})", False

            if fn_name in ("lower", "upper", "trim"):
                if len(args) != 1:
                    raise ValueError(f"{fn_name}() expects exactly 1 argument.")
                arg_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                return f"{fn_name.upper()}(CAST({arg_sql} AS VARCHAR))", False

            if fn_name in ("len", "length"):
                if len(args) != 1:
                    raise ValueError(f"{fn_name}() expects exactly 1 argument.")
                arg_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                return f"LENGTH(CAST({arg_sql} AS VARCHAR))", True

            if fn_name == "substr":
                if len(args) not in (2, 3):
                    raise ValueError("substr() expects 2 or 3 arguments.")
                src_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                start_sql, _ = self._compile_eval_expr(args[1], params, stage_cols, computed_cols)
                if len(args) == 3:
                    len_sql, _ = self._compile_eval_expr(args[2], params, stage_cols, computed_cols)
                    return f"SUBSTR(CAST({src_sql} AS VARCHAR), {start_sql}, {len_sql})", False
                return f"SUBSTR(CAST({src_sql} AS VARCHAR), {start_sql})", False

            if fn_name == "replace":
                if len(args) != 3:
                    raise ValueError("replace() expects 3 arguments.")
                src_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                old_sql, _ = self._compile_eval_expr(args[1], params, stage_cols, computed_cols)
                new_sql, _ = self._compile_eval_expr(args[2], params, stage_cols, computed_cols)
                return f"REPLACE(CAST({src_sql} AS VARCHAR), {old_sql}, {new_sql})", False

            if fn_name == "coalesce":
                if len(args) < 2:
                    raise ValueError("coalesce() expects at least 2 arguments.")
                compiled = [
                    self._compile_eval_expr(a, params, stage_cols, computed_cols)[0] for a in args
                ]
                return f"COALESCE({', '.join(compiled)})", False

            if fn_name in ("regex_extract", "regexp_extract"):
                if len(args) not in (2, 3):
                    raise ValueError(f"{fn_name}() expects 2 or 3 arguments.")
                src_sql, _ = self._compile_eval_expr(args[0], params, stage_cols, computed_cols)
                pat_sql, _ = self._compile_eval_expr(args[1], params, stage_cols, computed_cols)
                if len(args) == 3:
                    grp_sql, _ = self._compile_eval_expr(args[2], params, stage_cols, computed_cols)
                else:
                    # Default to capture group 1 if the pattern contains a capture group
                    grp_idx = 1 if "(" in args[1] and ")" in args[1] else 0
                    grp_sql = str(grp_idx)
                return f"REGEXP_EXTRACT(CAST({src_sql} AS VARCHAR), {pat_sql}, {grp_sql})", False

            raise ValueError(f"Unsupported nPL eval function: {fn_name!r}")

        # Bare field reference
        return self._resolve_column_for_stage(expr, stage_cols, computed_cols)

    def _compile_eval_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        params: list[Any],
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> tuple[str, dict[str, tuple[str, bool]]]:
        if not rest:
            raise ValueError("Empty | eval specification.")

        assignments = [a for a in _split_top_level(rest, ",") if a]
        if not assignments:
            raise ValueError("Expected assignment in | eval (e.g. | eval decoded=base64_decode(unmapped.payload)).")

        new_computed = dict(computed_cols)
        select_adds: list[str] = []
        stage_params: list[Any] = []

        for assign in assignments:
            eq_idx = assign.find("=")
            if eq_idx <= 0:
                raise ValueError(f"Invalid | eval assignment (expected name=expr): {assign!r}")
            target = assign[:eq_idx].strip()
            rhs = assign[eq_idx + 1 :].strip()
            if not _SAFE_EVAL_TARGET_RE.match(target):
                raise ValueError(f"Invalid | eval target field name: {target!r}")
            rhs_sql, is_num = self._compile_eval_expr(rhs, stage_params, stage_cols, new_computed)
            select_adds.append(f"{rhs_sql} AS {_quote_ident(target)}")
            new_computed[target.lower()] = (_quote_ident(target), is_num)

        # SELECT list appears BEFORE prev_sql in the wrapped SQL, so prepend stage_params
        if stage_params:
            params[:0] = stage_params

        sql = f"SELECT *, {', '.join(select_adds)} FROM ({prev_sql}) AS {alias_tbl}"
        return sql, new_computed

    def _compile_stats_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> tuple[str, dict[str, tuple[str, bool]]]:
        if not rest:
            raise ValueError("Empty | stats specification.")

        by_match = re.search(r"\bby\b", rest, flags=re.IGNORECASE)
        if by_match:
            agg_part = rest[: by_match.start()].strip()
            by_part = rest[by_match.end() :].strip()
        else:
            agg_part = rest.strip()
            by_part = ""

        agg_specs = [a.strip() for a in agg_part.split(",") if a.strip()]
        if not agg_specs:
            raise ValueError("Expected aggregation in | stats.")

        select_exprs: list[str] = []
        group_exprs: list[str] = []
        new_cols: dict[str, tuple[str, bool]] = {}

        if by_part:
            by_fields = [f.strip() for f in re.split(r"[,\s]+", by_part) if f.strip()]
            for bf in by_fields:
                col_expr, is_num = self._resolve_column_for_stage(bf, stage_cols, computed_cols)
                out_name = bf
                select_exprs.append(f"{col_expr} AS {_quote_ident(out_name)}")
                group_exprs.append(col_expr)
                new_cols[out_name.lower()] = (_quote_ident(out_name), is_num)
                canonical = (STRICT_OCSF_FIELDS if self.strict_ocsf else FIELD_ALIASES).get(
                    out_name.lower()
                )
                if canonical:
                    new_cols[canonical] = (_quote_ident(out_name), is_num)

        for spec in agg_specs:
            as_match = re.match(r"^(.*?)\s+as\s+([A-Za-z_][A-Za-z0-9_.-]*)$", spec, re.IGNORECASE)
            if as_match:
                raw_fn = as_match.group(1).strip()
                out_alias = as_match.group(2).strip()
            else:
                raw_fn = spec.strip()
                out_alias = None

            low_fn = raw_fn.lower()
            if low_fn in ("count", "count()", "count(*)"):
                alias_name = out_alias or "count"
                select_exprs.append(f"COUNT(*) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), True)
                continue

            fn_match = re.match(r"^([A-Za-z_]+)\(\s*(.*?)\s*\)$", raw_fn)
            if not fn_match:
                raise ValueError(f"Unsupported stats aggregation: {spec!r}")
            fn_name = fn_match.group(1).lower()
            fn_arg = fn_match.group(2).strip()
            col_expr, is_num = self._resolve_column_for_stage(fn_arg, stage_cols, computed_cols)

            if fn_name in ("dc", "distinct_count"):
                alias_name = out_alias or f"dc_{fn_arg}"
                select_exprs.append(f"COUNT(DISTINCT {col_expr}) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), True)
            elif fn_name == "count":
                alias_name = out_alias or f"count_{fn_arg}"
                select_exprs.append(f"COUNT({col_expr}) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), True)
            elif fn_name in ("sum", "avg"):
                alias_name = out_alias or f"{fn_name}_{fn_arg}"
                num_expr = col_expr if is_num else f"TRY_CAST({col_expr} AS DOUBLE)"
                select_exprs.append(f"{fn_name.upper()}({num_expr}) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), True)
            elif fn_name in ("min", "max"):
                alias_name = out_alias or f"{fn_name}_{fn_arg}"
                select_exprs.append(f"{fn_name.upper()}({col_expr}) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), is_num)
            elif fn_name == "values":
                alias_name = out_alias or f"values_{fn_arg}"
                select_exprs.append(f"LIST(DISTINCT {col_expr}) AS {_quote_ident(alias_name)}")
                new_cols[alias_name.lower()] = (_quote_ident(alias_name), False)
            else:
                raise ValueError(f"Unsupported stats function: {fn_name!r}")

        sql = f"SELECT {', '.join(select_exprs)} FROM ({prev_sql}) AS {alias_tbl}"
        if group_exprs:
            sql += f" GROUP BY {', '.join(group_exprs)}"
        return sql, new_cols

    def _compile_dedup_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> str:
        fields = [f.strip() for f in re.split(r"[,\s]+", rest) if f.strip()]
        if not fields:
            raise ValueError("Expected at least one field in | dedup.")
        resolved = [
            self._resolve_column_for_stage(f, stage_cols, computed_cols)[0] for f in fields
        ]
        dedup_list = ", ".join(resolved)
        order_extra = ""
        if stage_cols is None or "timestamp" in stage_cols:
            order_extra = ", timestamp DESC NULLS LAST"
        return (
            f"SELECT DISTINCT ON ({dedup_list}) * FROM ({prev_sql}) AS {alias_tbl} "
            f"ORDER BY {dedup_list}{order_extra}"
        )

    def _compile_sort_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> tuple[str, int | None]:
        raw_items = [tok for tok in re.split(r"[,\s]+", rest) if tok]
        if not raw_items:
            raise ValueError("Expected at least one field in | sort.")

        sort_limit: int | None = None
        if raw_items[0].isdigit():
            sort_limit = max(1, int(raw_items[0]))
            raw_items = raw_items[1:]
            if not raw_items:
                raise ValueError("Expected sort field after sort limit.")

        order_clauses: list[str] = []
        i = 0
        while i < len(raw_items):
            token = raw_items[i]
            direction = "ASC"
            if token.startswith("-"):
                direction = "DESC"
                field_name = token[1:]
            elif token.startswith("+"):
                direction = "ASC"
                field_name = token[1:]
            else:
                field_name = token
                if i + 1 < len(raw_items) and raw_items[i + 1].lower() in ("asc", "desc"):
                    direction = raw_items[i + 1].upper()
                    i += 1
            col_expr, _ = self._resolve_column_for_stage(field_name, stage_cols, computed_cols)
            order_clauses.append(f"{col_expr} {direction} NULLS LAST")
            i += 1

        sql = f"SELECT * FROM ({prev_sql}) AS {alias_tbl} ORDER BY {', '.join(order_clauses)}"
        return sql, sort_limit

    def _compile_table_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
        computed_cols: dict[str, tuple[str, bool]],
    ) -> tuple[str, dict[str, tuple[str, bool]]]:
        fields = [f.strip() for f in re.split(r"[,\s]+", rest) if f.strip()]
        if not fields:
            raise ValueError("Expected at least one field in | table.")
        selects: list[str] = []
        new_cols: dict[str, tuple[str, bool]] = {}
        for f in fields:
            col_expr, is_num = self._resolve_column_for_stage(f, stage_cols, computed_cols)
            selects.append(f"{col_expr} AS {_quote_ident(f)}")
            new_cols[f.lower()] = (_quote_ident(f), is_num)
            canonical = (STRICT_OCSF_FIELDS if self.strict_ocsf else FIELD_ALIASES).get(f.lower())
            if canonical:
                new_cols[canonical] = (_quote_ident(f), is_num)
        sql = f"SELECT {', '.join(selects)} FROM ({prev_sql}) AS {alias_tbl}"
        return sql, new_cols

    def run_sql(self, sql: str, limit: int = 50) -> QueryResult:
        """Execute a validated read-only DuckDB SELECT/WITH query against tables exposed in this arm."""
        try:
            cleaned = validate_readonly_sql(sql)
            if self.ablation_arm == AblationArm.RAW:
                _, masked = _strip_sql_comments_and_literals(cleaned)
                if _RAW_OCSF_TABLE_REF_RE.search(masked):
                    return QueryResult(
                        ok=False,
                        rows=[],
                        total_matched=0,
                        error=_RAW_ARM_OCSF_ERROR,
                        executed_sql=None,
                    )

            count_row = self._conn.execute(
                f"SELECT COUNT(*) FROM ({cleaned}) AS _sql_count"
            ).fetchone()
            total_matched = int(count_row[0]) if count_row else 0

            effective_limit = max(1, int(limit))
            wrapped = f"SELECT * FROM ({cleaned}) AS _sql_res LIMIT {effective_limit}"
            cur = self._conn.execute(wrapped)
            col_names = [desc[0] for desc in cur.description]
            rows = [dict(zip(col_names, tup, strict=True)) for tup in cur.fetchall()]
            self._record_seen_ids(rows)
            return QueryResult(
                ok=True,
                rows=rows,
                total_matched=total_matched,
                error=None,
                executed_sql=wrapped,
            )
        except Exception as exc:  # noqa: BLE001
            return QueryResult(
                ok=False,
                rows=[],
                total_matched=0,
                error=str(exc),
                executed_sql=None,
            )

    def get_prevalence(self, field: str, value: str) -> dict[str, Any]:
        """Compute exact occurrence count & prevalence over the real full haystack.

        Unavailable in `raw` and `ocsf` ablation arms. NEVER auto-credits `seen_event_ids`.
        """
        if self.ablation_arm == AblationArm.RAW:
            return {
                "ok": False,
                "error": "Prevalence lookups unavailable in raw ablation arm; query raw_events with run_sql",
            }
        if self.ablation_arm == AblationArm.OCSF:
            return {
                "ok": False,
                "error": "Prevalence / behavior_ledger lookups unavailable in ocsf ablation arm",
            }

        try:
            col_expr, _ = self._resolve_column_for_stage(field, stage_cols=None)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        total_row = self._conn.execute("SELECT COUNT(*) FROM ocsf_events").fetchone()
        total_events = int(total_row[0]) if total_row else 0

        matched_row = self._conn.execute(
            f"SELECT COUNT(*) FROM ocsf_events "
            f"WHERE {col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) = LOWER(?)",
            [str(value)],
        ).fetchone()
        matched_count = int(matched_row[0]) if matched_row else 0

        distinct_row = self._conn.execute(
            f"SELECT COUNT(DISTINCT LOWER(CAST({col_expr} AS VARCHAR))) "
            f"FROM ocsf_events WHERE {col_expr} IS NOT NULL"
        ).fetchone()
        distinct_values = int(distinct_row[0]) if distinct_row else 0

        sample_rows = self._conn.execute(
            f"SELECT id FROM ocsf_events "
            f"WHERE {col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) = LOWER(?) "
            f"ORDER BY timestamp ASC, id ASC LIMIT 5",
            [str(value)],
        ).fetchall()
        sample_ids = [str(r[0]) for r in sample_rows]

        # NEVER auto-credit sample_event_ids into self.seen_event_ids!
        pct = round((matched_count / total_events) * 100.0, 2) if total_events > 0 else 0.0
        return {
            "ok": True,
            "field": field,
            "value": value,
            "count": matched_count,
            "total_events": total_events,
            "percentage": pct,
            "prevalence_pct": pct,
            "distinct_values": distinct_values,
            "sample_event_ids": sample_ids,
        }

    def get_entity_history(
        self,
        entity_value: str,
        entity_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Return bounded chronological timeline + summary counts using canonical OCSF entity columns only.

        NEVER runs ILIKE against `message` or `raw_event_json`. Available only in `nano_full` arm.
        """
        if self.ablation_arm == AblationArm.RAW:
            return {
                "ok": False,
                "error": "Entity history unavailable in raw ablation arm; query raw_events with run_sql",
            }
        if self.ablation_arm != AblationArm.NANO_FULL:
            return {
                "ok": False,
                "error": f"Entity history unavailable in {self.ablation_arm.value} ablation arm (requires nano_full)",
            }

        normalized_type: str | None = None
        if entity_type is not None and str(entity_type).strip():
            normalized_type = str(entity_type).strip().lower()
            entity_cols = _ENTITY_TYPE_COLUMNS.get(normalized_type)
            if entity_cols is None:
                valid_types = "user, host, ip, domain, process, file, cloud_account"
                return {
                    "ok": False,
                    "error": f"Unsupported entity_type {entity_type!r}. Valid types: {valid_types}",
                }
        else:
            entity_cols = _DEFAULT_STRUCTURED_ENTITY_COLUMNS

        effective_limit = max(1, min(100, int(limit)))
        needle = str(entity_value).strip()
        where_clause = " OR ".join(
            f"({col} IS NOT NULL AND LOWER({col}) = LOWER(?))" for col in entity_cols
        )
        where_params = [needle] * len(entity_cols)

        # Full summary counts across all matching rows (before LIMIT cap)
        summary_row = self._conn.execute(
            f"SELECT COUNT(*), MIN(timestamp), MAX(timestamp) "
            f"FROM ocsf_events WHERE {where_clause}",
            where_params,
        ).fetchone()
        total_matched = int(summary_row[0]) if summary_row else 0
        first_seen = summary_row[1] if summary_row else None
        last_seen = summary_row[2] if summary_row else None

        src_rows = self._conn.execute(
            f"SELECT metadata_log_source, COUNT(*) "
            f"FROM ocsf_events WHERE ({where_clause}) AND metadata_log_source IS NOT NULL "
            f"GROUP BY metadata_log_source ORDER BY metadata_log_source ASC",
            where_params,
        ).fetchall()
        counts_by_log_source = {str(r[0]): int(r[1]) for r in src_rows}
        log_sources = list(counts_by_log_source.keys())

        cls_rows = self._conn.execute(
            f"SELECT class_uid, COUNT(*) "
            f"FROM ocsf_events WHERE ({where_clause}) AND class_uid IS NOT NULL "
            f"GROUP BY class_uid ORDER BY class_uid ASC",
            where_params,
        ).fetchall()
        counts_by_class_uid = {str(r[0]): int(r[1]) for r in cls_rows}

        cur = self._conn.execute(
            f"SELECT id, timestamp, metadata_log_source, class_uid, severity_id, "
            f"user_name, actor_user_name, device_hostname, src_ip, dst_ip, "
            f"process_name, api_operation, message "
            f"FROM ocsf_events WHERE {where_clause} "
            f"ORDER BY timestamp ASC NULLS LAST, id ASC LIMIT {effective_limit}",
            where_params,
        )
        col_names = [desc[0] for desc in cur.description]
        rows = [dict(zip(col_names, tup, strict=True)) for tup in cur.fetchall()]
        self._record_seen_ids(rows)

        event_ids = [str(r["id"]) for r in rows]
        timeline: list[dict[str, Any]] = []
        for r in rows:
            summary_parts = [
                p
                for p in (
                    r.get("metadata_log_source"),
                    r.get("api_operation"),
                    r.get("process_name"),
                    r.get("message"),
                )
                if p
            ]
            timeline.append(
                {
                    "id": r["id"],
                    "timestamp": r.get("timestamp"),
                    "log_source": r.get("metadata_log_source"),
                    "class_uid": r.get("class_uid"),
                    "summary": " | ".join(str(p) for p in summary_parts)[:240],
                }
            )

        return {
            "ok": True,
            "entity": entity_value,
            "entity_type": normalized_type,
            "event_count": total_matched,
            "total_matched": total_matched,
            "returned_count": len(rows),
            "truncated": total_matched > len(rows),
            "first_seen": first_seen,
            "last_seen": last_seen,
            "log_sources": log_sources,
            "counts_by_log_source": counts_by_log_source,
            "counts_by_class_uid": counts_by_class_uid,
            "event_ids": event_ids,
            "timeline": timeline,
        }

    def get_edr_context(self) -> dict[str, Any]:
        """Return the scenario's EDR endpoint telemetry snapshot."""
        return dict(self._edr_context)


def _check_hardcoded_fixture_rule(npl_query: str) -> str | None:
    """Return an error reason if an nPL detection rule hardcodes fixture event IDs or ISO timestamps."""
    if _HARDCODED_ID_FILTER_RE.search(npl_query):
        return "Hardcoded event ID filter (`id=` / `metadata.uid=`) is forbidden in detection rules."
    m_eid = _HARDCODED_EVENT_ID_RE.search(npl_query)
    if m_eid:
        return f"Hardcoded fixture event ID {m_eid.group(0)!r} is forbidden in detection rules."
    m_ts = _HARDCODED_ISO_TS_RE.search(npl_query)
    if m_ts:
        return f"Hardcoded ISO timestamp {m_ts.group(0)!r} is forbidden in detection rules."
    if _HARDCODED_EPOCH_MS_RE.search(npl_query):
        return "Hardcoded exact epoch timestamp filter is forbidden in detection rules."
    return None


def _extract_matched_ids_for_rule(
    engine: OcsfQueryEngine,
    npl_query: str,
    res: QueryResult,
) -> tuple[list[str], int]:
    """Extract matched event IDs from a compiled nPL detection rule (including | table / | stats rules)."""
    if not res.ok or not res.rows:
        return [], 0

    direct_ids = [
        str(r["id"])
        for r in res.rows
        if isinstance(r.get("id"), str) and r["id"] in engine.valid_event_ids
    ]
    if direct_ids:
        deduped = list(dict.fromkeys(direct_ids))
        return deduped, len(deduped)

    # Handle rules ending in `| table ...` (without `id`) or aggregated `| stats ...` rules
    stages = _split_pipeline(npl_query)
    stats_idx: int | None = None
    for idx in range(1, len(stages)):
        cmd = stages[idx].split(None, 1)[0].lower() if stages[idx] else ""
        if cmd == "stats":
            stats_idx = idx
            break

    if stats_idx is None:
        # Strip trailing `| table ...` stages to recover underlying event IDs
        non_table_stages = [stages[0]] + [
            st
            for st in stages[1:]
            if st and st.split(None, 1)[0].lower() != "table"
        ]
        reconstructed = " | ".join(non_table_stages)
        res_base = engine.search_npl(reconstructed, limit=max(len(engine.valid_event_ids) + 10, 1000))
        if res_base.ok:
            ids = list(
                dict.fromkeys(
                    str(r["id"])
                    for r in res_base.rows
                    if isinstance(r.get("id"), str) and r["id"] in engine.valid_event_ids
                )
            )
            return ids, len(ids)
        return [], res.total_matched

    # Aggregated `| stats ...` rule: map firing group-by keys back to candidate events
    pre_stats_query = " | ".join(stages[:stats_idx])
    stats_rest = stages[stats_idx].split(None, 1)[1] if len(stages[stats_idx].split(None, 1)) > 1 else ""
    by_match = re.search(r"\bby\b", stats_rest, flags=re.IGNORECASE)
    by_fields = (
        [f.strip() for f in re.split(r"[,\s]+", stats_rest[by_match.end() :].strip()) if f.strip()]
        if by_match
        else []
    )
    table_cols = ["id", *by_fields]
    probe_query = f"{pre_stats_query} | table {', '.join(table_cols)}"
    probe_res = engine.search_npl(probe_query, limit=max(len(engine.valid_event_ids) + 10, 1000))
    if not probe_res.ok:
        return [], len(res.rows)

    if not by_fields:
        ids = list(
            dict.fromkeys(
                str(r["id"])
                for r in probe_res.rows
                if isinstance(r.get("id"), str) and r["id"] in engine.valid_event_ids
            )
        )
        return ids, len(res.rows)

    firing_keys = {
        tuple(str(row.get(f)).lower() if row.get(f) is not None else None for f in by_fields)
        for row in res.rows
    }
    matched_ids = list(
        dict.fromkeys(
            str(r["id"])
            for r in probe_res.rows
            if isinstance(r.get("id"), str)
            and r["id"] in engine.valid_event_ids
            and tuple(str(r.get(f)).lower() if r.get(f) is not None else None for f in by_fields)
            in firing_keys
        )
    )
    return matched_ids, len(res.rows)


def evaluate_npl_rule(
    npl_query: str,
    incident_events: list[dict[str, Any]],
    target_event_ids: list[str],
    mutated_attack_events: list[dict[str, Any]],
    held_out_benign_events: list[dict[str, Any]],
) -> DetectionEvalResult:
    """Replay-verify a Track 4 nPL detection rule against incident, mutated-IOC, and benign corpora.

    Enforces:
    1. Strict OCSF 1.10.0 schema compliance (`strict_ocsf=True`).
    2. Hardcoded fixture event ID (`evt_`, `ev_`, `id=`) and ISO timestamp (`2026-`, `2027-`) rejection.
    3. Exact recall on `target_event_ids` in `incident_events`.
    4. Behavioral generalization recall on `mutated_attack_events`.
    5. False-positive count on `held_out_benign_events`.
    """
    benign_total = len(held_out_benign_events)
    cleaned_query = (npl_query or "").strip()
    if not cleaned_query:
        return DetectionEvalResult(
            compiled_ok=False,
            strict_ocsf_ok=False,
            hardcoded_ioc_rejected=False,
            benign_total=benign_total,
            error="Empty nPL detection rule.",
        )

    # 1. Validate strict OCSF compilation first so schema vs hardcoded errors are clearly separated
    with OcsfQueryEngine(
        incident_events,
        ablation_arm=AblationArm.NANO_FULL,
        strict_ocsf=True,
        auto_record_seen=False,
    ) as inc_eng:
        inc_limit = max(len(incident_events) + 10, 1000)
        inc_res = inc_eng.search_npl(cleaned_query, limit=inc_limit)
        if not inc_res.ok:
            return DetectionEvalResult(
                compiled_ok=False,
                strict_ocsf_ok=False,
                hardcoded_ioc_rejected=False,
                benign_total=benign_total,
                error=inc_res.error,
            )

        # 2. Reject hardcoded fixture event IDs or exact ISO timestamps
        hardcoded_err = _check_hardcoded_fixture_rule(cleaned_query)
        if hardcoded_err is not None:
            return DetectionEvalResult(
                compiled_ok=False,
                strict_ocsf_ok=True,
                hardcoded_ioc_rejected=True,
                incident_recall=0.0,
                mutation_recall=0.0,
                benign_fp_count=0,
                benign_total=benign_total,
                error=hardcoded_err,
            )

        matched_incident_ids, _ = _extract_matched_ids_for_rule(inc_eng, cleaned_query, inc_res)
        target_set = {str(eid).strip() for eid in target_event_ids if str(eid).strip()}
        if not target_set:
            target_set = set(inc_eng.valid_event_ids)
        incident_recall = (
            round(len(set(matched_incident_ids) & target_set) / len(target_set), 4)
            if target_set
            else 0.0
        )

    # 3. Replay on IOC-mutated attack corpus (tests behavioral generalization)
    matched_mutated_ids: list[str] = []
    mutation_recall = 0.0
    if mutated_attack_events:
        with OcsfQueryEngine(
            mutated_attack_events,
            ablation_arm=AblationArm.NANO_FULL,
            strict_ocsf=True,
            auto_record_seen=False,
        ) as mut_eng:
            mut_res = mut_eng.search_npl(
                cleaned_query,
                limit=max(len(mutated_attack_events) + 10, 1000),
            )
            if mut_res.ok:
                matched_mutated_ids, _ = _extract_matched_ids_for_rule(
                    mut_eng, cleaned_query, mut_res
                )
                mut_targets = set(mut_eng.valid_event_ids)
                mutation_recall = (
                    round(len(set(matched_mutated_ids) & mut_targets) / len(mut_targets), 4)
                    if mut_targets
                    else 0.0
                )

    # 4. Replay on held-out benign corpus (tests 0-FP specificity)
    matched_benign_ids: list[str] = []
    benign_fp_count = 0
    if held_out_benign_events:
        with OcsfQueryEngine(
            held_out_benign_events,
            ablation_arm=AblationArm.NANO_FULL,
            strict_ocsf=True,
            auto_record_seen=False,
        ) as ben_eng:
            ben_res = ben_eng.search_npl(
                cleaned_query,
                limit=max(len(held_out_benign_events) + 10, 1000),
            )
            if ben_res.ok:
                matched_benign_ids, raw_hits = _extract_matched_ids_for_rule(
                    ben_eng, cleaned_query, ben_res
                )
                benign_fp_count = len(matched_benign_ids) if matched_benign_ids else raw_hits

    return DetectionEvalResult(
        compiled_ok=True,
        strict_ocsf_ok=True,
        hardcoded_ioc_rejected=False,
        incident_recall=incident_recall,
        mutation_recall=mutation_recall,
        benign_fp_count=benign_fp_count,
        benign_total=benign_total,
        matched_incident_ids=matched_incident_ids,
        matched_mutated_ids=matched_mutated_ids,
        matched_benign_ids=matched_benign_ids,
        error=None,
    )


__all__ = [
    "DOTTED_VIEW_ALIASES",
    "FIELD_ALIASES",
    "LEGACY_OCSF_ALIASES",
    "OCSF_COLUMNS",
    "STRICT_OCSF_FIELDS",
    "DetectionEvalResult",
    "OcsfQueryEngine",
    "QueryResult",
    "StrictOcsfError",
    "evaluate_npl_rule",
    "validate_readonly_sql",
]

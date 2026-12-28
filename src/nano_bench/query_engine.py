"""In-memory DuckDB OCSF 1.10.0 query engine with nPL-subset transpiler and evidence grounding tracker."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Self

import duckdb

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

# Field alias map for nPL queries and prevalence lookups (lowercased keys -> snake_case column)
FIELD_ALIASES: dict[str, str] = {
    **{name: name for name, _ in OCSF_COLUMNS},
    **{dotted.lower(): col for col, dotted in DOTTED_VIEW_ALIASES},
    "metadata.uid": "id",
    "event_id": "id",
    "time_dt": "timestamp",
    "metadata.product.name": "metadata_log_source",
    "metadata.log_name": "metadata_log_source",
    "log_source": "metadata_log_source",
    "source": "metadata_log_source",
    "device.name": "device_hostname",
    "endpoint.hostname": "device_hostname",
    "hostname": "device_hostname",
    "host": "device_hostname",
    "src_endpoint.name": "src_hostname",
    "user.uid": "user_name",
    "user": "user_name",
    "actor.user.uid": "actor_user_name",
    "actor.user.email": "actor_user_email",
    "user.email_addr": "actor_user_email",
    "actor.process.name": "process_name",
    "actor.process.cmd_line": "process_cmd_line",
    "cmd_line": "process_cmd_line",
    "command_line": "process_cmd_line",
    "actor.process.parent_process.name": "parent_process_name",
    "parent_process.name": "parent_process_name",
    "process.file.path": "file_path",
    "process.file.name": "file_name",
    "file.sha256": "file_sha256",
    "sha256": "file_sha256",
    "http_request.url": "url",
    "url.url_string": "url",
    "http_request.method": "http_method",
    "http_response.status": "http_status",
    "dns.question.name": "dns_hostname",
    "domain": "dns_hostname",
    "api.service": "api_service",
    "cloud.account.name": "cloud_account",
}

_SAFE_JSON_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")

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


def _lookup_path(event: dict[str, Any], path: str) -> Any:
    """Look up a dotted OCSF path in flat-dotted, nested-dict, or snake_case form."""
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
            # Epoch milliseconds vs seconds heuristic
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
    event_id = _as_str(_extract_first(event, "id", "metadata.uid", "event_id")) or f"evt-{index:04d}"
    time_str, ts_str = _normalize_time(event)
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
                "log_source",
            )
        ),
        _as_str(_extract_first(event, "src_endpoint.ip", "src_ip", "device.ip")),
        _as_str(_extract_first(event, "dst_endpoint.ip", "dst_ip")),
        _as_int(_extract_first(event, "dst_endpoint.port", "dst_port")),
        _as_str(
            _extract_first(
                event,
                "device.hostname",
                "device.name",
                "endpoint.hostname",
                "device_hostname",
                "hostname",
            )
        ),
        _as_str(_extract_first(event, "src_endpoint.hostname", "src_endpoint.name", "src_hostname")),
        _as_str(
            _extract_first(
                event,
                "user.name",
                "user.uid",
                "target.user.name",
                "user.email_addr",
                "user_name",
            )
        ),
        _as_str(
            _extract_first(
                event,
                "actor.user.name",
                "actor.user.uid",
                "actor.user.email_addr",
                "actor_user_name",
            )
        ),
        _as_str(
            _extract_first(
                event,
                "actor.user.email_addr",
                "actor.user.email",
                "user.email_addr",
                "actor_user_email",
            )
        ),
        _as_str(_extract_first(event, "process.name", "actor.process.name", "process_name")),
        _as_str(
            _extract_first(
                event, "process.cmd_line", "actor.process.cmd_line", "process_cmd_line", "cmd_line"
            )
        ),
        _as_str(
            _extract_first(
                event,
                "process.parent_process.name",
                "actor.process.parent_process.name",
                "parent_process.name",
                "parent_process_name",
            )
        ),
        _as_str(_extract_first(event, "file.path", "process.file.path", "file_path")),
        _as_str(_extract_first(event, "file.name", "process.file.name", "file_name")),
        _extract_sha256(event),
        _as_str(_extract_first(event, "http_request.url.url_string", "url.url_string", "http_request.url", "url")),
        _as_str(_extract_first(event, "http_request.http_method", "http_request.method", "http_method")),
        _as_int(_extract_first(event, "http_response.code", "http_status", "http_response.status")),
        _as_str(_extract_first(event, "query.hostname", "dns.question.name", "dns_hostname", "query.name")),
        _as_str(_extract_first(event, "api.operation", "api_operation")),
        _as_str(_extract_first(event, "api.service.name", "api.service", "api_service")),
        _as_str(_extract_first(event, "cloud.account.uid", "cloud.account.name", "cloud_account")),
        _as_str(_extract_first(event, "cloud.region", "cloud_region")),
        _as_str(_extract_first(event, "message", "status_detail", "raw_data")),
        raw_json,
    )


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _strip_sql_comments_and_literals(sql: str) -> tuple[str, str]:
    """Return (sql_without_comments, sql_with_string_literals_blanked)."""
    out_no_comments: list[str] = []
    out_masked: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Single-quoted string literal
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
        # Double-quoted identifier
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
        # Line comment --
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out_no_comments.append(" ")
            out_masked.append(" ")
            continue
        # Block comment /* ... */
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
    # Allow a single trailing semicolon, reject embedded semicolons (multi-statement injection)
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


def _split_pipeline(query: str) -> list[str]:
    """Split an nPL query on top-level `|` characters outside quotes and parentheses."""
    stages: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    while i < len(query):
        ch = query[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(query):
                buf.append(query[i + 1])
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
        elif ch == "|" and depth == 0:
            stages.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    stages.append("".join(buf).strip())
    return stages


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
        # Bare word/value (stops at whitespace, parens, comma, comparison ops)
        start = i
        while i < n and not text[i].isspace() and text[i] not in "(),=<>":
            if text[i : i + 2] == "!=":
                break
            i += 1
        word = text[start:i]
        if word:
            tokens.append(_Tok("WORD", word))
        else:
            # Unexpected single character like stray '!'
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


class _NplExprParser:
    """Recursive-descent parser compiling an nPL boolean filter into parameterized DuckDB SQL."""

    def __init__(
        self,
        tokens: list[_Tok],
        params: list[Any],
        stage_columns: dict[str, tuple[str, bool]] | None = None,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.params = params
        # stage_columns maps lowercased name -> (sql_expr, is_numeric)
        self.stage_columns = stage_columns

    def _peek(self, offset: int = 0) -> _Tok | None:
        idx = self.pos + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def _consume(self) -> _Tok:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _resolve_field(self, field_name: str) -> tuple[str, bool]:
        lower = field_name.lower()
        if self.stage_columns is not None:
            if lower in self.stage_columns:
                return self.stage_columns[lower]
            # Also try canonical alias mapping against stage columns
            canonical = FIELD_ALIASES.get(lower)
            if canonical and canonical in self.stage_columns:
                return self.stage_columns[canonical]
            raise ValueError(f"Unknown field {field_name!r} in current pipeline stage.")

        if lower in FIELD_ALIASES:
            col = FIELD_ALIASES[lower]
            return _quote_ident(col), col in INT_COLUMNS

        if not _SAFE_JSON_PATH_RE.match(field_name):
            raise ValueError(f"Invalid field name: {field_name!r}")

        # Fallback: extract arbitrary dotted or flat path from raw_event_json
        flat_path = f'$."{field_name}"'
        nested_path = f"$.{field_name}"
        expr = (
            f"COALESCE(json_extract_string(raw_event_json, '{flat_path}'), "
            f"json_extract_string(raw_event_json, '{nested_path}'))"
        )
        return expr, False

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

        # Check field IN (...) or field NOT IN (...)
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

        # Wildcard match on `=` or `!=`
        if op in ("=", "!=") and "*" in value:
            if value == "*":
                return f"({col_expr} IS NOT NULL)" if op == "=" else f"({col_expr} IS NULL)"
            ilike_pat = _wildcard_to_ilike(value)
            self.params.append(ilike_pat)
            if op == "=":
                return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) ILIKE ? ESCAPE '\\')"
            return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) NOT ILIKE ? ESCAPE '\\')"

        # Numeric comparison for known numeric columns or ordering operators
        num_val = _try_numeric(value)
        if (is_numeric or op in (">", ">=", "<", "<=")) and num_val is not None:
            self.params.append(num_val)
            if is_numeric:
                return f"({col_expr} IS NOT NULL AND {col_expr} {op} ?)"
            return f"({col_expr} IS NOT NULL AND TRY_CAST({col_expr} AS DOUBLE) {op} ?)"

        # String comparison (case-insensitive for `=` and `!=`)
        self.params.append(value)
        if op == "=":
            return f"({col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) = LOWER(?))"
        if op == "!=":
            return f"({col_expr} IS NOT NULL AND LOWER(CAST({col_expr} AS VARCHAR)) != LOWER(?))"
        return f"({col_expr} IS NOT NULL AND CAST({col_expr} AS VARCHAR) {op} ?)"


class OcsfQueryEngine:
    """In-memory DuckDB OCSF 1.10.0 query engine tracking grounded evidence IDs."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        edr_context: dict[str, Any] | None = None,
    ) -> None:
        self._edr_context: dict[str, Any] = dict(edr_context) if edr_context else {}
        self.valid_event_ids: set[str] = set()
        self.seen_event_ids: set[str] = set()
        self._conn = duckdb.connect(":memory:")
        self._load_events(events)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _load_events(self, events: list[dict[str, Any]]) -> None:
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
        # Defense-in-depth: disable all external filesystem/HTTP/extension access in DuckDB
        self._conn.execute("SET enable_external_access = false")

    def _record_seen_ids(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            for key in ("id", "metadata.uid"):
                val = row.get(key)
                if isinstance(val, str) and val in self.valid_event_ids:
                    self.seen_event_ids.add(val)

    def _resolve_column_for_stage(
        self,
        field_name: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
    ) -> tuple[str, bool]:
        lower = field_name.lower()
        if stage_cols is not None:
            if lower in stage_cols:
                return stage_cols[lower]
            canonical = FIELD_ALIASES.get(lower)
            if canonical and canonical in stage_cols:
                return stage_cols[canonical]
            raise ValueError(f"Unknown column {field_name!r} in current stage.")

        if lower in FIELD_ALIASES:
            col = FIELD_ALIASES[lower]
            return _quote_ident(col), col in INT_COLUMNS
        if not _SAFE_JSON_PATH_RE.match(field_name):
            raise ValueError(f"Invalid field name: {field_name!r}")
        expr = (
            f"COALESCE(json_extract_string(raw_event_json, '$.\"{field_name}\"'), "
            f"json_extract_string(raw_event_json, '$.{field_name}'))"
        )
        return expr, False

    def search_npl(self, query: str, limit: int = 25) -> QueryResult:
        """Transpile and execute an nPL-subset query against ocsf_events."""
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
        where_sql = _NplExprParser(tokens, params, stage_columns=None).parse()

        current_sql = f"SELECT * FROM ocsf_events WHERE {where_sql}"
        stage_cols: dict[str, tuple[str, bool]] | None = None
        effective_limit = max(1, int(default_limit))
        compact_rows = True

        for idx, stage in enumerate(pipe_stages):
            parts = stage.split(None, 1)
            cmd = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
            alias_tbl = f"_s{idx}"

            if cmd == "stats":
                current_sql, stage_cols = self._compile_stats_stage(
                    current_sql, alias_tbl, rest, stage_cols
                )
                compact_rows = False
            elif cmd == "dedup":
                current_sql = self._compile_dedup_stage(
                    current_sql, alias_tbl, rest, stage_cols
                )
            elif cmd == "sort":
                current_sql, sort_limit = self._compile_sort_stage(
                    current_sql, alias_tbl, rest, stage_cols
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
                    current_sql, alias_tbl, rest, stage_cols
                )
                compact_rows = False
            elif cmd == "where":
                if not rest:
                    raise ValueError("Empty condition in | where stage.")
                w_tokens = _tokenize_expr(rest)
                w_sql = _NplExprParser(w_tokens, params, stage_columns=stage_cols).parse()
                current_sql = f"SELECT * FROM ({current_sql}) AS {alias_tbl} WHERE {w_sql}"
            else:
                raise ValueError(f"Unsupported nPL pipe command: {cmd!r}")

        return current_sql, params, effective_limit, compact_rows

    def _compile_stats_stage(
        self,
        prev_sql: str,
        alias_tbl: str,
        rest: str,
        stage_cols: dict[str, tuple[str, bool]] | None,
    ) -> tuple[str, dict[str, tuple[str, bool]]]:
        if not rest:
            raise ValueError("Empty | stats specification.")

        # Split aggregations and optional `by ...`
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
                col_expr, is_num = self._resolve_column_for_stage(bf, stage_cols)
                out_name = bf
                select_exprs.append(f"{col_expr} AS {_quote_ident(out_name)}")
                group_exprs.append(col_expr)
                new_cols[out_name.lower()] = (_quote_ident(out_name), is_num)
                canonical = FIELD_ALIASES.get(out_name.lower())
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
            col_expr, is_num = self._resolve_column_for_stage(fn_arg, stage_cols)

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
    ) -> str:
        fields = [f.strip() for f in re.split(r"[,\s]+", rest) if f.strip()]
        if not fields:
            raise ValueError("Expected at least one field in | dedup.")
        resolved = [self._resolve_column_for_stage(f, stage_cols)[0] for f in fields]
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
            col_expr, _ = self._resolve_column_for_stage(field_name, stage_cols)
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
    ) -> tuple[str, dict[str, tuple[str, bool]]]:
        fields = [f.strip() for f in re.split(r"[,\s]+", rest) if f.strip()]
        if not fields:
            raise ValueError("Expected at least one field in | table.")
        selects: list[str] = []
        new_cols: dict[str, tuple[str, bool]] = {}
        for f in fields:
            col_expr, is_num = self._resolve_column_for_stage(f, stage_cols)
            selects.append(f"{col_expr} AS {_quote_ident(f)}")
            new_cols[f.lower()] = (_quote_ident(f), is_num)
            canonical = FIELD_ALIASES.get(f.lower())
            if canonical:
                new_cols[canonical] = (_quote_ident(f), is_num)
        sql = f"SELECT {', '.join(selects)} FROM ({prev_sql}) AS {alias_tbl}"
        return sql, new_cols

    def run_sql(self, sql: str, limit: int = 50) -> QueryResult:
        """Execute a validated read-only DuckDB SELECT/WITH query against `events` / `ocsf_events`."""
        try:
            cleaned = validate_readonly_sql(sql)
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
        """Compute exact occurrence count, corpus total, and prevalence percentage for field=value."""
        col_expr, _ = self._resolve_column_for_stage(field, stage_cols=None)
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
        for eid in sample_ids:
            if eid in self.valid_event_ids:
                self.seen_event_ids.add(eid)

        pct = round((matched_count / total_events) * 100.0, 2) if total_events > 0 else 0.0
        return {
            "field": field,
            "value": value,
            "count": matched_count,
            "total_events": total_events,
            "percentage": pct,
            "prevalence_pct": pct,
            "distinct_values": distinct_values,
            "sample_event_ids": sample_ids,
        }

    def get_entity_history(self, entity_value: str) -> dict[str, Any]:
        """Return chronological timeline summary and event IDs mentioning an entity."""
        pattern = f"%{_wildcard_to_ilike(str(entity_value))}%"
        entity_cols = (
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
            "message",
            "raw_event_json",
        )
        where_clause = " OR ".join(
            f"COALESCE({col}, '') ILIKE ? ESCAPE '\\'" for col in entity_cols
        )
        cur = self._conn.execute(
            f"SELECT id, timestamp, metadata_log_source, class_uid, severity_id, "
            f"actor_user_name, device_hostname, process_name, api_operation, message "
            f"FROM ocsf_events WHERE {where_clause} "
            f"ORDER BY timestamp ASC NULLS LAST, id ASC",
            [pattern] * len(entity_cols),
        )
        col_names = [desc[0] for desc in cur.description]
        rows = [dict(zip(col_names, tup, strict=True)) for tup in cur.fetchall()]
        self._record_seen_ids(rows)

        event_ids = [str(r["id"]) for r in rows]
        timestamps = [r["timestamp"] for r in rows if r.get("timestamp")]
        log_sources = sorted({r["metadata_log_source"] for r in rows if r.get("metadata_log_source")})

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
                    "summary": " | ".join(str(p) for p in summary_parts)[:240],
                }
            )

        return {
            "entity": entity_value,
            "event_count": len(rows),
            "first_seen": timestamps[0] if timestamps else None,
            "last_seen": timestamps[-1] if timestamps else None,
            "log_sources": log_sources,
            "event_ids": event_ids,
            "timeline": timeline,
        }

    def get_edr_context(self) -> dict[str, Any]:
        """Return the scenario's EDR endpoint telemetry snapshot."""
        return dict(self._edr_context)


__all__ = [
    "DOTTED_VIEW_ALIASES",
    "FIELD_ALIASES",
    "OCSF_COLUMNS",
    "OcsfQueryEngine",
    "QueryResult",
    "validate_readonly_sql",
]

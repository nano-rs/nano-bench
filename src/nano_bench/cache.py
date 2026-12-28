"""Atomic filesystem cache and incremental work planner for nano-bench results."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nano_bench.schema import ModelSpec, RunResult, Scenario, TrackName

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Unsafe cache path segment: {value!r}")
    return cleaned


def hash_text(text: str) -> str:
    """Return a deterministic 16-char hex SHA-256 digest of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def hash_scenario(scenario: Scenario) -> str:
    """Return a deterministic 16-char hex SHA-256 digest of a Scenario."""
    canonical = json.dumps(
        scenario.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_cache_key(
    suite_version: str,
    model_id: str,
    track: TrackName | str,
    scenario_id: str,
    prompt_hash: str,
    scenario_hash: str,
) -> str:
    """Compute deterministic 16-char hex SHA-256 cache key for a single benchmark cell."""
    track_str = track.value if isinstance(track, TrackName) else str(track)
    payload = json.dumps(
        [suite_version, model_id, track_str, scenario_id, prompt_hash, scenario_hash],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class WorkItem:
    """A single uncached (model, track, scenario) benchmark unit to execute."""

    model: ModelSpec
    track: TrackName
    scenario: Scenario
    suite_version: str
    cache_key: str
    prompt_hash: str
    scenario_hash: str


class ResultCache:
    """Atomic JSON result cache partitioned by suite_version/model_slug/track/scenario_id."""

    compute_cache_key = staticmethod(compute_cache_key)

    def __init__(self, results_dir: Path | str) -> None:
        self.results_dir = Path(results_dir)

    def result_path(
        self,
        suite_version: str,
        model_slug: str,
        track: TrackName | str,
        scenario_id: str,
    ) -> Path:
        track_str = track.value if isinstance(track, TrackName) else str(track)
        return (
            self.results_dir
            / _safe_segment(suite_version)
            / _safe_segment(model_slug)
            / _safe_segment(track_str)
            / f"{_safe_segment(scenario_id)}.json"
        )

    def put(self, result: RunResult) -> Path:
        """Persist a RunResult atomically via temp file + fsync + os.replace."""
        target = self.result_path(
            result.suite_version,
            result.model_slug,
            result.track,
            result.scenario_id,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = result.model_dump_json(indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    save = put

    def get(
        self,
        suite_version: str,
        model_slug: str,
        track: TrackName | str,
        scenario_id: str,
        expected_cache_key: str | None = None,
        *,
        cache_key: str | None = None,
    ) -> RunResult | None:
        """Return cached RunResult ONLY if status == 'ok' and cache_key matches expected_cache_key."""
        target_key = expected_cache_key if expected_cache_key is not None else cache_key
        if target_key is None:
            return None
        path = self.result_path(suite_version, model_slug, track, scenario_id)
        if not path.is_file():
            return None
        try:
            result = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if result.status != "ok":
            return None
        if result.cache_key != target_key:
            return None
        return result

    def load_all(self, suite_version: str | None = None) -> list[RunResult]:
        """Load all stored RunResults (optionally filtered to a single suite_version)."""
        root = (
            self.results_dir / _safe_segment(suite_version)
            if suite_version is not None
            else self.results_dir
        )
        if not root.exists():
            return []

        results: list[RunResult] = []
        for path in sorted(root.rglob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                results.append(RunResult.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping unreadable cached result %s: %s", path, exc)
                continue

        results.sort(
            key=lambda r: (r.suite_version, r.model_slug, str(r.track), r.scenario_id)
        )
        return results

    def plan_pending(
        self,
        models: Sequence[ModelSpec],
        tracks: Sequence[TrackName | str],
        scenarios: Sequence[Scenario],
        suite_version: str,
        prompt_hashes: Mapping[TrackName | str, str],
        scenario_hashes: Mapping[str, str],
        new_models_only: bool = False,
        force: bool = False,
    ) -> tuple[list[WorkItem], list[RunResult]]:
        """Partition (model, track, scenario) matrix into pending WorkItems and reusable cached RunResults.

        When `new_models_only=True` (for `--new-models`), any cell with a valid cached
        `status == "ok"` result matching `cache_key` is always skipped and returned in
        the cached list; only uncached, failed, or invalidated cells are scheduled.
        """
        pending: list[WorkItem] = []
        cached: list[RunResult] = []

        normalized_tracks = [
            t if isinstance(t, TrackName) else TrackName(str(t)) for t in tracks
        ]

        for model in models:
            for track in normalized_tracks:
                prompt_hash = (
                    prompt_hashes.get(track)
                    or prompt_hashes.get(track.value)
                    or ""
                )
                for scenario in scenarios:
                    scenario_hash = (
                        scenario_hashes.get(scenario.id)
                        or hash_scenario(scenario)
                    )
                    cache_key = compute_cache_key(
                        suite_version=suite_version,
                        model_id=model.id,
                        track=track,
                        scenario_id=scenario.id,
                        prompt_hash=prompt_hash,
                        scenario_hash=scenario_hash,
                    )

                    should_use_cache = new_models_only or not force
                    if should_use_cache:
                        hit = self.get(
                            suite_version=suite_version,
                            model_slug=model.slug,
                            track=track,
                            scenario_id=scenario.id,
                            expected_cache_key=cache_key,
                        )
                        if hit is not None:
                            cached.append(hit)
                            continue

                    pending.append(
                        WorkItem(
                            model=model,
                            track=track,
                            scenario=scenario,
                            suite_version=suite_version,
                            cache_key=cache_key,
                            prompt_hash=prompt_hash,
                            scenario_hash=scenario_hash,
                        )
                    )

        return pending, cached


__all__ = [
    "ResultCache",
    "WorkItem",
    "compute_cache_key",
    "hash_scenario",
    "hash_text",
]

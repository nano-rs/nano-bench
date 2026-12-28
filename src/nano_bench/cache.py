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
from typing import Any

from nano_bench.schema import AblationArm, ModelSpec, RunResult, Scenario, TrackName

logger = logging.getLogger(__name__)

DEFAULT_SCORER_VERSION = "2.0.0"

# Statuses representing scored run outcomes (success or model/agent failure) that MUST be
# cached by default to eliminate survivor bias. Transient HTTP/transport errors use status="error".
SCORED_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"ok", "timeout", "malformed", "turn_exhausted"}
)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Unsafe cache path segment: {value!r}")
    return cleaned


def _normalize_ablation_arm(ablation_arm: AblationArm | str) -> AblationArm:
    if isinstance(ablation_arm, AblationArm):
        return ablation_arm
    return AblationArm(str(ablation_arm))


def _canonical_inference_params(
    inference_params: Mapping[str, Any] | str | None,
) -> str:
    if inference_params is None:
        return ""
    if isinstance(inference_params, str):
        return inference_params.strip()
    return json.dumps(
        dict(inference_params),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def model_inference_params(model: ModelSpec) -> dict[str, Any]:
    """Extract canonical inference settings from a ModelSpec for reproducible cache keying."""
    return {
        "temperature": model.temperature if model.supports_temperature else None,
        "supports_temperature": model.supports_temperature,
        "max_tokens": model.max_tokens,
        "reasoning_effort": model.reasoning_effort,
    }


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
    ablation_arm: AblationArm | str = AblationArm.NANO_FULL,
    scorer_version: str = DEFAULT_SCORER_VERSION,
    trial_index: int = 0,
    inference_params: Mapping[str, Any] | str | None = None,
    mock: bool = False,
) -> str:
    """Compute deterministic 16-char hex SHA-256 cache key for a single benchmark cell."""
    track_str = track.value if isinstance(track, TrackName) else str(track)
    arm_str = _normalize_ablation_arm(ablation_arm).value
    inf_str = _canonical_inference_params(inference_params)
    payload = json.dumps(
        [
            suite_version,
            arm_str,
            model_id,
            track_str,
            scenario_id,
            prompt_hash,
            scenario_hash,
            str(scorer_version),
            int(trial_index),
            inf_str,
            bool(mock),
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class WorkItem:
    """A single uncached (model, ablation_arm, track, scenario, trial_index) benchmark unit."""

    model: ModelSpec
    track: TrackName
    scenario: Scenario
    suite_version: str
    cache_key: str
    prompt_hash: str
    scenario_hash: str
    ablation_arm: AblationArm = AblationArm.NANO_FULL
    trial_index: int = 0
    scorer_version: str = DEFAULT_SCORER_VERSION


class ResultCache:
    """Atomic JSON result cache partitioned by suite/ablation_arm/model/track/scenario/trial."""

    compute_cache_key = staticmethod(compute_cache_key)

    def __init__(self, results_dir: Path | str) -> None:
        self.results_dir = Path(results_dir)

    def result_path(
        self,
        suite_version: str,
        model_slug: str,
        track: TrackName | str,
        scenario_id: str,
        ablation_arm: AblationArm | str = AblationArm.NANO_FULL,
        trial_index: int = 0,
    ) -> Path:
        if int(trial_index) < 0:
            raise ValueError(f"trial_index must be >= 0, got {trial_index!r}")
        track_str = track.value if isinstance(track, TrackName) else str(track)
        arm_str = _normalize_ablation_arm(ablation_arm).value
        return (
            self.results_dir
            / _safe_segment(suite_version)
            / _safe_segment(arm_str)
            / _safe_segment(model_slug)
            / _safe_segment(track_str)
            / _safe_segment(scenario_id)
            / f"trial_{int(trial_index)}.json"
        )

    def _legacy_result_path(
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
        """Persist EVERY RunResult attempt (ok, error, timeout, malformed, turn_exhausted) atomically."""
        target = self.result_path(
            result.suite_version,
            result.model_slug,
            result.track,
            result.scenario_id,
            ablation_arm=result.ablation_arm,
            trial_index=result.trial_index,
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

    def _read_candidate(self, path: Path) -> RunResult | None:
        if not path.is_file():
            return None
        try:
            return RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def get(
        self,
        suite_version: str,
        model_slug: str,
        track: TrackName | str,
        scenario_id: str,
        expected_cache_key: str | None = None,
        *,
        cache_key: str | None = None,
        ablation_arm: AblationArm | str = AblationArm.NANO_FULL,
        trial_index: int = 0,
        retry_errors: bool = False,
        retry_transient: bool = False,
    ) -> RunResult | None:
        """Return a cached RunResult matching cache_key unless it should be retried.

        Survivor-bias policy:
        - `ok` is always reused when `cache_key` matches.
        - By default (`retry_errors=False`, `retry_transient=False`), scored failure statuses
          (`timeout`, `malformed`, `turn_exhausted`) are ALSO reused as cached failures so runs
          are never silently dropped from leaderboard denominators.
        - `status == "error"` (transient HTTP/provider transport failures) returns None so it
          can be retried while still persisted on disk by `put()`.
        - `retry_transient=True` additionally retries `timeout` cells.
        - `retry_errors=True` (for `--retry-errors`) re-runs ALL non-`ok` cells.
        """
        target_key = expected_cache_key if expected_cache_key is not None else cache_key
        if target_key is None:
            return None

        arm_enum = _normalize_ablation_arm(ablation_arm)
        path = self.result_path(
            suite_version,
            model_slug,
            track,
            scenario_id,
            ablation_arm=arm_enum,
            trial_index=trial_index,
        )
        result = self._read_candidate(path)

        # Backward-compatible read of v1 flat files for trial_index == 0 & nano_full
        if result is None and int(trial_index) == 0 and arm_enum == AblationArm.NANO_FULL:
            legacy_path = self._legacy_result_path(suite_version, model_slug, track, scenario_id)
            result = self._read_candidate(legacy_path)

        if result is None:
            return None
        if result.cache_key != target_key:
            return None

        if result.status == "ok":
            return result
        if retry_errors:
            return None
        if result.status == "error":
            return None
        if retry_transient and result.status == "timeout":
            return None
        if result.status in SCORED_TERMINAL_STATUSES:
            return result
        return None

    def load_all(
        self,
        suite_version: str | None = None,
        ablation_arm: AblationArm | str | None = None,
    ) -> list[RunResult]:
        """Recursively load stored RunResults (supports both legacy flat *.json and trial_*.json).

        NEVER silently falls back across suites when `suite_version` is specified.
        """
        root = (
            self.results_dir / _safe_segment(suite_version)
            if suite_version is not None
            else self.results_dir
        )
        if not root.exists():
            return []

        arm_filter = _normalize_ablation_arm(ablation_arm) if ablation_arm is not None else None

        results: list[RunResult] = []
        for path in sorted(root.rglob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                rel_parts = path.relative_to(root).parts
            except ValueError:
                rel_parts = path.parts
            if "decision_gate" in rel_parts:
                continue
            try:
                loaded = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping unreadable cached result %s: %s", path, exc)
                continue
            if suite_version is not None and loaded.suite_version != suite_version:
                continue
            if arm_filter is not None and loaded.ablation_arm != arm_filter:
                continue
            results.append(loaded)

        results.sort(
            key=lambda r: (
                r.suite_version,
                r.ablation_arm.value,
                r.model_slug,
                str(r.track),
                r.scenario_id,
                r.trial_index,
            )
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
        ablation_arm: AblationArm | str = AblationArm.NANO_FULL,
        trials: int = 1,
        scorer_version: str = DEFAULT_SCORER_VERSION,
        mock: bool = False,
        retry_errors: bool = False,
        retry_transient: bool = False,
        inference_params_by_model: Mapping[str, Mapping[str, Any] | str] | None = None,
    ) -> tuple[list[WorkItem], list[RunResult]]:
        """Partition (model, ablation_arm, track, scenario, trial) matrix into pending & cached.

        When `new_models_only=True` (`--new-models`), any cell with a reusable cached result
        matching `cache_key` is skipped cleanly (regardless of `force`). Pass `retry_errors=True`
        (`--retry-errors`) to re-schedule non-`ok` cells.
        """
        if int(trials) < 1:
            raise ValueError(f"trials must be >= 1, got {trials!r}")

        arm_enum = _normalize_ablation_arm(ablation_arm)
        pending: list[WorkItem] = []
        cached: list[RunResult] = []

        normalized_tracks = [
            t if isinstance(t, TrackName) else TrackName(str(t)) for t in tracks
        ]

        for model in models:
            if inference_params_by_model is not None and model.id in inference_params_by_model:
                inf_params: Mapping[str, Any] | str | None = inference_params_by_model[model.id]
            elif inference_params_by_model is not None and model.slug in inference_params_by_model:
                inf_params = inference_params_by_model[model.slug]
            else:
                inf_params = model_inference_params(model)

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
                    for trial_index in range(int(trials)):
                        cache_key = compute_cache_key(
                            suite_version=suite_version,
                            model_id=model.id,
                            track=track,
                            scenario_id=scenario.id,
                            prompt_hash=prompt_hash,
                            scenario_hash=scenario_hash,
                            ablation_arm=arm_enum,
                            scorer_version=scorer_version,
                            trial_index=trial_index,
                            inference_params=inf_params,
                            mock=mock,
                        )

                        should_use_cache = new_models_only or not force
                        if should_use_cache:
                            hit = self.get(
                                suite_version=suite_version,
                                model_slug=model.slug,
                                track=track,
                                scenario_id=scenario.id,
                                expected_cache_key=cache_key,
                                ablation_arm=arm_enum,
                                trial_index=trial_index,
                                retry_errors=retry_errors,
                                retry_transient=retry_transient,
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
                                ablation_arm=arm_enum,
                                trial_index=trial_index,
                                scorer_version=scorer_version,
                            )
                        )

        return pending, cached


__all__ = [
    "DEFAULT_SCORER_VERSION",
    "SCORED_TERMINAL_STATUSES",
    "ResultCache",
    "WorkItem",
    "compute_cache_key",
    "hash_scenario",
    "hash_text",
    "model_inference_params",
]

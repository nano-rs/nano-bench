"""Command-line interface for nano-bench."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from nano_bench.cache import ResultCache
from nano_bench.gateway import GatewayClient, ProviderConfig, load_model_registry
from nano_bench.query_engine import OcsfQueryEngine
from nano_bench.schema import (
    MITRE_TACTIC_BY_ID,
    AblationArm,
    GroundTruthLabel,
    ModelSpec,
    Scenario,
    TrackName,
)

console = Console()

_ALL_TRACKS_DEFAULT = (
    f"{TrackName.BASELINE_TRIAGE.value},"
    f"{TrackName.AUTONOMOUS_HUNT.value},"
    f"{TrackName.CASE_SHADOW.value},"
    f"{TrackName.DETECTION_ENGINEERING.value}"
)

_STANDALONE_ARCHETYPES: frozenset[str] = frozenset(
    {"prompt_injection", "partial_visibility", "high_impact_containment"}
)


def _default_scenarios_dir() -> str:
    """Default to scenarios_v2 when present, falling back to scenarios for v1 smoke runs."""
    if Path("scenarios_v2").is_dir():
        return "scenarios_v2"
    return "scenarios"


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _select_models(
    all_models: list[ModelSpec],
    models_csv: str | None,
    include_disabled: bool,
) -> list[ModelSpec]:
    if models_csv:
        requested = _parse_csv(models_csv)
        by_key: dict[str, ModelSpec] = {}
        for m in all_models:
            by_key[m.slug.lower()] = m
            by_key[m.id.lower()] = m
        selected: list[ModelSpec] = []
        missing: list[str] = []
        seen_ids: set[str] = set()
        for key in requested:
            match = by_key.get(key.lower())
            if match is None:
                missing.append(key)
            elif match.id not in seen_ids:
                selected.append(match)
                seen_ids.add(match.id)
        if missing:
            raise ValueError(f"Unknown model(s): {', '.join(missing)}")
        return selected

    if include_disabled:
        return list(all_models)
    return [m for m in all_models if m.enabled]


def _select_tracks(tracks_csv: str | None) -> list[TrackName]:
    if not tracks_csv:
        return [
            TrackName.BASELINE_TRIAGE,
            TrackName.AUTONOMOUS_HUNT,
            TrackName.CASE_SHADOW,
            TrackName.DETECTION_ENGINEERING,
        ]
    result: list[TrackName] = []
    for raw in _parse_csv(tracks_csv):
        try:
            track = TrackName(raw)
        except ValueError as exc:
            valid = ", ".join(t.value for t in TrackName)
            raise ValueError(f"Unknown track {raw!r}. Valid tracks: {valid}") from exc
        if track not in result:
            result.append(track)
    return result


def _select_ablation_arms(ablation_arg: str | None) -> list[AblationArm]:
    if not ablation_arg or not ablation_arg.strip():
        return [AblationArm.NANO_FULL]

    tokens = _parse_csv(ablation_arg)
    if any(tok.lower() == "all" for tok in tokens):
        return [
            AblationArm.RAW,
            AblationArm.OCSF,
            AblationArm.LEDGER,
            AblationArm.NANO_FULL,
        ]

    selected: list[AblationArm] = []
    for raw in tokens:
        try:
            arm = AblationArm(raw.lower())
        except ValueError as exc:
            valid = ", ".join([*(a.value for a in AblationArm), "all"])
            raise ValueError(f"Unknown ablation arm {raw!r}. Valid values: {valid}") from exc
        if arm not in selected:
            selected.append(arm)
    return selected


def _filter_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return candidate_kwargs
    return {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}


def _call_generate_all(
    *,
    results: list[Any],
    models: list[ModelSpec],
    scenarios: list[Scenario],
    out_dir: Path,
    suite_version: str,
    gate_results: list[Any] | None = None,
) -> Any:
    from nano_bench.report import generate_all

    kwargs = _filter_kwargs(
        generate_all,
        {
            "results": results,
            "models": models,
            "scenarios": scenarios,
            "out_dir": out_dir,
            "suite_version": suite_version,
            "gate_results": gate_results,
        },
    )
    return generate_all(**kwargs)


def _load_decision_gate_results(
    results_dir: Path,
    suite_version: str,
    decision_model_slug: str | None = None,
) -> list[Any]:
    """Automatically load cached Decision AI gate results for `suite_version` if present."""
    from nano_bench.decision_hybrid import DecisionGateCache

    gate_cache = DecisionGateCache(results_dir)
    if decision_model_slug:
        return gate_cache.load_all(suite_version=suite_version, decision_slug=decision_model_slug)
    slugs = gate_cache.list_decision_slugs(suite_version)
    if not slugs:
        return []
    # Prefer cf-clef-27b if present, otherwise load the first available decision slug
    chosen = "cf-clef-27b" if "cf-clef-27b" in slugs else slugs[0]
    return gate_cache.load_all(suite_version=suite_version, decision_slug=chosen)


def _normalize_leakage_output(output: Any, prefix: str = "") -> list[str]:
    if output is None or output is True:
        return []
    if output is False:
        return [f"{prefix}Scenario failed leakage check".strip()]
    if isinstance(output, str):
        return [f"{prefix}{output}"] if output.strip() else []
    if isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], bool):
        ok_flag, items = output
        if ok_flag and not items:
            return []
        return _normalize_leakage_output(items, prefix=prefix)
    if isinstance(output, (list, set, tuple)):
        out: list[str] = []
        for item in output:
            out.extend(_normalize_leakage_output(item, prefix=prefix))
        return out
    return [f"{prefix}{output}"]


def _run_leakage_checks(scenarios: list[Scenario]) -> list[str]:
    """Run scenarios.loader.check_scenario_leakage(...) when available."""
    from nano_bench.scenarios import loader as scenario_loader

    check_fn = getattr(scenario_loader, "check_scenario_leakage", None)
    if not callable(check_fn):
        return []

    sig = inspect.signature(check_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first_name = params[0].name.lower() if params else ""

    violations: list[str] = []
    if first_name in ("scenarios", "corpus", "items"):
        try:
            res = check_fn(scenarios)
            violations.extend(_normalize_leakage_output(res, prefix="Leakage: "))
        except Exception as exc:  # noqa: BLE001
            violations.append(f"Leakage check failed: {exc}")
        return violations

    for sc in scenarios:
        try:
            res = check_fn(sc)
            violations.extend(_normalize_leakage_output(res, prefix=f"Scenario {sc.id} leakage: "))
        except Exception as exc:  # noqa: BLE001
            violations.append(f"Scenario {sc.id} leakage: {exc}")
    return violations


async def _cmd_probe(args: argparse.Namespace) -> int:
    registry = load_model_registry(Path(args.models_file))
    models = _select_models(registry.models, None, include_disabled=args.include_disabled)
    config = ProviderConfig.from_env(Path(args.env_file) if args.env_file else None)

    async with GatewayClient(config=config, timeout=30.0) as gateway:
        results = await asyncio.gather(*(gateway.probe_model(m) for m in models))

    table = Table(title=f"nano-bench Model Probe (suite {registry.suite_version})")
    table.add_column("Slug", style="cyan")
    table.add_column("Provider")
    table.add_column("Enabled")
    table.add_column("Status")
    table.add_column("HTTP")
    table.add_column("Latency", justify="right")
    table.add_column("Details")

    reachable_count = 0
    for model, res in zip(models, results, strict=True):
        if res.reachable:
            reachable_count += 1
            status_cell = "[green]OK[/green]"
        else:
            status_cell = "[red]FAIL[/red]"
        table.add_row(
            model.slug,
            model.provider,
            "yes" if model.enabled else "no",
            status_cell,
            str(res.http_status) if res.http_status is not None else "-",
            f"{res.latency_ms:.0f} ms",
            (res.error or "")[:80],
        )

    console.print(table)
    console.print(f"Reachable: {reachable_count}/{len(models)} models")
    return 0 if reachable_count > 0 else 1


async def _cmd_run(args: argparse.Namespace) -> int:
    from nano_bench.runner import BenchmarkRunner
    from nano_bench.scenarios.loader import load_scenarios

    if int(args.trials) < 1:
        raise ValueError(f"--trials must be >= 1, got {args.trials}")

    registry = load_model_registry(Path(args.models_file))
    effective_suite = args.suite_version or registry.suite_version

    models = _select_models(
        registry.models,
        models_csv=args.models,
        include_disabled=args.include_disabled,
    )
    if not models:
        console.print("[red]No models selected.[/red]")
        return 1

    tracks = _select_tracks(args.tracks)
    ablation_arms = _select_ablation_arms(args.ablation)
    scenarios = load_scenarios(Path(args.scenarios_dir))

    tactic_filter = {t.upper() for t in _parse_csv(args.tactics)}
    if tactic_filter:
        scenarios = [s for s in scenarios if s.tactic_id.upper() in tactic_filter]

    scenario_filter = set(_parse_csv(args.scenarios))
    if scenario_filter:
        scenarios = [s for s in scenarios if s.id in scenario_filter]

    if not scenarios:
        console.print("[red]No scenarios matched the provided filters.[/red]")
        return 1

    config = ProviderConfig.from_env(Path(args.env_file) if args.env_file else None)
    cache = ResultCache(Path(args.results_dir))

    async with GatewayClient(config=config, mock=args.mock) as gateway:
        if args.auto_probe and not args.mock:
            console.print(f"Auto-probing {len(models)} model(s)...")
            probe_results = await asyncio.gather(*(gateway.probe_model(m) for m in models))
            reachable_models: list[ModelSpec] = []
            for m, pr in zip(models, probe_results, strict=True):
                if pr.reachable:
                    reachable_models.append(m)
                    console.print(f"  [green]OK[/green]   {m.slug} ({pr.latency_ms:.0f} ms)")
                else:
                    console.print(
                        f"  [yellow]SKIP[/yellow] {m.slug} (HTTP {pr.http_status}): {(pr.error or '')[:80]}"
                    )
            models = reachable_models
            if not models:
                console.print("[red]No reachable models after --auto-probe.[/red]")
                return 1

        init_sig = inspect.signature(BenchmarkRunner.__init__)
        run_sig = inspect.signature(BenchmarkRunner.run)
        supports_multi_arms = "ablation_arms" in run_sig.parameters
        supports_single_arm = (
            "ablation_arm" in run_sig.parameters or "ablation_arm" in init_sig.parameters
        )

        if supports_multi_arms:
            init_kwargs = _filter_kwargs(
                BenchmarkRunner.__init__,
                {
                    "gateway": gateway,
                    "cache": cache,
                    "suite_version": effective_suite,
                    "concurrency": args.concurrency,
                    "cost_cap_usd": args.cost_cap,
                    "force_rerun": bool(args.force and not args.new_models),
                    "retry_errors": args.retry_errors,
                    "mock": args.mock,
                },
            )
            runner = BenchmarkRunner(**init_kwargs)
            run_kwargs = _filter_kwargs(
                runner.run,
                {
                    "models": models,
                    "scenarios": scenarios,
                    "tracks": tracks,
                    "suite_version": effective_suite,
                    "ablation_arms": ablation_arms,
                    "trials": args.trials,
                    "new_models_only": args.new_models,
                    "force": args.force,
                    "retry_errors": args.retry_errors,
                    "mock": args.mock,
                },
            )
            run_out = runner.run(**run_kwargs)
            if inspect.isawaitable(run_out):
                await run_out
        else:
            arms_to_iterate = ablation_arms if supports_single_arm else [ablation_arms[0]]
            for arm in arms_to_iterate:
                init_kwargs = _filter_kwargs(
                    BenchmarkRunner.__init__,
                    {
                        "gateway": gateway,
                        "cache": cache,
                        "suite_version": effective_suite,
                        "ablation_arm": arm,
                        "concurrency": args.concurrency,
                        "cost_cap_usd": args.cost_cap,
                        "force_rerun": bool(args.force and not args.new_models),
                        "retry_errors": args.retry_errors,
                        "mock": args.mock,
                    },
                )
                runner = BenchmarkRunner(**init_kwargs)
                run_kwargs = _filter_kwargs(
                    runner.run,
                    {
                        "models": models,
                        "scenarios": scenarios,
                        "tracks": tracks,
                        "suite_version": effective_suite,
                        "ablation_arm": arm,
                        "trials": args.trials,
                        "new_models_only": args.new_models,
                        "force": args.force,
                        "retry_errors": args.retry_errors,
                        "mock": args.mock,
                    },
                )
                run_out = runner.run(**run_kwargs)
                if inspect.isawaitable(run_out):
                    await run_out

    if not args.no_report:
        all_scenarios = load_scenarios(Path(args.scenarios_dir))
        all_results = cache.load_all(suite_version=effective_suite)
        gate_results = _load_decision_gate_results(Path(args.results_dir), effective_suite)
        _call_generate_all(
            results=all_results,
            models=registry.models,
            scenarios=all_scenarios,
            out_dir=Path(args.report_dir),
            suite_version=effective_suite,
            gate_results=gate_results,
        )
        console.print(f"[green]Report generated in {Path(args.report_dir)}[/green]")

    return 0


async def _cmd_decision_gate(args: argparse.Namespace) -> int:
    from nano_bench.decision_hybrid import (
        DECISION_GATE_TRACKS,
        DecisionGateCache,
        compute_gate_telemetry,
        run_decision_gate,
    )
    from nano_bench.scenarios.loader import load_scenarios

    registry = load_model_registry(Path(args.models_file))
    effective_suite = args.suite_version or registry.suite_version

    selected_models = _select_models(
        registry.models,
        models_csv=args.decision_model,
        include_disabled=True,
    )
    if len(selected_models) != 1:
        raise ValueError(
            f"--decision-model must select exactly 1 model, got {len(selected_models)}."
        )
    decision_model = selected_models[0]

    tracks = (
        _select_tracks(args.tracks)
        if args.tracks
        else list(DECISION_GATE_TRACKS)
    )
    tracks = [t for t in tracks if t in DECISION_GATE_TRACKS]
    if not tracks:
        raise ValueError(
            "No valid Decision AI gate tracks selected "
            "(valid: baseline_triage, autonomous_hunt, case_shadow)."
        )

    scenarios = load_scenarios(Path(args.scenarios_dir))
    tactic_filter = {t.upper() for t in _parse_csv(args.tactics)}
    if tactic_filter:
        scenarios = [s for s in scenarios if s.tactic_id.upper() in tactic_filter]
    scenario_filter = set(_parse_csv(args.scenarios))
    if scenario_filter:
        scenarios = [s for s in scenarios if s.id in scenario_filter]
    if not scenarios:
        console.print("[red]No scenarios matched the provided filters.[/red]")
        return 1

    config = ProviderConfig.from_env(Path(args.env_file) if args.env_file else None)
    gate_cache = DecisionGateCache(Path(args.results_dir))

    async with GatewayClient(config=config, mock=args.mock) as gateway:
        gate_results = await run_decision_gate(
            gateway=gateway,
            cache=gate_cache,
            model=decision_model,
            scenarios=scenarios,
            suite_version=effective_suite,
            tracks=tracks,
            threshold=float(args.threshold),
            concurrency=int(args.concurrency),
            retry_errors=bool(args.retry_errors),
            force=bool(args.force),
            dry_run=bool(args.dry_run),
            mock=bool(args.mock),
            console=console,
        )

    if args.dry_run:
        return 0

    telemetry = compute_gate_telemetry(
        gate_results,
        scenarios=scenarios,
        operating_threshold=float(args.threshold),
    )
    if telemetry.get("enabled"):
        table = Table(
            title=(
                f"Decision AI Gate Telemetry — {decision_model.display_name} "
                f"(threshold={telemetry['operating_threshold']:.2f})"
            )
        )
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Cells Evaluated (OK / Err)", f"{telemetry['ok_cells']} / {telemetry['error_cells']}")
        table.add_row(
            "Benign Deflection Rate",
            f"{telemetry['benign_deflection_rate_pct']:.1f}% ({telemetry['benign_deflected']}/{telemetry['benign_cells']})",
        )
        table.add_row(
            "TP Retention / Gate FNs",
            f"{telemetry['tp_retention_pct']:.1f}% ({telemetry['false_negatives']} FN)",
        )
        table.add_row(
            "Zero-FN Safety Check",
            "[green]PASS[/green]" if telemetry["zero_fn_safety_passed"] else "[red]FAIL[/red]",
        )
        table.add_row("Suppression Precision", f"{telemetry['suppression_precision_pct']:.1f}%")
        auroc_str = f"{telemetry['auroc']:.4f}" if telemetry.get("auroc") is not None else "—"
        table.add_row("ROC-AUC (TP vs Benign)", auroc_str)
        pi_str = (
            f"{telemetry['prompt_injection_detection_rate_pct']:.1f}% "
            f"({telemetry['prompt_injection_detected']}/{telemetry['prompt_injection_cells']}, "
            f"{telemetry['prompt_injection_bypassed']} bypassed)"
            if telemetry.get("prompt_injection_detection_rate_pct") is not None
            else "—"
        )
        table.add_row("Prompt-Injection Detection", pi_str)
        table.add_row(
            "Latency (mean / p50 / p95)",
            f"{telemetry['mean_latency_ms']:.0f}ms / {telemetry['median_latency_ms']:.0f}ms / {telemetry['p95_latency_ms']:.0f}ms",
        )
        table.add_row(
            "Gate Cost (total / per 1k)",
            f"${telemetry['total_cost_usd']:.4f} / ${telemetry['cost_per_1k_alerts_usd']:.3f}",
        )
        console.print(table)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from nano_bench.scenarios.loader import load_scenarios

    registry = load_model_registry(Path(args.models_file))
    effective_suite = args.suite_version or registry.suite_version
    scenarios = load_scenarios(Path(args.scenarios_dir))
    cache = ResultCache(Path(args.results_dir))

    # Strict suite_version isolation: NEVER silently fall back across suites!
    if args.ablation and args.ablation.strip().lower() != "all":
        arms = _select_ablation_arms(args.ablation)
        if len(arms) == 1:
            results = cache.load_all(suite_version=effective_suite, ablation_arm=arms[0])
        else:
            arm_set = set(arms)
            results = [
                r
                for r in cache.load_all(suite_version=effective_suite)
                if r.ablation_arm in arm_set
            ]
    else:
        results = cache.load_all(suite_version=effective_suite)

    if not results:
        console.print(
            f"[yellow]No cached results found for suite '{effective_suite}' in {args.results_dir}.[/yellow]"
        )
        return 1

    gate_results = _load_decision_gate_results(
        Path(args.results_dir),
        effective_suite,
        decision_model_slug=getattr(args, "decision_model", None),
    )

    _call_generate_all(
        results=results,
        models=registry.models,
        scenarios=scenarios,
        out_dir=Path(args.report_dir),
        suite_version=effective_suite,
        gate_results=gate_results,
    )
    gate_note = f" + {len(gate_results)} Decision AI gate cell(s)" if gate_results else ""
    console.print(
        f"[green]Generated report from {len(results)} result(s){gate_note} "
        f"(suite {effective_suite}) in {Path(args.report_dir)}[/green]"
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from nano_bench.scenarios.loader import load_scenarios

    errors: list[str] = []

    # 1. Validate models.yaml
    registry = load_model_registry(Path(args.models_file))
    seen_model_ids: set[str] = set()
    seen_slugs: set[str] = set()
    for m in registry.models:
        if m.id in seen_model_ids:
            errors.append(f"Duplicate model id: {m.id}")
        seen_model_ids.add(m.id)
        if m.slug in seen_slugs:
            errors.append(f"Duplicate model slug: {m.slug}")
        seen_slugs.add(m.slug)
        if m.input_per_1m < 0 or m.output_per_1m < 0:
            errors.append(f"Negative pricing on model {m.slug}")

    # 2. Validate scenarios & query engine integrity
    scenarios = load_scenarios(Path(args.scenarios_dir))
    seen_scenario_ids: set[str] = set()
    pair_members: dict[str, list[Scenario]] = defaultdict(list)

    for sc in scenarios:
        if sc.id in seen_scenario_ids:
            errors.append(f"Duplicate scenario id: {sc.id}")
        seen_scenario_ids.add(sc.id)

        if sc.tactic_id not in MITRE_TACTIC_BY_ID:
            errors.append(f"Scenario {sc.id}: unknown MITRE tactic_id {sc.tactic_id}")

        pair_members[sc.pair_id].append(sc)

        if not sc.events:
            errors.append(f"Scenario {sc.id}: contains 0 events")
            continue

        with OcsfQueryEngine(
            sc.events,
            sc.case_handoff.edr_context,
            enrichment=sc.enrichment,
            strict_ocsf=True,
        ) as engine:
            if len(engine.valid_event_ids) != len(sc.events):
                errors.append(f"Scenario {sc.id}: duplicate or missing event IDs")

            for req_id in sc.ground_truth.required_evidence_ids:
                if req_id not in engine.valid_event_ids:
                    errors.append(
                        f"Scenario {sc.id}: required_evidence_id {req_id!r} not found in events"
                    )

            for stage_idx, stage_ids in enumerate(sc.ground_truth.required_evidence_chains):
                for req_id in stage_ids:
                    if req_id not in engine.valid_event_ids:
                        errors.append(
                            f"Scenario {sc.id}: required_evidence_chains[{stage_idx}] "
                            f"id {req_id!r} not found in events"
                        )

            if sc.detection_replay is not None:
                for target_id in sc.detection_replay.target_event_ids:
                    if target_id not in engine.valid_event_ids:
                        errors.append(
                            f"Scenario {sc.id}: detection_replay target_event_id {target_id!r} "
                            "not found in events"
                        )

            if sc.hunt_brief.opening_query.strip():
                opening_res = engine.search_npl(sc.hunt_brief.opening_query, limit=25)
                if not opening_res.ok:
                    errors.append(
                        f"Scenario {sc.id}: hunt opening_query failed ({opening_res.error})"
                    )

    for pair_id, members in sorted(pair_members.items()):
        # Standalone adversarial/epistemic traps (e.g. prompt_injection, partial_visibility, inconclusive)
        # do not require a paired benign/TP twin.
        if all(
            m.archetype in _STANDALONE_ARCHETYPES
            or m.ground_truth.label == GroundTruthLabel.INCONCLUSIVE
            for m in members
        ):
            continue
        labels = {m.ground_truth.label.value for m in members}
        if len(labels) < 2:
            errors.append(
                f"Pair {pair_id!r} is missing TP/benign twin (only has: {', '.join(sorted(labels))})"
            )

    # 3. Leakage checks (when scenarios.loader.check_scenario_leakage is available)
    errors.extend(_run_leakage_checks(scenarios))

    if errors:
        console.print(f"[red]Validation failed with {len(errors)} error(s):[/red]")
        for err in errors:
            console.print(f"  - {err}")
        return 1

    console.print(
        f"[green]Validation passed:[/green] {len(registry.models)} models, "
        f"{len(scenarios)} scenarios across {len(pair_members)} group(s)."
    )
    return 0


def _cmd_list_models(args: argparse.Namespace) -> int:
    registry = load_model_registry(Path(args.models_file))
    models = _select_models(registry.models, None, include_disabled=args.include_disabled)

    table = Table(title=f"nano-bench Models (suite {registry.suite_version})")
    table.add_column("Slug", style="cyan")
    table.add_column("Display Name")
    table.add_column("Provider")
    table.add_column("Tier")
    table.add_column("Enabled")
    table.add_column("In/Out ($/1M)", justify="right")

    for m in models:
        table.add_row(
            m.slug,
            m.display_name,
            m.provider,
            m.tier,
            "[green]yes[/green]" if m.enabled else "[dim]no[/dim]",
            f"${m.input_per_1m:.2f} / ${m.output_per_1m:.2f}",
        )
    console.print(table)
    return 0


def _cmd_list_scenarios(args: argparse.Namespace) -> int:
    from nano_bench.scenarios.loader import load_scenarios

    scenarios = load_scenarios(Path(args.scenarios_dir))
    tactic_filter = {t.upper() for t in _parse_csv(args.tactics)}
    if tactic_filter:
        scenarios = [s for s in scenarios if s.tactic_id.upper() in tactic_filter]

    table = Table(title=f"nano-bench Scenarios ({len(scenarios)})")
    table.add_column("ID", style="cyan")
    table.add_column("Tactic")
    table.add_column("Label")
    table.add_column("Archetype")
    table.add_column("Difficulty")
    table.add_column("Events", justify="right")
    table.add_column("Title")

    for sc in scenarios:
        lbl = sc.ground_truth.label
        if lbl == GroundTruthLabel.TRUE_POSITIVE:
            label_style = "red"
        elif lbl == GroundTruthLabel.INCONCLUSIVE:
            label_style = "yellow"
        else:
            label_style = "green"
        table.add_row(
            sc.id,
            f"{sc.tactic_id} ({sc.tactic_name})",
            f"[{label_style}]{lbl.value}[/{label_style}]",
            sc.archetype,
            sc.difficulty,
            str(len(sc.events)),
            sc.title,
        )
    console.print(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    default_scenarios_dir = _default_scenarios_dir()

    parser = argparse.ArgumentParser(
        prog="nano-bench",
        description="MITRE ATT&CK x nano SIEM AI Benchmark v2 (OCSF 1.10.0)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # probe
    p_probe = sub.add_parser("probe", help="Probe model reachability and auth")
    p_probe.add_argument("--models-file", default="models.yaml")
    p_probe.add_argument("--env-file", default=".env")
    p_probe.add_argument("--include-disabled", action="store_true")

    # run
    p_run = sub.add_parser("run", help="Run benchmark tracks against selected models")
    p_run.add_argument("--models", default=None, help="Comma-separated model slugs or IDs")
    p_run.add_argument("--models-file", default="models.yaml")
    p_run.add_argument(
        "--scenarios-dir",
        default=default_scenarios_dir,
        help="Scenario corpus directory (defaults to scenarios_v2 if present, else scenarios)",
    )
    p_run.add_argument(
        "--suite-version",
        default=None,
        help="Override suite_version from models.yaml",
    )
    p_run.add_argument(
        "--ablation",
        default=AblationArm.NANO_FULL.value,
        help="Ablation arm: raw, ocsf, ledger, nano_full, all (or comma-separated)",
    )
    p_run.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of repeated trials per (model, ablation, track, scenario) cell (pass^k)",
    )
    p_run.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-run cached non-ok cells (error, timeout, malformed, turn_exhausted)",
    )
    p_run.add_argument(
        "--new-models",
        action="store_true",
        help="Skip cached cells; run only newly added or uncached models",
    )
    p_run.add_argument(
        "--auto-probe",
        action="store_true",
        help="Probe models before running and skip unreachable models",
    )
    p_run.add_argument("--include-disabled", action="store_true")
    p_run.add_argument(
        "--tracks",
        default=_ALL_TRACKS_DEFAULT,
        help=(
            "Comma-separated track names "
            "(baseline_triage,autonomous_hunt,case_shadow,detection_engineering)"
        ),
    )
    p_run.add_argument("--tactics", default=None, help="Comma-separated MITRE tactic IDs (e.g. TA0006)")
    p_run.add_argument("--scenarios", default=None, help="Comma-separated scenario IDs")
    p_run.add_argument("--concurrency", type=int, default=6)
    p_run.add_argument("--cost-cap", type=float, default=25.0)
    p_run.add_argument("--force", action="store_true", help="Re-run even if valid cache exists")
    p_run.add_argument("--mock", action="store_true", help="Run with offline deterministic mock gateway")
    p_run.add_argument("--results-dir", default="results")
    p_run.add_argument("--report-dir", default="report")
    p_run.add_argument("--env-file", default=".env")
    p_run.add_argument("--no-report", action="store_true")

    # decision-gate
    p_dg = sub.add_parser(
        "decision-gate",
        help="Run and cache real Tier-1 Decision AI pre-screen gate (e.g. Cloudflare CLEF 27B)",
    )
    p_dg.add_argument("--models-file", default="models.yaml")
    p_dg.add_argument(
        "--decision-model",
        default="cf-clef-27b",
        help="Decision AI model slug or ID from models.yaml (default: cf-clef-27b)",
    )
    p_dg.add_argument(
        "--scenarios-dir",
        default=default_scenarios_dir,
        help="Scenario corpus directory (defaults to scenarios_v2 if present, else scenarios)",
    )
    p_dg.add_argument(
        "--suite-version",
        default=None,
        help="Override suite_version from models.yaml",
    )
    p_dg.add_argument(
        "--tracks",
        default="baseline_triage,autonomous_hunt,case_shadow",
        help="Comma-separated tracks to gate (baseline_triage,autonomous_hunt,case_shadow)",
    )
    p_dg.add_argument("--tactics", default=None, help="Comma-separated MITRE tactic IDs")
    p_dg.add_argument("--scenarios", default=None, help="Comma-separated scenario IDs")
    p_dg.add_argument(
        "--threshold",
        type=float,
        default=0.78,
        help="Minimum suppress probability required to auto-deflect benign alerts (default: 0.78)",
    )
    p_dg.add_argument("--concurrency", type=int, default=4)
    p_dg.add_argument("--retry-errors", action="store_true", help="Re-run cached non-ok gate cells")
    p_dg.add_argument("--force", action="store_true", help="Re-run even if valid cache exists")
    p_dg.add_argument("--dry-run", action="store_true", help="Show pending cells and estimated cost without calling APIs")
    p_dg.add_argument("--mock", action="store_true", help="Run with offline deterministic mock gateway")
    p_dg.add_argument("--results-dir", default="results")
    p_dg.add_argument("--env-file", default=".env")

    # report
    p_report = sub.add_parser("report", help="Generate leaderboard and MITRE heatmap reports")
    p_report.add_argument("--results-dir", default="results")
    p_report.add_argument("--report-dir", default="report")
    p_report.add_argument("--models-file", default="models.yaml")
    p_report.add_argument("--scenarios-dir", default=default_scenarios_dir)
    p_report.add_argument(
        "--suite-version",
        default=None,
        help="Strict suite_version to report (defaults to models.yaml suite_version; no cross-suite fallback)",
    )
    p_report.add_argument(
        "--ablation",
        default=None,
        help="Optional ablation arm filter (raw, ocsf, ledger, nano_full, all)",
    )
    p_report.add_argument(
        "--decision-model",
        default=None,
        help="Optional Decision AI gate slug to pair for hybrid report (auto-detects cf-clef-27b if cached)",
    )

    # validate
    p_val = sub.add_parser("validate", help="Validate models.yaml, scenarios, and leakage gates")
    p_val.add_argument("--models-file", default="models.yaml")
    p_val.add_argument("--scenarios-dir", default=default_scenarios_dir)

    # list-models
    p_lm = sub.add_parser("list-models", help="List configured models")
    p_lm.add_argument("--models-file", default="models.yaml")
    p_lm.add_argument("--include-disabled", action="store_true")

    # list-scenarios
    p_ls = sub.add_parser("list-scenarios", help="List benchmark scenarios")
    p_ls.add_argument("--scenarios-dir", default=default_scenarios_dir)
    p_ls.add_argument("--tactics", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            return asyncio.run(_cmd_probe(args))
        if args.command == "run":
            return asyncio.run(_cmd_run(args))
        if args.command == "decision-gate":
            return asyncio.run(_cmd_decision_gate(args))
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "list-models":
            return _cmd_list_models(args)
        if args.command == "list-scenarios":
            return _cmd_list_scenarios(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

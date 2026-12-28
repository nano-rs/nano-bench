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
from nano_bench.schema import MITRE_TACTIC_BY_ID, ModelSpec, TrackName

console = Console()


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

    registry = load_model_registry(Path(args.models_file))
    models = _select_models(
        registry.models,
        models_csv=args.models,
        include_disabled=args.include_disabled,
    )
    if not models:
        console.print("[red]No models selected.[/red]")
        return 1

    tracks = _select_tracks(args.tracks)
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

        init_kwargs: dict[str, Any] = {
            "gateway": gateway,
            "cache": cache,
            "suite_version": registry.suite_version,
            "concurrency": args.concurrency,
            "cost_cap_usd": args.cost_cap,
            "force_rerun": bool(args.force and not args.new_models),
        }
        init_sig = inspect.signature(BenchmarkRunner.__init__)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in init_sig.parameters.values()
        ):
            init_kwargs = {k: v for k, v in init_kwargs.items() if k in init_sig.parameters}

        runner = BenchmarkRunner(**init_kwargs)

        run_kwargs: dict[str, Any] = {
            "models": models,
            "scenarios": scenarios,
            "tracks": tracks,
            "suite_version": registry.suite_version,
            "new_models_only": args.new_models,
            "force": args.force,
        }
        sig = inspect.signature(runner.run)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            run_kwargs = {k: v for k, v in run_kwargs.items() if k in sig.parameters}

        run_out = runner.run(**run_kwargs)
        if inspect.isawaitable(run_out):
            await run_out

    if not args.no_report:
        from nano_bench.report import generate_all

        all_scenarios = load_scenarios(Path(args.scenarios_dir))
        all_results = cache.load_all(suite_version=registry.suite_version)
        generate_all(
            results=all_results,
            models=registry.models,
            scenarios=all_scenarios,
            out_dir=Path(args.report_dir),
        )
        console.print(f"[green]Report generated in {Path(args.report_dir)}[/green]")

    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from nano_bench.report import generate_all
    from nano_bench.scenarios.loader import load_scenarios

    registry = load_model_registry(Path(args.models_file))
    scenarios = load_scenarios(Path(args.scenarios_dir))
    cache = ResultCache(Path(args.results_dir))
    results = cache.load_all(suite_version=registry.suite_version)
    if not results:
        results = cache.load_all(suite_version=None)

    if not results:
        console.print(f"[yellow]No cached results found in {args.results_dir}.[/yellow]")
        return 1

    generate_all(
        results=results,
        models=registry.models,
        scenarios=scenarios,
        out_dir=Path(args.report_dir),
    )
    console.print(
        f"[green]Generated report from {len(results)} result(s) in {Path(args.report_dir)}[/green]"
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

    # 2. Validate scenarios
    scenarios = load_scenarios(Path(args.scenarios_dir))
    seen_scenario_ids: set[str] = set()
    pairs: dict[str, set[str]] = defaultdict(set)

    for sc in scenarios:
        if sc.id in seen_scenario_ids:
            errors.append(f"Duplicate scenario id: {sc.id}")
        seen_scenario_ids.add(sc.id)

        if sc.tactic_id not in MITRE_TACTIC_BY_ID:
            errors.append(f"Scenario {sc.id}: unknown MITRE tactic_id {sc.tactic_id}")

        pairs[sc.pair_id].add(sc.ground_truth.label.value)

        if not sc.events:
            errors.append(f"Scenario {sc.id}: contains 0 events")
            continue

        with OcsfQueryEngine(sc.events, sc.case_handoff.edr_context) as engine:
            if len(engine.valid_event_ids) != len(sc.events):
                errors.append(f"Scenario {sc.id}: duplicate or missing event IDs")

            for req_id in sc.ground_truth.required_evidence_ids:
                if req_id not in engine.valid_event_ids:
                    errors.append(
                        f"Scenario {sc.id}: required_evidence_id {req_id!r} not found in events"
                    )

            opening_res = engine.search_npl(sc.hunt_brief.opening_query, limit=25)
            if not opening_res.ok:
                errors.append(
                    f"Scenario {sc.id}: hunt opening_query failed ({opening_res.error})"
                )

    for pair_id, labels in sorted(pairs.items()):
        if len(labels) < 2:
            errors.append(
                f"Pair {pair_id!r} is missing TP/benign twin (only has: {', '.join(sorted(labels))})"
            )

    if errors:
        console.print(f"[red]Validation failed with {len(errors)} error(s):[/red]")
        for err in errors:
            console.print(f"  - {err}")
        return 1

    console.print(
        f"[green]Validation passed:[/green] {len(registry.models)} models, "
        f"{len(scenarios)} scenarios across {len(pairs)} TP/benign pair(s)."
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
    table.add_column("Difficulty")
    table.add_column("Events", justify="right")
    table.add_column("Title")

    for sc in scenarios:
        label_style = "red" if sc.ground_truth.label.value == "true_positive" else "green"
        table.add_row(
            sc.id,
            f"{sc.tactic_id} ({sc.tactic_name})",
            f"[{label_style}]{sc.ground_truth.label.value}[/{label_style}]",
            sc.difficulty,
            str(len(sc.events)),
            sc.title,
        )
    console.print(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nano-bench",
        description="MITRE ATT&CK x nano SIEM AI Benchmark (OCSF 1.10.0)",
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
    p_run.add_argument("--scenarios-dir", default="scenarios")
    p_run.add_argument(
        "--new-models",
        action="store_true",
        help="Skip all cached ok cells; run only newly added or uncached/failed models",
    )
    p_run.add_argument(
        "--auto-probe",
        action="store_true",
        help="Probe models before running and skip unreachable models",
    )
    p_run.add_argument("--include-disabled", action="store_true")
    p_run.add_argument(
        "--tracks",
        default="baseline_triage,autonomous_hunt,case_shadow",
        help="Comma-separated track names",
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

    # report
    p_report = sub.add_parser("report", help="Generate leaderboard and MITRE heatmap reports")
    p_report.add_argument("--results-dir", default="results")
    p_report.add_argument("--report-dir", default="report")
    p_report.add_argument("--models-file", default="models.yaml")
    p_report.add_argument("--scenarios-dir", default="scenarios")

    # validate
    p_val = sub.add_parser("validate", help="Validate models.yaml and scenario corpora")
    p_val.add_argument("--models-file", default="models.yaml")
    p_val.add_argument("--scenarios-dir", default="scenarios")

    # list-models
    p_lm = sub.add_parser("list-models", help="List configured models")
    p_lm.add_argument("--models-file", default="models.yaml")
    p_lm.add_argument("--include-disabled", action="store_true")

    # list-scenarios
    p_ls = sub.add_parser("list-scenarios", help="List benchmark scenarios")
    p_ls.add_argument("--scenarios-dir", default="scenarios")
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

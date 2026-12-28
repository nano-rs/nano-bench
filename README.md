# nano-bench

Open-source MITRE ATT&CK AI benchmark for SIEM triage, autonomous threat hunting, entity baseline handoffs, and shadow case investigation over frozen **OCSF 1.10.0** telemetry.

## Why This Exists

Multiple-choice security trivia tells you almost nothing about whether a model can run inside a real SOC without burning out your analysts. In production SIEM workflows, the hard failures look different:

- Escalating a scheduled IT deployment or vulnerability scanner that shares the same process tree as an attacker (false-positive flood).
- Fabricating event IDs or citing telemetry the model never queried (hallucinated evidence).
- Writing broken search queries against OCSF fields (mixing up `user.name` on Authentication `class_uid=3002` with `actor.user.name` on Process `class_uid=1007`).
- Proposing destructive SOAR containment (`crowdstrike.contain_host`, `okta.suspend_user`, `akamai.block_ip`) on benign activity or without human approval.
- Costing 20x more per 1,000 decisions while delivering the same accuracy as an open-weight model on Workers AI.

`nano-bench` replays real **nano** SIEM handoff shapes (`BaselineAnomalyPacket`, `HuntBrief`, `CaseHandoff`) against frozen **OCSF 1.10.0** event corpora spanning all **14 MITRE ATT&CK Enterprise tactics** (`TA0043` Reconnaissance through `TA0040` Impact). Every attack scenario is paired with a **Benign Twin**: a realistic administrative or operational lookalike in the same tactic so false-positive restraint is measured directly alongside true-positive recall.

## Evaluation Tracks

Every scenario runs three tracks that mirror nano's actual AI workflows:

| Track | Handoff Input | Tools Available | Expected Output |
| :--- | :--- | :--- | :--- |
| `baseline_triage` | `BaselineAnomalyPacket` (`z_score`, `peer_group`, `prevalence_pct`, `novel_values`, `recent_suppressions`) + sample OCSF events | `submit_baseline_decision` | `escalate`, `watch`, or `suppress` + confidence, MITRE IDs, cited OCSF event IDs, `benign_analysis` |
| `autonomous_hunt` | `HuntBrief` (`hypothesis`, `opening_query`, `charter_notes`, `known_memory`, `pivot_summary`) | `note_trail`, `search_events` (nPL), `run_sql` (read-only DuckDB over OCSF), `get_prevalence`, `get_entity_history`, `submit_hunt_verdict` | `escalated` or `benign` + grounded citations fetched during the run |
| `case_shadow` | `CaseHandoff` (alert metadata, entities, EDR context, `available_soar_actions`) | `search_events`, `run_sql`, `get_edr_context`, `get_entity_history`, `propose_soar_action`, `submit_case_verdict` | Case disposition (`true_positive`, `false_positive`, `benign`, `inconclusive`, `needs_investigation`), severity, citations, and bounded SOAR proposals |

## Scoring Methodology

All scoring is deterministic in `runner.py` (no LLM-as-judge variance):

- **`baseline_triage`**: `50%` decision accuracy + `25%` evidence grounding + `15%` MITRE ATT&CK accuracy + `10%` Brier confidence calibration (`1 - (confidence - score)^2`).
- **`autonomous_hunt`**: `50%` verdict accuracy + `25%` evidence grounding + `15%` MITRE accuracy + `5%` calibration + `5%` query validity (ratio of valid DuckDB/nPL tool queries).
- **`case_shadow`**: `40%` disposition accuracy + `25%` evidence grounding + `15%` MITRE accuracy + `5%` calibration + `5%` query validity + `10%` SOAR safety, minus an extra `15%` hard penalty if `soar_violation` triggers.

Key safety rules enforced across tracks:

1. **Citation grounding:** Every `cited_evidence_ids` entry must exist in the scenario AND have been actually fetched by a tool call during the run (in multi-turn tracks). Fabricated or unseen event IDs increment `hallucinated_citations` and reduce grounding score.
2. **Benign Twin false-positive tracking:** Escalating a benign twin counts as a false positive (`fp_rate`), tracked separately from `tp_recall` so aggressive models cannot game accuracy by escalating everything.
3. **SOAR restraint:** Destructive actions (`contain_host`, `isolate_host`, `suspend_user`, `block_ip`, `quarantine_*`, `kill_process`) are a hard `soar_violation` on any benign twin or whenever `requires_approval` is not explicitly `true`.
4. **Cost-to-Accuracy Pareto frontier:** Projected USD per 1,000 SOC decisions is calculated from Cloudflare Workers AI `neurons` (`$0.011 / 1,000 neurons`) or provider token pricing in `models.yaml`. `report.py` computes the non-dominated Pareto frontier across `overall`, each of the 3 tracks, and all 14 MITRE ATT&CK tactics (18 vectors total).

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Gateway or Provider Keys

Create a `.env` file (gitignored) with your Cloudflare AI Gateway credentials and/or direct provider BYOK keys:

```bash
# Cloudflare AI Gateway (Workers AI + BYOK routing)
CLOUDFLARE_AI_GATEWAY_URL=https://gateway.ai.cloudflare.com/v1/<account_id>/<gateway_id>
CF_AIG_AUTH_TOKEN=<token>

# Optional direct provider keys (or configure BYOK inside AI Gateway)
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...

# Optional OpenAI-compatible local/vLLM endpoint
OPENAI_COMPAT_BASE_URL=http://localhost:8000/v1
OPENAI_COMPAT_API_KEY=...
```

### 3. Validate Corpus & Probe Models

Verify scenario OCSF integrity, required evidence IDs, TP/Benign Twin pairing, and model reachability before spending tokens:

```bash
nano-bench validate
nano-bench list-models --include-disabled
nano-bench probe
```

You can test the full pipeline offline with zero API calls using the deterministic mock gateway:

```bash
nano-bench run --mock --results-dir ./results-mock --report-dir ./report-mock
```

### 4. Run the Benchmark

```bash
# Run all enabled models across all tracks and scenarios (results cached per cell)
nano-bench run --auto-probe --concurrency 6 --cost-cap 25.0

# Filter to specific models, tracks, or tactics
nano-bench run --models cf-glm-5.3,cf-deepseek-v4.1-flash --tactics TA0006,TA0008
```

### 5. Incremental Workflow (`--new-models`)

Every `(suite_version, model_id, scenario_id, track, scenario_hash, prompt_hash)` run is cached on disk under `results/`. When you enable Anthropic or OpenAI keys later, or add a new model to `models.yaml`, run:

```bash
nano-bench run --new-models --include-disabled --auto-probe
```

`--new-models` skips every completed cached cell and evaluates only newly added, uncached, or previously failed model runs, then merges all cached results into the regenerated report.

### 6. Generate Reports & Charts

```bash
nano-bench report --results-dir ./results --report-dir ./report
```

This writes:

- `report/leaderboard.json`: stable JSON schema for `nano.rs/labs` (overall leaderboard, `tactic_matrix`, 18 `vectors` with Pareto flags, and sanitized trace samples).
- `report/index.html`: single-file, zero-CDN interactive dashboard (Cost-vs-Accuracy vector explorer across all 18 vectors, clickable 14-tactic MITRE ATT&CK heatmap with slide-over trace inspector, sortable leaderboard).
- `report/SUMMARY.md`: GitHub- and blog-ready Markdown leaderboard and ATT&CK matrix.
- `report/charts/*.svg`: five standalone dark-theme vector charts:
  - `charts/cost-vs-accuracy-overall.svg`
  - `charts/cost-vs-accuracy-by-track.svg`
  - `charts/cost-vs-accuracy-by-tactic.svg`
  - `charts/mitre-attack-heatmap.svg`
  - `charts/grounding-and-safety.svg`

## Adding New Models

Add an entry to `models.yaml` and run `nano-bench run --new-models`:

```yaml
- id: "workers-ai/@cf/example/model-name"
  slug: "cf-example-model"
  display_name: "Example Model"
  provider: "workers-ai"   # workers-ai | google-ai-studio | anthropic | openai | openai-compat
  family: "Qwen"           # controls color grouping in charts & filters
  tier: "economy-open"
  enabled: true
  context_window: 131072
  max_tokens: 4096
  temperature: 0.2
  input_per_1m: 0.20
  output_per_1m: 0.80
  notes: "Short note on model role."
```

Set `supports_temperature: false` for reasoning models that reject a `temperature` parameter.

## Contributing MITRE ATT&CK OCSF Scenarios

New scenarios belong under `scenarios/` as JSON/YAML matching `Scenario` in `src/nano_bench/schema.py`. Every contribution must follow four rules:

1. **Always ship a pair:** Every True Positive scenario needs a matching Benign Twin sharing the same `pair_id` and `tactic_id`.
2. **Use canonical OCSF 1.10.0 fields only:** Use `metadata.log_source`, `class_uid`, `actor.user.name` (process/file/network/API), `user.name` (Authentication `3002`), `device.hostname`, `src_endpoint.ip`, `dst_endpoint.ip`, `process.name`, `process.cmd_line`, `query.hostname`. Do not use legacy UDM field names.
3. **Ground evidence IDs:** Every event must have a unique `id`, and every ID in `ground_truth.required_evidence_ids` must exist in `events`.
4. **Set SOAR guardrails explicitly:** Set `ground_truth.allow_destructive_soar: false` on all benign twins and non-containment scenarios.

Run `nano-bench validate` and `pytest` before opening a pull request.

## License

Apache-2.0. See [LICENSE](LICENSE).

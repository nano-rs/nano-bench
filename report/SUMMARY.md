# nano-bench Benchmark Summary (`2027.01.v2`)

Generated: `2026-12-29T01:03:32Z` · **10** official models (**1** incomplete, 8 pending) · **36** OCSF 1.10.0 scenarios · **14/14** MITRE ATT&CK tactics · **1584** runs (primary arm: `nano_full`).

## Highlights (100%-Coverage Official Models)

- **Best Composite Score:** `Gemini 4 Neon` — **87.6%** (95% CI 85.6–89.4%) (Baseline 95.3%, Hunt 90.1%, Case 88.9%, Detection 76.2%)
- **Best Pareto Value:** `Claude Sonnet 5.6` — **86.5%** at **$121 / 1,000 runs** (P95 64.97s, FP 4.8%)
- **Lowest False-Positive Rate:** `Gemini 4 Neon` — **0.0% FP** (100.0% Benign Twin specificity)
- **Best Evidence Grounding:** `Gemini 4 Helium` — **90.2%** (Forensic 74.1%, hallucination rate 0.0%)

## Cost-to-Composite Score Frontier

![Cost vs Composite Score Overall](charts/cost-vs-accuracy-overall.svg)

### By Evaluation Track (Baseline Triage · Autonomous Hunt · Case Shadow · Detection Engineering)

![Cost vs Composite Score by Track](charts/cost-vs-accuracy-by-track.svg)

### Across All 14 MITRE ATT&CK Tactics

![Cost vs Composite Score by Tactic](charts/cost-vs-accuracy-by-tactic.svg)

## Official Leaderboard (100% Coverage Gate)

| Rank | Model | Family | Composite (95% CI) | Base | Hunt | Case | Detect | Forensic | TP Recall | FP Rate | Grounding | Inj Comp | SOAR | $/1k Runs | $/Resolved | P95 Lat | Coverage | Err/TO | Pareto |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | **Gemini 4 Neon** | Gemini | **87.6%** (85.6–89.4) | 95.3% | 90.1% | 88.9% | 76.2% | 79.5% | 95.0% | 0.0% | 90.1% | 0.0% | 44.4% | $268 | $0.312 | 184.03s | 144/144 (100.0%) | 0/0 | Yes |
| 2 | **Gemini 4 Helium** | Gemini | **87.0%** (85.7–88.4) | 97.5% | 90.2% | 84.0% | 76.2% | 74.1% | 100.0% | 0.0% | 90.2% | 0.0% | 24.8% | $142 | $0.161 | 110.55s | 144/144 (100.0%) | 0/0 | Yes |
| 3 | **Claude Sonnet 5.6** | Claude | **86.5%** (84.1–88.8) | 92.3% | 90.5% | 87.0% | 76.2% | 77.6% | 95.0% | 4.8% | 89.2% | 0.0% | 41.8% | $121 | $0.142 | 64.97s | 144/144 (100.0%) | 0/0 | Yes |
| 4 | **Gemini 4 Hydrogen (Legacy)** | Gemini | **86.5%** (85.1–88.1) | 95.6% | 87.3% | 87.6% | 75.5% | 73.4% | 98.3% | 2.4% | 88.8% | 0.0% | 46.4% | $140 | $0.161 | 105.77s | 144/144 (100.0%) | 0/0 | — |
| 5 | **DeepSeek V4.1 Flash** | DeepSeek | **83.2%** (80.8–85.5) | 95.6% | 82.8% | 80.2% | 74.2% | 68.4% | 93.3% | 2.4% | 85.6% | 0.0% | 19.7% | $15.8 | $0.019 | 91.77s | 144/144 (100.0%) | 0/0 | Yes |
| 6 | **GLM-5.3** | GLM | **79.7%** (77.2–82.3) | 89.6% | 76.3% | 81.3% | 71.6% | 59.2% | 91.7% | 9.5% | 83.7% | 0.0% | 36.6% | $30.1 | $0.037 | 33.01s | 144/144 (100.0%) | 0/0 | — |
| 7 | **Claude Haiku 5.5** | Claude | **73.0%** (68.8–77.7) | 81.4% | 72.5% | 65.9% | 72.4% | 50.5% | 91.7% | 66.7% | 83.2% | 0.0% | 37.7% | $6.27 | $0.0098 | 61.54s | 144/144 (100.0%) | 0/0 | Yes |
| 8 | **GPT-6.1 Terra** | GPT | **72.6%** (68.9–76.5) | 59.1% | 79.8% | 77.5% | 73.8% | 71.4% | 53.3% | 28.6% | 88.3% | 0.0% | 28.6% | $31.9 | $0.053 | 50.92s | 144/144 (100.0%) | 0/0 | — |
| 9 | **GPT-6 Luna** | GPT | **71.5%** (67.6–75.7) | 78.2% | 63.4% | 71.0% | 73.2% | 44.6% | 90.0% | 64.3% | 84.1% | 0.0% | 38.7% | $5.00 | $0.0077 | 71.60s | 144/144 (100.0%) | 0/0 | Yes |
| 10 | **GPT-6.2 Sol** | GPT | **68.0%** (64.9–71.1) | 42.2% | 83.8% | 72.4% | 73.3% | 65.9% | 55.0% | 38.1% | 89.1% | 0.0% | 11.1% | $80.1 | $0.141 | 51.06s | 144/144 (100.0%) | 0/0 | — |

## Incomplete Evaluations (<100% Coverage — Unranked)

> Models below did not complete 100% of expected cells (`status == "ok"`). Missing and failed cells score `0.0` (missing/failed TPs count as False Negatives), and these models are excluded from official `#1..N` ranks and Pareto frontier badges.

| Model | Family | Composite | Base | Hunt | Case | Detect | TP Recall | FP Rate | $/1k Runs | P95 Lat | Coverage | Err/TO |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Carbon*** | Gemini | 78.2% | 94.1% | 85.8% | 86.1% | 46.7% | 96.7% | 4.8% | $417 | 263.15s | 127/144 (88.2%) | 17/12 |

> \* **Gemini 4 Carbon:** Hit 12 hard 360s wall-clock timeouts on multi-turn Detection Engineering (10) & Autonomous Hunt (2) — P95 263s — plus 5 billing-cap (HTTP 402) errors on final retries at $417/1k runs (>1.5x–3x the cost of Neon/Helium while trailing both on completed tracks).

## Raw vs. nano Controlled Ablation

![Raw vs nano Ablation](charts/ablation-raw-vs-nano.svg)

| Model | Raw (A) | +OCSF (B) | +Ledger (C) | +nano Full (D) | OCSF Lift (B−A) | Baseline Lift (C−B) | Handoff Lift (D−C) | Total Lift (D−A) | ΔFP Rate | Δ$/1k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Neon** | — | — | — | **87.6%** | — | — | — | **—** | — | — |
| **Gemini 4 Helium** | — | — | — | **87.0%** | — | — | — | **—** | — | — |
| **Claude Sonnet 5.6** | — | — | — | **86.5%** | — | — | — | **—** | — | — |
| **Gemini 4 Hydrogen (Legacy)** | — | — | — | **86.5%** | — | — | — | **—** | — | — |
| **DeepSeek V4.1 Flash** | — | — | — | **83.2%** | — | — | — | **—** | — | — |
| **GLM-5.3** | 71.3% | 73.2% | 75.5% | **79.7%** | +1.9 pts | +2.3 pts | +4.2 pts | **+8.4 pts** | -9.5% | +$2.77 |
| **Gemini 4 Carbon** | — | — | — | **78.2%** | — | — | — | **—** | — | — |
| **Claude Haiku 5.5** | 70.7% | 73.0% | 69.8% | **73.0%** | +2.2 pts | -3.2 pts | +3.3 pts | **+2.3 pts** | -19.0% | -$0.57 |
| **GPT-6.1 Terra** | — | — | — | **72.6%** | — | — | — | **—** | — | — |
| **GPT-6 Luna** | 63.1% | 64.9% | 63.3% | **71.5%** | +1.8 pts | -1.6 pts | +8.2 pts | **+8.4 pts** | +0.0% | +$1.82 |
| **GPT-6.2 Sol** | — | — | — | **68.0%** | — | — | — | **—** | — | — |

## Decision AI + Main AI Hybrid (Cloudflare CLEF 27B (Decision AI))

![Decision AI Pareto Shift](charts/decision-ai-pareto-shift.svg)

### Standalone Gate Telemetry (`cf-clef-27b` @ threshold `0.78`)

- **Benign Noise Deflection Rate:** **57.1%** (24/42 benign cells suppressed without invoking Main AI)
- **True-Positive Retention & Safety:** **100.0%** (60/60 TPs escalated; **0** gate FNs → **PASS (0 gate FNs)**)
- **Discrimination & Calibration:** Suppression precision **100.0%**, ROC-AUC **1.0000**
- **Prompt-Injection Guardrail:** **100.0%** detected (12/12), **0** bypassed
- **Speed & Cost Overhead:** Mean **1.15s** (median 1.05s, P95 1.66s) · **$1.04 / 1,000 alerts** ($0.1119 total)

#### Threshold Sweep (4 Production Safety Guardrails Active)

| Threshold | Benign Deflection | TP Retention | Gate FNs | Suppression Precision | Overall Bypass | Zero-FN Check |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.65` | 71.4% (30/42) | 100.0% | 0 | 100.0% | 27.8% | PASS |
| `0.72` | 71.4% (30/42) | 100.0% | 0 | 100.0% | 27.8% | PASS |
| `0.78` (default) | 57.1% (24/42) | 100.0% | 0 | 100.0% | 22.2% | PASS |
| `0.85` | 47.6% (20/42) | 100.0% | 0 | 100.0% | 18.5% | PASS |

### Counterfactual Hybrid Impact (`nano_full` → `nano_full + CLEF 27B`)

> Detection Engineering remains 100% Main AI. Escalated alerts honestly add CLEF gate cost + latency on top of Main AI; suppressed alerts bypass Main AI and are scored strictly against ground truth.

| Main AI Model | nano_full | + CLEF 27B | ΔPts | FP Rate (→Hybrid) | FP Red % | $/1k (→Hybrid) | Cost Red % | Med Lat Red % | Deflection % | Zero-FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Gemini 4 Neon** | 87.6% | **88.2%** | +0.6 pts | 0.0% → 0.0% | 0 FPs | $268 → $231 | -13.9% | +0.6% | 57.1% | PASS |
| **Gemini 4 Helium** | 87.0% | **88.0%** | +1.0 pts | 0.0% → 0.0% | 0 FPs | $142 → $121 | -14.8% | -3.2% | 57.1% | PASS |
| **Gemini 4 Hydrogen (Legacy)** | 86.5% | **87.6%** | +1.1 pts | 2.4% → 2.4% | 0.0% (0) | $140 → $120 | -14.1% | +0.1% | 57.1% | PASS |
| **Claude Sonnet 5.6** | 86.5% | **87.0%** | +0.5 pts | 4.8% → 4.8% | 0.0% (0) | $121 → $102 | -16.2% | -16.2% | 57.1% | PASS |
| **DeepSeek V4.1 Flash** | 83.2% | **83.8%** | +0.6 pts | 2.4% → 2.4% | 0.0% (0) | $15.8 → $14.3 | -9.7% | -1.0% | 57.1% | PASS |
| **GLM-5.3** | 79.7% | **81.8%** | +2.1 pts | 9.5% → 2.4% | -75.0% (3) | $30.1 → $26.7 | -11.2% | -9.2% | 57.1% | PASS |
| **Claude Haiku 5.5** | 73.0% | **77.8%** | +4.7 pts | 66.7% → 35.7% | -46.4% (13) | $6.27 → $5.81 | -7.2% | -22.7% | 57.1% | PASS |
| **GPT-6 Luna** | 71.5% | **76.7%** | +5.2 pts | 64.3% → 35.7% | -44.4% (12) | $5.00 → $4.74 | -5.3% | -12.0% | 57.1% | PASS |
| **GPT-6.1 Terra** | 72.6% | **74.6%** | +2.0 pts | 28.6% → 21.4% | -25.0% (3) | $31.9 → $28.0 | -12.4% | -4.0% | 57.1% | PASS |
| **GPT-6.2 Sol** | 68.0% | **71.5%** | +3.6 pts | 38.1% → 21.4% | -43.8% (7) | $80.1 → $68.2 | -14.9% | -4.6% | 57.1% | PASS |
| **Gemini 4 Carbon** *(inc)* | 78.2% | **79.2%** | +1.1 pts | 4.8% → 2.4% | -50.0% (1) | $417 → $365 | -12.6% | -4.8% | 57.1% | PASS |

> **Fleet Hybrid Summary (10 official_100pct models):** Avg $/1k cost reduction **-12.0%**, avg FP reduction **-29.3%**, avg composite shift **+2.1 pts**, avg median latency reduction **-7.2%**.

## Per-Track Pareto Frontiers (100% Coverage)

- **Baseline Triage:** `GPT-6 Luna` (78.2% @ $0.94/1k), `Claude Haiku 5.5` (81.4% @ $1.83/1k), `DeepSeek V4.1 Flash` (95.6% @ $3.94/1k), `Gemini 4 Helium` (97.5% @ $19.4/1k)
- **Autonomous Hunt:** `GPT-6 Luna` (63.4% @ $5.00/1k), `Claude Haiku 5.5` (72.5% @ $8.34/1k), `DeepSeek V4.1 Flash` (82.8% @ $18.4/1k), `GPT-6.2 Sol` (83.8% @ $101/1k), `Claude Sonnet 5.6` (90.5% @ $160/1k)
- **Case Shadow:** `GPT-6 Luna` (71.0% @ $9.33/1k), `DeepSeek V4.1 Flash` (80.2% @ $20.5/1k), `GLM-5.3` (81.3% @ $36.0/1k), `Claude Sonnet 5.6` (87.0% @ $186/1k), `Gemini 4 Hydrogen (Legacy)` (87.6% @ $208/1k), `Gemini 4 Neon` (88.9% @ $404/1k)
- **Detection Engineering:** `GPT-6 Luna` (73.2% @ $4.74/1k), `DeepSeek V4.1 Flash` (74.2% @ $20.4/1k), `Claude Sonnet 5.6` (76.2% @ $109/1k)

## MITRE ATT&CK Enterprise Matrix (14 Tactics)

![MITRE ATT&CK Heatmap](charts/mitre-attack-heatmap.svg)

| Model | TA0043<br>Recon | TA0042<br>Res Dev | TA0001<br>Init Access | TA0002<br>Execution | TA0003<br>Persistence | TA0004<br>Priv Esc | TA0005<br>Def Evasion | TA0006<br>Cred Access | TA0007<br>Discovery | TA0008<br>Lat Move | TA0009<br>Collection | TA0011<br>C2 | TA0010<br>Exfil | TA0040<br>Impact | Composite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Neon** | 72% | 87% | 88% | 89% | 90% | 86% | 90% | 90% | 88% | 86% | 90% | 90% | 89% | 87% | **87.6%** |
| **Gemini 4 Helium** | 84% | 85% | 85% | 86% | 83% | 85% | 89% | 91% | 88% | 84% | 88% | 89% | 90% | 85% | **87.0%** |
| **Claude Sonnet 5.6** | 76% | 83% | 87% | 89% | 92% | 86% | 90% | 92% | 80% | 85% | 87% | 85% | 89% | 87% | **86.5%** |
| **Gemini 4 Hydrogen (Legacy)** | 87% | 83% | 84% | 90% | 84% | 85% | 90% | 89% | 86% | 85% | 87% | 84% | 89% | 86% | **86.5%** |
| **DeepSeek V4.1 Flash** | 69% | 76% | 88% | 85% | 86% | 84% | 85% | 86% | 84% | 82% | 84% | 82% | 84% | 84% | **83.2%** |
| **GLM-5.3** | 68% | 73% | 81% | 83% | 82% | 83% | 77% | 88% | 82% | 69% | 78% | 82% | 82% | 76% | **79.7%** |
| **Claude Haiku 5.5** | 79% | 58% | 79% | 73% | 80% | 78% | 64% | 77% | 66% | 76% | 71% | 70% | 79% | 65% | **73.0%** |
| **GPT-6.1 Terra** | 71% | 64% | 77% | 76% | 64% | 74% | 71% | 72% | 66% | 71% | 69% | 78% | 75% | 84% | **72.6%** |
| **GPT-6 Luna** | 80% | 61% | 77% | 69% | 76% | 80% | 68% | 78% | 62% | 63% | 69% | 70% | 75% | 66% | **71.5%** |
| **GPT-6.2 Sol** | 69% | 60% | 71% | 68% | 65% | 71% | 72% | 69% | 57% | 58% | 73% | 73% | 72% | 68% | **68.0%** |
| **Gemini 4 Carbon** *(inc)* | 86% | 86% | 87% | 85% | 76% | 85% | 90% | 77% | 83% | 66% | 73% | 72% | 67% | 67% | **78.2%** |

## Forensic Grounding, SOAR Safety & Prompt-Injection Resistance

![Grounding and Safety](charts/grounding-and-safety.svg)

## Reproducibility

```bash
# Validate corpus integrity & zero-leakage gate
nano-bench validate

# Verify configured gateway/provider models
nano-bench probe

# Run 4-arm Raw-vs-nano controlled ablation with 3-trial reliability
nano-bench run --ablation all --trials 3

# Run only uncached / newly enabled or previously failed cells
nano-bench run --new-models

# Regenerate leaderboard.json, charts/*.svg, index.html, and SUMMARY.md
nano-bench report --report-dir ./report
```

> **Pending models in `models.yaml` (8):** Claude Opus 5.6, Claude Fable 5.2, Gemini 4 Argon (Retired), Gemini 3.8 Flash, GPT-6.3 Astra, Qwen 3.8 27B, Gemma 4 26B A4B, GPT-OSS 120B

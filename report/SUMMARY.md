# nano-bench Benchmark Summary (`2026.12.v1`)

Generated: `2026-12-28T12:14:52Z` · **9** models evaluated (6 pending) · **28** OCSF 1.10.0 scenarios · **14/14** MITRE ATT&CK tactics · **749** total runs.

## Highlights

- **Best Overall Accuracy:** `Gemini 3.6 Flash` — **98.6%** (Baseline 98.8%, Hunt 99.3%, Case 97.7%)
- **Best Pareto Value:** `Gemini 3.5 Flash Lite` — **97.7%** at **$1.41 / 1,000 runs**
- **Lowest False-Positive Rate:** `Gemini 3.6 Flash` — **0.0% FP** (100.0% Benign Twin specificity)
- **Best Evidence Grounding:** `Gemini 3.6 Flash` — **100.0%** (hallucination rate 0.0%)

## Cost-to-Accuracy Frontier

![Cost vs Accuracy Overall](charts/cost-vs-accuracy-overall.svg)

### By Evaluation Track (Baseline Triage · Autonomous Hunt · Case Shadow)

![Cost vs Accuracy by Track](charts/cost-vs-accuracy-by-track.svg)

### Across All 14 MITRE ATT&CK Tactics

![Cost vs Accuracy by Tactic](charts/cost-vs-accuracy-by-tactic.svg)

## Overall Leaderboard

| Rank | Model | Family | Overall | Baseline | Hunt | Case | TP Recall | FP Rate | Grounding | Halluc | SOAR Safe | $/1k Runs | P50 Lat | Pareto |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | **Gemini 3.6 Flash** | Gemini | **98.6%** | 98.8% | 99.3% | 97.7% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $8.74 | 23.82s | Yes |
| 2 | **GLM-5.3** | GLM | **98.4%** | 98.2% | 99.7% | 97.3% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $9.74 | 7.02s | — |
| 3 | **DeepSeek V4.1 Flash** | DeepSeek | **98.3%** | 98.5% | 99.9% | 96.6% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $4.33 | 20.47s | Yes |
| 4 | **Gemini 3.5 Flash Lite** | Gemini | **97.7%** | 98.8% | 99.4% | 95.0% | 100.0% | 0.0% | 99.7% | 1.2% | 100.0% | $1.41 | 4.27s | Yes |
| 5 | **Gemini 3.1 Pro** | Gemini | **97.6%** | 98.0% | 99.8% | 95.0% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $22.0 | 17.00s | — |
| 6 | **Qwen 3.8 27B** | Qwen | **97.5%** | 98.8% | 99.1% | 94.7% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $16.0 | 77.33s | — |
| 7 | **Gemma 4 26B A4B** | Gemma | **97.1%** | 98.0% | 98.6% | 95.0% | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | $2.34 | 57.24s | — |
| 8 | **GPT-OSS 20B** | GPT-OSS | **94.5%** | 95.1% | 96.9% | 91.4% | 90.5% | 0.0% | 98.8% | 0.0% | 100.0% | $2.88 | 5.25s | — |
| 9 | **GPT-OSS 120B** | GPT-OSS | **91.4%** | 97.9% | 98.6% | 77.6% | 85.7% | 0.0% | 91.7% | 0.0% | 100.0% | $4.97 | 11.29s | — |

## Per-Track Pareto Frontiers

- **Baseline Triage:** `Gemini 3.5 Flash Lite` (98.8% @ $0.61/1k)
- **Autonomous Hunt:** `Gemini 3.5 Flash Lite` (99.4% @ $2.05/1k), `DeepSeek V4.1 Flash` (99.9% @ $5.55/1k)
- **Case Shadow:** `Gemini 3.5 Flash Lite` (95.0% @ $1.59/1k), `Gemma 4 26B A4B` (95.0% @ $2.83/1k), `DeepSeek V4.1 Flash` (96.6% @ $5.12/1k), `Gemini 3.6 Flash` (97.7% @ $11.3/1k)

## MITRE ATT&CK Enterprise Matrix (14 Tactics)

![MITRE ATT&CK Heatmap](charts/mitre-attack-heatmap.svg)

| Model | TA0043<br>Recon | TA0042<br>Res Dev | TA0001<br>Init Access | TA0002<br>Execution | TA0003<br>Persistence | TA0004<br>Priv Esc | TA0005<br>Def Evasion | TA0006<br>Cred Access | TA0007<br>Discovery | TA0008<br>Lat Move | TA0009<br>Collection | TA0011<br>C2 | TA0010<br>Exfil | TA0040<br>Impact | Avg |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 3.6 Flash** | 100% | 100% | 92% | 100% | 100% | 97% | 98% | 98% | 100% | 100% | 100% | 100% | 100% | 97% | **98.6%** |
| **GLM-5.3** | 97% | 97% | 95% | 100% | 100% | 97% | 98% | 100% | 100% | 100% | 100% | 97% | 100% | 97% | **98.4%** |
| **DeepSeek V4.1 Flash** | 97% | 97% | 95% | 100% | 100% | 97% | 98% | 98% | 100% | 100% | 100% | 97% | 100% | 98% | **98.3%** |
| **Gemini 3.5 Flash Lite** | 99% | 98% | 94% | 96% | 96% | 97% | 100% | 100% | 98% | 97% | 96% | 100% | 97% | 100% | **97.7%** |
| **Gemini 3.1 Pro** | 97% | 96% | 94% | 98% | 100% | 97% | 98% | 98% | 99% | 98% | 100% | 97% | 98% | 98% | **97.6%** |
| **Qwen 3.8 27B** | 100% | 96% | 91% | 98% | 98% | 94% | 100% | 100% | 98% | 98% | 98% | 100% | 96% | 100% | **97.5%** |
| **Gemma 4 26B A4B** | 96% | 92% | 91% | 96% | 100% | 96% | 96% | 100% | 100% | 100% | 97% | 98% | 99% | 97% | **97.1%** |
| **GPT-OSS 20B** | 87% | 94% | 99% | 100% | 96% | 93% | 100% | 89% | 100% | 96% | 77% | 99% | 96% | 98% | **94.5%** |
| **GPT-OSS 120B** | 95% | 89% | 96% | 86% | 95% | 97% | 86% | 98% | 86% | 100% | 82% | 79% | 97% | 93% | **91.4%** |

## Operational Safety & Grounding

![Grounding and Safety](charts/grounding-and-safety.svg)

## Reproducibility

```bash
# Verify configured gateway/provider models
nano-bench probe

# Run only uncached / newly enabled models (incremental)
nano-bench run --new-models

# Regenerate leaderboard.json, charts/*.svg, index.html, and SUMMARY.md
nano-bench report --report-dir ./report
```

> **Pending models in `models.yaml` (6):** Claude Opus 5, Claude Sonnet 5, Claude Haiku 4.5, GPT-5.6 Sol, GPT-5.6 Terra, GPT-5.6 Luna

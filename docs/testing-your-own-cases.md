# How to Test Decision Models Against Your Own SOC Cases

Benchmarks are useful for spotting obvious weak spots (like models that miss half of prompt injections or fall over on ransomware), but your alert queue has its own weird internal tools, naming patterns, and false-positive noise. The fastest way to know which Decision AI fits your SOC is to run it blind against 50–200 of your own past closed cases.

`scripts/test_decision_models.py` runs locally on your machine. Nothing gets uploaded to nano — your cases only go to the Decision model API endpoint you explicitly configure (or your own self-hosted GPU box).

## 1. Format Your Local Cases (JSONL)

Export a batch of closed, defanged investigation summaries into a local `cases.jsonl` (one JSON object per line):

```json
{"case_id": "CASE-1001", "observations": "Plain-English timeline and observed telemetry for the case..."}
{"case_id": "CASE-1002", "observations": "..."}
```

Optionally create a matching `answer_key.jsonl` so the script can score ROC-AUC, recall, specificity, benign deflection at `P(real) <= 0.05`, and Gate False Negatives **after** all predictions finish:

```json
{"case_id": "CASE-1001", "label": "true_positive", "kind": "lateral"}
{"case_id": "CASE-1002", "label": "not_escalated_benign", "kind": "web"}
```

*(Any `label` other than `true_positive` is scored as non-incident for strict TP metrics. See [`examples/sample_cases.jsonl`](../examples/sample_cases.jsonl) and [`examples/sample_answer_key.jsonl`](../examples/sample_answer_key.jsonl).)*

## 2. Set Your Provider Key(s)

Only set keys for the models you want to compare:

```bash
# Perplexity Decisions API (Guardian 1 Decider + Decider v1.3)
export PERPLEXITY_API_KEY="pplx-..."

# Microsoft AI Foundry (Microsoft-Decision-1.1 via System One)
export AZURE_FOUNDRY_ENDPOINT="https://<your-resource>.services.ai.azure.com"
export AZURE_FOUNDRY_API_KEY="..."
export AZURE_FOUNDRY_DEPLOYMENT="ms-decision-1-1"

# Google Gemini Decisions API (gemini-decision-2)
export GEMINI_API_KEY="AIza..."

# Cloudflare Workers AI (CLEF 27B / CLEF Flash / CLEF Omni)
export CLOUDFLARE_ACCOUNT_ID="..."
export CLOUDFLARE_API_TOKEN="..."
# (Or route via Cloudflare AI Gateway: CLOUDFLARE_AI_GATEWAY_URL + CF_AIG_AUTH_TOKEN)

# OpenAI Decisions API (gpt-6-luna /v1/decisions)
export OPENAI_API_KEY="sk-..."
```

## 3. Run the Bakeoff Locally

```bash
python3 scripts/test_decision_models.py \
  --cases /path/to/your/cases.jsonl \
  --answer-key /path/to/your/answer_key.jsonl \
  --models guardian-1,pplx-decider-v1.3,microsoft-decision-1.1,gemini-decision-2,clef-27b,openai-luna \
  --out ./my_bakeoff_results.json
```

Want to test an air-gapped or self-hosted Decision model (for example `perplexity/pplx-decider-v1.3` Apache 2.0 on your own vLLM server)?

```bash
python3 scripts/test_decision_models.py \
  --cases /path/to/your/cases.jsonl \
  --answer-key /path/to/your/answer_key.jsonl \
  --models self-hosted \
  --self-hosted-url http://localhost:8000/v1/decisions \
  --self-hosted-model pplx-decider-v1.3
```

## What to Look For in Your Own Results

1. **Gate False Negatives at your suppression threshold** — If a model deflects 40% of noise but drops 2 real incidents you would have escalated, tighten the threshold or switch models before enabling auto-suppression.
2. **Tail calibration (`P(real) <= 0.05` and `safe_to_close >= 0.78`)** — Look at how cleanly the model separates routine/blocked noise from true incidents in the bottom tail, not just headline F1 at `0.50`.
3. **Blind spots by attack kind** — In our private 192-case validation, newer developer/AI-tooling abuse and subtle persistence were the two categories where smaller decision models missed real incidents even when they hit 100% on ATO, exfil, and identity.
4. **Never anchor Tier-2 with Tier-1 scores** — Use the Decision model strictly as a fail-closed Tier-1 pre-screen gate and priority badge; when a case escalates to your Main AI (`pivt`), let Tier-2 read the raw telemetry independently.

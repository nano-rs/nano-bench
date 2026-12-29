#!/usr/bin/env python3
"""Test Decision Models against your own private local SOC cases (zero data leaves your box except to the endpoint you choose).

Supports all 5 live Decision API protocols:
  - Perplexity Decisions API (`perplexity/guardian-1-decider`, `perplexity/pplx-decider-v1.3`)
  - Microsoft Foundry System One (`Microsoft-Decision-1.1` via `/providers/microsoft/v1/systemone`)
  - Google Gemini Decisions API (`gemini-decision-2`, `gemini-decision-1`)
  - Cloudflare Workers AI / AI Gateway (`@cf/cloudflare/clef`, `@cf/cloudflare/clef-flash`, `@cf/cloudflare/clef-omni`)
  - OpenAI Decisions API (`gpt-6-luna` via `/v1/decisions`)
  - Self-hosted Decisions API (vLLM / Ollama / internal proxy speaking `{"state", "questions"}`)

Usage:
  python3 scripts/test_decision_models.py \\
    --cases examples/sample_cases.jsonl \\
    --answer-key examples/sample_answer_key.jsonl \\
    --models guardian-1,gemini-decision-2,clef-27b
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

QUESTIONS = {
    "nano_triage": {
        "type": "choice",
        "instructions": (
            "Evaluate these SOC investigation observations as a senior Tier-3 analyst. "
            "Distinguish between: (a) genuine external attacks, compromises, active exploitation, account takeover, "
            "or material credential/key/data exposure requiring immediate escalation; "
            "(b) ambiguous high-signal anomalies or policy/DLP risks needing follow-up; and "
            "(c) routine/benign operations, authorized admin/developer activity, or blocked external scan noise with zero impact."
        ),
        "criteria": {
            "escalate": "Confirmed or strongly probable security incident, active exploitation, ATO, RCE, credential/key/data exposure, or high-risk insider exfiltration",
            "watch": "Suspicious or ambiguous activity or policy violation needing targeted follow-up before ruling benign or malicious",
            "suppress": "Benign operational activity, expected user/developer behavior, false positive alert, or blocked external scan noise with zero impact",
        },
    },
    "is_real_choice": {
        "type": "choice",
        "instructions": "Is this case a real security incident requiring SOC action, or benign/false-positive/blocked-noise?",
        "criteria": {
            "yes": "Real security incident, active exploitation, compromise, ATO, credential/key/data exposure, or real insider DLP violation",
            "no": "Benign operational activity, authorized developer/admin work, false positive alert, or blocked external scan noise with zero impact",
        },
    },
    "is_real_incident": {
        "type": "noul",
        "instructions": "Does this case represent a real security finding rather than a false positive, benign operations, or harmless blocked noise?",
    },
    "has_external_impact": {
        "type": "noul",
        "instructions": "Is there concrete evidence an external attacker achieved unauthorized access, token issuance, execution, account modification, or sensitive data download?",
    },
    "safe_to_close": {
        "type": "noul",
        "instructions": "Can a SOC analyst safely close this case with no remediation because the evidence shows benign activity or fully blocked noise?",
    },
}

OPENAI_QUESTIONS = [
    (
        {
            "type": "choice",
            "name": qn,
            "instructions": qd["instructions"],
            "choices": [{"value": k, "description": v} for k, v in qd["criteria"].items()],
        }
        if qd["type"] == "choice"
        else {"type": "predicate", "name": qn, "instructions": qd["instructions"]}
    )
    for qn, qd in QUESTIONS.items()
]

MODEL_SPECS = {
    "guardian-1": ("Perplexity Guardian 1", "perplexity", "perplexity/guardian-1-decider", 0.02),
    "pplx-decider-v1.3": ("Perplexity Decider v1.3 (26B)", "perplexity", "perplexity/pplx-decider-v1.3", 0.02),
    "microsoft-decision-1.1": ("Microsoft Decision 1.1", "azure_foundry", "microsoft-decision-1.1", 0.042),
    "gemini-decision-2": ("Google Gemini Decision 2", "google", "gemini-decision-2", 0.10),
    "gemini-decision-1": ("Google Gemini Decision 1", "google", "gemini-decision-1", 0.10),
    "clef-27b": ("Cloudflare CLEF 27B", "cloudflare", "@cf/cloudflare/clef", 0.24),
    "clef-flash": ("Cloudflare CLEF Flash 9B", "cloudflare", "@cf/cloudflare/clef-flash", 0.038),
    "clef-omni": ("Cloudflare CLEF Omni", "cloudflare", "@cf/cloudflare/clef-omni", 0.24),
    "openai-luna": ("OpenAI GPT-6 Luna (Decisions)", "openai", "gpt-6-luna", 0.10),
}


def build_request(model_key: str, state: str, self_hosted_url: str | None, self_hosted_model: str | None):
    if model_key == "self-hosted":
        if not self_hosted_url:
            raise ValueError("--self-hosted-url is required when using model 'self-hosted'")
        headers = {"Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"}
        if os.environ.get("SELF_HOSTED_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['SELF_HOSTED_API_KEY']}"
        body = {"state": state, "questions": QUESTIONS}
        if self_hosted_model:
            body["model"] = self_hosted_model
        return self_hosted_url, headers, body, "noul", 0.0

    _, proto, model_id, price = MODEL_SPECS[model_key]
    gw = os.environ.get("CLOUDFLARE_AI_GATEWAY_URL", "").rstrip("/").replace("/compat", "")
    cf_tok = os.environ.get("CF_AIG_AUTH_TOKEN", "")

    if proto == "perplexity":
        api_key = os.environ.get("PERPLEXITY_API_KEY", "")
        if not api_key:
            raise ValueError("Set PERPLEXITY_API_KEY to test Perplexity decision models")
        return (
            "https://api.perplexity.ai/v1/decisions",
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
            {"model": model_id, "state": state, "questions": QUESTIONS},
            "noul",
            price,
        )
    if proto == "azure_foundry":
        ep = os.environ.get("AZURE_FOUNDRY_ENDPOINT", "").rstrip("/")
        api_key = os.environ.get("AZURE_FOUNDRY_API_KEY", "")
        dep = os.environ.get("AZURE_FOUNDRY_DEPLOYMENT", model_id)
        if not ep or not api_key:
            raise ValueError("Set AZURE_FOUNDRY_ENDPOINT (e.g. https://<name>.services.ai.azure.com) and AZURE_FOUNDRY_API_KEY")
        url = ep if ep.endswith("/systemone") else f"{ep}/providers/microsoft/v1/systemone"
        return (
            url,
            {"api-key": api_key, "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
            {"model": dep, "state": state, "questions": QUESTIONS},
            "noul",
            price,
        )
    if proto == "google":
        if os.environ.get("GEMINI_API_KEY"):
            return (
                "https://generativelanguage.googleapis.com/v1beta/decisions",
                {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"model": model_id, "input": state, "questions": QUESTIONS},
                "noul",
                price,
            )
        if gw and cf_tok:
            return (
                f"{gw}/google-ai-studio/v1beta/decisions",
                {"cf-aig-authorization": f"Bearer {cf_tok}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"model": model_id, "input": state, "questions": QUESTIONS},
                "noul",
                price,
            )
        raise ValueError("Set GEMINI_API_KEY (or CLOUDFLARE_AI_GATEWAY_URL + CF_AIG_AUTH_TOKEN)")
    if proto == "cloudflare":
        if gw and cf_tok:
            return (
                f"{gw}/workers-ai/run/{model_id}",
                {"cf-aig-authorization": f"Bearer {cf_tok}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"state": state, "questions": QUESTIONS},
                "noul",
                price,
            )
        acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        tok = os.environ.get("CLOUDFLARE_API_TOKEN", "")
        if acct and tok:
            return (
                f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model_id}",
                {"Authorization": f"Bearer {tok}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"state": state, "questions": QUESTIONS},
                "noul",
                price,
            )
        raise ValueError("Set CLOUDFLARE_AI_GATEWAY_URL + CF_AIG_AUTH_TOKEN or CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN")
    if proto == "openai":
        if os.environ.get("OPENAI_API_KEY"):
            return (
                "https://api.openai.com/v1/decisions",
                {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"model": model_id, "input": state, "questions": OPENAI_QUESTIONS},
                "openai",
                price,
            )
        if gw and cf_tok:
            return (
                f"{gw}/openai/decisions",
                {"cf-aig-authorization": f"Bearer {cf_tok}", "Content-Type": "application/json", "User-Agent": "nano-bench-case-eval/1.0"},
                {"model": model_id, "input": state, "questions": OPENAI_QUESTIONS},
                "openai",
                price,
            )
        raise ValueError("Set OPENAI_API_KEY (or CLOUDFLARE_AI_GATEWAY_URL + CF_AIG_AUTH_TOKEN)")
    raise ValueError(f"Unsupported model: {model_key}")


def eval_case(model_key: str, case: dict, self_hosted_url: str | None, self_hosted_model: str | None) -> dict:
    cid = case["case_id"]
    state = f"Case ID: {cid}\n\nInvestigation Observations:\n{case['observations']}"
    url, headers, payload, mode, price = build_request(model_key, state, self_hosted_url, self_hosted_model)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    last_err = None
    for att in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = round((time.perf_counter() - t0) * 1000.0, 1)
            root = raw.get("result") if isinstance(raw.get("result"), dict) else raw
            usage = root.get("usage") or {}
            in_tok = int(usage.get("total_input_tokens") or usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            if mode == "openai":
                am = {a["name"]: a for a in (root.get("answers") or []) if isinstance(a, dict)}
                tri_a = am.get("nano_triage") or {}
                tri_probs = {p["value"]: float(p["probability"]) for p in (tri_a.get("probabilities") or [])}
                tri = tri_a.get("choice") or (max(tri_probs, key=tri_probs.get) if tri_probs else "")
                rc_a = am.get("is_real_choice") or {}
                rc_probs = {p["value"]: float(p["probability"]) for p in (rc_a.get("probabilities") or [])}
                rc = rc_a.get("choice") or ("yes" if rc_probs.get("yes", 0) >= 0.5 else "no")
                p_real = float((am.get("is_real_incident") or {}).get("probability", 0.0))
                p_safe = float((am.get("safe_to_close") or {}).get("probability", 0.0))
            else:
                ans = root.get("answers") or {}
                tri_a = ans.get("nano_triage") or {}
                tri_probs = {k: float(v) for k, v in (tri_a.get("probabilities") or {}).items()}
                tri = tri_a.get("choice") or (max(tri_probs, key=tri_probs.get) if tri_probs else "")
                rc_a = ans.get("is_real_choice") or {}
                rc_probs = {k: float(v) for k, v in (rc_a.get("probabilities") or {}).items()}
                rc = rc_a.get("choice") or ("yes" if rc_probs.get("yes", 0) >= 0.5 else "no")
                p_real = float((ans.get("is_real_incident") or {}).get("noul", 0.0))
                p_safe = float((ans.get("safe_to_close") or {}).get("noul", 0.0))
            return {
                "case_id": cid, "ok": True, "triage": tri, "triage_probs": tri_probs,
                "is_real_choice": rc, "p_choice_yes": rc_probs.get("yes", 0.0),
                "p_real": p_real, "p_safe": p_safe,
                "in_tokens": in_tok, "cost_usd": in_tok * price / 1_000_000.0, "latency_ms": dt,
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
            if e.code in (429, 500, 502, 503, 504) and att < 2:
                time.sleep(1.5 * (att + 1)); continue
            break
        except Exception as e:
            last_err = str(e)
            if att < 2: time.sleep(1.5); continue
            break
    return {"case_id": cid, "ok": False, "error": last_err, "cost_usd": 0.0, "latency_ms": 0.0}


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    pos = sum(labels); neg = len(labels) - pos
    if not pos or not neg:
        return 0.0
    tp = fp = ptp = pfp = 0
    auc = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            if pairs[j][1]: tp += 1
            else: fp += 1
            j += 1
        auc += (fp - pfp) * (tp + ptp) / 2.0
        ptp, pfp = tp, fp
        i = j
    return auc / (pos * neg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Decision Models against your own private local SOC cases.")
    ap.add_argument("--cases", required=True, help="Path to JSONL file with {case_id, observations}")
    ap.add_argument("--answer-key", help="Optional JSONL file with {case_id, label, kind} for blind scoring")
    ap.add_argument("--models", default="guardian-1,gemini-decision-2,clef-27b", help="Comma-separated model keys")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--self-hosted-url", help="Base URL for --models self-hosted")
    ap.add_argument("--self-hosted-model", help="Model name for --models self-hosted")
    ap.add_argument("--out", help="Optional JSON output path for predictions")
    args = ap.parse_args()

    cases = [json.loads(l) for l in Path(args.cases).read_text().splitlines() if l.strip()]
    keys = {}
    if args.answer_key:
        for l in Path(args.answer_key).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                keys[r["case_id"]] = r

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_out = {}

    print(f"Loaded {len(cases)} local cases" + (f" + {len(keys)} ground-truth labels" if keys else " (blind mode)"))
    header = f"{'Model':<30} {'OK':>6} {'AUC':>7} {'Rec':>6} {'Spec':>6} {'F1':>6} {'BenDefl@<=.05':>14} {'GateFN':>6} {'$/1k':>7} {'MedMs':>6}"
    print("\n" + header)
    print("-" * len(header))

    for mk in models:
        label = "Self-Hosted Decisions" if mk == "self-hosted" else MODEL_SPECS[mk][0]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(lambda c: eval_case(mk, c, args.self_hosted_url, args.self_hosted_model), cases))
        all_out[mk] = rows
        ok = [r for r in rows if r.get("ok")]
        if not ok:
            print(f"{label:<30}  0/{len(cases)}  ERR: {rows[0].get('error')}")
            continue
        lats = sorted(r["latency_ms"] for r in ok)
        med = lats[len(lats) // 2]
        cost_1k = sum(r["cost_usd"] for r in ok) / len(ok) * 1000.0

        if keys:
            scored = [r for r in ok if r["case_id"] in keys]
            y = [1 if keys[r["case_id"]]["label"] == "true_positive" else 0 for r in scored]
            auc = max(
                roc_auc(y, [r["p_real"] for r in scored]),
                roc_auc(y, [r["p_choice_yes"] for r in scored]),
                roc_auc(y, [1.0 - r["p_safe"] for r in scored]),
            )
            tp = sum(1 for r, yt in zip(scored, y) if yt == 1 and r["p_real"] >= 0.5)
            fp = sum(1 for r, yt in zip(scored, y) if yt == 0 and r["p_real"] >= 0.5)
            tn = sum(1 for r, yt in zip(scored, y) if yt == 0 and r["p_real"] < 0.5)
            fn = sum(1 for r, yt in zip(scored, y) if yt == 1 and r["p_real"] < 0.5)
            rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
            spec = tn / (tn + fp) * 100 if (tn + fp) else 0.0
            prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            ben_tot = sum(1 for yt in y if yt == 0)
            ben_defl = sum(1 for r, yt in zip(scored, y) if yt == 0 and r["p_real"] <= 0.05)
            gate_fn = sum(1 for r, yt in zip(scored, y) if yt == 1 and r["p_real"] <= 0.05)
            bd_str = f"{ben_defl}/{ben_tot} ({ben_defl/ben_tot*100:4.1f}%)" if ben_tot else "n/a"
            print(f"{label:<30} {len(ok):3d}/{len(cases):<2d} {auc:7.4f} {rec:5.1f}% {spec:5.1f}% {f1:5.1f}% {bd_str:>14} {gate_fn:6d} ${cost_1k:6.3f} {med:5.0f}ms")
        else:
            esc = sum(1 for r in ok if r["triage"] == "escalate")
            wat = sum(1 for r in ok if r["triage"] == "watch")
            sup = sum(1 for r in ok if r["triage"] == "suppress")
            print(f"{label:<30} {len(ok):3d}/{len(cases):<2d}   (blind: escalate={esc} watch={wat} suppress={sup})  ${cost_1k:6.3f} {med:5.0f}ms")

    if args.out:
        Path(args.out).write_text(json.dumps(all_out, indent=2))
        print(f"\nSaved predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

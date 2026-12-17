"""Expanded cross-model judge validation using deepseek-v4.1-flash (thinking=True) with Cohen's kappa."""
import json, math, os, random, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from . import llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

def cohens_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in pairs) / n
    pa1 = sum(a for a, _ in pairs) / n
    pb1 = sum(b for _, b in pairs) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe + 1e-12)

def validate_locomo(n=200, seed=42):
    lf = json.load(open(os.path.join(RES, "locomo_full.json")))
    v2 = json.load(open(os.path.join(RES, "locomo_full_v2.json")))
    merged = {**lf, **v2}
    methods = [m for m in ["fullctx", "rag", "rag_k45", "mem0", "amem", "hipporag_prov", "tav4_s", "tav3_l_notemp"] if m in merged]
    pool = []
    for m in methods:
        for qid, x in merged[m].items():
            if "error" not in x:
                pool.append((m, qid, x))
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))

    def rejudge(item):
        m, qid, x = item
        ds = llm.chat([{"role": "user", "content": f"""You are an impartial evaluator. Does PREDICTED correctly answer QUESTION, matching GOLD?
Accept paraphrases and equivalent date formats. Non-contradicting extra detail is OK.
If GOLD says information is insufficient/not mentioned, PREDICTED is correct only if it declines to answer or gives GOLD's definitive value (e.g. 0/none).
QUESTION: {x['question']}
GOLD: {x['gold']}
PREDICTED: {x['pred']}
Output ONLY JSON: {{"correct": true}} or {{"correct": false}}."""}],
                      role="judge_ds", max_tokens=1024, category="judge_validate_v2")
        d = llm.parse_json(ds)
        ds_c = bool(d.get("correct")) if isinstance(d, dict) and "correct" in d else None
        return m, bool(x["correct"]), ds_c

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(rejudge, sample))
    valid = [(m, a, b) for m, a, b in res if b is not None]
    pairs = [(a, b) for _, a, b in valid]
    agree = sum(a == b for a, b in pairs)
    q_only = sum(a and not b for a, b in pairs)
    ds_only = sum(b and not a for a, b in pairs)
    by_m = {}
    for m in methods:
        sub = [(a, b) for mm, a, b in valid if mm == m]
        if sub:
            by_m[m] = {"n": len(sub), "agree": sum(a == b for a, b in sub),
                       "agreement": round(sum(a == b for a, b in sub) / len(sub), 4)}
    return {
        "n_sampled": len(sample), "valid": len(valid),
        "agree": agree, "agreement": round(agree / max(1, len(valid)), 4),
        "cohens_kappa": round(cohens_kappa(pairs), 4),
        "qwen_pos_ds_neg": q_only, "ds_pos_qwen_neg": ds_only,
        "by_method": by_m,
    }

def validate_lme(n=100, seed=42):
    r = json.load(open(os.path.join(RES, "lme_v2lme100.json")))
    methods = [m for m in ["fullctx", "rag", "rag_k45", "mem0", "hipporag_prov", "tav4_s", "tav3_l_notemp", "tav3_l_closure"] if m in r]
    pool = []
    for m in methods:
        for qid, x in r[m].items():
            if "error" not in x:
                pool.append((m, qid, x))
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))

    def rejudge(item):
        m, qid, x = item
        qtype = x["type"]
        is_abs = bool(x.get("abstention"))
        if is_abs:
            task = ("The question presupposes information NOT present in the history. The response is CORRECT only if it "
                    "acknowledges the information is unavailable / declines to fabricate.")
        elif qtype == "single-session-preference":
            task = ("This is a preference/opinion question. GOLD describes the user's known preference. "
                    "The response is CORRECT if it is a natural, helpful reply aligning with that preference.")
        elif qtype == "temporal-reasoning":
            task = ("This requires temporal reasoning (dates, order, durations). The response is CORRECT if its temporal claim matches GOLD.")
        elif qtype == "knowledge-update":
            task = ("The user's situation changed over time. The response is CORRECT if it uses the LATEST/updated value matching GOLD.")
        elif qtype == "multi-session":
            task = ("This requires aggregating across sessions. The response is CORRECT if it captures the gold aggregation.")
        else:
            task = ("The response is CORRECT if it contains or entails the GOLD fact.")
        prompt = f"""You are an impartial evaluator of a personal assistant's reply.
{task}
USER MESSAGE: {x['question']}
GOLD (reference): {x['gold']}
ASSISTANT REPLY: {x['pred']}
Output ONLY JSON: {{"correct": true}} or {{"correct": false}}."""
        ds = llm.chat([{"role": "user", "content": prompt}], role="judge_ds", max_tokens=1024, category="judge_validate_lme")
        d = llm.parse_json(ds)
        ds_c = bool(d.get("correct")) if isinstance(d, dict) and "correct" in d else None
        return m, bool(x["correct"]), ds_c

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(rejudge, sample))
    valid = [(m, a, b) for m, a, b in res if b is not None]
    pairs = [(a, b) for _, a, b in valid]
    agree = sum(a == b for a, b in pairs)
    return {
        "n_sampled": len(sample), "valid": len(valid),
        "agree": agree, "agreement": round(agree / max(1, len(valid)), 4),
        "cohens_kappa": round(cohens_kappa(pairs), 4),
        "qwen_pos_ds_neg": sum(a and not b for a, b in pairs),
        "ds_pos_qwen_neg": sum(b and not a for a, b in pairs),
    }

if __name__ == "__main__":
    out = {"locomo": validate_locomo(200), "lme": validate_lme(100)}
    json.dump(out, open(os.path.join(RES, "judge_validation_v2.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))

"""Evaluate Retrieval Evidence Recall (Session & Turn) independent of Answer LLM."""
import json, os, re
from collections import defaultdict
from . import data, runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

def build_dia_map():
    raw = json.load(open(os.path.join(ROOT, "data", "locomo10.json")))
    dia_map = {}
    for c in raw:
        sid_conv = c["sample_id"]
        conv = c["conversation"]
        for k, v in conv.items():
            if isinstance(v, list):
                for t in v:
                    if isinstance(t, dict) and "dia_id" in t:
                        dia_map[(sid_conv, t["dia_id"])] = (k, t.get("text", ""))
    return dia_map

def eval_locomo_retrieval(methods, locomo_n=None, seed=42):
    import random
    convs = data.load_locomo()
    dia_map = build_dia_map()
    rng = random.Random(seed)
    tasks = []
    for c in convs:
        qa = list(enumerate(c["qa"]))
        if locomo_n:
            target = max(1, locomo_n // len(convs))
            bycat = {}
            for qi, q in qa:
                bycat.setdefault(q["category"], []).append((qi, q))
            total = len(qa)
            counts = {cat: max(1, round(target * len(items) / total)) for cat, items in bycat.items()}
            diff = target - sum(counts.values())
            order = sorted(bycat, key=lambda k: -len(bycat[k]))
            i = 0
            while diff != 0:
                cat = order[i % len(order)]
                if diff > 0:
                    counts[cat] += 1; diff -= 1
                elif counts[cat] > 1:
                    counts[cat] -= 1; diff += 1
                i += 1
            sampled = []
            for cat, items in bycat.items():
                sampled.extend(rng.sample(items, min(counts[cat], len(items))))
            qa = sampled
        for qi, q in qa:
            if q["category"] != 5 and q.get("evidence"):
                tasks.append((c, qi, q))

    out = {}
    for mname in methods:
        stores = {}
        for c in convs:
            m = runner.make_method(mname)
            m.ingest(c["sessions"])
            stores[c["sample_id"]] = m
        sess_all_hits, sess_any_hits, turn_hits = [], [], []
        bycat = defaultdict(lambda: {"sess_all": [], "turn": [], "ctx": []})
        ctx_lens = []
        for c, qi, q in tasks:
            m = stores[c["sample_id"]]
            qdate = c["sessions"][-1]["dt"].strftime("%Y-%m-%d") if c["sessions"] else None
            ctx = m.query(q["question"], qdate)
            ctx_lens.append(len(ctx))
            ctx_low = ctx.lower()
            evs = []
            for e in q["evidence"]:
                evs.extend(re.findall(r"D\d+:\d+", str(e)))
            if not evs:
                continue
            ev_sessions = set()
            turn_hit = 0
            turn_tot = 0
            for d_id in evs:
                if (c["sample_id"], d_id) in dia_map:
                    sess_k, txt = dia_map[(c["sample_id"], d_id)]
                    ev_sessions.add(sess_k)
                    turn_tot += 1
                    # Check if utterance core snippet appears in provenance OR session was retrieved
                    snippet = " ".join(txt.split()[:8]).lower()
                    if snippet and len(snippet) >= 12 and snippet in ctx_low:
                        turn_hit += 1
            # Check session presence via header "[Session session_k" or "session session_k]"
            sess_hit = 0
            for sk in ev_sessions:
                if f" {sk} " in ctx_low or f" {sk}|" in ctx_low or f" {sk}]" in ctx_low:
                    sess_hit += 1
            s_all = float(sess_hit == len(ev_sessions)) if ev_sessions else 0.0
            s_any = float(sess_hit > 0) if ev_sessions else 0.0
            t_rec = turn_hit / max(1, turn_tot)
            sess_all_hits.append(s_all)
            sess_any_hits.append(s_any)
            turn_hits.append(t_rec)
            cat = q["category"]
            bycat[cat]["sess_all"].append(s_all)
            bycat[cat]["turn"].append(t_rec)
            bycat[cat]["ctx"].append(len(ctx))
        out[mname] = {
            "n": len(sess_all_hits),
            "avg_ctx_chars": round(sum(ctx_lens) / max(1, len(ctx_lens))),
            "session_all_recall": round(sum(sess_all_hits) / max(1, len(sess_all_hits)), 4),
            "session_any_recall": round(sum(sess_any_hits) / max(1, len(sess_any_hits)), 4),
            "turn_verbatim_recall": round(sum(turn_hits) / max(1, len(turn_hits)), 4),
            "bycat": {
                str(c): {
                    "n": len(v["sess_all"]),
                    "session_all_recall": round(sum(v["sess_all"]) / len(v["sess_all"]), 4),
                    "turn_verbatim_recall": round(sum(v["turn"]) / len(v["turn"]), 4),
                }
                for c, v in sorted(bycat.items())
            },
        }
        print(f"[ret] {mname:14s} ctx={out[mname]['avg_ctx_chars']:6d} sess_all={out[mname]['session_all_recall']:.4f} sess_any={out[mname]['session_any_recall']:.4f} turn={out[mname]['turn_verbatim_recall']:.4f}", flush=True)
    return out

def eval_lme_retrieval(methods, lme_n=200, limit=100, seed=42):
    qs = data.sample_lme(n=lme_n, seed=seed)[:limit]
    nonabs = [q for q in qs if not q["question_id"].endswith("_abs") and q.get("answer_session_ids")]
    out = {}
    for mname in methods:
        sess_all_hits, sess_any_hits, ctx_lens = [], [], []
        bytype = defaultdict(lambda: {"sess_all": [], "sess_any": []})
        for q in nonabs:
            sessions = data.lme_sessions(q)
            m = runner.make_method(mname)
            m.ingest(sessions)
            qdate = q["question_date"].split(" (")[0]
            ctx = m.query(q["question"], qdate)
            ctx_lens.append(len(ctx))
            ctx_low = ctx.lower()
            ans_sids = q["answer_session_ids"]
            hits = sum(1 for sid in ans_sids if sid.lower() in ctx_low)
            s_all = float(hits == len(ans_sids))
            s_any = float(hits > 0)
            sess_all_hits.append(s_all)
            sess_any_hits.append(s_any)
            bytype[q["question_type"]]["sess_all"].append(s_all)
            bytype[q["question_type"]]["sess_any"].append(s_any)
        out[mname] = {
            "n": len(sess_all_hits),
            "avg_ctx_chars": round(sum(ctx_lens) / max(1, len(ctx_lens))),
            "session_all_recall": round(sum(sess_all_hits) / max(1, len(sess_all_hits)), 4),
            "session_any_recall": round(sum(sess_any_hits) / max(1, len(sess_any_hits)), 4),
            "bytype": {
                t: {
                    "n": len(v["sess_all"]),
                    "session_all_recall": round(sum(v["sess_all"]) / len(v["sess_all"]), 4),
                    "session_any_recall": round(sum(v["sess_any"]) / len(v["sess_any"]), 4),
                }
                for t, v in sorted(bytype.items())
            },
        }
        print(f"[ret-lme] {mname:16s} ctx={out[mname]['avg_ctx_chars']:6d} sess_all={out[mname]['session_all_recall']:.4f} sess_any={out[mname]['session_any_recall']:.4f}", flush=True)
    return out

if __name__ == "__main__":
    import sys
    bench = sys.argv[1] if len(sys.argv) > 1 else "locomo"
    if bench == "lme":
        ms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["rag", "rag_k25", "rag_k45", "hipporag_prov", "tav4_s", "tav_v7", "tav3_l_notemp", "tav3_l_closure"]
        res = eval_lme_retrieval(ms)
        json.dump(res, open(os.path.join(RES, "retrieval_recall_lme.json"), "w"), indent=2)
    else:
        ms = sys.argv[1].split(",") if (len(sys.argv) > 1 and sys.argv[1] != "locomo") else (sys.argv[2].split(",") if len(sys.argv) > 2 else ["rag", "rag_k25", "rag_k45", "mem0", "hipporag_prov", "tav_final", "tav_v7", "tav4_s", "tav3_l_notemp"])
        res = eval_locomo_retrieval(ms)
        json.dump(res, open(os.path.join(RES, "retrieval_recall.json"), "w"), indent=2)

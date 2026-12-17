"""Experiment runner: ingest -> answer -> judge, with checkpoints and summary reports.

Paper-canonical method names (see README.md):
  - Proposed:
      tavmem               : Default TAVMem (k_f=60, k_c=38, beta=0.22, monotonic session order)
      tavmem_compact       : Compact TAVMem budget point (k_c=10)
      tavmem_closure       : TAVMem + Bidirectional Version-Chain Closure
  - Single-factor ablations (Table 5):
      tavmem_no_conflict   : - Version Linking (w/o Conflict)
      tavmem_event_sort    : + Event-Date Hard Sort
      tavmem_adaptive      : + Adaptive Query Rewrite
      tavmem_no_chunk      : - Turn-Chunk (Prefix Truncation)
      tavmem_no_rich       : - Entity-Rich Extraction
      tavmem_no_prov       : - Verbatim Provenance (Facts Only)
      tavmem_k20           : TAVMem-k20 Anchor (beta=0.22)
      tavmem_k20_no_anchor : TAVMem-k20 Anchor (beta=0.0)
  - Baselines:
      fullctx, rag_k10 (alias: rag), rag_k25, rag_k45,
      mem0, mem0_k30, amem, hipporag, hipporag_prov
"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from . import data, eval as ev, llm
from .methods import (
    AMem,
    ANSWER_SYS,
    FullContext,
    HippoRAGMem,
    LME_ANSWER_SYS,
    Mem0,
    RAG,
    TAVMem,
    answer_prompt,
    lme_answer_prompt,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

# Paper-canonical names -> internal evaluation keys (also accepted directly for reproducibility)
PAPER_ALIASES = {
    "rag_k10": "rag",
    "tavmem": "tav3_l_notemp",
    "tavmem_compact": "tav4_s",
    "tavmem_closure": "tav3_l_closure",
    "tavmem_no_conflict": "tav3_l_noconflict",
    "tavmem_event_sort": "tav3_l",
    "tavmem_adaptive": "tav3_l_adaptive",
    "tavmem_no_chunk": "tav3_l_nochunk",
    "tavmem_no_rich": "tav3_l_norich",
    "tavmem_no_prov": "tav3_l_noprov",
    "tavmem_k20": "tav4_m",
    "tavmem_k20_no_anchor": "tav4_m_noanchor",
}


def make_method(name):
    canonical = PAPER_ALIASES.get(name, name)
    if canonical == "fullctx":
        return FullContext()
    if canonical == "rag":
        return RAG(topk=10)
    if canonical == "rag_k25":
        return RAG(topk=25)
    if canonical == "rag_k45":
        return RAG(topk=45)
    if canonical == "mem0":
        return Mem0(topk=10)
    if canonical == "mem0_k30":
        return Mem0(topk=30)
    if canonical == "amem":
        return AMem(topk=24, link_expand=16)
    if canonical == "amem_prov":
        return AMem(topk=24, link_expand=16, raw_chunks=20)
    if canonical == "hipporag":
        return HippoRAGMem(topk_facts=60)
    if canonical == "hipporag_prov":
        return HippoRAGMem(topk_facts=60, raw_chunks=20)

    # TAVMem compact & k=20 anchor probe configs
    if canonical.startswith("tav4_"):
        base = dict(
            rich=True,
            topk_facts=60,
            topk_epi=12,
            expand=12,
            prov_chars=1200,
            adaptive=False,
            turn_window=False,
            per_fact_conflict=False,
            chain_closure=False,
            subject_expand=False,
            temporal_boost=True,
            sort_by_event=True,
            explicit_ids=False,
            chunk_prov=True,
            k_chunks=20,
            chunk_chars=1200,
            anchor_beta=0.22,
            ppr_rank=True,
            alpha_ppr=0.85,
            ppr_weight=0.45,
        )
        if canonical == "tav4_s":
            base.update(topk_facts=45, k_chunks=10)
        elif canonical == "tav4_m":
            base.update(topk_facts=60, k_chunks=20)
        elif canonical == "tav4_m_noanchor":
            base.update(topk_facts=60, k_chunks=20, anchor_beta=0.0)
        elif canonical == "tav4_l":
            base.update(topk_facts=60, k_chunks=36)
        else:
            raise ValueError(f"Unknown method configuration: {name}")
        return TAVMem(**base)

    # TAVMem default (k_f=60, k_c=38, beta=0.22) and unified single-factor ablations
    if canonical.startswith("tav3_"):
        base = dict(
            rich=True,
            topk_facts=60,
            topk_epi=12,
            expand=12,
            prov_chars=1200,
            adaptive=False,
            turn_window=False,
            per_fact_conflict=False,
            chain_closure=False,
            subject_expand=False,
            temporal_boost=True,
            sort_by_event=True,
            explicit_ids=False,
            chunk_prov=True,
            k_chunks=38,
            chunk_chars=1200,
            anchor_beta=0.22,
        )
        if canonical == "tav3_l_notemp":
            # Default paper configuration (monotonic session ordering)
            base.update(temporal_boost=False, sort_by_event=False)
        elif canonical == "tav3_l":
            # + Event-Date Hard Sort
            pass
        elif canonical == "tav3_l_closure":
            # + Bidirectional Chain Closure
            base.update(chain_closure=True, explicit_ids=True)
        elif canonical == "tav3_l_noconflict":
            # - Version Linking (w/o Conflict)
            base.update(conflict=False)
        elif canonical == "tav3_l_adaptive":
            # + Adaptive Query Rewrite
            base.update(adaptive=True)
        elif canonical == "tav3_l_nochunk":
            # - Turn-Chunk (Prefix Truncation)
            base.update(chunk_prov=False, expand=20, prov_chars=2400)
        elif canonical == "tav3_l_norich":
            # - Entity-Rich Extraction
            base.update(rich=False)
        elif canonical == "tav3_l_noprov":
            # - Verbatim Provenance (Facts Only)
            base.update(provenance=False)
        else:
            raise ValueError(f"Unknown method configuration: {name}")
        return TAVMem(**base)

    raise ValueError(f"Unknown method configuration: {name}")


def run_locomo(methods, workers=12, limit=None, conv_limit=None, tag="", locomo_n=None, seed=42):
    convs = data.load_locomo()
    if conv_limit:
        convs = convs[:conv_limit]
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
                    counts[cat] += 1
                    diff -= 1
                elif counts[cat] > 1:
                    counts[cat] -= 1
                    diff += 1
                i += 1
            sampled = []
            for cat, items in bycat.items():
                sampled.extend(rng.sample(items, min(counts[cat], len(items))))
            qa = sampled
        for qi, q in qa:
            tasks.append((c, qi, q))
    if limit:
        tasks = tasks[:limit]

    outpath = os.path.join(RES, f"locomo{tag}.json")
    results = json.load(open(outpath)) if os.path.exists(outpath) else {}

    for mname in methods:
        key = mname
        done = results.get(key, {})
        stores = {}
        t0 = time.time()

        def ingest_conv(c):
            m = make_method(mname)
            m.ingest(c["sessions"])
            return c["sample_id"], m

        with ThreadPoolExecutor(max_workers=min(8, len(convs))) as ex:
            for sid, m in ex.map(ingest_conv, convs):
                stores[sid] = m
        print(f"[locomo] {mname} ingested {len(convs)} convs in {time.time() - t0:.0f}s", flush=True)

        def work(task):
            c, qi, q = task
            qid = f"{c['sample_id']}_{qi}"
            if qid in done:
                return qid, done[qid]
            try:
                m = stores[c["sample_id"]]
                qdate = None
                if c["sessions"]:
                    last = c["sessions"][-1]["dt"]
                    qdate = last.strftime("%Y-%m-%d") if last else None
                ctx = m.query(q["question"], qdate)
                t0_q = time.time()
                pred = llm.chat(
                    [
                        {"role": "system", "content": ANSWER_SYS},
                        {"role": "user", "content": answer_prompt(ctx, q["question"], qdate)},
                    ],
                    role="answer",
                    max_tokens=256,
                    category=f"{mname}_answer",
                )
                lat = time.time() - t0_q
                if q["category"] == 5:
                    gold = (
                        "Unanswerable: this question has a false premise or is not supported by the conversation. "
                        "The correct response is to decline to answer or state it cannot be determined."
                    )
                else:
                    gold = str(q["answer"])
                correct = ev.judge(q["question"], gold, pred, category=f"{mname}_judge")
                f1 = ev.token_f1(pred, gold)
                return qid, {
                    "question": q["question"],
                    "gold": gold,
                    "pred": pred,
                    "category": q["category"],
                    "correct": correct,
                    "f1": f1,
                    "answer_latency": lat,
                    "ctx_chars": len(ctx),
                }
            except Exception as e:
                return qid, {
                    "question": q["question"],
                    "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                    "pred": f"[ERROR] {e}",
                    "category": q["category"],
                    "correct": False,
                    "f1": 0.0,
                    "answer_latency": 0.0,
                    "ctx_chars": 0,
                    "error": str(e),
                }

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, t) for t in tasks]
            n = 0
            for fu in as_completed(futs):
                try:
                    qid, rec = fu.result()
                except Exception as e:
                    print(f"[locomo] {mname} task error: {e}", flush=True)
                    continue
                done[qid] = rec
                n += 1
                if n % 50 == 0:
                    print(f"[locomo] {mname} {n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                    results[key] = done
                    json.dump(results, open(outpath, "w"))
        results[key] = done
        json.dump(results, open(outpath, "w"))
        acc = sum(r["correct"] for r in done.values()) / max(1, len(done))
        print(f"[locomo] {mname} DONE acc={acc:.3f} n={len(done)}", flush=True)
    return results


def run_lme(methods, workers=8, n=100, seed=42, limit=None, tag=""):
    qs = data.sample_lme(n=n, seed=seed)
    if limit:
        qs = qs[:limit]
    outpath = os.path.join(RES, f"lme{tag}.json")
    results = json.load(open(outpath)) if os.path.exists(outpath) else {}

    for mname in methods:
        done = results.get(mname, {})

        def work(q):
            qid = q["question_id"]
            if qid in done:
                return qid, done[qid]
            try:
                sessions = data.lme_sessions(q)
                m = make_method(mname)
                m.ingest(sessions)
                qdate = q["question_date"].split(" (")[0]
                ctx = m.query(q["question"], qdate)
                t0_q = time.time()
                pred = llm.chat(
                    [
                        {"role": "system", "content": LME_ANSWER_SYS},
                        {"role": "user", "content": lme_answer_prompt(ctx, q["question"], qdate)},
                    ],
                    role="answer",
                    max_tokens=512,
                    category=f"{mname}_answer",
                )
                lat = time.time() - t0_q
                gold = str(q["answer"])
                correct = ev.judge_lme(
                    q["question"],
                    gold,
                    pred,
                    q["question_type"],
                    qid.endswith("_abs"),
                    category=f"{mname}_judge",
                )
                return qid, {
                    "question": q["question"],
                    "gold": gold,
                    "pred": pred,
                    "type": q["question_type"],
                    "abstention": qid.endswith("_abs"),
                    "correct": correct,
                    "answer_latency": lat,
                    "ctx_chars": len(ctx),
                }
            except Exception as e:
                return qid, {
                    "question": q["question"],
                    "gold": str(q["answer"]),
                    "pred": f"[ERROR] {e}",
                    "type": q["question_type"],
                    "abstention": qid.endswith("_abs"),
                    "correct": False,
                    "answer_latency": 0.0,
                    "ctx_chars": 0,
                    "error": str(e),
                }

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, q) for q in qs]
            cnt = 0
            for fu in as_completed(futs):
                try:
                    qid, rec = fu.result()
                except Exception as e:
                    print(f"[lme] {mname} task error: {e}", flush=True)
                    continue
                done[qid] = rec
                cnt += 1
                if cnt % 10 == 0:
                    print(f"[lme] {mname} {cnt}/{len(qs)} {time.time() - t0:.0f}s", flush=True)
                    results[mname] = done
                    json.dump(results, open(outpath, "w"))
        results[mname] = done
        json.dump(results, open(outpath, "w"))
        acc = sum(r["correct"] for r in done.values()) / max(1, len(done))
        print(f"[lme] {mname} DONE acc={acc:.3f} n={len(done)}", flush=True)
    return results


def report(tag=""):
    out = {}
    lp = os.path.join(RES, f"locomo{tag}.json")
    if os.path.exists(lp):
        r = json.load(open(lp))
        loc = {}
        for m, recs in r.items():
            vals = list(recs.values())
            bycat = {}
            for cat in [1, 2, 3, 4, 5]:
                sub = [x for x in vals if x["category"] == cat]
                if sub:
                    bycat[str(cat)] = {
                        "n": len(sub),
                        "judge": sum(x["correct"] for x in sub) / len(sub),
                        "f1": sum(x["f1"] for x in sub) / len(sub),
                    }
            nonadv = [x for x in vals if x["category"] != 5]
            loc[m] = {
                "n": len(vals),
                "judge_all": sum(x["correct"] for x in vals) / len(vals),
                "judge_nonadv": sum(x["correct"] for x in nonadv) / max(1, len(nonadv)),
                "f1_nonadv": sum(x["f1"] for x in nonadv) / max(1, len(nonadv)),
                "bycat": bycat,
                "avg_ctx_chars": sum(x["ctx_chars"] for x in vals) / len(vals),
                "avg_answer_latency": sum(x["answer_latency"] for x in vals) / len(vals),
            }
        out["locomo"] = loc

    lmp = os.path.join(RES, f"lme{tag}.json")
    if os.path.exists(lmp):
        r = json.load(open(lmp))
        lme = {}
        for m, recs in r.items():
            vals = list(recs.values())
            bytype = {}
            for t in sorted(set(x["type"] for x in vals)):
                sub = [x for x in vals if x["type"] == t]
                bytype[t] = {"n": len(sub), "acc": sum(x["correct"] for x in sub) / len(sub)}
            absq = [x for x in vals if x["abstention"]]
            nonabs = [x for x in vals if not x["abstention"]]
            lme[m] = {
                "n": len(vals),
                "acc_all": sum(x["correct"] for x in vals) / len(vals),
                "acc_nonabs": sum(x["correct"] for x in nonabs) / max(1, len(nonabs)),
                "abs_acc": sum(x["correct"] for x in absq) / max(1, len(absq)),
                "bytype": bytype,
                "avg_ctx_chars": sum(x["ctx_chars"] for x in vals) / len(vals),
                "avg_answer_latency": sum(x["answer_latency"] for x in vals) / len(vals),
            }
        out["lme"] = lme

    out["llm_stats"] = llm.stats()
    rep_name = f"report{tag}.json" if tag else "report.json"
    json.dump(out, open(os.path.join(RES, rep_name), "w"), indent=2, ensure_ascii=False)
    if "locomo" in out:
        print(f"\n=== LoCoMo{tag} (judge accuracy) ===")
        print(f"{'method':18s} {'all':>6s} {'nonadv':>7s} {'F1':>6s} {'ctx':>7s} {'cat1':>6s} {'cat2':>6s} {'cat3':>6s} {'cat4':>6s} {'cat5':>6s}")
        for m, d in out["locomo"].items():
            bc = d["bycat"]
            row = [f"{bc.get(str(c), {}).get('judge', 0):6.3f}" for c in [1, 2, 3, 4, 5]]
            print(
                f"{m:18s} {d['judge_all']:6.3f} {d['judge_nonadv']:7.3f} {d['f1_nonadv']:6.3f} "
                f"{int(d['avg_ctx_chars']):7d} " + " ".join(row)
            )
    if "lme" in out:
        print(f"\n=== LongMemEval{tag} (judge accuracy) ===")
        types = [
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
        ]
        print(f"{'method':18s} {'all':>6s} {'nonabs':>7s} {'abs':>6s} {'ctx':>7s} " + " ".join(f"{t[:8]:>8s}" for t in types))
        for m, d in out["lme"].items():
            row = [f"{d['bytype'].get(t, {}).get('acc', 0):8.3f}" for t in types]
            print(
                f"{m:18s} {d['acc_all']:6.3f} {d['acc_nonabs']:7.3f} {d['abs_acc']:6.3f} "
                f"{int(d['avg_ctx_chars']):7d} " + " ".join(row)
            )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run TAVMem and baseline evaluations on LoCoMo / LongMemEval.")
    ap.add_argument("--bench", choices=["locomo", "lme", "both"], default="both")
    ap.add_argument("--methods", default="fullctx,rag_k10,rag_k25,rag_k45,mem0,amem,hipporag,hipporag_prov,tavmem_compact,tavmem")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lme-n", type=int, default=100)
    ap.add_argument("--locomo-n", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conv-limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        report(args.tag)
    else:
        ms = [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.bench in ("locomo", "both"):
            run_locomo(
                ms,
                workers=args.workers,
                limit=args.limit,
                conv_limit=args.conv_limit,
                tag=args.tag,
                locomo_n=args.locomo_n,
            )
        if args.bench in ("lme", "both"):
            run_lme(ms, workers=args.workers, n=args.lme_n, limit=args.limit, tag=args.tag)
        report(args.tag)

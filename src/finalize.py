"""Generate final tables + cost analysis from raw result JSONs (data hygiene)."""
import json, os, sqlite3
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}

def locomo_table_from(r):
    tab = {}
    for m, recs in r.items():
        vals = list(recs.values())
        if not vals:
            continue
        na = [x for x in vals if x["category"] != 5]
        bycat = {}
        for c in [1, 2, 3, 4, 5]:
            sub = [x for x in vals if x["category"] == c]
            if sub:
                bycat[c] = {"n": len(sub), "acc": round(sum(x["correct"] for x in sub) / len(sub), 4),
                            "f1": round(sum(x["f1"] for x in sub) / len(sub), 4)}
        tab[m] = {"n": len(vals), "judge_all": round(sum(x["correct"] for x in vals) / len(vals), 4),
                  "judge_nonadv": round(sum(x["correct"] for x in na) / max(1, len(na)), 4),
                  "f1_all": round(sum(x["f1"] for x in vals) / len(vals), 4),
                  "f1_nonadv": round(sum(x["f1"] for x in na) / max(1, len(na)), 4),
                  "avg_ctx_chars": round(sum(x["ctx_chars"] for x in vals) / len(vals)),
                  "avg_answer_latency": round(sum(x["answer_latency"] for x in vals) / len(vals), 3),
                  "errors": sum("error" in x for x in vals), "bycat": bycat}
    return tab

def locomo_table(tag=""):
    return locomo_table_from(load(f"locomo{tag}.json"))

def lme_table(fname="lme.json"):
    r = load(fname)
    types = ["single-session-user", "single-session-assistant", "single-session-preference",
             "multi-session", "temporal-reasoning", "knowledge-update"]
    tab = {}
    for m, recs in r.items():
        vals = list(recs.values())
        if not vals:
            continue
        bytype = {}
        for t in types:
            sub = [x for x in vals if x["type"] == t]
            if sub:
                bytype[t] = {"n": len(sub), "acc": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        absq = [x for x in vals if x.get("abstention")]
        nonabs = [x for x in vals if not x.get("abstention")]
        tab[m] = {"n": len(vals), "acc_all": round(sum(x["correct"] for x in vals) / len(vals), 4),
                  "acc_nonabs": round(sum(x["correct"] for x in nonabs) / max(1, len(nonabs)), 4),
                  "abs_n": len(absq), "abs_acc": round(sum(x["correct"] for x in absq) / max(1, len(absq)), 4),
                  "avg_ctx_chars": round(sum(x["ctx_chars"] for x in vals) / len(vals)),
                  "avg_answer_latency": round(sum(x.get("answer_latency", 0) for x in vals) / len(vals), 3),
                  "errors": sum("error" in x for x in vals), "bytype": bytype}
    return tab

def cost_analysis():
    db_path = os.path.join(RES, "llm_cache.db")
    if not os.path.exists(db_path):
        return {}
    c = sqlite3.connect(db_path)
    rows = c.execute("SELECT category, COUNT(*), SUM(pt), SUM(ct), AVG(latency), SUM(cached) FROM stats GROUP BY category").fetchall()
    out = {}
    for cat, n, pt, ct, lat, cached in rows:
        out[cat] = {"calls": n, "prompt_tokens": pt, "completion_tokens": ct,
                    "avg_latency": round(lat or 0, 3), "cached": cached}
    return out

def write_locomo_csv(path, tab):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "judge_all", "judge_nonadv", "f1_all", "f1_nonadv", "cat1", "cat2", "cat3", "cat4", "cat5", "avg_ctx_chars", "avg_answer_latency"])
        for m, d in sorted(tab.items(), key=lambda kv: kv[1]["judge_all"]):
            bc = d["bycat"]
            w.writerow([m, d["n"], d["judge_all"], d["judge_nonadv"], d["f1_all"], d["f1_nonadv"]] +
                       [bc.get(c, bc.get(str(c), {})).get("acc", "") for c in [1, 2, 3, 4, 5]] +
                       [d["avg_ctx_chars"], d["avg_answer_latency"]])

if __name__ == "__main__":
    import csv
    lf = load("locomo_full.json")
    v2 = load("locomo_full_v2.json")
    dev = load("locomo_v2dev.json")
    dev_qids = set(next(iter(dev.values())).keys()) if dev else set()
    loc_all = {**lf, **v2}
    loc_test = {m: {q: r for q, r in qd.items() if q not in dev_qids} for m, qd in loc_all.items()}

    rep = {
        "locomo_dev_legacy": locomo_table(""),
        "locomo_v2dev": locomo_table_from(dev),
        "locomo_full": locomo_table_from(loc_all),
        "locomo_test1386": locomo_table_from(loc_test),
        "lme_legacy": lme_table("lme.json"),
        "lme_100": lme_table("lme_v2lme100.json"),
        "retrieval_locomo": load("retrieval_recall.json"),
        "retrieval_lme": load("retrieval_recall_lme.json"),
        "stats_v2": load("stats_v2.json"),
        "judge_validation_v2": load("judge_validation_v2.json"),
        "cost": cost_analysis(),
    }
    json.dump(rep, open(os.path.join(RES, "final_report.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(rep, open(os.path.join(RES, "final_report_v2.json"), "w"), indent=2, ensure_ascii=False)

    write_locomo_csv(os.path.join(RES, "locomo_dev_results.csv"), rep["locomo_v2dev"])
    write_locomo_csv(os.path.join(RES, "locomo_full_results.csv"), rep["locomo_full"])
    write_locomo_csv(os.path.join(RES, "locomo_test1386_results.csv"), rep["locomo_test1386"])

    lme_types = ["single-session-user", "single-session-assistant", "single-session-preference",
                 "multi-session", "temporal-reasoning", "knowledge-update"]
    with open(os.path.join(RES, "lme_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "acc_all", "acc_nonabs", "abs_acc"] + lme_types + ["avg_ctx_chars", "avg_answer_latency"])
        for m, d in sorted(rep["lme_100"].items(), key=lambda kv: kv[1]["acc_all"]):
            bt = d["bytype"]
            w.writerow([m, d["n"], d["acc_all"], d["acc_nonabs"], d["abs_acc"]] +
                       [bt.get(t, {}).get("acc", "") for t in lme_types] +
                       [d["avg_ctx_chars"], d["avg_answer_latency"]])

    with open(os.path.join(RES, "retrieval_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "n", "session_all_recall", "session_any_recall", "turn_verbatim_recall", "avg_ctx_chars"])
        for ds, rd in [("locomo_1540", rep["retrieval_locomo"]), ("lme_92", rep["retrieval_lme"])]:
            for m, d in rd.items():
                w.writerow([ds, m, d["n"], d["session_all_recall"], d["session_any_recall"], d.get("turn_verbatim_recall", ""), d["avg_ctx_chars"]])

    print("=== LoCoMo FULL (n=1986) ===")
    print(f"{'method':18s} {'n':>5s} {'all':>7s} {'nonadv':>7s} {'f1':>6s} {'cat1':>6s} {'cat2':>6s} {'cat3':>6s} {'cat4':>6s} {'cat5':>6s} {'ctx':>7s}")
    for m, d in sorted(rep["locomo_full"].items(), key=lambda kv: kv[1]["judge_all"]):
        bc = d["bycat"]
        print(f"{m:18s} {d['n']:5d} {d['judge_all']:7.4f} {d['judge_nonadv']:7.4f} {d['f1_all']:6.3f} " +
              " ".join(f"{bc.get(c,{}).get('acc',0):6.3f}" for c in [1,2,3,4,5]) + f" {d['avg_ctx_chars']:7d}")
    print("=== LongMemEval (n=100) ===")
    for m, d in sorted(rep["lme_100"].items(), key=lambda kv: kv[1]["acc_all"]):
        bt = d["bytype"]
        print(f"{m:18s} n={d['n']} acc={d['acc_all']:.3f} KU={bt.get('knowledge-update',{}).get('acc',0):.3f} TR={bt.get('temporal-reasoning',{}).get('acc',0):.3f} MS={bt.get('multi-session',{}).get('acc',0):.3f} abs={d['abs_acc']:.3f} ctx={d['avg_ctx_chars']}")
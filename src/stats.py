"""Comprehensive statistical analysis: Paired Bootstrap, McNemar, BH-FDR, Conversation-Cluster tests, and Split Consistency."""
import json, os, random
from collections import defaultdict
from scipy import stats as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}

def acc_ci(vals, iters=4000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    if n == 0:
        return (0.0, 0.0, 0.0)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (sum(vals) / n, means[int(0.025 * iters)], means[int(0.975 * iters)])

def paired_diff_ci(a, b, iters=4000, seed=42):
    rng = random.Random(seed)
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (sum(d) / n, means[int(0.025 * iters)], means[int(0.975 * iters)])

def mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = b01 + b10
    p = ss.binomtest(min(b01, b10), n, 0.5).pvalue if n > 0 else 1.0
    return b01, b10, float(p)

def bh_fdr(pvals):
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return q

def load_locomo_merged():
    lf = load("locomo_full.json")
    v2 = load("locomo_full_v2.json")
    merged = {}
    merged.update(lf)
    merged.update(v2)
    return merged

def analyze_locomo(ref_name="tav3_l_notemp"):
    merged = load_locomo_merged()
    ld = load("locomo.json")
    dev_qids = set(ld.get("fullctx", {}).keys())
    all_qids = sorted(merged["fullctx"].keys())
    test_only_qids = sorted(set(all_qids) - dev_qids)
    convs = sorted(set(q.split("_")[0] for q in all_qids))

    methods = [
        "fullctx", "rag", "rag_k25", "rag_k45",
        "mem0", "mem0_k30", "hipporag", "hipporag_prov", "amem",
        "tav_final", "tav_v7", "tav4_s", "tav3_l", "tav3_l_notemp"
    ]
    methods = [m for m in methods if m in merged]

    def summarize_split(qids):
        ref = merged[ref_name]
        ra = [int(ref[q]["correct"]) for q in qids]
        summary = {}
        raw_ps = []
        comp_names = []
        for m in methods:
            recs = merged[m]
            ba = [int(recs[q]["correct"]) for q in qids]
            na_a = [int(recs[q]["correct"]) for q in qids if recs[q]["category"] != 5]
            mean, lo, hi = acc_ci(ba)
            na_m, na_lo, na_hi = acc_ci(na_a)
            ctx = round(sum(recs[q]["ctx_chars"] for q in qids) / len(qids))
            f1_na = round(sum(recs[q]["f1"] for q in qids if recs[q]["category"] != 5) / max(1, len(na_a)), 4)
            bycat = {}
            for c in [1, 2, 3, 4, 5]:
                cq = [q for q in qids if recs[q]["category"] == c]
                ca = [int(recs[q]["correct"]) for q in cq]
                cm, clo, chi = acc_ci(ca)
                bycat[str(c)] = {"n": len(cq), "acc": round(cm, 4), "ci95": [round(clo, 4), round(chi, 4)]}
            entry = {
                "n": len(qids), "avg_ctx_chars": ctx,
                "acc_all": round(mean, 4), "ci95_all": [round(lo, 4), round(hi, 4)],
                "acc_nonadv": round(na_m, 4), "ci95_nonadv": [round(na_lo, 4), round(na_hi, 4)],
                "f1_nonadv": f1_na, "bycat": bycat,
            }
            if m != ref_name:
                dm, dlo, dhi = paired_diff_ci(ra, ba)
                b01, b10, p = mcnemar(ra, ba)
                # Conversation-level paired test across 10 conversations
                ref_conv = [sum(ref[q]["correct"] for q in qids if q.startswith(cid + "_")) / max(1, sum(1 for q in qids if q.startswith(cid + "_"))) for cid in convs]
                m_conv = [sum(recs[q]["correct"] for q in qids if q.startswith(cid + "_")) / max(1, sum(1 for q in qids if q.startswith(cid + "_"))) for cid in convs]
                conv_wins = sum(1 for x, y in zip(ref_conv, m_conv) if x > y)
                conv_ties = sum(1 for x, y in zip(ref_conv, m_conv) if x == y)
                _, t_p = ss.ttest_rel(ref_conv, m_conv)
                entry.update({
                    "diff_vs_ref": round(dm, 4), "diff_ci95": [round(dlo, 4), round(dhi, 4)],
                    "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": p,
                    "conv_wins": conv_wins, "conv_ties": conv_ties, "conv_ttest_p": round(float(t_p), 5),
                })
                raw_ps.append(p)
                comp_names.append(m)
            summary[m] = entry
        qvals = bh_fdr(raw_ps)
        for m, qv in zip(comp_names, qvals):
            summary[m]["mcnemar_q_bh"] = qv
        return summary

    out = {
        "ref": ref_name,
        "full_1986": summarize_split(all_qids),
        "test_only_1386": summarize_split(test_only_qids),
        "dev_600": summarize_split(sorted(dev_qids)),
    }
    # Per-category pairwise vs fullctx, rag_k45, tav_final, tav_v7, hipporag_prov
    percat = {}
    ref = merged[ref_name]
    for comp in [c for c in ["fullctx", "rag", "rag_k45", "mem0", "amem", "hipporag", "hipporag_prov", "tav_final", "tav_v7"] if c in merged]:
        percat[comp] = {}
        ps = []
        keys = []
        for c in [1, 2, 3, 4, 5]:
            cq = [q for q in all_qids if ref[q]["category"] == c]
            a = [int(ref[q]["correct"]) for q in cq]
            b = [int(merged[comp][q]["correct"]) for q in cq]
            dm, dlo, dhi = paired_diff_ci(a, b)
            b01, b10, p = mcnemar(a, b)
            percat[comp][f"cat{c}"] = {"n": len(cq), "ref": round(sum(a)/len(a), 4), "other": round(sum(b)/len(b), 4),
                                       "delta": round(dm, 4), "ci95": [round(dlo, 4), round(dhi, 4)], "p": p}
            ps.append(p); keys.append(f"cat{c}")
        na_q = [q for q in all_qids if ref[q]["category"] != 5]
        a = [int(ref[q]["correct"]) for q in na_q]
        b = [int(merged[comp][q]["correct"]) for q in na_q]
        dm, dlo, dhi = paired_diff_ci(a, b)
        b01, b10, p = mcnemar(a, b)
        percat[comp]["nonadv"] = {"n": len(na_q), "ref": round(sum(a)/len(a), 4), "other": round(sum(b)/len(b), 4),
                                  "delta": round(dm, 4), "ci95": [round(dlo, 4), round(dhi, 4)], "p": p}
        ps.append(p); keys.append("nonadv")
        for k, qv in zip(keys, bh_fdr(ps)):
            percat[comp][k]["q_bh"] = qv
    out["per_category_full_1986"] = percat
    return out

def analyze_lme(tag="_v2lme100", ref_name="tav3_l_notemp"):
    r = load(f"lme{tag}.json")
    if not r or ref_name not in r:
        return {}
    qids = sorted(r[ref_name].keys())
    out = {}
    ref = r[ref_name]
    ra = [int(ref[q]["correct"]) for q in qids if all(q in r[m] for m in r)]
    common_qids = [q for q in qids if all(q in r[m] for m in r)]
    types = ["single-session-user", "single-session-assistant", "single-session-preference",
             "multi-session", "temporal-reasoning", "knowledge-update"]
    raw_ps, names = [], []
    for m, recs in r.items():
        vals = [recs[q] for q in common_qids]
        ba = [int(x["correct"]) for x in vals]
        mean, lo, hi = acc_ci(ba)
        abs_v = [int(x["correct"]) for x in vals if x.get("abstention")]
        nonabs_v = [int(x["correct"]) for x in vals if not x.get("abstention")]
        bytype = {}
        for t in types:
            sub = [int(x["correct"]) for x in vals if x["type"] == t]
            if sub:
                bytype[t] = {"n": len(sub), "acc": round(sum(sub) / len(sub), 4)}
        entry = {
            "n": len(common_qids),
            "avg_ctx_chars": round(sum(x["ctx_chars"] for x in vals) / len(vals)),
            "acc_all": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "acc_nonabs": round(sum(nonabs_v) / max(1, len(nonabs_v)), 4),
            "abs_n": len(abs_v), "abs_acc": round(sum(abs_v) / max(1, len(abs_v)), 4),
            "bytype": bytype,
        }
        if m != ref_name:
            dm, dlo, dhi = paired_diff_ci(ra, ba)
            b01, b10, p = mcnemar(ra, ba)
            entry.update({"diff_vs_ref": round(dm, 4), "diff_ci95": [round(dlo, 4), round(dhi, 4)],
                          "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": p})
            raw_ps.append(p); names.append(m)
        out[m] = entry
    for m, qv in zip(names, bh_fdr(raw_ps)):
        out[m]["mcnemar_q_bh"] = qv
    return out

if __name__ == "__main__":
    res = {"locomo": analyze_locomo("tav3_l_notemp"), "lme": analyze_lme("_v2lme100", "tav3_l_notemp")}
    json.dump(res, open(os.path.join(RES, "stats_v2.json"), "w"), indent=2, ensure_ascii=False)
    print("Wrote results/stats_v2.json")
    for m, d in res["locomo"]["full_1986"].items():
        if "diff_vs_ref" in d:
            print(f"{m:15s} ctx={d['avg_ctx_chars']:5d} all={d['acc_all']:.4f} nonadv={d['acc_nonadv']:.4f} diff={d['diff_vs_ref']:+.4f} p={d['mcnemar_p']:.2e} q={d['mcnemar_q_bh']:.2e} conv={d['conv_wins']}/10")
        else:
            print(f"{m:15s} ctx={d['avg_ctx_chars']:5d} all={d['acc_all']:.4f} nonadv={d['acc_nonadv']:.4f} [REF]")

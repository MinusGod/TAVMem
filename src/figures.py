"""Generate publication-grade 300-DPI English figures for TAVMem with refined academic typography and palette."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RES_SUMMARY = os.path.join(ROOT, "results_summary")
FIG_OUT = os.path.join(ROOT, "assets")
os.makedirs(FIG_OUT, exist_ok=True)

# Cross-platform academic sans-serif Latin font stack with Unicode symbol fallback
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#475569"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"
plt.rcParams["text.color"] = "#0F172A"
plt.rcParams["grid.color"] = "#CBD5E1"
plt.rcParams["grid.linewidth"] = 0.65

FP = FontProperties(family=["Helvetica Neue", "Arial", "DejaVu Sans", "Arial Unicode MS"])
FP_BOLD = FontProperties(family=["Helvetica Neue", "Arial", "DejaVu Sans", "Arial Unicode MS"], weight="bold")

# Cohesive publication palette
C_TAV = "#BE123C"       # Crimson (primary proposed method)
C_TAV_DARK = "#881337"  # Deep burgundy (closure / annotations)
C_TAV_LITE = "#0F766E"  # Deep teal (compact budget operating point)
C_FULL = "#1E293B"      # Deep slate navy (Full-context)
C_RAG10 = "#FCD34D"     # Soft amber
C_RAG25 = "#F59E0B"     # Amber
C_RAG45 = "#D97706"     # Deep amber
C_AMEM = "#7C3AED"      # Muted violet
C_HIPPO = "#64748B"     # Slate gray
C_HPROV = "#2563EB"     # Royal blue
C_MEM0 = "#CBD5E1"      # Light cool gray
C_MEM30 = "#94A3B8"     # Mid cool gray


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_OUT, name), dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)


def load(name):
    for base in (RES, RES_SUMMARY):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return json.load(open(p))
    return {}


def arch():
    fig, ax = plt.subplots(figsize=(13.6, 7.2))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def card(x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", title_c="#0F172A", fs=9.2, bfs=8.0, shadow=True, ls="-"):
        if shadow:
            ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                                        fc="#CBD5E1", ec="none", alpha=0.38, zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                                    fc=fc, ec=ec, lw=1.25, ls=ls, zorder=2))
        if body:
            ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center",
                    fontproperties=FP_BOLD, fontsize=fs, color=title_c, zorder=3)
            ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                    fontproperties=FP, fontsize=bfs, color="#334155", linespacing=1.35, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontproperties=FP_BOLD, fontsize=fs, color=title_c, zorder=3)

    def arrow(x1, y1, x2, y2, label="", color="#475569", rad=0.0, lpos=(0.5, 0.14), lw=1.45):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                     color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=4))
        if label:
            t = lpos[0]
            mx = x1 + (x2 - x1) * t
            my = y1 + (y2 - y1) * t + lpos[1]
            ax.text(mx, my, label, ha="center", va="center", fontproperties=FP, fontsize=7.8, color=color, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.95))

    # Band containers
    ax.add_patch(FancyBboxPatch((0.15, 4.10), 13.30, 2.92, boxstyle="round,pad=0.04,rounding_size=0.18",
                                fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--", zorder=0))
    ax.text(0.35, 6.78, "Stage 1: Offline Temporally-Anchored Ingestion & Non-Destructive Version Linking",
            fontproperties=FP_BOLD, fontsize=10.3, color="#1E3A5F")

    ax.add_patch(FancyBboxPatch((0.15, 0.22), 13.30, 3.38, boxstyle="round,pad=0.04,rounding_size=0.18",
                                fc="#FFFBFB", ec="#E2D5D5", lw=1.0, ls="--", zorder=0))
    ax.text(0.35, 3.38, "Stage 2: Online Fact-Anchored Retrieval",
            fontproperties=FP_BOLD, fontsize=10.3, color="#881337")

    # Top Band: Ingest (left -> right)
    card(0.35, 4.90, 2.15, 1.50, "Ordered Session Stream",
         "Sorted by (t_sess, orig_idx)\nDate-parsed & de-shuffled",
         fc="#EFF6FF", ec="#2563EB", title_c="#1E40AF")
    card(2.88, 4.90, 2.52, 1.50, "Entity-Rich Fact + Turn Align",
         "Preserve names/brands/numbers\nNormalize event_date & align τ_i",
         fc="#FFFBEB", ec="#D97706", title_c="#92400E")
    card(5.78, 4.90, 2.52, 1.50, "Non-Destructive Versioning",
         "Same-subject exclusive updates\nsuperseded_by (29.5 out tok)",
         fc="#FFFBEB", ec="#D97706", title_c="#92400E")

    # Memory Store split into F and E_chunks
    ax.add_patch(FancyBboxPatch((8.72, 4.28), 4.52, 2.38, boxstyle="round,pad=0.05,rounding_size=0.14",
                                fc="#ECFDF5", ec="#0F766E", lw=1.4, zorder=1))
    ax.text(10.98, 6.46, "Dual-Granularity Versioned Memory M = (F, E_chunks)", ha="center", va="center",
            fontproperties=FP_BOLD, fontsize=8.9, color="#115E59", zorder=3)
    card(8.88, 5.26, 4.20, 0.96, "Semantic Fact Store F (Version Pointers)",
         "v1 [2023-03] Lived in Boston [SUPERSEDED by #42]\nv2 [2023-08] Moved to Seattle [CURRENT]",
         fc="#FFFFFF", ec="#D97706", title_c="#92400E", fs=8.3, bfs=7.4, shadow=False)
    card(8.88, 4.40, 4.20, 0.72, "Episodic Chunk Store E_chunks",
         "Turn-boundary 1,200-char verbatim chunks ([τ_start, τ_end])",
         fc="#FFFFFF", ec="#0F766E", title_c="#115E59", fs=8.3, bfs=7.4, shadow=False)

    arrow(2.50, 5.65, 2.88, 5.65)
    arrow(5.40, 5.65, 5.78, 5.65)
    arrow(8.30, 5.72, 8.88, 5.72, color="#D97706")
    arrow(1.42, 4.90, 8.88, 4.65, label="Turn-boundary chunking into E_chunks", color="#0F766E", rad=0.07, lpos=(0.45, -0.30))

    # Bottom Band: Query
    card(0.35, 1.55, 1.75, 1.45, "User Query q", "Question date t_q\n(Zero rewrite)",
         fc="#EFF6FF", ec="#2563EB", title_c="#1E40AF")
    card(2.50, 1.55, 2.60, 1.45, "Hybrid Fact Retrieval", "BM25 + MiniLM (α=0.5)\nRetrieve Top-k_f (60) facts",
         fc="#FFF1F2", ec=C_TAV, title_c=C_TAV_DARK)
    card(5.55, 1.55, 2.95, 1.45, "Fact-Anchored Grounding", "Anchor via matched τ_i & sid\nβ=0.22 selects Top-k_c chunks",
         fc="#ECFDF5", ec="#0F766E", title_c="#115E59")
    card(8.95, 1.55, 2.35, 1.45, "Monotonic Timeline", "Asc. session_date order\nFacts + aligned chunks",
         fc="#F1F5F9", ec="#334155", title_c="#0F172A")
    card(11.65, 1.55, 1.62, 1.45, "Reader LLM", "Accurate answer /\nAbstention",
         fc="#FFF7ED", ec="#C2410C", title_c="#9A3412")

    # Optional probe badge underneath
    card(2.50, 0.42, 6.20, 0.72, "Optional Mechanism Probes (Sections 5.3–5.4 Budget & Ablation Analysis)",
         "• Compact budget: k_c=10 (-81% / -97% ctx)    • Update-dense logs: +Bi-dir. Closure (KU -> 100%)",
         fc="#F5F3FF", ec="#7C3AED", title_c="#5B21B6", fs=8.3, bfs=7.5, shadow=False, ls="--")

    arrow(2.10, 2.28, 2.50, 2.28)
    arrow(5.10, 2.28, 5.55, 2.28, label="Anchor τ_i", color="#0F766E", lpos=(0.50, 0.34))
    arrow(8.50, 2.28, 8.95, 2.28)
    arrow(11.30, 2.28, 11.65, 2.28, color="#C2410C")

    # Center corridor arrows
    arrow(9.55, 5.26, 4.10, 3.00, label="Hybrid lookup on F", color=C_TAV, rad=-0.03, lpos=(0.56, 0.08), lw=1.35)
    arrow(10.60, 4.40, 7.15, 3.00, label="Anchored fetch from E_chunks", color="#0F766E", rad=-0.04, lpos=(0.52, -0.04), lw=1.35)
    arrow(3.80, 1.14, 3.80, 1.55, color="#7C3AED", lw=1.1)

    save_fig(fig, "fig_arch.png")


def locomo_bars():
    s = load("stats_v2.json")["locomo"]["full_1986"]
    methods = [
        ("mem0", "Mem0 (1.2K)", C_MEM0),
        ("mem0_k30", "Mem0-k30 (3.4K)", C_MEM30),
        ("hipporag", "HippoRAG (5.0K)", C_HIPPO),
        ("rag", "RAG-k10 (10.7K)", C_RAG10),
        ("amem", "A-Mem (5.6K)", C_AMEM),
        ("rag_k45", "RAG-k45 (46.5K)", C_RAG45),
        ("fullctx", "Full-context (79.9K)", C_FULL),
        ("tav3_l_notemp", "TAVMem (Ours, 46.0K)", C_TAV),
    ]
    cats = ["acc_all", "acc_nonadv", "1", "2", "3", "4", "5"]
    labels = ["Overall\n(n=1986)", "Non-Adv.\n(n=1540)", "Single-Hop cat1\n(n=282)", "Temporal cat2\n(n=321)",
              "Multi-Hop cat3\n(n=96)", "Open-Dom cat4\n(n=841)", "Adversarial cat5\n(n=446)"]

    x = np.arange(len(cats))
    w = 0.102
    fig, ax = plt.subplots(figsize=(13.6, 5.2))
    for i, (m, lbl, col) in enumerate(methods):
        d = s[m]
        vals, lo_err, hi_err = [], [], []
        for c in cats:
            if c in ("acc_all", "acc_nonadv"):
                v = d[c]
                ci = d["ci95_all"] if c == "acc_all" else d["ci95_nonadv"]
            else:
                v = d["bycat"][c]["acc"]
                ci = d["bycat"][c]["ci95"]
            vals.append(v)
            lo_err.append(max(0.0, v - ci[0]))
            hi_err.append(max(0.0, ci[1] - v))
        offset = (i - (len(methods) - 1) / 2) * w
        ec = "#FFFFFF" if m != "tav3_l_notemp" else C_TAV_DARK
        lw = 0.55 if m != "tav3_l_notemp" else 0.75
        bars = ax.bar(x + offset, vals, w * 0.94, label=lbl, color=col, edgecolor=ec, linewidth=lw, zorder=3)
        ax.errorbar(x + offset, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#334155", elinewidth=0.7, capsize=1.4, zorder=4)
        if m == "tav3_l_notemp":
            for idx_b, (b, v, hi) in enumerate(zip(bars, vals, hi_err)):
                dy = 0.022 if idx_b in (2, 5) else 0.013
                dx = 0.035 if idx_b in (2, 5) else 0.0
                ax.text(b.get_x() + b.get_width() / 2 + dx, v + hi + dy, f"{v:.3f}", ha="center", va="bottom",
                        fontproperties=FP_BOLD, fontsize=7.6, color=C_TAV_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontproperties=FP, fontsize=9.6)
    ax.set_ylabel("LLM-Judge Accuracy (with 95% Bootstrap CI)", fontproperties=FP, fontsize=10.5)
    ax.set_ylim(0.24, 1.04)
    ax.grid(axis="y", linestyle="--", alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(prop=FP, fontsize=8.9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15),
              frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax.set_title("LoCoMo Full Benchmark (n=1,986) Accuracy by Question Category",
                 fontproperties=FP_BOLD, fontsize=12.4, pad=52, color="#0F172A")
    save_fig(fig, "fig_locomo.png")


def pareto():
    s_loc = load("stats_v2.json")["locomo"]["full_1986"]
    s_lme = load("stats_v2.json")["lme"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel A: LoCoMo 1986
    fc_x, fc_y = s_loc["fullctx"]["avg_ctx_chars"] / 1000, s_loc["fullctx"]["acc_all"]
    ax1.fill_between([-3, fc_x], fc_y, 0.80, color="#FFF1F2", alpha=0.65, zorder=0)
    ax1.text(77.5, 0.788, "Pareto-Dominant Region (Shorter Context + Higher Acc.)", ha="right", va="top",
             fontproperties=FP, fontsize=7.9, color="#9F1239", alpha=0.88)

    rag_pts = [(s_loc[m]["avg_ctx_chars"] / 1000, s_loc[m]["acc_all"]) for m in ["rag", "rag_k25", "rag_k45"]]
    ax1.plot([p[0] for p in rag_pts], [p[1] for p in rag_pts], "--o", color=C_RAG45, lw=1.8, ms=6, label="RAG Budget Sweep (k=10/25/45)", zorder=4)
    m0_pts = [(s_loc[m]["avg_ctx_chars"] / 1000, s_loc[m]["acc_all"]) for m in ["mem0", "mem0_k30"]]
    ax1.plot([p[0] for p in m0_pts], [p[1] for p in m0_pts], ":^", color=C_MEM30, lw=1.5, ms=6, label="Mem0 (k=10/30)", zorder=4)
    for m, lbl, col, mk, xyt in [
        ("hipporag", "HippoRAG (5.0K)", C_HIPPO, "D", (7.2, 0.663)),
        ("amem", "A-Mem (5.6K)", C_AMEM, "P", (7.6, 0.699)),
        ("hipporag_prov", "HippoRAG+Prov (26.1K)", C_HPROV, "*", (28.5, 0.773)),
        ("fullctx", "Full-context (79.9K)", C_FULL, "s", (60.5, 0.695)),
    ]:
        px, py = s_loc[m]["avg_ctx_chars"] / 1000, s_loc[m]["acc_all"]
        ax1.scatter([px], [py], c=col, marker=mk, s=110 if mk == "*" else 56, edgecolors="white", linewidths=0.6, zorder=5)
        ax1.annotate(lbl, (px, py), xytext=xyt, fontproperties=FP, fontsize=8.0, color=col)
    ax1.annotate("RAG-k25 (26.2K)", (s_loc["rag_k25"]["avg_ctx_chars"] / 1000, s_loc["rag_k25"]["acc_all"]),
                 xytext=(24.5, 0.688), fontproperties=FP, fontsize=7.9, color=C_RAG45)
    ax1.annotate("RAG-k45 (46.5K)", (s_loc["rag_k45"]["avg_ctx_chars"] / 1000, s_loc["rag_k45"]["acc_all"]),
                 xytext=(48.0, 0.703), fontproperties=FP, fontsize=7.9, color=C_RAG45)

    tav_pts = [(s_loc[m]["avg_ctx_chars"] / 1000, s_loc[m]["acc_all"]) for m in ["tav4_s", "tav3_l_notemp"]]
    ax1.plot([p[0] for p in tav_pts], [p[1] for p in tav_pts], "-o", color=C_TAV, lw=2.4, ms=8.5,
             markeredgecolor="white", markeredgewidth=0.9, zorder=6, label="TAVMem Budget Frontier (k_c=10/38)")
    ax1.annotate("TAVMem (k_c=10, 15.3K, -81%)\n0.750", tav_pts[0], xytext=(-0.5, 0.722),
                 arrowprops=dict(arrowstyle="->", color=C_TAV_DARK, lw=0.85),
                 fontproperties=FP_BOLD, fontsize=7.9, color=C_TAV_DARK)
    ax1.annotate("TAVMem (Default k_c=38, 46.0K, -42%)\n0.762", tav_pts[1], xytext=(48.5, 0.752),
                 arrowprops=dict(arrowstyle="->", color=C_TAV_DARK, lw=0.85),
                 fontproperties=FP_BOLD, fontsize=8.0, color=C_TAV_DARK)

    ax1.axhline(fc_y, color=C_FULL, ls=":", lw=1.0, alpha=0.65)
    ax1.axvline(fc_x, color=C_FULL, ls=":", lw=0.9, alpha=0.35)
    ax1.set_xlabel("Mean QA Context Size (K chars)", fontproperties=FP, fontsize=10.2)
    ax1.set_ylabel("LoCoMo Full Accuracy (n=1986)", fontproperties=FP, fontsize=10.2)
    ax1.set_xlim(-3, 94)
    ax1.set_ylim(0.56, 0.798)
    ax1.grid(True, ls="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(prop=FP, fontsize=8.1, loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax1.set_title("(a) LoCoMo (n=1,986): Accuracy vs. Context Efficiency", fontproperties=FP_BOLD, fontsize=10.8, pad=8)

    # Panel B: LongMemEval n=100 (log x-axis)
    if s_lme:
        fc_lx, fc_ly = s_lme["fullctx"]["avg_ctx_chars"] / 1000, s_lme["fullctx"]["acc_all"]
        ax2.fill_between([0.8, fc_lx], fc_ly, 0.87, color="#FFF1F2", alpha=0.65, zorder=0)
        ax2.text(440, 0.862, "Pareto-Dominant Region", ha="right", va="top",
                 fontproperties=FP, fontsize=7.9, color="#9F1239", alpha=0.88)

        rag_lme = [(s_lme[m]["avg_ctx_chars"] / 1000, s_lme[m]["acc_all"]) for m in ["rag", "rag_k25", "rag_k45"] if m in s_lme]
        ax2.plot([p[0] for p in rag_lme], [p[1] for p in rag_lme], "--o", color=C_RAG45, lw=1.8, ms=6, label="RAG Budget Sweep", zorder=4)
        pts_lme = [
            ("mem0", "Mem0 (1.0K)", C_MEM30, "^", (1.28, 0.665), False),
            ("hipporag", "HippoRAG (6.8K)", C_HIPPO, "D", (8.3, 0.688), False),
            ("rag", "RAG-k10 (12.3K)", C_RAG45, "o", (14.5, 0.695), False),
            ("tav4_s", "TAVMem (k_c=10, 16.5K, -97%)", C_TAV_LITE, "o", (1.20, 0.758), True),
            ("hipporag_prov", "HippoRAG+Prov (32.3K)", C_HPROV, "*", (36.0, 0.756), True),
            ("rag_k25", "RAG-k25 (31.9K)", C_RAG45, "o", (3.8, 0.818), True),
            ("rag_k45", "RAG-k45 (58.3K)", C_RAG45, "o", (75.0, 0.831), False),
            ("fullctx", "Full-context (496.6K)", C_FULL, "s", (135.0, 0.801), False),
        ]
        for m, lbl, col, mk, xy_t, arr in pts_lme:
            if m not in s_lme:
                continue
            px, py = s_lme[m]["avg_ctx_chars"] / 1000, s_lme[m]["acc_all"]
            ax2.scatter([px], [py], c=col, marker=mk, s=110 if mk == "*" else 56, edgecolors="white", linewidths=0.6, zorder=5)
            kw = dict(arrowprops=dict(arrowstyle="->", color=col, lw=0.8)) if arr else {}
            ax2.annotate(lbl, (px, py), xytext=xy_t, fontproperties=FP, fontsize=7.9, color=col, **kw)

        tav_lme = [(s_lme[m]["avg_ctx_chars"] / 1000, s_lme[m]["acc_all"]) for m in ["tav4_s", "tav3_l_notemp"] if m in s_lme]
        ax2.plot([p[0] for p in tav_lme], [p[1] for p in tav_lme], "-o", color=C_TAV, lw=2.4, ms=8.5,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=6, label="TAVMem Budget Frontier")
        if "tav3_l_notemp" in s_lme:
            tx, ty = s_lme["tav3_l_notemp"]["avg_ctx_chars"] / 1000, s_lme["tav3_l_notemp"]["acc_all"]
            ax2.annotate("TAVMem (Default 51.6K)\n0.810 (-90%)", (tx, ty), xytext=(68.0, 0.774),
                         arrowprops=dict(arrowstyle="->", color=C_TAV_DARK, lw=0.85),
                         fontproperties=FP_BOLD, fontsize=7.9, color=C_TAV_DARK)
        if "tav3_l_closure" in s_lme:
            cx, cy = s_lme["tav3_l_closure"]["avg_ctx_chars"] / 1000, s_lme["tav3_l_closure"]["acc_all"]
            ax2.scatter([cx], [cy], c=C_TAV_DARK, marker="*", s=135, edgecolors="white", linewidths=0.6, zorder=7, label="TAVMem +Closure Probe")
            ax2.annotate("+Closure Probe (52.3K)\n0.820 (KU=1.00, TR=0.77)", (cx, cy), xytext=(7.2, 0.844),
                         arrowprops=dict(arrowstyle="->", color=C_TAV_DARK, lw=0.85),
                         fontproperties=FP, fontsize=7.9, color=C_TAV_DARK)
        ax2.axhline(fc_ly, color=C_FULL, ls=":", lw=1.0, alpha=0.65)
        ax2.axvline(fc_lx, color=C_FULL, ls=":", lw=0.9, alpha=0.35)
        ax2.set_xscale("log")
        ax2.set_xlabel("Mean QA Context Size (K chars, log scale)", fontproperties=FP, fontsize=10.2)
        ax2.set_ylabel("LongMemEval Accuracy (n=100)", fontproperties=FP, fontsize=10.2)
        ax2.set_xlim(0.8, 680)
        ax2.set_ylim(0.64, 0.87)
        ax2.grid(True, which="both", ls="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(prop=FP, fontsize=8.0, loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
        ax2.set_title("(b) LongMemEval (n=100, 124K Tokens): Compression Frontier", fontproperties=FP_BOLD, fontsize=10.8, pad=8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_pareto.png")


def ablation_and_lme():
    dev = load("locomo_v2dev.json")
    s_lme = load("stats_v2.json")["lme"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))

    # Panel A: Unified ablation on dev 600
    configs = [
        ("tav3_l_notemp", "TAVMem (Final Default, 46.0K)"),
        ("tav3_l_noconflict", "− Version Linking (45.8K)"),
        ("tav3_l", "+ Event-Date Hard Sort (46.0K)"),
        ("tav3_l_adaptive", "+ Adaptive Query Rewrite (46.1K)"),
        ("tav3_l_nochunk", "− Turn-Chunk (Prefix Trunc., 51.1K)"),
        ("tav3_l_closure", "+ Bi-dir. Chain Closure (48.0K)"),
        ("tav3_l_norich", "− Entity-Rich Extraction (46.4K)"),
        ("tav3_l_noprov", "− Verbatim Provenance (5.8K)"),
    ]
    labels, all_v, na_v = [], [], []
    for k, l in configs:
        vals = list(dev[k].values())
        na = [x for x in vals if x["category"] != 5]
        labels.append(l)
        all_v.append(sum(x["correct"] for x in vals) / len(vals))
        na_v.append(sum(x["correct"] for x in na) / len(na))

    y = np.arange(len(configs))
    h = 0.36
    base_all = all_v[0]
    cols_all = [C_TAV] + ["#3B82F6"] * (len(configs) - 1)
    cols_na = ["#FDA4AF"] + ["#F59E0B"] * (len(configs) - 1)

    ax1.barh(y - h / 2, all_v, h, color=cols_all, edgecolor="white", lw=0.5, zorder=3)
    ax1.barh(y + h / 2, na_v, h, color=cols_na, edgecolor="white", lw=0.5, zorder=3)
    ax1.axvline(base_all, color=C_TAV, ls=":", lw=0.95, alpha=0.65, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontproperties=FP, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.58, 0.885)
    ax1.set_xlabel("LoCoMo Dev Judge Accuracy", fontproperties=FP, fontsize=10.2)
    for i, (a, b) in enumerate(zip(all_v, na_v)):
        delta = (a - base_all) * 100
        dstr = "  (Ref.)" if i == 0 else f"  ({delta:+.1f}pp)"
        ax1.text(a + 0.003, i - h / 2, f"{a:.3f}{dstr}", va="center",
                 fontproperties=FP_BOLD if i == 0 else FP, fontsize=7.9,
                 color=C_TAV_DARK if i == 0 else "#1E293B")
        ax1.text(b + 0.003, i + h / 2, f"{b:.3f}", va="center", fontproperties=FP, fontsize=7.7, color="#64748B")
    ax1.legend(handles=[Patch(fc=C_TAV, label="TAVMem Ref."),
                        Patch(fc="#3B82F6", label="Ablation (All n=600)"),
                        Patch(fc="#F59E0B", label="Ablation (Non-Adv n=465)")],
               prop=FP, fontsize=7.9, ncol=3, loc="upper center", bbox_to_anchor=(0.48, 1.13),
               frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax1.grid(axis="x", ls="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Unified Single-Factor Ablation (LoCoMo Dev, n=600)", fontproperties=FP_BOLD, fontsize=10.6, pad=34)

    # Panel B: LongMemEval n=100 capability & version-chain ablation
    if s_lme:
        types = ["multi-session", "temporal-reasoning", "knowledge-update", "single-session-preference"]
        tlbls = ["Multi-Sess\nMS (31)", "Temporal\nTR (26)", "Update\nKU (14)", "Pref.\nSS-P (8)", "Abst.\nAbs (8)", "Overall\nAll (100)"]
        m_show = [
            ("mem0", "Mem0 (1.0K)", C_MEM0),
            ("rag", "RAG-k10 (12.3K)", C_RAG10),
            ("fullctx", "Full-ctx (497K)", C_FULL),
            ("tav3_l_noconflict", "TAVMem (−Version)", "#94A3B8"),
            ("tav3_l_notemp", "TAVMem (Default 51.6K)", C_TAV),
            ("tav3_l_closure", "TAVMem (+Closure 52.3K)", C_TAV_DARK),
        ]
        x2 = np.arange(len(tlbls))
        w2 = 0.132
        for i, (m, lbl, col) in enumerate(m_show):
            if m not in s_lme:
                continue
            d = s_lme[m]
            vals = [d["bytype"][t]["acc"] for t in types] + [d["abs_acc"], d["acc_all"]]
            off = (i - (len(m_show) - 1) / 2) * w2
            bars = ax2.bar(x2 + off, vals, w2 * 0.94, label=lbl, color=col, edgecolor="white", lw=0.5, zorder=3)
            if m == "tav3_l_closure":
                for idx_b in (1, 2, 5):  # TR, KU, All
                    b = bars[idx_b]
                    v = vals[idx_b]
                    ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom",
                             fontproperties=FP_BOLD, fontsize=7.6, color=C_TAV_DARK)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(tlbls, fontproperties=FP, fontsize=8.8)
        ax2.set_ylabel("LongMemEval Accuracy (n=100)", fontproperties=FP, fontsize=10.2)
        ax2.set_ylim(0.35, 1.09)
        ax2.legend(prop=FP, fontsize=7.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13),
                   frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
        ax2.grid(axis="y", ls="--", alpha=0.45, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.set_title("(b) LongMemEval Capability & Closure Divergence (n=100)", fontproperties=FP_BOLD, fontsize=10.6, pad=34)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_ablation.png")


def retrieval_and_errors():
    ret_loc = load("retrieval_recall.json")
    s_loc = load("stats_v2.json")["locomo"]["full_1986"]
    lf = load("locomo_full.json")
    v2 = load("locomo_full_v2.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: Retrieval Recall vs End-to-End Accuracy
    m_ret = [
        ("rag", "RAG-k10\n(10.7K)"),
        ("tav4_s", "TAVMem\n(k_c=10, 15.3K)"),
        ("hipporag_prov", "HippoRAG\n+Prov (26.1K)"),
        ("rag_k25", "RAG-k25\n(26.2K)"),
        ("tav3_l_notemp", "TAVMem\n(46.0K)"),
        ("rag_k45", "RAG-k45\n(46.5K)"),
    ]
    m_ret = [(m, l) for m, l in m_ret if m in ret_loc]
    x = np.arange(len(m_ret))
    w = 0.255
    s_rec = [ret_loc[m]["session_all_recall"] for m, _ in m_ret]
    t_rec = [ret_loc[m]["turn_verbatim_recall"] for m, _ in m_ret]
    e2e = [s_loc[m]["acc_nonadv"] for m, _ in m_ret]

    ax1.bar(x - w, s_rec, w, label="Session-All Recall", color="#2563EB", edgecolor="white", lw=0.5, zorder=3)
    ax1.bar(x, t_rec, w, label="Turn-Verbatim Recall", color="#10B981", edgecolor="white", lw=0.5, zorder=3)
    ax1.bar(x + w, e2e, w, label="End-to-End Non-Adv. Acc.", color=C_TAV, edgecolor="white", lw=0.5, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in m_ret], fontproperties=FP, fontsize=8.5)
    ax1.set_ylim(0.50, 1.07)
    ax1.set_ylabel("Recall / Accuracy", fontproperties=FP, fontsize=10.2)
    for i in range(len(m_ret)):
        ax1.text(i - w, s_rec[i] + 0.009, f"{s_rec[i]:.2f}", ha="center", fontproperties=FP, fontsize=7.6, color="#1E40AF")
        ax1.text(i + w, e2e[i] + 0.009, f"{e2e[i]:.2f}", ha="center", fontproperties=FP_BOLD, fontsize=7.8, color=C_TAV_DARK)
    ax1.legend(prop=FP, fontsize=8.3, loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax1.grid(axis="y", ls="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Retrieval Evidence Recall vs. End-to-End Accuracy", fontproperties=FP_BOLD, fontsize=10.8, pad=8)

    # Panel B: Paired Win/Loss asymmetry (TAVMem vs Full-context)
    fc = lf["fullctx"]
    tp = v2["tav3_l_notemp"]
    qids = sorted(tp.keys())
    cats = [1, 2, 3, 4, 5]
    clbls = ["Single-Hop\ncat1", "Temporal\ncat2", "Multi-Hop\ncat3", "Open-Dom\ncat4", "Adversarial\ncat5"]
    wins = [sum(1 for q in qids if tp[q]["category"] == c and tp[q]["correct"] and not fc[q]["correct"]) for c in cats]
    loses = [-sum(1 for q in qids if tp[q]["category"] == c and not tp[q]["correct"] and fc[q]["correct"]) for c in cats]
    nets = [w + l for w, l in zip(wins, loses)]

    x2 = np.arange(len(cats))
    ax2.bar(x2, wins, 0.46, label="TAVMem Wins (Full-ctx Wrong)", color=C_TAV_LITE, edgecolor="white", lw=0.6, zorder=3)
    ax2.bar(x2, loses, 0.46, label="Full-ctx Wins (TAVMem Wrong)", color="#E11D48", edgecolor="white", lw=0.6, zorder=3)
    ax2.axhline(0, color="#334155", lw=0.95, zorder=4)
    for i, (wv, lv, nv) in enumerate(zip(wins, loses, nets)):
        ax2.text(i, wv + 2.6, f"+{wv}", ha="center", fontproperties=FP_BOLD, fontsize=8.5, color="#0F766E")
        ax2.text(i, lv - 7.8, f"{lv}", ha="center", fontproperties=FP_BOLD, fontsize=8.5, color="#BE123C")
        pill_fc = "#ECFDF5" if nv >= 0 else "#FFF1F2"
        pill_ec = "#0F766E" if nv >= 0 else "#E11D48"
        pill_tc = "#115E59" if nv >= 0 else "#9F1239"
        ax2.text(i, 98, f"Net {nv:+d}", ha="center", fontproperties=FP_BOLD, fontsize=8.4, color=pill_tc,
                 bbox=dict(boxstyle="round,pad=0.22", fc=pill_fc, ec=pill_ec, lw=0.75))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clbls, fontproperties=FP, fontsize=9.2)
    ax2.set_ylim(-60, 128)
    ax2.set_ylabel("Paired Asymmetric Questions (n=1986)", fontproperties=FP, fontsize=10.2)
    ax2.legend(prop=FP, fontsize=8.2, loc="upper center", ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax2.grid(axis="y", ls="--", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Paired Win/Loss Breakdown: TAVMem vs. Full-context", fontproperties=FP_BOLD, fontsize=10.8, pad=8)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_retrieval_errors.png")


if __name__ == "__main__":
    arch()
    locomo_bars()
    pareto()
    ablation_and_lme()
    retrieval_and_errors()
    print("Generated all 5 figures in assets/:", sorted(os.listdir(FIG_OUT)))

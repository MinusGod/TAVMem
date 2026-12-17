# TAVMem: Dual-Granularity Temporally-Anchored Version-Chained Memory for Long-Horizon Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)

Official reference implementation and reproducibility package for the paper:

> **TAVMem: Dual-Granularity Temporally-Anchored Version-Chained Memory for Long-Horizon Agents**  
> Yuson Feng, Ga Zhang (2026)

---

## Overview

Long-horizon conversational agents face a three-way trade-off across cross-session memory paradigms:
- **Full-context injection** suffers from quadratic attention latency and lost-in-the-middle degradation;
- **Destructive semantic overwrites** (e.g., Mem0) erase provenance and state-evolution history;
- **Flat chunk retrieval (RAG)** preserves raw text but stalls on temporal reasoning due to unnormalized relative dates.

**TAVMem** ($M = (F, E_{\text{chunks}})$) unifies two complementary memory granularities:
1. **Temporally-Anchored Semantic Version Store ($F$)**: entity-rich atomic facts with normalized absolute event dates ($t_{\text{evt}}$), source turn indices ($\tau_i$), and non-destructive directed conflict pointers (`superseded_by` DAG, **29.5 output tokens/update**, **12.1×** lower than Mem0).
2. **Turn-Boundary Episodic Chunk Store ($E_{\text{chunks}}$)**: complete-turn 1,200-character verbatim chunks aligned to turn indices $[\tau_{\text{start}}, \tau_{\text{end}}]$.
3. **Fact-Anchored Turn-Chunk Grounding ($\beta = 0.22$) & Monotonic Timeline Assembly**: retrieves verbatim chunks anchored by matched semantic facts and assembles evidence strictly in ascending session order, with an optional bidirectional version-chain closure switch for update-heavy logs.

<p align="center">
  <img src="assets/fig_arch.png" alt="TAVMem Architecture" width="95%" />
</p>

---

## Main Results

Under a **single fixed configuration** ($k_f = 60, k_c = 38, \beta = 0.22$, monotonic session order) evaluated deterministically with `qwen3.8-flash` (plus blind cross-family audit using `deepseek-v4.1-flash`, $\kappa = 0.874 / 0.914$):

### LoCoMo (Full $n=1,986$ & Strictly Held-Out `test_only` $n=1,386$)

| Method | Full All (1,986) | Non-Adv (1,540) | Temporal (cat2) | Adv. (cat5) | Context | Compression | Held-Out (1,386) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mem0 ($k=10$) | 0.5871 | 0.4851 | 0.645 | **0.940** | 1.2K | -98.5% | 0.5808 |
| Mem0-k30 | 0.6239 | 0.5461 | 0.701 | 0.892 | 3.4K | -95.7% | 0.6176 |
| HippoRAG | 0.6742 | 0.6149 | 0.673 | 0.879 | 5.0K | -93.7% | 0.6623 |
| RAG-k10 | 0.6762 | 0.6247 | 0.417 | 0.854 | 10.7K | -86.7% | 0.6724 |
| A-Mem | 0.7039 | 0.6578 | **0.801** | 0.863 | 5.6K | -93.0% | 0.7056 |
| RAG-k25 | 0.7075 | 0.6851 | 0.514 | 0.785 | 26.2K | -67.2% | 0.7027 |
| RAG-k45 (Matched) | 0.7165 | 0.7208 | 0.545 | 0.702 | 46.5K | -41.8% | 0.7150 |
| Full-context | 0.7195 | 0.7253 | 0.520 | 0.700 | 79.9K | 0.0% | 0.7157 |
| **TAVMem (Compact, $k_c=10$)** | **0.7497** | 0.7123 | 0.676 | 0.879 | 15.3K | **-80.8%** | **0.7460** |
| **TAVMem (Default, $k_c=38$)** | **0.7623** | **0.7481** | 0.717 | 0.812 | 46.0K | **-42.4%** | **0.7511** |
| HippoRAG+Prov *(Transfer)* | **0.7709** | 0.7435 | 0.701 | 0.866 | 26.1K | -67.3% | **0.7670** |

### LongMemEval ($n=100$, 496.6K Mean Chars $\approx$ 124K Tokens, Date-Repaired)

| Method | All (100) | Non-Abs (92) | KU (14) | TR (26) | MS (31) | Abs (8) | Context | Compression | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mem0 ($k=10$) | 0.670 | 0.652 | 0.929 | 0.577 | 0.677 | 0.875 | 1.0K | -99.8% | **2.60s** |
| HippoRAG | 0.700 | 0.696 | **1.000** | 0.615 | 0.548 | 0.750 | 6.8K | -98.6% | 3.18s |
| RAG-k10 | 0.710 | 0.685 | 0.857 | 0.615 | 0.484 | **1.000** | 12.3K | -97.5% | 4.35s |
| **TAVMem (Compact, $k_c=10$)** | **0.760** | 0.739 | 0.929 | 0.654 | 0.581 | **1.000** | 16.5K | **-96.7%** | 3.42s |
| HippoRAG+Prov *(Transfer)* | 0.780 | 0.783 | 0.857 | 0.692 | 0.677 | 0.750 | 32.3K | -93.5% | 5.95s |
| Full-context | 0.790 | 0.772 | 0.857 | 0.615 | 0.742 | **1.000** | 496.6K | 0.0% | 75.14s |
| **TAVMem (Default)** | **0.810** | 0.794 | 0.857 | 0.731 | 0.677 | **1.000** | 51.6K | **-89.6%** | 8.37s |
| **TAVMem (+Bi-dir. Closure)** | **0.820** | 0.804 | **1.000** | **0.769** | 0.677 | **1.000** | 52.3K | -89.5% | 7.31s |
| RAG-k45 | **0.830** | **0.815** | **1.000** | 0.654 | **0.774** | **1.000** | 58.3K | -88.3% | 6.02s |

---

## Repository Structure

```text
.
├── assets/                   # 300-DPI paper figures
├── data/
│   └── README.md             # Instructions to download LoCoMo & LongMemEval
├── results_summary/          # Paper-synced benchmark tables, statistical & audit JSONs
├── src/
│   ├── data.py               # Dataset loaders + LongMemEval timestamp & sorting hygiene fixes
│   ├── embed.py              # Local SQLite embedding cache (all-MiniLM-L6-v2) + BM25Okapi HybridIndex
│   ├── eval.py               # LoCoMo & LongMemEval official capability-protocol LLM-Judge + Token F1
│   ├── eval_retrieval.py     # Independent session & turn-verbatim retrieval recall evaluation
│   ├── figures.py            # Publication figure generator (300-DPI PNGs -> assets/)
│   ├── finalize.py           # CSV/JSON report and token-cost aggregation
│   ├── judge_validate.py     # Cross-family blind judge audit with Cohen's kappa
│   ├── llm.py                # OpenAI-compatible LLM client with SQLite cache & env-based auth
│   ├── methods.py            # TAVMem, FullContext, RAG, Mem0, A-Mem, HippoRAG, HippoRAG+Prov
│   ├── probe.py              # Endpoint connectivity check
│   ├── runner.py             # Main experiment CLI (paper-canonical & legacy method names)
│   └── stats.py              # Paired Bootstrap 95% CI, exact McNemar, BH-FDR, cluster t-tests
├── tests/
│   └── test_sanity.py        # Offline unit tests (no API key required)
├── .env.example              # Credential & endpoint placeholder template
├── .gitignore
├── LICENSE                   # MIT License
├── README.md
└── requirements.txt
```

---

## Installation & Setup

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Endpoints

Copy `.env.example` to `.env` and fill in your own OpenAI-compatible API endpoints and keys:

```bash
cp .env.example .env
```

```bash
TAVMEM_BASE_URL="https://api.example.com/v1/chat/completions"
TAVMEM_API_KEY="YOUR_API_KEY"
TAVMEM_MODEL="qwen3.8-flash"

# Optional separate reasoning model for cross-family blind judge audit
TAVMEM_JUDGE_BASE_URL="https://api.example.com/v1/chat/completions"
TAVMEM_JUDGE_API_KEY="YOUR_JUDGE_API_KEY"
TAVMEM_JUDGE_MODEL="deepseek-v4.1-flash"
```

Verify offline code sanity (no API key needed) and optional endpoint connectivity:

```bash
python3 -m unittest discover -s tests -v
python3 -m src.probe
```

### 3. Prepare Datasets

Download the official `locomo10.json` and `longmemeval_s_cleaned.json` files into `data/` following [`data/README.md`](data/README.md).

---

## Reproducing Paper Experiments

### Paper-to-CLI Method Mapping

| Paper Label | CLI Name (`--methods`) | Legacy Result Key | Key Settings |
|---|---|---|---|
| **TAVMem (Default)** | `tavmem` | `tav3_l_notemp` | $k_f=60, k_c=38, \beta=0.22$, monotonic session order |
| **TAVMem (Compact)** | `tavmem_compact` | `tav4_s` | $k_f=45, k_c=10, \beta=0.22$ |
| **TAVMem (+Bi-dir. Closure)** | `tavmem_closure` | `tav3_l_closure` | `chain_closure=True, explicit_ids=True` |
| **- Version Linking** | `tavmem_no_conflict` | `tav3_l_noconflict` | `conflict=False` |
| **+ Event-Date Hard Sort** | `tavmem_event_sort` | `tav3_l` | `sort_by_event=True` |
| **+ Adaptive Query Rewrite** | `tavmem_adaptive` | `tav3_l_adaptive` | `adaptive=True` |
| **- Turn-Chunk (Prefix)** | `tavmem_no_chunk` | `tav3_l_nochunk` | `chunk_prov=False` |
| **- Entity-Rich Extraction** | `tavmem_no_rich` | `tav3_l_norich` | `rich=False` |
| **- Verbatim Provenance** | `tavmem_no_prov` | `tav3_l_noprov` | `provenance=False` |
| **Baselines** | `fullctx`, `rag_k10`, `rag_k25`, `rag_k45`, `mem0`, `mem0_k30`, `amem`, `hipporag`, `hipporag_prov` | same (`rag_k10` $\to$ `rag`) | Uniformly re-implemented |

### Run Main Benchmarks

```bash
# 1. LoCoMo Full Benchmark (n=1,986)
python3 -m src.runner \
  --bench locomo \
  --methods fullctx,rag_k10,rag_k25,rag_k45,mem0,mem0_k30,amem,hipporag,hipporag_prov,tavmem_compact,tavmem \
  --tag _full_v2 \
  --workers 12

# 2. LoCoMo Dev Ablation Split (stratified n=600, seed=42)
python3 -m src.runner \
  --bench locomo \
  --locomo-n 600 \
  --methods tavmem,tavmem_no_conflict,tavmem_event_sort,tavmem_adaptive,tavmem_no_chunk,tavmem_closure,tavmem_no_rich,tavmem_no_prov,tavmem_k20,tavmem_k20_no_anchor \
  --tag _v2dev \
  --workers 12

# 3. LongMemEval (stratified n=100, seed=42, date-repaired)
python3 -m src.runner \
  --bench lme \
  --methods fullctx,rag_k10,rag_k25,rag_k45,mem0,hipporag,hipporag_prov,tavmem_compact,tavmem,tavmem_closure,tavmem_no_conflict \
  --lme-n 200 \
  --limit 100 \
  --tag _v2lme100 \
  --workers 8
```

### Independent Retrieval Recall, Statistics, Blind Judge Audit & Figures

```bash
python3 -m src.eval_retrieval locomo
python3 -m src.eval_retrieval lme
python3 -m src.stats
python3 -m src.judge_validate
python3 -m src.finalize
python3 -m src.figures
```

Pre-computed summary CSVs and statistical JSONs corresponding to the reported tables are provided in [`results_summary/`](results_summary/).

---

## Citation

If you find this code or paper useful, please cite:

```bibtex
@article{feng2026tavmem,
  title   = {TAVMem: Dual-Granularity Temporally-Anchored Version-Chained Memory for Long-Horizon Agents},
  author  = {Feng, Yuson and Zhang, Ga},
  year    = {2026},
  url     = {https://github.com/MinusGod/TAVMem}
}
```

---

## License

This project is released under the [MIT License](LICENSE). Benchmark datasets (LoCoMo and LongMemEval) remain subject to their respective original licenses.

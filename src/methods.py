"""Memory methods: FullContext, RAG, Mem0, A-Mem, HippoRAG-Graph, and TAVMem / TAVMem+ (ours)."""
import json, re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import numpy as np
import networkx as nx
from . import llm, embed

EX_WORKERS = 4

ANSWER_SYS = "You are a helpful assistant with access to memory of past conversations. Answer the user's question based ONLY on the provided context."

def answer_prompt(context, question, qdate):
    d = f"Current date: {qdate}\n\n" if qdate else ""
    return f"""{d}Context (memory of past conversations):
{context}

Question: {question}

Instructions:
- Answer concisely and directly (a short phrase or sentence). Do not explain your reasoning.
- Use only the context above. For questions about time, compute dates relative to the current date and the session dates when needed.
- If the context does not contain enough information to answer, reply exactly: I don't know.

Answer:"""

LME_ANSWER_SYS = "You are a helpful personal assistant with memory of past conversations with the user."

def lme_answer_prompt(context, question, qdate):
    d = f"Current date: {qdate}\n\n" if qdate else ""
    return f"""{d}Memory of past conversations:
{context}

User message: {question}

Reply naturally and helpfully as a personal assistant:
- For factual questions, give the correct specific answer grounded in the memory.
- For preference, opinion or suggestion questions, give a personalized natural reply that reflects the user's known preferences and history (do NOT just say you don't know).
- Only if the memory genuinely lacks information the question presupposes, acknowledge that you don't have it instead of fabricating.
Keep the reply focused (a few sentences).

Reply:"""

def fmt_dt(dt):
    return dt.strftime("%Y-%m-%d") if isinstance(dt, datetime) else ""

def session_text(s, speakers=None):
    lines = []
    for t in s["turns"]:
        sp = t.get("speaker") or t.get("role", "")
        lines.append(f"{sp}: {t.get('text') or t.get('content','')}")
    return "\n".join(lines)

# ---------------- Full context ----------------
class FullContext:
    name = "FullContext"
    def __init__(self):
        self.sessions = []
    def ingest(self, sessions):
        self.sessions = sessions
    def query(self, question, qdate):
        parts = []
        for s in self.sessions:
            parts.append(f"[Session {s['id']} | {fmt_dt(s['dt'])}]\n{session_text(s)}")
        return "\n\n".join(parts)

# ---------------- RAG ----------------
class RAG:
    name = "RAG"
    def __init__(self, chunk_chars=1200, topk=10):
        self.chunk_chars = chunk_chars
        self.topk = topk
        self.chunks = []
        self.embs = None
    def ingest(self, sessions):
        self.chunks = []
        for s in sessions:
            txt = session_text(s)
            date = fmt_dt(s["dt"])
            # chunk by characters with turn boundaries
            cur = ""
            for t in s["turns"]:
                sp = t.get("speaker") or t.get("role", "")
                line = f"{sp}: {t.get('text') or t.get('content','')}\n"
                if len(cur) + len(line) > self.chunk_chars and cur:
                    self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
                    cur = ""
                cur += line
            if cur.strip():
                self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
        if self.chunks:
            self.embs = embed.encode([c["text"] for c in self.chunks])
    def query(self, question, qdate):
        if not self.chunks:
            return "(no memory)"
        hits = embed.hybrid(question, [c["text"] for c in self.chunks], self.embs, k=self.topk)
        parts = [f"[{self.chunks[i]['date']} | session {self.chunks[i]['sid']}]\n{self.chunks[i]['text']}" for i, _ in hits]
        return "\n\n".join(parts)

# ---------------- Mem0 (reproduced two-phase) ----------------
MEM0_EXTRACT = """You are a Personal Information Organizer. Extract salient, self-contained facts about the speakers/users from the conversation below.
Each fact must be a single sentence, include the person's name when known, and resolve relative time references to absolute dates using the session date.
Session date: {date}
Conversation:
{conv}

Return ONLY a JSON object: {{"facts": ["fact1", "fact2", ...]}}. If nothing salient, return {{"facts": []}}."""

MEM0_UPDATE = """You are a smart memory manager. Given NEW facts extracted from one conversation session and EXISTING memories, decide ONE operation for EACH new fact:
- ADD: new information not present in existing memories.
- UPDATE: the new fact refines or replaces an existing memory (give the id to update and the merged text).
- DELETE: the new fact contradicts and invalidates an existing memory (give the id to delete).
- NOOP: the new fact is already captured.
Session date: {date}
NEW FACTS:
{facts}
EXISTING MEMORIES:
{existing}
Return ONLY JSON: {{"ops": [{{"fact": <index>, "action": "ADD|UPDATE|DELETE|NOOP", "id": <integer or null>, "text": "<memory text for ADD/UPDATE, else null>"}}]}}"""

class Mem0:
    name = "Mem0"
    def __init__(self, topk=10):
        self.topk = topk
        self.mem = []  # {id, text, date}
        self.embs = None
        self._next = 0
    def _reembed(self):
        self.embs = embed.encode([m["text"] for m in self.mem]) if self.mem else None
    def ingest(self, sessions):
        self.mem = []
        self._next = 0
        def ext(s):
            conv = session_text(s)
            date = fmt_dt(s["dt"])
            txt = llm.chat([{"role": "user", "content": MEM0_EXTRACT.format(date=date, conv=conv)}],
                           role="extract", max_tokens=1024, category="mem0_extract")
            d = llm.parse_json(txt) or {}
            facts = d.get("facts", []) if isinstance(d, dict) else []
            return [f.strip() for f in facts if isinstance(f, str) and f.strip()], date, conv
        with ThreadPoolExecutor(EX_WORKERS) as ex:
            extracted = list(ex.map(ext, sessions))
        for facts, date, conv in extracted:
            if not facts:
                continue
            # retrieve relevant existing memories for this session (batched update)
            if self.mem:
                hits = embed.hybrid(conv, [m["text"] for m in self.mem], self.embs, k=15)
                cand = [self.mem[i] for i, _ in hits]
                existing = "\n".join(f"id={m['id']}: {m['text']}" for m in cand)
            else:
                existing = "(none)"
            flist = "\n".join(f"[{i}] {f}" for i, f in enumerate(facts))
            utxt = llm.chat([{"role": "user", "content": MEM0_UPDATE.format(date=date, facts=flist, existing=existing)}],
                            role="extract", max_tokens=1536, category="mem0_update")
            ud = llm.parse_json(utxt) or {}
            ops = ud.get("ops", []) if isinstance(ud, dict) else []
            handled = set()
            for op in ops:
                if not isinstance(op, dict):
                    continue
                fi = op.get("fact")
                action = str(op.get("action", "ADD")).upper()
                mid = op.get("id")
                if not isinstance(fi, int) or not (0 <= fi < len(facts)):
                    continue
                handled.add(fi)
                f = facts[fi]
                if action == "NOOP":
                    continue
                if action == "DELETE" and isinstance(mid, int):
                    self.mem = [m for m in self.mem if m["id"] != mid]
                elif action == "UPDATE" and isinstance(mid, int):
                    newtext = op.get("text") or f
                    found = False
                    for m in self.mem:
                        if m["id"] == mid:
                            m["text"] = newtext; m["date"] = date; found = True
                    if not found:
                        self.mem.append({"id": self._next, "text": f, "date": date}); self._next += 1
                else:
                    self.mem.append({"id": self._next, "text": op.get("text") or f, "date": date}); self._next += 1
            # facts not covered by ops -> ADD
            for i, f in enumerate(facts):
                if i not in handled:
                    self.mem.append({"id": self._next, "text": f, "date": date}); self._next += 1
            self._reembed()
        self._reembed()
    def query(self, question, qdate):
        if not self.mem:
            return "(no memory)"
        hits = embed.hybrid(question, [m["text"] for m in self.mem], self.embs, k=self.topk)
        return "\n".join(f"- [{self.mem[i]['date']}] {self.mem[i]['text']}" for i, _ in hits)

# ---------------- TAVMem (ours) ----------------
TAV_EXTRACT = """Extract atomic, self-contained factual memories from the conversation. For EACH fact provide:
- "text": a single sentence stating the fact, including the person's name when known.
- "subject": the main person/entity the fact is about (a name or short noun).
- "event_date": the absolute date the event happened (YYYY-MM-DD) if stated or inferable from the session date; otherwise null.
Resolve relative time ("yesterday", "last week") to absolute dates using the session date.
Session date: {date}
Conversation:
{conv}

Return ONLY JSON: {{"facts": [{{"text": "...", "subject": "...", "event_date": "YYYY-MM-DD or null"}}]}}. If nothing salient, {{"facts": []}}."""

TAV_EXTRACT_RICH = """Extract ALL salient atomic factual memories from the conversation. Critical fidelity rules:
- Preserve EXACT names of people, places, books, movies, brands, and EXACT numbers/counts/titles. NEVER replace a specific name with a generic role (write "Rob", not "a colleague"; write "7", not "several").
- Capture relations explicitly (e.g. "Caroline recommended the book 'Becoming Nicole' to Melanie").
- For lists or enumerations, capture each item as its own fact or a complete list fact.
For EACH fact provide:
- "text": a single self-contained sentence stating the fact, including the person's name when known.
- "subject": the main person/entity the fact is about.
- "event_date": the absolute date (YYYY-MM-DD) the event happened if stated or inferable from the session date; otherwise null. Resolve relative time ("yesterday", "last week") using the session date.
Session date: {date}
Conversation:
{conv}
Return ONLY JSON: {{"facts": [{{"text": "...", "subject": "...", "event_date": "YYYY-MM-DD or null"}}]}}. If nothing salient, {{"facts": []}}."""

TAV_CONFLICT = """NEW memories from one session and candidate OLD memories are given. For each NEW memory, list which OLD indices it SUPERSEDES.
Supersede ONLY when they describe the SAME attribute of the SAME subject with a DIFFERENT, more recent value (e.g. changed job, city, preference, status). Do NOT supersede distinct events or complementary facts.
Session date: {date}
NEW:
{new}
OLD:
{old}
Return ONLY JSON: {{"links": [{{"new": <index>, "supersedes": [<old indices>]}}]}} (empty links if none)."""

TAV_ANALYZE = """Analyze the question to guide memory retrieval. Return ONLY JSON with:
- "intent": one of "lookup" (single fact), "temporal" (dates/order/duration), "update" (latest/current value of something that may have changed), "aggregate" (list/summary across many events), "preference" (likes/dislikes/opinion), "abstention" (likely unanswerable).
- "entities": key person names / nouns to search.
- "subqueries": 1-3 short search phrases covering different facets needed to answer.
Question: {q}"""

def _sort_sessions(sessions):
    return sorted(sessions, key=lambda s: (s.get("dt") or datetime.min))

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
    "he", "she", "it", "they", "we", "you", "i", "his", "her", "their", "our", "my", "your",
    "this", "that", "these", "those", "who", "what", "when", "where", "why", "how", "which",
    "user", "assistant", "not", "no", "yes", "but", "if", "so", "as", "about", "into", "over",
}

def _content_tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 2 and w not in _STOPWORDS]

def _extract_entities(text, subject=""):
    """Deterministic lightweight entity extractor for graph/subject bridging."""
    ents = set()
    if subject and subject.strip():
        ents.add(subject.strip().lower())
    # Capitalized multi-word phrases and proper nouns
    for m in re.findall(r"\b[A-Z][a-zA-Z0-9'’-]+(?:\s+[A-Z][a-zA-Z0-9'’-]+)*", text or ""):
        ml = m.strip().lower()
        if ml not in _STOPWORDS and len(ml) >= 2:
            ents.add(ml)
    # Quoted titles / numbers / years
    for m in re.findall(r"['\"]([^'\"]{2,40})['\"]", text or ""):
        ents.add(m.strip().lower())
    return ents

def _align_fact_turn(fact_text, turns_fmt):
    if not turns_fmt:
        return None
    ftoks = set(_content_tokens(fact_text))
    if not ftoks:
        return 0
    best_i, best_sc = 0, -1.0
    for idx, t in enumerate(turns_fmt):
        ttoks = set(_content_tokens(t))
        if not ttoks:
            continue
        inter = len(ftoks & ttoks)
        sc = inter / (len(ftoks) ** 0.5 * len(ttoks) ** 0.5 + 1e-9)
        if sc > best_sc:
            best_sc = sc
            best_i = idx
    return best_i

def _select_turn_window(e, query, anchor_turns, prov_chars):
    """Extract query- and fact-anchored turn window(s) within prov_chars."""
    turns_fmt = e.get("turns_fmt")
    if not turns_fmt or len(e["text"]) <= prov_chars:
        txt = e["text"]
        return txt if len(txt) <= prov_chars else txt[:prov_chars] + " ..."
    n = len(turns_fmt)
    qtoks = set(_content_tokens(query))
    scores = np.zeros(n, dtype=float)
    for idx, t in enumerate(turns_fmt):
        ttoks = set(_content_tokens(t))
        if qtoks and ttoks:
            scores[idx] += len(qtoks & ttoks) / (len(qtoks) ** 0.5 + 1.0)
    for a, w in anchor_turns.items():
        if 0 <= a < n:
            scores[a] += 1.5 * w
            if a - 1 >= 0:
                scores[a - 1] += 0.45 * w
            if a + 1 < n:
                scores[a + 1] += 0.45 * w

    # Pick up to 2 well-separated top anchor turns, expand each into contiguous turn spans
    order = list(np.argsort(-scores))
    seeds = []
    for idx in order:
        if all(abs(int(idx) - s) >= 4 for s in seeds):
            seeds.append(int(idx))
        if len(seeds) >= 2:
            break
    if not seeds:
        seeds = [0]

    def expand_seed(seed, budget):
        l = r = seed
        cur = turns_fmt[seed]
        if len(cur) > budget:
            # Find best local character window inside a very long turn
            low = cur.lower()
            pos = 0
            for qt in qtoks:
                p = low.find(qt)
                if p >= 0:
                    pos = max(0, p - budget // 3)
                    break
            snippet = cur[pos:pos + budget]
            prefix = "... " if pos > 0 else ""
            suffix = " ..." if pos + budget < len(cur) else ""
            return seed, seed, prefix + snippet + suffix
        used = len(cur)
        while True:
            cand_l = len(turns_fmt[l - 1]) + 1 if l - 1 >= 0 else 10**9
            cand_r = len(turns_fmt[r + 1]) + 1 if r + 1 < n else 10**9
            # Prefer expanding toward higher-scoring neighbor
            sc_l = scores[l - 1] if l - 1 >= 0 else -1
            sc_r = scores[r + 1] if r + 1 < n else -1
            moved = False
            if (sc_l >= sc_r or r + 1 >= n) and l - 1 >= 0 and used + cand_l <= budget:
                l -= 1; used += cand_l; moved = True
            elif r + 1 < n and used + cand_r <= budget:
                r += 1; used += cand_r; moved = True
            elif l - 1 >= 0 and used + cand_l <= budget:
                l -= 1; used += cand_l; moved = True
            if not moved:
                break
        return l, r, "\n".join(turns_fmt[l:r + 1])

    if len(seeds) == 1 or scores[seeds[1]] < 0.35 * max(scores[seeds[0]], 1e-6):
        l, r, txt = expand_seed(seeds[0], prov_chars)
        return txt
    # Two distinct regions inside the session
    b1 = int(prov_chars * 0.62)
    b2 = prov_chars - b1 - 6
    l1, r1, t1 = expand_seed(seeds[0], b1)
    l2, r2, t2 = expand_seed(seeds[1], max(300, b2))
    # Merge if overlapping/adjacent
    if not (r1 + 1 < l2 or r2 + 1 < l1):
        lo, hi = min(l1, l2), max(r1, r2)
        out = []
        tot = 0
        for idx in range(lo, hi + 1):
            piece = turns_fmt[idx]
            if tot + len(piece) + 1 > prov_chars:
                break
            out.append(piece); tot += len(piece) + 1
        return "\n".join(out) if out else t1
    spans = sorted([(l1, t1), (l2, t2)], key=lambda x: x[0])
    return f"{spans[0][1]}\n...\n{spans[1][1]}"

class TAVMem:
    name = "TAVMem"
    def __init__(self, topk_facts=24, topk_epi=6, expand=6, conflict=True, adaptive=True,
                 provenance=True, prov_chars=1400, rich=False, premise_check=False,
                 full_raw_order=False, turn_window=False, per_fact_conflict=False,
                 chain_closure=False, subject_expand=False, subject_expand_k=12,
                 temporal_boost=False, sort_by_event=False, explicit_ids=False,
                 chunk_prov=False, k_chunks=24, chunk_chars=1200, anchor_beta=0.22,
                 ppr_rank=False, alpha_ppr=0.85, ppr_weight=0.45):
        self.topk_facts = topk_facts
        self.topk_epi = topk_epi
        self.expand = expand
        self.conflict = conflict
        self.adaptive = adaptive
        self.provenance = provenance
        self.prov_chars = prov_chars
        self.rich = rich
        self.premise_check = premise_check
        self.full_raw_order = full_raw_order
        self.turn_window = turn_window
        self.per_fact_conflict = per_fact_conflict
        self.chain_closure = chain_closure
        self.subject_expand = subject_expand
        self.subject_expand_k = subject_expand_k
        self.temporal_boost = temporal_boost
        self.sort_by_event = sort_by_event
        self.explicit_ids = explicit_ids
        self.chunk_prov = chunk_prov
        self.k_chunks = k_chunks
        self.chunk_chars = chunk_chars
        self.anchor_beta = anchor_beta
        self.ppr_rank = ppr_rank
        self.alpha_ppr = alpha_ppr
        self.ppr_weight = ppr_weight
        self.facts = []   # {id,text,subject,event_date,session_date,sid,turn_idx,version,superseded_by}
        self.episodes = []  # {sid,date,text,turns,turns_fmt}
        self.chunks = []  # {sid,date,text,turn_start,turn_end}
        self.femb = None
        self.eemb = None
        self.cemb = None
        self.fidx = None
        self.eidx = None
        self.cidx = None
        self.G = None
        self.ent_nodes = []
        self._next = 0

    def ingest(self, sessions):
        self.facts = []; self.episodes = []; self.chunks = []; self._next = 0
        sessions = _sort_sessions(sessions)
        def ext(s):
            conv = session_text(s)
            date = fmt_dt(s["dt"])
            prompt = (TAV_EXTRACT_RICH if self.rich else TAV_EXTRACT).format(date=date, conv=conv)
            txt = llm.chat([{"role": "user", "content": prompt}],
                           role="extract", max_tokens=2048, category="tav_extract")
            d = llm.parse_json(txt) or {}
            raw = d.get("facts", []) if isinstance(d, dict) else []
            turns_fmt = []
            for t in s["turns"]:
                sp = t.get("speaker") or t.get("role", "")
                turns_fmt.append(f"{sp}: {t.get('text') or t.get('content','')}")
            return raw, s, date, conv, turns_fmt
        with ThreadPoolExecutor(EX_WORKERS) as ex:
            extracted = list(ex.map(ext, sessions))
        for raw, s, date, conv, turns_fmt in extracted:
            self.episodes.append({"sid": s["id"], "date": date, "text": conv, "turns": s["turns"], "turns_fmt": turns_fmt})
            if self.chunk_prov:
                cur = ""
                t_start = 0
                for tidx, line in enumerate(turns_fmt):
                    piece = line + "\n"
                    if len(cur) + len(piece) > self.chunk_chars and cur:
                        self.chunks.append({"sid": s["id"], "date": date, "text": cur.strip(),
                                            "turn_start": t_start, "turn_end": tidx - 1})
                        cur = ""
                        t_start = tidx
                    cur += piece
                if cur.strip():
                    self.chunks.append({"sid": s["id"], "date": date, "text": cur.strip(),
                                        "turn_start": t_start, "turn_end": max(t_start, len(turns_fmt) - 1)})
            newfacts = []
            for f in raw:
                if isinstance(f, str):
                    f = {"text": f, "subject": "", "event_date": None}
                if not isinstance(f, dict) or not f.get("text"):
                    continue
                ftext = f["text"].strip()
                tidx = _align_fact_turn(ftext, turns_fmt) if (self.turn_window or self.chunk_prov) else None
                rec = {"id": self._next, "text": ftext, "subject": (f.get("subject") or "").strip(),
                       "event_date": f.get("event_date"), "session_date": date, "sid": s["id"],
                       "turn_idx": tidx, "version": 1, "superseded_by": None}
                self._next += 1
                newfacts.append(rec)
            # batched conflict / version linking per session
            if self.conflict and self.facts and newfacts:
                femb = embed.encode([m["text"] for m in self.facts])
                if self.per_fact_conflict:
                    fidx = embed.HybridIndex([m["text"] for m in self.facts], femb)
                    cand_scores = {}
                    for nf in newfacts:
                        for i, sc in fidx.search(nf["text"], k=4):
                            if sc > 0.52:
                                cand_scores[i] = max(cand_scores.get(i, 0.0), sc)
                    top_cand = sorted(cand_scores.items(), key=lambda x: -x[1])[:16]
                    cand = [self.facts[i] for i, _ in top_cand]
                else:
                    hits = embed.hybrid(conv, [m["text"] for m in self.facts], femb, k=20)
                    cand = [self.facts[i] for i, sc in hits if sc > 0.45]
                if cand:
                    old = "\n".join(f"[{j}] (date {m['session_date']}): {m['text']}" for j, m in enumerate(cand))
                    new = "\n".join(f"[{i}] {nf['text']}" for i, nf in enumerate(newfacts))
                    ctxt = llm.chat([{"role": "user", "content": TAV_CONFLICT.format(date=date, new=new, old=old)}],
                                    role="extract", max_tokens=1024, category="tav_conflict")
                    cd = llm.parse_json(ctxt) or {}
                    links = cd.get("links", []) if isinstance(cd, dict) else []
                    for lk in links:
                        if not isinstance(lk, dict):
                            continue
                        ni = lk.get("new")
                        if not isinstance(ni, int) or not (0 <= ni < len(newfacts)):
                            continue
                        nf = newfacts[ni]
                        for j in lk.get("supersedes", []):
                            if isinstance(j, int) and 0 <= j < len(cand):
                                oldrec = cand[j]
                                if oldrec["superseded_by"] is None:
                                    oldrec["superseded_by"] = nf["id"]
                                    nf["version"] = max(nf["version"], oldrec["version"] + 1)
            self.facts.extend(newfacts)
        self.femb = embed.encode([m["text"] for m in self.facts]) if self.facts else None
        self.eemb = embed.encode([e["text"] for e in self.episodes]) if self.episodes else None
        self.fidx = embed.HybridIndex([m["text"] for m in self.facts], self.femb) if self.facts else None
        self.eidx = embed.HybridIndex([e["text"] for e in self.episodes], self.eemb) if self.episodes else None
        if self.chunk_prov and self.chunks:
            self.cemb = embed.encode([c["text"] for c in self.chunks])
            self.cidx = embed.HybridIndex([c["text"] for c in self.chunks], self.cemb)
        self.G = None
        self.ent_nodes = []
        if self.ppr_rank and self.facts:
            G = nx.Graph()
            ent_deg = defaultdict(int)
            f_ents_list = []
            for m in self.facts:
                ents = _extract_entities(m["text"], m.get("subject", ""))
                f_ents_list.append(ents)
                for e in ents:
                    ent_deg[e] += 1
            for pos, (m, ents) in enumerate(zip(self.facts, f_ents_list)):
                fn = f"f:{pos}"
                G.add_node(fn)
                for e in ents:
                    en = f"e:{e}"
                    G.add_edge(fn, en, weight=float(1.0 / np.log1p(ent_deg[e])))
            self.G = G
            self.ent_nodes = list(ent_deg.keys())

    def _analyze(self, question):
        if not self.adaptive:
            return {"intent": "lookup", "entities": [], "subqueries": [question]}
        txt = llm.chat([{"role": "user", "content": TAV_ANALYZE.format(q=question)}],
                       role="extract", max_tokens=256, category="tav_analyze")
        d = llm.parse_json(txt)
        if not isinstance(d, dict):
            return {"intent": "lookup", "entities": [], "subqueries": [question]}
        d.setdefault("intent", "lookup"); d.setdefault("entities", []); d.setdefault("subqueries", [question])
        if not d["subqueries"]:
            d["subqueries"] = [question]
        return d

    def _temporal_years_months(self, question):
        years = set(re.findall(r"\b(20\d{2}|19\d{2})\b", question or ""))
        months_map = {
            "january": "01", "jan": "01", "february": "02", "feb": "02", "march": "03", "mar": "03",
            "april": "04", "apr": "04", "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
            "august": "08", "aug": "08", "september": "09", "sep": "09", "sept": "09",
            "october": "10", "oct": "10", "november": "11", "nov": "11", "december": "12", "dec": "12",
        }
        qlow = (question or "").lower()
        months = {v for k, v in months_map.items() if re.search(rf"\b{k}\b", qlow)}
        return years, months

    def query(self, question, qdate):
        if not self.facts and not self.episodes:
            return "(no memory)"
        a = self._analyze(question)
        intent = a["intent"]
        queries = [question] + list(a["subqueries"])[:3]
        if not self.adaptive:
            queries = [question]

        # Retrieve facts
        fact_scores = {}
        all_f_scores = None
        if self.fidx is not None:
            for qi, q in enumerate(queries):
                sc_vec = self.fidx.score_all(q, alpha=0.5)
                if qi == 0 and self.ppr_rank and self.G is not None and self.G.number_of_edges() > 0:
                    pers = {}
                    for pos in np.argsort(-sc_vec)[:12]:
                        pers[f"f:{int(pos)}"] = float(sc_vec[pos]) + 1e-4
                    q_ents = _extract_entities(q)
                    qlow = q.lower()
                    for e in self.ent_nodes:
                        if e in q_ents or (len(e) >= 4 and e in qlow):
                            pers[f"e:{e}"] = pers.get(f"e:{e}", 0.0) + 1.0
                    if pers:
                        try:
                            ppr = nx.pagerank(self.G, alpha=self.alpha_ppr, personalization=pers, weight="weight", max_iter=300, tol=1e-4)
                        except nx.PowerIterationFailedConvergence:
                            ppr = nx.pagerank(self.G, alpha=self.alpha_ppr, personalization=pers, weight="weight", max_iter=500, tol=1e-2)
                        ppr_vec = np.array([ppr.get(f"f:{pos}", 0.0) for pos in range(len(self.facts))], dtype=float)
                        sc_vec = (1.0 - self.ppr_weight) * sc_vec + self.ppr_weight * embed._norm(ppr_vec)
                if qi == 0:
                    all_f_scores = sc_vec.copy()
                top_idx = np.argsort(-sc_vec)[:self.topk_facts]
                for i in top_idx:
                    fact_scores[int(i)] = max(fact_scores.get(int(i), 0.0), float(sc_vec[i]))

        # Optional temporal constraint soft boost
        if self.temporal_boost and all_f_scores is not None:
            yrs, mos = self._temporal_years_months(question)
            if yrs or mos:
                for i, m in enumerate(self.facts):
                    dt_str = (m.get("event_date") or m.get("session_date") or "")
                    bonus = 0.0
                    if yrs and any(dt_str.startswith(y) for y in yrs):
                        bonus += 0.08
                    if mos and any(f"-{mo}-" in dt_str or f"-{mo}" == dt_str[4:7] for mo in mos):
                        bonus += 0.08
                    if bonus > 0:
                        all_f_scores[i] += bonus
                top_idx = np.argsort(-all_f_scores)[:self.topk_facts]
                for i in top_idx:
                    fact_scores[int(i)] = max(fact_scores.get(int(i), 0.0), float(all_f_scores[i]))

        # Episode retrieval
        epi_scores = {}
        if self.eidx is not None:
            for q in queries[:2]:
                for i, sc in self.eidx.search(q, k=self.topk_epi):
                    epi_scores[i] = max(epi_scores.get(i, 0.0), sc)

        ranked_f = sorted(fact_scores.items(), key=lambda x: -x[1])
        cap = self.topk_facts + 12 if intent == "aggregate" else self.topk_facts
        ranked_f = ranked_f[:cap]

        # Subject-bridged 1-hop associative expansion
        selected_idx = {i: sc for i, sc in ranked_f}
        if self.subject_expand and self.facts and all_f_scores is not None:
            q_ents = _extract_entities(question)
            seed_subs = set()
            seed_ents = set(q_ents)
            for i, _ in ranked_f[:12]:
                m = self.facts[i]
                if m.get("subject"):
                    seed_subs.add(m["subject"].lower())
                seed_ents.update(_extract_entities(m["text"], m.get("subject", "")))
            # Score non-selected facts that share a subject or bridge entity with seeds/query
            bridge_cands = []
            for i, m in enumerate(self.facts):
                if i in selected_idx:
                    continue
                ms = (m.get("subject") or "").lower()
                f_ents = _extract_entities(m["text"], ms)
                # Require either query entity match or non-trivial multi-hop entity overlap with seeds
                q_ov = len(q_ents & f_ents)
                s_ov = len((seed_ents - seed_subs) & f_ents)
                subj_hit = 1 if (ms and ms in seed_subs) else 0
                if q_ov > 0 or (subj_hit and s_ov > 0) or s_ov >= 2:
                    bsc = float(all_f_scores[i]) + 0.12 * q_ov + 0.07 * min(s_ov, 3) + 0.04 * subj_hit
                    bridge_cands.append((i, bsc))
            bridge_cands.sort(key=lambda x: -x[1])
            for i, bsc in bridge_cands[:self.subject_expand_k]:
                selected_idx[i] = bsc

        # Bidirectional Version-Chain Closure
        id_to_idx = {m["id"]: idx for idx, m in enumerate(self.facts)}
        by_id = {m["id"]: m for m in self.facts}
        preds = defaultdict(list)
        for m in self.facts:
            if m["superseded_by"] is not None:
                preds[m["superseded_by"]].append(m["id"])

        has_version_chain = False
        if self.chain_closure and self.facts:
            queue = [self.facts[i]["id"] for i in list(selected_idx.keys())]
            visited = set(queue)
            added = 0
            while queue and added < 16:
                fid = queue.pop(0)
                rec = by_id.get(fid)
                if not rec:
                    continue
                neighbors = []
                if rec["superseded_by"] is not None:
                    neighbors.append(rec["superseded_by"])
                    has_version_chain = True
                for pid in preds.get(fid, []):
                    neighbors.append(pid)
                    has_version_chain = True
                for nid in neighbors:
                    if nid not in visited and nid in id_to_idx:
                        visited.add(nid)
                        nidx = id_to_idx[nid]
                        if nidx not in selected_idx:
                            selected_idx[nidx] = 0.01
                            added += 1
                        queue.append(nid)
        else:
            has_version_chain = any(
                self.facts[i]["superseded_by"] is not None or self.facts[i]["version"] > 1
                for i in selected_idx
            )

        # Preserve retrieval rank for provenance session prioritization (highest-scored facts first)
        ranked_for_prov = sorted(selected_idx.items(), key=lambda x: -x[1])
        chosen_sids = []
        anchor_turns_by_sid = defaultdict(dict)
        for i, sc in ranked_for_prov:
            m = self.facts[i]
            sid = m["sid"]
            if sid not in chosen_sids:
                chosen_sids.append(sid)
            if m.get("turn_idx") is not None:
                tidx = m["turn_idx"]
                anchor_turns_by_sid[sid][tidx] = max(anchor_turns_by_sid[sid].get(tidx, 0.0), max(sc, 0.25))

        # Chronological sorting of selected facts
        if self.sort_by_event:
            selected = sorted(
                selected_idx.items(),
                key=lambda x: (
                    self.facts[x[0]].get("event_date") or self.facts[x[0]]["session_date"] or "9999-99-99",
                    self.facts[x[0]]["session_date"] or "9999-99-99",
                    self.facts[x[0]]["id"],
                ),
            )
        else:
            selected = sorted(selected_idx.items(), key=lambda x: (self.facts[x[0]]["session_date"], -x[1]))

        fact_lines = []
        for i, sc in selected:
            m = self.facts[i]
            if m["superseded_by"] is None:
                status = "CURRENT"
            else:
                nxt = by_id.get(m["superseded_by"])
                nxt_dt = f" on {nxt['session_date']}" if (self.chain_closure and nxt and nxt.get("session_date")) else ""
                status = f"SUPERSEDED by newer memory #{m['superseded_by']}{nxt_dt}"
            ed = f" (event date: {m['event_date']})" if m.get("event_date") else ""
            if self.explicit_ids or self.chain_closure:
                fact_lines.append(f"- [#{m['id']} | {m['session_date']}]{ed} {m['text']}  [{status}]")
            else:
                fact_lines.append(f"- [{m['session_date']}]{ed} {m['text']}  [{status}]")

        # Provenance expansion: raw episode windows or fact-anchored turn-chunks
        epi_parts = []
        if self.full_raw_order:
            for e in self.episodes:
                epi_parts.append(f"[Session {e['sid']} | {e['date']}]\n{e['text']}")
        elif self.provenance and self.chunk_prov and self.cidx is not None:
            cscores = self.cidx.score_all(question, alpha=0.5).copy()
            # Boost chunks anchored to retrieved semantic facts (dual-granularity link)
            sid_boost = {}
            for i, sc in ranked_for_prov[:self.topk_facts]:
                m = self.facts[i]
                sid = m["sid"]
                sid_boost[sid] = max(sid_boost.get(sid, 0.0), float(sc))
            for ci, ch in enumerate(self.chunks):
                sb = sid_boost.get(ch["sid"], 0.0)
                if sb > 0:
                    cscores[ci] += 0.45 * self.anchor_beta * sb
                anchors = anchor_turns_by_sid.get(ch["sid"])
                if anchors:
                    hit_w = max((w for t, w in anchors.items() if ch["turn_start"] <= t <= ch["turn_end"]), default=0.0)
                    if hit_w > 0:
                        cscores[ci] += self.anchor_beta * hit_w
            top_c = [int(i) for i in np.argsort(-cscores)[:self.k_chunks]]
            # Sort selected chunks chronologically by session date, sid, and turn position
            top_c.sort(key=lambda ci: (self.chunks[ci]["date"] or "9999-99-99",
                                       int(m.group(1)) if (m := re.search(r"(\d+)$", str(self.chunks[ci]["sid"]))) else 0,
                                       str(self.chunks[ci]["sid"]),
                                       self.chunks[ci]["turn_start"]))
            for ci in top_c:
                ch = self.chunks[ci]
                epi_parts.append(f"[Session {ch['sid']} | {ch['date']}]\n{ch['text']}")
        elif self.provenance:
            epi_idx = {e["sid"]: k for k, e in enumerate(self.episodes)}
            seen = set()
            order = [epi_idx[s] for s in chosen_sids if s in epi_idx]
            order += [i for i, _ in sorted(epi_scores.items(), key=lambda x: -x[1])]
            for ei in order:
                if ei in seen:
                    continue
                seen.add(ei)
                e = self.episodes[ei]
                if self.turn_window:
                    txt = _select_turn_window(e, question, anchor_turns_by_sid.get(e["sid"], {}), self.prov_chars)
                else:
                    txt = e["text"]
                    if len(txt) > self.prov_chars:
                        txt = txt[:self.prov_chars] + " ..."
                epi_parts.append(f"[Session {e['sid']} | {e['date']}]\n{txt}")
                if len(epi_parts) >= self.expand:
                    break

        if self.full_raw_order:
            ctx = "Conversation history:\n" + "\n\n".join(epi_parts)
            ctx += "\n\nStructured facts (chronological, with version status):\n" + "\n".join(fact_lines)
        else:
            ctx = "Facts (chronological memory, with version status):\n" + "\n".join(fact_lines)
            if epi_parts:
                ctx += "\n\nSupporting conversation excerpts:\n" + "\n\n".join(epi_parts)
        if intent == "update" or (self.chain_closure and has_version_chain):
            ctx += "\n\nNote: Facts marked [SUPERSEDED by #id] were later updated; prefer the CURRENT (latest) version for current-state questions and earlier versions for past-state questions."
        if self.premise_check:
            chk = llm.chat([{"role": "user", "content": f"""Answer ONLY JSON {{"supported": true}} or {{"supported": false}}. supported=false ONLY if the main entity/event the question asks about is COMPLETELY ABSENT from the context. If it is present even partially or indirectly, supported=true.
QUESTION: {question}
CONTEXT (truncated): {ctx[:6000]}"""}], role="extract", max_tokens=64, category="tav_premise")
            cd = llm.parse_json(chk) or {}
            if isinstance(cd, dict) and cd.get("supported") is False:
                ctx += "\n\nNOTE: The premise of this question is NOT supported by the memory. Reply exactly: I don't know."
        return ctx


# ---------------- A-Mem (Xu et al., NeurIPS 2025 inspired Zettelkasten note linking) ----------------
AMEM_NOTE_PROMPT = """Convert the conversation below into atomic Zettelkasten memory notes.
For each salient piece of information, produce:
- "content": concise self-contained factual sentence with exact names, numbers, and resolved dates using the session date.
- "keywords": 2-4 key entities or concepts.
- "tags": 1-3 short topic tags.
- "context": brief situational context (1 phrase).
Session date: {date}
Conversation:
{conv}
Return ONLY JSON: {{"notes": [{{"content": "...", "keywords": ["..."], "tags": ["..."], "context": "..."}}]}}. If nothing salient, {{"notes": []}}."""

AMEM_LINK_PROMPT = """You are organizing a Zettelkasten memory network. Given NEW notes and candidate EXISTING notes, decide which existing notes are semantically related or form a reasoning chain with each new note.
NEW NOTES:
{new}
EXISTING NOTES:
{old}
Return ONLY JSON: {{"links": [{{"new": <index>, "targets": [<old_ids>]}}]}}."""

class AMem:
    name = "AMem"
    def __init__(self, topk=24, link_expand=16, raw_chunks=0, chunk_chars=1200):
        self.topk = topk
        self.link_expand = link_expand
        self.raw_chunks = raw_chunks
        self.chunk_chars = chunk_chars
        self.notes = []  # {id, date, content, keywords, tags, context, links:set, repr}
        self.nidx = None
        self.chunks = []
        self.cidx = None
        self._next = 0

    def ingest(self, sessions):
        self.notes = []; self.chunks = []; self._next = 0
        sessions = _sort_sessions(sessions)
        def ext(s):
            conv = session_text(s)
            date = fmt_dt(s["dt"])
            txt = llm.chat([{"role": "user", "content": AMEM_NOTE_PROMPT.format(date=date, conv=conv)}],
                           role="extract", max_tokens=2048, category="amem_extract")
            d = llm.parse_json(txt) or {}
            raw = d.get("notes", []) if isinstance(d, dict) else []
            return raw, s, date, conv
        with ThreadPoolExecutor(EX_WORKERS) as ex:
            extracted = list(ex.map(ext, sessions))
        for raw, s, date, conv in extracted:
            if self.raw_chunks > 0:
                cur = ""
                for t in s["turns"]:
                    sp = t.get("speaker") or t.get("role", "")
                    line = f"{sp}: {t.get('text') or t.get('content','')}\n"
                    if len(cur) + len(line) > self.chunk_chars and cur:
                        self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
                        cur = ""
                    cur += line
                if cur.strip():
                    self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
            newnotes = []
            for item in raw:
                if not isinstance(item, dict) or not item.get("content"):
                    continue
                kw = [str(k) for k in item.get("keywords", []) if k]
                tg = [str(k) for k in item.get("tags", []) if k]
                ctx = str(item.get("context", "")).strip()
                rep = f"{item['content'].strip()} | keywords: {', '.join(kw)} | tags: {', '.join(tg)} | {ctx}"
                rec = {"id": self._next, "date": date, "content": item["content"].strip(),
                       "keywords": kw, "tags": tg, "context": ctx, "links": set(), "repr": rep}
                self._next += 1
                newnotes.append(rec)
            if self.notes and newnotes:
                nemb = embed.encode([n["repr"] for n in self.notes])
                hits = embed.hybrid(conv, [n["repr"] for n in self.notes], nemb, k=15)
                cand = [self.notes[i] for i, sc in hits if sc > 0.35]
                if cand:
                    old_s = "\n".join(f"[{j}] ({m['date']}): {m['repr']}" for j, m in enumerate(cand))
                    new_s = "\n".join(f"[{i}] {nn['repr']}" for i, nn in enumerate(newnotes))
                    ltxt = llm.chat([{"role": "user", "content": AMEM_LINK_PROMPT.format(new=new_s, old=old_s)}],
                                    role="extract", max_tokens=768, category="amem_link")
                    ld = llm.parse_json(ltxt) or {}
                    for lk in ld.get("links", []) if isinstance(ld, dict) else []:
                        if not isinstance(lk, dict):
                            continue
                        ni = lk.get("new")
                        if isinstance(ni, int) and 0 <= ni < len(newnotes):
                            for j in lk.get("targets", []):
                                if isinstance(j, int) and 0 <= j < len(cand):
                                    newnotes[ni]["links"].add(cand[j]["id"])
                                    cand[j]["links"].add(newnotes[ni]["id"])
            self.notes.extend(newnotes)
        if self.notes:
            nemb = embed.encode([n["repr"] for n in self.notes])
            self.nidx = embed.HybridIndex([n["repr"] for n in self.notes], nemb)
        if self.chunks:
            cemb = embed.encode([c["text"] for c in self.chunks])
            self.cidx = embed.HybridIndex([c["text"] for c in self.chunks], cemb)

    def query(self, question, qdate):
        if not self.notes:
            return "(no memory)"
        scores = self.nidx.score_all(question, alpha=0.5)
        top_idx = [int(i) for i in np.argsort(-scores)[:self.topk]]
        chosen = set(top_idx)
        by_id = {n["id"]: idx for idx, n in enumerate(self.notes)}
        nbr_cands = set()
        for idx in top_idx:
            for lid in self.notes[idx]["links"]:
                if lid in by_id and by_id[lid] not in chosen:
                    nbr_cands.add(by_id[lid])
        nbr_ranked = sorted(nbr_cands, key=lambda i: -float(scores[i]))[:self.link_expand]
        chosen.update(nbr_ranked)
        ordered = sorted(chosen, key=lambda i: (self.notes[i]["date"], -float(scores[i])))
        lines = [f"- [{self.notes[i]['date']}] {self.notes[i]['content']} (tags: {', '.join(self.notes[i]['tags'])})" for i in ordered]
        out = "Memory notes:\n" + "\n".join(lines)
        if self.raw_chunks > 0 and self.cidx is not None:
            chits = self.cidx.search(question, k=self.raw_chunks)
            parts = [f"[{self.chunks[i]['date']} | session {self.chunks[i]['sid']}]\n{self.chunks[i]['text']}" for i, _ in chits]
            out += "\n\nConversation chunks:\n" + "\n\n".join(parts)
        return out


# ---------------- HippoRAG-Graph (Gutiérrez et al., NeurIPS 2024 inspired Entity-Fact PPR) ----------------
class HippoRAGMem:
    name = "HippoRAG"
    def __init__(self, topk_facts=60, raw_chunks=0, chunk_chars=1200, alpha_ppr=0.85):
        self.topk_facts = topk_facts
        self.raw_chunks = raw_chunks
        self.chunk_chars = chunk_chars
        self.alpha_ppr = alpha_ppr
        self.facts = []
        self.fidx = None
        self.chunks = []
        self.cidx = None
        self.G = None
        self.ent_nodes = []

    def ingest(self, sessions):
        self.facts = []; self.chunks = []; self._next = 0
        sessions = _sort_sessions(sessions)
        def ext(s):
            conv = session_text(s)
            date = fmt_dt(s["dt"])
            txt = llm.chat([{"role": "user", "content": TAV_EXTRACT_RICH.format(date=date, conv=conv)}],
                           role="extract", max_tokens=2048, category="tav_extract")
            d = llm.parse_json(txt) or {}
            raw = d.get("facts", []) if isinstance(d, dict) else []
            return raw, s, date
        with ThreadPoolExecutor(EX_WORKERS) as ex:
            extracted = list(ex.map(ext, sessions))
        fid = 0
        for raw, s, date in extracted:
            if self.raw_chunks > 0:
                cur = ""
                for t in s["turns"]:
                    sp = t.get("speaker") or t.get("role", "")
                    line = f"{sp}: {t.get('text') or t.get('content','')}\n"
                    if len(cur) + len(line) > self.chunk_chars and cur:
                        self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
                        cur = ""
                    cur += line
                if cur.strip():
                    self.chunks.append({"text": cur.strip(), "date": date, "sid": s["id"]})
            for f in raw:
                if isinstance(f, str):
                    f = {"text": f, "subject": "", "event_date": None}
                if not isinstance(f, dict) or not f.get("text"):
                    continue
                ftext = f["text"].strip()
                subj = (f.get("subject") or "").strip()
                ents = _extract_entities(ftext, subj)
                self.facts.append({"id": fid, "text": ftext, "subject": subj, "event_date": f.get("event_date"),
                                   "date": date, "sid": s["id"], "entities": ents})
                fid += 1
        # Build entity-fact bipartite graph with inverse-degree weighting
        G = nx.Graph()
        ent_deg = defaultdict(int)
        for f in self.facts:
            for e in f["entities"]:
                ent_deg[e] += 1
        for f in self.facts:
            fn = f"f:{f['id']}"
            G.add_node(fn)
            for e in f["entities"]:
                en = f"e:{e}"
                w = 1.0 / np.log1p(ent_deg[e])
                G.add_edge(fn, en, weight=float(w))
        self.G = G
        self.ent_nodes = list(ent_deg.keys())
        if self.facts:
            femb = embed.encode([f["text"] for f in self.facts])
            self.fidx = embed.HybridIndex([f["text"] for f in self.facts], femb)
        if self.chunks:
            cemb = embed.encode([c["text"] for c in self.chunks])
            self.cidx = embed.HybridIndex([c["text"] for c in self.chunks], cemb)

    def query(self, question, qdate):
        if not self.facts:
            return "(no memory)"
        f_scores = self.fidx.score_all(question, alpha=0.5)
        pers = {}
        top_seed = np.argsort(-f_scores)[:12]
        for i in top_seed:
            pers[f"f:{int(i)}"] = float(f_scores[i]) + 1e-4
        q_ents = _extract_entities(question)
        qlow = question.lower()
        for e in self.ent_nodes:
            if e in q_ents or (len(e) >= 4 and e in qlow):
                pers[f"e:{e}"] = pers.get(f"e:{e}", 0.0) + 1.0
        if pers and self.G.number_of_edges() > 0:
            try:
                ppr = nx.pagerank(self.G, alpha=self.alpha_ppr, personalization=pers, weight="weight", max_iter=300, tol=1e-4)
            except nx.PowerIterationFailedConvergence:
                ppr = nx.pagerank(self.G, alpha=self.alpha_ppr, personalization=pers, weight="weight", max_iter=500, tol=1e-2)
            ppr_vec = np.array([ppr.get(f"f:{i}", 0.0) for i in range(len(self.facts))], dtype=float)
            ppr_norm = embed._norm(ppr_vec)
            comb = 0.55 * f_scores + 0.45 * ppr_norm
        else:
            comb = f_scores
        top_idx = sorted([int(i) for i in np.argsort(-comb)[:self.topk_facts]],
                         key=lambda i: (self.facts[i].get("event_date") or self.facts[i]["date"], -float(comb[i])))
        lines = []
        for i in top_idx:
            f = self.facts[i]
            ed = f" (event date: {f['event_date']})" if f.get("event_date") else ""
            lines.append(f"- [{f['date']}]{ed} {f['text']}")
        out = "Graph-retrieved facts (chronological):\n" + "\n".join(lines)
        if self.raw_chunks > 0 and self.cidx is not None:
            chits = self.cidx.search(question, k=self.raw_chunks)
            parts = [f"[{self.chunks[i]['date']} | session {self.chunks[i]['sid']}]\n{self.chunks[i]['text']}" for i, _ in chits]
            out += "\n\nSupporting conversation chunks:\n" + "\n\n".join(parts)
        return out

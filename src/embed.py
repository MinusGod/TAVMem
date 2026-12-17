"""Dense embedding cache (all-MiniLM-L6-v2) and hybrid BM25/vector retrieval."""

import hashlib
import os
import sqlite3
import threading
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "results", "embed_cache.db")
os.makedirs(os.path.dirname(DB), exist_ok=True)
EMBED_MODEL_NAME = os.environ.get("TAVMEM_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_db_lock = threading.RLock()
_conn_single = None
_model = None
_lock = threading.Lock()


def _conn():
    global _conn_single
    with _db_lock:
        if _conn_single is None:
            _conn_single = sqlite3.connect(DB, timeout=120, check_same_thread=False)
            _conn_single.execute("PRAGMA journal_mode=WAL")
            _conn_single.execute("PRAGMA busy_timeout=120000")
            _conn_single.execute("CREATE TABLE IF NOT EXISTS emb (h TEXT PRIMARY KEY, v BLOB)")
            _conn_single.commit()
    return _conn_single


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def encode(texts):
    c = _conn()
    hs = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    out = [None] * len(texts)
    miss = []
    with _db_lock:
        for i, h in enumerate(hs):
            row = c.execute("SELECT v FROM emb WHERE h=?", (h,)).fetchone()
            if row:
                out[i] = np.frombuffer(row[0], dtype=np.float32)
            else:
                miss.append(i)
    if miss:
        m = _get_model()
        with _lock:
            vecs = m.encode(
                [texts[i] for i in miss],
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=False,
            )
        with _db_lock:
            for k, i in enumerate(miss):
                v = vecs[k].astype(np.float32)
                out[i] = v
                c.execute("INSERT OR REPLACE INTO emb VALUES (?,?)", (hs[i], v.tobytes()))
            c.commit()
    return np.stack(out)


def _norm(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-9)


class HybridIndex:
    """Reusable BM25Okapi + dense vector hybrid index for fast repeated queries."""

    def __init__(self, texts, embs=None):
        from rank_bm25 import BM25Okapi

        self.texts = list(texts)
        self.embs = np.asarray(embs) if embs is not None else (encode(self.texts) if self.texts else None)
        self.bm = BM25Okapi([t.lower().split() for t in self.texts]) if self.texts else None

    def score_all(self, query, alpha=0.5):
        if not self.texts:
            return np.array([], dtype=float)
        bs = self.bm.get_scores(query.lower().split())
        qv = encode([query])[0]
        vs = self.embs @ qv
        return alpha * _norm(vs) + (1 - alpha) * _norm(bs)

    def search(self, query, k=10, alpha=0.5):
        if not self.texts:
            return []
        sc = self.score_all(query, alpha=alpha)
        idx = np.argsort(-sc)[:k]
        return [(int(i), float(sc[i])) for i in idx]


def hybrid(query, texts, embs, k=10, alpha=0.5):
    if not texts:
        return []
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([t.lower().split() for t in texts])
    bs = bm.get_scores(query.lower().split())
    qv = encode([query])[0]
    vs = np.asarray(embs) @ qv
    score = alpha * _norm(vs) + (1 - alpha) * _norm(bs)
    idx = np.argsort(-score)[:k]
    return [(int(i), float(score[i])) for i in idx]

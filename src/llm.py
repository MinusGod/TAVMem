"""OpenAI-compatible LLM client with SQLite disk cache, retries, and thread-safe usage stats.

Configure endpoints and credentials via environment variables or a local `.env` file
(see `.env.example`). Never commit real API keys or private server addresses.
"""

import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "results", "llm_cache.db")
os.makedirs(os.path.dirname(DB), exist_ok=True)


def _load_dotenv(path):
    """Minimal dependency-free `.env` loader (does not overwrite existing env vars)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv(os.path.join(ROOT, ".env"))

DEFAULT_BASE_URL = "https://api.example.com/v1/chat/completions"
DEFAULT_API_KEY = "YOUR_API_KEY"


def _env_bool(name, default=False):
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def get_role_config(role):
    """Resolve `(url, model, api_key, extra_kwargs)` for a logical LLM role."""
    primary_url = os.environ.get("TAVMEM_BASE_URL", DEFAULT_BASE_URL)
    primary_model = os.environ.get("TAVMEM_MODEL", "qwen3.8-flash")
    primary_key = os.environ.get("TAVMEM_API_KEY") or os.environ.get("OPENAI_API_KEY", DEFAULT_API_KEY)

    judge_url = os.environ.get("TAVMEM_JUDGE_BASE_URL", primary_url)
    judge_model = os.environ.get("TAVMEM_JUDGE_MODEL", "deepseek-v4.1-flash")
    judge_key = os.environ.get("TAVMEM_JUDGE_API_KEY", primary_key)

    use_template_kw = _env_bool("TAVMEM_SEND_CHAT_TEMPLATE_KWARGS", default=True)
    primary_kw = {"enable_thinking": False} if use_template_kw else None
    judge_kw = {"thinking": True} if use_template_kw else None

    roles = {
        "answer": (primary_url, primary_model, primary_key, primary_kw),
        "extract": (primary_url, primary_model, primary_key, primary_kw),
        "judge": (primary_url, primary_model, primary_key, primary_kw),
        "judge_ds": (judge_url, judge_model, judge_key, judge_kw),
    }
    if role not in roles:
        raise ValueError(f"Unknown LLM role: {role!r}. Expected one of {sorted(roles)}")
    return roles[role]


def _validate_credentials(url, api_key, role):
    if not url or "api.example.com" in url or url.startswith("YOUR_"):
        raise RuntimeError(
            f"Placeholder endpoint detected for role '{role}' ({url!r}). "
            "Set TAVMEM_BASE_URL (and TAVMEM_JUDGE_BASE_URL for cross-family audit) in `.env` or environment variables."
        )
    if not api_key or api_key in (DEFAULT_API_KEY, "YOUR_JUDGE_API_KEY"):
        raise RuntimeError(
            f"Placeholder API key detected for role '{role}'. "
            "Set TAVMEM_API_KEY (or OPENAI_API_KEY) in `.env` or environment variables."
        )


_db_lock = threading.RLock()
_conn_single = None


def _conn():
    global _conn_single
    with _db_lock:
        if _conn_single is None:
            _conn_single = sqlite3.connect(DB, timeout=120, check_same_thread=False)
            _conn_single.execute("PRAGMA journal_mode=WAL")
            _conn_single.execute("PRAGMA synchronous=NORMAL")
            _conn_single.execute("PRAGMA busy_timeout=120000")
            _conn_single.execute(
                "CREATE TABLE IF NOT EXISTS cache (h TEXT PRIMARY KEY, content TEXT, pt INTEGER, ct INTEGER)"
            )
            _conn_single.execute(
                "CREATE TABLE IF NOT EXISTS stats "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, model TEXT, category TEXT, "
                "pt INTEGER, ct INTEGER, latency REAL, cached INTEGER)"
            )
            _conn_single.commit()
    return _conn_single


def chat(messages, role="answer", temperature=0.0, max_tokens=1024, category="misc", retries=3):
    url, model, api_key, kw = get_role_config(role)
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if kw is not None:
        body["chat_template_kwargs"] = kw

    h = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    c = _conn()
    with _db_lock:
        row = c.execute("SELECT content, pt, ct FROM cache WHERE h=?", (h,)).fetchone()
        if row:
            c.execute(
                "INSERT INTO stats (ts,model,category,pt,ct,latency,cached) VALUES (?,?,?,?,?,?,1)",
                (time.time(), model, category, row[1], row[2], 0.0),
            )
            c.commit()
            return row[0]

    _validate_credentials(url, api_key, role)
    data = json.dumps(body).encode()
    last = None
    for a in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            content = d["choices"][0]["message"]["content"] or ""
            u = d.get("usage", {})
            pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            lat = time.time() - t0
            with _db_lock:
                c.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)", (h, content, pt, ct))
                c.execute(
                    "INSERT INTO stats (ts,model,category,pt,ct,latency,cached) VALUES (?,?,?,?,?,?,0)",
                    (time.time(), model, category, pt, ct, lat),
                )
                c.commit()
            return content
        except Exception as e:
            last = e
            time.sleep(min(2 ** a, 15))
    raise RuntimeError(f"LLM call failed after {retries} retries: {last}")


def parse_json(text):
    if text is None:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    t = t.strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for op, cl in (("{", "}"), ("[", "]")):
        i, j = t.find(op), t.rfind(cl)
        if i >= 0 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except Exception:
                pass
    return None


def stats():
    c = _conn()
    with _db_lock:
        rows = c.execute(
            "SELECT model, category, COUNT(*), SUM(pt), SUM(ct), AVG(latency), SUM(cached) "
            "FROM stats GROUP BY model, category"
        ).fetchall()
    return [
        {
            "model": r[0],
            "category": r[1],
            "calls": r[2],
            "prompt_tokens": r[3],
            "completion_tokens": r[4],
            "avg_latency": r[5],
            "cached": r[6],
        }
        for r in rows
    ]

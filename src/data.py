"""Dataset loaders and samplers."""
import json, os, random, re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_lme_date(s):
    if not s:
        return None
    try:
        # Format: "2023/05/20 (Sat) 02:21" -> strip weekday "(Sat)"
        cleaned = re.sub(r"\s*\([^)]*\)", "", s).strip()
        return datetime.strptime(cleaned, "%Y/%m/%d %H:%M")
    except Exception:
        try:
            return datetime.strptime(s.split(" (")[0].strip(), "%Y/%m/%d")
        except Exception:
            return None

def parse_locomo_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s.strip(), "%I:%M %p on %d %B, %Y")
    except Exception:
        return None

def load_locomo():
    data = json.load(open(os.path.join(ROOT, "data", "locomo10.json")))
    out = []
    for c in data:
        conv = c["conversation"]
        sessions = []
        keys = sorted([k for k in conv if re.fullmatch(r"session_\d+", k)], key=lambda x: int(x.split("_")[1]))
        for k in keys:
            dt = parse_locomo_date(conv.get(k + "_date_time"))
            sessions.append({"id": k, "dt": dt, "turns": conv[k]})
        out.append({"sample_id": c["sample_id"], "speaker_a": conv["speaker_a"], "speaker_b": conv["speaker_b"],
                    "sessions": sessions, "qa": c["qa"]})
    return out

def load_lme():
    return json.load(open(os.path.join(ROOT, "data", "longmemeval_s_cleaned.json")))

def lme_sessions(q):
    out = []
    for idx, (sid, d, turns) in enumerate(zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"])):
        out.append({"id": sid, "dt": parse_lme_date(d), "turns": turns, "date_str": d, "_orig_idx": idx})
    out.sort(key=lambda s: (s["dt"] or datetime.min, s["_orig_idx"]))
    return out

def sample_lme(n=100, seed=42):
    data = load_lme()
    rng = random.Random(seed)
    by = {}
    for q in data:
        by.setdefault(q["question_type"], []).append(q)
    total = len(data)
    counts = {t: max(1, round(n * len(qs) / total)) for t, qs in by.items()}
    diff = n - sum(counts.values())
    order = sorted(by, key=lambda t: -len(by[t]))
    i = 0
    while diff != 0:
        t = order[i % len(order)]
        if diff > 0:
            counts[t] += 1; diff -= 1
        elif counts[t] > 1:
            counts[t] -= 1; diff += 1
        i += 1
    out = []
    for t, qs in by.items():
        out.extend(rng.sample(qs, min(counts[t], len(qs))))
    rng.shuffle(out)
    return out
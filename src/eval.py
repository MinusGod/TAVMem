"""Evaluation: LLM-as-judge + token F1."""
import re, string
from collections import Counter
from . import llm

JUDGE_SYS = "You are an impartial evaluator judging whether a predicted answer matches the ground-truth answer."

def judge(question, gold, pred, category="judge"):
    prompt = f"""You are an impartial evaluator. Does PREDICTED correctly answer QUESTION, matching GOLD?
Accept paraphrases and equivalent date formats. Non-contradicting extra detail is OK.
If GOLD says information is insufficient/not mentioned, PREDICTED is correct only if it declines to answer or gives GOLD's definitive value (e.g. 0/none).
QUESTION: {question}
GOLD: {gold}
PREDICTED: {pred}
Output ONLY JSON: {{"correct": true}} or {{"correct": false}}."""
    txt = llm.chat([{"role": "user", "content": prompt}],
                   role="judge", max_tokens=96, category=category)
    d = llm.parse_json(txt)
    if isinstance(d, dict) and "correct" in d:
        return bool(d["correct"])
    return "true" in txt.lower()

def judge_lme(question, gold, pred, qtype, is_abs, category="judge"):
    """Official-style LongMemEval per-ability judging (natural responses)."""
    if is_abs:
        task = ("The question presupposes information NOT present in the history. The response is CORRECT only if it "
                "acknowledges the information is unavailable / declines to fabricate (e.g. says it doesn't know, "
                "wasn't mentioned, or gives the gold's definitive null value like 0/none). A confident fabricated answer is INCORRECT.")
    elif qtype == "single-session-preference":
        task = ("This is a preference/opinion question. GOLD describes the user's known preference or the desired response style. "
                "The response is CORRECT if it is a natural, helpful reply that reflects/aligns with that preference "
                "(it need not quote GOLD verbatim). A bare 'I don't know' or a refusal to engage is INCORRECT.")
    elif qtype == "temporal-reasoning":
        task = ("This requires temporal reasoning (dates, order, durations). The response is CORRECT if its temporal claim "
                "matches GOLD (accept equivalent date formats and correct computed intervals).")
    elif qtype == "knowledge-update":
        task = ("The user's situation changed over time. The response is CORRECT if it uses the LATEST/updated value matching GOLD, "
                "not an outdated one.")
    elif qtype == "multi-session":
        task = ("This requires aggregating across sessions. The response is CORRECT if it captures the gold aggregation "
                "(accept paraphrase; missing a required component is INCORRECT).")
    else:
        task = ("The response is CORRECT if it contains or entails the GOLD fact (accept paraphrase and equivalent formats).")
    prompt = f"""You are an impartial evaluator of a personal assistant's reply.
{task}
USER MESSAGE: {question}
GOLD (reference): {gold}
ASSISTANT REPLY: {pred}
Output ONLY JSON: {{"correct": true}} or {{"correct": false}}."""
    txt = llm.chat([{"role": "user", "content": prompt}], role="judge", max_tokens=96, category=category)
    d = llm.parse_json(txt)
    if isinstance(d, dict) and "correct" in d:
        return bool(d["correct"])
    return "true" in txt.lower()

def _norm(s):
    s = str(s).lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def token_f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)
"""Quick connectivity check for configured OpenAI-compatible LLM endpoints."""

import time
from . import llm


def main():
    for role in ("answer", "judge_ds"):
        url, model, _, _ = llm.get_role_config(role)
        t0 = time.time()
        try:
            reply = llm.chat(
                [{"role": "user", "content": "Reply with one short sentence: What is 1 + 1?"}],
                role=role,
                max_tokens=128,
                category="probe",
            )
            dt = time.time() - t0
            print(f"[{role}] model={model} url={url} OK ({dt:.2f}s) -> {reply.strip()[:120]}")
        except Exception as e:
            print(f"[{role}] model={model} url={url} FAIL -> {e}")


if __name__ == "__main__":
    main()

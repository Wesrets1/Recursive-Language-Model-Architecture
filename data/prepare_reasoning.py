"""Convert the math corpus into reasoning-token format.

Each document becomes:

    Problem:
    <question>

    <think>
    <solution / reasoning trace>
    </think>

    Answer: <final answer>

The <think> and </think> tokens are the special tokens added by
tokenizers/add_reason_tokens.py. Documents without a \\boxed{...} answer keep
the reasoning trace but omit the Answer line.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def find_boxed(text: str):
    """Return (reasoning, answer) split at the first \\boxed{...}, or (text, None)."""
    marker = "\\boxed{"
    idx = text.find(marker)
    if idx < 0:
        return text, None
    start = idx + len(marker)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return text, None
    return text[:idx], text[start:i - 1]


def format_doc(doc: str) -> str | None:
    sol_idx = doc.find("Solution:")
    if sol_idx < 0:
        return None
    problem = doc[:sol_idx].strip()
    if problem.startswith("Problem:"):
        problem = problem[len("Problem:"):].strip()
    solution = doc[sol_idx + len("Solution:"):].strip()
    if not problem or not solution:
        return None
    reasoning, answer = find_boxed(solution)
    reasoning = reasoning.strip()
    # cut a dangling lead-in left behind by the \boxed{ split: keep only up to the last
    # sentence terminator before the boxed answer (e.g. "Therefore, the answer is $" -> gone)
    cut = max(reasoning.rfind("."), reasoning.rfind("!"), reasoning.rfind("?"))
    if cut >= 0:
        reasoning = reasoning[: cut + 1].rstrip()
    # some solutions have no sentence terminator at all before the boxed answer; strip a
    # trailing lead-in fragment such as "Therefore, the correct option is $"
    reasoning = re.sub(
        r"(?:\n|^)\s*(?:Therefore|Hence|Thus|So|Finally)[^.\n]*?(?:is|are|:)\s*\$?\s*$",
        "", reasoning,
    ).rstrip()
    out = f"Problem:\n{problem}\n\n<think>\n{reasoning}\n</think>\n"
    if answer is not None and answer.strip():
        ans = answer.strip()
        # unwrap \text{...} so the answer is the bare choice/value
        if ans.startswith("\\text{") and ans.endswith("}"):
            ans = ans[len("\\text{"):-1]
        out += f"\nAnswer: {ans}\n"
    return out


def convert(src: str, dst: str) -> tuple[int, int]:
    n_in = n_out = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            n_in += 1
            doc = json.loads(line)
            out = format_doc(doc)
            if out is None:
                continue
            g.write(json.dumps(out) + "\n")
            n_out += 1
    return n_in, n_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", default="data/math_train.jsonl")
    ap.add_argument("--train-out", default="data/math_reason_train.jsonl")
    ap.add_argument("--val-in", default="data/math_val.jsonl")
    ap.add_argument("--val-out", default="data/math_reason_val.jsonl")
    a = ap.parse_args()
    for src, dst in ((a.train_in, a.train_out), (a.val_in, a.val_out)):
        n_in, n_out = convert(src, dst)
        print(f"{src} -> {dst}: {n_out}/{n_in} docs")


if __name__ == "__main__":
    main()

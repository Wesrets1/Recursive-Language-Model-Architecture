"""Train a 32k byte-level BPE tokenizer on a sample of the cleaned mix.

Digits are split individually (helps math), special tokens are <pad>, <s>, </s>.
"""
import argparse, json, sys, time
from pathlib import Path
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL = ["<pad>", "<s>", "</s>"]

def lines(paths, max_lines):
    n = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if p.endswith(".jsonl"):
                    yield json.loads(line)
                else:
                    yield line
                n += 1
                if n >= max_lines:
                    return

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tokenizers/rlm32k/tokenizer.json")
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--max-lines", type=int, default=400000)
    a = ap.parse_args()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\d"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=a.vocab, min_frequency=2, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    paths = ["data/fineweb_edu_train.jsonl", "data/wikitext_train_clean.txt", "data/math_train.jsonl"]
    t0 = time.time()
    tok.train_from_iterator(lines(paths, a.max_lines), trainer=trainer)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(a.out)
    print("vocab", tok.get_vocab_size(), "seconds", round(time.time() - t0, 1))
    for s in ["<pad>", "<s>", "</s>"]:
        print(s, tok.token_to_id(s))
    for s in ["123 + 456 = 579", "The quick brown fox."]:
        ids = tok.encode(s).ids
        print(repr(s), "->", [tok.decode([i]) for i in ids])

if __name__ == "__main__":
    main()

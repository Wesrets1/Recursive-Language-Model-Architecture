"""Clean Wikitext-103 artifacts: ' @-@ ' joins, spaces before punctuation, 's contractions."""
import re, sys
from pathlib import Path

def clean(text: str) -> str:
    # ' @-@ ' joins two halves of a hyphenated word: "comic book @-@ like" -> "comic book-like"
    text = re.sub(r" @-@ ", "-", text)
    text = re.sub(r" @\.@ ", ".", text)
    text = re.sub(r" @,@ ", ",", text)
    # "word 's" -> "word's", "word 't" -> "word't" (rare), "n't" etc.
    text = re.sub(r" 's\b", "'s", text)
    text = re.sub(r" 't\b", "'t", text)
    text = re.sub(r" 're\b", "'re", text)
    text = re.sub(r" 've\b", "'ve", text)
    text = re.sub(r" 'll\b", "'ll", text)
    text = re.sub(r" 'd\b", "'d", text)
    text = re.sub(r" 'm\b", "'m", text)
    # spaces before punctuation
    text = re.sub(r" ([,.;:!?])", r"\1", text)
    # collapse double spaces
    text = re.sub(r" {2,}", " ", text)
    return text

for name in ["wikitext_train.txt", "wikitext_val.txt"]:
    src = Path("data") / name
    dst = Path("data") / name.replace(".txt", "_clean.txt")
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            g.write(clean(line))
    print(name, "->", dst.name, dst.stat().st_size // 1024, "KB")

"""ChrEn (Zhang, Frey & Bansal, EMNLP 2020) loading, nested few-shot subsets, bidirectional examples.

Official splits are line-aligned text files (<split>.chr / <split>.en) downloaded from
github.com/ZhangShiyue/ChrEn. We use the `parallel` version (the paper's data), so numbers
are comparable to the published baselines.
"""
import os
import random
import urllib.request

RAW = "https://raw.githubusercontent.com/ZhangShiyue/ChrEn/main/data"
SPLITS = ["train", "dev", "test", "out_dev", "out_test"]   # out_* = out-of-domain
LANG = {"en": "en", "chr": "chr"}


def _read_lines(path):
    # split on "\n" only: str.splitlines() also splits on U+2028 etc. and would break alignment
    lines = open(path, encoding="utf8").read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [l.rstrip("\r") for l in lines]


def load_chren(data_dir="data/chren", version="parallel"):
    """Return {split: [(english, cherokee), ...]}; downloads files on first use."""
    root = os.path.join(data_dir, version)
    os.makedirs(root, exist_ok=True)
    out = {}
    for split in SPLITS:
        cols = {}
        for lang in ("en", "chr"):
            path = os.path.join(root, f"{split}.{lang}")
            if not os.path.exists(path):
                urllib.request.urlretrieve(f"{RAW}/{version}/{split}.{lang}", path)
            cols[lang] = _read_lines(path)
        if len(cols["en"]) != len(cols["chr"]):
            raise ValueError(f"{split}: {len(cols['en'])} en lines vs {len(cols['chr'])} chr lines")
        out[split] = list(zip(cols["en"], cols["chr"]))
    return out


def few_shot_subset(pairs, n, seed):
    """First n of a seeded permutation: for a fixed seed, subsets are nested (n=100 within n=500).
    Different seeds give different subsets, which is what we want for variance at small n."""
    if not n or n >= len(pairs):
        return list(pairs)
    order = random.Random(seed).sample(range(len(pairs)), len(pairs))
    return [pairs[i] for i in order[:n]]


def make_examples(pairs, directions=("en-chr", "chr-en")):
    """Expand sentence pairs into directed examples with MADLAD's target-language tag prefix.

    n_train counts sentence PAIRS, so two directions means 2 * n_train training examples.
    """
    ex = []
    for en, chr_ in pairs:
        side = {"en": en, "chr": chr_}
        for d in directions:
            s, t = d.split("-")
            ex.append({"input": f"<2{LANG[t]}> {side[s]}", "target": side[t],
                       "source": side[s], "direction": d})
    return ex

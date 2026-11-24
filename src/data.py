"""ChrEn (Zhang, Frey & Bansal, EMNLP 2020) loading, nested few-shot subsets, bidirectional examples.

Official splits are line-aligned text files (<split>.chr / <split>.en) downloaded from
github.com/ZhangShiyue/ChrEn. We use the `parallel` version (the paper's data), so numbers
are comparable to the published baselines.
"""

import os
import random
import tempfile
import urllib.request

RAW = "https://raw.githubusercontent.com/ZhangShiyue/ChrEn/main/data"
SPLITS = ["train", "dev", "test", "out_dev", "out_test"]  # out_* = out-of-domain
LANG = {"en": "en", "chr": "chr"}


def _read_lines(path):
    # split on "\n" only: str.splitlines() also splits on U+2028 etc. and would break alignment
    lines = open(path, encoding="utf8").read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [l.rstrip("\r") for l in lines]


def load_chren(data_dir="data/chren", version="parallel"):
    """Return {split: [(english, cherokee), ...]}; downloads files on first use."""
    # Keep each dataset version in its own directory so the benchmark split used
    # for one experiment cannot silently replace another version.
    root = os.path.join(data_dir, version)
    os.makedirs(root, exist_ok=True)

    # Download each split and pair its English and Cherokee sentences.
    splits = {}
    for split in SPLITS:
        sentences = {}
        for lang in ("en", "chr"):
            path = os.path.join(root, f"{split}.{lang}")
            if not os.path.exists(path):
                # Download beside the destination and rename only after success, so a
                # failed transfer cannot be mistaken for a complete dataset file.
                fd, tmp_path = tempfile.mkstemp(prefix=f".{split}.{lang}.", dir=root)
                os.close(fd)
                try:
                    urllib.request.urlretrieve(
                        f"{RAW}/{version}/{split}.{lang}", tmp_path
                    )
                    os.replace(tmp_path, path)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
            sentences[lang] = _read_lines(path)
        if len(sentences["en"]) != len(sentences["chr"]):
            raise ValueError(
                f"{split}: {len(sentences['en'])} en lines vs "
                f"{len(sentences['chr'])} chr lines"
            )
        splits[split] = list(zip(sentences["en"], sentences["chr"]))
    return splits


def few_shot_subset(pairs, n, seed):
    """First n of a seeded permutation: for a fixed seed, subsets are nested (n=100 within n=500).
    Different seeds give different subsets, which is what we want for variance at small n.
    """
    # Select a reproducible nested subset for the learning-curve experiments.
    if n is not None and (not isinstance(n, int) or n < 0):
        raise ValueError("n must be a non-negative integer or None")
    # None means the full split; 0 means no pairs (not the full split).
    if n is None or n >= len(pairs):
        return list(pairs)
    # Sampling a full permutation makes every smaller n a prefix of the larger
    # subset for the same seed, which is required for a nested learning curve.
    order = random.Random(seed).sample(range(len(pairs)), len(pairs))
    return [pairs[i] for i in order[:n]]


def make_examples(pairs, directions=("en-chr", "chr-en")):
    """Expand sentence pairs into directed examples with MADLAD's target-language tag prefix.

    n_train counts sentence PAIRS, so two directions means 2 * n_train training examples.
    """
    # Expand each parallel pair into one example per requested direction.
    examples = []
    for en, chr_ in pairs:
        side = {"en": en, "chr": chr_}
        for direction in directions:
            # The target tag tells MADLAD which language to generate; the same
            # sentence pair therefore supports both translation directions.
            source_lang, target_lang = direction.split("-")
            examples.append(
                {
                    "input": f"<2{LANG[target_lang]}> {side[source_lang]}",
                    "target": side[target_lang],
                    "source": side[source_lang],
                    "direction": direction,
                }
            )
    return examples

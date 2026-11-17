"""Shared metrics/logging helpers for training-time and final evaluation."""
import subprocess
from collections import Counter

import sacrebleu


def score(hyps, refs):
    """chrF++ (primary) and BLEU, plus output-quality diagnostics."""
    return {"chrF++": sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
            "BLEU": sacrebleu.corpus_bleu(hyps, [refs]).score,
            "len_ratio": length_ratio(hyps, refs),
            "rep_rate": repetition_rate(hyps),
            "empty_rate": sum(not h.strip() for h in hyps) / max(len(hyps), 1)}


def length_ratio(hyps, refs):
    """Total characters in outputs / in references. ~1 is healthy; <<1 truncated/empty, >>1 runaway."""
    return sum(len(h) for h in hyps) / max(sum(len(r) for r in refs), 1)


def repetition_rate(hyps, n=3, min_count=3):
    """Fraction of outputs where some word n-gram occurs >= min_count times (looping output)."""
    bad = 0
    for h in hyps:
        w = h.split()
        grams = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
        bad += bool(grams) and max(grams.values()) >= min_count
    return bad / max(len(hyps), 1)


def git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"git_commit": sha, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}

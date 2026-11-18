"""Shared metrics/logging helpers for training-time and final evaluation."""

import subprocess
from collections import Counter

import sacrebleu


def score(hypotheses, references):
    """chrF++ (primary) and BLEU, plus output-quality diagnostics."""
    # chrF++ is the primary metric because character n-grams are more robust to
    # tokenization choices for Cherokee; BLEU is retained for benchmark comparison.
    return {
        "chrF++": sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score,
        "BLEU": sacrebleu.corpus_bleu(hypotheses, [references]).score,
        "len_ratio": length_ratio(hypotheses, references),
        "rep_rate": repetition_rate(hypotheses),
        "empty_rate": sum(not h.strip() for h in hypotheses) / max(len(hypotheses), 1),
    }


def length_ratio(hypotheses, references):
    """Total characters in outputs / in references. ~1 is healthy; <<1 truncated/empty, >>1 runaway."""
    return sum(len(h) for h in hypotheses) / max(sum(len(r) for r in references), 1)


def repetition_rate(hypotheses, n=3, min_count=3):
    """Fraction of outputs where some word n-gram occurs >= min_count times (looping output)."""
    # This is a diagnostic rather than a translation-quality metric: repeated
    # phrases often indicate generation instability or an early model failure.
    repetitive_outputs = 0
    for hypothesis in hypotheses:
        words = hypothesis.split()
        grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        repetitive_outputs += bool(grams) and max(grams.values()) >= min_count
    return repetitive_outputs / max(len(hypotheses), 1)


def git_info():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"git_commit": sha, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}

"""Score assembled hypotheses against ChrEn references with sacrebleu.

BLEU: sacrebleu corpus BLEU, default 13a tokenizer (as in the ChrEn paper's SacreBLEU setup).
chrF++: sacrebleu CHRF(word_order=2).
Writes results.json and results.md next to this folder.
"""
import json
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT.parents[1] / "data" / "chren" / "parallel"  # this repo's ChrEn copy (src/data.py downloads it)
SPLITS = ["test", "out_test", "dev", "out_dev", "train"]
DIRS = {"chr2en": ("en", "Cherokee → English"), "en2chr": ("chr", "English → Cherokee")}


def lines(path):
    text = path.read_text(encoding="utf-8")
    out = [l.rstrip("\r") for l in text.split("\n")]
    if out and out[-1] == "":
        out.pop()
    return out


BLEU_M = BLEU()
CHRF_M = CHRF(word_order=2)


def score(hyps, refs):
    return BLEU_M.corpus_score(hyps, [refs]), CHRF_M.corpus_score(hyps, [refs])


def main():
    results, rows = [], []
    sigs = {}
    for d, (ext, label) in DIRS.items():
        pooled_h, pooled_r = [], []
        for split in SPLITS:
            hp = ROOT / "hyp" / f"{split}.{d}.{ext}"
            if not hp.exists():
                continue
            hyps, refs = lines(hp), lines(REF / f"{split}.{ext}")
            assert len(hyps) == len(refs), (d, split, len(hyps), len(refs))
            bleu, chrf = score(hyps, refs)
            sigs["bleu"] = str(BLEU_M.get_signature())
            sigs["chrf++"] = str(CHRF_M.get_signature())
            results.append({"direction": d, "split": split, "n": len(refs),
                            "bleu": round(bleu.score, 2), "chrf++": round(chrf.score, 2),
                            "bleu_detail": str(bleu)})
            rows.append((label, split, len(refs), bleu.score, chrf.score))
            pooled_h += hyps
            pooled_r += refs
        if pooled_h:
            bleu, chrf = score(pooled_h, pooled_r)
            results.append({"direction": d, "split": "ALL", "n": len(pooled_r),
                            "bleu": round(bleu.score, 2), "chrf++": round(chrf.score, 2),
                            "bleu_detail": str(bleu)})
            rows.append((label, "all splits pooled", len(pooled_r), bleu.score, chrf.score))

    (ROOT / "results.json").write_text(json.dumps({"signatures": sigs, "results": results},
                                                  indent=1, ensure_ascii=False), encoding="utf-8")
    md = ["| Direction | Split | Sentences | BLEU | chrF++ |", "|---|---|---:|---:|---:|"]
    md += [f"| {a} | {b} | {c} | {x:.2f} | {y:.2f} |" for a, b, c, x, y in rows]
    md += ["", f"BLEU signature: `{sigs.get('bleu', '')}`", f"chrF++ signature: `{sigs.get('chrf++', '')}`"]
    (ROOT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

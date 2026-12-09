"""Break scores down by text type (Bible vs. everything else) using ChrEn's raw spreadsheet.

Each split line is matched to a row of data/chren/raw/parallel_data.xlsx (download it from
github.com/ZhangShiyue/ChrEn, data/raw/) by its Cherokee text (whitespace-normalized; English
text as a fallback). Writes breakdown.md.
"""
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl
from sacrebleu.metrics import BLEU, CHRF

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "data" / "chren"  # parallel/ from src/data.py, raw/ downloaded by hand
SPLITS = ["test", "out_test", "dev", "out_dev", "train"]
DIRS = {"chr2en": ("en", "Cherokee → English"), "en2chr": ("chr", "English → Cherokee")}


def norm(s):
    return " ".join(str(s or "").split())


def lines(path):
    out = [l.rstrip("\r") for l in path.read_text(encoding="utf-8").split("\n")]
    if out and out[-1] == "":
        out.pop()
    return out


def main():
    wb = openpyxl.load_workbook(DATA / "raw" / "parallel_data.xlsx", read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    head = rows[0]
    ci, ei, ti, ki = (head.index(c) for c in ("Cherokee", "English", "Text Title", "Text Type"))
    by_chr, by_en = {}, {}
    for r in rows[1:]:
        meta = (r[ki] or "?", r[ti] or "?")
        by_chr.setdefault(norm(r[ci]), meta)
        by_en.setdefault(norm(r[ei]), meta)

    out = ["| Direction | Split | Group | Sentences | BLEU | chrF++ |", "|---|---|---|---:|---:|---:|"]
    unmatched = defaultdict(int)
    for d, (ext, label) in DIRS.items():
        for split in SPLITS:
            hp = ROOT / "hyp" / f"{split}.{d}.{ext}"
            if not hp.exists():
                continue
            chr_l, en_l = lines(DATA / "parallel" / f"{split}.chr"), lines(DATA / "parallel" / f"{split}.en")
            hyps, refs = lines(hp), lines(DATA / "parallel" / f"{split}.{ext}")
            groups = defaultdict(lambda: ([], []))
            for i, (h, r) in enumerate(zip(hyps, refs)):
                meta = by_chr.get(norm(chr_l[i])) or by_en.get(norm(en_l[i]))
                if meta is None:
                    unmatched[(d, split)] += 1
                    g = "unmatched"
                else:
                    g = "Bible (sacred text)" if str(meta[0]).lower().startswith("sacred") else "non-Bible"
                groups[g][0].append(h)
                groups[g][1].append(r)
            for g in sorted(groups):
                hs, rs = groups[g]
                b = BLEU().corpus_score(hs, [rs]).score
                c = CHRF(word_order=2).corpus_score(hs, [rs]).score
                out.append(f"| {label} | {split} | {g} | {len(hs)} | {b:.2f} | {c:.2f} |")
    if unmatched:
        out += ["", "Unmatched lines: " + ", ".join(f"{d}/{s}: {n}" for (d, s), n in unmatched.items())]
    (ROOT / "breakdown.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()

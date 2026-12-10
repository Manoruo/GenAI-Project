"""Split ChrEn parallel files into source-only chunk files for translation subagents.

Each chunk line is "<line_id>\t<source sentence>", where line_id is the 1-based line
number inside the split. Chunks for one direction only ever contain that direction's
source side, so a translator never sees the reference.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "data" / "chren" / "parallel"  # this repo's ChrEn copy (src/data.py downloads it)
SPLITS = ["test", "out_test", "dev", "out_dev", "train"]
CHUNK = 250          # lines per subagent
MIN_TAIL = 50        # a smaller remainder is merged into the previous chunk
PART = {"chr2en": 125, "en2chr": 50}   # lines per Write call inside a subagent
SRC_EXT = {"chr2en": "chr", "en2chr": "en"}


def read_lines(path):
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [l.rstrip("\r") for l in lines]


def ranges(n, size, min_tail):
    out, start = [], 1
    while start <= n:
        end = min(start + size - 1, n)
        out.append([start, end])
        start = end + 1
    if len(out) > 1 and out[-1][1] - out[-1][0] + 1 < min_tail:
        last = out.pop()
        out[-1][1] = last[1]
    return out


def main():
    manifest = []
    for direction, ext in SRC_EXT.items():
        cdir = ROOT / "chunks" / direction
        odir = ROOT / "outputs" / direction
        cdir.mkdir(parents=True, exist_ok=True)
        odir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            src = read_lines(DATA / f"{split}.{ext}")
            for i, (a, b) in enumerate(ranges(len(src), CHUNK, MIN_TAIL), 1):
                name = f"{split}_{i:03d}"
                cpath = cdir / f"{name}.txt"
                with cpath.open("w", encoding="utf-8", newline="\n") as f:
                    for lid in range(a, b + 1):
                        f.write(f"{lid}\t{src[lid - 1]}\n")
                parts = []
                for k, (pa, pb) in enumerate(ranges(b - a + 1, PART[direction], 1), 1):
                    parts.append({"k": k, "first": a + pa - 1, "last": a + pb - 1,
                                  "path": str(odir / f"{name}.part{k}.txt")})
                manifest.append({"direction": direction, "split": split, "name": name,
                                 "first": a, "last": b, "chunk": str(cpath), "parts": parts})
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for d in SRC_EXT:
        rows = [m for m in manifest if m["direction"] == d]
        print(d, len(rows), "chunks,", sum(len(m["parts"]) for m in rows), "parts")


if __name__ == "__main__":
    sys.exit(main())

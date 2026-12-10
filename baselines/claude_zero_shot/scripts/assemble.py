"""Validate subagent part files and assemble per-split hypothesis files.

For every chunk in manifest.json, read outputs/<direction>/<name>.part*.txt, parse
"<line_id>\t<translation>" lines, and check that each line_id in the chunk appears exactly
once with a non-empty translation. Complete splits are written to hyp/<split>.<direction>.txt.
Prints a status table; chunks listed under "redo" need another subagent run.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYLLABARY = re.compile(r"[Ꭰ-᏿ꭰ-ꮿ]")


def parse_parts(direction, name):
    got, problems = {}, []
    files = sorted((ROOT / "outputs" / direction).glob(f"{name}.*part*.txt"))
    for f in files:
        for raw in f.read_text(encoding="utf-8-sig").splitlines():
            if not raw.strip():
                continue
            m = re.match(r"^\s*(\d+)\t(.*)$", raw)
            if not m:
                problems.append(f"{f.name}: unparsed line {raw[:60]!r}")
                continue
            lid, text = int(m.group(1)), m.group(2).strip()
            if lid in got:
                problems.append(f"{f.name}: duplicate id {lid}")
            got[lid] = text
    return files, got, problems


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    hyp = {}
    status = {"complete": [], "missing": [], "redo": []}
    for m in manifest:
        d, name, a, b = m["direction"], m["name"], m["first"], m["last"]
        files, got, problems = parse_parts(d, name)
        if not files:
            status["missing"].append(f"{d}/{name}")
            continue
        want = set(range(a, b + 1))
        absent = sorted(want - set(got))
        extra = sorted(set(got) - want)
        empty = sorted(l for l in want & set(got) if not got[l])
        no_syl = []
        if d == "en2chr":
            no_syl = sorted(l for l in want & set(got) if got[l] and not SYLLABARY.search(got[l]))
        bad = absent or extra or empty or problems
        note = []
        if absent: note.append(f"{len(absent)} missing ids (first {absent[:5]})")
        if extra: note.append(f"{len(extra)} out-of-range ids")
        if empty: note.append(f"{len(empty)} empty")
        if problems: note.append("; ".join(problems[:3]))
        if no_syl: note.append(f"{len(no_syl)} lines without syllabary (ids {no_syl[:8]})")
        if bad:
            status["redo"].append(f"{d}/{name}: " + ", ".join(note))
        else:
            status["complete"].append(f"{d}/{name}" + (f"  [warn: {', '.join(note)}]" if note else ""))
            for lid in range(a, b + 1):
                hyp.setdefault((d, m["split"]), {})[lid] = got[lid]

    hdir = ROOT / "hyp"
    hdir.mkdir(exist_ok=True)
    splits_done = []
    for (d, split), lines in sorted(hyp.items()):
        total = max(x["last"] for x in manifest if x["direction"] == d and x["split"] == split)
        if len(lines) == total:
            ext = "en" if d == "chr2en" else "chr"
            out = hdir / f"{split}.{d}.{ext}"
            out.write_text("\n".join(lines[i] for i in range(1, total + 1)) + "\n", encoding="utf-8")
            splits_done.append(f"{d}/{split} ({total} lines)")

    print(f"complete chunks: {len(status['complete'])}/{len(manifest)}")
    for s in status["complete"]:
        if "warn" in s:
            print("  ", s)
    print("missing (not run yet):", len(status["missing"]))
    print("redo:")
    for s in status["redo"]:
        print("  ", s)
    print("assembled splits:", ", ".join(splits_done) or "none")


if __name__ == "__main__":
    sys.exit(main())

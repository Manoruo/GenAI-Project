"""Write remainder chunks for line ids that no part file covers yet.

Usage: python make_remainder.py <max_lines_per_chunk> <split> [<split> ...]
For each unfinished chunk of the given splits, writes chunks/<dir>/<name>.r<j>.txt
(source lines only, original line ids) and prints one line per remainder chunk:
<dir> <name>.r<j> <first_id>-<last_id> <n_lines>
Subagents write to outputs/<dir>/<name>.r<j>.part<k>.txt; assemble.py merges by line id.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from assemble import parse_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(size, splits):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for m in manifest:
        if m["split"] not in splits:
            continue
        d, name = m["direction"], m["name"]
        _, got, _ = parse_parts(d, name)
        missing = [i for i in range(m["first"], m["last"] + 1) if not got.get(i)]
        if not missing:
            continue
        src = {}
        for raw in Path(m["chunk"]).read_text(encoding="utf-8").splitlines():
            lid, text = raw.split("\t", 1)
            src[int(lid)] = text
        groups = [missing[i:i + size] for i in range(0, len(missing), size)]
        if len(groups) > 1 and len(groups[-1]) < 30:
            tail = groups.pop()
            groups[-1] = groups[-1] + tail
        for j, g in enumerate(groups, 1):
            rname = f"{name}.r{j}"
            path = ROOT / "chunks" / d / f"{rname}.txt"
            with path.open("w", encoding="utf-8", newline="\n") as f:
                for lid in g:
                    f.write(f"{lid}\t{src[lid]}\n")
            print(d, rname, f"{g[0]}-{g[-1]}", len(g))


if __name__ == "__main__":
    main(int(sys.argv[1]), set(sys.argv[2:]))

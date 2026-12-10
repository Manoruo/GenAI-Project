"""Print the next N chunks to launch: not in launched.txt, alternating en2chr/chr2en."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
launched = set((ROOT / "launched.txt").read_text().split())
m = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
todo = {d: [r for r in m if r["direction"] == d and f"{d}/{r['name']}" not in launched] for d in ("en2chr", "chr2en")}
out = []
while len(out) < n and (todo["en2chr"] or todo["chr2en"]):
    d = max((k for k in todo if todo[k]), key=lambda k: len(todo[k]))  # direction with most left
    r = todo[d].pop(0); out.append(f"{d}/{r['name']} {r['first']}-{r['last']} ({r['last']-r['first']+1} lines)")
print("\n".join(out)); print("remaining:", sum(len(v) for v in todo.values()), "+ listed")

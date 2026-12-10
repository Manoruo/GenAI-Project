"""Summarize subagent transcripts: model used and every tool call (name + target path).

Usage: python audit_agents.py <tasks_dir>
Prints one line per transcript; flags any tool call other than one Read of the agent's own
chunk file and Writes to its own output parts.
"""
import json
import re
import sys
from pathlib import Path


def main(tasks_dir):
    for f in sorted(Path(tasks_dir).glob("agent-*.jsonl")):
        models, calls = set(), []
        for raw in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                continue
            msg = ev.get("message") or {}
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                if msg.get("model"):
                    models.add(msg["model"])
                for block in msg.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        inp = block.get("input") or {}
                        target = inp.get("file_path") or inp.get("path") or inp.get("command") or inp.get("url") or ""
                        calls.append((block.get("name"), str(target)))
        reads = [t for n, t in calls if n == "Read"]
        writes = [t for n, t in calls if n == "Write"]
        other = [(n, t) for n, t in calls if n not in ("Read", "Write")]
        chunk = {re.sub(r".*[\\/]chunks[\\/]", "", r) for r in reads}
        out_names = {re.sub(r"\.part\d+\.txt$", "", re.sub(r".*[\\/]outputs[\\/]", "", w)) for w in writes}
        bad_reads = [r for r in reads if "chunks" not in r]
        flag = "OK"
        if other or bad_reads or len(reads) != 1:
            flag = "CHECK"
        print(f"{f.stem} {flag} models={sorted(models)} reads={sorted(chunk)} "
              f"writes={len(writes)}->{sorted(out_names)} other={other} bad_reads={bad_reads}")


if __name__ == "__main__":
    main(sys.argv[1])

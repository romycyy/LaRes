"""Inspect only operator progress and usage, never credential contents or agent code."""
from collections import Counter
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])


def read(name):
    path = root / name
    return json.loads(path.read_text()) if path.exists() else {}


state = read("state.json")
lifecycle = read("agent-lifecycle.json")
usage = Counter()
models = Counter()
for line in (root / "model-usage.jsonl").read_text().splitlines() if (root / "model-usage.jsonl").exists() else []:
    row = json.loads(line)
    models[row["model"]] += 1
    usage.update({k: v for k, v in row.items() if k.endswith("_tokens") or k == "cost_usd"})
results = state.get("results", [])
print(json.dumps({
    "status": lifecycle.get("status"), "exit": lifecycle.get("returncode"),
    "error": lifecycle.get("error_type"), "formal": read("formal.json").get("status"),
    "model_calls": read("model-calls.json").get("calls", 0), "models": models, "usage": usage,
    "episodes_started": state.get("exploration_started", 0), "closed": len(results),
    "active": (state.get("active") or {}).get("mode"),
    "rehearsals": sum(r["mode"] == "rehearsal" for r in results),
    "errors": Counter(r.get("error_type") or r.get("evaluation_error") or
                      (r.get("start_failure") or {}).get("type") or
                      ("nonzero_exit" if r.get("returncode") else "none") for r in results),
    "submitted": (state.get("submission") or {}).get("sha256"),
    "frozen": bool(state.get("exploration_checkpoint")),
    "reserved_layouts": len(list((root / "native").glob("spent-*"))),
    "disk_available_mb": __import__("shutil").disk_usage(root).free // 2**20,
}))

"""Qualify the Eureka expert as a teacher under the frozen episode rule (no LLM call, no training).

``scripts/run_eureka_pen_spin.py --study expert_qualification`` scores the frozen expert once on each fresh manifest
of the config's ``expert_qualification`` block, each manifest in its own IsaacGym process, and adds three checks of the
instrument itself:

* **repeat**: the first manifest again in a second fresh process (are two processes identical?);
* **batch**: the first ``batch_check_cases`` cases of the first manifest alone in a smaller batch (does a case's
  outcome depend on what else is in its batch?);
* **hold**: the reset posture held for the whole episode on the first manifest (the rule's floor).

The expert qualifies when its sustained-success rate is at least ``min_success_rate`` on every manifest. A cell that
already has its ``<cell>.json`` is reloaded, never rerun.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import cases
from lares.eval.manifest import EvaluationManifest

STUDY = "expert_qualification"


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> list:
    """Wilson score interval for a proportion."""
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((centre - half) / (1 + z * z / n)), float((centre + half) / (1 + z * z / n))]


def manifests(block: dict, manifest_dir: str) -> dict:
    """``{seed: (path, manifest)}`` for the block's fresh manifests, frozen (or verified) and mutually disjoint."""
    n = int(block["cases"])
    specs = [(cases.manifest_path("qualification", int(s), manifest_dir),
              cases.build_manifest(int(s), n, label="qualification"), int(s)) for s in block["manifest_seeds"]]
    paths = cases.freeze_manifest_set(specs)
    return {seed: (paths[seed], m) for _, m, seed in specs}


def head(manifest: EvaluationManifest, n: int) -> EvaluationManifest:
    """The first ``n`` cases as their own manifest (same pool, so placements still resolve)."""
    return EvaluationManifest(manifest_id=f"{manifest.manifest_id}:head{n}", environment=manifest.environment,
                              pool=manifest.pool, split=manifest.split, episodes=list(manifest.episodes[:n]))


def summarise_rows(rows: list) -> dict:
    """One cell's rates and distributions."""
    n = len(rows)
    s = int(sum(r["sustained"] for r in rows))
    done = [r for r in rows if r["completed"]]

    def med(key, subset=rows):
        vals = [r[key] for r in subset if r[key] is not None]
        return float(np.median(vals)) if vals else None

    labels = {}
    for r in rows:
        labels[r["failure_label"] or "success"] = labels.get(r["failure_label"] or "success", 0) + 1
    return {"cases": n, "sustained": s, "success_rate": s / n if n else None, "wilson95": wilson(s, n),
            "dropped": n - len(done), "outcomes": labels,
            "goals_median": med("goals"), "tail_goals_median": med("tail_goals"),
            "tail_goals_min_completed": min((r["tail_goals"] for r in done), default=None),
            "about_spin_axis_turns_median": med("about_spin_axis_turns", done),
            "transverse_turns_median": med("transverse_turns", done), "axial_turns_median": med("axial_turns", done),
            "action_saturation_median": med("action_saturation_rate")}


def run_cell(stream_factory, actor, manifest, out_dir: str, name: str) -> list:
    """One cell (one process): rows saved as ``<name>.json``; an existing file is reloaded."""
    path = os.path.join(out_dir, f"{name}.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["episodes"]
    stream = stream_factory(name, os.path.join(out_dir, "isaacgym"))
    out = stream.collect_traces(actor, manifest)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"cell": name, "actor": getattr(actor, "name", None), "manifest_id": manifest.manifest_id,
                   "trace_path": os.path.relpath(out["trace_path"]), "trace_sha256": out.get("trace_sha256"),
                   "episodes": out["episodes"]}, f, indent=1)
    return out["episodes"]


def agreement(a: list, b: list) -> dict:
    """How two row lists over the same cases compare (same order)."""
    if [r["case_id"] for r in a] != [r["case_id"] for r in b]:
        raise ValueError("cells do not cover the same cases in the same order")
    same = sum(r["sustained"] == q["sustained"] for r, q in zip(a, b))
    exact = sum((r["goals"], r["length"]) == (q["goals"], q["length"]) for r, q in zip(a, b))
    return {"cases": len(a), "same_outcome": same, "identical_goals_and_length": exact,
            "success_a": int(sum(r["sustained"] for r in a)), "success_b": int(sum(r["sustained"] for r in b))}


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)
    seeds = list(frozen)
    first = frozen[seeds[0]][1]
    cells = {f"expert_s{seed}": run_cell(stream_factory, expert, m, out_dir, f"expert_s{seed}")
             for seed, (_, m) in frozen.items()}
    repeat = run_cell(stream_factory, expert, first, out_dir, f"expert_s{seeds[0]}_repeat")
    k = int(block["batch_check_cases"])
    small = run_cell(stream_factory, expert, head(first, k), out_dir, f"expert_s{seeds[0]}_head{k}")
    held = run_cell(stream_factory, hold, first, out_dir, f"hold_s{seeds[0]}")
    per_manifest = {name: summarise_rows(rows) for name, rows in cells.items()}
    threshold = float(block["min_success_rate"])
    summary = {
        "study": STUDY, "rule": cases.success_rule_text(), "min_success_rate": threshold,
        "expert": expert.spec(),
        "manifests": {f"expert_s{seed}": {"path": path, "id": m.manifest_id} for seed, (path, m) in frozen.items()},
        "expert_cells": per_manifest,
        "qualified": all(c["success_rate"] >= threshold for c in per_manifest.values()),
        "repeat_process": agreement(cells[f"expert_s{seeds[0]}"], repeat),
        "batch_dependence": agreement(cells[f"expert_s{seeds[0]}"][:k], small),
        "hold_pose": summarise_rows(held),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

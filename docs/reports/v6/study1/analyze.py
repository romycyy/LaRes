"""Reproduce the V6 ranking comparison from the archived rows. Use --traces on the GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_trace(path, cell):
    import numpy as np

    if digest(path) != cell["trace_sha256"]:
        raise ValueError(f"Trace mismatch: {path}")
    with np.load(path) as trace:
        rates = trace["spin_rate"]
        poses = trace["obs"][:, :, 75:79]
        checks = []
        for i, row in enumerate(cell["episodes"]):
            length = row["length"]
            spin = rates[:length, i]
            if not math.isclose(float(spin.sum()) / (120 * math.pi), row["about_spin_axis_turns"], abs_tol=1e-6):
                raise ValueError(f"Rotation mismatch: {path} case {i}")
            # The long axis is local z. Flag reversals between successive observed poses.
            x, y, z, w = poses[i, :length].T
            axis = np.stack((2 * (x*z + y*w), 2 * (y*z - x*w), 1 - 2 * (x*x + y*y)), axis=1)
            reversals = (axis[:-1] * axis[1:]).sum(axis=1) < 0
            checks.append({
                "tail_turns": float(spin[-120:].sum()) / (120 * math.pi),
                "tail_absolute_turns": float(abs(spin[-120:]).sum()) / (120 * math.pi),
                "axis_reversals": int(reversals.sum()),
            })
    return checks


def load(root, traces):
    import re

    protocol = json.loads((root / "protocol.json").read_text())
    groups = {}
    diagnostics = {}
    for seed, expected in protocol["manifests"].items():
        path = next(root.glob(f"*s{seed}.yaml"))
        hashes = re.findall(r"task_hash: ['\"]?([0-9a-f]+)", path.read_text())
        if digest(path) != expected or len(hashes) != 64:
            raise ValueError(f"Manifest mismatch: {seed}")
        for name in [*protocol["controllers"], "hold", "expert"]:
            cell = json.loads((root / f"s{seed}_{name}.json").read_text())
            rows = cell["episodes"]
            if [r["task_hash"] for r in rows] != hashes:
                raise ValueError(f"Case order mismatch: {name}, {seed}")
            for row in rows:
                success = row["completed"] and row["length"] == 598 and row["tail_goals"] >= 60
                if row["sustained"] != success:
                    raise ValueError(f"Success mismatch: {name}, {seed}")
            groups.setdefault(name, []).extend(rows)
            if traces:
                diagnostics[cell["cell"]] = inspect_trace(Path(cell["trace_path"]), cell)
    if traces:
        (root / "motion.json").write_text(json.dumps(diagnostics, indent=1))
    motion = json.loads((root / "motion.json").read_text())
    for name, rows in groups.items():
        checks = [c for seed in protocol["manifests"] for c in motion[f"s{seed}_{name}"]]
        for row, check in zip(rows, checks, strict=True):
            row.update(check)
    return protocol, groups


def metrics(rows):
    drops = [r["length"] for r in rows if not r["completed"]]
    return {
        "sustained": sum(r["sustained"] for r in rows),
        "competent": sum(r["goals"] >= 3 and r["length"] >= 300 for r in rows),
        "drop_pct": 100 * len(drops) / len(rows),
        "mean_drop_step": mean(drops) if drops else None,
        **{f"survival_{t}": mean(r["length"] >= t for r in rows) for t in (60, 120, 300, 598)},
        "goals": mean(r["goals"] for r in rows),
        "retained_goals": mean(r["goals"] * r["completed"] for r in rows),
        "retained_with_goal": mean(r["goals"] > 0 and r["completed"] for r in rows),
        "turns": mean(r["about_spin_axis_turns"] for r in rows),
        "tail_turns": mean(r["tail_turns"] for r in rows),
        "tail_absolute_turns": mean(r["tail_absolute_turns"] for r in rows),
        "axis_reversals": sum(r["axis_reversals"] for r in rows),
    }


def summarize(protocol, groups):
    controllers = {name: metrics(rows) for name, rows in groups.items()}
    blocks = {}
    for index in range(4):
        block = f"b{index}"
        entries = {}
        for rule in ("original", "revised"):
            numeric, trace = (protocol["rankings"][f"{block}_{arm}"][rule] for arm in ("numeric", "trace"))
            entries[rule] = {"numeric": numeric, "trace": trace,
                             "gap_pp": controllers[trace]["drop_pct"] - controllers[numeric]["drop_pct"]}
        entries["change_pp"] = entries["revised"]["gap_pp"] - entries["original"]["gap_pp"]
        blocks[block] = entries
    changes = [b["change_pp"] for b in blocks.values()]
    half = 3.182446305284263 * stdev(changes) / math.sqrt(4)
    return {"controllers": controllers, "blocks": blocks, "mean_change_pp": mean(changes),
            "descriptive_95_pp": [mean(changes) - half, mean(changes) + half]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    result = summarize(*load(args.root, args.traces))
    (args.root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

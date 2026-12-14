"""R-162 (direction V5, step 1): confirmation of the plateau-repair pipeline benchmark on Eureka pen spinning.

Six runs of ``scripts/run_full_evolution.py`` (three pairs, trace repair enabled and disabled, the current plateau
settings) leave one finalist each. Before any confirmation episode this module freezes every finalist by the rule
below and writes ``finalists.json`` with source and state hashes; then the six finalists, the reset-grasp hold and the
pinned expert are scored on the same two fresh 64-case manifests, one fresh process per policy-manifest pair.

Finalist rule (``FINALIST_RULE``): the run's final incumbent if one was promoted; otherwise the best-screened valid
candidate across both structure slots by screen sustained success, then screen goal progress, then the lower slot,
then the lower attempt. A run with no valid candidate has no finalist and is reported as missing.

Analysis: per run, the competence gate (at least three goals and the pen retained through step 300), sustained
success, goals, signed rotation about the spin axis and drops; per pair, repair-on minus repair-off differences paired
by case over both manifests (128 cases); across pairs, the mean of the three pair differences with a t interval over
blocks. Confirmation never selects or edits a finalist. It benchmarks the pipeline; it does not answer TRACE versus
NUMERIC (R-154).
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import cases, qualification
from lares.envs.eureka_pen_spin.capacity_parent import cell_summary, gate
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file, sha256_text

STUDY = "v5_pipeline_benchmark_confirmation"
FINALIST_RULE = ("the final incumbent if one was promoted; otherwise the best-screened valid candidate across both "
                 "slots by screen sustained success, then screen goal progress, then the lower slot, then the lower "
                 "attempt; a run with no valid candidate has no finalist")


def manifests(block: dict, manifest_dir: str) -> dict:
    """The fresh confirmation manifests and the video manifest (rendered only after the verdict), frozen together."""
    specs = [(f"confirmation_s{s}", int(s), int(block["confirmation_cases"]), "v5_confirmation")
             for s in block["confirmation_seeds"]]
    specs.append(("video", int(block["video_seed"]), int(block["video_cases"]), "v5_pipeline_video"))
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


# ---------------------------------------------------------------------------
#  Finalists
# ---------------------------------------------------------------------------


def _records(run_dir: str) -> list:
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "experiments", "*.json"))):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _screened(record: dict) -> bool:
    ev = record.get("evaluation") or {}
    return bool((record.get("validation") or {}).get("passed")) and ev.get("screening") is not None \
        and (record.get("fitting") or {}).get("selected_state") is not None


def finalist(run_dir: str) -> dict | None:
    """The run's frozen finalist by ``FINALIST_RULE``: ids, the reason, source and state paths and hashes."""
    records = [r for r in _records(run_dir) if _screened(r)]
    if not records:
        return None
    incumbent = None
    path = os.path.join(run_dir, "final_incumbent.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            incumbent = json.load(f).get("candidate_id")
    promoted = [r for r in records if incumbent and r["candidate_id"] == incumbent]
    if promoted:
        chosen, reason = promoted[-1], "final incumbent"
    else:
        def key(r):
            s = r["evaluation"]["screening"]
            return (float(s.get("success_rate") or 0.0), float(s.get("progress") or 0.0),
                    -int(r["lineage"]["slot"]), -int(r["lineage"]["attempt"]))
        chosen, reason = max(records, key=key), "best screened (no promotion)"
    src = os.path.join(run_dir, chosen["code"]["source_path"])
    state = os.path.join(run_dir, chosen["fitting"]["selected_state"]["path"])
    s = chosen["evaluation"]["screening"]
    return {"candidate_id": chosen["candidate_id"], "attempt_id": chosen["lineage"]["attempt_id"],
            "slot": int(chosen["lineage"]["slot"]), "lane": chosen["lineage"].get("lane"), "reason": reason,
            "screen_success": s.get("success_rate"), "screen_progress": s.get("progress"),
            "source_path": src, "source_sha256": sha256_file(src), "state_path": state, "state_sha256": sha256_file(state)}


def other_candidates(run_dir: str, fin: dict | None) -> dict:
    """Every other screened valid candidate of a run (secondary, descriptive; never a finalist)."""
    out = {}
    for r in _records(run_dir):
        if not _screened(r) or (fin and r["lineage"]["attempt_id"] == fin["attempt_id"]):
            continue
        src = os.path.join(run_dir, r["code"]["source_path"])
        state = os.path.join(run_dir, r["fitting"]["selected_state"]["path"])
        out[r["lineage"]["attempt_id"]] = {"candidate_id": r["candidate_id"], "slot": int(r["lineage"]["slot"]),
                                           "lane": r["lineage"].get("lane"), "source_path": src, "state_path": state,
                                           "source_sha256": sha256_file(src), "state_sha256": sha256_file(state)}
    return out


def run_accounting(run_dir: str) -> dict:
    """What a run spent and what happened in it, from its own files."""
    out = {"run_dir": run_dir}
    for name in ("final_incumbent.json", "resource_totals.json"):
        p = os.path.join(run_dir, name)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                out[name.split(".")[0]] = json.load(f)
    p = os.path.join(run_dir, "gen_0", "plateau_repair.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            log = json.load(f)
        out["plateau"] = {k: log.get(k) for k in ("trigger", "continuation", "outcome", "final_incumbent",
                                                  "accounting", "edited_candidate")}
        demos = log.get("demonstrations") or {}
        out["plateau"]["demonstrations"] = {k: demos.get(k) for k in ("episodes", "successes", "qualified")}
    calls = os.path.join(run_dir, "llm_calls.jsonl")
    if os.path.isfile(calls):
        with open(calls, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        out["llm_calls"] = len(entries)
        out["llm_purposes"] = [e.get("purpose") for e in entries]
    recs = _records(run_dir)
    out["attempts"] = [{"attempt_id": r["lineage"]["attempt_id"], "slot": r["lineage"]["slot"],
                        "lane": r["lineage"].get("lane"), "valid": bool((r.get("validation") or {}).get("passed")),
                        "stage": (r.get("validation") or {}).get("stage"),
                        "screen": (r.get("evaluation") or {}).get("screening")} for r in recs]
    return out


def load_actor(fin: dict, name: str):
    import torch

    from lares.envs.eureka_pen_spin.child import build_policy
    from lares.eval.runner import PolicyActor

    with open(fin["source_path"], encoding="utf-8") as f:
        source = f.read()
    policy = build_policy(source, torch.load(fin["state_path"], weights_only=True), 0.1, cases.OBS_DIM,
                          cases.NUM_ACTIONS, cases.TASK_ID)
    return PolicyActor(policy, deterministic=True, name=name)


# ---------------------------------------------------------------------------
#  Analysis
# ---------------------------------------------------------------------------


def paired(a_rows: list, b_rows: list) -> dict:
    """``a`` minus ``b`` paired by case: sustained success and the competence gate."""
    if [r["case_id"] for r in a_rows] != [r["case_id"] for r in b_rows]:
        raise ValueError("the two arms do not cover the same cases in the same order")
    out = {}
    for key, fn in (("sustained", lambda rows: np.array([float(r["sustained"]) for r in rows])), ("gate", gate)):
        s = t_summary((fn(a_rows) - fn(b_rows)).tolist())
        out[key] = {"cases": s["n"], "mean": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"]}
    return out


def across_blocks(values: list) -> dict:
    s = t_summary([v for v in values if v is not None])
    return {"blocks": s["n"], "mean": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"]}


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)
    confirm = [(role, m) for role, (_, m) in frozen.items() if role.startswith("confirmation")]
    cases.assert_disjoint([m for _, m in confirm] + [frozen["video"][1]])

    runs = [(int(r["pair"]), r["arm"], r["dir"]) for r in block["runs"]]
    fin_path = os.path.join(out_dir, "finalists.json")
    finalists = {f"pair{p}_{arm}": finalist(d) for p, arm, d in runs}
    if os.path.isfile(fin_path):  # a rerun must find the same frozen finalists
        with open(fin_path, encoding="utf-8") as f:
            saved = json.load(f)["finalists"]
        if {k: (v or {}).get("state_sha256") for k, v in saved.items()} != \
                {k: (v or {}).get("state_sha256") for k, v in finalists.items()}:
            raise SystemExit(f"{fin_path} records different finalists")
    else:
        with open(fin_path, "w", encoding="utf-8") as f:
            json.dump({"rule": FINALIST_RULE, "rule_sha256": sha256_text(FINALIST_RULE), "finalists": finalists},
                      f, indent=1)

    actors = {"hold": hold, "expert": expert}
    actors.update({k: load_actor(v, k) for k, v in finalists.items() if v is not None})
    # Secondary (descriptive, outside the registered contrast): the runs' other screened candidates, e.g. the
    # trace-repair rewrite when ties hand the finalist slot to the prefix candidate.
    others = {f"pair{p}_{arm}_{aid}": o for p, arm, d in runs
              for aid, o in other_candidates(d, finalists[f"pair{p}_{arm}"]).items()}
    actors.update({k: load_actor(v, k) for k, v in others.items()})
    rows = {name: [] for name in actors}
    for role, m in confirm:
        for name, actor in actors.items():
            rows[name] += qualification.run_cell(stream_factory, actor, m, out_dir, f"{role}_{name}")

    cells = {name: cell_summary(r) for name, r in rows.items()}
    pairs, sus_diffs, gate_diffs = {}, [], []
    for p in sorted({p for p, _, _ in runs}):
        on, off = f"pair{p}_on", f"pair{p}_off"
        if on in rows and off in rows:
            pairs[f"pair{p}"] = paired(rows[on], rows[off])
            sus_diffs.append(pairs[f"pair{p}"]["sustained"]["mean"])
            gate_diffs.append(pairs[f"pair{p}"]["gate"]["mean"])
        else:
            pairs[f"pair{p}"] = {"missing": [k for k in (on, off) if k not in rows]}
    summary = {
        "study": STUDY, "finalist_rule": FINALIST_RULE, "finalists": finalists,
        "manifests": {role: {"path": path, "id": m.manifest_id, "cases": len(m)} for role, (path, m) in frozen.items()},
        "cells": {k: v for k, v in cells.items() if k not in others},
        "secondary_candidates": {k: {**others[k], "cell": cells[k],
                                     "versus_hold": paired(rows[k], rows["hold"])} for k in others},
        "versus_hold": {name: paired(rows[name], rows["hold"]) for name in finalists if name in rows},
        "pairs": pairs,
        "across_pairs": {"sustained": across_blocks(sus_diffs), "gate": across_blocks(gate_diffs)},
        "runs": {f"pair{p}_{arm}": run_accounting(d) for p, arm, d in runs},
        "episodes_run": sum(len(r) for r in rows.values()),
        "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary

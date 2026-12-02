"""R-158 (direction V4): does the expert disagree with a fitted controller more on that controller's own states?

``scripts/run_eureka_pen_spin.py --study v4_archived_learner_action_support``. Archive only: no rollout, no LLM call,
no seed. The pinned expert is queried, unchanged, at archived observations.

Primary endpoint: D-106's selected interaction controller on its four archived development cells (128 episodes). The
teacher reference is the same controller on the 13 held-out episodes of R-153's teacher trace. The frozen affine
controller on its archived development cells is a secondary result.

*Disagreement* at a state is the mean absolute difference over the 20 executed action components, both clamped to
[-1, 1]; the *gate* is disagreement above 0.20. A learner episode contributes its in-play steps; its gate rate is the
share of those steps over the gate; its matched teacher value is the gate rate of the held-out teacher episodes over
the same step indices (the teacher episodes in play at each step, each step index weighted equally). The statistic is
the mean over learner episodes of the difference, with a whole-episode bootstrap over both sets. Zero-length episodes
are excluded and counted. Disagreement is not evidence of leaving demonstrated support, nor of recoverability.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import capacity_parent, cases, interaction_parent
from lares.utils.hashing import sha256_file

STUDY = "v4_archived_learner_action_support"
GATE = 0.20


def manifests(block: dict, manifest_dir: str) -> dict:
    return {}


def disagreement(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per state: mean absolute difference of the clamped actions."""
    return np.abs(np.clip(a, -1.0, 1.0) - np.clip(b, -1.0, 1.0)).mean(axis=-1)


def teacher_curve(over: list, horizon: int) -> np.ndarray:
    """Per step index, the share of in-play teacher episodes over the gate (NaN where none is in play)."""
    hit, n = np.zeros(horizon), np.zeros(horizon)
    for g in over:
        hit[: len(g)] += g
        n[: len(g)] += 1
    return np.where(n > 0, hit / np.maximum(n, 1), np.nan)


def statistic(learner: list, teacher: list, horizon: int) -> dict:
    """``learner`` and ``teacher`` are per-episode boolean arrays (state over the gate) over in-play steps."""
    curve = teacher_curve(teacher, horizon)
    used = [g for g in learner if len(g)]
    lr = np.array([g.mean() for g in used])
    tr = np.array([np.nanmean(curve[: len(g)]) for g in used])
    return {"difference": float((lr - tr).mean()), "learner_gate_rate": float(lr.mean()),
            "matched_teacher_gate_rate": float(tr.mean())}


def bootstrap(learner: list, teacher: list, horizon: int, n: int = 2000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    used = [g for g in learner if len(g)]
    out = []
    for _ in range(n):
        li = rng.integers(0, len(used), len(used))
        ti = rng.integers(0, len(teacher), len(teacher))
        out.append(statistic([used[i] for i in li], [teacher[i] for i in ti], horizon)["difference"])
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def compare(learner_dis: list, teacher_dis: list, horizon: int, bins: int = 6) -> dict:
    """Everything reported for one controller, from per-episode disagreement arrays over in-play steps."""
    learner, teacher = [d > GATE for d in learner_dis], [d > GATE for d in teacher_dis]
    used = [d for d in learner_dis if len(d)]
    stat = statistic(learner, teacher, horizon)
    edges = np.linspace(0, horizon, bins + 1).astype(int)
    lc = teacher_curve(learner, horizon)
    tc = teacher_curve(teacher, horizon)
    return {**stat, "ci95": bootstrap(learner, teacher, horizon),
            "learner_episodes": len(learner_dis), "learner_episodes_used": len(used),
            "zero_length_episodes_excluded": len(learner_dis) - len(used), "teacher_episodes": len(teacher_dis),
            "learner_steps_used": int(sum(len(d) for d in used)),
            "learner_share_of_horizon": float(sum(len(d) for d in used) / (horizon * max(len(used), 1))),
            "learner_mean_disagreement": float(np.concatenate(used).mean()) if used else None,
            "teacher_mean_disagreement": float(np.concatenate(teacher_dis).mean()),
            "learner_first_30_steps_mean_disagreement": float(np.mean([d[:30].mean() for d in used])) if used else None,
            "teacher_first_30_steps_mean_disagreement": float(np.mean([d[:30].mean() for d in teacher_dis])),
            "gate_rate_by_time_bin": [{"steps": [int(a), int(b)],
                                       "learner": None if np.isnan(lc[a:b]).all() else float(np.nanmean(lc[a:b])),
                                       "teacher": None if np.isnan(tc[a:b]).all() else float(np.nanmean(tc[a:b]))}
                                      for a, b in zip(edges[:-1], edges[1:])]}


def _cells(src: str, arm: str) -> list:
    """The archived development cells of ``arm`` with verified traces: ``[(obs, actions, length), ...]``."""
    out = []
    names = sorted(f for f in os.listdir(src) if f.startswith("development_") and f.endswith(f"_{arm}.json"))
    if not names:
        raise SystemExit(f"no archived development cell for {arm} under {src}: nothing was run")
    for name in names:
        with open(os.path.join(src, name), encoding="utf-8") as f:
            cell = json.load(f)
        if not os.path.isfile(cell["trace_path"]) or sha256_file(cell["trace_path"]) != cell["trace_sha256"]:
            raise SystemExit(f"{cell['trace_path']} is missing or is not the archived trace: nothing was run")
        data = np.load(cell["trace_path"])
        out.append((data["obs"], data["actions"], data["length"]))
    return out


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    import torch

    src, prior_dir, out_dir = block["learner_dir"], block["teacher_dir"], block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(src, "selection.json"), encoding="utf-8") as f:
        chosen = json.load(f)["selected"]["interaction"]
    with open(os.path.join(src, f"src_interaction_{chosen['cap']}_{chosen['scale']}.py"), encoding="utf-8") as f:
        controllers = {"interaction": interaction_parent.build_policy(f.read())}
    with open(os.path.join(prior_dir, "summary.json"), encoding="utf-8") as f:
        prior = json.load(f)
    state_path = os.path.join(prior_dir, "state_affine_1000.pt")
    if sha256_file(state_path) != prior["fitting"]["families"]["affine"]["state_sha256"]["1000"]:
        raise SystemExit(f"{state_path} is not the state R-153 recorded")
    controllers["affine"] = capacity_parent.build_policy("affine", torch.load(state_path))
    with open(os.path.join(prior_dir, "teacher_expert.json"), encoding="utf-8") as f:
        tcell = json.load(f)
    if sha256_file(tcell["trace_path"]) != tcell["trace_sha256"]:
        raise SystemExit("the teacher trace is not the archived one: nothing was run")
    tdata = np.load(tcell["trace_path"])
    held = prior["fitting"]["held_out_episodes"]
    stream = stream_factory("query", os.path.join(out_dir, "isaacgym"))
    manifest = cases.build_manifest(int(block["query_manifest_seed"]), 1, label="query_only")

    def expert_at(obs: np.ndarray, name: str) -> np.ndarray:
        path = os.path.join(out_dir, f"expert_at_{name}.npz")
        if os.path.isfile(path):
            return np.load(path)["actions"]
        acts = stream.query_actions(expert, obs, manifest)
        np.savez_compressed(path, actions=acts)
        return acts

    results = {}
    for arm, policy in controllers.items():
        # teacher states: the controller's action against the expert's executed action
        teacher_dis = []
        for i in held:
            o = tdata["obs"][i, : int(tdata["length"][i])]
            with torch.no_grad():
                mine = policy(torch.as_tensor(o))[0].numpy()
            teacher_dis.append(disagreement(mine, tdata["actions"][i, : int(tdata["length"][i])]))
        # learner states: the controller's executed action against the expert queried at the same observations
        cells = _cells(src, arm)
        flat = np.concatenate([obs[i, : int(length[i])] for obs, _, length in cells for i in range(len(length))], axis=0)
        theirs = expert_at(flat, arm)
        learner_dis, at = [], 0
        for obs, actions, length in cells:
            for i in range(len(length)):
                L = int(length[i])
                learner_dis.append(disagreement(actions[i, :L], theirs[at:at + L]))
                at += L
        results[arm] = compare(learner_dis, teacher_dis, cases.HORIZON)
    primary = results["interaction"]
    summary = {"study": STUDY, "gate": GATE, "learner_dir": src, "teacher_dir": prior_dir,
               "selected_interaction": chosen, "teacher_trace_sha256": tcell["trace_sha256"],
               "gate_statistics": primary["difference"], "ci95": primary["ci95"], "results": results,
               "episodes_run": 0, "qualified": True}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

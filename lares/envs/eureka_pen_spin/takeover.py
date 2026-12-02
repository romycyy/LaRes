"""R-151 (direction V4, the gate before learner-state corrections): can the expert recover from a learner's states?

``scripts/run_eureka_pen_spin.py --study v4_t3_teacher_recovery_gate``. No LLM call, no fitting.

The parent is the frozen R-153 affine controller (step 1000), by hash. Three arms on each of four identical 64-case
recovery manifests, each the full batch in its own fresh process: the affine controller throughout; the affine
controller until step 120 and the pinned expert from then on, in one uninterrupted rollout (``TakeoverActor``); and the
expert from reset. The registered contrast is sustained success, takeover minus affine continuation, paired over all
256 cases (a drop before the takeover is a failure).

Also reported: recovery among the cases still holding the pen at the takeover; goals and net rotation after it; that
the two arms' first 120 steps agree; and how far the takeover states are from the reset grasp and from the teacher's
demonstrated states, so that recovery from near-reset grasps is not presented as broad learner-state recovery.
Takeover is an oracle diagnostic, never a candidate.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import capacity_parent, cases, qualification, teacher_signal
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file, sha256_text

STUDY = "v4_t3_teacher_recovery_gate"
ARMS = ("affine", "takeover", "expert")


def manifests(block: dict, manifest_dir: str) -> dict:
    specs = [(f"recovery_s{int(s)}", int(s), int(block["recovery_cases"]), "v4_t3_recovery")
             for s in block["recovery_seeds"]]
    specs += [("video", int(block["video_seed"]), int(block["recovery_cases"]), "v4_t3_video")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


def parent(block: dict):
    """The frozen affine controller, checked against the hashes the config pins; ``(policy, record)``."""
    import torch

    src = capacity_parent.SOURCES["affine"]
    state_path = os.path.join(block["parent_dir"], "state_affine_1000.pt")
    record = {"source_sha256": sha256_text(src), "state_sha256": sha256_file(state_path),
              "state_path": state_path, "execution": "clamp(mean, -1, 1)", "fixed_action_scale": 0.1}
    for key in ("source_sha256", "state_sha256"):
        if record[key] != block["parent"][key]:
            raise SystemExit(f"{STUDY}: the parent's {key} is {record[key]}, not the frozen {block['parent'][key]}")
    return capacity_parent.build_policy("affine", torch.load(state_path)), record


def paired_success(a_cells: dict, b_cells: dict) -> dict:
    diffs, per = [], {}
    for name, rows in a_cells.items():
        other = b_cells[name]
        if [r["case_id"] for r in rows] != [r["case_id"] for r in other]:
            raise ValueError(f"{name}: the two arms do not cover the same cases in the same order")
        d = [float(x["sustained"]) - float(y["sustained"]) for x, y in zip(rows, other)]
        per[name] = float(np.mean(d))
        diffs += d
    s = t_summary(diffs)
    return {"cases": s["n"], "paired_success_difference": s["mean"], "ci95": [s["low"], s["high"]],
            "p_value": s["p_value"], "by_manifest": per}


def after_switch(trace: dict, switch: int) -> dict:
    """Per case: goals reached and net rotation about the spin axis (rad) from the switch step on."""
    goal, rate, length = trace["goal"], trace["spin_rate"], trace["length"]
    goals = goal[switch:].sum(0) if goal.shape[0] > switch else np.zeros(goal.shape[1])
    rot = np.nansum(rate[switch:], axis=0) * cases.CONTROL_DT if rate.shape[0] > switch else np.zeros(rate.shape[1])
    return {"goals": goals.astype(float), "rotation_rad": rot.astype(float), "retained": np.asarray(length) >= switch}


def prefix_agreement(a: dict, b: dict, switch: int) -> dict:
    """Largest difference between two arms' actions and observations before the switch (over steps both recorded)."""
    T = min(switch, a["actions"].shape[1], b["actions"].shape[1])
    live = (np.arange(T)[None, :] < np.minimum(a["length"], b["length"])[:, None])
    return {"steps_compared": int(T), "lengths_agree_before_switch": bool(
                (np.minimum(a["length"], switch) == np.minimum(b["length"], switch)).all()),
            "max_abs_action_difference": float(np.abs(a["actions"][:, :T] - b["actions"][:, :T])[live].max(initial=0.0)),
            "max_abs_observation_difference": float(np.abs(a["obs"][:, :T] - b["obs"][:, :T])[live].max(initial=0.0))}


def switch_states(trace: dict, switch: int) -> tuple:
    """Observations at the switch step and at step 0 for the cases still in play at the switch."""
    keep = np.flatnonzero(np.asarray(trace["length"]) > switch)
    if trace["obs"].shape[1] <= switch:
        keep = keep[:0]
    return trace["obs"][keep, switch].astype(np.float64), trace["obs"][keep, 0].astype(np.float64), keep


def displacement(at_switch: np.ndarray, at_reset: np.ndarray) -> dict:
    """How far the takeover states are from each case's own reset grasp."""
    if not len(at_switch):
        return {"cases": 0}
    sl = cases.obs_slices()
    dq = np.abs(at_switch[:, sl["hand_dof_pos"]] - at_reset[:, sl["hand_dof_pos"]])
    a, b = cases.pen_axis(at_switch[:, sl["obj_rot"]]), cases.pen_axis(at_reset[:, sl["obj_rot"]])
    angle = np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0.0, 1.0)))   # the pen has no head
    dp = np.linalg.norm(at_switch[:, sl["obj_pos"]] - at_reset[:, sl["obj_pos"]], axis=-1)
    return {"cases": int(len(at_switch)),
            "joint_position_mean_abs_change_normalised": float(dq.mean()),
            "joints_moved_more_than_0.1_share": float((dq > 0.1).mean()),
            "pen_axis_angle_from_reset_deg_median": float(np.median(angle)),
            "pen_axis_angle_from_reset_deg_quartiles": [float(np.quantile(angle, 0.25)), float(np.quantile(angle, 0.75))],
            "pen_position_change_m_median": float(np.median(dp))}


def demonstration_distance(block: dict, queries: np.ndarray, switch: int, seed: int = 0) -> dict:
    """Nearest-demonstration distance of the takeover states (per-coordinate spread units), beside the same distance
    for the teacher's own held-out states at the same step and at any step."""
    with open(os.path.join(block["parent_dir"], "teacher_expert.json"), encoding="utf-8") as f:
        data = np.load(json.load(f)["trace_path"])
    obs, length = data["obs"], data["length"]
    train_ep, val_ep = capacity_parent.split_episodes(len(length), block["val_fraction"])
    ref = np.concatenate([obs[i, : int(length[i])] for i in train_ep]).astype(np.float64)
    scale = np.maximum(ref.std(0), 1e-3)
    rng = np.random.default_rng(seed)
    ref = ref[rng.choice(len(ref), size=min(len(ref), int(block["support_reference_states"])), replace=False)]
    held_same = np.stack([obs[i, switch] for i in val_ep if int(length[i]) > switch]).astype(np.float64)
    held_any = np.concatenate([obs[i, : int(length[i])][::25] for i in val_ep]).astype(np.float64)
    out = {"teacher_held_out_same_step_median": float(np.median(teacher_signal.support_distance(held_same, ref, scale))),
           "teacher_held_out_any_step_median": float(np.median(teacher_signal.support_distance(held_any, ref, scale)))}
    if len(queries):
        d = teacher_signal.support_distance(queries, ref, scale)
        out.update(takeover_states_median=float(np.median(d)),
                   takeover_states_quartiles=[float(np.quantile(d, 0.25)), float(np.quantile(d, 0.75))])
    return out


def load_trace(out_dir: str, name: str) -> dict:
    with open(os.path.join(out_dir, f"{name}.json"), encoding="utf-8") as f:
        data = np.load(json.load(f)["trace_path"])
    return {k: data[k] for k in data.files}


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    from lares.envs.eureka_pen_spin.backend import TakeoverActor
    from lares.eval.runner import PolicyActor

    out_dir, switch = block["log_dir"], int(block["switch_step"])
    os.makedirs(out_dir, exist_ok=True)
    policy, parent_record = parent(block)
    frozen = manifests(block, manifest_dir)
    actors = {"affine": PolicyActor(policy, deterministic=True, name="affine"),
              "takeover": TakeoverActor(PolicyActor(policy, deterministic=True, name="affine"), expert, switch,
                                        os.path.join(out_dir, "isaacgym")),
              "expert": expert}
    cells = {arm: {} for arm in ARMS}
    post = {arm: {"goals": [], "rotation_rad": [], "retained": []} for arm in ARMS}
    prefixes, at_switch, at_reset = [], [], []
    for role, (_, m) in frozen.items():
        if not role.startswith("recovery"):
            continue
        traces = {}
        for arm in ARMS:
            cells[arm][role] = qualification.run_cell(stream_factory, actors[arm], m, out_dir, f"{role}_{arm}")
            traces[arm] = load_trace(out_dir, f"{role}_{arm}")
            for k, v in after_switch(traces[arm], switch).items():
                post[arm][k].append(v)
        prefixes.append(prefix_agreement(traces["affine"], traces["takeover"], switch))
        s, r, _ = switch_states(traces["takeover"], switch)
        at_switch.append(s)
        at_reset.append(r)
    post = {arm: {k: np.concatenate(v) for k, v in d.items()} for arm, d in post.items()}
    flat = {arm: [r for rows in cells[arm].values() for r in rows] for arm in ARMS}
    sustained = {arm: np.array([bool(r["sustained"]) for r in flat[arm]]) for arm in ARMS}
    retained = post["takeover"]["retained"]
    at_switch, at_reset = np.concatenate(at_switch), np.concatenate(at_reset)

    def arm_summary(arm):
        return {**qualification.summarise_rows(flat[arm]),
                "goals_after_switch_mean": float(post[arm]["goals"].mean()),
                "net_rotation_after_switch_rad_mean": float(post[arm]["rotation_rad"].mean()),
                "goals_after_switch_mean_among_retained": float(post[arm]["goals"][retained].mean()) if retained.any() else None,
                "net_rotation_after_switch_rad_mean_among_retained":
                    float(post[arm]["rotation_rad"][retained].mean()) if retained.any() else None,
                "sustained_among_retained": int(sustained[arm][retained].sum())}

    summary = {
        "study": STUDY, "rule": cases.success_rule_text(), "switch_step": switch, "parent": parent_record,
        "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
        "contrast": paired_success(cells["takeover"], cells["affine"]),
        "takeover_minus_expert_from_reset": paired_success(cells["takeover"], cells["expert"]),
        "retained_at_switch": int(retained.sum()), "cases": int(len(retained)),
        "recovery_rate_among_retained": float(sustained["takeover"][retained].mean()) if retained.any() else None,
        "expert_from_reset_rate_on_the_same_retained_cases": float(sustained["expert"][retained].mean()) if retained.any() else None,
        "arms": {arm: arm_summary(arm) for arm in ARMS},
        "prefix_agreement": {"lengths_agree_before_switch": all(p["lengths_agree_before_switch"] for p in prefixes),
                             "max_abs_action_difference": max(p["max_abs_action_difference"] for p in prefixes),
                             "max_abs_observation_difference": max(p["max_abs_observation_difference"] for p in prefixes)},
        "takeover_state_displacement": displacement(at_switch, at_reset),
        "demonstration_distance": demonstration_distance(block, at_switch, switch),
        "episodes_run": int(sum(len(flat[arm]) for arm in ARMS)), "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

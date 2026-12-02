"""R-149 (direction V4, T1): what the frozen Eureka expert's actions carry, and whether they transfer open loop.

``scripts/run_eureka_pen_spin.py --study v4_t1_teacher_signal``. No LLM call, no training, no change to scoring.

1. **Calibration** (one process): the expert on the 128-case calibration manifest, with observations and executed
   actions recorded. Its raw outputs (``mu`` before the clamp) are queried afterwards at the recorded observations, with
   no simulator.
2. **Signal audit** (numpy, calibration traces only): saturation before and after the clamp, switching and temporal
   variation per joint, the decoded joint-target range, repeated structure (principal components, dominant period),
   demonstration coverage (orientation error, goal-transition rate, drop steps), and the rotation accounting that
   reconciles goal credit with the physical rotation about the spin axis.
3. **Shadow sensitivity** (no simulator): at sampled states of successful episodes, one block of the observation (pen,
   hand, goal, previous action) is replaced by the same block of a *different successful episode at the same step*,
   and the expert is queried. Nothing altered is ever executed. The change in the raw and executed action is reported
   beside a support distance (how far the hybrid observation is from any real calibration state), because a hybrid is
   off the demonstration distribution: this measures sensitivity, not causal necessity.
4. **Other-episode replay** (the registered contrast): on each diagnostic manifest, two arms in separate fresh
   processes on the identical 64-case batch: the closed-loop expert, and an open-loop replay in which case ``i`` is sent
   the actions the expert executed on calibration success number ``i mod K``. The assignment is frozen to
   ``assignment.json`` before any diagnostic rollout.

The matched videos use the separately reserved video manifest and are rendered after the verdict
(``scripts/eureka/record_gif.py``); it is never part of the estimate.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import cases, layout, qualification
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file

STUDY = "v4_t1_teacher_signal"
#: Observation blocks a shadow query replaces. ``goal_pos`` is constant; ``rel_rot`` is recomputed for pen and goal.
BLOCKS = {
    "pen": ("obj_pos", "obj_rot", "obj_linvel", "obj_angvel"),
    "hand": ("hand_dof_pos", "hand_dof_vel", "hand_dof_force", "fingertip_state", "fingertip_force"),
    "goal": ("goal_rot",),
    "last_action": ("last_action",),
}
SATURATION = 0.99  # an executed component counts as saturated at or beyond this magnitude
GOAL_STEP_TURNS = cases.GOAL_STEP_DEG / 360.0


# ---------------------------------------------------------------------------
#  Geometry on recorded observations
# ---------------------------------------------------------------------------


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product of (x, y, z, w) quaternions (IsaacGym's ``quat_mul``; no normalisation)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], axis=-1)


def rel_rot(obj_rot, goal_rot) -> np.ndarray:
    """The observation's ``rel_rot`` field: ``obj_rot * conj(goal_rot)`` (conjugate = negated vector part)."""
    g = np.asarray(goal_rot, dtype=np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])
    return quat_mul(obj_rot, g)


def orientation_error(rel) -> np.ndarray:
    """Angle (rad) of a ``rel_rot`` quaternion, as the task measures it before its half-turn symmetry."""
    rel = np.asarray(rel, dtype=np.float64)
    rel = rel / np.linalg.norm(rel, axis=-1, keepdims=True)
    return 2.0 * np.arcsin(np.clip(np.linalg.norm(rel[..., :3], axis=-1), 0.0, 1.0))


# ---------------------------------------------------------------------------
#  The registered control: other-episode replay
# ---------------------------------------------------------------------------


def calibration_successes(rows: list) -> list:
    """Indices of the sustained-success calibration cases, in manifest order."""
    return [i for i, r in enumerate(rows) if r["sustained"]]


def assignment(rows: list, n_cases: int) -> list:
    """Diagnostic case ``i`` replays calibration success number ``i mod K``. No success: nothing to replay."""
    ok = calibration_successes(rows)
    if not ok:
        raise SystemExit("no successful calibration episode: the replay control cannot be built (no resampling)")
    return [ok[i % len(ok)] for i in range(int(n_cases))]


def freeze_assignment(path: str, record: dict) -> dict:
    """Write the assignment once; a later call must rebuild the same one."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved != record:
            raise SystemExit(f"{path} exists and differs from the assignment this run builds")
        return saved
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return record


def replay_file(path: str, actions: np.ndarray, assigned: list) -> str:
    """Save the ``(cases, T, 20)`` action array an open-loop replay arm sends; returns its sha256."""
    if not os.path.isfile(path):
        np.savez_compressed(path, actions=np.asarray(actions[assigned], dtype=np.float32),
                            source=np.asarray(assigned, dtype=np.int64))
    return sha256_file(path)


# ---------------------------------------------------------------------------
#  Signal statistics (calibration traces, in-play steps only)
# ---------------------------------------------------------------------------


def in_play(length, T: int) -> np.ndarray:
    """``(cases, T)`` mask of the steps inside each episode."""
    return np.arange(int(T))[None, :] < np.asarray(length)[:, None]


def action_statistics(raw: np.ndarray, executed: np.ndarray, length) -> dict:
    """Saturation before and after the clamp, switching and variation, per joint and overall."""
    mask = in_play(length, executed.shape[1])
    pre, post = np.abs(raw) >= 1.0, np.abs(executed) >= SATURATION
    pairs = mask[:, 1:] & mask[:, :-1]
    delta = np.abs(np.diff(executed, axis=1))
    flips = (np.sign(executed[:, 1:]) != np.sign(executed[:, :-1])) & (np.abs(executed[:, 1:]) > 0)
    lo, hi = np.asarray(layout.DOF_LOWER)[list(layout.ACTUATED_INDICES)], np.asarray(layout.DOF_UPPER)[list(layout.ACTUATED_INDICES)]
    target = lo + (executed + 1.0) / 2.0 * (hi - lo)

    def per_joint(x, m):
        return [float(x[..., j][m].mean()) for j in range(x.shape[-1])]

    return {
        "steps": int(mask.sum()), "joints": list(layout.ACTUATED_NAMES),
        "raw_saturated": float(pre[mask].mean()), "executed_saturated": float(post[mask].mean()),
        "executed_at_exact_bound": float((np.abs(executed) == 1.0)[mask].mean()),
        "raw_saturated_by_joint": per_joint(pre, mask), "executed_saturated_by_joint": per_joint(post, mask),
        "raw_abs_quantiles": {q: float(np.quantile(np.abs(raw[mask]), float(q))) for q in ("0.5", "0.9", "0.99")},
        "sign_flip_rate_per_step": float(flips[pairs].mean()), "sign_flip_rate_by_joint": per_joint(flips, pairs),
        "bound_to_bound_switch_rate": float(((np.abs(np.diff(np.sign(executed), axis=1)) == 2)
                                             & post[:, 1:] & post[:, :-1])[pairs].mean()),
        "mean_abs_step_change": float(delta[pairs].mean()), "mean_abs_step_change_by_joint": per_joint(delta, pairs),
        "executed_std_by_joint": [float(executed[..., j][mask].std()) for j in range(executed.shape[-1])],
        "interior_share": float((~post)[mask].mean()),
        "decoded_target_range_rad_by_joint": [float(np.ptp(target[..., j][mask])) for j in range(target.shape[-1])],
        "decoded_target_std_rad_by_joint": [float(target[..., j][mask].std()) for j in range(target.shape[-1])],
    }


def repeated_structure(executed: np.ndarray, length, successes: list, control_dt: float = cases.CONTROL_DT) -> dict:
    """How compact the expert's action stream is: principal components and the dominant period of the first one."""
    eps = [executed[i, : int(length[i])] for i in successes]
    if not eps:
        return {}
    flat = np.concatenate(eps, axis=0).astype(np.float64)
    centre = flat.mean(0)
    _, sv, vt = np.linalg.svd(flat - centre, full_matrices=False)
    var = sv ** 2 / np.sum(sv ** 2)
    periods = []
    for ep in eps:
        pc = (ep - centre) @ vt[0]
        spec = np.abs(np.fft.rfft(pc - pc.mean())) ** 2
        k = int(np.argmax(spec[1:]) + 1)
        periods.append(len(pc) / k)
    return {"episodes": len(eps), "variance_explained_top": {str(k): float(var[:k].sum()) for k in (1, 2, 3, 5, 8)},
            "components_for_90_percent": int(np.searchsorted(np.cumsum(var), 0.90) + 1),
            "pc1_dominant_period_steps_median": float(np.median(periods)),
            "pc1_dominant_period_seconds_median": float(np.median(periods) * control_dt),
            "pc1_dominant_period_steps_iqr": [float(np.quantile(periods, 0.25)), float(np.quantile(periods, 0.75))]}


def rotation_accounting(rows: list, spin_rate: np.ndarray, length) -> dict:
    """Goal credit against physical rotation, per completed episode (medians), without changing any score.

    A goal is 10 degrees of *target* advance. Physical rotation is the angular-velocity integral: ``about_spin_axis``
    is the signed net rotation about the axis the goal turns about, ``transverse`` the unsigned rotation of the long
    axis about anything perpendicular to it. The task accepts the goal turned half a turn, so goal credit can exceed
    the net rotation; ``goal_turns_per_net_turn`` is that ratio."""
    done = [i for i, r in enumerate(rows) if r["completed"]]
    if not done:
        return {"completed": 0}
    goal_turns = np.array([rows[i]["goals"] * GOAL_STEP_TURNS for i in done])
    net = np.array([rows[i]["about_spin_axis_turns"] for i in done])
    unsigned = np.array([rows[i]["transverse_turns"] for i in done])
    axial = np.array([rows[i]["axial_turns"] for i in done])
    backward = [float((spin_rate[: int(length[i]), i] < 0).mean()) for i in done]
    tail = np.array([float(np.nansum(spin_rate[int(length[i]) - cases.TAIL_WINDOW: int(length[i]), i])
                           * cases.CONTROL_DT / (2 * np.pi)) for i in done])
    tail_goal_turns = np.array([rows[i]["tail_goals"] * GOAL_STEP_TURNS for i in done])
    return {
        "completed": len(done),
        "goal_turns_median": float(np.median(goal_turns)), "net_spin_axis_turns_median": float(np.median(net)),
        "net_spin_axis_turns_min": float(net.min()), "unsigned_transverse_turns_median": float(np.median(unsigned)),
        "axial_turns_median": float(np.median(axial)),
        "goal_turns_per_net_turn_median": float(np.median(goal_turns / np.maximum(np.abs(net), 1e-9))),
        "share_of_steps_rotating_backward_median": float(np.median(backward)),
        "net_rotation_positive_share": float((net > 0).mean()),
        "tail_goal_turns_median": float(np.median(tail_goal_turns)), "tail_net_spin_axis_turns_median": float(np.median(tail)),
        "tail_net_spin_axis_turns_min": float(tail.min()),
        "rule_threshold_goal_turns_in_tail": cases.TAIL_GOALS_MIN * GOAL_STEP_TURNS,
        "correlation_goals_vs_net_turns": float(np.corrcoef(goal_turns, net)[0, 1]) if len(done) > 2 else None,
    }


def coverage(rows: list, obs: np.ndarray, goal: np.ndarray, length) -> dict:
    """What the demonstrations cover: orientation error, goal-transition rate by thirds of the episode, failures."""
    sl = cases.obs_slices()
    mask = in_play(length, obs.shape[1])
    err = orientation_error(obs[..., sl["rel_rot"]])[mask]
    ok = calibration_successes(rows)
    thirds = np.array_split(np.arange(cases.HORIZON), 3)
    rate = [float(goal[t][:, ok].mean() / cases.CONTROL_DT) for t in thirds] if ok else []
    drops = sorted(int(r["length"]) for r in rows if not r["completed"])
    hand = obs[..., sl["hand_dof_pos"]][mask]
    lo, hi = np.asarray(layout.DOF_LOWER), np.asarray(layout.DOF_UPPER)
    used = (np.quantile(hand, 0.99, axis=0) - np.quantile(hand, 0.01, axis=0)) / (hi - lo)
    return {
        "episodes": len(rows), "successes": len(ok), "drops": len(drops), "drop_steps": drops,
        "drops_before_step_60": int(sum(d < 60 for d in drops)),
        "orientation_error_rad_quantiles": {q: float(np.quantile(err, float(q))) for q in ("0.1", "0.5", "0.9")},
        "share_of_steps_within_goal_tolerance": float((err < cases.GOAL_TOLERANCE).mean()),
        "goals_per_second_by_third_of_episode": rate,
        "joint_range_used_share_by_dof": [float(u) for u in used], "dof_names": list(layout.DOF_NAMES),
    }


# ---------------------------------------------------------------------------
#  Shadow sensitivity queries (never executed)
# ---------------------------------------------------------------------------


def swap_queries(obs: np.ndarray, length, successes: list, n: int, seed: int) -> dict:
    """``n`` sampled (episode, step) states of successful episodes and, per block, the hybrid in which that block
    comes from a different successful episode at the same step. ``whole`` is the donor's entire observation: the
    scale of the action difference between two real episodes at one step."""
    if len(successes) < 2:
        raise SystemExit("shadow queries need at least two successful calibration episodes")
    rng = np.random.default_rng(int(seed))
    sl = cases.obs_slices()
    T = int(min(int(length[i]) for i in successes))
    e = rng.choice(successes, size=int(n))
    shift = rng.integers(1, len(successes), size=int(n))
    pos = {s: k for k, s in enumerate(successes)}
    d = np.array([successes[(pos[int(a)] + int(b)) % len(successes)] for a, b in zip(e, shift)])
    t = rng.integers(0, T, size=int(n))
    base, donor = obs[e, t].astype(np.float64), obs[d, t].astype(np.float64)
    out = {"base": base, "whole": donor.copy(), "episode": e, "donor": d, "step": t}
    for name, fields in BLOCKS.items():
        h = base.copy()
        for f in fields:
            h[:, sl[f]] = donor[:, sl[f]]
        if name in ("pen", "goal"):
            h[:, sl["rel_rot"]] = rel_rot(h[:, sl["obj_rot"]], h[:, sl["goal_rot"]])
        out[name] = np.clip(h, -layout.OBS_CLIP, layout.OBS_CLIP)
    return out


def rel_rot_identity_error(obs: np.ndarray, length) -> float:
    """Largest difference between the recorded ``rel_rot`` and the one recomputed from the recorded pen and goal
    quaternions, over in-play steps where nothing was clipped: the check that the hybrids' ``rel_rot`` is the env's."""
    sl = cases.obs_slices()
    mask = in_play(length, obs.shape[1])
    o = obs[mask].astype(np.float64)
    recomputed = rel_rot(o[:, sl["obj_rot"]], o[:, sl["goal_rot"]])
    return float(np.abs(recomputed - o[:, sl["rel_rot"]]).max())


def support_distance(queries: np.ndarray, reference: np.ndarray, scale: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Per query, the distance to its nearest reference state, in units of per-coordinate calibration spread (root
    mean square over the 211 coordinates)."""
    r = reference / scale
    out = np.empty(len(queries))
    for a in range(0, len(queries), chunk):
        q = queries[a:a + chunk] / scale
        d2 = (q ** 2).sum(1)[:, None] - 2.0 * q @ r.T + (r ** 2).sum(1)[None, :]
        out[a:a + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0) / queries.shape[1])
    return out


def sensitivity_summary(raw: dict, support: dict) -> dict:
    """Per block: how much the raw and executed action move, how often an executed component changes sign, and how
    far the hybrid observation is from any real state (against the same distance for real held-out states)."""
    base = raw["base"]
    ex_base = np.clip(base, -1.0, 1.0)
    out = {}
    for name in list(BLOCKS) + ["whole"]:
        r = raw[name]
        ex = np.clip(r, -1.0, 1.0)
        changed = np.abs(ex - ex_base)
        out[name] = {
            "raw_mean_abs_change": float(np.abs(r - base).mean()),
            "executed_mean_abs_change": float(changed.mean()),
            "executed_components_changed_share": float((changed > 0.05).mean()),
            "executed_sign_flip_share": float(((np.sign(ex) != np.sign(ex_base)) & (changed > 0.05)).mean()),
            "bound_to_bound_flip_share": float((np.abs(ex - ex_base) >= 2 * SATURATION).mean()),
            "support_distance_median": float(np.median(support[name])),
        }
    scale = out["whole"]["executed_mean_abs_change"]
    for name in BLOCKS:
        out[name]["executed_change_relative_to_whole_swap"] = out[name]["executed_mean_abs_change"] / scale if scale else None
    out["real_state_support_distance_median"] = float(np.median(support["base"]))
    return out


# ---------------------------------------------------------------------------
#  The paired contrast
# ---------------------------------------------------------------------------


def paired_contrast(expert_cells: dict, replay_cells: dict) -> dict:
    """Expert minus replay sustained success over all cases (paired by case), and per manifest."""
    diffs, per = [], {}
    for name, rows in expert_cells.items():
        other = replay_cells[name]
        if [r["case_id"] for r in rows] != [r["case_id"] for r in other]:
            raise ValueError(f"{name}: the two arms do not cover the same cases in the same order")
        d = [float(a["sustained"]) - float(b["sustained"]) for a, b in zip(rows, other)]
        per[name] = {"cases": len(d), "expert": int(sum(r["sustained"] for r in rows)),
                     "replay": int(sum(r["sustained"] for r in other)), "difference": float(np.mean(d))}
        diffs += d
    s = t_summary(diffs)
    return {"cases": len(diffs), "paired_success_difference": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"],
            "expert_successes": int(sum(p["expert"] for p in per.values())),
            "replay_successes": int(sum(p["replay"] for p in per.values())), "by_manifest": per,
            "manifest_differences": [p["difference"] for p in per.values()]}


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def manifests(block: dict, manifest_dir: str) -> dict:
    """``{role: (path, manifest)}``: calibration, each diagnostic manifest and the reserved video manifest."""
    specs = [("calibration", int(block["calibration_seed"]), int(block["calibration_cases"]), "v4_t1_calibration")]
    specs += [(f"diagnostic_s{int(s)}", int(s), int(block["diagnostic_cases"]), "v4_t1_diagnostic")
              for s in block["diagnostic_seeds"]]
    specs += [("video", int(block["video_seed"]), int(block["diagnostic_cases"]), "v4_t1_video")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


def load_trace(out_dir: str, name: str) -> dict:
    with open(os.path.join(out_dir, f"{name}.json"), encoding="utf-8") as f:
        data = np.load(json.load(f)["trace_path"])
    return {k: data[k] for k in data.files}


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    from lares.envs.eureka_pen_spin.backend import ReplayActor

    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)
    calib = frozen["calibration"][1]

    # 1. calibration, then the frozen assignment (before any diagnostic rollout)
    rows = qualification.run_cell(stream_factory, expert, calib, out_dir, "calibration_expert")
    trace = load_trace(out_dir, "calibration_expert")
    obs, executed, length = trace["obs"], trace["actions"], trace["length"]
    successes = calibration_successes(rows)
    n_diag = int(block["diagnostic_cases"])
    assigned = assignment(rows, n_diag)
    freeze_assignment(os.path.join(out_dir, "assignment.json"), {
        "rule": "diagnostic case i replays the clamped executed actions of calibration success number i mod K "
                "(calibration successes in manifest order)",
        "calibration_manifest": calib.manifest_id, "K": len(successes),
        "calibration_case_index": assigned, "calibration_case_id": [rows[i]["case_id"] for i in assigned]})
    replay_path = os.path.join(out_dir, "replay_actions.npz")
    replay = ReplayActor(replay_path, replay_file(replay_path, executed, assigned))

    # 2. signal audit on the calibration traces
    query_stream = stream_factory("query", os.path.join(out_dir, "isaacgym"))
    flat = obs.reshape(-1, obs.shape[-1])
    raw = _cached_query(query_stream, expert, flat, calib, os.path.join(out_dir, "calibration_raw.npz")).reshape(executed.shape)
    mask = in_play(length, executed.shape[1])
    clamp_gap = float(np.abs(np.clip(raw, -1, 1) - executed)[mask].max())
    signal = {
        "actions": action_statistics(raw, executed, length),
        "requery_matches_executed_max_abs_error": clamp_gap,
        "structure": repeated_structure(executed, length, successes),
        "rotation": rotation_accounting(rows, trace["spin_rate"], length),
        "coverage": coverage(rows, obs, trace["goal"], length),
        "rel_rot_identity_max_error": rel_rot_identity_error(obs, length),
    }

    # 3. shadow sensitivity (queries only; nothing altered is executed)
    q = swap_queries(obs, length, successes, int(block["sensitivity_queries"]), int(block["sensitivity_seed"]))
    names = ["base", "whole"] + list(BLOCKS)
    stacked = np.concatenate([q[k] for k in names], axis=0)
    out = _cached_query(query_stream, expert, stacked, calib, os.path.join(out_dir, "sensitivity_raw.npz"))
    raw_q = {k: out[i * len(q["base"]):(i + 1) * len(q["base"])] for i, k in enumerate(names)}
    scale = np.maximum(obs[mask].std(0), 1e-3)
    rng = np.random.default_rng(int(block["sensitivity_seed"]) + 1)
    ref_idx = np.flatnonzero(mask.reshape(-1))
    ref_idx = rng.choice(ref_idx, size=min(len(ref_idx), int(block["support_reference_states"])), replace=False)
    ref_ep = ref_idx // obs.shape[1]
    reference = flat[ref_idx].astype(np.float64)
    support = {k: support_distance(q[k], reference, scale) for k in ["whole"] + list(BLOCKS)}
    # real held-out states: each base state against the reference states of *other* episodes
    held = np.empty(len(q["base"]))
    for ep in np.unique(q["episode"]):
        sel = q["episode"] == ep
        held[sel] = support_distance(q["base"][sel], reference[ref_ep != ep], scale)
    support["base"] = held
    signal["sensitivity"] = {"queries_per_block": len(q["base"]), **sensitivity_summary(raw_q, support)}

    # 4. the registered contrast: expert versus other-episode replay, one fresh process per cell
    expert_cells, replay_cells = {}, {}
    for role, (_, m) in frozen.items():
        if not role.startswith("diagnostic"):
            continue
        expert_cells[role] = qualification.run_cell(stream_factory, expert, m, out_dir, f"{role}_expert")
        replay_cells[role] = qualification.run_cell(stream_factory, replay, m, out_dir, f"{role}_replay")
    contrast = paired_contrast(expert_cells, replay_cells)
    replay_all = [r for rows_ in replay_cells.values() for r in rows_]
    summary = {
        "study": STUDY, "rule": cases.success_rule_text(), "expert": expert.spec(),
        "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
        "calibration": qualification.summarise_rows(rows),
        "assignment": {"K": len(successes), "replay_actions_sha256": replay.actions_sha256},
        "signal": signal, "contrast": contrast,
        "expert_diagnostic": qualification.summarise_rows([r for rows_ in expert_cells.values() for r in rows_]),
        "replay_diagnostic": qualification.summarise_rows(replay_all),
        "replay_goals_share_of_source": _share_of_source(replay_all, rows, assigned),
        "episodes_run": len(rows) + 2 * contrast["cases"],
        "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _share_of_source(replay_rows: list, calib_rows: list, assigned: list) -> float:
    """Median over replayed cases of (goals reached under replay) / (goals the source episode reached)."""
    n = len(assigned)
    return float(np.median([r["goals"] / max(calib_rows[assigned[i % n]]["goals"], 1) for i, r in enumerate(replay_rows)]))


def _cached_query(stream, expert, obs: np.ndarray, manifest, path: str) -> np.ndarray:
    """The expert's raw output at ``obs`` (no simulator), saved at ``path`` and reloaded on a rerun."""
    if os.path.isfile(path):
        return np.load(path)["actions"]
    acts = stream.query_actions(expert, obs, manifest)
    np.savez_compressed(path, actions=acts)
    return acts

"""R-161 (direction V4, T4): do expert labels on verified learner-recovery trajectories help a symbolic controller?

``scripts/run_eureka_pen_spin.py --study v4_verified_learner_corrections``. No LLM call. Fitting is enabled for this
study only.

Collection (labels manifest, one fresh process per cell): the frozen affine controller hands over to the pinned expert
at steps 48, 72, 96 and 120, plus the expert from reset. A *recovery window* is the 120 steps of observations and
executed expert actions from a takeover on, kept only when that exact continuation achieved sustained success; the
takeover-step states are the *anchors*.

Two arms fit the frozen affine controller's residual with the checked interaction dictionary (caps 512 and 2048,
residual scales 0.5, 0.75, 1.0):

* **learner**: the recovery-window labels plus an equal number of teacher rehearsal labels (a seeded uniform draw from
  the labels manifest's own expert-from-reset batch);
* **teacher_state_only** (the control): each recovery label replaced by a label at the same absolute control step from
  an independent expert episode (R-153's archived teacher trace), with the same rehearsal labels.

Everything deriving from one source reset case is in one partition (fit or held out). Capacity checks use the deployed
clamped controller at scale 1.0 on held-out cases: at least 80% of executed-action variance on the arm's target
distribution and, for the learner arm, on the anchors. No learner cap passing means no candidate rollout. Otherwise the
probe manifest selects one candidate per arm by rollout, and the two frozen candidates and the affine reference run the
confirmation manifest. The registered metric is the paired competence-gate difference, learner minus control. The
controller is stateless: the correction acts wherever its features take it; there is no clock.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import (capacity_parent, cases, interaction_parent, observation_audit, qualification,
                                        takeover)
from lares.utils.hashing import sha256_file

STUDY = "v4_verified_learner_corrections"
TAKEOVER_STEPS = (48, 72, 96, 120)
WINDOW = 120
ARMS = ("learner", "teacher_state_only")
SELECTION_RULE = ("per arm, on the probe manifest: more sustained successes, then higher competence-gate rate (at "
                  "least 3 goals and retention through step 300), then larger mean net rotation about the spin axis, "
                  "then the smaller cap, then the smaller residual scale")


def manifests(block: dict, manifest_dir: str) -> dict:
    specs = [(role, int(block[f"{role}_seed"]), int(block[f"{role}_cases"]), f"v4_correction_{role}")
             for role in ("labels", "probe", "confirmation", "video")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


# ---------------------------------------------------------------------------
#  Labels
# ---------------------------------------------------------------------------


def recovery_labels(traces: dict, rows: dict) -> dict:
    """Verified recovery windows: ``traces[s]`` / ``rows[s]`` are the takeover-at-``s`` cell's trace and rows."""
    obs, act, group, step, anchor, windows = [], [], [], [], [], 0
    for s in sorted(traces):
        tr = traces[s]
        for i, row in enumerate(rows[s]):
            if not row["sustained"]:
                continue
            end = min(s + WINDOW, int(tr["length"][i]), tr["obs"].shape[1])
            if end <= s:
                continue
            obs.append(tr["obs"][i, s:end])
            act.append(tr["actions"][i, s:end])
            group += [i] * (end - s)
            step += list(range(s, end))
            anchor += [True] + [False] * (end - s - 1)
            windows += 1
    if not windows:
        return {"windows": 0}
    return {"windows": windows, "obs": np.concatenate(obs).astype(np.float32),
            "act": np.concatenate(act).astype(np.float64), "group": np.asarray(group), "step": np.asarray(step),
            "anchor": np.asarray(anchor)}


def rehearsal_labels(trace: dict, rows: list, n: int, seed: int) -> dict:
    """``n`` teacher labels drawn uniformly over the in-play steps of the batch's successful expert episodes."""
    pool = [(i, t) for i, row in enumerate(rows) if row["sustained"] for t in range(int(trace["length"][i]))]
    if not pool:
        raise SystemExit("the expert-from-reset batch has no successful episode: no rehearsal labels")
    rng = np.random.default_rng(int(seed))
    pick = rng.choice(len(pool), size=int(n), replace=n > len(pool))
    i, t = np.array([pool[k][0] for k in pick]), np.array([pool[k][1] for k in pick])
    return {"obs": trace["obs"][i, t].astype(np.float32), "act": trace["actions"][i, t].astype(np.float64),
            "group": i, "step": t}


def step_matched_teacher_labels(recovery: dict, t_obs: np.ndarray, t_act: np.ndarray, t_len, successes: list) -> dict:
    """For each recovery label, the label at the same control step of an independent expert episode (the source
    case's index picks the episode); it stays in its source case's group."""
    if not successes:
        raise SystemExit("the archived teacher trace has no successful episode")
    ep = np.array([successes[int(g) % len(successes)] for g in recovery["group"]])
    t = np.minimum(recovery["step"], np.asarray(t_len)[ep] - 1)
    return {"obs": t_obs[ep, t].astype(np.float32), "act": t_act[ep, t].astype(np.float64),
            "group": recovery["group"].copy(), "step": t}


def stack(*parts) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "act", "group")}


# ---------------------------------------------------------------------------
#  Fit, capacity checks, selection
# ---------------------------------------------------------------------------


def affine_mean(policy, obs: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return policy(torch.as_tensor(obs))[0].numpy().astype(np.float64)


def explained(policy, model: dict, part: dict, held: np.ndarray):
    """Held-out executed-action variance explained by the deployed controller at scale 1.0 (``None`` below 2 rows)."""
    keep = np.isin(part["group"], held)
    if "mask" in part:
        keep &= part["mask"]
    if keep.sum() < 2:
        return None
    obs, act = part["obs"][keep], part["act"][keep]
    pred = affine_mean(policy, obs) + interaction_parent.correction("interaction", model,
                                                                    observation_audit.retained_inputs(obs))
    return interaction_parent.variance_explained(pred, act)


def passes(rec: dict, arm: str) -> bool:
    need = [rec["target"]] + ([rec["anchors"]] if arm == "learner" else [])
    return all(v is not None and v >= interaction_parent.VARIANCE_FLOOR for v in need)


def _key(cell: dict, cap: int, scale: float) -> tuple:
    return (cell["sustained"], cell["gate_rate"], cell["net_rotation_rad_mean"], -cap, -scale)


def select(probe: dict) -> dict:
    """``probe[arm][(cap, scale)]`` cell summaries -> ``{arm: {"cap", "scale"}}``."""
    out = {}
    for arm in ARMS:
        cap, scale = max(probe[arm], key=lambda cs: _key(probe[arm][cs], *cs))
        out[arm] = {"cap": cap, "scale": scale}
    return out


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    from lares.core.obs_schema import get_obs_schema
    from lares.core.policy_validator import validate_policy
    from lares.envs.eureka_pen_spin.backend import TakeoverActor
    from lares.eval.runner import PolicyActor

    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    policy, parent_record = takeover.parent(block)
    affine_state = policy.state_dict()
    frozen = manifests(block, manifest_dir)
    affine_actor = PolicyActor(policy, deterministic=True, name="affine")

    # 1. collection
    labels_m = frozen["labels"][1]
    traces, rows = {}, {}
    for s in TAKEOVER_STEPS:
        actor = TakeoverActor(PolicyActor(policy, deterministic=True, name="affine"), expert, s,
                              os.path.join(out_dir, "isaacgym"))
        rows[s] = qualification.run_cell(stream_factory, actor, labels_m, out_dir, f"labels_takeover_{s}")
        traces[s] = takeover.load_trace(out_dir, f"labels_takeover_{s}")
    expert_rows = qualification.run_cell(stream_factory, expert, labels_m, out_dir, "labels_expert")
    expert_trace = takeover.load_trace(out_dir, "labels_expert")
    collection = {"takeover_sustained": {str(s): int(sum(r["sustained"] for r in rows[s])) for s in TAKEOVER_STEPS},
                  "expert_sustained": int(sum(r["sustained"] for r in expert_rows)), "cases": len(labels_m)}
    summary = {"study": STUDY, "parent": parent_record, "selection_rule": SELECTION_RULE,
               "takeover_steps": list(TAKEOVER_STEPS), "window": WINDOW,
               "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
               "collection": collection, "qualified": True}

    def finish(extra):
        summary.update(extra)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    recovery = recovery_labels(traces, rows)
    collected = (len(TAKEOVER_STEPS) + 1) * len(labels_m)
    if not recovery["windows"]:
        return finish({"stopped": "no verified recovery window was collected; no fit and no candidate rollout",
                       "episodes_run": collected})

    # 2. the two label sets, grouped by source reset case
    with open(os.path.join(block["parent_dir"], "teacher_expert.json"), encoding="utf-8") as f:
        tcell = json.load(f)
    if tcell.get("trace_sha256") and sha256_file(tcell["trace_path"]) != tcell["trace_sha256"]:
        raise SystemExit("the archived teacher trace is not the recorded one")
    tdata = np.load(tcell["trace_path"])
    t_ok = [i for i, r in enumerate(tcell["episodes"]) if r["sustained"]]
    rehearsal = rehearsal_labels(expert_trace, expert_rows, len(recovery["obs"]), int(block["rehearsal_seed"]))
    matched = step_matched_teacher_labels(recovery, tdata["obs"], tdata["actions"], tdata["length"], t_ok)
    data = {"learner": stack(recovery, rehearsal), "teacher_state_only": stack(matched, rehearsal)}
    _, held = capacity_parent.split_episodes(len(labels_m), block["val_fraction"])
    held = np.asarray(held)
    labels = {"recovery_windows": int(recovery["windows"]), "recovery_labels": int(len(recovery["obs"])),
              "rehearsal_labels": int(len(rehearsal["obs"])), "anchors": int(recovery["anchor"].sum()),
              "held_out_cases": held.tolist(),
              "held_out_anchors": int((recovery["anchor"] & np.isin(recovery["group"], held)).sum())}

    # 3. fits and capacity checks
    fits_path = os.path.join(out_dir, "fits.json")
    if os.path.isfile(fits_path):
        with open(fits_path, encoding="utf-8") as f:
            models = json.load(f)
    else:
        models = {}
        for arm in ARMS:
            d = data[arm]
            tr = ~np.isin(d["group"], held)
            base = observation_audit.retained_inputs(d["obs"][tr])
            resid = d["act"][tr] - affine_mean(policy, d["obs"][tr])
            models[arm] = {str(cap): interaction_parent.fit_arm("interaction", base, resid, k)
                           for cap, k in interaction_parent.CAPS.items()}
        with open(fits_path, "w", encoding="utf-8") as f:
            json.dump(models, f)
    parts = {"recovery": recovery, "rehearsal": rehearsal, "step_matched_teacher": matched,
             "anchors": {**recovery, "mask": recovery["anchor"]}}
    recon = {}
    for arm in ARMS:
        recon[arm] = {}
        for cap in interaction_parent.CAPS:
            m = models[arm][str(cap)]
            rec = {"target": explained(policy, m, data[arm], held),
                   **{name: explained(policy, m, part, held) for name, part in parts.items()}}
            rec["passes"] = passes(rec, arm)
            recon[arm][str(cap)] = rec
    caps = [cap for cap in interaction_parent.CAPS if recon["learner"][str(cap)]["passes"]]
    summary.update(labels=labels, reconstruction=recon, learner_caps_passing=caps)
    if not caps:
        return finish({"stopped": "no learner cap passed the capacity checks; no candidate rollout was run",
                       "episodes_run": collected})

    def actor(arm, cap, scale):
        src = interaction_parent.source("interaction", models[arm][str(cap)], scale, affine_state)
        path = os.path.join(out_dir, f"src_{arm}_{cap}_{scale}.py")
        if not os.path.isfile(path):
            report = validate_policy(interaction_parent.build_policy(src), cases.OBS_DIM, cases.NUM_ACTIONS, source=src,
                                     schema=get_obs_schema(cases.TASK_ID), forbid_scale_parameters=True)
            if not report.ok:
                raise SystemExit(f"{arm} {cap} {scale} fails the validator: {[str(e) for e in report.errors]}")
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
        return PolicyActor(interaction_parent.build_policy(src), deterministic=True, name=f"{arm}_{cap}_{scale}")

    # 4. probe: rollout selection
    probe_m = frozen["probe"][1]
    probe = {arm: {(cap, s): capacity_parent.cell_summary(qualification.run_cell(
        stream_factory, actor(arm, cap, s), probe_m, out_dir, f"probe_{arm}_{cap}_{s}"))
        for cap in (caps if arm == "learner" else list(interaction_parent.CAPS)) for s in interaction_parent.SCALES}
        for arm in ARMS}
    probe_affine = capacity_parent.cell_summary(qualification.run_cell(stream_factory, affine_actor, probe_m, out_dir,
                                                                       "probe_affine"))
    chosen = select(probe)
    record = {"rule": SELECTION_RULE, "selected": chosen, "probe_affine": probe_affine,
              "probe": {arm: {f"{c}_{s}": v for (c, s), v in probe[arm].items()} for arm in ARMS}}
    selection_path = os.path.join(out_dir, "selection.json")
    if os.path.isfile(selection_path):
        with open(selection_path, encoding="utf-8") as f:
            if json.load(f)["selected"] != chosen:
                raise SystemExit(f"{selection_path} records a different selection")
    else:
        with open(selection_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)

    # 5. confirmation
    conf_m = frozen["confirmation"][1]
    conf = {arm: qualification.run_cell(stream_factory, actor(arm, chosen[arm]["cap"], chosen[arm]["scale"]), conf_m,
                                        out_dir, f"confirmation_{arm}") for arm in ARMS}
    conf["affine"] = qualification.run_cell(stream_factory, affine_actor, conf_m, out_dir, "confirmation_affine")

    def pair(a, b):
        return {"gate": interaction_parent.paired_gate({"confirmation": conf[a]}, {"confirmation": conf[b]}),
                "sustained": takeover.paired_success({"confirmation": conf[a]}, {"confirmation": conf[b]})}

    n_probe = (len(probe["learner"]) + len(probe["teacher_state_only"]) + 1) * len(probe_m)
    return finish({"selection": record,
                   "confirmation": {**{arm: capacity_parent.cell_summary(r) for arm, r in conf.items()},
                                    "contrast": pair("learner", "teacher_state_only"),
                                    "learner_minus_affine": pair("learner", "affine"),
                                    "control_minus_affine": pair("teacher_state_only", "affine")},
                   "episodes_run": collected + n_probe + 3 * len(conf_m)})

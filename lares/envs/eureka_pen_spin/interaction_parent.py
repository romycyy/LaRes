"""R-156 (direction V4): does an interaction dictionary over the retained inputs give a goal-reaching parent?

``scripts/run_eureka_pen_spin.py --study v4_interaction_capacity_parent``. No LLM call. Fitting is enabled for this
study only, and it is D-105's deterministic procedure: per joint, forward selection on R-153's training episodes and
least-squares refits of the residual the frozen R-153 affine controller leaves on the expert's executed actions.

Two arms over the same 28 retained inputs (20 actuated joint positions, the pen and goal angle features, the angle
error, the pen's offset), with dictionaries frozen here before any fit:

* ``interaction``: the inputs and all their pairwise products including squares (434 terms).
* ``additive`` (the control): per input ``x``, ``x^2``, ``x^3`` and five hinge terms ``relu(x - knot)`` (224 terms).

Caps of 512 and 2048 coefficients are 25 and 102 selected terms per joint. A fitted controller is the frozen affine
controller plus ``scale`` times the sparse correction, emitted as a checked ``GeneratedPolicy`` source; the three
"checkpoints" per arm and cap are the residual scales 0.5, 0.75 and 1.0.

Reconstruction is a capacity gate on the interaction arm only (scale 1.0: at least 80% of training and held-out
executed-action variance explained, gap at most 0.10) and never ranks a candidate. If no interaction cap passes, the
study stops before any rollout. Otherwise: probe (rollout selection), then the selected interaction controller, the
cap-matched additive control and the frozen affine controller on four development manifests. The registered metric is
the paired difference in competence-gate rate (three goals and retention through step 300), interaction minus additive.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import capacity_parent, cases, observation_audit, qualification
from lares.envs.eureka_pen_spin.symbolic_bootstrap import _HELPERS, ZERO_ACTION
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file, sha256_text

STUDY = "v4_interaction_capacity_parent"
ARMS = ("interaction", "additive")
CAPS = {512: 25, 2048: 102}          # coefficient cap -> selected terms per joint
SCALES = (0.5, 0.75, 1.0)
KNOTS = (-0.6, -0.3, 0.0, 0.3, 0.6)
N_INPUTS = 28
VARIANCE_FLOOR = 0.80
GAP_CEILING = 0.10
SELECTION_RULE = ("interaction candidate: highest competence-gate rate on the probe (at least 3 goals and retention "
                  "through step 300), then more sustained successes, then larger mean net rotation about the spin "
                  "axis, then the smaller cap, then the smaller residual scale; additive control: the same rule over "
                  "its residual scales at the selected interaction candidate's cap")
_IU = np.triu_indices(N_INPUTS)

_TEMPLATE = '''
class GeneratedPolicy(SymbolicPolicy):
    """The frozen R-153 affine controller plus SCALE times a sparse correction: per joint, K terms of the __ARM__
    dictionary over the 28 retained inputs (see lares/envs/eureka_pen_spin/interaction_parent.py)."""
__HELPERS__
    ACT = __ACT__
    SCALE = __SCALE__
    ARM = "__ARM__"
    KNOTS = __KNOTS__
    I0 = __I0__
    I1 = __I1__
    TERMS = __TERMS__
    AFFINE = __AFFINE__

    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.bias = nn.Parameter(torch.tensor(self.AFFINE["bias"]))
        self.stiff = nn.Parameter(torch.tensor(self.AFFINE["stiff"]))
        self.push = nn.Parameter(torch.tensor(self.AFFINE["push"]))
        self.centre = nn.Parameter(torch.tensor(self.AFFINE["centre"]))
        self.weight = nn.Parameter(torch.tensor(__WEIGHT__))
        self.shift = nn.Parameter(torch.tensor(__SHIFT__))

    def get_param_ranges(self):
        return {"bias": (-1.5, 1.5), "stiff": (-4.0, 4.0), "push": (-4.0, 4.0), "centre": (-12.0, 12.0),
                "weight": (-__WMAX__, __WMAX__), "shift": (-__SMAX__, __SMAX__)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        err = gs2 * c2 - gc2 * s2
        q = self.obs_field(obs, "hand_dof_pos")[:, self.ACT]
        mean = self.bias + self.stiff * q + self.push * err.unsqueeze(1)
        wrist = torch.stack([self.centre[0] * offset[:, 0] + self.centre[1] * offset[:, 1],
                             self.centre[2] * offset[:, 0] + self.centre[3] * offset[:, 1]], dim=1)
        mean = torch.cat([mean[:, :2] + wrist, mean[:, 2:]], dim=1)
        x = torch.cat([q, torch.stack([c2, s2, gc2, gs2, err], dim=1), offset], dim=1)
        if self.ARM == "interaction":
            feats = torch.cat([x, x[:, self.I0] * x[:, self.I1]], dim=1)
        else:
            hinges = [torch.relu(x - k) for k in self.KNOTS]
            feats = torch.cat([x, x * x, x * x * x] + hinges, dim=1)
        terms = torch.tensor(self.TERMS, dtype=torch.long, device=obs.device)
        correction = (feats[:, terms] * self.weight).sum(dim=2) + self.shift
        mean = mean + self.SCALE * correction
        return mean, self.fixed_std(mean)
'''


def spec_hashes() -> dict:
    """What the config's ``frozen`` block must equal: the template, dictionaries, thresholds and rule."""
    return {"template_sha256": sha256_text(_TEMPLATE + _HELPERS), "selection_rule_sha256": sha256_text(SELECTION_RULE),
            "knots": list(KNOTS), "caps": {str(k): v for k, v in CAPS.items()}, "scales": list(SCALES),
            "variance_floor": VARIANCE_FLOOR, "gap_ceiling": GAP_CEILING,
            "gate_goals": capacity_parent.GATE_GOALS, "gate_step": capacity_parent.GATE_STEP}


def require_frozen(block: dict) -> dict:
    live = spec_hashes()
    if block.get("frozen") != live:
        raise SystemExit(f"{STUDY}: the config's frozen block does not match the code; live values:\n"
                         f"{json.dumps(live, indent=1)}")
    return live


def manifests(block: dict, manifest_dir: str) -> dict:
    specs = [("probe", int(block["probe_seed"]), int(block["probe_cases"]), "v4_interaction_probe")]
    specs += [(f"development_s{int(s)}", int(s), int(block["development_cases"]), "v4_interaction_development")
              for s in block["development_seeds"]]
    specs += [("video", int(block["video_seed"]), int(block["video_cases"]), "v4_interaction_video")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


# ---------------------------------------------------------------------------
#  Dictionaries and the fit
# ---------------------------------------------------------------------------


def dictionary(arm: str, base: np.ndarray) -> np.ndarray:
    """The arm's feature matrix from the 28 retained inputs, in the column order the emitted source uses."""
    if arm == "interaction":
        return np.concatenate([base, base[:, _IU[0]] * base[:, _IU[1]]], axis=1)
    return np.concatenate([base, base ** 2, base ** 3] + [np.maximum(base - k, 0.0) for k in KNOTS], axis=1)


def fit_arm(arm: str, base_tr: np.ndarray, resid_tr: np.ndarray, k: int) -> dict:
    """Forward selection per joint on standardised features, returned as raw-feature terms, weights and shifts."""
    F = dictionary(arm, base_tr)
    mu, sd = F.mean(0), F.std(0)
    keep = np.flatnonzero(sd > 1e-8)
    X = (F[:, keep] - mu[keep]) / sd[keep]
    terms, weight, shift = [], [], []
    for j in range(resid_tr.shape[1]):
        cols, coef, b = observation_audit.forward_select(X, resid_tr[:, j], k)
        raw = keep[cols]
        w = coef / sd[raw]
        terms.append([int(c) for c in raw])
        weight.append([float(v) for v in w])
        shift.append(float(b - (w * mu[raw]).sum()))
    return {"terms": terms, "weight": weight, "shift": shift}


def correction(arm: str, model: dict, base: np.ndarray) -> np.ndarray:
    F = dictionary(arm, base)
    return np.stack([F[:, t] @ np.asarray(w) + s for t, w, s in zip(model["terms"], model["weight"], model["shift"])],
                    axis=1)


def source(arm: str, model: dict, scale: float, affine_state: dict) -> str:
    """The checked ``GeneratedPolicy`` source of one fitted controller."""
    affine = {k: [float(v) for v in affine_state[k].reshape(-1).tolist()] for k in ("bias", "stiff", "push", "centre")}
    wmax = float(np.abs(np.asarray(model["weight"])).max()) * 1.01 + 1.0
    smax = float(np.abs(np.asarray(model["shift"])).max()) * 1.01 + 1.0
    out = _TEMPLATE.replace("__HELPERS__", _HELPERS.replace("__ZERO__", repr(ZERO_ACTION)))
    for key, value in (("__ACT__", capacity_parent.ACTUATED), ("__SCALE__", float(scale)), ("__ARM__", arm),
                       ("__KNOTS__", list(KNOTS)), ("__I0__", [int(i) for i in _IU[0]]),
                       ("__I1__", [int(i) for i in _IU[1]]), ("__TERMS__", model["terms"]), ("__AFFINE__", affine),
                       ("__WEIGHT__", model["weight"]), ("__SHIFT__", model["shift"]), ("__WMAX__", wmax),
                       ("__SMAX__", smax)):
        out = out.replace(key, value if isinstance(value, str) else repr(value))
    return out.strip() + "\n"


def build_policy(src: str):
    """A policy from an emitted source, at the values the source declares."""
    from lares.core.obs_schema import active_schema, get_obs_schema
    from lares.core.policy_generation import GENERATED_IMPORTS
    from lares.envs.eureka_pen_spin import child

    ns = {}
    exec(GENERATED_IMPORTS + src, ns)
    with active_schema(get_obs_schema(cases.TASK_ID)):
        state = ns["GeneratedPolicy"](cases.OBS_DIM, cases.NUM_ACTIONS).state_dict()
    return child.build_policy(src, state, 0.1, cases.OBS_DIM, cases.NUM_ACTIONS, cases.TASK_ID)


def variance_explained(pred: np.ndarray, act: np.ndarray) -> float:
    var = float(((act - act.mean(0)) ** 2).mean())
    return 1.0 - float(((np.clip(pred, -1.0, 1.0) - act) ** 2).mean()) / var


def passes_gate(rec: dict) -> bool:
    return bool(rec["train"] >= VARIANCE_FLOOR and rec["held_out"] >= VARIANCE_FLOOR
                and abs(rec["train"] - rec["held_out"]) <= GAP_CEILING)


# ---------------------------------------------------------------------------
#  Selection and the contrast
# ---------------------------------------------------------------------------


def _key(cell: dict, cap: int, scale: float) -> tuple:
    return (cell["gate_rate"], cell["sustained"], cell["net_rotation_rad_mean"], -cap, -scale)


def select(probe: dict, caps: list) -> dict:
    """``probe[arm][(cap, scale)]`` cell summaries -> the interaction candidate and its cap-matched additive control."""
    inter = max(((c, s) for c in caps for s in SCALES), key=lambda cs: _key(probe["interaction"][cs], *cs))
    add = max(((inter[0], s) for s in SCALES), key=lambda cs: _key(probe["additive"][cs], *cs))
    return {"interaction": {"cap": inter[0], "scale": inter[1]}, "additive": {"cap": add[0], "scale": add[1]}}


def paired_gate(a_cells: dict, b_cells: dict) -> dict:
    diffs, per = [], {}
    for name, rows in a_cells.items():
        other = b_cells[name]
        if [r["case_id"] for r in rows] != [r["case_id"] for r in other]:
            raise ValueError(f"{name}: the two arms do not cover the same cases in the same order")
        d = capacity_parent.gate(rows) - capacity_parent.gate(other)
        per[name] = float(d.mean())
        diffs += d.tolist()
    s = t_summary(diffs)
    return {"cases": s["n"], "gate_statistics": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"],
            "by_manifest": per}


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def _fits(block: dict, out_dir: str) -> tuple:
    """Fit (or reload) the four models; returns ``(models, reconstruction, affine_state, equivalence)``."""
    import torch

    src = block["source_dir"]
    with open(os.path.join(src, "teacher_expert.json"), encoding="utf-8") as f:
        cell = json.load(f)
    with open(os.path.join(src, "summary.json"), encoding="utf-8") as f:
        prior = json.load(f)
    data = np.load(cell["trace_path"])
    obs, actions, length = data["obs"], data["actions"], data["length"]
    train_ep, val_ep = capacity_parent.split_episodes(len(length), block["val_fraction"])
    if val_ep != prior["fitting"]["held_out_episodes"]:
        raise SystemExit("the held-out episodes differ from the ones R-153 recorded")
    state_path = os.path.join(src, "state_affine_1000.pt")
    if sha256_file(state_path) != prior["fitting"]["families"]["affine"]["state_sha256"]["1000"]:
        raise SystemExit(f"{state_path} is not the state R-153 recorded")
    affine_state = torch.load(state_path)
    otr, atr = capacity_parent.transitions(obs, actions, length, train_ep)
    ova, ava = capacity_parent.transitions(obs, actions, length, val_ep)
    atr, ava = atr.astype(np.float64), ava.astype(np.float64)
    affine = capacity_parent.build_policy("affine", affine_state)
    with torch.no_grad():
        mtr = affine(torch.as_tensor(otr))[0].numpy().astype(np.float64)
        mva = affine(torch.as_tensor(ova))[0].numpy().astype(np.float64)
    btr, bva = observation_audit.retained_inputs(otr), observation_audit.retained_inputs(ova)
    path = os.path.join(out_dir, "fits.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            models = json.load(f)
    else:
        models = {arm: {str(cap): fit_arm(arm, btr, atr - mtr, k) for cap, k in CAPS.items()} for arm in ARMS}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(models, f)
    recon = {"affine_only": {"train": variance_explained(mtr, atr), "held_out": variance_explained(mva, ava)}}
    for arm in ARMS:
        recon[arm] = {}
        for cap in CAPS:
            m = models[arm][str(cap)]
            recon[arm][str(cap)] = {
                "coefficients": int(sum(len(t) for t in m["terms"])),
                **{f"scale_{s}": {"train": variance_explained(mtr + s * correction(arm, m, btr), atr),
                                  "held_out": variance_explained(mva + s * correction(arm, m, bva), ava)}
                   for s in SCALES}}
            full = recon[arm][str(cap)]["scale_1.0"]
            recon[arm][str(cap)].update(train=full["train"], held_out=full["held_out"], passes_gate=passes_gate(full))
    # the emitted source must compute what the fit computed
    m = models["interaction"][str(max(CAPS))]
    policy = build_policy(source("interaction", m, 1.0, affine_state))
    with torch.no_grad():
        got = policy(torch.as_tensor(ova[:2000]))[0].numpy()
    want = mva[:2000] + correction("interaction", m, bva[:2000])
    equivalence = float(np.abs(got - want).max())
    return models, recon, affine_state, equivalence


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    from lares.core.obs_schema import get_obs_schema
    from lares.core.policy_validator import validate_policy
    from lares.eval.runner import PolicyActor

    frozen_hashes = require_frozen(block)
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)
    models, recon, affine_state, equivalence = _fits(block, out_dir)
    caps = [cap for cap in CAPS if recon["interaction"][str(cap)]["passes_gate"]]
    summary = {"study": STUDY, "frozen": frozen_hashes, "source_dir": block["source_dir"],
               "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
               "reconstruction": recon, "source_matches_fit_max_abs_error": equivalence,
               "interaction_caps_passing_gate": caps, "qualified": True}
    if not caps:
        summary.update(stopped="no interaction cap passed the reconstruction gate; no rollout was run", episodes_run=0)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    def actor(arm, cap, scale):
        src = source(arm, models[arm][str(cap)], scale, affine_state)
        path = os.path.join(out_dir, f"src_{arm}_{cap}_{scale}.py")
        if not os.path.isfile(path):
            policy = build_policy(src)
            report = validate_policy(policy, cases.OBS_DIM, cases.NUM_ACTIONS, source=src,
                                     schema=get_obs_schema(cases.TASK_ID), forbid_scale_parameters=True)
            if not report.ok:
                raise SystemExit(f"{arm} {cap} {scale} fails the validator: {[str(e) for e in report.errors]}")
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
        return PolicyActor(build_policy(src), deterministic=True, name=f"{arm}_{cap}_{scale}")

    affine_actor = PolicyActor(capacity_parent.build_policy("affine", affine_state), deterministic=True, name="affine")
    probe_m = frozen["probe"][1]
    probe = {arm: {(cap, s): capacity_parent.cell_summary(qualification.run_cell(
        stream_factory, actor(arm, cap, s), probe_m, out_dir, f"probe_{arm}_{cap}_{s}"))
        for cap in (caps if arm == "interaction" else list(CAPS)) for s in SCALES} for arm in ARMS}
    probe_affine = capacity_parent.cell_summary(qualification.run_cell(stream_factory, affine_actor, probe_m, out_dir,
                                                                       "probe_affine"))
    probe_hold = capacity_parent.cell_summary(qualification.run_cell(stream_factory, hold, probe_m, out_dir, "probe_hold"))
    chosen = select(probe, caps)
    record = {"rule": SELECTION_RULE, "selected": chosen, "probe_affine": probe_affine, "probe_hold": probe_hold,
              "probe": {arm: {f"{c}_{s}": v for (c, s), v in probe[arm].items()} for arm in ARMS}}
    selection_path = os.path.join(out_dir, "selection.json")
    if os.path.isfile(selection_path):
        with open(selection_path, encoding="utf-8") as f:
            if json.load(f)["selected"] != chosen:
                raise SystemExit(f"{selection_path} records a different selection")
    else:
        with open(selection_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)

    cells = {arm: {} for arm in ARMS + ("affine",)}
    for role, (_, m) in frozen.items():
        if not role.startswith("development"):
            continue
        for arm in ARMS:
            c = chosen[arm]
            cells[arm][role] = qualification.run_cell(stream_factory, actor(arm, c["cap"], c["scale"]), m, out_dir,
                                                      f"{role}_{arm}")
        cells["affine"][role] = qualification.run_cell(stream_factory, affine_actor, m, out_dir, f"{role}_affine")
    flat = {arm: [r for rows in cells[arm].values() for r in rows] for arm in cells}
    n_probe = (len(probe["interaction"]) + len(probe["additive"]) + 2) * len(probe_m)
    summary.update(
        selection=record,
        development={**{arm: capacity_parent.cell_summary(rows) for arm, rows in flat.items()},
                     "contrast": paired_gate(cells["interaction"], cells["additive"]),
                     "interaction_minus_affine": paired_gate(cells["interaction"], cells["affine"])},
        episodes_run=n_probe + sum(len(rows) for rows in flat.values()))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

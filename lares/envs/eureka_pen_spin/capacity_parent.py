"""R-153 (direction V4, T3 pilot): can a fitted symbolic family reach goals where the cold gaits could not?

``scripts/run_eureka_pen_spin.py --study v4_t5_capacity_parent``. No LLM call. Fitting is enabled for this study only.

Two nested families, frozen and hashed into the config before any label of this study is collected (their design is
informed by the implementer's reading of R-149's teacher statistics, so they are not label-naive):

* ``affine`` (64 fitted coefficients): per actuated joint a bias, a gain on that joint's own position and a gain on the
  sine of the doubled pen-to-goal angle in the spin plane; four wrist gains on the pen's offset from the goal position.
* ``gated`` (244): the same sixty per-joint coefficients in each of four phases of the pen's doubled world angle in the
  spin plane, blended by gates that sum to one; the same four wrist gains. Equal coefficients across phases is ``affine``.

Protocol: the expert runs the 64-case teacher manifest once; both families are fitted to its executed actions by
deterministic MSE (``clip_params`` after every step; fitting seeds 0 and 1 are a fitting namespace, not pool seeds);
checkpoints at the configured steps. Reconstruction error, train and held out by episode and by phase, is a
representability diagnostic only: nothing is selected on it. Six checkpoint arms and the hold run the probe manifest;
each family's checkpoint is rollout-selected; the nominated parent is frozen; both finalists and the hold run the
development manifest. The registered metric is the paired difference, nominated parent minus hold, in the share of cases
passing the **competence gate**: at least three goals and the pen retained through step 300. Passing it is partial
competence, not spinning.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import cases, layout, qualification
from lares.envs.eureka_pen_spin.symbolic_bootstrap import _HELPERS, ZERO_ACTION, net_rotation
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file, sha256_text

STUDY = "v4_t5_capacity_parent"
GATE_GOALS = 3
GATE_STEP = 300
ELIGIBLE_RATE = 0.20
SELECTION_RULE = ("per family, the checkpoint with the highest competence-gate rate on the probe manifest (at least 3 "
                  "goals and retention through step 300), then more sustained successes, then larger mean net rotation "
                  "about the spin axis, then the earlier checkpoint; the nominated parent is the finalist with the "
                  "higher probe gate rate, ties to the smaller family; it is eligible only with a development gate rate "
                  "of at least 0.20 and a positive lower paired bound against the hold")
FAMILIES = ("affine", "gated")  # smaller first: the nomination tie-break

#: ``hand_dof_pos`` columns of the twenty actuated joints, in action order.
ACTUATED = [int(i) for i in layout.ACTUATED_INDICES]

_AFFINE = '''
class GeneratedPolicy(SymbolicPolicy):
    """Per joint: a bias, a gain on the joint's own position and a gain on the sine of the doubled pen-to-goal angle
    in the spin plane. The wrist also leans with the pen's offset from the goal position. 64 coefficients."""
__HELPERS__
    ACT = __ACT__

    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.bias = nn.Parameter(torch.tensor(self.ZERO))
        self.stiff = nn.Parameter(torch.full((20,), -0.1))
        self.push = nn.Parameter(torch.full((20,), 0.1))
        self.centre = nn.Parameter(torch.full((4,), 1.0))

    def get_param_ranges(self):
        return {"bias": (-1.5, 1.5), "stiff": (-4.0, 4.0), "push": (-4.0, 4.0), "centre": (-12.0, 12.0)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        err = (gs2 * c2 - gc2 * s2).unsqueeze(1)
        q = self.obs_field(obs, "hand_dof_pos")[:, self.ACT]
        mean = self.bias + self.stiff * q + self.push * err
        wrist = torch.stack([self.centre[0] * offset[:, 0] + self.centre[1] * offset[:, 1],
                             self.centre[2] * offset[:, 0] + self.centre[3] * offset[:, 1]], dim=1)
        mean = torch.cat([mean[:, :2] + wrist, mean[:, 2:]], dim=1)
        return mean, self.fixed_std(mean)
'''

_GATED = '''
class GeneratedPolicy(SymbolicPolicy):
    """The affine family's sixty per-joint coefficients in each of four phases of the pen's doubled angle in the spin
    plane, blended by four gates that sum to one, plus the same four wrist gains. 244 coefficients."""
__HELPERS__
    ACT = __ACT__

    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.bias = nn.Parameter(torch.tensor(self.ZERO).repeat(4, 1))
        self.stiff = nn.Parameter(torch.full((4, 20), -0.1))
        self.push = nn.Parameter(torch.full((4, 20), 0.1))
        self.centre = nn.Parameter(torch.full((4,), 1.0))

    def get_param_ranges(self):
        return {"bias": (-1.5, 1.5), "stiff": (-4.0, 4.0), "push": (-4.0, 4.0), "centre": (-12.0, 12.0)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        err = (gs2 * c2 - gc2 * s2).unsqueeze(1)
        w = torch.stack([torch.relu(c2), torch.relu(s2), torch.relu(-c2), torch.relu(-s2)], dim=1) ** 2
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
        q = self.obs_field(obs, "hand_dof_pos")[:, self.ACT]
        mean = w @ self.bias + (w @ self.stiff) * q + (w @ self.push) * err
        wrist = torch.stack([self.centre[0] * offset[:, 0] + self.centre[1] * offset[:, 1],
                             self.centre[2] * offset[:, 0] + self.centre[3] * offset[:, 1]], dim=1)
        mean = torch.cat([mean[:, :2] + wrist, mean[:, 2:]], dim=1)
        return mean, self.fixed_std(mean)
'''


def _source(template: str) -> str:
    helpers = _HELPERS.replace("__ZERO__", repr(ZERO_ACTION))
    return template.replace("__HELPERS__", helpers).replace("__ACT__", repr(ACTUATED)).strip() + "\n"


SOURCES = {"affine": _source(_AFFINE), "gated": _source(_GATED)}


def family_hashes() -> dict:
    return {"sources": {name: sha256_text(src) for name, src in SOURCES.items()},
            "selection_rule_sha256": sha256_text(SELECTION_RULE), "gate_goals": GATE_GOALS, "gate_step": GATE_STEP,
            "eligible_rate": ELIGIBLE_RATE}


def require_frozen(block: dict) -> dict:
    live = family_hashes()
    if block.get("frozen") != live:
        raise SystemExit("v4_t5_capacity_parent: the config's frozen block does not match the families "
                         f"(sources, selection rule or thresholds changed); live hashes:\n{json.dumps(live, indent=1)}")
    return live


def build_policy(family: str, state: dict = None):
    """A family member: at its declared initial values, or with ``state`` loaded."""
    from lares.core.obs_schema import active_schema, get_obs_schema
    from lares.core.policy_generation import GENERATED_IMPORTS
    from lares.envs.eureka_pen_spin import child

    src = SOURCES[family]
    if state is None:
        ns = {}
        exec(GENERATED_IMPORTS + src, ns)
        with active_schema(get_obs_schema(cases.TASK_ID)):
            state = ns["GeneratedPolicy"](cases.OBS_DIM, cases.NUM_ACTIONS).state_dict()
    return child.build_policy(src, state, 0.1, cases.OBS_DIM, cases.NUM_ACTIONS, cases.TASK_ID)


def coefficient_count(family: str) -> int:
    return int(sum(p.numel() for p in build_policy(family).parameters()))


# ---------------------------------------------------------------------------
#  Fitting (deterministic MSE on the executed actions) and the representability diagnostic
# ---------------------------------------------------------------------------


def split_episodes(n: int, val_fraction: float, seed: int = 0) -> tuple:
    """(train, held-out) episode indices: a seeded permutation, the last ``val_fraction`` held out (at least one)."""
    order = np.random.default_rng(int(seed)).permutation(int(n))
    k = max(1, int(round(n * float(val_fraction))))
    return sorted(order[:-k].tolist()), sorted(order[-k:].tolist())


def transitions(obs: np.ndarray, actions: np.ndarray, length, episodes: list) -> tuple:
    """In-play (observation, executed action) rows of the named episodes."""
    o = np.concatenate([obs[i, : int(length[i])] for i in episodes], axis=0)
    a = np.concatenate([actions[i, : int(length[i])] for i in episodes], axis=0)
    return o.astype(np.float32), a.astype(np.float32)


def fit(family: str, obs: np.ndarray, act: np.ndarray, checkpoints, seed: int, lr: float, batch: int) -> dict:
    """``{step: state_dict}`` at each checkpoint step, from the declared initial values."""
    import torch

    policy = build_policy(family)
    policy.train()
    o, a = torch.as_tensor(obs), torch.as_tensor(act)
    gen = torch.Generator().manual_seed(int(seed))
    opt = torch.optim.Adam(policy.parameters(), lr=float(lr))
    steps, states = sorted(int(s) for s in checkpoints), {}
    for step in range(1, steps[-1] + 1):
        idx = torch.randint(0, len(o), (int(batch),), generator=gen)
        mean, _ = policy(o[idx])
        loss = ((mean - a[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        policy.clip_params()
        if step in steps:
            states[step] = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    return states


def phase_of(obs: np.ndarray) -> np.ndarray:
    """The gated family's dominant phase (0..3) at each observation."""
    import torch

    policy = build_policy("gated")
    with torch.no_grad():
        c2, s2, _, _, _ = policy._pen(torch.as_tensor(obs))
    w = torch.stack([torch.relu(c2), torch.relu(s2), torch.relu(-c2), torch.relu(-s2)], dim=1)
    return w.argmax(dim=1).numpy()


def reconstruction(family: str, state: dict, obs: np.ndarray, act: np.ndarray) -> dict:
    """Executed-action reconstruction: MSE of the clamped output, overall and by phase, and the share of the
    executed-action variance it explains (1 - MSE / variance about the per-joint mean)."""
    import torch

    policy = build_policy(family, state)
    with torch.no_grad():
        mean, _ = policy(torch.as_tensor(obs))
    err = (np.clip(mean.numpy(), -1.0, 1.0) - act) ** 2
    var = float(((act - act.mean(0)) ** 2).mean())
    phase = phase_of(obs)
    return {"mse": float(err.mean()), "variance_explained": 1.0 - float(err.mean()) / var if var else None,
            "mse_by_phase": [float(err[phase == k].mean()) if (phase == k).any() else None for k in range(4)],
            "phase_share": [float((phase == k).mean()) for k in range(4)],
            "sign_agreement": float((np.sign(mean.numpy()) == np.sign(act))[np.abs(act) > 0.05].mean())}


# ---------------------------------------------------------------------------
#  The gate, the frozen selection rule and the contrast
# ---------------------------------------------------------------------------


def gate(rows: list) -> np.ndarray:
    """Per case: at least three goals and the pen retained through step 300."""
    return np.array([float(r["goals"] >= GATE_GOALS and r["length"] >= GATE_STEP) for r in rows])


def cell_summary(rows: list) -> dict:
    rot = net_rotation(rows)
    return {"cases": len(rows), "gate_rate": float(gate(rows).mean()),
            "sustained": int(sum(r["sustained"] for r in rows)), "drops": int(sum(not r["completed"] for r in rows)),
            "retention_through_step_300": float(np.mean([r["length"] >= GATE_STEP for r in rows])),
            "goals_mean": float(np.mean([r["goals"] for r in rows])),
            "goals_max": int(max(r["goals"] for r in rows)),
            "cases_with_a_goal": int(sum(r["goals"] > 0 for r in rows)),
            "net_rotation_rad_mean": float(rot.mean()),
            "action_saturation_mean": float(np.mean([r.get("action_saturation_rate") or 0.0 for r in rows]))}


def select_checkpoint(probe: dict) -> int:
    """``{step: cell_summary}`` -> the selected step, by the frozen rule."""
    return max(sorted(probe), key=lambda s: (probe[s]["gate_rate"], probe[s]["sustained"],
                                             probe[s]["net_rotation_rad_mean"], -s))


def nominate(finalists: dict) -> str:
    """``{family: cell_summary of its selected checkpoint}`` -> the parent family (ties to the smaller family)."""
    return max(FAMILIES, key=lambda f: (finalists[f]["gate_rate"], -FAMILIES.index(f)))


def paired_gate(parent_rows: list, hold_rows: list) -> dict:
    if [r["case_id"] for r in parent_rows] != [r["case_id"] for r in hold_rows]:
        raise ValueError("the two arms do not cover the same cases in the same order")
    s = t_summary((gate(parent_rows) - gate(hold_rows)).tolist())
    return {"cases": s["n"], "gate_statistics": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"]}


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def manifests(block: dict, manifest_dir: str) -> dict:
    specs = [(role, int(block[f"{role}_seed"]), int(block[f"{role}_cases"]), f"v4_t5_{role}")
             for role in ("teacher", "probe", "development")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


def _fitted_states(block: dict, out_dir: str, trace: dict) -> tuple:
    """Fit both families (or reload their saved checkpoints); returns ``(states, diagnostics)``."""
    import torch

    steps = [int(s) for s in block["checkpoints"]]
    train_ep, val_ep = split_episodes(len(trace["length"]), block["val_fraction"])
    tr = transitions(trace["obs"], trace["actions"], trace["length"], train_ep)
    va = transitions(trace["obs"], trace["actions"], trace["length"], val_ep)
    states, diag = {}, {"train_episodes": len(train_ep), "held_out_episodes": val_ep, "train_transitions": len(tr[0]),
                        "held_out_transitions": len(va[0]), "families": {}}
    for family in FAMILIES:
        paths = {s: os.path.join(out_dir, f"state_{family}_{s}.pt") for s in steps}
        if not all(os.path.isfile(p) for p in paths.values()):
            fitted = fit(family, tr[0], tr[1], steps, int(block["fit_seeds"][family]), block["fit_lr"], block["fit_batch"])
            for s, p in paths.items():
                torch.save(fitted[s], p)
        states[family] = {s: torch.load(p) for s, p in paths.items()}
        initial = build_policy(family).state_dict()
        diag["families"][family] = {
            "coefficients": coefficient_count(family), "fit_seed": int(block["fit_seeds"][family]),
            "state_sha256": {str(s): sha256_file(p) for s, p in paths.items()},
            "initial": {"train": reconstruction(family, initial, *tr), "held_out": reconstruction(family, initial, *va)},
            "checkpoints": {str(s): {"train": reconstruction(family, states[family][s], *tr),
                                     "held_out": reconstruction(family, states[family][s], *va)} for s in steps}}
    return states, diag


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    from lares.eval.runner import PolicyActor

    frozen_hashes = require_frozen(block)
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)

    teacher_rows = qualification.run_cell(stream_factory, expert, frozen["teacher"][1], out_dir, "teacher_expert")
    with open(os.path.join(out_dir, "teacher_expert.json"), encoding="utf-8") as f:
        data = np.load(json.load(f)["trace_path"])
    trace = {k: data[k] for k in ("obs", "actions", "length")}
    states, fitting = _fitted_states(block, out_dir, trace)

    def actor(family, step):
        return PolicyActor(build_policy(family, states[family][step]), deterministic=True, name=f"{family}_{step}")

    probe_m, dev_m = frozen["probe"][1], frozen["development"][1]
    probe = {family: {s: cell_summary(qualification.run_cell(stream_factory, actor(family, s), probe_m, out_dir,
                                                             f"probe_{family}_{s}"))
                      for s in sorted(states[family])} for family in FAMILIES}
    probe_hold = cell_summary(qualification.run_cell(stream_factory, hold, probe_m, out_dir, "probe_hold"))
    selected = {family: select_checkpoint(probe[family]) for family in FAMILIES}
    parent = nominate({family: probe[family][selected[family]] for family in FAMILIES})
    record = {"rule": SELECTION_RULE, "selected_step": selected, "nominated_parent": parent,
              "probe": {f: {str(s): v for s, v in probe[f].items()} for f in FAMILIES}, "probe_hold": probe_hold}
    selection_path = os.path.join(out_dir, "selection.json")
    if os.path.isfile(selection_path):
        with open(selection_path, encoding="utf-8") as f:
            saved = json.load(f)
        if (saved["selected_step"], saved["nominated_parent"]) != (selected, parent):
            raise SystemExit(f"{selection_path} records a different selection")
    else:
        with open(selection_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
    with open(os.path.join(out_dir, f"parent_{parent}.py"), "w", encoding="utf-8") as f:
        f.write(SOURCES[parent])

    dev_rows = {family: qualification.run_cell(stream_factory, actor(family, selected[family]), dev_m, out_dir,
                                               f"development_{family}_{selected[family]}") for family in FAMILIES}
    dev_hold = qualification.run_cell(stream_factory, hold, dev_m, out_dir, "development_hold")
    contrast = paired_gate(dev_rows[parent], dev_hold)
    development = {family: cell_summary(rows) for family, rows in dev_rows.items()}
    eligible = bool(development[parent]["gate_rate"] >= ELIGIBLE_RATE and contrast["ci95"][0] is not None
                    and contrast["ci95"][0] > 0)
    summary = {
        "study": STUDY, "frozen": frozen_hashes,
        "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
        "teacher": qualification.summarise_rows(teacher_rows), "fitting": fitting, "selection": record,
        "parent": parent, "parent_step": selected[parent],
        "parent_state_sha256": fitting["families"][parent]["state_sha256"][str(selected[parent])],
        "development": {**development, "hold": cell_summary(dev_hold), "contrast": contrast,
                        "other_finalist_contrast": {f: paired_gate(dev_rows[f], dev_hold) for f in FAMILIES if f != parent}},
        "parent_eligible": eligible,
        "episodes_run": len(teacher_rows) + 7 * len(probe_m) + 3 * len(dev_m),
        "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

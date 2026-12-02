"""R-155 (direction V4): do the observation blocks R-153's families never read predict what those families miss?

``scripts/run_eureka_pen_spin.py --study v4_omitted_observation_audit``. Archive only: no simulator, no LLM call, no
seed. It reads R-153's saved teacher trace and its episode-disjoint split, and the frozen fitted affine controller.

The target is the affine controller's residual on the expert's executed actions. Two deterministic sparse fits get the
same coefficient budget (``terms_per_joint`` terms for each of the twenty joints, 500 of a 512 cap):

* **baseline**: an expansion of the inputs R-153 retained (the twenty actuated joint positions, the pen and goal angle
  features, the pen-to-goal angle error, the pen's offset): those inputs, their squares and all pairwise products.
* **challenger**: the same dictionary plus linear terms for every observation coordinate R-153 omitted (joint
  velocities and forces, the unactuated joint positions, pen velocities, fingertip states and forces, the previous
  action, and the raw pen and relative quaternions).

Terms are chosen per joint by forward selection on the training episodes only (largest correlation with the current
residual, then a least-squares refit). The registered metric is the held-out executed-action MSE, normalised by the
held-out action variance: baseline minus challenger, with a t interval over the held-out episodes. Because the previous
action predicts the next one largely by the label's own autocorrelation, the challenger is also reported with that
block excluded, and with each omitted block excluded in turn (blockwise attribution).

This is a reconstruction diagnostic. It says nothing about control, and nothing may be selected on it.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import capacity_parent, cases
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file

STUDY = "v4_omitted_observation_audit"
#: Observation blocks R-153's families never read (``hand_dof_pos`` contributes only its unactuated columns).
OMITTED_BLOCKS = ("hand_dof_vel", "hand_dof_force", "hand_dof_pos_unactuated", "obj_linvel", "obj_angvel",
                  "fingertip_state", "fingertip_force", "last_action", "obj_pos", "obj_rot", "rel_rot")


def manifests(block: dict, manifest_dir: str) -> dict:
    return {}


# ---------------------------------------------------------------------------
#  Dictionaries
# ---------------------------------------------------------------------------


def retained_inputs(obs: np.ndarray) -> np.ndarray:
    """The 28 quantities R-153's families read: 20 actuated joint positions, cos and sin of the doubled pen and goal
    angles in the spin plane, the angle error, and the pen's offset from the goal position."""
    import torch

    policy = capacity_parent.build_policy("affine")
    with torch.no_grad():
        o = torch.as_tensor(obs)
        c2, s2, gc2, gs2, offset = policy._pen(o)
        q = policy.obs_field(o, "hand_dof_pos")[:, capacity_parent.ACTUATED]
        err = gs2 * c2 - gc2 * s2
        out = torch.cat([q, torch.stack([c2, s2, gc2, gs2, err], dim=1), offset], dim=1)
    return out.numpy().astype(np.float64)


def retained_dictionary(base: np.ndarray) -> tuple:
    """Linear, squared and pairwise-product terms of the retained inputs: ``(features, block names)``."""
    n = base.shape[1]
    iu = np.triu_indices(n)
    feats = np.concatenate([base, base[:, iu[0]] * base[:, iu[1]]], axis=1)
    return feats, ["retained"] * feats.shape[1]


def omitted_dictionary(obs: np.ndarray, exclude=()) -> tuple:
    """Linear terms of every omitted observation coordinate, labelled by block."""
    sl = cases.obs_slices()
    cols, names = [], []
    unact = [i for i in range(sl["hand_dof_pos"].stop - sl["hand_dof_pos"].start) if i not in capacity_parent.ACTUATED]
    for block in OMITTED_BLOCKS:
        if block in exclude:
            continue
        x = obs[:, sl["hand_dof_pos"]][:, unact] if block == "hand_dof_pos_unactuated" else obs[:, sl[block]]
        cols.append(x.astype(np.float64))
        names += [block] * x.shape[1]
    if not cols:
        return np.zeros((len(obs), 0)), []
    return np.concatenate(cols, axis=1), names


# ---------------------------------------------------------------------------
#  Deterministic sparse fit
# ---------------------------------------------------------------------------


def standardise(train: np.ndarray, *others) -> list:
    mu, sd = train.mean(0), train.std(0)
    keep = sd > 1e-8
    return [((x - mu) / np.where(keep, sd, 1.0))[:, keep] for x in (train,) + others] + [keep]


def forward_select(X: np.ndarray, y: np.ndarray, k: int) -> tuple:
    """Up to ``k`` columns of ``X`` for one target: the column most correlated with the residual, then a least-squares
    refit with an intercept, repeated. Returns ``(columns, coefficients, intercept)``."""
    chosen, resid, coef, b = [], y - y.mean(), np.zeros(0), float(y.mean())
    norms = np.sqrt((X ** 2).sum(0)) + 1e-12
    for _ in range(min(int(k), X.shape[1])):
        score = np.abs(X.T @ resid) / norms
        score[chosen] = -1.0
        chosen.append(int(np.argmax(score)))
        A = np.concatenate([X[:, chosen], np.ones((len(X), 1))], axis=1)
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        coef, b = sol[:-1], float(sol[-1])
        resid = y - A @ sol
    return chosen, coef, b


def sparse_fit(Xtr: np.ndarray, Rtr: np.ndarray, k: int) -> list:
    """One selection per joint: ``[(columns, coefficients, intercept), ...]``."""
    return [forward_select(Xtr, Rtr[:, j], k) for j in range(Rtr.shape[1])]


def predict(model: list, X: np.ndarray) -> np.ndarray:
    return np.stack([X[:, cols] @ coef + b for cols, coef, b in model], axis=1)


def normalised_mse(pred: np.ndarray, act: np.ndarray, variance: float) -> float:
    return float(((np.clip(pred, -1.0, 1.0) - act) ** 2).mean() / variance)


def block_shares(model: list, names: list) -> dict:
    """Share of the selected terms that come from each block."""
    picked = [names[c] for cols, _, _ in model for c in cols]
    return {b: picked.count(b) / len(picked) for b in sorted(set(picked))} if picked else {}


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def audit(obs_tr, act_tr, obs_va, act_va, ep_va, affine_state, k: int) -> dict:
    """The whole comparison on given train and held-out transitions (``ep_va`` labels each held-out row's episode)."""
    import torch

    policy = capacity_parent.build_policy("affine", affine_state)
    with torch.no_grad():
        base_tr = policy(torch.as_tensor(obs_tr))[0].numpy().astype(np.float64)
        base_va = policy(torch.as_tensor(obs_va))[0].numpy().astype(np.float64)
    Rtr = act_tr - base_tr
    var_va, var_tr = float(((act_va - act_va.mean(0)) ** 2).mean()), float(((act_tr - act_tr.mean(0)) ** 2).mean())
    ret_tr, ret_names = retained_dictionary(retained_inputs(obs_tr))
    ret_va, _ = retained_dictionary(retained_inputs(obs_va))

    def arm(exclude):
        """A challenger whose omitted blocks leave out ``exclude``; ``exclude=None`` is the retained-only baseline."""
        if exclude is None:
            Ftr, Fva, names = ret_tr, ret_va, list(ret_names)
        else:
            om_tr, om_names = omitted_dictionary(obs_tr, exclude)
            om_va, _ = omitted_dictionary(obs_va, exclude)
            Ftr, Fva = np.concatenate([ret_tr, om_tr], axis=1), np.concatenate([ret_va, om_va], axis=1)
            names = list(ret_names) + om_names
        Xtr, Xva, keep = standardise(Ftr, Fva)
        names = [n for n, kept in zip(names, keep) if kept]
        model = sparse_fit(Xtr, Rtr, k)
        ptr, pva = base_tr + predict(model, Xtr), base_va + predict(model, Xva)
        per_episode = {int(e): normalised_mse(pva[ep_va == e], act_va[ep_va == e], var_va) for e in np.unique(ep_va)}
        return {"candidate_terms": int(Xtr.shape[1]), "coefficients": int(sum(len(c) for c, _, _ in model)),
                "train_normalised_mse": normalised_mse(ptr, act_tr, var_tr),
                "held_out_normalised_mse": normalised_mse(pva, act_va, var_va),
                "selected_share_by_block": block_shares(model, names), "per_episode": per_episode}

    out = {"affine_only": {"train_normalised_mse": normalised_mse(base_tr, act_tr, var_tr),
                           "held_out_normalised_mse": normalised_mse(base_va, act_va, var_va)},
           "baseline": arm(None), "challenger": arm(()), "challenger_without_last_action": arm(("last_action",))}
    out["drop_one_block"] = {b: arm((b,))["held_out_normalised_mse"] for b in OMITTED_BLOCKS}
    out["only_one_block"] = {b: arm(tuple(x for x in OMITTED_BLOCKS if x != b))["held_out_normalised_mse"]
                             for b in OMITTED_BLOCKS}

    def contrast(name):
        eps = sorted(out["baseline"]["per_episode"])
        s = t_summary([out["baseline"]["per_episode"][e] - out[name]["per_episode"][e] for e in eps])
        return {"held_out_episodes": s["n"], "reduction": s["mean"], "ci95": [s["low"], s["high"]],
                "pooled_reduction": out["baseline"]["held_out_normalised_mse"] - out[name]["held_out_normalised_mse"]}

    out["contrast"] = contrast("challenger")
    out["contrast_without_last_action"] = contrast("challenger_without_last_action")
    return out


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    import torch

    src, out_dir = block["source_dir"], block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(src, "teacher_expert.json"), encoding="utf-8") as f:
        cell = json.load(f)
    with open(os.path.join(src, "summary.json"), encoding="utf-8") as f:
        source = json.load(f)
    data = np.load(cell["trace_path"])
    obs, actions, length = data["obs"], data["actions"], data["length"]
    train_ep, val_ep = capacity_parent.split_episodes(len(length), block["val_fraction"])
    if val_ep != source["fitting"]["held_out_episodes"]:
        raise SystemExit("the held-out episodes differ from the ones R-153 recorded")
    state_path = os.path.join(src, f"state_affine_{int(block['affine_step'])}.pt")
    if sha256_file(state_path) != source["fitting"]["families"]["affine"]["state_sha256"][str(int(block["affine_step"]))]:
        raise SystemExit(f"{state_path} is not the state R-153 recorded")
    otr, atr = capacity_parent.transitions(obs, actions, length, train_ep)
    ova, ava = capacity_parent.transitions(obs, actions, length, val_ep)
    ep_va = np.concatenate([np.full(int(length[i]), i) for i in val_ep])
    result = audit(otr, atr.astype(np.float64), ova, ava.astype(np.float64), ep_va, torch.load(state_path),
                   int(block["terms_per_joint"]))
    summary = {"study": STUDY, "source_dir": src, "trace_sha256": cell.get("trace_sha256"),
               "train_episodes": len(train_ep), "held_out_episodes": val_ep, "train_transitions": len(otr),
               "held_out_transitions": len(ova), "terms_per_joint": int(block["terms_per_joint"]),
               "coefficient_cap": int(block["coefficient_cap"]), **result, "episodes_run": 0, "qualified": True}
    if result["baseline"]["coefficients"] > summary["coefficient_cap"]:
        raise SystemExit("the fits exceed the coefficient cap")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

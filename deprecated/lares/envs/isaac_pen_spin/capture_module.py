"""V1 of ``docs/NEXT_RESEARCH_DIRECTION_V3.md``: a bounded capture correction around the frozen R-121 JOINT controller.

JOINT is called every step and is never changed. During control steps 0-59 a correction is added to its sent
action, **after** its residual clamp and its re-capture blend and **before** the final action bounds::

    sent = clamp(a_joint + A * env(t) * sum_k S_k * clip(c_k . phi, -1, 1), -1, 1)

``S`` is a fixed map of six joint synergies (wrist flexion, wrist deviation, index-and-middle curl, ring-and-little
curl, thumb base, thumb curl), ``A`` the amplitude bound in action units, ``env`` 1 until step 40 and linear to 0 at
step 60, and ``c_k`` three learned coefficients per synergy in ``[-1, 1]``. The two arms differ only in ``phi``:

* ``time``:   ``phi = [1, tau, tau^2]``, ``tau = t / 60``  (no orientation input);
* ``orient``: ``phi = [1, e1, e2]``, the signed transverse components of the pen's long axis at reset (V0's
  decision), read from the step-0 observation and held: ``e = (axis_y, axis_z) / sin(67.5 deg)``.

Zero coefficients (normalised coordinates 0.5) reproduce JOINT exactly. Coordinates are trained by the shared-placement
antithetic ARS of R-106 / R-116 on the full six-second sustained-success count.

    python scripts/run_shadowhand_spin_stages.py --study capture_orientation

The module is its own Isaac child (smoke, authority check, training).
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
import traceback

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lares.envs.isaac_pen_spin import cases  # noqa: E402
from lares.utils.hashing import sha256_text  # noqa: E402

STUDY = "capture_orientation"
SIGN_STUDY = "capture_axis_sign"                              # R-148: frozen ORIENT endpoints with their reset features scaled
VARIANTS = {"factual": 1.0, "reversed": -1.0, "zero": 0.0}   # the multiplier on the two transverse reset features
ARMS = ("time", "orient")
JOINT = "joint"
CONDITIONS = ("rotation", "nominal")
#: The 20 actuated joints in action order (``symbolic_reward.JOINTS``; asserted against the simulator in the smoke).
JOINTS = ("WRJ1", "WRJ0", "FFJ3", "MFJ3", "RFJ3", "LFJ4", "THJ4", "FFJ2", "MFJ2", "RFJ2", "LFJ3", "THJ3",
          "FFJ1", "MFJ1", "RFJ1", "LFJ2", "THJ2", "LFJ1", "THJ1", "THJ0")
SYNERGIES = (("wrist_flex", ("WRJ0",)), ("wrist_dev", ("WRJ1",)), ("radial_curl", ("FFJ2", "FFJ1", "MFJ2", "MFJ1")),
             ("ulnar_curl", ("RFJ2", "RFJ1", "LFJ2", "LFJ1")), ("thumb_base", ("THJ4", "THJ3")),
             ("thumb_curl", ("THJ2", "THJ1", "THJ0")))
K, F = len(SYNERGIES), 3
DIM = K * F
CAPTURE_STEPS, HOLD_STEPS = 60, 40
E_SCALE = math.sin(math.radians(67.5))                       # the largest transverse component a x1.5 rotation draw gives
LABEL_CFG = {"early_drop_step": 60, "slow_hit_max": 0.2, "near_hit_min": 0.8}
ZERO_X = np.full(DIM, 0.5)


# ---------------------------------------------------------------------------------------------------------------------
#  The module in numpy (the specification the torch controller is tested against)
# ---------------------------------------------------------------------------------------------------------------------


def synergy_matrix() -> np.ndarray:
    """``(K, 20)``: 1 on a synergy's joints, 0 elsewhere."""
    S = np.zeros((K, len(JOINTS)))
    for k, (_, joints) in enumerate(SYNERGIES):
        for j in joints:
            S[k, JOINTS.index(j)] = 1.0
    return S


def envelope(step) -> np.ndarray:
    """1 on steps 0..39, linear to 0 at step 60, 0 from step 60 on."""
    s = np.asarray(step, dtype=float)
    return np.clip((CAPTURE_STEPS - s) / (CAPTURE_STEPS - HOLD_STEPS), 0.0, 1.0)


def reset_features(axis) -> np.ndarray:
    """``(N, 2)`` signed transverse components of a long axis, in the half-space of the nominal axis, scaled to
    about ``[-1, 1]``. A pure roll about the pen's own axis leaves them at zero."""
    ax = np.asarray(axis, dtype=float)
    ax = ax * np.where(ax[..., :1] < 0, -1.0, 1.0)
    return np.clip(ax[..., 1:3] / E_SCALE, -1.0, 1.0)


def features(arm: str, e, step) -> np.ndarray:
    """``(N, 3)``: the arm's ``phi`` at each environment's step."""
    e, s = np.atleast_2d(np.asarray(e, dtype=float)), np.atleast_1d(np.asarray(step, dtype=float))
    one = np.ones(len(s))
    if arm == "orient":
        return np.stack([one, e[:, 0], e[:, 1]], axis=1)
    if arm == "time":
        tau = np.clip(s / CAPTURE_STEPS, 0.0, 1.0)
        return np.stack([one, tau, tau * tau], axis=1)
    raise ValueError(f"unknown arm {arm!r}")


def coefficients(x) -> np.ndarray:
    """Normalised coordinates in ``[0, 1]`` -> ``(..., K, 3)`` coefficients in ``[-1, 1]``."""
    x = np.asarray(x, dtype=float)
    return (2.0 * np.clip(x, 0.0, 1.0) - 1.0).reshape(*x.shape[:-1], K, F)


def correction(x, arm: str, e, step, amplitude: float) -> np.ndarray:
    """``(N, 20)`` action correction before the final bounds."""
    phi = features(arm, e, step)
    act = np.clip((coefficients(x) * phi[:, None, :]).sum(axis=-1), -1.0, 1.0)
    return float(amplitude) * envelope(step)[:, None] * (act @ synergy_matrix())


def x_record(x, arm: str, amplitude: float) -> dict:
    xs = [float(v) for v in np.asarray(x, dtype=np.float64).reshape(-1)]
    if len(xs) != DIM:
        raise ValueError(f"the capture module has {DIM} coordinates")
    c = coefficients(xs)
    return {"arm": arm, "x": xs, "amplitude": float(amplitude),
            "coefficients": {name: [float(v) for v in c[k]] for k, (name, _) in enumerate(SYNERGIES)},
            "sha256": sha256_text(json.dumps([arm, float(amplitude), xs], separators=(",", ":")))}


def mix_rotation(vecs, rows: int, scale: float) -> np.ndarray:
    """The last ``rows`` placement rows with their two rotation draws multiplied by ``scale`` (R-137's rotation-only
    condition, the evaluator's semantics); the other rows as drawn."""
    out = np.array(vecs, dtype=float, copy=True)
    if rows:
        out[len(out) - int(rows):] = cases.scale_placements(out[len(out) - int(rows):], {"reset_tilt_scale": float(scale)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
#  Controller
# ---------------------------------------------------------------------------------------------------------------------


class CaptureController:
    """Frozen JOINT plus the capture correction, behind the runner's controller interface and ``rm._rollout``'s
    training interface (``set_x`` takes one coordinate row or one per environment)."""

    def __init__(self, name: str, inner, arm: str, x, amplitude: float, feature_scale: float = 1.0):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if float(feature_scale) != 1.0 and arm != "orient":
            raise ValueError("only the orient arm reads reset features")
        self.inner, self.name, self.arm, self.amplitude = inner, name, arm, float(amplitude)
        self.feature_scale = float(feature_scale)            # R-148: 1 factual (exact), -1 reversed, 0 intercepts only
        self._x = np.asarray(x, dtype=np.float64)
        self._stats = None

    @property
    def params(self):
        out = {**self.inner.params, "capture": x_record(self._x, self.arm, self.amplitude) if self._x.ndim == 1 else {"arm": self.arm},
               "capture_feature_scale": self.feature_scale}
        if self._stats is not None and self._stats["values"]:
            n = self._stats["values"]
            out["capture_activity"] = {"env_steps_in_window": int(n), "mean_abs_commanded": float(self._stats["commanded"] / n),
                                       "mean_abs_executed": float(self._stats["executed"] / n),
                                       "executed_over_commanded": float(self._stats["executed"] / max(1e-12, self._stats["commanded"]))}
        return out

    # what ``recovery_module._rollout`` reads from its controller
    triggered = property(lambda self: self.inner.triggered)
    triggered2 = property(lambda self: self.inner.triggered2)
    elig = property(lambda self: self.inner.elig)
    last_root = property(lambda self: self.inner.last_root)
    neutral = property(lambda self: self.inner.neutral)

    def reset(self, ctx):
        import torch

        self.inner.reset(ctx)
        self.device, self.dtype, self.n = self.inner.device, self.inner.dtype, self.inner.n
        self.S = torch.as_tensor(synergy_matrix(), device=self.device, dtype=self.dtype)
        self.step = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.e = torch.zeros(self.n, 2, device=self.device, dtype=self.dtype)
        self.sl_q = cases.obs_slices()["obj_rot"]
        self.last_correction = None
        self._stats = {"values": 0, "commanded": 0.0, "executed": 0.0}
        self.set_x(self._x)

    def set_x(self, x) -> None:
        import torch

        c = torch.as_tensor(coefficients(np.atleast_2d(np.asarray(x, dtype=np.float64))), device=self.device, dtype=self.dtype)
        self.coef = c.expand(self.n, K, F) if c.shape[0] == 1 else c

    def reset_envs(self, mask) -> None:
        import torch

        self.inner.reset_envs(mask)
        self.step = torch.where(mask.to(self.device), torch.zeros_like(self.step), self.step)

    def _reset_features(self, obs):
        import torch

        q = torch.nan_to_num(obs.to(self.device, self.dtype))[:, self.sl_q]
        q = q / (torch.norm(q, dim=1, keepdim=True) + 1e-8)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        ax_x = 1.0 - 2.0 * (y * y + z * z)
        sign = torch.where(ax_x < 0, -torch.ones_like(ax_x), torch.ones_like(ax_x))
        e = torch.stack([2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dim=1) * sign.unsqueeze(1)
        return (e / E_SCALE).clamp(-1.0, 1.0)

    def __call__(self, obs, t, ctx):
        import torch

        a = self.inner(obs, t, ctx)
        first = self.step == 0
        if bool(first.any()):                                 # the reset orientation, held for the episode
            self.e = torch.where(first.unsqueeze(1), self._reset_features(obs) * self.feature_scale, self.e)
        s = self.step.to(self.dtype)
        env = ((CAPTURE_STEPS - s) / (CAPTURE_STEPS - HOLD_STEPS)).clamp(0.0, 1.0)
        one = torch.ones_like(s)
        if self.arm == "orient":
            phi = torch.stack([one, self.e[:, 0], self.e[:, 1]], dim=1)
        else:
            tau = (s / CAPTURE_STEPS).clamp(0.0, 1.0)
            phi = torch.stack([one, tau, tau * tau], dim=1)
        act = (self.coef * phi.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
        corr = self.amplitude * env.unsqueeze(1) * (act @ self.S)
        sent = torch.where(corr != 0, (a + corr).clamp(-1.0, 1.0), a)     # zero correction returns JOINT's tensor values untouched
        self.last_correction, self.last_commanded = sent - a, corr
        live = env > 0
        self._stats["values"] += int(live.sum()) * a.shape[1]
        self._stats["commanded"] += float(corr.abs().sum())
        self._stats["executed"] += float((sent - a).abs().sum())
        self.step = self.step + 1
        return sent

    def extra_trace(self) -> dict:
        return self.inner.extra_trace()


def joint_x(cfg: dict) -> np.ndarray:
    from lares.envs.isaac_pen_spin import recovery_module as rm

    entry = rm._load(cfg["joint_asset"])
    if entry["sha256"] != cfg["joint_sha256"] or rm.x_record(entry["x"], *rm.bounds(cfg))["sha256"] != entry["sha256"]:
        raise SystemExit("the root is not the frozen R-121 JOINT finalist")
    return np.asarray(entry["x"], dtype=float)


def build(cfg: dict, name: str, arm: str, x, feature_scale: float = 1.0) -> CaptureController:
    from lares.envs.isaac_pen_spin import recovery_module as rm

    return CaptureController(name, rm.build(cfg, f"{name}:joint", joint_x(cfg)), arm, x, float(cfg["amplitude"]), feature_scale)


# ---------------------------------------------------------------------------------------------------------------------
#  Plan, manifests, evaluation controllers
# ---------------------------------------------------------------------------------------------------------------------


def blocks(cfg: dict) -> list[dict]:
    opt, pl = [int(s) for s in cfg["optimizer_seeds"]], [int(s) for s in cfg["placement_seeds"]]
    if len(opt) != len(pl) or len(set(opt + pl)) != len(opt) + len(pl):
        raise SystemExit("every block needs its own optimizer seed and its own placement seed")
    return [{"optimizer_seed": o, "placement_seed": p} for o, p in zip(opt, pl)]


def endpoint(k: int, arm: str) -> str:
    return f"b{k}_{arm}"


def policies(cfg: dict) -> list[str]:
    return [JOINT] + [endpoint(k, a) for k in range(len(cfg["optimizer_seeds"])) for a in ARMS]


def condition(cfg: dict, name: str) -> dict:
    return {} if name == "nominal" else {"reset_tilt_scale": float(cfg["rotation_scale"])}


def seeds_for(cfg: dict, cond: str) -> list[int]:
    """Rotation-only: twelve manifests. Nominal: those twelve plus twelve more (sized for non-inferiority at triage)."""
    return [int(s) for s in cfg[f"{cond}_confirmation_seeds"]]


def manifest_for(cfg: dict, seed) -> str:
    return str(cfg["confirmation_manifest_template"]).format(seed=int(seed))


def build_manifests(protocol_cfg: dict) -> list[str]:
    from lares.eval.manifest import EvaluationManifest, assert_disjoint

    seeds = sign_seeds(protocol_cfg) if protocol_cfg.get("study") == SIGN_STUDY else sorted({s for c in CONDITIONS for s in seeds_for(protocol_cfg, c)})
    mine = {manifest_for(protocol_cfg, s): cases.build_manifest(3, int(s), int(protocol_cfg["confirmation_cases"]), label="capture") for s in seeds}
    paths = sorted(glob.glob("config/manifests/pen_spin_stage3_*.yaml") + glob.glob("config/manifests/shadowhand_spin_*.yaml"))
    assert_disjoint(list(mine.values()) + [EvaluationManifest.load(p) for p in paths if p not in mine])
    return [p for p, m in mine.items() if cases.freeze_manifest(p, m)]


def placement_provenance(cfg: dict) -> dict:
    """Training, smoke and authority placements are disjoint from each other and from every committed pen-spin case."""
    from lares.envs.isaac_pen_spin.success_ars import placement_hashes
    from lares.eval.manifest import EvaluationManifest

    per = int(cfg["cases_per_slot"])
    hashes = [h for b in blocks(cfg) for h in placement_hashes(cases.placements(b["placement_seed"], per * int(cfg["updates"])))]
    hashes += placement_hashes(cases.placements(int(cfg["smoke_seed"]), per))
    hashes += placement_hashes(cases.placements(int(cfg["authority_seed"]), int(cfg["authority_cases"])))
    committed = set()
    for p in sorted(glob.glob("config/manifests/pen_spin_*.yaml") + glob.glob("config/manifests/shadowhand_spin_*.yaml")):
        committed |= {c.task_hash for c in EvaluationManifest.load(p).episodes}
    if len(set(hashes)) != len(hashes) or committed & set(hashes):
        raise SystemExit("training, smoke or authority placements collide with each other or with a committed manifest")
    return {"latent_placements": len(hashes), "sha256": sha256_text("".join(hashes)), "disjoint_from_committed_pen_spin_cases": len(committed),
            "shared": "both arms of a block draw the same latent placements and the same optimizer directions"}


def finalists(out_dir: str) -> dict:
    path = os.path.join(out_dir, "finalists.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)["finalists"]


def make_controller(name: str, protocol_cfg: dict, out_dir: str | None = None):
    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin.frozen_robustness import Conditioned

    policy, _, cond = name.partition("@")
    if "." in policy:                                        # R-148: ``b<k>_orient.<variant>@rotation``
        base, _, variant = policy.partition(".")
        if protocol_cfg.get("study") != SIGN_STUDY or policy not in sign_policies(protocol_cfg) or cond != "rotation":
            raise ValueError(f"unknown cell {name!r}")
        entry = sign_endpoints(protocol_cfg)[base]
        return Conditioned(build(protocol_cfg, name, "orient", entry["x"], VARIANTS[variant]), name, condition(protocol_cfg, cond))
    if cond not in CONDITIONS or policy not in policies(protocol_cfg):
        raise ValueError(f"unknown cell {name!r}")
    if policy == JOINT:                                      # the root itself: no wrapper at all
        return Conditioned(rm.build(protocol_cfg, name, joint_x(protocol_cfg)), name, condition(protocol_cfg, cond))
    entry = finalists(out_dir or str(protocol_cfg["log_dir"]))[policy]
    if x_record(entry["x"], entry["arm"], entry["amplitude"])["sha256"] != entry["sha256"] or float(entry["amplitude"]) != float(protocol_cfg["amplitude"]):
        raise SystemExit("a stored capture endpoint does not match its hash")
    return Conditioned(build(protocol_cfg, name, entry["arm"], entry["x"]), name, condition(protocol_cfg, cond))


# ---------------------------------------------------------------------------------------------------------------------
#  R-148: the frozen ORIENT endpoints with their reset features reversed or zeroed (no training)
# ---------------------------------------------------------------------------------------------------------------------


def sign_seeds(cfg: dict) -> list[int]:
    return [int(s) for s in cfg["sign_seeds"]]


def sign_bases(cfg: dict) -> list[str]:
    return [endpoint(k, "orient") for k in range(len(cfg["optimizer_seeds"]))]


def sign_policies(cfg: dict) -> list[str]:
    return [JOINT] + [f"{b}.{v}" for b in sign_bases(cfg) for v in VARIANTS]


def sign_endpoints(cfg: dict) -> dict:
    """R-142's frozen ORIENT endpoints, refused if a stored coordinate vector does not match its hash."""
    ends = finalists(str(cfg["endpoint_source"]))
    out = {}
    for b in sign_bases(cfg):
        e = ends.get(b)
        if e is None or e["arm"] != "orient" or float(e["amplitude"]) != float(cfg["amplitude"]) \
                or x_record(e["x"], e["arm"], e["amplitude"])["sha256"] != e["sha256"]:
            raise SystemExit(f"{b}: not a frozen R-142 ORIENT endpoint")
        out[b] = e
    return out


def analyse_sign(rows: dict, cfg: dict, geo: dict | None = None) -> dict:
    """``rows[manifest][policy]`` -> factual minus reversed (registered), factual minus zero and zero minus JOINT
    (Holm over two), each a two-level interval over endpoints x manifests; every endpoint's own contrasts."""
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin import training_replication as tr
    from lares.envs.isaac_pen_spin.reset_mixture import diff_matrix
    from lares.eval.stats import t_summary

    bases = sign_bases(cfg)
    name = lambda v: [f"{b}.{v}" for b in bases]            # noqa: E731
    thr = float(cfg["sign_threshold"])

    def level(a, b, t=0.0):
        out = tr.two_level(diff_matrix(rows, a, b), t)
        out["p_value"] = _p_value(out)
        out["direction_established"] = bool(out["low"] is not None and (out["low"] > 0 or out["high"] < 0))
        return out

    head = level(name("factual"), name("reversed"), thr)
    head["verdict"] = magnitude_verdict(head["low"], head["high"], thr)
    secondary = {"factual_minus_zero": level(name("factual"), name("zero")), "zero_minus_joint": level(name("zero"), [JOINT] * len(bases))}
    h = sr.holm({k: (1.0 if v["p_value"] is None else v["p_value"]) for k, v in secondary.items()})
    for k, v in secondary.items():
        v["holm"] = h[k]
        v["established"] = bool(h[k]["rejects"])
    flat = lambda p, key: np.array([float(r[key]) for m in rows.values() for r in m[p]])         # noqa: E731
    table = {p: {"success": float(flat(p, "sustained").mean()), "drops": int((1.0 - flat(p, "completed")).sum()), "cases": int(len(flat(p, "sustained")))}
             for p in sign_policies(cfg)}
    per = {}
    for b in bases:
        f, r, z, j = (flat(q, "sustained") for q in (f"{b}.factual", f"{b}.reversed", f"{b}.zero", JOINT))
        per[b] = {k: {"mean": ts["mean"], "ci95": [ts["low"], ts["high"]]} for k, ts in
                  (("factual_minus_reversed", t_summary(f - r)), ("factual_minus_zero", t_summary(f - z)),
                   ("zero_minus_joint", t_summary(z - j)), ("factual_minus_joint", t_summary(f - j)))}
    out = {"paired_success_difference": head["mean"], "paired_success_difference_ci95": [head["low"], head["high"]], "primary": head,
           "secondary": secondary, "factual_minus_joint": level(name("factual"), [JOINT] * len(bases)),
           "policies": table, "endpoints": per,
           "variants": {v: float(np.mean([table[f"{b}.{v}"]["success"] for b in bases])) for v in VARIANTS}, "joint": table[JOINT]["success"],
           "precision_note": "five frozen endpoints x eight shared manifests: endpoint-level intervals have 4 degrees of freedom; JOINT's cell is shared by the endpoints"}
    if geo is not None:
        from lares.envs.isaac_pen_spin import visual_report as vr

        for key in ("inclination", "rotation"):
            q = vr.rank_bins(geo[key], 4)
            out[f"by_{key}_quartile"] = {JOINT: [float(flat(JOINT, "sustained")[q == i].mean()) for i in range(4)],
                                         **{v: [float(np.mean([flat(f"{b}.{v}", "sustained")[q == i].mean() for b in bases])) for i in range(4)] for v in VARIANTS},
                                         "edges_rad": [float(x) for x in np.quantile(geo[key], [0.25, 0.5, 0.75])]}
    return out


def run_sign(cfg: dict, config_path: str, out_dir: str) -> dict:
    from lares.envs.isaac_pen_spin import recovery_authority as ra
    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin import visual_report as vr
    from lares.envs.isaac_pen_spin.protocols import freeze_json, load_cell, study_cell
    from lares.eval.manifest import EvaluationManifest

    os.makedirs(out_dir, exist_ok=True)
    descriptor = sr.check_reference(cfg)
    ra.finalist_theta(cfg)
    ra.normalization(cfg)
    joint_x(cfg)
    ends = sign_endpoints(cfg)
    cfg_sha = sr.config_sha256(cfg)
    mpaths = {s: cases.require_frozen(manifest_for(cfg, s)) for s in sign_seeds(cfg)}
    cells = len(sign_policies(cfg)) * len(mpaths)
    freeze_json(os.path.join(out_dir, "frozen_config.json"),
                {"config_sha256": cfg_sha, "config": sr.frozen_config(cfg), "reference": descriptor, "policies": sign_policies(cfg), "variants": VARIANTS,
                 "endpoints": {b: e["sha256"] for b, e in ends.items()}, "manifests": {str(s): p for s, p in mpaths.items()},
                 "cells": cells, "scored_episodes": cells * int(cfg["confirmation_cases"])}, "frozen configuration")
    if 2 * cells * int(cfg["confirmation_cases"]) > int(cfg["sign_start_ceiling"]):
        raise SystemExit("the declared cells exceed the episode-start ceiling")
    t_start, rows, vecs = time.time(), {}, []
    cond = condition(cfg, "rotation")
    for s, mpath in mpaths.items():
        sub = os.path.join(out_dir, "cells", f"s{s}")
        os.makedirs(sub, exist_ok=True)
        rows[f"s{s}"] = {}
        vecs.append(cases.scale_placements(cases.resolve_placements(EvaluationManifest.load(mpath)), cond))
        for p in sign_policies(cfg):
            if (time.time() - t_start) / 60.0 > float(cfg["sign_max_minutes"]):
                raise SystemExit("the wall-clock ceiling was reached; rerun the driver to resume at the missing cell")
            cell = os.path.join(sub, f"{p}_cell.json")
            study_cell(cfg, config_path, mpath, f"{p}@rotation", cell, record_obs=False)
            saved = rm._load(cell)
            ok = saved["condition"] == cond and saved["controller_params"]["module"]["sha256"] == cfg["joint_sha256"]
            if p != JOINT:
                base, _, variant = p.partition(".")
                ok = ok and saved["controller_params"]["capture"]["sha256"] == ends[base]["sha256"] \
                    and float(saved["controller_params"]["capture_feature_scale"]) == VARIANTS[variant]
            if not ok:
                raise SystemExit(f"{cell}: not the frozen policy under its condition")
            rows[f"s{s}"][p] = load_cell(cell)[1]
    g = vr.reconstruct(np.concatenate(vecs))
    summary = {"study": SIGN_STUDY, "config_sha256": cfg_sha, **analyse_sign(rows, cfg, {"inclination": g["inclination"], "rotation": g["rotation"]}),
               "accounting": {"cells": cells, "scored_episodes": cells * int(cfg["confirmation_cases"]), "training": "none", "llm_calls": 0,
                              "driver_wall_minutes_this_launch": (time.time() - t_start) / 60.0, "max_minutes": float(cfg["sign_max_minutes"])},
               "limitation": "frozen endpoints of one study; one rotation scale (1.5); reversing a feature is out of the training distribution, "
                             "so factual minus reversed bounds the response to orientation from above; factual minus zero is the reading's contribution"}
    rm._dump(os.path.join(out_dir, "summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------------------------------------------------
#  Inference
# ---------------------------------------------------------------------------------------------------------------------


def magnitude_verdict(low, high, threshold: float) -> str:
    """Registered: supported with the block-level interval at or above the threshold; refuted with it wholly below."""
    if low is None or high is None:
        return "inconclusive"
    return "supported" if low >= threshold else ("refuted" if high < threshold else "inconclusive")


def _p_value(tl: dict):
    from scipy import stats

    if tl.get("se") in (None, 0.0) or tl.get("mean") is None:
        return None
    return float(2.0 * stats.t.sf(abs(tl["mean"] / tl["se"]), tl["df"]))


def one_sided_lower(tl: dict, level: float = 0.95):
    """One-sided lower bound of a two-way block-level summary (t on its block degrees of freedom)."""
    from scipy import stats

    if tl.get("se") is None or tl.get("mean") is None:
        return None
    return float(tl["mean"] - stats.t.ppf(level, tl["df"]) * tl["se"])


def nominal_sequence(orient: dict, tim: dict, margin: float) -> dict:
    """The registered fixed sequence: ORIENT's non-inferiority first; TIME is tested only if ORIENT passes."""
    lo_o, lo_t = one_sided_lower(orient), one_sided_lower(tim)
    o_pass = bool(lo_o is not None and lo_o > -margin)
    out = {"margin": -float(margin), "rule": "one-sided 95% lower bound (t, 4 df) above the margin; ORIENT first, TIME only if ORIENT passes",
           "orient": {"mean": orient["mean"], "one_sided_lower_95": lo_o, "two_sided_ci95": [orient["low"], orient["high"]], "non_inferior": o_pass,
                      "refuted": bool(orient["high"] is not None and orient["high"] < -margin)},
           "time": {"mean": tim["mean"], "one_sided_lower_95": lo_t, "two_sided_ci95": [tim["low"], tim["high"]], "tested": o_pass,
                    "non_inferior": bool(o_pass and lo_t is not None and lo_t > -margin) if o_pass else None,
                    "note": None if o_pass else "not tested (ORIENT did not pass): descriptive only"}}
    return out


def analyse(rows: dict, cfg: dict) -> dict:
    """``rows[condition][manifest][policy]`` -> the registered contrast, the attribution contrasts, the nominal
    sequence and the per-endpoint candidate rule (no endpoint is adopted by this study)."""
    from scipy import stats

    from lares.envs.isaac_pen_spin import recovery_tail_audit as ta
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin import training_replication as tr
    from lares.envs.isaac_pen_spin.incumbent_residual import confirmation_contrast
    from lares.envs.isaac_pen_spin.reset_mixture import diff_matrix

    ks = range(len(cfg["optimizer_seeds"]))
    orient, tim, root = [endpoint(k, "orient") for k in ks], [endpoint(k, "time") for k in ks], [JOINT] * len(ks)
    thr = float(cfg["threshold"])

    def level(cond, a, b, t=0.0):
        out = tr.two_level(diff_matrix(rows[cond], a, b), t)
        out["p_value"] = _p_value(out)
        out["direction_established"] = bool(out["low"] is not None and (out["low"] > 0 or out["high"] < 0))
        return out

    head = level("rotation", orient, root, thr)
    head["verdict"] = magnitude_verdict(head["low"], head["high"], thr)
    secondary = {"orient_minus_time@rotation": level("rotation", orient, tim), "time_minus_joint@rotation": level("rotation", tim, root)}
    h = sr.holm({k: (1.0 if v["p_value"] is None else v["p_value"]) for k, v in secondary.items()})
    gate = bool(head["low"] is not None and head["low"] > 0)
    for k, v in secondary.items():
        v["holm"] = h[k]
        v["gated_on_primary_direction"] = gate
        v["established"] = bool(gate and h[k]["rejects"] and v["mean"] > 0)
    nominal = nominal_sequence(level("nominal", orient, root), level("nominal", tim, root), float(cfg["nominal_margin"]))
    family, use = {}, {}
    for name in (*orient, *tim):
        c = {cond: confirmation_contrast({m: (r[name], r[JOINT]) for m, r in rows[cond].items()}, 0.0, float(cfg["drop_margin"])) for cond in CONDITIONS}
        e, n = c["rotation"]["pooled"], c["nominal"]["pooled"]
        d = np.array([float(x["sustained"]) - float(y["sustained"]) for m in rows["nominal"].values() for x, y in zip(m[name], m[JOINT])])
        lower = float(d.mean() - stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        family[name] = e["success"]["p_value"]
        use[name] = {"rotation_gain_over_joint": [e["success"]["mean"], e["success"]["low"], e["success"]["high"]],
                     "rotation_drop_upper_95": e["drops"]["one_sided_95_upper"], "rotation_drops_non_inferior": bool(e["drops"]["non_inferior"]),
                     "nominal_difference_from_joint": [n["success"]["mean"], n["success"]["low"], n["success"]["high"]],
                     "nominal_one_sided_lower_95": lower, "nominal_drop_upper_95": n["drops"]["one_sided_95_upper"],
                     "nominal_note": "descriptive: not multiplicity-adjusted; no endpoint is adopted by this study"}
    hf = sr.holm({k: (1.0 if v is None else v) for k, v in family.items()})
    for name in use:
        use[name].update(holm_p=hf[name]["p_holm"], candidate=bool(hf[name]["rejects"] and use[name]["rotation_gain_over_joint"][1] > 0
                                                                 and use[name]["rotation_drops_non_inferior"]))
    table = {cond: {p: {"success": float(np.mean([r["sustained"] for m in rows[cond].values() for r in m[p]])),
                        "drops": int(sum(not r["completed"] for m in rows[cond].values() for r in m[p])),
                        "cases": int(sum(len(m[p]) for m in rows[cond].values())),
                        "labels": {lab: int(sum(ta.label(r, LABEL_CFG) == lab for m in rows[cond].values() for r in m[p])) for lab in ta.LABELS}}
                    for p in policies(cfg)} for cond in CONDITIONS}
    arms = {cond: {a: tr.spread([table[cond][endpoint(k, a)]["success"] for k in ks]) for a in ARMS} for cond in CONDITIONS}
    blocks_out = [{"block": k, **{f"{a}@{cond}": table[cond][endpoint(k, a)]["success"] for a in ARMS for cond in CONDITIONS}} for k in ks]
    return {"paired_success_difference": head["mean"], "paired_success_difference_ci95": [head["low"], head["high"]], "primary": head,
            "secondary": secondary, "nominal": nominal, "endpoints": use,
            "candidate_endpoints": {a: int(sum(use[endpoint(k, a)]["candidate"] for k in ks)) for a in ARMS},
            "policies": table, "arms": arms, "blocks": blocks_out, "joint": {cond: table[cond][JOINT]["success"] for cond in CONDITIONS},
            "precision_note": "five paired training blocks: block-level intervals have 4 degrees of freedom"}


# ---------------------------------------------------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------------------------------------------------


def train_request(cfg: dict, block: dict, arm: str) -> dict:
    return {"mode": "train", "arm": arm, "optimizer_seed": block["optimizer_seed"], "placement_seed": block["placement_seed"]}


def run(protocol_cfg: dict, config_path: str, out_dir: str) -> dict:
    from lares.envs.isaac_pen_spin import recovery_authority as ra
    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin.protocols import freeze_json, load_cell, study_cell

    cfg = protocol_cfg
    if cfg.get("study") == SIGN_STUDY:
        return run_sign(cfg, config_path, out_dir)
    if os.path.normpath(out_dir) != os.path.normpath(str(cfg["log_dir"])):
        raise SystemExit("evaluation cells read the endpoints from the protocol's own log_dir; do not override it")
    os.makedirs(out_dir, exist_ok=True)
    descriptor = sr.check_reference(cfg)
    ra.finalist_theta(cfg)
    ra.normalization(cfg)
    x0 = joint_x(cfg)
    cfg_sha = sr.config_sha256(cfg)
    bl = blocks(cfg)
    mpaths = {c: {s: cases.require_frozen(manifest_for(cfg, s)) for s in seeds_for(cfg, c)} for c in CONDITIONS}
    freeze_json(os.path.join(out_dir, "frozen_config.json"),
                {"config_sha256": cfg_sha, "config": sr.frozen_config(cfg), "reference": descriptor, "root": rm.x_record(x0, *rm.bounds(cfg)),
                 "blocks": bl, "placements": placement_provenance(cfg), "policies": policies(cfg),
                 "module": {"synergies": {n: list(j) for n, j in SYNERGIES}, "coordinates": DIM, "amplitude": float(cfg["amplitude"]),
                            "capture_steps": CAPTURE_STEPS, "hold_steps": HOLD_STEPS, "feature_scale": E_SCALE,
                            "features": {"time": "[1, tau, tau^2], tau = t / 60", "orient": "[1, e1, e2] = reset long-axis transverse components / sin(67.5 deg)"}}},
                "frozen configuration")
    base = {"config_path": os.path.abspath(config_path), "study": STUDY, "config_sha256": cfg_sha}
    per_update = 2 * 4 * int(cfg["cases_per_slot"])
    cells = len(policies(cfg)) * sum(len(v) for v in mpaths.values())
    reserve = 2 * cells * int(cfg["confirmation_cases"])
    ceiling = int(cfg["start_ceiling"])
    summary = {"study": STUDY, "config_sha256": cfg_sha}
    t_start = time.time()
    me = "lares.envs.isaac_pen_spin.capture_module"

    smoke = rm.run_child({**base, "mode": "smoke", "response_path": os.path.join(out_dir, "smoke.json")}, os.path.join(out_dir, "smoke"), module=me)
    summary.update(smoke=smoke, smoke_gate="pass" if smoke["passes"] else "fail")
    if not smoke["passes"]:
        summary["note"] = "the smoke gate failed: no authority check, training or confirmation ran"
        rm._dump(os.path.join(out_dir, "summary.json"), summary)
        return summary
    auth = rm.run_child({**base, "mode": "authority", "response_path": os.path.join(out_dir, "authority.json")}, os.path.join(out_dir, "authority"), module=me)
    summary.update(authority=auth, authority_gate="pass" if auth["passes"] else "fail")
    if not auth["passes"]:
        summary["note"] = "the unit-pulse authority gate failed: the pathway is fixed before anything is trained; no training or confirmation ran"
        rm._dump(os.path.join(out_dir, "summary.json"), summary)
        return summary
    started, training, ends = int(smoke["starts"]) + int(auth["starts"]), {}, {}
    for k, block in enumerate(bl):
        for arm in ARMS:
            name = endpoint(k, arm)
            t = rm.run_child({**base, **train_request(cfg, block, arm), "start_cap": ceiling - reserve - started,
                              "response_path": os.path.join(out_dir, f"train_{name}.json")}, os.path.join(out_dir, f"train_{name}"), module=me)
            started += int(t["starts"])
            training[name] = {"starts": t["starts"], "transitions": t["transitions"], "wall_time_s": t["wall_time_s"], "complete": t["complete"],
                              "mean_candidate_success": [u["mean_candidate_success"] for u in t["updates"]],
                              "rotated_rows_success": [u["rotated_rows_success"] for u in t["updates"]],
                              "nominal_rows_success": [u["nominal_rows_success"] for u in t["updates"]]}
            if not t["complete"] or len(t["updates"]) != int(cfg["updates"]):
                summary.update(training=training, incomplete=f"{name}: {t.get('note')}; no confirmation")
                rm._dump(os.path.join(out_dir, "summary.json"), summary)
                return summary
            ends[name] = x_record(t["final_x"], arm, float(cfg["amplitude"]))
    freeze_json(os.path.join(out_dir, "finalists.json"), {"rule": "each run's final ARS mean; no selection", "finalists": ends}, "finalists")

    rows = {c: {} for c in CONDITIONS}
    activity = {}
    for cond in CONDITIONS:
        for s, mpath in mpaths[cond].items():
            sub = os.path.join(out_dir, "confirmation", cond, f"s{s}")
            os.makedirs(sub, exist_ok=True)
            rows[cond][f"s{s}"] = {}
            for p in policies(cfg):
                cell = os.path.join(sub, f"{p}_cell.json")
                study_cell(cfg, config_path, mpath, f"{p}@{cond}", cell, record_obs=False)
                saved = rm._load(cell)
                ok = saved["condition"] == condition(cfg, cond) and saved["controller_params"]["module"]["sha256"] == cfg["joint_sha256"]
                if p != JOINT:
                    ok = ok and saved["controller_params"]["capture"]["sha256"] == ends[p]["sha256"]
                    activity.setdefault(p, {}).setdefault(cond, []).append(saved["controller_params"].get("capture_activity"))
                if not ok:
                    raise SystemExit(f"{cell}: not the frozen policy under its condition")
                rows[cond][f"s{s}"][p] = load_cell(cell)[1]
    summary.update(analyse(rows, cfg))
    summary.update(training=training, finalists=ends,
                   capture_activity={p: {c: {"executed_over_commanded": float(np.mean([a["executed_over_commanded"] for a in v if a])),
                                             "mean_abs_executed": float(np.mean([a["mean_abs_executed"] for a in v if a]))} for c, v in d.items()}
                                     for p, d in activity.items()},
                   accounting={"smoke_starts": smoke["starts"], "authority_starts": auth["starts"],
                               "training_starts": int(sum(t["starts"] for t in training.values())),
                               "training_scored_episodes": len(training) * int(cfg["updates"]) * per_update,
                               "training_transitions": int(sum(t["transitions"] for t in training.values())),
                               "confirmation_cells": cells, "confirmation_episodes": cells * int(cfg["confirmation_cases"]),
                               "charged_total": started + reserve, "ceiling": ceiling,
                               "driver_wall_minutes_this_launch": (time.time() - t_start) / 60.0, "max_minutes": float(cfg["max_minutes"]), "llm_calls": 0},
                   limitation="five paired blocks from one frozen root; one rotation scale (1.5); one synergy map and amplitude; "
                              "TIME and ORIENT are matched policy families, not a single-feature ablation")
    rm._dump(os.path.join(out_dir, "summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------------------------------------------------
#  Isaac child: smoke, authority check, training
# ---------------------------------------------------------------------------------------------------------------------


def _smoke(cfg: dict, device: str) -> dict:
    """Zero coefficients are JOINT exactly (both arms, mixed resets); the scorer is live; the rotated rows are written
    as the evaluator writes them; a nonzero module acts in steps 0-59 only; per-environment state resets."""
    import torch

    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin import success_ars as sa
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin import visual_report as vr
    from lares.envs.isaac_pen_spin.runner import ControllerContext, _write_placements
    from lares.envs.isaac_pen_spin.symbolic_reward_child import make_training_env

    per, seed = int(cfg["cases_per_slot"]), int(cfg["smoke_seed"])
    n = 4 * per
    env = make_training_env(n, device, seed)
    out = {"mode": "smoke", "gates": {}}
    try:
        ctx = ControllerContext(env)
        out["gates"]["joint_order"] = {"passes": sr.executed_joint_order(ctx) == list(JOINTS) == list(sr.JOINTS)}
        base = mix_rotation(cases.placements(seed, per), int(cfg["rotated_rows"]), float(cfg["rotation_scale"]))
        vecs = sa.tile(base, 4)
        x_j = joint_x(cfg)
        t0 = time.time()
        starts = steps = 0
        for arm in ARMS:
            ctrl = build(cfg, f"smoke_{arm}", arm, ZERO_X)
            a = rm._rollout(env, ctx, ctrl, vecs, ZERO_X, plain=rm.build(cfg, "smoke_joint", x_j))
            out["gates"][f"zero_is_joint_{arm}"] = {**a["identity"], "passes": a["identity"]["mismatches"] == 0 and a["identity"]["compared"] > 0}
            starts, steps = starts + a["starts"], steps + a["env_steps"]
            if arm == ARMS[0]:
                sus = a["sustained"].reshape(4, per)
                aa = sa.aa_statistics(sus)
                bound = float(cfg["smoke_aa_sd_multiplier"]) * float(np.sqrt(aa["mean_discordance"] / aa["cases"]))
                rot = np.arange(per) >= per - int(cfg["rotated_rows"])
                out["aa"] = aa
                out["gates"]["scorer_live"] = {"successes": int(sus.sum()), "passes": bool(sus.mean() > 0.3)}
                out["gates"]["equal_slots_agree"] = {"max_abs_slot_difference": aa["max_abs_slot_difference"], "noise_scaled_bound": bound,
                                                     "passes": bool(aa["max_abs_slot_difference"] <= bound)}
                out["gates"]["rotated_rows_are_harder"] = {"nominal_rows_success": float(sus[:, ~rot].mean()), "rotated_rows_success": float(sus[:, rot].mean()),
                                                           "passes": bool(sus[:, rot].mean() < sus[:, ~rot].mean())}
        # the rotated rows as written, and the features the ORIENT arm reads from the step-0 observation
        env.reset()
        _write_placements(env, vecs)
        obs = env._get_observations()["policy"]
        probe = build(cfg, "smoke_probe", "orient", ZERO_X)
        probe.reset(ctx)
        e_obs = probe._reset_features(obs).cpu().numpy()
        rec = vr.reconstruct(vecs)
        out["gates"]["reset_features"] = {"max_abs_error": float(np.abs(e_obs - reset_features(rec["axis"])).max()),
                                          "geometry": vr.verify_geometry(obs[:, cases.obs_slices()["obj_rot"]].cpu().numpy(), vecs)["max_error"],
                                          "passes": bool(np.abs(e_obs - reset_features(rec["axis"])).max() < 1e-4)}
        # a nonzero module differs from JOINT in steps 0-59 and never after (same observations, both arms)
        x_on = np.full(DIM, 1.0)
        for arm in ARMS:
            on = build(cfg, f"smoke_on_{arm}", arm, x_on)
            b = rm._rollout(env, ctx, on, vecs, x_on, plain=rm.build(cfg, "smoke_joint", x_j), late_from=CAPTURE_STEPS)
            out["gates"][f"acts_in_window_only_{arm}"] = {"action_differs_env_steps": b["identity"]["mismatches"], "from_step_60": b["late_mismatches"],
                                                          "passes": b["identity"]["mismatches"] > 0 and b["late_mismatches"] == 0}
            starts, steps = starts + b["starts"], steps + b["env_steps"]
        half = torch.arange(n, device=device) % 2 == 0
        on.step[:] = 200
        on.reset_envs(half)
        out["gates"]["state_reset"] = {"passes": bool((on.step[half] == 0).all() and (on.step[~half] == 200).all())}
        out["starts"] = starts + n
        out["throughput"] = {"transitions_per_s": steps / (time.time() - t0)}
        out["passes"] = all(g["passes"] for g in out["gates"].values())
        return out
    finally:
        env.close()


def authority_verdict(per_synergy: dict, aa: dict, cfg: dict) -> dict:
    """The frozen gate on unit pulses: every synergy executes at least ``authority_min_executed`` of its commanded
    correction in some sign with nothing outside its joints, moves its joints in the commanded direction, and at
    least ``authority_min_synergies`` synergies change the pen's state at step 59 beyond the A/A level."""
    gate = {"min_executed": float(cfg["authority_min_executed"]), "min_sign_agreement": float(cfg["authority_min_sign_agreement"]),
            "pen_ratio": float(cfg["authority_pen_ratio"]), "min_synergies": int(cfg["authority_min_synergies"])}
    exe = {k: max(v["plus"]["executed_over_commanded"], v["minus"]["executed_over_commanded"]) >= gate["min_executed"] for k, v in per_synergy.items()}
    off = {k: max(v["plus"]["off_target_max"], v["minus"]["off_target_max"]) == 0.0 for k, v in per_synergy.items()}
    sign = {k: v["joint_response_sign_agreement"] >= gate["min_sign_agreement"] for k, v in per_synergy.items()}
    floor = max(aa["pen_state_change"], 1e-9)
    pen = {k: max(v["plus"]["pen_state_change"], v["minus"]["pen_state_change"]) >= gate["pen_ratio"] * floor for k, v in per_synergy.items()}
    return {"gate": gate, "executed": exe, "on_target_only": off, "joints_follow": sign, "pen_moves": pen, "synergies_moving_the_pen": int(sum(pen.values())),
            "passes": bool(all(exe.values()) and all(off.values()) and all(sign.values()) and sum(pen.values()) >= gate["min_synergies"])}


def _authority(cfg: dict, device: str) -> dict:
    """Unit pulses on realistic tilted states: 2 zero slots (the A/A level) and +/- one pulse per synergy, every slot
    on the same rotation-scaled placements in one batch. Reports what is commanded, what is executed after the final
    bounds, how the joints and the pen respond by the end of the window, and each slot's episode outcome."""
    import torch

    from lares.envs.isaac_pen_spin import success_ars as sa
    from lares.envs.isaac_pen_spin import visual_report as vr
    from lares.envs.isaac_pen_spin.runner import ControllerContext, _write_placements
    from lares.envs.isaac_pen_spin.symbolic_reward_child import make_training_env

    per, seed = int(cfg["authority_cases"]), int(cfg["authority_seed"])
    slots = 2 + 2 * K
    n = slots * per
    env = make_training_env(n, device, seed)
    try:
        ctx = ControllerContext(env)
        base = cases.scale_placements(cases.placements(seed, per), {"reset_tilt_scale": float(cfg["rotation_scale"])})
        vecs = sa.tile(base, slots)
        xs = np.tile(ZERO_X, (slots, 1))
        for k in range(K):                                    # slot 1 + 2k: +1 on synergy k's constant; slot 2 + 2k: -1
            xs[1 + 2 * k, k * F], xs[2 + 2 * k, k * F] = 1.0, 0.0
        ctrl = build(cfg, "authority", "orient", ZERO_X)
        env.reset()
        _write_placements(env, vecs)
        obs = env._get_observations()["policy"]
        ctrl.reset(ctx)
        ctrl.set_x(sa.slot_thetas(xs, per))
        S = torch.as_tensor(synergy_matrix(), device=env.device) > 0
        idx = torch.as_tensor(ctx.actuated_dof_indices, device=env.device)
        spec = cases.STAGES[3]
        T = int(env.max_episode_length)
        alive = torch.ones(n, dtype=torch.bool, device=env.device)
        completed = torch.zeros(n, dtype=torch.bool, device=env.device)
        length = torch.zeros(n, dtype=torch.long, device=env.device)
        pred = torch.zeros((T, n), dtype=torch.bool, device=env.device)
        cmd = torch.zeros(n, 20, device=env.device)
        exe = torch.zeros(n, 20, device=env.device)
        bounds_ok, snap, starts = True, {}, n
        for t in range(T):
            action = ctrl(obs, t, ctx)
            if t < CAPTURE_STEPS:
                cmd += ctrl.last_commanded.abs() * alive.unsqueeze(1)
                exe += ctrl.last_correction.abs() * alive.unsqueeze(1)
            bounds_ok = bounds_ok and bool((action.abs() <= 1.0).all())
            obs_d, _, terminated, truncated, _ = env.step(action)
            obs = obs_d["policy"]
            done = terminated | truncated
            ctrl.reset_envs(done)
            starts += int(done.sum())
            pred[t] = alive & (env.center_dist < spec.success_center_tolerance) & (env.spin_rate.abs() > spec.success_spin_rate)
            length = torch.where(alive, length + 1, length)
            completed = torch.where(alive & done, truncated & ~terminated, completed)
            alive = alive & ~done
            if t in (HOLD_STEPS - 1, CAPTURE_STEPS - 1):
                snap[t] = {"q": ctx.joint_pos()[:, idx].clone(), "rot": env.object_rot.clone(), "centre": env.center_dist.clone(), "alive": alive.clone()}
            if not bool(alive.any()):
                break
        sc = sa.first_episode_scores(pred.cpu().numpy(), length.cpu().numpy(), completed.cpu().numpy())
        sus = sc["sustained"].reshape(slots, per)
        drop60 = ((~completed) & (length <= CAPTURE_STEPS)).cpu().numpy().reshape(slots, per)
        q40 = snap[HOLD_STEPS - 1]["q"].cpu().numpy().reshape(slots, per, 20)
        live40 = snap[HOLD_STEPS - 1]["alive"].cpu().numpy().reshape(slots, per)
        end = snap[CAPTURE_STEPS - 1]
        axis = vr.long_axis(end["rot"].cpu().numpy()).reshape(slots, per, 3)
        centre = end["centre"].cpu().numpy().reshape(slots, per)
        live60 = end["alive"].cpu().numpy().reshape(slots, per)
        cmd_s, exe_s = cmd.cpu().numpy().reshape(slots, per, 20).sum(1), exe.cpu().numpy().reshape(slots, per, 20).sum(1)
        Sm = synergy_matrix() > 0

        def pen_change(a, b):                                 # mean axis angle (rad) + centre shift (m, x10) between two slots, both alive
            m = live60[a] & live60[b]
            if not m.any():
                return 0.0
            ang = np.arctan2(np.linalg.norm(np.cross(axis[a][m], axis[b][m]), axis=1), np.abs((axis[a][m] * axis[b][m]).sum(1)))
            return float(ang.mean() + 10.0 * np.abs(centre[a][m] - centre[b][m]).mean())

        def slot(i, k):
            on = Sm[k]
            return {"commanded_abs_sum": float(cmd_s[i][on].sum()), "executed_over_commanded": float(exe_s[i][on].sum() / max(1e-12, cmd_s[i][on].sum())),
                    "off_target_max": float(np.abs(exe_s[i][~on]).max()), "pen_state_change": pen_change(i, 0),
                    "success": float(sus[i].mean()), "drops_by_step_60": int(drop60[i].sum()), "alive_at_step_60": int(live60[i].sum())}

        per_syn = {}
        for k, (name, joints) in enumerate(SYNERGIES):
            p, m = 1 + 2 * k, 2 + 2 * k
            both = live40[p] & live40[m]
            d = (q40[p] - q40[m])[both][:, Sm[k]].mean(axis=1)   # + pulse minus - pulse, mean over the synergy's joints (rad)
            per_syn[name] = {"joints": list(joints), "plus": slot(p, k), "minus": slot(m, k), "pairs": int(both.sum()),
                             "joint_response_rad": float(d.mean()) if d.size else 0.0,
                             "joint_response_sign_agreement": float((d > 0).mean()) if d.size else 0.0}
        aa = {"pen_state_change": pen_change(slots - 1, 0), "success": [float(sus[0].mean()), float(sus[slots - 1].mean())],
              "discordance": float((sus[0] != sus[slots - 1]).mean()), "drops_by_step_60": [int(drop60[0].sum()), int(drop60[slots - 1].sum())]}
        verdict = authority_verdict(per_syn, aa, cfg)
        return {"mode": "authority", "cases_per_slot": per, "slots": slots, "amplitude": float(cfg["amplitude"]), "rotation_scale": float(cfg["rotation_scale"]),
                "final_bounds_respected": bounds_ok, "aa": aa, "synergies": per_syn, "verdict": verdict, "starts": starts,
                "passes": bool(verdict["passes"] and bounds_ok),
                "note": "pen_state_change = mean long-axis angle (rad) + 10 x mean centre-distance shift (m) at step 59 against zero slot 0; "
                        "slot outcomes are diagnostic, on placements never used for training or confirmation"}
    finally:
        env.close()


def _train(req: dict, cfg: dict, device: str) -> dict:
    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin import success_ars as sa
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.envs.isaac_pen_spin.runner import ControllerContext
    from lares.envs.isaac_pen_spin.symbolic_reward_child import make_training_env

    lay = {"slots": 4, "per": int(cfg["cases_per_slot"]), "directions": 4}
    n = lay["slots"] * lay["per"]
    seed, arm = int(req["optimizer_seed"]), str(req["arm"])
    env = make_training_env(n, device, seed)
    try:
        ctx = ControllerContext(env)
        if sr.executed_joint_order(ctx) != list(JOINTS):
            raise SystemExit("the simulator's joint order is not the module's")
        x = ZERO_X.copy()
        ctrl = build(cfg, "train", arm, x)
        rng = np.random.default_rng(seed + 2000)              # the arm does not enter: both arms of a block share their directions
        nu, alpha, iters = float(cfg["ars"]["nu"]), float(cfg["ars"]["alpha"]), int(cfg["updates"])
        cap, starts, transitions, updates, complete, note = int(req["start_cap"]), 0, 0, [], True, None
        rot = np.arange(lay["per"]) >= lay["per"] - int(cfg["rotated_rows"])
        t0 = time.time()
        for u in range(iters):
            if starts + 4 * n > cap:
                complete, note = False, f"update {u + 1}: {starts} starts, cap {cap}"
                break
            delta = rng.standard_normal((lay["directions"], DIM))
            cand = rm.ars_candidates(x, delta, nu)
            base = cases.placements(int(req["placement_seed"]), lay["per"] * iters)[lay["per"] * u:lay["per"] * (u + 1)]
            vecs = sa.tile(mix_rotation(base, int(cfg["rotated_rows"]), float(cfg["rotation_scale"])), lay["slots"])
            slot_scores, rot_s, nom_s, drops = [], [], [], []
            for r in range(2):
                rc = sa.rollout_candidates(cand, r, lay)
                res = rm._rollout(env, ctx, ctrl, vecs, sa.slot_thetas(rc, lay["per"]))
                starts += res["starts"]
                transitions += res["env_steps"]
                sus = res["sustained"].reshape(lay["slots"], lay["per"])
                slot_scores.append(sus.mean(axis=1))
                rot_s.append(float(sus[:, rot].mean()))
                nom_s.append(float(sus[:, ~rot].mean()))
                drops.append(float((~res["completed"]).mean()))
            scores = sa.ars_scores(slot_scores, lay)
            x, sigma = rm.ars_step(x, delta, scores, alpha)
            d = lay["directions"]
            updates.append({"update": u + 1, "plus": [float(v) for v in scores[:d]], "minus": [float(v) for v in scores[d:]],
                            "mean_candidate_success": float(scores.mean()), "sigma_r": sigma, "rotated_rows_success": float(np.mean(rot_s)),
                            "nominal_rows_success": float(np.mean(nom_s)), "drop_rate": float(np.mean(drops)),
                            "coefficient_abs_max": float(np.abs(coefficients(x)).max()), "starts_so_far": starts})
            print("update", json.dumps(updates[-1]), flush=True)
        return {"mode": "train", "arm": arm, "optimizer_seed": seed, "placement_seed": int(req["placement_seed"]), "complete": complete, "note": note,
                "updates": updates, "starts": starts, "transitions": transitions, "wall_time_s": time.time() - t0,
                "final_x": [float(v) for v in x] if complete else None}
    finally:
        env.close()


def child_main(request_path: str) -> None:
    from lares.envs.isaac_lab_adapter import _ensure_isaaclab_on_path, close_isaac_app, launch_isaac_app
    from lares.envs.isaac_pen_spin import recovery_module as rm
    from lares.envs.isaac_pen_spin import symbolic_reward as sr
    from lares.utils.cli import load_yaml

    req = rm._load(request_path)
    full = load_yaml(req["config_path"])
    cfg = full["research_protocols"][req["study"]]
    device = str(full["device"])
    _ensure_isaaclab_on_path(str(full["isaaclab_root"]))
    launch_isaac_app(headless=True, device=device)
    code = 0
    try:
        if sr.config_sha256(cfg) != req["config_sha256"]:
            raise SystemExit("the config block changed since the driver froze it")
        out = {"smoke": _smoke, "authority": _authority}[req["mode"]](cfg, device) if req["mode"] in ("smoke", "authority") else _train(req, cfg, device)
        rm._dump(req["response_path"], out)
        print("wrote", req["response_path"], flush=True)
    except BaseException:  # Isaac's close swallows tracebacks: print before it runs
        traceback.print_exc()
        sys.stdout.flush()
        code = 1
    finally:
        if code:
            os._exit(code)
        close_isaac_app()


__all__ = ["ARMS", "CONDITIONS", "DIM", "JOINT", "STUDY", "SYNERGIES", "CaptureController", "analyse", "authority_verdict", "blocks", "build",
           "build_manifests", "coefficients", "condition", "correction", "endpoint", "envelope", "features", "joint_x", "magnitude_verdict",
           "make_controller", "mix_rotation", "nominal_sequence", "one_sided_lower", "placement_provenance", "policies", "reset_features", "run", "seeds_for",
           "synergy_matrix", "x_record"]

if __name__ == "__main__":
    child_main(sys.argv[1])

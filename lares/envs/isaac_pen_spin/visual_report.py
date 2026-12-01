"""R-141 (V0 of ``docs/NEXT_RESEARCH_DIRECTION_V3.md``): the pieces of the replay-verified visual report.

Everything here except :func:`make_controller` and :class:`Telemetry` is numpy only. The orchestration is
``scripts/isaac/v0_visual_report.py``; the rendering child is ``scripts/isaac/record_pen_spin_gif.py``; an
unrendered reference is an ordinary study cell::

    python scripts/run_shadowhand_spin_stages.py --study v0_visual_report --cell-manifest <m> \
        --controller joint@tilt_only --cell-out <cell.json> --record-obs

A cell is ``<controller>@<condition>``. Controllers resolve through frozen, hashed builders only: ``d058``, ``r106``
and ``r118`` through the R-124 ladder block, ``joint``, ``transplant``, ``ppo`` and ``d072`` through the R-137 block
(``frozen_robustness.base_controller``), conditions through the R-137 block. Nothing is fitted.

**Geometry.** ``runner._write_placements`` replaces the pen's default orientation with ``Rx(a) Ry(b)``, ``a`` and
``b`` being ``0.25 pi`` times the two (scaled) rotation draws, for a pen whose long axis is local x. So

* the long axis is ``(cos b, sin a sin b, -cos a sin b)``: its **inclination** from the nominal axis is ``|b|``, and
  ``a`` only turns the tilted axis about the nominal one (with ``b = 0`` it is a pure roll about the pen's own axis,
  invisible for an axisymmetric capsule);
* the **total rotation** of the reset quaternion is ``2 acos|cos(a/2) cos(b/2)|``, what R-135 / R-137 called "tilt".
"""

from __future__ import annotations

import math
import os

import numpy as np

from lares.envs.isaac_pen_spin import cases

STUDY = "v0_visual_report"
LADDER_BLOCK, TILT_BLOCK = "stage3_consolidated_ladder", "tilt_reset_robustness"
LADDER_CONTROLLERS = ("d058", "r106", "r118")
TILT_CONTROLLERS = ("joint", "transplant", "ppo", "d072")
CONSTRUCTION = ("d058", "d072", "r106", "r118", "joint", "ppo")
FAILURE_CONTROLLERS = ("joint", "transplant", "ppo")
ROTATION_ONLY, POSITION_ONLY, NOMINAL = "tilt_only", "position_only", "nominal"
CATEGORIES = ("success", "early_drop", "persistent_slow", "joint_fail_ppo_success")
EARLY_DROP_STEP, SLOW_TAIL_STEPS = 60, 120
GEOMETRY_TOL = 1e-4                                          # rad: reconstruction against the simulator's step-zero state
SPIN_MARGIN, CENTRE_MARGIN = 1e-5, 1e-6                      # added to the observed A/A maxima (rad/s, m)
MAX_CONFIGURATIONS, BATCHES_PER_CONFIGURATION = 20, 3
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SOURCE_CONFIG = os.path.join(_ROOT, "config", "shadowhand_spin_stages.yaml")


# ---------------------------------------------------------------------------------------------------------------------
#  Geometry: reconstruction, measurement, verification
# ---------------------------------------------------------------------------------------------------------------------


def reconstruct(vecs_scaled) -> dict:
    """Reset geometry of already-scaled placement vectors: angles, quaternion (w, x, y, z), long axis, inclination
    and total rotation (rad)."""
    v = np.asarray(vecs_scaled, dtype=float)
    a, b = 0.25 * math.pi * v[:, 3], 0.25 * math.pi * v[:, 4]
    ca, sa, cb, sb = np.cos(a / 2), np.sin(a / 2), np.cos(b / 2), np.sin(b / 2)
    quat = np.stack([ca * cb, sa * cb, ca * sb, sa * sb], axis=1)                 # Rx(a) (x) Ry(b)
    axis = np.stack([np.cos(b), np.sin(a) * np.sin(b), -np.cos(a) * np.sin(b)], axis=1)
    return {"a": a, "b": b, "quat": quat, "axis": axis, "inclination": inclination(axis), "rotation": rotation_angle(quat)}


def long_axis(quat) -> np.ndarray:
    """The pen's long axis (local x) under scalar-first quaternions ``(..., 4)``."""
    q = np.asarray(quat, dtype=float)
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], axis=-1)


def inclination(axis) -> np.ndarray:
    """Angle between a long axis and the nominal axis (x), sign-consistent: an axisymmetric pen has no head, so the
    axis is taken in the half-space of the nominal one. ``atan2`` keeps small angles accurate in float32."""
    ax = np.asarray(axis, dtype=float)
    return np.arctan2(np.linalg.norm(ax[..., 1:], axis=-1), np.abs(ax[..., 0]))


def rotation_angle(quat) -> np.ndarray:
    """Total rotation angle of a unit quaternion, in ``[0, pi]``."""
    q = np.asarray(quat, dtype=float)
    return 2.0 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def quat_relative_angle(q1, q2) -> np.ndarray:
    """Rotation angle of ``q1 * conj(q2)`` (0 when the two orientations are equal, including ``q`` and ``-q``)."""
    a, b = np.asarray(q1, dtype=float), np.asarray(q2, dtype=float)
    w = (a * b).sum(axis=-1)
    v = (-a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] - np.cross(a[..., 1:], b[..., 1:]))
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))


def verify_geometry(measured_quat, vecs_scaled, tol: float = GEOMETRY_TOL) -> dict:
    """The simulator's step-zero pen quaternion against the reconstruction: quaternion, axis and inclination errors."""
    rec = reconstruct(vecs_scaled)
    q = np.asarray(measured_quat, dtype=float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    axis = long_axis(q)
    cross = np.linalg.norm(np.cross(axis, rec["axis"]), axis=1)
    err = {"quaternion_rad": float(quat_relative_angle(q, rec["quat"]).max()),
           "axis_rad": float(np.arctan2(cross, (axis * rec["axis"]).sum(axis=1)).max()),
           "inclination_rad": float(np.abs(inclination(axis) - rec["inclination"]).max()),
           "rotation_rad": float(np.abs(rotation_angle(q) - rec["rotation"]).max())}
    return {"cases": int(len(q)), "max_error": err, "tolerance_rad": float(tol), "passes": bool(max(err.values()) <= tol)}


# ---------------------------------------------------------------------------------------------------------------------
#  The registered re-bin
# ---------------------------------------------------------------------------------------------------------------------


def rank_bins(x, k: int) -> np.ndarray:
    """``k`` equal-count bins by rank (ties by case order)."""
    order = np.argsort(np.asarray(x), kind="stable")
    out = np.empty(len(order), dtype=int)
    out[order] = (np.arange(len(order)) * k) // len(order)
    return out


def rebin(success, rotation, inclin, strata: int = 3, threshold: float = 0.10) -> dict:
    """Upper minus lower inclination half within each equal-count total-rotation stratum, equally weighted; a
    case-level normal 95% interval. Registered rule: supported with the interval wholly at or below ``-threshold``,
    refuted with it wholly above, otherwise inconclusive."""
    ok, s = np.asarray(success, dtype=float), rank_bins(rotation, strata)
    rows = []
    for j in range(strata):
        m = s == j
        half = rank_bins(np.asarray(inclin)[m], 2)
        hi, lo = ok[m][half == 1], ok[m][half == 0]
        rows.append({"stratum": j, "cases": int(m.sum()), "upper_cases": int(len(hi)), "lower_cases": int(len(lo)),
                     "upper_success": float(hi.mean()), "lower_success": float(lo.mean()),
                     "difference": float(hi.mean() - lo.mean()),
                     "variance": float(hi.mean() * (1 - hi.mean()) / len(hi) + lo.mean() * (1 - lo.mean()) / len(lo)),
                     "rotation_range": [float(np.asarray(rotation)[m].min()), float(np.asarray(rotation)[m].max())],
                     "median_inclination": float(np.median(np.asarray(inclin)[m]))})
    est = float(np.mean([r["difference"] for r in rows]))
    se = math.sqrt(sum(r["variance"] for r in rows)) / strata
    lo_b, hi_b = est - 1.959963984540054 * se, est + 1.959963984540054 * se
    verdict = "supported" if hi_b <= -threshold else ("refuted" if lo_b > -threshold else "inconclusive")
    return {"difference": est, "ci95": [lo_b, hi_b], "se": se, "threshold": -float(threshold), "verdict": verdict,
            "includes_zero": bool(lo_b <= 0.0 <= hi_b), "cases": int(len(ok)), "strata": rows}


def quartile_success(success, x) -> list:
    ok, q = np.asarray(success, dtype=float), rank_bins(x, 4)
    return [float(ok[q == j].mean()) for j in range(4)]


# ---------------------------------------------------------------------------------------------------------------------
#  Case selection (frozen before any rendering)
# ---------------------------------------------------------------------------------------------------------------------


def category(joint_row: dict, joint_pred_tail_hits: int, ppo_row: dict) -> list:
    """Every illustrative category an archived JOINT rotation-only case falls in."""
    out = []
    if joint_row["sustained"]:
        out.append("success")
    if not joint_row["completed"] and int(joint_row["length"]) <= EARLY_DROP_STEP:
        out.append("early_drop")
    if joint_row["completed"] and not joint_row["sustained"] and joint_pred_tail_hits == 0:
        out.append("persistent_slow")
    if not joint_row["sustained"] and ppo_row["sustained"]:
        out.append("joint_fail_ppo_success")
    return out


def select_cases(per_seed: dict, upper_half: dict, gallery: int = 2) -> dict:
    """``per_seed[seed]`` = list of ``{"index", "task_hash", "case_id", "categories"}`` in manifest order;
    ``upper_half[seed]`` = boolean array (upper half of reconstructed inclination over all archived cases).

    Gallery: the ``gallery`` lowest task hashes of the first seed (result-independent). Each category: the lowest task
    hash among eligible upper-half cases of the first seed that has one."""
    seeds = sorted(per_seed)
    first = seeds[0]
    by_hash = sorted(per_seed[first], key=lambda r: r["task_hash"])
    picks = [{"role": "gallery", "rule": "lowest task hash in the first manifest (result-independent)", "seed": first,
              "index": r["index"], "task_hash": r["task_hash"], "case_id": r["case_id"]} for r in by_hash[:gallery]]
    missing = []
    for cat in CATEGORIES:
        for s in seeds:
            pool = [r for r in per_seed[s] if cat in r["categories"] and bool(upper_half[s][r["index"]])]
            if pool:
                r = min(pool, key=lambda r: r["task_hash"])
                picks.append({"role": cat, "rule": "lowest task hash in the category, upper half of reconstructed inclination; "
                                                   "outcome-selected: illustrative only", "seed": s, "index": r["index"],
                              "task_hash": r["task_hash"], "case_id": r["case_id"]})
                break
        else:
            missing.append(cat)
    return {"picks": picks, "missing_categories": missing}


def plan_capture(selection: dict, policies: list) -> list:
    """R-142's decided-study rerender: each policy on the six fixed V0 cases' manifest under nominal and rotation-only
    resets (the cases keep their slots; nothing is regenerated)."""
    by_seed = {}
    for p in selection["picks"]:
        by_seed.setdefault(int(p["seed"]), set()).add(int(p["index"]))
    out = [{"seed": s, "cell": f"{pol}@{cond}", "indices": sorted(idx), "purpose": ["before_after"]}
           for s, idx in sorted(by_seed.items()) for cond in (NOMINAL, ROTATION_ONLY) for pol in policies]
    if len(out) > MAX_CONFIGURATIONS:
        raise SystemExit(f"{len(out)} configurations exceed the agreed {MAX_CONFIGURATIONS}")
    return out


def plan(selection: dict, first_seed: int) -> list:
    """The rendered configurations ``{"seed", "cell", "indices", "purpose"}``, deduplicated, at most 20."""
    cfgs = {}

    def add(seed, controller, condition, indices, purpose):
        key = (int(seed), f"{controller}@{condition}")
        c = cfgs.setdefault(key, {"seed": int(seed), "cell": key[1], "indices": [], "purpose": []})
        c["indices"] = sorted(set(c["indices"]) | {int(i) for i in indices})
        if purpose not in c["purpose"]:
            c["purpose"].append(purpose)

    gallery = [p["index"] for p in selection["picks"] if p["role"] == "gallery"]
    for c in CONSTRUCTION:
        add(first_seed, c, NOMINAL, gallery, "construction")
    for cond in (NOMINAL, ROTATION_ONLY, POSITION_ONLY):
        add(first_seed, "joint", cond, gallery, "paired_reset")
    for c in FAILURE_CONTROLLERS:                                # the gallery under rotation-only for all three as well
        add(first_seed, c, ROTATION_ONLY, gallery, "failure")
    for p in selection["picks"]:
        if p["role"] != "gallery":
            for c in FAILURE_CONTROLLERS:
                add(p["seed"], c, ROTATION_ONLY, [p["index"]], "failure")
    out = list(cfgs.values())
    if len(out) > MAX_CONFIGURATIONS:
        raise SystemExit(f"{len(out)} configurations exceed the agreed {MAX_CONFIGURATIONS}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
#  Replay agreement
# ---------------------------------------------------------------------------------------------------------------------


def agreement(a: dict, b: dict, rows_a: list, rows_b: list, tolerance: dict | None = None) -> dict:
    """Two traces of one configuration. Identity and shapes are checked first and exactly; nothing is truncated: a
    shape or case mismatch ends the comparison. ``tolerance`` = ``{"spin_rate", "center_dist"}`` or ``None`` (A/A)."""
    ids_a, ids_b = [r["task_hash"] for r in rows_a], [r["task_hash"] for r in rows_b]
    out = {"same_cases": ids_a == ids_b,
           "same_shapes": all(np.asarray(a[k]).shape == np.asarray(b[k]).shape for k in ("spin_rate", "center_dist", "pred", "length"))}
    if not (out["same_cases"] and out["same_shapes"]):
        return {**out, "comparable": False, "passes": False}
    la, lb = np.asarray(a["length"]), np.asarray(b["length"])
    sus_a, sus_b = np.array([r["sustained"] for r in rows_a]), np.array([r["sustained"] for r in rows_b])
    out.update(comparable=True, cases=int(len(la)), length_mismatches=int((la != lb).sum()),
               outcome_mismatches=int((sus_a != sus_b).sum()),
               completed_mismatches=int((np.asarray(a["completed"]) != np.asarray(b["completed"])).sum()),
               predicate_step_mismatches=int((np.asarray(a["pred"]) != np.asarray(b["pred"])).sum()),
               successes=[int(sus_a.sum()), int(sus_b.sum())])
    for k in ("spin_rate", "center_dist"):
        x, y = np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float)
        both = np.isfinite(x) & np.isfinite(y)
        out[f"max_abs_{k}"] = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
        out[f"nan_pattern_mismatches_{k}"] = int((np.isfinite(x) != np.isfinite(y)).sum())
        out[f"bit_identical_{k}"] = bool(np.array_equal(x, y, equal_nan=True))
    exact = out["length_mismatches"] == 0 and out["outcome_mismatches"] == 0
    if tolerance is None:
        out["passes"] = bool(exact)
    else:
        out["tolerance"] = dict(tolerance)
        out["within_tolerance"] = bool(out["max_abs_spin_rate"] <= tolerance["spin_rate"] and out["max_abs_center_dist"] <= tolerance["center_dist"])
        out["passes"] = bool(exact and out["within_tolerance"])
    return out


def tolerance_from_aa(aa: dict) -> dict:
    """The frozen rule: the configuration's observed A/A maximum plus a fixed margin."""
    return {"spin_rate": float(aa.get("max_abs_spin_rate", 0.0)) + SPIN_MARGIN,
            "center_dist": float(aa.get("max_abs_center_dist", 0.0)) + CENTRE_MARGIN}


# ---------------------------------------------------------------------------------------------------------------------
#  Controllers (Isaac side)
# ---------------------------------------------------------------------------------------------------------------------


def source_blocks() -> dict:
    from lares.utils.cli import load_yaml

    return load_yaml(SOURCE_CONFIG)["research_protocols"]


def conditions() -> dict:
    return {str(k): dict(v or {}) for k, v in source_blocks()[TILT_BLOCK]["conditions"].items()}


CAPTURE_BLOCK, CAPTURE_PREFIX = "capture_orientation", "cap_"


def base_controller(name: str):
    blocks = source_blocks()
    if name.startswith(CAPTURE_PREFIX):                       # R-142: a frozen capture endpoint, e.g. ``cap_b3_orient``
        from lares.envs.isaac_pen_spin import capture_module as cm

        cfg = blocks[CAPTURE_BLOCK]
        entry = cm.finalists(str(cfg["log_dir"]))[name[len(CAPTURE_PREFIX):]]
        if cm.x_record(entry["x"], entry["arm"], entry["amplitude"])["sha256"] != entry["sha256"]:
            raise SystemExit(f"{name}: the stored capture endpoint does not match its hash")
        return cm.build(cfg, name, entry["arm"], entry["x"])
    if name in LADDER_CONTROLLERS:
        from lares.envs.isaac_pen_spin import ladder_confirmation as lc

        return lc.make_controller(name, blocks[LADDER_BLOCK])
    if name in TILT_CONTROLLERS:
        from lares.envs.isaac_pen_spin import frozen_robustness as fr

        return fr.base_controller(name, blocks[TILT_BLOCK])
    raise ValueError(f"unknown controller {name!r}")


class Telemetry:
    """A frozen controller, its cell's condition, and per-step diagnostics read (never written) from its own state.

    Every controller: the fraction of its action components outside ``[-1, 1]`` before the runner's clamp. A
    controller with the re-capture module also: the norm of the sent action minus the root's action, the blend
    ``beta``, the stroke-gain multiplier (the boost) and whether the single decision has triggered."""

    def __init__(self, inner, name: str, condition: dict):
        self.inner, self.name, self.env_condition = inner, name, dict(condition)
        self.rows = {"pre_clamp_saturation": []}
        self.has_module = False

    @property
    def params(self):
        return {**(getattr(self.inner, "params", None) or {}), "condition": self.env_condition}

    def attach(self, env):
        if hasattr(self.inner, "attach"):
            self.inner.attach(env)

    def reset(self, ctx):
        if hasattr(self.inner, "reset"):
            self.inner.reset(ctx)
        # a capture endpoint wraps the module controller: its module state is one level down
        self.capture = self.inner if hasattr(self.inner, "last_correction") else None
        self.module = self.inner.inner if self.capture is not None else self.inner
        self.has_module = all(hasattr(self.module, k) for k in ("last_root", "elig", "gain", "n_in", "n_out", "T", "step"))
        if self.has_module:
            self.rows.update(sent_minus_root_norm=[], blend_beta=[], stroke_multiplier=[], triggered=[])
        if self.capture is not None:
            self.rows.update(capture_correction_norm=[], capture_commanded_norm=[])

    def __call__(self, obs, t, ctx):
        import torch

        from lares.envs.isaac_pen_spin import recovery_module as rm

        a = self.inner(obs, t, ctx)
        with torch.no_grad():
            self.rows["pre_clamp_saturation"].append((a.abs() > 1.0).float().mean(dim=1).cpu().numpy())
            if self.has_module:
                m = self.module
                u = (m.step - 1 - m.T).to(m.dtype)                # the controller already advanced its step counter
                beta = torch.where(m.elig, rm.blend(u, m.n_in, m.n_out), torch.zeros_like(u))
                self.rows["sent_minus_root_norm"].append((a - m.last_root).norm(dim=1).cpu().numpy())
                self.rows["blend_beta"].append(beta.cpu().numpy())
                self.rows["stroke_multiplier"].append(m.gain.scale[:, 0].cpu().numpy().copy())
                self.rows["triggered"].append(m.elig.cpu().numpy().copy())
            if self.capture is not None:                      # executed (after the final bounds) and commanded correction
                self.rows["capture_correction_norm"].append(self.capture.last_correction.norm(dim=1).cpu().numpy())
                self.rows["capture_commanded_norm"].append(self.capture.last_commanded.norm(dim=1).cpu().numpy())
        return a

    def extra_trace(self) -> dict:
        inner = self.inner.extra_trace() if callable(getattr(self.inner, "extra_trace", None)) else {}
        return {**inner, **{f"telemetry_{k}": np.stack(v) for k, v in self.rows.items() if v}}


def make_controller(name: str, protocol_cfg: dict | None = None, out_dir: str | None = None):
    controller, _, condition = name.partition("@")
    conds = conditions()
    if condition not in conds:
        raise ValueError(f"unknown condition in cell {name!r}")
    return Telemetry(base_controller(controller), name, conds[condition])


def build_manifests(protocol_cfg: dict) -> list[str]:
    return []                                                # exact replays of R-137's frozen manifests; nothing new


def manifest_for(seed) -> str:
    return str(source_blocks()[TILT_BLOCK]["manifest_template"]).format(seed=int(seed))


def scaled_vectors(seed, condition: str) -> np.ndarray:
    from lares.eval.manifest import EvaluationManifest

    return cases.scale_placements(cases.resolve_placements(EvaluationManifest.load(manifest_for(seed))), conditions()[condition])


def run(protocol_cfg: dict, config_path: str, out_dir: str) -> dict:
    raise SystemExit("the V0 report is driven by scripts/isaac/v0_visual_report.py; this study name serves its cells")


__all__ = ["CATEGORIES", "CONSTRUCTION", "STUDY", "Telemetry", "agreement", "base_controller", "build_manifests", "category",
           "conditions", "inclination", "long_axis", "make_controller", "manifest_for", "plan", "plan_capture", "quartile_success",
           "quat_relative_angle", "rank_bins", "rebin", "reconstruct", "rotation_angle", "scaled_vectors", "select_cases",
           "tolerance_from_aa", "verify_geometry"]

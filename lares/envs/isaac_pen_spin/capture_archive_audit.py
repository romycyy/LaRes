"""R-143 and R-144 (archive only): two audits of R-142's rotated confirmation cells. No Isaac import, no simulation.

Both read the twelve rotation-only x1.5 manifests of ``capture_orientation`` (frozen JOINT and the five TIME and five
ORIENT endpoints, paired case for case), and both fix what they condition on before any endpoint outcome is opened.

``capture_slow_turnover`` (R-143). Cohort: the cases whose archived JOINT episode is labelled ``persistent_slow`` by
R-142's own rule; written to ``cohort.json`` from the JOINT cells alone. Registered: per training block, the cohort mean
of ORIENT minus TIME sustained success; five block values, t interval with 4 df. A raw rescue rate is not an effect:
conditioning on one noisy JOINT sample inflates both arms' rescue equally, so only the contrast is interpreted.

``capture_inclination_benefit`` (R-144). Strata: D-096's rule on the reconstructed reset geometry (three equal-count
total-rotation strata, each split at its median long-axis inclination), written to ``strata.json`` from placement
vectors alone. Registered: per block, the equal-weight mean over strata of (ORIENT minus TIME in the upper inclination
half) minus (the same in the lower half); five block values, t interval with 4 df.

    python scripts/run_shadowhand_spin_stages.py --study capture_slow_turnover
    python scripts/run_shadowhand_spin_stages.py --study capture_inclination_benefit
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from lares.envs.isaac_pen_spin import cases
from lares.envs.isaac_pen_spin import recovery_tail_audit as ta
from lares.envs.isaac_pen_spin import visual_report as vr
from lares.envs.isaac_pen_spin.capture_module import LABEL_CFG
from lares.eval.manifest import EvaluationManifest
from lares.eval.stats import t_summary

STUDIES = ("capture_slow_turnover", "capture_inclination_benefit")
ARMS = ("time", "orient")
ROOT_POLICY = "joint"
COHORT_LABEL = "persistent_slow"


def manifest_dirs(cfg: dict) -> list:
    dirs = sorted(glob.glob(os.path.join(cfg["source_log_dir"], "confirmation", "rotation", "s*")))
    if len(dirs) != int(cfg["manifests"]):
        raise KeyError(f"expected {cfg['manifests']} archived rotated manifests, found {len(dirs)}")
    return dirs


def read_cell(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_policy(dirs: list, policy: str) -> list:
    """One policy's archived cells, in manifest order."""
    return [read_cell(os.path.join(d, f"{policy}_cell.json")) for d in dirs]


def flat(cells: list, key=None) -> list:
    return [r if key is None else r[key] for c in cells for r in c["episodes"]]


def endpoints(cfg: dict) -> dict:
    return {arm: [f"b{k}_{arm}" for k in range(int(cfg["blocks"]))] for arm in ARMS}


def load_endpoints(dirs: list, cfg: dict, hashes: list) -> dict:
    """``{endpoint: success per case}``; refuses a cell that is not paired with JOINT case for case."""
    out = {}
    for names in endpoints(cfg).values():
        for p in names:
            cells = load_policy(dirs, p)
            if flat(cells, "task_hash") != hashes:
                raise KeyError(f"{p}: cells are not paired with JOINT case for case")
            out[p] = {"success": np.array(flat(cells, "sustained"), dtype=float), "labels": [ta.label(r, LABEL_CFG) for r in flat(cells)]}
    return out


def block_interval(values, threshold: float) -> dict:
    """Mean of the block values with a t interval on ``blocks - 1`` df, and the registered verdict."""
    ts = t_summary([float(v) for v in values])
    low, high = ts["low"], ts["high"]
    verdict = "inconclusive" if low is None else ("supported" if low >= threshold else ("refuted" if high < threshold else "inconclusive"))
    return {"mean": ts["mean"], "ci95": [low, high], "block_values": [float(v) for v in values], "df": len(values) - 1,
            "threshold": float(threshold), "verdict": verdict,
            "includes_zero": bool(low is not None and low <= 0.0 <= high)}


# ---------------------------------------------------------------------------------------------------------------------
#  R-143: turnover in the JOINT-persistent-slow cohort
# ---------------------------------------------------------------------------------------------------------------------


def cohort_mask(joint_labels: list) -> np.ndarray:
    return np.array([lab == COHORT_LABEL for lab in joint_labels], dtype=bool)


def cohort_contrast(success: dict, mask, cfg: dict) -> dict:
    """Per block, the cohort mean of ORIENT minus TIME success."""
    names = endpoints(cfg)
    vals = [float((success[o][mask] - success[t][mask]).mean()) for t, o in zip(names["time"], names["orient"])]
    return block_interval(vals, float(cfg["threshold"]))


def transitions(joint_labels: list, arm_labels: list) -> dict:
    """Label transition counts JOINT -> endpoint, summed over the endpoints given."""
    out = {a: {b: 0 for b in ta.LABELS} for a in ta.LABELS}
    for labs in arm_labels:
        for a, b in zip(joint_labels, labs):
            out[a][b] += 1
    return out


def slow_turnover(cfg: dict, out_dir: str) -> dict:
    dirs = manifest_dirs(cfg)
    joint = load_policy(dirs, ROOT_POLICY)
    hashes, jl = flat(joint, "task_hash"), [ta.label(r, LABEL_CFG) for r in flat(joint)]
    mask = cohort_mask(jl)
    man = [os.path.basename(d) for d, c in zip(dirs, joint) for _ in c["episodes"]]
    with open(os.path.join(out_dir, "cohort.json"), "w", encoding="utf-8") as f:           # before any endpoint is opened
        json.dump({"rule": f"archived frozen-JOINT rotated episode labelled {COHORT_LABEL} (recovery_tail_audit.label, capture_module.LABEL_CFG)",
                   "cases": int(mask.sum()), "of": int(len(mask)),
                   "members": [{"manifest": m, "task_hash": h} for m, h, k in zip(man, hashes, mask) if k]}, f, indent=1)
    if int(mask.sum()) < int(cfg["min_cohort"]):
        raise KeyError(f"cohort of {int(mask.sum())} cases is below the declared minimum {cfg['min_cohort']}")
    ep = load_endpoints(dirs, cfg, hashes)
    success, names = {p: v["success"] for p, v in ep.items()}, endpoints(cfg)
    head = cohort_contrast(success, mask, cfg)
    js = np.array(flat(joint, "sustained"), dtype=float)
    arms = {}
    for arm in ARMS:
        tr = transitions(jl, [ep[p]["labels"] for p in names[arm]])
        n = len(names[arm])
        arms[arm] = {"cohort_success_by_block": [float(success[p][mask].mean()) for p in names[arm]],
                     "outside_cohort_success_by_block": [float(success[p][~mask].mean()) for p in names[arm]],
                     "transitions_mean_per_endpoint": {a: {b: tr[a][b] / n for b in ta.LABELS} for a in ta.LABELS},
                     "left_slow_mean": sum(tr[COHORT_LABEL][b] for b in ta.LABELS if b != COHORT_LABEL) / n,
                     "left_slow_to_success_mean": tr[COHORT_LABEL]["success"] / n,
                     "entered_slow_mean": sum(tr[a][COHORT_LABEL] for a in ta.LABELS if a != COHORT_LABEL) / n,
                     "entered_slow_from": {a: tr[a][COHORT_LABEL] / n for a in ta.LABELS if a != COHORT_LABEL},
                     "slow_count_by_block": [int(sum(lab == COHORT_LABEL for lab in ep[p]["labels"])) for p in names[arm]]}
    outside = block_interval([float((success[o][~mask] - success[t][~mask]).mean()) for t, o in zip(names["time"], names["orient"])], 0.0)
    return {"paired_success_difference": head["mean"], "paired_success_difference_ci95": head["ci95"], "verdict": head["verdict"],
            "primary": head, "cohort_cases": int(mask.sum()), "cases": int(len(mask)), "joint_success": float(js.mean()),
            "joint_labels": {lab: int(sum(x == lab for x in jl)) for lab in ta.LABELS}, "arms": arms,
            "orient_minus_time_outside_cohort": {k: outside[k] for k in ("mean", "ci95", "block_values")},
            "caveat": "the cohort is defined by one noisy JOINT sample, so each arm's raw cohort success overstates rescue; only ORIENT minus TIME inside the cohort is interpreted"}


# ---------------------------------------------------------------------------------------------------------------------
#  R-144: ORIENT minus TIME by reconstructed inclination
# ---------------------------------------------------------------------------------------------------------------------


def geometry(cells: list) -> dict:
    """Reset geometry of every case, from placement vectors under the cells' recorded condition; no outcome is read."""
    vecs = []
    for c in cells:
        v = cases.resolve_placements(EvaluationManifest.load(c["manifest_path"]))
        if len(v) != len(c["episodes"]):
            raise KeyError(f"{c['manifest_path']}: cases and placements do not match")
        vecs.append(cases.scale_placements(v, c.get("condition")))
    g = vr.reconstruct(np.concatenate(vecs))
    return {"rotation": g["rotation"], "inclination": g["inclination"]}


def strata_of(rotation, inclin, strata: int) -> tuple:
    """D-096's rule: equal-count total-rotation strata, each split at its own median inclination (1 = upper half)."""
    s = vr.rank_bins(rotation, strata)
    half = np.zeros(len(s), dtype=int)
    for j in range(strata):
        m = s == j
        half[m] = vr.rank_bins(np.asarray(inclin)[m], 2)
    return s, half


def interaction(d, s, half) -> float:
    """Equal-weight mean over strata of (mean ``d`` in the upper half) minus (mean ``d`` in the lower half)."""
    d = np.asarray(d, dtype=float)
    return float(np.mean([d[(s == j) & (half == 1)].mean() - d[(s == j) & (half == 0)].mean() for j in np.unique(s)]))


def by_quartile(success: dict, names: dict, joint, x) -> dict:
    q = vr.rank_bins(x, 4)
    out = {"joint": [float(joint[q == j].mean()) for j in range(4)]}
    for arm in ARMS:
        out[arm] = [float(np.mean([success[p][q == j].mean() for p in names[arm]])) for j in range(4)]
    pairs = {"orient_minus_time": (names["orient"], names["time"]), "orient_minus_joint": (names["orient"], None), "time_minus_joint": (names["time"], None)}
    for key, (a, b) in pairs.items():
        rows = []
        for j in range(4):
            m = q == j
            vals = [float((success[p][m] - (joint[m] if b is None else success[b[k]][m])).mean()) for k, p in enumerate(a)]
            ts = t_summary(vals)
            rows.append({"mean": ts["mean"], "ci95": [ts["low"], ts["high"]]})
        out[key] = rows
    return out


def inclination_benefit(cfg: dict, out_dir: str) -> dict:
    dirs = manifest_dirs(cfg)
    joint = load_policy(dirs, ROOT_POLICY)
    hashes = flat(joint, "task_hash")
    geo = geometry(joint)                                                                   # placements only
    s, half = strata_of(geo["rotation"], geo["inclination"], int(cfg["rotation_strata"]))
    with open(os.path.join(out_dir, "strata.json"), "w", encoding="utf-8") as f:           # before any outcome is read
        json.dump({"rule": "D-096: equal-count total-rotation strata over the pooled cases, each split at its median inclination; strata weighted equally",
                   "cases": int(len(s)), "strata": [{"stratum": int(j), "cases": int((s == j).sum()), "upper_cases": int(((s == j) & (half == 1)).sum()),
                                                      "rotation_range_rad": [float(geo["rotation"][s == j].min()), float(geo["rotation"][s == j].max())],
                                                      "median_inclination_rad": float(np.median(geo["inclination"][s == j]))} for j in np.unique(s)],
                   "assignment": [{"task_hash": h, "stratum": int(a), "upper": int(b)} for h, a, b in zip(hashes, s, half)]}, f, indent=1)
    js = np.array(flat(joint, "sustained"), dtype=float)
    ep = load_endpoints(dirs, cfg, hashes)
    success, names = {p: v["success"] for p, v in ep.items()}, endpoints(cfg)
    head = block_interval([interaction(success[o] - success[t], s, half) for t, o in zip(names["time"], names["orient"])], float(cfg["threshold"]))
    halves = {}
    for key, m in (("upper", half == 1), ("lower", half == 0)):
        iv = block_interval([float(np.mean([(success[o] - success[t])[(s == j) & m].mean() for j in np.unique(s)])) for t, o in zip(names["time"], names["orient"])], 0.0)
        halves[key] = {k: iv[k] for k in ("mean", "ci95", "block_values")}
    companions = {"orient_minus_joint": block_interval([interaction(success[o] - js, s, half) for o in names["orient"]], 0.0),
                  "time_minus_joint": block_interval([interaction(success[t] - js, s, half) for t in names["time"]], 0.0)}
    return {"paired_success_difference": head["mean"], "paired_success_difference_ci95": head["ci95"], "verdict": head["verdict"],
            "primary": head, "cases": int(len(s)), "orient_minus_time_by_half": halves,
            "interaction_against_joint": {k: {x: v[x] for x in ("mean", "ci95", "block_values")} for k, v in companions.items()},
            "joint_interaction": interaction(js, s, half),
            "by_inclination_quartile": by_quartile(success, names, js, geo["inclination"]),
            "by_rotation_quartile": by_quartile(success, names, js, geo["rotation"]),
            "inclination_quartile_edges_rad": [float(v) for v in np.quantile(geo["inclination"], [0.25, 0.5, 0.75])],
            "caveat": "effect modification in one archive; not a causal claim about inclination and not a promotion test"}


# ---------------------------------------------------------------------------------------------------------------------


def build_manifests(protocol_cfg: dict) -> list[str]:
    return []


def make_controller(name: str, protocol_cfg: dict, out_dir: str | None = None):
    raise SystemExit("the capture archive audits read archives only; they have no controller and run no simulation")


def run(protocol_cfg: dict, config_path: str, out_dir: str) -> dict:
    cfg = protocol_cfg
    study = str(cfg["study"])
    if study not in STUDIES:
        raise SystemExit(f"capture_archive_audit serves {STUDIES}, not {study!r}")
    os.makedirs(out_dir, exist_ok=True)
    summary = {"study": study, "simulation": "none", "source": str(cfg["source_log_dir"]),
               "estimator": "five training-block values, mean and t interval with 4 df"}
    try:
        summary.update(slow_turnover(cfg, out_dir) if study == "capture_slow_turnover" else inclination_benefit(cfg, out_dir))
    except (FileNotFoundError, KeyError) as e:
        summary.update(verdict="inconclusive", missing=str(e))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


__all__ = ["STUDIES", "block_interval", "build_manifests", "cohort_contrast", "cohort_mask", "endpoints", "geometry", "interaction",
           "inclination_benefit", "make_controller", "run", "slow_turnover", "strata_of", "transitions"]

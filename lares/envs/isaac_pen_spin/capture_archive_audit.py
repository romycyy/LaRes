"""R-143, R-144, R-146 and R-147 (archive only): audits of archived rotated-reset cells. No Isaac import, no simulation.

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

``capture_bound_occupancy`` (R-146). Per case and ORIENT endpoint, the fraction of the six synergy activations
``c_k . [1, e1, e2]`` at the module's +/-1 limiter, from frozen coefficients and reconstructed reset features; no outcome
enters the registered measure (steepest minus third inclination quartile, one value per endpoint, t with 4 df). The
final action clamp and delivered authority are not in the archive and are not measured.

``steep_ppo_feasibility`` (R-147). On R-137's rotation-only cells, archived PPO minus frozen JOINT sustained success in
the cases whose reconstructed inclination exceeds D-099's upper quartile edge; the cohort is written to ``cohort.json``
from placement vectors alone. Case-level paired t interval (primary), manifest means (sensitivity).

    python scripts/run_shadowhand_spin_stages.py --study capture_slow_turnover
    python scripts/run_shadowhand_spin_stages.py --study capture_inclination_benefit
    python scripts/run_shadowhand_spin_stages.py --study capture_bound_occupancy
    python scripts/run_shadowhand_spin_stages.py --study steep_ppo_feasibility
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from lares.envs.isaac_pen_spin import cases
from lares.envs.isaac_pen_spin import recovery_tail_audit as ta
from lares.envs.isaac_pen_spin import visual_report as vr
from lares.envs.isaac_pen_spin import capture_module as cm
from lares.envs.isaac_pen_spin.capture_module import LABEL_CFG
from lares.eval.manifest import EvaluationManifest
from lares.eval.stats import t_summary

STUDIES = ("capture_slow_turnover", "capture_inclination_benefit", "capture_bound_occupancy", "steep_ppo_feasibility")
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
    return {"rotation": g["rotation"], "inclination": g["inclination"], "axis": g["axis"]}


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
#  R-146: the ORIENT module's own limiter by inclination (frozen coefficients and reconstructed features only)
# ---------------------------------------------------------------------------------------------------------------------


def activations(x, e) -> np.ndarray:
    """``(cases, 6)`` unclipped ORIENT synergy activations ``c_k . [1, e1, e2]`` for one endpoint."""
    phi = cm.features("orient", e, np.zeros(len(e)))
    return (cm.coefficients(x)[None, :, :] * phi[:, None, :]).sum(axis=-1)


def occupancy(act) -> np.ndarray:
    """Per case, the fraction of the six activations at the +/-1 limiter."""
    return (np.abs(np.asarray(act)) >= 1.0).mean(axis=1)


def bound_occupancy(cfg: dict, out_dir: str) -> dict:
    dirs = manifest_dirs(cfg)
    joint = load_policy(dirs, ROOT_POLICY)                                                  # manifests and condition only
    geo = geometry(joint)
    e = cm.reset_features(geo["axis"])
    raw = np.abs(geo["axis"][:, 1:3]) / cm.E_SCALE
    q = vr.rank_bins(geo["inclination"], 4)
    ends = cm.finalists(str(cfg["source_log_dir"]))
    names = endpoints(cfg)["orient"]
    per, contrast = {}, []
    for p in names:
        entry = ends.get(p)
        if entry is None or cm.x_record(entry["x"], entry["arm"], entry["amplitude"])["sha256"] != entry["sha256"]:
            raise KeyError(f"{p}: missing or does not match its hash")
        act = activations(entry["x"], e)
        occ = occupancy(act)
        by_q = [float(occ[q == j].mean()) for j in range(4)]
        contrast.append(by_q[3] - by_q[2])
        per[p] = {"occupancy_by_inclination_quartile": by_q, "mean_abs_activation_by_quartile": [float(np.abs(act[q == j]).mean()) for j in range(4)],
                  "occupancy_by_synergy_steepest": {n: float((np.abs(act[q == 3][:, k]) >= 1.0).mean()) for k, (n, _) in enumerate(cm.SYNERGIES)},
                  "cases_with_any_limited_by_quartile": [float((occ[q == j] > 0).mean()) for j in range(4)],
                  "fixed_cases": [{"quartile": int(j + 1), "inclination_rad": float(geo["inclination"][i]), "e": [float(v) for v in e[i]],
                                   "activations_unclipped": [float(v) for v in act[i]]} for j in (2, 3) for i in np.flatnonzero(q == j)[:3]]}
    head = block_interval(contrast, float(cfg["threshold"]))
    summary = {"gate_statistics": head["mean"], "gate_statistics_ci95": head["ci95"], "verdict": head["verdict"], "primary": head,
               "cases": int(len(q)), "endpoints": per,
               "feature_clipped_fraction_by_quartile": [float((raw[q == j] > 1.0).any(axis=1).mean()) for j in range(4)],
               "inclination_quartile_edges_rad": [float(v) for v in np.quantile(geo["inclination"], [0.25, 0.5, 0.75])],
               "mean_occupancy_by_quartile": [float(np.mean([per[p]["occupancy_by_inclination_quartile"][j] for p in names])) for j in range(4)],
               "unmeasured": "truncation at the final action clamp and delivered capture authority: the cells' .extra.npz is the inner recovery "
                             "module's telemetry and JOINT's per-step action is not archived",
               "note": "deterministic arithmetic on frozen coefficients; the interval is over five endpoints, not over cases or steps"}
    hashes = flat(joint, "task_hash")                                                       # descriptive only, after the registered measure
    ep = load_endpoints(dirs, cfg, hashes)
    steep = q == 3
    desc = {}
    for p in names:
        lim = occupancy(activations(ends[p]["x"], e)) > 0
        desc[p] = {"steepest_cases_limited": int((steep & lim).sum()), "steepest_cases_unlimited": int((steep & ~lim).sum()),
                   "success_limited": float(ep[p]["success"][steep & lim].mean()) if (steep & lim).any() else None,
                   "success_unlimited": float(ep[p]["success"][steep & ~lim].mean()) if (steep & ~lim).any() else None}
    summary["descriptive_success_in_steepest_quartile"] = desc
    return summary


# ---------------------------------------------------------------------------------------------------------------------
#  R-147: archived PPO against frozen JOINT on the steepest rotated cases (R-137)
# ---------------------------------------------------------------------------------------------------------------------


def paired_interval(d, groups) -> dict:
    """Case-level paired t interval and the interval over group (manifest) means."""
    d, g = np.asarray(d, dtype=float), np.asarray(groups)
    ts, cl = t_summary(d), t_summary([float(d[g == k].mean()) for k in sorted(set(groups)) if (g == k).any()])
    return {"mean": ts["mean"], "ci95": [ts["low"], ts["high"]], "cases": int(len(d)),
            "manifest_clustered_ci95": [cl["low"], cl["high"]], "manifests": int(cl["n"])}


def steep_ppo(cfg: dict, out_dir: str) -> dict:
    pattern = str(cfg["cells"])
    load = lambda policy: [read_cell(c) for c in sorted(glob.glob(pattern.format(policy=policy)))]      # noqa: E731
    joint = load(ROOT_POLICY)
    if len(joint) != int(cfg["manifests"]):
        raise KeyError(f"expected {cfg['manifests']} archived JOINT cells, found {len(joint)}")
    geo = geometry(joint)                                                                   # placements only
    hashes = flat(joint, "task_hash")
    man = [os.path.basename(c["manifest_path"]) for c in joint for _ in c["episodes"]]
    cut = float(cfg["inclination_cutoff_rad"])
    mask = geo["inclination"] > cut
    with open(os.path.join(out_dir, "cohort.json"), "w", encoding="utf-8") as f:           # before any outcome is read
        json.dump({"rule": f"R-137 rotation-only cases with reconstructed long-axis inclination above {cut} rad (D-099's upper quartile edge)",
                   "cases": int(mask.sum()), "of": int(len(mask)), "by_manifest": {m: int(sum(k for mm, k in zip(man, mask) if mm == m)) for m in sorted(set(man))},
                   "members": [{"manifest": m, "task_hash": h, "inclination_rad": float(i)} for m, h, i, k in zip(man, hashes, geo["inclination"], mask) if k]}, f, indent=1)
    if int(mask.sum()) < int(cfg["min_cohort"]):
        raise KeyError(f"cohort of {int(mask.sum())} cases is below the declared minimum {cfg['min_cohort']}")
    ppo = load("ppo")
    if flat(ppo, "task_hash") != hashes:
        raise KeyError("PPO and JOINT cells are not paired case for case")
    val = lambda cells, key: np.array([float(r[key]) if r[key] is not None else np.nan for r in flat(cells)])     # noqa: E731
    sj, sp = val(joint, "sustained"), val(ppo, "sustained")
    head = paired_interval((sp - sj)[mask], [m for m, k in zip(man, mask) if k])
    thr = float(cfg["threshold"])
    low, high = head["ci95"]
    verdict = "supported" if low >= thr else ("refuted" if high < thr else "inconclusive")
    q = vr.rank_bins(geo["inclination"], 4)
    desc = {}
    for name, cells, s in (("ppo", ppo, sp), ("joint", joint, sj)):
        length, hits = val(cells, "length"), val(cells, "hit_steps")
        desc[name] = {"cohort_success": float(s[mask].mean()), "success_by_inclination_quartile": [float(s[q == j].mean()) for j in range(4)],
                      "cohort_retained_60_steps": float((length[mask] >= 60).mean()), "cohort_completed": float(val(cells, "completed")[mask].mean()),
                      "cohort_hit_fraction": float((hits[mask] / np.maximum(1.0, length[mask])).mean()),
                      "cohort_mean_abs_spin": float(np.nanmean(val(cells, "mean_abs_spin")[mask])), "success_all": float(s.mean())}
    return {"paired_success_difference": head["mean"], "paired_success_difference_ci95": head["ci95"], "verdict": verdict, "threshold": thr,
            "primary": head, "cohort_cases": int(mask.sum()), "cases": int(len(mask)), "cutoff_rad": cut,
            "includes_zero": bool(low <= 0.0 <= high), "policies": desc,
            "quartile_edges_rad_this_archive": [float(v) for v in np.quantile(geo["inclination"], [0.25, 0.5, 0.75])],
            "pairs": {"both": int(((sp == 1) & (sj == 1) & mask).sum()), "ppo_only": int(((sp == 1) & (sj == 0) & mask).sum()),
                      "joint_only": int(((sp == 0) & (sj == 1) & mask).sum()), "neither": int(((sp == 0) & (sj == 0) & mask).sum())},
            "caveat": "PPO succeeding where JOINT fails does not show that a PPO prefix hands off to frozen JOINT (D-045: expert takeover broke the learner's grasp)"}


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
    summary = {"study": study, "simulation": "none", "source": str(cfg["source_log_dir"])}
    try:
        summary.update({"capture_slow_turnover": slow_turnover, "capture_inclination_benefit": inclination_benefit,
                        "capture_bound_occupancy": bound_occupancy, "steep_ppo_feasibility": steep_ppo}[study](cfg, out_dir))
    except (FileNotFoundError, KeyError) as e:
        summary.update(verdict="inconclusive", missing=str(e))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


__all__ = ["STUDIES", "activations", "block_interval", "bound_occupancy", "occupancy", "paired_interval", "steep_ppo", "build_manifests", "cohort_contrast", "cohort_mask", "endpoints", "geometry", "interaction",
           "inclination_benefit", "make_controller", "run", "slow_turnover", "strata_of", "transitions"]

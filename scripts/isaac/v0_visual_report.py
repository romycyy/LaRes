"""R-141 (V0 of ``docs/NEXT_RESEARCH_DIRECTION_V3.md``): the replay-verified visual report. No training, no new case.

A thin driver (no Isaac app of its own; run it under Isaac's environment so its children use Isaac's Python)::

    source ~/IsaacLab/source_env.sh && python -u scripts/isaac/v0_visual_report.py --out-dir logs/pen_spin/r141_v0_visual_report

Order, each step resumable and each batch its own fresh process:

1. verify the R-137 archive (cells, manifest paths, hashes, case order);
2. reconstruct every archived case's reset geometry and freeze the case selection (``selection.json``);
3. per configuration, two unrendered references (``--study v0_visual_report`` cells with observations and telemetry);
4. freeze the A/A-derived tolerance table (``tolerances.json``);
5. per configuration, one rendered rollout (``record_pen_spin_gif.py --cell``, numpy 1.26 overlay);
6. compare rendered with reference, verify the reconstruction against the simulator's step-zero quaternions, run the
   registered re-bin once (only if that verification passes);
7. write ``plots/``, ``cases.json``, ``replay_agreement.json``, ``summary.json`` and ``report.html``.

The unrendered reference is the scored outcome everywhere; a rendered rollout that differs is shown, labelled drift.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from lares.envs.isaac_pen_spin import cases  # noqa: E402
from lares.envs.isaac_pen_spin import visual_report as vr  # noqa: E402
from lares.envs.isaac_pen_spin.protocols import freeze_json, load_cell  # noqa: E402
from lares.utils.cli import load_yaml, self_argv  # noqa: E402
from lares.utils.hashing import sha256_file  # noqa: E402

CONFIG = os.path.join("config", "shadowhand_spin_stages.yaml")
RETRIES = 2
LABELS = {"d058": "D-058 saved incumbent", "d072": "D-072 reference", "r106": "R-106 residual", "r118": "R-118 continued module",
          "joint": "R-121 JOINT", "transplant": "R-126 transplant", "ppo": "PPO expert"}
COND_LABELS = {"nominal": "nominal resets", "tilt_only": "rotation-only x1.5", "position_only": "position-and-joints-only x1.5",
               "full": "both x1.5"}
ROLE_LABELS = {"gallery": "result-independent (lowest case hash)", "success": "JOINT success", "early_drop": "JOINT early drop (by step 60)",
               "persistent_slow": "JOINT persistently slow", "joint_fail_ppo_success": "JOINT failure that PPO solves"}


class _Labels(dict):
    def __missing__(self, key):                              # R-142 endpoints: cap_b3_orient -> "capture ORIENT (block 3)"
        if key.startswith(vr.CAPTURE_PREFIX):
            block, arm = key[len(vr.CAPTURE_PREFIX):].split("_")
            return f"JOINT + capture {arm.upper()} (block {block[1:]})"
        return key


LABELS = _Labels(LABELS)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def tag(cell: str) -> str:
    return cell.replace("@", "_at_")


# ---------------------------------------------------------------------------------------------------------------------
#  Archive, geometry, selection
# ---------------------------------------------------------------------------------------------------------------------


def verify_archive(archive: str, seeds: list) -> dict:
    """Every R-137 cell is present and ran on the manifest file that is on disk now, in its order."""
    from lares.eval.manifest import EvaluationManifest

    out, problems = {}, []
    conds = vr.conditions()
    for s in seeds:
        mpath = cases.require_frozen(vr.manifest_for(s))
        order = [c.task_hash for c in EvaluationManifest.load(mpath).episodes]
        sha = sha256_file(mpath)
        for c in ("joint", "ppo", "d072"):
            for k in conds:
                cell = os.path.join(archive, "cells", f"s{s}", f"{c}@{k}_cell.json")
                if not os.path.exists(cell) or not os.path.exists(cell.replace(".json", ".npz")):
                    problems.append(f"missing {cell}")
                    continue
                saved = _load(cell)
                if saved["manifest_path"] != mpath or saved["manifest_sha256"] != sha:
                    problems.append(f"{cell}: manifest path or hash differs")
                if [r["task_hash"] for r in saved["episodes"]] != order:
                    problems.append(f"{cell}: case order differs from the manifest")
                if saved.get("condition") != conds[k]:
                    problems.append(f"{cell}: condition differs")
        out[str(s)] = {"manifest": mpath, "sha256": sha, "cases": len(order)}
    return {"manifests": out, "problems": problems, "passes": not problems, "cells_checked": len(seeds) * 3 * len(conds)}


def archived(archive: str, seed, cell: str):
    path = os.path.join(archive, "cells", f"s{seed}", f"{cell}_cell.json")
    return load_cell(path) if os.path.exists(path) else None


def archive_geometry(archive: str, seeds: list) -> dict:
    """Per archived rotation-only case: reconstructed geometry, JOINT and PPO outcomes, categories."""
    rows = []
    for s in seeds:
        rec = vr.reconstruct(vr.scaled_vectors(s, vr.ROTATION_ONLY))
        jt, jr = archived(archive, s, f"joint@{vr.ROTATION_ONLY}")
        _, pr = archived(archive, s, f"ppo@{vr.ROTATION_ONLY}")
        for i, r in enumerate(jr):
            L = int(r["length"])
            tail = int(np.asarray(jt["pred"])[max(0, L - vr.SLOW_TAIL_STEPS):L, i].sum())
            rows.append({"seed": int(s), "index": i, "task_hash": r["task_hash"], "case_id": r["case_id"],
                         "joint_sustained": bool(r["sustained"]), "joint_completed": bool(r["completed"]), "joint_length": L,
                         "ppo_sustained": bool(pr[i]["sustained"]), "categories": vr.category(r, tail, pr[i]),
                         "a": float(rec["a"][i]), "b": float(rec["b"][i]), "inclination": float(rec["inclination"][i]),
                         "rotation": float(rec["rotation"][i]), "axis": [float(v) for v in rec["axis"][i]]})
    upper = vr.rank_bins([r["inclination"] for r in rows], 2) == 1
    for r, u in zip(rows, upper):
        r["upper_inclination_half"] = bool(u)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------------------------
#  Children
# ---------------------------------------------------------------------------------------------------------------------


def run_reference(seed, cell: str, out: str, clock: dict) -> None:
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = self_argv(CONFIG, script=os.path.join(ROOT, "scripts", "run_shadowhand_spin_stages.py")) + [
        "--study", vr.STUDY, "--cell-manifest", vr.manifest_for(seed), "--controller", cell, "--cell-out", out, "--record-obs"]
    for attempt in range(1 + RETRIES):
        with open(out.replace(".json", ".log"), "w", encoding="utf-8") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
        clock["batches"] += 1
        if os.path.exists(out):
            return
        clock["reruns"].append({"cell": out, "attempt": attempt + 1, "exit": code})
    raise SystemExit(f"reference {out} failed {1 + RETRIES} times; see its .log")


def run_render(seed, cell: str, indices: list, video_dir: str, render_cell: str, overlay: str, clock: dict) -> str:
    summary = os.path.join(video_dir, f"{tag(cell)}_summary.json")
    if os.path.exists(summary) and os.path.exists(render_cell):
        return summary
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(os.path.dirname(render_cell), exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "isaac", "record_pen_spin_gif.py"), "--cell", cell,
           "--manifest", vr.manifest_for(seed), "--env-index", *[str(i) for i in indices], "--out-dir", video_dir, "--mp4",
           "--save-cell", render_cell]
    env = dict(os.environ)
    env["PYTHONPATH"] = overlay + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for attempt in range(1 + RETRIES):
        with open(os.path.join(video_dir, f"{tag(cell)}.log"), "w", encoding="utf-8") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=3600, env=env).returncode
        clock["batches"] += 1
        if os.path.exists(summary) and os.path.exists(render_cell):   # the recorder can exit 0 after a failure: trust files only
            return summary
        clock["reruns"].append({"cell": render_cell, "attempt": attempt + 1, "exit": code})
    raise SystemExit(f"rendering {cell} on s{seed} failed {1 + RETRIES} times; see {video_dir}/{tag(cell)}.log")


# ---------------------------------------------------------------------------------------------------------------------
#  Plots
# ---------------------------------------------------------------------------------------------------------------------


def trigger_step(extra: dict, i: int, length: int):
    """The recorded step of the re-capture decision inside the case's own episode (steps after it ended belong to the
    auto-reset episode and are not counted)."""
    trig = extra.get("telemetry_triggered")
    if trig is None or not trig[:int(length), i].any():
        return None
    return int(np.argmax(trig[:int(length), i]))


def case_plot(path: str, title: str, trace: dict, extra: dict, i: int, spec) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = int(trace["length"][i])
    t = np.arange(L)
    quat = np.asarray(trace["obs"])[i, :L, cases.obs_slices()["obj_rot"]]
    incl = np.degrees(vr.inclination(vr.long_axis(quat)))
    trig = trigger_step(extra, i, L)
    has_module = "telemetry_blend_beta" in extra
    fig, axes = plt.subplots(5, 2, figsize=(13, 11), sharex="col")
    for col, hi in enumerate((min(120, L), L)):
        sl = slice(0, hi)
        ax = axes[0, col]
        ax.plot(t[sl], np.asarray(trace["spin_rate"])[sl, i], color="#1f77b4")
        for y in (spec.success_spin_rate, -spec.success_spin_rate):
            ax.axhline(y, color="grey", ls="--", lw=0.8)
        ax.set_ylabel("axial rate (rad/s)")
        ax.set_title(("first 120 steps" if col == 0 else "full episode") + f" (length {L})")
        ax = axes[1, col]
        ax.plot(t[sl], np.asarray(trace["center_dist"])[sl, i], color="#2ca02c")
        ax.axhline(spec.success_center_tolerance, color="grey", ls="--", lw=0.8)
        ax.set_ylabel("centre distance (m)")
        ax = axes[2, col]
        ax.plot(t[sl], incl[sl], color="#ff7f0e")
        ax.set_ylabel("axis inclination (deg)\nmeasured quaternion")
        ax = axes[3, col]
        if has_module:
            ax.plot(t[sl], extra["telemetry_blend_beta"][sl, i], color="#d62728", label="re-capture blend beta")
            ax.plot(t[sl], extra["telemetry_stroke_multiplier"][sl, i] - 1.0, color="#9467bd", label="stroke multiplier - 1 (boost)")
            ax.legend(loc="upper right", fontsize=7)
        else:
            ax.text(0.5, 0.5, "no re-capture module in this controller", transform=ax.transAxes, ha="center", va="center", color="grey")
        ax.set_ylabel("module state\n(capture envelope: n/a)")
        ax = axes[4, col]
        ax.plot(t[sl], extra["telemetry_pre_clamp_saturation"][sl, i], color="#7f7f7f", label="fraction of action comps outside [-1, 1] pre-clamp")
        if "telemetry_capture_correction_norm" in extra:
            ax.plot(t[sl], extra["telemetry_capture_commanded_norm"][sl, i], color="#17becf", ls="--", label="|capture correction| commanded")
            ax.plot(t[sl], extra["telemetry_capture_correction_norm"][sl, i], color="#17becf", label="|capture correction| executed")
        if has_module:
            ax.plot(t[sl], extra["telemetry_sent_minus_root_norm"][sl, i], color="#8c564b", label="|sent - root action|")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_ylabel("action diagnostics")
        ax.set_xlabel("control step (60 Hz)")
        for r in range(5):
            axes[r, col].grid(alpha=0.25)
            if trig is not None and trig < hi:
                axes[r, col].axvline(trig, color="#d62728", ls=":", lw=1.0)
            pred = np.asarray(trace["pred"])[sl, i]
            axes[r, col].fill_between(t[sl], *axes[r, col].get_ylim(), where=pred, color="#2ca02c", alpha=0.06, step="mid")
    fig.suptitle(title + ("" if trig is None else f"   re-capture triggered at step {trig} (recorded)"), fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def summary_plots(out_dir: str, table: dict, rb: dict | None, descr: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    conds = list(COND_LABELS)
    for j, c in enumerate(("joint", "ppo", "d072")):
        ax.bar(np.arange(len(conds)) + 0.26 * (j - 1), [table[c][k]["success"] for k in conds], 0.26, label=LABELS[c])
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels([COND_LABELS[k] for k in conds], fontsize=8)
    ax.set_ylabel("sustained success (archived R-137, 512 cases)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    files["success_by_condition"] = "plots/success_by_condition.png"
    fig.savefig(os.path.join(out_dir, files["success_by_condition"]), dpi=90)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for name, lab in (("inclination", "physical axis inclination |b|"), ("rotation", "total quaternion rotation"), ("abs_a", "|a| (turn about the nominal axis)")):
        ax.plot(range(1, 5), descr["success_by_quartile"][name], marker="o", label=lab)
    ax.set_xticks(range(1, 5))
    ax.set_xlabel("quartile (low to high)")
    ax.set_ylabel("JOINT success, rotation-only x1.5")
    ax.set_title("descriptive, archived cases (reconstructed geometry)", fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    if rb:
        x = np.arange(len(rb["strata"]))
        ax.bar(x - 0.18, [s["lower_success"] for s in rb["strata"]], 0.36, label="lower inclination half")
        ax.bar(x + 0.18, [s["upper_success"] for s in rb["strata"]], 0.36, label="upper inclination half")
        ax.set_xticks(x)
        ax.set_xticklabels([f"rotation stratum {s['stratum'] + 1}" for s in rb["strata"]], fontsize=8)
        ax.set_title(f"registered re-bin: {rb['difference']:+.3f} [{rb['ci95'][0]:+.3f}, {rb['ci95'][1]:+.3f}] ({rb['verdict']})", fontsize=9)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "re-bin not run: geometry verification failed", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    files["geometry"] = "plots/geometry.png"
    fig.savefig(os.path.join(out_dir, files["geometry"]), dpi=90)
    plt.close(fig)
    return files


# ---------------------------------------------------------------------------------------------------------------------
#  HTML
# ---------------------------------------------------------------------------------------------------------------------

CSS = """
:root{--bg:#fbfbf9;--fg:#1c1d1f;--mut:#5d6470;--card:#fff;--line:#dcdfe4;--ok:#157a3c;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15171a;--fg:#e8e9eb;--mut:#a0a7b3;--card:#1d2024;--line:#33383f;--ok:#5fd08a;--bad:#ff8a80;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;padding:0 16px 60px}
main{max-width:1180px;margin:0 auto}h1{font-size:26px;margin:28px 0 6px}h2{font-size:20px;margin:36px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:16px;margin:22px 0 6px}p,li{max-width:900px}.mut{color:var(--mut)}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}.card video,.card img{width:100%;border-radius:4px;display:block}
.cap{font-size:13px;margin-top:6px}.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;font-size:13px;margin:8px 0;display:block;overflow-x:auto}td,th{border:1px solid var(--line);padding:4px 8px;text-align:right}th{background:var(--card)}
td:first-child,th:first-child{text-align:left}button{font:inherit;padding:4px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
.plot{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}code{font-size:13px}details{margin:6px 0}
.box{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--warn);border-radius:6px;padding:8px 12px;margin:10px 0;max-width:900px}
"""
JS = """
function playRow(id,rate){document.querySelectorAll('#'+id+' video').forEach(v=>{v.currentTime=0;v.playbackRate=rate||1;v.play();});}
"""


def outcome_text(row: dict) -> str:
    if row["sustained"]:
        return '<span class="ok">sustained success</span>'
    if not row["completed"]:
        return f'<span class="bad">dropped at step {row["length"]}</span>'
    return '<span class="warn">failed: not sustained</span>'


def video_card(entry: dict, clip: str = "full") -> str:
    f = entry["files"]
    drift = '<div class="cap bad">RENDER DRIFT: this rendered rollout\'s outcome differs from the scored unrendered reference</div>' if entry["drift"] else ""
    trig = "" if entry["trigger_step"] is None else f' &middot; re-capture at step {entry["trigger_step"]}'
    return (f'<div class="card"><video controls loop muted playsinline preload="metadata" src="{html.escape(f[clip])}"></video>'
            f'<div class="cap"><b>{html.escape(LABELS[entry["controller"]])}</b> &middot; {html.escape(COND_LABELS[entry["condition"]])}<br>'
            f'reference (scored): {outcome_text(entry["reference"])}{trig}<br>'
            f'<span class="mut">case {html.escape(entry["case_id"])} &middot; s{entry["seed"]} slot {entry["index"]} &middot; '
            f'<a href="{html.escape(entry["plot"])}">telemetry plot</a> &middot; <a href="{html.escape(f["preview"])}">GIF</a></span></div>{drift}</div>')


def row_block(rid: str, title: str, note: str, entries: list, clip: str = "full") -> str:
    if not entries:
        return f"<h3>{html.escape(title)}</h3><p class='mut'>No video: {html.escape(note)}</p>"
    return (f'<h3>{html.escape(title)}</h3><p class="mut">{note}</p><p><button onclick="playRow(\'{rid}\',1)">Play row together</button> '
            f'<button onclick="playRow(\'{rid}\',0.25)">Play row at 0.25x</button></p><div class="grid" id="{rid}">'
            + "".join(video_card(e, clip) for e in entries) + "</div>")


def write_report(out_dir: str, S: dict, entries: list) -> None:
    def pick(role=None, controllers=None, condition=None, seed=None, index=None):
        out = [e for e in entries if (role is None or role in e["roles"]) and (condition is None or e["condition"] == condition)
               and (controllers is None or e["controller"] in controllers) and (seed is None or e["seed"] == seed) and (index is None or e["index"] == index)]
        order = {c: k for k, c in enumerate(controllers or vr.CONSTRUCTION + ("transplant",))}
        return sorted(out, key=lambda e: (order.get(e["controller"], 99), list(COND_LABELS).index(e["condition"])))

    sel, geo, rb, ag = S["selection"], S["geometry_verification"], S.get("rebin"), S["replay_agreement"]
    gallery = [p for p in sel["picks"] if p["role"] == "gallery"]
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Pen-Roll Visual Baseline</title><style>{CSS}</style><script>{JS}</script></head><body><main>"]
    h.append("<h1>Pen rolling: what the frozen controllers do, nominal and rotated resets</h1>"
             f"<p class='mut'>R-141 (V0 of research direction V3) &middot; generated {S['generated_at']} &middot; exact replays of the four R-137 "
             "manifests (128 cases each, original order, batch and slots) &middot; no training, no new case &middot; videos are illustrations, never success estimates.</p>")
    h.append("<h2>What this shows</h2><ul>")
    for line in S["plain_language"]:
        h.append(f"<li>{line}</li>")
    h.append("</ul>")
    h.append(f"<img class='plot' src='{S['plots']['success_by_condition']}' alt='success by reset condition'>"
             "<p class='mut'>Archived R-137 success rates (512 cases per bar). These are the scored numbers; nothing in this report re-estimates them.</p>")
    h.append("<div class='box'><b>How to read the videos.</b> The pen is an axisymmetric capsule, so it can roll fast while looking still. The dial is the "
             "<i>integrated angular velocity</i> about the pen's own axis, not visual tracking. The two small panels (bottom right) show the measured long axis "
             "(orange) over the nominal axis (grey), from above and from the side, from the recorded quaternion. Success needs centre distance &lt; 0.08 m and "
             "|axial rate| &gt; 4 rad/s on every one of the final 60 recorded steps, with no drop.</div>")

    h.append("<h2>1. Construction: six controllers on the same nominal case</h2>")
    for k, g in enumerate(gallery):
        h.append(row_block(f"con{k}", f"Result-independent case {k + 1} (s{g['seed']} slot {g['index']})",
                           "Chosen by case hash alone. Same camera and speed. This illustrates the construction; it is not algorithm-level evidence.",
                           pick(controllers=vr.CONSTRUCTION, condition="nominal", seed=g["seed"], index=g["index"])))
    h.append("<h2>2. Paired resets: the same placement, three reset conditions (JOINT)</h2>")
    for k, g in enumerate(gallery):
        h.append(row_block(f"pair{k}", f"Result-independent case {k + 1}", "Nominal, rotation draws x1.5, and position-and-joint draws x1.5 of the same base placement.",
                           pick(controllers=("joint",), seed=g["seed"], index=g["index"])))
    h.append("<h2>3. Rotated resets: JOINT, transplant and PPO on the same cases</h2>"
             "<p class='mut'>Category cases are selected on archived JOINT outcomes (lowest case hash in the category, upper half of initial inclination): "
             "<b>illustrative only</b>. The first rows are result-independent.</p>")
    for k, g in enumerate(gallery):
        h.append(row_block(f"rot{k}", f"Result-independent case {k + 1}, rotation-only x1.5", "",
                           pick(controllers=vr.FAILURE_CONTROLLERS, condition="tilt_only", seed=g["seed"], index=g["index"])))
    for p in sel["picks"]:
        if p["role"] != "gallery":
            h.append(row_block("cat_" + p["role"], f"{ROLE_LABELS[p['role']]} (illustrative; s{p['seed']} slot {p['index']})", "",
                               pick(controllers=vr.FAILURE_CONTROLLERS, condition="tilt_only", seed=p["seed"], index=p["index"])))
    for cat in sel["missing_categories"]:
        h.append(f"<h3>{html.escape(ROLE_LABELS[cat])}</h3><p class='warn'>No archived case falls in this category in the upper inclination half: no video.</p>")
    h.append("<h2>4. First second: capture, normal speed and 0.25x</h2><p class='mut'>Close-up (central 60% of the frame). The full six-second episode is in the sections above.</p>")
    firsts = [e for e in entries if e["condition"] == "tilt_only" and e["controller"] in vr.FAILURE_CONTROLLERS]
    firsts = sorted(firsts, key=lambda e: (e["seed"], e["index"], vr.FAILURE_CONTROLLERS.index(e["controller"])))
    h.append(row_block("first", "Normal speed", "", firsts, "first_second"))
    h.append(row_block("slow", "Slow motion, 0.25x (labelled in the frame)", "", firsts, "first_second_slow"))

    h.append("<h2>5. Synchronized telemetry</h2><p class='mut'>From the unrendered reference of each displayed case: axial rate, centre distance, measured axis "
             "inclination, re-capture blend and stroke boost (recorded directly from the controller; JOINT has no capture envelope, so that is not applicable), "
             "sent-minus-root action and pre-clamp saturation. Green shading: the step predicate holds. Dotted red line: recorded re-capture trigger.</p>")
    for e in sorted(entries, key=lambda e: (e["seed"], e["index"], e["condition"], e["controller"])):
        h.append(f"<details><summary>{html.escape(LABELS[e['controller']])} &middot; {html.escape(COND_LABELS[e['condition']])} &middot; s{e['seed']} slot {e['index']} "
                 f"&middot; {outcome_text(e['reference'])}</summary><img class='plot' loading='lazy' src='{html.escape(e['plot'])}' alt='telemetry'></details>")

    h.append("<h2>6. Reset rotation is not axis inclination</h2>")
    h.append("<p>The reset writes the pen orientation <code>Rx(a) Ry(b)</code> (a, b = 0.25&pi; &times; the two scaled rotation draws) onto a pen whose long axis is local x. "
             "The long axis is therefore <code>(cos b, sin a sin b, -cos a sin b)</code>: its <b>inclination</b> from the nominal axis is exactly <code>|b|</code>. "
             "The draw <code>a</code> only turns the tilted axis about the nominal one; with <code>b = 0</code> it is a pure roll about the pen's own axis, which an "
             "axisymmetric capsule cannot show. R-135 / R-137 called <code>2 acos|cos(a/2) cos(b/2)|</code> &ldquo;tilt&rdquo;: that is the total quaternion rotation, "
             "which is nonzero for <code>b = 0, a &ne; 0</code> although the axis has not moved.</p>")
    v = geo["max_error"]
    h.append(f"<p>Verification against the simulator's own step-zero quaternion in every replayed reference batch ({geo['batches']} batches, {geo['cases']} cases): "
             f"largest quaternion error {v['quaternion_rad']:.2e} rad, axis error {v['axis_rad']:.2e} rad, inclination error {v['inclination_rad']:.2e} rad "
             f"(tolerance {vr.GEOMETRY_TOL:g} rad): <span class='{'ok' if geo['passes'] else 'bad'}'>{'passes' if geo['passes'] else 'FAILS'}</span>. "
             "Initial-axis values for all 512 archived cases are <b>analytic reconstructions</b>, not archived measurements (R-137's cells stored no observations).</p>")
    h.append(f"<img class='plot' src='{S['plots']['geometry']}' alt='geometry'>")
    if rb:
        h.append(f"<p><b>Registered re-bin (run once).</b> Archived JOINT, rotation-only x1.5, 512 cases; three equal-count total-rotation strata; upper minus lower "
                 f"inclination half within each, equally weighted: <b>{rb['difference']:+.3f} [{rb['ci95'][0]:+.3f}, {rb['ci95'][1]:+.3f}]</b> against a predicted "
                 f"decrease of at least 0.10: <b>{rb['verdict']}</b>. Descriptive, not causal: within a rotation stratum, more inclination means less of the other draw.</p>")
        h.append("<table><tr><th>rotation stratum</th><th>cases</th><th>lower-half success</th><th>upper-half success</th><th>difference</th></tr>"
                 + "".join(f"<tr><td>{s['stratum'] + 1} ({np.degrees(s['rotation_range'][0]):.0f}-{np.degrees(s['rotation_range'][1]):.0f}&deg;)</td><td>{s['cases']}</td>"
                           f"<td>{s['lower_success']:.3f}</td><td>{s['upper_success']:.3f}</td><td>{s['difference']:+.3f}</td></tr>" for s in rb["strata"]) + "</table>")
    d = S["descriptive"]
    h.append("<table><tr><th>JOINT success by quartile (low to high)</th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>"
             + "".join(f"<tr><td>{lab}</td>" + "".join(f"<td>{x:.3f}</td>" for x in d["success_by_quartile"][k]) + "</tr>"
                       for k, lab in (("inclination", "physical inclination |b|"), ("abs_a", "|a| (turn about nominal axis)"), ("rotation", "total quaternion rotation"))) + "</table>")
    h.append(f"<h3>Decision for V1: which orientation features capture reads</h3><div class='box'>{S['feature_decision']}</div>")

    h.append("<h2>7. Replay agreement</h2>")
    h.append("<p class='mut'>Rule frozen before any A/A run: identity and array shapes exact; outcome and episode length exact; continuous traces within the "
             f"configuration's own A/A maximum plus {vr.SPIN_MARGIN:g} rad/s (spin) and {vr.CENTRE_MARGIN:g} m (centre). Nothing is truncated. "
             "The unrendered reference A is the scored result.</p>")
    h.append("<table><tr><th>configuration</th><th>A/A outcome mismatches</th><th>A/A max |spin|</th><th>rendered: outcome mismatches</th><th>length mismatches</th>"
             "<th>max |spin| diff</th><th>max |centre| diff</th><th>rendered vs reference</th><th>reference vs R-137 archive</th></tr>")
    for c in ag["configurations"]:
        r, a, arc = c["rendered_vs_reference"], c["aa"], c.get("reference_vs_archive")
        arc_txt = "no archived cell" if arc is None else ("bit-identical" if arc.get("bit_identical_spin_rate") else f"{arc.get('outcome_mismatches', '?')} outcome mismatches")
        h.append(f"<tr><td>s{c['seed']} {html.escape(c['cell'])}</td><td>{a.get('outcome_mismatches', 'n/a')}</td><td>{a.get('max_abs_spin_rate', float('nan')):.3g}</td>"
                 f"<td>{r.get('outcome_mismatches', 'n/a')}</td><td>{r.get('length_mismatches', 'n/a')}</td><td>{r.get('max_abs_spin_rate', float('nan')):.3g}</td>"
                 f"<td>{r.get('max_abs_center_dist', float('nan')):.3g}</td><td class='{'ok' if r['passes'] else 'bad'}'>{'agrees' if r['passes'] else 'DRIFT'}</td><td>{arc_txt}</td></tr>")
    h.append("</table>")
    h.append(f"<p>{ag['summary']}</p>")
    h.append("<h2>8. Limitations</h2><ul>" + "".join(f"<li>{x}</li>" for x in S["limitations"]) + "</ul>")
    h.append("<h2>9. Files</h2><ul><li><a href='cases.json'>cases.json</a>: selection rule, case hashes, conditions, controller and manifest hashes, outcomes, render agreement</li>"
             "<li><a href='replay_agreement.json'>replay_agreement.json</a>, <a href='selection.json'>selection.json</a>, <a href='tolerances.json'>tolerances.json</a>, "
             "<a href='summary.json'>summary.json</a></li><li><code>videos/</code>, <code>plots/</code></li></ul>")
    h.append("</main></body></html>")
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))


# ---------------------------------------------------------------------------------------------------------------------
#  R-142: the decided-study report (the six fixed V0 cases before / after, every block's result)
# ---------------------------------------------------------------------------------------------------------------------


def capture_plots(out_dir: str, R: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    files = {}
    blocks = R["blocks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, cond, title in ((axes[0], "rotation", "rotation-only x1.5 resets (1,536 fresh cases per policy)"), (axes[1], "nominal", "nominal resets (3,072 fresh cases per policy)")):
        x = np.arange(len(blocks))
        ax.bar(x - 0.2, [b[f"time@{cond}"] for b in blocks], 0.4, label="TIME endpoint", color="#7f7f7f")
        ax.bar(x + 0.2, [b[f"orient@{cond}"] for b in blocks], 0.4, label="ORIENT endpoint", color="#ff7f0e")
        ax.axhline(R["joint"][cond], color="#1f77b4", ls="--", label="frozen JOINT (ROOT)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"block {b['block']}" for b in blocks])
        ax.set_ylim(0, 1)
        ax.set_ylabel("sustained success")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    files["blocks"] = "plots/blocks.png"
    fig.savefig(os.path.join(out_dir, files["blocks"]), dpi=90)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for name, t in R["training"].items():
        arm = name.split("_")[1]
        axes[0].plot(t["rotated_rows_success"], color="#ff7f0e" if arm == "orient" else "#7f7f7f", alpha=0.7)
        axes[1].plot(t["nominal_rows_success"], color="#ff7f0e" if arm == "orient" else "#7f7f7f", alpha=0.7)
    axes[0].set_title("training: mean candidate success on the rotated half of each update (orange ORIENT, grey TIME)", fontsize=8)
    axes[1].set_title("training: mean candidate success on the nominal half", fontsize=8)
    for ax in axes:
        ax.set_xlabel("ARS update (fresh placements every update: not a learning curve on fixed cases)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    files["training"] = "plots/training.png"
    fig.savefig(os.path.join(out_dir, files["training"]), dpi=90)
    plt.close(fig)
    return files


def _ci(v: dict) -> str:
    return "n/a" if v.get("low") is None else f"{v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"


def write_capture_report(out_dir: str, R: dict, S: dict, entries: list) -> None:
    sel, ag, shown = S["selection"], S["replay_agreement"], S["shown_policies"]
    pr, sec, nom = R["primary"], R["secondary"], R["nominal"]
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Capture Module Result</title><style>{CSS}</style><script>{JS}</script></head><body><main>"]
    h.append("<h1>Capture from rotated resets: orientation-conditioned against time-only</h1>"
             f"<p class='mut'>R-142 (V1 of research direction V3) &middot; generated {S['generated_at']} &middot; frozen R-121 JOINT plus a bounded capture "
             "correction in control steps 0-59 &middot; five paired training blocks &middot; every endpoint is a final ARS mean, no selection &middot; videos are illustrations.</p>")
    h.append("<h2>Result</h2><ul>" + "".join(f"<li>{x}</li>" for x in S["plain_language"]) + "</ul>")
    h.append(f"<img class='plot' src='{S['plots']['blocks']}' alt='block results'>")
    h.append("<table><tr><th>contrast (block-level, 4 df)</th><th>difference [95% interval]</th><th>reading</th></tr>"
             f"<tr><td>PRIMARY: ORIENT minus ROOT, rotation-only</td><td>{_ci(pr)}</td><td>{pr['verdict']} against +0.05; direction {'established' if pr['direction_established'] else 'not established'}</td></tr>"
             + "".join(f"<tr><td>{html.escape(k.replace('_', ' '))}</td><td>{_ci(v)}</td><td>Holm p {v['holm']['p_holm']:.3f}; {'established' if v['established'] else 'not established'}"
                       f"{'' if v['gated_on_primary_direction'] else ' (gate: primary direction not established)'}</td></tr>" for k, v in sec.items())
             + f"<tr><td>nominal: ORIENT minus ROOT</td><td>{nom['orient']['mean']:+.3f} (one-sided 95% lower {nom['orient']['one_sided_lower_95']:+.3f})</td>"
               f"<td>{'non-inferior at -0.02' if nom['orient']['non_inferior'] else ('worse than -0.02' if nom['orient']['refuted'] else 'non-inferiority not established')}</td></tr>"
             + f"<tr><td>nominal: TIME minus ROOT</td><td>{nom['time']['mean']:+.3f} (one-sided 95% lower {nom['time']['one_sided_lower_95']:+.3f})</td>"
               f"<td>{('non-inferior at -0.02' if nom['time']['non_inferior'] else 'non-inferiority not established') if nom['time']['tested'] else 'not tested (fixed sequence): descriptive'}</td></tr></table>")
    h.append("<h3>Every block</h3><table><tr><th>block</th><th>TIME rotation</th><th>ORIENT rotation</th><th>TIME nominal</th><th>ORIENT nominal</th></tr>"
             + "".join(f"<tr><td>{b['block']}</td><td>{b['time@rotation']:.3f}</td><td>{b['orient@rotation']:.3f}</td><td>{b['time@nominal']:.3f}</td><td>{b['orient@nominal']:.3f}</td></tr>" for b in R["blocks"])
             + f"<tr><td>frozen JOINT</td><td colspan='2'>{R['joint']['rotation']:.3f}</td><td colspan='2'>{R['joint']['nominal']:.3f}</td></tr></table>")
    h.append("<h3>Every endpoint against JOINT</h3><table><tr><th>endpoint</th><th>rotation gain [95%]</th><th>Holm p</th><th>drop upper 95%</th><th>nominal difference (one-sided lower, descriptive)</th><th>candidate</th></tr>"
             + "".join(f"<tr><td>{html.escape(k)}</td><td>{u['rotation_gain_over_joint'][0]:+.3f} [{u['rotation_gain_over_joint'][1]:+.3f}, {u['rotation_gain_over_joint'][2]:+.3f}]</td>"
                       f"<td>{u['holm_p']:.3f}</td><td>{u['rotation_drop_upper_95']:+.3f}</td><td>{u['nominal_difference_from_joint'][0]:+.3f} ({u['nominal_one_sided_lower_95']:+.3f})</td>"
                       f"<td>{'yes' if u['candidate'] else 'no'}</td></tr>" for k, u in R["endpoints"].items()) + "</table>"
             "<p class='mut'>A candidate passed the rotated-reset gain (Holm over ten) and the drop bound. This study adopts no endpoint; adopting one needs its own confirmation.</p>")
    lab = R["policies"]["rotation"]
    names = list(lab[next(iter(lab))]["labels"])
    h.append("<h3>Failure types under rotation-only resets</h3><table><tr><th>policy</th>" + "".join(f"<th>{html.escape(n)}</th>" for n in names) + "</tr>"
             + "".join(f"<tr><td>{html.escape(p)}</td>" + "".join(f"<td>{v['labels'][n]}</td>" for n in names) + "</tr>" for p, v in lab.items()) + "</table>")
    h.append(f"<img class='plot' src='{S['plots']['training']}' alt='training'>")
    a = R["authority"]
    h.append("<h2>Authority check before training (unit pulses on rotated resets)</h2><p class='mut'>One batch, 128 rotation-scaled placements per slot, never used for training or "
             f"confirmation. A/A level of the pen-state measure between two zero slots: {a['aa']['pen_state_change']:.3f}; zero-slot success {a['aa']['success'][0]:.3f} / {a['aa']['success'][1]:.3f}.</p>"
             "<table><tr><th>synergy</th><th>executed / commanded (+, -)</th><th>off-target</th><th>joint response (rad), sign agreement</th><th>pen-state change at step 59 (+, -)</th><th>episode success (+, -)</th><th>drops by step 60 (+, -)</th></tr>"
             + "".join(f"<tr><td>{html.escape(k)} ({', '.join(v['joints'])})</td><td>{v['plus']['executed_over_commanded']:.2f}, {v['minus']['executed_over_commanded']:.2f}</td>"
                       f"<td>{max(v['plus']['off_target_max'], v['minus']['off_target_max']):.1g}</td><td>{v['joint_response_rad']:+.2f}, {v['joint_response_sign_agreement']:.2f}</td>"
                       f"<td>{v['plus']['pen_state_change']:.2f}, {v['minus']['pen_state_change']:.2f}</td><td>{v['plus']['success']:.2f}, {v['minus']['success']:.2f}</td>"
                       f"<td>{v['plus']['drops_by_step_60']}, {v['minus']['drops_by_step_60']}</td></tr>" for k, v in a["synergies"].items()) + "</table>")
    h.append("<h3>Learned coefficients of the displayed endpoints</h3>")
    for p in shown[1:]:
        f = R["finalists"][p[len(vr.CAPTURE_PREFIX):]]
        cols = "<th>constant</th><th>tau</th><th>tau&sup2;</th>" if f["arm"] == "time" else "<th>constant</th><th>e1 (axis y)</th><th>e2 (axis z)</th>"
        h.append(f"<table><tr><th>{html.escape(LABELS[p])}</th>{cols}</tr>" + "".join(f"<tr><td>{html.escape(k)}</td>" + "".join(f"<td>{x:+.2f}</td>" for x in c) + "</tr>" for k, c in f["coefficients"].items()) + "</table>")
    h.append(f"<h2>The six fixed V0 cases, before and after</h2><p class='mut'>{html.escape(S['display_rule'])} The cases are the ones frozen for the V0 report "
             "(two by hash alone, four illustrative JOINT categories); they keep their slots in the original 128-case batch. Regressions are shown as they fall.</p>")
    for p in sel["picks"]:
        for cond in ("tilt_only", "nominal"):
            es = sorted([e for e in entries if e["seed"] == p["seed"] and e["index"] == p["index"] and e["condition"] == cond], key=lambda e: shown.index(e["controller"]))
            h.append(row_block(f"c{p['index']}{cond}", f"{ROLE_LABELS[p['role']]}: s{p['seed']} slot {p['index']}, {COND_LABELS[cond]}", "", es))
    h.append("<h2>First second (capture window), rotated resets</h2>")
    firsts = sorted([e for e in entries if e["condition"] == "tilt_only"], key=lambda e: (e["index"], shown.index(e["controller"])))
    h.append(row_block("first", "Normal speed, close-up", "", firsts, "first_second"))
    h.append(row_block("slow", "Slow motion 0.25x, close-up", "", firsts, "first_second_slow"))
    h.append("<h2>Telemetry</h2><p class='mut'>Unrendered reference of each displayed case. The last panel shows the capture correction commanded and executed (after the final action bounds).</p>")
    for e in sorted(entries, key=lambda e: (e["index"], e["condition"], shown.index(e["controller"]))):
        h.append(f"<details><summary>{html.escape(LABELS[e['controller']])} &middot; {html.escape(COND_LABELS[e['condition']])} &middot; slot {e['index']} &middot; {outcome_text(e['reference'])}</summary>"
                 f"<img class='plot' loading='lazy' src='{html.escape(e['plot'])}' alt='telemetry'></details>")
    h.append(f"<h2>Replay agreement</h2><p>{ag['summary']}</p><p class='mut'>Replays vary between fresh processes (D-096): a video is one sample of its configuration, annotated where its outcome differs from the scored reference.</p>")
    h.append("<h2>Limitations</h2><ul>" + "".join(f"<li>{x}</li>" for x in S["limitations"]) + "</ul>")
    h.append("<h2>Files</h2><ul><li><a href='cases.json'>cases.json</a>, <a href='replay_agreement.json'>replay_agreement.json</a>, <a href='summary.json'>summary.json</a></li><li><code>videos/</code>, <code>plots/</code></li></ul>")
    h.append("</main></body></html>")
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))


def main_capture(args, full: dict) -> None:
    """``--capture-report TIME_ENDPOINT ORIENT_ENDPOINT``: rerender the six fixed V0 cases with frozen JOINT and the two
    named endpoints under nominal and rotation-only resets (two unrendered references and one rendering each), and
    write R-142's report from its own ``summary.json``."""
    v0, ccfg = full["research_protocols"][vr.STUDY], full["research_protocols"][vr.CAPTURE_BLOCK]
    src = str(ccfg["log_dir"])
    out = args.out_dir or os.path.join(src, "report")
    os.makedirs(out, exist_ok=True)
    R = _load(os.path.join(src, "summary.json"))
    selection = _load(os.path.join(str(v0["log_dir"]), "selection.json"))
    shown = ["joint"] + [vr.CAPTURE_PREFIX + e for e in args.capture_report]
    configs = vr.plan_capture(selection, shown)
    freeze_json(os.path.join(out, "plan.json"), {"configurations": configs, "batches": 3 * len(configs), "episodes": 3 * len(configs) * 128,
                                                 "display_rule": args.display_rule}, "plan")
    clock_path = os.path.join(out, "accounting.json")
    clock = _load(clock_path) if os.path.exists(clock_path) else {"batches": 0, "reruns": [], "wall_s": 0.0}
    t0 = time.time()

    def ref_path(rep, c):
        return os.path.join(out, "refs", rep, f"s{c['seed']}", f"{c['cell']}_cell.json")

    def render_path(c):
        return os.path.join(out, "rendered", f"s{c['seed']}", f"{c['cell']}_cell.json")

    if not args.assemble_only:
        for rep in ("a", "b"):
            for c in configs:
                run_reference(c["seed"], c["cell"], ref_path(rep, c), clock)
                _dump(clock_path, clock)
                print("reference", rep, c["seed"], c["cell"], flush=True)
    aa, tol = {}, {}
    for c in configs:
        key = f"s{c['seed']}/{c['cell']}"
        (ta_, ra_), (tb_, rb_) = load_cell(ref_path("a", c)), load_cell(ref_path("b", c))
        aa[key] = vr.agreement(ta_, tb_, ra_, rb_)
        tol[key] = vr.tolerance_from_aa(aa[key])
    freeze_json(os.path.join(out, "tolerances.json"), {"rule": "A/A maximum absolute discrepancy plus the fixed margin", "aa": aa, "tolerance": tol}, "tolerance table")
    if not args.assemble_only:
        for c in configs:
            run_render(c["seed"], c["cell"], c["indices"], os.path.join(out, "videos", f"s{c['seed']}"), render_path(c), str(v0["numpy1_overlay"]), clock)
            _dump(clock_path, clock)
            print("rendered", c["seed"], c["cell"], flush=True)
    spec, sl = cases.STAGES[3], cases.obs_slices()["obj_rot"]
    role_of = {(p["seed"], p["index"]): [p["role"]] for p in selection["picks"]}
    agreements, entries = [], []
    for c in configs:
        key = f"s{c['seed']}/{c['cell']}"
        controller, _, condition = c["cell"].partition("@")
        tr, rows = load_cell(ref_path("a", c))
        ex = dict(np.load(ref_path("a", c).replace(".json", ".extra.npz")))
        rt, rrows = load_cell(render_path(c))
        agreements.append({"seed": c["seed"], "cell": c["cell"], "aa": aa[key], "tolerance": tol[key], "rendered_vs_reference": vr.agreement(tr, rt, rows, rrows, tol[key])})
        saved = _load(ref_path("a", c))
        by_index = {int(v["env_index"]): v for v in _load(os.path.join(out, "videos", f"s{c['seed']}", f"{tag(c['cell'])}_summary.json"))["gifs"]}
        for i in c["indices"]:
            plot = os.path.join("plots", f"s{c['seed']}", f"{tag(c['cell'])}_{rows[i]['case_id']}.png")
            case_plot(os.path.join(out, plot), f"{LABELS[controller]} | {COND_LABELS[condition]} | {rows[i]['case_id']} (s{c['seed']} slot {i})", tr, ex, i, spec)
            v, L = by_index[i], int(rows[i]["length"])
            entries.append({"seed": c["seed"], "index": int(i), "cell": c["cell"], "controller": controller, "condition": condition, "case_id": rows[i]["case_id"],
                            "task_hash": rows[i]["task_hash"], "roles": role_of.get((c["seed"], int(i)), []),
                            "reference": {k: rows[i][k] for k in ("sustained", "completed", "length", "mean_abs_spin", "final_center_dist", "tail_hit_fraction")},
                            "reference_b": {k: load_cell(ref_path("b", c))[1][i][k] for k in ("sustained", "completed", "length")},
                            "rendered": {k: rrows[i][k] for k in ("sustained", "completed", "length")},
                            "drift": bool(rows[i]["sustained"] != rrows[i]["sustained"] or rows[i]["length"] != rrows[i]["length"]),
                            "trigger_step": trigger_step(ex, i, L),
                            "initial_inclination_measured_rad": float(vr.inclination(vr.long_axis(np.asarray(tr["obs"])[i, 0, sl]))),
                            "blank_fraction": v["blank_fraction"], "files": {k: os.path.relpath(p, out) for k, p in v["files"].items()}, "plot": plot,
                            "manifest": saved["manifest_path"], "manifest_sha256": saved["manifest_sha256"], "controller_params": saved["controller_params"]})
    n_drift = sum(not a["rendered_vs_reference"]["passes"] for a in agreements)
    r_out = sum(a["rendered_vs_reference"].get("outcome_mismatches", 0) for a in agreements)
    aa_out = sum(a["aa"].get("outcome_mismatches", 0) for a in agreements)
    ag = {"configurations": agreements, "rendered_disagreements": n_drift, "rendered_outcome_mismatch_cases": r_out, "aa_outcome_mismatch_cases": aa_out,
          "summary": f"{len(agreements) - n_drift} of {len(agreements)} rendered rollouts agree with their unrendered reference under the frozen trace rule; over "
                     f"{128 * len(agreements)} compared cases {r_out} rendered outcomes differ from the reference, and {aa_out} outcomes differ between the two unrendered references themselves; "
                     f"{sum(e['drift'] for e in entries)} of the {len(entries)} displayed videos is labelled drift."}
    pr, nom = R["primary"], R["nominal"]
    wins = {p: sum(e["reference"]["sustained"] for e in entries if e["controller"] == p and e["condition"] == "tilt_only") for p in shown}
    plain = [f"Rotation-only x1.5 resets, fresh cases: frozen JOINT {R['joint']['rotation']:.3f}; TIME endpoints {R['arms']['rotation']['time']['mean']:.3f} "
             f"(min {R['arms']['rotation']['time']['min']:.3f}, max {R['arms']['rotation']['time']['max']:.3f}); ORIENT endpoints {R['arms']['rotation']['orient']['mean']:.3f} "
             f"(min {R['arms']['rotation']['orient']['min']:.3f}, max {R['arms']['rotation']['orient']['max']:.3f}).",
             f"Registered contrast, ORIENT minus ROOT: {_ci(pr)}; against the predicted +0.05 this is <b>{pr['verdict']}</b>; direction {'established' if pr['direction_established'] else 'not established'}.",
             f"ORIENT minus TIME: {_ci(R['secondary']['orient_minus_time@rotation'])}; TIME minus ROOT: {_ci(R['secondary']['time_minus_joint@rotation'])}.",
             f"Nominal resets: JOINT {R['joint']['nominal']:.3f}; ORIENT minus ROOT {nom['orient']['mean']:+.3f} (one-sided 95% lower bound {nom['orient']['one_sided_lower_95']:+.3f}, margin -0.02); "
             f"TIME minus ROOT {nom['time']['mean']:+.3f}.",
             f"Candidates (gain with Holm over ten, and the drop bound): TIME {R['candidate_endpoints']['time']} of 5, ORIENT {R['candidate_endpoints']['orient']} of 5. No endpoint is adopted.",
             "On the six fixed V0 cases under rotated resets, sustained successes (scored reference): " + ", ".join(f"{LABELS[p]} {wins[p]}/6" for p in shown) + " (an illustration, not an estimate)."]
    S = {"study": "capture_orientation_report", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection": selection, "shown_policies": shown,
         "display_rule": args.display_rule, "replay_agreement": ag, "plain_language": plain, "plots": capture_plots(out, R),
         "accounting": {"batches": clock["batches"], "episodes": 3 * len(configs) * 128, "reruns": clock["reruns"], "wall_minutes": (clock["wall_s"] + time.time() - t0) / 60.0},
         "limitations": ["Five training blocks from one frozen root, one rotation scale (1.5), one synergy map and one amplitude (0.5).",
                         "TIME and ORIENT are matched policy families (same pathway, bounds, parameter count, placements and directions), not a single-feature ablation.",
                         "Nominal non-inferiority was tested as a fixed sequence at arm level only; per-endpoint nominal differences are descriptive.",
                         "The displayed endpoints were chosen after the statistics by the stated rule; the six cases are illustrations.",
                         "A video is one process's sample of its configuration; fresh processes do not always replay bit for bit (D-096)."]}
    _dump(os.path.join(out, "replay_agreement.json"), ag)
    _dump(os.path.join(out, "cases.json"), {"selection": selection, "displayed": entries, "display_rule": args.display_rule})
    _dump(os.path.join(out, "summary.json"), S)
    write_capture_report(out, R, S, entries)
    print(json.dumps({"report": os.path.join(out, "report.html"), "drift": n_drift, "fixed_case_successes": wins}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--assemble-only", action="store_true", help="no child process: rebuild plots and the report from saved cells")
    ap.add_argument("--capture-report", nargs=2, metavar=("TIME_ENDPOINT", "ORIENT_ENDPOINT"), default=None,
                    help="R-142's decided-study report: e.g. b2_time b3_orient (chosen after the statistics; say how in --display-rule)")
    ap.add_argument("--display-rule", default="")
    args = ap.parse_args()
    os.chdir(ROOT)
    full = load_yaml(CONFIG)
    if args.capture_report:
        return main_capture(args, full)
    cfg = full["research_protocols"][vr.STUDY]
    out = args.out_dir or str(cfg["log_dir"])
    os.makedirs(out, exist_ok=True)
    seeds = [int(s) for s in full["research_protocols"][vr.TILT_BLOCK]["panel_seeds"]]
    archive = str(cfg["archive"])
    t_start = time.time()
    clock_path = os.path.join(out, "accounting.json")
    clock = _load(clock_path) if os.path.exists(clock_path) else {"batches": 0, "reruns": [], "wall_s": 0.0}

    # 1-2: archive, geometry, selection (all before any simulator step)
    arch = verify_archive(archive, seeds)
    if not arch["passes"]:
        _dump(os.path.join(out, "summary.json"), {"study": vr.STUDY, "archive": arch, "note": "archive metadata missing or changed: stopped for agreement"})
        raise SystemExit("archive verification failed:\n" + "\n".join(arch["problems"]))
    geo = archive_geometry(archive, seeds)
    per_seed = {s: [r for r in geo["rows"] if r["seed"] == s] for s in seeds}
    upper = {s: np.array([r["upper_inclination_half"] for r in per_seed[s]]) for s in seeds}
    selection = vr.select_cases(per_seed, upper)
    selection["rule"] = {"gallery": "the two lowest task hashes of the first manifest", "categories": list(vr.CATEGORIES),
                         "early_drop_step": vr.EARLY_DROP_STEP, "slow_tail_steps": vr.SLOW_TAIL_STEPS, "condition": vr.ROTATION_ONLY,
                         "stratum": "upper half of reconstructed initial inclination over the 512 archived cases", "order": "first seed first"}
    freeze_json(os.path.join(out, "selection.json"), selection, "case selection")
    configs = vr.plan(selection, seeds[0])
    if len(configs) * vr.BATCHES_PER_CONFIGURATION > int(cfg["max_configurations"]) * vr.BATCHES_PER_CONFIGURATION:
        raise SystemExit("the plan exceeds the agreed batch ceiling")
    freeze_json(os.path.join(out, "plan.json"), {"configurations": configs, "batches": len(configs) * vr.BATCHES_PER_CONFIGURATION,
                                                 "episodes": len(configs) * vr.BATCHES_PER_CONFIGURATION * 128,
                                                 "agreement_rule": {"spin_margin": vr.SPIN_MARGIN, "centre_margin": vr.CENTRE_MARGIN,
                                                                    "exact": ["cases", "shapes", "outcome", "length"]}}, "plan")
    print(f"plan: {len(configs)} configurations, {len(configs) * 3} batches", flush=True)

    def ref_path(rep, c):
        return os.path.join(out, "refs", rep, f"s{c['seed']}", f"{c['cell']}_cell.json")

    def render_path(c):
        return os.path.join(out, "rendered", f"s{c['seed']}", f"{c['cell']}_cell.json")

    # 3: references
    if not args.assemble_only:
        for rep in ("a", "b"):
            for c in configs:
                run_reference(c["seed"], c["cell"], ref_path(rep, c), clock)
                clock["wall_s"] += time.time() - t_start
                t_start = time.time()
                _dump(clock_path, clock)
                print("reference", rep, c["seed"], c["cell"], flush=True)

    # 4: A/A and the frozen tolerance table
    aa, tol = {}, {}
    for c in configs:
        key = f"s{c['seed']}/{c['cell']}"
        (ta_, ra_), (tb_, rb_) = load_cell(ref_path("a", c)), load_cell(ref_path("b", c))
        aa[key] = vr.agreement(ta_, tb_, ra_, rb_)
        tol[key] = vr.tolerance_from_aa(aa[key])
    freeze_json(os.path.join(out, "tolerances.json"), {"rule": "A/A maximum absolute discrepancy plus the fixed margin", "aa": aa, "tolerance": tol}, "tolerance table")

    # 5: rendered rollouts
    if not args.assemble_only:
        for c in configs:
            run_render(c["seed"], c["cell"], c["indices"], os.path.join(out, "videos", f"s{c['seed']}"), render_path(c), str(cfg["numpy1_overlay"]), clock)
            clock["wall_s"] += time.time() - t_start
            t_start = time.time()
            _dump(clock_path, clock)
            print("rendered", c["seed"], c["cell"], flush=True)

    # 6: agreement, geometry verification, re-bin
    spec = cases.STAGES[3]
    sl = cases.obs_slices()["obj_rot"]
    role_of = {}
    for p in selection["picks"]:
        role_of.setdefault((p["seed"], p["index"]), []).append(p["role"])
    agreements, entries, geo_checks = [], [], []
    for c in configs:
        key = f"s{c['seed']}/{c['cell']}"
        controller, _, condition = c["cell"].partition("@")
        tr, rows = load_cell(ref_path("a", c))
        ex = dict(np.load(ref_path("a", c).replace(".json", ".extra.npz")))
        tr["length"] = np.asarray(tr["length"])
        rt, rrows = load_cell(render_path(c))
        rv = vr.agreement(tr, rt, rows, rrows, tol[key])
        arc = archived(archive, c["seed"], c["cell"])
        arc_cmp = None if arc is None else vr.agreement(tr, arc[0], rows, arc[1])
        g = vr.verify_geometry(np.asarray(tr["obs"])[:, 0, sl], vr.scaled_vectors(c["seed"], condition))
        geo_checks.append({"configuration": key, **g})
        agreements.append({"seed": c["seed"], "cell": c["cell"], "aa": aa[key], "tolerance": tol[key], "rendered_vs_reference": rv, "reference_vs_archive": arc_cmp})
        saved = _load(ref_path("a", c))
        vsum = _load(os.path.join(out, "videos", f"s{c['seed']}", f"{tag(c['cell'])}_summary.json"))
        by_index = {int(v["env_index"]): v for v in vsum["gifs"]}
        for i in c["indices"]:
            plot = os.path.join("plots", f"s{c['seed']}", f"{tag(c['cell'])}_{rows[i]['case_id']}.png")
            case_plot(os.path.join(out, plot), f"{LABELS[controller]} | {COND_LABELS[condition]} | {rows[i]['case_id']} (s{c['seed']} slot {i})", tr, ex, i, spec)
            v = by_index[i]
            L = int(rows[i]["length"])
            entries.append({"seed": c["seed"], "index": int(i), "cell": c["cell"], "controller": controller, "condition": condition,
                            "condition_values": vr.conditions()[condition], "case_id": rows[i]["case_id"], "task_hash": rows[i]["task_hash"],
                            "roles": role_of.get((c["seed"], int(i)), []), "purpose": c["purpose"],
                            "reference": {k: rows[i][k] for k in ("sustained", "completed", "length", "mean_abs_spin", "final_center_dist", "tail_hit_fraction")},
                            "rendered": {k: rrows[i][k] for k in ("sustained", "completed", "length")},
                            "drift": bool(rows[i]["sustained"] != rrows[i]["sustained"] or rows[i]["length"] != rrows[i]["length"]),
                            "trigger_step": trigger_step(ex, i, L), "trigger_source": "recorded directly from the controller" if "telemetry_triggered" in ex else "not applicable (no module)",
                            "capture_envelope": "not applicable",
                            "mean_pre_clamp_saturation": float(ex["telemetry_pre_clamp_saturation"][:L, i].mean()) if L else None,
                            "initial_inclination_measured_rad": float(vr.inclination(vr.long_axis(np.asarray(tr["obs"])[i, 0, sl]))),
                            "initial_rotation_measured_rad": float(vr.rotation_angle(np.asarray(tr["obs"])[i, 0, sl])),
                            "blank_fraction": v["blank_fraction"], "frames": v["frames"],
                            "files": {k: os.path.relpath(p, out) for k, p in v["files"].items()}, "plot": plot,
                            "manifest": saved["manifest_path"], "manifest_sha256": saved["manifest_sha256"], "controller_params": saved["controller_params"]})
    errs = {k: max(g["max_error"][k] for g in geo_checks) for k in geo_checks[0]["max_error"]}
    geo_ver = {"batches": len(geo_checks), "cases": int(sum(g["cases"] for g in geo_checks)), "max_error": errs,
               "passes": all(g["passes"] for g in geo_checks), "per_configuration": geo_checks,
               "b_zero_counterexample": {"a_rad": 0.5, "b_rad": 0.0,
                                         "rotation_rad": float(vr.reconstruct(np.array([[0, 0, 0, 0.5 / (0.25 * np.pi), 0.0]]))["rotation"][0]),
                                         "inclination_rad": float(vr.reconstruct(np.array([[0, 0, 0, 0.5 / (0.25 * np.pi), 0.0]]))["inclination"][0])}}
    ok = np.array([r["joint_sustained"] for r in geo["rows"]], dtype=float)
    incl, rot, abs_a = (np.array([r[k] for r in geo["rows"]]) for k in ("inclination", "rotation", "a"))
    abs_a = np.abs(abs_a)
    rebin = vr.rebin(ok, rot, incl) if geo_ver["passes"] else None
    signed_b = np.array([r["b"] for r in geo["rows"]])
    descr = {"success_by_quartile": {"inclination": vr.quartile_success(ok, incl), "rotation": vr.quartile_success(ok, rot), "abs_a": vr.quartile_success(ok, abs_a)},
             "success_by_sign_of_b": {"negative": float(ok[signed_b < 0].mean()), "positive": float(ok[signed_b >= 0].mean()),
                                      "cases": [int((signed_b < 0).sum()), int((signed_b >= 0).sum())]},
             "correlation_inclination_rotation": float(np.corrcoef(incl, rot)[0, 1]), "cases": int(len(ok)), "success": float(ok.mean()),
             "note": "descriptive, reconstructed geometry, archived JOINT rotation-only x1.5; no causal claim"}

    r137 = _load(os.path.join(archive, "summary.json"))
    table = r137["table"]
    plots = summary_plots(out, table, rebin, descr)

    n_drift = sum(not a["rendered_vs_reference"]["passes"] for a in agreements)
    n_aa = sum(not a["aa"]["passes"] for a in agreements)
    arc_n = sum(a["reference_vs_archive"] is not None for a in agreements)
    arc_same = sum(bool(a["reference_vs_archive"] and a["reference_vs_archive"].get("outcome_mismatches") == 0 and a["reference_vs_archive"].get("length_mismatches") == 0) for a in agreements)
    arc_bit = sum(bool(a["reference_vs_archive"] and a["reference_vs_archive"].get("bit_identical_spin_rate")) for a in agreements)
    r_out = sum(a["rendered_vs_reference"].get("outcome_mismatches", 0) for a in agreements)
    r_len = sum(a["rendered_vs_reference"].get("length_mismatches", 0) for a in agreements)
    r_exact = sum(a["rendered_vs_reference"].get("outcome_mismatches") == 0 and a["rendered_vs_reference"].get("length_mismatches") == 0 for a in agreements)
    aa_bit = sum(bool(a["aa"].get("bit_identical_spin_rate")) for a in agreements)
    n_cases = sum(a["rendered_vs_reference"].get("cases", 0) for a in agreements)
    shown_drift = sum(e["drift"] for e in entries)
    ag = {"configurations": agreements, "rendered_disagreements": n_drift, "aa_instabilities": n_aa,
          "rendered_outcome_mismatch_cases": r_out, "rendered_length_mismatch_cases": r_len, "cases_compared": n_cases,
          "aa_bit_identical_configurations": aa_bit, "displayed_cases_with_drift": shown_drift,
          "summary": f"{len(agreements) - n_drift} of {len(agreements)} rendered rollouts agree with their unrendered reference under the frozen rule "
                     f"({n_drift} drift). Most of that drift is in the continuous traces only: {r_exact} of {len(agreements)} rendered rollouts reproduce every "
                     f"outcome and episode length of their reference, and over all {n_cases} compared cases {r_out} outcomes and {r_len} lengths differ "
                     f"({shown_drift} of the {len(entries)} displayed videos is labelled drift). Two unrendered processes of one configuration are bit-identical "
                     f"in {aa_bit} of {len(agreements)} configurations and not in the others, so a fresh process is not always a bit-exact replay; "
                     f"{n_aa} configurations showed A/A instability (two unrendered processes disagreeing on an outcome or length); "
                     f"of {arc_n} configurations that have an archived R-137 cell, {arc_same} reproduce every archived outcome and length ({arc_bit} bit-identical in spin)."}
    if rebin and rebin["verdict"] == "supported":
        decision = ("The inclination prediction is supported on the archive, so V1's capture module reads the <b>signed transverse components of the reset long axis</b>, "
                    "<code>e1 = axis_y = sin a sin b</code> and <code>e2 = axis_z = -cos a sin b</code> (zero for an untilted pen, and unchanged by a pure roll about the pen's axis). "
                    "Axial-phase features are not included.")
    elif rebin:
        decision = (f"The registered inclination contrast is <b>{rebin['verdict']}</b> ({rebin['difference']:+.3f} [{rebin['ci95'][0]:+.3f}, {rebin['ci95'][1]:+.3f}]), so the archive "
                    "does not by itself separate axis direction from the two reset draws. The physically meaningful features are still the signed transverse components of the "
                    "reset long axis (<code>axis_y, axis_z</code>), which carry both draws and are blind to pure axial roll; whether the draw <code>a</code> matters beyond its effect on "
                    "the axis direction is <b>unresolved</b>. One finite diagnostic would resolve it if it becomes consequential: a paired 2x2 on fresh cases scaling draw a and "
                    "draw b separately (a x1.5 / b x1, a x1 / b x1.5). It is named here for separate agreement and was not run.")
    else:
        decision = "Geometry verification failed, so the re-bin was not run and the feature choice is unresolved. No new geometry search was made."
    plain = [
        f"On nominal resets the frozen R-121 JOINT controller succeeds on {table['joint']['nominal']['success']:.1%} of archived cases and the PPO expert on "
        f"{table['ppo']['nominal']['success']:.1%}; scaling only the two rotation draws by 1.5 takes JOINT to {table['joint']['tilt_only']['success']:.1%} and PPO to "
        f"{table['ppo']['tilt_only']['success']:.1%}; scaling only position and joint draws takes JOINT to {table['joint']['position_only']['success']:.1%} (archived R-137; not re-estimated here).",
        "The videos show the same placements under each controller and condition, including drops in the first second and episodes that keep the pen but roll too slowly.",
        ag["summary"],
        ("Geometry: " + (f"the registered archive contrast of higher against lower physical inclination within total-rotation strata is {rebin['difference']:+.3f} "
                         f"[{rebin['ci95'][0]:+.3f}, {rebin['ci95'][1]:+.3f}] ({rebin['verdict']} against a predicted decrease of at least 0.10)." if rebin else "verification failed; no re-bin.")),
        f"JOINT success by quartile of physical inclination |b|: {' / '.join(f'{x:.2f}' for x in descr['success_by_quartile']['inclination'])}; by |a|: "
        f"{' / '.join(f'{x:.2f}' for x in descr['success_by_quartile']['abs_a'])}; by total rotation: {' / '.join(f'{x:.2f}' for x in descr['success_by_quartile']['rotation'])} (descriptive).",
    ]
    clock["wall_s"] += time.time() - t_start
    _dump(clock_path, clock)
    here = os.path.join(ROOT, "lares", "envs", "isaac_pen_spin")
    S = {"study": vr.STUDY, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "archive": arch, "selection": selection,
         "configurations": len(configs), "geometry_verification": geo_ver, "rebin": rebin, "descriptive": descr,
         "success_rate": None if rebin is None else rebin["difference"], "success_rate_ci95": None if rebin is None else rebin["ci95"],
         "replay_agreement": ag, "feature_decision": decision, "plain_language": plain, "plots": plots,
         "accounting": {"batches_run_including_reruns": clock["batches"], "planned_batches": len(configs) * 3, "episodes": len(configs) * 3 * 128,
                        "episode_ceiling": 7680, "reruns": clock["reruns"], "wall_minutes": clock["wall_s"] / 60.0, "llm_calls": 0, "training": "none", "new_seeds": []},
         "code": {f: sha256_file(os.path.join(here, f)) for f in ("visual_report.py", "runner.py", "protocols.py", "cases.py", "recovery_module.py", "frozen_robustness.py", "ladder_confirmation.py")}
                 | {"record_pen_spin_gif.py": sha256_file(os.path.join(ROOT, "scripts", "isaac", "record_pen_spin_gif.py")),
                    "v0_visual_report.py": sha256_file(os.path.abspath(__file__))},
         "limitations": ["Videos are illustrations of selected cases; success rates come only from the archived R-137 evaluation.",
                         "Category cases are selected on outcomes (labelled illustrative); the two gallery cases are selected by hash alone.",
                         "Initial geometry for the 512 archived cases is reconstructed, verified against the simulator only on the replayed batches.",
                         "The geometry contrast is observational: inclination and the other rotation draw trade off inside a rotation stratum.",
                         "R-137 scaled both rotation draws together; the separate effect of each draw has not been isolated by intervention.",
                         "One frozen controller lineage; one scale (1.5); rendered rollouts are checked against, never substituted for, the unrendered reference.",
                         "Re-capture trigger steps shown here are recorded directly; trigger steps quoted from older archives (R-130) were reconstructed."]}
    _dump(os.path.join(out, "replay_agreement.json"), ag)
    _dump(os.path.join(out, "cases.json"), {"selection": selection, "archive_cases": geo["rows"], "displayed": entries,
                                            "note": "outcomes under 'reference' are the scored unrendered rollouts; 'rendered' are the recorded ones"})
    _dump(os.path.join(out, "summary.json"), S)
    write_report(out, S, entries)
    print(json.dumps({"report": os.path.join(out, "report.html"), "rebin": rebin and {k: rebin[k] for k in ("difference", "ci95", "verdict")},
                      "geometry_passes": geo_ver["passes"], "render_drift": n_drift, "aa_instability": n_aa}, indent=1), flush=True)


if __name__ == "__main__":
    main()

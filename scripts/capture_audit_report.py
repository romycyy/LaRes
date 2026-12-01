"""Write the page for the follow-ups to R-142 from their summaries: the archive-only audits R-143, R-144, R-146 and R-147
and, when its summary exists, the frozen-endpoint feature intervention R-148. No simulation, no plotting library: tables
and inline SVG.

    python scripts/capture_audit_report.py            # reads logs/pen_spin/r14[3-8]_*; writes docs/reports/r142_audits/
"""

from __future__ import annotations

import html
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lares.utils.cli import load_yaml  # noqa: E402

OUT = os.path.join(ROOT, "docs", "reports", "r142_audits")
COLORS = {"joint": "#4c78a8", "time": "#7f7f7f", "orient": "#f58518", "ppo": "#54a24b", "factual": "#f58518", "zero": "#b279a2", "reversed": "#e45756"}
NAMES = {"joint": "frozen JOINT", "time": "TIME endpoints (mean of 5)", "orient": "ORIENT endpoints (mean of 5)", "ppo": "PPO expert",
         "factual": "ORIENT, features as trained", "zero": "ORIENT, features zeroed", "reversed": "ORIENT, features sign-reversed"}


def bars(groups: list, series: dict, title: str, ymax: float = 1.0, unit: str = "sustained success") -> str:
    """Grouped bars as inline SVG: ``series`` maps a key of COLORS to one value per group."""
    w, h, left, bottom, top = 640, 300, 56, 44, 34
    pw, ph = w - left - 16, h - bottom - top
    gw = pw / len(groups)
    bw = gw * 0.8 / len(series)
    out = [f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='{html.escape(title)}'>",
           f"<text x='{left}' y='18' class='t'>{html.escape(title)}</text>"]
    for k in range(6):
        y = top + ph * (1 - k / 5)
        out.append(f"<line x1='{left}' x2='{left + pw}' y1='{y:.1f}' y2='{y:.1f}' class='g'/>"
                   f"<text x='{left - 6}' y='{y + 4:.1f}' class='a' text-anchor='end'>{ymax * k / 5:.1f}</text>")
    for i, g in enumerate(groups):
        x0 = left + i * gw + gw * 0.1
        for j, (key, vals) in enumerate(series.items()):
            bh = ph * vals[i] / ymax
            out.append(f"<rect x='{x0 + j * bw:.1f}' y='{top + ph - bh:.1f}' width='{bw - 2:.1f}' height='{bh:.1f}' fill='{COLORS[key]}'>"
                       f"<title>{html.escape(NAMES[key])}, {html.escape(g)}: {vals[i]:.3f}</title></rect>"
                       f"<text x='{x0 + j * bw + bw / 2 - 1:.1f}' y='{top + ph - bh - 4:.1f}' class='v' text-anchor='middle'>{vals[i]:.2f}</text>")
        out.append(f"<text x='{left + i * gw + gw / 2:.1f}' y='{h - 22}' class='a' text-anchor='middle'>{html.escape(g)}</text>")
    out.append(f"<text x='14' y='{top + ph / 2:.0f}' class='a' transform='rotate(-90 14 {top + ph / 2:.0f})' text-anchor='middle'>{html.escape(unit)}</text></svg>")
    legend = "".join(f"<span class='k'><i style='background:{COLORS[k]}'></i>{html.escape(NAMES[k])}</span>" for k in series)
    return f"<figure>{''.join(out)}<figcaption>{legend}</figcaption></figure>"


def iv(mean, ci) -> str:
    return f"{mean:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def table(head: list, rows: list) -> str:
    return ("<div class='tw'><table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


def quartile_names(edges: list) -> list:
    deg = [x * 57.29578 for x in edges]
    return [f"lowest (< {deg[0]:.0f}°)", f"{deg[0]:.0f}–{deg[1]:.0f}°", f"{deg[1]:.0f}–{deg[2]:.0f}°", f"steepest (> {deg[2]:.0f}°)"]


def section_ppo(s: dict) -> list:
    pol, pr = s["policies"], s["primary"]
    qn = quartile_names(s["quartile_edges_rad_this_archive"])
    row = lambda k: [NAMES[k], f"{pol[k]['cohort_success']:.3f}", f"{pol[k]['cohort_retained_60_steps']:.3f}", f"{pol[k]['cohort_completed']:.3f}",      # noqa: E731
                     f"{pol[k]['cohort_hit_fraction']:.2f}", f"{pol[k]['cohort_mean_abs_spin']:.1f}"]
    return ["<h2>Is the steepest quarter feasible at all? (R-147, D-101)</h2>",
            "<p>The archived PPO expert and frozen JOINT ran the same 512 rotation-only cases in R-137. This is the expert, not a capture endpoint.</p>",
            bars(qn, {k: pol[k]["success_by_inclination_quartile"] for k in ("joint", "ppo")}, "R-137 rotated resets: sustained success by reset inclination quartile"),
            f"<p><b>Registered contrast (supported).</b> PPO − JOINT on the {s['cohort_cases']} cases above {s['cutoff_rad'] * 57.29578:.0f}° of inclination: "
            f"{iv(pr['mean'], pr['ci95'])} against a threshold of +{s['threshold']:.2f}; over the four manifest means "
            f"[{pr['manifest_clustered_ci95'][0]:+.3f}, {pr['manifest_clustered_ci95'][1]:+.3f}]. "
            f"Pairs: both succeed {s['pairs']['both']}, PPO only {s['pairs']['ppo_only']}, JOINT only {s['pairs']['joint_only']}, neither {s['pairs']['neither']}.</p>",
            table(["steep cohort", "sustained success", "pen kept 60 steps", "episode completed", "per-step hit fraction", "mean |axial rate| (rad/s)"], [row("ppo"), row("joint")]),
            "<p>Both controllers keep the pen through the first second and finish the episode about equally often. JOINT fails afterwards, by rolling too slowly. "
            "The steep quarter is where the expert loses too, but it is not a wall.</p>",
            "<p class='mut'>A feasibility reference only: PPO succeeding here does not show that a PPO prefix or teacher would hand off to frozen JOINT.</p>"]


def section_limiter(s: dict) -> list:
    qn = quartile_names(s["inclination_quartile_edges_rad"])
    pr, e = s["primary"], s["endpoints"]
    rows = [[p.replace("_orient", "").replace("b", "block ")] + [f"{v:.3f}" for v in d["occupancy_by_inclination_quartile"]]
            + [f"{d['cases_with_any_limited_by_quartile'][3]:.2f}"] for p, d in e.items()]
    return ["<h2>Is the module clipped harder at steep resets? (R-146, D-100)</h2>",
            "<p>Each ORIENT endpoint turns the reset axis into six synergy activations, each clipped to ±1. This table is arithmetic on the frozen coefficients "
            "and the reconstructed reset features; no outcome enters it.</p>",
            table(["fraction of the six activations at the limiter"] + qn + ["steepest: cases with any at the limiter"], rows),
            f"<p><b>Registered contrast (refuted).</b> Steepest minus third quartile, five endpoints: {iv(pr['mean'], pr['ci95'])} against a threshold of +{pr['threshold']:.2f}. "
            "Occupancy rises gently with inclination and the reset features are never clipped, so the module's own limiter is not what stops it at steep resets. "
            "Block 2, the best endpoint, sits at the limiter in nearly every steep case.</p>",
            "<p class='mut'>Not measured: truncation at the final action clamp and delivered authority. The archive holds neither the capture command per step nor JOINT's action.</p>"]


def section_sign(s: dict) -> list:
    pr, sec = s["primary"], s["secondary"]
    qn = quartile_names(s["by_inclination_quartile"]["edges_rad"])
    q = s["by_inclination_quartile"]
    line = lambda d: iv(d["mean"], [d["low"], d["high"]])                                # noqa: E731
    rows = [[b.replace("_orient", "").replace("b", "block ")] + [iv(d[k]["mean"], d[k]["ci95"]) for k in ("factual_minus_reversed", "factual_minus_zero", "zero_minus_joint")]
            for b, d in s["endpoints"].items()]
    return ["<h2>Does reading the axis matter, or only the learned posture? (R-148)</h2>",
            "<p class='mut'>" + html.escape(s.get("ledger_note", "")) + "</p>",
            f"<p>The five frozen ORIENT endpoints on eight fresh rotation-only ×1.5 manifests ({s['policies']['joint']['cases']} cases per policy), with their two reset features "
            "as trained, sign-reversed, or set to zero so that only the learned constant posture remains. Nothing was trained.</p>",
            bars(qn, {"joint": q["joint"], "zero": q["zero"], "factual": q["factual"], "reversed": q["reversed"]}, "Fresh rotated resets: sustained success by reset inclination quartile"),
            table(["contrast (five endpoints × eight manifests, 95% interval, 4 df)", "estimate"],
                  [["as trained − sign-reversed (registered, threshold +%.2f): %s" % (pr["threshold"], pr["verdict"]), line(pr)],
                   ["as trained − zeroed: what reading the axis adds (Holm p %.3f)" % sec["factual_minus_zero"]["holm"]["p_holm"], line(sec["factual_minus_zero"])],
                   ["zeroed − JOINT: what the constant posture adds (Holm p %.3f)" % sec["zero_minus_joint"]["holm"]["p_holm"], line(sec["zero_minus_joint"])],
                   ["as trained − JOINT (replication of R-142's primary on fresh cases)", line(s["factual_minus_joint"])]]),
            f"<p>Sustained success: JOINT {s['joint']:.3f}; features zeroed {s['variants']['zero']:.3f}; as trained {s['variants']['factual']:.3f}; sign-reversed {s['variants']['reversed']:.3f}.</p>",
            table(["endpoint (case-level 95% interval)", "as trained − reversed", "as trained − zeroed", "zeroed − JOINT"], rows),
            "<p class='mut'>Reversing a feature is outside what training saw, so the first contrast bounds the response to orientation from above; the second is the reading's own contribution.</p>"]


def page(a: dict, b: dict, extra: dict | None = None) -> str:
    deg = [x * 57.29578 for x in b["inclination_quartile_edges_rad"]]
    qn = [f"lowest (< {deg[0]:.0f}°)", f"{deg[0]:.0f}–{deg[1]:.0f}°", f"{deg[1]:.0f}–{deg[2]:.0f}°", f"steepest (> {deg[2]:.0f}°)"]
    q = b["by_inclination_quartile"]
    arms, pa, pb = a["arms"], a["primary"], b["primary"]
    slow = lambda arm: arms[arm]["transitions_mean_per_endpoint"]["persistent_slow"]      # noqa: E731
    h = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
         "<title>R-142 archive audits</title><style>",
         ":root{--bg:#fff;--fg:#1b1b1b;--mut:#666;--line:#ddd}@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eaeaea;--mut:#a0a0a0;--line:#3a3a3a}}",
         "body{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px}",
         "h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}.mut{color:var(--mut)}.tw{overflow-x:auto}",
         "table{border-collapse:collapse;font-size:.9rem;margin:.6rem 0}th,td{border:1px solid var(--line);padding:4px 8px;text-align:right}th:first-child,td:first-child{text-align:left}",
         "svg{width:100%;height:auto}.t{font-size:13px;fill:var(--fg)}.a{font-size:11px;fill:var(--mut)}.v{font-size:10px;fill:var(--fg)}.g{stroke:var(--line)}",
         "figure{margin:1rem 0}figcaption{font-size:.85rem;color:var(--mut)}.k{margin-right:14px;white-space:nowrap}.k i{display:inline-block;width:10px;height:10px;margin-right:5px}",
         "</style></head><body>",
         "<h1>Where the capture module helps, and where it does not</h1>",
         "<p>Follow-ups to the capture study R-142. The first two sections audit its archived confirmation cells (12 rotation-only ×1.5 manifests, 1,536 cases per policy); "
         "their registered contrasts are <b>inconclusive</b> and the tables below them are descriptive. Later sections say what they read. Archived cells carry no video.</p>",
         "<h2>Success by how steeply the pen starts inclined (R-144, D-099)</h2>",
         bars(qn, {k: q[k] for k in ("joint", "time", "orient")}, "Rotated resets: sustained success by reset inclination quartile"),
         "<p>The time-only schedule helps at low and moderate inclination. The orientation-reading arm adds its gain in the third quartile. "
         "Neither arm moves the steepest quartile, where every policy stays near 0.15 to 0.18.</p>",
         table(["contrast by inclination quartile (five blocks, 95% t interval)"] + qn,
               [[name] + [iv(r["mean"], r["ci95"]) for r in q[key]] for key, name in
                (("orient_minus_time", "ORIENT − TIME"), ("orient_minus_joint", "ORIENT − JOINT"), ("time_minus_joint", "TIME − JOINT"))]),
         f"<p><b>Registered contrast.</b> ORIENT − TIME in the upper minus the lower inclination half of three total-rotation strata: "
         f"{iv(pb['mean'], pb['ci95'])} against a threshold of +{pb['threshold']:.2f}. Block values: "
         + ", ".join(f"{v:+.3f}" for v in pb["block_values"]) + ". The interval contains zero and the threshold. "
         f"In the upper halves ORIENT − TIME is {iv(b['orient_minus_time_by_half']['upper']['mean'], b['orient_minus_time_by_half']['upper']['ci95'])}; "
         f"in the lower halves {iv(b['orient_minus_time_by_half']['lower']['mean'], b['orient_minus_time_by_half']['lower']['ci95'])}.</p>",
         "<p class='mut'>Strata and halves were fixed from placement vectors before any outcome was read. The quartile table is not adjusted for multiplicity "
         "and is effect modification in one archive, not a causal claim about inclination.</p>",
         "<h2>Turnover in the persistently slow cases (R-143, D-098)</h2>",
         f"<p>{a['cohort_cases']} of {a['cases']} frozen-JOINT episodes are persistently slow: held, centred, rolling too slowly. "
         "The count barely changes with capture, but the cases do.</p>",
         table(["of JOINT's 288 slow cases, mean per endpoint", "still slow", "succeed", "other failure", "other cases that become slow", "of those, JOINT successes"],
               [[NAMES[arm], f"{slow(arm)['persistent_slow']:.0f}", f"{slow(arm)['success']:.0f}",
                 f"{arms[arm]['left_slow_mean'] - slow(arm)['success']:.0f}", f"{arms[arm]['entered_slow_mean']:.0f}",
                 f"{arms[arm]['entered_slow_from']['success']:.0f}"] for arm in ("time", "orient")]),
         "<p>More than half the cohort leaves the slow label under either arm, the time-only control included, and a similar number of other cases enter it. "
         "The cohort was selected on one noisy JOINT sample, so these exits are not rescue; only the contrast between the two arms is interpretable.</p>",
         f"<p><b>Registered contrast.</b> ORIENT − TIME sustained success inside the cohort: {iv(pa['mean'], pa['ci95'])} against a threshold of +{pa['threshold']:.2f}. Block values: "
         + ", ".join(f"{v:+.3f}" for v in pa["block_values"]) + ". Outside the cohort the same contrast is "
         f"{iv(a['orient_minus_time_outside_cohort']['mean'], a['orient_minus_time_outside_cohort']['ci95'])}, so the cohort shows no distinct effect.</p>",
         ]
    extra = extra or {}
    for key, section in (("r147", section_ppo), ("r146", section_limiter), ("r148", section_sign)):
        if key in extra:
            h += section(extra[key])
    h += ["<p class='mut'>Sources: the <code>r14*_summary.json</code> files beside this page. "
          "Code: <code>lares/envs/isaac_pen_spin/capture_archive_audit.py</code>, <code>capture_module.py</code>.</p>", "</body></html>"]
    return "\n".join(h)


def main() -> None:
    cfg = load_yaml(os.path.join(ROOT, "config", "shadowhand_spin_stages.yaml"))["research_protocols"]
    src = {"r143": cfg["capture_slow_turnover"]["log_dir"], "r144": cfg["capture_inclination_benefit"]["log_dir"],
           "r146": cfg["capture_bound_occupancy"]["log_dir"], "r147": cfg["steep_ppo_feasibility"]["log_dir"], "r148": cfg["capture_axis_sign"]["log_dir"]}
    os.makedirs(OUT, exist_ok=True)
    data = {}
    for tag, d in src.items():
        path = os.path.join(ROOT, d, "summary.json")
        if not os.path.exists(path):
            if tag in ("r143", "r144"):
                raise SystemExit(f"{path} is missing")
            continue
        with open(path, encoding="utf-8") as f:
            data[tag] = json.load(f)
        if tag == "r148" and not os.path.exists(os.path.join(ROOT, d, "research_result.recorded")):
            data[tag]["ledger_note"] = ("Status: the run is complete and matches its approved protocol, but its result is not yet recorded in the research ledger "
                                        "and no verdict or decision exists for it. Read the numbers as unreviewed.")
        if data[tag].get("verdict") == "inconclusive" and "missing" in data[tag]:
            del data[tag]
            continue
        shutil.copyfile(path, os.path.join(OUT, f"{tag}_summary.json"))
    shutil.copyfile(os.path.join(ROOT, src["r143"], "cohort.json"), os.path.join(OUT, "r143_cohort.json"))
    shutil.copyfile(os.path.join(ROOT, src["r144"], "strata.json"), os.path.join(OUT, "r144_strata.json"))
    with open(os.path.join(OUT, "report.html"), "w", encoding="utf-8") as f:
        f.write(page(data["r143"], data["r144"], {k: v for k, v in data.items() if k not in ("r143", "r144")}))
    print(os.path.relpath(os.path.join(OUT, "report.html"), ROOT))


if __name__ == "__main__":
    main()

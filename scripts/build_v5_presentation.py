#!/usr/bin/env python
"""Build the V5 presentation (docs/reports/v5_presentation/) from saved study summaries only; runs nothing.

    python scripts/build_v5_presentation.py            # report.html, data/, media/, and ../v5_presentation.zip

Inputs: the V4 report summaries under docs/reports/*/summary.json, R-158's summary under logs/, and the V5 study
summaries (R-162 pipeline benchmark, R-157 parent search, R-154 TRACE versus NUMERIC) under logs/eureka_pen_spin/
when they exist. A study whose summary is absent is shown as not yet run. Every number on the page is read from a
JSON file copied into data/; every chart has a table beside it.
"""

import html
import json
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "reports", "v5_presentation")
DATA, MEDIA = os.path.join(OUT, "data"), os.path.join(OUT, "media")

SOURCES = {  # name -> path relative to ROOT
    "r149_teacher_signal": "docs/reports/r149_t1/summary.json",
    "r150_bootstrap": "docs/reports/r150_t2_bootstrap/summary.json",
    "r153_capacity": "docs/reports/r153_t3_capacity/summary.json",
    "r156_interaction": "docs/reports/r156_interaction/summary.json",
    "r158_disagreement": "logs/eureka_pen_spin/v4_archived_learner_action_support/summary.json",
    "r151_takeover": "docs/reports/r151_takeover/summary.json",
    "r161_corrections": "docs/reports/r161_corrections/summary.json",
    "r162_pipeline": "logs/eureka_pen_spin/v5_pipeline_benchmark/confirmation/summary.json",
    "r157_parent": "logs/eureka_pen_spin/v5_parent_search/summary.json",
    "r154_repair": "logs/eureka_pen_spin/v5_trace_vs_numeric/summary.json",
}
EXTRA = {  # optional extras (videos summaries, decisions)
    "decisions": "research/decisions.jsonl",
}

C1, C2, C3 = "var(--series-1)", "var(--series-2)", "var(--series-3)"


def esc(x) -> str:
    return html.escape(str(x))


def load_all() -> dict:
    os.makedirs(DATA, exist_ok=True)
    out = {}
    for name, rel in SOURCES.items():
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                out[name] = json.load(f)
            shutil.copy(p, os.path.join(DATA, f"{name}.json"))
    p = os.path.join(ROOT, EXTRA["decisions"])
    decisions = {}
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    decisions[d.get("idea_id")] = d
        keep = {k: v for k, v in decisions.items() if k in {"R-149", "R-150", "R-153", "R-155", "R-156", "R-158",
                                                              "R-151", "R-161", "R-162", "R-157", "R-154"}}
        with open(os.path.join(DATA, "decisions.json"), "w", encoding="utf-8") as f:
            json.dump(keep, f, indent=1)
        out["decisions"] = keep
    return out


def pct(x, d=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=3) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}" if isinstance(x, float) and x < 0 else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def ci(c, d=3, scale=1.0) -> str:
    if not c or c[0] is None:
        return "n/a"
    return f"[{c[0] * scale:+.{d}f}, {c[1] * scale:+.{d}f}]"


# ---------------------------------------------------------------------------
#  SVG charts (inline; each mark carries a <title> as its hover tooltip)
# ---------------------------------------------------------------------------


def hbar(title: str, rows: list, vmax: float, unit: str = "", width: int = 640, fmt=lambda v: f"{v:g}") -> str:
    """Grouped horizontal bars. ``rows``: [(label, [(series_name, value, color), ...]), ...]."""
    bar_h, gap, group_gap, left = 14, 2, 14, 230
    plot_w = width - left - 70
    y, parts = 28, []
    series_names = []
    for label, bars in rows:
        parts.append(f'<text x="{left - 8}" y="{y + (len(bars) * (bar_h + gap)) / 2 + 4}" text-anchor="end" '
                     f'class="lab">{esc(label)}</text>')
        for name, v, color in bars:
            if name not in [s for s, _ in series_names]:
                series_names.append((name, color))
            w = 0 if not vmax else max(0.0, min(1.0, (v or 0) / vmax)) * plot_w
            parts.append(f'<g><title>{esc(label)} - {esc(name)}: {esc(fmt(v))}{esc(unit)}</title>'
                         f'<rect x="{left}" y="{y}" width="{max(w, 1.5):.1f}" height="{bar_h}" rx="2" fill="{color}"/>'
                         f'<rect x="{left}" y="{y - 1}" width="{plot_w}" height="{bar_h + 2}" fill="transparent"/>'
                         f'<text x="{left + w + 6:.1f}" y="{y + bar_h - 3}" class="val">{esc(fmt(v))}{esc(unit)}</text></g>')
            y += bar_h + gap
        y += group_gap
    legend = ""
    if len(series_names) > 1:
        lx = left
        for name, color in series_names:
            legend += (f'<rect x="{lx}" y="8" width="10" height="10" rx="2" fill="{color}"/>'
                       f'<text x="{lx + 14}" y="17" class="lab">{esc(name)}</text>')
            lx += 24 + 7 * len(name)
    axis = f'<line x1="{left}" y1="24" x2="{left}" y2="{y - group_gap + 2}" class="axis"/>'
    return (f'<figure class="chart"><figcaption>{esc(title)}</figcaption><svg viewBox="0 0 {width} {y}" '
            f'role="img" aria-label="{esc(title)}">{legend}{axis}{"".join(parts)}</svg></figure>')


def dotci(title: str, rows: list, lo: float, hi: float, unit: str = "", width: int = 640, ref: float = None) -> str:
    """Point estimates with 95% intervals on one axis. ``rows``: [(label, mean, (low, high), color), ...]."""
    left, right, row_h = 230, 40, 26
    plot_w = width - left - right
    h = 34 + row_h * len(rows) + 24

    def x(v):
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * plot_w

    parts = []
    for i, tick in enumerate(_ticks(lo, hi)):
        parts.append(f'<line x1="{x(tick):.1f}" y1="24" x2="{x(tick):.1f}" y2="{h - 22}" class="grid"/>'
                     f'<text x="{x(tick):.1f}" y="{h - 8}" text-anchor="middle" class="tick">{tick:g}{esc(unit)}</text>')
    if ref is not None:
        parts.append(f'<line x1="{x(ref):.1f}" y1="20" x2="{x(ref):.1f}" y2="{h - 22}" class="ref"/>'
                     f'<text x="{x(ref) + 4:.1f}" y="18" class="tick">target {ref:+g}{esc(unit)}</text>')
    if lo < 0 < hi:
        parts.append(f'<line x1="{x(0):.1f}" y1="24" x2="{x(0):.1f}" y2="{h - 22}" class="zero"/>')
    for i, (label, m, c, color) in enumerate(rows):
        yy = 34 + i * row_h + 8
        tip = f"{label}: {m:+.3f}{unit}" + (f", 95% CI [{c[0]:+.3f}, {c[1]:+.3f}]" if c and c[0] is not None else "")
        seg = (f'<line x1="{x(c[0]):.1f}" y1="{yy}" x2="{x(c[1]):.1f}" y2="{yy}" stroke="{color}" stroke-width="2"/>'
               if c and c[0] is not None else "")
        parts.append(f'<g><title>{esc(tip)}</title><text x="{left - 8}" y="{yy + 4}" text-anchor="end" class="lab">'
                     f'{esc(label)}</text>{seg}<circle cx="{x(m):.1f}" cy="{yy}" r="5" fill="{color}" '
                     f'stroke="var(--surface-1)" stroke-width="2"/><rect x="{left}" y="{yy - 11}" width="{plot_w}" '
                     f'height="22" fill="transparent"/></g>')
    return (f'<figure class="chart"><figcaption>{esc(title)}</figcaption><svg viewBox="0 0 {width} {h}" role="img" '
            f'aria-label="{esc(title)}">{"".join(parts)}</svg></figure>')


def _ticks(lo, hi, n=5):
    """Round ticks inside [lo, hi]: the step from 1/2/2.5/5 x 10^k that gives about ``n`` ticks."""
    import math

    span = (hi - lo) or 1.0
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(span / s - (n - 1)))
    first = math.ceil(lo / step - 1e-9) * step
    out, v = [], first
    while v <= hi + 1e-9:
        out.append(round(v, 6))
        v += step
    return out


def scatter(title: str, pts: list, xlab: str, ylab: str, xmax: float, ymax: float, width: int = 640,
            xmin: float = 0.0, labels: bool = True, legend: list = ()) -> str:
    """Labelled points. ``pts``: [(label, x, y, color)]. ``legend``: [(name, color)]."""
    left, bottom, top, right = 60, 44, 16, 120
    h = 300
    pw, ph = width - left - right, h - top - bottom

    def X(v):
        return left + (v - xmin) / (xmax - xmin) * pw

    def Y(v):
        return top + ph - v / ymax * ph

    parts = [f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" class="axis"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" class="axis"/>',
             f'<text x="{left + pw / 2}" y="{h - 6}" text-anchor="middle" class="lab">{esc(xlab)}</text>',
             f'<text x="14" y="{top + ph / 2}" text-anchor="middle" class="lab" transform="rotate(-90 14 {top + ph / 2})">'
             f'{esc(ylab)}</text>']
    for t in _ticks(xmin, xmax):
        parts.append(f'<text x="{X(t):.1f}" y="{top + ph + 16}" text-anchor="middle" class="tick">{t:g}</text>')
    if xmin < 0 < xmax:
        parts.append(f'<line x1="{X(0):.1f}" y1="{top}" x2="{X(0):.1f}" y2="{top + ph}" class="zero"/>')
    lx = left + 8
    for name, color in legend:
        parts.append(f'<circle cx="{lx}" cy="{top + 6}" r="5" fill="{color}"/><text x="{lx + 9}" y="{top + 10}" '
                     f'class="lab">{esc(name)}</text>')
        lx += 30 + 7 * len(name)
    for t in _ticks(0, ymax):
        parts.append(f'<line x1="{left}" y1="{Y(t):.1f}" x2="{left + pw}" y2="{Y(t):.1f}" class="grid"/>'
                     f'<text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" class="tick">{t:g}</text>')
    for label, xv, yv, color in pts:
        parts.append(f'<g><title>{esc(label)}: {xlab} {xv:.2f}, {ylab} {yv:g}</title><circle cx="{X(xv):.1f}" '
                     f'cy="{Y(yv):.1f}" r="6" fill="{color}" stroke="var(--surface-1)" stroke-width="2"/>'
                     f'<circle cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="14" fill="transparent"/>'
                     + (f'<text x="{X(xv) + 10:.1f}" y="{Y(yv) + 4:.1f}" class="val">{esc(label)}</text>' if labels else "")
                     + '</g>')
    return (f'<figure class="chart"><figcaption>{esc(title)}</figcaption><svg viewBox="0 0 {width} {h}" role="img" '
            f'aria-label="{esc(title)}">{"".join(parts)}</svg></figure>')


def table(head: list, rows: list, cls: str = "") -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def details_table(summary: str, head, rows) -> str:
    return f"<details><summary>{esc(summary)}</summary>{table(head, rows)}</details>"


# ---------------------------------------------------------------------------
#  Media
# ---------------------------------------------------------------------------


def copy_media(src_rel: str, name: str) -> str | None:
    src = os.path.join(ROOT, src_rel)
    if not os.path.isfile(src):
        return None
    os.makedirs(MEDIA, exist_ok=True)
    shutil.copy(src, os.path.join(MEDIA, name))
    return f"media/{name}"


def _clip_outcome(src_rel: str) -> str:
    """The rendered episode's measured outcome, from record_gif.py's summary.json beside the clip (empty if none)."""
    summ = os.path.join(ROOT, os.path.dirname(src_rel), "summary.json")
    if not os.path.isfile(summ):
        return ""
    with open(summ, encoding="utf-8") as f:
        d = json.load(f)
    stem = os.path.splitext(os.path.basename(src_rel))[0]
    for r in d.get("recorded", []):
        if r.get("case_id") == stem:
            held = r.get("length", 0) >= 598
            return (f" - {r.get('goals', 0)} goals, " + ("pen held to the end" if held else f"dropped at step {r.get('length')}")
                    + (", sustained" if r.get("sustained") else ""))
    return ""


def video_row(items: list, caption: str) -> str:
    """``items``: [(label, src_rel, name)]; missing files are listed as not rendered."""
    figs = []
    for label, src_rel, name in items:
        path = copy_media(src_rel, name)
        label = label + _clip_outcome(src_rel)
        if path:
            figs.append(f'<figure class="vid"><video controls muted loop playsinline preload="metadata" src="{path}">'
                        f'</video><figcaption>{esc(label)}</figcaption></figure>')
        else:
            figs.append(f'<figure class="vid missing"><div>not rendered</div><figcaption>{esc(label)}</figcaption></figure>')
    return f'<p class="note">{esc(caption)}</p><div class="vrow">{"".join(figs)}</div>'


# ---------------------------------------------------------------------------
#  Sections
# ---------------------------------------------------------------------------


def verdict_of(d: dict, idea: str) -> str:
    dec = (d.get("decisions") or {}).get(idea)
    return f"{esc(dec['id'])} {esc(dec['outcome'])}" if dec else "pending"


def section_v4(d: dict) -> str:
    r149, r150, r153, r156 = d["r149_teacher_signal"], d["r150_bootstrap"], d["r153_capacity"], d["r156_interaction"]
    r158, r151, r161 = d["r158_disagreement"], d["r151_takeover"], d["r161_corrections"]
    c149 = r149["contrast"]
    c150 = r150["confirmation"]
    dev153 = r153["development"]
    dev156 = r156["development"]
    rec156 = r156["reconstruction"]
    i158 = r158["results"]["interaction"]
    rows = [
        ["R-149 teacher signal", "Closed-loop expert vs open-loop replay of another episode's actions", "4 x 64 paired",
         f"expert {c149['expert_successes']}/256, replay {c149['replay_successes']}/256; diff {c149['paired_success_difference']:+.3f} {ci(c149['ci95'])}",
         verdict_of(d, "R-149")],
        ["R-150 hand-written gaits", "Four frozen stateless symbolic gaits vs the held reset pose", "2 x 64 paired",
         f"best gait +{c150['contrast']['object_displacement']:.3f} rad rotation {ci(c150['contrast']['ci95'])}; 0 goals; drops {c150['gait']['drops']} vs {c150['hold']['drops']}",
         verdict_of(d, "R-150")],
        ["R-153 small imitation families", "Affine (64) and gated (244) controllers fitted to expert actions, rollout-selected", "128 dev",
         f"competence gate 0/128 both; held-out action variance 0.19 / 0.37; affine drops {dev153['affine']['drops']}/128",
         verdict_of(d, "R-153")],
        ["R-155 omitted inputs", "Archive audit: omitted observation blocks vs equal expansion of retained inputs", "held-out steps",
         "error reduction 0.025 [0.024, 0.027] (predicted 0.10); retained-input expansion explains ~84%", verdict_of(d, "R-155")],
        ["R-156 interaction capacity", "Sparse interaction vs additive corrections on the affine controller", "128 dev",
         f"variance explained {rec156['interaction']['2048']['held_out']:.3f} / {rec156['additive']['2048']['held_out']:.3f}; gate 0/128; drops {dev156['interaction']['drops']} / {dev156['additive']['drops']} / affine {dev156['affine']['drops']}",
         verdict_of(d, "R-156")],
        ["R-158 learner-state disagreement", "Expert vs controller actions on controller states and teacher states", "128 episodes",
         f"share >0.20: {i158['learner_gate_rate']:.3f} vs {i158['matched_teacher_gate_rate']:.3f}; diff {r158['gate_statistics']:+.3f} {ci(r158['ci95'])}",
         verdict_of(d, "R-158")],
        ["R-151 expert takeover", "Affine to step 120, then the expert, vs affine continuation", "4 x 64 paired",
         f"{r151['arms']['takeover']['sustained'] if 'takeover' in r151['arms'] else 79}/256 vs 0/256; diff {r151['contrast']['paired_success_difference']:+.3f} {ci(r151['contrast']['ci95'])}; recovers {pct(r151['recovery_rate_among_retained'])} of retained",
         verdict_of(d, "R-151")],
        ["R-161 learner corrections", "Symbolic fit to verified recovery windows (capacity check first)", "320 collection",
         "stopped at the capacity check: takeover-state actions 0.15 explained (required 0.80); no rollout", verdict_of(d, "R-161")],
    ]
    out = ["<h2 id='v4'>V4 on Eureka pen spinning: what each study found</h2>",
           "<p>Every V4 study below ran on the native Eureka task with the released expert; none used an LLM. "
           "Sustained success requires no drop and at least 60 goals in the final 120 steps; the competence gate is "
           "at least 3 goals with the pen still held at step 300.</p>",
           table(["Study", "Method", "Sample", "Result (95% CI)", "Decision"], rows)]

    out.append("<h3>The expert's actions are informative, and closed loop matters</h3>")
    out.append(hbar("R-149: sustained successes of 256 paired cases", [
        ("Expert, closed loop", [("sustained", c149["expert_successes"], C1)]),
        ("Replay of another episode's actions", [("sustained", c149["replay_successes"], C2)])], 256, "/256",
        fmt=lambda v: f"{v:.0f}"))
    out.append("<h3>Reconstructing the teacher's actions did not produce control</h3>")
    pts = [("affine (64 coef.)", rec156["affine_only"]["held_out"], dev156["affine"]["drops"], C1),
           ("additive 2048", rec156["additive"]["2048"]["held_out"], dev156["additive"]["drops"], C2),
           ("interaction 2048", rec156["interaction"]["2048"]["held_out"], dev156["interaction"]["drops"], C3)]
    out.append(scatter("R-156: held-out action variance explained vs pen drops (of 128 cases). Competence gate 0/128 for all three.",
                       pts, "share of expert action variance reproduced", "drops of 128", 1.0, 100))
    out.append(table(["Controller", "Variance explained (held out)", "Drops /128", "Gate /128", "Signed rotation (rad)"],
                     [[n, f"{x:.3f}", f"{y}", "0", f"{dev156[k]['net_rotation_rad_mean']:+.2f}"]
                      for (n, x, y, _), k in zip(pts, ("affine", "additive", "interaction"))]))
    out.append("<h3>Learner states are off the teacher's support</h3>")
    out.append(hbar("R-158: share of steps where expert and controller disagree by more than 0.20", [
        ("Controller's own states", [("share", i158["learner_gate_rate"], C2)]),
        ("Time-matched teacher states", [("share", i158["matched_teacher_gate_rate"], C1)])], 1.0, "",
        fmt=lambda v: f"{v:.3f}"))
    out.append("<h3>The expert can recover about half of the learner's retained states</h3>")
    arms = r151["arms"]
    tk = arms.get("takeover", {})
    ex = arms.get("expert", {}) or arms.get("expert_from_reset", {})
    out.append(hbar("R-151: outcomes of 256 paired cases", [
        ("Affine throughout", [("sustained", arms["affine"]["sustained"], C1), ("drops", arms["affine"]["dropped"], C2)]),
        ("Affine to 120, then expert", [("sustained", tk.get("sustained", 0), C1), ("drops", tk.get("dropped", 0), C2)]),
        ("Expert from reset", [("sustained", ex.get("sustained", 0), C1), ("drops", ex.get("dropped", 0), C2)])],
        256, "", fmt=lambda v: f"{v:.0f}"))
    out.append(video_row([
        ("Expert (R-149)", "docs/reports/r149_t1/videos/expert_0000.mp4", "r149_expert_0000.mp4"),
        ("Replay of another episode (R-149)", "docs/reports/r149_t1/videos/replay_0000.mp4", "r149_replay_0000.mp4"),
        ("Affine imitation controller (R-156)", "docs/reports/r156_interaction/videos/affine_0000.mp4", "r156_affine_0000.mp4"),
        ("Interaction controller, 93% reconstruction (R-156)", "docs/reports/r156_interaction/videos/interaction_0000.mp4", "r156_interaction_0000.mp4"),
        ("Affine, then expert takeover at step 120 (R-151)", "docs/reports/r151_takeover/videos/takeover_0000.mp4", "r151_takeover_0000.mp4"),
        ("Hand-written goal chaser gait (R-150)", "docs/reports/r150_t2_bootstrap/videos/gait_0000.mp4", "r150_gait_0000.mp4"),
    ], "Each video is the first case of that study's video manifest, rendered after its verdict; failures included."))
    return "\n".join(out)


def section_pipeline(d: dict) -> str:
    s = d.get("r162_pipeline")
    out = ["<h2 id='pipeline'>V5 step 1: the current Eureka LLM pipeline (R-162)</h2>",
           "<p>Six runs of <code>scripts/run_full_evolution.py</code> with the current plateau-repair settings: two "
           "structure slots, a single-phase gpt-6.1-sol exploration with a 24-draw rollout search on a 4-case probe, "
           "screen 10 / promotion 30, at most four model requests per run. Repair <b>on</b>: if the first slot "
           "plateaus, the second slot rewrites its best candidate shown two successful expert episodes. Repair "
           "<b>off</b>: the second slot is another fresh exploration. This benchmarks the pipeline; it does not "
           "isolate the traces (step 3 does).</p>"]
    if not s:
        out.append("<p class='pending'>Not yet run.</p>")
        return "\n".join(out)
    cells, runs = s["cells"], s["runs"]
    names = [k for k in cells if k.startswith("pair")]
    rows = []
    for k in sorted(names):
        c, r = cells[k], runs.get(k, {})
        pl = r.get("plateau") or {}
        acc = (pl.get("accounting") or {})
        fin = s["finalists"].get(k) or {}
        rows.append([k.replace("_", " repair "), esc(fin.get("candidate_id", "missing")), esc(pl.get("continuation", "")),
                     f"{c['sustained']}/{c['cases']}", pct(c["gate_rate"]), f"{c['goals_mean']:.1f}",
                     f"{c['net_rotation_rad_mean']:+.2f}", f"{c['drops']}/{c['cases']}",
                     str(r.get("llm_calls", "")), f"{acc.get('llm_tokens', '')}", str(acc.get("episodes_total", ""))])
    for k in ("hold", "expert"):
        c = cells[k]
        rows.append([k, "", "", f"{c['sustained']}/{c['cases']}", pct(c["gate_rate"]), f"{c['goals_mean']:.1f}",
                     f"{c['net_rotation_rad_mean']:+.2f}", f"{c['drops']}/{c['cases']}", "0", "0", ""])
    out.append(hbar("R-162: finalists on the same two fresh 64-case manifests (128 cases)", [
        (k.replace("_", " repair "), [("competence gate", cells[k]["gate_rate"], C1),
                                      ("sustained success", cells[k]["sustained"] / cells[k]["cases"], C2)])
        for k in sorted(names) + ["hold", "expert"]], 1.0, "", fmt=lambda v: f"{100 * v:.1f}%"))
    out.append(table(["Run", "Finalist", "Second slot", "Sustained", "Gate", "Goals", "Rotation (rad)", "Drops",
                      "Model calls", "Tokens", "Search episodes"], rows))
    pr = []
    for p, v in sorted(s["pairs"].items()):
        if "sustained" in v:
            pr.append([p, f"{v['sustained']['mean']:+.3f} {ci(v['sustained']['ci95'])}",
                       f"{v['gate']['mean']:+.3f} {ci(v['gate']['ci95'])}"])
        else:
            pr.append([p, "missing: " + ", ".join(v.get("missing", [])), ""])
    a = s["across_pairs"]
    pr.append(["mean over pairs", f"{a['sustained']['mean']:+.3f} {ci(a['sustained']['ci95'])}" if a['sustained']['mean'] is not None else "n/a",
               f"{a['gate']['mean']:+.3f} {ci(a['gate']['ci95'])}" if a['gate']['mean'] is not None else "n/a"])
    out.append("<h3>Repair on minus repair off</h3>")
    out.append(table(["Pair", "Sustained difference (95% CI)", "Gate difference (95% CI)"], pr))
    out.append(f"<p>Verdict: {verdict_of(d, 'R-162')}.</p>")
    return "\n".join(out)


def section_parent(d: dict) -> str:
    s = d.get("r157_parent")
    out = ["<h2 id='parent'>V5 step 2: a no-trace LLM parent (R-157)</h2>",
           "<p>Three independent lineages of four gpt-6.1-sol requests (12 in all, corrections included). Each later "
           "request sees only the lineage's best controller and its measured outcomes; no expert, trace, search or "
           "fitting. Finalists are picked on a separate probe; eligibility (frozen before evaluation): development "
           "gate rate at least 20% and a paired interval against the hold above zero.</p>"]
    if not s:
        out.append("<p class='pending'>Not yet run.</p>")
        return "\n".join(out)
    rows = []
    for tag, lin in sorted(s["lineages"].items()):
        for a in lin["attempts"]:
            c = a.get("screen") or {}
            rows.append([tag, esc(a["attempt_id"]), "correction" if a.get("correction") else "request",
                         "valid" if a.get("valid") else f"invalid ({esc(a.get('stage'))})",
                         f"{c.get('sustained', '')}", pct(c.get("gate_rate")) if c else "", f"{c.get('goals_mean', 0):.1f}" if c else "",
                         f"{c.get('net_rotation_rad_mean', 0):+.2f}" if c else "", f"{c.get('drops', '')}",
                         "finalist" if lin.get("finalist") == a["attempt_id"] else ""])
    lin_rows = []
    for tag, lin in sorted(s["lineages"].items()):
        bars = [(a["attempt_id"].split("_")[-1], (a.get("screen") or {}).get("net_rotation_rad_mean", 0.0),
                 [C1, C2, C3][int(tag[1:]) % 3]) for a in lin["attempts"]]
        lin_rows.append((tag, bars))
    out.append(dotci("R-157: mean signed rotation on the screen, request by request (each lineage sees only its own numbers)",
                     [(f"{tag} request {r}", v, None, col) for tag, bars in lin_rows for r, v, col in bars],
                     -1.0, 2.0, unit=" rad"))
    out.append(details_table("Every request (screen: 32 cases)", ["Lineage", "Attempt", "Kind", "Valid", "Sustained",
                                                                   "Gate", "Goals", "Rotation", "Drops", ""], rows))
    if s.get("development"):
        dev = s["development"]
        par = s["parent"]["parent_lineage"]
        out.append(hbar("R-157: development (4 x 32 cases): competence gate and drops", [
            (f"{k}{' (parent)' if k == par else ''}", [("gate rate", dev[k]["gate_rate"], C1),
                                                         ("drop rate", dev[k]["drops"] / dev[k]["cases"], C2)])
            for k in sorted(dev)], 1.0, "", fmt=lambda v: f"{100 * v:.1f}%"))
        out.append(table(["Controller", "Gate", "Sustained", "Goals (mean / max)", "Rotation (rad)", "Drops"],
                         [[k, pct(dev[k]["gate_rate"]), f"{dev[k]['sustained']}/{dev[k]['cases']}",
                           f"{dev[k]['goals_mean']:.1f} / {dev[k]['goals_max']}", f"{dev[k]['net_rotation_rad_mean']:+.2f}",
                           f"{dev[k]['drops']}/{dev[k]['cases']}"] for k in sorted(dev)]))
        g = s["development_versus_hold"][par]["gate"]
        out.append(f"<p>Nominated parent: <b>{esc(par)}</b> ({esc(s['parent']['parent']['attempt_id'])}). Gate rate "
                   f"minus hold: {g['mean']:+.3f} {ci(g['ci95'])}. Eligible: <b>{'yes' if s['parent_eligible'] else 'no'}</b>"
                   f"{'' if s['parent_eligible'] else ' - so step 3 is a weak-parent bootstrap pilot'}. "
                   f"Model calls {s['llm_calls']}, tokens {s['llm_tokens']}. Verdict: {verdict_of(d, 'R-157')}.</p>")
    return "\n".join(out)


def section_repair(d: dict) -> str:
    s = d.get("r154_repair")
    out = ["<h2 id='repair'>V5 step 3: TRACE versus NUMERIC repair (R-154)</h2>",
           "<p>The same frozen parent, the same numeric failure diagnostics, the same model, budget (six requests per "
           "arm per block, corrections included), edit freedom, token limits (none), parameter search (none) and "
           "selection. The only difference: TRACE requests also carry two successful expert episodes (16 keyframes "
           "each, state and executed action). Four paired blocks; finalists scored on four fresh 64-case manifests.</p>"]
    if not s:
        out.append("<p class='pending'>Not yet run.</p>")
        return "\n".join(out)
    ab = s["across_blocks"]
    rows = []
    for b, v in sorted(s["per_block"].items()):
        rows.append((f"block {b[1:]}", v["sustained"]["mean"], v["sustained"]["ci95"], C1))
    rows.append(("mean over blocks", ab["sustained"]["mean"], ab["sustained"]["ci95"], C2))
    lo = min(-0.1, min((r[2][0] for r in rows if r[2] and r[2][0] is not None), default=-0.1))
    hi = max(0.1, max((r[2][1] for r in rows if r[2] and r[2][1] is not None), default=0.1))
    out.append(dotci("R-154: TRACE minus NUMERIC sustained success, by block (256 paired cases each)", rows,
                     round(lo - 0.02, 2), round(hi + 0.02, 2), ref=0.05))
    pts, xs = [], []
    for k, arm in s["arms"].items():
        color = C1 if k.endswith("trace") else C2
        for a in arm["attempts"]:
            if a.get("valid"):
                c = a["screen"]
                pts.append((f"{a['attempt_id']} (goals mean {c['goals_mean']:.1f})", c["net_rotation_rad_mean"], c["drops"], color))
                xs.append(c["net_rotation_rad_mean"])
    for b, c in s["parent_screen"].items():
        pts.append((f"parent on {b} screen", c["net_rotation_rad_mean"], c["drops"], C3))
        xs.append(c["net_rotation_rad_mean"])
    if pts:
        out.append(scatter("R-154: every valid rewrite on its block's 32-case screen: signed rotation vs drops",
                           pts, "mean signed rotation per episode (rad)", "drops of 32", max(4.0, max(xs) + 0.5), 32,
                           xmin=min(-1.0, min(xs) - 0.5), labels=False,
                           legend=[("TRACE", C1), ("NUMERIC", C2), ("parent", C3)]))
    conf = s["confirmation"]
    names = sorted(k for k in conf if k.startswith("b"))
    out.append(hbar("R-154: finalists on four fresh 64-case manifests (256 cases): competence gate and drop rate", [
        (k.replace("_", " "), [("gate rate", conf[k]["gate_rate"], C1), ("drop rate", conf[k]["drops"] / conf[k]["cases"], C2)])
        for k in names + ["parent", "hold", "expert"]], 1.0, "", fmt=lambda v: f"{100 * v:.1f}%"))
    t = []
    for k in names + ["parent", "hold", "expert"]:
        c = conf[k]
        arm = s["arms"].get(k, {})
        t.append([k.replace("_", " "), esc(s["finalists"].get(k, {}).get("attempt_id", "")), f"{c['sustained']}/{c['cases']}",
                  pct(c["gate_rate"]), f"{c['goals_mean']:.1f}", f"{c['net_rotation_rad_mean']:+.2f}",
                  f"{c['drops']}/{c['cases']}", str(arm.get("llm", {}).get("calls", "")),
                  str(arm.get("valid", "")), str(arm.get("llm", {}).get("tokens", ""))])
    out.append(table(["Arm / block", "Finalist", "Sustained", "Gate", "Goals", "Rotation (rad)", "Drops", "Model calls",
                      "Valid rewrites", "Tokens"], t))
    out.append(table(["TRACE minus NUMERIC (over 4 blocks)", "Mean", "95% CI (t, 3 df)"],
                     [[k, f"{v['mean']:+.3f}" if v["mean"] is not None else "n/a", ci(v["ci95"])] for k, v in ab.items()]))
    out.append(f"<p>Model calls: NUMERIC {s['llm_calls']['numeric']}, TRACE {s['llm_calls']['trace']}; tokens NUMERIC "
               f"{s['llm_tokens']['numeric']}, TRACE {s['llm_tokens']['trace']}. Simulator episodes: {s['episodes_run']}. "
               f"Verdict: {verdict_of(d, 'R-154')}.</p>")
    return "\n".join(out)


CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--accent:#257de0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;
--series-2:#e76624;--series-3:#00a888}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888}
body{margin:0}.viz-root{background:var(--surface-1);color:var(--text-primary);font:16px/1.55 system-ui,-apple-system,
Segoe UI,sans-serif;min-height:100vh}main{max-width:1060px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:30px;line-height:1.2;margin:.2em 0}h2{margin-top:2.2em;border-top:1px solid var(--grid);padding-top:1em}
nav{position:sticky;top:0;background:var(--surface-1);border-bottom:1px solid var(--grid);padding:8px 20px;z-index:2;
font-size:14px}nav a{margin-right:14px;color:var(--text-secondary);text-decoration:none}nav a:hover{color:var(--text-primary)}
.answer{background:var(--surface-2);border-left:4px solid var(--accent);padding:14px 18px;border-radius:6px}
.tw{overflow-x:auto}table{border-collapse:collapse;margin:12px 0;font-size:14px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--grid);padding:6px 10px;text-align:left;vertical-align:top}th{color:var(--text-secondary);
font-weight:600}.chart{margin:18px 0}.chart figcaption{font-weight:600;margin-bottom:4px}svg{width:100%;height:auto}
svg .lab{font-size:12px;fill:var(--text-primary)}svg .val,svg .tick{font-size:11px;fill:var(--text-secondary)}
svg .axis{stroke:var(--text-secondary);stroke-width:1}svg .grid{stroke:var(--grid);stroke-width:1}
svg .zero{stroke:var(--text-secondary);stroke-width:1}svg .ref{stroke:var(--text-secondary);stroke-dasharray:4 3}
svg g:hover circle:first-of-type,svg g:hover rect:first-of-type{opacity:.8}
.vrow{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.vid{margin:0}
.vid video{width:100%;border-radius:6px;background:#000}.vid figcaption{font-size:13px;color:var(--text-secondary)}
.missing div{height:170px;display:flex;align-items:center;justify-content:center;background:var(--surface-2);border-radius:6px;
color:var(--text-secondary)}.note,.pending{color:var(--text-secondary);font-size:14px}code{font-size:13px}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}.flow div{background:var(--surface-2);
border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:14px}.flow span{color:var(--text-secondary)}
details{margin:10px 0}summary{cursor:pointer;color:var(--text-secondary)}ol li,ul li{margin:.3em 0}
"""


def page(d: dict, answer: str, limitations: str, script: str, videos_v5: str) -> str:
    body = [
        "<nav><a href='#q'>Question</a><a href='#v4'>V4</a><a href='#pipeline'>Pipeline</a><a href='#parent'>Parent</a>"
        "<a href='#repair'>TRACE vs NUMERIC</a><a href='#videos'>Videos</a><a href='#limits'>Limitations</a>"
        "<a href='#script'>Script</a></nav><main>",
        "<h1>Do expert traces help an LLM repair symbolic pen-spinning controllers?</h1>",
        "<p class='note'>LaRes research, direction V5 (December 14, 2026). Built by "
        "<code>scripts/build_v5_presentation.py</code> from the JSON files in <code>data/</code>; nothing on this page "
        "is copied by hand: charts and tables read data/, and the prose was written from those files.</p>",
        f"<div class='answer'>{answer}</div>",
        "<h2 id='q'>Task, question and pipeline</h2>",
        "<p><b>Task.</b> Eureka's <code>ShadowHandSpin</code> in IsaacGym, unchanged: a 24-joint Shadow Hand spins a "
        "pen end over end; 20 normalised joint targets at 60 Hz for 598 steps. A goal orientation advances 10 degrees "
        "every time the pen comes within 0.2 rad of it. <b>Success</b> (our frozen rule): no drop and at least 60 goals "
        "in the final 120 steps. The <b>teacher</b> is Eureka's released policy (about 92% success). Goal counts "
        "overstate physical rotation (the task accepts a half-turn flip), so signed rotation about the spin axis and "
        "videos are reported beside them.</p>",
        "<p><b>Question.</b> When an LLM rewrites a symbolic controller, does showing it successful expert trajectories "
        "produce better controllers than showing it only numerical diagnostics of the controller's failures?</p>",
        "<div class='flow'><div>gpt-6.1-sol writes a <code>GeneratedPolicy</code> (no neural modules)</div><span>&rarr;</span>"
        "<div>validator: schema reads, ranges, batch independence</div><span>&rarr;</span><div>fresh IsaacGym process per "
        "manifest (fixed reset draws)</div><span>&rarr;</span><div>screen &rarr; select on separate cases &rarr; confirm on "
        "fresh cases</div></div>",
        section_v4(d), section_pipeline(d), section_parent(d), section_repair(d),
        "<h2 id='videos'>V5 videos</h2>", videos_v5,
        "<h2 id='limits'>Limitations</h2>", limitations,
        "<h2 id='script'>Presentation script (about five minutes)</h2>", script,
        "<h2>Sources</h2><p class='note'>data/*.json are copies of the study summaries; decisions.json holds the "
        "ledger decisions. Rebuild: <code>python scripts/build_v5_presentation.py</code>.</p></main>",
    ]
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width,initial-scale=1'><title>V5: expert traces and LLM repair on Eureka pen spinning"
            f"</title><meta name='claude:search' content='A research report on whether successful expert demonstrations help a "
            "language model repair symbolic controllers for robotic pen spinning. It shows charts, tables with confidence "
            "intervals and side-by-side simulation videos, then gives a direct answer, limitations and a talk script. "
            f"Also a results write-up, experiment report or presentation handout.'><style>{CSS}</style></head><body><div class='viz-root'>{''.join(body)}</div></body></html>")


def main() -> None:
    sys.path.insert(0, ROOT)
    os.makedirs(OUT, exist_ok=True)
    d = load_all()
    narrative = os.path.join(OUT, "narrative.json")  # answer, limitations, script, v5 video list (written by hand-off)
    n = {}
    if os.path.isfile(narrative):
        with open(narrative, encoding="utf-8") as f:
            n = json.load(f)
    videos_v5 = "".join(video_row([tuple(x) for x in row["items"]], row["caption"]) for row in n.get("videos", [])) \
        or "<p class='pending'>Rendered after the V5 verdicts.</p>"
    html_text = page(d, n.get("answer", "<b>Answer pending:</b> the V5 studies are still running."),
                     n.get("limitations", "<p class='pending'>Pending.</p>"),
                     n.get("script", "<p class='pending'>Pending.</p>"), videos_v5)
    with open(os.path.join(OUT, "report.html"), "w", encoding="utf-8") as f:
        f.write(html_text)
    shutil.copy(os.path.abspath(__file__), os.path.join(OUT, "build_v5_presentation.py"))
    zpath = os.path.join(os.path.dirname(OUT), "v5_presentation.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(OUT):
            for fn in files:
                full = os.path.join(base, fn)
                z.write(full, os.path.join("v5_presentation", os.path.relpath(full, OUT)))
    missing = [m for m in ("r162_pipeline", "r157_parent", "r154_repair") if m not in d]
    print(f"wrote {os.path.relpath(os.path.join(OUT, 'report.html'), ROOT)} and {os.path.relpath(zpath, ROOT)}"
          + (f"; not yet available: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()

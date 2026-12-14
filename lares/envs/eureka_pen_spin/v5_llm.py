"""Direction V5, steps 2 and 3: the LLM parent search (R-157) and TRACE versus NUMERIC repair (R-154) on Eureka pen
spinning.

Both studies share one request loop (:func:`run_chain`): a chain of at most ``budget`` gpt-6.1-sol requests (high
reasoning effort, temperature 1, no token cap), each answered with one ``GeneratedPolicy`` that goes through the
pipeline's own validator (the subprocess harness, then ``validate_policy``). An invalid reply is followed by one linked
correction (the pipeline's error-feedback message), which counts against the same budget. A valid controller is
scored at its declared initial values (no numerical search, no fitting) on the chain's screen manifest, one fresh
IsaacGym process per evaluation; every later request in the chain sees the earlier attempts' measured outcomes. Every
call is one ``LLMCallLedger`` entry in the chain's own directory. Simulator processes are serialised by one lock, so
concurrent chains never share the GPU.

**Parent search (R-157, ``v5_parent_search``).** Three independent no-trace lineages of four requests each. Request 0
is the pipeline's ordinary single-phase request; later requests add the lineage's best controller so far, its numeric
diagnostics and a one-line summary of every earlier attempt. No expert, demonstration or trace is read. Selection
(``PARENT_RULE``): per lineage the two best screened controllers (``SCREEN_KEY``) go to a separate probe manifest; the
better on the probe is the lineage finalist; the finalist best on the probe is the nominated parent. All three
finalists and the hold are scored on four development manifests. Eligibility (frozen before evaluation, R-153's rule):
development gate rate at least 0.20 and the paired parent-minus-hold gate interval above zero.

**TRACE versus NUMERIC (R-154, ``v5_trace_vs_numeric``).** Four blocks; in each, two arms of six requests from the
identical frozen parent. Both arms see the same request: the task, the parent's code and the parent's numeric failure
diagnostics on the block's screen manifest. TRACE adds a fixed packet of two successful expert episodes (16 uniform
keyframes each: state and executed action), collected once on its own manifest. Everything else is matched: model,
edit freedom (any whole-controller rewrite), budget, token limits (none), parameter search (none) and selection. Each
arm's finalist is its best screened controller (``FINALIST_KEY``), or the parent if the arm produced none. All eight
finalists, the parent, the hold and the expert are scored on four fresh 64-case manifests; the contrast is the
block-level TRACE-minus-NUMERIC sustained-success difference with a t interval over blocks.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from lares.envs.eureka_pen_spin import cases, qualification
from lares.envs.eureka_pen_spin.capacity_parent import cell_summary, gate
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_file, sha256_text

STUDY_PARENT = "v5_parent_search"
STUDY_REPAIR = "v5_trace_vs_numeric"
GATE_GOALS, GATE_STEP, ELIGIBLE_RATE = 3, 300, 0.2

SCREEN_KEY = "competence-gate rate, then sustained successes, then mean signed rotation, then mean goals"
PARENT_RULE = ("per lineage the two best screened valid controllers by " + SCREEN_KEY + " (ties to the earlier "
               "request) are scored on the probe manifest; the better on the probe by the same key is the lineage "
               "finalist; the finalist best on the probe is the nominated parent (ties to the lower lineage). Eligible: "
               "development gate rate >= 0.20 and the paired parent-minus-hold gate interval above zero")
FINALIST_KEY = ("sustained successes, then competence-gate rate, then mean signed rotation, then mean goals on the "
                "block's screen (ties to the earlier request); the parent if the arm produced no valid controller")
ARM_TRACE, ARM_NUMERIC = "trace", "numeric"

_SIM_LOCK = threading.Lock()


def _key(c: dict, first: str) -> tuple:
    order = ("gate_rate", "sustained", "net_rotation_rad_mean", "goals_mean")
    if first == "sustained":
        order = ("sustained", "gate_rate", "net_rotation_rad_mean", "goals_mean")
    return tuple(float(c[k]) for k in order)


def screen_key(c: dict) -> tuple:
    return _key(c, "gate")


def finalist_key(c: dict) -> tuple:
    return _key(c, "sustained")


# ---------------------------------------------------------------------------
#  Manifests
# ---------------------------------------------------------------------------


def _freeze(specs, manifest_dir: str) -> dict:
    built = [(cases.manifest_path(label, int(seed), manifest_dir), cases.build_manifest(int(seed), int(n), label=label),
              role) for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


def parent_manifests(block: dict, manifest_dir: str) -> dict:
    specs = [("screen", block["screen_seed"], block["screen_cases"], "v5_parent_screen"),
             ("probe", block["probe_seed"], block["probe_cases"], "v5_parent_probe")]
    specs += [(f"development_s{s}", s, block["development_cases"], "v5_parent_development")
              for s in block["development_seeds"]]
    return _freeze(specs, manifest_dir)


def repair_manifests(block: dict, manifest_dir: str) -> dict:
    specs = [(f"screen_b{i}", s, block["screen_cases"], "v5_repair_screen") for i, s in enumerate(block["screen_seeds"])]
    specs += [(f"confirmation_s{s}", s, block["confirmation_cases"], "v5_repair_confirmation")
              for s in block["confirmation_seeds"]]
    specs.append(("demonstration", block["demonstration_seed"], block["demonstration_cases"], "v5_repair_demonstration"))
    return _freeze(specs, manifest_dir)


def manifests(block: dict, manifest_dir: str) -> dict:
    """``--freeze-manifests`` entry: whichever study ``block`` configures."""
    return repair_manifests(block, manifest_dir) if "screen_seeds" in block else parent_manifests(block, manifest_dir)


# ---------------------------------------------------------------------------
#  Numeric diagnostics (the only evidence a NUMERIC request or a lineage sees)
# ---------------------------------------------------------------------------


def diagnostics_text(rows: list, title: str) -> str:
    """Aggregate and per-episode measurements of one controller on one manifest, as plain text."""
    c, n = cell_summary(rows), len(rows)
    drops = [r["length"] for r in rows if not r["completed"]]
    firsts = [r["first_goal_step"] for r in rows if r.get("first_goal_step") is not None]
    rot = [2 * np.pi * float(r.get("about_spin_axis_turns") or 0.0) for r in rows]
    labels = {}
    for r in rows:
        labels[r.get("failure_label") or "success"] = labels.get(r.get("failure_label") or "success", 0) + 1
    lines = [
        f"{title}: {n} episodes of {cases.HORIZON} control steps (60 Hz).",
        f"- sustained successes: {c['sustained']}/{n} (success = no drop and at least {cases.TAIL_GOALS_MIN} goals "
        f"reached in the final {cases.TAIL_WINDOW} steps)",
        f"- competence gate (at least {GATE_GOALS} goals and the pen still held at step {GATE_STEP}): "
        f"{int(round(c['gate_rate'] * n))}/{n}",
        f"- drops (pen left the hand, episode ended early): {c['drops']}/{n}"
        + (f"; drop step median {int(np.median(drops))}, earliest {min(drops)}" if drops else ""),
        f"- goals reached per episode: mean {c['goals_mean']:.1f}, max {c['goals_max']}; episodes with at least one "
        f"goal: {c['cases_with_a_goal']}/{n}" + (f"; first goal step median {int(np.median(firsts))}" if firsts else ""),
        f"- signed rotation of the pen about the goal's spin axis: mean {np.mean(rot):+.2f} rad per episode, range "
        f"[{min(rot):+.2f}, {max(rot):+.2f}] (positive = the direction the goal advances; the expert makes about "
        f"+20 rad)",
        f"- mean action saturation (|action| > 0.99): {c['action_saturation_mean']:.2f}",
        f"- outcome labels: " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items())),
        "Per episode (case: steps held, goals, goals in the final 120 steps, signed rotation rad, outcome):",
    ]
    for r, q in zip(rows, rot):
        lines.append(f"  {r['case_id']}: {r['length']}, {r['goals']}, {r['tail_goals']}, {q:+.2f}, "
                     f"{r.get('failure_label') or 'success'}")
    return "\n".join(lines)


def attempt_line(a: dict) -> str:
    if not a.get("valid"):
        return f"  {a['attempt_id']}: invalid ({a.get('stage')})"
    c = a["screen"]
    return (f"  {a['attempt_id']}: sustained {c['sustained']}/{c['cases']}, gate {c['gate_rate']:.2f}, goals mean "
            f"{c['goals_mean']:.1f}, drops {c['drops']}, rotation {c['net_rotation_rad_mean']:+.2f} rad")


# ---------------------------------------------------------------------------
#  The request chain
# ---------------------------------------------------------------------------


class Chain:
    """One lineage or one arm-block: its own ledger, transcript, validator and budget."""

    def __init__(self, client, out_dir: str, tag: str, model: str, reasoning_effort: str, budget: int):
        from lares.core.obs_schema import get_obs_schema
        from lares.core.policy_generation import _LLMSession, _SlotValidator, validation_batch_path
        from lares.core.training_pipeline import load_policy_prompt_assets
        from lares.search.generation import LLMCallLedger

        self.tag, self.dir = tag, os.path.join(out_dir, tag)
        os.makedirs(self.dir, exist_ok=True)
        self.ledger = LLMCallLedger(self.dir)
        self.session = _LLMSession(client, model, self.ledger, os.path.join(self.dir, "transcript.jsonl"), 0,
                                   int(budget), reasoning_effort=reasoning_effort)
        obs_dim = get_obs_schema(cases.TASK_ID).obs_dim
        self.validator = _SlotValidator(self.dir, validation_batch_path(self.dir, obs_dim), obs_dim,
                                        cases.NUM_ACTIONS, cases.TASK_ID, forbid_scale_parameters=False)
        self.prompts = load_policy_prompt_assets(cases.TASK_ID)
        p = self.prompts
        self.task_user = p["initial_user"].format(task=p["task_description"], obs_dim=obs_dim,
                                                  action_dim=cases.NUM_ACTIONS, obs_description=p["obs_description"],
                                                  input_dict_string=p["input_dict_string"])


def run_chain(chain: Chain, first_extra: str, followup, evaluate, label: str, purpose: str) -> list:
    """Spend ``chain``'s budget. ``followup(attempts) -> str`` is appended to every fresh request after the first;
    ``evaluate(policy, attempt_id) -> rows``. Returns every attempt, valid or not, in order."""
    from lares.core.policy_generation import _build_error_feedback, _extract_code_string
    from lares.search.generation import LABEL_CORRECTION

    p, attempts, correction = chain.prompts, [], None
    system = {"role": "system", "content": p["initial_system"]}
    while not chain.session.exhausted:
        k = len(attempts)
        aid = f"{chain.tag}_r{k}"
        if correction is not None:
            messages, call_label, call_purpose = correction, LABEL_CORRECTION, "validation_repair"
        else:
            extra = first_extra + (followup(attempts) if attempts else "")
            messages = [system, {"role": "user", "content": chain.task_user + "\n" + extra + "\n" + p["code_output_tip"]}]
            call_label, call_purpose = label, purpose
        texts, record = chain.session.call(call_label, messages, purpose=call_purpose, attempt_ids=[aid],
                                           transcript_label=call_purpose)
        text = texts[0] if texts else ""
        code = _extract_code_string(text)
        policy, validation = chain.validator(code, None, aid)
        att = {"attempt_id": aid, "call_id": record.call_id, "correction": correction is not None,
               "valid": bool(validation.get("passed")), "stage": validation.get("stage"),
               "errors": validation.get("errors", [])[:3], "tokens": record.total_tokens}
        if code:
            path = os.path.join(chain.dir, f"{aid}.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            att.update(source_path=path, source_sha256=sha256_file(path))
        if att["valid"]:
            import torch

            state_path = os.path.join(chain.dir, f"{aid}.state.pt")
            torch.save({k_: v.detach().cpu() for k_, v in policy.state_dict().items()}, state_path)
            att.update(state_path=state_path, state_sha256=sha256_file(state_path))
            rows = evaluate(policy, aid)
            att["screen"] = cell_summary(rows)
            att["diagnostics"] = diagnostics_text(rows, "Measured on the screen cases")
            correction = None
        elif code and correction is None:  # one linked correction of an invalid reply
            correction = messages + [
                {"role": "assistant", "content": f"```python\n{code}\n```"},
                {"role": "user", "content": _build_error_feedback(code, "\n".join(validation.get("errors", [])))
                 + "\n" + p["code_output_tip"]}]
        else:
            correction = None
        attempts.append(att)
        print(f"  [{chain.tag}] {attempt_line(att)}", flush=True)
    with open(os.path.join(chain.dir, "attempts.json"), "w", encoding="utf-8") as f:
        json.dump(attempts, f, indent=1)
    return attempts


def _best(attempts: list, key) -> dict | None:
    valid = [a for a in attempts if a.get("valid")]
    return max(valid, key=lambda a: key(a["screen"])) if valid else None  # max keeps the first: ties to the earlier


def _evaluator(stream_factory, manifest, out_dir: str, prefix: str):
    from lares.eval.runner import PolicyActor

    def evaluate(policy, aid):
        with _SIM_LOCK:
            return qualification.run_cell(stream_factory, PolicyActor(policy, deterministic=True, name=aid), manifest,
                                          out_dir, f"{prefix}{aid}")
    return evaluate


def load_actor(source_path: str, state_path: str, name: str):
    import torch

    from lares.envs.eureka_pen_spin.child import build_policy
    from lares.eval.runner import PolicyActor

    with open(source_path, encoding="utf-8") as f:
        source = f.read()
    policy = build_policy(source, torch.load(state_path, weights_only=True), 0.1, cases.OBS_DIM, cases.NUM_ACTIONS,
                          cases.TASK_ID)
    return PolicyActor(policy, deterministic=True, name=name)


def _cell(stream_factory, actor, manifest, out_dir, name):
    with _SIM_LOCK:
        return qualification.run_cell(stream_factory, actor, manifest, out_dir, name)


def _paired(a: list, b: list, fn) -> dict:
    if [r["case_id"] for r in a] != [r["case_id"] for r in b]:
        raise ValueError("the two arms do not cover the same cases in the same order")
    s = t_summary((fn(a) - fn(b)).tolist())
    return {"cases": s["n"], "mean": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"]}


def sustained_vec(rows):
    return np.array([float(r["sustained"]) for r in rows])


def rotation_vec(rows):
    return np.array([2 * np.pi * float(r.get("about_spin_axis_turns") or 0.0) for r in rows])


def drop_vec(rows):
    return np.array([float(not r["completed"]) for r in rows])


def ledger_totals(chain: Chain) -> dict:
    recs = chain.ledger.records()
    return {"calls": len(recs), "tokens": int(sum(r.total_tokens or 0 for r in recs)),
            "prompt_tokens": int(sum(r.prompt_tokens or 0 for r in recs)),
            "completion_tokens": int(sum(r.completion_tokens or 0 for r in recs)),
            "wall_time_s": float(sum(r.wall_time_seconds or 0 for r in recs))}


# ---------------------------------------------------------------------------
#  R-157: parent search
# ---------------------------------------------------------------------------

LINEAGE_FOLLOWUP = """
Earlier controllers in this lineage, measured on the same screen cases (no expert, demonstration or trace is
available; only these measurements):
{lines}

The best of them so far ({best_id}):
```python
{best_code}
```
{best_diag}

Write a new, improved controller. You may change any part of it, including its structure. Keep the class name
GeneratedPolicy, read observations only through self.obs_field, and declare every parameter with get_param_ranges.
"""


def lineage_followup(attempts: list) -> str:
    best = _best(attempts, screen_key)
    lines = "\n".join(attempt_line(a) for a in attempts)
    if best is None:
        return "\nEarlier attempts in this lineage (all invalid):\n" + lines + "\nWrite a valid controller.\n"
    with open(best["source_path"], encoding="utf-8") as f:
        code = f.read()
    return LINEAGE_FOLLOWUP.format(lines=lines, best_id=best["attempt_id"], best_code=code.strip(),
                                   best_diag=best["diagnostics"])


def run_parent_search(block: dict, manifest_dir: str, stream_factory, expert, hold, client) -> dict:
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = parent_manifests(block, manifest_dir)
    screen, probe = frozen["screen"][1], frozen["probe"][1]
    devs = [(role, m) for role, (_, m) in frozen.items() if role.startswith("development")]
    hold_screen = _cell(stream_factory, hold, screen, out_dir, "screen_hold")

    def lineage(i):
        chain = Chain(client, out_dir, f"L{i}", block["model"], block["reasoning_effort"], block["requests_per_lineage"])
        attempts = run_chain(chain, "", lineage_followup, _evaluator(stream_factory, screen, out_dir, "screen_"),
                             label="generation", purpose="v5_parent_lineage")
        return chain, attempts

    with ThreadPoolExecutor(max_workers=int(block["lineages"])) as pool:
        results = list(pool.map(lineage, range(int(block["lineages"]))))

    probe_hold = cell_summary(_cell(stream_factory, hold, probe, out_dir, "probe_hold"))
    lineages, finalists = {}, {}
    for (chain, attempts) in results:
        valid = sorted([a for a in attempts if a.get("valid")], key=lambda a: screen_key(a["screen"]), reverse=True)
        # stable sort keeps request order among ties: the earlier request first
        top = valid[:2]
        probed = {}
        for a in top:
            rows = _cell(stream_factory, load_actor(a["source_path"], a["state_path"], a["attempt_id"]), probe,
                         out_dir, f"probe_{a['attempt_id']}")
            probed[a["attempt_id"]] = cell_summary(rows)
        fin = max(top, key=lambda a: screen_key(probed[a["attempt_id"]])) if top else None
        lineages[chain.tag] = {"attempts": attempts, "probe": probed, "finalist": fin and fin["attempt_id"],
                               "llm": ledger_totals(chain)}
        if fin is not None:
            finalists[chain.tag] = fin
    if not finalists:
        summary = {"study": STUDY_PARENT, "rule": PARENT_RULE, "lineages": lineages, "parent": None,
                   "parent_eligible": False, "qualified": True, "note": "no lineage produced a valid controller"}
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        return summary
    tags = sorted(finalists)
    parent_tag = max(tags, key=lambda t: screen_key(lineages[t]["probe"][finalists[t]["attempt_id"]]))
    parent = finalists[parent_tag]
    record = {"rule": PARENT_RULE, "rule_sha256": sha256_text(PARENT_RULE), "parent_lineage": parent_tag,
              "parent": {k: parent[k] for k in ("attempt_id", "source_path", "source_sha256", "state_path",
                                                "state_sha256")},
              "finalists": {t: finalists[t]["attempt_id"] for t in tags}}
    with open(os.path.join(out_dir, "parent.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)

    dev_rows = {t: [] for t in tags}
    dev_rows["hold"] = []
    for role, m in devs:
        for t in tags:
            f = finalists[t]
            dev_rows[t] += _cell(stream_factory, load_actor(f["source_path"], f["state_path"], t), m, out_dir,
                                 f"{role}_{t}")
        dev_rows["hold"] += _cell(stream_factory, hold, m, out_dir, f"{role}_hold")
    contrast = {t: {"gate": _paired(dev_rows[t], dev_rows["hold"], gate),
                    "sustained": _paired(dev_rows[t], dev_rows["hold"], sustained_vec),
                    "rotation": _paired(dev_rows[t], dev_rows["hold"], rotation_vec)} for t in tags}
    dev = {k: cell_summary(v) for k, v in dev_rows.items()}
    lo = contrast[parent_tag]["gate"]["ci95"][0]
    eligible = bool(dev[parent_tag]["gate_rate"] >= ELIGIBLE_RATE and lo is not None and lo > 0)
    calls = sum(lineages[t]["llm"]["calls"] for t in lineages)
    summary = {"study": STUDY_PARENT, "rule": PARENT_RULE, "manifests": {r: {"path": p, "id": m.manifest_id,
                                                                            "cases": len(m)} for r, (p, m) in frozen.items()},
               "screen_hold": cell_summary(hold_screen), "probe_hold": probe_hold, "lineages": lineages,
               "parent": record, "development": dev, "development_versus_hold": contrast,
               "gate_statistics": contrast[parent_tag]["gate"]["mean"],
               "gate_statistics_ci95": contrast[parent_tag]["gate"]["ci95"],
               "parent_eligible": eligible, "llm_calls": calls,
               "llm_tokens": sum(lineages[t]["llm"]["tokens"] for t in lineages),
               "episodes_run": len(screen) * (1 + sum(1 for t in lineages for a in lineages[t]["attempts"] if a.get("valid")))
               + len(probe) * (1 + sum(len(lineages[t]["probe"]) for t in lineages))
               + sum(len(m) for _, m in devs) * (len(tags) + 1),
               "qualified": True}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


# ---------------------------------------------------------------------------
#  R-154: TRACE versus NUMERIC
# ---------------------------------------------------------------------------

REPAIR_REQUEST = """Below is a controller for this task. It does not reliably keep the pen in the hand and turn it end
over end fast enough to keep reaching the advancing goal orientation through the end of the episode.

```python
{parent}
```

{diagnostics}
{traces}
Rewrite the controller so that it succeeds on its own. You may change any part of it, including its structure. Keep the
class name GeneratedPolicy, read observations only through self.obs_field, and declare every parameter with
get_param_ranges.
"""

REPAIR_FOLLOWUP = """
Your earlier rewrites in this session, measured on the same screen cases:
{lines}

The best of them so far ({best_id}):
```python
{best_code}
```
{best_diag}

Write a further improved rewrite. The same rules apply.
"""


def trace_packet(demos_rows: list, demos_trace: dict, manifest) -> tuple:
    """The fixed TRACE packet: two successful expert episodes, 16 uniform keyframes each (the pipeline's packet)."""
    from lares.repair import eureka_traces

    demos = eureka_traces.demonstrations_from_traces(manifest, {**demos_trace, "episodes": demos_rows})
    selected = eureka_traces.select_traces(demos, eureka_traces.TRACE_EPISODES)
    if len(selected) < eureka_traces.TRACE_EPISODES:
        raise SystemExit("fewer than two successful expert demonstrations: the TRACE packet cannot be built")
    block, kept = eureka_traces.trace_block(selected, eureka_traces.UNIFORM)
    head = (f"\nAn expert policy solves this task; it succeeded on {demos['successes']} of {len(demos['episodes'])} "
            f"demonstration episodes. It is a closed-loop policy and is not available at run time.")
    text = head + block + "\n"
    return text, {"successes": demos["successes"], "episodes": len(demos["episodes"]),
                  "traces_case_ids": [e["case"] for e in selected], "kept_steps": kept,
                  "packet_chars": len(text), "packet_sha256": sha256_text(text)}


def repair_followup(attempts: list) -> str:
    best = _best(attempts, finalist_key)
    lines = "\n".join(attempt_line(a) for a in attempts)
    if best is None:
        return "\nYour earlier rewrites in this session (all invalid):\n" + lines + "\nWrite a valid rewrite.\n"
    with open(best["source_path"], encoding="utf-8") as f:
        code = f.read()
    return REPAIR_FOLLOWUP.format(lines=lines, best_id=best["attempt_id"], best_code=code.strip(),
                                  best_diag=best["diagnostics"])


def require_parent(block: dict) -> dict:
    with open(block["parent_record"], encoding="utf-8") as f:
        rec = json.load(f)["parent"]
    for k in ("source_sha256", "state_sha256"):
        if rec[k] != block["parent"][k] or sha256_file(rec[k.replace("_sha256", "_path")]) != rec[k]:
            raise SystemExit(f"the parent's {k} differs from the config's frozen value")
    return rec


def run_trace_vs_numeric(block: dict, manifest_dir: str, stream_factory, expert, hold, client) -> dict:
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    rec = require_parent(block)
    frozen = repair_manifests(block, manifest_dir)
    with open(rec["source_path"], encoding="utf-8") as f:
        parent_code = f.read().strip()
    parent = load_actor(rec["source_path"], rec["state_path"], "parent")

    demo_m = frozen["demonstration"][1]
    with _SIM_LOCK:
        demo_rows = qualification.run_cell(stream_factory, expert, demo_m, out_dir, "demonstration_expert")
        with open(os.path.join(out_dir, "demonstration_expert.json"), encoding="utf-8") as f:
            data = np.load(json.load(f)["trace_path"])
    packet, packet_meta = trace_packet(demo_rows, {k: data[k] for k in ("obs", "actions")}, demo_m)
    with open(os.path.join(out_dir, "trace_packet.txt"), "w", encoding="utf-8") as f:
        f.write(packet)

    blocks = [int(b) for b in range(len(block["screen_seeds"]))]
    screens = {b: frozen[f"screen_b{b}"][1] for b in blocks}
    parent_screen = {b: _cell(stream_factory, parent, screens[b], out_dir, f"screen_b{b}_parent") for b in blocks}
    hold_screen = {b: _cell(stream_factory, hold, screens[b], out_dir, f"screen_b{b}_hold") for b in blocks}
    requests = {}
    for b in blocks:
        diag = diagnostics_text(parent_screen[b], "Measured performance of this controller on 32 evaluation episodes")
        for arm in (ARM_NUMERIC, ARM_TRACE):
            requests[(b, arm)] = REPAIR_REQUEST.format(parent=parent_code, diagnostics=diag,
                                                       traces=packet if arm == ARM_TRACE else "")
            with open(os.path.join(out_dir, f"request_b{b}_{arm}.txt"), "w", encoding="utf-8") as f:
                f.write(requests[(b, arm)])

    def arm_block(job):
        b, arm = job
        chain = Chain(client, out_dir, f"b{b}_{arm}", block["model"], block["reasoning_effort"],
                      block["requests_per_arm"])
        attempts = run_chain(chain, requests[job], repair_followup,
                             _evaluator(stream_factory, screens[b], out_dir, f"screen_b{b}_"),
                             label="repair", purpose=f"v5_{arm}_repair")
        return job, chain, attempts

    jobs = [(b, arm) for b in blocks for arm in (ARM_NUMERIC, ARM_TRACE)]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        done = list(pool.map(arm_block, jobs))

    arms, finalists = {}, {}
    for (b, arm), chain, attempts in done:
        best = _best(attempts, finalist_key)
        fin = ({k: best[k] for k in ("attempt_id", "source_path", "source_sha256", "state_path", "state_sha256")}
               if best else {"attempt_id": "parent", **{k: rec[k] for k in ("source_path", "source_sha256",
                                                                            "state_path", "state_sha256")}})
        finalists[f"b{b}_{arm}"] = fin
        arms[f"b{b}_{arm}"] = {"attempts": attempts, "finalist": fin["attempt_id"], "llm": ledger_totals(chain),
                               "valid": sum(1 for a in attempts if a.get("valid")),
                               "beat_parent_on_screen": sum(1 for a in attempts if a.get("valid") and
                                                            finalist_key(a["screen"]) > finalist_key(
                                                                cell_summary(parent_screen[b])))}
    fin_path = os.path.join(out_dir, "finalists.json")
    with open(fin_path, "w", encoding="utf-8") as f:
        json.dump({"rule": FINALIST_KEY, "rule_sha256": sha256_text(FINALIST_KEY), "finalists": finalists}, f, indent=1)

    actors = {"parent": parent, "hold": hold, "expert": expert}
    actors.update({k: load_actor(v["source_path"], v["state_path"], k) for k, v in finalists.items()})
    confirm = [(role, m) for role, (_, m) in frozen.items() if role.startswith("confirmation")]
    rows = {k: [] for k in actors}
    for role, m in confirm:
        for name, actor in actors.items():
            rows[name] += _cell(stream_factory, actor, m, out_dir, f"{role}_{name}")
    cells = {k: cell_summary(v) for k, v in rows.items()}

    per_block, sus, gt, rot, drp = {}, [], [], [], []
    for b in blocks:
        t, n = rows[f"b{b}_{ARM_TRACE}"], rows[f"b{b}_{ARM_NUMERIC}"]
        per_block[f"b{b}"] = {"sustained": _paired(t, n, sustained_vec), "gate": _paired(t, n, gate),
                              "rotation": _paired(t, n, rotation_vec), "drops": _paired(t, n, drop_vec)}
        sus.append(per_block[f"b{b}"]["sustained"]["mean"])
        gt.append(per_block[f"b{b}"]["gate"]["mean"])
        rot.append(per_block[f"b{b}"]["rotation"]["mean"])
        drp.append(per_block[f"b{b}"]["drops"]["mean"])

    def over_blocks(v):
        s = t_summary(v)
        return {"blocks": s["n"], "mean": s["mean"], "ci95": [s["low"], s["high"]], "p_value": s["p_value"]}

    pooled_t = sum((rows[f"b{b}_{ARM_TRACE}"] for b in blocks), [])
    pooled_n = sum((rows[f"b{b}_{ARM_NUMERIC}"] for b in blocks), [])
    summary = {
        "study": STUDY_REPAIR, "finalist_rule": FINALIST_KEY, "parent": rec, "packet": packet_meta,
        "manifests": {r: {"path": p, "id": m.manifest_id, "cases": len(m)} for r, (p, m) in frozen.items()},
        "parent_screen": {f"b{b}": cell_summary(parent_screen[b]) for b in blocks},
        "hold_screen": {f"b{b}": cell_summary(hold_screen[b]) for b in blocks},
        "arms": arms, "finalists": finalists, "confirmation": cells, "per_block": per_block,
        "paired_success_difference": over_blocks(sus)["mean"],
        "across_blocks": {"sustained": over_blocks(sus), "gate": over_blocks(gt), "rotation": over_blocks(rot),
                          "drops": over_blocks(drp)},
        "pooled_case_paired": {"sustained": _paired(pooled_t, pooled_n, sustained_vec),
                               "gate": _paired(pooled_t, pooled_n, gate)},
        "finalists_versus_parent": {k: {"sustained": _paired(rows[k], rows["parent"], sustained_vec),
                                        "gate": _paired(rows[k], rows["parent"], gate),
                                        "rotation": _paired(rows[k], rows["parent"], rotation_vec)}
                                    for k in finalists},
        "llm_calls": {arm: sum(arms[f"b{b}_{arm}"]["llm"]["calls"] for b in blocks) for arm in (ARM_NUMERIC, ARM_TRACE)},
        "llm_tokens": {arm: sum(arms[f"b{b}_{arm}"]["llm"]["tokens"] for b in blocks) for arm in (ARM_NUMERIC, ARM_TRACE)},
        "episodes_run": len(demo_m) + sum(2 * len(screens[b]) for b in blocks)
        + sum(len(screens[int(k[1])]) * v["valid"] for k, v in arms.items()) + sum(len(r) for r in rows.values()),
        "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary

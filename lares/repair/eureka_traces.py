"""Expert demonstrations and keyframe trace packets for plateau repair on Eureka pen spinning.

The expert (Eureka's released policy) is closed-loop, so a trace shows state-action pairs: at each kept step, the pen's
state as the policy observes it, where the goal is, the hand's joint positions and the executed action. One keyframe
rule, ``uniform``: ``t_k = round(k (L - 1) / 15)``, ``k = 0..15``. Numpy only.

Sixteen frames over a 598-step episode are about 0.66 s apart, and the expert turns the pen roughly twice a second, so
this packet shows poses, not the cycle. A study that depends on the packet's content registers its own rule first.
"""

from __future__ import annotations

import json

import numpy as np

from lares.utils.hashing import sha256_text

KEYFRAMES = 16
UNIFORM = "uniform"
KEYFRAME_RULES = (UNIFORM,)
TRACE_EPISODES = 2
EXTRACTION = "eureka_pen_spin_keyframes"
RULE = {"extraction": EXTRACTION, "keyframe_rule": UNIFORM, "keyframes": KEYFRAMES}

GOAL_PHRASE = ("keep the pen in the hand and turn it end over end fast enough to keep reaching the advancing goal "
               "orientation through the end of the episode")
HEADER = ("Successful expert episodes (the expert is a closed-loop policy: each action is its response to the state "
          "on the same line). Per kept step: t; STATE pen_offset = pen centre minus goal_pos (m), pen_axis = the "
          "pen's long axis in the world frame, goal_axis = the goal orientation's long axis in the world frame, "
          "pen_angvel = pen angular velocity (rad/s, world frame, NOT scaled by 0.2), hand = hand_dof_pos exactly as "
          "the policy observes it (24 joint positions normalised to [-1, 1], not radians; hand joint order); ACTION = "
          "the 20 executed actions (action order).")

REQUEST_TEMPLATE = """Below is a controller for this task. It does not reliably {goal_phrase}. An expert
policy solves this task; it succeeded on {successes} of {episodes} demonstration episodes. It is a closed-loop policy.

Rewrite the controller so that it succeeds on its own; no expert is available. You may change any part of it. Keep
the class name GeneratedPolicy, read observations only through self.obs_field, and declare every parameter with
get_param_ranges.

```python
{parent}
```
{parameters}"""


def episode_rows(obs: np.ndarray, actions: np.ndarray, length: int) -> list[dict]:
    """Per-step state-action rows of one episode (unrounded), read through the named observation layout."""
    from lares.envs.eureka_pen_spin import cases

    sl = cases.obs_slices()
    obs = np.asarray(obs[: int(length)], dtype=np.float64)
    act = np.asarray(actions[: int(length)], dtype=np.float64)
    axis, goal_axis = cases.pen_axis(obs[:, sl["obj_rot"]]), cases.pen_axis(obs[:, sl["goal_rot"]])
    angvel = obs[:, sl["obj_angvel"]] / cases.VEL_OBS_SCALE
    offset = obs[:, sl["obj_pos"]] - obs[:, sl["goal_pos"]]
    return [{"t": t, "pen_offset": offset[t].tolist(), "pen_axis": axis[t].tolist(), "goal_axis": goal_axis[t].tolist(),
             "pen_angvel": angvel[t].tolist(), "hand": obs[t, sl["hand_dof_pos"]].tolist(), "action": act[t].tolist()}
            for t in range(int(length))]


def demonstrations_from_traces(manifest, collected: dict) -> dict:
    """The demonstration record: one entry per case with its outcome and per-step rows."""
    episodes = []
    for i, (case, row) in enumerate(zip(manifest.episodes, collected["episodes"])):
        if row["case_id"] != case.case_id:
            raise ValueError("demonstration rows do not follow the manifest's cases")
        episodes.append({"case": case.case_id, "success": float(row["sustained"]), "goals": int(row["goals"]),
                         "tail_goals": int(row["tail_goals"]), "length": int(row["length"]),
                         "rows": episode_rows(collected["obs"][i], collected["actions"][i], row["length"])})
    return {"manifest_id": manifest.manifest_id, "episodes": episodes,
            "successes": int(sum(e["success"] for e in episodes)), "trace_path": collected.get("trace_path")}


def qualify(demos: dict, min_successes: int) -> dict:
    n, s = len(demos["episodes"]), int(demos["successes"])
    return {"episodes": n, "successes": s, "min_successes": int(min_successes), "qualified": s >= int(min_successes)}


def uniform_keyframes(length: int, n: int = KEYFRAMES) -> list[int]:
    L = int(length)
    if L < n:
        raise ValueError(f"a trace of {L} steps cannot show {n} keyframes")
    return [int(round(k * (L - 1) / (n - 1))) for k in range(n)]


def keyframes(rows: list[dict], rule: str) -> list[int]:
    if rule == UNIFORM:
        return uniform_keyframes(len(rows))
    raise ValueError(f"unknown keyframe rule {rule!r}; one of {KEYFRAME_RULES}")


def _fmt(values, dp: int) -> str:
    return "[" + ", ".join(f"{float(v):.{dp}f}" for v in values) + "]"


def render_row(r: dict) -> str:
    return (f"  t={r['t']} STATE pen_offset={_fmt(r['pen_offset'], 4)} pen_axis={_fmt(r['pen_axis'], 3)} "
            f"goal_axis={_fmt(r['goal_axis'], 3)} pen_angvel={_fmt(r['pen_angvel'], 2)} hand={_fmt(r['hand'], 3)} "
            f"ACTION={_fmt(r['action'], 3)}")


def select_traces(demos: dict, n: int = TRACE_EPISODES) -> list:
    """The first ``n`` sustained-success episodes, in manifest order."""
    return [e for e in demos["episodes"] if e["success"] and e["rows"]][:n]


def trace_block(selected: list, rule: str) -> tuple[str, list]:
    """The rendered packet and the kept steps per episode."""
    lines, kept = ["", f"{HEADER} {KEYFRAMES} steps per episode are shown."], []
    for k, e in enumerate(selected):
        idx = keyframes(e["rows"], rule)
        kept.append(idx)
        lines.append(f"Episode {k + 1} ({len(e['rows'])} steps):")
        lines += [render_row(e["rows"][t]) for t in idx]
    return "\n".join(lines), kept


def parameters_block(parameters: dict | None) -> str:
    if not parameters:
        return ""

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, (int, float)) else "[" + ", ".join(f"{x:.4g}" for x in v) + "]"

    vals = ", ".join(f"{k}={fmt(v)}" for k, v in sorted(parameters.items()))
    return f"\nThe rollout search selected these parameter values for this controller: {vals}\n"


def repair_request(parent_source: str, successes: int, episodes: int, selected: list, rule: str = UNIFORM,
                   parameters: dict | None = None) -> tuple[str, dict]:
    """The request text and its packet metadata (kept steps, sizes, hashes)."""
    head = (REQUEST_TEMPLATE.replace("{goal_phrase}", GOAL_PHRASE).replace("{successes}", str(successes))
            .replace("{episodes}", str(episodes)).replace("{parent}", parent_source.strip())
            .replace("{parameters}", parameters_block(parameters)))
    block, kept = trace_block(selected, rule)
    text = head + block
    return text, {"extraction": EXTRACTION, "keyframe_rule": rule, "keyframes": KEYFRAMES, "kept_steps": kept,
                  "packet_chars": len(block), "request_chars": len(text), "packet_sha256": sha256_text(block),
                  "traces_case_ids": [e["case"] for e in selected]}


def traces_sha256(selected: list) -> str:
    return sha256_text(json.dumps(selected, sort_keys=True))

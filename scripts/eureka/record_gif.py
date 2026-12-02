#!/usr/bin/env python
"""Render Eureka pen-spin rollouts to GIF and MP4, for looking at a controller (nothing here is evidence).

One rollout per process, on a whole frozen manifest in one batch, exactly as the evaluator runs it
(``lares/envs/eureka_pen_spin/runner.py``); cameras watch the chosen environments. Run on the box under the IsaacGym
environment, from the project root:

    export PATH=$HOME/isaacgym_env/bin:$PATH
    python scripts/eureka/record_gif.py --actor expert \
        --manifest config/eureka_pen_spin/manifests/eureka_pen_spin_qualification_s6001.yaml \
        --env-index 0 1 2 --out-dir logs/eureka_pen_spin/gifs/expert
    python scripts/eureka/record_gif.py --actor <policy_source.py>:<state.pt> --manifest <frozen.yaml> --out-dir <dir>

``--actor``: ``expert`` (the frozen Eureka checkpoint), ``hold`` (the reset posture), ``replay:<actions.npz>`` (an
open-loop replay, row ``i`` to case ``i``), ``takeover:<step>:<actor>`` (that actor, then the expert), or a generated policy as ``<source.py>:<state.pt>``. The translucent pen beside the hand is the env's goal marker.
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

from lares.envs.eureka_pen_spin import runner as runner_module  # noqa: E402  (isaacgym before torch)

import torch  # noqa: E402

from lares.envs.eureka_pen_spin import cases, child  # noqa: E402
from lares.envs.eureka_pen_spin.backend import DEFAULT_CHECKPOINT, EXECUTION  # noqa: E402
from lares.envs.eureka_pen_spin.expert import CHECKPOINT_SHA256  # noqa: E402
from lares.eval.manifest import EvaluationManifest  # noqa: E402
from lares.utils.hashing import sha256_file  # noqa: E402


def actor_spec(name: str) -> dict:
    if name == "expert":
        return {"kind": "eureka_expert", "checkpoint": DEFAULT_CHECKPOINT, "checkpoint_sha256": CHECKPOINT_SHA256}
    if name == "hold":
        return {"kind": "hold"}
    if name.startswith("replay:"):   # open-loop replay of a recorded (cases, T, 20) action array (a control arm)
        path = name.split(":", 1)[1]
        return {"kind": "replay", "actions_path": path, "actions_sha256": sha256_file(path)}
    if name.startswith("takeover:"):  # takeover:<switch step>:<first actor>, the expert from the switch step on
        _, step, first = name.split(":", 2)
        return {"kind": "takeover", "first": actor_spec(first), "second": actor_spec("expert"),
                "switch_step": int(step)}
    source, state = name.split(":")
    sd = torch.load(state, weights_only=True)
    return {"kind": "symbolic", "source": open(source, encoding="utf-8").read(), "state_path": state,
            "obs_dim": cases.OBS_DIM, "action_dim": cases.NUM_ACTIONS, "fixed_action_scale": 0.1,
            "execution": EXECUTION, "parameters": len(sd)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--actor", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--env-index", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eureka-root", default=runner_module.DEFAULT_EUREKA_ROOT)
    ap.add_argument("--frame-every", type=int, default=2, help="control steps per frame (2 = 30 fps)")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--eye", type=float, nargs=3, default=[0.32, -0.45, 0.80])
    ap.add_argument("--target", type=float, nargs=3, default=[0.0, -0.37, 0.60])
    args = ap.parse_args()

    import imageio

    manifest = EvaluationManifest.load(args.manifest)
    cameras = {"envs": args.env_index, "width": args.width, "height": args.height, "eye": args.eye, "target": args.target}
    runner = runner_module.EurekaBatchRunner(len(manifest), args.eureka_root, cameras=cameras)
    ctrl = child.build_controller(actor_spec(args.actor), cases.TASK_ID)
    if hasattr(ctrl, "attach"):
        ctrl.attach(runner.env)
    trace = runner.run(manifest, ctrl, record_obs=True, frame_every=args.frame_every)
    rows = cases.reduce_episodes(trace)
    os.makedirs(args.out_dir, exist_ok=True)
    fps = int(round(1.0 / (cases.CONTROL_DT * args.frame_every)))
    recorded = []
    for k, i in enumerate(trace["frame_envs"]):
        row = rows[i]
        frames = trace["frames"][k][: max(1, -(-row["length"] // args.frame_every))]  # this episode only
        stem = os.path.join(args.out_dir, row["case_id"])
        imageio.mimsave(stem + ".gif", frames, duration=1000.0 / fps, loop=0)
        imageio.mimsave(stem + ".mp4", frames, fps=fps)
        recorded.append({"env": i, "gif": stem + ".gif", "mp4": stem + ".mp4", **row})
        print(f"{row['case_id']}: sustained={row['sustained']} goals={row['goals']} tail_goals={row['tail_goals']} "
              f"length={row['length']} -> {stem}.gif")
    n = len(rows)
    summary = {"actor": args.actor, "manifest": args.manifest, "manifest_sha256": sha256_file(args.manifest),
               "rendered": True, "cases": n, "sustained": int(sum(r["sustained"] for r in rows)),
               "dropped": int(sum(not r["completed"] for r in rows)), "rule": cases.success_rule_text(),
               "camera": {"eye": args.eye, "target": args.target, "fps": fps}, "recorded": recorded}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{summary['sustained']}/{n} sustained, {summary['dropped']} dropped (whole manifest)")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # IsaacGym's teardown can crash after the files are written

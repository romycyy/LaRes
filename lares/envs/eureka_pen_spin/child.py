"""One Eureka pen-spin evaluation in a fresh IsaacGym process (``python -m lares.envs.eureka_pen_spin.child req``).

Reads a request written by :class:`~lares.envs.eureka_pen_spin.backend.EurekaPenSpinStream`, builds the actor (a
generated symbolic policy from its source and state, executed as ``clamp(mean, -1, 1)``; the frozen Eureka expert, its
checkpoint hash checked; or the hold pose), runs every case of the manifest in one batch and writes the response:
per-episode rows and, when asked, observation and action traces. Run under the IsaacGym environment only (Python 3.8).
"""

from __future__ import annotations

import json
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

REDUCER = ("sustained: time-out without a fall and at least {goals} goals reached in the final {window} steps")


def build_policy(source: str, state: dict, scale: float, obs_dim: int, action_dim: int, env_id: str):
    """A generated policy rebuilt from its source and state under ``env_id``'s observation schema."""
    from lares.core.obs_schema import active_schema, get_obs_schema
    from lares.core.policy_generation import GENERATED_IMPORTS

    ns = {}
    exec(GENERATED_IMPORTS + source, ns)
    with active_schema(get_obs_schema(env_id)):
        policy = ns["GeneratedPolicy"](int(obs_dim), int(action_dim))
    policy.fixed_action_scale = float(scale)
    policy.load_state_dict(state)
    policy._generated_source = source
    policy.eval()
    return policy


class SymbolicController:
    """A generated SymbolicPolicy behind the runner's controller interface."""

    name = "symbolic_policy"

    def __init__(self, spec: dict, env_id: str):
        import torch

        self.policy = build_policy(spec["source"], torch.load(spec["state_path"], weights_only=True),
                                   spec["fixed_action_scale"], spec["obs_dim"], spec["action_dim"], env_id)
        self.params = {"execution": spec["execution"]}

    def reset(self, ctx):
        reset = getattr(self.policy, "reset_diagnostics", None)
        if callable(reset):
            reset()

    def raw(self, obs):
        """The policy mean, unclamped (NaN read as 0). The policy runs on the CPU, as every MetaWorld evaluation
        does: generated code builds constants with ``torch.tensor(...)`` inside ``forward``."""
        import torch

        with torch.no_grad():
            mean, _ = self.policy(obs.detach().float().cpu())
        return torch.nan_to_num(mean, nan=0.0)

    def __call__(self, obs, t, ctx):
        return self.raw(obs).clamp(-1.0, 1.0).to(obs.device)


def build_controller(spec: dict, env_id: str):
    from lares.envs.eureka_pen_spin import expert

    if spec["kind"] == "eureka_expert":
        return expert.EurekaExpertController(os.path.expanduser(spec["checkpoint"]), spec["checkpoint_sha256"])
    if spec["kind"] == "hold":
        return expert.HoldController()
    if spec["kind"] == "replay":
        return expert.ReplayController(spec["actions_path"], spec.get("actions_sha256", ""))
    if spec["kind"] == "symbolic":
        return SymbolicController(spec, env_id)
    if spec["kind"] == "takeover":
        return expert.TakeoverController(build_controller(spec["first"], env_id), build_controller(spec["second"], env_id),
                                         spec["switch_step"])
    raise ValueError("unknown actor kind {!r}".format(spec["kind"]))


def write_queried_actions(req: dict, env_id: str) -> None:
    """The actor's raw (unclamped) output at given observations: no simulator, no episode."""
    import numpy as np
    import torch

    from lares.utils.hashing import sha256_file

    obs = np.load(req["query_path"])["obs"].astype(np.float32)
    ctrl = build_controller(req["actor"], env_id)
    if not hasattr(ctrl, "raw"):
        raise SystemExit("actor kind {!r} cannot be queried".format(req["actor"]["kind"]))
    out = [ctrl.raw(torch.as_tensor(obs[a:a + 1024])).detach().cpu().numpy() for a in range(0, len(obs), 1024)]
    path = req["response_path"].replace(".response.json", ".actions.npz")
    np.savez_compressed(path, actions=np.concatenate(out, axis=0))
    with open(req["response_path"], "w", encoding="utf-8") as f:
        json.dump({"actions_path": path, "actions_sha256": sha256_file(path), "queries": int(len(obs)), "episodes": []}, f)


def main(request_path: str) -> None:
    with open(request_path, encoding="utf-8") as f:
        req = json.load(f)
    if req.get("mode") != "query":
        import isaacgym  # noqa: F401  (must precede torch, which ``lares.eval`` imports)
    from lares.envs.eureka_pen_spin import cases

    if req.get("mode") == "query":
        write_queried_actions(req, cases.TASK_ID)
        return
    from lares.envs.eureka_pen_spin import runner as runner_module  # isaacgym before torch

    import numpy as np

    from lares.eval.manifest import EvaluationManifest
    from lares.utils.hashing import sha256_file

    manifest = EvaluationManifest.load(req["manifest_path"])
    runner = runner_module.EurekaBatchRunner(len(manifest), req.get("eureka_root", runner_module.DEFAULT_EUREKA_ROOT),
                                             req.get("device", "cuda:0"))
    if req.get("mode") == "reset_obs":
        obs, _ = runner.reset(manifest)
        with open(req["response_path"], "w", encoding="utf-8") as f:
            json.dump({"manifest_id": manifest.manifest_id, "observations": obs.detach().cpu().numpy().tolist(),
                       "episodes": []}, f)
        return
    ctrl = build_controller(req["actor"], cases.TASK_ID)
    if hasattr(ctrl, "attach"):
        ctrl.attach(runner.env)
    trace = runner.run(manifest, ctrl, record_obs=True)
    response = {"request_path": request_path, "manifest_id": manifest.manifest_id, "actor_kind": req["actor"]["kind"],
                "episodes": cases.reduce_episodes(trace),
                "reducer": REDUCER.format(goals=cases.TAIL_GOALS_MIN, window=cases.TAIL_WINDOW)}
    if req.get("record"):
        path = req["response_path"].replace(".response.json", ".trace.npz")
        np.savez_compressed(path, **{k: trace[k] for k in ("obs", "actions", "length", "completed", "goal", "goal_dist",
                                                           "axial_rate", "transverse_rate", "spin_rate")})
        response["trace_path"] = path
        response["trace_sha256"] = sha256_file(path)
    with open(req["response_path"], "w", encoding="utf-8") as f:
        json.dump(response, f, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)  # IsaacGym's teardown can crash after the response is written; the response is the result

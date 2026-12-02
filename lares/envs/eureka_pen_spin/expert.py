"""Eureka's released pen-spinning policy behind the runner's controller interface (torch only; no simulator import).

``EurekaPenSpinning.pth`` is an rl_games ``continuous_a2c_logstd`` checkpoint (211-d ``full_state`` observation, 20
actions, running mean/std input normalisation, a 512-512-256-128 ELU MLP). ``EurekaActor`` rebuilds the deterministic
actor from the state dict exactly as rl_games' player runs it in ``test=True``: the env clamps the observation to
+/-5, the normaliser clamps to +/-5, and the action is ``clamp(mu, -1, 1)``. No training code is involved.
"""

from __future__ import annotations

import torch

from lares.utils.hashing import sha256_file

#: The released checkpoint (github.com/eureka-research/Eureka, isaacgymenvs/isaacgymenvs/checkpoints).
CHECKPOINT_SHA256 = "d90b6ac8611bf64ce67ae0b4c1220bd7e82d55823468f12a52b4c53b667ba262"
NORM_EPSILON = 1e-5


class EurekaActor(torch.nn.Module):
    """The checkpoint's actor, deterministic: ``obs (N, 211) -> action (N, 20)`` in [-1, 1]."""

    def __init__(self, state: dict):
        super().__init__()
        m = state["model"]
        self.register_buffer("mean", m["running_mean_std.running_mean"].float())
        self.register_buffer("var", m["running_mean_std.running_var"].float())
        layers = []
        for i in (0, 2, 4, 6):
            w, b = m["a2c_network.actor_mlp.{}.weight".format(i)], m["a2c_network.actor_mlp.{}.bias".format(i)]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            layers += [lin, torch.nn.ELU()]
        self.mlp = torch.nn.Sequential(*layers)
        w = m["a2c_network.mu.weight"]
        self.mu = torch.nn.Linear(w.shape[1], w.shape[0])
        self.mu.weight.data.copy_(w)
        self.mu.bias.data.copy_(m["a2c_network.mu.bias"])
        self.obs_dim = int(self.mean.shape[0])

    def raw(self, obs):
        """``mu`` before the action clamp."""
        with torch.no_grad():
            x = torch.clamp((obs - self.mean) / torch.sqrt(self.var + NORM_EPSILON), -5.0, 5.0)
            return self.mu(self.mlp(x))

    def forward(self, obs):
        return torch.clamp(self.raw(obs), -1.0, 1.0)


def load_actor(checkpoint: str, expected_sha256: str = CHECKPOINT_SHA256) -> EurekaActor:
    """The actor of ``checkpoint``, refused if the file is not the frozen one."""
    got = sha256_file(checkpoint)
    if expected_sha256 and got != expected_sha256:
        raise SystemExit("checkpoint {} hash {} != frozen {}".format(checkpoint, got, expected_sha256))
    return EurekaActor(torch.load(checkpoint, map_location="cpu", weights_only=True)).eval()


class EurekaExpertController:
    """The expert as a runner controller: ``controller(obs, t, ctx) -> action``."""

    name = "eureka_expert"

    def __init__(self, checkpoint: str, expected_sha256: str = CHECKPOINT_SHA256):
        self.actor = load_actor(checkpoint, expected_sha256)
        self.params = {"checkpoint": checkpoint, "checkpoint_sha256": expected_sha256}

    def attach(self, env):
        self.actor = self.actor.to(env.device)

    def raw(self, obs):
        return self.actor.raw(obs.to(next(self.actor.parameters()).device))

    def __call__(self, obs, t, ctx):
        return self.actor(obs)


class HoldController:
    """Every joint target held at the reset posture: the scored stand-in for doing nothing."""

    name = "hold_pose"
    params = {}

    def reset(self, ctx):
        self.action = ctx.hold_action

    def __call__(self, obs, t, ctx):
        return self.action


class TakeoverController:
    """``first`` until ``switch_step``, ``second`` from then on, inside one uninterrupted rollout: nothing is reset or
    rewritten at the switch. An oracle diagnostic (does the second controller recover from the first one's states),
    never a candidate."""

    name = "takeover"

    def __init__(self, first, second, switch_step: int):
        self.first, self.second, self.switch_step = first, second, int(switch_step)
        self.params = {"switch_step": self.switch_step, "first": getattr(first, "name", None),
                       "second": getattr(second, "name", None)}

    def attach(self, env):
        for c in (self.first, self.second):
            if hasattr(c, "attach"):
                c.attach(env)

    def reset(self, ctx):
        for c in (self.first, self.second):
            if hasattr(c, "reset"):
                c.reset(ctx)

    def __call__(self, obs, t, ctx):
        return (self.first if t < self.switch_step else self.second)(obs, t, ctx)


class ReplayController:
    """Open-loop replay: case ``i`` is sent row ``i`` of a recorded ``(cases, T, 20)`` action array, step by step,
    whatever it observes. Past the end of the recording the last action is held."""

    name = "replay"

    def __init__(self, actions_path: str, expected_sha256: str = ""):
        import numpy as np

        got = sha256_file(actions_path)
        if expected_sha256 and got != expected_sha256:
            raise SystemExit("replay actions {} hash {} != recorded {}".format(actions_path, got, expected_sha256))
        self.actions = torch.as_tensor(np.load(actions_path)["actions"], dtype=torch.float)
        self.params = {"actions_path": actions_path, "actions_sha256": got}

    def attach(self, env):
        self.actions = self.actions.to(env.device)

    def raw(self, obs):
        raise SystemExit("a replay has no response to an observation; it cannot be queried")

    def __call__(self, obs, t, ctx):
        if self.actions.shape[0] != obs.shape[0]:
            raise ValueError("replay holds {} cases, the batch has {}".format(self.actions.shape[0], obs.shape[0]))
        return self.actions[:, min(int(t), self.actions.shape[1] - 1)].to(obs.device)

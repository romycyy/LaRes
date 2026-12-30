"""IsaacGym-only process. The batch interface is private to parity checks."""
import argparse
from pathlib import Path

from lares.envs.eureka_pen_spin import runner, cases
import torch
import numpy as np
from services.simulator.rpc import serve
from services.simulator.io import reject_unless
from .benchmark import validate, TASK, MAX_ROWS


class Session:
    def __init__(self, args):
        manifest = cases.load_frozen(args.manifest)
        self.n = len(manifest)
        self.parity = args.parity
        if self.n != (64 if args.parity else 1):
            raise ValueError("Unexpected batch size")
        self.metadata = {"task": TASK}
        self.episode_id = args.episode
        self.step_id = 0
        self.output = Path(args.output)
        self.runner = runner.EurekaBatchRunner(self.n)
        self.obs, self.ctx = self.runner.reset(manifest)
        env = self.runner.env
        self.terminated = self.truncated = False
        self.spin_axis = torch.as_tensor(cases.spin_axis(env.goal_init_state[0, 3:7].cpu().numpy()),
                                         device=env.device, dtype=torch.float)
        self.live = torch.ones(self.n, dtype=torch.bool, device=env.device)
        self.length = torch.zeros(self.n, dtype=torch.long, device=env.device)
        self.completed = torch.zeros_like(self.live)
        self.goals = torch.zeros_like(self.length)
        self.tail = torch.zeros_like(self.length)
        self.trace = {key: [] for key in ("obs", "actions", "goal", "spin_rate", "goal_dist")}

    def step(self, row):
        env = self.runner.env
        action = torch.as_tensor(row, device=env.device, dtype=torch.float).clamp(-1, 1)
        self.trace["obs"].append(self.obs.cpu().numpy().copy())
        self.trace["actions"].append(action.cpu().numpy())
        result, _, done, _ = env.step(action)
        self.obs = result["obs"]
        self.step_id += 1
        dist = torch.linalg.norm(env.object_pos - env.goal_pos, dim=-1)
        goal = self.live & env.reset_goal_buf.bool()
        spin = (env.object_angvel * self.spin_axis).sum(-1)
        self.trace["spin_rate"].append(torch.where(self.live, spin, torch.nan).cpu().numpy())
        self.trace["goal_dist"].append(torch.where(self.live, dist, torch.nan).cpu().numpy())
        self.trace["goal"].append(goal.cpu().numpy())
        self.goals += goal
        if self.step_id > cases.HORIZON - cases.TAIL_WINDOW:
            self.tail += goal
        self.length += self.live
        self.completed |= self.live & done.bool() & (dist < cases.FALL_DIST)
        self.live &= ~done.bool()
        self.terminated = not bool(self.live.any())

    def packet(self):
        done = not bool(self.live.any())
        state = self.obs.cpu().tolist()
        if self.parity:
            return {"episode_id": self.episode_id, "step_id": self.step_id, "state": state, "done": done}
        retained = bool(self.completed[0])
        sustained = retained and self.step_id == cases.HORIZON and int(self.tail[0]) >= cases.TAIL_GOALS_MIN
        return {"episode_id": self.episode_id, "step_id": self.step_id, "state": state[0],
                "done": done, "goals": int(self.goals[0]), "sustained": sustained,
                "end_reason": ("timeout" if retained else "drop") if done else None}

    def dispatch(self, op, args):
        reject_unless(args.get("episode_id") == self.episode_id and args.get("step_id") == self.step_id,
                      "Stale episode or step")
        if op == "observe":
            return self.packet()
        reject_unless(op == "step" and bool(self.live.any()), "No active episode")
        if self.parity:
            rows = np.asarray(args["actions"], dtype=np.float32)
            reject_unless(rows.ndim == 3 and rows.shape[1:] == (64, 20)
                          and 1 <= len(rows) <= MAX_ROWS and np.isfinite(rows).all(), "Invalid parity batch")
        else:
            validate("eureka_step", {"actions": args["actions"]})
            rows = np.asarray(args["actions"], dtype=np.float32)[:, None, :]
        for row in rows:
            if self.step_id >= cases.HORIZON or not bool(self.live.any()):
                break
            self.step(row)
        return self.packet()

    def _write_summary(self, reason):
        if not self.step_id:
            return
        trace = {key: np.stack(values, axis=1 if key in ("obs", "actions") else 0)
                 for key, values in self.trace.items()}
        np.savez_compressed(self.output / "trace.npz", **trace, length=self.length.cpu().numpy(),
                            completed=self.completed.cpu().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("episode")
    parser.add_argument("output")
    parser.add_argument("--parity", action="store_true")
    serve(Session(parser.parse_args()), 0)

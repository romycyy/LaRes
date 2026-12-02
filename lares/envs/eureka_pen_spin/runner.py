"""Run a controller on every case of a Eureka pen-spin manifest in one batched IsaacGym env.

Runs only under the box's IsaacGym environment (Python 3.8, ``~/isaacgym_env``; Eureka's ``isaacgymenvs`` importable).
``import isaacgym`` must precede ``import torch``, so import this module before anything that imports torch.

The task is Eureka's ``ShadowHandSpin`` unchanged except for where a reset's random vector comes from: each
environment's reset reads its case's placement (``cases.placements``) in place of ``torch_rand_float``. The first env
step of a run performs that reset while holding the reset posture (``cases.hold_action``), so a controller's first
observation is a real one, not the zero buffer the env hands out before its first step. One run per process.
"""

from __future__ import annotations

import os

import isaacgym  # noqa: F401  (must precede torch)
from isaacgym import gymapi
import numpy as np
import torch

from lares.envs.eureka_pen_spin import cases, layout

DEFAULT_EUREKA_ROOT = "~/Eureka"


def task_config(eureka_root: str, num_envs: int, cameras: bool = False) -> dict:
    """The task block as Eureka's ``train.py`` composes it for ``task=ShadowHandSpin``, without Hydra:
    ``cfg/task/ShadowHandSpin.yaml`` under the top-level keys of ``cfg/config.yaml`` that it interpolates."""
    from omegaconf import OmegaConf

    import isaacgymenvs  # noqa: F401  (registers the config resolvers)

    cfg_dir = os.path.join(os.path.expanduser(eureka_root), "isaacgymenvs", "isaacgymenvs", "cfg")
    root = OmegaConf.create({"num_envs": int(num_envs), "seed": 0, "physics_engine": "physx", "pipeline": "gpu",
                             "sim_device": "cuda:0", "num_threads": 4, "solver_type": 1, "num_subscenes": 4,
                             "task": OmegaConf.load(os.path.join(cfg_dir, "task", "ShadowHandSpin.yaml"))})
    task = OmegaConf.to_container(root.task, resolve=True)
    if task["task"]["randomize"]:
        raise ValueError("ShadowHandSpin.yaml enables domain randomization; placements would not determine a reset")
    if cameras:
        task["env"]["enableCameraSensors"] = True
        task["enableCameraSensors"] = True  # VecTask reads it at the top level
    return task


def make_env(eureka_root: str, num_envs: int, device: str = "cuda:0", cameras=None):
    """Eureka's task with placement-driven resets. ``cameras``: ``{"envs": [...], "width", "height", "eye", "target"}``."""
    import isaacgymenvs.tasks.shadow_hand_spin as task_module
    from isaacgymenvs.utils.utils import set_seed

    set_seed(0)

    class PlacedSpin(task_module.ShadowHandSpin):
        placements = None  # (num_envs, PLACEMENT_DIM) tensor, set by the runner before the first step

        def _create_envs(self, n, spacing, num_per_row):
            super()._create_envs(n, spacing, num_per_row)
            self.cameras = []
            if cameras:
                props = gymapi.CameraProperties()
                props.width, props.height = int(cameras["width"]), int(cameras["height"])
                for i in cameras["envs"]:
                    cam = self.gym.create_camera_sensor(self.envs[i], props)
                    self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*cameras["eye"]),
                                                 gymapi.Vec3(*cameras["target"]))
                    self.cameras.append((i, cam))

        def reset_idx(self, env_ids, goal_env_ids):
            if self.placements is None:
                raise RuntimeError("no placements set: this env resets only from a manifest's cases")
            rows = self.placements[env_ids]
            original = task_module.torch_rand_float
            task_module.torch_rand_float = lambda lo, hi, shape, device: rows.to(device)
            try:
                super().reset_idx(env_ids, goal_env_ids)
            finally:
                task_module.torch_rand_float = original

    env = PlacedSpin(cfg=task_config(eureka_root, num_envs, cameras=bool(cameras)), rl_device=device, sim_device=device,
                     graphics_device_id=0, headless=True, virtual_screen_capture=False, force_render=False)
    check_env(env)
    return env


def check_env(env) -> None:
    """Refuse a simulator that disagrees with the constants ``cases`` and ``layout`` pin."""
    hand = env.gym.find_actor_handle(env.envs[0], "hand")
    names = tuple(n.split(":")[-1] for n in env.gym.get_actor_dof_names(env.envs[0], hand))
    problems = []
    if names != layout.DOF_NAMES:
        problems.append("joint order {}".format(names))
    if tuple(env.actuated_dof_indices.tolist()) != layout.ACTUATED_INDICES:
        problems.append("actuated joints {}".format(env.actuated_dof_indices.tolist()))
    for label, got, want in (("lower", env.shadow_hand_dof_lower_limits, layout.DOF_LOWER),
                             ("upper", env.shadow_hand_dof_upper_limits, layout.DOF_UPPER)):
        if not np.allclose(got.cpu().numpy(), want, atol=1e-4):
            problems.append("joint {} limits".format(label))
    for label, got, want in (("observations", env.num_obs, cases.OBS_DIM), ("actions", env.num_actions, cases.NUM_ACTIONS),
                             ("episode length", int(env.max_episode_length), cases.ENV_EPISODE_LENGTH),
                             ("fall distance", float(env.fall_dist), cases.FALL_DIST),
                             ("goal tolerance", 2.0 * float(env.success_tolerance), cases.GOAL_TOLERANCE),
                             ("reset joint noise", float(env.reset_dof_pos_noise), cases.RESET_DOF_POS_NOISE)):
        if abs(float(got) - float(want)) > 1e-6:
            problems.append("{} {} != {}".format(label, got, want))
    if abs(float(env.dt) - cases.CONTROL_DT) > 1e-4 or float(env.act_moving_average) != 1.0:
        problems.append("control step or action averaging")
    if problems:
        raise RuntimeError("the simulator's task differs from lares.envs.eureka_pen_spin: " + "; ".join(problems))


class ControllerContext:
    """What a trusted controller may read beside the observation."""

    def __init__(self, env, hold_action):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.hold_action = hold_action


def grab_frames(env) -> list:
    """One RGB frame per camera. ``fetch_results`` first: VecTask fetches only on the CPU pipeline."""
    env.gym.fetch_results(env.sim, True)
    env.gym.step_graphics(env.sim)
    env.gym.render_all_camera_sensors(env.sim)
    frames = []
    for i, cam in env.cameras:
        img = env.gym.get_camera_image(env.sim, env.envs[i], cam, gymapi.IMAGE_COLOR)
        frames.append(img.reshape(img.shape[0], -1, 4)[..., :3].copy())
    return frames


class EurekaBatchRunner:
    """One manifest, one controller, one process."""

    def __init__(self, num_envs: int, eureka_root: str = DEFAULT_EUREKA_ROOT, device: str = "cuda:0", cameras=None):
        self.env = make_env(eureka_root, num_envs, device, cameras)
        self.num_envs = int(num_envs)
        self.runs = 0

    def reset(self, manifest):
        """Write every case's placement (the settle step); returns ``(first observation, context)``."""
        if self.runs:
            raise RuntimeError("a second run in one process is not supported; start a fresh process per run")
        self.runs += 1
        vecs = cases.resolve_placements(manifest)
        if len(vecs) != self.num_envs:
            raise ValueError("manifest has {} cases, runner holds {} envs".format(len(vecs), self.num_envs))
        env = self.env
        env.placements = torch.as_tensor(vecs, dtype=torch.float, device=env.device)
        hold = torch.as_tensor(cases.hold_action(vecs), dtype=torch.float, device=env.device)
        env.reset_buf[:] = 1
        obs = env.step(hold)[0]["obs"]
        return obs, ControllerContext(env, hold)

    def run(self, manifest, controller, *, record_obs: bool = False, frame_every: int = 0) -> dict:
        obs, ctx = self.reset(manifest)
        env, n, T = self.env, self.num_envs, cases.HORIZON
        if hasattr(controller, "reset"):
            controller.reset(ctx)
        z = torch.tensor([0.0, 0.0, 1.0], device=env.device).repeat(n, 1)
        from isaacgym.torch_utils import quat_apply

        u = torch.as_tensor(cases.spin_axis(env.goal_init_state[0, 3:7].cpu().numpy()), dtype=torch.float,
                            device=env.device)
        alive = torch.ones(n, dtype=torch.bool, device=env.device)
        length = torch.zeros(n, dtype=torch.long, device=env.device)
        completed = torch.zeros(n, dtype=torch.bool, device=env.device)
        rec = {k: torch.full((T, n), float("nan"), device=env.device)
               for k in ("goal_dist", "axial_rate", "transverse_rate", "spin_rate", "reward")}
        goal = torch.zeros((T, n), dtype=torch.bool, device=env.device)
        obs_trace, act_trace, frames = [], [], [[] for _ in env.cameras]
        for t in range(T):
            action = controller(obs, t, ctx).clamp(-1.0, 1.0)
            if record_obs:
                obs_trace.append(obs.detach().cpu().numpy())
                act_trace.append(action.detach().cpu().numpy())
            obs_d, reward, done, _ = env.step(action)
            obs = obs_d["obs"]
            live = alive.clone()
            w = env.object_angvel
            axis = quat_apply(env.object_rot, z)
            w_ax = (w * axis).sum(-1)
            dist = torch.linalg.norm(env.object_pos - env.goal_pos, dim=-1)
            for key, value in (("goal_dist", dist), ("axial_rate", w_ax),
                               ("transverse_rate", torch.linalg.norm(w - w_ax[:, None] * axis, dim=-1)),
                               ("spin_rate", (w * u).sum(-1)), ("reward", reward)):
                rec[key][t] = torch.where(live, value, rec[key][t])
            goal[t] = live & env.reset_goal_buf.bool()
            length = torch.where(live, length + 1, length)
            done = done.bool()
            completed = torch.where(live & done, dist < cases.FALL_DIST, completed)
            alive = live & ~done
            if frame_every and t % frame_every == 0:
                for k, img in enumerate(grab_frames(env)):
                    frames[k].append(img)
            if not bool(alive.any()) and not frame_every:
                break
        out = {
            "manifest_id": manifest.manifest_id,
            "case_ids": [c.case_id for c in manifest.episodes],
            "task_hashes": [c.task_hash for c in manifest.episodes],
            "max_episode_length": T,
            "length": length.cpu().numpy(),
            "completed": completed.cpu().numpy(),
            "goal": goal.cpu().numpy(),
        }
        out.update({k: v.cpu().numpy() for k, v in rec.items()})
        if record_obs:
            # (cases, T, dim): case-major, unlike the (T, cases) per-step arrays above.
            out["obs"] = np.stack(obs_trace, axis=1)
            out["actions"] = np.stack(act_trace, axis=1)
        if frame_every:
            out["frames"] = frames
            out["frame_envs"] = [i for i, _ in env.cameras]
        return out

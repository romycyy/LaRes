"""Qualify Eureka's released pen-spinning checkpoint in its own simulator, and render it (no training).

Runs ``EurekaPenSpinning.pth`` deterministically in Eureka's IsaacGym ``ShadowHandSpin`` task, one episode per
environment from a common reset, and records what the pen actually does:

- goals reached (each goal is the previous one turned 10 degrees about the pen's local y axis, i.e. end over end),
- falls (episode shorter than the 599-step time-out),
- from the recorded angular velocity (``spin_geometry.spin_summary``): rotation about the goal's fixed spin axis, the
  long axis's end-over-end travel, roll about the long axis, direction reversals about the spin axis, and how often the
  pen is tipped up past 37 degrees of the spin axis,
- executed-action saturation (fraction of components at +/-1) and pre-clamp means.

What it found on 2026-12-02 (``docs/EXPERT_TASK_MISMATCH_AUDIT.md``): the expert rotates the pen end over end in step
with the goal and about every 0.6 s tips it up through the spin axis and over, which the reward's half-turn flip symmetry
treats as no motion; goal-credited rotation therefore overstates net rotation about the spin axis.

Run on the GPU box under Eureka's Python 3.8 venv, not ``.venv-metaworld`` (it loads only the numpy-only
``spin_geometry`` module from ``lares``, by file path):

    cd ~/eureka_check && export PATH=~/isaacgym_env/bin:$PATH PYTHONPATH=~/eureka_check/pypath
    python ~/LaRes/scripts/eureka/expert_check.py \
        --out-dir ~/LaRes/logs/pen_spin/eureka_expert/check_s<seed> --seed <seed> --num-envs 256 --render-envs 3

``~/eureka_check/pypath`` holds a symlink to ``~/Eureka/eureka`` only (Eureka's ``rlgames_utils`` imports it; putting
``~/Eureka`` itself on the path shadows ``isaacgymenvs`` with a namespace package).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import isaacgym  # noqa: F401  (must precede torch)
from isaacgym import gymapi

import numpy as np
import torch

EUREKA_ROOT = os.path.expanduser(os.environ.get("EUREKA_ROOT", "~/Eureka"))
IGE_DIR = os.path.join(EUREKA_ROOT, "isaacgymenvs", "isaacgymenvs")
CHECKPOINT = os.path.join(IGE_DIR, "checkpoints", "EurekaPenSpinning.pth")
GOAL_STEP_DEG = 10.0  # shadow_hand_spin.reset_target_pose
SAT = 0.999
CONTROL_DT = 1.0 / 60.0  # controlFrequencyInv 1, sim dt 0.01667


def _load_spin_geometry():
    """lares/envs/eureka_pen_spin/spin_geometry.py by file path (numpy only; no lares package import in this venv)."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lares", "envs", "eureka_pen_spin",
                        "spin_geometry.py")
    spec = importlib.util.spec_from_file_location("spin_geometry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load_spin_geometry()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--render-envs", type=int, default=6, help="render the first K environments (0: no rendering)")
    p.add_argument("--steps", type=int, default=600, help="control steps after the common reset (episode is 600)")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    return p.parse_args()


def compose_cfg(args):
    from hydra import compose, initialize_config_dir

    import isaacgymenvs  # noqa: F401  (registers the resolve_default / if resolvers)

    overrides = [
        "task=ShadowHandSpin",
        "test=True",
        "headless=True",
        f"num_envs={args.num_envs}",
        f"seed={args.seed}",
        f"checkpoint={args.checkpoint}",
        "wandb_activate=False",
    ]
    with initialize_config_dir(config_dir=os.path.join(IGE_DIR, "cfg"), version_base="1.1"):
        cfg = compose(config_name="config", overrides=overrides)
    return cfg


def add_cameras(task_cls, k, width, height, store):
    """Wrap create_sim so the first k environments get an oblique and a top-down camera."""
    original = task_cls.create_sim

    def create_sim(self):
        original(self)
        store["cams"] = []
        props = gymapi.CameraProperties()
        props.width, props.height = width, height
        props.horizontal_fov = 55.0
        for i in range(min(k, len(self.envs))):
            env = self.envs[i]
            oblique = self.gym.create_camera_sensor(env, props)
            self.gym.set_camera_location(oblique, env, gymapi.Vec3(0.32, -0.78, 0.86), gymapi.Vec3(0.0, -0.36, 0.5))
            top = self.gym.create_camera_sensor(env, props)
            self.gym.set_camera_location(top, env, gymapi.Vec3(0.0, -0.30, 0.98), gymapi.Vec3(0.0, -0.37, 0.5))
            store["cams"].append((env, oblique, top))

    task_cls.create_sim = create_sim


def build_player(cfg):
    from isaacgymenvs.tasks import isaacgym_task_map
    from isaacgymenvs.utils.reformat import omegaconf_to_dict
    from isaacgymenvs.utils.rlgames_utils import RLGPUEnv
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    import isaacgymenvs

    sys.path.insert(0, IGE_DIR)
    from train import preprocess_train_config  # Eureka's own train-config preprocessing

    def create_env(**kwargs):
        return isaacgymenvs.make(cfg.seed, cfg.task_name, cfg.task.env.numEnvs, cfg.sim_device, cfg.rl_device,
                                 cfg.graphics_device_id, cfg.headless, cfg.multi_gpu, False, False, cfg, **kwargs)

    env_configurations.register("rlgpu", {"vecenv_type": "RLGPU", "env_creator": create_env})
    vecenv.register("RLGPU", lambda config_name, num_actors, **kw: RLGPUEnv(config_name, num_actors, **kw))
    rlg = preprocess_train_config(cfg, omegaconf_to_dict(cfg.train))
    runner = Runner()
    runner.load(rlg)
    player = runner.create_player()
    player.restore(cfg.checkpoint)
    player.has_batch_dimension = True
    return player, isaacgym_task_map


def policy_mu(player, obs):
    """The deterministic action before rl_games clamps it (PpoPlayerContinuous.get_action with is_deterministic)."""
    obs = player._preproc_obs(obs)
    with torch.no_grad():
        res = player.model({"is_train": False, "prev_actions": None, "obs": obs, "rnn_states": player.states})
    return res["mus"]


def overlay(frame, lines, yaw):
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 14 * len(lines) + 6], fill=(0, 0, 0))
    for j, s in enumerate(lines):
        d.text((6, 3 + 14 * j), s, fill=(255, 255, 255))
    if yaw is not None:  # long-axis direction seen from above (top view only)
        cx, cy, r = im.width - 34, 14 * len(lines) + 40, 26
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255))
        dx, dy = r * np.cos(yaw), -r * np.sin(yaw)
        d.line([cx - dx, cy - dy, cx + dx, cy + dy], fill=(255, 200, 0), width=3)
    return np.asarray(im)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = compose_cfg(args)
    from omegaconf import open_dict

    with open_dict(cfg.task):
        cfg.task.enableCameraSensors = bool(args.render_envs)  # keeps the graphics device when headless

    from isaacgymenvs.tasks import isaacgym_task_map

    store = {}
    if args.render_envs:
        add_cameras(isaacgym_task_map["ShadowHandSpin"], args.render_envs, args.width, args.height, store)
    player, _ = build_player(cfg)
    env = player.env
    task = getattr(env, "env", env)  # rl_games hands the player the VecTask itself
    gym, sim = task.gym, task.sim
    n, T = task.num_envs, int(args.steps)

    rec = {k: np.zeros((T, n) + s, np.float32) for k, s in [
        ("obj_rot", (4,)), ("obj_pos", (3,)), ("obj_angvel", (3,)), ("goal_rot", (4,)), ("action", (20,)),
        ("mu", (20,))]}
    rec.update({k: np.zeros((T, n), np.float32) for k in ("successes", "progress", "done")})
    frames = [[] for _ in store.get("cams", [])]

    obs = env.reset()
    # The first step resets every environment (reset_buf starts at one); its action comes from the pre-reset
    # observation, as in rl_games' own player. Step 0 below is that reset step; the episode is steps 1..T-1.
    t0 = time.time()
    for t in range(T):
        o = obs["obs"] if isinstance(obs, dict) else obs
        mu = policy_mu(player, o)
        action = torch.clamp(mu, -1.0, 1.0)
        obs, _, dones, _ = env.step(action)
        rec["obj_rot"][t] = task.object_rot.cpu().numpy()
        rec["obj_pos"][t] = task.object_pos.cpu().numpy()
        rec["obj_angvel"][t] = task.object_angvel.cpu().numpy()
        rec["goal_rot"][t] = task.goal_rot.cpu().numpy()
        rec["action"][t] = action.cpu().numpy()
        rec["mu"][t] = mu.cpu().numpy()
        rec["successes"][t] = task.successes.cpu().numpy()
        rec["progress"][t] = task.progress_buf.cpu().numpy()
        rec["done"][t] = dones.cpu().numpy()
        if frames:
            gym.fetch_results(sim, True)  # GPU pipeline: without it every rendered frame is the first one
            gym.step_graphics(sim)
            gym.render_all_camera_sensors(sim)
            for i, (e, cam_o, cam_t) in enumerate(store["cams"]):
                views = []
                for cam in (cam_o, cam_t):
                    img = gym.get_camera_image(sim, e, cam, gymapi.IMAGE_COLOR)
                    views.append(img.reshape(args.height, args.width, 4)[..., :3])
                frames[i].append(views)
    wall = time.time() - t0

    # ---- per-environment first-episode metrics (steps 1..end of that episode)
    # Eureka's goal quaternion is not unit (|g| = 1.281: its initial goal is unnormalised), so normalise it here; the
    # env's own rot_dist uses it unnormalised, which makes goals slightly harder to reach, not easier.
    goal = rec["goal_rot"] / np.linalg.norm(rec["goal_rot"], axis=-1, keepdims=True)
    axis = sg.unit(sg.rotate(rec["obj_rot"], [0.0, 0.0, 1.0], scalar_first=False))  # pen long axis = local z
    spin_axis = sg.unit(sg.rotate(goal, [0.0, 1.0, 0.0], scalar_first=False))  # the goal turns about its local y
    rows = []
    for i in range(n):
        d = np.nonzero(rec["done"][1:, i])[0]
        end = int(d[0]) + 1 if d.size else T - 1  # inclusive index of the episode's last step
        sl = slice(1, end + 1)
        length = int(rec["progress"][end, i])
        u = spin_axis[1, i]
        ss = sg.spin_summary(axis[sl, i], rec["obj_angvel"][sl, i], CONTROL_DT, spin_axis=u)
        wu = rec["obj_angvel"][sl, i] @ u
        smooth = np.convolve(wu, np.ones(5) / 5.0, "same")
        sign = np.sign(smooth[np.abs(smooth) > 2.0])  # ignore near-zero rate
        rows.append(dict(
            env=i,
            length=length,
            fell=bool(d.size and length < task.max_episode_length - 1),
            goals=int(rec["successes"][end, i]),
            goal_turns=int(rec["successes"][end, i]) * GOAL_STEP_DEG / 360.0,
            about_spin_axis_turns=ss["about_spin_axis_turns"],
            transverse_turns=ss["transverse_turns"],
            axial_turns=ss["axial_turns"],
            transverse_fraction=ss["transverse_fraction"],
            reversals=int((np.diff(sign) != 0).sum()) if sign.size else 0,
            tipped_fraction=float((np.abs(axis[sl, i] @ u) > 0.8).mean()),
        ))
    act = rec["action"][1:]
    summary = {
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "num_envs": n,
        "steps": T,
        "max_episode_length": int(task.max_episode_length),
        "wall_s": round(wall, 1),
        "episodes": n,
        "fell": int(sum(r["fell"] for r in rows)),
        "timed_out": int(sum(not r["fell"] for r in rows)),
        "goals_median": float(np.median([r["goals"] for r in rows])),
        "goal_turns_median": float(np.median([r["goal_turns"] for r in rows])),
        "about_spin_axis_turns_median": float(np.median([r["about_spin_axis_turns"] for r in rows])),
        "transverse_turns_median": float(np.median([r["transverse_turns"] for r in rows])),
        "axial_turns_abs_median": float(np.median([abs(r["axial_turns"]) for r in rows])),
        "transverse_fraction_median": float(np.median([r["transverse_fraction"] for r in rows])),
        "reversals_median": float(np.median([r["reversals"] for r in rows])),
        "tipped_fraction_median": float(np.median([r["tipped_fraction"] for r in rows])),
        "action_saturation_fraction": float((np.abs(act) >= SAT).mean()),
        "mu_abs_gt1_fraction": float((np.abs(rec["mu"][1:]) > 1.0).mean()),
        "rendered_envs": len(frames),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out_dir, "episodes.json"), "w") as f:
        json.dump(rows, f, indent=1)
    np.savez_compressed(os.path.join(args.out_dir, "trace.npz"), **rec)

    if frames:
        import imageio

        vdir = os.path.join(args.out_dir, "videos")
        os.makedirs(vdir, exist_ok=True)
        sheet = []
        for i, fr in enumerate(frames):
            r = rows[i]
            out = []
            for t, (ob, tp) in enumerate(fr):
                yaw = float(np.arctan2(axis[t, i, 1], axis[t, i, 0]))  # long axis seen from above
                ax_t, tr_t = sg.rates(axis[t, i], rec["obj_angvel"][t, i])
                head = [f"Eureka pen spinning  env {i}  t={t / 60:.2f}s  step {t}",
                        f"goals reached {int(rec['successes'][t, i])} (x10 deg)  "
                        f"axial {float(ax_t):+.1f} rad/s  transverse {float(tr_t):.1f} rad/s"]
                out.append(np.concatenate([overlay(ob, head, None), overlay(tp, ["top view"], yaw)], 1))
            imageio.mimsave(os.path.join(vdir, f"env{i:02d}.mp4"), out, fps=60, macro_block_size=1)
            imageio.mimsave(os.path.join(vdir, f"env{i:02d}_preview.gif"), out[::4][:150], duration=4 / 60, loop=0)
            pick = np.linspace(1, len(out) - 1, 6).astype(int)
            sheet.append(np.concatenate([out[k] for k in pick[:3]], 1))
            sheet.append(np.concatenate([out[k] for k in pick[3:]], 1))
            print(f"env {i}: goals {r['goals']} about-axis turns {r['about_spin_axis_turns']:.2f} fell {r['fell']}",
                  flush=True)
        imageio.imwrite(os.path.join(args.out_dir, "contact_sheet.png"), np.concatenate(sheet[:4], 0))
    print(json.dumps(summary, indent=1), flush=True)
    task.gym.destroy_sim(task.sim)


if __name__ == "__main__":
    main()

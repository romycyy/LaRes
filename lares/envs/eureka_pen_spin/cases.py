"""Evaluation contract for Eureka pen spinning, without IsaacGym: manifests, placements, the episode rule.

Numpy / yaml only (and Python 3.8 compatible: the IsaacGym child imports it).

**Placements.** Eureka's task has no domain randomization (``task.randomize`` is False), so a reset is fully determined
by the one ``uniform(-1, 1)`` vector ``ShadowHandSpin.reset_idx`` draws: 3 for the pen position (x, y, z; scaled by
0.01 m), 2 rotation draws (only the first is used: the pen is tilted by ``0.3 * r`` rad about x and turned ``pi * r``
about its own axis), 24 for the hand's joint positions (0.2 of each joint's range about the zero pose) and 24 for joint
velocities (multiplied by 0). A case's placement is that 53-vector, drawn from ``numpy.random.default_rng(pool_seed)``,
hashed like a MetaWorld ``rand_vec`` and *written* into the simulator by the runner.

**Episode rule (frozen 2026-12-02, before any learner was scored).** The env scores per step: a goal is reached when
the pen is within 0.2 rad of the goal orientation, and the goal then turns 10 degrees about the pen's transverse axis.
An episode is a ``sustained`` success when it runs to the time-out without the pen leaving the hand (centre 0.24 m
from the goal position ends it) and at least ``TAIL_GOALS_MIN`` goals are reached in its final ``TAIL_WINDOW`` steps.
The env's orientation distance accepts a half-turn flip of the pen, so goal count overstates net rotation; the
angular-velocity measures of ``spin_geometry`` are reported beside the rule and are not part of it.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from lares.envs.eureka_pen_spin import spin_geometry
from lares.envs.eureka_pen_spin.layout import (  # noqa: F401  (re-exported)
    ACTUATED_INDICES, DOF_LOWER, DOF_UPPER, OBS_LAYOUT, TASK_ID, VEL_OBS_SCALE,
)
from lares.eval.manifest import (
    SPLIT_DEVELOPMENT,
    EnvironmentSpec,
    EpisodeCase,
    EvaluationManifest,
    TaskPoolSpec,
    _hash_rand_vec,
    assert_disjoint,
)

BENCHMARK = "EurekaPenSpin"
EUREKA_COMMIT = "9eee42808b52d8abc14845d1547bfde886403ccc"
NUM_HAND_DOFS = 24
NUM_ACTIONS = 20
OBS_DIM = sum(size for _, size, _ in OBS_LAYOUT)  # 211
PLACEMENT_DIM = 5 + 2 * NUM_HAND_DOFS  # 53: ShadowHandSpin.reset_idx's rand_floats row
#: The env's ``episodeLength`` is 600 and its time-out fires when the step counter reaches 599. The runner spends the
#: first env step holding the reset posture (so the controller's first observation is a real one), which leaves 598.
ENV_EPISODE_LENGTH = 600
HORIZON = ENV_EPISODE_LENGTH - 2
CONTROL_DT = 1.0 / 60.0
FALL_DIST = 0.24
GOAL_TOLERANCE = 0.2  # rad: successTolerance 0.1, doubled for the pen (``ignore_z_rot``)
GOAL_STEP_DEG = 10.0
TAIL_WINDOW = 120  # the final two seconds of control
TAIL_GOALS_MIN = 60  # goals reached inside the tail window: 300 degrees of goal credit per second
RESET_DOF_POS_NOISE = 0.2
RESET_SEED_BASE = 1_000_000
POLICY_SEED_BASE = 9_000_000


# ---------------------------------------------------------------------------
#  Placements and manifests
# ---------------------------------------------------------------------------


def placements(pool_seed: int, n: int) -> np.ndarray:
    """``(n, PLACEMENT_DIM)`` uniform(-1, 1) reset draws for one pool seed."""
    rng = np.random.default_rng(int(pool_seed))
    return rng.uniform(-1.0, 1.0, size=(int(n), PLACEMENT_DIM))


def placement_dof_pos(vecs) -> np.ndarray:
    """The hand joint positions (rad, simulator joint order) ``reset_idx`` writes for placement rows ``vecs``."""
    r = np.asarray(vecs, dtype=np.float64)[:, 5:5 + NUM_HAND_DOFS]
    lo, hi = np.asarray(DOF_LOWER), np.asarray(DOF_UPPER)
    return RESET_DOF_POS_NOISE * (lo + (hi - lo) * 0.5 * (r + 1.0))


def hold_action(vecs) -> np.ndarray:
    """The action (20, in [-1, 1]) whose joint targets equal the reset posture: what the runner's settle step sends."""
    idx = list(ACTUATED_INDICES)
    lo, hi = np.asarray(DOF_LOWER)[idx], np.asarray(DOF_UPPER)[idx]
    return np.clip(2.0 * (placement_dof_pos(vecs)[:, idx] - lo) / (hi - lo) - 1.0, -1.0, 1.0)


def _task_id(pool_seed: int, i: int) -> str:
    return "{}:s{}:{:03d}".format(BENCHMARK, pool_seed, i)


def success_rule_text() -> str:
    return ("per step: a goal is reached when the pen is within {} rad of the goal orientation (the goal then turns "
            "{:g} degrees about the pen's transverse axis); episode: sustained = time-out without the pen moving "
            "{} m from the goal position, and at least {} goals reached in the final {} steps").format(
                GOAL_TOLERANCE, GOAL_STEP_DEG, FALL_DIST, TAIL_GOALS_MIN, TAIL_WINDOW)


def environment_spec() -> EnvironmentSpec:
    return EnvironmentSpec(
        package="isaacgym",
        version_or_commit="IsaacGym Preview 4 + eureka-research/Eureka " + EUREKA_COMMIT[:7],
        env_id=TASK_ID,
        env_id_v3=TASK_ID,
        reward_version="isaacgymenvs.tasks.shadow_hand_spin.compute_hand_reward",
        wrappers=("lares.envs.eureka_pen_spin.runner.EurekaBatchRunner",),
        horizon=HORIZON,
        action_scale=tuple(1.0 for _ in range(NUM_ACTIONS)),
        success_rule=success_rule_text(),
    )


def build_manifest(pool_seed: int, n: int, *, split: str = SPLIT_DEVELOPMENT, label: str = "probe") -> EvaluationManifest:
    """A manifest of ``n`` cases, a pure function of ``(pool_seed, n, label)``."""
    vecs = placements(pool_seed, n)
    episodes = [
        EpisodeCase(case_id="{}-{:04d}".format(label, i), task_id=_task_id(pool_seed, i),
                    task_hash=_hash_rand_vec(vecs[i]), reset_seed=RESET_SEED_BASE + i,
                    policy_seed=POLICY_SEED_BASE + i)
        for i in range(int(n))
    ]
    return EvaluationManifest(
        manifest_id="eureka-pen-spin:{}:s{}:n{}".format(label, pool_seed, int(n)),
        environment=environment_spec(),
        pool=TaskPoolSpec(BENCHMARK, TASK_ID, (int(pool_seed),), int(n)),
        split=split,
        episodes=episodes,
    )


def resolve_placements(manifest: EvaluationManifest) -> np.ndarray:
    """Regenerate each case's placement from the pool seed and refuse any whose hash drifted."""
    if manifest.pool.benchmark != BENCHMARK or manifest.environment.env_id != TASK_ID:
        raise ValueError("{} is not a Eureka pen-spin manifest ({!r})".format(manifest.manifest_id, manifest.pool.benchmark))
    if len(manifest.pool.seeds) != 1:
        raise ValueError("{}: a pen-spin pool has exactly one seed".format(manifest.manifest_id))
    seed = manifest.pool.seeds[0]
    pool = placements(seed, manifest.pool.tasks_per_seed)
    out = []
    for case in manifest.episodes:
        i = int(case.task_id.rsplit(":", 1)[1])
        if case.task_id != _task_id(seed, i):
            raise ValueError("{}: task id {!r} does not match the pool".format(case.case_id, case.task_id))
        if _hash_rand_vec(pool[i]) != case.task_hash:
            raise ValueError("placement drift for {}: expected {}".format(case.case_id, case.task_hash))
        out.append(pool[i])
    return np.stack(out) if out else np.zeros((0, PLACEMENT_DIM))


def manifest_path(label: str, pool_seed: int, root: str = "config/eureka_pen_spin/manifests") -> str:
    return os.path.join(root, "eureka_pen_spin_{}_s{}.yaml".format(label, pool_seed))


def freeze_manifest(path: str, manifest: EvaluationManifest) -> bool:
    """Save ``manifest`` at ``path`` unless an identical one is already there; refuse a different one."""
    if os.path.exists(path):
        if EvaluationManifest.load(path).to_dict() != manifest.to_dict():
            raise ValueError("{} exists and differs from the manifest this run builds".format(path))
        return False
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    manifest.save(path)
    return True


def freeze_manifest_set(specs) -> dict:
    """Freeze ``(path, manifest, role)`` triples, refusing a placement shared between any two; ``{role: path}``."""
    specs = list(specs)
    assert_disjoint([m for _, m, _ in specs])  # before any write: a refused set never reaches disk
    for path, manifest, _ in specs:
        freeze_manifest(path, manifest)
    return {role: path for path, _, role in specs}


def load_frozen(path: str) -> EvaluationManifest:
    """The committed manifest at ``path``; a run never builds one."""
    if not os.path.exists(path):
        raise SystemExit("frozen manifest {} missing; build and commit it before the run".format(path))
    return EvaluationManifest.load(path)


# ---------------------------------------------------------------------------
#  Observation layout
# ---------------------------------------------------------------------------


def obs_slices() -> dict:
    out, start = {}, 0
    for name, size, _ in OBS_LAYOUT:
        out[name] = slice(start, start + size)
        start += size
    assert start == OBS_DIM, start
    return out


def pen_axis(q) -> np.ndarray:
    """Unit long axis (local z) of the pen in the world frame, from (x, y, z, w) quaternions."""
    return spin_geometry.unit(spin_geometry.rotate(spin_geometry.unit(q), [0.0, 0.0, 1.0], scalar_first=False))


def spin_axis(goal_rot) -> np.ndarray:
    """The axis the goal turns about (its local y, fixed in the world for a whole episode), from an (x, y, z, w) goal."""
    return spin_geometry.unit(spin_geometry.rotate(spin_geometry.unit(goal_rot), [0.0, 1.0, 0.0], scalar_first=False))


# ---------------------------------------------------------------------------
#  Episode reducers
# ---------------------------------------------------------------------------


def tail_goals(goal, length: int, window: int = TAIL_WINDOW) -> int:
    """Goals reached in the final ``window`` in-play steps."""
    return int(np.asarray(goal[: int(length)], dtype=bool)[-int(window):].sum())


def sustained(goal, length: int, completed: bool, window: int = TAIL_WINDOW, minimum: int = TAIL_GOALS_MIN) -> bool:
    """Ended by time-out (a fall is failure) and at least ``minimum`` goals reached in the final ``window`` steps."""
    return bool(completed) and int(length) >= int(window) and tail_goals(goal, length, window) >= int(minimum)


def failure_label(row: dict) -> Optional[str]:
    """Coarse failure cause: ``dropped`` (the pen left the hand), ``no_spin`` (no goal in the tail), ``slow_spin``."""
    if row["sustained"]:
        return None
    if not row["completed"]:
        return "dropped"
    return "no_spin" if row["tail_goals"] == 0 else "slow_spin"


def reduce_episodes(trace: dict) -> list:
    """Per-episode rows: the rule, its inputs, and the angular-velocity spin measures (in-play steps only)."""
    rows = []
    for i, cid in enumerate(trace["case_ids"]):
        L = int(trace["length"][i])
        g = np.asarray(trace["goal"][:L, i], dtype=bool)
        completed = bool(trace["completed"][i])
        row = {
            "case_id": cid,
            "task_hash": trace["task_hashes"][i],
            "length": L,
            "completed": completed,
            "sustained": sustained(g, L, completed),
            "goals": int(g.sum()),
            "tail_goals": tail_goals(g, L),
            "tail_goal_fraction": float(min(tail_goals(g, L) / float(TAIL_GOALS_MIN), 1.0)),
            "goal_progress": float(g.sum()) / HORIZON,
            "first_goal_step": int(np.argmax(g)) if g.any() else None,
            "axial_turns": float(np.nansum(trace["axial_rate"][:L, i]) * CONTROL_DT / (2 * np.pi)) if L else None,
            "transverse_turns": float(np.nansum(trace["transverse_rate"][:L, i]) * CONTROL_DT / (2 * np.pi)) if L else None,
            "about_spin_axis_turns": float(np.nansum(trace["spin_rate"][:L, i]) * CONTROL_DT / (2 * np.pi)) if L else None,
            "initial_goal_dist": float(trace["goal_dist"][0, i]) if L else None,
            "final_goal_dist": float(trace["goal_dist"][L - 1, i]) if L else None,
            "return": float(np.nansum(trace["reward"][:L, i])),
        }
        if "actions" in trace:
            a = np.asarray(trace["actions"][i, :L])
            row["action_saturation_rate"] = float(np.mean(np.abs(a) > 0.99)) if L else None
        row["failure_label"] = failure_label(row)
        rows.append(row)
    return rows

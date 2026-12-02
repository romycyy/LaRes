"""How much a pen turns end over end versus about its own axis: one numpy-only measure for every simulator.

Our Isaac Lab task (``ShadowHandSpinEnv``) rewards roll about the pen's long axis; Eureka's ``ShadowHandSpin`` asks
for end-over-end rotation (its goal turns 10 degrees about the pen's transverse axis each time it is reached). The two
are told apart by what the *long axis* does: axial roll leaves it where it is, end-over-end spinning sweeps it round.

``spin_summary`` integrates the recorded angular velocity: roll about the long axis versus the long axis's own
angular speed (end-over-end travel), optionally about a fixed spin axis. It needs no world frame beyond the angular
velocity, so it applies unchanged to either simulator's traces. Python 3.8 compatible and free of package imports, so
Eureka's IsaacGym venv can load it by file path.
"""

from __future__ import annotations

import numpy as np


def rotate(q, v, scalar_first: bool):
    """Rotate vector ``v`` (3,) by unit quaternions ``q`` (..., 4); ``scalar_first`` picks (w, x, y, z) or (x, y, z, w)."""
    q = np.asarray(q, dtype=np.float64)
    if scalar_first:
        w, xyz = q[..., :1], q[..., 1:]
    else:
        w, xyz = q[..., 3:4], q[..., :3]
    v = np.broadcast_to(np.asarray(v, dtype=np.float64), xyz.shape)
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def spin_summary(axis, angvel, dt: float, spin_axis=None) -> dict:
    """End-over-end versus axial rotation of one episode, from angular velocity (no pose differencing).

    ``axis`` (T, 3): the pen's long axis per step; ``angvel`` (T, 3): world angular velocity (rad/s). Returns, in
    turns (2 pi):

    - ``axial_turns``: signed integral of the roll about the long axis;
    - ``transverse_turns``: integral of the long axis's own angular speed |w - (w.a) a|, the end-over-end travel;
    - ``about_spin_axis_turns`` (only with ``spin_axis``, a fixed unit vector): signed integral of w.u;
    - ``transverse_fraction``: transverse / (|axial| path + transverse) per-step speeds, 0 for pure roll, 1 for pure
      end-over-end.

    Pose differencing is not used because a pen flicked faster than about 90 degrees per control step, or tipped
    through the spin axis, makes any angle-unwrapping measure ambiguous (checked on Eureka's expert, 2026-12-02).
    Sampled angular velocity still misses rotation between samples, so fast flicks are undercounted, not miscounted.
    """
    axial, transverse = rates(axis, angvel)
    out = {
        "axial_turns": float(axial.sum() * dt / (2 * np.pi)),
        "transverse_turns": float(transverse.sum() * dt / (2 * np.pi)),
        "transverse_fraction": float(transverse.sum() / max(np.abs(axial).sum() + transverse.sum(), 1e-12)),
    }
    if spin_axis is not None:
        u = unit(spin_axis)
        out["about_spin_axis_turns"] = float((np.asarray(angvel, dtype=np.float64) @ u).sum() * dt / (2 * np.pi))
    return out


def rates(axis, angvel):
    """Per-step axial (signed, about the long axis) and transverse (magnitude) angular rate, both rad/s."""
    a = unit(axis)
    w = np.asarray(angvel, dtype=np.float64)
    axial = (w * a).sum(-1)
    transverse = np.linalg.norm(w - axial[..., None] * a, axis=-1)
    return axial, transverse

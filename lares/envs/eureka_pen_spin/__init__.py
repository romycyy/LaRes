"""End-over-end pen spinning in Eureka's IsaacGym ``ShadowHandSpin`` task (the pen-spin benchmark since 2026-12-02).

The task, the simulator and the expert are Eureka's (github.com/eureka-research/Eureka, commit 9eee428, IsaacGym
Preview 4, ``EurekaPenSpinning.pth``): the goal orientation advances 10 degrees about the pen's transverse axis each
time the pen reaches it, so the pen turns end over end. The earlier Isaac Lab task (``deprecated/lares/envs/
isaac_pen_spin``) scored roll about the pen's own long axis; see ``docs/EXPERT_TASK_MISMATCH_AUDIT.md``.

``layout``, ``cases``, ``spin_geometry``, ``expert`` and ``backend`` import neither IsaacGym nor Isaac Lab;
``runner`` and ``child`` run only under the box's Python 3.8 IsaacGym environment (``~/isaacgym_env``), so every module
here and everything ``child`` imports from ``lares`` must stay Python 3.8 compatible.
"""

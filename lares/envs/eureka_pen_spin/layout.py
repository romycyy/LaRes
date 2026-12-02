"""The Eureka pen-spin observation layout, joint orders and task id, importable with nothing else."""

#: The gym-style id the observation schema, the task notes and the manifests are registered under.
TASK_ID = "Eureka-ShadowHandSpin-v0"

VEL_OBS_SCALE = 0.2
FORCE_OBS_SCALE = 10.0
OBS_CLIP = 5.0  # the env clamps every observation component to [-5, 5] (``clipObservations``)

#: (name, size, description): Eureka's ``full_state`` observation (``ShadowHandSpin.compute_full_state``), 211 numbers.
OBS_LAYOUT = (
    ("hand_dof_pos", 24, "hand joint positions, each scaled to [-1, 1] by its joint limits (hand joint order)"),
    ("hand_dof_vel", 24, "hand joint velocities x 0.2"),
    ("hand_dof_force", 24, "hand joint actuation forces x 10"),
    ("obj_pos", 3, "pen centre position in the world frame (m); the pen starts near (0, -0.39, 0.52)"),
    ("obj_rot", 4, "pen orientation quaternion (x, y, z, w); the pen's long axis is its local z"),
    ("obj_linvel", 3, "pen linear velocity (m/s)"),
    ("obj_angvel", 3, "pen angular velocity x 0.2 (world frame)"),
    ("goal_pos", 3, "goal position, fixed at (0, -0.39, 0.48); the episode ends if the pen centre is 0.24 m from it"),
    ("goal_rot", 4, "goal orientation quaternion (x, y, z, w); NOT unit length (norm 1.281)"),
    ("rel_rot", 4, "obj_rot * conj(goal_rot), (x, y, z, w), not normalised"),
    ("fingertip_state", 65, "five fingertips (first, middle, ring, little finger, thumb), 13 numbers each: position "
                            "(3), quaternion (x, y, z, w), linear velocity (3), angular velocity (3)"),
    ("fingertip_force", 30, "five fingertip force-torque sensors, 6 numbers each (force 3, torque 3) x 10"),
    ("last_action", 20, "the previous executed action"),
)

#: The hand's 24 joints in simulator order (what ``hand_dof_pos`` / ``hand_dof_vel`` / ``hand_dof_force`` follow).
DOF_NAMES = (
    "WRJ1", "WRJ0", "FFJ3", "FFJ2", "FFJ1", "FFJ0", "MFJ3", "MFJ2", "MFJ1", "MFJ0", "RFJ3", "RFJ2", "RFJ1", "RFJ0",
    "LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0", "THJ4", "THJ3", "THJ2", "THJ1", "THJ0",
)
#: The 20 actuated joints in action order (the four fingers' distal J0 joints follow J1 through a tendon).
ACTUATED_NAMES = (
    "WRJ1", "WRJ0", "FFJ3", "FFJ2", "FFJ1", "MFJ3", "MFJ2", "MFJ1", "RFJ3", "RFJ2", "RFJ1", "LFJ4", "LFJ3", "LFJ2",
    "LFJ1", "THJ4", "THJ3", "THJ2", "THJ1", "THJ0",
)
ACTUATED_INDICES = tuple(DOF_NAMES.index(n) for n in ACTUATED_NAMES)
#: Joint limits (rad) in ``DOF_NAMES`` order, read from the simulator on 2026-12-02 (``tests`` pin them; the runner
#: refuses to run if the simulator disagrees).
DOF_LOWER = (-0.489, -0.698, -0.349, 0.0, 0.0, 0.0, -0.349, 0.0, 0.0, 0.0, -0.349, 0.0, 0.0, 0.0, 0.0, -0.349, 0.0,
             0.0, 0.0, -1.047, 0.0, -0.209, -0.524, -1.571)
DOF_UPPER = (0.14, 0.489, 0.349, 1.571, 1.571, 1.571, 0.349, 1.571, 1.571, 1.571, 0.349, 1.571, 1.571, 1.571, 0.785,
             0.349, 1.571, 1.571, 1.571, 1.047, 1.222, 0.209, 0.524, 0.0)

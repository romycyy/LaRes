# Pen spinning

Spin the pen end over end without dropping it. Reach at least 60 goals in the last 120 steps and retain the pen to step 598. Each goal advances the target by 10 degrees.

Use normalized absolute targets. State slices are zero-based with exclusive stops.

{
  "state_layout": [
    {
      "name": "hand_dof_pos",
      "start": 0,
      "stop": 24,
      "description": "hand joint positions, each scaled to [-1, 1] by its joint limits (hand joint order)"
    },
    {
      "name": "hand_dof_vel",
      "start": 24,
      "stop": 48,
      "description": "hand joint velocities x 0.2"
    },
    {
      "name": "hand_dof_force",
      "start": 48,
      "stop": 72,
      "description": "hand joint actuation forces x 10"
    },
    {
      "name": "obj_pos",
      "start": 72,
      "stop": 75,
      "description": "pen centre position in the world frame (m); the pen starts near (0, -0.39, 0.52)"
    },
    {
      "name": "obj_rot",
      "start": 75,
      "stop": 79,
      "description": "pen orientation quaternion (x, y, z, w); the pen's long axis is its local z"
    },
    {
      "name": "obj_linvel",
      "start": 79,
      "stop": 82,
      "description": "pen linear velocity (m/s)"
    },
    {
      "name": "obj_angvel",
      "start": 82,
      "stop": 85,
      "description": "pen angular velocity x 0.2 (world frame)"
    },
    {
      "name": "goal_pos",
      "start": 85,
      "stop": 88,
      "description": "goal position, fixed at (0, -0.39, 0.48); the episode ends if the pen centre is 0.24 m from it"
    },
    {
      "name": "goal_rot",
      "start": 88,
      "stop": 92,
      "description": "goal orientation quaternion (x, y, z, w); NOT unit length (norm 1.281)"
    },
    {
      "name": "rel_rot",
      "start": 92,
      "stop": 96,
      "description": "obj_rot * conj(goal_rot), (x, y, z, w), not normalised"
    },
    {
      "name": "fingertip_state",
      "start": 96,
      "stop": 161,
      "description": "five fingertips (first, middle, ring, little finger, thumb), 13 numbers each: position (3), quaternion (x, y, z, w), linear velocity (3), angular velocity (3)"
    },
    {
      "name": "fingertip_force",
      "start": 161,
      "stop": 191,
      "description": "five fingertip force-torque sensors, 6 numbers each (force 3, torque 3) x 10"
    },
    {
      "name": "last_action",
      "start": 191,
      "stop": 211,
      "description": "the previous executed action"
    }
  ],
  "joint_order": [
    "WRJ1",
    "WRJ0",
    "FFJ3",
    "FFJ2",
    "FFJ1",
    "FFJ0",
    "MFJ3",
    "MFJ2",
    "MFJ1",
    "MFJ0",
    "RFJ3",
    "RFJ2",
    "RFJ1",
    "RFJ0",
    "LFJ4",
    "LFJ3",
    "LFJ2",
    "LFJ1",
    "LFJ0",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",
    "THJ0"
  ],
  "action_layout": [
    "WRJ1",
    "WRJ0",
    "FFJ3",
    "FFJ2",
    "FFJ1",
    "MFJ3",
    "MFJ2",
    "MFJ1",
    "RFJ3",
    "RFJ2",
    "RFJ1",
    "LFJ4",
    "LFJ3",
    "LFJ2",
    "LFJ1",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",
    "THJ0"
  ],
  "control_frequency_hz": 60,
  "native_step_limit": 598,
  "max_action_rows": 32
}
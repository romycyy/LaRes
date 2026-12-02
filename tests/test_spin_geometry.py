"""spin_geometry: end-over-end versus axial rotation from angular velocity (numpy only; no simulator)."""

import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lares.envs.eureka_pen_spin import spin_geometry as sg  # noqa: E402

DT = 1.0 / 60.0


def twirl(n=600, rate=2 * np.pi):
    """Long axis turning in the xy plane at ``rate`` rad/s about +z."""
    t = np.arange(n) * DT
    axis = np.stack([np.cos(rate * t), np.sin(rate * t), np.zeros(n)], -1)
    return axis, np.tile([0.0, 0.0, rate], (n, 1))


class TestSpinGeometry(unittest.TestCase):
    def test_pure_twirl_is_all_transverse(self):
        axis, w = twirl()
        s = sg.spin_summary(axis, w, DT, spin_axis=[0, 0, 1])
        self.assertAlmostEqual(s["transverse_turns"], 10.0, places=6)
        self.assertAlmostEqual(s["about_spin_axis_turns"], 10.0, places=6)
        self.assertAlmostEqual(s["axial_turns"], 0.0, places=9)
        self.assertAlmostEqual(s["transverse_fraction"], 1.0, places=9)

    def test_pure_roll_is_all_axial(self):
        axis = np.tile([1.0, 0.0, 0.0], (600, 1))
        w = np.tile([17.0, 0.0, 0.0], (600, 1))
        s = sg.spin_summary(axis, w, DT)
        self.assertAlmostEqual(s["axial_turns"], 17.0 * 10 / (2 * np.pi), places=6)
        self.assertAlmostEqual(s["transverse_turns"], 0.0, places=9)
        self.assertAlmostEqual(s["transverse_fraction"], 0.0, places=9)

    def test_back_and_forth_has_no_net_rotation_about_the_spin_axis(self):
        axis, w = twirl()
        w[300:] *= -1.0  # reverse halfway: path accumulates, net about the spin axis cancels
        s = sg.spin_summary(axis, w, DT, spin_axis=[0, 0, 1])
        self.assertAlmostEqual(s["transverse_turns"], 10.0, places=6)
        self.assertAlmostEqual(s["about_spin_axis_turns"], 0.0, places=6)

    def test_rotate_conventions_agree(self):
        q_wxyz = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # 90 degrees about z
        q_xyzw = q_wxyz[[1, 2, 3, 0]]
        np.testing.assert_allclose(sg.rotate(q_wxyz, [1, 0, 0], True), [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(sg.rotate(q_xyzw, [1, 0, 0], False), [0, 1, 0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()

"""R-143 / R-144: the capture archive audits' cohort, strata and block estimators (no Isaac, synthetic data)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lares.envs.isaac_pen_spin import capture_archive_audit as ca  # noqa: E402
from lares.envs.isaac_pen_spin import recovery_tail_audit as ta  # noqa: E402
from lares.utils.cli import load_yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOLS = load_yaml(os.path.join(ROOT, "config", "shadowhand_spin_stages.yaml"))["research_protocols"]


class TestAudit(unittest.TestCase):
    def test_cohort_contrast_is_per_block_and_inside_the_cohort(self):
        cfg = {"blocks": 2, "threshold": 0.03}
        mask = ca.cohort_mask(["persistent_slow"] * 4 + ["success"] * 4)
        self.assertEqual(int(mask.sum()), 4)
        s = {"b0_time": np.array([0, 0, 0, 0, 1, 1, 1, 1.0]), "b0_orient": np.array([1, 1, 0, 0, 0, 0, 0, 0.0]),
             "b1_time": np.array([1, 0, 0, 0, 0, 0, 0, 0.0]), "b1_orient": np.array([1, 1, 1, 0, 1, 1, 1, 1.0])}
        got = ca.cohort_contrast(s, mask, cfg)
        self.assertEqual(got["block_values"], [0.5, 0.5])            # what happens outside the cohort does not enter
        self.assertEqual(got["verdict"], "supported")

    def test_block_interval_verdicts(self):
        self.assertEqual(ca.block_interval([0.10, 0.11, 0.09, 0.10, 0.10], 0.03)["verdict"], "supported")
        self.assertEqual(ca.block_interval([0.00, 0.01, -0.01, 0.0, 0.0], 0.03)["verdict"], "refuted")
        mid = ca.block_interval([0.10, -0.05, 0.06, 0.0, 0.02], 0.03)
        self.assertEqual(mid["verdict"], "inconclusive")
        self.assertTrue(mid["includes_zero"])
        self.assertEqual(mid["df"], 4)

    def test_transitions_count_every_endpoint(self):
        tr = ca.transitions(["persistent_slow", "success"], [["success", "success"], ["persistent_slow", "persistent_slow"]])
        self.assertEqual(tr["persistent_slow"]["success"], 1)
        self.assertEqual(tr["success"]["persistent_slow"], 1)
        self.assertEqual(sum(v for row in tr.values() for v in row.values()), 4)
        self.assertEqual(set(tr), set(ta.LABELS))

    def test_strata_split_each_rotation_band_at_its_median_inclination(self):
        rng = np.random.default_rng(0)
        rot, inc = rng.random(600), rng.random(600)
        s, half = ca.strata_of(rot, inc, 3)
        for j in range(3):
            m = s == j
            self.assertEqual(int(m.sum()), 200)
            self.assertEqual(int(half[m].sum()), 100)
            self.assertLess(inc[m][half[m] == 0].max(), inc[m][half[m] == 1].min())
        self.assertLess(rot[s == 0].max(), rot[s == 1].min())

    def test_interaction_recovers_a_planted_effect_and_ignores_a_uniform_one(self):
        rng = np.random.default_rng(1)
        s, half = ca.strata_of(rng.random(600), rng.random(600), 3)
        self.assertAlmostEqual(ca.interaction(0.2 * half + 0.05, s, half), 0.2)
        self.assertAlmostEqual(ca.interaction(np.full(600, 0.07), s, half), 0.0)

    def test_registered_and_archive_only(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_shadowhand_spin_stages as rs

        for name in ca.STUDIES:
            self.assertEqual(rs.PEN_SPIN_STUDIES[name], "capture_archive_audit")
            self.assertEqual(PROTOCOLS[name]["source_log_dir"], PROTOCOLS["capture_orientation"]["log_dir"])
            self.assertEqual(PROTOCOLS[name]["manifests"], len(PROTOCOLS["capture_orientation"]["rotation_confirmation_seeds"]))
        self.assertEqual(ca.build_manifests({}), [])
        with self.assertRaises(SystemExit):
            ca.make_controller("x", {})

    def test_a_missing_archive_is_inconclusive(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            cfg = dict(PROTOCOLS["capture_slow_turnover"], study="capture_slow_turnover", source_log_dir=os.path.join(d, "none"))
            self.assertEqual(ca.run(cfg, "", os.path.join(d, "out"))["verdict"], "inconclusive")


if __name__ == "__main__":
    unittest.main()

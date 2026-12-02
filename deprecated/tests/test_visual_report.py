"""R-141: the numpy-only pieces of the V0 visual report (geometry, the registered re-bin, selection, agreement)."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lares.envs.isaac_pen_spin import reset_geometry_audit as rg  # noqa: E402
from lares.envs.isaac_pen_spin import visual_report as vr  # noqa: E402


def _vecs(n=64, seed=0):
    return np.random.default_rng(seed).uniform(-1.5, 1.5, size=(n, 29))


class TestGeometry(unittest.TestCase):
    def test_axis_follows_the_quaternion_and_inclination_is_b(self):
        v = _vecs()
        rec = vr.reconstruct(v)
        np.testing.assert_allclose(vr.long_axis(rec["quat"]), rec["axis"], atol=1e-12)
        np.testing.assert_allclose(rec["inclination"], np.abs(0.25 * math.pi * v[:, 4]), atol=1e-12)
        np.testing.assert_allclose(rec["rotation"], rg.geometry(v, 1.0)["tilt"], atol=1e-9)   # what R-135 called tilt

    def test_roll_about_the_axis_does_not_incline_it(self):
        v = np.zeros((1, 29))
        v[0, 3] = 1.2                                        # a != 0, b = 0
        rec = vr.reconstruct(v)
        self.assertAlmostEqual(float(rec["inclination"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(rec["rotation"][0]), 0.25 * math.pi * 1.2, places=12)

    def test_verification_passes_on_float32_and_fails_on_a_wrong_convention(self):
        v = _vecs()
        rec = vr.reconstruct(v)
        q32 = rec["quat"].astype(np.float32)
        self.assertTrue(vr.verify_geometry(q32, v)["passes"])
        self.assertTrue(vr.verify_geometry(-q32, v)["passes"])                    # q and -q are one orientation
        swapped = v.copy()
        swapped[:, [3, 4]] = swapped[:, [4, 3]]
        self.assertFalse(vr.verify_geometry(q32, swapped)["passes"])
        self.assertFalse(vr.verify_geometry(q32[:, [1, 2, 3, 0]], v)["passes"])     # vector-first order


class TestRebin(unittest.TestCase):
    def test_detects_an_inclination_effect_inside_rotation_strata(self):
        rng = np.random.default_rng(1)
        rec = vr.reconstruct(_vecs(3000, 2))
        p = 0.9 - 0.8 * rec["inclination"] / rec["inclination"].max()
        ok = rng.uniform(size=len(p)) < p
        out = vr.rebin(ok, rec["rotation"], rec["inclination"])
        self.assertEqual(out["verdict"], "supported")
        self.assertEqual(sum(s["cases"] for s in out["strata"]), 3000)
        null = vr.rebin(rng.uniform(size=3000) < 0.5, rec["rotation"], rec["inclination"])
        self.assertEqual(null["verdict"], "refuted")
        self.assertTrue(null["includes_zero"] or abs(null["difference"]) < 0.1)

    def test_equal_weights_and_interval(self):
        ok = np.array([1, 1, 0, 0] * 3, dtype=float)
        rot = np.repeat([0.1, 0.2, 0.3], 4) + np.tile([0, 1e-3, 2e-3, 3e-3], 3)
        inc = np.tile([0.1, 0.2, 0.3, 0.4], 3)
        out = vr.rebin(ok, rot, inc)
        self.assertAlmostEqual(out["difference"], -1.0)
        self.assertEqual([s["upper_cases"] for s in out["strata"]], [2, 2, 2])


class TestSelectionAndPlan(unittest.TestCase):
    def _rows(self, seed, cats):
        return [{"index": i, "task_hash": f"{seed}{i:03d}"[::-1], "case_id": f"c{seed}_{i}", "categories": c} for i, c in enumerate(cats)]

    def test_selection_prefers_the_first_seed_and_reports_missing(self):
        per = {1: self._rows(1, [["success"], [], ["early_drop"], ["success"]]),
               2: self._rows(2, [["persistent_slow"], ["early_drop"], [], []])}
        upper = {1: np.array([True, True, False, True]), 2: np.array([True, True, True, True])}
        sel = vr.select_cases(per, upper)
        roles = {p["role"]: p for p in sel["picks"] if p["role"] != "gallery"}
        self.assertEqual(roles["success"]["seed"], 1)
        self.assertEqual(roles["early_drop"]["seed"], 2)       # seed 1's early drop is in the lower half
        self.assertEqual(roles["persistent_slow"]["seed"], 2)
        self.assertEqual(sel["missing_categories"], ["joint_fail_ppo_success"])
        self.assertEqual(sum(p["role"] == "gallery" for p in sel["picks"]), 2)
        cfgs = vr.plan(sel, 1)
        self.assertLessEqual(len(cfgs), vr.MAX_CONFIGURATIONS)
        cells = {(c["seed"], c["cell"]) for c in cfgs}
        self.assertEqual(len(cells), len(cfgs))
        for c in vr.CONSTRUCTION:
            self.assertIn((1, f"{c}@nominal"), cells)
        self.assertIn((1, "joint@position_only"), cells)
        self.assertIn((2, "ppo@tilt_only"), cells)

    def test_worst_case_plan_fits_the_ceiling(self):
        picks = [{"role": "gallery", "seed": 1, "index": 0}, {"role": "gallery", "seed": 1, "index": 1}]
        picks += [{"role": c, "seed": s, "index": 5} for c, s in zip(vr.CATEGORIES, (1, 2, 3, 4))]
        self.assertLessEqual(len(vr.plan({"picks": picks}, 1)), vr.MAX_CONFIGURATIONS)

    def test_categories(self):
        ok = {"sustained": True, "completed": True, "length": 359}
        drop = {"sustained": False, "completed": False, "length": 40}
        slow = {"sustained": False, "completed": True, "length": 359}
        self.assertEqual(vr.category(ok, 120, ok), ["success"])
        self.assertEqual(vr.category(drop, 0, ok), ["early_drop", "joint_fail_ppo_success"])
        self.assertEqual(vr.category(slow, 0, drop), ["persistent_slow"])
        self.assertEqual(vr.category(slow, 3, drop), [])


class TestAgreement(unittest.TestCase):
    def _trace(self, n=4, T=10, seed=0):
        rng = np.random.default_rng(seed)
        t = {"spin_rate": rng.normal(size=(T, n)), "center_dist": rng.uniform(size=(T, n)), "pred": rng.uniform(size=(T, n)) > 0.5,
             "length": np.full(n, T), "completed": np.ones(n, dtype=bool)}
        rows = [{"task_hash": f"h{i}", "sustained": bool(i % 2)} for i in range(n)]
        return t, rows

    def test_identical_and_tolerance(self):
        a, rows = self._trace()
        self.assertTrue(vr.agreement(a, a, rows, rows)["passes"])
        b = {**a, "spin_rate": a["spin_rate"] + 1e-3}
        aa = vr.agreement(a, b, rows, rows)
        self.assertTrue(aa["passes"])                          # A/A: outcomes and lengths only
        tol = vr.tolerance_from_aa(aa)
        self.assertTrue(vr.agreement(a, b, rows, rows, tol)["passes"])
        c = {**a, "spin_rate": a["spin_rate"] + 5e-3}
        self.assertFalse(vr.agreement(a, c, rows, rows, tol)["passes"])

    def test_no_truncation_and_outcome_mismatch(self):
        a, rows = self._trace()
        short = {k: (v[:5] if v.ndim == 2 else v) for k, v in a.items()}
        out = vr.agreement(a, short, rows, rows)
        self.assertFalse(out["comparable"] or out["passes"])
        flipped = [{**r, "sustained": not r["sustained"]} if i == 0 else r for i, r in enumerate(rows)]
        self.assertFalse(vr.agreement(a, a, rows, flipped)["passes"])
        self.assertFalse(vr.agreement(a, a, rows, rows[::-1])["same_cases"])


if __name__ == "__main__":
    unittest.main()

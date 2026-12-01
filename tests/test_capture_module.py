"""V1 capture module: the numpy specification, the torch controller against it, and the registered rules."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lares.envs.isaac_pen_spin import capture_module as cm  # noqa: E402
from lares.envs.isaac_pen_spin import cases  # noqa: E402
from lares.envs.isaac_pen_spin import visual_report as vr  # noqa: E402


def ref_action(ref, t):
    """The fake root's action at call ``t`` (its stream is sequential, so replay it up to ``t``)."""
    fresh = FakeJoint(ref.n, 9)
    out = None
    for _ in range(t + 1):
        out = fresh(None, 0, None)
    return out.numpy()


class FakeJoint:
    """Stands in for the frozen root: a fixed action per call, the attributes the wrapper forwards."""

    def __init__(self, n, seed=0):
        self.n, self.device, self.dtype = n, torch.device("cpu"), torch.float64
        self.params = {"module": {"sha256": "root"}}
        self.rng = np.random.default_rng(seed)
        self.triggered = self.triggered2 = 0
        self.elig = torch.zeros(n, dtype=torch.bool)
        self.last_root = self.neutral = None
        self.resets = self.calls = 0

    def reset(self, ctx):
        self.calls = 0

    def reset_envs(self, mask):
        self.resets += 1

    def __call__(self, obs, t, ctx):
        self.calls += 1
        return torch.as_tensor(self.rng.uniform(-1, 1, size=(self.n, 20)))

    def extra_trace(self):
        return {}


def _obs(vecs):
    o = np.zeros((len(vecs), cases.OBS_DIM))
    o[:, cases.obs_slices()["obj_rot"]] = vr.reconstruct(vecs)["quat"]
    return torch.as_tensor(o)


class TestSpecification(unittest.TestCase):
    def test_synergies_envelope_and_zero(self):
        S = cm.synergy_matrix()
        self.assertEqual(S.shape, (6, 20))
        self.assertTrue((S.sum(axis=0) <= 1).all())                # no joint in two synergies
        self.assertEqual(int(S.sum()), 15)
        np.testing.assert_allclose(cm.envelope([0, 39, 40, 50, 59, 60, 200]), [1, 1, 1, 0.5, 0.05, 0, 0])
        e = np.array([[0.3, -0.7]])
        for arm in cm.ARMS:
            self.assertEqual(float(np.abs(cm.correction(cm.ZERO_X, arm, e, [10], 0.5)).max()), 0.0)

    def test_bound_and_features(self):
        rng = np.random.default_rng(0)
        for arm in cm.ARMS:
            for _ in range(20):
                c = cm.correction(rng.uniform(0, 1, cm.DIM), arm, rng.uniform(-1, 1, (5, 2)), rng.integers(0, 80, 5), 0.5)
                self.assertLessEqual(float(np.abs(c).max()), 0.5 + 1e-12)
        x = cm.ZERO_X.copy()
        x[1] = 1.0                                             # wrist_flex, second feature
        self.assertEqual(float(np.abs(cm.correction(x, "orient", [[0.0, 0.9]], [0], 0.5)).max()), 0.0)   # e1 = 0
        self.assertAlmostEqual(float(cm.correction(x, "orient", [[0.4, 0.9]], [0], 0.5)[0, cm.JOINTS.index("WRJ0")]), 0.2)
        self.assertEqual(float(np.abs(cm.correction(x, "time", [[0.4, 0.9]], [0], 0.5)).max()), 0.0)     # tau = 0
        self.assertAlmostEqual(float(cm.correction(x, "time", [[0.0, 0.0]], [30], 0.5)[0, cm.JOINTS.index("WRJ0")]), 0.25)

    def test_reset_features_ignore_roll_and_head(self):
        v = np.zeros((2, 29))
        v[0, 3] = 1.3                                          # roll about the pen's own axis only
        v[1, 3], v[1, 4] = 0.4, 1.2
        axis = vr.reconstruct(v)["axis"]
        e = cm.reset_features(axis)
        np.testing.assert_allclose(e[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(cm.reset_features(-axis), e, atol=1e-12)     # the pen has no head
        self.assertGreater(float(np.abs(e[1]).max()), 0.3)

    def test_record_and_mix(self):
        r = cm.x_record(cm.ZERO_X, "time", 0.5)
        self.assertNotEqual(r["sha256"], cm.x_record(cm.ZERO_X, "orient", 0.5)["sha256"])
        self.assertNotEqual(r["sha256"], cm.x_record(cm.ZERO_X, "time", 0.4)["sha256"])
        v = np.ones((8, 29))
        m = cm.mix_rotation(v, 3, 1.5)
        np.testing.assert_allclose(m[:5], 1.0)
        np.testing.assert_allclose(m[5:, list(cases.TILT_ROWS)], 1.5)
        np.testing.assert_allclose(np.delete(m[5:], list(cases.TILT_ROWS), axis=1), 1.0)
        np.testing.assert_allclose(v, 1.0)


class TestController(unittest.TestCase):
    def _run(self, arm, x, n=6, steps=70, seed=3):
        vecs = np.random.default_rng(seed).uniform(-1.5, 1.5, (n, 29))
        obs = _obs(vecs)
        ctrl = cm.CaptureController("c", FakeJoint(n, seed), arm, x, 0.5)
        ref = FakeJoint(n, seed)
        ctrl.reset(None)
        e = cm.reset_features(vr.reconstruct(vecs)["axis"])
        out = []
        for t in range(steps):
            sent = ctrl(obs if t == 0 else torch.zeros_like(obs), t, None)       # features are read at step 0 and held
            a = ref(None, t, None)
            want = np.clip(a.numpy() + cm.correction(np.tile(x, (n, 1)) if np.ndim(x) == 1 else x, arm, e, np.full(n, t), 0.5), -1, 1)
            out.append(float(np.abs(sent.numpy() - want).max()))
            if t >= cm.CAPTURE_STEPS:
                self.assertTrue(torch.equal(sent, a))
        return max(out), ctrl

    def test_matches_the_specification(self):
        rng = np.random.default_rng(1)
        for arm in cm.ARMS:
            err, ctrl = self._run(arm, rng.uniform(0, 1, cm.DIM))
            self.assertLess(err, 1e-7)                        # the quaternion normalisation adds 1e-8
            self.assertGreater(ctrl.params["capture_activity"]["mean_abs_executed"], 0.0)
            self.assertLessEqual(ctrl.params["capture_activity"]["executed_over_commanded"], 1.0 + 1e-9)

    def test_zero_is_the_root_bit_for_bit(self):
        for arm in cm.ARMS:
            n = 4
            ctrl, ref = cm.CaptureController("c", FakeJoint(n, 5), arm, cm.ZERO_X, 0.5), FakeJoint(n, 5)
            ctrl.reset(None)
            obs = _obs(np.random.default_rng(2).uniform(-1.5, 1.5, (n, 29)))
            for t in range(65):
                self.assertTrue(torch.equal(ctrl(obs, t, None), ref(None, t, None)))

    def test_feature_scale_one_is_exact_and_others_follow_the_specification(self):
        n, x = 5, np.random.default_rng(7).uniform(0, 1, cm.DIM)
        vecs = np.random.default_rng(8).uniform(-1.5, 1.5, (n, 29))
        obs, e = _obs(vecs), cm.reset_features(vr.reconstruct(vecs)["axis"])

        def actions(*extra):
            ctrl = cm.CaptureController("c", FakeJoint(n, 9), "orient", x, 0.5, *extra)
            ctrl.reset(None)
            return [ctrl(obs, t, None) for t in range(65)], ctrl

        plain, _ = actions()
        factual, ctrl = actions(1.0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, factual)))          # R-148: +1 is the original, bit for bit
        self.assertEqual(ctrl.params["capture_feature_scale"], 1.0)
        for scale in (-1.0, 0.0):
            got, ref = actions(scale)[0], FakeJoint(n, 9)
            for t in (0, 20, 45, 59, 60):
                want = np.clip(ref_action(ref, t) + cm.correction(x, "orient", scale * e, np.full(n, t), 0.5), -1, 1)
                np.testing.assert_allclose(got[t].numpy(), want, atol=1e-7)
        self.assertFalse(torch.equal(actions(-1.0)[0][0], plain[0]))
        with self.assertRaises(ValueError):
            cm.CaptureController("c", FakeJoint(n), "time", x, 0.5, -1.0)

    def test_per_environment_coordinates_and_reset(self):
        rng = np.random.default_rng(4)
        err, ctrl = self._run("orient", rng.uniform(0, 1, (6, cm.DIM)))
        self.assertLess(err, 1e-7)                        # the quaternion normalisation adds 1e-8
        mask = torch.tensor([True, False, True, False, False, False])
        ctrl.reset_envs(mask)
        self.assertEqual(ctrl.step.tolist(), [0, 70, 0, 70, 70, 70])
        self.assertEqual(ctrl.inner.resets, 1)


class TestRules(unittest.TestCase):
    def test_magnitude_verdict(self):
        self.assertEqual(cm.magnitude_verdict(0.06, 0.12, 0.05), "supported")
        self.assertEqual(cm.magnitude_verdict(0.01, 0.09, 0.05), "inconclusive")
        self.assertEqual(cm.magnitude_verdict(-0.02, 0.03, 0.05), "refuted")
        self.assertEqual(cm.magnitude_verdict(None, None, 0.05), "inconclusive")

    def test_authority_verdict(self):
        cfg = {"authority_min_executed": 0.5, "authority_min_sign_agreement": 0.9, "authority_pen_ratio": 2.0, "authority_min_synergies": 2}
        good = {"executed_over_commanded": 0.9, "off_target_max": 0.0, "pen_state_change": 0.3}
        weak = {**good, "executed_over_commanded": 0.2}
        syn = {n: {"plus": dict(good), "minus": dict(weak), "joint_response_sign_agreement": 1.0} for n, _ in cm.SYNERGIES}
        self.assertTrue(cm.authority_verdict(syn, {"pen_state_change": 0.1}, cfg)["passes"])       # one saturated sign is allowed
        self.assertFalse(cm.authority_verdict(syn, {"pen_state_change": 0.2}, cfg)["passes"])      # the pen does not move beyond A/A
        syn["wrist_flex"]["plus"] = dict(weak)
        self.assertFalse(cm.authority_verdict(syn, {"pen_state_change": 0.1}, cfg)["passes"])
        syn["wrist_flex"]["plus"] = {**good, "off_target_max": 1e-3}
        self.assertFalse(cm.authority_verdict(syn, {"pen_state_change": 0.1}, cfg)["passes"])

    def test_nominal_sequence(self):
        good = {"mean": 0.0, "se": 0.005, "df": 4, "low": -0.014, "high": 0.014}
        bad = {"mean": -0.02, "se": 0.006, "df": 4, "low": -0.037, "high": -0.003}
        out = cm.nominal_sequence(good, good, 0.02)
        self.assertTrue(out["orient"]["non_inferior"] and out["time"]["tested"] and out["time"]["non_inferior"])
        self.assertAlmostEqual(out["orient"]["one_sided_lower_95"], -0.005 * 2.1318, places=4)
        out = cm.nominal_sequence(bad, good, 0.02)
        self.assertFalse(out["orient"]["non_inferior"])
        self.assertFalse(out["time"]["tested"])
        self.assertIsNone(out["time"]["non_inferior"])               # TIME is not tested when ORIENT fails
        self.assertFalse(cm.nominal_sequence(good, bad, 0.02)["time"]["non_inferior"])

    def test_plan(self):
        cfg = {"optimizer_seeds": [1, 2], "placement_seeds": [3, 4], "rotation_scale": 1.5}
        self.assertEqual(cm.policies(cfg), ["joint", "b0_time", "b0_orient", "b1_time", "b1_orient"])
        self.assertEqual(cm.condition(cfg, "rotation"), {"reset_tilt_scale": 1.5})
        self.assertEqual(cm.condition(cfg, "nominal"), {})
        with self.assertRaises(SystemExit):
            cm.blocks({"optimizer_seeds": [1, 2], "placement_seeds": [2, 3]})


class TestSignStudy(unittest.TestCase):
    CFG = {"optimizer_seeds": [1, 2, 3], "placement_seeds": [4, 5, 6], "sign_threshold": 0.04, "sign_seeds": [10, 11]}

    def test_policies_and_registration(self):
        self.assertEqual(cm.sign_policies(self.CFG)[:4], ["joint", "b0_orient.factual", "b0_orient.reversed", "b0_orient.zero"])
        self.assertEqual(len(cm.sign_policies(self.CFG)), 1 + 3 * 3)
        self.assertEqual(cm.VARIANTS, {"factual": 1.0, "reversed": -1.0, "zero": 0.0})
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(root, "scripts"))
        import run_shadowhand_spin_stages as rs
        from lares.envs.isaac_pen_spin import symbolic_reward as sr
        from lares.utils.cli import load_yaml

        self.assertEqual(rs.PEN_SPIN_STUDIES[cm.SIGN_STUDY], "capture_module")
        blocks = load_yaml(os.path.join(root, "config", "shadowhand_spin_stages.yaml"))["research_protocols"]
        src, sign = blocks[cm.STUDY], blocks[cm.SIGN_STUDY]
        for key in ("amplitude", "rotation_scale", "joint_sha256", "confirmation_cases", "confirmation_manifest_template", "optimizer_seeds"):
            self.assertEqual(sign[key], src[key])                                         # inherited, not restated
        self.assertEqual(sign["endpoint_source"], src["log_dir"])
        self.assertNotEqual(sign["log_dir"], src["log_dir"])
        spent = set(src["rotation_confirmation_seeds"]) | set(src["nominal_confirmation_seeds"]) | set(src["optimizer_seeds"]) | set(src["placement_seeds"])
        self.assertFalse(spent & set(sign["sign_seeds"]))
        self.assertEqual(sr.config_sha256(src), "62c0669fd57e6cf556887459e899331e89363ec8735fb18bbfd359dd9d2efcdb")   # R-142's block is unchanged

    def test_analysis_separates_reading_from_intercept(self):
        rng = np.random.default_rng(0)
        rate = {"joint": 0.50, "factual": 0.62, "reversed": 0.44, "zero": 0.56}
        rows = {}
        for m in range(8):
            u = rng.random(256)                                                           # shared cases: common random numbers
            row = lambda p: [{"sustained": bool(x < p), "completed": True} for x in u]   # noqa: E731
            rows[f"s{m}"] = {"joint": row(rate["joint"]), **{f"b{k}_orient.{v}": row(rate[v] + 0.01 * k) for k in range(3) for v in cm.VARIANTS}}
        out = cm.analyse_sign(rows, self.CFG)
        self.assertAlmostEqual(out["paired_success_difference"], 0.18, delta=0.03)
        self.assertEqual(out["primary"]["verdict"], "supported")
        self.assertAlmostEqual(out["secondary"]["factual_minus_zero"]["mean"], 0.06, delta=0.03)
        self.assertAlmostEqual(out["secondary"]["zero_minus_joint"]["mean"], 0.07, delta=0.03)
        self.assertEqual(out["primary"]["df"], 2)
        self.assertEqual(set(out["endpoints"]["b1_orient"]), {"factual_minus_reversed", "factual_minus_zero", "zero_minus_joint", "factual_minus_joint"})
        self.assertEqual(out["policies"]["joint"]["cases"], 8 * 256)


if __name__ == "__main__":
    unittest.main()

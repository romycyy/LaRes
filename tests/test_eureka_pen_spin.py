"""Eureka pen spinning without a simulator: manifests, the episode rule, the stream contract, the trace packet.

    python -m unittest tests.test_eureka_pen_spin

The stream's IsaacGym child is replaced by an in-process runner that fabricates a trace from the request, so everything
between ``evaluate_manifest`` and the request / response files runs for real.
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from lares.core.obs_schema import active_schema, get_obs_schema  # noqa: E402
from lares.core.policy_generation import GENERATED_IMPORTS, TASK_NOTES  # noqa: E402
from lares.envs.eureka_pen_spin import cases, child, layout, qualification  # noqa: E402
from lares.envs.eureka_pen_spin.backend import (  # noqa: E402
    EurekaExpertActor, EurekaPenSpinStream, HoldActor, actor_spec)
from lares.eval.manifest import EvaluationManifest  # noqa: E402
from lares.eval.runner import evaluate_manifest  # noqa: E402
from lares.repair import eureka_traces  # noqa: E402

POLICY = '''
class GeneratedPolicy(SymbolicPolicy):
    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.gain = nn.Parameter(torch.tensor(0.5))

    def get_param_ranges(self):
        return {"gain": (0.0, 2.0)}

    def forward(self, obs):
        hand = self.obs_field(obs, "hand_dof_pos")
        pen = self.obs_field(obs, "obj_pos")
        rot = self.obs_field(obs, "obj_rot")
        mean = self.gain * (hand[:, :20] + pen[:, :1] + rot[:, :1])
        return mean, self.fixed_std(mean)
'''


def fake_trace(manifest, spinning) -> dict:
    """A trace in the runner's format: spinning cases reach a goal on 2 of every 3 steps, the rest never do; the
    last case of a spinning batch drops the pen at step 40."""
    n, T = len(manifest), cases.HORIZON
    goal = np.zeros((T, n), dtype=bool)
    length = np.full(n, T, dtype=np.int64)
    completed = np.ones(n, dtype=bool)
    if spinning:
        goal[np.arange(T) % 3 != 0] = True
        length[-1], completed[-1] = 40, False
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(n, T, cases.OBS_DIM)).astype(np.float32)
    return {"case_ids": [c.case_id for c in manifest.episodes], "task_hashes": [c.task_hash for c in manifest.episodes],
            "length": length, "completed": completed, "goal": goal, "goal_dist": np.full((T, n), 0.05),
            "axial_rate": np.zeros((T, n)), "transverse_rate": np.full((T, n), 12.0 if spinning else 0.0),
            "spin_rate": np.full((T, n), 2.0 if spinning else 0.0), "reward": np.ones((T, n)), "obs": obs,
            "actions": np.clip(rng.normal(size=(n, T, cases.NUM_ACTIONS)), -1, 1).astype(np.float32)}


def fake_runner(requests: list):
    """Stands in for the IsaacGym child: the expert spins, everything else holds still."""
    def run(request_path):
        with open(request_path, encoding="utf-8") as f:
            req = json.load(f)
        requests.append(req)
        if req["mode"] == "query":
            return child.write_queried_actions(req, cases.TASK_ID)
        manifest = EvaluationManifest.load(req["manifest_path"])
        trace = fake_trace(manifest, spinning=req["actor"]["kind"] == "eureka_expert")
        response = {"manifest_id": manifest.manifest_id, "episodes": cases.reduce_episodes(trace)}
        if req["record"]:
            path = req["response_path"].replace(".response.json", ".trace.npz")
            np.savez_compressed(path, **{k: trace[k] for k in ("obs", "actions", "length", "completed", "goal")})
            response["trace_path"] = path
        with open(req["response_path"], "w", encoding="utf-8") as f:
            json.dump(response, f, default=float)
    return run


def build(source=POLICY):
    ns = {}
    exec(GENERATED_IMPORTS + source, ns)
    with active_schema(get_obs_schema(cases.TASK_ID)):
        policy = ns["GeneratedPolicy"](cases.OBS_DIM, cases.NUM_ACTIONS)
    policy._generated_source = source
    return policy


class TestCases(unittest.TestCase):
    def test_layout_is_211_wide_and_the_schema_follows_it(self):
        self.assertEqual(cases.OBS_DIM, 211)
        schema = get_obs_schema(cases.TASK_ID)
        self.assertEqual(schema.obs_dim, 211)
        self.assertEqual([f.name for f in schema.fields], [name for name, _, _ in layout.OBS_LAYOUT])
        self.assertEqual(len(layout.ACTUATED_INDICES), cases.NUM_ACTIONS)
        self.assertIn(cases.TASK_ID, TASK_NOTES)

    def test_manifests_are_a_function_of_their_seed_and_disjoint_across_seeds(self):
        a, b = cases.build_manifest(11, 8), cases.build_manifest(11, 8)
        self.assertEqual(a.to_dict(), b.to_dict())
        np.testing.assert_array_equal(cases.resolve_placements(a), cases.placements(11, 8))
        other = cases.build_manifest(12, 8)
        self.assertFalse({c.task_hash for c in a.episodes} & {c.task_hash for c in other.episodes})

    def test_freezing_refuses_a_different_manifest_at_the_same_path(self):
        with tempfile.TemporaryDirectory() as d:
            path = cases.manifest_path("probe", 11, d)
            self.assertTrue(cases.freeze_manifest(path, cases.build_manifest(11, 8)))
            self.assertFalse(cases.freeze_manifest(path, cases.build_manifest(11, 8)))
            with self.assertRaises(ValueError):
                cases.freeze_manifest(path, cases.build_manifest(11, 9))

    def test_the_hold_action_targets_the_reset_posture(self):
        vecs = cases.placements(3, 16)
        a = cases.hold_action(vecs)
        self.assertEqual(a.shape, (16, cases.NUM_ACTIONS))
        idx = list(layout.ACTUATED_INDICES)
        lo, hi = np.asarray(layout.DOF_LOWER)[idx], np.asarray(layout.DOF_UPPER)[idx]
        target = lo + (a + 1) / 2 * (hi - lo)
        inside = np.abs(a) < 1
        np.testing.assert_allclose(target[inside], cases.placement_dof_pos(vecs)[:, idx][inside], atol=1e-9)

    def test_sustained_needs_a_time_out_and_enough_goals_in_the_tail(self):
        T = cases.HORIZON
        g = np.zeros(T, dtype=bool)
        g[-cases.TAIL_WINDOW:][: cases.TAIL_GOALS_MIN] = True
        self.assertTrue(cases.sustained(g, T, True))
        self.assertFalse(cases.sustained(g, T, False))            # the pen fell
        g[-cases.TAIL_WINDOW] = False
        self.assertFalse(cases.sustained(g, T, True))             # one goal short
        early = np.zeros(T, dtype=bool)
        early[:300] = True
        self.assertFalse(cases.sustained(early, T, True))         # spun, then stopped

    def test_rows_label_each_failure(self):
        m = cases.build_manifest(5, 4)
        rows = cases.reduce_episodes(fake_trace(m, spinning=True))
        self.assertEqual([r["sustained"] for r in rows], [True, True, True, False])
        self.assertEqual(rows[-1]["failure_label"], "dropped")
        self.assertEqual(rows[0]["tail_goals"], 80)
        still = cases.reduce_episodes(fake_trace(m, spinning=False))
        self.assertEqual({r["failure_label"] for r in still}, {"no_spin"})


class TestStream(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.requests = []
        self.stream = EurekaPenSpinStream(self.tmp.name, "dev", runner=fake_runner(self.requests),
                                          expert=EurekaExpertActor())
        self.manifest = cases.build_manifest(21, 6)

    def tearDown(self):
        self.tmp.cleanup()

    def test_evaluate_manifest_goes_through_the_stream_as_one_batch(self):
        result = evaluate_manifest(EurekaExpertActor(), self.manifest, self.stream)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual([e.case_id for e in result.episodes], [c.case_id for c in self.manifest.episodes])
        self.assertAlmostEqual(result.success_rate, 5 / 6)
        self.assertEqual(result.episodes[-1].failure_label, "dropped")
        self.assertEqual(evaluate_manifest(HoldActor(), self.manifest, self.stream).success_rate, 0.0)
        self.assertEqual(self.stream.episodes, 12)

    def test_a_symbolic_policy_travels_as_source_and_state(self):
        from lares.eval.runner import PolicyActor

        actor = PolicyActor(build(), deterministic=True)
        spec, state = actor_spec(actor)
        self.assertEqual((spec["kind"], spec["obs_dim"], spec["action_dim"]), ("symbolic", 211, 20))
        self.assertTrue(state)
        evaluate_manifest(actor, self.manifest, self.stream)
        req = self.requests[-1]
        self.assertTrue(os.path.isfile(req["actor"]["state_path"]))
        rebuilt = child.SymbolicController(req["actor"], cases.TASK_ID)
        obs = torch.randn(3, 211) * 10
        self.assertTrue((rebuilt(obs, 0, None).abs() <= 1).all())
        np.testing.assert_allclose(rebuilt.raw(obs).numpy(), actor.policy(obs)[0].detach().numpy(), rtol=1e-6)

    def test_query_actions_needs_no_simulator(self):
        from lares.eval.runner import PolicyActor

        obs = np.random.default_rng(1).normal(size=(5, 211)).astype(np.float32)
        acts = self.stream.query_actions(PolicyActor(build(), deterministic=True), obs, self.manifest)
        self.assertEqual(acts.shape, (5, 20))

    def test_a_manifest_of_another_task_is_refused_before_any_process(self):
        from lares.eval.manifest import synthetic_cases

        other = EvaluationManifest(manifest_id="x", environment=self.manifest.environment, pool=self.manifest.pool,
                                   split=self.manifest.split, episodes=synthetic_cases(2))
        with self.assertRaises(Exception):
            self.stream.evaluate_manifest_batch(HoldActor(), other)
        self.assertEqual(self.requests, [])

    def test_demonstrations_gate_and_the_repair_request(self):
        demos = self.stream.demonstrations(self.manifest, min_successes=5, trace_episodes=2)
        self.assertTrue(demos["qualified"])
        self.assertEqual((demos["successes"], demos["episodes"]), (5, 6))
        self.assertEqual(len(demos["selected"]), 2)
        text, packet = self.stream.repair_request(POLICY, demos, parameters={"gain": 0.5})
        self.assertIn("class GeneratedPolicy", text)
        self.assertIn("gain=0.5", text)
        self.assertEqual(packet["extraction"], eureka_traces.EXTRACTION)
        self.assertEqual([len(k) for k in packet["kept_steps"]], [eureka_traces.KEYFRAMES] * 2)
        self.assertEqual(text.count(" ACTION="), 2 * eureka_traces.KEYFRAMES)
        refused = self.stream.demonstrations(self.manifest, min_successes=6, trace_episodes=2)
        self.assertFalse(refused["qualified"])
        self.assertEqual(refused["selected"], [])

    def test_a_stream_without_an_expert_cannot_demonstrate(self):
        bare = EurekaPenSpinStream(self.tmp.name, "probe", runner=fake_runner([]))
        with self.assertRaises(ValueError):
            bare.demonstrations(self.manifest, 1, 1)


class TestQualification(unittest.TestCase):
    def test_summary_from_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            block = {"log_dir": os.path.join(d, "out"), "manifest_seeds": [31, 32], "cases": 8, "batch_check_cases": 4,
                     "min_success_rate": 0.85}
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            s = qualification.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), 5)
            self.assertTrue(s["qualified"])                       # 7 of 8 on both
            self.assertEqual(s["repeat_process"]["identical_goals_and_length"], 8)
            self.assertEqual(s["hold_pose"]["sustained"], 0)
            self.assertEqual(s["expert_cells"]["expert_s31"]["outcomes"], {"success": 7, "dropped": 1})
            qualification.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), 5)                    # finished cells are reloaded, never rerun
            block["min_success_rate"] = 0.9
            self.assertFalse(qualification.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(),
                                               HoldActor())["qualified"])


class TestConfig(unittest.TestCase):
    def test_the_committed_config_loads_and_its_manifests_are_frozen(self):
        sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts"))
        import run_full_evolution as rfe

        cfg = rfe.load_config(os.path.join(_PROJECT_ROOT, "config", "eureka_pen_spin.yaml"))
        self.assertEqual(cfg.env_name, cases.TASK_ID)
        self.assertEqual(cfg.eval_max_steps, cases.HORIZON)
        cwd = os.getcwd()
        os.chdir(_PROJECT_ROOT)
        try:
            frozen = rfe.eureka_manifests(cfg)                    # verifies; a drifted file raises
        finally:
            os.chdir(cwd)
        self.assertEqual({k: len(m) for k, (_, m) in frozen.items()}, {"development": 40, "probe": 4, "demonstration": 10})


if __name__ == "__main__":
    unittest.main()

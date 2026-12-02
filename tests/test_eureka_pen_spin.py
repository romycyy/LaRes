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
from unittest import mock

import yaml

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from lares.core.obs_schema import active_schema, get_obs_schema  # noqa: E402
from lares.core.policy_generation import GENERATED_IMPORTS, TASK_NOTES  # noqa: E402
from lares.envs.eureka_pen_spin import (  # noqa: E402
    capacity_parent, cases, child, interaction_parent, layout, learner_corrections, learner_disagreement,
    observation_audit, takeover, qualification, symbolic_bootstrap, teacher_signal)
from lares.envs.eureka_pen_spin.backend import (  # noqa: E402
    EurekaExpertActor, EurekaPenSpinStream, HoldActor, ReplayActor, TakeoverActor, actor_spec)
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


def fake_runner(requests: list, spinning_kinds=("eureka_expert",)):
    """Stands in for the IsaacGym child: the expert spins, everything else holds still."""
    def run(request_path):
        with open(request_path, encoding="utf-8") as f:
            req = json.load(f)
        requests.append(req)
        if req["mode"] == "query" and req["actor"]["kind"] == "eureka_expert":   # no checkpoint here: a stand-in map
            obs = np.load(req["query_path"])["obs"]
            path = req["response_path"].replace(".response.json", ".actions.npz")
            np.savez_compressed(path, actions=3.0 * np.tanh(obs[:, :20] + obs[:, 72:73]))
            with open(req["response_path"], "w", encoding="utf-8") as f:
                json.dump({"actions_path": path, "episodes": []}, f)
            return
        if req["mode"] == "query":
            return child.write_queried_actions(req, cases.TASK_ID)
        manifest = EvaluationManifest.load(req["manifest_path"])
        trace = fake_trace(manifest, spinning=req["actor"]["kind"] in spinning_kinds)
        response = {"manifest_id": manifest.manifest_id, "episodes": cases.reduce_episodes(trace)}
        if req["record"]:
            path = req["response_path"].replace(".response.json", ".trace.npz")
            np.savez_compressed(path, **{k: trace[k] for k in ("obs", "actions", "length", "completed", "goal",
                                                               "spin_rate")})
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


class TestTeacherSignal(unittest.TestCase):
    def test_rel_rot_matches_a_rotation_composed_by_hand(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(50, 4)), rng.normal(size=(50, 4))
        a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
        rel = teacher_signal.rel_rot(a, b)
        np.testing.assert_allclose(teacher_signal.quat_mul(rel, b), a, atol=1e-12)     # rel * b == a for unit b
        np.testing.assert_allclose(teacher_signal.orientation_error(teacher_signal.rel_rot(a, a)), 0.0, atol=1e-6)
        scaled = teacher_signal.rel_rot(a, 1.281 * b)                                  # the env's unnormalised goal
        np.testing.assert_allclose(scaled, 1.281 * rel, atol=1e-12)

    def test_assignment_cycles_through_the_successes_in_manifest_order(self):
        rows = [{"sustained": s} for s in (False, True, True, False, True)]
        self.assertEqual(teacher_signal.assignment(rows, 7), [1, 2, 4, 1, 2, 4, 1])
        with self.assertRaises(SystemExit):
            teacher_signal.assignment([{"sustained": False}], 3)

    def test_a_frozen_assignment_cannot_change(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "assignment.json")
            teacher_signal.freeze_assignment(path, {"calibration_case_index": [1, 2]})
            teacher_signal.freeze_assignment(path, {"calibration_case_index": [1, 2]})
            with self.assertRaises(SystemExit):
                teacher_signal.freeze_assignment(path, {"calibration_case_index": [2, 1]})

    def test_action_statistics_on_a_bang_bang_and_a_smooth_joint(self):
        T = 200
        raw = np.zeros((2, T, 20))
        raw[:, :, 0] = np.where(np.arange(T) % 20 < 10, 4.0, -4.0)        # bang-bang, a switch every 10 steps
        raw[:, :, 1] = 0.5 * np.sin(np.arange(T) / 10.0)                  # interior
        ex = np.clip(raw, -1, 1)
        s = teacher_signal.action_statistics(raw, ex, np.array([T, 100]))
        self.assertEqual(s["steps"], 300)
        self.assertAlmostEqual(s["raw_saturated_by_joint"][0], 1.0)
        self.assertAlmostEqual(s["executed_saturated_by_joint"][1], 0.0)
        self.assertAlmostEqual(s["sign_flip_rate_by_joint"][0], 0.1, delta=0.01)
        self.assertGreater(s["bound_to_bound_switch_rate"], 0.0)

    def test_a_block_swap_changes_only_its_block_and_keeps_rel_rot_consistent(self):
        rng = np.random.default_rng(2)
        obs = rng.uniform(-1, 1, size=(4, 50, 211))
        sl = cases.obs_slices()
        obs[..., sl["rel_rot"]] = teacher_signal.rel_rot(obs[..., sl["obj_rot"]], obs[..., sl["goal_rot"]])
        q = teacher_signal.swap_queries(obs, np.full(4, 50), [0, 1, 3], 40, seed=5)
        self.assertTrue((q["episode"] != q["donor"]).all())
        self.assertFalse(set(q["episode"]) - {0, 1, 3})
        changed = np.abs(q["hand"] - q["base"]).sum(0) > 0
        expected = np.zeros(211, dtype=bool)
        for f in teacher_signal.BLOCKS["hand"]:
            expected[sl[f]] = True
        np.testing.assert_array_equal(changed, expected)
        np.testing.assert_allclose(q["pen"][:, sl["rel_rot"]],
                                   np.clip(teacher_signal.rel_rot(q["pen"][:, sl["obj_rot"]], q["pen"][:, sl["goal_rot"]]), -5, 5))
        np.testing.assert_array_equal(q["pen"][:, sl["hand_dof_pos"]], q["base"][:, sl["hand_dof_pos"]])
        self.assertLess(teacher_signal.rel_rot_identity_error(obs, np.full(4, 50)), 1e-9)

    def test_support_distance_is_zero_on_the_reference_and_grows_off_it(self):
        ref = np.random.default_rng(0).normal(size=(200, 211))
        scale = np.ones(211)
        self.assertLess(teacher_signal.support_distance(ref[:5], ref, scale).max(), 1e-5)
        self.assertGreater(teacher_signal.support_distance(ref[:5] + 3.0, ref, scale).min(), 1.0)

    def test_paired_contrast_refuses_misaligned_cells(self):
        a = {"m": [{"case_id": "c0", "sustained": True}, {"case_id": "c1", "sustained": True}]}
        b = {"m": [{"case_id": "c0", "sustained": False}, {"case_id": "c1", "sustained": True}]}
        c = teacher_signal.paired_contrast(a, b)
        self.assertEqual((c["cases"], c["paired_success_difference"]), (2, 0.5))
        with self.assertRaises(ValueError):
            teacher_signal.paired_contrast(a, {"m": list(reversed(b["m"]))})

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            block = {"log_dir": os.path.join(d, "out"), "calibration_seed": 41, "calibration_cases": 6,
                     "diagnostic_seeds": [42, 43], "diagnostic_cases": 4, "video_seed": 44,
                     "sensitivity_queries": 30, "sensitivity_seed": 1, "support_reference_states": 500}
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            s = teacher_signal.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            kinds = [(r["mode"], r["actor"]["kind"]) for r in requests]
            self.assertEqual(kinds.count(("evaluate", "eureka_expert")), 3)       # calibration + two diagnostics
            self.assertEqual(kinds.count(("evaluate", "replay")), 2)
            self.assertEqual(kinds.count(("query", "eureka_expert")), 2)
            self.assertLess(kinds.index(("evaluate", "eureka_expert")), kinds.index(("evaluate", "replay")))
            self.assertEqual(s["assignment"]["K"], 5)                             # the mock drops the last case
            self.assertEqual(s["contrast"]["cases"], 8)
            self.assertEqual(s["contrast"]["paired_success_difference"], 0.75)    # mock: replay never spins
            self.assertEqual(s["episodes_run"], 6 + 16)
            self.assertEqual(set(s["signal"]["sensitivity"]) >= set(teacher_signal.BLOCKS), True)
            with open(os.path.join(block["log_dir"], "assignment.json")) as f:
                self.assertEqual(json.load(f)["calibration_case_index"], [0, 1, 2, 3])
            replay = np.load(os.path.join(block["log_dir"], "replay_actions.npz"))
            self.assertEqual(replay["actions"].shape, (4, cases.HORIZON, 20))
            n = len(requests)
            teacher_signal.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), n)                                    # every cell and query is reloaded

    def test_the_replay_controller_sends_recorded_rows_whatever_it_observes(self):
        from lares.envs.eureka_pen_spin.expert import ReplayController
        from lares.utils.hashing import sha256_file

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.npz")
            acts = np.random.default_rng(0).uniform(-1, 1, size=(3, 5, 20)).astype(np.float32)
            np.savez_compressed(path, actions=acts)
            spec = ReplayActor(path, sha256_file(path)).spec()
            ctrl = child.build_controller(spec, cases.TASK_ID)
            np.testing.assert_array_equal(ctrl(torch.zeros(3, 211), 2, None).numpy(), acts[:, 2])
            np.testing.assert_array_equal(ctrl(torch.ones(3, 211), 9, None).numpy(), acts[:, 4])   # held past the end
            with self.assertRaises(ValueError):
                ctrl(torch.zeros(2, 211), 0, None)
            with self.assertRaises(SystemExit):
                child.build_controller({**spec, "actions_sha256": "0" * 64}, cases.TASK_ID)


class TestSymbolicBootstrap(unittest.TestCase):
    def test_every_gait_passes_the_live_validator_and_moves(self):
        from lares.core.obs_schema import get_obs_schema
        from lares.core.policy_validator import validate_policy

        obs = torch.randn(8, cases.OBS_DIM)
        for name, src in symbolic_bootstrap.LIBRARY.items():
            policy = symbolic_bootstrap.build_actor(name).policy
            report = validate_policy(policy, cases.OBS_DIM, cases.NUM_ACTIONS, source=src,
                                     schema=get_obs_schema(cases.TASK_ID), forbid_scale_parameters=True)
            self.assertTrue(report.ok, (name, [str(e) for e in report.errors]))
            mean, _ = policy(obs)
            self.assertGreater(float(mean.std(dim=0).max()), 0.01, name)

    def test_the_config_freezes_the_library(self):
        with open(os.path.join(_PROJECT_ROOT, "config", "eureka_pen_spin.yaml"), encoding="utf-8") as f:
            block = yaml.safe_load(f)["v4_t2_symbolic_bootstrap"]
        self.assertEqual(symbolic_bootstrap.require_frozen(block), symbolic_bootstrap.library_hashes())
        changed = {**block, "frozen": {**block["frozen"], "retention_floor": 0.4}}
        with self.assertRaises(SystemExit):
            symbolic_bootstrap.require_frozen(changed)

    def test_the_selection_rule(self):
        def cell(ret, rot, drops):
            return {"retention_through_step_120": ret, "net_rotation_rad_mean": rot, "drops": drops}

        screen = {"phase_wave": cell(0.9, 1.0, 3), "ring_oscillator": cell(0.4, 9.0, 20),
                  "wrist_swirl": cell(0.6, 2.0, 12), "goal_chaser": cell(0.6, 2.0, 10)}
        self.assertEqual(symbolic_bootstrap.select(screen)["selected"], "goal_chaser")     # tie on rotation: fewer drops
        screen["goal_chaser"] = cell(0.6, 2.0, 12)
        self.assertEqual(symbolic_bootstrap.select(screen)["selected"], "wrist_swirl")     # full tie: library order
        low = {k: cell(0.1 * i, 5.0, 30) for i, k in enumerate(symbolic_bootstrap.LIBRARY)}
        self.assertEqual(symbolic_bootstrap.select(low), {"selected": "goal_chaser", "screen_gate": "failed",
                                                          "eligible": []})

    def test_paired_rotation_counts_a_drop_at_step_zero_as_zero(self):
        gait = {"m": [{"case_id": "a", "about_spin_axis_turns": 0.5}, {"case_id": "b", "about_spin_axis_turns": None}]}
        hold = {"m": [{"case_id": "a", "about_spin_axis_turns": 0.0}, {"case_id": "b", "about_spin_axis_turns": 0.25}]}
        c = symbolic_bootstrap.paired_rotation(gait, hold)
        self.assertAlmostEqual(c["object_displacement"], 2 * np.pi * (0.5 - 0.25) / 2)

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            block = {"log_dir": os.path.join(d, "out"), "screen_seed": 51, "screen_cases": 4,
                     "confirmation_seeds": [52, 53], "confirmation_cases": 4, "video_seed": 54,
                     "frozen": symbolic_bootstrap.library_hashes()}
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            s = symbolic_bootstrap.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), 5 + 4)                      # five screen cells, then 2 x 2 confirmation
            self.assertIn(s["selected"], symbolic_bootstrap.LIBRARY)
            self.assertEqual(s["episodes_run"], 5 * 4 + 2 * 8)
            self.assertEqual(s["confirmation"]["contrast"]["cases"], 8)
            self.assertTrue(os.path.isfile(os.path.join(block["log_dir"], "selection.json")))
            with self.assertRaises(SystemExit):
                symbolic_bootstrap.run({**block, "frozen": {}}, os.path.join(d, "manifests"), factory,
                                       EurekaExpertActor(), HoldActor())


class TestCapacityParent(unittest.TestCase):
    def test_both_families_pass_the_validator_within_their_coefficient_caps(self):
        from lares.core.obs_schema import get_obs_schema
        from lares.core.policy_validator import validate_policy

        for family, cap in (("affine", 64), ("gated", 256)):
            policy = capacity_parent.build_policy(family)
            report = validate_policy(policy, cases.OBS_DIM, cases.NUM_ACTIONS, source=capacity_parent.SOURCES[family],
                                     schema=get_obs_schema(cases.TASK_ID), forbid_scale_parameters=True)
            self.assertTrue(report.ok, (family, [str(e) for e in report.errors]))
            self.assertLessEqual(capacity_parent.coefficient_count(family), cap)

    def test_the_families_are_nested_at_their_initial_values(self):
        obs = torch.randn(16, cases.OBS_DIM)
        a, _ = capacity_parent.build_policy("affine")(obs)
        g, _ = capacity_parent.build_policy("gated")(obs)
        np.testing.assert_allclose(a.detach().numpy(), g.detach().numpy(), atol=1e-5)

    def test_the_config_freezes_the_families(self):
        with open(os.path.join(_PROJECT_ROOT, "config", "eureka_pen_spin.yaml"), encoding="utf-8") as f:
            block = yaml.safe_load(f)["v4_t5_capacity_parent"]
        self.assertEqual(capacity_parent.require_frozen(block), capacity_parent.family_hashes())
        with self.assertRaises(SystemExit):
            capacity_parent.require_frozen({**block, "frozen": {**block["frozen"], "gate_goals": 1}})

    def test_fitting_recovers_a_member_of_the_family_and_stays_in_range(self):
        torch.manual_seed(0)
        target = capacity_parent.build_policy("affine")
        with torch.no_grad():
            target.push.add_(0.5 * torch.randn(20))
            target.bias.add_(0.2 * torch.randn(20)).clamp_(-1.5, 1.5)
        obs = torch.randn(4000, cases.OBS_DIM)
        with torch.no_grad():
            act = target(obs)[0].numpy()
        states = capacity_parent.fit("affine", obs.numpy(), act, [50, 400], seed=0, lr=0.02, batch=512)
        first = capacity_parent.reconstruction("affine", states[50], obs.numpy(), np.clip(act, -1, 1))
        last = capacity_parent.reconstruction("affine", states[400], obs.numpy(), np.clip(act, -1, 1))
        self.assertLess(last["mse"], first["mse"])
        self.assertGreater(last["variance_explained"], 0.9)
        fitted = capacity_parent.build_policy("affine", states[400])
        for name, (lo, hi) in fitted.get_param_ranges().items():
            value = dict(fitted.named_parameters())[name]
            self.assertTrue(bool(((value >= lo) & (value <= hi)).all()), name)

    def test_the_gate_and_the_selection_rule(self):
        rows = [{"goals": 3, "length": 300}, {"goals": 2, "length": 598}, {"goals": 40, "length": 299}]
        np.testing.assert_array_equal(capacity_parent.gate(rows), [1.0, 0.0, 0.0])

        def cell(g, s, r):
            return {"gate_rate": g, "sustained": s, "net_rotation_rad_mean": r}

        self.assertEqual(capacity_parent.select_checkpoint({100: cell(0.1, 0, 1.0), 300: cell(0.1, 0, 1.0),
                                                            1000: cell(0.0, 0, 9.0)}), 100)      # tie: earlier
        self.assertEqual(capacity_parent.select_checkpoint({100: cell(0.1, 0, 1.0), 300: cell(0.1, 1, 0.0)}), 300)
        self.assertEqual(capacity_parent.nominate({"affine": cell(0.2, 0, 0), "gated": cell(0.2, 5, 9)}), "affine")
        self.assertEqual(capacity_parent.nominate({"affine": cell(0.2, 0, 0), "gated": cell(0.3, 0, 0)}), "gated")

    def test_held_out_episodes_are_disjoint_from_training(self):
        train, held = capacity_parent.split_episodes(64, 0.2)
        self.assertEqual((len(train), len(held)), (51, 13))
        self.assertFalse(set(train) & set(held))

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            block = {"log_dir": os.path.join(d, "out"), "teacher_seed": 61, "teacher_cases": 6, "probe_seed": 62,
                     "probe_cases": 4, "development_seed": 63, "development_cases": 4, "checkpoints": [2, 4, 6],
                     "fit_seeds": {"affine": 0, "gated": 1}, "fit_lr": 0.01, "fit_batch": 64, "val_fraction": 0.2,
                     "frozen": capacity_parent.family_hashes()}
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            s = capacity_parent.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), 1 + 7 + 3)             # teacher, seven probe cells, three development
            self.assertEqual(requests[0]["actor"]["kind"], "eureka_expert")
            self.assertEqual(s["episodes_run"], 6 + 7 * 4 + 3 * 4)
            self.assertIn(s["parent"], capacity_parent.FAMILIES)
            self.assertEqual(set(s["fitting"]["families"]["gated"]["checkpoints"]), {"2", "4", "6"})
            self.assertEqual(s["development"]["contrast"]["cases"], 4)
            n = len(requests)
            capacity_parent.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            self.assertEqual(len(requests), n)


class TestObservationAudit(unittest.TestCase):
    def test_forward_selection_finds_the_generating_columns(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2000, 40))
        y = 2.0 * X[:, 7] - 1.5 * X[:, 31] + 0.3
        cols, coef, b = observation_audit.forward_select(X, y, 2)
        self.assertEqual(sorted(cols), [7, 31])
        self.assertAlmostEqual(b, 0.3, places=6)

    def test_an_omitted_block_that_drives_the_residual_is_found_and_attributed(self):
        rng = np.random.default_rng(1)
        sl = cases.obs_slices()
        state = capacity_parent.build_policy("affine").state_dict()

        def data(n):
            obs = rng.normal(size=(n, cases.OBS_DIM)).astype(np.float32)
            with torch.no_grad():
                base = capacity_parent.build_policy("affine", state)(torch.as_tensor(obs))[0].numpy()
            act = np.clip(base + 0.3 * obs[:, sl["hand_dof_vel"]][:, :20], -1, 1).astype(np.float64)
            return obs, act

        otr, atr = data(3000)
        ova, ava = data(900)
        out = observation_audit.audit(otr, atr, ova, ava, np.repeat(np.arange(9), 100), state, 3)
        self.assertEqual(out["baseline"]["coefficients"], 60)
        self.assertEqual(out["challenger"]["coefficients"], 60)
        self.assertGreater(out["contrast"]["reduction"], 0.1)
        self.assertGreater(out["contrast"]["ci95"][0], 0.0)
        self.assertGreater(out["challenger"]["selected_share_by_block"]["hand_dof_vel"], 0.3)
        self.assertGreater(out["drop_one_block"]["hand_dof_vel"], out["challenger"]["held_out_normalised_mse"] + 0.05)
        self.assertLess(out["only_one_block"]["hand_dof_vel"], out["baseline"]["held_out_normalised_mse"])


class TestInteractionParent(unittest.TestCase):
    def _fit(self, arm, k=3):
        rng = np.random.default_rng(3)
        obs = rng.normal(size=(1500, cases.OBS_DIM)).astype(np.float32)
        base = observation_audit.retained_inputs(obs)
        resid = np.stack([0.4 * base[:, j] * base[:, 21] - 0.2 * base[:, 24] + 0.05 for j in range(20)], axis=1)
        return obs, base, resid, interaction_parent.fit_arm(arm, base, resid, k)

    def test_the_emitted_source_computes_the_fit_and_passes_the_validator(self):
        from lares.core.obs_schema import get_obs_schema
        from lares.core.policy_validator import validate_policy

        state = capacity_parent.build_policy("affine").state_dict()
        affine = capacity_parent.build_policy("affine", state)
        for arm in interaction_parent.ARMS:
            obs, base, resid, model = self._fit(arm)
            src = interaction_parent.source(arm, model, 0.75, state)
            policy = interaction_parent.build_policy(src)
            report = validate_policy(policy, cases.OBS_DIM, cases.NUM_ACTIONS, source=src,
                                     schema=get_obs_schema(cases.TASK_ID), forbid_scale_parameters=True)
            self.assertTrue(report.ok, (arm, [str(e) for e in report.errors]))
            with torch.no_grad():
                got = policy(torch.as_tensor(obs))[0].numpy()
                want = affine(torch.as_tensor(obs))[0].numpy() + 0.75 * interaction_parent.correction(arm, model, base)
            np.testing.assert_allclose(got, want, atol=2e-4)

    def test_the_interaction_arm_recovers_a_product_the_additive_arm_cannot(self):
        _, base, resid, inter = self._fit("interaction")
        _, _, _, add = self._fit("additive")
        err_i = np.abs(interaction_parent.correction("interaction", inter, base) - resid).max()
        err_a = np.abs(interaction_parent.correction("additive", add, base) - resid).mean()
        self.assertLess(err_i, 1e-6)
        self.assertGreater(err_a, 0.05)

    def test_dictionary_sizes_and_the_frozen_config(self):
        base = np.random.default_rng(0).normal(size=(5, 28))
        self.assertEqual(interaction_parent.dictionary("interaction", base).shape[1], 434)
        self.assertEqual(interaction_parent.dictionary("additive", base).shape[1], 224)
        with open(os.path.join(_PROJECT_ROOT, "config", "eureka_pen_spin.yaml"), encoding="utf-8") as f:
            block = yaml.safe_load(f)["v4_interaction_capacity_parent"]
        self.assertEqual(interaction_parent.require_frozen(block), interaction_parent.spec_hashes())

    def test_the_reconstruction_gate_and_selection(self):
        self.assertTrue(interaction_parent.passes_gate({"train": 0.85, "held_out": 0.81}))
        self.assertFalse(interaction_parent.passes_gate({"train": 0.85, "held_out": 0.79}))
        self.assertFalse(interaction_parent.passes_gate({"train": 0.95, "held_out": 0.82}))

        def cell(g, r=0.0):
            return {"gate_rate": g, "sustained": 0, "net_rotation_rad_mean": r}

        probe = {arm: {(c, s): cell(0.0) for c in (512, 2048) for s in interaction_parent.SCALES}
                 for arm in interaction_parent.ARMS}
        probe["interaction"][(2048, 0.75)] = cell(0.2)
        probe["additive"][(512, 1.0)] = cell(0.9)
        probe["additive"][(2048, 0.5)] = cell(0.0, r=1.0)
        chosen = interaction_parent.select(probe, [512, 2048])
        self.assertEqual(chosen, {"interaction": {"cap": 2048, "scale": 0.75}, "additive": {"cap": 2048, "scale": 0.5}})
        self.assertEqual(interaction_parent.select({**probe, "interaction": {k: cell(0.0) for k in probe["interaction"]}},
                                                   [512, 2048])["interaction"], {"cap": 512, "scale": 0.5})

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            prior = {"log_dir": os.path.join(d, "prior"), "teacher_seed": 61, "teacher_cases": 6, "probe_seed": 62,
                     "probe_cases": 4, "development_seed": 63, "development_cases": 4, "checkpoints": [2, 1000],
                     "fit_seeds": {"affine": 0, "gated": 1}, "fit_lr": 0.01, "fit_batch": 64, "val_fraction": 0.2,
                     "frozen": capacity_parent.family_hashes()}
            with mock.patch.object(capacity_parent, "fit", lambda family, *a, **k: {
                    s: capacity_parent.build_policy(family).state_dict() for s in (2, 1000)}):
                capacity_parent.run(prior, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            block = {"log_dir": os.path.join(d, "out"), "source_dir": prior["log_dir"], "val_fraction": 0.2,
                     "probe_seed": 71, "probe_cases": 4, "development_seeds": [72, 73], "development_cases": 4,
                     "video_seed": 74, "video_cases": 2, "frozen": interaction_parent.spec_hashes()}
            n = len(requests)
            with mock.patch.object(interaction_parent, "CAPS", {512: 2, 2048: 3}):
                block["frozen"] = interaction_parent.spec_hashes()
                stopped = interaction_parent.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(),
                                                 HoldActor())
                self.assertEqual(len(requests), n)                    # mock labels are noise: the gate stops it
                self.assertIn("stopped", stopped)
                self.assertEqual(stopped["episodes_run"], 0)
                with mock.patch.object(interaction_parent, "passes_gate", lambda rec: True):
                    s = interaction_parent.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(),
                                               HoldActor())
            self.assertEqual(len(requests) - n, 14 + 6)               # 12 candidates, affine, hold; 3 arms x 2
            self.assertEqual(s["episodes_run"], 14 * 4 + 3 * 8)
            self.assertEqual(s["development"]["contrast"]["cases"], 8)
            self.assertLess(s["source_matches_fit_max_abs_error"], 1e-3)


class TestLearnerDisagreement(unittest.TestCase):
    def test_disagreement_is_the_mean_absolute_difference_of_clamped_actions(self):
        a, b = np.full((3, 20), 5.0), np.full((3, 20), -0.5)
        np.testing.assert_allclose(learner_disagreement.disagreement(a, b), 1.5)

    def test_matching_uses_the_same_step_indices_and_weights_episodes_equally(self):
        early, late = np.ones(10, dtype=bool), np.zeros(90, dtype=bool)
        teacher = [np.concatenate([early, late]), np.concatenate([early, late])[:50]]   # over the gate early only
        learner = [np.ones(10, dtype=bool), np.zeros(100, dtype=bool), np.zeros(0, dtype=bool)]
        s = learner_disagreement.statistic(learner, teacher, 100)
        self.assertAlmostEqual(s["learner_gate_rate"], 0.5)                 # two used episodes, equal weight
        self.assertAlmostEqual(s["matched_teacher_gate_rate"], (1.0 + 0.1) / 2)
        self.assertAlmostEqual(s["difference"], 0.5 - 0.55)

    def test_compare_reports_coverage_and_an_interval(self):
        rng = np.random.default_rng(0)
        teacher = [rng.uniform(0.0, 0.25, size=100) for _ in range(8)]
        learner = [rng.uniform(0.3, 0.9, size=n) for n in (100, 40, 0, 70)]
        out = learner_disagreement.compare(learner, teacher, 100)
        self.assertEqual((out["learner_episodes"], out["learner_episodes_used"], out["zero_length_episodes_excluded"]),
                         (4, 3, 1))
        self.assertGreater(out["ci95"][0], 0.5)
        self.assertLessEqual(out["ci95"][0], out["difference"])
        self.assertEqual(out["learner_steps_used"], 210)


class TestTakeover(unittest.TestCase):
    def test_the_controller_switches_once_and_resets_both_parts(self):
        from lares.envs.eureka_pen_spin.expert import TakeoverController

        calls = []

        class Part:
            def __init__(self, tag):
                self.tag = tag

            def reset(self, ctx):
                calls.append(("reset", self.tag))

            def __call__(self, obs, t, ctx):
                return self.tag

        ctrl = TakeoverController(Part("a"), Part("b"), 3)
        ctrl.reset(None)
        self.assertEqual([ctrl(None, t, None) for t in range(5)], ["a", "a", "a", "b", "b"])
        self.assertEqual(calls, [("reset", "a"), ("reset", "b")])

    def test_the_actor_spec_carries_both_parts_and_the_symbolic_state(self):
        from lares.eval.runner import PolicyActor

        with tempfile.TemporaryDirectory() as d:
            actor = TakeoverActor(PolicyActor(build(), deterministic=True), HoldActor(), 120, d)
            spec, state = actor_spec(actor)
            self.assertIsNone(state)
            self.assertEqual((spec["kind"], spec["switch_step"], spec["second"]["kind"]), ("takeover", 120, "hold"))
            self.assertTrue(os.path.isfile(spec["first"]["state_path"]))
            ctrl = child.build_controller(spec, cases.TASK_ID)
            self.assertEqual(ctrl.switch_step, 120)
            self.assertEqual(ctrl.first.name, "symbolic_policy")

    def test_after_switch_counts_only_later_steps_and_displacement_ignores_the_pen_head(self):
        T, n = 200, 2
        trace = {"goal": np.zeros((T, n), dtype=bool), "spin_rate": np.full((T, n), 2.0), "length": np.array([200, 50])}
        trace["goal"][150:, 0] = True
        trace["spin_rate"][50:, 1] = np.nan
        out = takeover.after_switch(trace, 120)
        np.testing.assert_array_equal(out["goals"], [50.0, 0.0])
        np.testing.assert_allclose(out["rotation_rad"], [80 * 2.0 * cases.CONTROL_DT, 0.0])
        np.testing.assert_array_equal(out["retained"], [True, False])
        sl = cases.obs_slices()
        a = np.zeros((1, cases.OBS_DIM))
        a[:, sl["obj_rot"]] = [0.0, 0.0, 0.0, 1.0]
        b = a.copy()
        b[:, sl["obj_rot"]] = [1.0, 0.0, 0.0, 0.0]                      # half a turn about x: the axis is reversed
        self.assertAlmostEqual(takeover.displacement(b, a)["pen_axis_angle_from_reset_deg_median"], 0.0, places=4)

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            prior = {"log_dir": os.path.join(d, "prior"), "teacher_seed": 61, "teacher_cases": 6, "probe_seed": 62,
                     "probe_cases": 4, "development_seed": 63, "development_cases": 4, "checkpoints": [2, 1000],
                     "fit_seeds": {"affine": 0, "gated": 1}, "fit_lr": 0.01, "fit_batch": 64, "val_fraction": 0.2,
                     "frozen": capacity_parent.family_hashes()}
            with mock.patch.object(capacity_parent, "fit", lambda family, *a, **k: {
                    s: capacity_parent.build_policy(family).state_dict() for s in (2, 1000)}):
                capacity_parent.run(prior, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            from lares.utils.hashing import sha256_file, sha256_text

            block = {"log_dir": os.path.join(d, "out"), "parent_dir": prior["log_dir"], "switch_step": 120,
                     "parent": {"source_sha256": sha256_text(capacity_parent.SOURCES["affine"]),
                                "state_sha256": sha256_file(os.path.join(prior["log_dir"], "state_affine_1000.pt"))},
                     "recovery_seeds": [81, 82], "recovery_cases": 4, "video_seed": 83, "val_fraction": 0.2,
                     "support_reference_states": 500}
            n = len(requests)
            s = takeover.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())
            kinds = [r["actor"]["kind"] for r in requests[n:]]
            self.assertEqual(kinds, ["symbolic", "takeover", "eureka_expert"] * 2)
            self.assertEqual(s["episodes_run"], 24)
            self.assertEqual(s["contrast"]["cases"], 8)
            self.assertEqual(s["contrast"]["paired_success_difference"], 0.0)       # the mock's takeover never spins
            self.assertEqual(s["takeover_minus_expert_from_reset"]["paired_success_difference"], -0.75)
            self.assertEqual(s["retained_at_switch"], 8)
            self.assertIn("takeover_states_median", s["demonstration_distance"])
            with self.assertRaises(SystemExit):
                takeover.run({**block, "parent": {**block["parent"], "state_sha256": "0" * 64}},
                             os.path.join(d, "manifests"), factory, EurekaExpertActor(), HoldActor())


class TestLearnerCorrections(unittest.TestCase):
    def _trace(self, n=3, T=300):
        rng = np.random.default_rng(0)
        return {"obs": rng.normal(size=(n, T, cases.OBS_DIM)).astype(np.float32),
                "actions": rng.uniform(-1, 1, size=(n, T, 20)).astype(np.float32), "length": np.array([T, T, 100])}

    def test_recovery_windows_come_only_from_verified_takeovers(self):
        tr = self._trace()
        rows = [{"sustained": True}, {"sustained": False}, {"sustained": True}]
        rec = learner_corrections.recovery_labels({48: tr, 120: tr}, {48: rows, 120: rows})
        self.assertEqual(rec["windows"], 3)                       # case 0 twice; case 2 only where its episode reaches
        self.assertEqual(len(rec["obs"]), 120 + 52 + 120)         # case 2's window from 48 is cut at its length
        self.assertEqual(set(rec["group"]), {0, 2})
        self.assertEqual(int(rec["anchor"].sum()), 3)
        np.testing.assert_array_equal(rec["obs"][0], tr["obs"][0, 48])
        self.assertEqual(learner_corrections.recovery_labels({48: tr}, {48: [{"sustained": False}] * 3})["windows"], 0)

    def test_the_control_matches_steps_and_keeps_the_source_groups(self):
        tr = self._trace()
        rows = [{"sustained": True}] * 3
        rec = learner_corrections.recovery_labels({48: tr}, {48: rows})
        teacher = self._trace(n=4, T=200)
        m = learner_corrections.step_matched_teacher_labels(rec, teacher["obs"], teacher["actions"],
                                                            np.array([200, 200, 60, 200]), [1, 2])
        np.testing.assert_array_equal(m["group"], rec["group"])
        first = np.flatnonzero(rec["group"] == 0)[0]
        np.testing.assert_array_equal(m["obs"][first], teacher["obs"][1, 48])       # case 0 -> success index 0
        late = np.flatnonzero((rec["group"] == 1) & (rec["step"] == 100))[0]
        np.testing.assert_array_equal(m["obs"][late], teacher["obs"][2, 59])        # clipped to that episode's length
        reh = learner_corrections.rehearsal_labels(tr, [{"sustained": True}, {"sustained": False},
                                                        {"sustained": True}], 50, seed=0)
        self.assertEqual(len(reh["obs"]), 50)
        self.assertFalse(set(reh["group"]) - {0, 2})

    def test_the_capacity_rule_and_selection(self):
        self.assertTrue(learner_corrections.passes({"target": 0.9, "anchors": 0.81}, "learner"))
        self.assertFalse(learner_corrections.passes({"target": 0.9, "anchors": 0.5}, "learner"))
        self.assertFalse(learner_corrections.passes({"target": 0.9, "anchors": None}, "learner"))
        self.assertTrue(learner_corrections.passes({"target": 0.9, "anchors": None}, "teacher_state_only"))

        def cell(su, g):
            return {"sustained": su, "gate_rate": g, "net_rotation_rad_mean": 0.0}

        probe = {arm: {(512, 0.5): cell(0, 0.3), (2048, 1.0): cell(1, 0.0)} for arm in learner_corrections.ARMS}
        self.assertEqual(learner_corrections.select(probe)["learner"], {"cap": 2048, "scale": 1.0})

    def test_the_whole_study_against_a_mocked_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            requests = []

            def factory(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests, ("eureka_expert", "takeover")))

            def quiet(name, work):
                return EurekaPenSpinStream(work, name, runner=fake_runner(requests))

            prior = {"log_dir": os.path.join(d, "prior"), "teacher_seed": 61, "teacher_cases": 6, "probe_seed": 62,
                     "probe_cases": 4, "development_seed": 63, "development_cases": 4, "checkpoints": [2, 1000],
                     "fit_seeds": {"affine": 0, "gated": 1}, "fit_lr": 0.01, "fit_batch": 64, "val_fraction": 0.2,
                     "frozen": capacity_parent.family_hashes()}
            with mock.patch.object(capacity_parent, "fit", lambda family, *a, **k: {
                    s: capacity_parent.build_policy(family).state_dict() for s in (2, 1000)}):
                capacity_parent.run(prior, os.path.join(d, "manifests"), quiet, EurekaExpertActor(), HoldActor())
            from lares.utils.hashing import sha256_file, sha256_text

            block = {"log_dir": os.path.join(d, "none"), "parent_dir": prior["log_dir"],
                     "parent": {"source_sha256": sha256_text(capacity_parent.SOURCES["affine"]),
                                "state_sha256": sha256_file(os.path.join(prior["log_dir"], "state_affine_1000.pt"))},
                     "labels_seed": 91, "labels_cases": 6, "probe_seed": 92, "probe_cases": 4, "confirmation_seed": 93,
                     "confirmation_cases": 4, "video_seed": 94, "video_cases": 2, "val_fraction": 0.2,
                     "rehearsal_seed": 0}
            stopped = learner_corrections.run(block, os.path.join(d, "manifests"), quiet, EurekaExpertActor(),
                                              HoldActor())
            self.assertIn("no verified recovery window", stopped["stopped"])
            self.assertEqual(stopped["episodes_run"], 30)
            block["log_dir"] = os.path.join(d, "out")
            n = len(requests)
            with mock.patch.object(interaction_parent, "CAPS", {512: 2, 2048: 3}):
                gated = learner_corrections.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(),
                                                HoldActor())
                self.assertIn("capacity", gated["stopped"])                 # mock labels are noise
                self.assertEqual(len(requests) - n, 5)
                self.assertEqual(gated["labels"]["recovery_windows"], 4 * 5)
                with mock.patch.object(learner_corrections, "passes", lambda rec, arm: True):
                    s = learner_corrections.run(block, os.path.join(d, "manifests"), factory, EurekaExpertActor(),
                                                HoldActor())
            self.assertEqual(len(requests) - n, 5 + 13 + 3)
            self.assertEqual(s["episodes_run"], 30 + 13 * 4 + 3 * 4)
            self.assertEqual(s["confirmation"]["contrast"]["gate"]["cases"], 4)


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

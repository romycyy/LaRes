"""Direction V5 studies without a simulator or an API key: the pipeline-benchmark confirmation (R-162), the LLM
parent search (R-157) and TRACE versus NUMERIC (R-154).

    python -m unittest tests.test_v5_studies

The IsaacGym child is the in-process fake from ``tests/test_eureka_pen_spin.py``; the OpenAI client is scripted.
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from lares.envs.eureka_pen_spin import v5_llm, v5_pipeline  # noqa: E402
from lares.envs.eureka_pen_spin.backend import EurekaExpertActor, EurekaPenSpinStream, HoldActor  # noqa: E402
from lares.utils.hashing import sha256_file  # noqa: E402
from tests.test_eureka_pen_spin import POLICY, fake_runner  # noqa: E402

BROKEN = POLICY.replace('self.obs_field(obs, "obj_pos")', "obs[:, 0:3]")


class ScriptedClient:
    """``chat.completions.create`` answers from a queue of code strings (thread-safe); every prompt is kept."""

    def __init__(self, replies):
        self.replies, self.prompts, self.lock = list(replies), [], threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        with self.lock:
            self.prompts.append(kw["messages"])
            code = self.replies.pop(0) if self.replies else POLICY
        msg = SimpleNamespace(content=f"```python\n{code}\n```")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.requests = []

        def factory(name, work):
            return EurekaPenSpinStream(work, name, runner=fake_runner(self.requests))
        self.factory = factory
        self.mdir = os.path.join(self.tmp, "manifests")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestParentSearch(Base):
    def block(self):
        return {"log_dir": os.path.join(self.tmp, "parent"), "screen_seed": 9100, "screen_cases": 4,
                "probe_seed": 9101, "probe_cases": 4, "development_seeds": [9102, 9103], "development_cases": 4,
                "lineages": 3, "requests_per_lineage": 4, "model": "gpt-6.1-sol", "reasoning_effort": "high"}

    def test_budget_corrections_and_selection(self):
        client = ScriptedClient([BROKEN] + [POLICY] * 20)
        s = v5_llm.run_parent_search(self.block(), self.mdir, self.factory, EurekaExpertActor(), HoldActor(), client)
        self.assertEqual(s["llm_calls"], 12)                      # three lineages, four requests each
        attempts = [a for lin in s["lineages"].values() for a in lin["attempts"]]
        self.assertEqual(len(attempts), 12)
        bad = [a for a in attempts if not a["valid"]]
        self.assertEqual(len(bad), 1)
        nxt = attempts[attempts.index(bad[0]) + 1]
        self.assertTrue(nxt["correction"])                         # an invalid reply gets one linked correction
        self.assertIsNotNone(s["parent"])
        rec = s["parent"]["parent"]
        self.assertEqual(sha256_file(rec["state_path"]), rec["state_sha256"])
        self.assertIn("gate_statistics", s)
        self.assertFalse(s["parent_eligible"])                     # a non-spinning fake cannot pass the gate
        # later requests in a lineage carry measured outcomes, never an expert trace
        later = [m[-1]["content"] for m in client.prompts if "Earlier controllers in this lineage" in m[-1]["content"]]
        self.assertTrue(later)
        self.assertTrue(all("expert policy solves" not in t for t in later))


class TestTraceVsNumeric(Base):
    def test_matched_arms(self):
        pdir = os.path.join(self.tmp, "p")
        os.makedirs(pdir)
        src, st = os.path.join(pdir, "parent.py"), os.path.join(pdir, "parent.state.pt")
        with open(src, "w") as f:
            f.write(POLICY)
        from tests.test_eureka_pen_spin import build
        torch.save(build().state_dict(), st)
        rec = {"parent": {"attempt_id": "L0_r0", "source_path": src, "source_sha256": sha256_file(src),
                          "state_path": st, "state_sha256": sha256_file(st)}}
        with open(os.path.join(pdir, "parent.json"), "w") as f:
            json.dump(rec, f)
        block = {"log_dir": os.path.join(self.tmp, "repair"), "parent_record": os.path.join(pdir, "parent.json"),
                 "parent": {"source_sha256": sha256_file(src), "state_sha256": sha256_file(st)},
                 "screen_seeds": [9200, 9201], "screen_cases": 4, "confirmation_seeds": [9210, 9211],
                 "confirmation_cases": 4, "demonstration_seed": 9220, "demonstration_cases": 4,
                 "requests_per_arm": 3, "model": "gpt-6.1-sol", "reasoning_effort": "high"}
        client = ScriptedClient([POLICY] * 40)
        s = v5_llm.run_trace_vs_numeric(block, self.mdir, self.factory, EurekaExpertActor(), HoldActor(), client)
        self.assertEqual(s["llm_calls"], {"numeric": 6, "trace": 6})
        firsts = [m[-1]["content"] for m in client.prompts if "Your earlier rewrites" not in m[-1]["content"]]
        self.assertEqual(len(firsts), 4)                           # one opening request per arm-block
        with_trace = [t for t in firsts if "expert policy solves this task" in t]
        self.assertEqual(len(with_trace), 2)                       # TRACE arms only
        for t in firsts:                                           # both arms see the parent's diagnostics
            self.assertIn("Measured performance of this controller", t)
        # identical request text apart from the packet
        trace_req = open(os.path.join(block["log_dir"], "request_b0_trace.txt")).read()
        num_req = open(os.path.join(block["log_dir"], "request_b0_numeric.txt")).read()
        packet = open(os.path.join(block["log_dir"], "trace_packet.txt")).read()
        self.assertEqual(trace_req.replace(packet, ""), num_req)
        self.assertEqual(set(s["per_block"]), {"b0", "b1"})
        self.assertEqual(s["across_blocks"]["sustained"]["blocks"], 2)

    def test_parent_hash_is_enforced(self):
        block = {"parent_record": os.path.join(self.tmp, "x.json"), "parent": {"source_sha256": "a", "state_sha256": "b"}}
        with open(block["parent_record"], "w") as f:
            json.dump({"parent": {"source_sha256": "c", "state_sha256": "b", "source_path": "x", "state_path": "y"}}, f)
        with self.assertRaises(SystemExit):
            v5_llm.require_parent(block)


class TestPipelineFinalist(Base):
    def _record(self, run, cid, slot, attempt, success, progress, valid=True):
        cand = os.path.join("gen_0", "candidates", f"{cid}_a{attempt}")
        os.makedirs(os.path.join(run, cand), exist_ok=True)
        open(os.path.join(run, cand, "policy_source.py"), "w").write(POLICY)
        from tests.test_eureka_pen_spin import build
        torch.save(build().state_dict(), os.path.join(run, cand, "selected_state.pt"))
        rec = {"candidate_id": cid, "code": {"source_path": os.path.join(cand, "policy_source.py")},
               "validation": {"passed": valid}, "lineage": {"slot": slot, "attempt": attempt,
                                                            "attempt_id": f"{cid}_a{attempt}", "lane": "exploration"},
               "fitting": {"selected_state": {"path": os.path.join(cand, "selected_state.pt")}},
               "evaluation": {"screening": {"success_rate": success, "progress": progress}}}
        os.makedirs(os.path.join(run, "experiments"), exist_ok=True)
        json.dump(rec, open(os.path.join(run, "experiments", f"{cid}_a{attempt}.json"), "w"))

    def test_rule(self):
        run = os.path.join(self.tmp, "run")
        self._record(run, "gen0_cand0", 0, 0, 0.0, 0.10)
        self._record(run, "gen0_cand1", 1, 0, 0.0, 0.30)
        self._record(run, "gen0_cand1", 1, 1, 0.0, 0.90, valid=False)
        self.assertEqual(v5_pipeline.finalist(run)["candidate_id"], "gen0_cand1")   # best screen progress
        json.dump({"candidate_id": "gen0_cand0"}, open(os.path.join(run, "final_incumbent.json"), "w"))
        self.assertEqual(v5_pipeline.finalist(run)["reason"], "final incumbent")
        self.assertIsNone(v5_pipeline.finalist(os.path.join(self.tmp, "empty")))


class TestPipelineConfirmation(TestPipelineFinalist):
    def test_run(self):
        runs = []
        for arm in ("on", "off"):
            d = os.path.join(self.tmp, arm)
            self._record(d, "gen0_cand0", 0, 0, 0.0, 0.0)
            self._record(d, "gen0_cand1", 1, 0, 0.0, 0.0)
            runs.append({"pair": 1, "arm": arm, "dir": d})
        block = {"log_dir": os.path.join(self.tmp, "conf"), "confirmation_seeds": [9300, 9301],
                 "confirmation_cases": 4, "video_seed": 9302, "video_cases": 2, "runs": runs}
        s = v5_pipeline.run(block, self.mdir, self.factory, EurekaExpertActor(), HoldActor())
        self.assertEqual(s["finalists"]["pair1_on"]["candidate_id"], "gen0_cand0")   # ties go to the lower slot
        self.assertEqual(set(s["secondary_candidates"]), {"pair1_on_gen0_cand1_a0", "pair1_off_gen0_cand1_a0"})
        self.assertEqual(s["pairs"]["pair1"]["sustained"]["cases"], 8)
        self.assertEqual(s["cells"]["expert"]["cases"], 8)


if __name__ == "__main__":
    unittest.main()

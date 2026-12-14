#!/usr/bin/env python
"""Simulator-only Eureka pen-spin studies (no LLM call). Run from the project root in ``.venv-metaworld``.

    python scripts/run_eureka_pen_spin.py --study expert_qualification
    python scripts/run_eureka_pen_spin.py --study expert_qualification --freeze-manifests   # no episode
    python scripts/run_eureka_pen_spin.py --study v4_t1_teacher_signal                      # R-149

Each study is one module under ``lares/envs/eureka_pen_spin`` exposing ``run(...)``; this script builds the stream
factory (one fresh IsaacGym process per evaluation, ``lares/envs/eureka_pen_spin/backend.py``) and dispatches. LLM
studies go through ``scripts/run_full_evolution.py --config config/eureka_pen_spin.yaml``.
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from lares.utils.cli import load_yaml  # noqa: E402

DEFAULT_CONFIG = os.path.join("config", "eureka_pen_spin.yaml")
#: study name -> module under ``lares.envs.eureka_pen_spin`` (imported lazily, so ``--help`` imports none)
STUDIES = {"expert_qualification": "qualification", "v4_t1_teacher_signal": "teacher_signal",
           "v4_t2_symbolic_bootstrap": "symbolic_bootstrap", "v4_t5_capacity_parent": "capacity_parent",
           "v4_omitted_observation_audit": "observation_audit",
           "v4_interaction_capacity_parent": "interaction_parent",
           "v4_archived_learner_action_support": "learner_disagreement",
           "v4_t3_teacher_recovery_gate": "takeover",
           "v4_verified_learner_corrections": "learner_corrections",
           "v5_pipeline_benchmark_confirmation": "v5_pipeline"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--study", required=True, choices=tuple(STUDIES))
    ap.add_argument("--freeze-manifests", action="store_true", help="build or verify the study's manifests and exit")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    ps, block = cfg["eureka_pen_spin"], cfg[args.study]

    import importlib

    from lares.envs.eureka_pen_spin.backend import EurekaExpertActor, EurekaPenSpinStream, HoldActor

    study = importlib.import_module(f"lares.envs.eureka_pen_spin.{STUDIES[args.study]}")
    if args.freeze_manifests:
        for seed, (path, m) in study.manifests(block, ps["manifest_dir"]).items():
            print(f"  {seed}  {m.manifest_id}  {len(m)} cases  {path}")
        return
    expert = EurekaExpertActor(ps["expert"]["checkpoint"], ps["expert"]["checkpoint_sha256"])

    def factory(name, work):
        return EurekaPenSpinStream(work, name, gym_env=ps["gym_env"], eureka_root=ps["eureka_root"])

    summary = study.run(block, ps["manifest_dir"], factory, expert, HoldActor())
    print(json.dumps(summary, indent=2))
    if not summary["qualified"]:
        raise SystemExit("the expert did not qualify")


if __name__ == "__main__":
    main()

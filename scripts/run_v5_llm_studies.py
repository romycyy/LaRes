#!/usr/bin/env python
"""Direction V5 LLM studies on Eureka pen spinning (gpt-6.1-sol calls; run from the project root in ``.venv-metaworld``).

    python scripts/run_v5_llm_studies.py --study v5_parent_search                       # R-157: 12 requests
    python scripts/run_v5_llm_studies.py --study v5_trace_vs_numeric                    # R-154: 48 requests
    python scripts/run_v5_llm_studies.py --study v5_parent_search --freeze-manifests    # no call, no episode

Both studies live in ``lares/envs/eureka_pen_spin/v5_llm.py`` and read their block from
``config/eureka_pen_spin.yaml``. They use the pipeline's own request, validation and ledger code, but not the
orchestrator: the plateau plan has two structure slots, and these designs need three lineages (R-157) or eight
matched arm-blocks from one frozen parent (R-154).
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from lares.utils.cli import load_yaml  # noqa: E402

DEFAULT_CONFIG = os.path.join("config", "eureka_pen_spin.yaml")
STUDIES = ("v5_parent_search", "v5_trace_vs_numeric")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--study", required=True, choices=STUDIES)
    ap.add_argument("--freeze-manifests", action="store_true", help="build or verify the study's manifests and exit")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    ps, block = cfg["eureka_pen_spin"], cfg[args.study]

    from lares.envs.eureka_pen_spin import v5_llm

    if args.freeze_manifests:
        for role, (path, m) in v5_llm.manifests(block, ps["manifest_dir"]).items():
            print(f"  {role:22s} {m.manifest_id}  {len(m)} cases  {path}")
        return

    from lares.envs.eureka_pen_spin.backend import EurekaExpertActor, EurekaPenSpinStream, HoldActor
    from lares.utils.cli import openai_client, require_api_key

    require_api_key()
    expert = EurekaExpertActor(ps["expert"]["checkpoint"], ps["expert"]["checkpoint_sha256"])

    def factory(name, work):
        return EurekaPenSpinStream(work, name, gym_env=ps["gym_env"], eureka_root=ps["eureka_root"])

    run = v5_llm.run_parent_search if args.study == "v5_parent_search" else v5_llm.run_trace_vs_numeric
    summary = run(block, ps["manifest_dir"], factory, expert, HoldActor(), openai_client())
    print(json.dumps({k: v for k, v in summary.items() if k not in ("lineages", "arms")}, indent=2, default=str))


if __name__ == "__main__":
    main()

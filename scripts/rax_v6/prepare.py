"""Reserve V6 layouts and collect the direct parity reference outside any agent workspace."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lares.envs.eureka_pen_spin import cases, qualification
from lares.envs.eureka_pen_spin.backend import EurekaExpertActor, EurekaPenSpinStream, HoldActor

root = Path("logs/eureka_pen_spin/v6_rax")
root.mkdir(parents=True, exist_ok=False)
seeds = [7200, *range(7300, 7396)]
manifests = {s: cases.build_manifest(s, 64 if s == 7200 else 1, label="v6_rax") for s in seeds}
for base in (Path("config/eureka_pen_spin/manifests"), Path("logs/eureka_pen_spin")):
    for path in base.rglob("*.yaml"):
        if "manifest" in path.name or base.name == "manifests":
            cases.assert_disjoint([cases.load_frozen(str(path)), *manifests.values()])
paths = cases.freeze_manifest_set([(cases.manifest_path("v6_rax", s, str(root)), m, s)
                                   for s, m in manifests.items()])
protocol = {
    "label": "RAX on Eureka, state-observation adaptation",
    "rax": "3ed12c905dfdd011be682157ade56c3ec5a31578",
    "parity_seed": 7200, "parity_batch": 64, "parity_actors": ["hold", "expert"],
    "exploration": [seeds[i:i+32] for i in (1, 33, 65)],
    "confirmation": [7100, 7101, 7102, 7103], "batch_size": 64,
    "agent": "Claude Code Opus 5.5 xhigh", "max_episodes_per_session": 32,
    "observations": 211, "action_targets": 20, "hz": 60, "horizon": 598,
    "success": cases.success_rule_text(), "competence": "goals >= 3 and length >= 300",
    "observation_adaptation": "Task text and state schema replace RGB-D and goal images",
    "formal": "Freeze all three programs first. Invalid submissions score zero with missing behavior.",
    "video": "seed 7100 case 0",
}
(root / "protocol.json").write_text(json.dumps(protocol, indent=2))


def factory(name, work):
    return EurekaPenSpinStream(work, name)


for name, actor in [("hold", HoldActor()), ("expert", EurekaExpertActor())]:
    rows = qualification.run_cell(factory, actor, manifests[7200], str(root), "direct_" + name)
    print(name, len(rows), "direct episodes", flush=True)

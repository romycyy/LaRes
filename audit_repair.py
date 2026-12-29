"""V6 fixed-proposal ranking audit. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path

RECORD = Path("docs/reports/v5_presentation/data/r154_repair.json")
ROOT = Path("logs/eureka_pen_spin")
SCREENS = ROOT / "v5_trace_vs_numeric"
EXPECTED = {
    "b0_numeric": (2, 0), "b0_trace": (5, 4),
    "b1_numeric": (1, 0), "b1_trace": (4, 4),
    "b2_numeric": (3, 3), "b2_trace": (0, 4),
    "b3_numeric": (1, 1), "b3_trace": (0, 5),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit():
    record = json.loads(RECORD.read_text())
    controllers = {"parent": record["parent"]}
    rankings = {}
    for arm, expected in EXPECTED.items():
        candidates = []
        for attempt in record["arms"][arm]["attempts"]:
            if not attempt["valid"]:
                continue
            name = attempt["attempt_id"]
            screen = attempt["screen"]
            rows = json.loads((SCREENS / f"screen_{arm[:2]}_{name}.json").read_text())["episodes"]
            if len(rows) != 32 or sum(not r["completed"] for r in rows) != screen["drops"]:
                raise ValueError(f"Screen mismatch for {name}")
            retained = sum(r["completed"] and r["goals"] > 0 for r in rows)
            first = (screen["sustained"], screen["gate_rate"])
            last = (screen["net_rotation_rad_mean"], screen["goals_mean"])
            candidates.append((name, first + last, first + (retained, -screen["drops"]) + last))
        winners = [max(candidates, key=lambda c: c[i])[0] for i in (1, 2)]
        if winners != [f"{arm}_r{r}" for r in expected]:
            raise ValueError(f"Unexpected rankings for {arm}: {winners}")
        rankings[arm] = dict(zip(("original", "revised"), winners))
        for attempt in record["arms"][arm]["attempts"]:
            if attempt["attempt_id"] in winners:
                controllers[attempt["attempt_id"]] = attempt
    if len(controllers) != 14:
        raise ValueError("Expected 13 proposals and the parent")
    for name, controller in controllers.items():
        for kind in ("source", "state"):
            path = controller[kind + "_path"]
            if digest(path) != controller[kind + "_sha256"]:
                raise ValueError(f"Hash mismatch for {name}: {path}")
    print("Verified 28 hashes and all eight ranking pairs.")
    return rankings, controllers


def run(out):
    from lares.envs.eureka_pen_spin import cases, qualification, v5_llm
    from lares.envs.eureka_pen_spin.backend import EurekaExpertActor, EurekaPenSpinStream, HoldActor
    from lares.utils.cli import load_yaml

    rankings, controllers = audit()
    config = load_yaml("config/eureka_pen_spin.yaml")["eureka_pen_spin"]
    actors = {name: v5_llm.load_actor(c["source_path"], c["state_path"], name)
              for name, c in controllers.items()}
    actors.update(hold=HoldActor(), expert=EurekaExpertActor(**config["expert"]))
    seeds = (7100, 7101, 7102, 7103)
    manifests = {seed: cases.build_manifest(seed, 64, label="v6_confirmation") for seed in seeds}
    for root in (Path(config["manifest_dir"]), ROOT):
        for path in root.rglob("*.yaml"):
            if "manifest" in path.name or root == Path(config["manifest_dir"]):
                old = cases.load_frozen(str(path))
                cases.assert_disjoint([old, *manifests.values()])
    out.mkdir(parents=True, exist_ok=False)
    paths = cases.freeze_manifest_set([
        (cases.manifest_path("v6_confirmation", seed, str(out)), manifest, seed)
        for seed, manifest in manifests.items()
    ])
    protocol = {
        "base": "468d16814b4a2743b301472b61d79d0a980c8348",
        "script_sha256": digest(__file__), "record_sha256": digest(RECORD),
        "rankings": rankings, "controllers": controllers, "expert": config["expert"],
        "manifests": {seed: digest(path) for seed, path in paths.items()},
        "batch_size": 64, "episodes": 4096, "model_calls": 0,
        "primary": "Within each block, revised minus original TRACE minus NUMERIC drop rate",
        "success": cases.success_rule_text(), "competence": "goals >= 3 and length >= 300",
        "video_case": "first case of seed 7100",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))

    def factory(name, work):
        return EurekaPenSpinStream(work, name, gym_env=config["gym_env"], eureka_root=config["eureka_root"])

    for seed, manifest in manifests.items():
        for name, actor in actors.items():
            cell = f"s{seed}_{name}"
            print("Starting", cell)
            rows = qualification.run_cell(factory, actor, manifest, str(out), cell)
            if [r["task_hash"] for r in rows] != [c.task_hash for c in manifest.episodes]:
                raise ValueError(f"Placement mismatch: {cell}")
            print("Finished", cell, len(rows), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, help="Fresh output directory for V6 confirmation")
    args = parser.parse_args()
    if args.run:
        run(args.run)
    else:
        audit()

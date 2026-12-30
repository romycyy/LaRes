"""Verify the RAX RPC service against direct LaRes traces. No agent or model access."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from services.benchmarks import benchmark
from services.eureka_spin.backend import manifest_path
from services.simulator.io import RejectedBeforeAction, sha256

root = manifest_path(7200).parent
config = SimpleNamespace(root=root / "parity", benchmark="eureka_spin", task="eureka_spin",
                         observation_profile="state", external_perception=False, sim_gpu=os.environ["GPU_UUID"])
backend = benchmark(config.benchmark).backend(config)
assert {tool["name"] for tool in backend.tools()} == {"eureka_status", "eureka_observe", "eureka_step"}
for bad in ([], [[0] * 19], [[0] * 20] * 33, [[float("nan")] * 20]):
    try:
        backend.call("eureka_step", {"actions": bad})
    except RejectedBeforeAction:
        continue
    raise AssertionError("Accepted invalid actions")
results = {}
for name in ("hold", "expert"):
    cell = json.loads((root / f"direct_{name}.json").read_text())
    path = Path(os.environ["LARES_ROOT"]) / cell["trace_path"]
    assert sha256(path) == cell["trace_sha256"]
    with np.load(path) as direct:
        actions = direct["actions"].transpose(1, 0, 2).copy()
        # Exercise both clipping limits with equivalent raw targets.
        actions[actions == 1] = 1.25
        actions[actions == -1] = -1.25
        packet = backend._launch(manifest_path(7200), parity=True)
        try:
            assert np.array_equal(packet["state"], direct["obs"][:, 0])
            for i in range(0, len(actions), 32):
                packet = backend._request("step", actions=actions[i:i+32])
                assert packet["step_id"] == min(i + 32, len(actions))
                assert packet["done"] == (packet["step_id"] == len(actions))
        finally:
            backend.close()
        with np.load(backend.directory / "trace.npz") as actual:
            for key in ("actions", "obs", "goal", "length", "completed", "goal_dist", "spin_rate"):
                np.testing.assert_array_equal(actual[key], direct[key], err_msg=f"{name} {key}")
            results[name] = {"cases": 64, "steps": len(actions), "exact": True,
                             "clipped_targets": int((abs(actions) > 1).sum()),
                             "goals": int(actual["goal"].sum()), "trace_sha256": sha256(backend.directory / "trace.npz")}
            print(name, results[name], flush=True)
(root / "parity.json").write_text(json.dumps(results, indent=2))

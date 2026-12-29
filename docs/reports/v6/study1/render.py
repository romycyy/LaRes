"""From the LaRes root under IsaacGym Python, render the fixed first case in its full batch."""
import json
from pathlib import Path
import subprocess
import sys

root = Path("logs/eureka_pen_spin/v6_rank")
protocol = json.loads((root / "protocol.json").read_text())
actors = {"expert": "expert", "hold": "hold"}
for arm in ("b0_trace", "b0_numeric"):
    for name in protocol["rankings"][arm].values():
        record = protocol["controllers"][name]
        actors[name] = record["source_path"] + ":" + record["state_path"]
for name, actor in actors.items():
    subprocess.run([sys.executable, "scripts/eureka/record_gif.py", "--actor", actor,
                    "--manifest", str(root / "eureka_pen_spin_v6_confirmation_s7100.yaml"),
                    "--env-index", "0", "--out-dir", str(root / "videos" / name)], check=True)

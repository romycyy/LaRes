"""Trusted host side of the Eureka simulator. Only state and task progress cross MCP."""
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from services.mcp_contract import Contract
from services.simulator.io import simulator_request
from services.simulator.protocol import RPCClient
from . import benchmark as spec


def lares_root():
    return Path(os.environ.get("LARES_ROOT", Path.home() / "LaRes"))


def manifest_path(seed):
    root = lares_root() / "logs/eureka_pen_spin/v6_rax"
    return root / f"eureka_pen_spin_v6_rax_s{seed}.yaml"


class EurekaBackend:
    evaluates_from_record = True
    observation_profile = "state"

    def __init__(self, config):
        self.config = config
        self.contract = Contract.from_config(config, isolated=True)
        self.process = self.rpc = self.episode_id = None
        self.step_id = 0
        self.finished = False
        self.log_mark = 0
        self.packet = None
        self.root = Path(config.root) / "native"
        self.environment = {"benchmark": spec.TASK, "episode_step_limit": spec.HORIZON,
                            "native_step_limit": spec.HORIZON, "control_frequency_hz": spec.HZ}

    def tools(self):
        return self.contract.robot_definitions()

    validate = staticmethod(spec.validate)

    def start(self, *, formal, seed):
        if formal:
            raise ValueError("Formal evaluation uses the separate frozen 64-case batch runner")
        if seed not in self.config.exploration_seeds:
            raise ValueError("Outside the session's exploration layouts")
        self.root.mkdir(parents=True, exist_ok=True)
        # Reserve before launching. A failed reset still consumes its episode.
        (self.root / f"spent-{seed}").touch(exist_ok=False)
        return self._launch(manifest_path(seed)), []

    def _launch(self, manifest, *, parity=False):
        self.close()
        self.episode_id = uuid.uuid4().hex
        self.step_id = 0
        self.finished = False
        self.packet = None
        self.directory = self.root / self.episode_id
        self.directory.mkdir(parents=True)
        self.log_path = self.directory / "sim.log"
        self.log_mark = 0
        gym = Path.home() / "isaacgym_env/bin"
        rax = Path(__file__).resolve().parents[2]
        # EC2 can assign a new GPU UUID after a stop/start. Keep the saved trial
        # configuration intact and record the actual device used by each child.
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
        ).splitlines()
        gpu = self.config.sim_gpu
        if not any(device.startswith(gpu + ",") for device in devices):
            if len(devices) != 1 or not devices[0].endswith(", Tesla T4"):
                raise RuntimeError("Configured GPU is unavailable and no unique Tesla T4 was found")
            gpu = devices[0].split(",")[0]
        (self.directory / "device.json").write_text(json.dumps({"configured": self.config.sim_gpu, "actual": gpu}))
        env = {"HOME": str(Path.home()), "PATH": f"{gym}:/usr/local/bin:/usr/bin:/bin",
               "PYTHONPATH": f"{rax}:{lares_root()}", "CUDA_VISIBLE_DEVICES": gpu,
               "PYTHONUNBUFFERED": "1"}
        command = [str(gym / "python"), "-m", "services.eureka_spin.server", str(manifest),
                   self.episode_id, str(self.directory)]
        if parity:
            command.append("--parity")
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(command, cwd=rax, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            with self.log_path.open() as log:
                while time.monotonic() < deadline:
                    line = log.readline()
                    if '"event": "ready"' in line:
                        self.rpc = RPCClient("127.0.0.1", json.loads(line)["port"])
                        break
                    if self.process.poll() is not None:
                        raise RuntimeError(f"Simulator exited during startup. See {self.log_path}")
                    if not line:
                        time.sleep(0.05)
                else:
                    raise TimeoutError("Eureka simulator startup timed out")
            packet = self._request("observe")
            return {**packet, "reset": {"episode_id": self.episode_id, "step_id": 0},
                    "artifact_id": self.episode_id, "artifact_storage": "service_managed_not_agent_accessible"}
        except Exception:
            self.close()
            raise

    def _request(self, op, **args):
        result = simulator_request(self, op, episode_id=self.episode_id, step_id=self.step_id, **args)
        if result["episode_id"] != self.episode_id:
            raise RuntimeError("Episode identity mismatch")
        self.step_id = result["step_id"]
        self.packet = {**result, "task": spec.TASK, "instruction": spec.INSTRUCTION,
                       "environment_spec": self.environment}
        if "sustained" in result:
            self.packet.update(episode_ended=result["done"], task_complete=result["sustained"])
        return self.packet

    def call(self, name, arguments):
        self.contract.require_robot(name, arguments)
        self.validate(name, arguments)
        if name == "eureka_status":
            return {**spec.schema(), "episode_id": self.episode_id, "step_id": self.step_id,
                    "task": spec.TASK, "instruction": spec.INSTRUCTION, "active": self.rpc is not None,
                    "finished": self.finished or bool(self.packet and self.packet["done"])}, []
        if self.rpc is None:
            raise RuntimeError("Start an episode first")
        if name == "eureka_observe":
            return self._request("observe"), []
        return self._request("step", actions=arguments["actions"]), []

    def evaluate(self, agent_assessment=None, confidence=None):
        if self.packet is None:
            raise RuntimeError("No episode to evaluate")
        return {"status": "completed", "task_complete": self.packet["sustained"],
                "episode_id": self.episode_id, "step_id": self.step_id, "task": spec.TASK,
                "evaluation_kind": "binary_task_completion", "decided_at_unix_s": time.time()}

    def close(self):
        if self.rpc is not None:
            self.rpc.close()
            self.rpc = None
        if self.process is not None:
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        self.finished = True

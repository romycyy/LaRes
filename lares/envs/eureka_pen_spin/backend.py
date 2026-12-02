"""Eureka pen spinning as a pipeline stream: one fresh IsaacGym process per evaluation.

``evaluate_manifest`` hands a manifest to :meth:`EurekaPenSpinStream.evaluate_manifest_batch` when the env it is given
is one of these streams. The stream runs in the pipeline's own Python (no simulator import): it writes a request (the
policy's source and state, or the frozen expert's checkpoint; the manifest; whether to record traces), runs
``lares.envs.eureka_pen_spin.child`` under the box's IsaacGym Python, and turns the rows into an ordinary
:class:`~lares.eval.runner.ManifestResult`. The batch is the whole manifest, so a case's batch is the same every time
the same manifest is scored.

Episode semantics are ``cases.sustained``: ``success`` is sustained success, ``signed_goal_progress`` is the share of
the horizon's steps on which a goal was reached (the continuous term the pipeline ranks by), and the executed action
is the policy mean clamped to [-1, 1] (the env's normalised joint-target interface), not ``tanh(mean)``.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
from types import SimpleNamespace

import numpy as np

from lares.envs.eureka_pen_spin import cases
from lares.envs.eureka_pen_spin.expert import CHECKPOINT_SHA256

#: The box's IsaacGym interpreter directory (its ``bin`` must lead PATH: gymtorch builds with ``ninja`` on first use).
DEFAULT_GYM_ENV = "~/isaacgym_env"
DEFAULT_EUREKA_ROOT = "~/Eureka"
DEFAULT_CHECKPOINT = "~/Eureka/isaacgymenvs/isaacgymenvs/checkpoints/EurekaPenSpinning.pth"
CHILD_MODULE = "lares.envs.eureka_pen_spin.child"
CHILD_TIMEOUT_S = 1800
EXECUTION = "clamp(mean, -1, 1)"
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def gym_shell(gym_env: str, command: str, *, log: str | None = None, timeout: int = CHILD_TIMEOUT_S) -> None:
    """Run ``command`` from the project root in a bash whose PATH starts with the IsaacGym environment's ``bin``.

    With ``log`` the child's output goes to that file and a failure raises ``RuntimeError`` carrying its tail."""
    cmd = f"export PATH={gym_env}/bin:$PATH && cd {shlex.quote(_ROOT)} && {command}"
    if log is None:
        subprocess.run(["bash", "-c", cmd], check=True)
        return
    with open(log, "w", encoding="utf-8") as f:
        try:
            proc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"IsaacGym child timed out after {timeout} s; log {log}") from None
    if proc.returncode != 0:
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = f.read()[-3000:]
        raise RuntimeError(f"IsaacGym child failed (exit {proc.returncode}); log {log}:\n{tail}")


class EurekaExpertActor:
    """The frozen Eureka expert as a pipeline actor (it only runs inside a child process)."""

    action_mode = "deterministic"
    name = "eureka_expert"

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, checkpoint_sha256: str = CHECKPOINT_SHA256):
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = checkpoint_sha256

    def spec(self) -> dict:
        return {"kind": "eureka_expert", "checkpoint": self.checkpoint, "checkpoint_sha256": self.checkpoint_sha256}


class HoldActor:
    """Every joint held at its reset posture: a scored do-nothing reference."""

    action_mode = "deterministic"
    name = "hold_pose"

    def spec(self) -> dict:
        return {"kind": "hold"}


class ReplayActor:
    """Open-loop replay of a recorded ``(cases, T, 20)`` action array saved as ``actions`` in an ``.npz``: case ``i``
    of the manifest is sent row ``i``. A control arm, never a candidate."""

    action_mode = "deterministic"
    name = "replay"

    def __init__(self, actions_path: str, actions_sha256: str):
        self.actions_path = os.path.abspath(actions_path)
        self.actions_sha256 = actions_sha256

    def spec(self) -> dict:
        return {"kind": "replay", "actions_path": self.actions_path, "actions_sha256": self.actions_sha256}


class TakeoverActor:
    """``first`` until ``switch_step``, then ``second``, in one uninterrupted rollout (``expert.TakeoverController``).
    A symbolic ``first`` or ``second`` has its state written under ``state_dir``. An oracle diagnostic, never a
    candidate."""

    action_mode = "deterministic"
    name = "takeover"

    def __init__(self, first, second, switch_step: int, state_dir: str):
        self.first, self.second, self.switch_step = first, second, int(switch_step)
        self.state_dir = os.path.abspath(state_dir)

    def _part(self, actor, tag: str) -> dict:
        spec, state = actor_spec(actor)
        if state is not None:
            os.makedirs(self.state_dir, exist_ok=True)
            spec["state_path"] = os.path.join(self.state_dir, f"takeover_{tag}.state.pt")
            with open(spec["state_path"], "wb") as f:
                f.write(state)
        return spec

    def spec(self) -> dict:
        return {"kind": "takeover", "first": self._part(self.first, "first"),
                "second": self._part(self.second, "second"), "switch_step": self.switch_step}


def actor_spec(actor) -> tuple[dict, bytes | None]:
    """``(spec, state bytes)`` for a request: a symbolic policy by source and state, or a trusted actor's own spec."""
    if callable(getattr(actor, "spec", None)):
        return actor.spec(), None
    policy = getattr(actor, "policy", None)
    if policy is None:
        raise TypeError(f"{type(actor).__name__}: a pen-spin stream runs symbolic policies or the Eureka expert only")
    if not getattr(actor, "deterministic", True):
        raise ValueError("a pen-spin stream executes the deterministic action only")
    source = getattr(policy, "_generated_source", None)
    if not source:
        raise ValueError("the policy carries no _generated_source; it cannot be rebuilt in an IsaacGym process")
    import torch

    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in policy.state_dict().items()}, buf)
    return {"kind": "symbolic", "source": source, "obs_dim": int(policy.obs_dim), "action_dim": int(policy.action_dim),
            "fixed_action_scale": float(getattr(policy, "fixed_action_scale", 0.1)), "execution": EXECUTION}, buf.getvalue()


def _row_to_record(row: dict, task_id: str):
    from lares.eval.runner import EpisodeRecord

    return EpisodeRecord(
        case_id=row["case_id"], task_id=task_id, success=float(row["sustained"]), episode_return=float(row["return"]),
        length=int(row["length"]), terminal_obj_to_target=row["final_goal_dist"],
        initial_obj_to_target=row.get("initial_goal_dist"), near_object_rate=None, first_near_object_step=None,
        grasp_success_rate=None, action_saturation_rate=row.get("action_saturation_rate"),
        timed_out=bool(row["completed"]), signed_goal_progress=float(row["goal_progress"]),
        failure_label=row.get("failure_label"),
    )


class EurekaPenSpinStream:
    """One pipeline stream (development, probe, demonstration, ...) backed by fresh IsaacGym processes."""

    def __init__(self, work_dir: str, name: str, gym_env: str = DEFAULT_GYM_ENV, eureka_root: str = DEFAULT_EUREKA_ROOT,
                 device: str = "cuda:0", runner=None, expert: EurekaExpertActor | None = None):
        self.work_dir = os.path.abspath(work_dir)
        self.name = name
        self.gym_env = gym_env
        self.eureka_root = eureka_root
        self.device = device
        #: The demonstrator a plateau-repair run asks this stream for (:meth:`demonstrations`).
        self.expert = expert
        #: ``runner(request_path) -> None`` writes the response; the default starts the IsaacGym child. Tests inject one.
        self._runner = runner or self._run_child
        self.observation_space = SimpleNamespace(shape=(cases.OBS_DIM,), low=-np.inf, high=np.inf)
        self.action_space = SimpleNamespace(shape=(cases.NUM_ACTIONS,), low=-np.ones(cases.NUM_ACTIONS),
                                            high=np.ones(cases.NUM_ACTIONS))
        self.calls = 0
        self.episodes = 0

    # -- process -------------------------------------------------------------------------------------------------
    def _run_child(self, request_path: str) -> None:
        gym_shell(self.gym_env, f"python -u -m {CHILD_MODULE} {shlex.quote(request_path)}",
                  log=request_path.replace(".request.json", ".log"))

    def _call(self, actor, manifest, record: bool, mode: str = "evaluate", extra: dict | None = None) -> dict:
        cases.resolve_placements(manifest)  # refuses a manifest of another task before any process starts
        os.makedirs(self.work_dir, exist_ok=True)
        self.calls += 1
        stem = os.path.join(self.work_dir, f"{self.name}_{self.calls:04d}")
        spec, state = actor_spec(actor) if actor is not None else ({"kind": "none"}, None)
        if state is not None:
            with open(stem + ".state.pt", "wb") as f:
                f.write(state)
            spec["state_path"] = stem + ".state.pt"
        manifest_path = stem + ".manifest.yaml"
        manifest.save(manifest_path)
        request = {"mode": mode, "manifest_path": manifest_path, "manifest_id": manifest.manifest_id, "actor": spec,
                   "record": bool(record), "device": self.device, "eureka_root": self.eureka_root,
                   "response_path": stem + ".response.json", **(extra or {})}
        request_path = stem + ".request.json"
        with open(request_path, "w", encoding="utf-8") as f:
            json.dump(request, f, indent=1)
        self._runner(request_path)
        with open(request["response_path"], encoding="utf-8") as f:
            response = json.load(f)
        if mode in ("reset_obs", "query"):
            return response
        if [r["case_id"] for r in response["episodes"]] != [c.case_id for c in manifest.episodes]:
            raise ValueError(f"{request['response_path']}: rows do not follow the manifest's cases")
        self.episodes += len(response["episodes"])
        return response

    # -- pipeline interface --------------------------------------------------------------------------------------
    def evaluate_manifest_batch(self, actor, manifest, max_steps=None, schema=None):
        """The whole manifest in one fresh IsaacGym process; returns a ManifestResult (sustained success)."""
        from lares.eval.runner import ManifestResult

        response = self._call(actor, manifest, record=False)
        by_case = {c.case_id: c for c in manifest.episodes}
        result = ManifestResult(actor_name=getattr(actor, "name", type(actor).__name__),
                                manifest_id=manifest.manifest_id, action_mode="deterministic", schema_id=cases.TASK_ID)
        for row in response["episodes"]:
            result.episodes.append(_row_to_record(row, by_case[row["case_id"]].task_id))
        return result

    def collect_traces(self, actor, manifest) -> dict:
        """Rows plus per-step traces (observations and actions are ``(cases, T, dim)``; the rest ``(T, cases)``)."""
        response = self._call(actor, manifest, record=True)
        data = np.load(response["trace_path"])
        return {"episodes": response["episodes"], "trace_path": response["trace_path"],
                "trace_sha256": response.get("trace_sha256"), **{k: data[k] for k in data.files}}

    def reset_observations(self, manifest) -> np.ndarray:
        """Every case's first observation (its placement written and held for one step), ``(cases, 211)``."""
        response = self._call(None, manifest, record=False, mode="reset_obs")
        obs = np.asarray(response["observations"], dtype=np.float32)
        if obs.shape != (len(manifest), cases.OBS_DIM):
            raise ValueError(f"reset observations have shape {obs.shape}")
        return obs

    def query_actions(self, actor, obs: np.ndarray, manifest) -> np.ndarray:
        """The actor's raw (unclamped) output at each row of ``obs`` ``(N, 211)``, with no simulator and no episode."""
        os.makedirs(self.work_dir, exist_ok=True)
        qpath = os.path.join(self.work_dir, f"{self.name}_{self.calls + 1:04d}.query.npz")
        np.savez_compressed(qpath, obs=np.asarray(obs, dtype=np.float32))
        response = self._call(actor, manifest, record=False, mode="query", extra={"query_path": qpath})
        acts = np.load(response["actions_path"])["actions"]
        if acts.shape != (len(obs), cases.NUM_ACTIONS):
            raise ValueError(f"queried actions have shape {acts.shape}")
        return acts

    # -- plateau repair: the orchestrator asks the demonstration stream for these ----------------------------------
    def demonstrations(self, manifest, min_successes: int, trace_episodes: int) -> dict:
        """The expert alone on ``manifest``: the qualification gate and the episodes a repair request shows."""
        from lares.repair import eureka_traces

        if self.expert is None:
            raise ValueError(f"stream {self.name!r} has no expert; it cannot collect demonstrations")
        demos = eureka_traces.demonstrations_from_traces(manifest, self.collect_traces(self.expert, manifest))
        gate = eureka_traces.qualify(demos, min_successes)
        selected = eureka_traces.select_traces(demos, trace_episodes) if gate["qualified"] else []
        return {**gate, "manifest_id": manifest.manifest_id, "rule": eureka_traces.RULE,
                "case_ids": [e["case"] for e in demos["episodes"]], "traces_case_ids": [e["case"] for e in selected],
                "traces_sha256": eureka_traces.traces_sha256(selected) if selected else None,
                "demonstrations_sha256": eureka_traces.traces_sha256(demos["episodes"]),
                "trace_path": demos["trace_path"], "selected": selected,
                "all_episodes": [{k: v for k, v in e.items() if k != "rows"} for e in demos["episodes"]]}

    def repair_request(self, parent_source: str, demos: dict, parameters: dict | None = None) -> tuple[str, dict]:
        """The trace-repair request for ``parent_source`` and its packet metadata."""
        from lares.repair import eureka_traces

        return eureka_traces.repair_request(parent_source, demos["successes"], demos["episodes"], demos["selected"],
                                            eureka_traces.UNIFORM, parameters=parameters)

    def reset(self, case=None):
        raise RuntimeError("a pen-spin stream scores whole manifests; it has no single-episode reset")

    def close(self):
        pass


__all__ = ["CHILD_MODULE", "DEFAULT_CHECKPOINT", "DEFAULT_EUREKA_ROOT", "DEFAULT_GYM_ENV", "EXECUTION",
           "EurekaExpertActor", "EurekaPenSpinStream", "HoldActor", "ReplayActor", "TakeoverActor", "actor_spec",
           "gym_shell"]

"""RAX on Eureka, state-observation adaptation. No simulator imports in the host."""
import math
from pathlib import Path

from .layout import ACTUATED_NAMES, DOF_NAMES, OBS_LAYOUT
from services.simulator.io import reject_unless

TASK = "eureka_spin"
MAX_ROWS = 32
HORIZON = 598
HZ = 60
INSTRUCTION = ("Spin the pen end over end without dropping it. Reach at least 60 goals in the last "
               "120 steps and retain the pen to step 598. Each goal advances the target by 10 degrees.")


def schema():
    fields = []
    offset = 0
    for name, size, description in OBS_LAYOUT:
        fields.append({"name": name, "start": offset, "stop": offset + size, "description": description})
        offset += size
    return {"state_layout": fields, "joint_order": DOF_NAMES, "action_layout": ACTUATED_NAMES,
            "control_frequency_hz": HZ, "native_step_limit": HORIZON, "max_action_rows": MAX_ROWS}


def tool_definitions():
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    row = {"type": "array", "items": {"type": "number"}, "minItems": 20, "maxItems": 20}
    return [
        {"name": "eureka_status", "description": "Episode status, task and state and action layouts.",
         "inputSchema": empty},
        {"name": "eureka_observe", "description": "Current 211-dimensional state without advancing time.",
         "inputSchema": empty},
        {"name": "eureka_step", "description": "Apply 1–32 absolute target rows at 60 Hz. Values clip to [-1, 1]. "
         "Stops at drop or timeout. Returns the final state and goal count.",
         "inputSchema": {"type": "object", "required": ["actions"], "additionalProperties": False,
                         "properties": {"actions": {"type": "array", "minItems": 1, "maxItems": MAX_ROWS,
                                                    "items": row}}}},
    ]


def validate(name, arguments):
    reject_unless(isinstance(arguments, dict), "Expected an argument object")
    if name in ("eureka_status", "eureka_observe"):
        reject_unless(not arguments, "This tool takes no arguments")
        return
    reject_unless(name == "eureka_step" and set(arguments) == {"actions"}, "Expected actions only")
    rows = arguments["actions"]
    reject_unless(isinstance(rows, list) and 1 <= len(rows) <= MAX_ROWS, "Expected 1–32 rows")
    for row in rows:
        reject_unless(isinstance(row, list) and len(row) == 20, "Expected 20 targets per row")
        reject_unless(all(type(v) in (int, float) and abs(v) <= 1e30 and math.isfinite(v) for v in row),
                      "Targets must be finite numbers")


def backend(config):
    from .backend import EurekaBackend
    return EurekaBackend(config)


def task_names():
    return (TASK,)


def task_timeouts(task):
    if task != TASK:
        raise ValueError(task)
    return {"native_step_limit": HORIZON, "episode_seconds": None, "startup_seconds": 180}


def validate_settings(values):
    if values["formal_seed"] != 0 or values["formal_episodes"] != 256:
        raise ValueError("Use the complete 256-case formal set")


def validate_config(config):
    task_timeouts(config.task)
    validate_settings(vars(config))
    if (config.expert_demonstrations or config.demonstration_context != "none" or config.external_perception
            or config.agent_formal or config.formal_workers != 1 or config.observation_profile != "state"
            or config.exploration_envs != 1 or config.subagents or config.adaptation_source):
        raise ValueError("Requires one state-only agent and sequential code evaluation")
    if tuple(config.exploration_seeds) not in [tuple(range(s, s + 32)) for s in (7300, 7332, 7364)]:
        raise ValueError("Use one reserved 32-episode session")


def validate_layouts(config):
    validate_config(config)
    from .backend import manifest_path
    for seed in config.exploration_seeds:
        if not manifest_path(seed).is_file():
            raise FileNotFoundError(seed)


def exploration_seeds(task, collection, start, episodes, **_):
    if start not in (7300, 7332, 7364) or episodes != 32:
        raise ValueError("Use a reserved session")
    return tuple(range(start, start + episodes))


def task_context(config, demonstration, *, live_formal):
    import json
    return f"# Pen spinning\n\n{INSTRUCTION}\n\nUse normalized absolute targets. State slices are zero-based with exclusive stops.\n\n" + json.dumps(schema(), indent=2)


def refresh_workspace(config, workspace):
    (Path(workspace) / "TASK.md").write_text(task_context(config, None, live_formal=False))


def reference_mounts(config):
    return []


def fetch_demonstration(demos_root, task, kind):
    if kind != "none":
        raise ValueError("Demonstrations are disabled")


def provision_demonstration(config, target, demos_root):
    return {"kind": "none", "image_count": 0, "root": "runtime/demonstrations", "manifest_path": None}


def episode_reviewer(root):
    return None


def review_analysis():
    return None


def unscoped_call(name, arguments):
    raise ValueError(name)

"""R-150 (direction V4, T2 pilot): can a cold, hand-authored symbolic gait keep the pen and rotate it?

``scripts/run_eureka_pen_spin.py --study v4_t2_symbolic_bootstrap``. No LLM call, no fitting, no expert label.

The library below is four ``GeneratedPolicy`` sources written by the implementer from the task's joint anatomy and
reset posture. They are **not expert-naive**: the author had seen the Eureka expert's videos and statistics. They use no
expert action, no archived controller and no generation call. A symbolic policy is stateless, so a gait that must keep
moving gets its rhythm from what it observes: the pen's own orientation, or the joints' positions (a ring of inverting
stages). The sources, their declared initial parameter values and the selection rule are hashed into the config's
``frozen`` block before the screen manifest runs; the study refuses to run if a hash differs.

Protocol: screen the four gaits and the reset-grasp hold on the 32-case screen manifest (one fresh process each);
select by the frozen rule; confirm the selected gait against the hold on two 64-case manifests. The registered metric
is the **net rotation of the pen about the task's spin axis, in radians** (the angular-velocity integral over in-play
steps; every case counts, drops included), paired by case against the hold. Parent eligibility for trace repair:
retention through step 120 of at least 0.50 on confirmation and positive mean net rotation.
"""

from __future__ import annotations

import json
import os

import numpy as np

from lares.envs.eureka_pen_spin import cases, layout, qualification
from lares.eval.stats import t_summary
from lares.utils.hashing import sha256_text

STUDY = "v4_t2_symbolic_bootstrap"
RETENTION_STEP = 120
RETENTION_FLOOR = 0.50
SELECTION_RULE = ("among gaits whose retention through step 120 on the screen manifest is at least 0.50, the largest "
                  "mean net rotation about the spin axis; ties by lower drop count, then library order; if no gait "
                  "meets the retention floor, the highest-retention gait (ties by library order) and the gate is "
                  "reported as failed at the screen")

#: The action whose joint targets are the open zero pose (every joint at 0 rad); the reset posture is close to it.
_idx = list(layout.ACTUATED_INDICES)
_lo, _hi = np.asarray(layout.DOF_LOWER)[_idx], np.asarray(layout.DOF_UPPER)[_idx]
ZERO_ACTION = [round(float(v), 4) for v in np.clip(2.0 * (0.0 - _lo) / (_hi - _lo) - 1.0, -1.0, 1.0)]
#: Upper limits (rad) of the knuckle-flexion joints the ring gait normalises by: FFJ2, MFJ2, RFJ2, LFJ2, THJ1.
_names = list(layout.DOF_NAMES)
_FLEX_HI = [round(float(layout.DOF_UPPER[_names.index(n)]), 4) for n in ("FFJ2", "MFJ2", "RFJ2", "LFJ2", "THJ1")]

# Shared text. Action indices: WRJ1 0, WRJ0 1, FFJ3 2, FFJ2 3, FFJ1 4, MFJ3 5, MFJ2 6, MFJ1 7, RFJ3 8, RFJ2 9, RFJ1 10,
# LFJ4 11, LFJ3 12, LFJ2 13, LFJ1 14, THJ4 15, THJ3 16, THJ2 17, THJ1 18, THJ0 19. hand_dof_pos indices: WRJ1 0, WRJ0 1,
# FFJ3 2, FFJ2 3, FFJ1 4, FFJ0 5, MFJ3 6, MFJ2 7, MFJ1 8, MFJ0 9, RFJ3 10, RFJ2 11, RFJ1 12, RFJ0 13, LFJ4 14, LFJ3 15,
# LFJ2 16, LFJ1 17, LFJ0 18, THJ4 19, THJ3 20, THJ2 21, THJ1 22, THJ0 23.
_HELPERS = '''
    ZERO = __ZERO__

    def _frame(self, q):
        """Local y and z axes of an (x, y, z, w) quaternion, in the world frame."""
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        ly = torch.stack([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)], dim=1)
        lz = torch.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], dim=1)
        return ly, lz

    def _pen(self, obs):
        """cos and sin of twice the angle, in the plane the goal turns in, of the pen's long axis and of the goal's
        (doubled because the pen has no head), and the pen's offset from the goal position. The plane's normal is
        the goal's local y, which is fixed in the world; its basis is built from the world's vertical."""
        u, gz = self._frame(self.obs_field(obs, "goal_rot"))
        _, a = self._frame(self.obs_field(obs, "obj_rot"))
        e1 = torch.stack([-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])], dim=1)
        e1 = e1 / (e1.norm(dim=-1, keepdim=True) + 1e-6)
        e2 = torch.cross(u, e1, dim=1)
        out = []
        for v in (a, gz):
            c = (v * e1).sum(dim=1)
            s = (v * e2).sum(dim=1)
            r2 = c * c + s * s + 1e-6
            out.append((c * c - s * s) / r2)
            out.append(2.0 * c * s / r2)
        offset = self.obs_field(obs, "obj_pos") - self.obs_field(obs, "goal_pos")
        return out[0], out[1], out[2], out[3], offset

    def _base(self, obs):
        return torch.tensor(self.ZERO, dtype=obs.dtype, device=obs.device).repeat(obs.shape[0], 1)
'''

_PHASE_WAVE = '''
class GeneratedPolicy(SymbolicPolicy):
    """A flexion wave across the four fingers, timed by the pen's own orientation: each finger curls when the pen's
    in-plane angle (doubled) passes its slot, the thumb moves against them, and the wrist leans to keep the pen over
    the palm."""
__HELPERS__
    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.curl = nn.Parameter(torch.tensor(-0.55))
        self.amp = nn.Parameter(torch.tensor(0.45))
        self.thumb_amp = nn.Parameter(torch.tensor(0.5))
        self.lead = nn.Parameter(torch.tensor(0.8))
        self.centre = nn.Parameter(torch.tensor(4.0))
        self.hold = nn.Parameter(torch.tensor(0.15))

    def get_param_ranges(self):
        return {"curl": (-1.0, 0.5), "amp": (0.0, 1.0), "thumb_amp": (0.0, 1.0), "lead": (-3.14, 3.14),
                "centre": (0.0, 12.0), "hold": (0.0, 1.0)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        cl, sl = torch.cos(self.lead), torch.sin(self.lead)
        c = c2 * cl - s2 * sl
        s = s2 * cl + c2 * sl
        hand = self.obs_field(obs, "hand_dof_pos")
        mean = self._base(obs)
        cols = []
        for k in range(20):
            cols.append(mean[:, k])
        slot_cos = [1.0, 0.0, -1.0, 0.0]
        slot_sin = [0.0, 1.0, 0.0, -1.0]
        knuckle = [3, 6, 9, 13]
        joint = [3, 7, 11, 16]
        for k in range(4):
            wave = c * slot_cos[k] + s * slot_sin[k]
            flex = self.curl + self.amp * wave - self.hold * hand[:, joint[k]]
            cols[knuckle[k]] = flex
            cols[knuckle[k] + 1] = flex - 0.2
        cols[18] = -self.thumb_amp * c
        cols[16] = cols[16] + self.thumb_amp * s
        cols[1] = cols[1] + self.centre * offset[:, 1]
        cols[0] = cols[0] + self.centre * offset[:, 0]
        mean = torch.stack(cols, dim=1)
        return mean, self.fixed_std(mean)
'''

_RING = '''
class GeneratedPolicy(SymbolicPolicy):
    """A ring of five inverting stages (first, middle, ring, little finger, thumb): each digit curls while the digit
    before it in the ring is open and opens while it is curled, so a flexion wave travels round the hand with no
    clock. The pen's orientation shifts the thumb's switching point; the wrist leans to keep the pen over the palm."""
__HELPERS__
    FLEX_HI = __FLEX_HI__

    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.curl = nn.Parameter(torch.tensor(-0.5))
        self.amp = nn.Parameter(torch.tensor(0.5))
        self.gain = nn.Parameter(torch.tensor(8.0))
        self.mid = nn.Parameter(torch.tensor(0.25))
        self.orient = nn.Parameter(torch.tensor(0.1))
        self.centre = nn.Parameter(torch.tensor(4.0))

    def get_param_ranges(self):
        return {"curl": (-1.0, 0.5), "amp": (0.0, 1.0), "gain": (1.0, 20.0), "mid": (0.05, 0.6),
                "orient": (-0.3, 0.3), "centre": (0.0, 12.0)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        hand = self.obs_field(obs, "hand_dof_pos")
        joint = [3, 7, 11, 16, 22]
        u = [hand[:, joint[k]] / self.FLEX_HI[k] for k in range(5)]
        mean = self._base(obs)
        cols = []
        for k in range(20):
            cols.append(mean[:, k])
        knuckle = [3, 6, 9, 13]
        for k in range(4):
            before = u[(k - 1) % 5]
            flex = self.curl + self.amp * torch.tanh(self.gain * (self.mid - before))
            cols[knuckle[k]] = flex
            cols[knuckle[k] + 1] = flex - 0.2
        cols[18] = self.amp * torch.tanh(self.gain * (self.mid + self.orient * s2 - u[3]))
        cols[16] = cols[16] + self.orient * 3.0 * c2
        cols[1] = cols[1] + self.centre * offset[:, 1]
        cols[0] = cols[0] + self.centre * offset[:, 0]
        mean = torch.stack(cols, dim=1)
        return mean, self.fixed_std(mean)
'''

_SWIRL = '''
class GeneratedPolicy(SymbolicPolicy):
    """The fingers form a shallow cup and the wrist tilts in a direction that leads the pen's orientation, so the
    pen is always lying across a slope that turns with it. The cup deepens when the pen drifts off the palm."""
__HELPERS__
    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.cup = nn.Parameter(torch.tensor(-0.6))
        self.tilt = nn.Parameter(torch.tensor(0.5))
        self.lead = nn.Parameter(torch.tensor(1.2))
        self.centre = nn.Parameter(torch.tensor(5.0))
        self.damp = nn.Parameter(torch.tensor(0.5))
        self.thumb = nn.Parameter(torch.tensor(0.3))

    def get_param_ranges(self):
        return {"cup": (-1.0, 0.3), "tilt": (0.0, 1.0), "lead": (-3.14, 3.14), "centre": (0.0, 12.0),
                "damp": (0.0, 2.0), "thumb": (-1.0, 1.0)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        cl, sl = torch.cos(self.lead), torch.sin(self.lead)
        c = c2 * cl - s2 * sl
        s = s2 * cl + c2 * sl
        hand = self.obs_field(obs, "hand_dof_pos")
        mean = self._base(obs)
        cols = []
        for k in range(20):
            cols.append(mean[:, k])
        drift = torch.sqrt(offset[:, 0] * offset[:, 0] + offset[:, 1] * offset[:, 1] + 1e-8)
        flex = self.cup + self.centre * drift
        for k in [3, 6, 9, 13]:
            cols[k] = flex
            cols[k + 1] = flex - 0.2
        cols[0] = cols[0] + self.tilt * c - self.damp * hand[:, 0]
        cols[1] = cols[1] + self.tilt * s - self.damp * hand[:, 1]
        cols[18] = self.thumb + self.centre * offset[:, 0]
        mean = torch.stack(cols, dim=1)
        return mean, self.fixed_std(mean)
'''

_CHASER = '''
class GeneratedPolicy(SymbolicPolicy):
    """Push the pen toward the goal orientation: the signed in-plane angle between the pen and the goal (doubled,
    because the pen has no head) curls the first two fingers and opens the last two, or the reverse, with the thumb
    sweeping against them. Each time the pen arrives the goal steps on and the push starts again."""
__HELPERS__
    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.curl = nn.Parameter(torch.tensor(-0.5))
        self.push = nn.Parameter(torch.tensor(0.8))
        self.sweep = nn.Parameter(torch.tensor(0.6))
        self.centre = nn.Parameter(torch.tensor(4.0))
        self.hold = nn.Parameter(torch.tensor(0.15))
        self.bias = nn.Parameter(torch.tensor(0.2))

    def get_param_ranges(self):
        return {"curl": (-1.0, 0.5), "push": (0.0, 2.0), "sweep": (-1.5, 1.5), "centre": (0.0, 12.0),
                "hold": (0.0, 1.0), "bias": (-0.5, 0.5)}

    def forward(self, obs):
        c2, s2, gc2, gs2, offset = self._pen(obs)
        err = gs2 * c2 - gc2 * s2 + self.bias
        hand = self.obs_field(obs, "hand_dof_pos")
        mean = self._base(obs)
        cols = []
        for k in range(20):
            cols.append(mean[:, k])
        knuckle = [3, 6, 9, 13]
        joint = [3, 7, 11, 16]
        side = [1.0, 1.0, -1.0, -1.0]
        for k in range(4):
            flex = self.curl + side[k] * self.push * err - self.hold * hand[:, joint[k]]
            cols[knuckle[k]] = flex
            cols[knuckle[k] + 1] = flex - 0.2
        cols[15] = cols[15] + self.sweep * err
        cols[18] = -self.sweep * err
        cols[1] = cols[1] + self.centre * offset[:, 1]
        cols[0] = cols[0] + self.centre * offset[:, 0]
        mean = torch.stack(cols, dim=1)
        return mean, self.fixed_std(mean)
'''


def _source(template: str) -> str:
    helpers = _HELPERS.replace("__ZERO__", repr(ZERO_ACTION))
    return template.replace("__HELPERS__", helpers).replace("__FLEX_HI__", repr(_FLEX_HI)).strip() + "\n"


#: The hand-authored library, in library order (the selection rule's last tie-break).
LIBRARY = {
    "phase_wave": _source(_PHASE_WAVE),
    "ring_oscillator": _source(_RING),
    "wrist_swirl": _source(_SWIRL),
    "goal_chaser": _source(_CHASER),
}


def library_hashes() -> dict:
    """What the config's ``frozen`` block must equal: each source's hash and the selection rule's."""
    return {"sources": {name: sha256_text(src) for name, src in LIBRARY.items()},
            "selection_rule_sha256": sha256_text(SELECTION_RULE), "retention_step": RETENTION_STEP,
            "retention_floor": RETENTION_FLOOR}


def require_frozen(block: dict) -> dict:
    live = library_hashes()
    if block.get("frozen") != live:
        raise SystemExit("v4_t2_symbolic_bootstrap: the config's frozen block does not match the library "
                         f"(sources, selection rule or thresholds changed); live hashes:\n{json.dumps(live, indent=1)}")
    return live


def build_actor(name: str):
    """A gait at its declared initial parameter values, as a pipeline actor."""
    from lares.envs.eureka_pen_spin import child
    from lares.eval.runner import PolicyActor

    from lares.core.obs_schema import active_schema, get_obs_schema
    from lares.core.policy_generation import GENERATED_IMPORTS

    src = LIBRARY[name]
    ns = {}
    exec(GENERATED_IMPORTS + src, ns)
    with active_schema(get_obs_schema(cases.TASK_ID)):
        state = ns["GeneratedPolicy"](cases.OBS_DIM, cases.NUM_ACTIONS).state_dict()   # the declared initial values
    policy = child.build_policy(src, state, 0.1, cases.OBS_DIM, cases.NUM_ACTIONS, cases.TASK_ID)
    return PolicyActor(policy, deterministic=True, name=name)


# ---------------------------------------------------------------------------
#  Measures and the frozen selection rule
# ---------------------------------------------------------------------------


def net_rotation(rows: list) -> np.ndarray:
    """Per case: net rotation about the spin axis over its in-play steps, in radians (0 for a zero-length episode)."""
    return np.array([2.0 * np.pi * float(r["about_spin_axis_turns"] or 0.0) for r in rows])


def cell_summary(rows: list) -> dict:
    n = len(rows)
    rot = net_rotation(rows)
    return {"cases": n, "retention_through_step_120": float(np.mean([r["length"] >= RETENTION_STEP for r in rows])),
            "drops": int(sum(not r["completed"] for r in rows)), "timeouts": int(sum(r["completed"] for r in rows)),
            "sustained": int(sum(r["sustained"] for r in rows)),
            "net_rotation_rad_mean": float(rot.mean()), "net_rotation_rad_median": float(np.median(rot)),
            "goals_mean": float(np.mean([r["goals"] for r in rows])),
            "goal_progress_mean": float(np.mean([r["goal_progress"] for r in rows])),
            "unsigned_transverse_turns_mean": float(np.mean([r["transverse_turns"] or 0.0 for r in rows])),
            "action_saturation_mean": float(np.mean([r.get("action_saturation_rate") or 0.0 for r in rows]))}


def select(screen: dict) -> dict:
    """Apply the frozen rule to ``{gait: cell_summary}`` (library order)."""
    names = [n for n in LIBRARY if n in screen]
    eligible = [n for n in names if screen[n]["retention_through_step_120"] >= RETENTION_FLOOR]
    if eligible:
        best = max(eligible, key=lambda n: (screen[n]["net_rotation_rad_mean"], -screen[n]["drops"], -names.index(n)))
        return {"selected": best, "screen_gate": "passed", "eligible": eligible}
    best = max(names, key=lambda n: (screen[n]["retention_through_step_120"], -names.index(n)))
    return {"selected": best, "screen_gate": "failed", "eligible": []}


def paired_rotation(gait_cells: dict, hold_cells: dict) -> dict:
    """Selected gait minus hold, net rotation in radians, paired by case over every confirmation manifest."""
    diffs, per = [], {}
    for name, rows in gait_cells.items():
        other = hold_cells[name]
        if [r["case_id"] for r in rows] != [r["case_id"] for r in other]:
            raise ValueError(f"{name}: the two arms do not cover the same cases in the same order")
        d = net_rotation(rows) - net_rotation(other)
        per[name] = float(d.mean())
        diffs += d.tolist()
    s = t_summary(diffs)
    return {"cases": len(diffs), "object_displacement": s["mean"], "ci95": [s["low"], s["high"]],
            "p_value": s["p_value"], "by_manifest": per,
            "unit": "radians of net rotation about the spin axis (angular-velocity integral, in-play steps)"}


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------


def manifests(block: dict, manifest_dir: str) -> dict:
    specs = [("screen", int(block["screen_seed"]), int(block["screen_cases"]), "v4_t2_screen")]
    specs += [(f"confirmation_s{int(s)}", int(s), int(block["confirmation_cases"]), "v4_t2_confirmation")
              for s in block["confirmation_seeds"]]
    specs += [("video", int(block["video_seed"]), int(block["confirmation_cases"]), "v4_t2_video")]
    built = [(cases.manifest_path(label, seed, manifest_dir), cases.build_manifest(seed, n, label=label), role)
             for role, seed, n, label in specs]
    paths = cases.freeze_manifest_set(built)
    return {role: (paths[role], m) for _, m, role in built}


def run(block: dict, manifest_dir: str, stream_factory, expert, hold) -> dict:
    frozen_hashes = require_frozen(block)
    out_dir = block["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    frozen = manifests(block, manifest_dir)
    screen_m = frozen["screen"][1]

    screen_rows = {name: qualification.run_cell(stream_factory, build_actor(name), screen_m, out_dir, f"screen_{name}")
                   for name in LIBRARY}
    hold_screen = qualification.run_cell(stream_factory, hold, screen_m, out_dir, "screen_hold")
    screen = {name: cell_summary(rows) for name, rows in screen_rows.items()}
    choice = select(screen)
    selection_path = os.path.join(out_dir, "selection.json")
    record = {"rule": SELECTION_RULE, **choice, "screen": screen, "hold": cell_summary(hold_screen)}
    if os.path.isfile(selection_path):
        with open(selection_path, encoding="utf-8") as f:
            if json.load(f)["selected"] != choice["selected"]:
                raise SystemExit(f"{selection_path} records a different selection")
    else:
        with open(selection_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
    name = choice["selected"]
    with open(os.path.join(out_dir, f"selected_{name}.py"), "w", encoding="utf-8") as f:
        f.write(LIBRARY[name])

    gait_cells, hold_cells = {}, {}
    for role, (_, m) in frozen.items():
        if not role.startswith("confirmation"):
            continue
        gait_cells[role] = qualification.run_cell(stream_factory, build_actor(name), m, out_dir, f"{role}_{name}")
        hold_cells[role] = qualification.run_cell(stream_factory, hold, m, out_dir, f"{role}_hold")
    contrast = paired_rotation(gait_cells, hold_cells)
    confirmed = cell_summary([r for rows in gait_cells.values() for r in rows])
    hold_confirmed = cell_summary([r for rows in hold_cells.values() for r in rows])
    eligible = bool(confirmed["retention_through_step_120"] >= RETENTION_FLOOR and confirmed["net_rotation_rad_mean"] > 0)
    summary = {
        "study": STUDY, "frozen": frozen_hashes, "selection": record,
        "manifests": {role: {"path": path, "id": m.manifest_id} for role, (path, m) in frozen.items()},
        "selected": name, "selected_source_sha256": frozen_hashes["sources"][name],
        "confirmation": {"gait": confirmed, "hold": hold_confirmed, "contrast": contrast},
        "parent_eligible": eligible,
        "episodes_run": 5 * len(screen_m) + 2 * contrast["cases"],
        "qualified": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

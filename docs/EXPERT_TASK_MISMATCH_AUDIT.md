# Audit: the pen-spin expert and task mismatch (2026-12-02)

> **Follow-up, 2026-12-02 (same day).** The user rejected the axial-rolling benchmark and asked for the Eureka task
> and expert to replace it. That is done: `lares/envs/eureka_pen_spin/` runs Eureka's task unchanged in IsaacGym behind
> the pipeline's manifest contract, the expert is qualified under a frozen episode rule
> (`logs/eureka_pen_spin/expert_qualification/summary.json`), and the Isaac Lab stack is under `deprecated/`. Paths in
> this document that start with `lares/envs/isaac_pen_spin`, `scripts/isaac` or `config/pen_spin` are now under
> `deprecated/`. The retests proposed below (E0 to E4) have **not** been run; E0's success rule now exists
> (`cases.sustained`) and E2's pipeline path is built and mock-tested. See `docs/PIPELINE_STATE.md` §6.1.

Question asked: the PPO expert does not produce the intended pen spinning. Which earlier conclusions still hold,
which are specific to the old setup, and which rejected ideas deserve a retest with Eureka's pretrained expert?
Constraints: preserve the original results, verify the new expert visually first, train no new expert.

Nothing in `research/`, `config/pen_spin/`, `logs/pen_spin/r*`, the decision blocks or the handoff's decision log was
changed. This document adds a reading of them. New artifacts: `scripts/eureka/expert_check.py`,
`lares/envs/eureka_pen_spin/spin_geometry.py` (+ `tests/test_spin_geometry.py`), and `logs/pen_spin/eureka_expert/`
(gitignored; the other session's GIFs are in `gif/`).

## 1. Bottom line

1. **The PPO expert works. Its objective is the problem.** Our vendored Isaac Lab env (`shadow_hand_spin_env.py`)
   scores `spin_rate = omega . pen_axis`, roll about the pen's own long axis, and rewards keeping that axis aligned with
   world x. The R-040 expert does exactly that: 2.7 turns/s of axial roll, with the long axis barely moving (14% of
   its rotation is end-over-end). Training another expert on this env would reproduce a roller.
2. **This was known from day one and never revisited.** The 2026-10-27 direction listed it as a gap to turn into a
   question ("roll about the pen's own long axis (not end-over-end twirl)"). R-038, R-039 and R-040 each recorded it
   ("the task as defined, not a twirl"). Every later direction said "preserve the benchmark". So D-034 to D-101 are
   results about **axial pen rolling**, and the handoff already calls the task that.
3. **Eureka's expert does spin end over end, with a caveat** (section 3). It tracks a goal that turns 10 degrees per
   reach about the pen's transverse axis. It mostly turns the pen forward with the goal, and about every 0.6 s it tips
   the pen up through the spin axis and over. The reward's half-turn symmetry treats that flip as no motion. Goal
   credit (10.9 turns per 10 s) therefore overstates net rotation about the spin axis (at most about 3 turns). **The
   user has to judge from the videos whether this is the intended behaviour.** That is the gate for everything in
   section 5.
4. **Most conclusions stand as stated, about rolling.** Two pen-spin refutations were confounded by the teacher and
   are worth a retest: trace repair (D-038) and the closure of expert-label evidence (D-043). Three more depend on
   those and follow only if they reopen (D-039, D-045, D-047). The cross-domain claim that "the LLM earns its place at
   a plateau when it can see successful expert traces" was counted as failing on pen spin. It should now read
   **untested on pen spinning**.

## 2. What the old setup measured

Integrated from recorded angular velocity (`spin_geometry.spin_summary`, the same code for both simulators), median
per episode, in-play steps only:

| Controller | Source | Sustained (axial rule) | End-over-end travel | Axial roll | Transverse share |
|---|---|---|---|---|---|
| R-040 PPO expert (D-036), Stage 3 | `logs/pen_spin/r040_ppo_expert/stage3_ppo_expert.npz`, 30 | 1.00 | 0.44 turns/s | 2.68 turns/s | 0.14 |
| R-039 scripted feedback gait | `r039_scripted_expert/stage3_feedback_gait.npz`, 40 | 0.30 | 0.56 | 2.00 | 0.18 |
| D-058/D-059 fixed-stroke incumbent | `r081_stroke_feedback/constant_gain_fresh.npz`, 80 | 0.44 | 0.20 | 0.55 | 0.25 |
| R-121 JOINT, nominal resets | `r142_capture_orientation/report/rendered/s5378/joint@nominal_cell.npz`, 128 | 0.78 | 0.21 | 0.71 | 0.20 |
| R-142 ORIENT block 0, nominal | `.../cap_b0_orient@nominal_cell.npz`, 128 | 0.77 | 0.19 | 1.23 | 0.14 |
| **Eureka expert (its own task)** | `logs/pen_spin/eureka_expert/check_s1_render`, 243 timed-out | n/a | **2.07** | 0.35 | **0.55** |

The end-over-end "travel" of the Isaac Lab controllers is wobble, not a sweep: an archived GIF of the PPO expert
(`logs/pen_spin/gifs/ppo_expert/ppo_expert_r081_block-0040.gif`) shows the pen lying in the cupped palm, rolling in
place. No archived controller spins the pen end over end.

## 3. Eureka's expert, verified in its own simulator (no training)

**Setup** (installed on the box on 2026-12-02 before this audit): `~/Eureka` (commit 9eee428),
`EurekaPenSpinning.pth` (sha256 `d90b6ac8...ba262`), Isaac Gym Preview 4, `~/isaacgym_env` (Python 3.8, torch 2.1.2,
rl_games 1.6.1). The checkpoint cannot run in our Isaac Lab env. It differs in:

- simulator and hand asset;
- observation: 211-d, including DOF forces and fingertip force sensors;
- pen: 20 cm long, 8 mm radius;
- episode: 600 steps at 60 Hz;
- task: goal-conditioned.

So every retest below runs in Eureka's task, not ours.

**Task.** `reset_target_pose` turns the goal 10 degrees about its local y axis, which is fixed in the world during an
episode and close to vertical (|u_z| 0.98). A goal counts as reached within 0.2 rad. The pen's long axis is local z,
so the target is end-over-end rotation in a near-horizontal plane. Two oddities:

- The goal quaternion has norm 1.281 because Eureka's initial goal is unnormalised. This makes the env's `rot_dist`
  stricter than the true angle, not looser.
- `rot_dist` takes the minimum over a half-turn flip about the spin axis, so a pen flipped by 180 degrees still
  matches the goal.

**Numbers** (`eureka_expert_check.py`, deterministic actor, 256 envs, one episode each, seeds 1 and 2):

| | seed 1 | seed 2 |
|---|---|---|
| fell before time-out | 13/256 | 22/256 |
| goals reached, median (x10 degrees) | 392 (10.9 turns) | 392 |
| net rotation about the spin axis, median (integral of omega.u) | 3.10 turns | 3.13 turns |
| end-over-end travel of the long axis, median | 20.7 turns | 20.7 turns |
| direction reversals about the spin axis, median | 32 | 32 |
| executed action components at +/-1 | 53.7% | 53.7% |

Seed 1 run with and without rendering gave identical episode tables (A/A). Isaac Gym's GPU pipeline is deterministic
here, but batch dependence (D-035/D-037 in Isaac Lab) is not yet checked.

**Visual check.** I watched 24 consecutive frames (every 2 steps, steps 96-142, env 0; `check_s1_render/videos/`,
oblique and top views) and 12 frames of the other session's `gif/eureka_env0.gif`:

- **Steps 96-110:** the pen turns end over end in the hand, in step with the floating goal pen.
- **Steps 112-120:** the goal stalls. The hand tips the pen up through vertical, with roll bursts up to 86 rad/s, and
  lays it down about 180 degrees around.
- **Steps 122-142:** tracking resumes.

This looks like spinning with a regular hitch, not continuous unidirectional twirling. Videos to judge:
`logs/pen_spin/eureka_expert/check_s1_render/videos/env0{0,1,2}.mp4` and `logs/pen_spin/eureka_expert/gif/eureka_env{0,1,2}.mp4`.

**Measurement note.** Pose-differencing measures of the sweep gave 0.3, 3.2 and 6.7 turns for one episode. The pen
moves up to about 80 degrees per control step and passes near the spin axis, so any unwrapped angle is ambiguous.
Only angular-velocity integrals are reported. They undercount fast flicks between samples, so the net figure is an
upper estimate.

## 4. Which conclusions hold

### A. Valid regardless of the teacher or objective

- **All MetaWorld results, D-001 to D-033, and the pre-ledger evidence.** These cover the evaluation contract,
  rollout-selected fitting, single-phase generation, and trace repair solving assembly (D-032, D-033). Different
  domain, different experts.
- **Method lessons learned on pen rolling:**
  - shared-placement ARS: the instrument, not the objective (D-075, D-076);
  - size the instrument to the effect (D-072, D-074);
  - small selection panels cannot rank close candidates (R-103, R-131);
  - failure cohorts churn (D-098);
  - A/A tolerance scales with case discordance (D-091);
  - define an episode success rule rather than accept transient hits (D-034's principle, not its predicate).
- **Isaac Lab infrastructure facts, as facts about Isaac Lab:** one rollout per process, batch dependence,
  closed-loop prefix branching (D-045's gates), replay caveats (D-096), joint ordering, Jacobian origins. Each needs
  rechecking in Isaac Gym before it is assumed there.

### B. Valid, but only about axial rolling (the old setup)

These answer the question that was asked. They are not evidence about end-over-end spinning and need no retest unless
the axial benchmark itself is resumed.

- **Expert properties: D-036, D-037, D-040, D-042, D-043.** The R-040 checkpoint qualifies on the axial rule, needs
  feedback, needs both channels, fails at 67 ms delay, and is bang-bang. These are properties of that checkpoint on
  that task. Eureka's analogues are untested; its saturation is already 54%, not 99.98%.
- **The controller ladder, D-048 to D-087:** incumbent surgery, contact decoders, the residual, ARS, re-capture and
  JOINT. Every success number is axial-roll success. The contact decoder gate (D-066, D-067) is a mechanism result
  that may transfer. Its rolling application (D-068, D-069, D-071) and the "which fingertips touch the pen" geometry
  are incumbent-specific.
- **Replication and robustness, D-088 to D-101,** including the reset-inclination weakness and the capture module.
  "Inclination hurts" follows from an objective that rewards keeping the axis aligned with x and rolling about it.
  Under end-over-end spinning the axis has to move, so this line does not carry over.
- **Cold-generation floors and representation studies: D-041, D-044, D-065, D-068.** Their base rates and failure
  labels (`slow_spin`, `off_centre`) are defined by the axial rule.

### C. Rejections confounded by the teacher or objective, and their retest status

| Decision | What was rejected | Why the teacher or objective confounds it | Status |
|---|---|---|---|
| **D-038 (R-042)** | Plateau-triggered trace repair on pen spin | The traces showed a symmetric capsule rolling in place (transverse share 0.14), with 99.98% saturated actions, so "what success looks like" was nearly invisible in pose. It was also underpowered: 4 blocks at a zero base rate (exploratory uniform minus no-trace tail-hit contrast +0.079 [-0.088, +0.245]). This was the only pen-spin evidence against the MetaWorld result (D-032/D-033). | **Retest: E2** |
| **D-043 (R-048)** | Expert local-feedback evidence, closed before any arm ran | Closed because the expert was bang-bang. Eureka's executed actions are 54% saturated. | **Retest: E3** (cheap, decides D-039) |
| D-047 (R-054) | Expert traces as repair evidence (expert-trace edits broke the learner's grasp) | The basin mismatch was between this expert and this learner. | Folded into E2 |
| D-039 (R-045) | Dense expert-label fitting | MetaWorld shows the same lesson independently, so it probably survives. The pen-spin instance fitted saturated labels. | Only if E3 finds informative labels |
| D-045 (R-051) | Expert takeover from learner states | Same basin mismatch, and it needs a learner with a non-zero base rate. | E4, conditional on E2 |
| R-052, R-055 (deferred) | Learner-state corrections; PPO fine-tuning of the expert's basin | R-055 trains an expert: **excluded** by this audit's constraint. R-052 is conditional, like E4. | R-055 closed; R-052 waits on E4 |

## 5. Proposed experiments, in order (none trains an expert)

Each step has a stop rule, so a negative result costs only that step.

**E0. Qualify Eureka's expert as a teacher in its own task.** No LLM; under 1 GPU-hour; partly done.
- Done: rendering, 512 scored episodes, A/A.
- **Gate: the user watches the videos and accepts the motion, flips included, as the intended pen spinning.** If the
  answer is no, stop. Eureka's goal metric is then mismatched too, and the problem is the task definition, not the
  expert.
- Freeze an episode success rule before any treatment, as D-034 did. It needs two parts:
  - progress: time-out without a fall, and goal progress sustained through the final 2 s (for example at least 60
    goals in the last 120 steps, against the expert's median of about 78);
  - a net-rotation floor about the spin axis, which closes the flip loophole if the user wants continuous spinning.

  Report the expert's rate under the rule on two fresh placement manifests; the expert should reach at least 0.85.
- Make placements nameable: write reset noise from case seeds into `reset_idx`. Check batch dependence: the same case
  in two batch contexts.
- Run a D-037 analogue: replay the expert's action tape on its own placement. This decides whether a trace alone can
  be a demonstration.

**E1. Archive reclassification.** Done (section 2). No archived controller spins end over end, so no further spend.

**E2. The headline retest: trace repair with Eureka traces versus none.** This is the R-042 contrast, in the form
that worked on assembly.
- *What changes:*
  - simulator: Isaac Gym, through a new child backend under `~/isaacgym_env`, like `pipeline_child`;
  - an observation schema for Eureka's 211-d layout;
  - task and success rule: from E0;
  - teacher: Eureka;
  - keyframes: uniform only (event-versus-uniform is dropped).
- *What stays fixed:*
  - the `SymbolicPolicy` contract;
  - single-phase cold prefix with the 24-draw search;
  - gpt-6.1-sol at high effort;
  - one linked correction per slot;
  - the strict paired promotion rule;
  - the same budget in both arms;
  - arms run in copies of the same prefix.
- *Primary:* fresh final-incumbent success, trace minus no-trace, across 8 blocks. Predicted +0.20, as R-042
  predicted.
- *Precondition:* report the cold prefix's base rate. If the trigger fires in fewer than 6 of 8 blocks, the contrast
  is undefined. Report that, not a null.
- *Cost:* about 60 calls and 1.5 M tokens, judging by R-042 and R-054. Isaac Gym runs 256 episodes in about 14 s.

**E3. Are Eureka's labels informative?** Re-asks D-043; no LLM; under 1 GPU-hour.
- At the expert's own states, measure saturation and the fraction of state-coordinate-action triples whose action
  changes sign within a demonstration range. D-043 measured 2.8% for the PPO expert.
- Decision: informative labels reopen D-039 (dense fitting, rollout-selected) as a follow-up; otherwise close it.

**E4 (only if E2 yields a learner with non-zero success).** Expert takeover from learner states, the D-045 analogue.

**Not proposed:** retesting the axial ladder, reset-inclination robustness, contact decoders, or LLM-versus-grammar
module edits. Those were limited by the ranking instrument, not the teacher.

## 6. Decisions for the user

1. **The visual gate in E0:** is Eureka's motion, with its flips, the pen spinning you intend?
2. **A new research direction:** if yes, set one so E0 to E3 go through the ledger, advisor triage and frozen
   protocols. Draft: "Retest trace-based teaching on end-over-end pen spinning in Eureka's Isaac Gym ShadowHandSpin
   with the released EurekaPenSpinning expert (no expert training). First qualify the expert under a frozen episode
   rule (E0), then plateau-triggered trace repair versus no-trace (E2) and expert-label informativeness (E3). Keep
   the axial-rolling results and assets as they are."
3. **Unrelated but still open:** how to record R-148 (see the handoff).

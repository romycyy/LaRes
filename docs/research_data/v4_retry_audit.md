# Historical retry audit for direction V4 (T0; written 2026-12-02)

Which earlier conclusions depended on the old teacher or the old task, what each one actually supports, and the
smallest justified new test on the Eureka pen-spinning benchmark. Nothing here changes a recorded verdict: every row
keeps its decision, and a retry is a new idea with a new id. Sources: `research/ideas/R-*.json`,
`research/decisions.jsonl`, `docs/research_data/decision_blocks.md`; the implementations are under `deprecated/`
(`deprecated/lares/envs/isaac_pen_spin/`, `deprecated/lares/repair/pen_spin_traces.py`).

**Interpretation rule (from the direction).** A successful retry shows a method works under the new conditions. It
does not show that the old teacher caused the old failure: task, simulator, observation, resets and teacher all
changed together.

## Expert-dependent ideas

| Idea / decision (verdict) | Task, teacher, student | What was measured | Did it run; floor; hidden ties | Dependence on the teacher | Narrow conclusion that stands | Smallest new test | Priority |
|---|---|---|---|---|---|---|---|
| R-037 / D-033 (supported) | MetaWorld assembly-v2; scripted expert; one generated controller | Repair on minus repair off, paired blocks, through the real orchestrator | Ran; the no-repair arm was at the floor, the repair arm was not | Direct: the edit sees successful expert traces | Whole-controller edits conditioned on successful expert traces unlock a plateau on that task | None; this is the positive precedent | Already supported |
| R-042 / D-038 (refuted) | Axial rolling, Stage 3; PPO expert; cold prefix controllers | Event versus uniform keyframes, with a no-trace arm; fresh final-incumbent success | Ran. All twelve continuation arms kept the null incumbent, so every contrast is exactly zero; fresh scores were assigned, not re-measured. The record says the keyframe rules could not be ranked | Direct, and the teacher's actions were saturated at the bounds on almost every step | No improvement was obtained in that setup. Not a ranking of keyframe rules and not a rejection of trace guidance | Traces versus a numeric-diagnostics-only control from one parent with measured partial competence (V4 T2) | Retry (after T1 and a qualified parent) |
| R-045 / D-039 (refuted) | Axial rolling; PPO expert labels; the four R-042 prefix structures | Dense fit of expert state-action pairs versus rollout search; probe-selected checkpoints | Ran. Loss fell 2-4 times; no probe success in either arm (floor); one block's rollouts collapsed | Direct: bang-bang labels fitted into small fixed structures | Imitation loss did not track success for those structures and that teacher. It does not separate capacity, optimisation and distribution shift | A capacity check first: can a compact family express the new expert's executed actions, by joint and phase (V4 T3) | Conditional on T1 |
| R-048 / D-043 (inconclusive) | Axial rolling; PPO expert; gait residual | Planned: local-sensitivity evidence versus raw labels | No repair arm ran. The audit before it found 99.98% of executed action components at the bounds and almost no sign switches within a demonstration range | Direct: the evidence is the teacher's local response | The old expert's executed actions carried almost no local signal. The feedback-evidence hypothesis itself was never tested | Measure saturation, switching and state dependence of the Eureka expert's executed actions (V4 T1); reopen only if informative | Retry first (cheap diagnostic) |
| R-051 / D-045 (refuted) | Axial rolling; PPO expert taking over from a frozen learner's states | Takeover minus continued learner on the same states | Ran, not at the floor: 6 of 21 failing states rescued, 5 of 7 successes broken; small uncertain net | Direct: the expert's basin against one learner's grasp | That expert's basin did not cover that learner's grasp. Closed-loop prefix re-execution qualified as a branching mechanism in Isaac Lab only | Takeover compatibility from a new-task parent's own states, with an A/A-qualified branching method in IsaacGym (V4 T4) | Conditional on a competent parent |
| R-052 (never run; rejected 2026-12-02 as written) | Axial rolling protocol | Verified learner-state corrections versus expert-only traces | Did not run | Direct | Nothing measured; the method question is open | Returns as a new idea after takeover is shown to help (V4 T4) | Conditional |
| R-054 / D-047 (refuted) | Axial rolling; the frozen learner as parent; self traces versus PPO expert traces | Trace source contrast; fresh final-incumbent success | Ran. No promotion in either arm, both kept the parent (an incumbent tie). Candidate level: expert-trace candidates 0 of 320 screen successes with frequent drops; self-trace candidates kept some parent behaviour | Direct | Expert traces from a different grasp broke that parent's retention; neither source improved the parent. An incumbent tie does not show the sources are equivalent | Folded into T2: report candidate-level outcomes and drops beside the incumbent contrast | Retry (as part of T2) |
| R-055 (never run; rejected 2026-12-02) | Fine-tune the PPO expert on learner states | - | Did not run | Would change the teacher | Nothing measured | None: the direction forbids training or fine-tuning an expert | Closed under this direction |

## Not teacher-dependent (no automatic retry)

| Idea / decision (verdict) | What it showed | Why a new teacher does not reopen it | Condition for a new study |
|---|---|---|---|
| R-092 / D-065 (refuted) | Modular and monolithic cold generation were both at the Stage-3 floor; the module contract is syntactic | The limit was the cold base rate and the contract, not the teacher | A competent new-task parent and a measurable module hypothesis |
| R-094 / D-068 (refuted) | The contact-frame decoder ran far outside its qualified regime in rollouts (bound active on 97% of steps) | An execution limit of the decoder | Demonstrated decoder authority during actual spinning |
| R-109 / D-077, R-131 / D-091 (inconclusive) | No LLM advantage over grammar or a template for bounded structural edits; rankings after a few updates could not separate structures; R-109's selection rule was amended mid-run and its seed streams collided | Selection-instrument limits, not teacher limits | A calibrated ranking instrument and a competent baseline on the new task |
| Rolling control surgery (D-048 to D-101: stroke scaling, residuals, re-capture, capture modules) | A hand-tuned rolling learner went from about 0.37 to about 0.80 | Solutions to another benchmark | Transfer a mechanism only after measuring its relevance on the new task |

## What is already established on the new benchmark (M0)

Recorded in `logs/eureka_pen_spin/expert_qualification/summary.json` and `docs/PIPELINE_STATE.md` section 6.1:
provenance (Eureka commit, checkpoint SHA-256), native reproduction with the checkpoint's own normalisation, the
named 211-value interface, a frozen episode rule, two fresh manifests, a repeat-process identity check and rendered
episodes. Open against V4's M0 list: the rendered cases are the first three of a manifest (a result-independent rule,
but all three are successes; a failure case has not been rendered), the videos carry no pen-axis overlay, and the
episode rule counts goals in the tail rather than physical revolutions (the expert's goal credit includes half-turn
flips, so goal count overstates net rotation; the angular-velocity integrals are reported beside it). T1 measures the
teacher's signal and is where the physical-rotation accounting gets checked against the rule.

## Ledger consolidation (2026-12-02)

All 30 deferred ideas named the archived rolling task and were re-triaged; advisor and implementer agreed to reject
each as written (advisor calls `call_00362`, `call_00363`; rounds in `research/triage.jsonl`). R-148 (approved, run
complete, never recorded) cannot start because its script is archived; `research.py rule R-148 --outcome reject` can
now withdraw an approved idea that never started, and that ruling is the user's.

## Outcomes of the V4 retry (2026-12-02)

| Step | Idea | Decision | Outcome in one line | Report |
|---|---|---|---|---|
| T1 teacher signal | R-149 | D-102 supported | Closed-loop expert minus other-episode replay +0.930; actions half interior; goal credit about 3.5 times net rotation | `docs/reports/r149_t1/` |
| T2 cold parent | R-150 | D-103 refuted | Best hand-written gait adds +0.263 rad over the hold; no goal reached | `docs/reports/r150_t2_bootstrap/` |
| T3 imitation, small families | R-153 | D-104 refuted | 64 and 244 coefficients: competence gate 0 of 128; 19% and 37% of action variance | `docs/reports/r153_t3_capacity/` |
| T3 inputs | R-155 | D-105 refuted | Omitted observation blocks add 0.025; an interaction expansion of the retained inputs explains about 84% | none (archive audit) |
| T3 imitation, interactions | R-156 | D-106 refuted | Up to 93% of action variance reproduced, competence gate 0 of 128, more drops than the affine fit | `docs/reports/r156_interaction/` |
| Learner states | R-158 | D-107 supported | Expert and controller disagree on every step of the controller's own rollouts | none (archive audit) |
| T4 gate, takeover | R-151 | D-108 supported | Expert takeover at step 120: +0.309 over continuation; recovers 42.5% of retained cases | `docs/reports/r151_takeover/` |
| T4 corrections | R-161 | D-109 inconclusive | Stopped at the capacity check; no challenger rolled out | `docs/reports/r161_corrections/` |

Deferred by agreement and not run: R-152 (packet coverage), R-154 (trace against no-trace repair, 48 LLM calls), R-157
(LLM parent search, 12 calls), R-159 (local pulse), R-160 (rollout calibration). R-148 awaits the user's ruling.

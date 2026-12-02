# Research direction V4: retry expert-dependent ideas after the Eureka migration

Prepared 2026-12-02 for romycyy/LaRes, branch staging. Historical evidence reviewed at **68782b1c38b6f673c9e042f1de149c2b673acf71**. Eureka release checked at **9eee42808b52d8abc14845d1547bfde886403ccc**.

**Recommendation:** complete the migration already in progress, verify the released expert's actual spinning behavior, then revisit trace-guided symbolic repair. First audit whether the new teacher provides useful signals; keep dense imitation and learner-state corrections as gated follow-ups.

This file is the next research direction, not a migration implementation or an executed experiment. No Eureka playback, retry, or teacher improvement is claimed here. Refresh the live checkout and ledger before acting. Labels M0 and T0-T4 are priorities in this document; let the research tooling allocate new idea IDs.

## Direction to set

After the current Eureka expert migration qualifies, investigate whether previously unsuccessful expert-guided symbolic-policy methods become useful on the intended pen-spinning task. Preserve the released expert and its normalization. First audit historical conclusions and the new teacher's executed actions, feedback, and demonstration coverage. Prioritize expert-trace repair against an equal-budget no-trace control. Revisit dense imitation only with an explicit controller-capacity check, and learner-state corrections only after verified recovery from those states. Reopen local-feedback evidence only if its signal is informative. Keep every deployed challenger fully symbolic. Do not train or fine-tune another expert. Preserve historical rolling results and all original verdicts; record retries as new studies. Produce playable matched videos after each decided study. Continue through the existing research workflow with finite, declared study budgets and no new global budget ceiling.

**While migration is running:** T0's read-only audit and protocol preparation can proceed. Expert-dependent rollouts wait for M0; do not start a second GPU protocol or duplicate the migration.

## 1. What changed, and what did not

The old Isaac Lab task rewarded **axial rolling**: angular velocity about the pen's own long axis, retention near the hand, and axis alignment. Its PPO checkpoint qualified under that definition. This does not establish competence at the intended pen-spinning behavior.

Eureka supplies a released Shadow Hand checkpoint and a different task that advances through target orientations. Its default demo uses Isaac Gym, 211 full-state observation values and 20 actions. The current LaRes rolling interface has 157 observations. This is a task/interface migration, not a checkpoint filename replacement.

**Interpretation rule:** a successful retry would show that a method works under the new conditions. It would not, by itself, prove that the old teacher caused the earlier failure: task, simulator, observations, resets and teacher may all have changed. Isolating a teacher effect requires competent teachers on the same frozen task. Do not compare the old rolling teacher and Eureka on different environments and call that a controlled teacher ablation.

Historical results remain valid for their recorded contracts. Broad claims such as "expert traces do not help symbolic policies" were never justified; the handoff already records successful expert-trace repair on MetaWorld assembly.

## 2. Historical conclusions to audit

| Idea / decision | What was measured | Appropriate scope and next action |
|---|---|---|
| R-042 / D-038: event versus uniform expert keyframes | All final incumbents were the null policy. Fresh primary scores were assigned zero without new fresh rollouts; the record explicitly says the keyframe rules could not be ranked. | A failure to obtain improvement in that setup, not a general rejection of trace guidance or event selection. First test traces versus no traces. |
| R-045 / D-039: dense imitation | Action MSE fell 2-4 times, but small frozen structures failed; selected-setting outcomes also showed no clear advantage. | Reconsider conditionally. Separate structure capacity, optimization, and closed-loop distribution shift. Residual fitting error alone does not prove a family is incapable. |
| R-048 / D-043: local feedback evidence | No paired repair comparison ran. About 99.98% of the old expert's executed action components were saturated; local executed-action differences were mostly uninformative. | Highest-priority cheap diagnostic. The feedback-evidence hypothesis was not experimentally rejected. Do not assume Eureka is smoother. |
| R-051 / D-045: expert takeover | Takeover rescued six failing cases but broke five of seven successful learner cases; net improvement was small and uncertain. | Evidence about that teacher/learner grasp pair. Recheck compatibility before using a new teacher's off-policy labels. |
| R-052: verified learner-state corrections | Deferred; no repair result. | Still open, conditional on verified recovery and a usable symbolic parent. |
| R-054 / D-047: self versus expert traces | Neither arm promoted. Expert-trace candidates had 0/320 screen successes and frequently dropped the pen; self traces preserved more parent behavior without improving it. | Reconsider expert-trace repair after teacher/task alignment. Retain the observed regression as a warning about grasp compatibility. |
| R-055: train a broader expert recovery basin | Deferred; would require PPO fine-tuning. | Leave deferred. New expert training is outside this direction. |
| R-092 / D-065: cold modular generation | Both representations remained near the floor; the module contract did not establish useful functional decomposition. | Not directly dependent on the teacher. No automatic rerun. |
| R-094 / D-068: contact-rule decoder | Decoder bounds were active on 97% of steps; executed velocity error exceeded the requested speed cap. | A real execution limitation. Changing teachers does not repair the decoder. |
| R-109 / D-077 and R-131 / D-091: LLM versus grammar | No established structural-search advantage; ranking limitations and, in R-109, protocol/seed defects constrain inference. | Not a failed expert-teaching comparison. Keep conditional on a reliable ranking instrument and competent baseline. |

These are reasons to revisit the scope of conclusions, not instructions to relabel historical ideas as supported.

## 3. M0 — Accept the migration's qualification evidence

Use the work already being performed. Do not create another migration or training run. Obtain a short qualification record covering:

1. **Provenance:** upstream commit, checkpoint SHA-256, task/config hashes, simulator/runtime versions and inference command. The released file is isaacgymenvs/isaacgymenvs/checkpoints/EurekaPenSpinning.pth; its reviewed Git blob is 4701d514b2fc062286d1566b41298e36575e9650. A Git blob hash is not a file SHA-256.
2. **Native reproduction:** load the released weights with their original observation normalization, action interpretation, hand/pen assets and target-update logic. Run evaluation mode with normalization frozen.
3. **Interface:** validate named observation fields, quaternion ordering and frames, goal orientation and target-phase state, velocity scales, joint order, action limits and control rate. Do not pad 157 values to 211 or silently reuse the old constant-goal schema.
4. **Visible behavior:** supply full episodes on cases chosen by a frozen, result-independent rule, with failures included. Show the pen actually traversing the intended spinning motion. Include a visible pen-axis overlay or marker that does not alter physics.
5. **Evaluation:** freeze the new horizon, reset distribution, drop rule, target sequence and primary episode outcome before comparing methods. Preserve native target-progress statistics and independently verify physical rotation. A high axial angular velocity, integrated roll dial, or number of target updates alone is insufficient.
6. **If ported to Isaac Lab:** compare native and ported expert behavior on matched initial states and report discrepancies. A port that does not reproduce the skill is not a qualified teacher; use the native environment until the migration issue is resolved.

If migration has not frozen an episode success rule, propose one based on a declared number of completed physical spinning cycles while retaining the pen, within a fixed horizon. Validate how pen symmetry, direction reversals and out-of-plane motion affect cycle counting. Do not simply equate 36 ten-degree goal updates with one physical revolution. Freeze the target before method outcomes; do not lower it to make the expert qualify.

Create new train, development and confirmation manifests for the new task. Old Stage-3 rolling manifests and the old final-60-step rule are not the new benchmark.

**M0 exit:** reproducible expert playback, a visible task match, an explicit evaluation contract, and a qualified controller interface. If playback fails, diagnose loading, normalization, geometry or task semantics. Do not launch teacher training as a fallback.

## 4. T0 — Audit conclusions while migration finishes

Read the current directions, handoff, idea JSONs, decision blocks and implementations. Produce an audit table with:

- Original hypothesis, task, teacher/checkpoint, student family, measured contrast and recorded verdict.
- Whether the experiment actually ran, whether both arms were at the floor, and whether the primary outcome hid unchanged incumbents.
- Direct dependence on teacher labels versus indirect dependence on the old task.
- The supported narrow conclusion, what the migration changes, and the smallest justified new test.
- A priority: retry, conditional, already supported, or defer.

Use R-042, R-045, R-048, R-051, R-052 and R-054 first. Preserve the positive MetaWorld evidence. Link each row to its original record and implementation.

Do not edit old verdicts or overwrite the generated state file. At the reviewed snapshot R-148 was run but unrecorded; refresh its live status and handle it through the supported workflow under existing authorization. Do not rerun it merely to clear a ledger mismatch.

## 5. T1 — Is the new expert informative enough to teach?

**Question:** what useful information can be extracted from this particular frozen expert?

Use training/development data only. Collect a modest, prospectively bounded set of native expert trajectories with observations, raw outputs, executed joint targets, target phase, goal error, pen geometry and outcomes. Split complete trajectories, not individual rows.

Measure:

- Saturation before and after the actual action decoder; active joints and variation across target phases.
- Dependence on pen state, hand state and the current target. Preserve valid, consistent observations when probing; arbitrary quaternion/component perturbations can create impossible states.
- Grasp/posture coverage, transitions and repeated movement patterns that a compact symbolic controller might express.
- Repeatability and controller-state requirements. A clock-only action replay is a diagnostic, not an expert.

Local differences are a mathematical response diagnostic, not verified corrective actions. Mark off-distribution queries explicitly.

**Decision:**

- Informative executed-action changes justify proposing an R-048-style sensitivity-versus-label comparison with matched evidence budgets.
- If local differences vanish, inspect action-switch events and phase-level structure before discarding demonstrations. Saturation can defeat finite differences without making successful trajectories useless.
- If the teacher requires information unavailable to the intended student, state that restriction explicitly and test its effect. Do not silently give one study arm additional sensors.

This stage needs no controller-generation calls. Freeze the sampling rule, query budget and decision thresholds before inspecting the diagnostic results.

## 6. T2 — First main retry: expert traces versus no-trace repair

**Hypothesis:** correct-task expert trajectories enable more successful symbolic repairs than the same search with numerical failure diagnostics alone.

Use one frozen symbolic parent in the new environment, with measured partial competence and a valid interface. Prefer a parent that retains the pen and makes some target progress; do not import JOINT as a qualified spinning parent. If no parent qualifies, run one finite, separately recorded bootstrap/capacity pilot. An all-zero cold search is not a useful keyframe-ranking experiment.

| Arm | Evidence available to the generator |
|---|---|
| NUMERIC | Parent code/constants, the same failure cases, and numerical diagnostics |
| TRACE | Everything in NUMERIC plus a fixed set of successful native expert state-action trajectories |

Start with uniformly sampled keyframes, supplemented by declared target/phase transitions. Each row must identify the goal or phase it responds to, the actual executed action and its units. Preserve relevant geometry rather than presenting twenty anonymous joint numbers alone.

Match parent, generator/model settings, candidate slots, correction cap, permitted edit size, student family, complexity limit, numerical-fitting allocation and selection access. Both arms get the same maximum context allowance; report actual input/output tokens and total costs, since traces consume more context. One linked correction at most per invalid candidate.

A reasonable **planning pilot** is three independent generation blocks with four candidate slots per arm: 24 generation calls, at most 48 including corrections. Freeze all simulator/fitting costs through the usual protocol before launching. Use the existing 16-worker generation pool where calls are independent; keep simulator protocol execution serialized.

**Primary:** TRACE minus NUMERIC in fresh episode success, with independent generation blocks as the replication units. Report physical cycle progress and drop rate as secondary metrics. A proposed meaningful gain is five percentage points; freeze the threshold and confirmation size before testing it.

Keep finalist and best-candidate results separate from post-promotion incumbent results. If no candidate promotes, retaining the same parent creates an incumbent tie; it does not establish that the candidates or evidence rules are equivalent.

**Decision:**

- TRACE helps: replicate on fresh blocks; only then compare event-selected versus uniform keyframes under equal evidence budgets.
- TRACE changes behavior but breaks retention: examine which edits and grasp transitions cause regressions; try a bounded, grasp-preserving edit only if the evidence supports it.
- Both arms remain at the floor: report insufficient discrimination, then diagnose the family or action pathway. Do not declare trace guidance generally ineffective or launch an unbounded candidate sweep.

This tests the value of expert evidence for an LLM repair loop. It does not by itself establish an LLM advantage over non-LLM search.

## 7. T3 — Conditional dense-imitation retry with a capacity check

**Question:** can the chosen compact symbolic family express useful parts of the new expert's feedback policy?

Use teacher trajectories from the new task, split by complete episode. Fit against the student's **executed action contract**, with normalization, clamping and action units tested end to end. Do not copy a MetaWorld tanh loss into a joint-target controller without checking what is executed.

Start with a small fixed-family pilot and at least three independent fitting seeds. Track action error by joint and target phase, parameter sensitivity/bound activity, and closed-loop outcomes. A low error is not success; a high residual error is not proof of insufficient capacity without checking optimization.

If the family is usable, compare:

1. Imitation initialization followed by a fixed rollout-tuning allocation.
2. Reward-only numerical tuning of the same family, with matched tuning/evaluation resources and multiple starts.

Declare the accounting rule for expert queries, offline fitting and simulator steps; report each resource rather than calling unequal resources "equal budget." Select checkpoints using disjoint development rollouts, never minimum imitation loss. Keep the teacher frozen.

A larger symbolic family or phase-conditioned alternative is a separate, bounded capacity ablation with declared complexity. No neural fallback may be reported as a symbolic result.

**Next decision:** retain imitation only if it improves closed-loop performance or reduces the resources needed to reach a frozen performance target. Otherwise preserve the negative result at that family/budget, without reopening expert training.

## 8. T4 — Verified learner-state corrections, only after compatibility

R-052 remains open. The old R-051 result is a warning to test recovery, not a reason to trust every new teacher query.

From a competent symbolic parent's actual trajectories, compare continued learner execution with frozen-expert takeover at identical states. Include both failing and already successful learner cases so rescue gains cannot hide destroyed grasps.

Reconstruct the full state: simulator/contact state, target/goal sequence, prior action, controller history and RNG as required. Qualify snapshots or closed-loop prefix replay against an A/A control. Do not assume the old Isaac Lab branching code works unchanged in Isaac Gym.

Count rescues, regressions and drops, and verify the complete post-takeover episode. If takeover is not beneficial under a predeclared rule, do not use queried actions as corrective labels or propose R-055-style teacher fine-tuning.

If compatibility qualifies, compare equal-budget repair using:

- Verified correction transitions from learner states.
- Successful expert-only demonstrations.

Freeze the sampling rule and count every attempted recovery, including failures. Any training-only filter of beneficial corrections must be declared and cannot become a policy-selection filter on confirmation data. Verify the student acts successfully without teacher assistance at deployment.

## 9. Ideas to keep deferred

- **R-055:** new expert training/fine-tuning contradicts the present direction.
- **R-092 / modular cold generation:** a teacher change does not make syntactic module labels into useful decomposition. Reconsider only with a competent new-task parent and a measurable module hypothesis.
- **R-094 / contact decoder:** validate executed authority during actual spinning before any decoder-mediated comparison. Resting-pen pulse tests are insufficient.
- **R-109 / R-131 / LLM versus grammar:** first calibrate ranking using actual search-time checkpoints, independent fitting streams and a stronger reference panel. Do not reuse the overlapping grammar streams or amend selection after seeing outcomes.
- **Old rolling-specific control tweaks:** capture timing, stroke amplitude, axial-rate gates and JOINT recovery are historical solutions for another benchmark. Transfer mechanisms only after measuring their relevance.

## 10. Execution, statistics and visual delivery

Refresh the live migration report, branch, active job, direction, ledger and seed reservations. Schedule the new direction through research.py direct after the active migration job reaches a safe boundary. Follow the existing advisor/implementer agreement process; this document does not add another per-study user-confirmation requirement. Do not bypass an unresolved state with force flags or handwritten ledger changes.

No new teacher training, reward-search campaign or neural teacher adaptation is part of this direction. Numerical fitting of symbolic student parameters is allowed within each declared protocol. Keep one active simulator protocol, declare finite episode/step/wall-time/model-call ceilings, and report actual use. Reuse qualified migration evidence instead of paying to reproduce it again.

For each retry:

- Freeze hypotheses, candidate/fitting budgets, primary contrast, drop safeguards, selection rules and meaningful effect before outcomes.
- Separate train, selection, development confirmation and final test; preserve existing final-test locks and create a distinct lock for the new task.
- Pair compared policies on the same ordered cases. Include uncertainty across independent generation/training blocks, not only thousands of episodes for one selected policy.
- Use pilots to size a prospective confirmation study; five or more independent blocks are a useful starting point, not an automatic power guarantee.
- Distinguish a positive interval from establishing a minimum gain. An interval spanning zero is not evidence of equivalence.
- Keep expert-assisted interventions out of ordinary student fitness. A deployed symbolic policy must contain no teacher calls or hidden neural fallback.
- Retain candidate code, constants, observation/action schemas, task/goal logic, checkpoint hashes, lineage, invalid programs, prompts/model settings, seeds and complete resource accounting.

**Visual delivery is mandatory:** show the frozen teacher, unchanged parent and selected challenger on the same preselected cases, including failures and regressions. Use identical cameras and playback speed; annotate case, target/phase, physical cycle progress, drop state and final outcome. Compare rendered outcomes with unrendered scoring and report replay drift.

Package the report with its MP4s and metadata, or provide working durable video links. Do not deliver an HTML page whose videos point only into gitignored local logs. Representative clips illustrate behavior; they never replace scored evaluations.

| Deliverable | Purpose |
|---|---|
| Migration qualification record and playable teacher report | Establishes that the intended task and expert actually work |
| Historical retry audit | Preserves old evidence while narrowing overbroad interpretations |
| Teacher-signal report | Determines whether labels, switches, feedback or phase structure are useful |
| Per-study protocol, result JSON and decision | Makes each new retry independently traceable |
| Self-contained matched-video report | Shows wins, failures and regressions without missing media |
| Updated handoff/session summary | States what changed, what was established and the next dependency |

## 11. Source pointers

Repository-relative paths below refer to the reviewed LaRes snapshot; refresh them against the migration branch before implementation.

- docs/NEXT_RESEARCH_DIRECTION.md, docs/NEXT_RESEARCH_DIRECTION_V2.md, docs/NEXT_RESEARCH_DIRECTION_V3.md.
- RESEARCH_HANDOFF.md; docs/research_data/decision_blocks.md; research/ideas/R-042.json, R-045.json, R-048.json, R-051.json, R-052.json, R-054.json, R-055.json.
- lares/repair/pen_spin_traces.py: keyframe packet fields and repair request.
- lares/envs/isaac_pen_spin/dense_fit.py: expert pairs, fixed-family fitting and rollout checkpoint selection.
- lares/envs/isaac_pen_spin/local_feedback.py: executed-action perturbation queries and off-distribution caveats.
- lares/envs/isaac_pen_spin/self_trace.py: fixed evidence packets and unchanged-incumbent scoring.
- lares/envs/isaac_pen_spin/learner_recovery.py: teacher/learner branching and compatibility checks.
- lares/envs/isaac_pen_spin/modular_cold.py and contact_rules.py: independent representation/decoder limitations.

Released expert and task:

- [Eureka repository and pretrained demo instructions](https://github.com/eureka-research/Eureka#eureka-pen-spinning-demo).
- [Released checkpoint at the reviewed upstream commit](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/isaacgymenvs/isaacgymenvs/checkpoints/EurekaPenSpinning.pth).
- [Native task implementation](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/isaacgymenvs/isaacgymenvs/tasks/shadow_hand_spin.py).
- [Native task configuration](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/isaacgymenvs/isaacgymenvs/cfg/task/ShadowHandSpin.yaml).

## Prompt to start

~~~text
Read NEXT_RESEARCH_DIRECTION_V4.md and the live migration report, staging handoff and ledger. Complete the already-started Eureka migration without duplicating it or training another expert. Audit prior conclusions while it runs. Once native expert playback, visible task behavior and the new evaluation contract qualify, set V4 as the next direction and prioritize teacher-signal diagnostics followed by expert-trace versus no-trace symbolic repair. Gate dense imitation and learner-state corrections on capacity and compatibility evidence. Preserve old verdicts, register new studies, keep one simulator protocol active, and use the existing review workflow and parallel generation pool. Deliver playable matched videos, complete resource accounting and an updated handoff after each decided study.
~~~


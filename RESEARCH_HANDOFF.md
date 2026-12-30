# Research handoff

**Closed under V7 on 2026-12-30.** The [final paper](docs/PEN_SPIN_REPORT.md), [PDF](docs/PEN_SPIN_REPORT.pdf) and [reproducibility guide](docs/reports/v7/README.md) supersede the historical next steps below. Study 1 found a retention and motion trade-off on fixed proposals. Study 2 stopped with one frozen submission and two provider interruptions. There are no RAX confirmation scores. The Unitree control used all 512 drops and established a task-specific advantage for the phase-conditioned loop. No further LaRes work is queued. Keep the Meta-World final split locked and R-148 excluded. The ledger and older decisions are unchanged.

What this project has tried, what it learned, and how it does research. This file holds **ideas and process**.
Numbers appear only as rounded headlines; every exact figure, interval, table and command lives in the data
record:

| Data | Where |
|---|---|
| Every decision block (hypothesis, prediction, protocol, full metrics and controls, decision, next step) | `docs/research_data/decision_blocks.md` |
| The pre-ledger evidence log (MetaWorld phases 0-7, debug cycle, Stage E/F; all tables) | `docs/research_data/evidence_pre_ledger.md` |
| Structured ledger: one idea per file, triage rounds, verdicts, decisions | `research/ideas/R-*.json`, `research/decisions.jsonl` |
| Generated loop state (never hand-edited) | `research/STATE.md` |
| Per-session summaries | `docs/SESSION_*_SUMMARY.md` |
| Per-study summaries; manifests (pen spinning, from 2026-12-02) | `logs/eureka_pen_spin/<study>/`, `config/eureka_pen_spin/manifests/` |
| Per-study summaries; frozen controllers; manifests (archived axial rolling) | `logs/pen_spin/<study>/`, `deprecated/config/pen_spin/`, `config/manifests/` |

An index of the data, and which older documents point where, is `docs/research_data/README.md`.
`research.py decide --handoff` writes each new decision block to the data file and adds one idea-level line to the
decision log at the end of this file.

## Where this stands

*Updated 2026-12-14: direction V5 decided (D-110 to D-112, below the V4 results). The pen-spin benchmark was replaced
on 2026-12-02. R-148 (archived task) run but unrecorded.*

**Benchmark change (2026-12-02, the user's decision).** What this file calls pen rolling was the project's "pen
spinning" benchmark until the user looked at the expert and rejected it: the task rewarded roll about the pen's own
long axis. The benchmark is now Eureka's end-over-end pen-spinning task with Eureka's released expert, run unchanged
in its own simulator (IsaacGym) behind the same manifest and promotion contract. The expert has been qualified as a
teacher under a frozen episode rule on two fresh manifests, and a held pose scores nothing. **No symbolic policy and
no LLM study had run on the new benchmark** until direction V5 (below). Everything below about a best controller, its weakness and direction V3
describes the archived rolling task; the code and frozen controllers for it are under `deprecated/`, and the paths
this file gives as `config/pen_spin/...` are now `deprecated/config/pen_spin/...`. **Direction V4** (`docs/NEXT_RESEARCH_DIRECTION_V4.md`, set 2026-12-02) replaces V3: retry the expert-dependent ideas on
the new benchmark, in order: audit what the old conclusions support (done, `docs/research_data/v4_retry_audit.md`),
measure whether the new teacher's actions carry usable signal, then expert-trace repair against an equal-budget
no-trace control from a parent with measured partial competence; dense imitation and learner-state corrections stay
gated on capacity and takeover-compatibility evidence. No expert is trained. The old backlog is consolidated: all 30
deferred rolling ideas were re-triaged and rejected as written by agreement.

**First V4 result (D-102, supported).** The new teacher is informative where the old one was not: about half of its
executed action components are inside the bounds, it switches often, and its actions respond strongly to the pen and
hand state. Its successful action sequences do not transfer open loop to another reset case (the replay drops the pen
almost every time), which says timing depends on the state or the motion is sensitive to its start, not which of the
two. Two things a later study must respect: the action stream is not low-dimensional (a compact symbolic family will
not copy it wholesale), and goal credit overstates physical rotation several times over, because the task accepts
the goal turned half a turn; the frozen episode rule measures goal-tracking rate in its tail window and can be met
there without net rotation. Report with videos: `docs/reports/r149_t1/report.html`. **Second V4 result (D-103, refuted).** Four hand-written stateless gaits do not give a partially competent parent:
the best turns the pen a small fraction of what was predicted, reaches no goal, and drops the pen more often than
holding still. Its nominal eligibility gate (keeps the pen, rotates the right way) passed and meant nothing; a future
gate must require goals reached. So the parent for trace repair has to come from the pipeline's own search or from
imitating the now-informative expert labels, not from a cold library. Report: `docs/reports/r150_t2_bootstrap/report.html`.

**Third V4 result (D-104, refuted).** Fitting two small predeclared symbolic families to the expert's actions does
not give a goal-reaching parent either. They reproduce only a minority of the expert's action variance, equally on
training and held-out episodes, so the limit is what the families can express, not how they were fitted. Imitation
does move behaviour the right way (the fitted controller turns the pen several times more than any cold gait) but no
case gets past one goal. The trace-repair comparison, the takeover gate and the packet audit all stay deferred behind
a parent that reaches goals; that parent now needs either a much richer symbolic family, with a stated reconstruction
target, or the pipeline's own LLM search. Report: `docs/reports/r153_t3_capacity/report.html`.

**Fourth V4 result (D-105, refuted, and it redirects).** The observation blocks those families never read add only a
little. What they lacked was form: a same-sized expansion of the inputs they already read, with squares and pairwise
products, reproduces most of the expert's action variance on held-out episodes. So the next parent attempt is an
interaction family over the same inputs (R-156), not wider inputs. Caution carried forward: this is reconstruction on
teacher states, and reconstruction has not predicted rollout on this task before.

**Fifth V4 result (D-106, refuted).** That caution was the result. An interaction family reproduces nearly all of the
expert's action variance on held-out teacher states and controls the pen worse than the crude affine fit: the better
the reconstruction, the more drops, and the pen turns the wrong way. The lesson from the rolling studies (imitation
loss does not track success) now holds on the right task with an informative teacher. Offline fitting on the
teacher's own states is closed as a route to a parent for these families. What the direction still offers is
correction on the learner's own states (does the expert recover from them, and do its labels there help), or an
LLM-written parent. Report: `docs/reports/r156_interaction/report.html`.

**Sixth V4 result (D-107, supported).** The fitted interaction controller and the expert agree closely on the
expert's states and almost not at all on the controller's own. On the expert's states the controller is weak only in
the opening of an episode, from the reset grasp to the first turns, and its own rollouts go wrong inside that opening;
the high reconstruction was earned on steady spinning the learner never reaches. 

**Seventh V4 result (D-108, supported).** The expert does recover from a learner's states, partly. Handed the pen
after the affine controller has moved it well away from the reset grasp and far from anything demonstrated, it
restores sustained spinning in somewhat under half the cases that still hold the pen, and loses the rest, including
pens the passive controller would have kept. So the expert's actions at learner states are a usable target often
enough to justify a learner-state correction study, and unreliable often enough that such a study should not treat
every label there as good. Report: `docs/reports/r151_takeover/report.html`.

**Eighth V4 result (D-109, inconclusive).** The learner-state correction study stopped at its own capacity check and
rolled out no challenger. Labels from verified recoveries do teach the symbolic family about recovery states that
teacher-state labels at the same steps do not, on held-out reset cases; what the family cannot reproduce is the
expert's first action at the handover state. Whether that first action needs reproducing at all is a design choice
for a new study to make before it sees data. With that, every step the V4 direction listed has been attempted: the
teacher is informative, cold and fitted symbolic parents do not reach goals, reconstruction does not transfer to
control, the expert recovers from about half of a learner's states, and corrections remain untested. The probe and
confirmation manifests of this study (seeds 6141, 6142) were frozen but never run. Report:
`docs/reports/r161_corrections/report.html`.

**Direction V5 (2026-12-13 to 12-14): the first LLM runs on the new benchmark, and the answer to V4's question for
now.** Three studies, all decided with the advisor; presentation with charts, tables and videos at
`docs/reports/v5_presentation/report.html` (and `.zip`). *Pipeline (D-110, refuted):* the plateau-repair pipeline,
run unchanged in three pairs with trace repair on and off, worked mechanically (every call valid, every trigger
fired, every repair executed) and produced nothing that spins: no finalist sustained spinning on any fresh confirmation case.
*No-trace parent (D-111, refuted):* three lineages of LLM requests with numeric feedback wrote valid controllers
that never reached the competence gate; the best turns the pen forward a little and was used anyway as a weak
parent. *TRACE versus NUMERIC (D-112, refuted):* from that parent, under equal budgets, both arms stayed at zero
sustained success, so the trace question is unanswered at the level it was asked, and the zero is not equivalence.
What the trace did was change behaviour: trace-fed rewrites copy the expert's vigorous finger motion, turn the pen
much more and drop it in most cases, while numeric-only rewrites stay cautious. A trace packet of sixteen evenly
spaced frames shows motion, not how the expert keeps the pen through it. So the blocking problem is unchanged from
V4: no symbolic controller, hand-written, fitted or LLM-written, holds the pen while reaching goals, and expert
traces in this form do not supply that.

The project asks whether an LLM writing **symbolic policies** (small, readable controllers with declared
parameters, read through a checked observation schema) can build controllers that work, and what the LLM's job
should be next to numerical search and fitting. It began on MetaWorld push, moved to the harder MetaWorld tasks,
and from 2026-10-27 to 2026-12-01 worked on Shadow Hand pen rolling about the pen's long axis in Isaac Lab (Stage 3),
where no symbolic controller worked at the start. From 2026-12-02 the hand task is end-over-end pen spinning.

- **Best controller.** R-121 JOINT: the saved incumbent's stroke, a learned 32-coefficient residual and a learned
  11-parameter single-decision re-capture module. It roughly doubles sustained success over the saved incumbent
  (about 0.37 to about 0.80) and is robust to pen dynamics and to 30-second episodes. It is **not installed**:
  `config/pen_spin/d058_fixed_stroke_incumbent` is still the saved incumbent until the user says otherwise.
- **What found it** was derivative-free search (ARS) with a strong instrument, every signed candidate scored on the
  same shared placements in one large batch, plus a structural addition with real authority (the re-capture), found
  by diagnosis rather than by the LLM.
- **The recipe reproduces in sign, not in level.** Five independent training lineages land a few points below the
  historical JOINT, which was a favourable draw. Its last stage (co-adapting the residual) is the unreliable one.
- **Open weakness.** Initial pen inclination at reset. Wider resets cost JOINT about twice what they cost the PPO
  expert; training on wider resets and further continuation did not help. An early capture module (D-097) recovers
  part of the loss, not most of it: rotated resets still score far below nominal ones, and the persistently slow
  failures are untouched by it.
- **The LLM's record.** Useful for writing a first structure from scratch and for whole-controller edits conditioned
  on successful expert traces (assembly). No advantage over grammar search or a template for bounded or structural
  edits once a numerical optimizer has the same budget (MetaWorld edits, pen-spin residual terms, recovery-module
  edits), and none from generating in a new representation on pen spin (modular code, contact-frame rules).
- **Loop status.** Direction V3 (`docs/NEXT_RESEARCH_DIRECTION_V3.md`, set 2026-12-01): show the behaviour, then
  improve capture from rotated resets. Its first step is done (D-096): a replay-verified visual report of the frozen
  controllers (`docs/reports/r141_v0/report.html`; videos under `logs/pen_spin/r141_v0_visual_report/`) and a
  geometry audit. What earlier work called "tilt" is the total rotation of the reset quaternion; the pen's physical
  inclination is the second rotation draw alone, and inside a band of equal total rotation the more inclined half of
  JOINT's cases fails clearly more often (observational). Its second step is done too (D-097): a capture module
  wrapped around frozen JOINT, six joint synergies acting only in the first second, trained by ARS in five paired
  blocks. The arm that reads the signed transverse reset axis (ORIENT) beats frozen JOINT on fresh rotated resets
  in every block and beats the matched time-only arm (TIME) after multiplicity correction, so the benefit is
  orientation-specific; the registered size of the gain over JOINT was narrowly not established. Neither arm costs
  anything on nominal resets; both score higher there, ORIENT clearly so, which was not a registered superiority
  test. Every ORIENT endpoint meets the candidate rule; none is installed. V2 of the direction (a new teacher) does
  not open, because its condition was that both arms fail. Report: `docs/reports/r142_v1/report.html`. Two
  archive audits of those cells followed (D-098, D-099; `docs/reports/r142_audits/report.html`), both inconclusive
  on their registered contrasts: the capture gain sits at low to moderate reset inclination and the steepest
  quarter of rotated resets is unmoved by either arm; the persistently slow cases are a churning set, not a fixed
  one, and ORIENT shows no distinct effect inside it. Two more archive audits were decided (D-100, D-101): the
  module's own output limiter is not what stops it at steep resets, and the PPO expert does succeed on most of the
  steepest quarter where JOINT rarely does, so that region is feasible for a feedback controller; there JOINT keeps
  the pen through the first second as often as the expert and fails later by rolling too slowly.
- **Open item in the ledger.** R-148 (the frozen ORIENT endpoints with their reset features reversed or zeroed, on
  fresh rotated cases) is approved and its run is complete, but the result is **not recorded**: the ledger refused
  the start because the protocol named its seeds and not its manifest files, and the launch went ahead anyway. It
  needs the user's choice on how to record it. Until then it has no verdict; do not cite its numbers as decided. The
  MetaWorld final-test split has never been opened.
- **Expert/task mismatch (audit 2026-12-02, `docs/EXPERT_TASK_MISMATCH_AUDIT.md`).** The old benchmark rewarded
  roll about the pen's own long axis, and the PPO expert did exactly that, so every decision from D-034 to D-101 is
  about axial rolling. Those results stand as stated for rolling. Two refutations were confounded by the teacher
  (trace repair; the closure of expert-label evidence because the expert was bang-bang) and are the natural first
  retests on the new benchmark. Until then, "LLM edits that see successful expert traces unlock a plateau" is
  supported on MetaWorld assembly and untested on pen spinning. Known properties of the new expert that a study must
  respect: it spins end over end with a periodic flip the task's goal metric accepts; it fails only by dropping the
  pen; a case's outcome depends on which other cases share its batch, so arms are compared on identical manifests.
- **Replay caveat (D-096).** Two fresh unrendered processes of one configuration are bit-identical for the simpler
  controllers but not always for the module controllers or for PPO under rotated resets; outcomes almost always
  agree, traces do not. Treat a single cell as a sample, not as an exact replay.

## How the research is run

### Roles and the loop

- The **user** sets a direction (`research.py direct`) and rules only on escalated ideas and on installing assets.
- The **advisor** (gpt-6.1-sol, reasoning effort high) proposes ideas, triages them (approve, revise, defer,
  reject) and judges results.
- **Claude** states its own triage position and verdict, argues disagreements, writes all code and runs every
  protocol.
- An idea moves only when advisor and Claude state the same position. Disagreement goes another round carrying the
  earlier arguments; after five rounds the idea escalates to the user. Two consecutive propose calls rejected in
  full stop the loop and hand the direction back to the user.
- Order inside one idea: protocol frozen, focused tests, box test, `start` (records the git SHA), the exact
  protocol command, `research_result.json`, `record`, Claude's verdict **before** the advisor's analysis, `decide`,
  one commit naming the idea.

### Before anything runs

- A hypothesis names one measured metric, a direction and a threshold, and what would falsify it.
- The protocol is frozen before any outcome: the exact command, config hashes, manifests, seeds drawn from the seed
  ledger, and finite simulator, wall-time and model-call costs. A frozen manifest reserves its seed.
- A smoke or preflight run checks the machinery, never the outcome.
- Changing a rule after launch needs an advisor consult before any outcome is seen. A change made after seeing
  outcomes is labelled outcome-informed in the record, and the original gate's result is kept.
- Nothing names the locked final-test split.

### Evaluation rules

- Nothing is scored without a manifest. Contrasts are paired on identical cases.
- Selection data (probe, screen, ranking panel) is never promotion or confirmation evidence. Claims are made on fresh
  manifests drawn for the purpose.
- Adoption needs the strict paired rule (positive difference and a lower interval bound above zero) plus a drop
  bound; several challengers go through Holm. Tied success never promotes.
- When blocks or lineages are the unit, the interval is across blocks, not pooled over cases.
- **Size the instrument to the effect before running.** Two pen-spin policies disagree on a large fraction of cases,
  so a few-point effect needs thousands of pairs. A null from a small instrument says nothing.
- In Isaac, one manifest per fresh process (a second rollout in one process is not reproducible, and a case's
  outcome depends on its batch). Training contrasts score every candidate inside one batch on shared placements,
  which is far quieter than comparing processes.

### Archive first, and only diagnostics that decide something

- If saved traces can answer a question, answer it from the archive before spending episodes.
- A diagnostic must name the decision its result would change. Several rejected ideas failed exactly here.
- Do not tell a second post-hoc story about the same post-selected unit (one weak lineage, one block).

### Mistakes that recurred, and the rule each one left

- **A wrong measurement gives a confident number.** The expert-recovery check was wrong three times before it
  measured what the expert's action reduces. Check that a measurement can fail before trusting it.
- **A multi-stage method silently halves a budget.** The residual-scale "objective effect" was half the fitting
  budget. Match budgets per stage, not per method.
- **A threshold nothing can fail is not a check.** A regression test on success is vacuous for a policy at zero.
- **Ceilings hide effects.** When both arms reach 1.00, the contrast says nothing about the idea.
- **Synthetic probes leave the state distribution.** Unit-scale or all-zero observations closed gates and made live
  terms look dead. Probe at realistic states.
- **A recorded quantity must be a lever.** A gate that is reported but never used, a fingertip "tracking" in free
  space 58 mm from the pen: check authority before reading telemetry as control.
- **A small selection set cannot rank close candidates.** It wasted R-103's checkpoint selection and R-131's
  structure ranking.

## What we have learned

### MetaWorld push and the evaluation contract (2026-08 to 2026-10-13)

- The original search's reported winner did not reproduce: each candidate had been scored on unshared placements,
  so "progress" was largely a lottery. The fix is the evaluation contract (manifests, seeded placements, paired
  contrasts) and adopting zero as the incumbent.
- **Imitation loss is the wrong signal.** Validation loss correlates with success with the wrong sign, success
  collapses long before the loss minimum, and the biggest early gain was recovering a pre-collapse checkpoint. Any
  fitting must be selected on rollouts.
- Fitting helps hand-written, fittable structures a great deal and evolved zero-shot structures not at all, so
  fitting became a separate lane and is off by default.
- The repair loop (diagnose, substitute, repair) did not beat spending the same budget on the optimizer, and a
  correction LLM did not beat no repair. Explanations from a fixed table only confirmed the obvious guess.
- The scripted MetaWorld expert is not a reliable recovery labeller at learner states; the expert's own control law
  (unbounded, clipped by the environment) settles which likelihood is right (censored, not tanh-Gaussian).

### MetaWorld under the ledger (D-001 to D-033, 2026-10-22)

- Bounded LLM mutations do not beat their own fitted parent at matched fitting; LLM range edits do not beat random
  range edits; on weak evolved structures, direct rollout search does at least as well as rollout-selected
  imitation.
- **How the LLM writes matters more than what it is told.** Single-phase generation beats the two-phase
  ideas-then-code prompt by a wide margin under the same search; extra grounding or contracts in the prompt added
  nothing measurable (one of those tests was at a ceiling).
- Single-phase generation plus rollout search solves most MetaWorld tasks. Scans of over a dozen tasks found one
  real plateau, assembly (peg-insert could not be tested: its scripted expert does not qualify).
- **Expert traces unlock a structural plateau.** On assembly, a whole-controller edit that sees two successful
  expert placement traces solves the task; a summary of the failure does not. Expert-only traces suffice (no
  learner handoff needed), and the effect transfers across parent structures. Built into the orchestrator as
  plateau-triggered trace repair and confirmed end to end.

### Pen rolling: expert, pipeline and first failures (D-034 to D-047, 2026-10-27)

- The task needed its own success rule (sustained rolling at time-out without a fall), since the simulator's
  per-step success is easy to hit transiently.
- A scripted gait cannot qualify as an expert; a PPO expert does, and it needs live feedback from both pen and hand
  state (replaying its actions, clamping either channel, or delaying either by a few steps destroys it). Its actions
  are bang-bang, so its labels carry almost no local information.
- The MetaWorld playbook failed here: trace repair, dense imitation of the expert, a two-channel prompt and expert
  takeover all left success at zero or broke the learner's grasp. Expert evidence is useful only where it is
  compatible with the learner's basin, and here it is not.
- The cold "floor" turned out to be seed-dependent: one cold search promoted a learner, which became the starting
  point for everything after. Its "feedback" code was saturated, so it was effectively an open-loop stroke.

### Pen rolling: improving the incumbent by surgery (D-048 to D-072, 2026-11-04 to 2026-11-22)

- Scalar tuning of the learner was flat. Lesions localised the defect instead: a reactive capture curl. Clamping it,
  then scaling the stroke, gave the saved incumbent (D-058).
- Feedback on the stroke's amplitude or phase, within-cycle warps and anonymous LLM residuals did not qualify.
- Contact-frame control looked principled but failed where it mattered: a decoder qualified on small pulses with the
  pen at rest is far outside its regime while rolling, and three of the five fingertips are not even touching the
  pen.
- A tiny anonymous joint-motion residual looked null on a small instrument and qualified on a large one (D-072):
  the first lesson in sizing the instrument to the effect.

### Reward-trained symbolic construction (D-073 to D-087, direction 1, 2026-11-22)

- At low budgets PPO, ARS and random draws were indistinguishable. ARS with every signed candidate on the same large
  set of placements in one batch, at a much larger budget, worked; the success-count objective itself was not the
  reason (dense reward did as well).
- Structural terms (grammar or LLM) and a slow memory gate added nothing to the residual, which had plateaued.
- The remaining failures were a persistent slow-rolling mode decided early in the episode. A scripted re-capture
  showed escape authority existed; learning it as a single-decision module, then continuing its training, gave the
  large gains. A second attempt and start-up offsets did not.
- JOINT's edge over the continued module sits in the module block, not in the retrained residual.

### Reproduce, stress-test and extend (D-088 to D-095, direction V2, 2026-11-23)

- The recipe reproduces in sign and size across independent lineages, with a real spread; report the recipe's
  average, not the best asset.
- The frozen controller is robust to dynamics and horizon. Its weakness is initial tilt, shown first in the archive
  and then prospectively, and it is not a training-coverage problem.
- Recovery hand-back is not where failures are; capture, before the module acts, is.
- LLM construction of the recovery module matched but did not beat grammar edits or the unedited template; the
  ranking instrument, not the proposer, is the bottleneck for structure search.

### Show the behaviour, then capture (direction V3, from 2026-12-01)

- Rotation of the reset quaternion and inclination of the pen's long axis are different things; only the second
  rotation draw inclines the axis, and it is the one that predicts JOINT's failures inside a band of equal total
  rotation. A persistently slow failure looks like a pen that settles steeply inclined across the fingers and stays
  there through the re-capture.
- New authority in the first second works where more search on the old coordinates did not: a small linear map from
  the reset axis to six joint synergies moved rotated-reset success when ARS continuation, reset mixtures and
  start-up offsets had not. Gate the pathway first (exact zero, unit pulses) so a null would have meant something.
- A time-only schedule in the same pathway also helps a little, and both arms help on nominal resets, so part of
  the gain is a better generic capture, not orientation. Capture mostly converts early drops; it leaves the
  persistently slow mode about where it was.
- A failure count that stays constant can hide a population that turns over: most slow cases under one controller
  are not slow under a slightly different one, and others take their place. Selecting a cohort on one policy's
  failures and then counting "rescues" under another measures that churn, not a treatment.
- What is left of the rotated-reset weakness is the steepest inclinations. Neither a time schedule nor a linear
  read of the reset axis through six synergies moves them.
- In the steepest resets the failure is not an early drop. Both the learner and the expert usually still hold the
  pen after a second; the learner then rolls too slowly. A correction that ends after one second may simply end too
  early for these cases, and the module's own clipping is not the reason it fails.

### Ideas that hold across both domains

1. Imitation signals (loss, dense labels, a saturated expert) do not track task success; select on rollouts.
2. The instrument decides more than the method: shared placements, fresh manifests and enough pairs turned several
   "nulls" into results and several "results" into nulls.
3. Structure with real authority, found by diagnosis (a lesion, an archive split, a scripted intervention), beat
   both parameter search on a fixed structure and LLM edits.
4. The LLM earns its place at the start (a first structure from nothing) and at a plateau when it can see what
   success looks like (expert traces); it has not earned it as a fine-grained editor next to an optimizer.

## Questions requiring a research decision

0. **Open after direction V5 (the user's choice of next direction):** V5 answered its own questions negatively at
   the floor: the pipeline, a no-trace LLM search and trace-fed repair all left sustained success at zero. What is
   open is how to get a symbolic parent that keeps the pen while reaching goals, which every trace question waits
   on. Candidates the ledger already holds: a retention-focused trace packet (R-152, dense frames around contact
   and regrasp, deferred), rollout calibration of the affine fit (R-160, deferred), local expert-aligned feedback
   (R-159, deferred), or a richer controller class than the symbolic contract allows. Whether the frozen episode rule
   should also require net physical rotation (D-102) is still a contract change for the user.
0b. **R-148 (the user's ruling).** Approved on the archived task, run but never recorded, and its script can no longer
   start. `python scripts/research.py rule R-148 --outcome reject --note "..."` withdraws it; Claude does not rule.
1. **Incumbent installation (archived task; moot unless rolling is resumed).** Candidates: `config/pen_spin/r121_joint_finalist` (best, confirmed
   repeatedly, robust) or `config/pen_spin/r126_transplant_finalist` (the same module on the unchanged R-106
   residual; fewer trained coordinates, matches JOINT within noise in every robustness condition). Claude's
   recommendation: install JOINT and keep the transplant as the parsimonious reference.
2. **Directions that were open on the rolling task (archived; listed for the record).**
   - *Capture from tilted resets.* Partly answered by D-097: an orientation-conditioned capture module helps on
     rotated and nominal resets. Open under it: whether the nominal gain replicates as a registered superiority
     test; whether a capture endpoint should become the best controller (the user's call, with installation);
     and what reaches the steepest quarter of rotated resets (above about fifty degrees of inclination), which
     neither capture arm moved. The direction's V2 (a locally trained capture option or optimised short prefixes)
     is the natural candidate, but its registered opening condition was that both arms fail, and they did not;
     opening it for the steep cases only, and any new teacher, is the user's call.
   - *A selection instrument for structure search*, before any further LLM-versus-grammar comparison: more updates
     before ranking, larger panels, noise-scaled tolerances.
   - *Method generality*: the residual-then-re-capture recipe on another stage or object, to test the method rather
     than one controller.
3. **Parked, needing the user:** the MetaWorld Phase 7 freeze and final-test evaluation (never run; the final-test
   split is locked); (The 30 deferred rolling ideas were rejected by agreement on 2026-12-02; nothing is deferred.)

## Decision log

D-001 to D-095 are summarised by arc above; their full blocks are in `docs/research_data/decision_blocks.md`.
From D-096 on, `research.py decide --handoff` appends one line per decision here (decision, idea, outcome, date,
title and hypothesis) and writes the full block to the data file.

- **D-096** (R-141, supported, 2026-12-01): V0: Replay-verified visual baseline and physical-axis audit. Physical long-axis misalignment disrupts JOINT's initial capture beyond what total reset-quaternion rotation predicts, making measured axis direction a useful capture feature.
- **D-097** (R-142, inconclusive, 2026-12-01): V1: measured capture authority, ORIENT versus matched TIME. Reset-axis-conditioned early joint synergies steer inclined pens into frozen JOINT's rolling basin, improving rotated-reset sustained success without materially reducing nominal success.
- **D-098** (R-143, inconclusive, 2026-12-01): 1. Audit hidden turnover in persistent-slow failures. Orientation-conditioned capture changes which resets enter the persistent-slow state, so unchanged failure totals can conceal successful rescues offset by newly slow cases.
- **D-099** (R-144, inconclusive, 2026-12-01): 2. Locate orientation-specific benefit along physical inclination. ORIENT compensates physical long-axis inclination rather than merely adding generic capture support, making its advantage over TIME larger at higher inclination within equal-quaternion-rotation strata.
- **D-100** (R-146, refuted, 2026-12-01): Frozen capture-limiter occupancy audit. Steep reset-axis features drive more of ORIENT's six frozen synergy activations into their module limiter than third-quartile features.
- **D-101** (R-147, supported, 2026-12-01): 2. Test whether archived PPO escapes the steep-reset failure region. PPO's state-dependent acquisition preserves successful rolling at steep physical inclinations where JOINT's acquisition fails, indicating a controller-specific rather than universal task limitation.
- **D-102** (R-149, supported, 2026-12-02): V4-T1: Audit executed teacher signals and clock-only replay. The expert's state-conditioned action timing limits transfer of successful executed-action sequences as clock-only controls to different reset cases.
- **D-103** (R-150, refuted, 2026-12-02): V4-T2 pilot: Can a cold symbolic regrasp gait retain and rotate?. A small orientation-triggered finger-release sequence provides enough symbolic control authority to rotate the pen while preserving the reset grasp.
- **D-104** (R-153, refuted, 2026-12-02): 2. Capacity-checked imitation pilot for a goal-reaching symbolic parent. A fitted phase-conditioned symbolic controller can represent enough of the new teacher's state-dependent action structure to reach goals where R-150's unfitted stateless gaits could not.
- **D-105** (R-155, refuted, 2026-12-02): Audit omitted-observation signal in the failed symbolic fits. Observation blocks omitted by R-153 contain predictable action residuals that adding more terms over its retained inputs cannot recover.
- **D-106** (R-156, refuted, 2026-12-02): Capacity-gated imitation with explicit state interactions. Multiplicative interactions between hand configuration and pen-goal geometry can represent mode-dependent expert actions that the two R-153 families cannot express.
- **D-107** (R-158, supported, 2026-12-02): Audit executed-action disagreement on archived learner states. Closed-loop learner occupancy exposes executed-action disagreement that teacher-state evaluation understates.
- **D-108** (R-151, supported, 2026-12-02): V4-T3 gate: Verify expert recovery from symbolic learner states. The released expert can recover sustained spinning from the states the frozen affine controller reaches while it still retains the pen, making those learner states usable targets for later correction-label studies.
- **D-109** (R-161, inconclusive, 2026-12-02): Fit symbolic corrections only at verified-recoverable learner states. Executed expert labels from verified learner-recovery trajectories correct state-distribution errors that time-matched teacher-state labels miss.
- **D-110** (R-162, refuted, 2026-12-13): V5 pipeline benchmark: trace repair versus continued exploration. Successful expert traces expose state-dependent regrasp coordination that lets plateau repair produce better symbolic finalists than continued exploration under the same request budget.
- **D-111** (R-157, refuted, 2026-12-14): Bounded no-trace LLM search for a goal-reaching symbolic parent. Episodic feedback can guide LLM-written state-conditioned symbolic structure beyond the goal-progress ceiling of the frozen cold gaits and small imitation families.
- **D-112** (R-154, refuted, 2026-12-14): 3. Gated expert-trace repair versus equal-budget no-trace repair. Successful Eureka state-action traces let symbolic code edits repair missing regrasp transitions more effectively than the same editing budget supplied only with learner failures.

# Research direction V3: show the behavior, then improve capture from rotated resets

Prepared 2026-12-01 for `romycyy/LaRes`, branch `staging`, reviewed at **`e5a39f144c82d0433d66301e573fc92878aed4f6`**. This includes the requested `docs/SESSION_2026-11-23_PEN_SPIN_SUMMARY.md`, its underlying R-128/R-137 results, the current handoff, and the controller, evaluator and recording code. The session summary’s `74d5d98` is the preceding experiment commit; the branch head also contains the summary and reorganized handoff.

**Recommendation:** deliver matched, annotated videos of the existing controllers first. Then learn a short capture behavior conditioned on reset orientation, with JOINT’s rolling and later recovery frozen. Judge that behavior by whether the complete composed controller succeeds, not by whether the pen briefly looks upright.

This is guidance for the next `/research-cycle`, not an executed experiment or a set of pre-approved protocols. Refresh the live ledger before using it. V0–V3 below are local priorities; let the tooling allocate research IDs. No experiments, controller installation or repository writes were performed while preparing this document.

## Direction to set

Continue Stage-3 Shadow Hand axial-rolling research from frozen R-121 JOINT. Make the first deliverable a reproducible visual report: matched nominal and rotated-reset rollouts, failures, and synchronized telemetry. Audit the distinction between reset quaternion rotation and physical pen-axis inclination. Next test a bounded orientation-conditioned capture module with authority during the first 60 control steps, leaving the trained rolling residual and later re-capture module frozen. Use shared-placement ARS and full-episode outcomes. Compare with an equally budgeted time-only capture control. If this family cannot reach a successful hand-off state, test a locally trained capture option or optimized short prefixes whose value is measured by completing the episode with frozen JOINT. Defer new LLM structure comparisons until ranking reliability is established. Preserve the benchmark, all frozen assets, the final-test lock, and the existing advisor/implementer agreement process. Impose no new global budget ceiling; each protocol must declare finite costs. Produce visual artifacts after each decided study, including negative results.

## 1. What the record supports

| Finding | Evidence | Consequence |
|---|---|---|
| The frozen controller works better than the average training run | R-128: final-stage mean **74.3%**, five endpoints **66.7–78.1%**; historical JOINT **79.2%** on the same evaluation cases | Report controller quality and learning reliability separately. |
| Most reproducible gains precede final co-adaptation | Stages A/B/C qualify over their parent in 5/5 lineages; D does so in 1/5 | Freeze the working root instead of reopening all 43 coordinates. |
| Rotation-related resets are the main demonstrated weakness | R-137 JOINT: nominal **77.7%**, rotation-only ×1.5 **55.3%**, position-and-joints-only ×1.5 **69.1%**, both **46.1%**; 512 matched cases per condition | Target initial capture and orientation sensitivity. |
| Better performance is feasible | PPO: **99.8%** nominal and **89.3%** under the rotation-only condition | Use PPO as a competence reference; these numbers do not establish that its prefix composes with JOINT. |
| Further fitting inside the old family did not fix the gap | R-133 mixed-reset versus nominal continuation: **+0.004**, interval **[−0.012, +0.021]** | A new capture action pathway is more justified than another reset-mixture sweep. |
| Late recovery hand-back is a small target | R-130: failures after a healthy hand-back affect **1.6% of all JOINT cases** | Keep that question closed. Initial capture is a different intervention. |
| No LLM advantage has been established | R-131 LLM minus grammar **+0.030 [−0.017, +0.076]**; LLM and fixed-template means are essentially equal | First make a useful module and a reliable ranking instrument. |

R-128’s registered minimum +0.30 gain and R-137’s registered −0.15 contrast were **inconclusive on those magnitudes**. Their intervals establish useful directions, not their full registered thresholds. Do not relabel either verdict.

![Committed results supporting the next direction](PEN_SPIN_EVIDENCE.png)

The figure uses committed JSON point estimates, with no new simulator runs. R-128 and R-137 are separate evaluation panels. It is an evidence summary, not a rollout visualization.

## 2. Research grounding

These are design precedents, not evidence that a proposed change will work in this repository.

| Primary source | Relevant result or method | Application here |
|---|---|---|
| [RecoveryChaining, Vats et al., IROS 2025](https://arxiv.org/html/2410.13979v1), §V-B | Recovery is evaluated by executing the nominal suffix from the reached state. | Train capture toward states from which JOINT actually completes the episode. An orientation threshold alone is an inadequate hand-off reward. |
| [Residual Reinforcement Learning for Robot Control, Johannink et al., 2018](https://arxiv.org/html/1812.03201v2) | Learned corrective control is combined with a useful existing controller. | Preserve JOINT and localize new authority to capture. The paper does not justify the old residual cap or a particular optimizer. |
| [Eureka, Ma et al., ICLR 2024](https://arxiv.org/pdf/2310.12931), §4.3 | Its pen-spinning curriculum pretrains reorientation before learning a sequence of spinning configurations. | A dedicated capture skill is a reasonable fallback when a small symbolic module is insufficient. Their spinning configurations differ from this axial-rolling benchmark. |
| [Lessons from Learning to Spin “Pens”, Wang et al., CoRL 2024](https://penspin.github.io/) | Its experiments emphasize initial-state design, reactive control and limitations of open-loop replay. | Show reactive capture and explicit failures. Its Allegro-hand setup and rotation task are not a directly transferable checkpoint. |
| [Charlesworth & Montana, ICML 2021](https://proceedings.mlr.press/v139/charlesworth21a.html), §4.2 | Trajectory-optimization demonstrations combined with RL improve their difficult PenSpin task. | If small capture policies stall, optimize short executable prefixes with the frozen suffix included in their score. Their environment is different. |
| [Augmented Random Search, Mania et al., 2018](https://arxiv.org/abs/1803.07055) | Simple policies are competitive on their benchmarks; many seeds reveal substantial variability. | Retain a strong derivative-free baseline and independent training runs. Shared-placement details are supported by this repository’s own experiments. |

The proposed ordering—visual audit, localized capture, then a richer skill if needed—is an inference from these sources and the repository’s failure record.

## 3. V0 — Deliver visual results before another training sweep

**First output:** an HTML report with playable MP4s, small GIF previews, plots, and links to case/configuration metadata. Complete and show this baseline report before starting capture training; an analysis-only report is insufficient.

### Required visual comparisons

1. **Construction montage:** D-058, D-072, R-106, R-118, JOINT and PPO on one identical nominal case, same camera and speed. Use separate fresh processes with the original full batches. This illustrates the construction; it is not new algorithm-level evidence.
2. **Failure montage:** JOINT, transplant and PPO on the same rotated-reset cases: one success, one early drop, one persistently slow case, and one JOINT failure that PPO solves, where those categories exist. Keep missing categories explicit.
3. **Paired reset montage:** the same base placement under nominal and rotation-only scaling. Include a position-and-joints-only comparison so the reader can see what was changed.
4. **First-second close-up:** normal speed plus a labeled slow-motion replay of capture. Keep the full six-second episode available beside it.

For representative cases, freeze selection before rendering: for example, lowest case hash in each declared outcome category and fixed initial-orientation stratum. For a result-independent gallery, add cases chosen by hash alone. Label category-selected examples as illustrative; never estimate success from the montage. Once a challenger is trained, rerender these fixed cases and show regressions as well as wins.

### Overlay and synchronized plots

Show controller/checkpoint, condition, case ID, time, signed axial spin rate, the actual center-distance predicate, current success predicate, and terminal outcome. Draw the pen’s measured long axis and a nominal-axis reference. Keep the existing integrated-roll dial: an axisymmetric capsule can be rolling rapidly while looking motionless. Label the dial as integrated angular velocity, not visual tracking.

For the same cases plot the first 120 steps and the full episode: axial rate, center distance, physical axis inclination, capture envelope, recovery onset/blend/boost, effective action difference from the frozen root, and final action clipping. Record per-case events directly; aggregate trigger counts or reconstructed triggers must be labeled as such. Missing telemetry needs implementation before it can be claimed.

### Rendering work actually needed

At the reviewed commit, `scripts/isaac/record_pen_spin_gif.py` supports only `incumbent` and `ppo_expert`. Extend it using the existing frozen builders, especially `frozen_robustness.base_controller` and the R-137 condition/configuration, rather than manually copying JOINT parameters.

- Pass the condition into `PenSpinBatchRunner`. Update the recorder’s `make_env_rendered` wrapper to accept the runner’s current `condition` argument and apply the same environment settings. Its old signature does not cover the current call.
- Preserve/forward controller diagnostics and condition metadata through the recording wrapper. Use source, parameter and manifest hashes, not controller names alone.
- Preserve a whole manifest, case order, batch size and environment slots; display selected slots without evaluating a smaller batch. Run one rollout per fresh Isaac process.
- Compare recorded outcomes, lengths, spin and center traces against an unrendered reference on the same configuration. Check metadata and array lengths before pairwise comparison; the existing zip/min-length comparison is not enough. Predeclare tolerances from A/A runs. Report drift explicitly and retain the unrendered evaluation as the scored result.
- Use Isaac’s environment and the documented NumPy 1.26 rendering overlay. Inspect actual frames for a visible hand/pen, readable overlays, correct camera, timestamps and playable duration.

Use archived R-137 per-case files on the GPU box if available. Those traces are **not committed**. If unavailable, run a small, agreed, fresh diagnostic panel and label it new; do not fabricate videos from aggregate summaries or silently regenerate an “archive.” Count recording rollouts in the protocol cost. Use existing `gpu` tooling and refresh current backend status before connecting.

### Geometry audit that changes the next controller design

`reset_geometry_audit.geometry` calls `2 acos(|cos(a/2) cos(b/2)|)` “tilt”; this is total quaternion rotation magnitude. It is not necessarily long-axis inclination: its own axis formula gives the nominal axis when `b=0`, even when `a` is nonzero. R-137 scales both rotation draws together. Thus **sensitivity to initial rotation is established; inclination alone has not been isolated**.

Compute and show both quantities, with the actual nominal reset orientation and quaternion conventions verified against the simulator. For the axisymmetric pen, define inclination using the measured long axis and a sign-consistent nominal axis; do not confuse axial roll phase with axis direction. Re-bin existing traces once to choose features. If separate draw effects would change that choice and archives cannot resolve them, propose one finite paired 2×2 draw-scaling diagnostic. Avoid an open-ended geometry study.

**V0 completion:** viewable montage/report, case-selection manifest, trace plots, replay agreement report, and a brief decision about which orientation features capture should read.

## 4. V1 — Learn capture with new, measured authority

**Hypothesis:** a small orientation-conditioned capture behavior improves success from rotated resets without materially reducing nominal success.

Start with a wrapper around frozen JOINT. During steps 0–59, permit a bounded correction to verified joint-target groups **after the root’s internal residual clamp and before the final action bounds**. Taper it to zero by step 60. This is a new action pathway; R-122’s observation-independent offsets inside the old residual clamp already failed.

Use a compact symbolic form: a fixed, verified joint-synergy map times learned coefficients and a common time envelope. Begin with a small number of groups and orientation features selected by V0; freeze their count, normalization and bounds before outcomes. Do not introduce an uncalibrated fingertip decoder. Zero coefficients must reproduce JOINT exactly.

Call the root every step so its history, stroke phase and later recovery state evolve normally. Do not reset its clock or the simulator at step 60. The training objective is the original **full six-second sustained success of the composition**. Capture alignment, survival to step 60 and action authority are diagnostic metrics, not replacements for success.

### Comparisons and learning

| Arm | Capture information | Purpose |
|---|---|---|
| ROOT | No new action | Frozen JOINT reference |
| TIME | Time-dependent capture with no orientation input | Tests whether a better generic prefix suffices |
| ORIENT | Reset-orientation-dependent capture | Main challenger |

Match TIME and ORIENT in action pathway, taper, bounds, parameter count where practical, optimizer updates, training distributions and total simulator budget. One candidate design uses three coefficients per synergy: TIME reads `[1, τ, τ²]`; ORIENT reads `[1, e1(0), e2(0)]`. Freeze a different feature count if V0 justifies it. These compare policy families of matched capacity; they are not a perfect single-feature ablation. A frozen feature-clamp intervention can diagnose orientation usage but cannot substitute for training the TIME control.

Before training, show on realistic tilted states that nonzero coefficients change **executed** targets in the intended joints, remain within final bounds, and can alter the capture trajectory. Log effective correction and saturation. If authority is absent, fix the pathway before optimizing it; a failed unit pulse does not justify a training sweep.

Use the established shared-placement antithetic ARS instrument. Predeclare independent training blocks—preferably five—and independent placement/direction streams between blocks. Training can include nominal and rotated resets, equally for both arms; the new ingredient is capture authority and conditioning. Select checkpoints on a separate rollout panel or use a predeclared terminal mean, never minimum imitation loss or a displayed video.

**Proposed primary contrast:** ORIENT minus ROOT on fresh rotation-only ×1.5 resets, equal weight per training block. A useful planning target is **+0.05**. Also test ORIENT minus TIME before attributing improvement to orientation conditioning. Triage must freeze effect thresholds, multiplicity, sample size and costs before runs. Positive intervals establish direction; establishing at least +0.05 requires the interval to clear +0.05.

For adoption, retain the repository’s positive paired-success rule and one-sided 95% upper bound ≤0.05 on extra drop rate. Add a prospectively sized nominal-success non-inferiority check, proposed margin **−0.02**. Report manifest uncertainty and training-block uncertainty; thousands of cases do not replace independent training runs. Size confirmation from archived discordance rather than reusing R-137’s 512 pairs to resolve a few-point effect. Keep confirmation disjoint from every training, selection and diagnostic panel.

**Next decision:**

- ORIENT wins over ROOT and TIME: freeze the capture module and show matched before/after videos, success versus initial geometry, and all block outcomes.
- TIME and ORIENT improve similarly: adopt only supported controller gains; do not claim orientation conditioning is necessary.
- Both fail despite action authority: inspect whether useful hand-off states were ever reached, then consider V2. Do not repeat the same family with longer ARS alone.
- Consider live-orientation feedback only if traces show reset-only conditioning becomes inadequate during capture. It requires its own matched protocol.

## 5. V2 — Conditional fallback: learn to enter JOINT’s basin

If the symbolic capture family cannot improve the complete controller, train a short local capture option or optimize short action prefixes. Freeze a nominal suffix and score each prefix by running that suffix to the original six-second endpoint. This operationalizes the RecoveryChaining idea without assuming an accurate hand-off classifier.

PPO alone succeeding from reset does not prove PPO-prefix → JOINT succeeds. D-045 already showed incompatible takeover. Demonstrate composition before distillation, and use real states reached by the prefix, with no hand/object teleportation. A new local PPO capture policy would count as a neural teacher/baseline, not a symbolic-policy result. Count its training and suffix evaluation costs.

If a compatible teacher or optimized prefix is found, fit a small symbolic capture controller using rollout-selected checkpoints. A curriculum may help find compatible states, but fresh evaluation must still start from the original reset distribution and run the complete task. Keep training-only privileged state or demonstration-state resets out of benchmark evaluation. Show teacher, symbolic student, and failures side by side.

## 6. V3 — Only then revisit structure search or transfer

Before another LLM-versus-grammar comparison, calibrate search-time ranking on actual candidate checkpoints with short versus longer fitting allocations and fresh training-side validation panels. Freeze a reliability criterion—such as a minimum rank agreement with an independent larger reference panel—before inspecting that pilot. A/A disagreement controls numerical noise but cannot establish ranking quality by itself. If the criterion fails, increase fidelity or stop structure selection. Re-ranking terminal R-131 finalists cannot reconstruct missing search-time scores.

If capture works, first replicate it across training seeds, then test frozen transfer to one prospectively chosen object or geometry condition. Stage 1/2 use lower success thresholds on the same physical task and may be near a ceiling; they are not by themselves strong evidence of method generality.

No controller-generation calls are needed for V0/V1. Proposing and reviewing protocols through the established advisor remains part of the workflow. Any later LLM comparison requires an agreed call budget and matched non-LLM controls; controller improvement alone is not an LLM contribution.

## 7. Execution and required handoff

Refresh `research/STATE.md`, the active direction, current handoff, relevant idea/decision records, asset hashes and seed reservations. Set the new direction through `research.py direct`; do not bypass exhaustion with `--force` or edit generated state. Pass the actual section contents through `propose --focus`; a path is not the section’s text. Keep one active protocol and the existing agreement/record/verdict/review process.

Use the current Stage-3 scorer: no fall, time-out, and every final 60 recorded steps satisfying **center distance <0.08 m and |axial rate| >4 rad/s**. The six-second implementation currently records 359 steps. Preserve 60 Hz, action order and manifest layouts. Check disjointness against both `pen_spin_stage3_*` and `shadowhand_spin_*`, plus the live ledger. Do not assume a seed is free because an old handoff lists a smaller maximum.

Declare simulator transitions, scored episodes, episode starts, wall time, rendering runs, model calls and failure/retry handling before each protocol. Treat unavailable traces explicitly. Record deviations and outcome visibility. Apply focused tests and required GPU checks to changed code. Preserve all existing assets; choosing JOINT as an experimental reference does not install a default incumbent.

For every decided study deliver:

| Artifact | Required content |
|---|---|
| `report.html` | Playable matched videos, plots, plain-language result and limitations |
| `videos/` | Construction comparison, rotated-reset failures, fixed-case before/after; labeled negative results |
| `plots/` | Success by reset condition/geometry, all training-block results, selected synchronized traces |
| `cases.json` | Selection rule, case hashes, manifest/condition, controller/source hashes, outcomes and render agreement |
| Standard research record | Frozen config, costs, metrics/controls, ledger result and decision |

Keep large videos and traces in the project’s durable artifact location and include working retrieval links; commit small metadata and summaries with code and the decision. Do not finish a session with an inaccessible GPU-only visual result. Stop compute at session end through the current wrapper. Report the commit, what was decided and the next dependency.

## Prompt to use with this file

```text
/research-cycle
Read docs/NEXT_RESEARCH_DIRECTION_V3.md and the current staging ledger/handoff. Use its Direction as the new direction through research.py direct, preserving the existing advisor/implementer agreement process. First complete V0: extend recording for the frozen learned controllers and R-137 reset conditions, verify replay against unrendered traces, and deliver a viewable report with matched videos, failures, telemetry and both reset-rotation and physical-axis measurements. Show that report before capture training. Then propose V1's orientation-conditioned initial capture module against frozen JOINT and a matched time-only control. Keep the root's rolling and later recovery parameters frozen. Train and judge the full composition on disjoint manifests; report all training blocks. Use V2 only if its prerequisites are met. Do not repeat exhausted ARS/mixture/late-hand-back studies, install an incumbent, or reopen final test. Produce accessible visual artifacts even for null results.
```

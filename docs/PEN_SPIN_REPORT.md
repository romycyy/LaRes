# Expert traces, controller selection and the cost of losing the pen

*An empirical study of symbolic policy repair on ShadowHandSpin*

## Abstract

Can a language model repair a symbolic controller by inspecting successful demonstrations? We tested this question on end-over-end pen spinning from a weak starting controller. In four paired searches, adding expert state-action traces increased mean signed rotation by 2.30 radians per episode and the frequency of drops by 62.6 percentage points. The trace-guided (TRACE) and diagnostics-only (NUMERIC) finalists both scored zero sustained successes. A retrospective audit of all 47 valid proposals found that the ranking rule picked the controller with the most screen drops in every trace-guided search. A separate imitation experiment exposed a related evaluation problem. A controller that explained 92.8% of expert action variance on held-out demonstrations dropped the pen in 88 of 128 cases, compared with 34 for an affine controller that explained 19.2%. Re-ranking the same pool reduced the drop-rate gap by 46.7 points on fresh cases (descriptive 95% interval −125.0 to +31.6), with much less motion and no sustained successes. Only one of three interactive RAX sessions reached submission, leaving formal performance unmeasured. On a separate Unitree free-spin task, a published periodic program passed 109/128 fresh drops, compared with 34 after randomizing its starting phase and zero after holding its first pose. Whether traces help an already competent Eureka controller remains open.

## 1. Task and motivation

In Meta-World assembly [1], a language model shown two successful expert trajectories rewrote three unsuccessful programs. Each rewrite solved 30 of 30 fresh placements, while each corresponding summary-only rewrite solved none (D-030). The integrated pipeline reproduced the direction in two paired runs (D-033). This made trace-guided repair a concrete hypothesis for a task requiring continuous coordination of several fingers.

We used Eureka's released ShadowHandSpin task and neural expert [2] in IsaacGym Preview 4, at Eureka revision `9eee428`. A symbolic policy is executable code that maps the 211-dimensional observation to 20 joint targets clipped to the range from −1 to 1. Each episode has 598 control steps at 60 Hz. The teacher is unavailable to the executing student.

**Sustained success** requires reaching timeout without a drop and receiving at least 60 goal credits in the last 120 steps. The pen drops when its center moves at least 0.24 m from the target position. The intermediate **competence gate** requires at least three goals over the episode and a length of at least 300 steps. A controller can pass that gate and later drop the pen.

**Physical motion** is the time integral of angular velocity projected onto the target spin axis while the pen remains in play. The task advances the goal by 10 degrees on a hit and accepts an equivalent flipped orientation. Among the 113 completed expert calibration episodes in D-102, median goal credit was 10.9 turns and median net physical motion was 3.1 turns. Motion near a drop can contribute to the integral. We therefore report both rotation and retention.

<!-- page -->

## 2. Paired repair from a weak controller

The production pipeline ran three pairs with trace repair enabled or disabled (D-110). All six finalists scored 0/128. The expert scored 118/128. Disabling repair continued exploration, so this experiment alone could not isolate the value of expert information.

To isolate that comparison, three independent searches generated four programs each using numerical feedback. None of their finalists passed the competence gate on any of 128 development cases (D-111). We retained the probe-selected program `L0_r2` as a weak starting point. The planned eligibility threshold was 20% with a positive lower bound against holding still. The resulting experiment tests whether traces can produce initial competence.

**Design (R-154, D-112).** Each of four blocks used a separate 32-case screen. NUMERIC received the task, parent code and parent diagnostics. TRACE also received 16 uniformly spaced state-action frames from each of two successful expert episodes, fixed across blocks. Both arms could rewrite the whole program and received feedback on earlier attempts. Each had six requests to `gpt-6.1-sol` at high reasoning effort, temperature 1, with no parameter fitting. One invalid NUMERIC response consumed a slot. The 48 calls consumed 927,396 NUMERIC and 1,177,144 TRACE tokens. Request counts matched, token costs differed.

The 4,586 simulator episodes comprised 10 expert demonstrations, 256 parent and hold screens, 1,504 candidate screens and 2,816 confirmation episodes. The packet sampled roughly once every 40 steps, or 0.67 seconds. It encoded pen motion, target orientation, joint positions and executed actions. It omitted fingertip forces. Whether temporal resolution or contact information mattered remains open.

One finalist per arm and block ran on the same four fresh 64-case manifests. We held batch order and size fixed because the simulator can produce different outcomes for the same reset in different batches. The table aggregates four finalists per arm. The controls each ran once on the shared 256 cases.

| Controller | Sustained | Gate | At least one goal | Drops | Mean rad |
|---|---:|---:|---:|---:|---:|
| Hold | 0/256 | 0 | 0 | 31 (12.1%) | 0.03 |
| Parent | 0/256 | 0 | 2 | 30 (11.7%) | 1.54 |
| Expert | 235/256 | 235 | 236 | 21 (8.2%) | 17.96 |
| NUMERIC | 0/1,024 | 0 | 12 | 312 (30.5%) | 0.94 |
| TRACE | 0/1,024 | 8 | 88 | 953 (93.1%) | 3.24 |

**Result.** In all four blocks TRACE increased both rotation and drops. Mean paired differences were +2.30 rad (95% interval +0.52 to +4.08) and +62.6 percentage points (+37.3 to +87.9). The gate difference was +0.78 points (−0.90 to +2.46). Intervals use paired block means and a t reference with three degrees of freedom. They are descriptive, conditional on this parent, demonstration packet and reset panel. The four search pairs reused the same 256 resets.

Reaching a goal and keeping the pen separated early. Only 204 of 1,024 TRACE episodes lasted at least 300 steps, compared with 789 NUMERIC episodes. TRACE reached a goal more often, but just eight episodes met both parts of the competence gate.

The planned five-point sustained-success improvement did not appear. All observed differences were zero, so a variance estimate from these four differences cannot establish equivalence or exclude a useful effect elsewhere.

<!-- page -->

## 3. What the selection rule rewarded

The search ranked candidates by sustained success, competence rate, mean signed rotation and mean goals, in that order. It broke exact ties in favor of the earlier request. Retaining the pen to timeout had no separate weight. When the first two measures were tied at zero, a controller could win by spinning the pen briefly and losing it.

**Retrospective screen audit.** We reconstructed the eight choices from all 48 logged requests. The 47 valid programs produced 1,504 screen episodes. Across the four blocks, each TRACE winner had the most drops in its candidate set. In three TRACE blocks all candidates had zero sustained successes and zero gate passes, so rotation decided the winner. In the remaining block a single gate pass decided it. Two NUMERIC winners also had the highest drop count.

| Block | NUMERIC drops | TRACE drops | Drop difference | Rotation difference |
|---|---:|---:|---:|---:|
| 1 | 16/32 | 31/32 | +44.5 pp | +2.31 rad |
| 2 | 7/32 | 27/32 | +55.5 pp | +1.16 rad |
| 3 | 6/32 | 31/32 | +69.5 pp | +1.92 rad |
| 4 | 4/32 | 29/32 | +80.9 pp | +3.81 rad |

Screen counts refer to the selected programs. Confirmation differences are TRACE minus NUMERIC on the 256 common cases. One particularly revealing winner, in block 3, reached no goal on its screen and dropped the pen in 31 cases. Its mean signed rotation of 2.63 rad was enough to win.

![Drops and rotation for all valid proposals](reports/v7/screens.png)

**Sensitivity analysis.** For each arm we first averaged valid candidates within a block and then weighted blocks equally. Mean drops were 15.0% for NUMERIC and 34.8% for TRACE. Among the original winners those rates reached 25.8% and 92.2%. Even the first requests, before any candidate feedback or selection, produced higher TRACE drop rates in all four blocks (67.2% versus 10.2% on average). These data implicate both proposal behavior and ranking. They cannot assign a causal share to either.

We then kept the first two ranking criteria and inserted two tie-breakers before rotation. Prefer more episodes that reach a goal and finish without a drop, then fewer drops overall. This changed two NUMERIC and three TRACE winners. Their screen drop rates fell to 11.7% and 28.1%, while mean rotation fell from 1.04 to 0.14 rad and from 3.45 to 0.73 rad, respectively. We designed this rule after seeing the screens. It may favor inactivity. We tested that concern on a fresh panel below. A second limitation is that later prompts included the current highest-ranked program. Re-ranking a fixed pool cannot reconstruct the proposals that a different feedback history would have produced.

<!-- page -->

## 4. Holding the proposals fixed on fresh cases

We recovered all selected programs and parameter states and verified 28 hashes, including the parent. We froze both rankings before scoring the 13 distinct candidates, parent, hold and expert on four new 64-case batches (seeds 7100–7103). Each controller ran once per batch, with identical order. These 4,096 episodes required no model calls. When both rankings chose the same program, we used the same rows twice in the contrast.

| Block | NUMERIC drops, old → revised | TRACE drops, old → revised | Change in gap |
|---|---:|---:|---:|
| 1 | 125 → 50 | 233 → 27 | −51.17 pp |
| 2 | 91 → 29 | 215 → 215 | +24.22 pp |
| 3 | 73 → 73 | 254 → 44 | −82.03 pp |
| 4 | 40 → 40 | 242 → 43 | −77.73 pp |

Each drop count is out of 256. The TRACE-minus-NUMERIC drop gap fell from 60.1 to 13.4 percentage points. The mean within-block change was **−46.7 points** (descriptive 95% t interval −125.0 to +31.6, three degrees of freedom). In block 2 the TRACE winner stayed fixed as the NUMERIC winner improved, so the gap widened. The four estimates are too variable to establish a consistent reduction across searches.

| Arm and selection | Drops | Gate | Goals | Retained goals | Net turns | Final net | Final absolute |
|---|---:|---:|---:|---:|---:|---:|---:|
| NUMERIC original | 32.1% | 1 | 32 | 22 | 0.177 | 0.098 | 0.430 |
| NUMERIC revised | 18.8% | 1 | 32 | 26 | 0.078 | 0.036 | 0.206 |
| TRACE original | 92.2% | 6 | 124 | 34 | 0.546 | 0.538 | 1.015 |
| TRACE revised | 32.1% | 11 | 155 | 117 | 0.144 | 0.129 | 0.395 |

Each row summarizes 1,024 program-case pairs. Gate and goal counts are totals. Retained goals count credits only on episodes held to timeout. Turns are per-episode means. Final motion covers the last up to 120 active steps, including motion just before a drop. Absolute turns integrate the magnitude of the projected rate.

The revised TRACE winners held the pen through at least one goal and timeout in 81 episodes, up from 17. Yet they moved much less, and three averaged under 0.19 absolute turns in the final window. No consecutive sampled axes reversed by over 90 degrees. This check misses gradual reversals and flips between observations. All 13 candidates, parent and hold had zero sustained successes. The expert scored 240/256.

![Drop rates and signed turns by ranking and block](reports/v7/selection.png)

**Interpretation.** Ranking partly explains why we selected controllers that dropped the pen. Better retention preserved some sparse goal credit but gave up much of the motion. The experiment cannot recover the proposals that different intermediate feedback might have elicited.

<!-- page -->

## 5. Why expert-action prediction gave false confidence

The expert can execute the task. On a separate 256-case panel, it sustained spinning in 238 cases. Replaying a successful action sequence from a different reset succeeded in none and dropped the pen 255 times (D-102). This control cannot distinguish sensitivity to the initial grasp from a need for feedback throughout the episode.

Four hand-written gaits failed to reach a single goal (D-103). Two small fitted families explained 19% and 37% of held-out teacher action variance but never passed the competence gate (D-104). Expanding the original features helped prediction more than exposing omitted inputs (D-105). We then evaluated sparse corrections to the same affine controller on a common 128-case panel (D-106).

| Selected fit | Variance explained | Drops | Mean rad | Gate |
|---|---:|---:|---:|---:|
| Affine | 19.2% | 34/128 | +1.38 | 0/128 |
| Additive correction | 86.3% | 66/128 | −0.67 | 0/128 |
| Interaction correction | 92.8% | 88/128 | −0.47 | 0/128 |

Variance explained equals one minus the clipped action mean squared error divided by the mean per-joint variance of expert actions on held-out episodes. Values correspond to the deployed scales. The additive fit achieved 91.7% at full scale, but rollout selection chose a 0.75 multiplier. The interaction fit used full scale. These comparisons show that better reconstruction did not guarantee better control. They do not isolate a causal effect of increasing model capacity.

**Where predictions broke down.** On 128 interaction-controller episodes, mean absolute action disagreement with the expert was 0.92 on learner states versus 0.12 on time-matched states from 13 held-out teacher episodes (D-107). The fraction of steps above 0.20 differed by 55.6 points (episode bootstrap interval 47.5 to 63.5). Errors concentrated in the opening 100 steps on teacher trajectories. The learner diverged before reaching the steady motion that accounted for much of its high reconstruction score.

**Recovery and correction.** In a separate experiment, the expert replaced the affine learner at step 120. It recovered 79 of the 186 cases still holding the pen, or 79/256 overall, versus 0/256 for affine continuation (D-108). The 42.5% conditional recovery rate excludes 70 cases already lost. On all resets the advantage was 30.9 percentage points (95% interval 25.2 to 36.6). Starting the expert at reset yielded 236/256 successes (92.2%). Its 98.4% rate (183/186) applies only to the subset where the affine controller retained the pen to handover.

The follow-up fit explained 82% of its target distribution but only 15% at handover, below the 80% requirement. The study stopped before any challenger rollout (D-109). These results support partial recoverability. They leave the value of training on learner-state corrections unresolved, a distinction central to interactive imitation learning [3].

**Practical implication.** For a controller that rarely reaches the first turn, report action error during the opening separately from steady motion. Test whether the candidate still holds the object when progress is credited. A low average error over long expert trajectories can obscure the brief transition that determines whether the learner ever reaches those states.

<!-- page -->

## 6. RAX on Eureka, state-observation adaptation

We asked whether an agent could use direct interaction to build a controller. We adapted the RAX container harness [6], replacing DexJoCo images with task text and a 211-value state. An isolated Claude Code workspace could query state, apply up to 32 rows of 20 targets at a time, take notes and rehearse code. Expert data, rewards, simulator internals, prior solutions and confirmation layouts were hidden. Replayed hold and expert actions matched direct execution in separate 64-case parity batches.

The three independent workspaces were configured for Opus 5.5 at xhigh and 32 starts each. Aborted starts and rehearsals counted. A clean rehearsal verified that code ran unattended. The study required freezing all three submissions before scoring any on the 256 Study 1 cases. That requirement was not met.

| Session | Starts | Traces | Drops | Partial | Timeouts | Requests | Usage records | Est. cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 7 | 3 | 1 | 3 | 87 | 86 | $9.47 |
| 2 | 3 | 3 | 2 | 1 | 0 | 27 | 25 | $3.61 |
| 3 | 0 | 0 | — | — | — | 1 | 0 | — |

| Development | Steps | Net turns | Absolute turns | Final net | Final absolute |
|---|---:|---:|---:|---:|---:|
| Session 1 | 2,594 | +0.041 | 0.623 | +0.079 | 0.269 |
| Session 2 | 201 | −0.033 | 0.235 | −0.005 | 0.165 |
| Session 3 | 0 | — | — | — | — |

All ten motion traces earned zero goals, with no observed competence or sustained success. Means include two censored probes. Cost estimates cover 111 usage records across 115 requests. GPU charges are unknown.

**Session 1.** After a CLI update, two GPU startup failures and two permission failures counted against the budget. Larger wrist sweeps ended in a drop on attempt 9. The agent reduced the sweep from ±0.9 to ±0.3 and paused for 60 steps on drift. The submitted rehearsal lasted 598 steps with −0.003 net and 0.057 absolute turns in its last 120 steps. An offline replay of the frozen program matched every recorded action. The original summary labeled attempt 4 a drop. It ended at step 177 with the episode still active and a maximum displacement of 0.070 m, so we count it as partial.

**Sessions 2 and 3.** Two constant-target probes dropped the pen in 8 and 3 steps. A third varied the wrist, middle finger and thumb. A credit error followed by a login failure interrupted the session. The probe closed at 190 steps without a drop. Session 3's first request failed at login. Neither session reached rehearsal or submission.

**Reference outcomes.** On the shared Study 1 cases, hold retained 225/256 and scored four total goals. The expert retained 240/256 and scored 93,284 goals. Each expert timeout met the sustained rule. The original R-154 selections on this panel retained 695/1,024 NUMERIC and 80/1,024 TRACE episodes, with zero sustained successes in either arm.

**Formal outcomes are unmeasured for all three RAX sessions.** No confirmation episodes or matched RAX videos were produced. We cannot compare these development traces with the expert, hold or R-154 on held-out cases. Even a completed comparison would have changed model, interaction and budget together. Tool access alone gives no measure of how well the agent explored.

<!-- page -->

## 7. A periodic positive control on Unitree

Weng [7] reports 913/1,024 successful GPU drops with a 365-byte program. A single noisy measurement of release height and direction chooses the starting tick. Eight 22-joint poses repeat at 120 ms per pose, or 0.96 s per loop. The policy receives no further observations.

The fixed-wrist Unitree hand catches a falling pen in MuJoCo. It must touch the pen, avoid the floor for 60 seconds and accumulate at least 10 effective turns in either direction. The evaluator sums the vertical components of cross products between successive unit pen axes at 200 Hz, takes the magnitude and divides by 2π. Reversals cancel and near-vertical motion counts little. This differs from Eureka's initial grasp, moving goal and final-window credit. Unitree's neural comparator was trained for demonstration tracking with the pen in hand.

**CPU replication.** We verified the pinned policy, evaluator and LFS scene and ran the published command on seeds 845230–845357 with Python 3.12.3, MuJoCo 3.15.0 and NumPy 2.2.6. After that run, we reserved seeds 930000–930127 and evaluated three policies per release. Random phase starts the same loop at a uniform tick drawn independently of the release reading. First pose holds the original first target for the entire trial. All 512 drops made hand contact. There were no solver warnings, model calls or parameter updates.

| CPU panel and policy | Pass | Off floor | Still rotating | Mean turns | Final net | Final absolute |
|---|---:|---:|---:|---:|---:|---:|
| Published, original | 111 | 111 | 111 | 26.704 | −1.032 | 1.201 |
| Fresh, original | 109 | 109 | 109 | 26.213 | −1.028 | 1.198 |
| Fresh, random phase | 34 | 35 | 34 | 8.213 | −1.004 | 1.183 |
| Fresh, first pose | 0 | 75 | 0 | 0.078 | 0.000 | 0.001 |

Counts are out of 128. Mean turns include failures. Final columns average signed and absolute increments summed over seconds 58–60 among retained cases. The separate rotating diagnostic requires retention and at least 0.25 net turns in either direction in that window.

The original gained **58.6 percentage points** over random phase (78 wins, 3 losses, paired 95% interval +49.2 to +68.0) and **85.2 points** over holding (109 wins, 0 losses, +78.9 to +90.6). Percentile intervals resample whole seeds 50,000 times. The starting phase mattered for this loop. Holding the initial target often kept the pen off the floor but produced almost no late motion.

![Command cycle, pen axis and contacts for Unitree seed 930000](reports/v7/cycle.png)

**One successful cycle.** From 58.56 s on seed 930000 the projected axis swept about −182°. The dot marks its positive end. Contact shifted from three fingertips through a gap to thumb and little finger, then included the index finger. Green marks contact. Seventeen of 192 samples had none. Thumb yaw 3 spanned 1.95 rad in the commands. One cycle cannot identify which contacts are essential.

<!-- page -->

## 8. Scope and lessons for program synthesis

**Generation and repair serve different roles.** An earlier Meta-World study found a 69.8-point advantage for a single-pass prompt over a design-then-code prompt under the same numerical search (D-014). The prompts also differed in wording. On push, six bounded mutations averaged two points below their equally fitted parents (D-001). On assembly, whole-program edits with demonstrations succeeded across three parents. These results suggest separating the contributions of proposal generation, numerical optimization and program selection. The Meta-World final-test split remains unopened.

**The earlier hand task measured a different motion.** Our Isaac Lab benchmark rewarded rolling around the pen's long axis. On that task, a residual and a learned re-capture module trained with augmented random search [4] improved mean success from 43.5% to 74.3% across five training lineages (D-088). The historical best achieved 79.2% on the same panel. A matched module search gave 74.3% for LLM edits, 71.3% for grammar edits and 74.2% for the fixed template (D-091). The LLM versus grammar interval spanned −1.7 to +7.6 points. None of these figures estimates end-over-end spinning.

**Relation to prior work.** Code as Policies [5] demonstrates robot control through generated programs. Eureka [2] uses generated rewards to train policies, and we use its released policy as a teacher. RAX [6] lets a coding agent interact with a robot, rehearse and submit an autonomous program. Its DexJoCo results concern different robots, observations and tasks. We measured limited exploration in a state-only adaptation. Its held-out performance remains unknown.

**What the positive control establishes.** A non-neural program can sustain simulated pen spinning in at least one setting. That finding rules out a blanket requirement for neural networks. It leaves open whether a comparable controller exists under Eureka’s exact observations, actuators, goal logic and reset distribution. Conditioning phase on the initial state and representing a repeating sequence are plausible advantages. Agent-directed exploration with batched simulator access might also change which strategies are discovered. The paired ablations test only how the published Unitree controller uses its start and subsequent motion. They cannot explain the cross-task gap.

**Limitations and open questions.** The parent was weak and demonstrations were sparse. Repair of a competent parent was never tested. Teacher action loss, task credit and physical motion measure different things. Repeated cases within four search blocks limit precision. Model and interaction budgets differ, and two RAX sessions were interrupted. The simulator, hand, starting state, time horizon and objective all change between benchmarks. We cannot attribute the differences to policy representation or infer performance on real hardware.

**Conclusion.** Trace access changed the first proposals as well as the eventual trade-off between rotation and drops. The original ranking rewarded transient motion. Holding proposals fixed showed that the ranking amplified the cost in drops, while changing it recovered little of the motion required for sustained spinning. Teacher-state accuracy also gave false confidence when the learner diverged at the start. Direct interaction supplied some evidence about retention, but the interrupted trials cannot establish adequate exploration. The most defensible account is specific to these procedures and their failure modes.

<!-- page -->

## Reproducibility index

The [release guide](reports/v7/README.md) lists commands, revisions, costs and access limits. The [verification script](reports/v7/verify.py) checks the public records without a simulator. The following links separate original evidence from subsequent analyses.

**Historical experiments.** [V4 and V5 study summaries](reports/v5_presentation/data), [manifests](../config/eureka_pen_spin/manifests), [5,738 episode rows](reports/v7/historical.csv) and [trace digests](reports/v7/historical.json) support the selection, imitation and takeover comparisons. The [presentation](reports/v5_presentation/report.html) includes the historical figures and videos.

**V6 Study 1.** The [frozen rankings and hashes](reports/v6/study1/protocol.json), [4,096 episodes and matched replays](reports/v6/study1/README.md) and [selection plot](reports/v7/selection.png) use the fresh 7100–7103 panel.

**V6 Study 2.** The [session 1 checkpoint](reports/v6/study2/README.md) remains intact. The [closure record](reports/v7/rax/README.md) includes the trace correction, timelines, usage, [per-step telemetry](reports/v7/rax/telemetry.csv), and the provider failures that prevented a joint freeze.

**Unitree.** The [CPU replication](reports/v7/unitree/README.md) provides [published rows](reports/v7/unitree/published.jsonl), [fresh panel](reports/v7/unitree/fresh.json), [paired outcomes](reports/v7/unitree/fresh.jsonl), [joint targets and contacts](reports/v7/unitree/cycle.json) and matched clips for [930000](reports/v7/unitree/videos/930000.mp4) and [930001](reports/v7/unitree/videos/930001.mp4). The evaluator, policy and scene digests are in the [protocol](reports/v7/unitree/protocol.json).

## Evidence and references

The historical analysis uses [LaRes revision 468d168](https://github.com/romycyy/LaRes/tree/468d16814b4a2743b301472b61d79d0a980c8348). Decision IDs refer to the [research ledger](https://github.com/romycyy/LaRes/blob/468d16814b4a2743b301472b61d79d0a980c8348/docs/research_data/decision_blocks.md). The [repair records](https://github.com/romycyy/LaRes/blob/468d16814b4a2743b301472b61d79d0a980c8348/docs/reports/v5_presentation/data/r154_repair.json) support the selection audit. They contain screen diagnostics and confirmation summaries. Independent simulator replication also requires the original controller files and parameter states, stored outside Git.

1. Yu et al. [Meta-World](https://arxiv.org/abs/1910.10897). CoRL, 2019.
2. Ma et al. [Eureka](https://arxiv.org/abs/2310.12931). ICLR, 2024.
3. Ross, Gordon and Bagnell. [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). AISTATS, 2011.
4. Mania, Guy and Recht. [Simple Random Search Provides a Competitive Approach to Reinforcement Learning](https://arxiv.org/abs/1803.07055). NeurIPS, 2018.
5. Liang et al. [Code as Policies](https://arxiv.org/abs/2209.07753). arXiv:2209.07753, 2022.
6. Huang et al. [Scaling Online Exploration for Robot Agents](https://arxiv.org/abs/2610.22496). arXiv:2610.22496, 2026.
7. Jiayi Weng. [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). 2026. [Pinned Unitree implementation](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree).

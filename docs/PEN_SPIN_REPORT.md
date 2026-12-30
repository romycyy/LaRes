# Expert traces, controller selection and the cost of losing the pen

*An empirical study of symbolic policy repair on ShadowHandSpin*

## Abstract

Can a language model repair a symbolic controller by inspecting successful demonstrations? We tested this question on end-over-end pen spinning from a weak starting controller. In four paired searches, adding expert state-action traces increased mean signed rotation by 2.30 radians per episode and the frequency of drops by 62.6 percentage points. The trace-guided (TRACE) and diagnostics-only (NUMERIC) finalists both scored zero sustained successes. A retrospective audit of all 47 valid proposals found that the ranking rule picked the controller with the most screen drops in every trace-guided search. A separate imitation experiment exposed a related evaluation problem. A controller that explained 92.8% of expert action variance on held-out demonstrations dropped the pen in 88 of 128 cases, compared with 34 for an affine controller that explained 19.2%. These results identify two ways that apparent progress can diverge from task performance. They leave open whether traces help an already competent controller.

## 1. Task and motivation

In Meta-World assembly [1], a language model shown two successful expert trajectories rewrote three unsuccessful programs. Each rewrite solved 30 of 30 fresh placements, while each corresponding summary-only rewrite solved none (D-030). The integrated pipeline reproduced the direction in two paired runs (D-033). This made trace-guided repair a concrete hypothesis for a task requiring continuous coordination of several fingers.

We used Eureka's released ShadowHandSpin task and neural expert [2] in IsaacGym Preview 4, at Eureka revision `9eee428`. A symbolic policy is executable code that maps the 211-dimensional observation to 20 joint targets clipped to the range from −1 to 1. Each episode has 598 control steps at 60 Hz. The teacher is unavailable to the executing student.

**Sustained success** requires reaching timeout without a drop and receiving at least 60 goal credits in the last 120 steps. The pen drops when its center leaves a 0.24 m radius around the target position. The intermediate **competence gate** requires at least three goals over the episode and a length of at least 300 steps. A controller can pass that gate and later drop the pen.

**Physical motion** is the time integral of angular velocity projected onto the target spin axis while the pen remains in play. The task advances the goal by 10 degrees on a hit and accepts an equivalent flipped orientation. Completed expert episodes averaged 10.9 turns of goal credit and 3.1 net physical turns in D-102. Motion near a drop can contribute to the integral. We therefore report both rotation and retention.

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

<!-- chart -->

**Sensitivity analysis.** For each arm we first averaged valid candidates within a block and then weighted blocks equally. Mean drops were 15.0% for NUMERIC and 34.8% for TRACE. Among the original winners those rates reached 25.8% and 92.2%. Even the first requests, before any candidate feedback or selection, produced higher TRACE drop rates in all four blocks (67.2% versus 10.2% on average). These data implicate both proposal behavior and ranking. They cannot assign a causal share to either.

We then kept the first two ranking criteria and inserted two tie-breakers before rotation. Prefer more episodes that reach a goal and finish without a drop, then fewer drops overall. This changed two NUMERIC and three TRACE winners. Their screen drop rates fell to 11.7% and 28.1%, while mean rotation fell from 1.05 to 0.14 rad and from 3.45 to 0.73 rad, respectively. We designed this rule after seeing the screens. It may favor inactivity. Its performance on fresh cases is unknown. A second limitation is that later prompts included the current highest-ranked program. Re-ranking a fixed pool cannot reconstruct the proposals that a different feedback history would have produced.

<!-- page -->

## 4. Why expert-action prediction gave false confidence

The expert can execute the task. On a separate 256-case panel, it sustained spinning in 238 cases. Replaying a successful action sequence from a different reset succeeded in none and dropped the pen 255 times (D-102). This control cannot distinguish sensitivity to the initial grasp from a need for feedback throughout the episode.

Four hand-written gaits failed to reach a single goal (D-103). Two small fitted families explained 19% and 37% of held-out teacher action variance but never passed the competence gate (D-104). Expanding the original features helped prediction more than exposing omitted inputs (D-105). We then evaluated sparse corrections to the same affine controller on a common 128-case panel (D-106).

| Selected fit | Variance explained | Drops | Mean rad | Gate |
|---|---:|---:|---:|---:|
| Affine | 19.2% | 34/128 | +1.38 | 0/128 |
| Additive correction | 86.3% | 66/128 | −0.67 | 0/128 |
| Interaction correction | 92.8% | 88/128 | −0.47 | 0/128 |

Variance explained equals one minus the clipped action mean squared error divided by the mean per-joint variance of expert actions on held-out episodes. Values correspond to the deployed scales. The additive fit achieved 91.7% at full scale, but rollout selection chose a 0.75 multiplier. The interaction fit used full scale. These comparisons show that better reconstruction did not guarantee better control. They do not isolate a causal effect of increasing model capacity.

**Where predictions broke down.** On 128 interaction-controller episodes, mean absolute action disagreement with the expert was 0.92 on learner states versus 0.12 on time-matched states from 13 held-out teacher episodes (D-107). The fraction of steps above 0.20 differed by 55.6 points (episode bootstrap interval 47.5 to 63.5). Errors concentrated in the opening 100 steps on teacher trajectories. The learner diverged before reaching the steady motion that accounted for much of its high reconstruction score.

**Recovery and correction.** In a separate experiment, the expert replaced the affine learner at step 120. It recovered 79 of the 186 cases still holding the pen, or 79/256 overall, versus 0/256 for affine continuation (D-108). The 42.5% conditional recovery rate excludes 70 cases already lost. On all resets the advantage was 30.9 percentage points (95% interval 25.2 to 36.6). Running the expert from reset succeeded in 98.4% on this panel.

The follow-up fit explained 82% of its target distribution but only 15% at handover, below the 80% requirement. The study stopped before any challenger rollout (D-109). These results support partial recoverability. They leave the value of training on learner-state corrections unresolved, a distinction central to interactive imitation learning [3].

**Practical implication.** For a controller that rarely reaches the first turn, report action error during the opening separately from steady motion. Test whether the candidate still holds the object when progress is credited. A low average error over long expert trajectories can obscure the brief transition that determines whether the learner ever reaches those states.

<!-- page -->

## 5. Scope and lessons for program synthesis

**Generation and repair serve different roles.** An earlier Meta-World study found a 69.8-point advantage for a single-pass prompt over a design-then-code prompt under the same numerical search (D-014). The prompts also differed in wording. On push, six bounded mutations averaged two points below their equally fitted parents (D-001). On assembly, whole-program edits with demonstrations succeeded across three parents. These results suggest separating the contributions of proposal generation, numerical optimization and program selection. The Meta-World final-test split remains unopened.

**The earlier hand task measured a different motion.** Our Isaac Lab benchmark rewarded rolling around the pen's long axis. On that task, a residual and a learned re-capture module trained with augmented random search [4] improved mean success from 43.5% to 74.3% across five training lineages (D-088). The historical best achieved 79.2% on the same panel. A matched module search gave 74.3% for LLM edits, 71.3% for grammar edits and 74.2% for the fixed template (D-091). The LLM versus grammar interval spanned −1.7 to +7.6 points. None of these figures estimates end-over-end spinning. We exclude the unrecorded R-148 run.

**Relation to prior work.** Code as Policies [5] demonstrates robot control through generated programs. Eureka [2] uses generated rewards to train policies, whereas we use its released policy as a teacher. RAX [6] lets a coding agent interact with a robot, rehearse and submit an autonomous program. Its DexJoCo results concern different robots, observations and tasks. A ShadowHandSpin adaptation remains unmeasured.

**Conclusion.** The strongest evidence concerns what this procedure selected. Extra rotation often came with loss of the pen. Better teacher-state fit coexisted with larger errors during execution. Neither observation proves that symbolic policies cannot spin a pen. The most informative next comparison holds the candidate pool fixed and tests whether a retention-aware selector preserves goal progress on unseen resets.

## Evidence and references

This retrospective report uses [LaRes revision 468d168](https://github.com/romycyy/LaRes/tree/468d16814b4a2743b301472b61d79d0a980c8348). Decision IDs refer to the [research ledger](https://github.com/romycyy/LaRes/blob/468d16814b4a2743b301472b61d79d0a980c8348/docs/research_data/decision_blocks.md). The [repair records](https://github.com/romycyy/LaRes/blob/468d16814b4a2743b301472b61d79d0a980c8348/docs/reports/v5_presentation/data/r154_repair.json) support the selection audit. They contain screen diagnostics and confirmation summaries. Independent simulator replication also requires the original controller files and parameter states, stored outside Git.

1. Yu et al. [Meta-World](https://arxiv.org/abs/1910.10897). CoRL, 2019.
2. Ma et al. [Eureka](https://arxiv.org/abs/2310.12931). ICLR, 2024.
3. Ross, Gordon and Bagnell. [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). AISTATS, 2011.
4. Mania, Guy and Recht. [Simple Random Search Provides a Competitive Approach to Reinforcement Learning](https://arxiv.org/abs/1803.07055). NeurIPS, 2018.
5. Liang et al. [Code as Policies](https://arxiv.org/abs/2209.07753). arXiv:2209.07753, 2022.
6. Huang et al. [Scaling Online Exploration for Robot Agents](https://arxiv.org/abs/2610.22496). arXiv:2610.22496, 2026.

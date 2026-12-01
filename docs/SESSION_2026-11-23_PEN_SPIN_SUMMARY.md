# Session summary, 2026-11-23: reproduce, stress-test and extend symbolic recovery

Direction: `docs/NEXT_RESEARCH_DIRECTION_V2.md` (Q1 to Q4). Ideas R-128 to R-140, decisions D-088 to D-095.
Run 2026-11-22 21:48 to 2026-11-23 about 22:00. The loop stopped under its own rule: after D-095 two consecutive
propose calls produced nothing that survived triage (R-138, R-139 and R-140 were rejected by agreement).

## Headline

The R-121 JOINT controller (the incumbent's stroke, a 32-coefficient residual and an 11-parameter re-capture
module, about 0.80 sustained success on Stage-3 pen rolling) holds up as a **controller**: it keeps its success
over 30-second episodes and under ±10-20% changes to the pen's mass, friction, radius and length. The **recipe**
that built it reproduces in sign and size but not in level: five fresh training lineages reach 0.67 to 0.78, and
the historical JOINT (0.79) beats all five. Its one clear weakness is **wider resets, and specifically initial pen
tilt**, which costs JOINT about twice what it costs the PPO expert. Neither training on wider resets nor further
ARS continuation fixed it, and LLM construction of the re-capture module did no better than grammar edits or the
hand-written template.

| Question | Idea | Decision | Result |
|---|---|---|---|
| Q1 Does the recipe reproduce? | R-128 | D-088, inconclusive on +0.30 | Mean JOINT-stage gain over D-072 +0.308 [0.247, 0.370] across five lineages (4 df); stage-D success 0.751 / 0.750 / 0.667 / 0.767 / 0.781 against D-072 0.435 and the historical JOINT 0.792. Stages A to C beat their parent in 5 of 5 lineages; the final JOINT stage beats stage C in 1 of 5. |
| Q2 Is the frozen controller robust? | R-129 | D-089, supported | JOINT at 0.8x friction minus nominal -0.015 [-0.035, +0.005] (margin -0.05). No retention loss to 30 s. Mass / friction / radius / length move it -0.023 to +0.041. **1.5x resets: 0.770 -> 0.486** (-0.281 [-0.331, -0.232]); D-072 -0.141, PPO -0.125. |
| Q3 Is recovery hand-back worth a study? | R-130 | D-090, refuted (archive only) | Failures after a healthy hand-back are 1.6% of JOINT cases against a 6% gate. Q3 closed without a simulation. |
| Q4 Does an LLM construct a better recovery module? | R-131 | D-091, inconclusive | LLM minus grammar +0.030 [-0.017, +0.076] over five blocks at matched 36-update budgets. Fixed template 0.742, grammar 0.713, LLM 0.743; none reaches JOINT (0.801). 20 generation calls, all valid. |
| Follow-up to Q2: train on wider resets | R-133 | D-092, refuted | Mixed minus nominal continuation on fresh 1.5x resets +0.004 [-0.012, +0.021] against a registered +0.08. No endpoint improves on JOINT on either distribution. |
| Follow-up to Q1: why is lineage 2 weak? | R-134 | D-093, refuted (archive only) | No extra rolling gain at the end of recovery support in the weak lineage (-0.037 [-0.064, -0.011] against +0.10). |
| Follow-up to Q2: which reset component? | R-135 | D-094, inconclusive (archive only) | Registered transverse-displacement contrast -0.056 [-0.177, +0.064]. Unregistered, the same in two archives: success falls with initial tilt, 0.81 / 0.59 / 0.38 / 0.16 across tilt quartiles. |
| Prospective tilt test | R-137 | D-095, inconclusive on -0.15 (direction established) | Tilt-only 1.5x minus position-only 1.5x -0.139 [-0.189, -0.089] on 512 identical fresh cases. Against nominal 0.777, JOINT loses 0.225 under tilt only, 0.086 under position only, 0.316 under both. PPO and D-072 lose about 0.10 under tilt only. |

Rejected by agreement (no spend): R-132 (its premise was false: stage-B training never reused a reset table),
R-136 (no search score exists for any frozen R-131 finalist), R-138 (a second post-hoc statistic on the same one
weak lineage), R-139 (a tilt x friction interaction no decision depends on, and too noisy to resolve its own
threshold), R-140 (ranking terminal finalists cannot test search-time selection noise).

## What this session established

1. **Policy robustness and learning reliability are separate claims.** The frozen JOINT is robust to dynamics and
   horizon; the recipe that made it has a between-lineage sd of about 0.04 and the historical lineage was a
   favourable draw. Report the recipe's expected success as about 0.74, not 0.80.
2. **The final JOINT stage is the unreliable one.** The residual (A), the re-capture module (B) and its
   continuation (C) each beat their parent in every lineage; co-adapting the residual (D) did so in one of five.
   This matches D-087 (JOINT's gain sat in the module block, not the residual).
3. **The remaining failure mass is at capture, before the module acts.** R-130's archive split of JOINT's
   failures: 7.8% of cases fail without triggering the re-capture (mostly early drops), 7.2% trigger and roll again
   but are not rolling steadily when support ends, 3.2% trigger and never roll again. Hand-back after a healthy
   re-capture is not the problem.
4. **Initial tilt is the mechanism behind the wide-reset weakness.** Archive audit (R-135), then a prospective test
   that scaled the rotation draws and the position / joint draws separately (R-137). Training on wider resets
   (R-133) did not move it, so it is not a coverage problem inside this controller family.
5. **LLM construction has now failed to beat grammar search twice** (D-077 on residual terms, D-091 on the
   recovery module), both times at matched optimizer budgets. In D-091 neither search arm beat the unedited
   template: the selection instrument (4 updates, 512 placements) cannot rank structures a few points apart.

## Next step

The loop is waiting on the user for two decisions; `propose` refuses until a new direction is set.

1. **Incumbent.** `config/pen_spin/d058_fixed_stroke_incumbent` (0.37) is still the saved incumbent. The qualified
   candidates are `r121_joint_finalist` (0.79-0.80, confirmed four times, robust in R-129) and
   `r126_transplant_finalist` (0.785; the same module on the unchanged R-106 residual, within 0.035 of JOINT in
   every R-129 condition). Recommendation: install JOINT; keep the transplant as the parsimonious reference.
2. **A new direction** (`python scripts/research.py direct "..."`). What the record points at:
   - *Capture from tilted resets.* The one weakness with an identified mechanism. The levers this direction tried
     (more ARS, a reset mixture, start-up offsets, module edits) do not reach it, so it needs new authority in the
     first 60 steps, for example an orientation-conditioned capture behaviour, trained with the shared-placement
     ARS instrument. The PPO expert loses half as much to tilt, so its capture is evidence of what is possible
     (but D-045: expert takeover breaks the learner's grasp).
   - *Selection instrument for structure search.* Before any further LLM-vs-grammar comparison, make ranking
     reliable (more updates before ranking, larger panels, noise-scaled tolerances), since D-091's arms were
     indistinguishable from the template.
   - *Method generality.* Everything since R-103 is one task, one stage, one checkpoint lineage. Running the
     recipe (residual, then a learned re-capture module, on shared-placement ARS) on Stage 1/2 or another object
     tests the method rather than the controller.

## Where the results are stored

| What | Where |
|---|---|
| Decision blocks D-088 to D-095 (all metrics and controls) | `docs/research_data/decision_blocks.md` |
| One idea per file, with triage rounds, protocol, results and verdicts | `research/ideas/R-128.json` to `R-140.json` |
| Generated loop state | `research/STATE.md` |
| Proposals, triage rounds, advisor calls | `research/proposals.jsonl`, `research/triage.jsonl`, `research/llm_calls.jsonl` |
| Per-study summaries (committed, small JSON) | `logs/pen_spin/r128_training_replication`, `r129_frozen_robustness`, `r130_handback_audit`, `r131_module_search`, `r133_reset_mixture`, `r134_stage_b_release`, `r135_reset_geometry`, `r137_tilt_reset` |
| R-128 lineage endpoints | `logs/pen_spin/r128_training_replication/lineage_<k>/endpoints.json` |
| Per-case cells and traces | On the GPU box only, under `~/LaRes/logs/pen_spin/r1XX_<study>/` |
| Frozen controller assets (unchanged this session) | `config/pen_spin/r121_joint_finalist`, `r126_transplant_finalist`, `r118_continue_finalist`, `r116_recovery_finalist`, `r106_success_ars_finalist`, `symbolic_reward_reference`, `d058_fixed_stroke_incumbent` |
| Evaluation manifests (74 new) | `config/manifests/shadowhand_spin_q1_s<seed>.yaml` and `pen_spin_stage3_*` |

Everything is committed on `staging` and pushed (last commit `74d5d98`). The GPU box is stopped.

## Cost

About 10.9 M simulator episode starts (R-128 3.1 M, R-131 4.6 M, R-133 3.0 M, the rest small), roughly 23 hours
of protocol run time on the box, and 20 controller-generation calls (R-131, 49k tokens, inside its agreed 40). Three ideas were
archive-only (R-130, R-134, R-135). Advisor calls are in `research/llm_calls.jsonl`.

## Caveats for the reviewer

- One task, one stage, one simulator. R-128 shows how far one training lineage can mislead: report the recipe's
  spread, not the best asset.
- R-131: a smoke-gate tolerance was amended before any generation (advisor consult `call_00310`; the original
  failed gate is kept), and a first launch died on an implementer bug in the smoke before any generation.
- R-128: a divergence-check bug (a float32 coefficient at its bound) was fixed before any outcome; finished stages
  were reused unchanged.
- R-135's tilt finding was not registered; R-137 is the prospective test of it and established the direction but
  not the registered -0.15 magnitude.
- R-130's per-case trigger is reconstructed from traces; evaluation cells do not record trigger events.
- No final-test split was opened.

## Things that will bite the next session

- A coefficient clipped at its bound is stored as float32 (-0.1000000015); compare to a bound with a tolerance.
- Say whether a budget counts scored episodes or starts (starts are about twice the scored count).
- Q1 manifests are `shadowhand_spin_q1_s<seed>.yaml`, outside the `pen_spin_stage3_*` glob; glob both for
  disjointness.
- With a discrete re-capture, identical slots on the same 512 placements differ by up to 0.045; scale an A/A
  tolerance by sqrt(discordance / cases).
- An evaluation cell does not record how many environments triggered the re-capture.
- `runner.py` imports Isaac at module level; anything a local test needs belongs in `cases.py`.
- A `gpu run` whose ssh session drops leaves the driver running on the box; check `pgrep` before relaunching.

## Code added this session

`lares/envs/isaac_pen_spin/`: `training_replication.py` (R-128), `frozen_robustness.py` (R-129; conditions via
`cases.apply_condition`), `recovery_handback_audit.py` (R-130), `module_language.py` and `module_search.py`
(R-131), `reset_mixture.py` (R-133), `stage_b_release_audit.py` (R-134), `reset_geometry_audit.py` (R-135),
`tilt_reset_robustness.py` (R-137; `cases.scale_placements`). `_call_llm(max_completion_tokens=)` caps a reply.
Tests: `test_training_replication`, `test_frozen_robustness`, `test_recovery_handback_audit`,
`test_module_language`, `test_module_search`, `test_reset_mixture`, `test_archive_followups`.

# V5: Finish the experiment and prepare the presentation

## Goal

Answer V4’s main question: **Do successful expert traces improve LLM-generated symbolic repairs compared with numerical diagnostics alone?** Also measure the current pipeline on Eureka pen spinning.

Deliver a presentation-ready HTML report for December 14, 2026. Live LLM calls and simulator runs below are authorized; use the existing protocol-review workflow without requesting approval again for model spending.

## Starting point

Refresh `staging`, the ledger and GPU status. Read V4, `v4_retry_audit.md`, and R-154/R-157. At reviewed commit `d716e8c`:

- The Eureka expert works and provides informative actions.
- Small imitation families failed; even 93% teacher-action reconstruction did not produce competent control.
- Expert takeover recovered 42.5% of retained learner cases.
- R-161 stopped before rollout. The LLM parent search and TRACE-versus-NUMERIC comparison remain unrun.

Reuse these results. Prioritize the missing experiments over further diagnostics or imitation studies.

## 1. Run the current pipeline

Run `scripts/run_full_evolution.py` using fresh copies of `config/eureka_pen_spin.yaml`, with trace repair enabled and disabled. Start with one paired block; target three independent pairs. Planning budget: 24 controller-model requests, including corrections; verify the actual call paths and freeze costs before launch.

Keep current search settings. Use fresh manifests and separate logs. Evaluate frozen finalists on the same fresh confirmation cases; report every run, not just the best.

**Important:** `--repair disabled` means continued exploration, not diagnostics-only editing of the same parent. This benchmarks the pipeline but does not answer the main question. The 24 parameter draws per structure are numerical search, not 24 LLM proposals.

## 2. Obtain a parent

Use an independently qualified, no-trace parent if available. Otherwise run R-157: three no-trace lineages, four model requests each, **12 total**. Select using separate rollout cases.

Freeze the eligibility rule before evaluation: at least three goals with retention through step 300, using R-153’s 20% eligible-case threshold. Record uncertainty. Do not keep expanding the bootstrap indefinitely.

## 3. Complete TRACE versus NUMERIC

Use the identical frozen parent and failure diagnostics in both arms:

| Arm | Additional evidence |
|---|---|
| NUMERIC | None |
| TRACE | Fixed successful Eureka expert trajectories |

Match model, edit freedom, candidate slots, token limits, parameter-search budget and selection rules. Use four independent paired blocks, six model requests per arm per block: **48 total**, corrections included.

Screen on shared cases. Freeze one finalist per arm/block, then evaluate all finalists on four fresh 64-case manifests. Report block-level TRACE-minus-NUMERIC sustained-success differences with paired uncertainty. The meaningful-effect target is +5 percentage points; report competence, rotation, drops and costs separately.

If no parent qualifies, register the same comparison as a **weak-parent bootstrap pilot** instead of leaving it deferred. If both arms remain at zero, conclude that this allocation failed to escape the floor; repair of a competent parent remains unresolved. Do not claim equivalence from zero observed successes.

## 4. Deliver the presentation

Build `docs/reports/v5_presentation/report.html` immediately from existing evidence; update after each study. Reserve the final 60–90 minutes for evaluation and packaging.

Include:

- Task, research question and pipeline explanation.
- All V4 studies: methods, sample sizes, results and verdicts.
- Graphs of expert versus replay, reconstruction versus rollout behavior, learner-state disagreement, takeover recovery, new pipeline runs and the repair comparison.
- Result tables with uncertainty, failure rates, model calls and simulator costs.
- Matched teacher/parent/challenger videos, including failures.
- A direct answer, limitations and a short presentation script.

Ship a self-contained HTML/ZIP with source JSONs and a reproducible builder. Verify media and links, commit/push results, and return working artifact links.

## Essential controls

Preserve the native Eureka task, released expert, symbolic-only students, frozen success rule and final-test locks. Goal counts are not physical revolutions; report signed rotation and videos alongside them. Use fresh paired manifests, one simulator protocol at a time, and block-level replication. Count failed generations and corrections. Check effective config settings and seed reservations before launch. Clearly label unmeasured, stopped and inconclusive results.

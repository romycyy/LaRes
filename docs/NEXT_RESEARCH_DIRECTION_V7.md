# V7 | Close LaRes: explain the failure, then stop

**Goal:** finish the empirical paper, not develop a new solver. Read `PEN_SPIN_REPORT.md`, [V6](https://github.com/romycyy/LaRes/blob/staging/docs/NEXT_RESEARCH_DIRECTION_V6.md), and the [Study 1](https://github.com/romycyy/LaRes/tree/staging/docs/reports/v6/study1) and [Study 2](https://github.com/romycyy/LaRes/tree/staging/docs/reports/v6/study2) reports. Start from LaRes `3d4aee8` or its verified descendant.

## 1. Complete V6 Study 2

- Preserve session 1 and its frozen bundle. Run independent sessions 2 and 3 with the **original** RAX protocol: same model, task, tools, limits (32 attempts/session), and clean rehearsal requirement. Fix infrastructure only; record deviations. Do not show the agents Weng's solution or prior sessions.
- Freeze all three submissions before evaluating on the original 256 reserved cases in identical batch order. Do not select a winner using held-out results. Archive failures, traces, prompts, costs, hashes, and matched videos.
- Report each session separately: attempted and valid trajectories, sustained success, competence, goals, retention, physical rotation (net and absolute, including final window), drops and cost. Compare descriptively with hold, expert and R-154. This is a system comparison, not a controlled model or representation ablation.
- Session 1: 11 attempts, 7 motion traces, 0 goals in all 7; 3 timeouts, 87 model calls. The final rehearsal retained the pen but had -0.003 net turns in its final 120 steps. These are development observations, not held-out results.

## 2. Bounded independent Unitree reproduction (no training)

Use [Weng's article](https://trinkle23897.github.io/beating-neural-nets/) and [pinned implementation](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree). His 365-byte program uses eight 22-joint poses, each held for 120 ms, repeating every 0.96 s. A one-time observation sets the initial phase. Author-reported success is 913/1,024 in GPU simulation.

- Reproduce the published CPU command on its 128 fixed cases (seeds 845230–845357), using the documented versions and LFS scene. Verify policy, scene and evaluator hashes. CPU and original GPU results are not identical experiments; do not require exact agreement with 89.2%.
- If the baseline runs correctly, reserve a fresh disjoint 128-seed panel **before** looking at its outcomes. Run the original policy and two paired ablations:
  1. Random circular shift of its 48-tick loop, chosen independently of the release observation with fixed per-case RNG. This breaks the initial observation–phase association while preserving the gait.
  2. Hold the original first commanded pose throughout the episode. This removes temporal coordination while preserving the first target.
- Use unchanged physics and pass criterion. Report same-case success differences with paired uncertainty, retention, effective turns, and whether the pen is rotating in the final seconds. Save matched videos for preselected cases, including failures. Inspect one representative successful cycle (joint targets, pen axis and contact transitions).
- Cap: 512 scored drops total (128 published-panel baseline + 3 x 128 fresh-panel episodes), no model calls, no parameter tuning. If the reproduction is blocked or inconsistent, document it rather than expanding budget. Thicker-pen adaptation, new policy discovery, transfer and real-robot claims are out of scope.

This is a positive control on a different task, **not** a head-to-head comparison with Eureka. Weng uses fixed-wrist free spinning, a different hand and simulator, unrestricted spin direction, and a different time horizon and success rule. His Unitree neural comparator is trained for demonstration tracking, not this drop-and-free-spin protocol.

## 3. Finish the paper

Update `PEN_SPIN_REPORT.md` (and its final PDF/Tex if available), preserving the historical evidence and distinctions between experiments. Add:

- **V6 Study 1:** fresh fixed-pool ranking evidence (4,096 episodes, zero new calls). TRACE-minus-NUMERIC drop gap fell by 46.7 pp; descriptive 95% interval [-125.0, +31.6] pp across four blocks. TRACE retention improved while motion fell. All 13 candidates scored zero sustained successes; expert 240/256. Ranking partly explains selection, not the earlier proposal process or future search.
- **V6 Study 2:** all three frozen RAX outcomes, timelines, model/simulator costs and limitations. Report failures honestly, even if all are zero. Distinguish clean rehearsal from task success. If blocked, report unmeasured results rather than inventing them.
- **Unitree positive control:** reproduction and ablations, task/interface comparison, and a compact diagram of the cyclic trajectory. Separate the author's measurements from ours. Discuss phase conditioning, temporal representation and batched, agent-directed exploration as hypotheses, not established causes of the cross-benchmark gap. Cite Weng and RAX; retain Eureka and other existing references.
- **Synthesis:** trace access changed proposal behavior and rotation/drop trade-offs; ranking could select transient progress; teacher-state fit did not guarantee closed-loop competence; direct interaction alone is not evidence of adequate exploration. A successful non-neural periodic controller elsewhere rules out a blanket claim that pen spinning requires neural networks. It does not prove such a controller exists for our exact Eureka task.
- **Limitations/open questions:** weak parent, sparse demonstrations, action/goal metric mismatch, model/budget differences, simulator/hand differences, no competent-parent repair test, no causal claim about representation, no real-world validation. Keep the Meta-World final-test split locked and exclude R-148.

Add a final reproducibility index with frozen revisions, per-study manifests, episode rows, plots, videos, policies/hashes (subject to release permissions), and commands. Audit the abstract, tables and conclusion against the source evidence.

## Stop condition

Once the two V6 sessions, held-out evaluation, bounded reproduction (or documented blocker), and final research summary are complete, **close LaRes**. Do not launch more symbolic search, train a new expert, retest deferred ideas, or implement a new agentic framework.

Follow-up project (not V7): autonomous coding agents that design their own controller representation, objective and numerical search algorithm; compare reactive, periodic and hybrid policies using batched simulator access and matched budgets. Start with Unitree as a positive control, then return to Eureka without changing its original evaluation.

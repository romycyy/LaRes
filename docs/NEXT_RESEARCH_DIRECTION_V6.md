# V6 | Close the symbolic pen-spinning study

Run two studies, release the evidence and stop. Start from [LaRes 468d168](https://github.com/romycyy/LaRes/tree/468d16814b4a2743b301472b61d79d0a980c8348). Neither study has run.

## 1. Does ranking favor controllers that drop the pen?

All four TRACE winners had the most screen drops in their block. Across valid TRACE candidates the mean was 34.8%. Among winners it was 92.2%.

Run `python audit_repair.py` from the repo root. Recover the original program and parameter files under `logs/eureka_pen_spin/` on the experiment machine. The script checks all 28 hashes against the committed R-154 records. If files are missing, keep this analysis retrospective. Do not regenerate missing candidates.

Freeze two rankings on the original 32-case screens. Both maximize sustained count, then competence. The original breaks ties by mean signed rotation, then goals. The revised rule first prefers more episodes with a goal and no drop at timeout, then fewer drops, then the original tie-breakers. Exact ties go to the earliest request.

| Block | NUMERIC original → revised | TRACE original → revised |
|---|---|---|
| b0 | r2 → r0 | r5 → r4 |
| b1 | r1 → r0 | r4 → r4 |
| b2 | r3 → r3 | r0 → r4 |
| b3 | r1 → r1 | r0 → r5 |

Evaluate 13 distinct controllers plus parent, hold and expert on four new 64-case manifests with `qualification.run_cell`. Use fresh output paths. **4,096 episodes, zero new model calls.**

Primary outcome is the within-block change in the TRACE minus NUMERIC drop-rate gap, revised minus original. Report both arms. A smaller gap with preserved goal progress implicates ranking. Fewer drops with less progress is a trade-off. This tests selection on fixed proposals. Earlier feedback and future search behavior remain untested.

## 2. Can RAX learn sustained spinning through interaction?

Port the [official DexJoCo container harness at 3ed12c9](https://github.com/robot-agent-exploration/rax/tree/3ed12c905dfdd011be682157ade56c3ec5a31578) using its [backend guide](https://github.com/robot-agent-exploration/rax/blob/3ed12c905dfdd011be682157ade56c3ec5a31578/docs/ARCHITECTURE.md#adding-a-simulator-backend) and [paper §10.6](https://arxiv.org/html/2610.22496). Label it **RAX on Eureka, state-observation adaptation**.

1. Register `services/eureka_spin/benchmark.py` in `services/benchmarks.py`. Keep IsaacGym in a separate process. Expose status, observations and bounded action steps through the robot service. Use LaRes’s 211 observations, 20 normalized targets, 60 Hz and 598 steps. Replace DexJoCo RGB-D and goal images with task text and the state schema. Disclose this change.
2. Verify hold and expert parity against direct execution on identical batches outside the agent workspace. Check action order, clipping, timing, termination, goals and physical rotation before spending model calls.
3. Run **three independent sessions, at most 32 exploration episodes each**, counting rehearsals and aborted starts. Use one Claude Code agent with Opus 5.5 at xhigh as in the paper if available. Record substitutions. Start each workspace empty of task solutions. Allow probing, notes and code edits. Hide expert data, rewards, simulator internals, LaRes policies and test layouts.
4. Require clean unattended rehearsal and submission. Freeze every program before revealing confirmation results. Evaluate code alone on the same 256 cases as study 1 with isolated per-case state. Keep failures, scoring invalid submissions as zero success with missing behavioral metrics. Maximum 96 exploration and 768 formal episodes plus parity checks.
5. Show each session’s timeline of probes, feedback, regrasp attempts and submissions. Render matched expert, hold, TRACE, NUMERIC and RAX videos on preselected cases. Report costs separately. Different model, interaction and program budgets limit this to a system comparison.

## Release and stop

- Register protocols and reserve fresh disjoint seeds before scoring. Preserve batch order and size. Keep the Meta-World final split locked. Run one simulator protocol at a time.
- Preserve success as timeout without a drop and at least 60 goals in the final 120 steps. Competence means three or more total goals and length at least 300. Report goals with full retention, drop time, survival at 60/120/300/598, signed rotation and tail rotation. Inspect flips and stalled motion.
- Publish all four paired block differences, descriptive intervals and each RAX session. Archive episode rows, videos, manifests, prompts, costs, hashes and reproduction commands. Check release permissions.
- Stop after these studies. Report blocked work as unmeasured. Defer R-152, R-159, R-160 and R-161 follow-up. Exclude unrecorded R-148. Leave repair from competence unresolved unless an independently qualified parent is tested in a new trial.

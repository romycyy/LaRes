# V6 Study 1 | Does ranking favor controllers that drop the pen?

The revised rule reduced the mean TRACE minus NUMERIC drop-rate gap by **46.7 percentage points**. The gap narrowed in three blocks and widened in one. Across four blocks the descriptive 95% Student-t interval for the change was −125.0 to +31.6 points. Its width reflects the small number of blocks.

| Block | Original NUMERIC | Original TRACE | Revised NUMERIC | Revised TRACE | Change in gap (pp) |
|---|---:|---:|---:|---:|---:|
| b0 | 48.83% | 91.02% | 19.53% | 10.55% | −51.17 |
| b1 | 35.55% | 83.98% | 11.33% | 83.98% | +24.22 |
| b2 | 28.52% | 99.22% | 28.52% | 17.19% | −82.03 |
| b3 | 15.63% | 94.53% | 15.63% | 16.80% | −77.73 |
| Mean | 32.13% | 92.19% | 18.75% | 32.13% | −46.68 |

The original rule selected high-drop TRACE controllers. In b1 both rules selected the same TRACE controller while NUMERIC improved. This explains the wider gap there.

| Arm and rule | Goals per episode | Goals credited only with full retention | Signed turns | Signed turns in last 120 active steps | Absolute turns in last 120 active steps |
|---|---:|---:|---:|---:|---:|
| NUMERIC original | 0.031 | 0.021 | 0.177 | 0.098 | 0.430 |
| NUMERIC revised | 0.031 | 0.025 | 0.078 | 0.036 | 0.206 |
| TRACE original | 0.121 | 0.033 | 0.546 | 0.538 | 1.015 |
| TRACE revised | 0.151 | 0.114 | 0.144 | 0.129 | 0.395 |

The revised TRACE selection retained more goal credit with substantially less physical motion. Three revised TRACE winners averaged less than 0.19 absolute turns in their last 120 active steps, consistent with stalled motion. No consecutive sampled pen axes reversed by more than 90 degrees. This check can miss flips between samples or gradual reversals. Dropped episodes contribute their last active steps to these motion diagnostics.

All 13 candidates, the parent and hold scored zero sustained successes. The expert achieved 240/256. Sustained success requires timeout without a drop and at least 60 goals in the last 120 steps. Competence requires at least three goals and length at least 300. The [controller results](summary.json) include competence, mean drop step, survival at 60/120/300/598 and motion diagnostics.

## Design and reproduction

The [protocol](protocol.json) records the 28 verified hashes, rankings, batch order inputs and manifest digests. The original 32-case screens ranked sustained count, competence, mean signed rotation and mean goals. The revised rule inserted cases with a goal and full retention, then fewer drops, before rotation. Exact ties favored earlier requests. The comparison holds proposals fixed. It leaves earlier feedback and future search behavior untested.

Each controller ran in four separate 64-case batches on fresh seeds 7100–7103. The 4,096 episodes used zero new model calls. The archive includes the 64 cell files, four manifests and [per-case motion diagnostics](motion.json). Raw traces and original controller files remain on the experiment machine. This release contains derived measurements and hashes, with no third-party checkpoints, simulator assets or generated policy sources.

From the repository root, reproduce the tables and verify manifest hashes, case order and success labels with Python 3.10 or later.

```sh
python docs/reports/v6/study1/analyze.py
```

On the experiment machine with the original R-154 logs and LaRes environments, the audit and fresh evaluation commands are below. Use an unused output path and preserve the original snapshot for replication. The trace analysis checks all 64 trace digests.

```sh
source .venv-metaworld/bin/activate
python audit_repair.py
python audit_repair.py --run logs/eureka_pen_spin/v6_rank
python docs/reports/v6/study1/analyze.py --root logs/eureka_pen_spin/v6_rank --traces
source ~/isaacgym_env/bin/activate
python docs/reports/v6/study1/render.py
```

## Matched videos

The first case of seed 7100 was reserved before scoring. These camera replays use the full 64-case batch. Each replay matched the recorded length, goal count and signed rotation. The translucent pen marks the target.

- Expert · 598 steps, 392 goals, +3.275 turns. [MP4](videos/expert/v6_confirmation-0000.mp4)
- Hold · 598 steps, 0 goals, -0.010 turns. [MP4](videos/hold/v6_confirmation-0000.mp4)
- b0_trace_r5 · 28 steps, 0 goals, -0.194 turns. [MP4](videos/b0_trace_r5/v6_confirmation-0000.mp4)
- b0_trace_r4 · 598 steps, 1 goals, +0.144 turns. [MP4](videos/b0_trace_r4/v6_confirmation-0000.mp4)
- b0_numeric_r2 · 598 steps, 0 goals, -0.274 turns. [MP4](videos/b0_numeric_r2/v6_confirmation-0000.mp4)
- b0_numeric_r0 · 598 steps, 0 goals, -0.167 turns. [MP4](videos/b0_numeric_r0/v6_confirmation-0000.mp4)

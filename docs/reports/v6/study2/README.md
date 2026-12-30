# V6 Study 2 | RAX on Eureka, state-observation adaptation

## Session 1 · December 30, 2026

**The submitted controller retained the pen for 598 steps and scored zero goals in its unattended rehearsal.** The pen rotated −0.003 net turns in the final 120 steps. Even counting motion in both directions, it accumulated only 0.057 turns during that window.

The agent used 11 of 32 attempts. Seven produced motion traces, three reached timeout, and all seven scored zero goals. The remaining four attempts failed before motion. The controller passed the clean rehearsal requirement and the harness froze its exact bundle.

**Formal results are pending.** Sessions 2 and 3 have yet to run. V6 requires all three programs to be frozen before scoring on the 256 held-out cases. These observations describe exploration and rehearsal only. [V6 protocol](../../../NEXT_RESEARCH_DIRECTION_V6.md)

## What changed during exploration

After the pen fell during the larger wrist sweeps in attempt 9, the agent reduced the sweep amplitude from ±0.9 to ±0.3 and added a 60-step hold when the pen drifted. The next probe and the submitted rehearsal both reached timeout. Each attempt used a different layout, so these observations alone cannot establish the effect of that change.

The target was sustained spinning, defined as retention through timeout with at least 60 goals in the final 120 steps. Competence required three goals and at least 300 steps. No recorded run met either threshold.

| Attempt | Mode | Outcome | Steps | Goals | Signed turns | Last 120 signed | Last 120 absolute |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | interactive | GPU startup error | — | — | — | — | — |
| 2 | interactive | GPU startup error | — | — | — | — | — |
| 3 | interactive | drop | 298 | 0 | -0.085 | -0.043 | 0.384 |
| 4 | interactive | drop | 177 | 0 | 0.048 | -0.010 | 0.270 |
| 5 | interactive | timeout | 598 | 0 | -0.015 | 0.002 | 0.325 |
| 6 | rehearsal | Permission error | — | — | — | — | — |
| 7 | rehearsal | Permission error | — | — | — | — | — |
| 8 | rehearsal | drop | 6 | 0 | 0.335 | 0.335 | 0.335 |
| 9 | rehearsal | drop | 319 | 0 | 0.189 | 0.270 | 0.452 |
| 10 | interactive | timeout | 598 | 0 | -0.089 | -0.002 | 0.057 |
| 11 | rehearsal | timeout | 598 | 0 | -0.100 | -0.003 | 0.057 |

I integrated the measured angular velocity about the spin axis at 60 Hz. The final window uses up to 120 active steps, including the last steps before a drop. Absolute turns sum the magnitudes of those samples. Missing motion measurements appear as dashes. The [episode data](session1.json) include seeds, trace hashes, bundle hashes, and token usage.

## Execution and cost

Claude Code ran on the GPU server with Opus 5.5 at xhigh in an offline CPU container. The adaptation replaced RGB-D and goal images with task text and 211 state values. The robot service accepted 20 normalized targets at 60 Hz. Before exploration, hold and expert action replays matched the direct traces on two 64-case batches. [Pinned RAX harness](https://github.com/robot-agent-exploration/rax/tree/3ed12c905dfdd011be682157ade56c3ec5a31578) · [Task and schema](TASK.md) · [Opening prompt](START_PROMPT.md)

The first API request required a newer Claude Code version, so I updated the server from 2.1.270 to 2.1.358. Two attempts failed because the GPU UUID changed after a restart. Two more failed because the rehearsal container could not read the runtime. I corrected the device binding and directory permissions, then resumed the same session. All four failures counted against the budget.

The relay recorded 87 calls and 86 usage records. The estimated model cost was **$9.47** for those records. GPU charges are separate and unmeasured. [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

I verified the submitted controller against the frozen bundle and qualifying rehearsal. The public report contains derived measurements and hashes. The raw traces, private logs and controller source remain in the local archive.

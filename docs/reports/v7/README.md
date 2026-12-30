# LaRes final reproducibility guide

LaRes closed on 2026-12-30 under [V7](../../NEXT_RESEARCH_DIRECTION_V7.md). Read the [paper](../../PEN_SPIN_REPORT.md), [PDF](../../PEN_SPIN_REPORT.pdf) or [XeLaTeX source](../../PEN_SPIN_REPORT.tex). No further experiments are scheduled. The Meta-World final split stayed locked. R-148 contributes no evidence. No new teacher, search, transfer experiment or follow-up framework was started.

## Evidence by revision

| Revision | Scope | Public record |
|---|---|---|
| [468d168](https://github.com/romycyy/LaRes/tree/468d168) | D-001 through D-112, historical tasks and endpoint definitions | [Decisions](../../research_data/decision_blocks.md), [V4 and V5 data](../v5_presentation/data/), [presentation and media](../v5_presentation/report.html), [manifest directory](../../../config/eureka_pen_spin/manifests/) |
| [2ac2010](https://github.com/romycyy/LaRes/tree/2ac2010), [4b8d926](https://github.com/romycyy/LaRes/tree/4b8d926) | V6 Study 1 | [Commands and six videos](../v6/study1/README.md), [28 controller hashes, rankings and four manifests](../v6/study1/protocol.json), [64 batch files](../v6/study1/), [motion](../v6/study1/motion.json), [summary](../v6/study1/summary.json) |
| [3d4aee8](https://github.com/romycyy/LaRes/tree/3d4aee8), [f292169](https://github.com/romycyy/LaRes/tree/f292169) | Checkpoint and the previously local files preserved before continuation | [Session 1](../v6/study2/README.md), [RAX overlay, parity and protocol](../../../scripts/rax_v6/), [original paper](https://github.com/romycyy/LaRes/blob/f292169/docs/PEN_SPIN_REPORT.md) |
| [4ecc550](https://github.com/romycyy/LaRes/tree/4ecc550), [edde0a4](https://github.com/romycyy/LaRes/tree/edde0a4) | Study 2 continuation, pre-scoring checks and blocker | [Reserved layouts](rax/manifests/), [prompt digests](rax/prompt.sha256), [events and commands](rax/README.md), [all motion steps](rax/telemetry.csv), [controls and missing scores](rax/summary.json) |
| [cbcc395](https://github.com/romycyy/LaRes/tree/cbcc395) | Additional historical audit | [5,738 rows](historical.csv), [cell and trace hashes](historical.json), [all candidates](screens.png), [fixed-pool results](selection.png) |
| [75f3076](https://github.com/romycyy/LaRes/tree/75f3076), [fb0bef3](https://github.com/romycyy/LaRes/tree/fb0bef3) | Verified CPU baseline, then fresh panel reservation and paired results | [Methods, videos and commands](unitree/README.md), [policy, scene and scorer hashes](unitree/protocol.json), [published](unitree/published.jsonl) and [paired](unitree/fresh.jsonl) rows, [cycle](cycle.png), [playback poses](unitree/poses/) |

Historical rows include all 4,586 R-154 episodes, 384 D-106 development cases and 768 D-108 episodes. Each CSV row joins to the original filename, digest and manifest ID by cell. Within a cell, rows retain manifest order. The analysis-only export command on a machine with the complete archive is `python docs/reports/v7/historical.py logs/eureka_pen_spin` in a clean output copy without historical.csv or historical.json. Public verification uses the existing files. Matching hashes do not grant access to the private R-154 sources, parameter states, raw simulator traces, expert checkpoint, trial workspaces or credentials. Unitree uses [Weng's pinned source](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree). RAX uses [the pinned container harness](https://github.com/robot-agent-exploration/rax/tree/3ed12c905dfdd011be682157ade56c3ec5a31578).

## Costs, deviations and interpretation

- V6 Study 1 was already complete. We verified all 28 recovered program and state hashes on the experiment host, rechecked the 4,096 released episodes and extracted full absolute motion for 40 control batches. No simulation or new model calls were required.
- RAX sessions 1–3 consumed 11, 3 and 0 starts. Of 115 relay requests, 111 yielded usage records worth an estimated $13.09 at session 1 rates. V7 added 28 requests, 25 usage records ($3.61) and 201 active simulator steps. Four missing usage records across the three trials prevent exact billing. Session 3 produced no measured model output. The provider failures prevented two submissions. The original reserved set was never sent to a RAX controller. No success was imputed for the 768 unmeasured episodes. The preflight replay used saved development observations only. The 64-case formal evaluator remains unvalidated live.
- Unitree used 128 published and 384 fresh scored drops. This exhausted the 512-drop cap with no model calls. Diagnostics and renders used the original trajectories. The CPU runs consumed 613.83 wall seconds combined. Details and measured CPU times are in the [study report](unitree/README.md).
- The experiment host was initially stopped. EC2 recorded launch at 13:32:05 UTC and a stop request at 14:15:11 UTC, a 43 min 06 s interval including setup and CPU evaluation. The instance was confirmed stopped at 14:21:58 UTC. Instance billing was unavailable. During a system update, nine large pip download-cache bodies were temporarily moved to instance storage and restored with checksums verified before shutdown. Local Git connections timed out during preparation. We used the experiment host for network access and Linux CPU dependencies. Archive inspection initially assumed that a reserved formal phase implied evaluation, that every result included an episode number, and that interrupted trials contained a submission field. The harness reserves the phase when closing exploration, rehearsal rows use chronological order, and stopped trials may omit submission entirely. These reader fixes affected no trials.
- Corrections concern D-102 medians, D-108 denominators, the original NUMERIC screen mean (1.044815 rad rounds to 1.04) and incomplete probes. In D-108 the expert succeeded in 236 of 256 from reset, including 183 of the 186 where the learner survived to handover. For RAX, a partial trace contributes motion up to its stop, without a terminal outcome. The original session 1 record remains unchanged.

## Public verification

Run from the repository root with Python 3.10+ and NumPy 2.2.6. The checks read released files only. They compare rankings, hashes, batch order, episode labels, historical denominators, unit conversions, RAX usage and partial probes, Unitree paired uncertainty and the paper sources. [SHA256SUMS](SHA256SUMS) covers the report and primary release inputs, including videos.

```sh
python docs/reports/v7/verify.py
shasum -a 256 -c docs/reports/v7/SHA256SUMS
```

Rebuild the plots in a separate environment with Matplotlib 3.7.1 and NumPy 1.26.4. For the PDF use XeLaTeX with TeX Gyre and Latin Modern fonts. The checksums describe the released bytes. Renderer versions and PDF timestamps can change regenerated files.

```sh
python docs/reports/v7/plots.py
python docs/reports/v7/paper.py
cd docs
xelatex -halt-on-error PEN_SPIN_REPORT.tex
xelatex -halt-on-error PEN_SPIN_REPORT.tex
```

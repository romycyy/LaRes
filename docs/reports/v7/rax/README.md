# RAX on Eureka, state-observation adaptation

**Blocked at the three-submission requirement.** One clean submission, two interrupted trials, zero formal episodes. The [pre-scoring plan](PROTOCOL.md) requires a joint freeze. A provider interruption produces no evaluated submission. The invalid-program rule would apply to a submitted program that failed execution. No RAX confirmation score, comparative effect or matched RAX video can be reported.

## Development only

| Session | Starts / 32 | Motion | Steps | Drops / partial / timeout | Calls / usage | Estimated USD | UTC, Dec 30 |
|---|---:|---:|---:|---|---|---:|---|
| [1](development1.json) | 11 | 7 | 2,594 | 3 / 1 / 3 | 87 / 86 | 9.47 | 02:23–03:11 |
| [2](development2.json) | 3 | 3 | 201 | 2 / 1 / 0 | 27 / 25 | 3.61 | 13:34–14:00 |
| [3](development3.json) | 0 | 0 | 0 | — | 1 / 0 | — | 14:00–14:01 |

All ten motion records had zero goals. Neither competence nor sustained success was observed. Two traces stopped before an endpoint, so eight have known terminal outcomes. “Retained” in the files requires observed timeout. Each attempt counts once even if startup failed. Estimates apply session 1's recorded rates to available token counters only. They omit four requests without usage records. Zero recorded tokens in session 3 means no usage observation. Simulator billing was unavailable. [Parity](../../../../scripts/rax_v6/README.md) is separate and was not rerun.

| Session | Net | Absolute | Final net | Final absolute | Mean drop step | Length ≥60 / 120 / 300 / 598 |
|---|---:|---:|---:|---:|---:|---|
| 1 | +0.041 | 0.623 | +0.079 | 0.269 | 207.7 | 6 / 6 / 4 / 3 |
| 2 | −0.033 | 0.235 | −0.005 | 0.165 | 5.5 | 1 / 1 / 0 / 0 |
| 3 | — | — | — | — | — | — |

Unweighted means of the seven and three observed traces, including prefixes. Turns integrate projected angular velocity over 60 Hz steps. Final windows end at the last observed step and cover at most 120 steps. No adjacent observed axes reversed by more than 90 degrees. The [telemetry](telemetry.csv) records every measured step. The [summary](summary.json) includes Study 1 controls on the reserved cases for context only.

### Timeline and deviations

1. [Session 1](../../v6/study2/) used Claude Code 2.1.358 after a version rejection. Two simulator starts and two rehearsal permissions failed. Probes 3–5 varied wrist and finger commands. Rehearsals 8–9 ended after 6 and 319 steps. The agent reduced the wrist sweep and paused it on drift. Attempt 10 and the submitted rehearsal held to timeout. The last rehearsal moved −0.100 net and 0.342 absolute turns, with −0.003 net and 0.057 absolute at the end. Our [offline SDK replay](check1.json) matched all 598 clipped actions on the saved pre-action observations. No simulator was used for this check.
2. Session 2 used the same CLI, Opus 5.5 at xhigh, preserved image, limits, tasks and tools. Constant targets on seeds 7332 and 7333 preceded drops at steps 8 and 3. On 7334, 57 distinct targets varied the wrist, middle finger and thumb. The relay reported insufficient credit, then a login error on automatic retry. The operator stop closed the 190-step probe. No rehearsal, verified regrasp or submission followed.
3. Session 3 independently started with the same configuration and a fresh workspace. The first request reported a login error before any usage record, probe, rehearsal or submission. Both failed launchers were stopped through the official harness to prevent repeated failed requests. The exact cause of the login errors is unknown. No substitutions, replacement sessions or extra starts.

**Correction to the preserved session 1 report.** Attempt 4 ended at step 177 with the service reporting an active episode and maximum center distance 0.0701 m. The earlier drop label conflated noncompletion with a fall. Session 2 attempt 3 likewise ended early at a maximum of 0.0843 m. Both are censored. Known drops crossed 0.24 m.

### Provenance

The [overlay](../../../../scripts/rax_v6/) and [pinned source](https://github.com/robot-agent-exploration/rax/tree/3ed12c905dfdd011be682157ade56c3ec5a31578) reconstruct the interface. The [prompt hashes](prompt.sha256) matched across sessions 2 and 3, including session 1's [opening](../../v6/study2/START_PROMPT.md) and [task](../../v6/study2/TASK.md). All three previews verified empty code and memory directories. Each trial ran in a distinct offline workspace. The registered hold/expert batch checks are independent of all agent episodes.

The private operator archives under `~/rax-v6-host/runtime/auto-research` have suffixes `dd22ad6e16`, `d20eec0280`, `0e7f77c1d4` in order. They hold original logs, conversations, workspaces and full traces. Only derived measurements, prompts or their hashes, and code digests are released. Keep all credentials and private bundles outside Git.

The following commands document execution on the configured host. Use the existing trial's operator input and the configured provider environment. The historical trials are closed.

```sh
cd ~/rax-v6-host
umask 022
export LARES_ROOT="$HOME/LaRes" PATH="$HOME/.local/bin:$PATH"
bash scripts/start_auto_research_agent.sh --config "$trial/operator-input.json" --non-interactive
bash scripts/stop_auto_research_agent.sh --config "$trial/operator-input.json"
```

The stop command applied only to the interrupted trials in V7. To verify the archive, use the private directories as arguments to `archive.py`. The copy used for `trace_rows.py` has subdirectories session1 through session3. Public aggregation requires Python 3.10+ only.

```sh
python scripts/rax_v6/archive.py "$trial"
python scripts/rax_v6/trace_rows.py logs/eureka_pen_spin/v6_rax
python scripts/rax_v6/control_motion.py
python scripts/rax_v6/release.py | diff - docs/reports/v7/rax/summary.json
```

The first three commands need NumPy and private files. The third checks the trace hashes for 40 earlier batches before extracting absolute turns. The new formal runner's live path has never been exercised. Its missing joint freeze is intentional.

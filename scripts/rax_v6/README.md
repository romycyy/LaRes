# RAX on Eureka, state-observation adaptation

The experiment uses the official [DexJoCo container harness](https://github.com/robot-agent-exploration/rax/tree/3ed12c905dfdd011be682157ade56c3ec5a31578) with an overlay. Its original Apache 2.0 license and notices stay in the upstream checkout. The host has Python 3.12, the simulator runs in the existing IsaacGym Python 3.8 environment, and the offline CPU image uses Python 3.12. The image uses CPU builds of PyTorch 2.7.0 and torchvision 0.22.0 with setuptools 80.9.0 to fit the host disk. The upstream builder's extra index was changed from cu128 to cpu. The agent still has no GPU or network.

## Progress

The [protocol](protocol.json) reserves 32 layouts for each session. The [parity report](parity.json) compares direct hold and expert reference traces with the private simulator RPC batch on seed 7200. Each actor ran 64 cases with the original order and batch size. The test replays the direct actions in chunks of up to 32, exercises clipping by extending saturated targets, and checks exact observations, executed actions, goals, lengths, completion, distances and signed angular velocities. The first hold RPC attempt failed when the server tried to write its trace during disconnect. After the fix, both comparisons passed. These checks are separate from exploration.

The three workspace previews passed the upstream validation. Session 1 ended with a frozen submission on 2026-12-30. Sessions 2 and 3 remain unused. The interactive adapter refuses formal requests until an independent isolated batch evaluator is available and all three programs are frozen.

### Session 1

Claude Code ran on the GPU host in the offline container with Opus 5.5 at xhigh. The first API request rejected Claude Code 2.1.270. The server update to 2.1.358 resolved this. The same session resumed after a GPU UUID change and a rehearsal sandbox permission failure. The backend now resolves the current GPU on a single-T4 host and records the configured and actual UUIDs. The launcher uses umask 022 for readable sandbox directories inside the private trial root. The RAX checkpoint freezes the submission and defers scoring.

| Attempts | Outcome |
|---|---|
| 1–2 | Simulator startup failed on the old GPU UUID |
| 3–5 | Interactive probes ended at steps 298, 177 and 598 |
| 6–7 | Rehearsal runtime permission errors before motion |
| 8–9 | Clean rehearsals ended at steps 6 and 319 |
| 10 | Interactive probe reached step 598 |
| 11 | Clean unattended rehearsal reached step 598 with full retention and zero goals |

All 11 starts counted, leaving 21 unused. The submitted bundle's SHA-256 is `e1fd9169cd71eb04886539b4fc95153183ed4dde00d1c3c9117fdce707df658c`. The trusted supervisor verified that exact bundle against the clean rehearsal. There were zero formal episodes. Local evidence is under `logs/eureka_pen_spin/v6_rax/session1`. The relay recorded 87 calls and 86 usage records. The estimate for those records is $9.47 using [Anthropic's Opus 5.5 rates](https://platform.claude.com/docs/en/about-claude/pricing), excluding GPU charges.

## Reproduction

On the GPU machine, the pinned source archive has SHA-256 `2ff79e98bca6f9d02b2ea50ccb18cbfb701783f1026a961bfe49f3e5a7b596bb`. Use a fresh checkout and run from the LaRes root. Preparation requires a fresh output directory and reserves the seeds before the direct runs.

```sh
export LARES_ROOT="$PWD"
python scripts/rax_v6/install.py ~/rax-v6-host
.venv-metaworld/bin/python scripts/rax_v6/prepare.py
cd ~/rax-v6-host
export PYTHONPATH="$PWD:$LARES_ROOT"
export GPU_UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
runtime/envs/host/bin/python "$LARES_ROOT/scripts/rax_v6/parity.py"
```

The official operator configurations are under `~/rax-v6-host/runtime/auto-research`. The following commands reproduce configuration and preview validation after installing the host dependencies and building the CPU image. Run the configuration loop only on a fresh installation.

```sh
for seed in 7300 7332 7364; do
  runtime/envs/host/bin/python scripts/configure_auto_research.py \
    --benchmark eureka_spin --task eureka_spin --agent-cli claude \
    --agent-provider anthropic --agent-effort xhigh --sim-gpu 0 \
    --episodes 32 --workspace-gib 1 --recording-gib 1 --exploration-start-seed "$seed"
done
runtime/envs/host/bin/python "$LARES_ROOT/scripts/rax_v6/verify.py"
```

## V7 closure

The subsequent trials stopped on provider errors. The [V7 record](../../docs/reports/v7/rax/README.md) supersedes the progress section. Only one program was frozen. The isolated evaluator was exercised against recorded session 1 states only. Its 64-case live path remains untested. No formal scores or camera replays were produced.

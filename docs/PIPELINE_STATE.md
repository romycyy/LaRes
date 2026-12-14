# LaRes pipeline: current structure and what has been established (2026-11-09; code notes updated 2026-11-19; pen-spin benchmark replaced 2026-12-02)

**2026-12-02:** the pen-spin benchmark is now Eureka's end-over-end `ShadowHandSpin` task and released expert in
IsaacGym (§6.1). The Isaac Lab stack that scored axial rolling, with every study built on it (R-038 to R-148), moved to
`deprecated/` (§6.2). Dated notes in §3 that name `isaac_pen_spin`, `run_shadowhand_spin_stages.py` or `protocols.py`
describe that archived code.

This is the one document to read first. It describes the pipeline as it exists on `staging` at commit `613fa84`, and
separates what has been **verified** from what is only **built**, **assumed** or **open**. It covers 91 research ideas
(R-001 to R-091) and 63 decisions (D-001 to D-063); R-092 to R-096 and D-064 to D-068 (2026-11-20) are in section 6.4b,
R-097 onward (2026-11-21, the no-LLM incumbent-residual direction) in section 6.4c, and the capture module of
direction V3 (R-141, R-142; 2026-12-01) in section 6.4d.

Authoritative sources, in order (if this file disagrees with them, they win):

1. The research ledger: `research/ideas/R-*.json`, `research/decisions.jsonl`, `research/triage.jsonl`.
2. Each run's `logs/<run>/research_result.json` and `summary.json` (logs are gitignored; they live locally and on the box).
3. The decision blocks in `docs/research_data/decision_blocks.md` (`RESEARCH_HANDOFF.md` holds the ideas and process).
4. `CLAUDE.md`, the operating manual: commands, contracts and the things that will bite you.
5. Session summaries: `docs/SESSION_2026-10-27_PEN_SPIN_SUMMARY.md`, `docs/SESSION_2026-11-04_PEN_SPIN_SUMMARY.md`,
   `docs/SESSION_2026-11-22_PEN_SPIN_SUMMARY.md`, `docs/SESSION_2026-11-23_PEN_SPIN_SUMMARY.md`,
   `docs/SESSION_2026-12-01_PEN_SPIN_SUMMARY.md`.

Older plans and progress files are in `docs/deprecated/` (index below). Code docstrings still cite `spec.md` (FR-*, AC-*)
and `debug_spec.md` (Stages A to F, D1 to D11). Both files are now in `docs/deprecated/`.

---

## 1. The idea in one paragraph

An LLM (gpt-6.1-sol, `reasoning_effort: high`, temperature 1) writes **symbolic policies**: small PyTorch classes with
named, range-bounded parameters and no neural-network modules. They read the observation only through named fields.
Every policy is scored on frozen **evaluation manifests**, never on ad hoc episodes. A candidate replaces the
incumbent only by a **strict paired promotion rule**. Every attempt, including code that never compiled, is recorded with
lineage, LLM-call ledger entries, hashes and resources. Above this sits a **research ledger**. The research loop is run
by an advisor LLM and Claude, who must agree on each step. The user sets the direction. The pipeline runs on two task
families:

| Family | Simulator | Status |
|---|---|---|
| MetaWorld manipulation (push, pick-place, 8 easy tasks, 6 hard tasks) | MuJoCo, MetaWorld 3.0 (task names stay `-v2`) | **Solved for this recipe** except where noted (§5) |
| Shadow Hand pen spinning (end over end; Eureka's task and expert) | IsaacGym Preview 4, Eureka's env unchanged | **Benchmark qualified 2026-12-02** (expert 0.918); every symbolic and LLM-written controller so far at 0 sustained success (§6.1, V5) |
| Shadow Hand axial rolling (the former "pen spinning") | Isaac Lab, vendored env | **Archived 2026-12-02** (§6.2) |

---

## 2. Core contracts (verified by tests; unchanged since October)

### 2.1 The `SymbolicPolicy` contract (`lares/core/symbolic_policy.py`)

A generated policy must:

- be `class GeneratedPolicy(SymbolicPolicy)`, constructed as `(obs_dim, action_dim)`;
- return `(mean, std)` from `forward(obs)`, both `(batch, action_dim)`, with `std = self.fixed_std(mean)`. The action
  scale is fixed (`fixed_action_scale`, default 0.1), and a parameter that only moves the scale is rejected;
- read the observation only with `self.obs_field(obs, "<name>")`. An AST check rejects raw slicing,
  `narrow` and `split`;
- contain no `nn.Linear`/`Conv`/`LSTM`/... modules;
- declare `get_param_ranges()` for every parameter, with each initial value inside its range. `clip_params()` runs
  after every gradient step;
- keep rows independent (no batch coupling) and respond to every `required` schema field;
- if it has a phase gate, write `g = self.record_gate("name", g)` and use the returned `g`. A gate whose forced value
  never changes the action fails as `GATE_NOT_A_LEVER`.

**Observation schemas** (`lares/core/obs_schema.py`): `get_obs_schema(env_id)` raises for unknown tasks.
`check_against_env` compares positions against the simulator. Schemas exist for the MetaWorld tasks in §5 and the 211-d
Eureka pen-spin layout (`Eureka-ShadowHandSpin-v0`). The active schema is thread-local
(`obs_schema._LOCAL`).

**Validator** (`lares/core/policy_validator.py`): `validate_policy` collects every defect with a stable category.
Categories include raw indexing, forbidden modules, phantom or undeclared parameters, inverted ranges, out-of-range
initial values, shapes, non-finite output, `std <= 0`, batch coupling, insensitivity, gate misuse and serialisation.
It probes at several observation scales. `tests/test_generate_policy.py` is the harness appended to generated source
and run as a subprocess. Do not run it directly.

### 2.2 Generation (`lares/core/policy_generation.py`, `lares/search/generation.py`)

- **Flow:** format prompt → LLM call → extract code block → find `class GeneratedPolicy` → subprocess harness must print
  `Success!` → `exec` in-process → `validate()`. Failures go back to the LLM as **one linked correction per slot**,
  never an outer retry (`_correct_until_valid`, shared by the per-idea implementer, the single-phase exploration and
  the trace-repair slot). The slot validator writes the harness's one-row `data.pkl` itself. Only the class is kept,
  so module-level constants in a reply are dropped. `generate_candidates` is the only entry point; the legacy
  `get_symbolic_policies` single-phase path was removed on 2026-11-09.
- **Two generators:**
  - *Single-phase*: write code directly. **Established better:** +0.698 [+0.395, +1.000] over two-phase on push
    (D-014). Since then it is the generator every exploration study uses.
  - *Two-phase*: JSON `PolicyIdea`s, then implementations. It scored 0.00 untrained on every block.
- **Provenance:** slot and attempt ids (`gen<g>_cand<s>_a<k>`) are allocated before any call. Every call is one
  `LLMCallLedger` entry in `<log_dir>/llm_calls.jsonl`, with hashed prompt and response files.
- **Concurrency:** generation is serial in the orchestrator. The archived axial-roll block studies ran per-(block, arm)
  generation on worker threads (`deprecated/lares/envs/isaac_pen_spin/llm_pool.py`); a new multi-block study should
  copy that pattern (LLM calls were 89% of R-054's wall time).

### 2.3 The evaluation contract (`lares/eval/`)

- **Manifests.** An `EvaluationManifest` is an ordered, immutable list of `EpisodeCase`s: task placement, reset seed
  and policy seed. Pools come from `MT1(env_id, seed=S)` (MetaWorld) or from pool seeds through `cases.py` (pen spin).
  Every reset must name its case: `env_wrapper.reset()` with no argument raises.
- **Committed splits** (`config/manifests/`): push-v2 train (150 cases, seeds 1000-1002), development (50, seed 2000)
  and **final_test** (100, seeds 3000-3001), disjoint by placement hash. Pen-spin manifests are
  `config/eureka_pen_spin/manifests/eureka_pen_spin_<role>_s<seed>.yaml`; the archived axial-roll ones
  (`pen_spin_stage<k>_*`, `shadowhand_spin_q1_*`) stay in `config/manifests/` because their seeds stay spent.
- **Roles inside a development manifest.** Screen: cases 0-9. Promotion set: cases 10-39 (`manifest.slice`). Probe:
  the tail. `check_manifest_isolation` refuses any overlap.
- **Promotion rule** (`lares/eval/promotion.py`, `lares/eval/stats.py`): a challenger replaces the incumbent only if
  its paired success difference on the promotion set is **> 0 and the lower bound of the paired Student-t 95% interval
  is > 0**. Tied success never promotes. Several challengers are Holm-corrected. The starting incumbent is the null
  policy at 0.00.
- **Final-test lock** (`lares/eval/freeze.py`): `evaluate_manifest` refuses the `final_test` split unless a
  `final_test_session` is open on a complete `FreezeRecord`. **The final-test split has never been opened.** Phase 7
  (freeze plus final test) is still blocked.
- **Seed ledger** (`config/experiment_seed_ledger.jsonl`, `lares/utils/seeds.py`). A seed that has been looked at is
  spent. A frozen manifest *reserves* its seed for the idea that names it. New protocols take seeds above the highest
  spent one (4702 is the latest).

### 2.4 Records, archive and feedback (`lares/search/`)

- `ExperimentRecord` is written for every attempt (`<log_dir>/experiments/`). Evaluated records must carry a code
  hash, manifest ids, action mode, objective config, hashed state, a `ResourceLedger` and a verified reconstruction.
- The archive keeps three slots: most robust, simplest competitive and most behaviourally distinct. Intervention
  results can never fill a slot.
- `feedback.py` builds the generator's evidence block: two differing parents, the population table, per-episode
  geometry and errors. `scripts/summarise_experiments.py` rebuilds the search summary from records alone.

---

## 3. The orchestrator (`scripts/run_full_evolution.py` → `lares/core/training_pipeline.py`)

`EvolutionOrchestrator.run()` is the only orchestrator. Per generation:

```
generate candidates (single- or two-phase, lanes)        -> GeneratedCandidate with lineage
  for each valid candidate:
     zero_shot report (declared initial values)           <- always evaluated
     [optional] fit (fit_policy_with_objective)           <- OFF by default (bc_steps: 0)
     screen on cases 0-9 (success, else top-k by progress)
  best screened challenger -> promotion set (10-39) -> strict paired rule -> incumbent or not
  records, screening.json, incumbents.json, feedback for next generation
```

Configured plans that change this skeleton:

| Plan | Config | Status |
|---|---|---|
| Baseline: 1 generation × 9 unseeded zero-shot candidates | `config/run_full_evolution.yaml` | gpt-5.6-sol 0.333; gpt-6.1-sol **0.000** (two-phase generator) |
| Two-lane: 6 fittable mutations of seed-bank parents + 3 explorations | `config/two_lane_search.yaml`, `_v2` | Live. Saturates push at 1.00 (D-015); children ≈ parents (D-001) |
| Plateau-triggered trace repair: two slots; if all 24 search candidates score 0 probe successes, edit the best failed one with expert traces | `config/assembly_two_lane_repair.yaml`, `config/eureka_pen_spin.yaml` | **Works on assembly-v2** (D-032, D-033). Failed on axial rolling (D-038, D-047). **Never run on Eureka pen spinning** |
| Simulator-only pen-spin studies (`--study expert_qualification`) | `scripts/run_eureka_pen_spin.py`, `config/eureka_pen_spin.yaml` | See §6.1 |

**"24-candidate search"** means one generated structure plus independent rollout search over its declared parameter
ranges: 24 parameter draws, each scored on the probe, with the winner taken to promotion. From R-017 on this has been
the standard treatment for a generated structure.

Built but **off the main path** (kept, tested, used only by specific plans):

- **Fitting** (`lares/fitting/`): five objectives with execution contracts, four optimizers, a frozen 18-structure bank
  and ground-truth expert phases. The orchestrator's fitter and the two-lane plan use them.
- **RL fine-tuning** (`rl_finetune`, GRPO): not an orchestrator stage at all (the orchestrator has no `rl_iterations`;
  `load_config` refuses a nonzero one and the key may be omitted). No entry point calls it, or the legacy
  `behavioral_cloning`, since the BC+GRPO smoke stages of `run_shadowhand_spin_stages.py` were archived on 2026-11-15;
  both stay in `training_pipeline.py` because `tests/test_training_pipeline.py` and two other test files exercise them.

**Simplified on 2026-11-09** (`/simplify` pass over the live tree; behaviour, recorded formats and episode order
unchanged; every live test passes): one generation front-end (`llm_evolution(plan=...)`) and one orchestrator
construction (`run_full_evolution.orchestrator_from_config`); the orchestrator lost eight constructor arguments nothing
passed; `record_episode_gif` runs the shared `run_episode`; one correction loop in generation; the research seed scan is
memoised per process (a `research.py` command went from about 23 s to about 1 s locally); `ObsSchema.field` is a dict
lookup; child processes are spawned with `cli.self_argv`; every ledger goes through `lares/utils/jsonl.py`; dead entry
points and package re-exports were deleted (list in `CLAUDE.md`, "Added 2026-11-09"). The pen-spin study modules share
their prologue through `protocols.py` / `cases.py` / `block_study.py` (see §9).

**Refined on 2026-11-14** (third pass; findings from six Opus reviewers, because the OpenAI account had no credit and
the planned gpt-6.1-sol review never ran; behaviour, recorded formats, prompts, child argv, episode order and RNG use
unchanged; an Isaac replay of the incumbent on the R-081 fresh manifest was bit-identical, 80 cases, 35 successes):

- *Defects fixed.* `_call_llm` used to retry any error up to 1000 times and then call `exit()`, so a spent credit
  balance looped for hours and ended with status 0. It now retries only rate-limit, connection and 5xx errors
  (`_LLM_MAX_ATTEMPTS` = 8, exponential backoff capped at 60 s) and raises `RuntimeError` on anything else. The
  validation-harness subprocess has a 600 s cap (`VALIDATION_TIMEOUT_S`); a timeout is a harness failure and gets the
  slot's one correction. A NaN output is reported once as `NON_FINITE`, not also as batch coupling or irreproducible
  telemetry. `manifest_pool_seeds([])` scans nothing instead of the whole repo. Pen-spin manifests are checked for
  disjointness before they are written, not after. `gpu sync` deletes files that were removed or archived locally (45 stale files, including
  archived tests, were still on the box and ran under `gpu test`).
- *One copy each.* `training_pipeline._rank_cleared` (challenger ranking), `EvolutionOrchestrator._score_on_promotion_set`
  and `_finish_plateau_log`; `obs_schema._register_scaffold_schemas` (both 177-d layouts);
  `run_full_evolution._save_best`; `dense_fit.build_policy(obs_dim=, action_dim=)` (the one pen-spin policy rebuild: the
  Isaac child, a saved incumbent, a reloaded generation, the residual); `protocols.in_play` / `actions_match` (the seven
  studies' offline identity gates); `learner_recovery.make_learner(protocol_cfg, transform=None)` / `learner_source` (the
  frozen learner, used by nine study modules); `block_study.started` / `arm_needs_generation` / `parent_like` /
  `screen_best` in the four LLM block studies. `block_study.make_slot_generator` no longer writes a second `data.pkl`.
- *Removed as dead.* `seeds.seed_conflicts` / `reserve_seeds` / `clear_manifest_cache`, `plateau_trigger(already_fired=)`,
  three unused `PlateauRepairPlan` fields, the orchestrator's `plateau_log` and `run_manifest_ref`,
  `pipeline_backend.make_temp_stream`, `cases.split_placement`, `protocols._child`, unused `max_steps` parameters and
  aliases in the study modules.
- *Considered and left alone:* the repeated fitted screen when the fitted state equals the initial state (it is part of
  the recorded resource accounting), dead `behavioral_cloning` arguments, and merging the generation front-end's two
  prompt-setup blocks.

**Archived on 2026-11-15:** the BC + GRPO smoke stages that `scripts/run_shadowhand_spin_stages.py` ran when called
with no `--study` (scripted dataset, legacy BC, GRPO, a toy policy, its own GIF recorder and evaluator) and their only
dependency, `IsaacLabSingleEnvAdapter`. They are `deprecated/scripts/run_shadowhand_spin_stages.py`,
`deprecated/lares/envs/isaac_lab_adapter.py` and `deprecated/config/shadowhand_spin_smoke.yaml`. The live script is now
only the `--study` / `--research-protocol` dispatcher (599 → 165 lines) and refuses a bare call;
`lares/envs/isaac_lab_adapter.py` keeps the app launch and close helpers every Isaac child uses;
`config/shadowhand_spin_stages.yaml` keeps `isaaclab_root`, `device` and an unchanged `research_protocols` block. This
also removes the fourth copy of the rollout loop. Checked on the box: all live tests pass, and the R-044 expert cell
replayed through the slimmed script is identical to the archived one (40 cases, 39 successes).

**GPT review on 2026-11-19** (the round the 2026-11-14 pass could not run: six packets of live source to gpt-6.1-sol,
`reasoning_effort: high`, 284,509 tokens, 28 findings; behaviour and recorded formats unchanged; all live tests pass
locally and on the box, and the R-044 expert cell replays identically, 40 cases, 39 successes):

- *Applied, defects.* `gpu sync` aborted after extraction, before deletions and the guard manifest, when the last
  listed path had been deleted locally; its guard manifest is now written to a temporary file and moved into place;
  `generation.write_artifact` checks that the path is inside the run root before writing, not after; `protocols.run_cell`
  and `pipeline_child` close the Isaac runner when a controller's `attach` fails.
- *Applied, efficiency.* `protocols.load_cell` returns a plain dict of arrays (an `NpzFile` decompressed a whole member
  on every access, thousands of times in `learner_recovery.transitions`); the same in `local_feedback.run_queries`;
  `gpu sync` looks the hostname up once instead of four or five times; `paired_success_test` computes the 95% summary
  once; `ManifestResult.summary` computes each mean/SE pair once; `_check_parameters`, `parameter_table` and
  `local_feedback.spaced` no longer rebuild a dict or set per item.
- *Not applied.* Two `gpu sync` guard gaps are **known and open**: a new untracked file created on the server is not
  seen by the checksum guard, and an untracked local file that was synced and later deleted locally stays on the server
  (the manifest does not record which side a file came from, so automatic deletion is unsafe). Skipping observation
  capture in non-recording pen-spin evaluations (touches the Isaac runner for a small gain), incremental padding in
  `local_feedback.evidence_blocks` and lazy trace conversion in `gait_repair.expert_traces` (finished studies, prompt
  text at risk), and bookkeeping that is quadratic only in a population of nine.

**Archived on 2026-11-09** (`deprecated/`, index in `deprecated/README.md`; moved with `git mv`, not run or tested):
intervention-guided repair and the Stage F correction-LLM (`lares/repair/` except the two trace modules), VLM failure
analysis (`lares/vision/`, D-003), DAgger and replicate bundles, and the drivers of finished studies (Phase 3/5/6,
Stage E/F, fittable-bank qualification, the R-005 to R-036 comparison scripts, and one-off pen-spin checks). Configs and
manifests stayed in `config/` so seed bookkeeping is unchanged.

---

## 4. The research loop (`lares/research/`, `scripts/research.py`, `research/`)

```
direction (user) -> propose (advisor) -> triage: advisor + Claude agree (<= 5 rounds, else escalate to user)
   -> approved -> Claude implements, runs on the GPU box -> record research_result.json
   -> Claude's verdict -> analyse (advisor) -> decide (agree, <= 5 rounds) -> decision block + handoff line -> commit
```

- An idea must predict a measured metric with a direction and threshold. Its protocol (script, config, exact command,
  seeds, manifests, episode and call estimates) is fixed before any result. Final-test references are refused.
- **Loop guard:** two propose calls in a row rejected in full, or a zero-idea advisor reply, stop `propose` until the
  user sets a new direction. **This is the current state.** The advisor abstained twice on 2026-11-04 (calls
  00178/00180).
- Status counts: 63 decided, 19 deferred, 9 rejected, 0 open.

---

## 5. MetaWorld: what is established

Every number below is a paired success difference with a t95 interval, or a success rate on fresh manifests, from the
named decision.

### 5.1 Imitation, fitting and repair (Phases 3-6, Stages E-F, D-001 to D-013)

| Finding | Evidence | Status |
|---|---|---|
| Imitation loss is the wrong selection signal: validation loss correlates with success at **+0.19**. BC success peaks near 1000 steps and is 0 by 3000 | Phase 5, `docs/research_data/evidence_pre_ledger.md` | Verified (2 structures × 3 seeds) |
| Fixed-budget fitting is harmful (−0.267 vs zero-shot). Rollout-selected fitting helps hand-written bank structures (0.91-0.96) but not evolved ones | Stage E | Verified. Fitting off by default |
| The optimizer is not the bottleneck. Structures differ more than the four optimizers | Phase 3 benchmark | Verified |
| The repair loop does not pay. AC-6: optimizer-only 0.650 vs full loop 0.517. Stage F: no correction-LLM arm beats no-repair. Vision adds +0.000 (D-003) | AC-6, Stage F, D-003 | Verified |
| Data-varying replicate bundles are no noisier than minibatch-only ones (D-002) | D-002 | Refuted prediction |
| LLM mutations of fitted seed-bank parents ≈ parents (−0.020 [−0.046, +0.006]). One geometry child of `simple_damped_push` beat its parent robustly (+0.104, 5/5 seeds, D-006), but geometry edits do not transfer as a rule (−0.237, D-008) | D-001, D-006, D-008 | Verified |
| Search vs imitation from the same parameters: +0.080 [+0.002, +0.158], split by structure | D-005 | Inconclusive |

### 5.2 Generation and search (D-014 to D-019)

| Finding | Evidence |
|---|---|
| **Single-phase generation + 24-candidate rollout search** is the working recipe. It beats two-phase generation by +0.698 | D-014 |
| A parameterisation contract appended to the prompt hurt (D-013). A source-verified interface table did not help (D-017) | D-013, D-017 |
| The recipe **saturates** push, pick-place and 8 easy tasks (reach, door, drawer, window, button) at 1.00 | D-015, D-016, D-019 |

### 5.3 Hard tasks and trace repair (D-020 to D-033)

| Finding | Evidence |
|---|---|
| Of 6 hard tasks, **assembly-v2** is the only reproducible plateau (0.00, and 0.00 again on an independent repeat). Policies lift the nut but cannot seat it (progress ≈ 0.24). Hammer, shelf-place, basketball and soccer are solved by search; peg-insert-side's expert fails the 0.90 gate (0.63) | D-020, D-026, D-029, D-031 |
| Structural breadth vs depth at a 24-candidate budget: both 0.00 | D-024 |
| Fitting to expert demonstrations does not fix assembly (D-022). An edit from the evidence summary alone does not either (D-023) | D-022, D-023 |
| **Expert-trace whole-controller editing works on assembly-v2.** Two expert-only traces in the edit prompt give **1.00 vs 0.00** for summary-only edits. This replicated across 3 parents and 2 blocks | D-027, D-028, D-030 |
| Integrated into the orchestrator as plateau-triggered repair: the trace edit became the incumbent through the strict rule and scored **30/30 fresh** in both blocks, with repair-off at 0 | D-032, D-033 |

**MetaWorld bottom line.** Single-phase generation plus rollout search solves every supported task except assembly.
On assembly, plateau-triggered expert-trace editing solves it. Imitation fitting and correction-LLM repair do not help.

---

## 6. Pen spinning

### 6.1 The live benchmark: Eureka's task and expert in IsaacGym (`lares/envs/eureka_pen_spin/`, since 2026-12-02)

The pen-spin benchmark is Eureka's `ShadowHandSpin` task (Eureka commit `9eee428`, IsaacGym Preview 4), run unchanged,
with Eureka's released `EurekaPenSpinning.pth` as the expert. The pen is spun **end over end**: a goal orientation turns
10 degrees about a fixed transverse axis each time the pen comes within 0.2 rad of it.

- **Interface.** 211-d observation (`layout.OBS_LAYOUT`, schema `Eureka-ShadowHandSpin-v0`), 20 normalised
  joint-position targets, 60 Hz, 598 control steps after one settle step. A generated policy's executed action is
  `clamp(mean, -1, 1)`.
- **Episode rule** (ours, frozen 2026-12-02, `cases.sustained`): time-out without a fall **and** at least 60 goals in
  the final 120 steps. Progress term: goals / 598. The pen leaving a 0.24 m ball about the goal position is a fall.
- **Cases and manifests.** A case is one 53-number reset draw from a pool seed; the runner writes it in place of the
  task's own random reset. Manifests: `config/eureka_pen_spin/manifests/`; ledger namespace `eureka_pen_spin_pool`.
- **Process model.** The pipeline runs in `.venv-metaworld`; `backend.EurekaPenSpinStream` starts one fresh IsaacGym
  process (`~/isaacgym_env`, Python 3.8) per evaluation and runs the whole manifest as one batch.
- **Expert qualification** (`scripts/run_eureka_pen_spin.py --study expert_qualification`, 2026-12-02): 235/256 on each
  of two fresh manifests (0.918, Wilson [0.878, 0.946]); all failures are drops; median 392 goals per episode; about
  20.7 end-over-end turns against 3.5 axial. A repeat in a second process is identical on all 256 episodes. The same 64
  cases in a 64-env batch and inside the 256-env batch agree on 62 of 64 outcomes (step-identical in 37): **a case's
  outcome depends on its batch, so arms must be compared on identical manifests.** The hold pose scores 0/256.

- **Teacher signal (R-149 / D-102, 2026-12-02).** The expert's actions are informative (46% of executed components
  interior, frequent switching, strong dependence on pen and hand state in off-distribution shadow queries) and do
  not transfer open loop to another reset case (expert minus other-episode replay +0.930 [0.898, 0.961]). Goal credit
  is about 3.5 times the net physical rotation about the spin axis. `docs/reports/r149_t1/report.html`.

- **Cold symbolic gaits (R-150 / D-103, 2026-12-02).** Four hand-written stateless gaits reach no goal; the best adds
  +0.263 rad [0.019, 0.507] of net rotation over the hold. No trace-repair parent comes from a cold library.
  `docs/reports/r150_t2_bootstrap/report.html`.

- **Fitted symbolic families (R-153 / D-104, 2026-12-02).** Two small frozen families fitted to the expert's actions
  explain 19% and 37% of held-out action variance and pass the competence gate on no case.
  `docs/reports/r153_t3_capacity/report.html`.

- **Reconstruction is not control (R-155 / D-105, R-156 / D-106, 2026-12-02).** The omitted observation blocks add
  little; an interaction expansion of the retained inputs reproduces up to 93% of held-out expert action variance,
  and in closed loop it passes the competence gate on no case and drops the pen more than the 19% affine fit.
  `docs/reports/r156_interaction/report.html`.

- **Learner states (R-158 / D-107, R-151 / D-108, 2026-12-02).** The expert and a fitted controller disagree on
  nearly every step of the controller's own rollouts. Taking over from the affine controller at step 120, the expert
  restores sustained spinning in 42.5% of the cases still holding the pen (+0.309 [0.252, 0.366] over continuation).
  `docs/reports/r151_takeover/report.html`.

- **Learner-state corrections (R-161 / D-109, 2026-12-02): untested.** The study stopped at its capacity check (the
  fit does not reproduce the expert's action at takeover states) and rolled out no challenger.
  `docs/reports/r161_corrections/report.html`.

- **Direction V5 (2026-12-13): the first LLM runs on this task.** All three studies use gpt-6.1-sol (high), score
  frozen controllers on fresh manifests and report every run; videos under `logs/eureka_pen_spin/v5_videos/`, the
  presentation (with its builder, data and media) under `docs/reports/v5_presentation/`.
  - *Pipeline benchmark (R-162 / D-110, refuted).* `run_full_evolution.py` on six copies of the plateau config, trace
    repair on against off, three pairs: 12 calls, every trigger fired, all three trace repairs executed, every finalist
    0/128 sustained on fresh confirmation (expert 118/128). Both arms at the floor.
  - *No-trace LLM parent (R-157 / D-111, refuted).* `v5_llm.run_parent_search`: three lineages of four requests with
    numeric episodic feedback; 12 valid controllers, competence gate 0/128; the parent adds +1.51 rad of forward
    rotation over the hold.
  - *TRACE versus NUMERIC (R-154 / D-112, refuted).* `v5_llm.run_trace_vs_numeric`: the weak-parent pilot from
    R-157's parent, four blocks x two arms x six requests (48 calls). Both arms 0/1024 sustained on fresh
    confirmation; trace-fed finalists rotate about 2.3 rad more per episode and drop the pen in about 63 percentage
    points more cases. Both at the floor, which is not equivalence; repair from a competent parent is untested.

The open choices of 2026-12-02 still stand: the episode rule's thresholds and the 16-uniform-keyframe trace packet, which
aliases the expert's roughly 0.6 s cycle (R-152, the packet audit, is deferred).

### 6.2 Archived: axial rolling on Isaac Lab (R-038 to R-148, D-034 to D-101)

Until 2026-12-02 "pen spinning" in this repo meant a vendored Isaac Lab env that scored roll about the pen's own long
axis, with a PPO expert trained on it. That is not pen spinning; `docs/EXPERT_TASK_MISMATCH_AUDIT.md` records the audit.
The stack is under `deprecated/` and nothing live imports it. What was established there is about axial rolling only:
a PPO expert at 0.99; LLM search and trace repair at or near the floor; a hand-tuned learner taken from 0.37 to about
0.80 by ARS-trained residual and re-capture modules (the R-124 ladder); a weakness to tilted resets. The full account
is `deprecated/docs/PIPELINE_STATE_AXIAL_PEN_SPIN.md`, the study-by-study notes are
`deprecated/docs/PEN_SPIN_AXIAL_NOTES.md`, and the numbers are in `docs/research_data/decision_blocks.md`. Its frozen
manifests and spent seeds stay in `config/manifests/` and the seed ledger.

---

## 7. Verified vs. not

| Claim | Status |
|---|---|
| Manifest-driven evaluation is reproducible (MetaWorld; Eureka pen spin: one manifest per fresh process) | **Verified**. Eureka pen spin 2026-12-02: 256/256 episodes identical across two processes; **not** across batches of different composition (62/64) |
| The Eureka expert spins the pen end over end and qualifies as a teacher under our episode rule | **Verified** (0.918 on two fresh 256-case manifests) |
| Strict promotion rule, isolation checks, final-test lock, seed ledger | **Verified** by tests and in use |
| Single-phase + search solves supported MetaWorld tasks except assembly | **Verified** (D-014-D-019, D-031) |
| Plateau-triggered expert-trace repair solves assembly-v2 | **Verified** on one task, 2 blocks (D-033) |
| It generalises to tasks other than assembly | **Untested**. No second recoverable plateau was found on MetaWorld; axial rolling failed; Eureka pen spinning untested |
| LLM repair / VLM evidence / imitation fitting improve search | **Refuted** repeatedly |
| Any symbolic policy spins the pen on the Eureka task | **Untested** |
| Axial-rolling results (D-034 to D-101) | Verified for that task only; archived (§6.2) |
| Final-test performance of anything | **Never measured**. The split is locked |

---

## 8. Looking at pen spinning

`scripts/eureka/record_gif.py` runs one frozen manifest in one batch, exactly as the evaluator does, with cameras on
chosen environments, and writes a GIF and an MP4 per chosen case plus a `summary.json` with the whole manifest's
outcomes. Run it on the box under the IsaacGym environment:

```bash
gpu connect 'cd ~/LaRes && export PATH=$HOME/isaacgym_env/bin:$PATH && python scripts/eureka/record_gif.py \
  --actor expert --manifest config/eureka_pen_spin/manifests/eureka_pen_spin_qualification_s6001.yaml \
  --env-index 0 1 2 --out-dir logs/eureka_pen_spin/gifs/expert'
gpu get logs/eureka_pen_spin/gifs ./remote_logs
```

`--actor` is `expert`, `hold`, or `<policy_source.py>:<state.pt>`. **Rendered on 2026-12-02:** the expert on the first
three cases of the seed-6001 qualification manifest (392, 379 and 390 goals; all sustained); the rendered batch scored
235/256, the same as the unrendered one. The translucent pen beside the hand is the task's goal marker.
`scripts/eureka/expert_check.py` is the mismatch audit's standalone instrument (Eureka's own reset stream, no manifest).

---

## 9. Infrastructure quick reference

- **GPU box:** EC2 g4dn.2xlarge (T4), driven only through `gpu` (`scripts/gpu.sh`): `start`, `test`, `run`, `get`,
  `connect`, `stop`. It bills hourly, so stop it at the end of a session. Long runs: launch with `run_in_background`;
  the launch command's completion means the run finished.
- **Local:** conda env `lares-local` runs `research.py` and the mock tests.
- **Tests:** `python -m unittest tests.test_eureka_pen_spin tests.test_spin_geometry tests.test_research ...` (full list in
  `CLAUDE.md`), plus the self-running `tests/test_phase1_phase2.py` and `tests/test_training_pipeline.py`.
- **Pen-spin simulator:** IsaacGym Preview 4 in `~/isaacgym_env` (Python 3.8) with `~/isaacgym` and `~/Eureka` on the
  box; not synced, not checked in. Only the stream's child process imports it.
- **Adding a pen-spin study:** a simulator-only study is one module in `lares/envs/eureka_pen_spin/` exposing `run(...)`
  and one entry in `scripts/run_eureka_pen_spin.STUDIES`; an LLM study goes through `run_full_evolution.py`.

---

## 10. Documentation map

| File | Role |
|---|---|
| `CLAUDE.md` | Operating manual (commands, contracts, gotchas). Current |
| `docs/PIPELINE_STATE.md` | This file |
| `docs/SESSION_2026-*_PEN_SPIN_SUMMARY.md` (10-27, 11-04, 11-22, 11-23, 12-01) | Session narratives of the archived axial-rolling work |
| `docs/EXPERT_TASK_MISMATCH_AUDIT.md` | Why the benchmark was replaced on 2026-12-02, and the retests proposed on the new one |
| `deprecated/docs/PEN_SPIN_AXIAL_NOTES.md`, `PIPELINE_STATE_AXIAL_PEN_SPIN.md` | What `CLAUDE.md` and this file said about axial rolling |
| `RESEARCH_HANDOFF.md` | Ideas and process: where the research stands, how it is run, lessons by arc, open questions, one line per decision (read by the briefing; stays at the root) |
| `docs/research_data/` | The data behind it: every decision block with its metrics, the pre-ledger evidence log, and an index |
| `research/STATE.md` | Generated by `research.py state`. Never edited by hand |
| `README.md` | Install and usage. Its overview is outdated and points here |
| `deprecated/README.md` | Index of archived code (scripts, modules, tests) and why each moved |
| `docs/deprecated/spec.md` | Original requirements plan (FR-1 to FR-11, AC-0 to AC-7, Phases 0-7). Still the source of FR/AC labels in docstrings |
| `docs/deprecated/debug_spec.md` | Debug-cycle spec (Stages A-F, D1-D11). Still cited by docstrings and tests |
| `docs/deprecated/IMPLEMENTATION_PROGRESS.md`, `DEBUG_PROGRESS.md` | Progress logs, frozen 2026-10-13 |
| `docs/deprecated/TRAINING_PIPELINE.md`, `SYMBOLIC_POLICY_IMPL.md`, `run_full_evolution_overview.md`, `Codespace_explanation.md` | September descriptions of the BC + GRPO pipeline. Superseded |
| `docs/deprecated/PIPELINE_REFINEMENT_SPEC.md`, `INSTRUMENTATION_PLAN.md` | September proposals, implemented or superseded |
| `docs/deprecated/summary.md` | Local, git-excluded snapshot from about 2026-10-13 |

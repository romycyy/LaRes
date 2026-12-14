# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Start with `docs/PIPELINE_STATE.md`**: the current pipeline structure, what is verified, and where the research
stands (written 2026-11-09). Superseded plans and progress logs are in `docs/deprecated/`.

## Environment setup

Two environment specs exist and have diverged — pick by pipeline:

- `config/environment.yaml` — conda env `Metaworld-v2`, what the README installs (MetaWorld path).
- `environment.yml` — the root spec used on the GPU box.

On the GPU box the working environment is a pre-built venv (`.venv-metaworld`, Python 3.10,
torch 2.7+cu128, metaworld 3.0.0, mujoco 3.8, openai 2.x), not the conda env; it is not checked in.

```bash
export MUJOCO_GL=egl                    # required on a headless machine with no DISPLAY
export OPENAI_API_KEY=...               # required for any LLM/Stage-4 path
```

**LLM model (decided 2026-10-13): `gpt-6.1-sol` with `reasoning_effort: high` for every LLM call** —
ideation, implementation and correction in `run_full_evolution.py`, the two-generation smoke config,
`scripts/research.py` (the advisor) and Tier 3 of `tests/test_training_pipeline.py`. The defaults live in
`lares/core/policy_generation.py` (`DEFAULT_LLM_MODEL`, `DEFAULT_REASONING_EFFORT`); configs name both
explicitly, and every ledger entry records the effort in `decoding`. The model accepts only temperature 1
(checked against the API on 2026-10-13, as are `reasoning_effort` and `n>1`). From 2026-09-14 to 2026-10-13
the model was gpt-5.6-sol (`logs/baseline_gpt56_sol_high`). No token cap on LLM runs for now.
Runs completed before 2026-09-14 (`logs/evolution_debug_full`, `logs/debug_smoke_two_generation`, Tier 3
notes) used gpt-5 or gpt-4o-mini, so their token caps and results do not transfer. The archived vision analyst
(`deprecated/lares/vision/`) was a local Qwen by design, not an OpenAI call.

`pyproject.toml` exists (setuptools, packages `lares*`) so `pip install -e .` works, but no environment
has it installed yet: every script/test still does `sys.path.insert(0, _PROJECT_ROOT)`. **All commands
must be run from the project root.**

**Shared helpers (one copy each; scripts import helpers from `lares`, never from another script).**
`lares/utils/hashing.py` (`sha256_bytes/text/file`, and the 16-character `short_hash_*` used by `freeze.py` and
`source_hash`; the prefix length is a stored format), `lares/utils/gitstate.py` (`git`, `worktree_state`,
`require_clean_worktree`, `rel`), `lares/utils/seeds.py` (ledger reader, `spent_seeds`, `manifest_pool_seeds`; scans
`config/**` *and* `logs/**` manifests, memoised per process; `manifest_pool_seeds([])` scans nothing),
`lares/utils/env_ids.py` (`resolve_registry_env_id`, the v2→v3 rule), `lares/utils/jsonl.py` (`read_jsonl`,
`append_jsonl`), `lares/utils/clock.py` (`now_iso`, `run_stamp`), `lares/utils/cli.py` (`separator`, `load_yaml`,
`require_api_key`, `openai_client`, `self_argv`), `lares/eval/stats.py` (`t_summary`, `t_interval`, `t_bounds`,
`win_loss_tie`, `block_contrast`: the one Student-t rule behind promotion, reports and comparisons),
`lares.eval.manifest.unique_manifests`, `lares/fitting/diagnostics.py` (`per_axis_mse`, `bound_activity`,
`loss_by_phase`) and `structure_bank.load_structures(ids)`. `lares/utils/__init__.py` resolves the MetaWorld builders
lazily so these import without MetaWorld.

**Single copies inside the pipeline.** `lares.fitting.objectives.EXECUTIONS` is the execution-contract registry;
`policy_generation.DEFAULT_POLICY_IMPL_MODE` / `normalise_impl_mode` is the one `policy_impl_mode` rule;
`policy_generation._correct_until_valid` is the one linked-correction loop (per-idea implementer, single-phase
exploration, trace-repair slot); `policy_generation.validation_batch_path` writes the harness's `data.pkl`;
`training_pipeline.llm_evolution(plan=...)` is the one generation front-end (a `TwoLanePlan` selects the two-lane
generator); `EvolutionOrchestrator._objective_config` / `_unfitted_fit` / `_score_on_promotion_set` /
`_finish_plateau_log` and `training_pipeline._rank_cleared` are each the one copy of what they name;
`run_full_evolution.orchestrator_from_config` is the one orchestrator construction and `_save_best` writes the best
policy; `training_pipeline.DEFAULT_BC_BATCH_SIZE` / `DEFAULT_BC_LR` / `FIT_VAL_FRACTION` / `FIT_SPLIT_SEED` are the
fitter's constants (`load_config` and `freeze_method.py` read them); `ObsSchema.field` is a dict lookup;
`record_episode_gif` runs the shared `lares.eval.runner.run_episode` with a frame-capturing observer.
`PlateauSlotGenerator(extra_source_check=)` is an opt-in source check (validation stage `module_contract`, one linked
correction like any defect); its one user, R-092's module contract, is archived.

**LLM calls fail fast.** `_call_llm` retries only transient errors (rate limit, connection, 5xx; `_LLM_MAX_ATTEMPTS` = 8
with exponential backoff) and raises `RuntimeError` on anything else, so a spent credit balance or a bad key stops the
run at once. `_call_llm(max_completion_tokens=)` caps a reply. The validation harness subprocess has a wall-clock cap
(`VALIDATION_TIMEOUT_S` = 600; a timeout is a harness failure that gets the slot's one correction); the validator
reports a NaN output as `NON_FINITE` only. `generation.write_artifact` refuses an outside-root path before writing.
`behavioral_cloning`, `rl_finetune` and `_collect_trajectories` stay in `training_pipeline.py` because live tests
exercise them; no entry point calls them.

**`gpu sync` guard.** It resolves the host once, survives a deleted last path and writes its guard manifest atomically.
Two gaps are open: server-side untracked additions are not detected, and a synced untracked file deleted or renamed
locally stays on the server (remove it there by hand and delete its line from the server's
`.git/gpu_sync_manifest`, or the next sync refuses; a stale copy has bitten three times). Since 2026-12-02 sync does
delete a file that was committed after the server's HEAD and removed since.

The helper notes for the archived axial-roll pen-spin stack are in `deprecated/docs/PEN_SPIN_AXIAL_NOTES.md`.

## Common commands

```bash
# Phase 0 evaluation contract: build the manifests, reproduce the baselines, check AC-0.
# Exits non-zero if any AC-0 check fails. Run this before trusting any other number.
python scripts/lock_baseline.py                      # reuse the committed manifests
python scripts/lock_baseline.py --build-manifests    # regenerate config/manifests/*.yaml
python scripts/lock_baseline.py --collect-demos 150  # expert buffer with episode ids

# Regenerate the search summary from saved experiment records alone. Traceability is "complete"
# only if every record's lineage, feedback, prompts, usage, states, manifests, resources and an
# exact reconstruction verify; --no-reconstruct skips the rebuild (and reports it incomplete).
python scripts/summarise_experiments.py --log-dir ./logs/evolution
# Score saved policies, paired, on a fresh MT1 pool seed disjoint from every committed manifest.
# A seed used here has been looked at; record it and pick a new one next time (2100 is spent).
python scripts/evaluate_on_fresh_manifest.py --pool-seed <unused seed> --out-dir <dir> \
  --policy label=<policy_source.py>:<state.pt> --expert --reference label

# Phase 7: freeze the method before any final-test episode runs, and check for drift.
python scripts/freeze_method.py --freeze-id v1
python scripts/freeze_method.py --verify             # non-zero exit if anything moved
python scripts/final_report.py                       # aggregate report, from saved files only

# Two-lane search (decided 2026-09-14; lares/search/lanes.py). Implemented and tested against mocks only.
# Run the new-model baseline first. Both are live gpt-6.1-sol runs and need approval.
python scripts/run_full_evolution.py                                      # baseline: 9 unseeded zero-shot candidates
python scripts/run_full_evolution.py --config config/two_lane_search.yaml # 6 fittable mutations + 3 explorations

# R-037: plateau-triggered trace repair through the real entry point (assembly-v2; two structure slots).
# Freeze a block's manifests first (no LLM call, no episode), then the paired repair-on / repair-off runs.
python scripts/run_full_evolution.py --config config/assembly_two_lane_repair.yaml --freeze-manifests
python scripts/run_full_evolution.py --config config/assembly_two_lane_repair.yaml --seed 3900 --log-dir <dir>
python scripts/run_full_evolution.py --config config/assembly_two_lane_repair.yaml --seed 3901 --repair disabled --log-dir <dir>

# Symbolic-policy evolution (primary entry point; config-driven)
python scripts/run_full_evolution.py
python scripts/run_full_evolution.py --config path/to/custom.yaml   # see config/run_full_evolution.yaml

# Eureka pen spinning (IsaacGym on the box; see "Pen spinning" below). Simulator-only studies, no LLM call:
python scripts/run_eureka_pen_spin.py --study expert_qualification
# Plateau-triggered trace repair on pen spinning. LIVE gpt-6.1-sol runs; need approval. Never run so far.
python scripts/run_full_evolution.py --config config/eureka_pen_spin.yaml --freeze-manifests
python scripts/run_full_evolution.py --config config/eureka_pen_spin.yaml --seed 6020 --log-dir <dir>
python scripts/run_full_evolution.py --config config/eureka_pen_spin.yaml --seed 6021 --repair disabled --log-dir <dir>

# Direction V5 (2026-12-13): pipeline benchmark (R-162), LLM parent search (R-157), TRACE vs NUMERIC (R-154),
# post-verdict videos and the presentation. LIVE gpt-6.1-sol runs; each needs an approved ledger idea.
python scripts/run_full_evolution.py --config config/eureka_pen_spin_v5_pair1_repair_on.yaml   # one of six copies
python scripts/run_eureka_pen_spin.py --study v5_pipeline_benchmark_confirmation
python scripts/run_v5_llm_studies.py --study v5_parent_search
python scripts/run_v5_llm_studies.py --study v5_trace_vs_numeric
bash scripts/eureka/render_v5_videos.sh r154          # on the box
python scripts/build_v5_presentation.py               # docs/reports/v5_presentation/ + .zip, from saved files only

# Plots
python scripts/plot_training_dynamics.py --log-path ./logs/evolution/<run>/training_dynamics.jsonl

# Render pen-spin rollouts (on the box, under the IsaacGym environment: export PATH=$HOME/isaacgym_env/bin:$PATH)
python scripts/eureka/record_gif.py --actor expert --manifest <frozen.yaml> --env-index 0 1 2 --out-dir <dir>
```

Finished studies' scripts (Phase 3/5/6, Stage E/F, fittable-bank qualification, R-005 to R-036 comparisons, FR-11
failure analysis, every axial-roll pen-spin study) are in `deprecated/scripts/`; see `deprecated/README.md`.

### Tests

Two incompatible styles coexist:

```bash
# Self-running scripts (print PASS/FAIL counts, sys.exit(1) on failure) — NOT pytest-collectable
python tests/test_phase1_phase2.py          # no API key needed
python tests/test_training_pipeline.py      # self-tiering; Tier 1 mocks always run
python tests/test_env_action_response.py    # needs a working env from config/run_full_evolution.yaml

# unittest style — pytest is NOT installed in .venv-metaworld, use unittest
python -m unittest tests.test_record_episode_gif tests.test_two_phase_policy_generation
python -m unittest tests.test_evaluation_manifest tests.test_manifest_runner \
  tests.test_policy_interface tests.test_evaluation_report tests.test_fitting \
  tests.test_search tests.test_objectives tests.test_freeze \
  tests.test_final_report tests.test_fitting_provenance tests.test_provenance \
  tests.test_two_generation_mock tests.test_two_lane_search \
  tests.test_research tests.test_plateau_repair_mock \
  tests.test_eureka_pen_spin tests.test_spin_geometry tests.test_v5_studies
python -m unittest tests.test_record_episode_gif.TestRecordEpisodeGif.test_saves_gif_and_returns_metadata
```

`tests/test_training_pipeline.py` self-tiers: Tier 1 mocks always; Tier 2 needs `metaworld`; Tier 3
needs `OPENAI_API_KEY`. It imports `EvolutionOrchestrator`, the only orchestrator in the tree.

`tests/test_generate_policy.py` is **not** a test suite — it is a validation harness *appended to
LLM-generated source* and run as a subprocess by the generation pipeline (`policy_generation.py`).
Never run it directly; changing it changes what the LLM's output must satisfy. It now delegates to
`lares/core/policy_validator.validate_policy`, so there is one list of rules rather than two that
drift. It recovers the generated source by splitting its own file on the harness banner, and takes
`--env_name` to bind the observation schema.

## Architecture

The original LaRes reward-search pipeline (SAC + LLM reward evolution: `scripts/LaRes_*.py`,
`lares/rl/`, `lares/utils/utils.py`, the `prompts/`/`no_init_prompts/` template dirs) was **deleted**
in the codespace cleanup. Only symbolic-policy search remains. Look for it in git history, not on disk.

**Symbolic policy search.** `scripts/run_full_evolution.py` →
`lares/core/training_pipeline.py`. The LLM writes *policies*, not rewards. Four stages:

| Stage | Function | What it does |
|---|---|---|
| 1 | `generate_dataset()` | MetaWorld expert policy (`EXPERT_POLICY_MAP`) over the *train* manifest → `DemoBuffer` |
| 2 | `fit_policy_with_objective()` (`lares/fitting/optimizers.py`) | The orchestrator's fitter: the named objective (`deterministic_mse` by default), scale-only parameters frozen, `clip_params()` after each step, validation split **by episode**. Probes step 0 and each scheduled checkpoint, selects by the tie rule in `lares/fitting/checkpoints.py`, keeps `initial_state`/`final_state`/`selected_state` distinct and recomputes diagnostics after loading the selected one. `behavioral_cloning()` is the legacy `MSE + 0.01 * std.mean()` path; since 2026-11-15 only tests call it |
| 3 | `rl_finetune()` | GRPO: advantages relative to the *group* mean return, + entropy bonus, + L2 KL toward the BC init. **Not an orchestrator stage** (the orchestrator has no `rl_iterations`; `load_config` refuses a nonzero one): RL after selection would break the record's selected-state link. Since the Isaac smoke stages were archived (2026-11-15) only `tests/test_training_pipeline.py` calls it |
| 4 | `EvolutionOrchestrator.run()` / `llm_evolution()` | Two-phase generation returns `GeneratedCandidate`s with lineage; each valid one is fitted, probed, screened and recorded; the next generation gets a hashed `FeedbackBundle` and proposes bounded edits of named parents |

**The evaluation contract (`lares/eval/`).** Nothing scores a policy without a manifest.
`EvaluationManifest` is an ordered, immutable list of `EpisodeCase`s, each naming a task
placement, a reset seed and a policy seed. `build_task_pool()` generates placements from
`MT1(env_id, seed=S)`; the pool seed is part of the contract because unseeded MT1 draws
different goals every construction. The committed splits live in `config/manifests/`:
train (150 cases, seeds 1000-1002), development (50, seed 2000), final_test (100, seeds
3000-3001), disjoint by placement hash. `evaluate_manifest()` replays a manifest and returns
a `ManifestResult` with a per-episode table; `paired_difference()` compares two results over
shared cases. `PipelineEnvs` holds one env per stream and refuses a shared instance.

**Diagnostics and reports.** `lares/eval/diagnostics.py` measures each episode through the
observation schema: goal progress, lateral drift, object displacement, closest approach, per-axis
saturation and variation, plus a coarse `failure_label` (`never_reached_object`,
`object_not_moved`, `pushed_away_from_goal`, `stopped_short_of_goal`). `lares/eval/report.py`
assembles those into an `EvaluationReport` per candidate per checkpoint, with `validity` from the
validator, `fitting` from BC, `rollout` aggregates and the full per-episode table. Anything not
measured is listed in `unavailable_fields` and left `None`; nothing is zero-filled. Reports land in
`<log_dir>/gen_<N>/reports/`.

**Screening and promotion (`lares/eval/promotion.py`; rule decided 2026-09-14).** Every candidate is
screened on the first `screen_episodes` (10) development cases; the screening rule (any success, else
the top `fallback_top_k` by signed goal progress) only decides which candidates *may* challenge. The
best screened challenger alone is scored on the **promotion set**, the next `expanded_episodes` (30)
cases, a `manifest.slice` disjoint from both the screen and the probe tail
(`check_manifest_isolation` refuses overlap). It replaces the incumbent only if the paired success
difference is strictly positive **and** the lower bound of its paired t interval is above zero
(`compare_to_incumbent`, refusing evidence from a screening or probe manifest). Tied success never
promotes; return and progress may rank or admit to the archive but never replace the incumbent. With
`promotion_challengers > 1`, `holm_promotion` applies Holm's step-down correction and promotes at most
one. Before any promotion the incumbent is the 0.00-success baseline (`NULL_INCUMBENT_ID`).
Decisions are written to `gen_<N>/screening.json`. Resource keys and report names still say
`expanded`; they mean the promotion set.

**Checkpoints.** The orchestrator evaluates `zero_shot` (before fitting), `intermediate` (halfway, via
`fit_policy_with_objective(checkpoint_callback=...)`) and `fitted` (the *selected* checkpoint). They are separate reports and are never
merged: a structure that is decent untrained and worse after fitting is a fitting failure, which an
aggregate hides.

**Search evidence and archive (`lares/search/`).** `schemas.py` holds three contracts. `PolicyIdea`
requires every parameter to declare a role, type, units, initial value and range, and requires the
idea to state what the *untrained* policy should do, since the zero-shot checkpoint is evaluated.
`MutationProposal` is rejected before code generation if `predicted_metric` names something the
reports do not measure, because a prediction that cannot be wrong teaches nothing; exploration mode
is exempt. `ExperimentRecord` is written for every attempted candidate including the ones that never
compiled, and refuses to validate if an evaluated record lacks a code hash, manifest ids or an action
mode. `archive.py` keeps three slots: most robust, simplest competitive, and most behaviourally
distinct, where distance is measured on the failure profile and geometry rather than source text.
Intervention results are recorded but can never occupy a slot. `feedback.py` builds the block the
generator sees: full code for two parents chosen to *differ*, a ranked population table, per-episode
geometry, dead parameters, and errors from candidates that never compiled. It always carries the
caveat that validation loss correlates with success at +0.19 on this task, the wrong sign.

Records land in `<log_dir>/experiments/`, the evidence block in `<log_dir>/gen_<N>/feedback.md`.
`scripts/summarise_experiments.py` regenerates the search summary from records alone.

**Objectives and execution contracts (`lares/fitting/objectives.py`).** Five objectives, each
carrying the execution it assumes: `deterministic_mse` (the primary baseline, scale frozen),
`legacy_mse_std_penalty` (what the pipeline used before, kept only for comparison),
`tanh_gaussian_nll`, `residual_scale`, and `censored_gaussian`. `check_execution_matches` refuses to
score an objective under an execution it does not model, so an action-space regression cannot be
reported as a likelihood. Scale parameters are found by *measuring* which parameters move the scale
but not the executed action, not by matching a name like `log_std`.

The expert audit (`deprecated/scripts/audit_expert_actions.py`) settles which likelihood is right. MetaWorld's
expert is an unbounded proportional controller with gain 10 that does no clipping; the endpoint mass
in the targets is ours. So the censored Gaussian is the matching model and needs clipped execution,
and a tanh-Gaussian likelihood is wrong twice over.

**Imitation fitting is disabled by default (Stage E, 2026-09-14).** `config/run_full_evolution.yaml` sets
`bc_steps: 0` and no checkpoint probes, so candidates are evaluated at their declared initial values; the
records still carry a (zero-step) fit, selected step 0 and identical initial and selected states. Fitting is
an experimental treatment: no fitted condition beat zero-shot with a 95% interval above zero across 8
structures (`config/stage_e/stage_e.yaml`, `logs/stage_e/20260914_032500`). Fixed-budget fitting is harmful;
rollout-selected fitting helps the hand-written bank structures a great deal and the evolved structures not at
all. If you turn fitting on, always rollout-select. Seed 2200 and fitting seeds 2200-2204 are spent
(`config/experiment_seed_ledger.jsonl`).

**Fittable lane and seed bank (decided 2026-09-14).** Rollout-selected fitting is allowed only in a
fittable lane: checkpoints {0, 500, 1000}, selected on a probe manifest (step 0 always eligible and recorded as
"fitting rejected"), evaluated on a separate manifest. Probe scores select parameters and are never promotion
evidence. Step-0 strength and fittability are classified separately (`performance_incumbent` versus
`fittable_incumbent`). `lares/fitting/fittable_variants/` holds six predeclared single-change variants of the
three references, qualified by `deprecated/scripts/qualify_fittable_bank.py`; the frozen Phase 3 bank is unchanged. The
fittable seed bank (`config/fittable_bank/seed_bank.json`, run `logs/fittable_bank/20260914_040245`) is
`simple_reach_push_sharp_gate`, `simple_damped_push`, `simple_reach_push`, `simple_reach_push_damped` and
`simple_reach_push_shared_gain`. Seeds 2300-2304 are spent.

**Structure roles (`config/fittable_bank/structure_roles.yaml`).** Parent selection reads this file, not the
seed bank's scores. Only `fittable_seed` structures (the five above) may be a fittable-lane parent. The standoff
family and `simple_damped_push_smooth_gate` are out: `simple_standoff` and the smooth-gate variant are
`non_fittable_control`s (scored beside the bank, never mutated, never admitted), and the other two standoff
variants are `retired`. No file or result was deleted; `seed_bank.json` and the Phase 3 bank are unchanged.

**Two-lane search (`lares/search/lanes.py`, `generate_two_lane_candidates`; decided 2026-09-14).** Implemented
and tested against mocks only (`tests/test_two_lane_search.py`); never run live. One generation of exactly nine
candidates, configured by the `two_lane_search` block of `config/two_lane_search.yaml` and refused on any other
shape:
- *Fittable lane, 6 slots, fixed 4:2 allocation* (declared in config, never ranked): one slot for each
  reach-push seed, two for `simple_damped_push` with the predeclared scopes `gate_control` and `geometry`. One
  design call returns a `fittable_mutation` per slot (`parse_fittable_mutations_payload`): the slot's parent and
  scope echoed, one structural change, declared adds/removes/changes inside the scope (at most 3, at least 50%
  of parent parameters kept), a predicted `fitting.*` diagnostic, protected behaviours, no action scale. The
  implemented child must differ from its parent exactly as declared (`check_bounded_mutation`), or it fails at
  `mutation_contract` and gets its one correction. Only this lane fits: budget 1000, checkpoints {0, 500, 1000}
  on the probe manifest; selecting step 0 is recorded as `fitting_rejected`.
- *Exploration lane, 3 slots*: the ordinary idea request, labelled `unseeded_exploration`, no parent, no
  proposal. Never fitted or probed; its zero-shot screen is its screen (no duplicate "fitted" screen).
- *Incumbents*: `performance_incumbent` is the existing cross-lane challenge. `fittable_incumbent` needs a
  fittable-lane candidate with `selected_step > 0` whose fitted state beats both its own step-0 state and the
  current fittable incumbent on the promotion manifest, each by the strict paired rule
  (`decide_fittable_incumbent`). Written to `incumbents.json`; per-lane resources to `lane_resources.json`.
- The orchestrator (`lane_plan=`) requires one generation, `pop_size` 9, global `bc_steps: 0`, one challenger,
  and a probe manifest disjoint from the screen. Records carry `lineage.lane` and `lineage.lane_metadata`, and
  `ExperimentRecord.validate` enforces the lane rules.

**Plateau-triggered trace repair (`PlateauRepairPlan` in `lares/search/lanes.py`; R-037, 2026-10-22).** A
`plateau_repair` config block replaces the two-lane plan with two structure slots generated one at a time
(`PlateauSlotGenerator`). Slot 0 is a searched single-phase exploration; after it is screened and challenged,
`plateau_trigger` fires only if all 24 search candidates scored zero probe successes and nothing was promoted. With
repair enabled the expert runs alone on a disjoint demonstration manifest (`lares/repair/traces.py`; at least 9/10
successes or the run stops inconclusive without spending slot 1) and slot 1 is one whole-controller edit of the best
failed prefix candidate (lane `trace_repair`, one linked correction, parent = the edited candidate, searched like an
exploration). Otherwise slot 1 is another searched exploration and no demonstration is ever collected. `task_manifests`
builds development (screen/promotion/probe) and demonstration manifests for any task from pool seeds and freezes them;
`demo_buffer` is `None` because nothing is fitted. The run log is `gen_0/plateau_repair.json` (trigger, edited candidate,
demonstration hashes, continuation, final incumbent, episode and call accounting). Mocked gate:
`tests/test_plateau_repair_mock.py`.

**Baseline under the new model (`config/run_full_evolution.yaml`).** One generation of nine unseeded zero-shot
candidates on the same manifests, fitting disabled, no token cap. Ran under gpt-5.6-sol on 2026-09-23
(`logs/baseline_gpt56_sol_high`: 10 calls, 100,786 tokens, best 0.333 on the promotion set); the config's log
dir is now `logs/baseline_gpt61_sol_high` for a gpt-6.1-sol rerun. No token cap on LLM runs for now (decided
2026-09-23); tokens are recorded in the ledger, not capped.

**Behavioural cloning is non-monotonic in gradient steps.** Development success peaks around 1000
steps and collapses to zero by 3000, while validation loss falls the whole way. Measured on two
structures over three seeds; at the loss minimum both score zero. `behavioral_cloning` therefore
takes a `rollout_probe` and keeps the best-scoring parameters, and `EvolutionOrchestrator` supplies
one to `fit_policy_with_objective` that scores the probe cases at every step in `checkpoint_steps`
(default step 0 plus `rollout_checkpoint_probes`=4 evenly spaced steps).
Selecting on loss cannot work here. The probe returns a `RolloutScore(success, progress)` and the
declared tie rule is higher success, then higher progress, then the **earlier** checkpoint; step 0 is
probed and can win. The probe runs on its own env (`PipelineEnvs(probe=...)`) and on
`probe_manifest`, the development tail, disjoint from screening. Set `rollout_checkpoint_probes=0` (or
`checkpoint_steps=()`) to fit to the end.

**Ground-truth phases (`lares/fitting/phases.py`).** The expert's `_desired_pos` has three explicit
branches, so `expert_phase_labels` is ground truth rather than inferred from a learned gate;
`verify_against_expert` checks it against the branch the expert actually takes. `balanced_indices`
gives each occupied phase an equal share of a minibatch, which matters because the expert spends
75% of its steps in the push phase.

**Fitting comparison (`lares/fitting/`).** `structure_bank.py` owns a frozen bank under
`lares/fitting/structures/`: fifteen candidates ported from the 2026-08-28 search plus three
hand-written simple-family references. The ported ones had their raw observation slices rewritten to
named accessors by `port_raw_indices`, with `check_port_equivalence` proving the outputs are
identical. It was built by `deprecated/scripts/build_structure_bank.py` and is frozen. `optimizers.py` implements four methods
behind one `fit(method, structure, data)` call: `adam_baseline` reproduces the live path exactly,
`adam_scaled` gives each parameter a step proportional to its declared range plus a cosine schedule,
`multistart_adam` splits the same budget across perturbed restarts and picks on validation loss, and
`differential_evolution` is derivative-free via scipy. All four optimise the identical objective and
receive the same objective-evaluation count; wall time and transitions are reported too, because
equal evaluation counts are not equal compute. `sensitivity.py` measures how much each parameter
moves the executed action, in units of that parameter's own range. The comparison ran from
`deprecated/scripts/benchmark_fitting.py`; the selection rule declared in `benchmark.py` stays live because
`freeze_method.py` digests it.

**The final-test split is locked (`lares/eval/freeze.py`).** FR-4 requires that winner selection
and final estimation use different data, and nothing enforced it: any call could score a candidate
on `push-v2_final_test.yaml` and carry on. `evaluate_manifest` now refuses a manifest whose split is
`final_test` unless a `final_test_session` is open, which needs a complete `FreezeRecord`. That
record digests the models, every prompt template, the frozen source files, the committed manifests,
the optimizer settings, the selection rule and the budgets; `verify()` recomputes them and names
what drifted rather than returning a boolean. Write one with `scripts/freeze_method.py`, check for
drift with `--verify`, which exits non-zero if anything moved.

Inside a session every evaluation is appended to `final_test_ledger.jsonl`. Scoring the same code
hash twice is refused unless the caller passes `allow_rescore=True`, and that admission is written
into the entry. The ledger is the record of how many times the held-out data was actually looked at,
which is what a selection-effect argument needs.

**The aggregate report (`lares/eval/final_report.py`).** AC-7 asks that one documented command
regenerate the report from saved artifacts. `scripts/final_report.py` reads four streams and runs
nothing: experiment records, repair studies, ablation runs and the freeze directory. Ablation runs at
different budgets are never pooled, because arms are comparable only at a matched cost. Quantities
AC-7 requires that no artifact carries are listed in `unavailable` with the field each would come
from, so the gap names its own fix; today that is fourteen of fifteen, most of them LLM and timing
instrumentation the pipeline does not yet record.

**Archived side studies (`deprecated/`, 2026-11-09).** The intervention-guided repair loop (`hypotheses`,
`interventions`, `repair`, `study`; the AC-6 ablation found optimizer-only 0.650 against the full loop's 0.517), the
Stage F correction-LLM (`correction.py`), the Qwen failure analyst (`lares/vision/`; D-003 found it added nothing), DAgger and
replicate bundles moved to `deprecated/`, with the scripts and tests that drove them. `deprecated/README.md` lists every
moved file and keeps what this file used to say about them. `lares/repair/` now holds only the two trace modules.

Prompts in `lares/utils/policy_prompts/` (seven templates; `ideas_user.txt` and `proposals_user.txt`
demand strict JSON). Generation lives in `lares/core/policy_generation.py`.

**Generation provenance (`lares/search/generation.py`, `resources.py`, `provenance.py`;
`docs/deprecated/debug_spec.md`, progress in `docs/deprecated/DEBUG_PROGRESS.md`).** `generate_candidates` returns one
`GeneratedCandidate` per *attempt*; slot and attempt ids (`gen<g>_cand<s>_a<k>`) are allocated before
any call. Generation 0 parses `PolicyIdea`s strictly (no padding: a wrong count raises, a bad entry fails
its slot); generation 1+ parses `MutationProposal` + idea, with repair/simplification = one parent,
crossover ≥ 2, exploration may have none only with `no_parent_rationale`, and every parent drawn from
the `FeedbackBundle`'s `context_parent_ids`. One linked correction per slot, never an outer retry. Every
LLM call (model and `reasoning_effort` from the config) is one `LLMCallLedger` entry in `<log_dir>/llm_calls.jsonl` with hashed prompt and response
files; shared calls list several `attempt_ids` and are counted once. Code must declare exactly the
idea's parameters, return `self.fixed_std(mean)` (scale parameters are rejected), and use the gate
`record_gate` returns (`GATE_NOT_A_LEVER` otherwise). Records (`origin="generated"`) must carry lineage,
call references, and for evaluated candidates the objective config, hashed state and report artifacts,
a `ResourceLedger` (`environment_steps` is forbidden) and a verified reconstruction; a changed record
keeps its old version under `experiments/history/`. The archive keeps `screen_metrics` and
`confirmed_metrics` and ranks on confirmed ones.

**Research-idea ledger (`lares/research/`, `scripts/research.py`, `research/`; added 2026-10-13, triage 2026-10-26).**
One level above `ExperimentRecord`: a `ResearchIdea` is a hypothesis about the *method* with a `Prediction` that must
name a metric from `measurable_metrics()` or `RESEARCH_METRICS` with a direction and threshold, a `Protocol` declared
before any result (script, config, exact command, seeds, manifests, episode and call estimates; anything naming the
final-test split is refused), and a status that moves `proposed → approved → running → analysed → decided`, with
`deferred` (right idea, not now; re-triaged later), `rejected`, and `escalated` (negotiation rounds exhausted at the
`triage` or `verdict` stage; `idea.escalation.stage` says which). `check_idea` refuses spent or doubly declared seeds,
missing scripts and configs, and unestimated cost; `start_run` requires approval and records the Git SHA.
*Triage* (`record_triage_advice` / `record_triage_position`): the advisor's `triage` call returns approve / revise /
defer / reject per idea with reasoning; the implementer answers with its own position; equal positions resolve the
round (approve → `approved` with `approval.by = advisor+implementer` and the call id; revise → stays proposed until
`apply_revision` and the next round), unequal ones open another round whose prompt carries every earlier round, and
the round cap (`DEFAULT_MAX_ROUNDS` = 5) escalates to the user's `rule_triage`. `decide` applies the same cap to
verdicts (`verdict_rounds`) before escalating. The user's input is `research/direction.json` (`set_direction`,
history kept), shown in every briefing and recorded on each idea. `Advisor` makes five calls (`propose`, `triage`,
`analyse`, `review`, `consult`; prompts in `lares/utils/research_prompts/`), each an `LLMCallLedger` entry in
`research/llm_calls.jsonl`; each idea carries the SHA of the briefing it came from (`research/briefings/`), and the
briefing is generated from `research/constraints.json`, the seed ledger, open / deferred / recently rejected / decided
ideas, the script inventory and the handoff's status section. Append-only inspection logs: `research/proposals.jsonl`
and `research/triage.jsonl`. `loop_guard` counts propose calls rejected in full; two in a row stop `propose`.
`research/STATE.md` is regenerated by every mutating command and is never hand-edited. Tests: `tests/test_research.py`,
scripted advisor, no API key.

**Pen spinning: Eureka's task and expert in IsaacGym (`lares/envs/eureka_pen_spin/`; since 2026-12-02).** The pen-spin
benchmark is Eureka's `ShadowHandSpin` task (github.com/eureka-research/Eureka @ `9eee428`, IsaacGym Preview 4), run
unchanged, with Eureka's released `EurekaPenSpinning.pth` as the expert (sha256 `d90b6ac8...ba262`, pinned in
`expert.CHECKPOINT_SHA256`). It replaced the Isaac Lab stack, whose task and PPO expert rolled the pen about its own long
axis, which is not pen spinning (`docs/EXPERT_TASK_MISMATCH_AUDIT.md`); that stack and its results are archived (below).
- **Task.** A 24-joint Shadow Hand, palm up; 20 actions (normalised joint-position targets); 211-d `full_state`
  observation (`layout.OBS_LAYOUT`; schema id `Eureka-ShadowHandSpin-v0`); the pen's long axis is its local z;
  quaternions are (x, y, z, w). A goal orientation turns 10 degrees about a fixed transverse axis every time the pen
  comes within 0.2 rad of it, so reaching goal after goal is spinning the pen end over end. The pen moving 0.24 m from
  the goal position ends the episode. 60 Hz, 600 env steps, no domain randomisation.
- **Episode rule (ours, frozen 2026-12-02; `cases.sustained`).** Success = the episode times out without a fall **and**
  at least 60 goals are reached in its final 120 steps. `HORIZON` is 598: the first env step is a settle step that holds
  the reset posture (`cases.hold_action`). The pipeline's progress term is goals / 598. Failure labels: `dropped`,
  `no_spin`, `slow_spin`.
- **Cases.** A case is one 53-number reset draw (`cases.placements(pool_seed, n)`); the runner substitutes it for the
  task's own `torch_rand_float` call inside `reset_idx` (`runner.PlacedSpin`), so an episode is a function of its case.
  Manifests are frozen under `config/eureka_pen_spin/manifests/` (`cases.freeze_manifest_set` refuses a shared placement
  and a changed file). Pool seeds live in the `eureka_pen_spin_pool` ledger namespace, 6000 and up.
- **Two interpreters.** The orchestrator, tests and drivers run in `.venv-metaworld`. The simulator runs only in
  `~/isaacgym_env` (Python 3.8, torch 2.1.2+cu118; `~/isaacgym`, `~/Eureka`). `backend.EurekaPenSpinStream` is the
  pipeline "env": `evaluate_manifest` hands it a whole manifest and it runs `python -m lares.envs.eureka_pen_spin.child
  <request.json>` under that environment, **one fresh process per evaluation, the whole manifest as one batch**. The
  child rebuilds a generated policy from `policy._generated_source`, runs it on the CPU and executes
  `clamp(mean, -1, 1)`. Everything the child imports must stay Python 3.8 compatible (`runner.py`, `child.py`,
  `expert.py`, `cases.py`, `layout.py`, `spin_geometry.py`, and what they pull from `lares.eval` / `lares.core`).
- **Stream interface.** `evaluate_manifest_batch`, `collect_traces` (observations and actions `(cases, T, dim)`),
  `reset_observations`, `query_actions` (an actor's raw output at given observations, no simulator), and for plateau
  repair `demonstrations` / `repair_request` (the orchestrator calls them when the demonstration env has them).
  Trace packets: `lares/repair/eureka_traces.py` (16 uniformly spaced keyframes of the first two successful expert
  episodes; a 16-frame packet aliases the expert's fast cycle, which is a known limit, not a tuned choice).
- **Expert qualification (2026-12-02, `qualification.py`, `scripts/run_eureka_pen_spin.py --study
  expert_qualification`; `logs/eureka_pen_spin/expert_qualification/summary.json`).** On two fresh 256-case manifests
  (seeds 6001, 6002) the expert scores 235/256 on each (0.918, Wilson [0.878, 0.946]); every failure is a drop; median
  392 goals per episode, at least 72 goals in the tail of every completed episode, about 20.7 end-over-end turns
  against 3.5 axial. A second fresh process reproduces all 256 episodes exactly. **A case's outcome depends on its
  batch:** the first 64 cases alone agree with the 256-batch on 62 of 64 outcomes and are step-identical in only 37.
  Holding the reset posture scores 0/256 (33 drops). About 22 s per 256-case process on the T4.
- **R-149 result (D-102, supported; direction V4 T1, 2026-12-02).** `teacher_signal.py` (`--study v4_t1_teacher_signal`;
  `expert.ReplayController` / `backend.ReplayActor` send a recorded `(cases, T, 20)` action array open loop). Closed-loop
  expert minus other-episode replay on four fresh 64-case manifests: +0.930 [0.898, 0.961] (238 vs 0 of 256; the replay
  drops the pen in 255). 46% of the expert's executed action components are interior (the old PPO expert: 0.02%),
  sign flips on 16% of joint-steps, 13 principal components for 90% of action variance. Block-swap shadow queries
  (`swap_queries`, never executed, off-distribution) move the executed action by 0.66 (pen), 0.55 (hand), 0.38 (goal),
  0.13 (previous action) against 0.63 for a whole-observation swap. **Goal credit is about 3.5 times the net rotation
  about the spin axis** (10.9 goal-turns against 3.1 net turns per episode; 26% of steps rotate backward), and the
  episode rule's tail condition can be met with no net rotation in that window; the rule was not changed. Report with
  videos: `docs/reports/r149_t1/`. **Bites:** a seed-ledger entry marks a seed *spent*, so `research.py start` refuses
  an idea whose own seeds were entered before the run (a frozen manifest listed in `protocol.manifests` is the
  reservation; add ledger entries after the run); a same-case replay is step-identical on this backend, so an
  open-loop control must replay another case's actions.
- **R-150 result (D-103, refuted; 2026-12-02).** `symbolic_bootstrap.py` (`--study v4_t2_symbolic_bootstrap`): four
  hand-authored stateless gaits (`LIBRARY`, hashed into the config's `frozen` block with the selection rule;
  `require_frozen` refuses a mismatch). The selected one (`goal_chaser`) added +0.263 rad [0.019, 0.507] of net
  rotation over the hold on 128 paired cases against a predicted pi/2, reached no goal anywhere and dropped the pen 39
  times to the hold's 14. A gate of "keeps the pen and rotates the right way" passes without competence: require goals
  reached. These were the first symbolic policies scored on this task. Report: `docs/reports/r150_t2_bootstrap/`.
- **R-153 result (D-104, refuted; 2026-12-02).** `capacity_parent.py` (`--study v4_t5_capacity_parent`): two frozen
  families (`SOURCES`: `affine` 64 coefficients, `gated` 244; hashed in the config) fitted to the expert's executed
  actions by MSE and rollout-selected. Competence gate (3 goals and retention through step 300): 0 of 128 for both
  finalists and the hold; no case passes one goal. Held-out action variance explained 0.19 and 0.37 with no
  train/held-out gap (capacity, not overfitting). The fitted affine controller makes 1.6 rad of net rotation against
  the hold's 0.07, with 47 drops against 14. Deferred behind a goal-reaching parent: R-151 (takeover gate), R-152
  (packet coverage), R-154 (trace versus no-trace repair, 48 LLM calls). Report: `docs/reports/r153_t3_capacity/`.
- **R-155 result (D-105, refuted; 2026-12-02).** `observation_audit.py` (`--study v4_omitted_observation_audit`;
  archive-only, reads R-153's trace, split and affine state from `source_dir`). Reading the omitted observation blocks
  lowers held-out normalised action error by 0.025 [0.024, 0.027] against an equal 500-coefficient expansion of the
  retained inputs (predicted 0.10). That retained-input expansion (linear, squared, pairwise products; forward
  selection per joint) explains about 84% of held-out action variance against 19% for the affine family: R-153's
  limit was functional form, not inputs. Reconstruction only; it has not predicted rollout here.
- **R-156 result (D-106, refuted; 2026-12-02).** `interaction_parent.py` (`--study v4_interaction_capacity_parent`):
  sparse corrections on the frozen affine controller, emitted as checked `GeneratedPolicy` sources (`source`,
  `fit_arm`; `spec_hashes` must equal the config's `frozen` block). Interaction dictionary 83.6% / 92.8% of held-out
  action variance at 512 / 2048 coefficients, additive control 79.4% / 91.7%, yet competence gate 0 of 128 for every
  arm. **Control worsens as reconstruction improves:** drops 88 (interaction), 66 (additive), 34 (affine) of 128, and
  both sparse arms rotate the pen backward. Teacher-state reconstruction does not transfer to closed loop here.
  Report: `docs/reports/r156_interaction/`.
- **R-158 result (D-107, supported; 2026-12-02).** `learner_disagreement.py` (`--study
  v4_archived_learner_action_support`; archive-only, the expert queried at archived observations). Share of steps
  with expert/controller disagreement above 0.20: 1.000 on the interaction controller's own states against 0.444 on
  time-matched held-out teacher states (+0.556 [0.475, 0.635]); mean disagreement 0.92 against 0.12. On teacher
  states the controller is poor only in the first hundred steps (gate rate 0.46, then at most 0.02): the opening
  transient is where the fit is thin and where its rollouts diverge. The 0.20 gate saturates for the affine controller.
- **R-151 result (D-108, supported; 2026-12-02).** `takeover.py` (`--study v4_t3_teacher_recovery_gate`;
  `expert.TakeoverController`, `backend.TakeoverActor(first, second, switch_step, state_dir)`, child kind `takeover`;
  `record_gif.py --actor takeover:<step>:<actor>`). Frozen affine controller to step 120, then the expert in the same
  rollout: sustained success +0.309 [0.252, 0.366] over affine continuation (79 vs 0 of 256), identical prefixes. The
  expert recovers 42.5% of the 186 cases still holding the pen (98.4% from reset on the same cases) and drops more
  pens than continuation (158 vs 84). Takeover states are 0.94 from the nearest demonstration (teacher's own: 0.027).
  An oracle diagnostic only. Report: `docs/reports/r151_takeover/`.
- **R-161 result (D-109, inconclusive; 2026-12-02).** `learner_corrections.py` (`--study
  v4_verified_learner_corrections`): 120-step expert windows after takeovers that verifiably recovered (steps 48, 72,
  96, 120; about 45% recover at each) against step-matched teacher labels, partitions grouped by source reset case.
  **Stopped at the capacity check, no candidate rollout:** the 2048-cap learner fit explains 0.82 of its held-out
  target but 0.15 of the takeover-state actions (required 0.80). Recovery labels raise held-out recovery-window
  reconstruction from 0.50 to 0.76. Manifests for seeds 6141 (probe) and 6142 (confirmation) are frozen and unrun.
  Still deferred: R-152, R-159, R-160. Report: `docs/reports/r161_corrections/`.
- **Direction V5 (2026-12-13, `docs/NEXT_RESEARCH_DIRECTION_V5.md`): the first LLM runs on this task.** Code:
  `lares/envs/eureka_pen_spin/v5_pipeline.py` (R-162 confirmation, study `v5_pipeline_benchmark_confirmation` of
  `run_eureka_pen_spin.py`), `lares/envs/eureka_pen_spin/v5_llm.py` + `scripts/run_v5_llm_studies.py --study
  v5_parent_search|v5_trace_vs_numeric` (R-157, R-154: their own request chains on the pipeline's `_LLMSession`,
  `_SlotValidator`, prompts and ledger, not the orchestrator), `scripts/eureka/render_v5_videos.sh <r162|r157|r154>`,
  `scripts/build_v5_presentation.py` (writes `docs/reports/v5_presentation/` and its ZIP from saved summaries only).
  Mock tests: `tests/test_v5_studies.py`. Pool seeds 6050-6059, 6090-6096, 6200-6232 are V5's.
- **R-162 result (D-110, refuted).** The pipeline (`run_full_evolution.py`, six copies
  `config/eureka_pen_spin_v5_pair{1,2,3}_repair_{on,off}.yaml`, current plateau settings): 12 calls, all valid, every
  trigger fired, all three trace repairs executed; every finalist 0/128 sustained on fresh confirmation (expert 118/128).
  Both arms at the floor; one trace rewrite reached a goal in 26/128 cases with twice the drops.
- **R-157 result (D-111, refuted).** Three no-trace lineages of four requests: 12 valid controllers, no goal on the
  screen, competence gate 0/128 for every finalist; the parent `L0_r2` (`logs/eureka_pen_spin/v5_parent_search/`,
  pinned by hash in `v5_trace_vs_numeric.parent`) adds +1.51 rad of forward rotation over the hold. Not eligible, so
  R-154 ran as a weak-parent pilot.
- **R-154 result (D-112, refuted; weak-parent pilot).** Four blocks x two arms x six requests (48 calls, one invalid);
  TRACE requests = NUMERIC requests + a 16-keyframe packet of two successful expert episodes (seed 6058, expert 8/10).
  Both arms 0/1024 sustained on fresh confirmation (6054-6057; expert 235/256). TRACE finalists rotate +2.3 rad more
  and drop in +63 pp more cases (953 vs 312 of 1024), gate 8 vs 0 of 1024. Both at the floor; not equivalence.
  Report: `docs/reports/v5_presentation/report.html`; videos `logs/eureka_pen_spin/v5_videos/`.
- **Looking at it.** `scripts/eureka/record_gif.py` renders a manifest rollout of the expert, the hold pose or a
  generated policy to GIF and MP4 (`logs/eureka_pen_spin/gifs/`). `scripts/eureka/expert_check.py` is the audit's
  standalone instrument (Eureka's own env and reset stream, no manifest); `spin_geometry.spin_summary` is the numpy-only
  axial-versus-end-over-end measure both use.
- **Bites.** `import isaacgym` must come before `torch` in any process that touches the simulator; `~/isaacgym_env/bin`
  must lead `PATH` (gymtorch builds with `ninja`); Hydra compose of Eureka's config fails, so the runner loads the task
  YAML with OmegaConf; camera sensors need `gym.fetch_results(sim, True)` before `step_graphics`; never put `~/Eureka`
  itself on `PYTHONPATH` (it shadows `isaacgymenvs`); the goal quaternion has norm 1.281; the task's `rot_dist` accepts
  the goal turned half a turn, and the expert uses it (it tips the pen over about every 0.6 s), so goal count
  overstates net rotation: use angular-velocity integrals, not pose differences, which alias at this speed; IsaacGym's
  teardown can crash after results are written, so the child ends with `os._exit(0)`; code extraction keeps only the
  generated class, so module-level constants in a reply are dropped.
- **Adding a study.** A simulator-only study is one module under `lares/envs/eureka_pen_spin/` exposing `run(...)` plus
  one entry in `scripts/run_eureka_pen_spin.STUDIES`. An LLM study goes through `run_full_evolution.py` and the
  orchestrator. Score one manifest per fresh process, compare arms on identical manifests, and do not compare a case
  across batches of different composition.

**Archived: axial-roll pen spinning on Isaac Lab (R-038 to R-148, D-034 to D-101; archived 2026-12-02).** The vendored
Isaac Lab env scored roll about the pen's long axis and its PPO expert did exactly that, so every one of those results
is about axial rolling, not pen spinning. Code is under `deprecated/` (`lares/envs/isaac_pen_spin/`,
`lares/repair/pen_spin_traces.py`, `lares/core/module_contract.py`, `scripts/run_shadowhand_spin_studies.py`,
`scripts/isaac/`, `config/pen_spin_plateau_repair.yaml`, `config/shadowhand_spin_stages.yaml`, `config/pen_spin/`, and
their tests); nothing there is imported, run or tested. Its frozen manifests (`config/manifests/pen_spin_*`,
`shadowhand_spin_q1_*`) and seed-ledger entries stay in place, because the research ledger names them and the seeds stay
spent. What this file used to say about it, study by study, is `deprecated/docs/PEN_SPIN_AXIAL_NOTES.md`; the index is
`deprecated/README.md`; the session summaries are `docs/SESSION_*_PEN_SPIN_SUMMARY.md`. Method lessons that carry over:
score one rollout per fresh process; size a paired instrument to the effect before calling it null (two policies
disagree on a large share of cases); imitation loss does not track success; a static source audit finds code paths, not
active feedback; a gate on small perturbations does not qualify a controller for the full motion. R-148 ran but was
never recorded in the ledger and its idea is still `approved`; its script is archived, so it cannot be started again.

### The `SymbolicPolicy` contract

Everything depends on `lares/core/symbolic_policy.py`. A generated policy must:

- be a class named exactly `GeneratedPolicy(SymbolicPolicy)`, constructed as `(obs_dim, action_dim)`
- `forward(obs) -> (mean, std)`, both `(batch, action_dim)`, `std > 0`, differentiable to `nn.Parameter`s
- read the observation **only** through `self.obs_field(obs, "<name>")`. Raw slicing such as
  `obs[:, 0:3]`, `obs.narrow(...)` or `torch.split(obs, ...)` is rejected by an AST check.
  `obs.shape[0]` is fine.
- contain **no** NN modules (`Linear`/`Conv`/`LSTM`/…) — `validate()` rejects them
- declare `get_param_ranges() -> {param_name: (lo, hi)}` for every parameter, with initial values
  inside their own ranges; training calls `clip_params()` after every gradient step
- keep row `i` of the output dependent only on row `i` of the input, and actually respond to every
  field the schema marks `required` (for MetaWorld: `tcp`, `obj`, `goal`)
- return `std = self.fixed_std(mean)`; the action scale is fixed (`fixed_action_scale`, default 0.1)
  and a parameter that only moves the scale is rejected in generation
- optionally expose a phase gate as `g = self.record_gate("name", g)` and *use* `g`. The recorded
  value is detached; the returned value is what an override forces, and a gate whose forced value
  never changes the action fails validation (`gate_not_a_lever`).

**Observation schema (`lares/core/obs_schema.py`).** `get_obs_schema(env_id)` returns the layout and
raises for an unknown task rather than handing back a blank one. `ObsSchema.check_against_env`
compares `tcp`, `obj`, `obj_quat` and `goal` against what the simulator reports, which is the check
that would have caught the original `push-v2` failure. Fields with no simulator accessor are listed
by `unverifiable_names()` rather than silently passed. Infrastructure binds the schema with
`set_active_schema` or the `active_schema` context manager before constructing a policy; the policy
captures it at construction.

**Validator (`lares/core/policy_validator.py`).** `validate_policy(...)` returns a
`ValidationReport` collecting every defect, each with a stable category string, rather than raising
at the first. Categories cover raw indexing, missing schema, forbidden modules, undeclared and
phantom parameters, inverted ranges, out-of-range initial values, wrong shapes, non-finite output,
non-positive `std`, batch coupling, insensitivity to a required field, gate-telemetry misuse and
serialization. Probes run at several observation scales because a distance gate with a 0.06 m
threshold is fully closed at unit scale, which would make both the coupling and sensitivity checks
measure nothing. `GateAggregator` turns per-step gates into the statistics AC-2 asks for.

Generation flow in `generate_candidates()` (two-phase, the only path the orchestrator runs; the single-phase
exploration and trace-repair slots share its validator and correction loop): format prompts → LLM call →
regex-extract code block → find `class GeneratedPolicy` → write temp file
(`imports + generated_code + tests/test_generate_policy.py`) → run as subprocess and require `"Success!"` → only
then `exec()` in-process and `validate()`. Failures are fed back to the LLM as one linked correction per slot
(`_correct_until_valid`). `policy_gen_two_phase: true` is required: it first asks for JSON design ideas
(`ideas_*.txt`), then implementations (`policy_impl_mode: batched | per_idea`).

## Development Workflow

The research loop is driven by the ledger under `research/`, not by the prose files. Skills:
`/research-cycle` runs the loop; `/research-status` reads the state. Roles (changed 2026-10-26): the **user**
sets a research direction (`python scripts/research.py direct "..."`) and does not review ideas one by one;
the **advisor** (gpt-6.1-sol through `research.py propose|triage|analyse|decide --review`) proposes ideas,
decides approve / revise / defer / reject per idea and judges numbers; **Claude** states its own triage position
and verdict, argues disagreements, writes all code, runs all protocols. An idea moves only when advisor and
Claude state the same position; a disagreement goes another round with Claude's argument in the prompt, and
only after the round cap (5) is the idea `escalated` for the user to `rule` (triage) or `decide --ruling`
(verdict). Claude never uses `rule` or `--ruling`.

1. `python scripts/research.py state`; set the direction if the user gave one. Take the first "Needs attention" item.
2. Nothing open: `research.py propose --n 3`, then `research.py triage`; answer each idea with
   `research.py position <id> --position ... --reasoning "..."`. Agreed revise → `revise --patch`, then triage again.
3. Approved idea: write the code its protocol names, run focused tests, `gpu test`, `research.py start`, run the
   exact protocol command on the GPU box (box stays up for the session; `gpu stop` only at the end).
4. Write `research_result.json` (`metrics`, `controls`, `artifacts`, `notes`), `research.py record`, your own
   `verdict` **before** `analyse`, then `decide --review --handoff`; on disagreement restate and review again.
5. Commit the ledger, code and handoff together, naming the idea id. Then propose again. The loop stops when
   two propose calls in a row are rejected in full (`propose` refuses; ask the user for a new direction), when
   something escalates, or when the user interrupts.
6. Preserve existing user changes and avoid unrelated refactoring. Stop for a destructive action, a missing
   requirement, or any spend no agreed triage covers.

Inspection logs: `research/proposals.jsonl` (every proposal, parsed or not), `research/triage.jsonl` (every
round: advisor decision and reasoning, Claude's position and reasoning, outcome), `research/llm_calls.jsonl`.
`docs/deprecated/IMPLEMENTATION_PROGRESS.md` and `docs/deprecated/DEBUG_PROGRESS.md` are frozen history (2026-10-13); do not add to them.
`RESEARCH_HANDOFF.md` holds ideas and process only (rewritten 2026-12-01): where the research stands, how it is run,
what each arc taught, the open questions, and a decision log to which `research.py decide --handoff` appends one line
per decision. The full decision blocks (every metric and control) go to `docs/research_data/decision_blocks.md`; the
pre-ledger evidence log is `docs/research_data/evidence_pre_ledger.md`; index in `docs/research_data/README.md`. The
research briefing reads the handoff's "Where this stands" and "Questions requiring a research decision" sections, so
keep those current and keep exact numbers out of the handoff.

## Things that will bite you

- **MetaWorld 3.0 is installed, but all task names in this codebase are `-v2`.**
  `make_metaworld_env()` rewrites `-v2` → `-v3` and looks up `ALL_V3_ENVIRONMENTS`. Keep using the
  `-v2` spelling in configs and dicts; do not "fix" it to `-v3`.
- **`use_mt1: true`** (in `run_full_evolution.yaml`) makes `push-v3` fully observable with valid
  `rand_vec`s, and now *requires* an explicit task pool: `make_metaworld_env(cfg, seed, tasks=...)`
  raises without one. `env_wrapper.reset(case)` installs `case.task_id` and reseeds with
  `case.reset_seed`. There is no `_mt1_rng` and no hidden task stream. The non-MT1 path sets
  `seeded_rand_vec = True` so its placement draw also follows the case seed.
- **Every reset names its case.** `env_wrapper.reset()` with no argument raises. That is deliberate:
  it is what makes an episode a function of its case rather than of how much work preceded it.
  Mocks accept `case=None`; use `lares.eval.manifest.synthetic_cases()`
  for backends with no placements to name.
- **`get_dict()`**: env state is read through `env._env.get_dict()`, which MetaWorld V3 does not
  provide. `_patch_get_dict()` in `lares/utils/metaworld_env.py` attaches a picklable `_GetDict`
  shim whose aliases (`tcp`/`hand_pos`/`gripper` are one array, `obj`/`handle`/`current_pos`
  another) exist for prompt vocabulary. Its original consumer, the reward-search pipeline, is gone —
  keep it only for LLM-generated policies. New tasks need their variables exposed there.
- **Rendering**: MuJoCo needs `render_mode="rgb_array"` at *construction* and `MUJOCO_GL` set *before*
  the env is built. Call `ensure_mujoco_headless_gl()` early. `record_episode_gif()` silently logs
  "No frames captured" rather than raising.
- **`lares/core/training_pipeline.py` has no `__main__`** — it is a library; drive it through
  `scripts/run_full_evolution.py`.
- **Rollout logic is still duplicated, three ways** — `generate_dataset` and `_collect_trajectories` in
  `training_pipeline.py`, plus `lares/eval/runner.run_episode`, which `evaluate_policy`,
  `run_full_evolution.evaluate_expert_policy`, the expert-trace collector and (since 2026-11-09)
  `record_episode_gif` all go through. Change one, check all three. (The fourth copy, the Isaac smoke stages'
  `evaluate_stage_policy`, was archived on 2026-11-15.)
- **`best_policy_code.py`, `best_policy.pt`, `gen_<N>/data.pkl`** are *runtime outputs* written into
  `log_dir`, not repo files. `logs/` and `*.pkl` are gitignored. `config/manifests/*.yaml` is the
  exception: manifests are committed because they define the evaluation contract.
- **Phase 7 is blocked until Stages A–F of `docs/deprecated/debug_spec.md` are complete**, not merely the Stage D smoke
  test. Stage F tests the main repair hypothesis, so a final evaluation before it would freeze an
  incomplete method. Do not open the final-test split or run Qwen/E10 before then.
- **The saved incumbent scores 0.00, not 0.30.** `logs/evolution/best_policy_code.py` is generation
  2 candidate 0, which its run reported at 402.76 reward and 0.30 success on 10 unmatched episodes.
  Re-scored on the development manifest it gets ~105 reward and 0.000 success. Treat 0.00 as the
  incumbent; see `docs/research_data/evidence_pre_ledger.md`.
- **The pen-spin simulator is a different Python.** IsaacGym lives in `~/isaacgym_env` (Python 3.8) on the box and is
  reached only through `EurekaPenSpinStream`'s child process; the pipeline's own venv cannot import it, and the child
  cannot import anything that needs Python 3.10 syntax at runtime. See "Pen spinning" above for the rest.

## Logging

`lares/core/training_logger.py` defines every metric key as a constant (`BC_*`, `RL_*`, `EVO_*`) —
use those constants, never string literals, so `plot_training_dynamics.py` keeps working.
`TrainingLogger` appends JSONL to `<log_dir>/<run_id>.jsonl` (`run_id` defaults to a `%Y%m%d_%H%M%S`
timestamp). `run_full_evolution.py` writes flat into `log_dir` (default `./logs/evolution`):
`demo_<env>.pkl`, `best_policy_code.py`, `best_policy.pt`, per-generation LLM responses and code, and
optional demo GIFs under `gen_<N>/`. Pen-spin studies write under `logs/eureka_pen_spin/<study>/`; a stream keeps
each evaluation's request, response, log and trace in its work dir.

## Remote GPU server

Code is written and edited **locally**; tests and experiments **run on the server**. Everything goes
through `scripts/gpu.sh`, symlinked as `gpu` on the PATH (`~/.local/bin/gpu`). The instance is EC2
`i-00844bdd35e7d6f96` (`LLM-symbolic-backup`, g4dn.2xlarge, Tesla T4, us-east-1), reached with AWS
profile `ec2-control` and key `~/.ssh/sybolicRL.pem` as `ubuntu`. The public hostname changes on
every start, so never hard-code it or use the `sybolicRL` entry in `~/.ssh/config`; `gpu` looks it up.

```bash
gpu status                 # stopped|running + current hostname
gpu start                  # start, wait until sshd answers
gpu test                   # sync, then every test file (unittest ones + self-running ones)
gpu test tests.test_search # sync, then specific unittest targets
gpu run python scripts/lock_baseline.py   # sync, then any command in ~/LaRes, venv + MUJOCO_GL=egl set
gpu get logs/evolution ./remote_logs      # copy results back
gpu connect ['cmd']        # plain ssh (no sync)
gpu stop                   # ALWAYS stop when done: the instance bills by the hour while running
```

- `sync` copies the local working tree (tracked + untracked-not-ignored files, uncommitted edits
  included) into `~/LaRes` and deletes files removed locally. No commit or push is needed to test.
- The server's git HEAD is left where it is; its `git status` shows the synced local edits. That is
  expected. Commits are made locally and pushed to GitHub from the Mac.
- **Guard:** sync refuses if the server's HEAD is not in the local repo, or if any server file changed
  since the last sync. Do not edit code on the server; if it happened, `gpu pull` fetches server
  commits into `gpu/<branch>` (then `git merge --ff-only gpu/<branch>`). Uncommitted server edits
  must be committed on the server first.
- Long runs: `gpu run 'nohup python ... > run.log 2>&1 &'`, then `gpu connect 'tail run.log'`.
  Do not start full training or large experiments without the user's approval (see workflow rules).
- `OPENAI_API_KEY` is not set in the non-interactive ssh shell, so LLM tiers of the tests skip.
- The box also holds the pen-spin simulator: `~/isaacgym` (Preview 4), `~/Eureka` and the `~/isaacgym_env` venv. They
  are not synced or checked in; `gpu run` uses `.venv-metaworld`, which starts the IsaacGym children itself.
- `~/IsaacLab` and the Isaac Lab venvs are still on the box but nothing live uses them.

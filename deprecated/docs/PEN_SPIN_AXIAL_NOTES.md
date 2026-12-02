# Axial-roll pen spinning: what CLAUDE.md said until 2026-12-02

Everything below is copied verbatim from `CLAUDE.md` as it stood when the Isaac Lab axial-rolling stack was archived
(2026-12-02). The task it describes scored roll about the pen's own long axis, which is not pen spinning; see
`docs/EXPERT_TASK_MISMATCH_AUDIT.md`. Paths are the old live paths: prefix them with `deprecated/` (and
`scripts/run_shadowhand_spin_stages.py` is now `deprecated/scripts/run_shadowhand_spin_studies.py`,
`lares/envs/isaac_lab_adapter.py` is `deprecated/lares/envs/isaac_lab_launch.py`). Nothing here is maintained.

## Shared-helper notes

**Shared helpers (added 2026-10-14; one copy each, every older name re-exports them).** `lares/utils/hashing.py`
(`sha256_bytes/text/file`, and the 16-character `short_hash_*` used by `freeze.py` and `source_hash`; the
prefix length is a stored format), `lares/utils/gitstate.py` (`git`, `worktree_state`, `require_clean_worktree`),
`lares/utils/seeds.py` (ledger reader, `spent_seeds`, `manifest_pool_seeds`; scans `config/**` *and*
`logs/**` manifests for every caller, where the research ledger used to scan `config/` only),
`lares/utils/env_ids.py` (`resolve_registry_env_id`, the v2→v3 rule), `lares/eval/stats.py` (`t_summary`,
`t_interval`, `t_bounds`, `win_loss_tie`: the one Student-t rule behind promotion, Stage E/F reports and the
comparison scripts), `lares/fitting/diagnostics.py` (`per_axis_mse`, `bound_activity`, `loss_by_phase`, so
`fitting` no longer imports them from the pipeline module) and `structure_bank.load_structures(ids)`.
`lares/utils/__init__.py` resolves the MetaWorld builders lazily so these import without MetaWorld.
Added 2026-11-03 (repo-wide simplification pass): `lares/utils/jsonl.py` (`read_jsonl`, `append_jsonl`: every ledger
reader/appender delegates here), `lares/utils/clock.py` (`now_iso`, `run_stamp`: the two timestamp formats), `lares/utils/cli.py`
(`separator`, `load_yaml`, `require_api_key`, `openai_client`: what every `scripts/*.py` used to carry its own copy of),
`gitstate.rel` (path relative to the project root), `lares.eval.manifest.unique_manifests`, `lares.eval.stats.block_contrast`
(the per-block paired contrast every pen-spin study summarises), and in `lares/envs/isaac_pen_spin/`: `cases.OBS_DIM`
(derived from the layout; no more literal 157), `cases.freeze_manifest` / `freeze_manifest_set` / `role_manifests` (the
build-or-load-and-refuse-if-different idiom, placement disjointness through `assert_disjoint`, role slices keeping the
`<id>:<role>` manifest id), `protocols.child_cell`, `protocols.build_single_manifest`, `protocols.aggregate_vs_expert`.
Scripts import helpers from `lares`, never from another script.
`lares.fitting.objectives.EXECUTIONS` is the execution-contract registry (`execute()` is a lookup), and
`lares.core.policy_generation.DEFAULT_POLICY_IMPL_MODE` / `normalise_impl_mode` is the one `policy_impl_mode` rule
(`load_config` calls it; the config loader no longer has its own spelling).
Added 2026-11-09 (second simplification pass, `/simplify`): `lares/utils/cli.self_argv` (the interpreter + `-u` + script +
`--config` prefix every one-rollout-per-process child is spawned with), `policy_generation._correct_until_valid` (the one
linked-correction loop behind the per-idea implementer, the single-phase exploration and the trace-repair slot),
`policy_generation.validation_batch_path` (the slot validator writes the harness's `data.pkl` itself when none is given;
nothing else writes one), `training_pipeline.llm_evolution(plan=...)` (the one generation front-end; a `TwoLanePlan`
selects the two-lane generator), `EvolutionOrchestrator._objective_config` / `_unfitted_fit` (the recorded fitting
config and the fit-shaped result of an unfitted or searched candidate), `run_full_evolution.orchestrator_from_config`
(the one orchestrator construction; callers pass overrides), `training_pipeline.DEFAULT_BC_BATCH_SIZE` / `DEFAULT_BC_LR`
/ `FIT_VAL_FRACTION` / `FIT_SPLIT_SEED` (the fitter's constants, which `load_config` and `freeze_method.py` read),
`lares.utils.seeds` memoises the manifest scan per process, `ObsSchema.field` is a
dict lookup and `RolloutGeometry` slices numpy directly, and `record_episode_gif` runs the shared
`lares.eval.runner.run_episode` with a frame-capturing observer. Pen-spin studies share their prologue:
`protocols.roles` / `manifest_path` / `disjoint_from` / `cached_json` / `freeze_json` (was `scalar_tuning._freeze_json`)
/ `learner_drive_params` / `load_cell` (was `learner_recovery._load`) / `isaac_shell` (the one
`bash -c "source <isaac_env> && ..."` launcher) / `study_cell` (every module's `_child` wrapper; the study name comes
from `protocol_cfg["study"]`, which `run_shadowhand_spin_stages.run_study` sets) / `diverged_envs`;
`cases.require_frozen` / `load_frozen` / `manifest_record` / `freeze_roles`; and `block_study.py`
(`make_slot_generator`, the one `PlateauSlotGenerator` construction for the LLM block studies, plus `parent_like`,
`arm_needs_generation`, `started`, `screen_best`, `attempts_record`). `run_shadowhand_spin_stages.PEN_SPIN_STUDIES` is a
module-level name-to-module dict resolved lazily by `study_module()`, so `--help` imports no study, and `isaac_app(cfg)`
is its one launch/close context manager. Removed as dead: the legacy single-phase entry points
(`get_symbolic_policies`, `_generate_single_phase`, `valid_policies`, `_extract_n_policy_codes`, `obs_description_dict`),
`fit_with_objective`, `MutationProposal.bypasses_llm` / `check_outcome`, `SymbolicPolicy.clear_gate_overrides`,
`sha256_json`, `freeze.hash_text`, `ALL_CATEGORIES`, `TrainingLogger.advance_step` and its W&B/TensorBoard mirrors, the
orchestrator's `rl_iterations` / `rl_episodes_per_iter` / `train_cases` / `gif_case` / `sampling` / `val_fraction` /
`split_seed` / `demonstration_actor` arguments, the `lares.fitting` / `lares.research` package re-exports (import
the submodules), `cases.REDUCERS`, `gait_repair.role_manifest` and `clamp_qualification._study_name` (the
``"r080" in out_path`` sniff). Archived code under `deprecated/` that used these names is listed in `deprecated/README.md`.
Added 2026-11-14 (third pass, findings from six Opus reviewers after the OpenAI credit ran out): `_call_llm` retries
only transient errors (rate limit, connection, 5xx; `_LLM_MAX_ATTEMPTS` = 8 with exponential backoff) and raises
`RuntimeError` on anything else, so a spent credit balance or a bad key stops the run at once instead of looping
1000 times and exiting 0; the validation harness subprocess has a wall-clock cap (`VALIDATION_TIMEOUT_S` = 600, a
timeout is a harness failure that gets the slot's one correction); the validator reports a NaN output as `NON_FINITE`
only (`_has_nan`), not also as batch coupling or irreproducible telemetry; `manifest_pool_seeds([])` scans nothing
(it used to fall back to the whole repo, so research tests read real manifests); `training_pipeline._rank_cleared`,
`EvolutionOrchestrator._score_on_promotion_set` and `_finish_plateau_log` are the one copy of the challenger ranking,
the promotion-set scoring and the plateau log's closing; `obs_schema._register_scaffold_schemas` builds both 177-d
layouts; `run_full_evolution._save_best` writes the best policy for both entry paths;
`dense_fit.build_policy(obs_dim=, action_dim=)` is the one pen-spin policy rebuild (the Isaac child, a saved incumbent,
a reloaded generation, the residual); `block_study.make_slot_generator` no longer writes its own `data.pkl`; pen-spin
manifests are checked for disjointness before they are written. Removed as dead: `seeds.seed_conflicts` /
`reserve_seeds` / `clear_manifest_cache`, `plateau_trigger(already_fired=)`, `PlateauRepairPlan.exploration_slots` /
`reference_ids` / `parent_sources`, the orchestrator's `plateau_log` and `run_manifest_ref`,
`pipeline_backend.make_temp_stream`, `cases.split_placement`, `protocols._child`.
Archived 2026-11-15: the BC + GRPO smoke stages of `run_shadowhand_spin_stages.py` and `IsaacLabSingleEnvAdapter` (see
"Isaac Lab ShadowHandSpin smoke stages" below). `behavioral_cloning`, `rl_finetune` and `_collect_trajectories` stay in
`training_pipeline.py` because live tests exercise them; no entry point calls them.
GPT review 2026-11-19 (gpt-6.1-sol, six packets): `protocols.load_cell` returns a plain dict of arrays, not a lazy
`NpzFile`; `generation.write_artifact` refuses an outside-root path before writing; `run_cell` / `pipeline_child` attach
the controller inside the runner's `try`; `gpu sync` resolves the host once, survives a deleted last path and writes its
guard manifest atomically. Two sync guard gaps are open (server-side untracked additions are not detected; a synced
untracked file deleted locally stays on the server); see `docs/PIPELINE_STATE.md`, "GPT review on 2026-11-19".

## The pen-spin section

**Shadow Hand pen spinning (`lares/envs/isaac_pen_spin/`; R-038 to R-042, 2026-10-27).** The env is vendored from
the box's Isaac Lab checkout. `spin_rate` is roll about the pen's own long axis, and success is per step, so the
episode rule is ours: `cases.sustained` (time-out without a fall, and the predicate on all of the final 60 steps;
D-034). `cases.py` and `layout.py` are numpy-only: manifests from pool seeds, the 157-d layout, reducers.
`runner.PenSpinBatchRunner` writes each case's placement into the simulator.
- **One rollout per process.** A second rollout in one Isaac process is not reproducible (D-034). A case's outcome
  also depends on what the rest of its batch runs (D-035, D-037), so every protocol scores one manifest per fresh
  process.
- **Expert (D-036).** `logs/pen_spin/r040_ppo_expert/train/model_8239.pt` (PPO, `ppo_expert.PPOController`)
  qualifies on all three stages. The scripted `scripted_expert.FeedbackGait` does not (D-035). The expert needs
  feedback: a replay of its own actions scores 0/40 (D-037).
- **Pipeline (R-042).** `pipeline_backend.IsaacPenSpinStream` is a pipeline "env". `evaluate_manifest` hands it a
  whole manifest, and it runs `pipeline_child` under Isaac's environment. It rebuilds the generated policy from
  `policy._generated_source`, runs it on the CPU, and executes `clamp(mean, -1, 1)`, not `tanh`.
- **Orchestration.** The orchestrator runs in `.venv-metaworld`, which has openai; Isaac's Python does not.
  `run_full_evolution.py --config config/pen_spin_plateau_repair.yaml --study keyframe_repair` drives a parity gate,
  then per block a prefix run that stops at the plateau trigger (`plateau_fork={"phase": "prefix"}`). Three
  continuation arms then run in copies of it (`no_trace`, `uniform`, `event`; keyframes in
  `lares/repair/pen_spin_traces.py`), followed by fresh evaluation. Mocked gate: `tests/test_pen_spin_pipeline.py`.
- **R-042 result (D-038, refuted).** Stage 3 is a floor for this pipeline: the trigger fired in 4/4 blocks and all twelve
  continuation arms (no_trace, uniform, event) kept the null incumbent, so every contrast is exactly 0. Trace-arm
  candidates spin while held but mostly drop the pen. A trace study here needs a non-zero base rate first.
- **R-045 result (D-039, refuted).** Dense fitting of the R-042 prefix controllers to 4308 expert state-action pairs
  (`dense_fit.py`, `--study dense_feedback_fit`) cut MSE 2-4x but never scored a probe success, and can collapse
  rollouts (block 2). Imitation loss does not track pen-spin success, as in MetaWorld. Both arms stayed null.
- **R-044 result (D-040, supported).** Clamping the expert's pen-state observations to their reset values drops it
  from 39/40 to 0/40 (early drops, median step 49); clamping hand state is nearly as bad (1/40). The expert depends
  on both channels (`feedback_lesions.py`, `run_shadowhand_spin_stages.py --study feedback_lesions`).
- **R-046 result (D-041, inconclusive).** Gait-scaffold continuation (`gait_scaffold.py`, `gait_repair.py`, 177-d
  `Isaac-ShadowHandSpin-Stage3-GaitScaffold-v0`, `--study gait_preserving_repair`). The plateau trigger fired in only
  1/4 blocks: the cold 157-d prefix had probe successes in 3/4 and promoted in block 3 (+0.333 [0.15, 0.51]), so
  R-042's "floor" is seed-dependent. In block 1, whole_edit replaced the gait and dropped the pen (0/30); bounded
  residual matched the unchanged gait (0.467 vs 0.433), which alone promoted at 0.500.
- **R-047 result (D-042, supported).** Feeding either group (pen state or hand state) four steps late (67 ms) drops the
  expert from 40/40 to 0/40 (`feedback_delay.py`, `--study feedback_delay`); pen-delay falls come later (median step
  116) than R-044's clamps (49). One delay only, so the latency threshold is unmeasured; this checkpoint only.
- **R-048 result (D-043, inconclusive, closed before any arm ran).** The PPO expert is **bang-bang**: 99.98% of its
  executed action components are exactly +/-1, so clamped finite differences of it are zero almost everywhere, and
  its executed action switches sign in only 2.8% of state-coordinate-action triples within one demonstration range
  at the gait's states (`local_feedback.py`, `deprecated/scripts/isaac/audit_expert_switches.py`). Expert-label evidence shows
  only saturated values. `IsaacPenSpinStream.query_actions` queries an actor at given observations with no episode.
- **R-049 result (D-044, refuted).** Requiring separate retention and spin-feedback components in the cold prompt
  (`two_channel.py`, `--study two_channel_cold`, 4 slots per arm, Stages 1 and 2, neutral pose as a *scored* null
  incumbent) gave 0.000 [0, 0] over 8 blocks: neither arm had a screen success or a promotion. Candidates already keep
  the pen (13% of screen episodes dropped vs 97% for the neutral pose) and fail on `slow_spin` / `off_centre`, so on
  Stages 1/2 the bottleneck is sustained axial spin near the centre, not retention. These looser stages scored 0/8
  blocks at 4 candidates while R-046's 24-candidate Stage 3 prefix had probe successes in 3/4: candidate budget, not
  stage difficulty, is the untested driver of the base rate.
- **R-051 result (D-045, refuted).** Expert takeover from the R-046 block-3 learner's own states (`learner_recovery.py`,
  `--study learner_recovery`; learner frozen in `config/pen_spin/r046_block3_incumbent/`) scored +0.031 [-0.18, +0.25]
  (8/32 vs 7/32). It rescued 6 of 21 already-failing states but broke 5 of the learner's 7 successes; it drops the
  pen in 11 switched cases where the learner dropped none. The expert's basin does not cover the learner's grasp, and
  its labels there are 99.85% saturated. **Closed-loop prefix re-execution is a qualified branching mechanism**: three
  fresh processes on one 32-case batch were bit-identical up to each switch (Gates 1 and 2).
- **R-053 result (D-046, inconclusive).** Reversing the sign of the R-051 learner's observed axial spin
  (`axial_sign.py`, `--study learner_axial_sign`) gave -0.031 [-0.18, +0.11] (27/32 ties). The code reads the signed
  rate, but its frozen operating point (`spin_target` 12.16, `speed_gain` 0.81) saturates the spin drive on 94.6% of
  in-play steps, so the learner is effectively an open-loop stroke in axial spin. A static source audit finds code
  paths, not active feedback; check the operating point.
- **R-054 result (D-047, refuted).** Trace repair of the frozen R-051 learner with its own successful traces versus PPO
  expert traces (`self_trace.py`, `run_full_evolution.py --study self_trace_source`, packets in
  `config/pen_spin/r054_evidence/`, 8 blocks, 4 slots per arm): 0.000 [0, 0], no promotion in either arm; both kept the
  parent (fresh 0.225). Not predeclared: self-trace candidates kept some of the parent's behaviour (27/320 screen
  successes), while expert-trace candidates scored 0/320 and dropped the pen in 200/320 screens. Expert evidence breaks the
  learner's grasp; self evidence does not, but it did not improve on the parent either. Session summary:
  `docs/SESSION_2026-10-27_PEN_SPIN_SUMMARY.md`.
- **Code extraction.** Generated code keeps only the class, so module-level constants in a reply are dropped.
- **Concurrent generation (`llm_pool.py`, 2026-11-03).** In R-054, LLM calls took 4.73 h of 5.32 h (avg 258 s per
  call, all in sequence), and Isaac took 0.52 h (about 18 s per process: about 8 s of startup, about 10 s of
  rollouts). `two_channel` and `self_trace` now run each (block, arm) generation on a worker thread
  (`llm_workers` in the study block, default 16; `1` is the old serial order). Isaac evaluation stays on the main
  thread, one process at a time. Each cell's slots are saved to `generated.json` before any of its episodes run, so a
  rerun rebuilds them without an LLM call. `active_schema` is now per thread (`obs_schema._LOCAL`). New multi-block
  studies should use the same pattern.
- **2026-11-04 session (R-058 to R-089, D-048 to D-063; `docs/SESSION_2026-11-04_PEN_SPIN_SUMMARY.md`).** Scalar tuning of
  the frozen R-046 learner is closed (D-048 CMA-ES vs random +0.003 [-0.08, +0.08]; D-049 re-ranking -0.002). Its
  reactive capture curl was the defect: the exact zero-curl clamp (`channel_lesions.curl_clamp`) qualified on a 90-pair
  instrument (D-057, +0.167 [+0.04, +0.29], drops 4 vs 10) after four 30-pair panels each missed the strict rule by
  0.0004-0.02. The incumbent is now the clamp with its stroke scaled by a fixed 1.408 (D-058/D-059,
  `config/pen_spin/d058_fixed_stroke_incumbent/`, verified by `scripts/isaac/adopt_fixed_stroke.py`): about 0.35-0.44
  fresh success, few drops, slow spin as the failure mode. Feedback on the stroke's amplitude (D-058) and phase lead
  (D-061), anonymous-coordinate LLM residuals (D-060, the R-043 branch) and a within-cycle warp (D-062/D-063) did not
  qualify. The learner's roll direction differs across cases, so signed-rate targets are ill-posed. Isaac-only studies
  are `--study` entries of `scripts/run_shadowhand_spin_stages.py` (one module each: `scalar_tuning`,
  `archive_rescreen`, `stroke_lesion`, `channel_lesions`, `curl_confirmation`, `constant_preload`, `curl_bandwidth`,
  `clamp_qualification` (30- and 90-pair instruments), `stroke_feedback`, `lead_feedback`, `phase_warp`,
  `warp_qualification`); the LLM study `coordinate_repair` runs through `run_full_evolution.py` on the 177-d
  `ParentScaffold` schema with the `parent_residual` actor kind. pycma 4.5.0 is installed in the box venvs and
  `lares-local`, not checked in. Seed bookkeeping: a frozen manifest *reserves* its seed for the idea that names it
  (`protocol.check_idea`, briefing and state distinguish reserved from consumed); the loop guard counts a zero-idea
  advisor reply as a propose call rejected in full.
- **R-093 result (D-064; contact-frame decoder gate, 2026-11-20).** `contact_control.py` (no Isaac: capsule frames
  `[normal, circumferential, axial]` at the fingertip link origins, a damped least-squares velocity decoder, the gate's
  statistics) and `contact_gate.py` (`ContactFrameController`, `--study contact_decoder_calibration` / `contact_decoder_gate`
  in `run_shadowhand_spin_stages.py`; constants in a hashed `frozen` block of the config). The registered retention
  prediction held (zero-request hold 0.775 timeout rate vs 0.000 for the neutral pose) but **the gate failed**: sign
  agreement 0.6825 < 0.80, because at steps 10-40 the pen is still settling and the fingers are closing (a common
  relative motion of about 0.17 m/s against a 0.03 m/s pulse). Post hoc, the paired positive-minus-negative contrast
  agrees in sign on 0.938 of pairs (gain 0.54). The decoder is not qualified; R-094 (LLM contact rules) stays deferred.
  **Things this found that will bite you:** PhysX Jacobians (`root_physx_view.get_jacobians`) and the observation's
  fingertip *linear velocity* are for each distal link's centre of mass, but the observed fingertip *position* is the
  link origin, 15-16 mm away (`ControllerContext.fingertip_jacobians` and `contact_control.tip_origin_linvel` correct
  both; uncorrected, a displacement audit is 20% off). The fixed-base hand's Jacobian has 25 link rows (body `b` is row
  `b - 1`) and 24 joint columns; the four passive `J0` joints follow their `J1` at roughly 1:1; `act_moving_average` is
  1.0; joint PD stiffness is 1.0 and damping 0.1. A trusted controller's `extra_trace()` is saved beside its cell as
  `.extra.npz` (`protocols.run_cell`), and `protocols.isaac_shell` now times a child out after 30 minutes.
- **R-092 result (D-065, refuted; modular vs monolithic cold generation, 2026-11-20).** `lares/core/module_contract.py`
  (`MODULAR_REQUIREMENT`, `check_module_contract`: a literal class-level `MODULE_SPEC`, every `obs_field` read inside a
  declared module whose `inputs` match, `forward` only composes module outputs) is an opt-in source check
  (`PlateauSlotGenerator(extra_source_check=)`, `block_study.make_slot_generator(extra_source_check=)`, validation stage
  `module_contract`, one linked correction like any defect). `modular_cold.py` (`run_full_evolution.py --study
  modular_cold`) is the block-study template **with** the 24-candidate probe search (`probe_search`, one process per
  candidate). 8 blocks: +0.0083 [-0.011, +0.028] fresh final-incumbent success against a predicted +0.05; searched
  winner +0.025 [-0.011, +0.061]; 0 of 64 candidates had a screen success; 32/32 slots valid in both arms. Cold
  Stage-3 search is at its floor for both representations (one promotion in 16 arms). The contract is syntactic: a
  controller with one real module and a trivial second one passes.
- **R-095 / R-096 / R-094 results (D-066, D-067, D-068; 2026-11-20).** `contact_settled_gate.py` pulses the R-093
  controller at steps 150-180, after the pen has come to rest in the closed reference posture, with pen-following on
  the commanded fingertip, and scores the **paired contrast** of the `+` and `-` pulse per case (`paired_contrast`,
  `paired_verdict`). R-095 (40 cases) passed every tracking check but was inconclusive on coverage (16 and 19 of 20
  pairs in two contrasts); R-096, one pre-declared 80-case replication of the same frozen block (hash `7219ec6d...`),
  **passed**: paired sign agreement 1.000 over 901 pairs, median gain 0.615. That decoder then served R-094
  (`contact_rules.py`, `run_full_evolution.py --study contact_rules`, 182-d schema
  `Isaac-ShadowHandSpin-Stage3-ContactFrame-v0` = the 157-d layout + `contact_distance` / `contact_axial_coord` /
  `contact_rel_vel`; policy attribute `_contact_actor` -> spec key `contact_actor`, kinds `contact_features` (20 joint
  targets) and `contact_frame` (15 requests through `ContactFrameController(request_fn=)`); `query_actions` refuses a
  `contact_frame` actor; the study refuses to run without a gate summary whose verdict is `pass` and whose hashes
  match). **R-094 refuted:** contact rules minus direct joint targets 0.000 [0, 0] fresh final-incumbent success over 8
  blocks (no promotion in either arm; searched winner -0.0125 [-0.054, +0.029]). In rollouts the decoder is far outside
  the regime the gate qualified: residual 0.108 m/s against a 0.05 m/s request cap, a bound active on 97% of steps;
  the hand-authored contact controller scored 0.02. A gate on small pulses with the pen at rest does not qualify a
  decoder for rolling.
- **R-097 result (D-069, refuted; no-LLM direction, 2026-11-21).** `rolling_decoder_gate.py` (three `--study` names of
  `run_shadowhand_spin_stages.py`, run in order: `rolling_baseline`, `rolling_decoder_calibration`,
  `rolling_decoder_gate`). `RollingPulseController` runs the D-058 incumbent unchanged and, inside a pulse window, adds
  a decoded joint increment that **integrates** (`delta += dt * qdot`, capped per joint): the incumbent's action is
  `q + 0.8 (target - q)`, so a non-accumulating offset is a position step, not a velocity. It reports requested,
  feasible (after bounds, through the Jacobian) and achieved motion separately as paired +/- contrasts, with a
  case-clustered bootstrap interval (`clustered_interval`) because the 15 contrasts share cases. S1: the incumbent
  reproduces on a fresh manifest (28/80, Wilson [0.255, 0.459]; 42 slow-spin failures rolling steadily at about a third
  of the successes' rate). S2: **the gate fails** (sign agreement 0.724 [0.710, 0.739] vs 0.80, feasible/requested
  0.445, bounds active on 0.44 of steps). Forefinger and ring finger track almost perfectly; the middle finger, thumb
  and little finger do not. **Things this found that will bite you:** the incumbent's own action is saturated at +/-1
  on `MFJ2` (79% of steps) and `LFJ1` (64%), so an additive residual is clipped there; when comparing two cells'
  prefixes use in-play steps only (`in_play_prefix`), since a case's recorded steps after it ends are the next
  episode's auto-reset and differ between processes.
- **R-099 result (D-070, inconclusive; 2026-11-21).** `incumbent_residual.py` (`--study incumbent_residual`, the
  24-draw probe search, which stops after hashing its winner; then `--study incumbent_residual_fresh`, which refuses to
  run unless the config's `selected` block matches `selected_sha256` and the search's record). `JointMotionResidual`
  adds `clip(g sign(v_f) max(|v_f| - v0, 0), -b, b)` (filtered joint velocities only, no geometry, no roll sign) to the
  incumbent's action. Only this anonymous arm ran, because R-097 failed. Fresh: +0.056 [-0.041, +0.152] (41 vs 36 of
  90), drops 1 vs 1: no improvement established, not adopted; unsigned roll rose 27% with a 0.0066 rad mean residual.
  A 90-pair instrument resolves about +/-0.10. **Bites:** a driver's own record files must not share a name with a
  cell (`<controller>.json`), or `study_cell` skips that cell as already run.
- **R-101 result (D-071, refuted; follow-up direction, 2026-11-22).** `transfer_audit.py` (`--study transfer_audit`;
  `CoherentPulseController` = R-097's pulse controller commanding several fingertips at once, with every bound recorded
  by type through the base class's `_observe` hook; `RollingPulseController(directions=)` now also takes a list of
  triples per case). Coherent forefinger + ring circumferential pulses on the incumbent, 40 fresh cases, three cells:
  authority is adequate (0.69 and 0.82 of the full fingertip displacement) but roll progress pro minus anti is
  -0.054 rad [-0.147, +0.038] against a predicted +0.10. **Bite (post hoc): under the incumbent only the middle
  fingertip and thumb are at the pen surface; the forefinger, ring and little fingertips sit about 58 mm away**, so
  D-069's "tracking" fingers were moving in free space. Check `capsule_frames(...)["distance"]` before reading a
  fingertip's tracking as contact control. Launch a `--study` driver on the box under Isaac's environment
  (`source ~/IsaacLab/source_env.sh`), not through `gpu run`'s venv: its children use the driver's interpreter.
- **R-102 result (D-072, supported; 2026-11-22).** `incumbent_residual.py --study incumbent_residual_confirmation`
  (`run_confirmation`, `confirmation_contrast`): D-070's frozen residual, unchanged, on 8 fresh manifests of 84 cases
  (seeds 4751-4758), each once per arm: **+0.055 [+0.024, +0.086]** over 672 pairs (267 vs 230), manifest-clustered
  [+0.026, +0.084], drops 34 vs 34. It passes the strict paired rule and the drop bound, so the residual qualifies for
  adoption; `config/pen_spin/d058_fixed_stroke_incumbent` is still the incumbent asset until the user says otherwise.
  The first positive, qualified change to the incumbent since the stroke scaling; a 90-pair instrument could not see
  it (D-070), so size the instrument to the effect before calling a small residual null.
- **R-103 result (D-073, inconclusive, incomplete: two of three blocks; 2026-11-22; direction `docs/NEXT_RESEARCH_DIRECTION.md`).**
  `symbolic_reward.py` (`--study symbolic_reward_residual`; Isaac child `symbolic_reward_child.py`, one process per smoke
  stage or `(arm, block)` training run, `python -m` like `pipeline_child`). One 32-coefficient residual on the
  D-072-qualified reference (`ResettableReference` = R-102's `JointMotionResidual` with a per-environment filter reset;
  descriptor `config/pen_spin/symbolic_reward_reference/reference.json`), trained from one dense reward by independent
  draws, ARS and PPO (latent Gaussian `u`, executed `clamp(u, -1, 1)`, neural critic) at exactly 460,800 transitions per
  run. Fresh, 256 pairs: PPO minus draws +0.004 [-0.059, +0.067]; no arm beats the reference (PPO -0.043, ARS +0.004,
  draws -0.047); authority is not the limit (executed/proposed 0.99). P2 does not open. **Bites:** action `i` drives
  `joint_names[actuated_dof_indices[i]]` (sorted), not `env.cfg.actuated_joint_names[i]` (config order;
  `symbolic_reward.executed_joint_order`); a generation that ends on the 360th step auto-resets every survivor, so a
  forced reset per generation costs about 2N episode starts, not N (the study hit its 20,000-start ceiling at the
  seventh run); a 64-case selection manifest cannot rank checkpoints a few points apart.
- **R-104 result (D-074, refuted; archive only, 2026-11-22).** `symbolic_reward_audit.py` (`--study
  symbolic_reward_alignment_audit`, no Isaac): on R-103's fresh cells a late-tail score beats the accumulated dense
  score at ranking success-discordant cases by only +0.028 [+0.009, +0.053] (dense is already 0.972 concordant), so
  case-level reward misalignment did not limit R-103. Between policies mean reward and success are not ordered
  together. **Sizing to remember:** two pen-spin policies disagree on 0.16-0.41 of cases; a paired success difference
  on 64 cases has SD 0.05-0.08; +0.05 at 80% power needs about 500-1,270 pairs.
- **R-106 result (D-075, supported; 2026-11-22).** `success_ars.py` (`--study symbolic_exact_success_ars`; child
  `success_ars_child.py`): ARS on the **exact sustained-success count** in R-103's 32-coefficient family, 12 updates x 4
  antithetic directions, every signed candidate on the same 512 placements (four slots of one 2,048-env batch, placements
  written as the evaluator writes them), final mean frozen with no selection. Confirmed once on twelve fresh 128-case
  manifests (4780-4791): **+0.109 [+0.079, +0.138]** over 1,536 pairs (806 vs 639), 12 of 12 manifests positive, drops
  71 vs 83. Both adoption gates pass; the finalist is `config/pen_spin/r106_success_ars_finalist/` (not installed as the
  incumbent; the user's call). The direction's P2 condition is met. **Bites and numbers:** a time-out episode has 359
  recorded steps (score with `cases.sustained` on the episode's own length, `success_ars.first_episode_scores`); the same
  placement in two environments is not bit-identical in observation; at 2,048 envs the T4 runs 33,800 transitions/s (128
  envs: 3,650), so 17.6 M transitions take 8 minutes; the same policy on the same 512 placements in different slots of
  one batch differs by at most 0.006 in success (a within-batch contrast is far quieter than two processes).
- **R-108 result (D-076, refuted; 2026-11-22).** `success_ars.run_attribution` (`--study pen_spin_objective_attribution`):
  exact-success ARS minus dense-reward ARS, identical placements, directions and budget: -0.021 [-0.046, +0.005] over
  1,536 fresh pairs. Both beat the reference (exact +0.087, dense +0.108) and the frozen R-106 finalist replicates on
  new cases (+0.110 [+0.080, +0.140]). **D-075's gain is the instrument, not the objective:** what made ARS work is 512
  shared placements per signed candidate in one batch and 17.6 M transitions, not training on the success count.
  An Isaac evaluation child can die at start-up with `malloc(): unaligned tcache chunk detected`; rerunning the driver
  resumes at the missing cell.
- **R-109 result (D-077, inconclusive; P2 pilot, 2026-11-22).** `structure_terms.py` (the residual as a term list
  `{"expr", "target"}` over typed, clipped observation primitives; `TermController`; `validate_edit`, `sample_edit`;
  the inherited three terms reproduce the R-106 controller bit for bit and an added zero-coefficient term changes
  nothing), `structure_search.py` (`run_full_evolution.py --config config/pen_spin_plateau_repair.yaml --study
  structure_search`, block `pen_spin_structure`; the driver runs in `.venv-metaworld` and launches
  `structure_search_child` through `isaac_shell`; slots of one batch run the union of their structures). Fixed vs
  grammar vs LLM edits from the R-106 finalist, 3 blocks x 2 rounds: LLM minus grammar +0.009 (nominal across-block
  [-0.047, +0.064]; pooled [-0.006, +0.024]); no structural arm beats continued fitting, and nothing improves on the
  R-106 root (fixed +0.009 [-0.006, +0.025]); every trained policy is about +0.125 above the D-072 reference.
  **Bites:** 6-12 ARS updates buy about +0.025 on 1,536 selection placements, below a strict Holm gate (the registered
  gate would have kept the parent 18 of 18 times; it was amended mid-run, outcome-informed); RNG seeds built as
  `block_seed + offset + k` collide when block seeds are consecutive (use a seed sequence per (block, round, slot));
  `pgrep -f <pattern>` over ssh matches the ssh command's own shell (bracket the first letter).
- **R-110 result (D-078, refuted; archive only, 2026-11-22).** `slow_mode_audit.py` (`--study slow_mode_archive_audit`):
  the R-106 finalist still fails 41% of episodes in a distinct **slow-rolling mode** (about 2 rad/s against 8 rad/s in
  successes; drops 3%, off-centre 1%). Reset placement predicts it only weakly (held-out balanced accuracy 0.608,
  +0.108 [+0.095, +0.120] against a predicted +0.15); the first 60 steps predict it at 0.81 (AUC 0.90); the same case
  flips mode between policies in both directions; negative-roll episodes succeed at 0.32 against 0.61 for positive.
  The mode is an early capture outcome that then persists, which is what motivates memory (P3) or a recovery behaviour.
- **R-112 result (D-079, refuted; P3 pilot, 2026-11-22).** `memory_study.py` (`--study compact_memory_matched`; reuses
  `structure_search_child` through a dotted `config_key`; state primitives `deficit_fast` / `deficit_slow` in
  `structure_terms.TermController`, reset per environment). A 60-step slow memory of the spin deficit against the
  same 26 coefficients on a single-filter gate: -0.001 [-0.029, +0.027] over 1,536 pairs; filtering against the
  instantaneous gate -0.008; no arm improves on the R-106 root. With D-077 this closes additions to the 0.10-capped
  residual: more updates, new terms and memory all leave it at about 0.54 success (root +0.110 over the reference, four
  confirmations).
- **R-114 result (D-080, supported; diagnostic, 2026-11-22).** `recovery_authority.py` (`--study recovery_authority`; the
  module is also its own Isaac child). On the R-106 finalist, 31% of episodes are stuck (slow, centred, alive) at step
  120 and 0.8% of those recover untreated. A scripted **re-capture** (blend the sent action toward the reset posture
  over 20 steps and back over 40) converts +0.107 [+0.079, +0.134] of jointly stuck pairs to sustained success and
  leaves 59% of survivors rolling above 4 rad/s, but drops 9% of treated episodes (drop bound fails). A 1.5x stroke
  gain gives +0.019 with no drops; tripling the residual gives nothing (the 0.10 cap is not what binds). **Escape
  authority exists; the open problem is the shape and trigger of the re-capture**, not information or residual size.
  `PerEnvGain` replaces the incumbent's `_stroke_gain` with a per-environment multiplier (scale 1 is bit-identical).
- **R-116 result (D-081, supported; 2026-11-22).** `recovery_module.py` (`--study symbolic_recovery_ars`; its own Isaac
  child): the D-080 re-capture as an 11-parameter, single-decision, observation-only module on the frozen R-106 finalist
  (`RecoveryController`), trained by ARS on the full-episode success count from the scripted initial point. Fresh, 1,536
  pairs: trained minus root **+0.082 [+0.068, +0.096]** (953 vs 827; 130 wins, 4 losses; drops 68 vs 47, bound holds);
  trained minus the untrained script +0.051 [+0.037, +0.066]; trained minus the D-072 reference +0.179 (953 vs 678).
  Learning halved how far the thumb opens (depth 0.42) and moved the decision to step 97. Frozen in
  `config/pen_spin/r116_recovery_finalist/` (about 0.62 sustained success; not installed as the incumbent, the user's
  call). Compare a float32 tensor schedule with a Python-float one to a tolerance, never bit for bit.
- **R-118 result (D-082, refuted on its contrast; a large qualified gain beside it; 2026-11-22).** `recovery_retry.py`
  (`--study recovery_retry_vs_continue`; the controller's optional second attempt and the generic training child are
  in `recovery_module.py`). A second re-capture attempt adds nothing over budget-matched continuation (+0.004
  [-0.009, +0.017]), but 24 more ARS updates of the R-116 module do: **CONTINUE minus R-116 +0.104 [+0.086, +0.121]**
  over 1,536 fresh pairs. Sustained success of 1,536: reference 665 (0.43), R-106 root 838 (0.55), R-116 982 (0.64),
  CONTINUE 1,141 (0.74); drops 76 / 48 / 70 / 72. Best controller so far: `config/pen_spin/r118_continue_finalist/`
  (11 parameters on the R-106 finalist; threshold at its 4.0 bound, ramp-out near its 10-step bound; not installed as the
  incumbent, the user's call).
- **R-120 result (D-083, supported; archive only, 2026-11-22).** `recovery_tail_audit.py` (`--study
  recovery_tail_archive_audit`): persistent-slow episodes of 1,536 fall down the ladder 699 (reference) -> 568 (R-106) ->
  333 (R-116) -> 194 (CONTINUE); R-116 minus CONTINUE +0.090 [+0.073, +0.108]. CONTINUE's remaining failures: 194
  persistent slow, 97 fast but unsteady, 46 early drops (the same cases for every trained policy; before step 60), 26
  late drops, 32 off-centre.
- **R-121 result (D-084, inconclusive on its +0.05 magnitude; positive and qualified; 2026-11-22).** `recovery_joint.py`
  (`--study recovery_joint_matched`; `recovery_module.py` gained per-study ranges `module_bounds`, per-coordinate step
  scaling and joint residual coordinates, 43 = 11 module + 32 residual offsets). From the R-118 CONTINUE finalist:
  JOINT minus widened-module +0.030 [+0.008, +0.052] (Holm p 0.015). Sustained success of 1,536 fresh cases: reference
  661 (0.43), R-106 root 812 (0.53), CONTINUE 1,148 (0.75), module-only continuations 1,180 / 1,192, **JOINT 1,238
  (0.81)**; every finalist qualifies against the parent and D-072. Best controller so far:
  `config/pen_spin/r121_joint_finalist/` (not installed as the incumbent; the user's call). Per-update mean candidate
  success is a poor progress indicator: it was flat in all arms while every finalist improved on fresh cases.
- **R-122 result (D-085, refuted; 2026-11-22).** `recovery_early.py` (`--study joint_early_phase`; `StartupRoot` in
  `recovery_module.py` adds optional per-joint start-up offsets inside the residual clamp, fading by step 60). From the
  R-121 JOINT finalist: EARLY minus CONTINUE +0.013 [-0.009, +0.035]; neither improves on JOINT (CONTINUE -0.016, EARLY
  -0.003). **JOINT has plateaued under ARS continuation at about 0.79-0.81** (1,207 of 1,536 here) and stays the best
  controller. The offsets cut early drops 42 -> 29 but persistent-slow failures rose 158 -> 174.
- **R-124 result (D-086, supported; the consolidated ladder, 2026-11-22).** `ladder_confirmation.py` (`--study
  stage3_consolidated_ladder`): six frozen controllers on the same 24 fresh manifests (3,072 cases each). **Sustained
  success: D-058 saved incumbent 0.371; D-072 reference 0.431; R-106 residual 0.548; R-116 re-capture module 0.644;
  R-118 continued module 0.772; R-121 JOINT 0.796.** JOINT minus D-072 +0.365 [+0.344, +0.386]; JOINT minus D-058
  +0.425 [+0.404, +0.446]; every adjacent step positive after Holm, drop bounds hold (drops 140 / 140 / 96 / 127 / 136 /
  136). The qualified assets are `config/pen_spin/r106_success_ars_finalist`, `r116_recovery_finalist`,
  `r118_continue_finalist`, `r121_joint_finalist`; **`config/pen_spin/d058_fixed_stroke_incumbent` is still the saved
  incumbent until the user says otherwise.** What worked under `docs/NEXT_RESEARCH_DIRECTION.md`: ARS with 512 shared
  placements per signed candidate in one batch (not the objective), a learned single-decision re-capture module, its
  continued training, and co-adapting the residual. What did not: PPO/ARS/draws at 460,800 transitions, grammar or LLM
  structural terms, a slow-memory gate, a second attempt, start-up offsets.
- **R-126 result (D-087, inconclusive; block transplant, 2026-11-22).** `block_transplant.py` (`--study
  parameter_block_transplant`; no training): the four combinations of the R-118 / R-121 JOINT residual and module blocks
  on 32 fresh manifests (4,096 pairs; size set by a frozen formula from a two-manifest pilot). JOINT minus the
  module-only transplant +0.007 [-0.006, +0.020]. **JOINT's gain over R-118 lives in the re-capture module block
  (+0.023 [+0.016, +0.031]), not in its retrained residual (+0.002 [-0.012, +0.016]).** Successes of 4,096: reference
  0.425, R-118 0.762, transplant 0.785, reciprocal 0.764, JOINT 0.792. The 11-parameter transplant on the unchanged
  R-106 residual is frozen as `config/pen_spin/r126_transplant_finalist/` (derived, not installed). Swapping the
  residual block changes which cases succeed (discordance about 0.2) without changing how many. **Bite:** an untracked
  file renamed locally after a sync leaves its old copy on the box (the sync gap), and a manifest glob there then sees
  duplicates; and never chain `gpu test ... | tail && research.py start` (the pipe hides the test's exit code).
- **R-128 result (D-088, inconclusive on its +0.30 magnitude; training replication, 2026-11-23; direction
  `docs/NEXT_RESEARCH_DIRECTION_V2.md`, Q1).** `training_replication.py` (`--study q1_training_replication`; its own
  Isaac child for a four-rollout smoke): the R-106 -> R-116 -> R-118 -> R-121 recipe in **five independent training
  lineages** (stages A to D, archived schedules, 4,096 scored episodes per update), every endpoint plus D-072 and the
  historical JOINT asset on 24 fresh manifests (3,072 cases each). Mean JOINT-stage gain over D-072 **+0.308, two-level
  interval [0.247, 0.370]** (4 df). Stage-D success per lineage 0.751 / 0.750 / 0.667 / 0.767 / 0.781 (mean 0.743, sd
  0.044); D-072 0.435; **the historical JOINT asset scores 0.792, above all five**, so 0.79-0.80 is a favourable lineage,
  not the recipe's average. Stage means: A 0.546 (sd 0.010), B 0.651 (0.052), C 0.730, D 0.743. All five endpoints
  qualify against D-072; stages A to C qualify over their parent in 5 of 5; the JOINT stage over stage C in 1 of 5.
  The archived training children take a lineage's seeds, schedule and root through `cfg_overrides` in the request;
  endpoints are in `logs/pen_spin/r128_training_replication/lineage_<k>/endpoints.json`. `research.py`'s loop guard now
  counts only propose calls made under the current direction. **Bites:** a coefficient clipped at its bound is stored
  as float32 (-0.1000000015), so compare to a bound with a tolerance; "episodes" in a budget must say scored episodes or
  starts (starts are about twice the scored count); this study's manifests are `shadowhand_spin_q1_s<seed>.yaml`,
  outside the `pen_spin_stage3_*` glob older studies use for disjointness (glob both).
- **R-129 result (D-089, supported; frozen-controller robustness, 2026-11-23; direction V2, Q2).**
  `frozen_robustness.py` (`--study q2_frozen_robustness`; cells are named `<controller>@<condition>`; its own Isaac
  child for a no-rollout preflight). `cases.apply_condition` scales the pen's mass, friction, radius, length, the
  horizon and the reset vectors at env construction (`PenSpinBatchRunner(condition=)`; `protocols.run_cell` reads a
  controller's `env_condition` and saves `runner.physical_record`, the simulator's own read-back). JOINT, the
  transplant, D-072 and PPO, 204 cells, no fitting. **Primary: JOINT at 0.8x friction minus nominal -0.015
  [-0.035, +0.005]** over 1,280 pairs (margin -0.05). **No retention loss to 30 s** (JOINT terminal success 0.781 vs
  0.766 on the first six seconds; no drop after second 4). Mass / friction / radius / length at +/-10-20% move JOINT by
  -0.023 to +0.041. **The weakness is wider resets: at 1.5x reset vectors JOINT falls 0.770 -> 0.486** (-0.281
  [-0.331, -0.232]), the transplant -0.322, D-072 -0.141, PPO -0.125. The transplant matches JOINT within 0.035
  everywhere. PPO: 0.994 nominal, 0.887 at 0.9x length. **Bites:** an evaluation cell does not record how many
  environments triggered the re-capture (only the training child counts them); a six-second success inside a longer
  run is `length >= 359` and the predicate on steps 299..358, and it differs from the six-second cell on 1-2 of 512
  cases for the module controllers; `runner.py` imports Isaac at module level, so anything a test needs lives in
  `cases.py`.
- **R-130 result (D-090, refuted; hand-back archive screen, 2026-11-23; direction V2, Q3 first spend).**
  `recovery_handback_audit.py` (`--study recovery_handback_archive`; no Isaac): the archived JOINT / transplant cells of
  R-124 and R-126 aligned to the frozen module's decision (step 149; the per-case trigger is *reconstructed* from the
  trace: centred and mean |rate| of archive indices 119..148 under 4.18), the end of support (index 183) and the end
  of the stroke boost (243). **Failures that follow a healthy hand-back within 30 steps are 1.6% of cases** (48 of
  3,072; 67 of 4,096; transplant 1.0%) against a 0.06 gate, so **Q3 closes with no hand-back simulation**. JOINT's
  failures (R-124, of 3,072): 239 untriggered (94 early drops), 222 triggered and rolling again but not steadily by
  the boundaries (147 persistent slow), 97 triggered and never rolling again (31 late drops), 20 lost later, 48
  reachable. The observation at control step `t` is the state the archive stores at index `t - 1`.
- **R-131 result (D-091, inconclusive; LLM vs grammar construction of the recovery module, 2026-11-23; direction V2,
  Q4).** `module_language.py` (no Isaac: the R-116 module as a template in a fixed 27-slot parameter layout; an edit
  changes one component and adds at most four parameters that start at an identity value; 13 edits of the template;
  `ModuleState` is the batched interpreter with per-environment parameters and condition switches; `replay_identity`
  checks a child against its parent on recorded signal histories) and `module_search.py` (`run_full_evolution.py
  --config config/pen_spin_plateau_repair.yaml --study module_search`, block `pen_spin_module_search`; its own Isaac
  child; `ModuleController` reproduces `rm.RecoveryController` within 1e-5 for the template and the second attempt).
  Five blocks x {fixed, grammar, llm}, 36 ARS updates per arm (two rounds of three branches x 4 updates with a frozen
  ranking on 512 placements, then 12 updates), 1,536 fresh cases per finalist. **LLM minus grammar +0.030
  [-0.017, +0.076] (five blocks, 4 df); fixed 0.742, grammar 0.713, LLM 0.743**: no search arm beats the template
  with the same budget; all beat the root (0.572); none reaches JOINT (0.801). 20 calls, all valid, 49k tokens.
  `_call_llm(max_completion_tokens=)` caps a reply. **Bites:** with a discrete re-capture, four identical slots on the
  same 512 placements differ by up to 0.045 in success (mean case discordance 0.137), so a fixed A/A tolerance from
  residual-only controllers (0.006-0.014) is wrong: scale it by sqrt(discordance / cases); a ranking after 4 updates on
  512 placements cannot separate structures a few points apart; streams keyed by a `SeedSequence` over the full
  (block, arm, round, branch, role, update) tuple need no further integer seeds; a `gpu run` whose ssh session drops
  leaves the driver running on the box (check `pgrep` before relaunching).
- **R-133 result (D-092, refuted; mixed-reset training, 2026-11-23; follow-up to D-089).** `reset_mixture.py`
  (`--study recovery_reset_mixture`; its own Isaac child for a two-rollout smoke; cells `<policy>@<condition>` through
  `frozen_robustness.Conditioned`). Five paired blocks of JOINT continuation (36 ARS updates, 43 coordinates, shared
  optimizer draws and latent placements): `nominal` trains on placements as drawn, `mixed` writes the last 256 of
  each update's 512 rows at reset scale 1.5 (`recovery_module.mixed_rows`; the training child also takes
  `placement_seed`). **MIXED minus NOMINAL on fresh 1.5x resets +0.004 [-0.012, +0.021]** (registered +0.08).
  Expanded-reset success: JOINT 0.462, nominal arm 0.465, mixed arm 0.469; nominal resets 0.771 / 0.766 / 0.767.
  **Training-distribution coverage is not the lever for the wide-reset weakness in this controller family**; JOINT
  does not move under ARS continuation on either distribution (as in D-085). R-132 (reset-table reuse as the source of
  stage-B variance) was rejected at triage: every update already draws 512 fresh placements.
- **R-134 / R-135 results (D-093 refuted, D-094 inconclusive; archive-only follow-ups, 2026-11-23).**
  `stage_b_release_audit.py` (`--study stage_b_release_audit`): R-128's weak lineage shows no extra rolling
  improvement at the end of recovery support (-0.037 [-0.064, -0.011] against +0.10); all five stage-B modules have
  long ramp-outs, so lineage 2 is not distinctive there. `reset_geometry_audit.py` (`--study reset_geometry_audit`;
  initial geometry reconstructed from the placement vector times the reset scale): the registered transverse-quartile
  contrast for frozen JOINT at 1.5x resets is -0.056 [-0.177, +0.064] (512 cases) and -0.172 [-0.239, -0.105] in a
  separate 1,536-case replication. **Unregistered but identical in both archives: success falls with the pen's
  initial tilt, 0.81 / 0.59 / 0.38 / 0.16 across tilt quartiles, while axial displacement is flat**; the wide-reset
  weakness looks like an initial-orientation effect and needs a prospective test. R-136 (selector audit of R-131) was
  rejected: selection scores exist only for pre-continuation branches, never for the frozen finalists.
- **R-137 result (D-095, inconclusive on -0.15; direction established; 2026-11-23).** `tilt_reset_robustness.py`
  (`--study tilt_reset_robustness`); `cases.scale_placements` gives a condition separate scales for the placement
  vector's rotation draws (`reset_tilt_scale`, rows 3-4) and its position and joint draws (`reset_other_scale`), with
  `reset_scale` unchanged. Frozen JOINT on 512 fresh identical cases: **tilt-only 1.5x minus position-only 1.5x -0.139
  [-0.189, -0.089]**; against nominal 0.777 it loses 0.225 under tilt-only, 0.086 under position-only, 0.316 under
  both. PPO loses 0.105 and D-072 0.104 under tilt-only. The wide-reset weakness of D-089 is mostly initial
  orientation, about twice as costly for JOINT as for the expert; D-092 showed training on wider resets does not fix it.
  Direction V2 then stopped under the exhaustion rule (R-138 to R-140 rejected by agreement). Session summary for R-128
  to R-140: `docs/SESSION_2026-11-23_PEN_SPIN_SUMMARY.md`.
- **R-141 result (D-096, supported; V0 of direction `docs/NEXT_RESEARCH_DIRECTION_V3.md`, 2026-12-01).**
  `visual_report.py` (numpy-only geometry, case selection, replay agreement; `Telemetry` wraps any frozen controller
  and records the module's blend, boost and trigger per step; `--study v0_visual_report` serves its cells
  `<controller>@<condition>`), `scripts/isaac/v0_visual_report.py` (the driver: run under Isaac's environment; it
  spawns two unrendered references and one rendered rollout per configuration, then writes `report.html`, `videos/`,
  `plots/`, `cases.json`, `replay_agreement.json`; `--assemble-only` rebuilds the report with no simulation) and
  `scripts/isaac/record_pen_spin_gif.py --cell <controller>@<condition> --mp4 --save-cell <cell.json>` (any of D-058,
  D-072, R-106, R-118, JOINT, transplant, PPO under an R-137 reset condition; `make_env_rendered` now takes the
  runner's `condition`). Report: `docs/reports/r141_v0/report.html` (videos in `logs/pen_spin/r141_v0_visual_report/`,
  not committed). **Geometry:** the reset writes `Rx(a) Ry(b)` on a pen along x, so the long axis is
  `(cos b, sin a sin b, -cos a sin b)` and its inclination is exactly `|b|`; what R-135 / R-137 called "tilt" is the
  total quaternion rotation (`visual_report.reconstruct`, verified against the simulator to 2.5e-7 rad). Registered
  archive contrast (JOINT, rotation-only 1.5x, 512 cases): upper minus lower inclination half within total-rotation
  strata **-0.209 [-0.280, -0.138]**; success by inclination quartile 0.92 / 0.72 / 0.40 / 0.17. Capture features for
  V1: the signed transverse components of the reset long axis. **Bites:** two fresh unrendered processes of one
  configuration were bit-identical in only 5 of 10 configurations (not for R-118, JOINT under rotation- or
  position-only resets, the transplant, PPO under rotation; PPO disagreed on 2 of 128 outcomes), so D-034's "first run
  is bit-identical" does not hold for every controller; an A/A-plus-margin trace tolerance is too tight wherever A/A
  happens to be exact (5 of 10 rendered rollouts "drift" by that rule while 1 outcome of 1,280 differs); a controller's
  per-step telemetry keeps running after its episode ends (auto-reset), so read events only inside `length`; every
  frozen controller clamps its own output, so pre-clamp saturation measured outside it is always 0.
- **R-142 result (D-097, inconclusive on its +0.05 magnitude; direction and orientation-specificity established; V1 of
  direction V3, 2026-12-01).** `capture_module.py` (`--study capture_orientation`; its own Isaac child for the smoke,
  authority and training modes; cells `<policy>@{rotation,nominal}`). `CaptureController` wraps frozen JOINT and adds a
  correction in steps 0-59 only, after JOINT's residual clamp and before the final action bounds: six joint synergies
  x three features (TIME `[1, tau, tau^2]`, ORIENT `[1, e1, e2]` = constant and the signed transverse reset axis),
  amplitude 0.5, 18 coefficients. Gates before training: zero coefficients reproduce JOINT on 665,000 env-steps with 0
  mismatches; all six synergies pass a unit-pulse authority check. Five paired ARS blocks (36 updates, 512 placements,
  half at rotation scale 1.5), then 12 fresh rotation-only 1.5x manifests (1,536 cases per policy) and 24 nominal
  (3,072). **ORIENT minus JOINT on rotated resets +0.075 [+0.048, +0.102]** (five blocks, 4 df; all five positive);
  ORIENT minus TIME +0.043 [+0.015, +0.071] (Holm p 0.027); TIME minus JOINT +0.032 [+0.001, +0.064]. Rotated success
  JOINT 0.538 / TIME 0.571 / ORIENT 0.613; **nominal 0.787 / 0.830 / 0.876** (non-inferiority was registered,
  superiority was not; best ORIENT block 0.912). All five ORIENT endpoints meet the candidate rule
  (`logs/pen_spin/r142_capture_orientation/finalists.json`); none is installed or copied to `config/pen_spin/`.
  Capture mostly converts early drops (often into late drops); persistent-slow failures on rotated resets barely move
  (ORIENT mean 270 of 1,536 against JOINT's 288). Report: `docs/reports/r142_v1/report.html`, from `scripts/isaac/v0_visual_report.py --capture-report
  <time endpoint> <orient endpoint> --display-rule "..."`; `visual_report.base_controller` serves `cap_b<k>_<arm>`.
  **Bites:** a full-amplitude unconditional pulse on the index-and-middle curl drops the pen in 54 of 128 cases, so the
  pathway can do harm; a child's `.started` marker blocks its relaunch; `gpu run` syncs, so never call it while a
  driver's children are still loading the config they hashed; a 36-update run took 24 minutes, not the 20 estimated.
- **R-143 / R-144 results (D-098, D-099, both inconclusive; archive-only audits of R-142's rotated cells, 2026-12-01).**
  `capture_archive_audit.py` (`--study capture_slow_turnover`, `--study capture_inclination_benefit`; one module, two
  registry names told apart by `protocol_cfg["study"]`; no Isaac) and `scripts/capture_audit_report.py` (the page
  `docs/reports/r142_audits/report.html`: tables and inline SVG, no plotting library, since `lares-local` has no
  matplotlib). Inside the 288 of 1,536 cases where JOINT is persistently slow, ORIENT minus TIME is +0.044
  [-0.058, +0.146] (outside the cohort +0.042): no slow-case benefit. **The slow set churns**: more than half of JOINT's
  slow cases leave the label under either arm, the time-only control included, and as many other cases enter it, so a
  constant slow count says nothing about which cases are slow. ORIENT minus TIME in the upper minus the lower
  inclination half of D-096's strata: +0.054 [-0.004, +0.112]. **Success by inclination quartile (edges 17 / 33 / 51
  degrees): JOINT 0.90 / 0.75 / 0.34 / 0.17, TIME 0.94 / 0.84 / 0.36 / 0.15, ORIENT 0.96 / 0.86 / 0.45 / 0.18**: the
  capture module helps up to moderate inclination and does not move the steepest quartile, which now carries most of
  the rotated-reset loss. R-145 (does the nominal leader nominate the rotated leader) was rejected at triage: the answer
  was already visible in R-142's block table. **Bite:** a cohort selected on one policy's failures in one process
  shows large apparent "rescue" under any second policy; interpret only a contrast between two arms inside it.
- **R-146 / R-147 results (D-100 refuted, D-101 supported; archive only, 2026-12-01) and R-148 (run complete, NOT yet
  recorded in the ledger).** `capture_archive_audit.py` gained `--study capture_bound_occupancy` (limiter occupancy of
  the ORIENT activations from frozen coefficients; steepest minus third inclination quartile +0.039 [+0.015, +0.063]
  against +0.15, features never clipped: the module's own limiter is not what stops capture at steep resets; the final
  action clamp is not in the archive) and `--study steep_ppo_feasibility` (R-137's cells, which live only on the box:
  PPO minus JOINT above 0.8827 rad of inclination **+0.434 [+0.331, +0.536]**, PPO 0.61 vs JOINT 0.18; PPO by quartile
  1.00 / 1.00 / 0.96 / 0.61; both keep the pen through 60 steps equally often and JOINT fails later by rolling too
  slowly). `capture_module.py --study capture_axis_sign` (R-148; `CaptureController(feature_scale=)` multiplies the two
  reset features, 1.0 is bit-identical; cells `b<k>_orient.<factual|reversed|zero>@rotation`; config block inherits
  `capture_orientation` through a YAML merge key, which leaves that block's hash unchanged): on eight fresh rotated
  manifests, as trained minus sign-reversed +0.122 [+0.068, +0.176], as trained minus zeroed +0.049 [+0.019, +0.078],
  zeroed minus JOINT -0.001 [-0.036, +0.034], as trained minus JOINT +0.047 [+0.007, +0.088] (smaller than R-142's
  +0.075); the steepest quartile is unmoved again. **These R-148 numbers have no verdict or decision**: the draft result
  is `logs/pen_spin/r148_capture_axis_sign/research_result.draft.json`. **Bite (repeated from R-126, and it bit again):**
  `research.py start ... | tail -1 && <launch>` hides a failed start, and the launch then runs unrecorded. A protocol
  must list its frozen manifest files in `protocol.manifests`, not only its seeds, or `start` reads its own manifests
  as spent seeds; an approved idea cannot be revised, so check `start`'s output before launching anything. Session summary for R-141
  to R-148: `docs/SESSION_2026-12-01_PEN_SPIN_SUMMARY.md`.
- **Expert/task mismatch audit (2026-12-02; `docs/EXPERT_TASK_MISMATCH_AUDIT.md`).** Every pen-spin result D-034 to
  D-101 is about **axial rolling**: the vendored env scores roll about the pen's long axis and the R-040 PPO expert
  does exactly that (end-over-end share of its rotation 0.14). Eureka's released `EurekaPenSpinning.pth` spins the pen
  end over end, in its own Isaac Gym task only (`~/Eureka`, `~/isaacgym_env`, Python 3.8; 211-d obs; goal turns 10
  degrees about the pen's transverse axis per reach). `scripts/isaac/eureka_expert_check.py` scores and renders it
  (run under `~/isaacgym_env` with `PATH` and `PYTHONPATH=~/eureka_check/pypath` as its docstring says; outputs in
  `logs/pen_spin/eureka_expert/`); `lares/envs/isaac_pen_spin/spin_geometry.spin_summary` is the one numpy-only
  axial-versus-end-over-end measure for both simulators. **Bites:** Eureka's goal quaternion has norm 1.281; its
  `rot_dist` accepts a half-turn flip, and the expert uses it (it tips the pen over about every 0.6 s), so goal count
  overstates net rotation; pose-differencing sweep measures alias for this motion, use angular-velocity integrals;
  camera sensors need `gym.fetch_results(sim, True)` before `step_graphics`; `PYTHONPATH=~/Eureka` shadows
  `isaacgymenvs` (symlink only `eureka/`). Retests proposed there (E0 visual gate and success rule, E2 trace repair,
  E3 label informativeness) wait on the user's visual sign-off and a new direction; no expert is to be trained.
- **Adding a study (2026-11-03).** `scripts/run_full_evolution.py` dispatches `--study` through the `PEN_SPIN_STUDIES`
  registry (`PenSpinStudy`: name, config key, module, `run`, `freeze_extra`); the argparse choices, the
  `--freeze-manifests` loop and `main()` all read it, and `_study_block` holds the shared preamble (config block, override
  check, model/effort, client, stream factory). `scripts/run_shadowhand_spin_stages.py` does the same with a module dict:
  every feedback-study module exposes `run(protocol_cfg, config_path, out_dir)` and `make_controller(name, protocol_cfg,
  out_dir)`. A new study is one module plus one registry entry; the `--block/--phase/--arm/--gait-block` child argv
  contracts are unchanged.

**Isaac Lab ShadowHandSpin smoke stages (archived 2026-11-15).** `scripts/run_shadowhand_spin_stages.py` used to run
a three-stage smoke pipeline when called with no `--study`: a scripted dataset, legacy BC and GRPO on a toy policy,
through `IsaacLabSingleEnvAdapter`. Nothing used it after the pen-spin stack (`lares/envs/isaac_pen_spin/`) replaced
it. The stages are now `deprecated/scripts/run_shadowhand_spin_stages.py`, the adapter class is
`deprecated/lares/envs/isaac_lab_adapter.py`, and the smoke config keys are `deprecated/config/shadowhand_spin_smoke.yaml`.
The live script only dispatches `--study` / `--research-protocol` (a bare call exits with an argparse error), the live
`lares/envs/isaac_lab_adapter.py` holds only `launch_isaac_app` / `close_isaac_app` / `_ensure_isaaclab_on_path`, and
`config/shadowhand_spin_stages.yaml` keeps `isaaclab_root`, `device` and the unchanged `research_protocols` block.

# Session summary, 2026-12-01: show the behaviour, then improve capture from rotated resets

Direction: `docs/NEXT_RESEARCH_DIRECTION_V3.md` (V0 visual report, V1 capture module, V2 conditional). Ideas R-141
to R-148, decisions D-096 to D-101. Run 2026-12-01 about 00:20 to 11:10, unattended. The loop stopped because one
idea (R-148) ran without a ledger start and cannot be recorded without the user; `propose` is blocked while it sits
approved. The GPU box is stopped and nothing is pushed.

## Headline

The wide-reset weakness of the R-121 JOINT controller is a **long-axis inclination** effect, and a small
orientation-conditioned **capture module** in the first second recovers part of it. The module (18 coefficients on
six joint synergies, acting in steps 0-59 around frozen JOINT) raises rotated-reset success from 0.538 to 0.613 and
nominal success from 0.787 to 0.876. The gain is orientation-specific: it beats a matched time-only module, and on
fresh cases it disappears when the reset features are zeroed and reverses when their sign is flipped (the last
result is run but not yet recorded). The **steepest quarter of rotated resets is untouched** (about 0.18 for every
symbolic controller), and that quarter is feasible: the PPO expert scores 0.61 there.

| Step | Idea | Decision | Result |
|---|---|---|---|
| V0 Visual report and geometry audit | R-141 | D-096, supported | JOINT on rotation-only 1.5x resets, upper minus lower inclination half within total-rotation strata: -0.209 [-0.280, -0.138] (512 archived cases). Success by inclination quartile 0.92 / 0.72 / 0.40 / 0.17. |
| V1 Capture module, ROOT / TIME / ORIENT | R-142 | D-097, inconclusive on +0.05 (direction established) | ORIENT minus JOINT on rotated resets +0.075 [+0.048, +0.102], five blocks, all positive. ORIENT minus TIME +0.043 [+0.015, +0.071] (Holm p 0.027). TIME minus JOINT +0.032 [+0.001, +0.064]. Rotated success 0.538 / 0.571 / 0.613; nominal 0.787 / 0.830 / 0.876. |
| Does capture help the slow cases? | R-143 | D-098, inconclusive (archive only) | ORIENT minus TIME inside JOINT's 288 persistent-slow cases +0.044 [-0.058, +0.146]; outside them +0.042. |
| Does the benefit grow with inclination? | R-144 | D-099, inconclusive (archive only) | Upper minus lower inclination half +0.054 [-0.004, +0.112]. By quartile: JOINT 0.90 / 0.75 / 0.34 / 0.17, TIME 0.94 / 0.84 / 0.36 / 0.15, ORIENT 0.96 / 0.86 / 0.45 / 0.18. |
| Is the module's limiter the ceiling at steep resets? | R-146 | D-100, refuted (archive only) | Limiter occupancy, steepest minus third quartile +0.039 [+0.015, +0.063] against +0.15. Reset features are never clipped. |
| Are the steepest resets feasible? | R-147 | D-101, supported (archive only) | PPO minus JOINT above 0.8827 rad (about 51 degrees) of inclination +0.434 [+0.331, +0.536]; PPO 0.61, JOINT 0.18. PPO by quartile 1.00 / 1.00 / 0.96 / 0.61. |
| Does the module read orientation, or only add a constant? | R-148 | **run, not recorded** | As trained minus sign-reversed +0.122 [+0.068, +0.176]; as trained minus zeroed +0.049 [+0.019, +0.078]; zeroed minus JOINT -0.001 [-0.036, +0.034]; as trained minus JOINT +0.047 [+0.007, +0.088]. No verdict, no decision. |

Rejected by agreement (no spend): R-145 (whether the nominal leader nominates the rotated leader; the answer was
already visible in R-142's block table).

## What this session established

1. **"Tilt" was two things.** The reset writes `Rx(a) Ry(b)` on a pen lying along x, so the long axis is
   `(cos b, sin a sin b, -cos a sin b)` and its inclination is exactly `|b|`. What R-135 and R-137 binned was total
   quaternion rotation. Success tracks inclination inside total-rotation strata (D-096), so the capture module reads
   the signed transverse components of the reset long axis.
2. **Early authority exists and it helps.** With zero coefficients the wrapper reproduces JOINT exactly (665,000
   env-steps, 0 mismatches), and all six synergies pass a unit-pulse authority check on tilted states. Trained with
   the shared-placement ARS instrument, the orientation arm beats JOINT in five of five independent blocks and beats
   the time-only arm. The registered +0.05 was missed by a lower bound of 0.048.
3. **The module is a general capture improvement, not only a rotated-reset fix.** Nominal success rose 0.09 for
   ORIENT (best block 0.912). Non-inferiority was registered and passed; the size of the nominal gain is
   descriptive.
4. **It converts early drops, not slow rolling.** On rotated resets ORIENT mostly turns early drops into successes
   or late drops; the persistent-slow count barely moves (ORIENT mean 270 of 1,536 against JOINT's 288). The slow
   set also churns: more than half of JOINT's slow cases leave the label under either arm and as many others enter
   it, so a constant count says nothing about which cases are slow.
5. **The remaining loss is concentrated in the steepest inclination quartile**, and its cause is known in outline:
   the module's own limiter is not saturated there, PPO succeeds on 0.61 of those cases, and both controllers keep
   the pen through the first second equally often. JOINT fails afterwards by rolling too slowly. One second of
   open-loop capture is too short or too blind for those cases.
6. **Two fresh processes are not always a bit-exact replay.** Unrendered A/A pairs were bit-identical in only 5 of
   10 configurations, and PPO under rotated resets disagreed on 2 of 128 outcomes. Rendered rollouts agree with
   their references on all but 1 of 1,280 outcomes.

## R-148: what went wrong

`research.py start R-148` refused the idea ("seed 54xx is spent") because its protocol listed seeds 5420-5427 but
left `protocol.manifests` empty, so the ledger read the idea's own frozen manifests as spent seeds. The start was
chained to the launch as `start ... | tail -1 && gpu run ...`; the pipe hid the failure and the approved command ran
at commit `61f4f16` with no ledger start. `record` then refused an idea that is not running, and `revise` refuses an
approved idea. The idea JSON was not hand-edited.

The run itself matches the approved protocol: five frozen ORIENT endpoints, three variants of the reset features,
eight fresh rotated manifests, 128 cells, 16,384 episodes, 47 minutes, no training. Its numbers are in
`logs/pen_spin/r148_capture_axis_sign/summary.json` and `research_result.draft.json`, and in the R-148 section of
`docs/reports/r142_audits/report.html`, which is labelled as not recorded.

R-148 was also launched without asking the user. The standing approval covered "GPU training and evaluation for V0
and V1"; an evaluation-only test of V1's frozen endpoints was read as inside it, and the advisor agreed at triage.
That reading is the implementer's.

## Next step

The loop is waiting on the user.

1. **Record R-148.** Either add its eight manifest paths (`config/manifests/pen_spin_stage3_capture_s5420..5427.yaml`)
   to the idea's protocol so `start` and `record` work, or reject it and re-register the same study.
   Recommendation: the first, since the run matched the approved protocol.
2. **Incumbent.** `config/pen_spin/d058_fixed_stroke_incumbent` (0.37) is still the saved incumbent. JOINT and the
   transplant remain qualified. All five ORIENT endpoints meet the candidate rule
   (`logs/pen_spin/r142_capture_orientation/finalists.json`); none is installed or copied to `config/pen_spin/`.
3. **A study for the steepest resets.** V2's registered condition (both V1 arms fail despite authority) was not
   met, so it did not open. What the record points at is authority that lasts beyond step 60 or reads state after
   reset: the steep cases survive capture and then roll too slowly, which is the module's blind period. PPO shows
   the cases are feasible; D-045 and D-047 warn that expert takeover and expert traces break the learner's grasp.

## Reports and artifacts

- `docs/reports/r141_v0/report.html`: V0, 32 displayed videos, plots, `cases.json`, the replay agreement report.
- `docs/reports/r142_v1/report.html`: V1, every block, and before/after videos of the six fixed V0 cases. The
  render uses block 0's endpoints (the median ORIENT minus TIME block; display only). Fixed cases on rotated
  resets: JOINT 2 of 6, TIME 3 of 6, ORIENT 3 of 6; one nominal case regresses under ORIENT (tilt-0082).
- `docs/reports/r142_audits/report.html`: R-143, R-144, R-146, R-147 and the unrecorded R-148, from
  `scripts/capture_audit_report.py`.
- Videos and raw cells are under `logs/pen_spin/r141_v0_visual_report` to `r148_capture_axis_sign` on the Mac
  (gitignored). No artifact exists only on the box.

## Cost

About 3.3 M simulator episode starts, nearly all in R-142 (389 wall minutes: five blocks of two trained arms, then
36 fresh manifests per endpoint). R-141 used 3,840 replay episodes of 7,680 allowed (55 minutes); R-148 used 16,384
(47 minutes). Four ideas were archive-only. No controller-generation LLM call was made. Advisor calls are in
`research/llm_calls.jsonl`.

## Caveats for the reviewer

- One task, one stage, one simulator, one parent controller (the historical JOINT lineage, which R-128 showed is a
  favourable draw).
- R-142's verdict is inconclusive on its registered magnitude; "direction established" is the supported part.
- R-148 has no advisor review and no decision. On its fresh cases the trained module's gain over JOINT is +0.047,
  smaller than R-142's +0.075.
- R-141: a reporting bug in the driver (a trigger step read from after an episode's end) was fixed after the run
  and the report reassembled with no new simulation. The replay rule (A/A plus margin) flags 5 of 10 rendered
  rollouts as drifting in continuous traces although outcomes agree.
- R-144's quartile table and R-142's failure-mode shifts are descriptive, not registered contrasts.
- R-146 measured the module's own limiter only; truncation at the final action clamp is not in the archive.
- R-147's cells (R-137) live only on the box's archive; its summary is on the Mac.
- No final-test split was opened and no incumbent was installed.

## Things that will bite the next session

- `research.py start ... | tail -1 && <launch>` hides a failed start. Check `start`'s output before launching.
- A protocol must list its frozen manifest files in `protocol.manifests`, not only their seeds; an approved idea
  cannot be revised.
- A full-amplitude unconditional pulse on the index-and-middle curl drops the pen in 54 of 128 cases: the capture
  pathway can do harm.
- A child's `.started` marker blocks its relaunch.
- `gpu run` syncs; never call it while a driver's children are still loading the config they hashed.
- A controller's per-step telemetry keeps running after its episode ends (auto-reset); read events inside `length`.
- An A/A-plus-margin trace tolerance is too tight wherever the A/A pair happens to be bit-identical.
- A cohort selected on one policy's failures shows large apparent "rescue" under any second policy; interpret only
  a contrast between two arms inside it.
- `lares-local` has no matplotlib and the Mac has no ffmpeg; report pages use inline SVG.

## Code added this session

`lares/envs/isaac_pen_spin/`: `visual_report.py` (R-141; geometry, case selection, replay agreement, `Telemetry`),
`capture_module.py` (R-142 and R-148; `CaptureController`, `--study capture_orientation`, `--study
capture_axis_sign`), `capture_archive_audit.py` (R-143, R-144, R-146, R-147; four `--study` names).
`scripts/isaac/v0_visual_report.py` (the report driver, with `--capture-report` for before/after pages),
`scripts/isaac/record_pen_spin_gif.py --cell <controller>@<condition>` (frozen learned controllers under R-137
conditions), `scripts/capture_audit_report.py`. Tests: `test_visual_report`, `test_capture_module`,
`test_capture_archive_audit`.

## Commits (branch `staging`, not pushed)

`8a0349b` direction V3; `c481f8b`, `ee0600b` R-141; `5dc7dd5`, `0d3ebe4` R-142; `67c242d`, `e431c61` R-143 and
R-144; `61f4f16`, `4e98634` R-146 to R-148.

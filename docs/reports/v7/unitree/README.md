# Unitree CPU positive control

The [pinned program](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree) passed **111/128** published CPU drops. [Weng](https://trinkle23897.github.io/beating-neural-nets/) reports 913/1,024 in a different GPU evaluation. The two counts do not estimate a CPU–GPU effect. The [protocol](protocol.json) preceded scoring. After verifying the baseline we froze [128 fresh seeds and phase draws](fresh.json) in 75f3076.

| Panel and policy | Pass | Off floor | Rotating at end | Mean turns | Median turns | Final net / absolute |
|---|---:|---:|---:|---:|---:|---:|
| Published, original | 111 | 111 | 111 | 26.704 | 30.765 | −1.032 / 1.201 |
| Fresh, original | 109 | 109 | 109 | 26.213 | 30.753 | −1.028 / 1.198 |
| Fresh, random phase | 34 | 35 | 34 | 8.213 | 0.086 | −1.004 / 1.183 |
| Fresh, first pose | 0 | 75 | 0 | 0.078 | 0.058 | +0.0001 / 0.0006 |

All counts are out of 128. All drops made hand contact. There were no solver warnings. Physics ran at 200 Hz, targets at 50 Hz. Success required touch, no floor contact for 60 s and at least 10 effective turns. For successive directed unit axes the score sums the z component of their cross product up to floor contact, takes its magnitude, then divides by 2π. Reversals cancel. The final columns use only retained cases and the last two seconds, integrating signed increments and their magnitudes. The separate rotating diagnostic counts retained cases with absolute net motion of at least 0.25 turns over those seconds. Failure to meet this diagnostic does not alter the score.

| Fresh contrast | Original alone passed | Other alone passed | Paired difference | 95% interval |
|---|---:|---:|---:|---:|
| Original minus random phase | 78 | 3 | +58.6 pp | +49.2 to +68.0 |
| Original minus first pose | 109 | 0 | +85.2 pp | +78.9 to +90.6 |

Intervals use 50,000 paired percentile bootstrap samples of the 128 seeds. The same indices are used across contrasts. They describe reset variability for these fixed controllers. No training, tuning or new policy search occurred.

The random arm circularly shifts a common ordering of the same 48 ticks. Each seed gets a uniform starting tick independent of its noisy reading, allowing chance agreement. The static arm preserves the exact original first command. The phase comparison supports an advantage for the observation-dependent start on this distribution. The static arm often caught the pen but never sustained rotation. Neither contrast isolates what a different search system could discover.

## One measured cycle

![Pen direction, two target channels and contact timing](../cycle.png)

[All 192 samples](cycle.json) cover seed 930000 from 58.560 through 59.515 s, the start of each 5 ms integration step in the preset cycle. The dot marks the positive end of the projected axis. Angles are targets at the start of each column. Green marks a nonpositive contact distance between a pen geom and the named hand part. At the first sample the pen contacted little, middle and ring fingertips. At 120 ms there was no contact. At 240 ms the thumb and little finger were in contact, and the index finger joined by 360 ms. The final column began on the ring finger. There were 17 samples without hand contact. Thumb yaw 3 ranged over 1.946 rad and projected azimuth changed by about −182° across sampled endpoints. One repeat of the targets need not return the pen to its initial orientation. These observations do not identify which contacts are necessary.

Matched videos show [930000](videos/930000.mp4) and [930001](videos/930001.mp4). Both include an original success and two failures. Clips show the opening four seconds and final two seconds with the time displayed. All failures here hit the floor before 0.8 s. The [25 Hz pose records](poses/) come from scored rollouts. Rendering used forward kinematics only. The second render improved lighting and framing without changing the data.

## Reproduction

The host used Python 3.12.3 on Ubuntu 24.04.4 x86-64, Intel Xeon Platinum 8259CL. The [environment](requirements.txt) includes playback tools. We verified both the Git revision and file digests, fetching the scene via GitHub's LFS media URL because the local machine lacked Git LFS. A local installer download timed out. Running the documented versions on the Linux host succeeded. The LFS object was 4,351,182 bytes and matched the pinned pointer. No third-party scenes, software or policy files are redistributed. See the upstream [pen](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/pen-spin.txt) and [robot](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/robot.txt) notices.

The [published output](published.txt) agrees case by case with [baseline telemetry](published.jsonl). A Python return hook read local variables in the unmodified evaluator. The [fresh rows](fresh.jsonl) use that same evaluator. Each of four CPU processes handled a disjoint 32-seed range, in original, random, hold order per seed. Only the player loader changes for ablations. An observer saved qpos for the first two cases and contacts for the cycle, keeping the first qualifying cycle in manifest order. We verified identical observations across arms, the static first target, the phase transformation for all 48 offsets and 384 fresh starts. The [summary](summary.json) includes discordances. [Baseline](published.time) and [fresh](fresh.time) used 357.50 and 256.33 wall seconds respectively, 1,372.41 user CPU seconds combined. Total scored drops were 512, with zero model calls. Billing was not measured.

Public reanalysis from LaRes with NumPy 2.2.6 requires no simulator.

```sh
python scripts/unitree_v7/summarize.py | diff - docs/reports/v7/unitree/summary.json
```

For an independent replication only, use a new output directory and the pinned upstream checkout. The following commands describe the completed run. The archive itself should remain read-only.

```sh
export U="$PWD/scripts/unitree_v7" R="$PWD/docs/reports/v7/unitree"
cd "$UPSTREAM"
git checkout bbf62bc062c414a93d293769867ca0a9adfae2ae
git lfs pull -I unitree/scene.npz
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$R/requirements.txt"
export PYTHONPATH="$U" OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python "$U/common.py"
mkdir results
PYTHONPATH="$U:$U/observe" V7_BASELINE="$PWD/results/published.jsonl" python unitree/eval.py >results/published.txt
python -c 'from summarize import baseline, Path; print(baseline(Path("results")))'
# Only after verifying the published run and the reserved panel
python "$U/run_panel.py" results/panel
cp "$R/fresh.json" results/
cp results/panel/fresh.jsonl results/
python "$U/summarize.py" results
python "$U/render.py" results/panel results/videos
```

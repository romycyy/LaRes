"""Run each reserved fresh case once per arm with the pinned evaluate() logic."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from runpy import run_path
import sys
import time

from common import ROOT, SOURCE, diagnostics, on_return, verify_source
import mujoco
import numpy as np


def load():
    spec = importlib.util.spec_from_file_location('pinned', SOURCE/'eval.py')
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    with np.load(SOURCE/'scene.npz') as scene:
        m = mujoco.MjModel.from_binary_path('hand.mjb', {'hand.mjb':scene['mjb'].tobytes()})
        friction = scene['static'], scene['dynamic'], scene['speed'].item()
    assert m.opt.timestep == .005 and scoring.TICKS == 3000
    return scoring, m, mujoco.MjData(m), friction


def array_hash(a):
    return sha256(np.array(a, dtype='<f8').tobytes()).hexdigest()


def shift(loop, k):
    return loop[k:] + loop[:k]


def play(eye):
    intro, loop = original(eye)
    assert not intro and len(loop) == 48
    k, = [k for k in range(48) if shift(canonical, k) == loop]
    phased = shift(canonical, phase)
    selected = dict(original=loop, random_phase=phased, first_pose=[loop[0]] * 48)[arm]
    row.update(eye_sha256=array_hash(eye), original_phase=k, target_sha256=array_hash(selected),
               initial_target_sha256=array_hash(selected[0]))
    return [], selected


def record_step(model, data):
    # mj_step solves contacts at the start of a step, then integrates qpos.
    t = round(data.time*200)
    collect = capture_cycle and 11712 <= t < 11904
    if collect:
        axis = scorer.axis(data.qpos[25:]).tolist()
    mj_step(model, data)
    if capture_video and t % 8 == 7:
        poses.append(data.qpos.copy())
    if collect:
        contacts = set()
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            if c.dist <= 0 and model.nbody-1 in (a,b):
                contacts.add(model.body(min(a,b)).name.split('_right_')[-1])
        cycle.append(dict(step=t, axis=axis, targets=data.ctrl[::2].tolist(), links=sorted(contacts)))


def record(values, result):
    row.update(diagnostics(values, result))
    assert row['target_sha256'] == array_hash(values['targets'])


if __name__ == '__main__':
    protocol = verify_source()
    manifest = json.loads((ROOT/'fresh.json').read_text())
    seeds = [c['seed'] for c in manifest]
    assert len(set(seeds)) == len(seeds) == 128 and not set(seeds).intersection(range(845230,845358))
    base = Path(sys.argv[1])
    shard = int(sys.argv[2])
    assert 0 <= shard < 4
    out = base/f'part{shard}'
    out.mkdir(exist_ok=False)
    scorer, model, data, friction = load()
    policy = SOURCE/'365b.py'
    original = run_path(str(policy))['play']
    # Reference phase 0 begins with six exact ticks of encoded pose zero.
    canonical = original([0,0,0,1,0,0])[1]
    canonical = shift(canonical, 30)
    assert len({tuple(r) for r in canonical}) == 8
    assert all(canonical[i] == canonical[i-i%6] for i in range(48))
    mj_step = mujoco.mj_step
    with (out/'fresh.jsonl').open('x') as writer:
        for case in manifest[32*shard:32*(shard+1)]:
            seed, phase = case['seed'], case['phase']
            assert phase == np.random.default_rng([71207, seed]).integers(48)
            for arm in protocol['arms']:
                row = dict(arm=arm, phase_draw=phase)
                capture_video = seed in seeds[:2]
                capture_cycle = arm == 'original' and not (out/'cycle.json').exists()
                cycle, poses = [], []
                # Only replace the player loader in the two counterfactuals.
                scorer.run_path = run_path if arm == 'original' else lambda _: {'play':play}
                mujoco.mj_step = record_step if capture_cycle or capture_video else mj_step
                start = time.monotonic()
                (out/f'{seed}-{arm}.started').touch(exist_ok=False)
                # For the reference, extract metadata without touching the command array.
                if arm == 'original':
                    def capture(values, result):
                        play(values['eye'])
                        record(values, result)
                    on_return(lambda f: f.f_code is scorer.evaluate.__code__, capture)
                else:
                    on_return(lambda f: f.f_code is scorer.evaluate.__code__, record)
                result = scorer.evaluate(model, data, friction, policy, seed, None)
                sys.settrace(None)
                row['seconds'] = time.monotonic()-start
                assert row['seed'] == seed
                print(json.dumps(row, allow_nan=False), file=writer, flush=True)
                if capture_cycle and row['passed'] and row['rotating']:
                    assert len(cycle) == 192
                    names = [model.joint(i).name.split('_right_')[-1] for i in range(22)]
                    (out/'cycle.json').write_text(json.dumps(dict(seed=seed,joints=names,frames=cycle))+'\n')
                if capture_video:
                    np.savez_compressed(out/f'{seed}-{arm}.npz', qpos=poses)
            print(seed, flush=True)

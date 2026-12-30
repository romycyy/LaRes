"""Public closure checks. No external calls, model access, simulator or private archive."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np

import historical
import paper

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
S1 = HERE.parent/'v6/study1'
RAX = HERE/'rax'
UNIT = HERE/'unitree'
sys.path[:0] = [str(S1), str(BASE/'scripts/rax_v6'),str(BASE/'scripts/unitree_v7')]
import analyze
import release
import summarize


def read(path):
    return json.loads(path.read_text())


def v5(name):
    return read(HERE.parent/'v5_presentation/data'/f'{name}.json')


def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-7), (a,b)


def historical_checks():
    historical.check()
    repair = v5('r154_repair')
    assert repair['episodes_run']==4586 and repair['llm_tokens']==dict(numeric=927396,trace=1177144)
    assert sum(a['valid'] for g in repair['arms'].values() for a in g['attempts'])==47
    for arm, drops, gate, any_goal, length, rad in [('numeric',312,0,12,789,.94),('trace',953,8,88,204,3.24)]:
        stats = [repair['confirmation'][f'b{i}_{arm}'] for i in range(4)]
        assert all(r['sustained']==0 for r in stats)
        assert sum(r['drops'] for r in stats)==drops
        assert sum(r['cases_with_a_goal'] for r in stats)==any_goal
        assert sum(r['gate_rate']*256 for r in stats)==gate
        assert sum(r['retention_through_step_300']*256 for r in stats)==length
        assert round(mean(r['net_rotation_rad_mean'] for r in stats),2)==rad
    for name,key,scale,expected in [('drops','drops',100/256,62.6),('rotation','net_rotation_rad_mean',1,2.30)]:
        vals = [scale*(repair['confirmation'][f'b{i}_trace'][key]-repair['confirmation'][f'b{i}_numeric'][key])
                for i in range(4)]
        assert min(vals)>0 and round(mean(vals),1 if name=='drops' else 2)==expected
    assert v5('r162_pipeline')['cells']['expert']['sustained']==118
    assert all(d['gate_rate']==0 for d in v5('r157_parent')['development'].values())
    rotation = v5('r149_teacher_signal')['signal']['rotation']
    assert rotation['completed']==113 and round(rotation['net_spin_axis_turns_median'],1)==3.1
    fit = v5('r156_interaction')
    for name, drops, pct in [('affine',34,19.2),('additive',66,86.3),('interaction',88,92.8)]:
        rec = fit['reconstruction']
        if name=='affine':
            score = rec['affine_only']['held_out']
        else:
            selected = fit['selection']['selected'][name]
            score = rec[name][str(selected['cap'])]['scale_'+str(selected['scale'])]['held_out']
        assert round(score*100,1)==pct and fit['development'][name]['drops']==drops
    report = analyze.summarize(*analyze.load(S1,False))
    assert report==read(S1/'summary.json')
    assert round(report['mean_change_pp'],1)==-46.7
    assert [round(t,1) for t in report['descriptive_95_pp']]==[-125.,31.6]
    assert len(report['controllers'])==16
    assert all(r['sustained']==(240 if name=='expert' else 0) for name,r in report['controllers'].items())
    for j in range(4):
        block = report['blocks'][f'b{j}']
        counts = [round(report['controllers'][block[rule][arm]]['drop_pct']*2.56)
                  for arm in ('numeric','trace') for rule in ('original','revised')]
        a,b,c,d = counts
        assert f'| {j+1} | {a} → {b} | {c} → {d} | {block["change_pp"]:+.2f} pp |'.replace('-','−') in text
    print('Study 1 verified across all 4,096 rows.')


def rax_checks():
    results = release.collect()
    assert json.loads(json.dumps(results))==read(RAX/'summary.json')
    assert all(results[f'session{i}'] is None for i in range(1,4))
    motion = defaultdict(list)
    with (RAX/'telemetry.csv').open() as f:
        for row in csv.DictReader(f):
            motion[int(row['session']),int(row['attempt'])].append(row)
    assert len(motion)==10 and sum(map(len,motion.values()))==2795
    layouts = [re.search(r"task_hash: ['\"]?([0-9a-f]+)",p.read_text())[1] for p in (RAX/'manifests').glob('*.yaml')]
    held = {r['task_hash'] for seed in range(7100,7104) for r in read(S1/f's{seed}_hold.json')['episodes']}
    assert len(set(layouts))==96 and len(held)==256 and not held.intersection(layouts)
    for j, calls, records, n in [(1,87,86,11),(2,27,25,3),(3,1,0,0)]:
        dev = read(RAX/f'development{j}.json')
        assert dev['calls']==calls and dev['usage_records']==records and len(dev['attempts'])==n
        if records:
            close(dev['estimated_usd'],sum(x*dev['usd_per_million_tokens'][k] for k,x in dev['tokens'].items())/1e6)
        else:
            assert dev['estimated_usd'] is None
        for i, attempt in enumerate(dev['attempts'],1):
            assert attempt['seed']==7300+(j-1)*32+i-1
            if not attempt.get('steps'):
                continue
            rows = motion[j,i]
            assert [int(r['step']) for r in rows]==list(range(1,attempt['steps']+1))
            assert sum(int(r['goal']) for r in rows)==attempt['goals']==0
            assert (max(float(r['distance_m']) for r in rows)>=.24)==(attempt['outcome']=='drop')
            rates = [float(r['spin_rad_s'])/(60*math.tau) for r in rows]
            for key, values in [('',rates),('tail_',rates[-120:])]:
                close(sum(values),attempt[key+'signed_turns'])
                close(sum(map(abs,values)),attempt[key+'absolute_turns'])
    print('RAX trial accounting, disjoint layouts, projected turns, censored probes and missing scores verified.')


def unitree_checks():
    summary = summarize.summarize(UNIT)
    assert summary==read(UNIT/'summary.json')
    for name, passed, retained in [('published',111,111),('original',109,109),('random_phase',34,35),('first_pose',0,75)]:
        r = summary[name]
        assert r['n']==r['touched']==128 and r['warnings']==0
        assert r['passed']==r['rotating']==passed and r['retained']==retained
    data = read(UNIT/'cycle.json')
    assert data['seed']==next(r['seed'] for r in summarize.load(UNIT/'fresh.jsonl')
                              if r['arm']=='original' and r['passed'] and r['rotating'])
    frames = data['frames']
    assert [f['step'] for f in frames]==list(range(11712,11904))
    assert sum(not f['links'] for f in frames)==17
    assert len(data['joints'])==22
    assert all(len(f['targets'])==22 and f['targets']==frames[i-i%24]['targets'] for i,f in enumerate(frames))
    assert len({tuple(f['targets']) for f in frames})==8
    axis = np.array([f['axis'] for f in frames])
    np.testing.assert_allclose(np.linalg.norm(axis,axis=1),1)
    angles = np.unwrap(np.arctan2(axis[:,1],axis[:,0]))
    assert round(np.rad2deg(angles[-1]-angles[0]))==-182
    for case in read(UNIT/'fresh.json')[:2]:
        for arm in read(UNIT/'protocol.json')['arms']:
            with np.load(UNIT/'poses'/f"{case['seed']}-{arm}.npz") as archive:
                q = archive['qpos']
                assert q.shape==(1500,29) and np.isfinite(q).all()
        assert (UNIT/'videos'/f"{case['seed']}.mp4").read_bytes()[4:8]==b'ftyp'
    print('512 Unitree episodes, paired uncertainty, cycle and matched poses verified.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions enabled')
    text = (BASE/'docs/PEN_SPIN_REPORT.md').read_text()
    historical_checks()
    rax_checks()
    unitree_checks()
    assert paper.render()==(BASE/'docs/PEN_SPIN_REPORT.tex').read_text()
    for phrase in ['2.30 radians','62.6 percentage points','92.8%','−125.0 to +31.6','240/256',
                   '236/256','183/186','109/128','34 after randomizing','unmeasured for all three RAX sessions']:
        assert phrase in text, phrase
    for path in [BASE/'docs/PEN_SPIN_REPORT.md',HERE/'README.md',UNIT/'README.md',RAX/'README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not link.startswith('https://'):
                assert (path.parent/link.split('#')[0]).exists(),(path,link)
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        expected,path = line.split('  ',1)
        assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==expected,path
    print('Paper source, local links and release checksums verified.')

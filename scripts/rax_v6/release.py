"""Rebuild all RAX summaries and compare their paired controls from the public rows."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]/'docs/reports'
STUDY = ROOT/'v6/study1'
HERE = ROOT/'v7/rax'


def read(path):
    return json.loads(path.read_text())


def summarize(rows):
    valid = [r for r in rows if not r.get('error') and 'goals' in r]
    drops = [r['steps'] for r in valid if not r['retained'] and r.get('outcome') != 'partial']
    stats = dict(n=len(rows), motion=len(valid), sustained=sum(r.get('sustained',False) for r in rows))
    if not valid:
        return stats
    for r in valid:
        assert r['sustained'] == (r['retained'] and r['steps']==598 and r['tail_goals']>=60)
        assert r['competent'] == (r['steps']>=300 and r['goals']>=3)
        assert r['absolute_turns']+1e-6 >= abs(r['signed_turns'])
        assert r['tail_absolute_turns']+1e-6 >= abs(r['tail_signed_turns'])
    for name in ('retained','competent','goals','tail_goals','axis_reversals','steps'):
        stats[name] = sum(r[name] for r in valid)
    for name in ('signed_turns','absolute_turns','tail_signed_turns','tail_absolute_turns'):
        stats[name] = mean(r[name] for r in valid)
    return dict(stats, goals_per_episode=mean(r['goals'] for r in valid),
                goals_retained=sum(r['goals'] for r in valid if r['retained']),
                any_goal=sum(r['goals']>0 for r in valid),
                survival={t:sum(r['steps']>=t for r in valid) for t in (60,120,300,598)},
                partial=sum(r.get('outcome')=='partial' for r in valid),
                drops=len(drops), mean_drop_step=mean(drops) if drops else None)


def collect():
    motion = read(STUDY/'motion.json')
    absolute = read(HERE/'controls_absolute.json')
    protocol = read(STUDY/'protocol.json')
    def control(actor):
        for seed in protocol['manifests']:
            key = f's{seed}_{actor}'
            for i,r in enumerate(read(STUDY/(key+'.json'))['episodes']):
                yield dict(steps=r['length'], retained=r['completed'], goals=r['goals'], tail_goals=r['tail_goals'],
                           competent=r['length']>=300 and r['goals']>=3, sustained=r['sustained'],
                           signed_turns=r['about_spin_axis_turns'], absolute_turns=absolute[key][i],
                           tail_signed_turns=motion[key][i]['tail_turns'],
                           tail_absolute_turns=motion[key][i]['tail_absolute_turns'],
                           axis_reversals=motion[key][i]['axis_reversals'])
    result = {a:summarize(list(control(a))) for a in ('hold','expert')}
    for arm in ('numeric','trace'):
        actors = [protocol['rankings'][f'b{i}_{arm}']['original'] for i in range(4)]
        result[arm] = summarize([r for a in actors for r in control(a)])
    blocked = any(read(HERE/f'development{j}.json')['bundle'] is None for j in (1,2,3))
    for j in (1,2,3):
        dev = read(HERE/f'development{j}.json')
        result[f'development{j}'] = summarize(dev['attempts'])
        if blocked:
            assert not (HERE/'freeze.json').exists() and not list(HERE.glob('session*_s*.json'))
            result[f'session{j}'] = None
            if not dev['bundle']:
                assert dev['status']=='stopped' and dev['qualifying_attempt'] is None
                continue
        check = read(HERE/f'check{j}.json')
        bundle = dev['bundle']['sha256']
        assert bundle == check['sha256']
        qualifying = dev['attempts'][dev['qualifying_attempt']-1]
        assert check['matched_steps'] == qualifying['steps']
        assert check['trace_sha256'] == qualifying['trace_sha256']
        assert qualifying['mode']=='rehearsal' and qualifying['bundle_sha256']==bundle and qualifying['exit_code']==0
        assert [r['seed'] for r in dev['attempts']] == list(range(7300+(j-1)*32,7300+(j-1)*32+len(dev['attempts'])))
        assert len(dev['attempts'])<=32 and dev['model']=='claude-opus-5-5' and dev['effort']=='xhigh'
        assert abs(sum(v*dev['usd_per_million_tokens'][k] for k,v in dev['tokens'].items())/1e6-dev['estimated_usd'])<1e-8
        if blocked:
            continue
        assert bundle == read(HERE/'freeze.json')[str(j)]
        rows = []
        seconds = 0
        for seed, digest in protocol['manifests'].items():
            ref = read(STUDY/f's{seed}_hold.json')['episodes']
            batch = read(HERE/f'session{j}_s{seed}.json')
            assert batch['seed']==int(seed) and batch['session']==j and batch['bundle_sha256']==bundle
            assert batch['manifest_sha256']==digest
            ids = lambda rr: [(r['case_id'],r['task_hash']) for r in rr]
            assert ids(batch['episodes'])==ids(ref)
            rows.extend(batch['episodes'])
            seconds += batch['seconds']
        assert len(rows)==256
        result[f'session{j}'] = dict(summarize(rows), seconds=seconds)
        replay = read(HERE/f'videos/session{j}/summary.json')
        first = replay['recorded'][0]
        assert replay['cases']==64 and replay['manifest_sha256']==protocol['manifests']['7100']
        assert first['env']==0 and first['task_hash']==rows[0]['task_hash']
        result[f'session{j}']['video_match'] = (first['length']==rows[0]['steps'] and
            first['goals']==rows[0]['goals'] and first['completed']==rows[0]['retained'] and
            abs(first['about_spin_axis_turns']-rows[0]['signed_turns'])<1e-5)
    return result


if __name__ == '__main__':
    print(json.dumps(collect(), indent=2, allow_nan=False))

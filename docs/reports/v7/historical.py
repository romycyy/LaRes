"""Release and verify historical derived rows without re-running any policies."""
import csv
from collections import defaultdict
import hashlib
import json
from math import isclose, tau
from pathlib import Path
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA = HERE.parent/'v5_presentation/data'
FIELDS = ['cell','case_id','task_hash','length','completed','goals','tail_goals','sustained','about_spin_axis_turns']


def export(archive):
    manifest = {}
    with (HERE/'historical.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for study, pattern in [('v4_t3_teacher_recovery_gate','recovery_s*'),
                               ('v4_interaction_capacity_parent','development_s*'),
                               ('v5_trace_vs_numeric','*')]:
            for p in sorted((archive/study).glob(pattern+'.json')):
                cell = json.loads(p.read_text())
                if not isinstance(cell.get('episodes'), list):
                    continue
                name = cell['cell']
                assert name not in manifest
                manifest[name] = dict(manifest_id=cell['manifest_id'], trace_sha256=cell['trace_sha256'],
                                      file=study+'/'+p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for row in cell['episodes']:
                    writer.writerow(dict(row,cell=name))
    (HERE/'historical.json').write_text(json.dumps(manifest,indent=1)+'\n')


def check():
    cells = defaultdict(list)
    for row in csv.DictReader((HERE/'historical.csv').open()):
        for key in ('goals','tail_goals','length'):
            row[key] = int(row[key])
        for key in ('sustained','completed'):
            row[key] = {'True':True, 'False':False}[row[key]]
        assert row['sustained'] == (row['completed'] and row['length']==598 and row['tail_goals']>=60)
        row['gate'] = row['goals'] >= 3 and row['length'] >= 300
        row['rad'] = float(row['about_spin_axis_turns'])*tau
        cells[row['cell']].append(row)
    manifest = json.loads((HERE/'historical.json').read_text())
    assert set(cells) == set(manifest)
    for name, cell in manifest.items():
        _, label, seed, n = cell['manifest_id'].split(':')
        path = PROJECT/'config/eureka_pen_spin/manifests'/f'eureka_pen_spin_{label}_{seed}.yaml'
        assert [r['task_hash'] for r in cells[name]] == re.findall(r"task_hash: ['\"]?([0-9a-f]+)",path.read_text())
        assert len(cells[name]) == int(n[1:])
    assert sum(map(len,cells.values())) == 4586+768+384

    def rows(prefix, actor):
        return [r for k, rr in cells.items() if k.startswith(prefix) and k.endswith('_'+actor) for r in rr]

    def verify(rr, source):
        assert len(rr) == source['cases']
        assert sum(r['sustained'] for r in rr) == source['sustained']
        assert sum(not r['completed'] for r in rr) == source['drops']
        assert mean(r['gate'] for r in rr) == source['gate_rate']
        assert mean(r['goals'] for r in rr) == source['goals_mean']
        assert sum(r['goals']>0 for r in rr) == source['cases_with_a_goal']
        assert mean(r['length']>=300 for r in rr) == source['retention_through_step_300']
        assert isclose(mean(r['rad'] for r in rr), source['net_rotation_rad_mean'], abs_tol=1e-6)

    repair = json.loads((DATA/'r154_repair.json').read_text())
    ranking = json.loads((HERE.parent/'v6/study1/protocol.json').read_text())
    for name, source in repair['confirmation'].items():
        verify(rows('confirmation',name), source)
    for arm, group in repair['arms'].items():
        choices = []
        assert len(group['attempts']) == 6
        for a in group['attempts']:
            if not a['valid']:
                continue
            name = a['attempt_id']
            rr = rows('screen',name)
            verify(rr,a['screen'])
            before = sum(r['sustained'] for r in rr), sum(r['gate'] for r in rr)
            after = mean(r['rad'] for r in rr), mean(r['goals'] for r in rr)
            retained = sum(r['goals']>0 and r['completed'] for r in rr), sum(r['completed'] for r in rr)
            choices.append((name,before+after,before+retained+after))
        for i, rule in enumerate(('original','revised'),1):
            assert max(choices,key=lambda e:e[i])[0] == ranking['rankings'][arm][rule]
    for actor in ('affine','interaction','additive'):
        verify(rows('development',actor),json.loads((DATA/'r156_interaction.json').read_text())['development'][actor])
    recovery = json.loads((DATA/'r151_takeover.json').read_text())
    for name, summary in recovery['arms'].items():
        rr = rows('recovery',name)
        assert len(rr) == 256 and sum(r['sustained'] for r in rr) == summary['sustained']
    eligible = [r['length']>120 for r in rows('recovery','affine')]
    assert sum(eligible) == 186
    assert sum(e and r['sustained'] for e,r in zip(eligible,rows('recovery','expert'))) == 183
    print('5,738 historical episodes verified, including 8 ranking pairs and both D-108 denominators.')


if __name__ == '__main__':
    if len(sys.argv)>1:
        export(Path(sys.argv[1]))
    check()

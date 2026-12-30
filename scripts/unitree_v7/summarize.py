"""Recompute metrics and paired intervals from published rows, with no simulator."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'docs/reports/v7/unitree'


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def metrics(rows):
    avg = lambda name: float(np.mean([r[name] for r in rows if r[name] is not None]))
    total = lambda name: sum(bool(r[name]) for r in rows)
    for r in rows:
        if not r['warning'] and r['retained'] is not None:
            assert r['passed'] == (r['touched'] and r['retained'] and r['turns'] >= 10)
            assert r['rotating'] == (r['retained'] and abs(r['tail_net']) >= .25)
            assert abs(abs(r['signed'])-r['turns']) < 1e-8
        else:
            assert not r['passed']
    return dict(n=len(rows), passed=total('passed'), touched=total('touched'), retained=total('retained'),
                rotating=total('rotating'), passed_rotating=sum(r['passed'] and r['rotating'] for r in rows),
                warnings=total('warning'), turns=avg('turns'), median_turns=float(np.median([r['turns'] for r in rows])),
                tail_net=avg('tail_net'), tail_absolute=avg('tail_absolute'))


def baseline(root):
    rows = load(root/'published.jsonl')
    assert [r['seed'] for r in rows] == list(range(845230,845358))
    lines = (root/'published.txt').read_text().splitlines()
    assert len(lines) == 129
    for line, r in zip(lines, rows):
        assert line == f"{r['seed']}  {r['turns']:6.2f} effective turns  {'PASS' if r['passed'] else 'FAIL'}"
    summary = metrics(rows)
    assert lines[-1] == f"Passed {summary['passed']}/128 ({summary['passed']/128:.1%})"
    return summary


def summarize(root):
    summaries = {'published': baseline(root)}
    rows = load(root/'fresh.jsonl')
    manifest = json.loads((root/'fresh.json').read_text())
    assert len(rows) == 384 and len(manifest) == len({r['seed'] for r in manifest}) == 128
    names = ['original','random_phase','first_pose']
    for i, case in enumerate(manifest):
        seed, phase = case['seed'], case['phase']
        assert seed not in range(845230,845358) and phase == np.random.default_rng([71207,seed]).integers(48)
        group = rows[3*i:3*i+3]
        assert [r['arm'] for r in group] == names
        assert all(r['seed']==seed and r['phase_draw']==phase for r in group)
        assert len({r['eye_sha256'] for r in group}) == len({r['original_phase'] for r in group}) == 1
        assert group[0]['initial_target_sha256'] == group[2]['initial_target_sha256']
        assert (group[0]['target_sha256'] == group[1]['target_sha256']) == (group[0]['original_phase'] == phase)
    scores = {}
    for i, arm in enumerate(names):
        group = rows[i::3]
        summaries[arm] = metrics(group)
        scores[arm] = np.array([int(r['passed']) for r in group])
    draws = np.random.default_rng(71208).integers(128, size=(50000,128))
    for arm in names[1:]:
        diff = scores['original'] - scores[arm]
        summaries['original_minus_'+arm] = dict(pp=float(100*diff.mean()), wins=int(sum(diff>0)),
            losses=int(sum(diff<0)), paired95_pp=np.percentile(100*diff[draws].mean(axis=1), [2.5,97.5]).tolist())
    return summaries


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT), indent=2, allow_nan=False))

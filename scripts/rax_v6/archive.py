"""Read a finished operator archive without changing it. Never export private agent files."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root, name):
    return json.loads((root / (name + '.json')).read_text())


def frozen(root):
    state, formal = read(root, 'state'), read(root, 'formal')
    assert formal['status'] == 'frozen_pending_all_sessions' and state["formal_reserved"]
    assert formal['checkpoint'] == state['exploration_checkpoint']['bundle']
    sub = state['submission']
    assert sub == formal['submission']
    info = state['bundles'][sub['bundle']]
    path = root / 'bundles' / sub['bundle']
    assert {p.relative_to(path).as_posix(): digest(p) for p in path.rglob('*') if p.is_file()} == info['files']
    assert info['image'] == read(root, 'operator-input')['image']
    base = {k: v for k, v in info.items() if k not in ('directory', 'sha256')}
    assert hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest() == info['sha256'] == sub['sha256']
    clean = [r for r in state['results'] if r['mode'] == 'rehearsal' and r.get('sha256') == sub['sha256']
             and r.get('returncode') == 0 and not r.get('output_error') and r.get('end_step_id')
             and r.get('evaluation', {}).get('status') == 'completed']
    assert clean
    return info, path, clean[-1]


def motion(trace, i):
    n = int(trace['length'][i])
    assert 1 <= n <= 598
    spin = trace['spin_rate'][:n, i].astype(float) / (120 * math.pi)
    assert np.isfinite(spin).all()
    goal = trace['goal'][:n, i]
    held = bool(trace['completed'][i])
    assert not held or n == 598
    x, y, z, w = trace['obs'][i, :n, 75:79].T
    axis = np.stack((2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)), axis=1)
    return dict(steps=n, goals=int(goal.sum()), tail_goals=int(goal[-120:].sum()),
                retained=held, competent=bool(goal.sum() >= 3 and n >= 300),
                sustained=bool(held and goal[-120:].sum() >= 60),
                signed_turns=float(spin.sum()), absolute_turns=float(abs(spin).sum()),
                tail_signed_turns=float(spin[-120:].sum()), tail_absolute_turns=float(abs(spin[-120:]).sum()),
                axis_reversals=int(((axis[:-1]*axis[1:]).sum(axis=1) < 0).sum()))


def development(root):
    life = read(root, 'agent-lifecycle')
    if life['status'] == 'stopped':
        state = read(root,'state')
        assert not state.get('submission') and not state['formal_reserved'] and not state['active']
        assert not (root/'formal.json').exists() and life['agent_errors']
        info = qualifying = None
    else:
        info, path, qualifying = frozen(root)
    config, state = read(root, 'operator-input'), read(root, 'state')
    seeds = config['exploration_seeds']
    session = [7300, 7332, 7364].index(seeds[0]) + 1
    assert seeds == list(range(seeds[0], seeds[0]+32))
    assert config['agent_effort'] == 'xhigh' and not config['adaptation_source']
    assert not config['expert_demonstrations'] and not config['subagents']
    results = state['results']
    assert len(results) == state['exploration_started'] <= 32
    assert {int(p.name[6:]) for p in (root/'native').glob('spent-*')} == set(seeds[:len(results)])
    attempts = []
    for i, r in enumerate(results):
        assert i+1 == r.get('episode', i+1)
        row = dict(attempt=i+1, seed=seeds[i], mode=r['mode'], bundle_sha256=r.get('sha256'),
                   exit_code=r.get('returncode'), steps=r.get('end_step_id'), reason=r.get('reason'))
        trace = root / 'native' / str(r.get('episode_id')) / 'trace.npz'
        if trace.exists():
            with np.load(trace) as t:
                details = motion(t, 0)
                row["max_distance_m"] = float(t["goal_dist"][:details["steps"], 0].max())
                dropped = row["max_distance_m"] >= .24
            assert row['steps'] == details['steps']
            row.update(details, trace_sha256=digest(trace))
            row['outcome'] = 'timeout' if row['retained'] else 'drop' if row['steps'] == 598 or dropped else 'partial'
        else:
            row['outcome'] = 'startup_error' if r.get('start_failure') else 'no_motion'
        attempts.append(row)
    rates = dict(input_tokens=4, output_tokens=20, cache_creation_1h=8, cache_creation_5m=5,
                 cache_read_input_tokens=.2)
    usage = [json.loads(line) for line in (root/'model-usage.jsonl').read_text().splitlines()] if (root/'model-usage.jsonl').exists() else []
    assert not usage or {u['model'] for u in usage} == {'claude-opus-5-5'}
    tokens = {k: sum(u[k] for u in usage) for k in rates}
    life = read(root, 'agent-lifecycle')
    return dict(session=session, attempts=attempts, qualifying_attempt=results.index(qualifying)+1 if qualifying else None,
                status=life['status'], errors=life.get('agent_errors', []),
                bundle=info, model=usage[0]['model'] if usage else None, effort=config['agent_effort'],
                calls=read(root, 'model-calls')['calls'], usage_records=len(usage), tokens=tokens,
                usd_per_million_tokens=rates, estimated_usd=sum(tokens[k]*rates[k] for k in rates)/1e6 if usage else None,
                start_unix=life.get('attempts', [])[0]['started_at'] if life.get('attempts') else life['started_at'],
                finish_unix=life['finished_at'], audit={p: digest(root/p) for p in (
                    'state.json','operator-input.json','formal.json','model-usage.jsonl','mcp.jsonl','agent-lifecycle.json') if (root/p).exists()})


if __name__ == '__main__':
    print(json.dumps(development(Path(sys.argv[1])), indent=2, allow_nan=False))

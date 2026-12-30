"""Derive missing full absolute turns from the original Study 1 archive. No simulation."""
from pathlib import Path
import json

import numpy as np

from archive import digest, read, motion

root = Path('logs/eureka_pen_spin/v6_rank')
protocol = read(root, 'protocol')
actors = ['hold', 'expert', *[r['original'] for r in protocol['rankings'].values()]]
out = {}
for seed in protocol['manifests']:
    for actor in actors:
        key = 's%s_%s' % (seed, actor)
        cell = read(root, key)
        path = Path(cell['trace_path'])
        assert digest(path) == cell['trace_sha256']
        with np.load(path) as trace:
            # Avoid inflating the case-major observation tensor for every row.
            data = {k: trace[k] for k in ('length','spin_rate','goal','obs','completed')}
            rows = [motion(data, i) for i in range(64)]
        for orig, row in zip(cell['episodes'], rows):
            assert orig['length'] == row['steps'] and orig['sustained'] == row['sustained']
            assert abs(orig['about_spin_axis_turns']-row['signed_turns']) < 1e-5
        out[key] = [row['absolute_turns'] for row in rows]
print(json.dumps(out, indent=1))

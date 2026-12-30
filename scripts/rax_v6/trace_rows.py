"""Export only scalar telemetry from the private session traces."""
import csv
import sys
from pathlib import Path

import numpy as np

from archive import read, digest

writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['session','attempt','step','goal','spin_rad_s','distance_m'])
for j in (1,2,3):
    root = Path(sys.argv[1])/f'session{j}'
    archive = read(Path('docs/reports/v7/rax'), f'development{j}')
    for row, meta in zip(archive['attempts'], read(root,'state')['results']):
        if not row.get('trace_sha256'):
            continue
        path = root/'native'/meta['episode_id']/'trace.npz'
        assert digest(path) == row['trace_sha256']
        with np.load(path) as trace:
            for n, (g,v,d) in enumerate(zip(trace['goal'], trace['spin_rate'], trace['goal_dist']),1):
                writer.writerow([j,row['attempt'],n,int(g[0]),float(v[0]),float(d[0])])

"""One disjoint case range per CPU process. Collect in seed order. Refuse reuse."""
from pathlib import Path
import shutil
import subprocess
import sys

from common import verify_source

verify_source()
root = Path(sys.argv[1])
root.mkdir(exist_ok=False)
jobs = []
for index in range(4):
    with (root/f'worker{index}.log').open('x') as log:
        jobs.append(subprocess.Popen([sys.executable, str(Path(__file__).with_name('paired.py')),
                                      str(root), str(index)], stdout=log, stderr=subprocess.STDOUT))
codes = [job.wait() for job in jobs]
if any(codes):
    raise RuntimeError(codes)
with (root/'fresh.jsonl').open('x') as stream:
    for part in sorted(root.glob('part*')):
        lines = (part/'fresh.jsonl').read_text().splitlines()
        assert len(lines) == len(list(part.glob('*.started'))) == 96
        for line in lines:
            print(line, file=stream)
        if (part/'cycle.json').exists() and not (root/'cycle.json').exists():
            shutil.copyfile(part/'cycle.json',root/'cycle.json')
        for video in part.glob('*.npz'):
            shutil.copyfile(video,root/video.name)

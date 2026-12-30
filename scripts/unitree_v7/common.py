"""Read-only checks and diagnostics for the pinned Unitree CPU scorer."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'docs/reports/v7/unitree'
SOURCE = Path('unitree').resolve()


def verify_source():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    assert sys.version_info[:2] == (3,12)
    assert (np.__version__, mujoco.__version__) == ('2.2.6', '3.15.0')
    for name, expected in protocol['sha256'].items():
        assert sha256((SOURCE/name).read_bytes()).hexdigest() == expected
    return protocol


def diagnostics(values, result):
    """Inspect evaluate() on return. Never change its model, inputs or labels."""
    passed, turns = result
    row = dict(seed=values['seed'], passed=bool(passed), turns=float(turns),
               warning=bool(values['d'].warning.number.any()))
    if 'hits' not in values:
        assert not passed
        return dict(row, retained=None, touched=None, tail_net=None, tail_absolute=None,
                    rotating=False, floor_s=None, signed=None)
    hits = values['hits']
    held = not len(hits)
    line = values['line']
    delta = (line[:-1].conj() * line[1:]).imag / (2*np.pi)
    assert abs(abs(delta.sum())-turns) < 1e-8
    assert passed == (bool(values['touched']) and held and turns >= 10)
    tail = delta[-400:] if held else None
    return dict(row, retained=held, touched=bool(values['touched']), signed=float(delta.sum()),
                floor_s=None if held else int(hits[0])/200,
                tail_net=float(tail.sum()) if held else None,
                tail_absolute=float(abs(tail).sum()) if held else None,
                rotating=held and bool(abs(tail.sum()) >= .25))


def on_return(fn, callback):
    # Only the selected Python frame receives a return hook. No line tracing.
    def trace(frame, event, arg):
        if event == 'call' and fn(frame):
            frame.f_trace_lines = False
            return observe

    def observe(frame, event, arg):
        if event == 'return' and arg is not None:
            callback(frame.f_locals, arg)
        return observe
    sys.settrace(trace)


if __name__ == '__main__':
    print(verify_source())

"""Activate only for the published CLI. Save additional measurements on return."""
import json
import os
from pathlib import Path

if 'V7_BASELINE' in os.environ:
    from common import SOURCE, diagnostics, on_return, verify_source
    verify_source()
    stream = Path(os.environ['V7_BASELINE']).open('x')

    def record(values, result):
        print(json.dumps(diagnostics(values,result), allow_nan=False), file=stream, flush=True)

    on_return(lambda f: f.f_code.co_name == 'evaluate' and
              Path(f.f_code.co_filename).resolve() == SOURCE/'eval.py', record)

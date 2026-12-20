"""Regenerates tests/data/reference_bridge.json from the
current code. To be run ONLY on the reference code
(before the changes): python -m murlen.tests.reference
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from test_bridge import _reference_history, DATA  # noqa: E402

if __name__ == '__main__':
    with open(os.path.join(DATA, 'reference_bridge.json'), 'w') as f:
        json.dump({'block_size0': _reference_history(0)}, f, indent=1)
    print('written')

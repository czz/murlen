"""Scaling: was it size/time or is it a structural limit?

probe_address_pressure (d=384, 500 steps): on the
first occurrences per window, addressed recall
stays AT CHANCE in every ablation — the task is
solved only by in-window induction. Here the
task is IDENTICAL (N=8, a flow of only
query->answer pairs) but:

- A: d=384, steps 2000  — the TIME axis
- B: d=768, steps 1000  — the SIZE axis (+time)

If the addressed channel arises (intact << chance on
'first', emptied worse) in either one -> it was
scale: a bigger or more experienced mind. If flat
in both -> structural limit of the scratchpad
declared at equal hardware.

python murlen/tests/probe_address_scaling.py [cuda|cpu]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
import torch  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import K, train  # noqa: E402
from probe_address_pressure import (  # noqa: E402
    make_data, windows, reader, JUN, NVAL)

COND = [
    ('A d=384  steps=2000', dict(d=384), 2000),
    ('B d=768  steps=1000', dict(d=768), 1000),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    for name, kw, steps in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, 8)
        t0 = make_data(8, 9, 8)
        all_syms = [list(range(0, JUN + NVAL + 2))]
        vocab, n = vocab_from_sequences(t0 + test + all_syms)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K, **kw)
        train_data = make_data(steps * 8, 1, 8)
        hist, head = train(
            core, windows(train_data, vocab, dev), vocab, dev,
            steps=steps, batch=8)
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        reader(core, head, test, vocab, dev)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

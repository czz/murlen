"""The true structural saturation, on the right task.

probe_saturation (recalls) and probe_development (d96 vs
d384) found no plateau: the tasks were too
easy — the bodies equalized over time. Now we
have the task: addressed recall at N=8 at high
pressure, where d=384 reads by content after ~2000
steps (probe_address_scaling: first 0.41 vs 3.82/6.81).

Question: does a small body SATURATE where the large one
reads? Sweep d in {96, 192}, same task and steps.
If first stays at chance while d384 read -> true
structural plateau -> unlocks stall-vigilance on
a load where the signal exists.

Known reference: d=384 -> first intact 0.41.

python murlen/tests/probe_true_saturation.py [cuda|cpu]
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
    ('d=96',  dict(d=96,  nhead=4, enc_layers=4, m=16)),
    ('d=192', dict(d=192, nhead=4, enc_layers=4, m=16)),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = 2000
    for name, kw in COND:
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

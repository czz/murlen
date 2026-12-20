"""Scaling of the addressed reader: N=32 at 2000 steps.

probe_address_scaling: at N=8 and 2000 steps the channel
arises (first 0.41 vs 3.82/6.81). probe_transfer:
at N=32 without training on those facts the query
embeddings do not exist — transfer is not measurable.
Clean question: trained directly at N=32, does the
addressed channel form or saturate? If it forms ->
general engine (the competence holds over N facts);
if flat -> first measured capacity limit.

python murlen/tests/probe_scaling_n32.py [cuda|cpu]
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

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = 2000
    print('=== N=32 d=384 steps=%d ===' % steps, flush=True)
    test = make_data(64, 2, 32)
    t0 = make_data(8, 9, 32)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(t0 + test + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K)
    train_data = make_data(steps * 8, 1, 32)
    hist, head = train(
        core, windows(train_data, vocab, dev), vocab, dev,
        steps=steps, batch=8)
    print('train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    reader(core, head, test, vocab, dev)

"""Symbol-pair keys: does the reader at N=32 turn on?

The diagnosis of the N=32 wall (probe_density_n32 +
check_coverage + check_signatures):
1. writing: the fence starves under uniform novelty — only
   2-5 facts out of 32 leave a trace;
2. geometry: the h signatures of the facts are too weak to
   address (4.9% vs chance 3.1%);
3. reading: the channel never turns on (emptied == intact).

`pair=True` mode of the scratchpad: position p leaves a
trace if its symbol pair (s_{p-1}, s_p) is not already
covered — the key is the discrete, stable and unique
binding, not the h signature. Expected: ~64 traces/episode
(32 marks + 32 first-queries per fact), within MEM_CAP,
full coverage — and the reader has a findable target
to train on.

Task identical to probe_address_pressure / probe_scaling_n32:
N=32, L=1024 (4 windows), same reader ablations.
The known wall: 'first' ~3.0 == chance.

python murlen/tests/probe_pair.py [cuda|cpu] [steps]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences, PredictionHead  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from probe_address_pressure import (  # noqa: E402
    make_data, windows, reader, JUN, NVAL)

NFACTS = 32

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    anchor = len(sys.argv) > 3 and sys.argv[3] == 'anchor'
    test = make_data(64, 2, NFACTS)
    t0 = make_data(8, 9, NFACTS)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(t0 + test + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K, pair=True,
                            anchor=anchor)
    core.to(dev)
    head = PredictionHead(
        max(vocab.values()) + 1,
        core.enc.tok.embedding_dim).to(dev)
    # sanity: coverage of pair writing over a whole
    # episode — expected ~65 traces (32 marks +
    # 32 first-queries + boundary)
    W1 = windows(make_data(1, 7, NFACTS), vocab, dev)
    z, mem = None, None
    with torch.no_grad():
        for ids, pad in W1:
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            mem = core.annotate(
                h, symbol_surprise(head(h), Y),
                pad[:, :-1])
    print('coverage: traces after one episode = %s'
          % [m.size(0) for m in mem], flush=True)
    train_data = make_data(steps * 8, 1, NFACTS)
    hist, head = train(
        core, windows(train_data, vocab, dev), vocab, dev,
        steps=steps, batch=8)
    print('train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    reader(core, head, test, vocab, dev)

"""Micro-check: do the traces written in window 0
survive the following windows?

MEM_CAP=256: the scratchpad holds the last 256 traces.
On long episodes (16 windows) the mark traces written
at the start risk eviction -> late queries could not
read them no matter how the channel performs. Measures
how many window-0 traces remain.

python murlen/tests/check_scratchpad_capacity.py [cuda|cpu]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, PredictionHead, symbol_surprise)
from probe_density_n32 import (  # noqa: E402
    NFACTS, make_data, windows)

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    seqs = make_data(4, 7, NFACTS, 60)
    all_syms = [list(range(0, 2000))]
    vocab, n = vocab_from_sequences(
        seqs[:2].tolist() + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K).to(dev)
    head = PredictionHead(
        max(vocab.values()) + 1,
        core.enc.tok.embedding_dim).to(dev)
    W = windows(seqs, vocab, dev)
    z, mem = None, None
    m0 = None
    with torch.no_grad():
        for wi, (ids, pad) in enumerate(W):
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            mem = core.annotate(
                h, symbol_surprise(head(h), Y),
                pad[:, :-1])
            if wi == 0:
                m0 = [m.clone() for m in mem]
            alive = 0
            if m0 is not None:
                for b in range(len(mem)):
                    for r in m0[b]:
                        if torch.isclose(
                                mem[b], r).all(1).any():
                            alive += 1
            print('window %2d: traces=%s  '
                  'window-0 alive: %d' % (
                      wi,
                      [m.shape[0] for m in mem],
                      alive), flush=True)

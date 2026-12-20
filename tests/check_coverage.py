"""Write coverage: how many facts leave a trace?

The fence picks the surprise outliers INSIDE the
window (relative threshold). If the window is
uniformly novel the threshold rises and few facts
enter the scratchpad: for the others there is
nothing to read — the reader probe cannot light
up no matter how the channel performs.

Here: for each fact, count whether one of its
positions (mark/ans or one of its query/jun) was
written as a trace, window by window.

python murlen/tests/check_coverage.py [cuda|cpu]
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
from probe_address_pressure import WIN  # noqa: E402


def fact_of(g, nfacts):
    """global position g -> fact it belongs to."""
    nm = 2 * nfacts
    if g < nm:
        return g // 2
    return ((g - nm) // 2) % nfacts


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
    covered = [set() for _ in range(seqs.shape[0])]
    with torch.no_grad():
        for wi, (ids, pad) in enumerate(W):
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            lo = head(h)
            s = symbol_surprise(lo, Y)
            sel = core.scratchpad.select_values(s,
                                                pad[:, :-1])
            mem = core.annotate(h, s, pad[:, :-1])
            newly = [0] * seqs.shape[0]
            for b in range(seqs.shape[0]):
                for p in sel[b].nonzero(
                        ).flatten().tolist():
                    f = fact_of(wi * WIN + p, NFACTS)
                    if f not in covered[b]:
                        covered[b].add(f)
                        newly[b] += 1
            print('window %2d: traces written=%s  '
                  'new facts covered=%s  '
                  'coverage=%s/32' % (
                      wi,
                      [int(sel[b].sum()) for b in
                       range(seqs.shape[0])],
                      newly,
                      [len(c) for c in covered]),
                  flush=True)

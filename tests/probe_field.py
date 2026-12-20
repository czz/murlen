"""The congenital visual field: is there an edge error that
memory does not compensate for?

Phase 0 question (before any ctx growth mechanism): when a
sequence exceeds the ctx field and the context is truncated,
the first positions of the following window lose the local
context. Are z and scratchpad — which pass through anyway —
enough to compensate? If yes, widening the field is useless;
if a persistent gap remains, the signal exists from which
growth could emerge.

Task: the argument is a single symbol at the start of the
sequence (window 0); the words that follow depend on it.
With ctx=FIELD and L=4*FIELD there are 3 edges: in every
window after the first the necessary context is out of
field. Train carrying z and scratchpad across the windows
(gradient through the edge, as in life), then measure the
surprise per position in windows 1..3 with the state
carried, halved (z only / scratchpad only) or zeroed.

Prints the mean curve per position and the verdict: the gap
between the first positions (edge) and the last (interior)
under full state. python murlen/tests/probe_field.py [cuda|cpu]"""
import copy
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize,  # noqa: E402
                           PredictionHead, PAD_ID)
from universes_beyond_window import (  # noqa: E402
    make_data, train, symbol_surprise, _ce)

FIELD, STEPS, K, BATCH = 256, 150, 3, 1
L = 4 * FIELD                       # 3 field edges
BIN = 32                            # positions per tick


def windows(seqs, vocab, dev):
    """Each sequence -> windows of FIELD symbols."""
    out = []
    for a in range(0, L, FIELD):
        ids, pad = tensorize([s[a:a + FIELD] for s in seqs],
                             vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def ce_pos(lo, Y):
    """(B,N) loss per position."""
    return nn.functional.cross_entropy(
        lo.flatten(0, 1), Y.flatten(), reduction='none',
        ignore_index=PAD_ID).view(Y.shape)


@torch.no_grad()
def measure(core, head, W, dev):
    """Surprise curve per position, averaged over the windows
    beyond the first edge, for 4 carried-state conditions."""
    core.eval()
    X = [w[0][:, :-1] for w in W]
    Y = [w[0][:, 1:] for w in W]
    P = [w[1][:, :-1] for w in W]
    N = Y[0].size(1)              # width from the data: the
                                  # probe holds for any field
    conds = [('carried', True, True),
             ('no scratchpad', True, False),
             ('no z', False, True),
             ('amnesia', False, False)]
    curve = {n: torch.zeros(N) for n, _, _ in conds}
    base = torch.zeros(N)
    z, mem, nedge = None, None, 0
    for k, (x, y, p) in enumerate(zip(X, Y, P)):
        if k == 0:
            z, h = core(x, p, causal=True)
            base += ce_pos(head(h), y).mean(0).cpu()
            mem = core.annotate(
                h, symbol_surprise(head(h), y), p)
            continue
        nedge += 1
        for name, uz, um in conds:
            _, h = core(x, p, causal=True,
                        z0=z if uz else None,
                        mem0=mem if um else None)
            curve[name] += ce_pos(head(h), y).mean(0).cpu()
        z, h = core(x, p, causal=True, z0=z, mem0=mem)
        mem = core.annotate(
            h, symbol_surprise(head(h), y), p)
    for n in curve:
        curve[n] /= nedge
    base /= 1

    print('mean surprise per position '
          '(windows beyond the edge):')
    print('%-10s' % 'pos' + ''.join('%-14s' % n
                                    for n, _, _ in conds))
    for a in range(0, N, BIN):
        t = '%d-%d' % (a + 1, min(a + BIN, N))
        r = ['%-14.3f' % curve[n][a:a + BIN].mean()
             for n, _, _ in conds]
        print('%-10s' % t + ''.join(r))
    print('window 0 (no edge): %.3f' % base.mean())

    edge = BIN
    interior = slice(max(N // 2, N - 4 * BIN), N)
    print()
    print('%-14s %8s %8s %8s' % ('condition', 'edge',
                                 'interior', 'gap'))
    for name, _, _ in conds:
        b = curve[name][:edge].mean().item()
        i = curve[name][interior].mean().item()
        print('%-14s %8.3f %8.3f %8.3f' % (name, b, i, b - i))
    p = curve['carried'][:edge].mean().item()
    a = curve['amnesia'][:edge].mean().item()
    print()
    print('state compensation at the edge: %.3f '
          '(amnesia %.3f - carried %.3f)' % (a - p, a, p))
    print('residual gap under full state: %.3f — if ~0 '
          'memory suffices, the field must not be widened; '
          'if >0 and persistent the growth signal exists'
          % (p - curve['carried'][interior].mean().item()))


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    train_data = make_data(STEPS * BATCH, 1, L=L)
    test = make_data(16, 2, L=L)
    vocab, n = vocab_from_sequences(train_data + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K, d=192, ctx=FIELD,
                         enc_layers=4, m=16, nhead=4)
    hist, head = train(core, windows(train_data, vocab, dev),
                       vocab, dev, steps=STEPS)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    measure(core, head, windows(test, vocab, dev), dev)

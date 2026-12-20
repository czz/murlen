"""The development phase: does the signal exist?

Two measures.

E1 — juvenile growth on the K axis (the only axis where the
mechanism exists): a mind born with K=1 with vigilance on
(threshold derived from the median of its own warmup loss,
not chosen) against one born K=3. The question: does growing
during development reach the big birth? When does grow()
fire? With what curve?

E2 — structural saturation (d axis, where the mechanism does
not exist): d=96 vs d=384 on the same task, in convergence
chunks — the residual gap at the plateau is what structural
growth would be worth; if the gap closes, the small birth is
just slower and growth is not needed.

python murlen/tests/probe_development.py [cuda|cpu]"""
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           learn_prediction)
from compare_init import make_data  # noqa: E402

STEPS, WARM, BLOCK = 300, 40, 20


def config(K, d=192):
    return dict(K=K, d=d, ctx=256, enc_layers=4, m=16,
                nhead=4, block_size=64)


def in_chunks(core, head, seqs, vocab, dev, steps, **kw):
    """Train in blocks of BLOCK steps and record the curve:
    [(steps_done, recent_loss, K)]."""
    curve, hist = [], []
    done = 0
    while done < steps:
        h, head = learn_prediction(
            core, seqs, vocab, steps=BLOCK, device=dev,
            batch=1, head=head, **kw)
        hist += h
        done += BLOCK
        curve.append((done, sum(h[-BLOCK:]) / BLOCK,
                      core.K))
    return curve, hist, head


def e1(seqs, vocab, n, dev):
    print('=== E1: juvenile growth on K ===')
    torch.manual_seed(0)
    small = MultiUniverse(n, **config(K=1))
    h0, head = learn_prediction(
        small, seqs, vocab, steps=WARM, device=dev,
        batch=1)
    vig = statistics.median(h0[-WARM // 2:])
    print('threshold derived from the warmup: %.3f (median '
          'of last %d steps)' % (vig, WARM // 2))
    curve_p, hist_p, head = in_chunks(
        small, head, seqs, vocab, dev, STEPS,
        vigilance=vig, patience=20)
    torch.manual_seed(0)
    big = MultiUniverse(n, **config(K=3))
    curve_g, hist_g, _ = in_chunks(
        big, None, seqs, vocab, dev, STEPS)
    print('%-8s %-22s %s' % ('steps', 'born K=1 (K)', 'born K=3'))
    for (p, l1, k1), (_, l3, _) in zip(curve_p, curve_g):
        print('%-8d %-22s %s' % (
            p + WARM, '%.3f (%d)' % (l1, k1),
            '%.3f' % l3))
    print('outcomes: small K %d -> %d; final loss %.3f vs '
          '%.3f' % (1, small.K, hist_p[-1], hist_g[-1]))


def e2(seqs, vocab, n, dev):
    print('=== E2: structural saturation on d ===')
    res = {}
    for d in (96, 384):
        torch.manual_seed(0)
        core = MultiUniverse(n, **config(K=2, d=d))
        curve, hist, _ = in_chunks(
            core, None, seqs, vocab, dev, STEPS)
        res[d] = curve
        print('d=%-4d' % d + '  '.join(
            '%.2f' % l for _, l, _ in curve))
    g96 = res[96][-1][1]
    g384 = res[384][-1][1]
    print('gap at the plateau (d96 - d384): %.3f — '
          'if it stays open it is the signal for structural '
          'growth; if ~0 the small birth is enough'
          % (g96 - g384))


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    seqs = make_data(600, 1)
    vocab, n = vocab_from_sequences(seqs)
    e1(seqs, vocab, n, dev)
    e2(seqs, vocab, n, dev)

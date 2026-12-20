"""Significance of the organs on real text:
PER-SEQUENCE delta (paired), not aggregated mean —
if the scratchpad really helps on the 'sur' slice,
the delta no_z - forgotten must be negative
consistently across individual sequences, not only
in aggregate. Reports mean, standard error and
how many sequences agree — the falsifier asks
to see the signal, not the mean of noise.
python murlen/tests/universes_book_stats.py [cuda|cpu]"""
import math
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (  # noqa: E402
    vocab_from_sequences, PredictionHead, PAD_ID)
from universes_key import windows  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, symbol_surprise)
import universes_book_windows as U  # noqa: E402


@torch.no_grad()
def per_seq(core, head, W, dev):
    """For each sequence: per-position CE in W2 for
    4 conditions; rec/sur/real masks."""
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    B, T = Y2.shape
    real = ~p2[:, 1:]

    _, h1 = core(X1, p1[:, :-1], causal=True)
    lo1 = head(h1)
    V = lo1.size(-1)
    seen = torch.zeros(B, V, device=dev)
    seen.scatter_add_(1, ids1,
                      torch.ones_like(ids1, dtype=torch.float))
    s1 = symbol_surprise(lo1, Y1)
    fin = torch.isfinite(s1)
    ss = torch.where(fin, s1, s1.new_zeros(()))
    q1 = ss.quantile(.25, 1, keepdim=True)
    q3 = ss.quantile(.75, 1, keepdim=True)
    sm = fin & (s1 > q3 + 1.5 * (q3 - q1)) & ~p1[:, :-1]
    sm[:, 0] = ~p1[:, 0]
    surprises = torch.zeros(B, V, device=dev)
    surprises.scatter_add_(1, X1, sm.float())
    sur = surprises.gather(1, Y2) > 0
    rec = seen.gather(1, Y2) > 0

    mem1 = core.annotate(h1, s1, p1[:, :-1])
    z1, _ = core(X1, p1[:, :-1], causal=True)

    def ce_with(z0, mem0, lam_comm=None, lam_mem=None):
        oc, om = core.comm.lam.item(), core.scratchpad.lam.item()
        if lam_comm is not None:
            core.comm.lam.fill_(lam_comm)
        if lam_mem is not None:
            core.scratchpad.lam.fill_(lam_mem)
        _, h2 = core(X2, p2[:, :-1], causal=True, z0=z0,
                     mem0=mem0)
        ce = nn.functional.cross_entropy(
            head(h2).flatten(0, 1), Y2.flatten(),
            reduction='none', ignore_index=PAD_ID).view(B, T)
        core.comm.lam.fill_(oc)
        core.scratchpad.lam.fill_(om)
        return ce

    out = {
        'carried': ce_with(z1, mem1),
        'forgotten': ce_with(None, None),
        'no_z': ce_with(None, mem1),
        'no_comm': ce_with(z1, mem1, lam_comm=0.),
        'no_mem': ce_with(z1, mem1, lam_mem=0.),
    }
    return out, {'rec': rec & real, 'sur': sur & real,
                 'tot': real}


def stat(deltas):
    n = len(deltas)
    if n < 2:
        return float('nan'), float('nan'), 0
    m = sum(deltas) / n
    sd = math.sqrt(sum((d - m) ** 2 for d in deltas) / (n - 1))
    neg = sum(1 for d in deltas if d < 0)
    return m, sd / math.sqrt(n), neg


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    r = random.Random(1)
    texts = U.books()
    train_t, test_t = {}, {}
    for lg, lst in texts.items():
        nt = max(1, len(lst) // 10)
        test_t[lg], train_t[lg] = lst[:nt], lst[nt:]
    trainset = [s for _, s in U.pairs(train_t, r, per_text=64)]
    test = U.pairs(test_t, r, per_text=4)
    per_language = {lg: [s for l2, s in test if l2 == lg]
                    for lg in U.BOOKS}
    vocab, n = vocab_from_sequences(trainset +
                                    [s for _, s in test])
    core = MultiUniverse(n, K=K)
    ck = torch.load(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), 'data',
        'universes_book_windows.pt'),
        map_location=dev, weights_only=False)
    core.load_state_dict(ck['core'])
    core.to(dev).eval()
    head = PredictionHead(n, core.enc.tok.embedding_dim)
    head.load_state_dict(ck['head'])
    head.to(dev).eval()
    print('scratchpad lam %.4f comm %.4f' %
          (core.scratchpad.lam.item(), core.comm.lam.item()))

    BLOCK = 8
    for lg in U.BOOKS:
        seqs = per_language[lg]
        # per-sequence delta: condition - reference
        D = {(c, f): [] for c in
             ('carried', 'no_z', 'no_mem', 'no_comm')
             for f in ('sur', 'rec', 'tot')}
        for a in range(0, len(seqs), BLOCK):
            W = windows(seqs[a:a + BLOCK], vocab, dev)
            ces, masks = per_seq(core, head, W, dev)
            base = ces['forgotten']
            for b in range(len(seqs[a:a + BLOCK])):
                for f, mk in masks.items():
                    mb = mk[b]
                    if not mb.any():
                        continue
                    for c in ('carried', 'no_z', 'no_mem',
                              'no_comm'):
                        D[(c, f)].append(
                            (ces[c][b][mb] - base[b][mb])
                            .mean().item())
        print('=== %s (%d sequences) — delta vs '
              'forgotten ===' % (lg, len(seqs)))
        for f in ('sur', 'rec', 'tot'):
            for c in ('carried', 'no_z', 'no_mem',
                      'no_comm'):
                m, se, neg = stat(D[(c, f)])
                nn_ = len(D[(c, f)])
                print('  %-8s on %-3s  %+7.4f +- %.4f  '
                      '(%d/%d better)' %
                      (c, f, m, se, neg, nn_))

"""Specialization probe: do the universes have ROLES?
It is not enough that muting one costs something: it must
cost on DIFFERENT PARTS of the task. In the dialogue the
structure is two-sided (mode A/mode B, counter A/counter B):
if a universe holds one side, muting it must hurt
only on the junctions/positions of that side — uniform
damage = redundancy, selective damage = role.
Measurement: for each universe k, window 2 loss
muting only it, broken down by target symbol
(junctions by value of a/b, counters A, counters B).
python murlen/tests/universes_roles.py [ckpt] [cuda|cpu]"""
import copy
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import PredictionHead  # noqa: E402
import universes_dialogue as ud  # noqa: E402
from universes_key import windows  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    symbol_surprise, K)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    'data')


@torch.no_grad()
def losses_per_target(core, head, W, dev, vocab):
    """Window 2 loss broken down by target class:
    junctions split by the mode they require,
    counter A, counter B, rest."""
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    # the two modes of each sequence: they are the first symbols
    inv = {v: s for s, v in vocab.items()}
    raw2 = ids2.clone()
    out = {}

    def measure(m):
        z1, h1 = m(X1, p1[:, :-1], causal=True)
        mem1 = m.annotate(h1, symbol_surprise(head(h1), Y1),
                          p1[:, :-1])
        _, h2 = m(X2, p2[:, :-1], causal=True, z0=z1,
                  mem0=mem1)
        lo = head(h2)
        ce = nn.functional.cross_entropy(
            lo.flatten(0, 1), Y2.flatten(),
            reduction='none').view_as(Y2)
        return ce

    # target classes: each junction code present
    # (selectivity per answer), counters A and B —
    # a muted universe that hurts only on some classes = role
    def classes():
        y = Y2.cpu()
        cls = {}
        present = sorted(
            c for c in range(ud.NMOD * ud.NMOD)
            if ud.JUN + c in vocab)
        for c in present:
            cls['g%d' % c] = [y == vocab[ud.JUN + c]]
        cls['jun'] = [torch.isin(y, torch.tensor(
            [vocab[ud.JUN + c] for c in present]))]
        cls['cntA'] = [torch.isin(
            y, torch.tensor([vocab[ud.CNTA + t]
                             for t in range(8)
                             if ud.CNTA + t in vocab]))]
        cls['cntB'] = [torch.isin(
            y, torch.tensor([vocab[ud.CNTB + t]
                             for t in range(8)
                             if ud.CNTB + t in vocab]))]
        return {k: torch.cat(v, 0).to(dev) for k, v in
                cls.items()}

    ce0 = measure(core)
    cls = classes()
    d = core.zinj.out_features
    for k in [-1] + list(range(core.K)):
        if k >= 0:
            m = copy.deepcopy(core).to(dev)
            with torch.no_grad():
                m.zinj.weight[:, k * d:(k + 1) * d].zero_()
            ce = measure(m)
            del m
        else:
            ce = ce0
        name = 'normal' if k < 0 else 'universe %d muted' % k
        row = {c: float(ce[s].mean()) for c, s in
               cls.items()}
        out[name] = row
    return out


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(DATA, 'universes_dialogue_1f.pt')
    dev = sys.argv[2] if len(sys.argv) > 2 else 'cuda'
    ck = torch.load(ckpt, map_location=dev,
                    weights_only=False)
    vocab = ck['vocab']
    core = MultiUniverse(max(vocab.values()) + 1, K=K)
    core.load_state_dict(ck['core'])
    head = PredictionHead(max(vocab.values()) + 1,
                          core.enc.tok.embedding_dim)
    head.load_state_dict(ck['head'])
    single_fact = ud.MB not in vocab    # single-fact ckpt
    test = ud.dialogue_data(64, 2, single_fact=single_fact)
    r = losses_per_target(core, head,
                          windows(test, vocab, dev),
                          dev, vocab)
    for name, row in r.items():
        print('%-16s' % name, '  '.join(
            '%s %.3f' % (c, v) for c, v in row.items()))

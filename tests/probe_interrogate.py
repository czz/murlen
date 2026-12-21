"""Does re-interrogation defeat position-keyed memorisation?

probe_replay measured the defect: verbatim replay is learned by
heart in the weights — the same episode always in the same
positions, so position names the content and the network does
not need the content itself. Gateway.sleep(replay='interrogate')
is the implemented answer: every episode re-proposed from each
of its entry points. Here the mechanism is measured directly,
at CPU scale, same compute budget for both arms:

V) verbatim: training material is the episodes as lived.
I) interrogate: training material is the episodes' suffixes
   (what sleep returns with replay='interrogate').

Then both models are interrogated: each episode is fed from
entry points 0, 1, 4, 8, 12, 16, 20 and the continuation loss
is measured teacher-forced. If the premise holds, V predicts
well only from entry 0 (the positions it memorised) while I
predicts from every entry — the content carries the answer,
not the position. A control arm trained on unrelated noise
must stay at chance everywhere: it verifies the episodes are
not predictable without having seen them.

   python murlen/tests/probe_interrogate.py [cpu|cuda] [steps]
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           learn_prediction, tensorize,
                           PredictionHead)  # noqa: E402

L, EP, NV = 24, 8, 64
ENTRIES = (0, 1, 4, 8, 12, 16, 20)
STEPS = 400


def episodes():
    g = torch.Generator().manual_seed(7)
    return [torch.randint(2, NV, (L,), generator=g).tolist()
            for _ in range(EP)]


def suffixes(eps):
    return [ep[i:] for ep in eps for i in range(len(ep) - 1)]


def noise(vocab):
    """Unrelated sequences over the SAME symbols — chance must
    be chance with the vocabulary shared, not by ignorance of
    the alphabet."""
    g = torch.Generator().manual_seed(99)
    syms = sorted(vocab)
    idx = torch.randint(0, len(syms), (EP, L), generator=g)
    return [[syms[i] for i in row] for row in idx.tolist()]


@torch.no_grad()
def interrogate(core, head, eps, vocab, dev):
    """Mean continuation loss per entry point over the episodes:
    feed ep[i:] teacher-forced, measure the prediction of what
    follows. -> {entry: loss}."""
    core.eval()
    out = {}
    for i in ENTRIES:
        tot, cnt = 0., 0
        for ep in eps:
            s = ep[i:]
            ids, pad = tensorize([s], vocab, len(s))
            ids, pad = ids.to(dev), pad.to(dev)
            X, Y = ids[:, :-1], ids[:, 1:]
            _, h = core(X, pad[:, :-1], causal=True)
            logits = head(h)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                Y.reshape(-1), reduction='none')
            tot += float(loss.sum())
            cnt += loss.numel()
        out[i] = tot / cnt
    core.train()
    return out


def arm(material, vocab, n, dev, steps, seed=0):
    torch.manual_seed(seed)
    core = MultiUniverse(n, K=1, d=64, ctx=64, enc_layers=2,
                         nhead=4).to(dev)
    hist, head = learn_prediction(
        core, material, vocab, steps=steps, batch=8,
        warmup=0, device=dev)
    return core, head, hist


def show(label, res, chance):
    print('%-11s %s' % (label, '  '.join(
        '%d:%.2f' % (i, res[i]) for i in ENTRIES)))
    deep = [res[i] for i in ENTRIES[1:]]
    print('%-11s entry-0 %.2f, deep mean %.2f (chance %.2f)' % (
        '', res[0], sum(deep) / len(deep), chance))


def main(dev, steps):
    eps = episodes()
    vocab, n = vocab_from_sequences(eps)
    chance = math.log(n)

    print('=== V) verbatim replay material ===', flush=True)
    cv, hv, histv = arm(eps, vocab, n, dev, steps)
    print('train loss %.3f -> %.3f' % (histv[0], histv[-1]))
    rv = interrogate(cv, hv, eps, vocab, dev)
    show('verbatim', rv, chance)

    print('=== I) interrogated replay material ===', flush=True)
    ci, hi, histi = arm(suffixes(eps), vocab, n, dev, steps)
    print('train loss %.3f -> %.3f' % (histi[0], histi[-1]))
    ri = interrogate(ci, hi, eps, vocab, dev)
    show('interrogate', ri, chance)

    print('=== C) control: trained on unrelated noise ===',
          flush=True)
    cc, hc, _ = arm(noise(vocab), vocab, n, dev, steps)
    rc = interrogate(cc, hc, eps, vocab, dev)
    show('control', rc, chance)
    # self-verification: the control must sit near chance —
    # otherwise the episodes carry structure readable without
    # exposure and the comparison is vacuous
    deep_c = sum(rc[i] for i in ENTRIES[1:]) / (len(ENTRIES) - 1)
    assert deep_c > chance - 0.3, (
        'control below chance: episodes self-predictable, '
        'the measurement is vacuous')

    print('=== verdict ===')
    deep_v = sum(rv[i] for i in ENTRIES[1:]) / (len(ENTRIES) - 1)
    deep_i = sum(ri[i] for i in ENTRIES[1:]) / (len(ENTRIES) - 1)
    print('deep entries: verbatim %.2f, interrogate %.2f, '
          'control %.2f (chance %.2f)' % (
              deep_v, deep_i, deep_c, chance))
    print('entry-0:      verbatim %.2f, interrogate %.2f' % (
        rv[0], ri[0]))
    if deep_i < deep_v:
        print('interrogation generalises across entry points: '
              'content carries the answer where position '
              'memorisation cannot follow')
    if rv[0] < ri[0]:
        print('and the price shows: verbatim wins at entry-0 — '
              'position-keyed memorisation is exactly what it '
              'is good at, and exactly the defect measured in '
              'probe_replay')


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    st = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    main(dev, st)

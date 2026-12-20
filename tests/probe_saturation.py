"""Does true saturation exist?

probe_vigilance measured: the absolute threshold is blind
to saturation, but the stall signal (slope) is separable.
The premise is missing: a load where the mind REALLY
stops — not "learns slowly" (E2 closed at 840 steps),
but "cannot make it".

Method: the scale.py task scaled on difficulty
(DIST, the distance of the facts — beyond the window the
carrying is up to z+scratchpad). At each level two bodies,
long training with intermediate evaluations:

- if the small one stalls at high ce_rec while the big one
  keeps descending -> true saturation at that level:
  the load to test the stall-vigilance
- if both descend -> the body is enough, raise the level
- if both stall the same -> the limit belongs to the task/
  the method, not to the body

python murlen/tests/probe_saturation.py [cuda|cpu]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import scale as SC  # noqa: E402
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           PredictionHead)

STEPS, EVERY = 400, 50
LEVELS = [200, 600, 900]   # DIST < L-2: beyond the
                           # sequence there are no recalls
BODIES = {
    'small': dict(d=96, enc_layers=4, m=16, nhead=4, K=1),
    'big': dict(d=384, enc_layers=8, m=32, nhead=8, K=8),
}


def run(body, level, dev):
    """One body on one level: ce_rec every EVERY steps."""
    SC.DIST = level
    seqs, _ = SC.make_data(SC.N_TRAIN, 0)
    ev, ev_rec = SC.make_data(SC.N_EVAL, 999)
    vocab, nv = vocab_from_sequences(seqs + ev)
    torch.manual_seed(0)
    cfg = dict(SC.DEF, **BODIES[body])
    core = MultiUniverse(
        nv, K=cfg['K'], T=cfg['T'], init='projected',
        enc_layers=cfg['enc_layers'], d=cfg['d'], m=cfg['m'],
        nhead=cfg['nhead'], ctx=cfg['ctx'],
        block_size=cfg['block_size'], jitter=cfg['jitter']).to(dev)
    W = SC.windows(seqs, vocab, cfg['ctx'])
    head = PredictionHead(nv, cfg['d']).to(dev)
    opt = torch.optim.AdamW(
        list(core.parameters()) + list(head.parameters()),
        lr=cfg['lr'])
    curve = []
    for i in range(STEPS):
        sel = torch.randperm(SC.N_TRAIN)[:SC.BATCH]
        SC.step(core, head, opt, W, sel, cfg['clip'])
        if (i + 1) % EVERY == 0:
            _, rec = SC.evaluate(core, head, ev, ev_rec,
                                 vocab, cfg['ctx'])
            curve.append(rec)
            print('  %-7s dist=%-4d step %-4d ce_rec %.3f'
                  % (body, level, i + 1, rec), flush=True)
    del core, head, opt, W
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return curve


def main(dev):
    SC.DEV = dev
    for lev in LEVELS:
        print('=== distance %d ===' % lev, flush=True)
        res = {c: run(c, lev, dev) for c in BODIES}
        for c, cv in res.items():
            print('%-8s %s' % (c, '  '.join(
                '%.2f' % x for x in cv)), flush=True)
        # stall: the growth of the curve in the last quarter
        sma, big = res['small'], res['big']
        desc_b = big[-2] - big[-1] > 0.05
        still_s = sma[-2] - sma[-1] <= 0.05
        if still_s and desc_b and sma[-1] - big[-1] > 0.5:
            print('-> SATURATION: the small one stops at %.2f '
                  'while the big one descends (%.2f)' % (
                      sma[-1], big[-1]), flush=True)
        elif not still_s and not desc_b:
            print('-> both still descending: body and '
                  'level are not enough to saturate', flush=True)
        elif still_s and not desc_b:
            print('-> both still: limit of the task, '
                  'not of the body', flush=True)
        else:
            print('-> the small one descends more than the big: '
                  'strange regime, worth a look', flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    main(dev)

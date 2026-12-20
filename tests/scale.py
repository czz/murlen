"""scale — the innate capacities, measured.

d, layers, ctx, m, nhead, T, block_size, MEM_CAP have
been DECLARED, never measured. Here one axis at a
time scales on the same task — facts to be reused
at a distance on multi-mode data — and you watch
where the curve stops: the right size is the knee,
not the maximum.

Task: sequences with 3 latent topics (multi-mode,
for K and comm). Inside: FACTS (key -> recall after
DIST symbols) interleaved with topic filler. Recall
needs mem/z when the key has left the window; the
number of open facts stresses MEM_CAP. Measure: CE
at the recall positions (the carrying) and total CE.

Usage: python tests/scale.py [axis ...]
Default: all axes, 2 seeds.
"""
import os
import random
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen import model as _mod            # noqa: E402
from murlen.model import MultiUniverse      # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           tensorize,
                           PredictionHead, PAD_ID)

TOPICS, FACTS, DIST = 3, 200, 200
L, N_TRAIN, N_EVAL = 1024, 8, 4
STEPS, BATCH = 120, 1
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

DEF = dict(d=384, enc_layers=8, ctx=1024, m=32,
           nhead=8, T=4, block_size=64, MEM_CAP=256,
           jitter=0.1, K=2, lr=3e-4, clip=1.)
AXES = {
    'd': [96, 384, 768],
    'enc_layers': [4, 8, 12],
    'ctx': [256, 1024, 2048],
    'm': [8, 32, 96],
    'nhead': [2, 8, 16],
    'T': [2, 4, 8],
    'block_size': [32, 64, 256],
    'MEM_CAP': [64, 256, 1024],
    'jitter': [0., .1, .3],
    'K': [1, 2, 8],
    'lr': [1e-4, 3e-4, 1e-3],
    'clip': [.5, 1., 4.],
}


def make_data(n, seed):
    """Sequences of L symbols with 3 topics. In the
    middle: [key] + DIST-1 topic filler + [key] —
    the second sighting is the recall position
    (indices returned)."""
    r = random.Random(seed)
    out, recalls = [], []
    for _ in range(n):
        s, pos = [], []
        while len(s) < L - DIST - 2:
            topic = r.randrange(TOPICS)
            key = r.randrange(FACTS)
            s += [2 + topic, 10 + key]
            for _ in range(DIST - 1):
                s.append(50 + topic * 200 +
                         r.randrange(200))
            pos.append(len(s))
            s.append(10 + key)
        out.append(s[:L])
        recalls.append(pos)
    return out, recalls


def windows(seqs, vocab, ctx):
    L = len(seqs[0])
    out = []
    for a in range(0, L, ctx):
        ids, pad = tensorize(
            [s[a:a + ctx] for s in seqs], vocab, ctx)
        out.append((ids.to(DEV), pad.to(DEV)))
    return out


def _surprise(lo, Y):
    B, N = Y.shape
    s = torch.full((B, 1), float('inf'),
                   device=lo.device)
    ce = nn.functional.cross_entropy(
        lo[:, :-1].flatten(0, 1), Y[:, :-1].flatten(),
        reduction='none', ignore_index=PAD_ID
        ).view(B, -1)
    return torch.cat([s, ce], 1)


def step(core, head, opt, W, sel, clip):
    """Windows in sequence: z and scratchpad
    cross the edges."""
    z, mem, loss = None, None, 0.
    for ids, pad in W:
        X, Y = ids[sel, :-1], ids[sel, 1:]
        z, h = core(X, pad[sel, :-1], causal=True,
                    z0=z, mem0=mem)
        lo = head(h)
        loss = loss + nn.functional.cross_entropy(
            lo.flatten(0, 1), Y.flatten(),
            ignore_index=PAD_ID)
        mem = core.annotate(h, _surprise(lo, Y),
                            pad[sel, :-1])
    opt.zero_grad()
    loss.backward()
    ng = nn.utils.clip_grad_norm_(
        list(core.parameters()) +
        list(head.parameters()), clip)
    if torch.isfinite(ng):
        opt.step()
    else:
        opt.zero_grad()
    return loss.item()


def evaluate(core, head, seqs, recalls, vocab, ctx):
    """Total CE + CE at the recall positions
    (key seen again after DIST)."""
    core.eval()
    with torch.no_grad():
        W = windows(seqs, vocab, ctx)
        z, mem, tot, n = None, None, 0., 0
        lo_tot = None
        # global recall positions ->
        # (window, offset)
        for wi, (ids, pad) in enumerate(W):
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            lo = head(h)
            tot += nn.functional.cross_entropy(
                lo.flatten(0, 1), Y.flatten(),
                ignore_index=PAD_ID,
                reduction='sum').item()
            n += (Y != PAD_ID).sum().item()
            lo_tot = (lo_tot or []) + [
                (wi, lo, Y)]
        # CE at the recalls: position p in the
        # sequence -> window p//ctx, column p%ctx
        rec, nr = 0., 0
        for b, pos in enumerate(recalls):
            for p in pos:
                wi, off = divmod(p, ctx)
                lo, Y = lo_tot[wi][1], lo_tot[wi][2]
                # the symbol at position off is
                # predicted by lo[off-1] vs Y[off-1]
                if off < 1 or off - 1 >= Y.size(1):
                    continue
                if Y[b, off - 1] == PAD_ID:
                    continue
                rec += nn.functional.cross_entropy(
                    lo[b, off - 1:off],
                    Y[b, off - 1:off],
                    ignore_index=PAD_ID).item()
                nr += 1
    core.train()
    return tot / n, rec / max(nr, 1)


def run_trial(axis, value, seed):
    cfg = dict(DEF)
    cfg[axis] = value
    _mod.MEM_CAP = cfg['MEM_CAP']
    torch.manual_seed(seed)
    seqs, recalls = make_data(N_TRAIN, seed)
    ev, ev_rec = make_data(N_EVAL, seed + 999)
    vocab, nv = vocab_from_sequences(seqs + ev)
    core = MultiUniverse(
        nv, K=cfg['K'], T=cfg['T'], init='projected',
        enc_layers=cfg['enc_layers'],
        d=cfg['d'], m=cfg['m'], nhead=cfg['nhead'],
        ctx=cfg['ctx'], block_size=cfg['block_size'],
        jitter=cfg['jitter']).to(DEV)
    W = windows(seqs, vocab, cfg['ctx'])
    head = PredictionHead(
        nv, cfg['d']).to(DEV)
    opt = torch.optim.AdamW(
        list(core.parameters()) +
        list(head.parameters()), lr=cfg['lr'])
    core.train()
    for _ in range(STEPS):
        sel = torch.randperm(N_TRAIN)[:BATCH]
        step(core, head, opt, W, sel, cfg['clip'])
    ce, ce_rec = evaluate(core, head, ev, ev_rec,
                          vocab, cfg['ctx'])
    del core, head, opt, W
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    return ce, ce_rec


def main():
    axes = sys.argv[1:] or list(AXES)
    print('scale — innate capacities measured')
    print('dev=%s  task: %d facts at dist. %d, '
          'L=%d, %d topics, steps=%d' % (
              DEV, FACTS, DIST, L, TOPICS, STEPS))
    print()
    print('%-12s %-8s %8s %8s %8s' % (
        'axis', 'value', 'ce', 'ce_rec', 'seed'))
    for axis in axes:
        for v in AXES[axis]:
            ces, recs = [], []
            t0 = time.time()
            for seed in (0, 1):
                try:
                    ce, rec = run_trial(axis, v, seed)
                except torch.cuda.OutOfMemoryError:
                    # the hardware ceiling is a
                    # measurement: this size does not
                    # fit on this machine
                    ce, rec = float('nan'), \
                        float('nan')
                ces.append(ce)
                recs.append(rec)
            oom = any(c != c for c in ces)
            if oom:
                print('%-12s %-8s %8s %8s %8s' % (
                    axis, v, 'OOM', 'OOM', '0,1'),
                    flush=True)
            else:
                print('%-12s %-8s %8.3f %8.3f %8s' % (
                    axis, v, sum(ces) / len(ces),
                    sum(recs) / len(recs),
                    '0,1'), flush=True)
            _ = t0
    _mod.MEM_CAP = DEF['MEM_CAP']


if __name__ == '__main__':
    main()

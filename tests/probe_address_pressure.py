"""High pressure on addressing.

probe_reader_address: QRY->JUN junctions were 6%
of the flow (counters dominated the loss) — the gradient
on the lookup channel was weak. Here the flow after the
header is ONLY query->answer pairs: ~50% of the symbols
are answers to be retrieved by identity. If the channel
does not arise even under this pressure, the limit is
of the organ, not of the signal.

Ablations on the junctions of windows >=1:
intact / emptied / episode-1 / no-z — the fourth
tells whether it was z (working memory) carrying
the table.

python murlen/tests/probe_address_pressure.py [cuda|cpu] [steps]
"""
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize,  # noqa: E402
                           PAD_ID)
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)

WIN = 256
MAX_FACTS, NVAL = 32, 20
MARK, QRY, ANS, JUN = 300, 340, 400, 450
L = 4 * WIN


def make_data(n, seed, nfacts, symbols=None, n_ep=None,
              pref=False, stable=False, ids=None):
    """Header [MARK+i, ANS+v_i] then the rest of the
    sequence is only pairs [QRY+q, JUN+v_q]
    shuffled — each fact queried ~(L-2N)/(2N)
    times. symbols = (mark, qry, ans, jun) for
    nfacts beyond the default ranges. n_ep<nfacts:
    each episode uses only n_ep facts — chosen at
    random among the nfacts, or the prefix 0..n_ep-1
    (pref=True: the phase task is identical to the
    task at N=n_ep, marks in order)."""
    mk, qy, an, jun_base = symbols or (MARK, QRY, ANS, JUN)
    r = random.Random(seed)
    out = []
    for _ in range(n):
        if ids is not None:
            ids_f = list(ids)
        elif n_ep is None or n_ep >= nfacts:
            ids_f = list(range(nfacts))
        elif pref:
            ids_f = list(range(n_ep))
        else:
            ids_f = r.sample(range(nfacts), n_ep)
        # stable: the world does not change between episodes —
        # fact i keeps the same value everywhere and always
        # (seeded per fact, so prefixes are consistent too).
        # Only in a stable world can weights migrate anything.
        vals = {i: (random.Random('stable%d' % i).randrange(NVAL)
                    if stable else r.randrange(NVAL))
                for i in ids_f}
        s = []
        for i in ids_f:
            s += [mk + i, an + vals[i]]
        npair = (L - len(s)) // 2
        for i in range(npair):
            q = ids_f[i % len(ids_f)]  # cyclic order:
                                       # uniform coverage
            s += [qy + q, jun_base + vals[q]]
        out.append(s[:L])
    return out


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, L, WIN):
        ids, pad = tensorize(
            [s[a:a + WIN] for s in seqs], vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


@torch.no_grad()
def reader(core, head, test, vocab, dev,
           symbols=None, nq=MAX_FACTS):
    """CE on the JUN+.. answers for ablations:
    intact / emptied / episode-1 / no-z.
    The 'first' mask keeps only the first occurrence
    of each fact in the window: the only position
    where the pair has not yet appeared in-window and
    the answer can only come from z or the scratchpad —
    the rest is solved by induction on the context."""
    core.eval()
    jun_base = symbols[3] if symbols else JUN
    qy = symbols[1] if symbols else QRY
    jun = torch.tensor([vocab[jun_base + i]
                         for i in range(NVAL)], device=dev)
    qry = torch.tensor([vocab[qy + i]
                        for i in range(nq)],
                       device=dev)
    W = windows(test, vocab, dev)
    z, mem, states = None, None, []
    for ids, pad in W:
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        states.append((z, mem))
        z, h = core(X, pad[:, :-1].to(dev), causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, symbol_surprise(head(h), Y),
                            pad[:, :-1].to(dev))

    def masks(X, Y):
        """JUN answer and the 'first' occurrence
        subset of the fact in the window."""
        sel = torch.isin(Y, jun)
        first = torch.zeros_like(sel)
        B, T = X.shape
        for b in range(B):
            seen = torch.zeros(len(qry), dtype=torch.bool,
                               device=dev)
            xb = X[b]
            for i in range(T):
                hit = (xb[i] == qry).nonzero()
                if len(hit):
                    q = hit[0].item()
                    if sel[b, i] and not seen[q]:
                        first[b, i] = True
                    seen[q] = True
        return sel, first

    for name in ('intact', 'emptied', 'episode-1',
                 'no-z'):
        tot = {'junctions': 0., 'first': 0.}
        cnt = {'junctions': 0, 'first': 0}
        for wi, (ids, pad) in enumerate(W):
            if wi == 0:
                continue
            X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
            z_in, mem_in = states[wi]
            if name == 'no-z':
                z_in = None
            elif name == 'emptied':
                mem_in = None
            elif name == 'episode-1':
                mem_in = [mem_in[(b + 1) % len(mem_in)]
                          for b in range(len(mem_in))]
            _, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z_in, mem0=mem_in)
            lo = head(h)
            sel_all, sel_first = masks(X, Y)
            for et, sel in (('junctions', sel_all),
                            ('first', sel_first)):
                if sel.any():
                    tot[et] += nn.functional.cross_entropy(
                        lo[sel], Y[sel]).item() \
                        * sel.sum().item()
                    cnt[et] += sel.sum().item()
        chance = torch.log(torch.tensor(float(NVAL))).item()
        print('reader %-10s junctions %.3f  first %.3f'
              '  (n=%d/%d, chance %.3f)' % (
                  name,
                  tot['junctions'] / max(cnt['junctions'], 1),
                  tot['first'] / max(cnt['first'], 1),
                  cnt['junctions'], cnt['first'], chance),
              flush=True)


COND = [('N=8', 8), ('N=32', 32)]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for name, nf in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, nf)
        t0 = make_data(8, 9, nf)
        all_syms = [list(range(0, JUN + NVAL + 2))]
        vocab, n = vocab_from_sequences(t0 + test + all_syms)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K)
        train_data = make_data(steps * 8, 1, nf)
        hist, head = train(
            core, windows(train_data, vocab, dev), vocab, dev,
            steps=steps, batch=8)
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        reader(core, head, test, vocab, dev)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

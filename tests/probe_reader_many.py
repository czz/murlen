"""Does the reader generalize over many facts?

probe_book_density: a real novel offers ~157k deterministic
far reads — but they are ~1 per context. The measured knee
(~4) was the SAME fact read 4 times. The question remains:
is the reading channel a shared circuit — does it train
even with N different facts read few times each, or is the
density needed per single fact?

N facts at the head [MARK+i, VAL+v_i], then the flow:
junctions [MARK+q, JUN+v_q] spread after the head —
the first ones in window 1 (fact in context: the lesson),
the others in later windows (the trace is the only way: the
measure). uses reads per fact; N in {1, 8, 32}.
Ablation intact/emptied/episode-1 on the junctions
of windows >= 1.

If the reader is born at N=32 as at N=1 -> the circuit
generalizes: 63+ events/book are enough, "reading a lot"
works. If it dies already at N=8 -> the density is needed
per fact: the natural load is not enough.

python murlen/tests/probe_reader_many.py [cuda|cpu] [steps]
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
NFACTS_MAX, NVAL = 32, 20
MARK, ANS, JUN = 300, 400, 450
CNTA, CNTB = 10, 20
L = 4 * WIN


def make_data(n, seed, nfacts, uses):
    """Episode: head of nfacts pairs [MARK+i, ANS+v_i];
    then counter pairs with junctions [MARK+q, JUN+v_q]
    spaced 0-2 pairs — each fact read uses times,
    shuffled order."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        vals = [r.randrange(NVAL) for _ in range(nfacts)]
        s = []
        for i in range(nfacts):
            s += [MARK + i, ANS + vals[i]]
        query = [i for i in range(nfacts)
                 for _ in range(uses)]
        r.shuffle(query)
        # junctions at uniform intervals over the WHOLE
        # sequence: about a quarter in window 1 (fact in
        # context), the rest beyond — reads from memory
        start = 2 * nfacts + 8
        gap = (L - start) // max(1, len(query))
        ca, cb = r.randrange(8), r.randrange(8)
        qi = 0
        while len(s) < L:
            if qi < len(query) and \
                    len(s) >= start + gap * qi:
                q = query[qi]
                s += [MARK + q, JUN + vals[q]]
                qi += 1
            else:
                s += [CNTA + ca % 8, CNTB + cb % 8]
                ca += 1
                cb += 1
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
def reader(core, head, test, vocab, dev):
    """CE at the junction answers (JUN+..) in
    windows >= 1, mem0 per condition."""
    core.eval()
    jun = torch.tensor([vocab[JUN + i]
                        for i in range(NVAL)], device=dev)
    W = windows(test, vocab, dev)
    z, mem, states = None, None, []
    for ids, pad in W:
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        states.append((z, mem))
        z, h = core(X, pad[:, :-1].to(dev), causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, symbol_surprise(head(h), Y),
                            pad[:, :-1].to(dev))
    for name in ('intact', 'emptied', 'episode-1'):
        tot, n = 0., 0
        for wi, (ids, pad) in enumerate(W):
            if wi == 0:
                continue
            X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
            z_in, mem_in = states[wi]
            if name == 'emptied':
                mem0 = None
            elif name == 'episode-1':
                mem0 = [mem_in[(b + 1) % len(mem_in)]
                        for b in range(len(mem_in))]
            else:
                mem0 = mem_in
            _, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z_in, mem0=mem0)
            lo = head(h)
            sel = torch.isin(Y, jun)
            if sel.any():
                tot += nn.functional.cross_entropy(
                    lo[sel], Y[sel]).item() * sel.sum().item()
                n += sel.sum().item()
        chance = torch.log(torch.tensor(float(NVAL))).item()
        print('reader %-10s junctions %.3f  (n=%d, chance'
              ' %.3f)' % (name, tot / max(n, 1), n, chance),
              flush=True)


COND = [
    # name, nfacts, uses
    ('N=1  uses=8', 1, 8),
    ('N=8  uses=8', 8, 8),
    ('N=32 uses=8', 32, 8),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for name, nf, uses in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, nf, uses)
        t0 = make_data(8, 9, nf, uses)
        # coverage: the vocab must contain EVERY possible
        # symbol, not only those drawn in the sample
        allsyms = [list(range(0, JUN + NVAL + 2))]
        vocab, n = vocab_from_sequences(t0 + test + allsyms)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K)
        trn = make_data(steps * 8, 1, nf, uses)
        hist, head = train(
            core, windows(trn, vocab, dev), vocab, dev,
            steps=steps, batch=8)
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        reader(core, head, test, vocab, dev)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

"""Is the block addressing or ambiguity?

probe_reader_many: mark->answer junctions FLAT at
every N (even N=1) — while the junction symbol alone
was read (density). Two possible causes, confounded:

1. ADDRESSING: the mark must select the trace by
   content — the channel does not know how
2. ROLE AMBIGUITY: MARK+q in the header is followed by
   ANS, in a junction by JUN — same symbol, two answers:
   the signal cancels itself out

Conditions, N facts in the header [MARK+i, ANS+v_i]:

- A qry: junctions [QRY+q, JUN+v_q] — the query is a
  family DIFFERENT from the mark: addressed (one must
  find fact q by identity) but without role ambiguity.
  If it arises -> the block was the ambiguity, not
  the addressing: associative recall EXISTS
- B cycle: bare JUN+v_q junctions, cyclic order
  (k-th -> fact k mod N) — no mark: multi-fact
  positional addressing. If it arises -> the channel
  reads content addressed by position
- C like A, N=32: scaling

python murlen/tests/probe_reader_address.py [cuda|cpu] [steps]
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
CNTA, CNTB = 10, 20
L = 4 * WIN


def make_data(n, seed, nfacts, uses, mode):
    """Header of nfacts [MARK+i, ANS+v_i]; then junctions
    uniform over the rest of the sequence:
    mode 'qry'   -> [QRY+q, JUN+v_q]
    mode 'cycle' -> [JUN+v_q] with q = cyclic index."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        vals = [r.randrange(NVAL) for _ in range(nfacts)]
        s = []
        for i in range(nfacts):
            s += [MARK + i, ANS + vals[i]]
        query = [i for i in range(nfacts)
                 for _ in range(uses)]
        if mode == 'qry':
            r.shuffle(query)     # free order: the identity
                                 # of the query is needed
        # 'cycle': query stays ordered — the position says
        # which fact is needed
        start = 2 * nfacts + 8
        spacing = (L - start) // max(1, len(query))
        ca, cb = r.randrange(8), r.randrange(8)
        qi = 0
        while len(s) < L:
            if qi < len(query) and \
                    len(s) >= start + spacing * qi:
                q = query[qi]
                s += ([QRY + q] if mode == 'qry' else []) \
                    + [JUN + vals[q]]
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
    """CE on the JUN+.. answers of windows >=1 for
    intact / emptied / episode-1 mem0."""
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
    ('A qry   N=8', 8, 8, 'qry'),
    ('B cycle N=8', 8, 8, 'cycle'),
    ('C qry   N=32', 32, 8, 'qry'),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for name, nf, uses, mode in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, nf, uses, mode)
        t0 = make_data(8, 9, nf, uses, mode)
        all_syms = [list(range(0, JUN + NVAL + 2))]
        vocab, n = vocab_from_sequences(t0 + test + all_syms)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K)
        train_data = make_data(steps * 8, 1, nf, uses, mode)
        hist, head = train(
            core, windows(train_data, vocab, dev), vocab, dev,
            steps=steps, batch=8)
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        reader(core, head, test, vocab, dev)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

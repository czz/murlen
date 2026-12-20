"""Why is the reader born in dialogue and not in the exam?

Measured facts: on one_fact (1 fact at the head, junctions
that reuse it in the flow) the scratchpad carries the fact
(1.27 < chance 1.39, scratchpad only); on write-then-exam
tasks and on the book it never forms (flat ablations).

Here we start from the positive skeleton and remove ONE
factor at a time — fresh mind per condition, same training
recipe (5 pos_mods phases, 100 steps/phase), then the
ablation intact / emptied / traces of another episode on
the first junction of window 2:

- F0 copy/dense-use/curriculum: the known positive (control)
- F1 arbitrary table: the head declares [name, value] and
  the junction emits the value — random per episode, not
  learnable in the weights: the trace is strictly needed
- F2 single use: only one junction in window 2 — the
  lookup is trained once per episode, like the exam
- F3 no curriculum: pos_mods=0 right away — the facts
  always stay far from the boundary
- F4 table + single use: the exam structure inside the
  flow — expected negative

Reading: the condition that kills the positive says WHICH
ingredient is necessary for the reader to be born.

python murlen/tests/probe_reader_factors.py [cuda|cpu] [steps]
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
NMOD, NVAL = 4, 16
MARK, ANS, JUN = 300, 310, 400
CNTA, CNTB = 10, 20
JUN_EVERY, JUN_PHASE = 8, 5
JUN_POS_ONE = 400     # F2/F4: the single junction sits in
                      # window 2 (absolute position)


def make_data(n, seed, pos_mods, table=False, use_one=False,
              L=2 * WIN):
    """one_fact extended: head [30]*pos_mods + fact, then
    alternating pairs of counters; every JUN_EVERY pairs the
    flow A emits the junction.
    table=False: fact [MARK+a], junction JUN+a (copy,
      binding fixed at every episode).
    table=True: fact [MARK+a, ANS+v] with random v,
      junction JUN+v (arbitrary binding: the answer
      lives only in the fact's trace)."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        a = r.randrange(NMOD)
        v = r.randrange(NVAL)
        fact = [MARK + a, ANS + v] if table else [MARK + a]
        s = [30] * pos_mods + fact
        ca, cb = r.randrange(8), r.randrange(8)
        p, done = 0, False
        while len(s) < L:
            if (use_one and not done and
                    len(s) >= JUN_POS_ONE) or (
                    not use_one and p % JUN_EVERY == JUN_PHASE):
                done = True
                s.append(JUN + (v if table else a))
            else:
                s.append(CNTA + ca % 8)
            ca += 1
            s.append(CNTB + cb % 8)
            cb += 1
            p += 1
        out.append(s[:L])
    return out


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, len(seqs[0]), WIN):
        ids, pad = tensorize(
            [s[a:a + WIN] for s in seqs], vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


@torch.no_grad()
def reader(core, head, test, vocab, dev, table):
    """Ablation on the junctions of window 2: does the
    intact scratchpad help? and does the content matter
    (traces of another episode)?"""
    core.eval()
    ids1, p1 = windows(test, vocab, dev)[0]
    ids2, p2 = windows(test, vocab, dev)[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    ng = NVAL if table else NMOD
    jun = torch.tensor([vocab[JUN + i] for i in range(ng)],
                       device=dev)
    sel2 = torch.isin(Y2, jun)
    first = torch.zeros_like(sel2)
    first[:, sel2.float().argmax(1)] = True
    chance = torch.log(torch.tensor(float(ng))).item()

    z1, h1 = core(X1, p1[:, :-1], causal=True)
    mem = core.annotate(h1, symbol_surprise(head(h1), Y1),
                        p1[:, :-1])
    B = len(mem)
    cond = {
        'intact': mem,
        'emptied': None,
        'episode-1': [mem[(b + 1) % B] for b in range(B)],
    }
    for name, m0 in cond.items():
        _, h2 = core(X2, p2[:, :-1], causal=True, z0=z1,
                     mem0=m0)
        lo = head(h2)
        lg = nn.functional.cross_entropy(
            lo[sel2], Y2[sel2]).item()
        lp = nn.functional.cross_entropy(
            lo[first], Y2[first]).item()
        print('reader %-10s junctions %.3f  1st %.3f'
              '  (chance %.3f)' % (name, lg, lp, chance),
              flush=True)


COND = [
    # name, table, use_one, curriculum
    ('F0 copy/dense-use/curr', False, False, True),
    ('F1 table/dense-use/curr', True, False, True),
    ('F2 copy/single-use/curr', False, True, True),
    ('F3 copy/dense-use/no-curr', False, False, False),
    ('F4 table/single-use/curr', True, True, True),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    phases = (200, 150, 100, 50, 0)
    for name, table, use_one, curr in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, 0, table, use_one)
        t0 = make_data(8, 9, phases[0], table, use_one)
        vocab, n = vocab_from_sequences(t0 + test)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K)
        head, hist = None, []
        # same total steps in every condition: without
        # curriculum the phases all stay at pos_mods=0
        for pos in (phases if curr else (0,) * len(phases)):
            trn = make_data(steps * 8, 1, pos, table, use_one)
            h2, head = train(
                core, windows(trn, vocab, dev), vocab,
                dev, steps=steps, batch=8, head=head)
            hist += h2
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        reader(core, head, test, vocab, dev, table)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

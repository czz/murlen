"""At how many reads per fact is the reader born?

probe_reader_factors isolated the decisive variable: dense
use -> content reading always (even without curriculum,
even with arbitrary binding); single use -> never. Here the
threshold: how many times a fact must be read in an episode
for the query->trace channel to form.

Conditions like real books: WITHOUT curriculum (pos_mods=0,
the world does not grade the load) and arbitrary table
(random name+value per episode — real facts are not
copies). The copy remains as a mechanical reference.

uses = junctions in window 2 (~jun_every pairs between reads):
each junction is a training read of the channel.

python murlen/tests/probe_reader_density.py [cuda|cpu] [steps]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import K, train  # noqa: E402
import probe_reader_factors as SF  # noqa: E402

PHASE_STEPS = 100


def make_data(n, seed, table, uses, L=2 * SF.WIN):
    """one_fact without curriculum: fact at the head (pos 0),
    junctions spread along the sequence every
    jun_every pairs -> ~uses reads in window 2.
    uses=1 -> single junction at JUN_POS_ONE."""
    if uses == 1:
        return SF.make_data(n, seed, 0, table, use_one=True, L=L)
    jun_every = max(2, 128 // uses)
    out = []
    import random
    r = random.Random(seed)
    for _ in range(n):
        a = r.randrange(SF.NMOD)
        v = r.randrange(SF.NVAL)
        fact = [SF.MARK + a, SF.ANS + v] if table \
            else [SF.MARK + a]
        s = list(fact)
        ca, cb = r.randrange(8), r.randrange(8)
        p = 0
        while len(s) < L:
            if p % jun_every == SF.JUN_PHASE:
                s.append(SF.JUN + (v if table else a))
            else:
                s.append(SF.CNTA + ca % 8)
            ca += 1
            s.append(SF.CNTB + cb % 8)
            cb += 1
            p += 1
        out.append(s[:L])
    return out


COND = [
    # name, table, uses (reads in window 2)
    ('table uses=1', True, 1),
    ('table uses=2', True, 2),
    ('table uses=4', True, 4),
    ('table uses=8', True, 8),
    ('table uses=16', True, 16),
    ('copy  uses=2', False, 2),
    ('copy  uses=4', False, 4),
    ('copy  uses=8', False, 8),
]

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 \
        else 5 * PHASE_STEPS
    for name, table, uses in COND:
        print('=== %s ===' % name, flush=True)
        test = make_data(64, 2, table, uses)
        t0 = make_data(8, 9, table, uses)
        vocab, n = vocab_from_sequences(t0 + test)
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K)
        trn = make_data(steps * 8, 1, table, uses)
        hist, head = train(
            core, SF.windows(trn, vocab, dev), vocab,
            dev, steps=steps, batch=8)
        print('train: %.3f -> %.3f' % (
            hist[0], sum(hist[-10:]) / 10), flush=True)
        SF.reader(core, head, test, vocab, dev, table)
        del core, head
        if dev == 'cuda':
            torch.cuda.empty_cache()

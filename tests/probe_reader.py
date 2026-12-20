"""Is the scratchpad reader born with a curriculum?

probe_memcap measured that over 300 direct steps the
scratchpad->prediction channel does not exist (ablation
intact / emptied / episode-1 identical). Here the same task
at growing stages: few facts per episode first, many later
— the reader forms on exercises within reach and scales.

If intact < emptied at the end, the organ works when
trained and the scratchpad cap becomes measurable again on
the cost; if they stay equal, the limit was not the curriculum.

Laboratory tool: the curriculum here is a mold of the
probe — it verifies that the organ *can* work, not
that the mind discovers it by itself.

python murlen/tests/probe_reader.py [cuda|cpu]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize)  # noqa: E402
from universes_beyond_window import train  # noqa: E402
from probe_memcap import (make_data, measure, reader,  # noqa: E402
                          joined_sequences, FIELD, K)

# (facts per episode, steps) — growing up to the full load
STAGES = [(4, 200), (12, 200), (30, 200), (60, 300)]


def windows(seqs, vocab, dev):
    """The writing+recall sequences split into windows of
    FIELD symbols for block training."""
    out = []
    ln = len(seqs[0])
    for a in range(0, ln, FIELD):
        ids, pad = tensorize(
            [s[a:a + FIELD] for s in seqs], vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    # vocabulary over all stages + the evaluation
    allseqs = []
    for st, (nf, _) in enumerate(STAGES):
        a, b, _ = make_data(2, 100 + st, nf)
        allseqs += joined_sequences(a, b)
    wr_v, rc_v, ages = make_data(8, 2)
    allseqs += joined_sequences(wr_v, rc_v)
    vocab, n = vocab_from_sequences(allseqs)

    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K, d=192, ctx=FIELD,
                            enc_layers=4, m=16, nhead=4,
                            block_size=64)
    head = None
    for st, (nf, steps) in enumerate(STAGES):
        wr, rc, _ = make_data(steps, 1 + st, nf)
        hist, head = train(
            core, windows(joined_sequences(wr, rc), vocab, dev),
            vocab, dev, steps=steps, head=head)
        print('stage %d: %d facts, train %.3f -> %.3f' % (
            st, nf, hist[0], sum(hist[-10:]) / 10),
            flush=True)

    reader(core, head, wr_v, rc_v, vocab, dev)
    for cap in (8, 32, 64, 256):
        measure(core, head, wr_v, rc_v, ages, vocab, dev,
                cap)

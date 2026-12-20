"""At how many facts is the reader born?

probe_reader: not even with the curriculum (4->60 facts, 900
steps) does the scratchpad->prediction channel form — ablation
intact/emptied/wrong-episode identical. Yet on
dialogue/chain/gate the scratchpad IS read: there the facts
used were 1-2 and were needed inside the flow.

Discriminant: the SAME task at very few facts.
Fresh mind per level, 300 steps, then the ablation.

- if intact < emptied at 1-2 facts: the reader exists but
  does not scale to 60 traces — the problem is the NUMBER
- if it stays flat even at 1: the problem is the
  "write then exam" structure — the reader is born only with
  in-line use, and memcap measures the void forever

python murlen/tests/probe_reader_min.py [cuda|cpu] [gate]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize)  # noqa: E402
from universes_beyond_window import train  # noqa: E402
import probe_memcap as SM  # noqa: E402
from probe_memcap import (make_data, reader, joined_sequences,  # noqa: E402
                          FIELD, K)

STEPS = 300
LEVELS = [1, 2, 4, 8]


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, len(seqs[0]), FIELD):
        ids, pad = tensorize(
            [s[a:a + FIELD] for s in seqs], vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    gate = len(sys.argv) > 2 and sys.argv[2] == 'gate'
    print('writing: %s' % ('learned gate' if gate
                           else 'surprise fence'))
    for nf in LEVELS:
        wr_t, rc_t, _ = make_data(STEPS, 1, nf)
        wr_v, rc_v, _ = make_data(8, 2, nf)
        vocab, n = vocab_from_sequences(
            joined_sequences(wr_t, rc_t) + joined_sequences(wr_v, rc_v))
        torch.manual_seed(0)
        core = MM.MultiUniverse(n, K=K, d=192, ctx=FIELD,
                                enc_layers=4, m=16, nhead=4,
                                block_size=64, mem_gate=gate)
        hist, head = train(
            core, windows(joined_sequences(wr_t, rc_t), vocab,
                          dev),
            vocab, dev, steps=STEPS)
        print('=== %d facts — train %.3f -> %.3f ===' % (
            nf, hist[0], sum(hist[-10:]) / 10), flush=True)
        # reader() uses SM.N_FACTS for the answer
        # positions: align it to the current level
        SM.N_FACTS = nf
        reader(core, head, wr_v, rc_v, vocab, dev)

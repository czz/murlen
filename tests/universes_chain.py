"""Chain test: the inference of one junction
feeds the next — multi-step reasoning.
Like the dialogue, but after each junction the mode
state changes: (a,b) -> (b, (a+b) mod 4). The code of
junction i is needed to compute junction i+1:
missing one breaks the following ones. In window 2 the
first junction requires the state COMPUTED in
window 1 — not a read fact, a produced fact.
Measurement: the dialogue evaluate (clean 1st junction,
all ablations); the curriculum moves the modes closer
to the boundary.
python murlen/tests/universes_chain.py [cuda|cpu] [steps]"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
import universes_dialogue as ud  # noqa: E402
from universes_key import windows  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train)


def chain_data(n, seed, L=2 * ud.WIN, mode_pos=0):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = r.randrange(ud.NMOD), r.randrange(ud.NMOD)
        s = [30] * mode_pos + [ud.MA + a, ud.MB + b]
        ca, cb = r.randrange(8), r.randrange(8)
        p = 0
        while len(s) < L:
            if p % ud.JUN_EVERY == ud.JUN_PHASE:
                s.append(ud.JUN + a * ud.NMOD + b)
                a, b = b, (a + b) % ud.NMOD   # the answer
                    # becomes the new state: the next junction
                    # depends on the one just emitted
            else:
                s.append(ud.CNTA + ca % 8)
            ca += 1
            s.append(ud.CNTB + cb % 8)
            cb += 1
            p += 1
        out.append(s[:L])
    return out


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    test = chain_data(64, 2)
    train0 = chain_data(8, 9, mode_pos=200)
    vocab, n = vocab_from_sequences(train0 + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K)
    head, hist = None, []
    for pos in (200, 150, 100, 50, 0):
        trainset = chain_data(steps * 8, 1, mode_pos=pos)
        h2, head = train(core, windows(trainset, vocab, dev),
                         vocab, dev, steps=steps, batch=8,
                         head=head)
        hist += h2
        print('phase mode_pos=%d finished' % pos, flush=True)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', 'universes_chain.pt'))
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    ud.evaluate(core, head, windows(test, vocab, dev),
                dev, vocab)

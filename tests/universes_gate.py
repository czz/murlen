"""Does the model learn to choose what to remember?
Scratchpad with learned write gate (mem_gate=True)
versus surprise-driven writing, on the same two-fact
probe as the dialogue (known positive: surprise writing
brings the 1st junction of W2 below the chance level
2.773, ~2.6 at 750 curriculum steps).
Falsifier: if the gate does not replicate the positive on
a probe where memory MUST work, the tool is
miscalibrated — declare it, do not patch it. If it
replicates it or beats it, the choice of what to
consolidate is learnable.
python murlen/tests/universes_gate.py [cuda|cpu] [steps] [seed]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_dialogue import dialogue_data, evaluate  # noqa: E402
from universes_beyond_window import K, train  # noqa: E402
from universes_key import windows  # noqa: E402

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    test = dialogue_data(64, 2)
    train0 = dialogue_data(8, 9 + seed, mode_pos=200)
    vocab, n = vocab_from_sequences(train0 + test)
    torch.manual_seed(seed)
    core = MultiUniverse(n, K=K, mem_gate=True)
    head, hist = None, []
    for pos in (200, 150, 100, 50, 0):
        trainset = dialogue_data(steps * 8, 1 + seed, mode_pos=pos)
        h2, head = train(core, windows(trainset, vocab, dev),
                         vocab, dev, steps=steps, batch=8,
                         head=head)
        hist += h2
        print('phase mode_pos=%d finished' % pos, flush=True)
    name = ('universes_gate.pt' if seed == 0
            else 'universes_gate_s%d.pt' % seed)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', name))
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    W = windows(test, vocab, dev)
    ids1, p1 = W[0]
    core.eval()
    with torch.no_grad():
        _, h1 = core(ids1[:, :-1], p1[:, :-1], causal=True)
        g = torch.sigmoid(core.scratchpad.write_gate(h1))
    print('gate: mean %.3f  scratchpad lam %.3f' %
          (g[~p1[:, :-1]].mean().item(),
           core.scratchpad.lam.item()))
    evaluate(core, head, windows(test, vocab, dev), dev,
             vocab)

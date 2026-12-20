"""Long-range memory test: the key.
At the start of the sequence there are NBIT key symbols, then
any words with NZONE markers: after marker i the correct
symbol depends on bit i%NBIT of the key.
In the second window the key is not visible and every bit
is needed only once: either z carried it or you guess.
Measures the loss of the second window as a whole and on
the sole symbols after the markers, with z carried,
forgotten, shuffled across sequences; and silencing
comm and universes.
python murlen/tests/universes_key.py [cuda|cpu] [steps]"""
import copy
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    STEPS, K, train, _ce)
from murlen.bridge import tensorize  # noqa: E402


NBIT, NZONE = 16, 32        # bits; marks 0-7 three times
                            # in window 1, 8-15 once
                            # in window 2
WIN = 256                   # short windows: carrying z
                            # does not depend on size, and
                            # this way the batch is large
                            # again (more data)


def windows(seqs, vocab, dev, win=WIN):
    """Each sequence -> windows of win symbols."""
    L = len(seqs[0])
    out = []
    for a in range(0, L, win):
        ids, pad = tensorize([s[a:a + win] for s in seqs],
                             vocab, win)
        out.append((ids.to(dev), pad.to(dev)))
    return out
KEY, MARK = 100, 300        # bit: 100+b; mark: 300+i
WA, WB = [42, 43, 44, 45], [46, 47, 48, 49]  # answers
FILLER = [[2, 3], [4, 5], [6, 7], [8, 9]]    # filler:
                            # fixed cycle, costs ~0 —
                            # all the error comes from the
                            # answers after the marks


def key_data(n, seed, L=2 * WIN):
    """Key by content at the start: pairs [mark i, bit i].
    Marks 0-7, three times each, live in the first window
    (key visible: the mechanism is learned); marks 8-15 in
    the second — every bit is needed ONE single time and is
    never seen again: the only possible source is z. After
    mark i the answer is WA if bit i is 0, otherwise WB."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        bits = [r.randrange(2) for _ in range(NBIT)]
        s = []
        for i in range(NBIT):
            s += [MARK + i, KEY + bits[i]]
        j = 0
        nw1 = NZONE - NBIT // 2        # 24 zones in win. 1
        for i in range(NZONE):
            if i < nw1:                        # window 1:
                m = i % (NBIT // 2)            # marks 0-7
                end = 2 * NBIT + (i + 1) * (   # repeated 3x
                    (WIN - 2 * NBIT) // nw1) - 4
            else:                              # window 2:
                m = NBIT // 2 + i - nw1        # marks 8-15
                end = WIN + (i - nw1 + 1) * (  # once
                    (L - WIN) // (NBIT // 2)) - 8
            while len(s) < end:
                s += FILLER[j % 4] + [1]
                j += 1
            s += [MARK + m] + (WA if not bits[m] else WB)
        while len(s) < L:
            s += FILLER[j % 4] + [1]
            j += 1
        out.append(s[:L])
    return out


@torch.no_grad()
def evaluate(core, head, W, dev, vocab):
    """Loss window by window; on the second also the
    loss on the sole symbols after the markers (where
    the key is needed)."""
    core.eval()
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    # positions of X2 with a mark: there Y is the first
    # symbol of the answer, the only unpredictable one
    marks = torch.tensor([vocab[MARK + i] for i in
                          range(NBIT)], device=dev)
    pick = torch.isin(X2, marks)
    pick1 = torch.isin(X1, marks)

    # first mark of the window: no local clue,
    # the answer can only come from z
    first = torch.zeros_like(pick)
    first[:, pick.float().argmax(1)] = True

    def second(m, z0):
        _, h2 = m(X2, p2[:, :-1], causal=True, z0=z0)
        lo = head(h2)
        lc = nn.functional.cross_entropy(
            lo[pick], Y2[pick]).item()
        lp = nn.functional.cross_entropy(
            lo[first], Y2[first]).item()
        return _ce(lo, Y2).item(), lc, lp

    def trial(name, f=None, mode='carry'):
        m = copy.deepcopy(core).to(dev)
        if f:
            with torch.no_grad():
                f(m)
        m.eval()
        z1 = m(X1, p1[:, :-1], causal=True)[0]
        if mode == 'forget':
            z1 = None
        elif mode == 'shuffle':
            z1 = z1.roll(1, 0)
        l2, lc, lp = second(m, z1)
        print('%-42s %5.3f  %5.3f  %5.3f' % (name, l2, lc, lp),
              flush=True)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()

    _, h1 = core(X1, p1[:, :-1], causal=True)
    lo1 = head(h1)
    print('window 1 (reference): loss %.3f  after mark %.3f'
          % (_ce(lo1, Y1).item(),
             nn.functional.cross_entropy(
                 lo1[pick1], Y1[pick1]).item()))
    z, _ = core(X1, p1[:, :-1], causal=True)
    v = nn.functional.normalize(z.flatten(2), dim=-1)
    sim = (v @ v.transpose(1, 2))[:, *torch.triu_indices(
        K, K, 1)].mean().item()
    print('similarity among universes: %.3f' % sim)
    print('marks in window 2: %d per sequence'
          % (pick.sum(1).float().mean().item()))
    print('%-42s %5s  %9s  %s' % ('window 2', 'loss',
                                  'after mark', '1st mark'))
    trial('z carried from window 1')
    trial('z forgotten (z0=None)', mode='forget')
    trial('z shuffled across sequences', mode='shuffle')
    trial('without communication (lam=0)',
          lambda m: m.comm.lam.zero_())
    trial('universes mute (zinj=0)',
          lambda m: m.zinj.weight.zero_())
    trial('reading mute (zread=0)',
          lambda m: m.zread.out_proj.weight.zero_())
    d = core.zinj.out_features
    for k in range(core.K):
        trial('universe %d mute' % k,
              lambda m, k=k: m.zinj.weight[
                  :, k * d:(k + 1) * d].zero_())


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    train_seqs = key_data(steps * 8, 1)
    test = key_data(64, 2)
    vocab, n = vocab_from_sequences(train_seqs + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K)
    hist, head = train(core, windows(train_seqs, vocab, dev),
                       vocab, dev, steps=steps, batch=8)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', 'universes_key.pt'))
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    evaluate(core, head, windows(test, vocab, dev), dev, vocab)

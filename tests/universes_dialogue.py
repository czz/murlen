"""Dialogue test: two interleaved streams with private states.
At the head of the sequence the two modes [M_A+a, M_B+b] (a,b in 0..3).
Then alternating pairs: stream A = counter 10+i, stream B =
counter 20+j — both trivial, neither reveals its mode.
Every JUN_EVERY pairs stream A emits a junction
400 + a*4 + b: predicting it needs the COMBINATION of the two
private states. In window 1 the modes are visible: the
mechanism is learned; in window 2 they are out of context — the only
possible source is z and, if facts live in different
universes, comm. Junctions after the first in window 2
can be copied by induction: the clean measurement is the
first. Ablations: z forgotten/shuffled, comm muted,
universes muted.
Without curriculum the head modes never reach beyond the
boundary: with the curriculum (mode_pos 200->0) the junction
mechanism is learned and comm becomes load-bearing
(muting it doubles W2 loss); the mode facts remain
untransported (1st junction ~chance).
python murlen/tests/universes_dialogue.py [cuda|cpu] [steps] [one]"""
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
    K, train, _ce, symbol_surprise)
from universes_key import windows  # noqa: E402

WIN = 256                     # like the other tests: large batch
NMOD = 4                      # modes per stream -> 16 junctions
MA, MB, JUN = 300, 310, 400
CNTA, CNTB = 10, 20
JUN_EVERY, JUN_PHASE = 8, 5   # one junction every 8 pairs,
                            # phase 5: no junction falls
                            # on the boundary (pos 256 would
                            # be in W2's input and would empty
                            # the measurement: the code would
                            # already be visible)


def dialogue_data(n, seed, L=2 * WIN, mode_pos=0,
                  single_fact=False):
    """mode_pos: where the modes live — the curriculum moves
    them away from the boundary little by little. single_fact:
    a single mode at the head and the junction depends only on
    it — isolates the transport of ONE fact from the binding
    of two."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = r.randrange(NMOD), r.randrange(NMOD)
        s = [30] * mode_pos + ([MA + a] if single_fact else
                               [MA + a, MB + b])
        ca, cb = r.randrange(8), r.randrange(8)
        p = 0
        while len(s) < L:
            if p % JUN_EVERY == JUN_PHASE:
                s.append(JUN + (a if single_fact else
                                 a * NMOD + b))   # junction in stream A
            else:
                s.append(CNTA + ca % 8)
            ca += 1                             # the counter
            s.append(CNTB + cb % 8)             # advances anyway
            cb += 1
            p += 1
        out.append(s[:L])
    return out


@torch.no_grad()
def evaluate(core, head, W, dev, vocab, single_fact=False):
    """Loss at the junctions: a*4+b is needed, i.e. the two modes
    together. In window 1 (modes visible) it is the check on
    the mechanism; the first junction of window 2 is the
    clean measurement — afterwards the code can be copied."""
    core.eval()
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    njun = NMOD if single_fact else NMOD * NMOD
    jun = torch.tensor([vocab[JUN + i] for i in
                        range(njun)], device=dev)
    sel1 = torch.isin(Y1, jun)
    sel2 = torch.isin(Y2, jun)
    first = torch.zeros_like(sel2)
    first[:, sel2.float().argmax(1)] = True

    def second(m, z0, mem0):
        _, h2 = m(X2, p2[:, :-1], causal=True, z0=z0,
                  mem0=mem0)
        lo = head(h2)
        lg = nn.functional.cross_entropy(
            lo[sel2], Y2[sel2]).item()
        lp = nn.functional.cross_entropy(
            lo[first], Y2[first]).item()
        return _ce(lo, Y2).item(), lg, lp

    def trial(name, f=None, mode='carry'):
        m = copy.deepcopy(core).to(dev)
        if f:
            with torch.no_grad():
                f(m)
        m.eval()
        z1, h1 = m(X1, p1[:, :-1], causal=True)
        mem1 = m.annotate(h1, symbol_surprise(head(h1), Y1),
                          p1[:, :-1])
        if mode == 'forget':
            z1, mem1 = None, None
        elif mode == 'shuffle':
            z1 = z1.roll(1, 0)
            if mem1:
                mem1 = mem1[1:] + mem1[:1]
        elif mode == 'no_z':
            z1 = None
        elif mode == 'no_mem':
            mem1 = None
        l2, lg, lp = second(m, z1, mem1)
        print('%-42s %5.3f  %5.3f  %5.3f' % (name, l2, lg, lp),
              flush=True)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()

    _, h1 = core(X1, p1[:, :-1], causal=True)
    lo1 = head(h1)
    print('window 1: loss %.3f  junctions %.3f (chance %.3f)'
          % (_ce(lo1, Y1).item(),
             nn.functional.cross_entropy(
                 lo1[sel1], Y1[sel1]).item(),
             torch.log(torch.tensor(float(njun))).item()))
    print('junctions in window 2: %d per sequence'
          % (sel2.sum(1).float().mean().item()))
    print('%-42s %5s  %9s  %s' % ('window 2', 'loss',
                                  'junctions', '1st junc.'))
    trial('z carried from window 1')
    trial('everything forgotten', mode='forget')
    trial('only z forgotten (scratchpad kept)',
          mode='no_z')
    trial('only scratchpad forgotten (z kept)',
          mode='no_mem')
    trial('z+scratchpad shuffled', mode='shuffle')
    trial('no communication (lam=0)',
          lambda m: m.comm.lam.zero_())
    trial('no scratchpad (mem.lam=0)',
          lambda m: m.scratchpad.lam.zero_())
    trial('universes muted (zinj=0)',
          lambda m: m.zinj.weight.zero_())
    trial('read muted (zread=0)',
          lambda m: m.zread.out_proj.weight.zero_())
    d = core.zinj.out_features
    for k in range(core.K):
        trial('universe %d muted' % k,
              lambda m, k=k: m.zinj.weight[
                  :, k * d:(k + 1) * d].zero_())
    # who listens to whom on window 2 junctions
    z1, h1 = core(X1, p1[:, :-1], causal=True)
    mem1 = core.annotate(h1, symbol_surprise(head(h1), Y1),
                         p1[:, :-1])
    z2, _ = core(X2, p2[:, :-1], causal=True, z0=z1,
                 mem0=mem1)
    _, w = core.comm(z2)
    print('who listens to whom in window 2:')
    for k in range(core.K):
        print('  universe %d listens' % k,
              [round(float(x), 3) for x in w.mean(0)[k]])


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = next((int(a) for a in sys.argv[2:]
                  if a.isdigit()), 100)
    single_fact = 'one' in sys.argv
    test = dialogue_data(64, 2, single_fact=single_fact)
    train0 = dialogue_data(8, 9, mode_pos=200,
                           single_fact=single_fact)
    vocab, n = vocab_from_sequences(train0 + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K)
    # curriculum: the modes move away from the boundary in
    # phases — first z must keep them briefly, then longer
    head, hist = None, []
    for pos in (200, 150, 100, 50, 0):
        trainset = dialogue_data(steps * 8, 1, mode_pos=pos,
                                 single_fact=single_fact)
        h2, head = train(core, windows(trainset, vocab, dev),
                         vocab, dev, steps=steps, batch=8,
                         head=head)
        hist += h2
        print('phase mode_pos=%d finished' % pos, flush=True)
    checkpoint = ('universes_dialogue_1f.pt' if single_fact
                  else 'universes_dialogue.pt')
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', checkpoint))
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    evaluate(core, head, windows(test, vocab, dev), dev,
             vocab, single_fact=single_fact)

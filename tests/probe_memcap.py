"""MEM_CAP: the scratchpad ceiling, measured.

The scratchpad evicts the oldest traces (FIFO) when it
exceeds MEM_CAP: measuring it takes an episode with more
writes than the ceiling. Here N_FACTS markers with random
answers fill a writing window (the filler afterwards is
predictable, so the contrast is high and the fence traces the
answers); then a recall window re-presents the markers
shuffled — the loss on the answers by fact age measures
what eviction costs: old (written first, evicted first)
versus recent. MEM_CAP is patched at evaluation time.

python murlen/tests/probe_memcap.py [cuda|cpu]"""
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
    train, symbol_surprise)

FIELD, STEPS, K = 512, 300, 2
MARK, N_ANS, N_FACTS = 300, 20, 60


def make_data(n, seed, nfacts=N_FACTS):
    """n episodes: (writing, recall, ages).
    writing: nfacts marker+random answer + filler '1'
    up to FIELD (the unpredictable answers get traced,
    the filler does not compete for the fence).
    recall: the shuffled markers with the same answers.
    ages[b][j] = index of the fact at the j-th marker of
    the recall (0 = written first = evicted first by the FIFO)."""
    r = random.Random(seed)
    wr, rc, ages = [], [], []
    for _ in range(n):
        ans = [r.randrange(2, 2 + N_ANS)
               for _ in range(nfacts)]
        w = []
        for i in range(nfacts):
            w += [MARK + i, ans[i], 1]
        w += [1] * (FIELD - len(w))
        order = list(range(nfacts))
        r.shuffle(order)
        rec = []
        for i in order:
            rec += [MARK + i, ans[i], 1]
        wr.append(w)
        rc.append(rec)
        ages.append(order)
    return wr, rc, ages


def joined_sequences(wr, rc):
    return [a + b for a, b in zip(wr, rc)]


@torch.no_grad()
def recall(core, head, rc, vocab, dev, z, mem0):
    """Per-fact loss on the recall answers, given the
    state (z, mem0) carried from the writing window."""
    ids2, pad2 = tensorize(rc, vocab, FIELD)
    X2, Y2 = ids2[:, :-1].to(dev), ids2[:, 1:].to(dev)
    z2, h2 = core(X2, pad2[:, :-1].to(dev), causal=True,
                  z0=z, mem0=mem0)
    ce = nn.functional.cross_entropy(
        head(h2).flatten(0, 1), Y2.flatten(), reduction='none',
        ignore_index=PAD_ID).view(Y2.shape)
    return [float(ce[b, 3 * j].item())
            for j in range(N_FACTS)
            for b in range(ids2.size(0))]


@torch.no_grad()
def measure(core, head, wr, rc, ages, vocab, dev, cap):
    """Under the given cap: sweeps the writing (annotate at
    every window), then the recall with the remaining traces —
    loss on the answers by third of age."""
    MM.MEM_CAP = cap
    core.eval()
    ids, pad = tensorize(wr, vocab, FIELD)
    X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
    z, h = core(X, pad[:, :-1].to(dev), causal=True)
    lo = head(h)
    mem = core.annotate(h, symbol_surprise(lo, Y),
                        pad[:, :-1].to(dev))
    ntr = mem[0].size(0) if mem else 0
    ce_f = recall(core, head, rc, vocab, dev, z, mem)
    errs = [[] for _ in range(3)]
    for j in range(N_FACTS):
        for b in range(len(rc)):
            third = min(2, 3 * ages[b][j] // N_FACTS)
            errs[third].append(ce_f[j * len(rc) + b])
    print('MEM_CAP=%-4d traces=%-4d  old %.3f  mid %.3f'
          '  recent %.3f' % (
              cap, ntr,
              sum(errs[0]) / max(1, len(errs[0])),
              sum(errs[1]) / max(1, len(errs[1])),
              sum(errs[2]) / max(1, len(errs[2]))),
          flush=True)


@torch.no_grad()
def reader(core, head, wr, rc, vocab, dev, cap=256):
    """Does the reader exist? Same writing, recall with
    scratchpad intact / emptied / traces of another
    episode — if the loss does not change, the model does
    not read the traces and the plateau-by-age says nothing
    about the cap."""
    MM.MEM_CAP = cap
    core.eval()
    ids, pad = tensorize(wr, vocab, FIELD)
    X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
    z, h = core(X, pad[:, :-1].to(dev), causal=True)
    mem = core.annotate(h, symbol_surprise(head(h), Y),
                        pad[:, :-1].to(dev))
    # attention is invariant to row order: the right
    # corruption is the content — traces of the wrong
    # episode (different facts)
    B = len(mem)
    cond = {
        'intact': mem,
        'emptied': None,
        'episode-1': [mem[(b + 1) % B] for b in range(B)],
    }
    for name, m0 in cond.items():
        ce_f = recall(core, head, rc, vocab, dev, z, m0)
        print('reader %-10s answer loss %.3f' % (
            name, sum(ce_f) / len(ce_f)), flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    wr_t, rc_t, _ = make_data(STEPS, 1)
    wr_v, rc_v, ages = make_data(8, 2)
    vocab, n = vocab_from_sequences(
        joined_sequences(wr_t, rc_t) + joined_sequences(wr_v, rc_v))
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K, d=192, ctx=FIELD,
                            enc_layers=4, m=16, nhead=4,
                            block_size=64)

    def W(seqs):
        out = []
        for a in range(0, FIELD + 3 * N_FACTS, FIELD):
            ids, pad = tensorize(
                [s[a:a + FIELD] for s in seqs], vocab, FIELD)
            out.append((ids.to(dev), pad.to(dev)))
        return out

    hist, head = train(core, W(joined_sequences(wr_t, rc_t)),
                       vocab, dev, steps=STEPS)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    for cap in (8, 32, 64, 256):
        measure(core, head, wr_v, rc_v, ages, vocab, dev,
                cap)
    reader(core, head, wr_v, rc_v, vocab, dev)

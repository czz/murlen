"""Does the load that trains the reader exist in real books?

probe_reader_factors + density: the reader is born when the
same fact is read >=4 times AND the trace is the only way
to prediction. probe_reader_book (flat, 2.935~2.934) could
not however tell apart two cases:

- DETERMINISTIC reuse: the context appeared again and the
  continuation is the SAME as the first time -> memory can
  be load-bearing: it is a potential "reading" of the
  channel
- AMBIGUOUS reuse: the context repeats but continues
  differently -> the trace does not help: noise that may
  have diluted a small signal

Here they are separated: per piece, how many positions of
each type; how many times the same context repeats (the
"readings per fact" to compare with the knee ~4); and the
CE by type x condition (intact/emptied/other). If the
intact CE drops ONLY on the deterministic one, the reader
has a real signal on natural text — even if the mean stays
flat.

python murlen/tests/probe_book_load.py [cuda|cpu]"""
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences, PAD_ID)  # noqa: E402
from universes_beyond_window import (train,  # noqa: E402
                                     symbol_surprise)
from probe_book_field import free_pieces, FIELD  # noqa: E402
from probe_reader_book import windows  # noqa: E402
from universes_book import books  # noqa: E402

STEPS, K, G = 200, 2, 16


def reuse_masks(seqs):
    """Per position q: (reuse, deterministic). Reuse = the
    context of G before q has already appeared; deterministic
    = its first occurrence was followed by the SAME symbol
    as q. Also counts the repetitions per context.
    -> masks, repetitions per context"""
    out, repetitions = [], []
    for s in seqs:
        seen = {}
        reuse, det = [False] * len(s), [False] * len(s)
        for q in range(G, len(s)):
            c = tuple(s[q - G:q])
            if c in seen:
                reuse[q] = True
                det[q] = seen[c][0] == s[q]
                seen[c][1] += 1
            else:
                seen[c] = [s[q], 1]
        out.append((reuse, det))
        repetitions += [v[1] for v in seen.values()
                        if v[1] > 1]
    return out, repetitions


@torch.no_grad()
def reuse_ce(core, head, W, masks, states, dev,
             mem_alt, det_only):
    """Mean CE at reuse positions (det_only: only the
    deterministic ones) for windows >=1, mem0 per condition."""
    tot, n = 0., 0
    for wi, (ids, pad) in enumerate(W):
        if wi == 0:
            continue
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        z_in, mem_in = states[wi]
        if mem_alt == 'emptied':
            mem0 = None
        elif mem_alt == 'other':
            mem0 = [mem_in[(b + 1) % len(mem_in)]
                    for b in range(len(mem_in))]
        else:
            mem0 = mem_in
        _, h = core(X, pad[:, :-1].to(dev), causal=True,
                    z0=z_in, mem0=mem0)
        ce = nn.functional.cross_entropy(
            head(h).flatten(0, 1), Y.flatten(),
            reduction='none', ignore_index=PAD_ID
            ).view(Y.shape)
        a = wi * FIELD
        for b in range(ids.size(0)):
            for j in range(Y.size(1)):
                q = a + j + 1
                if q < len(masks[b][0]) and \
                        masks[b][0][q] and \
                        (not det_only or masks[b][1][q]):
                    tot += ce[b, j].item()
                    n += 1
    return tot / max(n, 1), n


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    r = random.Random(1)
    texts = books(per_language=200)
    train_pieces, test = free_pieces(texts, r, 1200, 32)
    print('%d train pieces, %d test' % (len(train_pieces),
                                        len(test)))
    vocab, n = vocab_from_sequences(train_pieces + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K, d=192, ctx=FIELD,
                         enc_layers=4, m=16, nhead=4,
                         block_size=64)
    hist, head = train(core, windows(train_pieces, vocab, dev),
                       vocab, dev, steps=STEPS)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10),
          flush=True)

    W = windows(test, vocab, dev)
    masks, repetitions = reuse_masks(test)
    n_r = sum(sum(m[0]) for m in masks)
    n_d = sum(sum(m[1]) for m in masks)
    print('reuse: %d positions, %d deterministic '
          '(%.0f%%)' % (n_r, n_d, 100 * n_d / max(n_r, 1)),
          flush=True)
    repetitions.sort()
    med = repetitions[len(repetitions) // 2] \
        if repetitions else 0
    over4 = sum(1 for x in repetitions if x >= 4)
    print('repeated contexts: %d, median repetitions %d, '
          'with >=4 repetitions %d' % (
              len(repetitions), med, over4), flush=True)

    z, mem, states = None, None, []
    for wi, (ids, pad) in enumerate(W):
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        states.append((z, mem))
        with torch.no_grad():
            z, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z, mem0=mem)
            mem = core.annotate(
                h, symbol_surprise(head(h), Y),
                pad[:, :-1].to(dev))
    for det in (False, True):
        print('--- %s ---' % (
            'DETERMINISTIC reuse' if det else
            'total reuse'), flush=True)
        for name in ('intact', 'emptied', 'other'):
            ce, n = reuse_ce(core, head, W, masks, states,
                             dev, name, det)
            print('reader %-8s CE %.3f  (n=%d)' % (
                name, ce, n), flush=True)

"""The reader on a LONG book, trained enough.

probe_address_scaling: addressed recall EXISTS —
at 2000 steps on the dense synthetic flow the scratchpad
is consulted by content (first 0.41 vs 3.82/6.81).
Open question: does the natural reuse of books offer
enough addressed readings to light it up?

Same protocol as probe_far_references but under the
conditions where the reader was born: long novel text
(~/ncm-lab/libri_lunghi), pieces of 8 windows,
d=384/8layers, 2000 steps. The measured positions are
the deterministic beyond-FIELD reuse — where the context
is not enough and the trace is the only way.

Ablations: intact / emptied / episode-1 / no-z.

python murlen/tests/probe_reader_long.py [cuda|cpu] [steps]
"""
import glob
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import PAD_ID  # noqa: E402
from murlen.bridge import vocab_from_sequences, tensorize  # noqa: E402
from universes_beyond_window import (train,  # noqa: E402
                                     symbol_surprise)
from probe_far_references import far_masks  # noqa: E402

LONG_BOOKS = os.path.expanduser(
    '~/ncm-lab/libri_lunghi')
FIELD, K, G = 128, 2, 16
L = 8 * FIELD     # 1024 characters, 7 evaluable windows


def long_books():
    out = []
    for f in sorted(glob.glob(
            os.path.join(LONG_BOOKS, '*.txt'))):
        out.append(open(f, encoding='utf-8',
                        errors='replace').read())
    return out


def pieces(texts, ntrain, ntest, length=L):
    """Pieces of length characters from all the books; every
    5th goes to test — the test text has never been seen
    and covers all the books (the reuse density varies a
    lot from book to book)."""
    out = []
    for t in texts:
        for a in range(0, len(t) - length, length):
            out.append([ord(c) for c in t[a:a + length]])
    test = out[::5][:ntest]
    train = [s for i, s in enumerate(out) if i % 5]
    return train, test


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, len(seqs[0]), FIELD):
        ids, pad = tensorize(
            [s[a:a + FIELD] for s in seqs], vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


@torch.no_grad()
def ce_pos(core, head, W, masks, states, dev,
           mem_alt, det_only):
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
        elif mem_alt == 'no-z':
            mem0 = mem_in
            z_in = None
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
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    texts = long_books()
    print('%d long books' % len(texts), flush=True)
    train_pieces, test = pieces(texts, 0, 128)
    print('%d train pieces, %d test (L=%d)' % (
        len(train_pieces), len(test), L), flush=True)
    vocab, n = vocab_from_sequences(train_pieces + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K, d=384, ctx=FIELD,
                         enc_layers=8, m=32, nhead=8,
                         block_size=64)
    hist, head = train(core, windows(train_pieces, vocab, dev),
                       vocab, dev, steps=steps)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10),
          flush=True)

    W = windows(test, vocab, dev)
    masks, distances = far_masks(test)
    n_r = sum(sum(m[0]) for m in masks)
    n_d = sum(sum(m[1]) for m in masks)
    distances.sort()
    med = distances[len(distances) // 2] if distances else 0
    per_piece = [sum(m[0]) for m in masks]
    print('FAR reuse (>FIELD): %d positions, '
          '%d deterministic (%.0f%%), median distance '
          '%d, mean %.1f per piece' % (
              n_r, n_d, 100 * n_d / max(n_r, 1), med,
              n_r / len(test)), flush=True)
    print('pieces with >=4 far positions: %d/%d' % (
        sum(1 for x in per_piece if x >= 4), len(test)),
        flush=True)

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
    for det in (True, False):
        print('--- far reuse %s ---' % (
            'deterministic' if det else 'total'),
            flush=True)
        for name in ('intact', 'emptied', 'other',
                     'no-z'):
            ce, n = ce_pos(core, head, W, masks, states,
                           dev, name, det)
            print('reader %-8s CE %.3f  (n=%d)' % (
                name, ce, n), flush=True)

"""FAR reuse in books: where memory is the only way.

probe_book_load: reuse at 16 characters is 86%
deterministic -> the context->continuation map is a fixed
function, learnable in the weights: the trace is not
needed. And each context repeats a median of 2 times —
below the knee of ~4 readings measured to light up the
channel.

The position where memory is REALLY the only way: the
context G appeared only at distance > FIELD — the first
occurrence is outside the current window, invisible to
the encoder; the context->continuation pair is rare in
the piece (not learnable in the weights). A name said
once, a number, a reference: predicting it requires the
trace written when it passed.

Here we measure: how many there are per piece, at what
median distance, and the CE at the far positions for
intact/emptied/other — the first test where memory on
the book is potentially necessary, not decorative.

python murlen/tests/probe_far_references.py [cuda|cpu]"""
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import PAD_ID  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import (train,  # noqa: E402
                                     symbol_surprise)
from probe_book_field import free_pieces, FIELD  # noqa: E402
from probe_reader_book import windows  # noqa: E402
from universes_book import books  # noqa: E402

STEPS, K, G = 200, 2, 16


def far_masks(seqs):
    """far reuse: the context G before q has appeared
    before, and its first occurrence is at distance > FIELD
    (outside the window). deterministic = same continuation
    as the first time.
    -> masks (reuse, det), distances"""
    out, distances = [], []
    for s in seqs:
        seen = {}
        reuse, det = [False] * len(s), [False] * len(s)
        for q in range(G, len(s)):
            c = tuple(s[q - G:q])
            if c in seen:
                sym0, q0 = seen[c]
                if q - q0 > FIELD:
                    reuse[q] = True
                    det[q] = sym0 == s[q]
                    distances.append(q - q0)
            else:
                seen[c] = (s[q], q)
        out.append((reuse, det))
    return out, distances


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
    for det in (False, True):
        print('--- far reuse %s ---' % (
            'deterministic' if det else 'total'),
            flush=True)
        for name in ('intact', 'emptied', 'other'):
            ce, n = ce_pos(core, head, W, masks, states,
                           dev, name, det)
            print('reader %-8s CE %.3f  (n=%d)' % (
                name, ce, n), flush=True)

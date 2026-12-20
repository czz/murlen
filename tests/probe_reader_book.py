"""Is the reader born on real text?

On the exam-tasks the scratchpad->prediction channel never
forms (probe_reader*: flat ablation at every number of
facts, fence or gate, direct or curriculum). The remaining
hypothesis: the reader is born only with IN-LINE use — the
fact reused inside the flow, not at an interrogation.

Real text is the in-line load by definition: here I measure
it. Book pieces scrolled in windows: at every window after
the first the scratchpad carries the traces of the previous
ones. The positions where the recent context (G characters)
has already appeared in the piece are those where memory
CAN matter — mechanical criterion, no knowledge. Three
conditions on the same z:

- intact:   the traces written while scrolling THIS piece
- emptied:  no trace (empty mem0)
- episode-1: the traces written while scrolling ANOTHER piece

If intact < emptied at the reuse positions, the reader
exists on real text; if they are equal, the scratchpad
remains write-only even under the natural load.

python murlen/tests/probe_reader_book.py [cuda|cpu]"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize,  # noqa: E402
                           PAD_ID)
from universes_beyond_window import (train,  # noqa: E402
                                     symbol_surprise)
from probe_book_field import (free_pieces,  # noqa: E402
                              FIELD)
from universes_book import books  # noqa: E402
import random

STEPS, K, G = 200, 2, 16


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, len(seqs[0]), FIELD):
        ids, pad = tensorize(
            [s[a:a + FIELD] for s in seqs], vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def reuse_masks(seqs):
    """For each global position q: has the context ending at
    q-1 (G symbols) appeared before in the piece?"""
    out = []
    for s in seqs:
        seen, m = set(), [False] * len(s)
        for q in range(G, len(s)):
            m[q] = tuple(s[q - G:q]) in seen
            seen.add(tuple(s[q - G:q]))
        out.append(m)
    return out


@torch.no_grad()
def reuse_ce(core, head, W, masks, states, dev, mem_alt):
    """Mean CE at reuse positions for window>=1,
    with mem0 chosen: 'intact'|'emptied'|'other'."""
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
                if q < len(masks[b]) and masks[b][q]:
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
    masks = reuse_masks(test)
    n_reuse = sum(sum(m) for m in masks)
    print('reuse positions: %d' % n_reuse, flush=True)

    z, mem = None, None
    states = []
    for wi, (ids, pad) in enumerate(W):
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        states.append((z, mem))
        with torch.no_grad():
            z, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z, mem0=mem)
            mem = core.annotate(
                h, symbol_surprise(head(h), Y),
                pad[:, :-1].to(dev))
    for name in ('intact', 'emptied', 'other'):
        ce, n = reuse_ce(core, head, W, masks, states,
                         dev, name)
        print('reader %-8s reuse CE %.3f  (n=%d)' % (
            name, ce, n), flush=True)

"""Edge error on real text.

Like probe_field but on character-level Wikijunior books:
the field edges cut words, names, sentences — the long-range
structure is the real one of language, not a built task. If
under real text the residual gap stays small, the biological
answer is "saccade + memory suffice" and ctx remains a birth
declaration; if the gap is large, the signal for widening
the field exists.

python murlen/tests/probe_book_field.py [cuda|cpu]"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import train  # noqa: E402
from universes_book import books  # noqa: E402
from probe_field import measure  # noqa: E402
from murlen.bridge import tensorize  # noqa: E402

FIELD, STEPS, K = 128, 150, 3
L = 4 * FIELD            # short pieces: the books are small,
                         # 512 characters = 3 edges


def windows(seqs, vocab, dev):
    out = []
    for a in range(0, L, FIELD):
        ids, pad = tensorize([s[a:a + FIELD] for s in seqs],
                             vocab, FIELD)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def free_pieces(texts, r, ntrain, ntest, length=L):
    """ntrain + ntest pieces of length characters: train from
    the first shuffled books, test from the later ones — the
    test text has never been seen."""
    lib = [t for lst in texts.values() for t in lst]
    r.shuffle(lib)
    out = []
    for t in lib:
        for a in range(0, len(t) - length, length):
            out.append([ord(c) for c in t[a:a + length]])
            if len(out) >= ntrain + ntest:
                return out[:ntrain], out[ntrain:]
    return out[:ntrain], out[ntrain:]


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    r = random.Random(1)
    texts = books(per_language=200)
    train_pieces, test = free_pieces(texts, r, 1200, 64)
    print('%d train pieces, %d test' % (len(train_pieces),
                                        len(test)))
    vocab, n = vocab_from_sequences(train_pieces + test)
    print('vocabulary: %d symbols' % n)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K, d=192, ctx=FIELD,
                         enc_layers=4, m=16, nhead=4)
    hist, head = train(core, windows(train_pieces, vocab, dev),
                       vocab, dev, steps=STEPS)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    measure(core, head, windows(test, vocab, dev), dev)

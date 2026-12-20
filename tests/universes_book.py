"""Do the universes talk to each other on real data?
Corpus: Wikijunior books in THREE languages (it/en/fr) — the
sub-structure really exists: if the universes split the
work among themselves, muting one would hurt only
on the languages assigned to it; if they cooperated,
muting comm would cost something. The check is per language.
python murlen/tests/universes_book.py [cuda|cpu] [steps]"""
import copy
import glob
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences, learn_prediction,  # noqa: E402
                           tensorize, _flow, PAD_ID)

BOOKS = {'it': '/home/czz/ncm-lab/libri/it',
         'en': '/home/czz/ncm-lab/libri/en',
         'fr': '/home/czz/ncm-lab/libri/fr'}
L, STEPS = 512, 1500
K = 3


def books(per_language=120, seed=0):
    """per_language random files per language."""
    r = random.Random(seed)
    texts = {}
    for lg, folder in BOOKS.items():
        files = sorted(glob.glob(
            os.path.join(folder, '*.txt')))
        r.shuffle(files)
        texts[lg] = []
        for f in files:
            try:
                t = open(f, encoding='utf-8',
                         errors='ignore').read()
            except OSError:
                continue
            if len(t) < L * 2:
                continue
            texts[lg].append(t)
            if len(texts[lg]) >= per_language:
                break
    return texts


def pieces(texts, r):
    """(language, sequence) for each piece of L characters."""
    out = []
    for lg, lst in texts.items():
        for t in lst:
            for a in range(0, len(t) - L, L):
                out.append((lg, [ord(c) for c in t[a:a + L]]))
    r.shuffle(out)
    return out


@torch.no_grad()
def loss_on(core, head, seqs, vocab, dev, block=16):
    """Mean loss, in blocks so as not to fill the VRAM."""
    core.eval()
    tot, n = 0., 0
    for a in range(0, len(seqs), block):
        ids, pad = tensorize(seqs[a:a + block], vocab, L)
        ids, pad = ids.to(dev), pad.to(dev)
        X, Y = ids[:, :-1], ids[:, 1:]
        tot += nn.functional.cross_entropy(
            head(_flow(core, X, pad[:, :-1])
                 ).flatten(0, 1),
            Y.flatten(), ignore_index=PAD_ID,
            reduction='sum').item()
        n += int((Y != PAD_ID).sum())
    return tot / n


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    r = random.Random(1)
    texts = books()
    train_t, test_t = {}, {}
    for lg, lst in texts.items():
        nt = max(1, len(lst) // 10)
        test_t[lg], train_t[lg] = lst[:nt], lst[nt:]
    trainset = [s for _, s in pieces(train_t, r)]
    test = pieces(test_t, r)
    per_language = {lg: [s for l2, s in test if l2 == lg]
                    for lg in BOOKS}
    print('%d train sequences, %d test'
          % (len(trainset), len(test)))
    vocab, n = vocab_from_sequences(trainset +
                                    [s for _, s in test])
    print('vocabulary: %d symbols' % n)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K)
    _, head = learn_prediction(core, trainset, vocab,
                               steps=steps, device=dev,
                               batch=16, diversity=0.5)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', 'universes_book.pt'))

    print('communication strength lam = %.3f (starts at 0.1)'
          % core.comm.lam.item())
    print('voice of each universe (zinj norm):',
          [round(x, 3) for x in core.zinj.weight.view(
              core.zinj.out_features, K, -1
          ).norm(dim=(0, 2)).tolist()])

    # who listens to whom, per language
    for lg in BOOKS:
        ids, pad = tensorize(per_language[lg][:8], vocab, L)
        with torch.no_grad():
            z, _ = core(ids.to(dev), pad.to(dev))
            _, w = core.comm(z)
        w = w.mean(0).cpu()
        print('who listens to whom [%s]:' % lg)
        for k in range(K):
            print('  u%d' % k,
                  [round(float(x), 3) for x in w[k]])

    ab = [('normal', None),
          ('no comm (lam=0)',
           lambda m: m.comm.lam.zero_()),
          ('universes muted (zinj=0)',
           lambda m: m.zinj.weight.zero_()),
          ('read muted (zread=0)',
           lambda m: m.zread.out_proj.weight.zero_())]
    d = core.zinj.out_features
    for k in range(K):
        ab.append(('universe %d muted' % k,
                   (lambda k: lambda m: m.zinj.weight[
                       :, k * d:(k + 1) * d].zero_())(k)))

    test_all = [s for _, s in test]
    print('%-28s %7s  %5s  %5s  %5s'
          % ('ablation', 'all', 'it', 'en', 'fr'))
    for name, f in ab:
        m = copy.deepcopy(core)
        if f:
            with torch.no_grad():
                f(m)
        row = [loss_on(m, head, test_all, vocab, dev)]
        row += [loss_on(m, head, per_language[lg],
                        vocab, dev) for lg in BOOKS]
        print('%-28s %7.3f  %5.3f  %5.3f  %5.3f'
              % ((name,) + tuple(row)), flush=True)
        del m

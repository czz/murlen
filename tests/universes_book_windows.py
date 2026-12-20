"""Are the organs needed on REAL text?
Consecutive windows of the same book (2*WIN characters):
the second does not see the first — names, rare words,
the topic of the discourse are out of context and can
only come from z or the scratchpad. It is the natural
memory task, not a synthetic one: entities introduced
in W1 reappear in W2.
Measurement per language: window 2 loss with carried,
forgotten, shuffled state; comm/scratchpad/universe ablations.
python murlen/tests/universes_book_windows.py [cuda|cpu] [steps]"""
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
from murlen.bridge import vocab_from_sequences, PAD_ID  # noqa: E402
from universes_key import windows  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from universes_book import BOOKS  # noqa: E402

WIN, STEPS = 256, 300


def books(per_language=400, seed=0):
    """per_language random files per language, at least
    4*WIN long so that contiguous window pairs exist."""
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
            if len(t) < 4 * WIN:
                continue
            texts[lg].append(t)
            if len(texts[lg]) >= per_language:
                break
    return texts


def pairs(texts, r, per_text=8):
    """(language, sequence of 2*WIN consecutive characters)."""
    out = []
    for lg, lst in texts.items():
        for t in lst:
            possible = list(range(0, len(t) - 2 * WIN,
                                  WIN))
            r.shuffle(possible)
            for a in possible[:per_text]:
                out.append((lg, [ord(c)
                                 for c in t[a:a + 2 * WIN]]))
    r.shuffle(out)
    return out


@torch.no_grad()
def evaluate(core, head, W, dev, tag=''):
    """Window 2 loss with carried/forgotten/shuffled
    state and ablations — like the dialogue.
    Each condition is broken down into slices derived from
    the data (not chosen): 'rec' = the symbol to predict
    already appeared in W1; 'sur' = it appeared among the
    surprising positions of W1 (the ones the
    scratchpad wrote, same fence); 'new' = never
    seen in W1. The global mean dilutes: if
    memory works, the advantage of 'carried' must
    concentrate on rec/sur."""
    core.eval()
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]
    B, T = Y2.shape
    real = ~p2[:, 1:]

    # per-row sets: symbols seen in W1; symbols that
    # were surprising in W1 (same fence as the scratchpad)
    _, h1 = core(X1, p1[:, :-1], causal=True)
    lo1 = head(h1)
    V = lo1.size(-1)
    seen = torch.zeros(B, V, device=dev)
    seen.scatter_add_(1, ids1, torch.ones_like(ids1,
                                               dtype=torch.float))
    s1 = symbol_surprise(lo1, Y1)
    fin = torch.isfinite(s1)
    ss = torch.where(fin, s1, s1.new_zeros(()))
    q1 = ss.quantile(.25, 1, keepdim=True)
    q3 = ss.quantile(.75, 1, keepdim=True)
    sm = fin & (s1 > q3 + 1.5 * (q3 - q1)) & ~p1[:, :-1]
    sm[:, 0] = ~p1[:, 0]
    surprises = torch.zeros(B, V, device=dev)
    surprises.scatter_add_(1, X1, sm.float())
    rec = seen.gather(1, Y2) > 0
    sur = surprises.gather(1, Y2) > 0
    print('%sslices: %d rec, %d sur, %d new' %
          (tag, (rec & real).sum().item(),
           (sur & real).sum().item(),
           (~rec & real).sum().item()), flush=True)

    def second(m, z0, mem0):
        _, h2 = m(X2, p2[:, :-1], causal=True, z0=z0,
                  mem0=mem0)
        ce = nn.functional.cross_entropy(
            head(h2).flatten(0, 1), Y2.flatten(),
            reduction='none', ignore_index=PAD_ID
        ).view(B, T)

        def mean(mask):
            mm = mask & real
            return ce[mm].mean().item() if mm.any() \
                else float('nan')
        return (mean(real), mean(rec), mean(sur),
                mean(~rec))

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
        t, r, s, n = second(m, z1, mem1)
        print('%-42s %5.3f  rec %5.3f  sur %5.3f  '
              'new %5.3f' % (tag + name, t, r, s, n),
              flush=True)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()

    trial('z+scratchpad carried')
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


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = next((int(a) for a in sys.argv[2:]
                  if a.isdigit()), STEPS)
    r = random.Random(1)
    texts = books()
    train_t, test_t = {}, {}
    for lg, lst in texts.items():
        nt = max(1, len(lst) // 10)
        test_t[lg], train_t[lg] = lst[:nt], lst[nt:]
    trainset = [s for _, s in pairs(train_t, r, per_text=64)]
    test = pairs(test_t, r, per_text=4)
    per_language = {lg: [s for l2, s in test if l2 == lg]
                    for lg in BOOKS}
    print('%d train pairs, %d test' % (len(trainset),
                                       len(test)))
    vocab, n = vocab_from_sequences(trainset +
                                    [s for _, s in test])
    print('vocabulary: %d symbols' % n)
    torch.manual_seed(0)
    core = MultiUniverse(
        n, K=K,
        pair='sym' in sys.argv or 'pair' in sys.argv,
        symbol='sym' in sys.argv)
    head = None
    ck_name = os.path.join(os.path.dirname(
        os.path.abspath(__file__)),
        'data', 'universes_book_windows.pt')
    if 'continue' in sys.argv and os.path.exists(ck_name):
        ck = torch.load(ck_name, map_location=dev,
                        weights_only=False)
        core.load_state_dict(ck['core'])
        from murlen.bridge import PredictionHead
        head = PredictionHead(
            n, core.enc.tok.embedding_dim)
        head.load_state_dict(ck['head'])
        print('resumed from checkpoint')
    hist, head = train(core, windows(trainset, vocab, dev),
                       vocab, dev, steps=steps, batch=8,
                       head=head)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(os.path.dirname(
                   os.path.abspath(__file__)),
                   'data', 'universes_book_windows.pt'))
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    for lg in BOOKS:
        print('=== %s ===' % lg)
        evaluate(core, head,
                 windows(per_language[lg][:16], vocab, dev),
                 dev)

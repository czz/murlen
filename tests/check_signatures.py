"""Per-fact signatures in h: trained or absent?

The stall hypothesis: to read the trace of fact f,
the h at position QRY+f must be CLOSER to the
signature of that fact (the h written when the fact
appeared) than to the other 31. If this geometry
exists, addressing is learnable; if it never forms
even after training, the substrate lacks the
property.

Measure: train on the standard N=32 task (L=1024),
then in eval compute the cosine-sim between h at the
QRY+f positions and the signatures of the 32 marks
(h at the ANS+f position of the first window).
'addressability' = fraction of queries whose argmax
is their own fact. Compared with the virgin model
(at chance ~1/32).

python murlen/tests/check_signatures.py [cuda|cpu] [steps]
"""
import os
import sys

import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from probe_address_pressure import (  # noqa: E402
    JUN, NVAL, MARK, QRY, ANS,
    MAX_FACTS as NFACTS, WIN, make_data, windows)


@torch.no_grad()
def addressability(core, head, test, vocab, dev,
                   chunk=16):
    """for each QRY+f position: argmax-cos among the
    ANS+g signatures -> count if g == f. Signatures =
    h of window 0 at the ANS positions (2f+1)."""
    core.eval()
    ok, tot = 0, 0
    sim_own, sim_oth = [], []
    for c in range(0, len(test), chunk):
        W = windows(test[c:c + chunk], vocab, dev)
        z, mem, signatures = None, None, None
        for wi, (ids, pad) in enumerate(W):
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            mem = core.annotate(h, symbol_surprise(
                head(h), Y), pad[:, :-1])
            hn = Fn.normalize(h, dim=-1)
            if wi == 0:
                signatures = hn[:, [2 * f + 1
                                    for f in range(NFACTS)]]
                continue
            for b in range(ids.size(0)):
                for p in range(ids.size(1) - 1):
                    g = wi * WIN + p
                    if g < 2 * NFACTS:
                        continue
                    j = (g - 2 * NFACTS) // 2
                    if (g - 2 * NFACTS) % 2:
                        continue  # QRY positions only
                    f = j % NFACTS
                    sim = (signatures[b] * hn[b, p]).sum(-1)
                    a = sim.argmax().item()
                    tot += 1
                    ok += (a == f)
                    sim_own.append(sim[f].item())
                    sim_oth.append(
                        sim[[i for i in range(NFACTS)
                             if i != f]].mean().item())
    chance = 1. / NFACTS
    print('addressability: %.3f (at chance %.3f)   '
          'own sim %.3f vs others %.3f  '
          '(n=%d)' % (ok / max(tot, 1), chance,
                      sum(sim_own) / len(sim_own),
                      sum(sim_oth) / len(sim_oth), tot),
          flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 \
        else 800
    test = make_data(64, 2, NFACTS)
    t0 = make_data(8, 9, NFACTS)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(t0 + test + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K)
    core.to(dev)
    head0 = None
    print('--- virgin model ---', flush=True)
    # fake head for the surprise: needed by annotate
    import universes_beyond_window as U
    head0 = U.PredictionHead(
        max(vocab.values()) + 1,
        core.enc.tok.embedding_dim).to(dev)
    addressability(core, head0, test, vocab, dev)
    print('--- training %d steps ---' % steps, flush=True)
    train_data = make_data(steps * 8, 1, NFACTS)
    hist, head = train(
        core, windows(train_data, vocab, dev), vocab, dev,
        steps=steps, batch=8)
    print('train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    addressability(core, head, test, vocab, dev)

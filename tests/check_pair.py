"""Where does the pair chain break? (post-probe diagnostics)

probe_pair: full coverage (130 traces/episode),
unique keys — yet 'first' stays at chance and
emptied == intact. The reading chain has three
links still to verify:

1. lam: did the channel gate open in training?
2. addressing: at the 'first' positions (first query
   of the fact in the window) does qpair(h) find the
   right trace? Argmax of the score over the buffer
   keys, decoded to a symbol: it must be MARK+q or
   QRY+q.
3. decoding: if (2) works but the loss is flat, the
   retrieved value is not usable by the head.

python murlen/tests/check_pair.py [cuda|cpu] [steps] [anchor] [seed]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
from universes_beyond_window import K, train  # noqa: E402
from probe_address_pressure import (  # noqa: E402
    make_data, windows, reader, MARK, QRY, JUN, NVAL,
    MAX_FACTS)

NFACTS = 32


@torch.no_grad()
def diagnosis(core, head, test, vocab, dev):
    """At the 'first' positions of windows >=1: argmax
    qpair(h) @ keys -> does the winning trace have
    MARK+q or QRY+q as its first half? (hit-rate vs
    chance)."""
    core.eval()
    W = windows(test, vocab, dev)
    emb = core.enc.tok.weight
    qry_ids = torch.tensor(
        [vocab[QRY + i] for i in range(MAX_FACTS)],
        device=dev)
    mark_ids = torch.tensor(
        [vocab[MARK + i] for i in range(MAX_FACTS)],
        device=dev)
    z, mem, states = None, None, []
    for ids, pad in W:
        states.append((z, mem))
        z, h = core(ids[:, :-1].to(dev),
                    pad[:, :-1].to(dev), causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, None, pad[:, :-1].to(dev))
    d = h.size(2)
    tot, hit, hitm, hitq = 0, 0, 0, 0
    for wi, (ids, pad) in enumerate(W):
        if wi == 0:
            continue
        X = ids[:, :-1].to(dev)
        z_in, mem_in = states[wi]
        _, h = core(X, pad[:, :-1].to(dev), causal=True,
                    z0=z_in, mem0=mem_in)
        if getattr(core, '_anchor', False):
            q = torch.cat(
                [core.enc.tok(X), core.scratchpad.qpair(h)],
                -1)
        else:
            q = core.scratchpad.qpair(h)
        for b in range(X.size(0)):
            if mem_in is None or not mem_in[b].size(0):
                continue
            keys = mem_in[b][:, :2 * d]
            seen = set()
            for i in range(X.size(1)):
                found = (X[b, i] == qry_ids).nonzero()
                if not len(found):
                    continue
                fq = found[0].item()
                if fq in seen:
                    continue
                seen.add(fq)
                best = (q[b, i] @ keys.T).argmax()
                sym = (emb - keys[best, :d]).norm(
                    dim=1).argmin().item()
                tot += 1
                if sym == mark_ids[fq].item():
                    hit += 1
                    hitm += 1
                elif sym == qry_ids[fq].item():
                    hit += 1
                    hitq += 1
    print('lam = %.4f' % core.scratchpad.lam.item())
    print('first addressing: %.3f  (n=%d, mark %d,'
          ' query %d — at chance ~%.3f)'
          % (hit / max(tot, 1), tot, hitm, hitq,
             2. / 130), flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    anchor = len(sys.argv) > 3 and sys.argv[3] == 'anchor'
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    test = make_data(64, 2, NFACTS)
    t0 = make_data(8, 9, NFACTS)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(t0 + test + all_syms)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(n, K=K, pair=True,
                            anchor=anchor)
    train_data = make_data(steps * 8, 1, NFACTS)
    hist, head = train(
        core, windows(train_data, vocab, dev), vocab, dev,
        steps=steps, batch=8)
    print('train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    diagnosis(core, head, test, vocab, dev)
    reader(core, head, test, vocab, dev)

"""The exchange rate: how many verbatim exposures does a
weight need to hold a discrete content-addressed binding?

The migration result (probe_replay stable) showed weights
absorbing stable mark->answer bindings during sleep — but
qualitatively. Here the measurement is isolated and
quantitative: a pure transformer (K=1, no scratchpad, no z
recurrence) trained verbatim on stable-world episodes, with
junction loss measured on HEADERLESS eval episodes at
intervals — positions where neither in-context induction
nor memory can answer, only the weights.

Two guards against vacuity, both measured in the series:
- headerless eval: the header defines the bindings in
  context — with it present the transformer answers by
  in-window induction and the eval measures nothing
- first-occurrence mask: within a window repeated query
  pairs are answered by induction on earlier occurrences —
  only the first occurrence of each fact per window
  requires genuine weight knowledge

The x-axis is not steps but cumulative mean exposures per
fact — the density law says that is the correct abscissa.
Sweep over N: if the law holds, the curves at different N
superimpose in exposures units and separate in steps units.

python murlen/tests/probe_consolidation.py [cuda|cpu] [n<N>] [steps<N>]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           tensorize, PredictionHead)
from universes_beyond_window import step  # noqa: E402
from probe_address_pressure import (  # noqa: E402
    make_data, JUN, NVAL, WIN, MAX_FACTS)
from probe_replay import scaled_blocks  # noqa: E402

L = 4 * WIN


def windows(seqs, vocab, dev):
    out = []
    Ll = max(len(s) for s in seqs)
    for a in range(0, Ll, WIN):
        ids, pad = tensorize(
            [s[a:a + WIN] for s in seqs], vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def headerless(seqs, nfacts):
    """Strip the header (the first 2*nfacts symbols): the
    binding definition leaves the context — only weights
    can answer the queries that remain."""
    return [s[2 * nfacts:] for s in seqs]


@torch.no_grad()
def weight_knowledge(core, head, seqs, vocab, dev, symbols):
    """Mean CE on first-occurrence junction answers per
    window: the positions where the answer cannot come
    from in-window induction. Chance is ln(NVAL)."""
    core.eval()
    mk, qy, an, jun_base = symbols
    jun = torch.tensor([vocab.get(jun_base + i, 0)
                        for i in range(NVAL)], device=dev)
    qry = torch.tensor([vocab.get(qy + i, 0)
                        for i in range(MAX_FACTS + 200)],
                       device=dev)
    tot, cnt = 0., 0
    for ids, pad in windows(seqs, vocab, dev):
        X, Y = ids[:, :-1], ids[:, 1:]
        _, h = core(X, pad[:, :-1], causal=True)
        logits = head(h)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            Y.reshape(-1), reduction='none').reshape(Y.shape)
        sel = torch.isin(Y, jun)
        for b in range(X.size(0)):
            seen = set()
            firsts = []
            for p in range(Y.size(1)):
                if not sel[b, p] or pad[b, p + 1]:
                    continue
                q = X[b, p].item()
                if q not in seen:
                    seen.add(q)
                    firsts.append(p)
            if firsts:
                idx = torch.tensor(firsts, device=dev)
                tot += ce[b, idx].sum().item()
                cnt += len(firsts)
    core.train()
    return tot / max(1, cnt)


def run(nf, steps, dev):
    blocks = scaled_blocks(nf)
    nf_used = nf
    trn = make_data(64, 1, nf, blocks, stable=True)
    if 'nohead' in sys.argv:
        # no definition in context anywhere: the binding can
        # be learned from the query positions alone — or never
        trn = headerless(trn, nf_used)
    evl = headerless(make_data(8, 2, nf, blocks, stable=True),
                     nf_used)
    jun_end = (blocks[3] if blocks else JUN) + NVAL + 2
    vocab, nv = vocab_from_sequences(
        trn + evl + [list(range(0, jun_end))])
    torch.manual_seed(0)
    core = MultiUniverse(nv, K=1)
    head = PredictionHead(nv, core.enc.tok.embedding_dim)
    print('N=%d facts — pure weights, headerless first-'
          'occurrence junction CE (chance %.3f)' % (
              nf, float(torch.log(torch.tensor(float(NVAL))))),
          flush=True)
    npair = (L - 2 * nf) // 2
    exp_per_seq = npair / nf
    print('density: %.1f query exposures per fact per '
          'episode' % exp_per_seq, flush=True)
    # one optimizer, one warmup: the curve in exposures
    # units must not be contaminated by restarts
    core.to(dev)
    head.to(dev)
    opt = torch.optim.AdamW(
        list(core.parameters()) + list(head.parameters()),
        lr=3e-4)
    w = min(200, steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1., (i + 1) / max(1, w)))
    W = windows(trn, vocab, dev)
    gen = torch.Generator().manual_seed(0)
    order, stat, hist = [], [0, 0, 0, 0, 0.], []
    eval_every = 10
    symbols = blocks or (300, 340, 400, 450)
    B = W[0][0].size(0)
    for i in range(steps):
        if len(order) < 8:
            order = torch.randperm(B, generator=gen).tolist()
        sel = torch.tensor(order[:8])
        order = order[8:]
        hist.append(step(core, head, opt, W, sel, dev, stat))
        sched.step()
        if (i + 1) % eval_every == 0 or i + 1 == steps:
            exposures = (i + 1) * 8 * exp_per_seq
            wk = weight_knowledge(core, head, evl, vocab,
                                  dev, symbols)
            print('step %d: exposures/fact %.0f, weight-'
                  'knowledge %.3f, train loss %.3f' % (
                      i + 1, exposures, wk,
                      sum(hist[-10:]) / len(hist[-10:])),
                  flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    nf = next((int(a[1:]) for a in sys.argv
               if a[:1] == 'n' and a[1:].isdigit()), 32)
    steps = next((int(a[5:]) for a in sys.argv
                  if a.startswith('steps')), 1500)
    run(nf, steps, dev)

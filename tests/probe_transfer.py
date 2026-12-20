"""Does the reader transfer?

check_decode: with pair+symbol the addressed channel
arises at N=32 (first 0.030) and holds at N=128 only with
more cap+steps. Decisive question for MIMO: is the
competence fact-AGNOSTIC — a general engine —
or does it retrain at every scale?

A single training (N=32, pair+symbol), then eval on a
ladder N=32/64/128 on the same model: the eval marks
are symbols never seen in training (disjoint
blocks) — if the channel is agnostic, key
consistency suffices, not the learned embedding.

python murlen/tests/probe_transfer.py \
    [cuda|cpu] [steps] [seed<N>] [sim] [cap<N>]
"""
import glob
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import PAD_ID  # noqa: E402
from murlen.bridge import vocab_from_sequences, tensorize  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from probe_address_pressure import (  # noqa: E402
    make_data, windows, reader, JUN, NVAL, WIN)
import probe_address_pressure as SP  # noqa: E402


@torch.no_grad()
def generic_reader(core, head, test, vocab, dev,
                   blocks, nfacts, extra_masks=None):
    """Ablations on the JUN positions and on the 'first'
    mask; if extra_masks is given (a list of (reuse,det)
    per sequence) it also measures far reuse."""
    core.eval()
    jun_base, qy = blocks[3], blocks[1]
    jun = torch.tensor([vocab[jun_base + i]
                         for i in range(NVAL)], device=dev)
    qry = torch.tensor([vocab[qy + i]
                        for i in range(nfacts)],
                       device=dev)
    W = windows(test, vocab, dev)
    z, mem, states = None, None, []
    for ids, pad in W:
        X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
        states.append((z, mem))
        z, h = core(X, pad[:, :-1].to(dev), causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, symbol_surprise(head(h), Y),
                            pad[:, :-1].to(dev))

    def masks(X, Y):
        sel = torch.isin(Y, jun)
        first = torch.zeros_like(sel)
        B, T = X.shape
        for b in range(B):
            seen = torch.zeros(len(qry), dtype=torch.bool,
                               device=dev)
            for i in range(T):
                hit = (X[b, i] == qry).nonzero()
                if len(hit):
                    q = hit[0].item()
                    if sel[b, i] and not seen[q]:
                        first[b, i] = True
                    seen[q] = True
        return sel, first

    for name in ('intact', 'emptied', 'episode-1',
                 'no-z'):
        tot = {'junctions': 0., 'first': 0., 'far': 0.}
        cnt = {k: 0 for k in tot}
        for wi, (ids, pad) in enumerate(W):
            if wi == 0:
                continue
            X, Y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
            z_in, mem_in = states[wi]
            if name == 'no-z':
                z_in = None
            elif name == 'emptied':
                mem_in = None
            elif name == 'episode-1':
                mem_in = [mem_in[(b + 1) % len(mem_in)]
                          for b in range(len(mem_in))]
            _, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z_in, mem0=mem_in)
            lo = head(h)
            ce = nn.functional.cross_entropy(
                lo.flatten(0, 1), Y.flatten(),
                reduction='none',
                ignore_index=PAD_ID).view(Y.shape)
            sel_all, sel_first = masks(X, Y)
            for et, sel in (('junctions', sel_all),
                            ('first', sel_first)):
                if sel.any():
                    tot[et] += (ce[sel].sum().item())
                    cnt[et] += int(sel.sum().item())
            if extra_masks is not None:
                a = wi * WIN
                for b in range(ids.size(0)):
                    for j in range(Y.size(1)):
                        q = a + j + 1
                        if q < len(extra_masks[b][0]) \
                                and extra_masks[b][0][q] \
                                and extra_masks[b][1][q]:
                            tot['far'] += ce[b, j].item()
                            cnt['far'] += 1
        chance = torch.log(torch.tensor(float(NVAL))).item()
        print('reader %-10s junctions %.3f  first %.3f'
              '%s  (n=%d/%d%s, chance %.3f)' % (
                  name,
                  tot['junctions'] / max(cnt['junctions'], 1),
                  tot['first'] / max(cnt['first'], 1),
                  ('  far %.3f' % (
                      tot['far'] / max(cnt['far'], 1))
                   if extra_masks is not None else ''),
                  cnt['junctions'], cnt['first'],
                  ('/%d' % cnt['far']
                   if extra_masks is not None else ''),
                  chance), flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = next((int(a) for a in sys.argv[2:]
                  if a.isdigit()), 2000)
    seed = next((int(a[4:]) for a in sys.argv
                 if a.startswith('seed')), 0)
    sim = 'sim' in sys.argv
    cap = next((int(a[3:]) for a in sys.argv
                if a.startswith('cap')), None)
    NTR = 32
    NEV = [32, 64, 128]
    # ANS/JUN fixed across blocks: the answer vocabulary
    # is shared. For N>32 marks and queries
    # go on ids 0-299: never emitted by the training data,
    # untrained but consistent emb rows — the eval
    # measures the agnosticism of the channel, not known
    # symbols.
    # Bonus: n stays ~472 — same init stream as the
    # run with first=0.030, the control replicates by
    # construction.
    blocks = {}
    for n_ in NEV:
        blocks[n_] = (SP.MARK, SP.QRY, SP.ANS, SP.JUN) \
            if n_ <= SP.MAX_FACTS else \
            (0, n_, SP.ANS, SP.JUN)
    t0 = make_data(8, 9, NTR, blocks[NTR])
    tests = {n_: make_data(64, 2 + n_, n_, blocks[n_])
             for n_ in NEV}
    all_syms = [list(range(0, SP.JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(
        t0 + sum(tests.values(), []) + all_syms)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(n, K=K, pair=True,
                            symbol=sim)
    train_data = make_data(steps * 8, 1, NTR, blocks[NTR])
    hist, head = train(
        core, windows(train_data, vocab, dev), vocab, dev,
        steps=steps, batch=8, seed=seed)
    print('train: %.3f -> %.3f   lam=%.3f   cap=%d' % (
        hist[0], sum(hist[-10:]) / 10,
        core.scratchpad.lam.item(), core._mem_cap), flush=True)

    for n_ in NEV:
        # capacity is a retention resource, not
        # a learned weight: it is sized per N in eval
        # (8x the facts covers pairs+transitions)
        core._mem_cap = cap or max(256, 8 * n_)
        print('=== eval N=%d (cap=%d) ===' % (
            n_, core._mem_cap), flush=True)
        generic_reader(core, head, tests[n_], vocab, dev,
                       blocks[n_], n_)

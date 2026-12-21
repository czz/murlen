"""The last link: is the retrieved value decodable?

Pair chain (probe_pair): coverage ok, keys ok,
gate open (lam~1), the reader reads (first 1.95-2.85
vs chance 2.996) but not in depth. What remains is
to understand where the margin ends:

- if attention retrieves the right trace but the head
  does not extract v -> bottleneck in DECODING (value
  h too poor/contextual);
- if even the perfect value is not enough -> bottleneck
  in the STRUCTURE of the trace (h[ANS] does not carry
  a usable v).

ORACLE: replay of the windows with _read_scratchpad
patched: at the positions X[i]=QRY+q attention is
one-hot on the row whose key has emb(MARK+q) as its
left half — perfect addressing by construction.
'first' here is the ceiling of decoding.

python murlen/tests/check_decode.py [cuda|cpu] [steps]
  [seed<N>] [sim] [cap<N>] [open<N>] [n<N>] [curr]
"""
import os
import sys

import torch
import torch.nn as nn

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
def oracle(core, head, test, vocab, dev, target,
           name):
    """first with perfect reading: for each QRY+q the
    value of the buffer row whose key left half is
    emb(target+q) is injected —
    'mark' = trace of the original binding,
    'query' = trace of a previous occurrence of the
    same query pair,
    'emb' = emb(JUN+v) of the true fact: the clean
    value, without going through the buffer."""
    core.eval()
    W = windows(test, vocab, dev)
    jun = torch.tensor([vocab[JUN + i]
                         for i in range(NVAL)], device=dev)
    qry = torch.tensor([vocab[QRY + i]
                        for i in range(NFACTS)],
                       device=dev)
    emb = core.enc.tok.weight
    z, mem, states = None, None, []
    for ids, pad in W:
        states.append((z, mem))
        z, h = core(ids[:, :-1].to(dev),
                    pad[:, :-1].to(dev), causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, None, pad[:, :-1].to(dev))
    d = h.size(2)

    if name == 'emb':
        # the true value of each fact: MARK+q is
        # followed by JUN+v in the sequence — read
        # directly, no buffer
        v_of = [dict() for _ in range(W[0][0].size(0))]
        for ids, pad in W:
            for b in range(ids.size(0)):
                for q in range(NFACTS):
                    w = (ids[b] == vocab[MARK + q]
                         ).nonzero().flatten()
                    if len(w) and w[0] + 1 < ids.size(1):
                        v_of[b].setdefault(
                            q, ids[b, w[0] + 1].item())
        target_rows = [None] * len(states)
        avg = [sum(len(v) for v in v_of)
               / len(v_of)]
    else:
        # target row per fact in the buffer at each
        # window: left half of the key decoded to the
        # nearest symbol
        target_rows = []
        for z_in, mem_in in states:
            rows = []
            if mem_in is None:
                target_rows.append(None)
                continue
            for b in range(len(mem_in)):
                m = {}
                if mem_in[b].size(0):
                    nearest = (mem_in[b][:, :d].unsqueeze(1) -
                               emb.unsqueeze(0)
                               ).norm(dim=2).argmin(1)
                    for q in range(NFACTS):
                        w = (nearest == target[q]
                             ).nonzero().flatten()
                        if len(w):
                            m[q] = w[0].item()
                rows.append(m)
            target_rows.append(rows)
    # self-check: how many target rows per episode
    # and how many injections — if the oracle does not
    # inject, the result is false, not "negative"
    avg = [sum(len(r) for r in rr) / max(len(rr), 1)
           for rr in target_rows if rr] \
        if name != 'emb' else avg
    injected = [0]

    Xb = [None]
    blk = [0]

    def oracle_read(h_j, pair=None):
        B, T, _ = h_j.shape
        j = blk[0]
        blk[0] += 1
        mem_loc = core._mem
        n = [m.size(0) for m in mem_loc]
        S = max(n)
        if not S:
            return h_j
        vv = h_j.new_zeros(B, S, d)
        for b in range(B):
            if n[b]:
                vv[b, :n[b]] = mem_loc[b][:, 2 * d:]
        att = h_j.new_zeros(B, T, S)
        rm = target_rows[wi_or[0]]
        if name == 'emb':
            for b in range(B):
                for i in range(T):
                    hit = (Xb[0][b, j * core.block_size + i]
                           == qry).nonzero()
                    if len(hit):
                        q = hit[0].item()
                        if q in v_of[b]:
                            h_j[b, i] = h_j[b, i] + \
                                core.scratchpad.lam * \
                                emb[v_of[b][q]]
                            injected[0] += 1
        elif rm is not None:
            for b in range(B):
                for i in range(T):
                    hit = (Xb[0][b, j * core.block_size + i]
                           == qry).nonzero()
                    if len(hit):
                        q = hit[0].item()
                        if q in rm[b]:
                            att[b, i, rm[b][q]] = 1.
                            injected[0] += 1
        return h_j + core.scratchpad.lam * (att @ vv)

    wi_or = [0]
    orig = core._read_scratchpad
    core._read_scratchpad = oracle_read
    try:
        tot, cnt = 0., 0
        for wi, (ids, pad) in enumerate(W):
            if wi == 0:
                continue
            wi_or[0] = wi
            X = ids[:, :-1].to(dev)
            Y = ids[:, 1:].to(dev)
            z_in, mem_in = states[wi]
            Xb[0] = X
            blk[0] = 0
            _, h = core(X, pad[:, :-1].to(dev), causal=True,
                        z0=z_in, mem0=mem_in)
            sel = torch.isin(Y, jun)
            first = torch.zeros_like(sel)
            B, T = X.shape
            for b in range(B):
                seen = set()
                for i in range(T):
                    hit = (X[b, i] == qry).nonzero()
                    if len(hit):
                        q = hit[0].item()
                        if sel[b, i] and q not in seen:
                            first[b, i] = True
                        seen.add(q)
            lo = head(h)
            if first.any():
                tot += nn.functional.cross_entropy(
                    lo[first], Y[first]).item() \
                    * first.sum().item()
                cnt += first.sum().item()
        print('oracle-%-5s first: %.3f  (n=%d, at chance'
              ' %.3f)  [rows/episode %s, injections %d]'
              % (name, tot / max(cnt, 1), cnt,
                 torch.log(torch.tensor(float(NVAL))).item(),
                 ['%.0f' % m for m in avg], injected[0]),
              flush=True)
    finally:
        core._read_scratchpad = orig


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    seed = next((int(a[4:]) for a in sys.argv
                 if a.startswith('seed')), 0)
    NFACTS = next((int(a[1:]) for a in sys.argv
                   if a[:1] == 'n' and a[1:].isdigit()),
                  NFACTS)
    cap = next((int(a[3:]) for a in sys.argv
                if a.startswith('cap')), None)
    lam_open = next((int(a[4:]) for a in sys.argv
                     if a.startswith('open')), 0)
    blocks = None
    if NFACTS > MAX_FACTS:
        # the default ranges cover 32 facts: beyond
        # that the queries would collide with ANS and
        # JUN — disjoint blocks are allocated
        MARK = 1000
        QRY = MARK + NFACTS + 10
        ANS = QRY + NFACTS + 10
        JUN = ANS + NVAL + 10
        blocks = (MARK, QRY, ANS, JUN)
    test = make_data(64, 2 + seed * 1000, NFACTS, blocks)
    t0 = make_data(8, 9 + seed * 1000, NFACTS, blocks)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(t0 + test + all_syms)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(
        n, K=K, pair=True, symbol='sim' in sys.argv,
        mem_cap=cap, branch_gain='bg' in sys.argv)
    if 'curr' in sys.argv:
        # curriculum on the prefix: the phase with n_ep=k
        # is identical to the task at N=k (ordered marks) —
        # the channel forms where the task is
        # known-formable, then extends to new marks with
        # continuous gradient
        ramp = [NFACTS // 8, NFACTS // 4, NFACTS // 2,
                NFACTS]
        pf = steps // len(ramp)
        hist, head = [], None
        for fi, n_ep in enumerate(ramp):
            print('=== phase %d/%d: n_ep=%d, %d steps ==='
                  % (fi + 1, len(ramp), n_ep, pf),
                  flush=True)
            tr = make_data(pf * 8, 1 + seed * 1000 + fi,
                           NFACTS, blocks, n_ep=n_ep,
                           pref=True)
            h_f, head = train(
                core, windows(tr, vocab, dev), vocab,
                dev, steps=pf, batch=8, seed=seed + fi,
                head=head, lam_open=lam_open)
            hist += h_f
            del tr
            if dev == 'cuda':
                torch.cuda.empty_cache()
    else:
        train_data = make_data(steps * 8, 1 + seed * 1000,
                               NFACTS, blocks)
        hist, head = train(
            core, windows(train_data, vocab, dev), vocab,
            dev,
            steps=steps, batch=8, seed=seed,
            lam_open=lam_open)
    print('train: %.3f -> %.3f   lam=%.3f   cap=%d'
          '   open=%d' % (
              hist[0], sum(hist[-10:]) / 10,
              core.scratchpad.lam.item(), core._mem_cap,
              lam_open), flush=True)
    reader(core, head, test, vocab, dev, blocks,
           nq=NFACTS)
    for name, b_ in (('mark', MARK), ('query', QRY),
                     ('emb', None)):
        target = None if b_ is None else \
            torch.tensor(
                [vocab[b_ + i] for i in range(NFACTS)],
                device=dev)
        oracle(core, head, test, vocab, dev,
               target, name)

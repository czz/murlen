"""Writing by distinction: trace if the position
is far from the traces already present.

The fence (surprise outliers in the window) starves
under uniform novelty: ~2-3 traces/window, half of
the facts never covered. Alternative: novelty is
measured AGAINST THE BUFFER — positions are scanned
in order and h[p] is written if its distance from
the nearest trace (buffer + already written in this
window) exceeds the threshold. Two candidate
thresholds, both from the data:

  'gap':   largest-gap of the window's minimum
           distances — splits 'redundant' from 'new'
  'scale': median of the mutual distances among
           buffer traces — 'new' = as distinct as
           the traces are from each other

python murlen/tests/check_distinction.py [cuda|cpu]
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
    K, PredictionHead, symbol_surprise)
from probe_density_n32 import (  # noqa: E402
    NFACTS, make_data, windows)
from probe_address_pressure import WIN  # noqa: E402


def fact_of(g, nfacts):
    nm = 2 * nfacts
    if g < nm:
        return g // 2
    return ((g - nm) // 2) % nfacts


def _gap(v):
    s = v.sort().values
    if s.numel() < 2 or (s[-1] - s[0]) <= 0:
        return None
    d = s[1:] - s[:-1]
    i = d.argmax().item()
    return float(s[i] + s[i + 1]) / 2


def select_by_distinction(h_b, mem_b, pad_b, mode):
    """row b: positions far from the traces (buffer
    + written in this window), in order."""
    hn = Fn.normalize(h_b, dim=-1)
    ref = [] if mem_b is None or mem_b.size(0) == 0 \
        else list(Fn.normalize(mem_b, dim=-1))
    pos = torch.nonzero(~pad_b).flatten().tolist()
    if mode == 'gap' and ref:
        base = torch.stack(ref)
        d = 1 - (hn[pos] @ base.T).max(1).values
        t = _gap(d)
    elif mode == 'scale' and len(ref) > 1:
        base = torch.stack(ref)
        sim = base @ base.T
        sim.fill_diagonal_(float('-inf'))
        t = float((1 - sim.max(1).values).median())
    else:
        t = None
    sel = torch.zeros(h_b.size(0), dtype=torch.bool,
                      device=h_b.device)
    for p in pos:
        if ref:
            d = 1 - float(max(
                (hn[p] * r).sum() for r in ref))
            if t is not None and d <= t:
                continue
        sel[p] = True
        ref.append(hn[p])
    return sel


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    seqs = make_data(4, 7, NFACTS, 60)
    all_syms = [list(range(0, 2000))]
    vocab, n = vocab_from_sequences(
        seqs[:2].tolist() + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K).to(dev)
    head = PredictionHead(
        max(vocab.values()) + 1,
        core.enc.tok.embedding_dim).to(dev)
    W = windows(seqs, vocab, dev)
    names = ('fence', 'gap', 'scale')
    z, mem = None, None
    coverage = {m: [set() for _ in range(seqs.shape[0])]
                for m in names}
    writes = {m: [0] * seqs.shape[0] for m in names}
    with torch.no_grad():
        for wi, (ids, pad) in enumerate(W):
            X, Y = ids[:, :-1], ids[:, 1:]
            z, h = core(X, pad[:, :-1], causal=True,
                        z0=z, mem0=mem)
            lo = head(h)
            s = symbol_surprise(lo, Y)
            sels = {
                'fence': core.scratchpad.select_values(
                    s, pad[:, :-1])}
            for mode in ('gap', 'scale'):
                sels[mode] = torch.stack([
                    select_by_distinction(
                        h[b],
                        mem[b] if mem else None,
                        pad[b, :-1], mode)
                    for b in range(h.size(0))])
            mem = core.annotate(h, s, pad[:, :-1])
            for b in range(seqs.shape[0]):
                for mode in names:
                    for p in sels[mode][b].nonzero(
                            ).flatten().tolist():
                        f = fact_of(
                            wi * WIN + p, NFACTS)
                        coverage[mode][b].add(f)
                        writes[mode][b] += 1
            print('window %2d | writes '
                  'fence=%s gap=%s scale=%s | '
                  'coverage /32 fence=%s '
                  'gap=%s scale=%s' % (
                      wi,
                      [writes['fence'][b] for b in range(4)],
                      [writes['gap'][b] for b in range(4)],
                      [writes['scale'][b] for b in range(4)],
                      [len(c) for c in coverage['fence']],
                      [len(c) for c in coverage['gap']],
                      [len(c) for c in coverage['scale']]),
                  flush=True)

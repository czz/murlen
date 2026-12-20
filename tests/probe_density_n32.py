"""N=32 at full density: ~60 reads per fact.

probe_scaling_n32: at N=32 the reader stays flat with
~15 reads/fact per episode — the hypothesis is that the
constraint is density per address (at N=8 it takes
~63). Here same task, same facts, but the queries
arrive ~60 times per fact: L=3904, 16 windows.

If the reader arises -> confirmed: the wall is
density per address, and replay in sleep must
become dense re-querying (new queries on the
same facts), not verbatim re-reading.
If it stays flat -> the wall is not density alone:
interference among addresses at large N.

Memory note: a 16-window episode holds ~1GB
of activations per window -> step with gradient
checkpointing (identical math, activations
recomputed in backward). Vectorized numpy data:
no GB-sized lists.

Verified (check_scratchpad_capacity): the traces of
window 0 survive all 16 — MEM_CAP=256
does not expel the marks.

python murlen/tests/probe_density_n32.py [cuda|cpu] [reads]
"""
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           tensorize)
import universes_beyond_window as U  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from probe_address_pressure import (  # noqa: E402
    JUN, NVAL, MARK, QRY, ANS,
    MAX_FACTS, WIN)

NFACTS, READS = 32, 60


def make_data(n, seed, nfacts, reads):
    """Like probe_address_pressure.make_data but vectorized
    and with `reads` queries per fact. -> ndarray (n,L)."""
    r = np.random.RandomState(seed)
    vals = r.randint(0, NVAL, (n, nfacts))
    nm = 2 * nfacts
    s = np.empty((n, nm + reads * nfacts * 2),
                 dtype=np.int64)
    s[:, :nm:2] = MARK + np.arange(nfacts)
    s[:, 1:nm:2] = ANS + vals
    qi = np.tile(np.arange(nfacts), reads)
    s[:, nm::2] = QRY + qi
    s[:, nm + 1::2] = JUN + vals[:, qi]
    return s


def windows(seqs, vocab, dev):
    """seqs ndarray (B,L) -> windows of WIN symbols."""
    out = []
    for a in range(0, seqs.shape[1], WIN):
        ids, pad = tensorize(
            seqs[:, a:a + WIN].tolist(), vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


# --- step with gradient checkpointing ---
# the graph of one window weighs ~1GB; recomputing it in
# backward is identical in math (RNG preserved)

def _step_checkpoint(core, head, opt, W, sel, dev, stat=None):
    z, mem, loss = None, None, 0.
    for ids, pad in W:
        X, Y = ids[sel, :-1], ids[sel, 1:]
        z, h = checkpoint(
            lambda x, p, zi, mi: core(
                x, p, causal=True, z0=zi, mem0=mi),
            X, pad[sel, :-1], z, mem,
            use_reentrant=False)
        lo = head(h)
        loss = loss + U._ce(lo, Y)
        mem = core.annotate(h, symbol_surprise(lo, Y),
                            pad[sel, :-1])
    opt.zero_grad()
    loss.backward()
    ng = nn.utils.clip_grad_norm_(
        list(core.parameters()) +
        list(head.parameters()), 1.)
    if torch.isfinite(ng):
        opt.step()
    else:
        opt.zero_grad()
        if stat is not None:
            stat[0] += 1
    return loss.item()


U.step = _step_checkpoint


@torch.no_grad()
def reader(core, head, test, vocab, dev):
    """'first' occurrence CE per ablation — a copy of
    probe_address_pressure.reader with windows of
    their own length."""
    core.eval()
    jun = torch.tensor([vocab[JUN + i]
                         for i in range(NVAL)], device=dev)
    qry = torch.tensor([vocab[QRY + i]
                        for i in range(MAX_FACTS)],
                       device=dev)
    W = windows(test, vocab, dev)
    z, mem, states = None, None, []
    for ids, pad in W:
        X, Y = ids[:, :-1], ids[:, 1:]
        states.append((z, mem))
        z, h = core(X, pad[:, :-1], causal=True,
                    z0=z, mem0=mem)
        mem = core.annotate(h, symbol_surprise(
            head(h), Y), pad[:, :-1])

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
        tot = {'junctions': 0., 'first': 0.}
        cnt = {'junctions': 0, 'first': 0}
        for wi, (ids, pad) in enumerate(W):
            if wi == 0:
                continue
            X, Y = ids[:, :-1], ids[:, 1:]
            z_in, mem_in = states[wi]
            if name == 'no-z':
                z_in = None
            elif name == 'emptied':
                mem_in = None
            elif name == 'episode-1':
                mem_in = [mem_in[(b + 1) % len(mem_in)]
                          for b in range(len(mem_in))]
            _, h = core(X, pad[:, :-1], causal=True,
                        z0=z_in, mem0=mem_in)
            lo = head(h)
            sel_all, sel_first = masks(X, Y)
            for et, sel in (('junctions', sel_all),
                            ('first', sel_first)):
                if sel.any():
                    tot[et] += nn.functional.cross_entropy(
                        lo[sel], Y[sel]).item() \
                        * sel.sum().item()
                    cnt[et] += sel.sum().item()
        chance = torch.log(torch.tensor(float(NVAL))).item()
        print('reader %-10s junctions %.3f  first %.3f'
              '  (n=%d/%d, chance %.3f)' % (
                  name,
                  tot['junctions'] / max(cnt['junctions'], 1),
                  tot['first'] / max(cnt['first'], 1),
                  cnt['junctions'], cnt['first'], chance),
              flush=True)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    reads = int(sys.argv[2]) if len(sys.argv) > 2 \
        else READS
    steps = 2000
    print('=== N=%d reads/fact=%d steps=%d ==='
          % (NFACTS, reads, steps), flush=True)
    test = make_data(64, 2, NFACTS, reads)
    t0 = make_data(8, 9, NFACTS, reads)
    all_syms = [list(range(0, JUN + NVAL + 2))]
    vocab, n = vocab_from_sequences(
        t0.tolist() + test.tolist() + all_syms)
    torch.manual_seed(0)
    core = MM.MultiUniverse(n, K=K)
    train_data = make_data(steps * 8, 1, NFACTS, reads)
    W = windows(train_data, vocab, dev)
    del train_data
    hist, head = train(
        core, W, vocab, dev, steps=steps, batch=8)
    print('train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    reader(core, head, test, vocab, dev)

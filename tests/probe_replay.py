"""Replay in sleep: the gateway+hypothalamus cycle on the N=32 wall.

probe_scaling_n32: at N=32 (~15 reads/fact per episode)
the addressed reader stays flat at 2000 steps on fresh
data. Question: the wake/sleep cycle of the organs —
days lived in eval, nights with replay of the episodes
archived in training — does it accumulate per-fact exposure
and light up the channel where the single pass fails?

A) control: 2000 steps on fresh data (flat baseline).
B) cycle: 8 days of [wake: 8 episodes lived in eval,
   mem0 carried, gateway.wake on the windows] + [night:
   sleep — episodes of the day + replay from the Store,
   steps divided by number of sequences]. Same 2000 total steps.

If B << A on the first occurrences -> cumulated exposure
via replay is enough; if both flat -> the constraint is the
per-episode density and replay must be rethought.

python murlen/tests/probe_replay.py [cuda|cpu] [b] [verbatim|interrogate|rebind|rebind-train|combined|combined-bg]

`rebind-train` keeps the material verbatim and renames the
alphabet inside the training loop instead — fresh bijections
at every step, the same across the windows of a row (state
carries over): content cannot be memorised even within one
night, the pressure the static-material modes cannot give.
`combined` adds the bootstrapped channel that already broke
the N=32 wall in check_decode (pair-indexed writing, symbol
value format, lam starting open): pressure that forces
retrieval meeting a channel that can actually form.
"""
import os
import random
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           tensorize, PredictionHead)
from murlen.store import Store  # noqa: E402
from murlen.gateway import Gateway  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    K, train, symbol_surprise)
from probe_address_pressure import (  # noqa: E402
    make_data, reader, JUN, NVAL, WIN, MAX_FACTS)

DAYS, DAY_STEPS, EP_DAY = 8, 250, 8
TOT_STEPS = DAYS * DAY_STEPS


def scaled_blocks(nfacts):
    """Beyond the default ranges the symbols would collide:
    disjoint blocks, same rule as check_decode."""
    if nfacts <= MAX_FACTS:
        return None
    MARK = 1000
    QRY = MARK + nfacts + 10
    ANS = QRY + nfacts + 10
    return (MARK, QRY, ANS, ANS + NVAL + 10)


def windows(seqs, vocab, dev):
    """Like probe_address_pressure.windows but on the
    sequences' own length (days 1024, replay ~256):
    no all-padding windows."""
    L = max(len(s) for s in seqs)
    out = []
    for a in range(0, L, WIN):
        ids, pad = tensorize(
            [s[a:a + WIN] for s in seqs], vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


@torch.no_grad()
def wake(core, gw, head, seqs, vocab, dev, mem0=None):
    """The day: windows lived in eval, the scratchpad
    carries across windows (mem0), the windows that write
    traces become episodes of the day. -> final mem."""
    mem = mem0
    for ids, pad in windows(seqs, vocab, dev):
        X, Y = ids[:, :-1], ids[:, 1:]
        _, h = core(X, pad[:, :-1], causal=True,
                    mem0=mem)
        surprise = symbol_surprise(head(h), Y)
        mem = core.annotate(h, surprise, pad[:, :-1])
        gw.wake(X, surprise, pad[:, :-1],
                core.scratchpad)
    return mem


@torch.no_grad()
def probe_loss(core, head, seqs, vocab, dev):
    """Mean next-symbol CE on fixed probe episodes, state
    carried across windows — the per-type decomposition of
    the night loss: if the aggregate rise were interference,
    the full-density probe must rise BY ITSELF; if it is
    composition, both probes stay flat."""
    was_training = core.training
    core.eval()
    z, mem = None, None
    tot, cnt = 0., 0
    for ids, pad in windows(seqs, vocab, dev):
        X, Y = ids[:, :-1], ids[:, 1:]
        z, h = core(X, pad[:, :-1], causal=True,
                    z0=z, mem0=mem)
        lo = head(h)
        mem = core.annotate(h, symbol_surprise(lo, Y),
                            pad[:, :-1])
        ce = torch.nn.functional.cross_entropy(
            lo.reshape(-1, lo.size(-1)), Y.reshape(-1),
            reduction='none')
        mask = ~pad[:, 1:].reshape(-1)
        tot += ce[mask].sum().item()
        cnt += mask.sum().item()
    if was_training:
        core.train()
    return tot / max(1, cnt)


def sleep(core, gw, head, seqs, replay, vocab, dev,
          steps, batch=8, rebind=False):
    """The minimal night: first the episodes of the day,
    then the replay from the Store; the steps are divided
    by number of sequences — no chosen weight."""
    n_g, n_r = len(seqs), len(replay)
    p_g = round(steps * n_g / (n_g + n_r)) if n_r \
        else steps
    hist = []
    if p_g:
        h, head = train(
            core, windows(seqs, vocab, dev), vocab,
            dev, steps=p_g, batch=batch, head=head,
            rebind=rebind)
        hist += h
    if n_r and steps - p_g:
        h, head = train(
            core, windows(replay, vocab, dev), vocab,
            dev, steps=steps - p_g, batch=batch,
            head=head, rebind=rebind)
        hist += h
    return hist, head


NF, BLOCKS, CAP = 32, None, None
NEWF = 16
STABLE = 'stable' in sys.argv


def arm(core_maker, vocab, dev):
    """A) control: one pass of 2000 fresh steps."""
    core = core_maker()
    test = make_data(64, 2, NF, BLOCKS, stable=STABLE)
    trn = make_data(TOT_STEPS * 8, 1, NF, BLOCKS)
    hist, head = train(
        core, windows(trn, vocab, dev), vocab, dev,
        steps=TOT_STEPS, batch=8)
    print('A train: %.3f -> %.3f' % (
        hist[0], sum(hist[-10:]) / 10), flush=True)
    reader(core, head, test, vocab, dev, BLOCKS, nq=NF)


def arm_cycle(core_maker, vocab, dev, tmp, mode='verbatim'):
    """B) days of wake + nights with replay. `mode` picks the
    shape of the replay material (gateway.sleep): verbatim
    episodes or re-interrogated suffixes."""
    core = core_maker().to(dev).eval()
    st = Store(str(tmp / 'episodes.jsonl'))
    gw = Gateway(st)
    test = make_data(64, 2, NF, BLOCKS, stable=STABLE)
    head = PredictionHead(
        max(vocab.values()) + 1,
        core.enc.tok.embedding_dim).to(dev)
    gw_mode = 'verbatim' if mode in (
        'rebind-train', 'combined', 'combined-bg') else mode
    rb = mode in ('rebind-train', 'combined', 'combined-bg')
    # rbdecay: pressure full for the first half of the days
    # (the retrieval circuit forms where weights cannot
    # help), then decaying linearly to zero — a growing
    # share of sequences passes verbatim and the weights
    # may absorb what the channel made predictable. The
    # emptied ablation is the migration measure: if facts
    # consolidate semantically it must FALL.
    decay = 'rbdecay' in sys.argv
    mem = None
    # curriculum: the world itself gets richer — the episodes
    # of the day use a growing ordered prefix of the facts
    # (same ramp as check_decode: each day is the exact task
    # at that size inside the same symbol space)
    ramp = [max(1, NF // 8), NF // 4, NF // 2, NF] \
        if 'curr' in sys.argv else None
    # life: the world expands in the last quarter of the days —
    # NEWF facts never seen before enter the day episodes. The
    # eval then measures the two memories separately: old facts
    # (consolidated — emptied should cost little) vs new facts
    # (episodic only — emptied should destroy the answers)
    life = 'life' in sys.argv
    # sparse<K>: in the final phase each episode carries a
    # random subset of K facts instead of all — natural
    # occurrence frequency: a fact does not appear in every
    # episode, and migration must pay the density cost
    sparse = next((int(a[6:]) for a in sys.argv
                   if a.startswith('sparse')), None)
    # fixed probe batches for the interference decomposition
    p_small = make_data(4, 77, NF, BLOCKS,
                        n_ep=max(1, NF // 8), pref=True,
                        stable=STABLE)
    p_full = make_data(4, 78, NF, BLOCKS, stable=STABLE)
    for g in range(DAYS):
        n_ep = ramp[min(g * len(ramp) // DAYS,
                        len(ramp) - 1)] if ramp else None
        pref = True
        if sparse and n_ep == NF:
            n_ep, pref = sparse, False
        ids = list(range(NF + NEWF)) \
            if life and g >= DAYS - DAYS // 4 else None
        day = make_data(EP_DAY, 10 + g, NF, BLOCKS,
                        n_ep=n_ep, pref=pref, stable=STABLE,
                        ids=ids)
        mem = wake(core, gw, head, day,
                   vocab, dev, mem0=mem)
        replay = gw.sleep(replay=gw_mode)
        # rcap<N>: replay subsampled to at most N episodes a
        # night — per-episode exposure stays constant as the
        # archive grows, separating dilution (fixed budget
        # over an ever-growing archive) from interference
        rcap = next((int(a[4:]) for a in sys.argv
                     if a.startswith('rcap')), None)
        if rcap and len(replay) > rcap:
            replay = random.sample(replay, rcap)
        rbp = rb
        if rb and decay:
            half = DAYS // 2
            rbp = 1. if g < half else max(
                0., 1. - (g - half + 1) / (DAYS - half))
        hist, head = sleep(
            core, gw, head, day, replay, vocab,
            dev, steps=DAY_STEPS, rebind=rbp)
        ls = probe_loss(core, head, p_small, vocab, dev)
        lf = probe_loss(core, head, p_full, vocab, dev)
        print('day %d: archive=%d episodes, '
              'replay=%d, loss %.3f -> %.3f%s%s'
              ' probe-small=%.3f probe-full=%.3f' % (
                  g, len(st.active('episode')),
                  len(replay), hist[0],
                  sum(hist[-10:]) / 10,
                  ' n_ep=%d' % n_ep if n_ep else '',
                  ' rbp=%.2f' % rbp if decay else '',
                  ls, lf),
              flush=True)
    if life:
        nq = NF + NEWF
        for label, ids in (('OLD', list(range(NF))),
                           ('NEW', list(range(NF, NF + NEWF)))):
            print('--- eval %s facts ---' % label, flush=True)
            reader(core, head,
                   make_data(64, 2, NF, BLOCKS, stable=STABLE,
                             ids=ids),
                   vocab, dev, BLOCKS, nq=nq)
    else:
        reader(core, head, test, vocab, dev, BLOCKS, nq=NF)


if __name__ == '__main__':
    random.seed(0)
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    tmp = tempfile.TemporaryDirectory()
    NF = next((int(a[1:]) for a in sys.argv
               if a[:1] == 'n' and a[1:].isdigit()), 32)
    CAP = next((int(a[3:]) for a in sys.argv
                if a.startswith('cap')), None)
    DAYS = next((int(a[4:]) for a in sys.argv
                 if a.startswith('days')), DAYS)
    TOT_STEPS = DAYS * DAY_STEPS
    BLOCKS = scaled_blocks(
        NF + (NEWF if 'life' in sys.argv else 0))
    jun_end = (BLOCKS[3] if BLOCKS else JUN) + NVAL + 2
    t0 = make_data(8, 9, NF, BLOCKS, stable=STABLE)
    allsyms = [list(range(0, jun_end))]
    vocab, n = vocab_from_sequences(
        t0 + make_data(64, 2, NF, BLOCKS, stable=STABLE) + allsyms)
    print('N=%d facts, cap=%s' % (NF, CAP), flush=True)

    mode = sys.argv[3] if len(sys.argv) > 3 else 'verbatim'

    def maker():
        torch.manual_seed(0)
        # combined: the bootstrapped channel that already broke
        # the N=32 wall in check_decode (pair-indexed writing,
        # symbol value format — lam starts at 1.0) meeting the
        # rebind pressure that makes weights insufficient.
        # combined-bg: same, with branch gains against the
        # residual-stream explosion that froze combined at
        # day ~4-5 (measured in the explosion.pt dissection)
        if mode == 'combined':
            return MM.MultiUniverse(n, K=K, pair=True,
                                    symbol=True, mem_cap=CAP)
        if mode == 'combined-bg':
            return MM.MultiUniverse(n, K=K, pair=True,
                                    symbol=True, mem_cap=CAP,
                                    branch_gain=True)
        return MM.MultiUniverse(n, K=K)
    if len(sys.argv) < 3 or sys.argv[2] != 'b':
        print('=== A) control: 2000 fresh steps ===',
              flush=True)
        arm(maker, vocab, dev)
    print('=== B) cycle: %d days x %d steps, replay=%s ===' % (
        DAYS, DAY_STEPS, mode), flush=True)
    arm_cycle(maker, vocab, dev, Path(tmp.name), mode=mode)

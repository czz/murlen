"""The first active organism: reading with selective re-reading.

Every measurement of the series points to the same law: a
memory system learns only where the alternatives fail, and
the rate is exposure at unpredictable positions. Passive
text rarely provides them — the channel receives no
gradient, weight consolidation is starved (probe_reader_long,
probe_consolidation). The measured cure cannot come from the
text: it must come from BEHAVIOUR. The minimal honest
behaviour: choosing what to re-read.

The organism: a wake/sleep cycle on real books (character
level). The day is reading new pieces in eval, state carried
across windows, pieces that leave traces archived by the
gateway. The night trains on the day's pieces plus replay —
and the replay selection is the arm:

- passive:   no replay — the control of the flat series
- uniform:   replay of random episodes (density blind)
- selective: replay of the episodes with the HIGHEST current
             loss, re-scored every night — re-read what is
             still not understood, the behavioural source of
             density at unpredictable positions
- recency:   replay of the most recent episodes — the null
             hypothesis for selective, whose current-loss
             ranking mostly picks what was lived today simply
             because it is not memorised yet. If recency ties
             selective, the intelligent selection is dead and
             the truth is re-read the recent

Endpoints, both honest. (1) held-out loss on never-seen
continuations of the same books: does selective re-reading
improve learning efficiency at equal compute? (2) reuse
positions: positions in the held-out pieces whose G-symbol
context appeared anywhere in the material read during the
cycle — there, knowing what comes next is knowledge of the
corpus, exactly what consolidation should deliver; measured
against novel positions, intact and emptied.

python murlen/tests/probe_active_reading.py [cuda|cpu] [passive|uniform|selective] [days<N>]
"""
import os
import random
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           tensorize, PredictionHead, PAD_ID)
from murlen.store import Store  # noqa: E402
from murlen.gateway import Gateway  # noqa: E402
from universes_beyond_window import (  # noqa: E402
    train, symbol_surprise)
from universes_book import books  # noqa: E402

L, WIN = 1024, 256
DAYS, DAY_STEPS, EP_DAY = 10, 200, 12
RCAP = 32
LANG = 'en'


def windows(seqs, vocab, dev):
    out = []
    Ll = max(len(s) for s in seqs)
    for a in range(0, Ll, WIN):
        ids, pad = tensorize(
            [s[a:a + WIN] for s in seqs], vocab, WIN)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def windows_ids(seqs, dev):
    """Episodes are stored as vocabulary ids, not raw
    symbols: pad them directly, no lookup."""
    out = []
    Ll = max(len(s) for s in seqs)
    for a in range(0, Ll, WIN):
        rows, pads = [], []
        for s in seqs:
            w = s[a:a + WIN]
            row = list(w) + [PAD_ID] * (WIN - len(w))
            rows.append(row[:WIN])
            pads.append([False] * len(w) +
                        [True] * (WIN - len(w)))
        out.append((torch.tensor(rows, dtype=torch.long,
                                 device=dev),
                    torch.tensor(pads, dtype=torch.bool,
                                 device=dev)))
    return out


@torch.no_grad()
def read(core, head, seqs, vocab, dev, mem0=None, gw=None,
         already_ids=False):
    """The day: pieces read in eval, state carried, mean CE
    per piece (its current surprise) — the signal the
    selective behaviour uses. With a gateway, the windows
    that leave traces become episodes of the day."""
    core.eval()
    mem = mem0
    per_seq = [0.] * len(seqs)
    cnt = [0] * len(seqs)
    W = (windows_ids(seqs, dev) if already_ids
         else windows(seqs, vocab, dev))
    for ids, pad in W:
        X, Y = ids[:, :-1], ids[:, 1:]
        _, h = core(X, pad[:, :-1], causal=True, mem0=mem)
        lo = head(h)
        su = symbol_surprise(lo, Y)
        ce = nn.functional.cross_entropy(
            lo.reshape(-1, lo.size(-1)), Y.reshape(-1),
            reduction='none').reshape(Y.shape)
        mem = core.annotate(h, su, pad[:, :-1])
        if gw is not None:
            gw.wake(X, su, pad[:, :-1], core.scratchpad)
        for b in range(X.size(0)):
            m = ~pad[b, 1:]
            per_seq[b] += ce[b][m].sum().item()
            cnt[b] += int(m.sum())
    return mem, [t / max(1, c) for t, c in zip(per_seq, cnt)]


@torch.no_grad()
def rescore(core, head, seqs, vocab, dev):
    """Current mean CE per episode, fresh state: what the
    organism still does not understand, measured now."""
    if not seqs:
        return []
    _, per = read(core, head, seqs, vocab, dev,
                  already_ids=True)
    return per


@torch.no_grad()
def heldout(core, head, seqs, vocab, dev):
    core.eval()
    tot, n = 0., 0
    for ids, pad in windows(seqs, vocab, dev):
        X, Y = ids[:, :-1], ids[:, 1:]
        _, h = core(X, pad[:, :-1], causal=True)
        lo = head(h)
        m = ~pad[:, 1:]
        tot += nn.functional.cross_entropy(
            lo.reshape(-1, lo.size(-1)), Y.reshape(-1),
            reduction='none').reshape(Y.shape)[m].sum().item()
        n += int(m.sum())
    return tot / max(1, n)


def reuse_eval(core, head, held, history, vocab, dev, G=16):
    """The memory-consolidation endpoint. A position in the
    held-out pieces is a REUSE position if its G-symbol
    context appeared anywhere in the material read during
    the cycle: there, knowing what comes next is knowledge
    of the corpus — exactly what consolidation should
    deliver. Measured emptied (weights only — within-piece
    traces removed) and intact (the organism as it reads).
    Within-piece reuse is too rare in natural text to be
    measurable (0-26 positions per piece); reuse against the
    reading history is the memory-relevant situation."""
    # two discriminants at once. Epoch: which period of the
    # cycle the context comes from — anti-forgetting predicts
    # passive good only on late, replay arms good everywhere.
    # Consistency: at 20% of reuse positions the continuation
    # in eval differs from the one seen in training (clash) —
    # there memorised confidence is a trap, and high CE is
    # entrenchment, not missing knowledge; at consistent
    # positions corpus knowledge must help instead.
    third = max(1, len(history) // 3)
    ep_sets, ep_conts = [], []
    for e in range(3):
        ss = set()
        cc = {}
        for s in history[e * third:(e + 1) * third]:
            for q in range(G, len(s)):
                key = tuple(s[q - G:q])
                ss.add(key)
                cc.setdefault(key, set()).add(s[q])
        ep_sets.append(ss)
        ep_conts.append(cc)
    core.eval()
    out = {}
    for name in ('intact', 'emptied'):
        agg = {}
        for cls in ('early', 'mid', 'late'):
            for cs in ('cons', 'clash'):
                agg['%s-%s' % (cls, cs)] = [0., 0]
        agg['novel'] = [0., 0]
        for s in held:
            mem = None
            for wi, (ids, pad) in enumerate(
                    windows([s], vocab, dev)):
                X, Y = ids[:, :-1], ids[:, 1:]
                m_in = None if name == 'emptied' else mem
                _, h = core(X, pad[:, :-1], causal=True,
                            mem0=m_in)
                lo = head(h)
                su = symbol_surprise(lo, Y)
                if name == 'intact':
                    mem = core.annotate(h, su, pad[:, :-1])
                ce = nn.functional.cross_entropy(
                    lo.reshape(-1, lo.size(-1)),
                    Y.reshape(-1),
                    reduction='none').reshape(Y.shape)
                for p in range(Y.size(1)):
                    q = wi * WIN + p + 1
                    if q >= len(s) or pad[0, p + 1]:
                        continue
                    cls = 'novel'
                    if q >= G:
                        key = tuple(s[q - G:q])
                        for e, nm in enumerate(
                                ('early', 'mid', 'late')):
                            if key in ep_sets[e]:
                                cs = 'cons' if s[q] in \
                                    ep_conts[e].get(
                                        key, set()) else 'clash'
                                cls = '%s-%s' % (nm, cs)
                                break
                    agg[cls][0] += ce[0, p].item()
                    agg[cls][1] += 1
        out[name] = {k: (v[0] / max(1, v[1]), v[1])
                     for k, v in agg.items()}
    return out


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    mode = sys.argv[2] if len(sys.argv) > 2 else 'selective'
    days = next((int(a[4:]) for a in sys.argv
                 if a.startswith('days')), DAYS)
    seed = next((int(a[4:]) for a in sys.argv
                 if a.startswith('seed')), 0)
    r = random.Random(seed)
    texts = books(per_language=80, seed=0)[LANG]
    # episodes are pieces of the book; held-out continuation
    # never seen in the cycle
    all_pieces = []
    for t in texts:
        for a in range(0, len(t) - L, L):
            all_pieces.append([ord(c) for c in t[a:a + L]])
    r.shuffle(all_pieces)
    n_held = 16
    held, pool = all_pieces[:n_held], all_pieces[n_held:]
    print('material: %d pieces of %d chars, %d held-out' % (
        len(pool), L, n_held), flush=True)

    vocab, nv = vocab_from_sequences(pool + held)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(nv, K=3, pair=True, symbol=True,
                            mem_cap=1024, branch_gain=True)
    core.to(dev).eval()
    head = PredictionHead(nv, core.enc.tok.embedding_dim).to(dev)
    tmp = tempfile.TemporaryDirectory()
    st = Store(str(Path(tmp.name) / 'episodes.jsonl'))
    gw = Gateway(st)

    print('=== active reading: %d days, mode=%s seed=%d ==='
          % (days, mode, seed), flush=True)
    mem = None
    cursor = 0
    birth = {}
    for g in range(days):
        day = pool[cursor:cursor + EP_DAY]
        cursor += EP_DAY
        mem, surp = read(core, head, day, vocab, dev,
                         mem0=mem, gw=gw)
        replay_all = gw.sleep(replay='verbatim')
        for ep in replay_all:
            birth.setdefault(tuple(ep), g)
        rs = random.Random(1000 + g)
        if mode == 'passive':
            replay = []
        elif mode == 'uniform':
            replay = rs.sample(
                replay_all, min(RCAP, len(replay_all)))
        elif mode == 'recency':
            replay = replay_all[-RCAP:]
        else:
            cand = rs.sample(
                replay_all, min(4 * RCAP, len(replay_all))) \
                if len(replay_all) > 4 * RCAP else replay_all
            scored = rescore(core, head, cand, vocab, dev)
            order = sorted(range(len(cand)),
                           key=lambda i: -scored[i])
            replay = [cand[i] for i in order[:RCAP]]
        ages = [g - birth.get(tuple(ep), g) for ep in replay]
        n_today = sum(1 for a in ages if a == 0)
        n_recent = sum(1 for a in ages if 1 <= a <= 2)
        n_old = sum(1 for a in ages if a >= 3)
        n_g, n_r = len(day), len(replay)
        p_g = round(DAY_STEPS * n_g / max(1, n_g + n_r))
        hist = []
        if p_g:
            h, head = train(core, windows(day, vocab, dev),
                            vocab, dev, steps=p_g, batch=8,
                            head=head, seed=g)
            hist += h
        if n_r and DAY_STEPS - p_g:
            h, head = train(
                core, windows_ids(replay, dev), vocab,
                dev, steps=DAY_STEPS - p_g, batch=8,
                head=head, seed=g)
            hist += h
        print('day %d: archive=%d, replay=%d, loss %.3f '
              '-> %.3f, wake-surprise %.3f, replay-age '
              'today/recent/old=%d/%d/%d' % (
                  g, len(st.active('episode')), n_r,
                  hist[0], sum(hist[-10:]) / 10,
                  sum(surp) / len(surp),
                  n_today, n_recent, n_old), flush=True)

    print('held-out loss: %.3f' % heldout(
        core, head, held, vocab, dev), flush=True)
    ru = reuse_eval(core, head, held, pool[:days * EP_DAY],
                    vocab, dev)
    for nm in ('intact', 'emptied'):
        print('reuse[%s]:' % nm, flush=True)
        for cls in ('early-cons', 'early-clash',
                    'mid-cons', 'mid-clash',
                    'late-cons', 'late-clash', 'novel'):
            if cls in ru[nm]:
                v, n = ru[nm][cls]
                print('  %-11s %.3f  (n=%d)' % (cls, v, n),
                      flush=True)
    mp = '/tmp/active_model_%s_seed%d.pt' % (mode, seed)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab}, mp)
    print('model saved: %s' % mp, flush=True)


if __name__ == '__main__':
    main()

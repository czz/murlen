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

The `cont` flag moves the organism to continuous reading:
pieces in book order from the long novels instead of
shuffled Wikijunior — one uninterrupted stream, state
carried throughout, evaluation on the never-read
continuation with the state at the end of the cycle
(intact) or without it (emptied). Reuse positions are
classified by the DISTANCE of the last occurrence of their
context — near (within scratchpad range) is where the trace
is the only path before consolidation, far is weights-only
and acts as control. Measured within-stream density in the
novels: ~1.5% of positions at G=16 within 8k chars.

python murlen/tests/probe_active_reading.py [cuda|cpu] [passive|uniform|selective|recency] [days<N>] [seed<N>] [cont]
"""
import glob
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


def reuse_eval_stream(core, head, train_seqs, eval_seqs,
                      vocab, dev, mem_final, G=16):
    """Continuous-reading memory evaluation. The eval pieces
    are the never-read continuation of the training stream,
    read in order with the state at the end of the cycle
    (intact) or with none (emptied). Every position is
    classified by the distance of the last occurrence of its
    G-symbol context — near (<=2k, inside scratchpad range)
    is where the trace is the only path, far (>8k) is
    weights-only control — and by continuation consistency:
    at clash positions memory is a trap, at cons positions
    it is a resource."""
    stream = []
    for s in train_seqs + eval_seqs:
        stream += list(s)
    ntr = sum(len(s) for s in train_seqs)
    # one pass over the stream: class of every eval position
    cls_at = {}
    last = {}
    for q in range(G, len(stream)):
        key = tuple(stream[q - G:q])
        if q >= ntr and key in last:
            d = q - last[key]
            dm = 'near' if d <= 2048 else \
                ('mid' if d <= 8192 else 'far')
            cs = 'cons' if stream[q] == stream[last[key]] \
                else 'clash'
            cls_at[q] = '%s-%s' % (dm, cs)
        last[key] = q
    core.eval()
    out = {}
    # eval pieces are read one at a time (B=1): the memory of the
    # cycle is batched over the day's parallel streams and forward
    # would silently discard it (len(mem0) != B). Row 0 is the
    # coherent single-stream chain — across the days it read the
    # first piece of every day
    mem0_row = [mem_final[0]] if mem_final else None
    for name in ('intact', 'emptied'):
        mem = [mem0_row[0].clone()] if (
            name == 'intact' and mem0_row) else None
        agg = {}
        base = ntr
        for s in eval_seqs:
            for wi, (ids, pad) in enumerate(
                    windows([s], vocab, dev)):
                X, Y = ids[:, :-1], ids[:, 1:]
                _, h = core(X, pad[:, :-1], causal=True,
                            mem0=mem)
                lo = head(h)
                su = symbol_surprise(lo, Y)
                mem = core.annotate(h, su, pad[:, :-1])
                ce = nn.functional.cross_entropy(
                    lo.reshape(-1, lo.size(-1)),
                    Y.reshape(-1),
                    reduction='none').reshape(Y.shape)
                for p in range(Y.size(1)):
                    q = base + wi * WIN + p + 1
                    if q >= len(stream) or pad[0, p + 1]:
                        continue
                    cls = cls_at.get(q, 'novel')
                    if cls not in agg:
                        agg[cls] = [0., 0]
                    agg[cls][0] += ce[0, p].item()
                    agg[cls][1] += 1
            base += len(s)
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
    cont = 'cont' in sys.argv
    hkey = 'hkey' in sys.argv
    dense = 'dense' in sys.argv
    ctxk = 'ctxk' in sys.argv
    memcarry = 'memcarry' in sys.argv
    r = random.Random(seed)
    if cont:
        # continuous reading: pieces in book order from the
        # long novels — one uninterrupted stream; training on
        # the first part, evaluation on the continuation
        all_pieces = []
        for f in sorted(glob.glob(os.path.expanduser(
                '~/ncm-lab/libri_lunghi/*.txt'))):
            t = open(f, encoding='utf-8',
                     errors='replace').read()
            for a in range(0, len(t) - L, L):
                all_pieces.append(
                    [ord(c) for c in t[a:a + L]])
        n_held = 16
        ntrain = days * EP_DAY
        pool = all_pieces[:ntrain]
        # pinned far ahead of any arm's reading span: arms
        # of different lengths stay comparable
        held = all_pieces[1000:1000 + n_held]
        print('material: continuous stream, %d training '
              'pieces then %d continuation pieces' % (
                  len(pool), len(held)), flush=True)
    else:
        texts = books(per_language=80, seed=0)[LANG]
        # episodes are pieces of the book; held-out
        # continuation never seen in the cycle
        all_pieces = []
        for t in texts:
            for a in range(0, len(t) - L, L):
                all_pieces.append([ord(c) for c in t[a:a + L]])
        r.shuffle(all_pieces)
        n_held = 16
        held, pool = all_pieces[:n_held], all_pieces[n_held:]
        print('material: %d pieces of %d chars, %d held-out'
              % (len(pool), L, n_held), flush=True)

    vocab, nv = vocab_from_sequences(pool + held)
    torch.manual_seed(seed)
    # hkey: h-keyed traces with symbol values — the pair key
    # saturates on character text (few hundred bigrams cover
    # everything, no event addressing); the non-pair key is the
    # state that predicted, the value the symbol — the value
    # format measured decisive in check_decode, never tried on
    # text before
    core = MM.MultiUniverse(nv, K=3, pair=not hkey, symbol=True,
                            mem_cap=1024, branch_gain=True,
                            dense=dense, ctxk=ctxk)
    # memcarry: the night is continuous re-reading — memory
    # spans training steps, so repetitions of the material
    # train the channel at real distances
    core._mem_carry = memcarry
    core.to(dev).eval()
    head = PredictionHead(nv, core.enc.tok.embedding_dim).to(dev)
    tmp = tempfile.TemporaryDirectory()
    st = Store(str(Path(tmp.name) / 'episodes.jsonl'))
    gw = Gateway(st)

    print('=== active reading: %d days, mode=%s seed=%d ==='
          % (days, mode, seed), flush=True)
    ckptevery = next((int(a[9:]) for a in sys.argv
                      if a.startswith('ckptevery')), 0)
    mem = None
    cursor = 0
    birth = {}
    for g in range(days):
        day = pool[cursor:cursor + EP_DAY]
        cursor += EP_DAY
        if cont:
            # continuous reading is ONE stream: pieces read in
            # sequence, memory chained across the whole day —
            # batching them would fragment the episode into 12
            # parallel streams that never share state, and the
            # eval stream memory would cover only every 12th
            # piece. Reading is no-grad: the cost is small
            surp = []
            for piece in day:
                mem, sp = read(core, head, [piece], vocab, dev,
                               mem0=mem, gw=gw)
                surp += sp
        else:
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
            rep_scores = [scored[i] for i in order[:RCAP]]
        ages = [g - birth.get(tuple(ep), g) for ep in replay]
        n_today = sum(1 for a in ages if a == 0)
        n_recent = sum(1 for a in ages if 1 <= a <= 2)
        n_old = sum(1 for a in ages if a >= 3)
        n_g, n_r = len(day), len(replay)
        p_g = round(DAY_STEPS * n_g / max(1, n_g + n_r))
        hist = []
        dose = []
        if mode in ('mixsel', 'mixdecay', 'mixdepth'):
            # the biologically-grounded night: ONE mixed corpus.
            # Slow-wave sleep interleaves novel traces with
            # cortical background — never blocked rehearsal
            # (blocked new-material training causes irrecoverable
            # damage to the old, and mixing decouples engraving
            # from corrosion: the interleaving dish). Day pieces,
            # replay episodes and an equal-replay-count sample of
            # already-read pieces become one corpus in id space,
            # one training, shuffled batches — no blocks.
            # mixdecay: replay rate per episode is proportional
            # to its current surprise — the biological allocation
            # (familiar material is replayed less, the dose closes
            # by itself). Copies in the corpus sum to the episode
            # count: same budget, weighted allocation, no new
            # constants — an episode that no longer surprises
            # exits the diet on its own.
            bg_pool = pool[:cursor - EP_DAY]
            n_bg = min(len(replay), len(bg_pool))
            back = rs.sample(bg_pool, n_bg) if n_bg else []
            if mode == 'mixdecay' and replay:
                tot = sum(rep_scores)
                if tot > 0:
                    rep_rows = []
                    for ep, sc in zip(replay, rep_scores):
                        rep_rows += [list(ep)] * round(
                            len(replay) * sc / tot)
                else:
                    rep_rows = [list(ep) for ep in replay]
            else:
                rep_rows = [list(ep) for ep in replay]
            mixed = [[vocab[c] for c in piece] for piece in day]                 + rep_rows                 + [[vocab[c] for c in piece] for piece in back]
            if mode == 'mixdepth':
                # the night that closes itself — the second form
                # of brick 3 after the mixdecay refutation and
                # the sick-dish verdict. Training proceeds in
                # 25-step chunks under one continuous optimizer
                # (the dish protocol) and ends when the mean
                # loss of the last chunk — the engraving depth,
                # an internal quantity the organism reads while
                # sleeping — reaches the measured golden depth
                # 2.2 nats. The cap is documented compute
                # safety, not biology. The homeostatic
                # signature under test: closure time must
                # shrink with age (young nights long, saturated
                # nights short) and the drift must arrest.
                opt = torch.optim.AdamW(
                    list(core.parameters())
                    + list(head.parameters()), lr=3e-4)
                wmix = windows_ids(mixed, dev)
                done = 0
                while done < 300:
                    h, head = train(
                        core, wmix, vocab, dev, steps=25,
                        batch=8, head=head,
                        seed=g * 1000 + done, opt=opt,
                        dose=dose)
                    hist += h
                    done += 25
                    if sum(h) / len(h) <= 2.2:
                        break
                print('day %d: night closed at %d steps '
                      '(depth %.3f)' % (
                          g, done, sum(h) / len(h)), flush=True)
            else:
                hist, head = train(
                    core, windows_ids(mixed, dev), vocab, dev,
                    steps=DAY_STEPS, batch=8, head=head, seed=g,
                    dose=dose)
        else:
            if p_g:
                h, head = train(core, windows(day, vocab, dev),
                                vocab, dev, steps=p_g, batch=8,
                                head=head, seed=g, dose=dose)
                hist += h
            if n_r and DAY_STEPS - p_g:
                h, head = train(
                    core, windows_ids(replay, dev), vocab,
                    dev, steps=DAY_STEPS - p_g, batch=8,
                    head=head, seed=g, dose=dose)
                hist += h
        print('day %d: archive=%d, replay=%d, loss %.3f '
              '-> %.3f, wake-surprise %.3f, dose=%dk tok, '
              'replay-age today/recent/old=%d/%d/%d' % (
                  g, len(st.active('episode')), n_r,
                  hist[0], sum(hist[-10:]) / 10,
                  sum(surp) / len(surp),
                  int(sum(dose) / 1000),
                  n_today, n_recent, n_old), flush=True)
        if ckptevery and (g + 1) % ckptevery == 0:
            ho = heldout(core, head, held, vocab, dev)
            torch.save({'core': core.state_dict(),
                        'head': head.state_dict(),
                        'vocab': vocab, 'day': g},
                       os.path.expanduser(
                           '~/murlen-checkpoints/'
                           'crossover_%s_seed%d_day%d.pt')
                       % (mode, seed, g))
            print('crossover day %d: chars-read %dk, '
                  'held-out %.3f (chance %.3f)' % (
                      g, (g + 1) * EP_DAY * L // 1000,
                      ho, torch.log(torch.tensor(float(nv - 2)))),
                  flush=True)

    print('held-out loss: %.3f' % heldout(
        core, head, held, vocab, dev), flush=True)
    if cont:
        ru = reuse_eval_stream(
            core, head, pool[:days * EP_DAY], held, vocab,
            dev, mem)
        classes = ('near-cons', 'near-clash',
                   'mid-cons', 'mid-clash',
                   'far-cons', 'far-clash', 'novel')
    else:
        ru = reuse_eval(
            core, head, held, pool[:days * EP_DAY], vocab,
            dev)
        classes = ('early-cons', 'early-clash',
                   'mid-cons', 'mid-clash',
                   'late-cons', 'late-clash', 'novel')
    for nm in ('intact', 'emptied'):
        print('reuse[%s]:' % nm, flush=True)
        for cls in classes:
            if cls in ru[nm]:
                v, n = ru[nm][cls]
                print('  %-11s %.3f  (n=%d)' % (cls, v, n),
                      flush=True)
    mp = '/tmp/active_model_%s_seed%d%s%s%s%s%s.pt' % (
        mode, seed, '_cont' if cont else '',
        '_hkey' if hkey else '', '_dense' if dense else '',
        '_ctxk' if ctxk else '',
        '_memcarry' if memcarry else '')
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab}, mp)
    print('model saved: %s' % mp, flush=True)


if __name__ == '__main__':
    main()

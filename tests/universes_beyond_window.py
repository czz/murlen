"""Are universes useful when the window is not enough?
Sequences of 2 windows (2*CTX symbols): the topic is written
only in the first symbol and the cut can split a word on the
edge. In the second window the encoder sees none of this:
only z, the state of the universes, can carry it.
Train K=3 passing z from one window to the next (gradient
across the edge: this is how it learns to put the topic in
it), then measure the loss of the second window with z
carried, forgotten or shuffled across sequences, silencing
communication and universes.
The first symbols of the window are where memory matters
most: before the encoder gathers local clues.
python murlen/tests/universes_beyond_window.py [cuda|cpu]"""
import copy
import os
import random
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences, tensorize,  # noqa: E402
                           PredictionHead, PAD_ID,
                           AdaptiveBatch, _vram,
                           _reset_peak, _peak, _empty_cache,
                           _rebind_tables, MAX_WAIT,
                           _write_surprise)

CTX, STEPS, K, BATCH = 1024, 200, 3, 1
FIRST = 64          # first symbols of the window: the edge
ANOMALY = False     # autograd.detect_anomaly on the backward:
                    # names the op that emits the first nan
TRACE = False       # backward hook on every module: prints in
                    # order (deep -> shallow) who carries
                    # non-finite gradient — the module with
                    # clean output and dirty input is the
                    # producer of the explosion


_TRACE_STATE = {'on': False, 'done': False, 'n': 0}


def _attach_trace(core, head):
    if getattr(core, '_trace_on', False):
        return
    core._trace_on = True
    state = _TRACE_STATE

    def mk(name):
        def hk(mod, gin, gout):
            # the event is persistent: the expensive checks
            # are needed only AFTER the first skipped step —
            # in normal operation the hook costs an if
            if not state['on'] or state['done']:
                return

            def s(t):
                if torch.isnan(t).any():
                    return 'nan'
                if not torch.isfinite(t).all():
                    return 'inf'
                return 'ok'
            gi = '/'.join(s(t) for t in gin
                          if isinstance(t, torch.Tensor)) or '-'
            go = '/'.join(s(t) for t in gout
                          if isinstance(t, torch.Tensor)) or '-'
            if 'nan' in gi + go or 'inf' in gi + go:
                state['n'] += 1
                print('   trace[%d] %s  in=%s out=%s'
                      % (state['n'], name, gi, go), flush=True)
                if state['n'] >= 14:
                    state['done'] = True
        return hk
    for name, mod in list(core.named_modules()) + \
            [('head.' + n, m) for n, m in
             head.named_modules()]:
        mod.register_full_backward_hook(mk(name or 'core'))


def make_data(n, seed, L=2 * CTX):
    """Like compare_init.make_data but long L: a topic chosen
    at the start decides which words appear; the cut at L can
    split the last word in half."""
    r = random.Random(0)
    words = [[r.randrange(2, 42) for _ in range(r.randint(3, 6))]
             for _ in range(60)]
    r = random.Random(seed)
    out = []
    for _ in range(n):
        topic = r.randrange(3)
        s = [100 + topic]
        while len(s) < L:
            s += words[topic * 20 + r.randrange(20)] + [1]
        out.append(s[:L])
    return out


def windows(seqs, vocab, dev):
    """Each sequence -> windows of CTX symbols [(ids,pad), ...]."""
    L = len(seqs[0])
    out = []
    for a in range(0, L, CTX):
        ids, pad = tensorize([s[a:a + CTX] for s in seqs], vocab,
                             CTX)
        out.append((ids.to(dev), pad.to(dev)))
    return out


def _ce(logits, y):
    # empty supervision (every target padded — happens to short
    # rows in the chunks beyond their length when the corpus
    # mixes lengths) is not a nan: it is no evidence at all.
    # The mean over an empty set is undefined, and undefined
    # here means zero signal — cross_entropy would return nan
    # with zero gradients, poisoning every printed loss.
    if not (y != PAD_ID).any():
        return logits.sum() * 0.
    return nn.functional.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=PAD_ID)


def symbol_surprise(lo, Y):
    """(B,N): how surprising the symbol at each input
    position was = the loss with which it was predicted
    from the position before. Position 0 = inf: the
    episode boundary is always traced."""
    B, N = Y.shape
    s = torch.full((B, 1), float('inf'), device=lo.device)
    ce = nn.functional.cross_entropy(
        lo[:, :-1].flatten(0, 1), Y[:, :-1].flatten(),
        reduction='none', ignore_index=PAD_ID).view(B, -1)
    return torch.cat([s, ce], 1)


def step(core, head, opt, W, sel, dev, stat=None,
         tables=None, memstate=None):
    """With ANOMALY the forward runs inside detect_anomaly:
    the traceback of the nan node names the creation site."""
    if ANOMALY:
        with torch.autograd.detect_anomaly():
            return _step(core, head, opt, W, sel, dev, stat,
                         tables, memstate)
    return _step(core, head, opt, W, sel, dev, stat, tables,
                 memstate)


def _step(core, head, opt, W, sel, dev, stat=None,
          tables=None, memstate=None):
    """One step on the 2 windows in sequence: z exits the first
    and enters the second, the gradient crosses the edge.
    With it the scratchpad (episodic trace). stat counts the
    steps skipped for non-finite gradient and, at the first
    one, names the responsible parameters — a stall of
    updates must be visible, not discovered later.
    `tables`: per-row renaming bijections — the SAME tables at
    every window, because z and the scratchpad carry over: a
    trace written in one window must still mean something in
    the next. Redrawn per step, never inside it."""
    z, mem, loss = None, None, 0.
    if memstate is not None:
        # memory carried across steps: the night is continuous
        # re-reading, not isolated episodes — repetitions of the
        # material span steps, and without carry the channel never
        # trains at the distances it is tested on. Content
        # addressing makes the row-to-episode migration harmless:
        # traces are of the same stream whoever replays them
        mem = memstate[0]
        if mem is not None and len(mem):
            # rows are interchangeable slots (content addressing):
            # adapt the count to the batch instead of letting the
            # forward validation drop the whole buffer on every
            # batch-size change
            nb = len(sel)
            if len(mem) > nb:
                mem = mem[:nb]
            elif len(mem) < nb:
                mem = mem + [mem[0].new_zeros(0, mem[0].size(1))
                             for _ in range(nb - len(mem))]
    for wi_, (ids, pad) in enumerate(W):
        X, Y = ids[sel, :-1], ids[sel, 1:]
        if tables is not None:
            X = torch.gather(tables, 1, X)
            Y = torch.gather(tables, 1, Y)
        z, h = core(X, pad[sel, :-1], causal=True,
                    z0=z.detach() if z is not None and
                    (getattr(core, '_zdetach', False) or
                     getattr(core, '_zdetach_window', False))
                    else z, mem0=mem,
                    write=_write_surprise(head, X)
                    if core.mem_on and core.block_size
                    and core.block_size < X.size(1)
                    else None)
        if stat is not None and not stat[3] and (
                not torch.isfinite(h).all() or
                (z is not None and not
                 torch.isfinite(z).all())):
            stat[3] = 1
            print('   non-finite activation: window %d'
                  ' h_fin=%s z_fin=%s' % (
                      wi_, torch.isfinite(h).all().item(),
                      'ok' if z is None else
                      torch.isfinite(z).all().item()),
                  flush=True)
        lo = head(h)
        loss = loss + _ce(lo, Y)
        if stat is not None and len(stat) > 5:
            # the dose in physical units: supervised target
            # positions. Steps are not doses — a step on a
            # batch of 2 is a third of one on a batch of 8,
            # and padded positions supervise nothing
            stat[5] += int((Y != PAD_ID).sum())
        # consolidate: the positions whose symbol was
        # unexpected leave a trace for the windows after
        mem = core.annotate(h, symbol_surprise(lo, Y),
                            pad[sel, :-1])
    if TRACE and stat is not None and stat[0] > 0:
        # the hooks attach only once the event has started:
        # their registration changes the packaging of the
        # outputs and is enough to slow the step — in normal
        # operation the trace costs zero
        _TRACE_STATE['on'] = True
        _attach_trace(core, head)
    opt.zero_grad()
    loss.backward()
    ps = [p for p in list(core.parameters()) +
          list(head.parameters()) if p.grad is not None]
    # the norm is measured WITHOUT clip_grad_norm_: that
    # would zero the gradients (factor 0 on inf norm)
    # and the names of the exploded branches would be lost
    ng = float(torch.norm(torch.stack(
        [p.grad.norm() for p in ps]))) if ps else 0.
    if stat is not None and len(stat) > 4:
        stat[4] = ng
    if ps and ng == ng and ng != float('inf'):
        nn.utils.clip_grad_norm_(ps, 1.)
        opt.step()
        if stat is not None:
            stat[2] = 1
    else:
        if stat is not None:
            stat[0] += 1
            if not stat[1]:
                stat[1] = 1
                # the culprit in freezing: model state +
                # the exact batch of the explosion — the
                # dissection happens offline, not by
                # trial-and-error hour-long runs
                try:
                    torch.save({
                        'core': core.state_dict(),
                        'head': head.state_dict(),
                        'batch': [(ids[sel].cpu(), pad[sel].cpu())
                                  for ids, pad in W],
                    }, os.path.join(os.path.dirname(
                        os.path.abspath(__file__)),
                        'data', 'explosion.pt'))
                except Exception as e:
                    print('   batch save failed: %s'
                          % e, flush=True)
                try:
                    # dump on CPU: the GPU is full and
                    # these copies do not touch VRAM
                    rows = []
                    for nm, p in list(
                            core.named_parameters()) + \
                            list(head.named_parameters()):
                        if p.grad is None:
                            continue
                        g = p.grad.detach().float().cpu()
                        if not torch.isfinite(g).all():
                            rows.append((
                                float('inf'), nm,
                                'nan' if torch.isnan(
                                    g).any() else 'inf'))
                        else:
                            rows.append(
                                (g.norm().item(), nm, ''))
                    rows.sort(key=lambda x: -x[0])
                    for n_, nm, t in rows[:6]:
                        print('   grad: %s  norm %.3e %s'
                              % (nm, n_, t), flush=True)
                except Exception as e:
                    print('   grad dump failed: %s' % e,
                          flush=True)
        opt.zero_grad()
    if memstate is not None:
        memstate[0] = mem
    return loss.item()


def train(core, W, vocab, dev, steps=STEPS, batch=BATCH,
          seed=0, head=None, lam_open=0, rebind=False,
          opt=None, sched=None, dose=None):
    """lam_open>0: in the first N steps the scratchpad gate
    cannot close below 1 — the channel has a trial period
    before being judged (at high N the immature retrieval
    pushed lam below 1: absorbing state).
    `rebind`: every step renames the alphabet by fresh random
    bijections (one per row, the same across the windows of
    the row — state carries over), so the content cannot be
    memorised in the weights even within a single night and
    the only stable circuit is the relational one."""
    core.to(dev)
    if head is None:
        head = PredictionHead(
            max(vocab.values()) + 1,
            core.enc.tok.embedding_dim)
    head.to(dev)
    if opt is None:
        opt = torch.optim.AdamW(
            list(core.parameters()) + list(head.parameters()),
            lr=3e-4)
    if sched is None:
        w = min(200, steps // 5)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1., (i + 1) / max(1, w)))
    B = W[0][0].size(0)
    win = W[0][0].size(1)
    gen, order = torch.Generator(
    ).manual_seed(seed), []
    ad = AdaptiveBatch(batch, win)
    hist = []
    memstate = None
    stat = [0, 0, 0, 0, 0., 0.]
    last_ok = -1
    for i in range(steps):
        free = _vram(dev)
        nb = ad.choose(free)
        wait = 0
        while True:
            nb = min(nb, B)
            if len(order) < nb:
                order = torch.randperm(
                    B, generator=gen).tolist()
            sel = torch.tensor(order[:nb])
            base = _reset_peak(dev)
            tables = None
            if rebind:
                nv = max(vocab.values()) + 1
                tables = _rebind_tables(
                    len(sel), nv, gen,
                    prob=rebind if isinstance(
                        rebind, float) else 1.).to(dev)
            try:
                if getattr(core, '_mem_carry', False) \
                        and memstate is None:
                    memstate = [None]
                hist.append(step(core, head, opt, W, sel,
                                 dev, stat, tables,
                                 memstate=memstate))
                order = order[nb:]
                break
            except RuntimeError as e:
                # VRAM full or fragmented (OOM or
                # CUBLAS ALLOC_FAILED): free it and
                # repeat the step with fewer
                # sequences — like learn_prediction
                if not ('ALLOC' in str(e) or
                        'out of memory' in str(e).lower()):
                    raise
            opt.zero_grad()
            _empty_cache(dev)
            after = _vram(dev)
            if nb == 1:
                if wait >= MAX_WAIT:
                    raise MemoryError(
                        'not enough VRAM even for '
                        'one sequence after %d s' % wait)
                time.sleep(1)
                wait += 1
            else:
                if after is None or free is None \
                        or after >= free:
                    ad.rejected()
                nb = min(ad.choose(after), nb // 2)
            free = after
        if i < lam_open and core.scratchpad is not None:
            with torch.no_grad():
                core.scratchpad.lam.clamp_(min=1.)
        sched.step()
        if stat[2]:
            stat[2] = 0
            last_ok = i
        elif i - last_ok >= 100:
            # every gradient has exploded for 100 steps:
            # the model is frozen — no point burning
            # GPU, the eval measures it anyway
            print('stall: %d steps without an update,'
                  ' training stopped'
                  % (i - last_ok), flush=True)
            break
        peak = _peak(dev, base)
        if peak is not None:
            ad.record(nb, win, peak)
        if (i + 1) % 25 == 0:
            print('step %d/%d loss %.3f (batch %d) lam=%.3f'
                  ' skipped=%d gnorm=%.2e' % (
                      i + 1, steps, sum(hist[-25:]) / 25, nb,
                      core.scratchpad.lam.item()
                      if core.scratchpad is not None else -1,
                      stat[0], stat[4]), flush=True)
    if dose is not None:
        dose.append(stat[5])
    return hist, head


@torch.no_grad()
def evaluate(core, head, W, dev):
    """Loss per window, then on the second: z carried,
    forgotten, shuffled across sequences; and muting
    communication and the voice of the universes.
    -> list of (name, loss, loss on first FIRST symbols)."""
    core.eval()
    ids1, p1 = W[0]
    ids2, p2 = W[1]
    X1, Y1 = ids1[:, :-1], ids1[:, 1:]
    X2, Y2 = ids2[:, :-1], ids2[:, 1:]

    def second(m, z0, mem0):
        _, h2 = m(X2, p2[:, :-1], causal=True, z0=z0,
                  mem0=mem0)
        lo = head(h2)
        return (_ce(lo, Y2).item(),
                _ce(lo[:, :FIRST], Y2[:, :FIRST]).item())

    def trial(name, f=None, mode='carry'):
        m = copy.deepcopy(core).to(dev)
        if f:
            with torch.no_grad():
                f(m)
        m.eval()
        z1, h1 = m(X1, p1[:, :-1], causal=True)
        mem1 = m.annotate(h1, symbol_surprise(head(h1), Y1),
                          p1[:, :-1])
        if mode == 'forget':
            z1, mem1 = None, None
        elif mode == 'shuffle':
            z1 = z1.roll(1, 0)
            if mem1:
                mem1 = mem1[1:] + mem1[:1]
        elif mode == 'no_z':
            z1 = None
        elif mode == 'no_mem':
            mem1 = None
        l2, l2p = second(m, z1, mem1)
        print('%-42s %5.3f  %5.3f' % (name, l2, l2p),
              flush=True)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()

    _, h1 = core(X1, p1[:, :-1], causal=True)
    print('window 1 (reference): loss %.3f'
          % _ce(head(h1), Y1).item())
    z, _ = core(X1, p1[:, :-1], causal=True)
    v = nn.functional.normalize(z.flatten(2), dim=-1)
    sim = (v @ v.transpose(1, 2))[:, *torch.triu_indices(
        K, K, 1)].mean().item()
    print('similarity among universes: %.3f' % sim)
    print('%-42s %5s  %s' % ('window 2', 'loss',
                             'first %d' % FIRST))
    trial('z carried from window 1')
    trial('everything forgotten', mode='forget')
    trial('only z forgotten', mode='no_z')
    trial('only scratchpad forgotten', mode='no_mem')
    trial('z+scratchpad shuffled', mode='shuffle')
    trial('without communication (lam=0)',
          lambda m: m.comm.lam.zero_())
    trial('universes mute (zinj=0)',
          lambda m: m.zinj.weight.zero_())
    d = core.zinj.out_features
    for k in range(core.K):
        trial('universe %d mute' % k,
              lambda m, k=k: m.zinj.weight[
                  :, k * d:(k + 1) * d].zero_())


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    train_seqs = make_data(STEPS * BATCH, 1)
    test = make_data(16, 2)
    vocab, n = vocab_from_sequences(train_seqs + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=K)
    hist, head = train(core, windows(train_seqs, vocab, dev),
                       vocab, dev)
    print('train: %.3f -> %.3f' % (hist[0],
                                   sum(hist[-10:]) / 10))
    evaluate(core, head, windows(test, vocab, dev), dev)

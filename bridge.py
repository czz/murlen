"""bridge — symbols become MultiUniverse tokens.

Sequences of symbol ids, remapped onto a contiguous vocabulary,
enter the encoder: the model learns to predict the next symbol —
self-supervision, with the signal coming from data, not labels.

The symbol->id dictionary is NOT rewritten: input ids are
preserved, only compacted into a range.
"""
import math
import os
import time
from collections import deque

import torch
import torch.nn as nn

PAD_ID = 1


def vocab_from_sequences(seqs):
    """seen symbols -> contiguous vocabulary
    (0 = EOS, 1 = PAD reserved). Input ids are preserved, only
    compressed into the embedding range."""
    gids = sorted({g for s_ in seqs for g in s_})
    return {g: i + 2 for i, g in enumerate(gids)}, \
        len(gids) + 2


def tensorize(seqs, vocab, ctx=1024):
    """symbol sequences -> id tensors (right padding)."""
    out, pad = [], []
    for s_ in seqs:
        ids = [vocab[g] for g in s_][:ctx]
        p = [False] * len(ids) + \
            [True] * (ctx - len(ids))
        ids += [PAD_ID] * (ctx - len(ids))
        out.append(ids)
        pad.append(p)
    return (torch.tensor(out), torch.tensor(pad))


class PredictionHead(nn.Module):
    """h -> distribution over the next token.
    Generic predictor — no knowledge of what the tokens represent."""

    def __init__(self, vocab, d):
        super().__init__()
        self.lin = nn.Linear(d, vocab)

    def forward(self, h):
        return self.lin(h)


def _flow(core, X, pad, write=None):
    """h for prediction. Without block_size (or with
    block_size >= N) h is the encoder output and universes do not
    touch it: they are not computed."""
    if not core.block_size or core.block_size >= X.size(1):
        return core.enc(X, pad, causal=True)
    return core(X, pad, causal=True, write=write)[1]


def _write_surprise(head, ids):
    """`write` callback for forward: per-position surprise of the
    block starting at `a` — what annotate() uses to decide what
    leaves a trace. Position 0 = inf (block boundary). no_grad:
    the value is enough for the choice; gradient goes to the
    reading side."""
    def f(a, h_j, p_j):
        with torch.no_grad():
            lo = head(h_j)
            nj = h_j.size(1)
            s = h_j.new_full((h_j.size(0), 1),
                             float('inf'))
            ce = nn.functional.cross_entropy(
                lo[:, :-1].reshape(-1, lo.size(-1)),
                ids[:, a + 1:a + nj].reshape(-1),
                reduction='none',
                ignore_index=PAD_ID).view(
                    h_j.size(0), -1)
            return torch.cat([s, ce], 1)
    return f


MARGIN = 0.05    # fraction of VRAM left free
MAX_WAIT = 300   # seconds to wait when there is not enough VRAM
                 # even for one sequence


def _vram(device):
    """Bytes of VRAM available now (None if not CUDA): free on the
    card + unused PyTorch cache, minus the margin. It accounts for
    other open programs."""
    device = torch.device(device)
    if device.type != 'cuda':
        return None
    free, total = torch.cuda.mem_get_info(device)
    cache = (torch.cuda.memory_reserved(device) -
             torch.cuda.memory_allocated(device))
    return max(0, free + cache - MARGIN * total)


def _reset_peak(device):
    if torch.device(device).type != 'cuda':
        return None
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device)


def _peak(device, base):
    if base is None:
        return None
    return torch.cuda.max_memory_allocated(device) - base


def _empty_cache(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.empty_cache()


class AdaptiveBatch:
    """How many sequences per step fill the free VRAM. Every step
    measures memory use; from the measurements it derives
    memory = fixed + nb * (b*t + c*t^2), t = length / L, and thus
    the cost of one sequence of length L. The first step (one
    sequence only) includes optimizer state and is used only until
    more measurements exist."""
    DECAY = 0.95

    def __init__(self, maximum, L):
        self.maximum, self.L = maximum, L
        self.first = None
        self.measurements = []
        self.correction = 1.

    def choose(self, free):
        if free is None:
            return self.maximum
        if self.first is None:
            return 1
        fixed, seq = self._estimate()
        if seq <= 0:
            # degenerate measurements (null peaks): nothing to
            # estimate, take the maximum and a possible rejection
            # will correct it
            return self.maximum
        k = self.correction
        nb = int((free - fixed * k) // (seq * k))
        return max(1, min(self.maximum, nb))

    def record(self, nb, l, peak):
        m = (nb, l / self.L, float(peak))
        if self.first is None:
            self.first = m
        else:
            self.measurements = (self.measurements + [m])[-20:]
        self.correction = max(
            1., self.correction * self.DECAY)

    def rejected(self):
        """Memory rejected without anyone else taking it: the
        estimate was optimistic."""
        self.correction *= 1.25

    def _estimate(self):
        ms = self.measurements or [self.first]
        prudent = (0., max(p / (nb * t * t)
                           for nb, t, p in ms))
        if len(self.measurements) < 2:
            return prudent
        A = torch.tensor([[1., nb * t, nb * t * t]
                          for nb, t, _ in self.measurements],
                         dtype=torch.float64)
        y = torch.tensor([p for *_, p in self.measurements],
                         dtype=torch.float64)
        a, b, c = (torch.linalg.pinv(A) @ y).tolist()
        if b + c <= 0:
            return prudent
        return max(a, 0.), b + c


GRAD_NORM_HISTORY = 200  # declared capacity: how many gradient
                         # norms the clipping fence remembers
GRAD_NORM_MIN = 8        # below this: statistics too short,
                         # no clipping


def _grad_norm_fence(norms):
    """The clipping ceiling from the distribution of observed
    gradient norms: the quartile fence (Q3 + 1.5 IQR) — no number
    chosen by hand, the process decides. None if the history is
    too short for statistics."""
    if norms is None or len(norms) < GRAD_NORM_MIN:
        return None
    s = sorted(norms)
    q1, q3 = s[len(s) // 4], s[3 * len(s) // 4]
    return q3 + 1.5 * (q3 - q1)


def _step(core, head, opt, ib, pb, device, diversity=0.,
          norms=None):
    """One training step -> loss."""
    ib, pb = ib.to(device), pb.to(device)
    X, Y = ib[:, :-1], ib[:, 1:]
    padi = pb[:, :-1]
    with_z = diversity and core.comm is not None \
        and core.block_size and core.block_size < X.size(1)
    # the scratchpad receives gradient only if someone writes
    # traces: without block_size it does not exist, with
    # block_size>=N there is no one to read them. With learned
    # writing the gate consolidates by itself, without needing
    # surprise
    write = _write_surprise(head, ib) if (
        core.mem_on and core.block_size
        and core.block_size < X.size(1)
        and core.scratchpad.write_gate is None) else None
    if with_z:
        z, h = core(X, padi, causal=True, write=write)
    else:
        h = _flow(core, X, padi, write)
    logits = head(h)
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        Y.reshape(-1),
        ignore_index=PAD_ID)
    if with_z:
        # repulsion among voices: off-diagonal components of the
        # Gram matrix of summaries pay — voices push toward
        # orthogonality, so talking means saying different things
        s = torch.stack([core.comm.pool(z[:, k])
                         for k in range(core.K)], 1)
        sn = nn.functional.normalize(s, dim=-1)
        g = sn @ sn.transpose(1, 2)
        g = g - torch.eye(core.K, device=device)
        loss = loss + diversity * g.square().mean()
    opt.zero_grad()
    loss.backward()
    par = list(core.parameters()) + list(head.parameters())
    ceiling = _grad_norm_fence(norms)
    ng = nn.utils.clip_grad_norm_(
        par, ceiling if ceiling is not None else float('inf'))
    if torch.isfinite(ng):
        if norms is not None:
            norms.append(float(ng))
        opt.step()
    else:
        opt.zero_grad()
    return loss.item()


def _curriculum_plan(seqs, steps, phases):
    """Progressive exposure to the corpus vocabulary. Symbols are
    ranked by first occurrence — the order in which the world
    itself presents them, nothing chosen by hand (the measured
    failure of random subsets says the order must mean something:
    occurrence order is the only order the data carry). Phase p
    exposes the first ceil(len*p/phases) ranks; a sequence enters
    the phase only when every one of its symbols is exposed. The
    last phase always sees the whole corpus. Empty phases are
    dropped and the step budget is divided among the phases that
    remain, remainder to the last. -> list of (corpus, nsteps)."""
    rank = {}
    for s in seqs:
        for x in s:
            if x not in rank:
                rank[x] = len(rank)
    # exposure is monotonic, so the corpora are nested; identical
    # consecutive phases collapse into one. The last phase always
    # exposes every rank — its corpus is the whole corpus
    corpora = []
    for p in range(1, phases + 1):
        lim = -(-len(rank) * p // phases)
        corpus = [s for s in seqs if all(
            rank[x] < lim for x in s)]
        if corpus and (not corpora
                       or len(corpus) > len(corpora[-1])):
            corpora.append(corpus)
    m = len(corpora)
    base = steps // m
    return [(c, n) for i, c in enumerate(corpora)
            for n in (base + (steps - base * m
                              if i == m - 1 else 0),)
            if n]


def _rebind_tables(B, nv, gen, prob=1.0):
    """B independent random renamings of the alphabet: ids 0-1
    (reserved/PAD) are fixed points, every real symbol is
    remapped by a bijection of [2, nv). The structure of a
    sequence is preserved exactly — equality patterns are
    invariant under renaming — but the content cannot be
    memorised in the weights: the same fact wears different
    symbols at every step. What remains learnable is the
    relational circuit — the only answer the memory channel
    can give. `prob` < 1 leaves a row verbatim (identity
    renaming) with probability 1-prob: partial pressure —
    the weights may absorb what passes unrenamed, the door
    to episodic->semantic migration. `gen` makes it
    reproducible. Returned on CPU: the caller moves them
    where needed — and reuses the SAME tables across windows
    when state carries over."""
    tables = torch.arange(nv).unsqueeze(0).repeat(B, 1)
    for b in range(B):
        if nv > 2 and (prob >= 1. or
                       torch.rand((), generator=gen) < prob):
            tables[b, 2:] = torch.randperm(
                nv - 2, generator=gen) + 2
    return tables


def _rebind_ids(ib, nv, gen):
    """Fresh random renaming of the alphabet, redrawn per row
    at every call — see `_rebind_tables`."""
    return torch.gather(
        _rebind_tables(ib.size(0), nv, gen).to(ib.device),
        1, ib)


def learn_prediction(core, seqs, vocab,
                     steps=50, ctx=None,
                     device='cpu', lr=3e-4,
                     batch=None, seed=0,
                     warmup=None, head=None,
                     vigilance=None, patience=20,
                     max_universes=8, diversity=0.,
                     stall=False, curriculum=None,
                     rebind=False, depth_close=None,
                     depth_chunk=25):
    """Self-supervision on sequences: at every position, predict
    the token that comes next. -> loss history.
    `ctx`: symbols per sequence (None = model context).
    `head`: prediction head from a previous call, to keep training
    it (None = new).
    `warmup`: steps in which lr rises from lr/n to lr (None =
    steps//5, max 200; 0 = fixed lr): prevents the first steps,
    on random weights, from stalling training.
    `batch`: maximum sequences per step (None = all); order is
    reshuffled every pass with `seed`, without touching the global
    generator.
    `vigilance`: absolute surprise threshold (None = manual growth
    only). If loss stays above the threshold for `patience` steps
    in a row, existing universes do not explain the data: grow()
    fires by itself and the optimizer is recreated to include the
    new universe (same current lr). `max_universes` stops growth.
    Surprise commands birth, like ART vigilance: what cannot be
    explained becomes one more universe.
    `stall`: growth by slope instead of absolute level (the
    measured blindness of the absolute threshold: loss falls
    below the warmup median and stays there, whatever the task).
    If the loss shows no net descent over the last `patience`
    steps — the window as a whole has not improved, no margin,
    no number chosen by hand — learning has stalled and grow()
    fires. Strict best-tracking would never fire in practice:
    on a finite corpus the loss keeps descending slowly by
    memorisation, so what matters is whether the window as a
    whole still descends. After a birth the window restarts:
    the newborn gets its own patience. Steps with non-finite
    loss (transient explosions) do not count as measurements.
    The two modes can coexist; either one fires.
    `curriculum`: number of exposure phases (None/1 = off — the
    whole corpus from the first step). Cold-start on wide
    vocabularies is a measured failure, and the measured cure is
    gradual exposure in a meaningful order — random subsets are
    worse than no curriculum. The order used here is the only one
    the data carry: symbols are exposed by first occurrence, a
    sequence enters the phase when all its symbols are exposed,
    the last phase is always the whole corpus. Head, optimizer
    and loss history continue across phases — one training, not
    many. See `_curriculum_plan`.
    `rebind`: anti-memorisation pressure. Measured in the
    wake/sleep cycle (probe_replay): static replay material is
    always memorised by the weights within a night, however
    transformed — position-keyed (verbatim), content-keyed
    (suffixes), even renamed once per night — and once the
    weights answer, the retrieval channel receives no gradient.
    With `rebind` every sequence is renamed by a fresh random
    bijection of the alphabet at EVERY sampling (`_rebind_ids`):
    structure is preserved exactly, content can never be
    memorised — not even within one step — and the only stable
    circuit left to learn is the relational one. The renaming
    changes nothing at eval, where symbols mean what they mean:
    it is pressure on how the answer is found, not on what is
    true. Use it on material whose content must be retrieved,
    not absorbed.
    Gradient clipping is not a chosen number: the ceiling comes
    from the distribution of observed norms (quartile fence,
    `GRAD_NORM_HISTORY` history) — it adapts by itself to the scale
    of the task.
    `diversity`: weight of repulsion among voices (0 = off). If >0,
    voices too similar to each other pay in loss: pressure for every
    universe to say something different — talking is worthwhile only
    if different things are said.
    `depth_close`: closure by engraving depth (None = off, the step
    budget is the only cap). Measured mechanism of the biological
    night (sick-organism dish and in-vivo validation, README): the
    mean train loss is read in chunks of `depth_chunk` steps and the
    night ends when the last completed chunk sits at or below the
    depth — consolidation stops itself when the material is engraved,
    nobody chooses how long the night lasts. 2.2 nats is the golden
    depth measured by the dose campaign; the 25-step chunk is the
    granularity validated in vivo (the fine-grained caveat is
    documented in the README). A chunk containing a non-finite loss
    never closes the night: mean undefined, depth unreadable.
    len(hist) at return is the closure time.
    On GPU the batch fills the VRAM free at that moment at every
    step: it decreases if other programs occupy it, rises when they
    release it. If memory is rejected mid-step, the step is repeated
    with the sequences that fit (with only one, it waits for VRAM
    to be released).
    With `block_size` active and `mem` on, the scratchpad
    consolidates at every block of the stream (surprise from the
    head, or learned gate with `mem_gate`): the episodic organ
    receives gradient inside the window, not only between windows."""
    maximum = core.enc.pos.num_embeddings
    ctx = maximum if ctx is None else ctx
    if ctx > maximum:
        raise ValueError('ctx=%d exceeds the model context (%d)'
                         % (ctx, maximum))
    core.to(device)
    nv = max(vocab.values()) + 1
    if head is None:
        head = PredictionHead(
            nv, core.enc.tok.embedding_dim)
    elif head.lin.out_features < nv:
        raise ValueError('head for %d symbols, the vocabulary '
                         'has %d' % (head.lin.out_features, nv))
    head.to(device)
    # the corpus remains a list of symbols: only the selected batch
    # is tensorized, at the width of its longest sequence — no
    # B x ctx tensor materialized. A sequence of 0-1 symbols has
    # nothing to predict (no X): it does not enter the corpus
    seqs = [s for s in list(seqs) if len(s) > 1]
    if not seqs:
        raise ValueError('no sequence with at least '
                         '2 symbols: nothing to predict')
    B = len(seqs)
    if batch is None or batch >= B:
        batch = B
    L = min(ctx, max((len(s) for s in seqs),
                     default=0))
    ad = AdaptiveBatch(batch, L)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(
        list(core.parameters()) +
        list(head.parameters()), lr=lr)
    w = min(200, steps // 5) if warmup is None \
        else warmup
    w = max(1, w)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1., (i + 1) / w))
    hist, above, flat = [], 0, 0
    birth = 0
    # clipping is not a chosen number: the quartile fence over
    # observed gradient norms decides the ceiling, updated at
    # every step
    norms = deque(maxlen=GRAD_NORM_HISTORY)
    plan = _curriculum_plan(seqs, steps, curriculum) \
        if curriculum and curriculum > 1 else [(seqs, steps)]
    closed = False
    for corpus, nsteps in plan:
        if closed:
            break
        B = len(corpus)
        order = []
        for _ in range(nsteps):
            free = _vram(device)
            nb = ad.choose(free)
            wait = 0
            while True:
                if nb >= B:
                    sel = torch.arange(B)
                else:
                    if len(order) < nb:
                        order = torch.randperm(
                            B, generator=gen).tolist()
                    sel = torch.tensor(order[:nb])
                    order = order[nb:]
                sel = sel.tolist()
                ib, pb = tensorize(
                    (corpus[i] for i in sel), vocab,
                    min(ctx, max(len(corpus[i])
                                 for i in sel)))
                if rebind:
                    ib = _rebind_ids(ib, nv, gen)
                base = _reset_peak(device)
                try:
                    hist.append(_step(core, head, opt,
                                      ib, pb, device, diversity,
                                      norms))
                    break
                except torch.OutOfMemoryError:
                    pass
                # memory rejected: free it and repeat the step with
                # fewer sequences
                opt.zero_grad()
                _empty_cache(device)
                if nb < B:
                    order = sel + order
                after = _vram(device)
                if nb == 1:
                    if wait >= MAX_WAIT:
                        raise MemoryError(
                            'insufficient VRAM even for '
                            'one sequence after %d s' % wait)
                    time.sleep(1)
                    wait += 1
                else:
                    if after is None or free is None \
                            or after >= free:
                        ad.rejected()
                    nb = min(ad.choose(after), nb // 2)
                free = after
            sched.step()
            peak = _peak(device, base)
            if peak is not None:
                ad.record(nb, ib.size(1), peak)
            # vigilance: persistent surprise above threshold -> a
            # universe is born (the optimizer must be recreated).
            # A non-finite loss is a transient explosion (the step
            # was skipped), not a measurement: it does not count
            # toward patience
            if core.K < max_universes and math.isfinite(hist[-1]):
                if vigilance is not None:
                    above = above + 1 if hist[-1] > vigilance \
                        else 0
                if stall and len(hist) - birth > patience:
                    back = hist[-patience - 1]
                    if math.isfinite(back) \
                            and hist[-1] >= back:
                        flat = 1
                    else:
                        flat = 0
                if (vigilance is not None and above >= patience) \
                        or (stall and flat):
                    core.grow()
                    opt = torch.optim.AdamW(
                        list(core.parameters()) +
                        list(head.parameters()),
                        lr=sched.get_last_lr()[0])
                    sched = torch.optim.lr_scheduler.LambdaLR(
                        opt, lambda i: 1.)
                    above, flat = 0, 0
                    birth = len(hist)
            # closure by engraving depth: the night ends when the
            # last completed chunk is engraved — nobody chooses how
            # long consolidation lasts
            if depth_close is not None \
                    and len(hist) % depth_chunk == 0:
                chunk = hist[-depth_chunk:]
                if all(math.isfinite(x) for x in chunk) \
                        and sum(chunk) / len(chunk) \
                        <= depth_close:
                    closed = True
                    break
    return hist, head


def extend_optimizer(opt, *modules):
    """After a manual grow(): the newborn universe's parameters
    are unknown to the existing optimizer — without them it
    trains in vain. Here they are added as a new group with the
    same hyperparameters as the first group; existing groups
    keep their state (momentum included). `learn_prediction`
    recreates the optimizer by itself when vigilance fires —
    this helper serves training loops outside it.
    -> number of parameters added (0 = nothing to do)."""
    have = {id(p) for g in opt.param_groups
            for p in g['params']}
    new = [p for m in modules for p in m.parameters()
           if id(p) not in have]
    if new:
        group = {k: v for k, v in opt.param_groups[0].items()
                 if k != 'params'}
        group['params'] = new
        opt.add_param_group(group)
    return len(new)


def _tensors(x):
    """Iterate tensors inside nested dict/list structures
    (state_dict, scratchpad traces)."""
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _tensors(v)


def _finite(sd):
    """True if every tensor is finite — a NaN checkpoint is never
    written and never loaded."""
    return all(torch.isfinite(t).all()
               for t in _tensors(sd))


def save_safe(core, path, head=None,
              z=None, mem=None):
    """Checkpoint with guarantees: every tensor must be finite
    (never NaN on disk), writing is atomic (.tmp + replace, never
    half a file) and the previous file becomes .prev — the last
    healthy one always remains. z/mem are detached from the graph.
    -> True if written, False if rejected."""
    sd = {'model': core.state_dict()}
    if head is not None:
        sd['head'] = head.state_dict()
    if z is not None:
        sd['z'] = z.detach().cpu()
    if mem is not None:
        sd['mem'] = [t.detach().cpu()
                     for t in mem]
    if not _finite(sd):
        return False
    tmp = path + '.tmp'
    torch.save(sd, tmp)
    if os.path.exists(path):
        os.replace(path, path + '.prev')
    os.replace(tmp, path)
    return True


def load_safe(core, path, head=None,
              map_location=None):
    """Load the most recent healthy checkpoint: corrupted,
    truncated or non-finite file -> fall back to .prev.
    -> the saved dict (with z/mem if present), None if nothing
    healthy exists."""
    for p in (path, path + '.prev'):
        if not os.path.exists(p):
            continue
        try:
            sd = torch.load(
                p, weights_only=True,
                map_location=map_location)
        except Exception:
            continue
        if _finite(sd) and 'model' in sd:
            core.load_state_dict(sd['model'])
            if head is not None and \
                    'head' in sd:
                head.load_state_dict(
                    sd['head'])
            return sd
    return None

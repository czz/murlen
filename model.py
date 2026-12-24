"""MURLEN — shared encoder, K universes, communication.

Each universe has its own state and F (update); encoder,
init-base and A/G (communication) are shared across universes
and iterations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

D, M, NHEAD, CTX = 384, 32, 8, 1024
ENC_LAYERS, T_DEFAULT = 8, 4
UNIVERSE_BLOCK_SIZE = 64  # default block size with K>1
MEM_CAP = 256             # episodic scratchpad capacity
JITTER = 0.1     # input noise per universe in training, as a
                 # fraction of the signal scale — 0 = identical
                 # input for all universes (they collapse)


class _ZGradBound(torch.autograd.Function):
    """Identity in forward; in backward rescale the gradient if
    its norm exceeds c. Credit homeostasis on the recurrent z
    chain — sibling of layer_norm in forward ("without it, the
    recurrence diverges"): credit flows intact in direction, but
    cannot compose in magnitude up to inf (the explosion poisoned
    the LN backward with inf - inf -> nan: absorbing freeze with
    the channel active)."""

    @staticmethod
    def forward(ctx, x, c):
        ctx.c = c
        return x

    @staticmethod
    def backward(ctx, g):
        n = g.norm()
        if n > ctx.c:
            g = g * (ctx.c / n)
        return g, None


class Block(nn.Module):
    """Pre-LN attn + FFN. If kv!=None -> cross-attn over kv.
    With branch_gain the output of each branch is scaled by a
    learned scalar born at zero — the branches open only if
    useful, like every silent organ here. Without it the
    residual stream is a free gauge direction: everything
    downstream reads through layer_norm, so nothing penalises
    its magnitude and training drift grows it geometrically
    across the blocks (measured 5.5 -> 5.9e7 in 8 blocks) —
    hidden in forward by the final layer_norm, degenerate in
    backward where the ill-conditioned stack amplifies the
    gradient past fp32."""

    def __init__(self, d=D, nhead=NHEAD, branch_gain=False):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                nn.Linear(4 * d, d))
        self.ga = nn.Parameter(torch.zeros(1)) \
            if branch_gain else None
        self.gf = nn.Parameter(torch.zeros(1)) \
            if branch_gain else None
        self._cmask = {}

    def forward(self, x, kv=None, kv_pad=None, causal=False):
        kv = x if kv is None else kv
        mask = None
        if causal:
            n = x.size(1)
            mask = self._cmask.get((n, x.device))
            if mask is None:
                mask = torch.triu(torch.ones(
                    (n, n), dtype=torch.bool,
                    device=x.device), 1)
                self._cmask[(n, x.device)] = mask
        a = self.attn(self.ln1(x), kv, kv, key_padding_mask=kv_pad,
                      attn_mask=mask, need_weights=False)[0]
        if self.ga is not None:
            x = x + self.ga * a
            return x + self.gf * self.ff(self.ln2(x))
        x = x + a
        return x + self.ff(self.ln2(x))


class Encoder(nn.Module):
    def __init__(self, vocab, d=D, ctx=CTX, layers=ENC_LAYERS,
                 nhead=NHEAD, branch_gain=False):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, nhead, branch_gain)
                                    for _ in range(layers))
        self.ln = nn.LayerNorm(d)

    def forward(self, ids, pad, causal=False):
        x = self.tok(ids) + self.pos.weight[: ids.size(1)]
        for b in self.blocks:
            x = b(x, kv_pad=pad, causal=causal)
        return self.ln(x)


class AttnPool(nn.Module):
    """1 learned query -> summary (B,d)."""

    def __init__(self, d=D, nhead=NHEAD):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)

    def forward(self, x, pad=None):
        return self.attn(self.q.expand(x.size(0), -1, -1), x, x,
                         key_padding_mask=pad,
                         need_weights=False)[0].squeeze(1)


class UniverseInit(nn.Module):
    """z_k^(0) = I(h, e_k). kind in {'learned','projected'}."""

    def __init__(self, K, kind='learned', d=D, m=M, nhead=NHEAD):
        super().__init__()
        self.K, self.kind = K, kind
        if kind == 'learned':
            self.E = nn.Parameter(torch.randn(K, m, d) * 0.02)
            self.pool = AttnPool(d, nhead)
            self.P = nn.Linear(d, d)
        elif kind == 'projected':
            self.q0 = nn.Parameter(torch.randn(1, m, d) * 0.02)
            self.xa = nn.MultiheadAttention(d, nhead, batch_first=True)
            self.W = nn.Parameter(torch.zeros(K, d, d))
            self.b = nn.Parameter(torch.zeros(K, 1, d))
            self.ln = nn.LayerNorm(d)
        else:
            raise ValueError(kind)

    def forward(self, h, pad=None):
        B = h.size(0)
        if self.kind == 'learned':
            pooled = self.P(self.pool(h, pad)).unsqueeze(1).unsqueeze(1)
            return self.E.unsqueeze(0) + pooled             # (B,K,M,d)
        z0 = self.xa(self.q0.expand(B, -1, -1), h, h,
                     key_padding_mask=pad,
                     need_weights=False)[0]                  # (B,M,d)
        return self.ln(torch.einsum('bmd,kde->bkme', z0, self.W)
                       + self.b.unsqueeze(0))


class UpdateBlock(nn.Module):
    """F of a universe: cross-attn over h + self-attn among slots
    + FFN.
    In training each universe receives a slightly noisy view of
    the same stream (JITTER): together with init and separate
    blocks it breaks symmetry among universes. In inference the
    noise is off."""

    def __init__(self, d=D, nhead=NHEAD, jitter=JITTER):
        super().__init__()
        self.jitter = jitter
        self.xattn, self.self_attn, self.ff = (
            Block(d, nhead) for _ in range(3))
        # the content gate: how much of the proposal becomes
        # permanent is decided by the slot, based on what is
        # arriving — not a fixed speed. It starts at zero: at
        # startup only the fixed gate counts (MultiUniverse.gate)
        # and old checkpoints load an identical function. In a
        # generator fork: it does not consume shared randomness
        with torch.random.fork_rng():
            self.gate_lin = nn.Linear(d, 1)
        nn.init.zeros_(self.gate_lin.weight)
        nn.init.zeros_(self.gate_lin.bias)

    def forward(self, z, h, hpad):
        B, K, M, d = z.shape
        zf = z.reshape(B * K, M, d)
        hf = h.unsqueeze(1).expand(B, K, *h.shape[1:]).reshape(
            B * K, *h.shape[1:])
        if self.training and self.jitter > 0:
            hf = hf + torch.randn_like(hf) * \
                hf.std(-1, keepdim=True) * self.jitter
        pf = hpad.unsqueeze(1).expand(B, K, hpad.size(1)).reshape(
            B * K, -1)
        zf = self.xattn(zf, hf, pf)
        zf = self.self_attn(zf)
        zf = self.ff(zf)
        g = self.gate_lin(zf)
        return zf.view(B, K, M, d), g.view(B, K, M, 1)


class UpdK(nn.Module):
    """K separate blocks: one UpdateBlock per universe, no shared
    weights. Diversity is in the architecture, not in a loss that
    rewards it: with a shared F the universes converge to the same
    state."""

    def __init__(self, K, d=D, nhead=NHEAD, jitter=JITTER):
        super().__init__()
        self.blocks = nn.ModuleList(
            [UpdateBlock(d, nhead, jitter) for _ in range(K)])

    def forward(self, z, h, hpad):
        zs, gs = [], []
        for k in range(len(self.blocks)):
            zk, gk = self.blocks[k](z[:, k:k + 1], h, hpad)
            zs.append(zk)
            gs.append(gk)
        return torch.cat(zs, 1), torch.cat(gs, 1)


class Comm(nn.Module):
    """The stage: s_k=AttnPool(z_k) are the voices.
    Only the DEVIATION of each voice from the chorus passes through
    the channel (s - mean): content common to all universes does not
    enter the channel — deviation is the signal, not the bulk. If
    the voices say the same thing, the stage stays silent by itself.
    Each slot of each universe reads the K deviations by content
    (cross-attn): who listens to whom depends on context — it used
    to be a global vote (mix), identical for every position: nothing
    to compete for, and indeed lam did not learn. It does not depend
    on K: grow() does not need to touch it. Mutism is on lam, not on
    read: with read at zero even lam's gradient would be zero — comm
    would remain dead forever. Built in a generator fork so it does
    not consume shared randomness.
    Returns (z', w) with w (B,K,K): how much the slots of a universe
    listen to each voice — the competition matrix."""

    def __init__(self, d=D, nhead=NHEAD):
        super().__init__()
        self.pool = AttnPool(d, nhead)
        with torch.random.fork_rng():
            self.read = nn.MultiheadAttention(
                d, nhead, batch_first=True)
        self.lam = nn.Parameter(torch.tensor(0.1))

    def forward(self, z):
        B, K, M, d = z.shape
        s = torch.stack([self.pool(z[:, k])
                         for k in range(K)], 1)        # voices (B,K,d)
        s = s - s.mean(1, keepdim=True)    # deviations only
        sf = s.unsqueeze(1).expand(B, K, K, d).reshape(
            B * K, K, d)
        r, w = self.read(z.reshape(B * K, M, d), sf, sf)
        w = w.view(B, K, M, K).mean(2)   # who listens to whom
        return z + self.lam * r.view(B, K, M, d), w


class Scratchpad(nn.Module):
    """Content-addressed episodic trace.
    Unusual positions in the block leave a copy (snapshot, detach)
    of their h; later positions query it by content — like zread,
    but over traces that survive beyond the context and beyond the
    working memory z. Writing does not happen inside forward: after
    each window the caller consolidates with annotate(), passing
    per-position surprise — prediction error decides what leaves a
    trace (quartile fence over its distribution, never a hand-picked
    threshold). Traces are snapshots: the past is not rewritten,
    gradient reaches only the reading side (query and lam). Channel
    on lam like comm: if the scratchpad is useful, lam grows; if not
    it closes by itself. Built in a generator fork so it does not
    consume shared randomness.
    With learned_write=True the choice of what to trace is learned,
    not entrusted to surprise: every position leaves a trace weighted
    by a sigmoid gate (weight ~0 = not written), and gradient reaches
    the gate through later windows via mem0 — the model learns to
    choose what will be needed."""

    def __init__(self, d=D, nhead=NHEAD, learned_write=False,
                 pair=False, anchor=False, symbol=False, ctxk=False):
        super().__init__()
        self.anchor = anchor and pair
        self.ctxk = ctxk
        with torch.random.fork_rng():
            self.read = nn.MultiheadAttention(
                d, nhead, batch_first=True)
            self.write_gate = nn.Linear(d, 1) \
                if learned_write else None
            if ctxk:
                # learned contextual keys: nonlinear networks build
                # the addressing the natural h-signature does not
                # give (measured: rank of the correct trace at
                # chance level even with full coverage). Linear
                # projections would collapse into the read MHA —
                # the nonlinearity is the point. Applied at READ
                # time over the stored raw rows: traces are
                # detached snapshots, write-time application would
                # never receive gradient. Input is the full row
                # [h, emb(s_p)] for keys, [h, emb(current)] for
                # queries — symmetric substrate
                self.knet = nn.Sequential(
                    nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
                self.qnet = nn.Sequential(
                    nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            # symbol-pair keys: the trace is addressed by the
            # [s_{p-1}, s_p] binding, not by h — the reading query
            # projects h into key space (2d)
            if self.anchor:
                # the left half of the query is the embedding of
                # the current symbol (a family filter without
                # learning); only the right half is learned — it
                # starts at zero: the filter dominates while useful
                self.qpair = nn.Linear(d, d)
                nn.init.zeros_(self.qpair.weight)
                nn.init.zeros_(self.qpair.bias)
            else:
                self.qpair = nn.Linear(d, 2 * d) \
                    if pair else None
        # with pair keys the channel is born noisy: silent init
        # closed by itself (random reads worsen the loss -> the
        # gate lowers) — starting high gives qpair gradient to
        # learn addressing
        self.lam = nn.Parameter(torch.tensor(
            1. if (pair or symbol) else 0.1))

    def select_values(self, v, pad_j):
        """(B,N) bool: positions above the quartile fence
        (Q3 + 1.5 IQR) of the distribution of v in the sequence —
        the threshold comes from the data, it is not chosen."""
        q1 = v.quantile(.25, 1, keepdim=True)
        q3 = v.quantile(.75, 1, keepdim=True)
        return (v > q3 + 1.5 * (q3 - q1)) & ~pad_j


class MultiUniverse(nn.Module):
    """Latent core: ids -> (z_final (B,K,M,d), h (B,N,d)).
    K=1 -> baseline A; K>1 + comm -> variants.
    Dimensions configurable (default = constants at the top of
    the file): d, m, nhead (d must be divisible by nhead), ctx,
    enc_layers, jitter.
    With K>1, if unspecified, comm=True and
    block_size=UNIVERSE_BLOCK_SIZE: universes talk to each other
    and enter prediction, so they learn. With K=1: comm=False,
    block_size=0. The episodic scratchpad (mem) follows
    block_size: active when the stream is blockwise, off with
    block_size=0 — and its memory is off with it."""

    def __init__(self, vocab, K=1, T=T_DEFAULT, init='learned',
                 comm=None, enc_layers=ENC_LAYERS, d=D, m=M,
                 block_size=None, nhead=NHEAD, ctx=CTX, jitter=JITTER,
                 mem=None, mem_gate=False, pair=False,
                 anchor=False, symbol=False, mem_cap=None,
                 branch_gain=False, dense=False, ctxk=False):
        super().__init__()
        if d % nhead:
            raise ValueError('d=%d is not divisible by nhead=%d'
                             % (d, nhead))
        # non-explicit choices: grow() enables them when moving
        # from 1 to 2 universes
        self._comm_auto = comm is None
        self._block_size_auto = block_size is None
        self._mem_auto = mem is None
        if comm is None:
            comm = K > 1
        if block_size is None:
            block_size = UNIVERSE_BLOCK_SIZE if K > 1 else 0
        if mem is None:
            mem = block_size > 0    # the scratchpad lives in the
                                    # blockwise stream: without
                                    # blocks there is nowhere to
                                    # write notes
        self.K, self.T, self.comm_on = K, T, comm
        self.block_size = block_size
        self.mem_on = mem
        self.nhead, self.jitter = nhead, jitter
        self.enc = Encoder(vocab, d=d, ctx=ctx, layers=enc_layers,
                           nhead=nhead, branch_gain=branch_gain)
        self.init = UniverseInit(K, init, d=d, m=m, nhead=nhead)
        self.upd = UpdK(K, d, nhead, jitter)
        self.comm = Comm(d, nhead) if comm else None
        # the voice of universes in the stream: past z enters h —
        # zero-init: silent at startup, it learns to speak only if
        # needed
        self.zinj = nn.Linear(K * d, d)
        nn.init.zeros_(self.zinj.weight)
        nn.init.zeros_(self.zinj.bias)
        # ...and content listening: every position of h queries
        # the slots of z (K*M keys) instead of receiving them as
        # broadcast. It starts silent (out_proj at zero) and does
        # not depend on K: grow() does not need to resize it. Built
        # in a generator fork: it does not consume shared randomness,
        # so the init of everything else does not change
        with torch.random.fork_rng():
            self.zread = nn.MultiheadAttention(
                d, nhead, batch_first=True)
        nn.init.zeros_(self.zread.out_proj.weight)
        nn.init.zeros_(self.zread.out_proj.bias)
        # the working-memory gate: each slot has its own learned
        # rewrite speed. sigmoid 0.5 at startup; slots that learn
        # to close (g->0) become protected pages: content survives
        # rewrites from later blocks
        self.gate = nn.Parameter(torch.zeros(K, m, 1))
        # the scratchpad: content-addressed episodic memory, sibling
        # of z but made of discrete traces that are not rewritten.
        # It lives only in the blockwise stream (block_size active):
        # there z is working memory and the scratchpad is the archive.
        # It does not depend on K: grow() does not need to touch it
        self.scratchpad = Scratchpad(
            d, nhead, learned_write=mem_gate,
            pair=pair, anchor=anchor,
            symbol=symbol, ctxk=ctxk) if mem else None
        self._pair = pair
        self._anchor = anchor and pair
        self._symbol = symbol
        self._ctxk = ctxk
        # dense writing: every position leaves a trace, not only
        # the surprising ones. The surprise fence cannot serve
        # reuse — the first occurrence of a reusable context is
        # ordinary text, and the value of a memory is known only
        # in hindsight. Write everything, let retrieval decide
        self._dense = dense
        self._mem_cap = mem_cap or MEM_CAP
        self._pairs = None
        self._mem = []
        self._zdetach = False       # diagnostic: z carries no
                                    # gradient across block borders
        self._zdetach_window = False  # diagnostic: detach only at
                                      # the window (step) border, not
                                      # between blocks — internal
                                      # carry remains trained
        self._zclip = None          # z-gradient homeostasis: None
                                    # off, otherwise maximum credit
                                    # norm per node

    @property
    def mem(self):
        """The episodic scratchpad: the list of traces per batch
        element, runtime state to pass back as `mem0` or give to
        `save_safe`. In block mode the stream annotates inside
        forward and `annotate` returns are lost in the flow — this
        is the public accessor; `annotate` is enough only in window
        mode."""
        return self._mem

    def grow(self):
        """Neurogenesis: one more universe.
        The new voice is born silent (zinj at zero), its vote neutral
        in comm — it learns in training like the others. Moving from
        1 to 2 universes enables comm and block_size, if not chosen
        at creation. The optimizer must be recreated afterwards."""
        init = self.init
        if init.kind == 'learned':
            E = init.E.data
            dev = E.device
            init.E = nn.Parameter(torch.cat(
                [E, torch.randn(
                    1, *E.shape[1:],
                    device=dev) * 0.02]))
        else:
            # projected: new transformation at zero, as at the init
            # of all universes
            W, b = init.W.data, init.b.data
            dev = W.device
            init.W = nn.Parameter(torch.cat(
                [W, torch.zeros_like(W[:1])]))
            init.b = nn.Parameter(torch.cat(
                [b, torch.zeros_like(b[:1])]))
        init.K += 1
        d = self.zinj.out_features
        W = self.zinj.weight.data
        z2 = nn.Linear((self.K + 1) * d, d).to(
            W.device)
        with torch.no_grad():
            z2.weight.zero_()
            z2.bias.copy_(self.zinj.bias)
            z2.weight[:, :self.K * d] = W
        self.zinj = z2
        # the newborn is a new block: its own block, fresh init —
        # the silent voice (zinj at zero) prevents it from disturbing
        # until it learns
        self.upd.blocks.append(
            UpdateBlock(d, self.nhead,
                        self.jitter).to(dev))
        self.gate = nn.Parameter(torch.cat(
            [self.gate.data, torch.zeros(
                1, self.gate.size(1), 1, device=dev)]))
        self.K += 1
        if self.K == 2:
            self._activate_universes(d, dev)

    def _activate_universes(self, d, device):
        """From 1 to 2 universes: communication and block size, if
        not chosen at creation. Communication starts silent (lam=0)."""
        if not self.comm_on and self._comm_auto:
            self.comm = Comm(d, self.nhead).to(device)
            with torch.no_grad():
                self.comm.lam.zero_()
            self.comm_on = True
        if not self.block_size and self._block_size_auto:
            self.block_size = UNIVERSE_BLOCK_SIZE
        if not self.mem_on and self._mem_auto and self.block_size:
            self.scratchpad = Scratchpad(
                d, self.nhead, pair=self._pair,
                anchor=self._anchor).to(device)
            with torch.no_grad():
                self.scratchpad.lam.zero_()
            self.mem_on = True

    def load_state_dict(self, sd, strict=True):
        # old ckpt: one shared upd. Mitosis — each universe inherits
        # a COPY of the parent block: identical function at load,
        # then blocks diverge in training
        if any(k.startswith('upd.') and not
               k.startswith('upd.blocks.')
               for k in sd):
            sd = dict(sd)
            for k_ in [k for k in sd
                       if k.startswith('upd.')
                       and not
                       k.startswith('upd.blocks.')]:
                v = sd.pop(k_)
                for kk in range(self.K):
                    sd['upd.blocks.%d.%s' % (
                        kk, k_[4:])] = v
        # ckpt without the reading head: fill it with default
        # values (silent) — identical function
        if not any(k.startswith('zread.') for k in sd):
            sd = dict(sd)
            for k, v in self.zread.state_dict().items():
                sd['zread.' + k] = v
        # ckpt without the content gate: fill it with defaults
        # (all zero) — null contribution, identical function
        if not any('gate_lin.' in k for k in sd):
            sd = dict(sd)
            for k, v in self.upd.state_dict().items():
                if 'gate_lin.' in k:
                    sd['upd.' + k] = v
        # ckpt without scratchpad: fill it with defaults
        # (lam=0.1 but fresh read) — reading restarts from zero
        # like a newborn organ
        if self.scratchpad is not None and not any(
                k.startswith('scratchpad.') for k in sd):
            sd = dict(sd)
            for k, v in self.scratchpad.state_dict().items():
                sd['scratchpad.' + k] = v
        # ckpt without gate: sigmoid 1 = full update, identical
        # function to the old code
        if 'gate' not in sd:
            sd = dict(sd)
            sd['gate'] = torch.full_like(
                self.gate.data, 10.)
        # ckpt with the old stage (global vote mix+W1/W2): those
        # keys disappear; content reading is filled with fresh
        # defaults — the new comm restarts training from zero,
        # guided by lam
        if self.comm is not None and any(
                k.startswith('comm.') for k in sd) and \
                not any(k.startswith('comm.read.')
                        for k in sd):
            sd = dict(sd)
            for k in [k for k in sd if k.startswith(
                    ('comm.mix', 'comm.W1', 'comm.W2'))]:
                sd.pop(k)
            for k, v in self.comm.read.state_dict().items():
                sd['comm.read.' + k] = v
        return super().load_state_dict(sd, strict)

    def _read_scratchpad(self, h_j, pairs=None, emb=None):
        """Positions query traces by content."""
        B, d = h_j.size(0), h_j.size(2)
        if not self._mem:
            return h_j
        n = [m.size(0) for m in self._mem]
        S = max(n)
        if not S:
            return h_j
        if self._pair:
            # trace keys are symbol pairs (2d): the reader projects
            # h into key space with qpair, values remain the
            # deposited h
            kk = h_j.new_zeros(B, S, 2 * d)
            vv = h_j.new_zeros(B, S, d)
            kpm = torch.ones(B, S, dtype=torch.bool,
                             device=h_j.device)
            for b in range(B):
                if n[b]:
                    kk[b, :n[b]] = \
                        self._mem[b][:, :2 * d]
                    vv[b, :n[b]] = \
                        self._mem[b][:, 2 * d:]
                    kpm[b, :n[b]] = False
            if self._anchor:
                # the cue is the current symbol: the left half of
                # the query is its embedding — it selects for free
                # the family of traces with the same left symbol
                if pairs is None:
                    pairs = self._pairs
                if pairs is None or \
                        pairs.size(1) != h_j.size(1):
                    return h_j
                q = torch.cat(
                    [pairs[:, :, d:],
                     self.scratchpad.qpair(h_j)], -1)
            else:
                q = self.scratchpad.qpair(h_j)
            att = q @ kk.transpose(1, 2) / (2 * d) ** .5
            att = att.masked_fill(
                kpm[:, None, :], float('-inf')
            ).softmax(-1).nan_to_num(0.)
            return h_j + self.scratchpad.lam * (att @ vv)
        # non-pair rows are (h key, emb value), width 2d, exactly
        # in symbol mode — no width sniffing of the first row
        wide = self._symbol
        kv = h_j.new_zeros(B, S, 2 * d if wide else d)
        kpm = torch.ones(B, S, dtype=torch.bool,
                         device=h_j.device)
        for b in range(B):
            if n[b]:
                kv[b, :n[b]] = self._mem[b]
                kpm[b, :n[b]] = False
        if wide:
            if self._ctxk and emb is not None:
                # learned contextual keys, computed at read time
                # over the raw rows — gradient reaches knet/qnet
                # through every read. Query substrate is symmetric:
                # [h, emb of the current symbol]
                sp = self.scratchpad
                kk = sp.knet(kv)
                qq = sp.qnet(torch.cat([h_j, emb], -1))
                att = qq @ kk.transpose(1, 2) / d ** .5
                att = att.masked_fill(
                    kpm[:, None, :], float('-inf')
                ).softmax(-1).nan_to_num(0.)
                return h_j + sp.lam * (att @ kv[:, :, d:])
            # (h key, emb value) rows: the query meets the state
            # that predicted, the answer is the symbol
            return h_j + self.scratchpad.lam * \
                self.scratchpad.read(
                    h_j, kv[:, :, :d], kv[:, :, d:],
                    key_padding_mask=kpm,
                    need_weights=False)[0]
        return h_j + self.scratchpad.lam * self.scratchpad.read(
            h_j, kv, kv, key_padding_mask=kpm,
            need_weights=False)[0]

    def annotate(self, h, surprise, pad, pairs=None, emb=None):
        """Consolidate: positions whose symbol surprised the model
        leave a trace in the scratchpad — prediction error decides
        what deserves memory (geometric novelty was not enough:
        dialogue modes were not "strange" in h and were never
        written). The episode boundary (position 0) is always
        traced. Call after forward with per-position surprise; the
        traces serve later forwards (mem0). Inside forward, in
        block mode, the stream itself calls it at every block if
        the caller passes `write` (or if writing is learned): traces
        serve later blocks.
        -> consolidated traces, to pass back as `mem0` to the next
        forward (None if the scratchpad is off).
        With `pair` active the rule changes: position p leaves a
        trace if its symbol pair (s_{p-1}, s_p) is not already
        covered in the buffer — each distinct binding is written
        once, repetitions are not; the row is (2d key, h) — with
        `symbol` the value is emb(s_p) instead of h: the recalled
        content, not the state."""
        if not self.mem_on:
            return
        width = 3 * h.size(2) if self._pair \
            else (2 * h.size(2) if self._symbol
                  else h.size(2))
        if not self._mem:
            self._mem = [h.new_zeros(0, width)
                         for _ in range(h.size(0))]
        if self._pair:
            if pairs is None:
                pairs = self._pairs
            if pairs is None:
                return self._mem or None
            dd = h.size(2)
            for b in range(h.size(0)):
                pos = torch.nonzero(~pad[b]).flatten()
                if not pos.numel():
                    continue
                ck = pairs[b][pos]
                keep = torch.ones(
                    pos.numel(), dtype=torch.bool,
                    device=h.device)
                if self._mem[b].size(0):
                    # positions x rows in chunks: the full comparison
                    # does not fit in VRAM with large caps
                    for i in range(0, pos.numel(), 128):
                        c = ck[i:i + 128]
                        eq = (c[:, None, :] ==
                              self._mem[b][None, :, :2 * dd]
                              ).all(-1)
                        keep[i:i + 128] &= ~eq.any(1)
                dup = ck.new_zeros(pos.numel(), pos.numel(),
                                   dtype=torch.bool)
                for i in range(0, pos.numel(), 128):
                    dup[i:i + 128] = (
                        ck[i:i + 128, None, :] ==
                        ck[None, :, :]).all(-1)
                keep &= ~dup.triu(1).any(0)
                if keep.any():
                    # symbol: the recalled content is the symbol
                    # itself (emb(s_p), right half of the key) — a
                    # human remembers the word, not the state that
                    # predicted it
                    val = ck[keep][:, dd:].detach() \
                        if self._symbol else \
                        h[b][pos][keep].detach()
                    new = torch.cat([ck[keep], val], -1)
                    self._mem[b] = torch.cat(
                        [self._mem[b], new])[-self._mem_cap:]
            return self._mem or None
        if self.scratchpad.write_gate is not None:
            # learned choice: traces weighted by the gate, no detach —
            # credit returns to the gate from the windows that read
            # the traces
            g = torch.sigmoid(
                self.scratchpad.write_gate(h)).squeeze(-1)
            for b in range(h.size(0)):
                ok = ~pad[b]
                new = h[b][ok] * g[b][ok].unsqueeze(-1)
                if new.size(0):
                    self._mem[b] = torch.cat(
                        [self._mem[b], new])[-self._mem_cap:]
        else:
            if self._dense:
                sel = ~pad
            else:
                s = surprise.clone()
                s[:, 0] = float('inf')
                sel = self.scratchpad.select_values(s, pad)
            if self._symbol:
                # h-keyed traces with the symbol as value: the key
                # is the state that predicted (content addressing),
                # the recalled content is the symbol itself — the
                # value format measured decisive in check_decode.
                # Rows are (h key, emb value), width 2d
                if emb is None:
                    emb = self._emb[:, :h.size(1)]
                for b in range(h.size(0)):
                    key = h[b][sel[b]].detach()
                    val = emb[b][sel[b]].detach()
                    if key.size(0):
                        new = torch.cat([key, val], -1)
                        self._mem[b] = torch.cat(
                            [self._mem[b], new])[-self._mem_cap:]
            else:
                for b in range(h.size(0)):
                    new = h[b][sel[b]].detach()
                    if new.size(0):
                        self._mem[b] = torch.cat(
                            [self._mem[b], new])[-self._mem_cap:]
        return self._mem or None

    def forward(self, ids, pad, causal=False, z0=None,
                mem0=None, write=None):
        h = self.enc(ids, pad, causal=causal)
        B, N = h.shape[:2]
        if self.mem_on:
            # valid mem0: B traces (S, d or 3d with pair keys). If
            # the shape does not match, restart empty — same rule
            # as z0
            width = 3 * h.size(2) if self._pair \
                else (2 * h.size(2) if self._symbol
                      else h.size(2))
            ok = mem0 is not None and len(mem0) == B
            if ok:
                try:
                    ok = all(m.dim() == 2 and
                             m.size(1) == width
                             for m in mem0)
                except AttributeError:
                    ok = False
            self._mem = [m.clone() for m in mem0] if ok \
                else [h.new_zeros(0, width)
                      for _ in range(B)]
            if self._pair or self._symbol:
                self._emb = self.enc.tok(ids)
            if self._pair:
                # trace keys: position p is addressed by the binding
                # of the two symbols that produce it (s_{p-1}, s_p)
                emb = self._emb
                prev = torch.cat(
                    [emb.new_zeros(B, 1, emb.size(2)),
                     emb[:, :-1]], 1)
                self._pairs = torch.cat([prev, emb], -1)
        z = z0
        if z is not None:
            if z.size(0) != B or z.size(1) > self.K:
                z = None
            elif z.size(1) < self.K:
                z = F.pad(z, (0, 0, 0, 0, 0,
                              self.K - z.size(1)))
        if not self.block_size or self.block_size >= N:
            if z is None:
                z = self.init(h, pad)
            for _ in range(self.T):
                z_new, g_c = self.upd(z, h, pad)
                z = z + (self.gate + g_c).sigmoid() * (z_new - z)
                if self.comm_on:
                    z, _ = self.comm(z)
                # homeostasis inside recurrence: the feedback
                # z->upd/comm->z can have gain >1 and z would
                # diverge in one pass (measured 20 -> 1.5e7 in 4
                # iterations, hidden by the final layer_norm) — the
                # backward through those intermediates overflows
                # into nan
                z = F.layer_norm(z, (z.size(-1),))
                if self._zclip is not None:
                    z = _ZGradBound.apply(z, self._zclip)
            return z, h
        hs = []
        for a in range(0, N, self.block_size):
            h_j = h[:, a:a + self.block_size]
            p_j = pad[:, a:a + self.block_size]
            if z is not None:
                h_j = h_j + self.zinj(
                    z.mean(2).reshape(B, -1)).unsqueeze(1)
                zs = z.flatten(1, 2)
                h_j = h_j + self.zread(
                    h_j, zs, zs, need_weights=False)[0]
            else:
                z = self.init(h_j, p_j)
            if self.mem_on:
                h_j = self._read_scratchpad(
                    h_j,
                    self._pairs[:, a:a + self.block_size]
                    if self._anchor else None,
                    self._emb[:, a:a + self.block_size]
                    if (self._ctxk and self._symbol
                        and not self._pair) else None)
            for _ in range(self.T):
                z_new, g_c = self.upd(z, h_j, p_j)
                z = z + (self.gate + g_c).sigmoid() * (
                    z_new - z)
                if self.comm_on:
                    z, _ = self.comm(z)
                # homeostasis inside recurrence: without it, the
                # z->upd/comm->z feedback diverges in one pass
                # (measured 20 -> 1.5e7 in 4 iterations) and the
                # backward overflows into nan — the final layer_norm
                # masked it without preventing it
                z = F.layer_norm(z, (z.size(-1),))
                if self._zclip is not None:
                    z = _ZGradBound.apply(z, self._zclip)
            if self._zdetach:
                z = z.detach()
            hs.append(h_j)
            # the block just seen leaves a trace: later blocks read
            # it. write(a, h_j, p_j) -> per-position surprise decides
            # what to consolidate; with learned writing the gate
            # decides. Thus the scratchpad trains even within a
            # single window, not only across windows (mem0)
            if self.mem_on and (
                    write is not None or
                    self._pair or
                    self.scratchpad.write_gate
                    is not None):
                self.annotate(
                    h_j,
                    write(a, h_j, p_j)
                    if write else None, p_j,
                    self._pairs[:, a:a + self.block_size]
                    if self._pair else None,
                    self._emb[:, a:a + self.block_size]
                    if (self._symbol and not self._pair)
                    else None)
        return z, torch.cat(hs, 1)


def param_count(m):
    return sum(p.numel() for p in m.parameters())

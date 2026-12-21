"""Adaptive batch: at every step the batch fills free VRAM and
follows other programs (rising and falling). If memory is rejected
mid-step, the step is repeated with fewer sequences."""
import math

import torch
import pytest

from murlen import bridge
from murlen.model import MultiUniverse
from murlen.bridge import (vocab_from_sequences, learn_prediction,
                           AdaptiveBatch, tensorize)
from helpers import (model, variable_sequences,
                     repetitive_sequences)


def _count_batches(core, reject=lambda k, nb: False):
    """Record successful batches; `reject(attempt, nb)` simulates
    rejected memory."""
    seen, attempts = [], []
    orig = core.enc.forward

    def fwd(X, *a, **kw):
        k = len(attempts)
        attempts.append(X.size(0))
        if reject(k, X.size(0)):
            raise torch.OutOfMemoryError('simulated')
        out = orig(X, *a, **kw)
        seen.append(X.size(0))
        return out
    core.enc.forward = fwd
    return seen, attempts


def _equal(B=16):
    return [[3, 5, 7, 9] * 10 for _ in range(B)]


def test_without_gpu_batch_fixed():
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    seen, _ = _count_batches(core)
    learn_prediction(core, seqs, vocab, steps=3)
    assert seen == [4, 4, 4]


def test_first_measurement():
    ad = AdaptiveBatch(16, 100)
    assert ad.choose(None) == 16          # no GPU: the maximum
    assert ad.choose(10**9) == 1          # no measurement: only one
    ad.record(1, 100, 1100)
    assert ad.choose(11500) == 10         # estimate from first measurement
    assert ad.choose(0) == 1              # never below 1
    assert ad.choose(10**9) == 16         # never above the maximum


def test_null_peak_does_not_divide():
    """Degenerate measurements (peak 0): no division by zero,
    return to the maximum."""
    ad = AdaptiveBatch(16, 100)
    ad.record(1, 100, 0)
    assert ad.choose(10**9) == 16


def test_precise_estimate():
    """Real memory = 100 fixed + 1000 per sequence: after a few
    measurements the estimate is exact and VRAM is filled."""
    ad = AdaptiveBatch(32, 100)
    for nb in (1, 4, 8):
        ad.record(nb, 100, 100 + nb * 1000)
    assert ad.choose(16500) == 16
    assert ad.choose(8500) == 8
    assert ad.choose(4900) == 4


def test_estimate_with_different_lengths():
    """Batches of different lengths: the estimate applies to the
    maximum length (memory also has a quadratic term)."""
    ad = AdaptiveBatch(32, 100)

    def mem(nb, l):
        t = l / 100
        return 50 + nb * (600 * t + 400 * t * t)
    for nb, l in ((1, 100), (2, 50), (4, 100), (3, 80), (6, 30)):
        ad.record(nb, l, mem(nb, l))
    assert ad.choose(10500) == 10


def _fake_vram(monkeypatch, seen, free):
    monkeypatch.setattr(bridge, '_vram', free)
    monkeypatch.setattr(bridge, '_reset_peak', lambda dev: 0)
    monkeypatch.setattr(bridge, '_peak',
                        lambda dev, base: 100 + seen[-1] * 1000)


def test_vigilance_grows():
    """If loss stays above threshold, grow() fires by itself up to
    max_universes. Without vigilance or with an unreachable
    threshold, no births."""
    rnd = torch.Generator().manual_seed(1)
    seqs = [torch.randint(2, 40, (30,),
            generator=rnd).tolist() for _ in range(8)]
    vocab, n = vocab_from_sequences(seqs)

    def run(**kw):
        torch.manual_seed(0)
        core = model(n, K=1)
        learn_prediction(core, seqs, vocab, steps=30,
                         warmup=0, **kw)
        return core

    assert run().K == 1                       # never activated
    assert run(vigilance=99., patience=5).K == 1   # unreachable
    c = run(vigilance=0.5, patience=5, max_universes=3)
    assert c.K == 3                           # fires and stops at the cap
    assert len(c.upd.blocks) == 3
    assert c.gate.shape[0] == 3


def test_stall_vigilance_grows_when_learning_stalls(monkeypatch):
    """A loss that descends and then plateaus flat: the window
    stops improving, grow() fires by itself. Without stall the
    same history produces no birth. Controlled losses — on a
    finite corpus the real loss keeps descending slowly by
    memorisation, so the plateau must be injected to test the
    mechanism itself."""
    seqs = _equal()
    vocab, n = vocab_from_sequences(seqs)

    def losses():
        return iter([2.0 - 0.1 * i for i in range(10)]
                    + [1.0] * 30)

    def run(**kw):
        torch.manual_seed(0)
        core = model(n, K=1)
        ls = losses()
        monkeypatch.setattr(
            bridge, '_step', lambda *a: next(ls))
        learn_prediction(core, seqs, vocab, steps=40,
                         warmup=0, **kw)
        return core

    assert run().K == 1                          # never activated
    c = run(stall=True, patience=8, max_universes=3)
    assert c.K == 3      # plateau -> birth -> new plateau -> birth


def test_stall_vigilance_quiet_on_descending_loss(monkeypatch):
    """A loss that keeps descending: every window improves,
    stall vigilance never fires."""
    seqs = _equal()
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = model(n, K=1)
    losses = iter([2.0 - 0.01 * i for i in range(30)])
    monkeypatch.setattr(
        bridge, '_step', lambda *a: next(losses))
    learn_prediction(core, seqs, vocab, steps=30,
                     warmup=0, stall=True, patience=8,
                     max_universes=3)
    assert core.K == 1


def test_stall_vigilance_quiet_while_improving():
    """A learnable repetitive pattern: the loss improves
    essentially at every step in the first phase — 8 consecutive
    non-improving steps do not happen, no birth."""
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = model(n, K=1)
    hist, _ = learn_prediction(core, seqs, vocab, steps=15,
                               warmup=0, stall=True, patience=8,
                               max_universes=3)
    assert core.K == 1
    # self-verification: the premise must hold — the loss really
    # was improving, otherwise the test is vacuous
    assert hist[-1] < hist[0]


def test_curriculum_plan_nested_and_complete():
    """Symbols occur in order 0..9; with 2 phases the first
    exposes only sequences fully covered by the first half of
    the ranks, the last is always the whole corpus. Steps are
    preserved in total; identical exposures collapse."""
    from murlen.bridge import _curriculum_plan
    seqs = [[k, k + 1] for k in range(9)]
    plan = _curriculum_plan(seqs, 30, 2)
    assert len(plan) == 2
    first, last = plan
    assert first[0] == [[0, 1], [1, 2], [2, 3], [3, 4]]
    assert last[0] == seqs
    assert first[1] + last[1] == 30     # the budget is preserved
    # nested: every phase corpus is a prefix-superset chain
    assert all(s in last[0] for s in first[0])
    # degenerate: more phases than distinct exposures — the plan
    # collapses but never loses steps nor the full corpus
    plan = _curriculum_plan(seqs, 30, 20)
    assert plan[-1][0] == seqs
    assert sum(n for _, n in plan) == 30
    # exposure respected at every phase: no sequence contains a
    # symbol absent when it first occurs later than the exposed
    # ranks — by construction here rank(x) == x, so the maximum
    # symbol per phase corpus grows monotonically
    plan = _curriculum_plan(seqs, 30, 3)
    mx = [max(max(s) for s in c) for c, _ in plan]
    assert mx == sorted(mx) and mx[-1] == 9


def test_curriculum_training_runs_and_preserves_steps():
    """Integration: one training across phases — single head,
    continuous history, exactly `steps` losses; default path
    unchanged."""
    seqs = [[k, k + 1] * 5 for k in range(9)]
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = model(n, K=1)
    hist, head = learn_prediction(core, seqs, vocab, steps=12,
                                  warmup=0, curriculum=3)
    assert len(hist) == 12
    assert all(math.isfinite(x) for x in hist)


def test_rebind_ids_structure_and_fixed_points():
    """The renaming is a bijection of the real symbols with 0/1
    fixed: equality patterns invariant, range preserved, and
    every row an independent permutation."""
    from murlen.bridge import _rebind_ids
    gen = torch.Generator().manual_seed(0)
    ib = torch.tensor([[2, 3, 2, 5, 3, 1, 1],
                       [2, 3, 2, 5, 3, 1, 1],
                       [4, 4, 6, 6, 7, 1, 1]])
    out = _rebind_ids(ib, 8, gen)
    assert out.shape == ib.shape
    # fixed points: PAD rows and padding positions untouched
    assert (out[:, 5:] == 1).all()
    # structure: equality patterns invariant within every row
    for b in range(3):
        for i in range(5):
            for j in range(5):
                assert (ib[b, i] == ib[b, j]) == \
                       (out[b, i] == out[b, j])
    # independence: the same sequence in different rows is
    # renamed differently (measure-zero accident excluded by
    # the fixed generator); injectivity on the used symbols is
    # already proven by the invariance above
    assert not torch.equal(out[0], out[1])
    # range: real symbols stay inside the alphabet, never on
    # the reserved ids
    assert (out[:, :5] >= 2).all() and (out[:, :5] < 8).all()


def test_rebind_prevents_memorisation():
    """Random unpredictable sequences: without rebind the weights
    memorise them (loss collapses); with rebind the content
    cannot be memorised and the loss stays high — the only
    stable circuit is relational, and random noise has none.
    Self-verifying: the separation itself is the measurement."""
    rnd = torch.Generator().manual_seed(1)
    seqs = [torch.randint(2, 40, (30,),
            generator=rnd).tolist() for _ in range(8)]
    vocab, n = vocab_from_sequences(seqs)

    def run(**kw):
        torch.manual_seed(0)
        core = model(n, K=1)
        hist, _ = learn_prediction(core, seqs, vocab,
                                   warmup=0, **kw)
        return hist

    plain = run(steps=300)
    rebound = run(steps=300, rebind=True)
    # measured calibration on this data: plain memorises down
    # to 0.35, rebind holds at 3.65 (the unigram entropy floor
    # — frequency is invariant under renaming, content is not)
    assert plain[-1] < 1.0          # memorisation happened
    assert rebound[-1] > 2.5        # impossible with rebind
    assert rebound[-1] - plain[-1] > 1.5


def test_vigilance_ignores_explosions(monkeypatch):
    """Steps with non-finite loss (non-finite grad -> skipped step)
    do not count toward patience: grow() does not fire on an
    explosion."""
    seqs = _equal()
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = model(n, K=1)
    losses = iter([float('inf')] * 10)
    monkeypatch.setattr(
        bridge, '_step', lambda *a: next(losses))
    learn_prediction(core, seqs, vocab, steps=10,
                     warmup=0, vigilance=0.5,
                     patience=3, max_universes=3)
    assert core.K == 1


def _repulsion(core, seqs, vocab):
    """How similar voices are (off-diagonal Gram entries of the
    summaries over the final state)."""
    ids, pad = tensorize(seqs, vocab, 64)
    with torch.no_grad():
        z, _ = core(ids, pad)
    s = torch.stack([core.comm.pool(z[:, k])
                     for k in range(core.K)], 1)
    sn = torch.nn.functional.normalize(s, dim=-1)
    g = sn @ sn.transpose(1, 2) - torch.eye(core.K)
    return float(g.square().mean())


def test_diversity_separates_voices():
    """With repulsion active voices are less similar than without."""
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)

    def rep(diversity):
        core = model(n, block_size=8, seed=3)
        learn_prediction(core, seqs, vocab, steps=15,
                         diversity=diversity)
        return _repulsion(core, seqs, vocab)

    assert rep(10.) < rep(0.)


def test_learning_follows_vram(monkeypatch):
    """Simulated VRAM (100 fixed + 1000 per sequence): abundant,
    then another program takes some, then releases it."""
    seqs = _equal()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    seen, _ = _count_batches(core)
    free = iter([10**9, 8100, 8100, 8200, 3500, 3500, 3500,
                 16600, 16600, 16600])
    _fake_vram(monkeypatch, seen, lambda dev: next(free))
    hist, _ = learn_prediction(core, seqs, vocab, steps=10)
    assert seen == [1, 7, 7, 8, 3, 3, 3, 16, 16, 16]
    assert len(hist) == 10


def test_memory_taken_mid_step(monkeypatch):
    """Another program takes VRAM while the step is running: the
    step is repeated with what fits, no error, no lost step; then
    the batch rises again."""
    seqs = _equal()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    state = {'occupied': False}

    def reject(k, nb):
        if k == 5:
            state['occupied'] = True
        if k == 9:
            state['occupied'] = False
        return state['occupied'] and nb > 3
    seen, attempts = _count_batches(core, reject)
    _fake_vram(monkeypatch, seen,
               lambda dev: 3500 if state['occupied'] else 16600)
    hist, _ = learn_prediction(core, seqs, vocab, steps=10)
    assert len(hist) == 10
    assert seen == [1, 15, 16, 16, 16, 3, 3, 3, 3, 16]
    assert attempts[5] == 16                # rejected and repeated


def test_rejected_without_gpu_retries_with_fewer():
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    seen, attempts = _count_batches(core, lambda k, nb: k < 2)
    hist, _ = learn_prediction(core, seqs, vocab, steps=3)
    assert attempts[:3] == [4, 2, 1]
    assert seen == [1, 4, 4] and len(hist) == 3


def test_not_even_one_sequence_waits(monkeypatch):
    """No VRAM even for one sequence: wait for it to be released
    and retry instead of stopping."""
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    waits = []
    monkeypatch.setattr(bridge.time, 'sleep', waits.append)
    seen, _ = _count_batches(core, lambda k, nb: k < 3)
    hist, _ = learn_prediction(core, seqs, vocab, steps=2,
                               batch=1)
    assert len(waits) == 3 and seen == [1, 1]


cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason='CUDA not available')


def _long(B=16):
    g = torch.Generator().manual_seed(0)
    return [torch.randint(0, 200, (1024,), generator=g).tolist()
            for _ in range(B)]


@cuda
def test_real_gpu_long_sequences():
    """1024 symbols, 3 universes, block_size=64, all together: a
    4 GB GPU cannot hold them, so the batch must adapt by itself."""
    seqs = _long(8)
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=3, comm=True, block_size=64)
    hist, _ = learn_prediction(core, seqs, vocab, steps=4,
                               device='cuda')
    assert len(hist) == 4 and all(h == h for h in hist)


@cuda
def test_real_gpu_follows_other_programs():
    """An 'other program' takes 40% of VRAM in the middle of
    training (even mid-step) and then releases it: the batch falls
    and then rises, without errors."""
    seqs = _long()
    vocab, n = vocab_from_sequences(seqs)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=3, comm=True, block_size=0)
    seen, occupy = [], []
    orig = core.enc.forward
    torch.cuda.empty_cache()   # previous tests leave cache behind
    free0 = torch.cuda.mem_get_info()[0]

    def fwd(X, *a, **kw):
        if len(seen) == 10 and not occupy:
            occupy.append(torch.empty(int(free0 * 0.4),
                                      dtype=torch.uint8,
                                      device='cuda'))
        if len(seen) == 20:
            occupy.clear()
        out = orig(X, *a, **kw)
        seen.append(X.size(0))
        return out
    core.enc.forward = fwd
    hist, _ = learn_prediction(core, seqs, vocab, steps=30,
                               device='cuda')
    print('batch per step:', seen)
    assert len(hist) == 30
    before, during, after = seen[7:10], seen[12:20], seen[25:]
    assert max(during) < min(before)
    assert min(after) > max(during)

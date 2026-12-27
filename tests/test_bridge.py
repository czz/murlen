import pytest
import json
import math
import os

import torch

from murlen.bridge import (vocab_from_sequences, tensorize,
                           learn_prediction, save_safe,
                           load_safe, PAD_ID)
from helpers import model, repetitive_sequences, variable_sequences

DATA = os.path.join(os.path.dirname(__file__), 'data')


def test_vocabulary():
    vocab, n = vocab_from_sequences([[7, 100], [100, 3]])
    assert vocab == {3: 2, 7: 3, 100: 4}
    assert n == 5


def test_tensorize():
    vocab, _ = vocab_from_sequences([[7, 8, 9]])
    ids, pad = tensorize([[7, 8], [7, 8, 9]], vocab, ctx=5)
    assert ids.tolist() == [[2, 3, 1, 1, 1], [2, 3, 4, 1, 1]]
    assert pad.tolist() == [[False, False, True, True, True],
                            [False, False, False, True, True]]
    assert (ids[pad] == PAD_ID).all()


def test_loss_decreases():
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    hist, _ = learn_prediction(core, seqs, vocab, steps=40,
                               ctx=64, lr=3e-3)
    assert all(math.isfinite(x) for x in hist)
    assert hist[-1] < hist[0] * 0.5


def test_blocks_with_padding_learn():
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n, block_size=8)
    hist, _ = learn_prediction(core, seqs, vocab, steps=20,
                               ctx=64, lr=3e-3)
    assert all(math.isfinite(x) for x in hist)
    assert hist[-1] < hist[0]


def _reference_history(block_size):
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n, block_size=block_size)
    hist, _ = learn_prediction(core, seqs, vocab, steps=8,
                               ctx=64, lr=1e-3)
    return hist


def test_same_result_as_before():
    """With block_size=0 optimizations must not change learning:
    same loss history as the original code
    (tests/data/reference_bridge.json)."""
    with open(os.path.join(DATA, 'reference_bridge.json')) as f:
        ref = json.load(f)['block_size0']
    hist = _reference_history(0)
    assert len(hist) == len(ref)
    for a, b in zip(hist, ref):
        assert abs(a - b) < 1e-4, (hist, ref)


def test_universes_skipped_when_useless():
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    calls = []
    core.upd.register_forward_hook(
        lambda *a: calls.append(1))
    learn_prediction(core, seqs, vocab, steps=2, ctx=64)
    assert calls == []
    core_t = model(n, block_size=8)
    core_t.upd.register_forward_hook(
        lambda *a: calls.append(1))
    learn_prediction(core_t, seqs, vocab, steps=1, ctx=64)
    assert calls  # with blocks the universes are needed


def test_too_short_sequences_ignored():
    """Sequences of 0-1 symbols: nothing to predict (empty X),
    so they do not enter the corpus — even an all-padding row
    among others does not break training."""
    seqs = repetitive_sequences() + [[], [7]]
    vocab, n = vocab_from_sequences(seqs)
    hist, _ = learn_prediction(model(n), seqs, vocab,
                               steps=3, ctx=64)
    assert len(hist) == 3


def test_only_short_sequences_error():
    vocab, _ = vocab_from_sequences([[5]])
    with pytest.raises(ValueError):
        learn_prediction(model(5), [[], [5]], vocab,
                         steps=1)


def test_mini_batch():
    seqs = repetitive_sequences() + variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    hist, _ = learn_prediction(core, seqs, vocab, steps=40,
                               ctx=64, lr=3e-3, batch=2)
    assert len(hist) == 40
    assert all(math.isfinite(x) for x in hist)
    assert sum(hist[-5:]) / 5 < sum(hist[:5]) / 5


def test_batch_equal_to_all_same_as_none():
    seqs = variable_sequences()
    vocab, n = vocab_from_sequences(seqs)
    h1, _ = learn_prediction(model(n), seqs, vocab,
                             steps=3, ctx=64)
    h2, _ = learn_prediction(model(n), seqs, vocab,
                             steps=3, ctx=64, batch=len(seqs))
    assert h1 == h2


def _lr_per_step(monkeypatch, **kw):
    import murlen.bridge as bridge
    lrs, orig = [], bridge._step

    def spy(core, head, opt, *a):
        lrs.append(opt.param_groups[0]['lr'])
        return orig(core, head, opt, *a)
    monkeypatch.setattr(bridge, '_step', spy)
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    learn_prediction(model(n), seqs, vocab, ctx=64, lr=1e-3, **kw)
    return lrs


def test_warmup_lr_rises(monkeypatch):
    lrs = _lr_per_step(monkeypatch, steps=8, warmup=4)
    expected = [2.5e-4, 5e-4, 7.5e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]
    assert all(abs(a - b) < 1e-9 for a, b in zip(lrs, expected)), lrs


def test_without_warmup(monkeypatch):
    lrs = _lr_per_step(monkeypatch, steps=5, warmup=0)
    assert lrs == [1e-3] * 5


def test_automatic_warmup(monkeypatch):
    lrs = _lr_per_step(monkeypatch, steps=20)
    assert abs(lrs[0] - 2.5e-4) < 1e-9 and lrs[-1] == 1e-3


def test_head_continues_across_calls():
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n)
    h1, head = learn_prediction(core, seqs, vocab, steps=30,
                                ctx=64, lr=3e-3)
    weight = head.lin.weight.detach().clone()
    h2, head2 = learn_prediction(core, seqs, vocab, steps=3,
                                 ctx=64, lr=3e-3, head=head)
    assert head2 is head
    assert not torch.equal(weight, head.lin.weight)
    # the head does not restart from zero: no loss increase
    assert h2[0] < h1[0] / 2


def test_head_too_small():
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    from murlen.bridge import PredictionHead
    with pytest.raises(ValueError):
        learn_prediction(model(n), seqs, vocab, steps=1, ctx=64,
                         head=PredictionHead(3, 32))


def test_depth_close_fires_at_chunk_end():
    """Closure by depth: when the chunk mean loss reaches the
    depth, the night ends — len(hist) is the closure time, a
    multiple of the chunk. A depth already crossed closes at
    the first chunk end, whatever the corpus."""
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    hist, _ = learn_prediction(model(n), seqs, vocab, steps=200,
                               ctx=64, lr=3e-3, depth_close=1e9)
    assert len(hist) == 25


def test_depth_close_never_fires_spuriously():
    """An unreachable depth never closes the night: the step
    budget is the only cap."""
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    hist, _ = learn_prediction(model(n), seqs, vocab, steps=40,
                               ctx=64, lr=3e-3, depth_close=0.0)
    assert len(hist) == 40


def test_depth_close_off_by_default():
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    hist, _ = learn_prediction(model(n), seqs, vocab, steps=30,
                               ctx=64, lr=3e-3)
    assert len(hist) == 30


def test_checkpoint_roundtrip(tmp_path):
    core = model(10, seed=1)
    p = str(tmp_path / 'm.pt')
    assert save_safe(core, p)
    other = model(10, seed=2)
    assert load_safe(other, p) is not None
    for a, b in zip(core.parameters(),
                    other.parameters()):
        assert torch.equal(a, b)


def test_checkpoint_rejects_nan(tmp_path):
    core = model(10)
    p = str(tmp_path / 'm.pt')
    assert save_safe(core, p)
    with torch.no_grad():
        next(core.parameters()).fill_(float('nan'))
    assert not save_safe(core, p)
    # the healthy file on disk was not touched
    other = model(10, seed=2)
    assert load_safe(other, p) is not None
    assert not os.path.exists(p + '.prev')


def test_checkpoint_prev_fallback(tmp_path):
    core = model(10, seed=1)
    p = str(tmp_path / 'm.pt')
    assert save_safe(core, p)
    first = {k: v.clone() for k, v in
             core.state_dict().items()}
    with torch.no_grad():
        for q in core.parameters():
            q.add_(1.)
    assert save_safe(core, p)
    assert os.path.exists(p + '.prev')
    # corrupt the main file: .prev saves us
    with open(p, 'wb') as f:
        f.write(b'broken')
    other = model(10, seed=2)
    assert load_safe(other, p) is not None
    sd = other.state_dict()
    for k, v in first.items():
        assert torch.equal(sd[k], v)


def test_checkpoint_with_z_and_mem(tmp_path):
    core = model(10)
    p = str(tmp_path / 'm.pt')
    z = torch.randn(1, 2, 4, 32)
    mem = [torch.randn(3, 32)]
    assert save_safe(core, p, z=z, mem=mem)
    sd = load_safe(model(10), p)
    assert torch.equal(sd['z'], z)
    assert torch.equal(sd['mem'][0], mem[0])


def _train_steps(core, head, opt, seqs, vocab, steps):
    """Minimal manual loop: what a user does when training
    outside learn_prediction — the scenario of a manual grow()."""
    import torch.nn.functional as F
    ib, pb = tensorize(seqs, vocab, ctx=32)
    X, Y = ib[:, :-1], ib[:, 1:]
    padi = pb[:, :-1]
    last = None
    for _ in range(steps):
        z, h = core(X, padi, causal=True)
        logits = head(h)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            Y.reshape(-1), ignore_index=PAD_ID)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = loss.item()
    return last


def test_extend_optimizer_after_manual_growth():
    """grow() outside the training loop: the newborn universe's
    parameters are unknown to the existing optimizer. Without
    help they stay frozen — training in vain. extend_optimizer
    adds them: they must actually train."""
    from murlen.bridge import PredictionHead, extend_optimizer
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n, K=1, comm=False, block_size=4)
    head = PredictionHead(n, core.enc.tok.embedding_dim)
    opt = torch.optim.AdamW(
        list(core.parameters()) + list(head.parameters()),
        lr=3e-3)
    _train_steps(core, head, opt, seqs, vocab, 3)
    core.grow()
    added = extend_optimizer(opt, core, head)
    assert added > 0
    # full coverage: every parameter of the grown model is now
    # known to the optimizer
    covered = {id(p) for g in opt.param_groups
               for p in g['params']}
    assert all(id(p) in covered for p in core.parameters())
    # the newborn block must actually train, not merely exist
    blk = core.upd.blocks[-1]
    before = [p.detach().clone() for p in blk.parameters()]
    _train_steps(core, head, opt, seqs, vocab, 5)
    after = list(blk.parameters())
    assert any(not torch.equal(b, a)
               for b, a in zip(before, after))


def test_extend_optimizer_without_growth_is_noop():
    from murlen.bridge import PredictionHead, extend_optimizer
    core = model(10)
    opt = torch.optim.AdamW(core.parameters(), lr=1e-3)
    assert extend_optimizer(opt, core) == 0
    assert len(opt.param_groups) == 1

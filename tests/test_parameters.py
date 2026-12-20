"""Model dimensions configurable at creation."""
import pytest
import torch
import torch.nn as nn

from murlen.model import MultiUniverse, param_count
from murlen.bridge import vocab_from_sequences, learn_prediction


def _heads(m):
    return {a.num_heads for a in m.modules()
            if isinstance(a, nn.MultiheadAttention)}


def test_default_values_unchanged():
    counts = [param_count(MultiUniverse(200, K=k, comm=c, init=i,
                                        block_size=t))
              for k, c, i, t in [(1, False, 'learned', 0),
                                 (3, True, 'learned', 0),
                                 (2, True, 'projected', 8)]]
    assert counts == [21481377, 33631588, 28875332]


def test_heads_configurable():
    m = MultiUniverse(50, K=2, comm=True, init='projected',
                      enc_layers=1, d=32, m=4, nhead=4)
    assert _heads(m) == {4}


def test_context_configurable():
    m = MultiUniverse(50, enc_layers=1, d=32, m=4, ctx=64)
    assert m.enc.pos.num_embeddings == 64


def test_d_not_divisible_by_heads():
    with pytest.raises(ValueError):
        MultiUniverse(50, enc_layers=1, d=30, m=4, nhead=8)


def _two_passes(jitter):
    torch.manual_seed(0)
    m = MultiUniverse(50, K=2, comm=True, enc_layers=1, d=32, m=4,
                      jitter=jitter).train()
    ids = torch.randint(2, 50, (2, 10))
    pad = torch.zeros(2, 10, dtype=torch.bool)
    return m(ids, pad)[0], m(ids, pad)[0]


def test_jitter_configurable():
    a, b = _two_passes(0.)
    assert torch.equal(a, b)
    a, b = _two_passes(0.1)
    assert not torch.equal(a, b)


def test_grow_uses_model_parameters():
    m = MultiUniverse(50, K=1, enc_layers=1, d=32, m=4, nhead=4,
                      jitter=0.)
    m.grow()
    assert _heads(m) == {4}
    assert m.upd.blocks[-1].jitter == 0.


def test_learning_uses_model_context():
    seqs = [list(range(2, 32))] * 3
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, enc_layers=1, d=32, m=4, ctx=16)
    hist, _ = learn_prediction(core, seqs, vocab, steps=2)
    assert len(hist) == 2


def test_context_longer_than_model():
    seqs = [list(range(2, 32))] * 3
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, enc_layers=1, d=32, m=4, ctx=16)
    with pytest.raises(ValueError):
        learn_prediction(core, seqs, vocab, steps=1, ctx=64)


def test_multiple_universes_talk_and_learn():
    m = MultiUniverse(50, K=3, enc_layers=1, d=32, m=4)
    assert m.comm_on and m.comm is not None
    assert m.block_size == 64


def test_one_universe_as_before():
    m = MultiUniverse(50, K=1, enc_layers=1, d=32, m=4)
    assert not m.comm_on and m.comm is None
    assert m.block_size == 0


def test_explicit_values_respected():
    m = MultiUniverse(50, K=3, comm=False, block_size=0,
                      enc_layers=1, d=32, m=4)
    assert not m.comm_on and m.block_size == 0


def test_universes_trained_by_default():
    torch.manual_seed(0)
    seqs = [[(i * 7 + j) % 20 + 2 for i in range(150)]
            for j in range(3)]
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, K=2, enc_layers=1, d=32, m=4)
    before = [p.detach().clone() for p in core.upd.parameters()]
    learn_prediction(core, seqs, vocab, steps=2)
    assert any(not torch.equal(a, b) for a, b in
               zip(before, core.upd.parameters()))


def test_scratchpad_trained_inside_window():
    """With block_size active the stream consolidates at every
    block: the scratchpad learns even inside a single window,
    without needing mem0."""
    torch.manual_seed(0)
    seqs = [[(i * 7 + j) % 20 + 2 for i in range(150)]
            for j in range(3)]
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, K=2, enc_layers=1, d=32, m=4)
    before = [p.detach().clone() for p in
              core.scratchpad.parameters()]
    learn_prediction(core, seqs, vocab, steps=2)
    assert any(not torch.equal(a, b) for a, b in
               zip(before, core.scratchpad.parameters()))


def _long(n=100):
    ids = torch.randint(2, 50, (2, n))
    return ids, torch.zeros(2, n, dtype=torch.bool)


def test_grow_from_one_enables_communication_and_blocks():
    torch.manual_seed(0)
    m = MultiUniverse(50, K=1, enc_layers=1, d=32, m=4).eval()
    ids, pad = _long()
    _, h1 = m(ids, pad, causal=True)
    m.grow()
    assert m.K == 2 and m.comm_on and m.block_size == 64
    assert float(m.comm.lam) == 0.
    z2, h2 = m.eval()(ids, pad, causal=True)
    assert z2.shape[1] == 2
    assert torch.allclose(h1, h2, atol=1e-5)


def test_grow_respects_explicit_choices():
    m = MultiUniverse(50, K=1, comm=False, block_size=0,
                      enc_layers=1, d=32, m=4)
    m.grow()
    assert m.K == 2 and not m.comm_on and m.block_size == 0


def test_grow_from_one_then_learns():
    seqs = [[(i * 7 + j) % 20 + 2 for i in range(150)]
            for j in range(3)]
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, K=1, enc_layers=1, d=32, m=4)
    core.grow()
    before = float(core.comm.lam)
    learn_prediction(core, seqs, vocab, steps=3, lr=1e-2)
    assert float(core.comm.lam) != before

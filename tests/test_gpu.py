"""GPU tests: skipped if CUDA is not available."""
import pytest
import torch

from murlen.bridge import vocab_from_sequences, learn_prediction
from helpers import model, repetitive_sequences

cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason='CUDA not available')


@cuda
def test_grow_on_gpu():
    m = model(20, comm=True, block_size=4).cuda()
    m.grow()
    for name, p in m.named_parameters():
        assert p.is_cuda, name
    ids = torch.randint(2, 20, (2, 12), device='cuda')
    pad = torch.zeros(2, 12, dtype=torch.bool, device='cuda')
    z, h = m(ids, pad, causal=True)
    assert z.shape[1] == 3 and torch.isfinite(h).all()


@cuda
@pytest.mark.parametrize('block_size,batch', [(0, None), (0, 2), (8, None)])
def test_learning_on_gpu(block_size, batch):
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    core = model(n, block_size=block_size)
    hist, head = learn_prediction(core, seqs, vocab, steps=30,
                                  device='cuda', batch=batch)
    assert all(map(lambda x: x == x, hist))
    assert hist[-1] < hist[0]
    assert next(head.parameters()).is_cuda


@cuda
def test_gpu_like_cpu():
    """Same first step on CPU and GPU (up to rounding)."""
    seqs = repetitive_sequences()
    vocab, n = vocab_from_sequences(seqs)
    out = []
    for dev in ('cpu', 'cuda'):
        core = model(n)
        hist, _ = learn_prediction(core, seqs, vocab, steps=1,
                                   device=dev, batch=1)
        out.append(hist[0])
    assert abs(out[0] - out[1]) < 1e-3


@cuda
def test_grow_from_one_on_gpu():
    m = model(20, K=1, comm=None, block_size=None).cuda()
    m.grow()
    assert m.comm_on
    for name, p in m.named_parameters():
        assert p.is_cuda, name

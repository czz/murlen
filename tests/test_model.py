import torch

from murlen.model import MultiUniverse, param_count
from helpers import model, D_SMALL, M_SMALL


def _ids(B, N, vocab=20, pad_from=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, vocab, (B, N), generator=g)
    pad = torch.zeros(B, N, dtype=torch.bool)
    if pad_from is not None:
        for b, n in enumerate(pad_from):
            pad[b, n:] = True
            ids[b, n:] = 1
    return ids, pad


def test_basic_shapes():
    for kw in (dict(K=1, comm=False),
               dict(K=3, comm=True),
               dict(K=2, init='projected')):
        m = model(20, **kw).eval()
        ids, pad = _ids(2, 12)
        z, h = m(ids, pad)
        assert z.shape == (2, m.K, M_SMALL, D_SMALL)
        assert h.shape == (2, 12, D_SMALL)


def test_block_shapes():
    m = model(20, block_size=4).eval()
    ids, pad = _ids(2, 12)
    z, h = m(ids, pad, causal=True)
    assert z.shape == (2, 2, M_SMALL, D_SMALL)
    assert h.shape == (2, 12, D_SMALL)


def test_causal_without_blocks():
    m = model(20).eval()
    ids, pad = _ids(1, 10)
    _, h1 = m(ids, pad, causal=True)
    ids2 = ids.clone()
    ids2[0, 6:] = 2  # changes only the future
    _, h2 = m(ids2, pad, causal=True)
    assert torch.allclose(h1[:, :6], h2[:, :6], atol=1e-5)


def test_causal_with_blocks():
    m = model(20, block_size=4).eval()
    with torch.no_grad():
        m.zinj.weight.normal_(0, 0.1)  # "speaking" universes
    ids, pad = _ids(1, 12)
    _, h1 = m(ids, pad, causal=True)
    ids2 = ids.clone()
    ids2[0, 8:] = 2  # changes only the last block
    _, h2 = m(ids2, pad, causal=True)
    assert torch.allclose(h1[:, :8], h2[:, :8], atol=1e-5)


def test_malformed_mem0_discarded():
    """mem0 with the wrong length or shape is discarded: forward
    restarts empty instead of raising IndexError — same rule as z0."""
    m = model(20, block_size=4).eval()
    ids, pad = _ids(2, 12)
    _, h1 = m(ids, pad, causal=True)
    for mem0 in ([torch.zeros(3, D_SMALL)],
                 [torch.zeros(0, D_SMALL)] * 99,
                 [torch.zeros(2, 2, D_SMALL)] * 2):
        _, h2 = m(ids, pad, causal=True, mem0=mem0)
        assert torch.allclose(h1, h2, atol=1e-5)


def test_core_mem_accessor():
    """core.mem is the public scratchpad accessor: in window mode
    it coincides with annotate's return; in block mode (where the
    stream annotates inside forward) it is the only way to read
    the state — and the content is passed back as mem0."""
    m = model(20, block_size=8).eval()
    # window (N <= block_size): the caller invokes annotate and
    # the return value is the state
    ids, pad = _ids(2, 3)
    with torch.no_grad():
        _, h = m(ids, pad, causal=True)
        ret = m.annotate(h, torch.rand(2, 3), pad)
    assert ret is m.mem
    # blocks (N > block_size): the stream annotates at every
    # block and the state is read from mem
    ids, pad = _ids(2, 24)
    n_written = [0]

    def write(a, h_j, p_j):
        n_written[0] += 1
        # surprise with a sharp peak: the quartile fence
        # certainly selects it
        s = torch.zeros(h_j.size(0), h_j.size(1))
        s[:, -1] = 1e6
        return s
    with torch.no_grad():
        m(ids, pad, causal=True, write=write)
    assert n_written[0] == 3        # 12/4 blocks
    assert all(t.dim() == 2 and
               t.size(1) == D_SMALL
               for t in m.mem)
    # position 0 is always traced: every block leaves at least
    # one trace per element
    assert all(t.size(0) >= 3 for t in m.mem)
    # and the scratchpad is passed back as mem0
    m2 = model(20, block_size=4, seed=1).eval()
    with torch.no_grad():
        z, h = m2(ids, pad, causal=True,
                  mem0=m.mem)
    assert torch.isfinite(h).all()


def test_blocks_with_padding_finite():
    """Blocks made only of padding must not produce NaN."""
    for training in (False, True):
        m = model(20, block_size=4)
        m.train(training)
        ids, pad = _ids(2, 16, pad_from=[5, 16])
        z, h = m(ids, pad, causal=True)
        assert torch.isfinite(z).all()
        assert torch.isfinite(h).all()


def test_grow_preserves_function():
    m = model(20, comm=False, block_size=4).eval()
    with torch.no_grad():
        m.zinj.weight.normal_(0, 0.1)
    ids, pad = _ids(2, 12)
    z1, h1 = m(ids, pad, causal=True)
    m.grow()
    assert m.K == 3 and len(m.upd.blocks) == 3
    z2, h2 = m.eval()(ids, pad, causal=True)
    assert z2.shape[1] == 3
    assert torch.allclose(h1, h2, atol=1e-5)
    assert torch.allclose(z1, z2[:, :2], atol=1e-5)


def test_load_old_checkpoint():
    m = model(20, K=2)
    old = {k: v for k, v in m.state_dict().items()
           if not k.startswith('upd.')}
    for k, v in m.upd.blocks[0].state_dict().items():
        old['upd.' + k] = v.clone()
    m2 = model(20, K=2, seed=5)
    m2.load_state_dict(old)
    for b in m2.upd.blocks:
        for k, v in b.state_dict().items():
            assert torch.equal(v, old['upd.' + k])


def test_param_count():
    m = MultiUniverse(50, K=1, enc_layers=1, d=32, m=4)
    assert param_count(m) > 0


def test_grow_projected_preserves_function():
    m = model(20, K=2, init='projected', comm=False,
              block_size=4).eval()
    with torch.no_grad():
        m.zinj.weight.normal_(0, 0.1)
    ids, pad = _ids(2, 12)
    z1, h1 = m(ids, pad, causal=True)
    m.grow()
    assert m.K == 3 and m.init.K == 3 and len(m.upd.blocks) == 3
    assert m.init.W.shape[0] == 3 and m.init.b.shape[0] == 3
    z2, h2 = m.eval()(ids, pad, causal=True)
    assert z2.shape[1] == 3
    assert torch.allclose(h1, h2, atol=1e-5)
    assert torch.allclose(z1, z2[:, :2], atol=1e-5)

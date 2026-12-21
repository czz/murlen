import torch

from murlen.store import Store
from murlen.gateway import Gateway
from helpers import model


def _scratchpad():
    return model(20, block_size=4).eval().scratchpad


def _surprise(n, spike=()):
    s = torch.ones(1, n) * 0.1
    for p in spike:
        s[0, p] = 9.0
    return s


def _wake(en, seq, spike=()):
    ids = torch.tensor([seq])
    pad = torch.zeros_like(ids, dtype=torch.bool)
    return en.wake(ids, _surprise(len(seq), spike),
                   pad, _scratchpad())


def test_episode_only_if_it_writes(tmp_path):
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    assert _wake(en, [3, 5, 7, 9, 4, 6, 8, 2],
                 spike=(3,)) == 1
    assert _wake(en, [3, 5, 7, 9, 4, 6, 8, 2]) == 0
    assert len(en._day) == 1


def test_boundary_alone_is_not_enough(tmp_path):
    """The episode boundary is always traced: it does not count
    as a reason to archive."""
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    assert _wake(en, [3, 5, 7, 9, 4, 6, 8, 2],
                 spike=(0,)) == 0


def test_sleep_archives_and_replays(tmp_path):
    st = Store(str(tmp_path / 's.jsonl'))
    en = Gateway(st)
    seqs = [[3, 5, 7, 2, 4, 6, 8, 9],
            [4, 6, 8, 3, 5, 7, 9, 2],
            [9, 8, 7, 6, 5, 4, 3, 2]]
    for q in seqs:
        _wake(en, q, spike=(2,))
    replay = en.sleep()
    assert en._day == []
    recs = st.active('episode')
    assert len(recs) == 3 and all(
        r['kind'] == 'episode' for r in recs)
    assert replay == seqs          # birth order


def test_reliving_confirms(tmp_path):
    """The same episode lived again is a true confirmation
    (identity over symbols): at consolidation_threshold
    confirmations -> consolidated."""
    st = Store(str(tmp_path / 's.jsonl'))
    en = Gateway(st)
    for _ in range(3):
        _wake(en, [3, 5, 7, 2, 4, 6, 8, 9],
              spike=(2,))
        en.sleep()
    r = st.active('episode')[0]
    assert r['n_confirmations'] == 2
    assert r['state'] == 'consolidated'


def test_replay_excludes_forgotten(tmp_path):
    st = Store(str(tmp_path / 's.jsonl'))
    en = Gateway(st)
    for i in range(6):
        _wake(en, [i, 10 + i, 20 + i, 30 + i,
                   40 + i, 50 + i, 60 + i, 70 + i],
              spike=(2,))
    replay = en.sleep(recent=2)
    expected = [[i, 10 + i, 20 + i, 30 + i,
                 40 + i, 50 + i, 60 + i, 70 + i]
                for i in (4, 5)]
    assert replay == expected


def test_episodes_survive_reload(tmp_path):
    p = str(tmp_path / 's.jsonl')
    en = Gateway(Store(p))
    _wake(en, [3, 5, 7, 2, 4, 6, 8, 9], spike=(2,))
    en.sleep()
    en.store.close()
    en2 = Gateway(Store(p))
    assert en2.sleep() == [[3, 5, 7, 2, 4, 6, 8, 9]]


def test_undelivered_episodes_survive_crash(tmp_path):
    """A process that dies after wake but before sleep must not
    lose the day: the buffer is persisted as it is captured,
    and the next gateway on the same store recovers it."""
    p = str(tmp_path / 's.jsonl')
    en = Gateway(Store(p))
    seq = [3, 5, 7, 2, 4, 6, 8, 9]
    assert _wake(en, seq, spike=(2,)) == 1
    # crash: no sleep, no close — the object is simply lost
    del en
    en2 = Gateway(Store(p))
    assert en2.sleep() == [seq]


def test_sleep_clears_the_day_buffer(tmp_path):
    """After delivery the persisted buffer is empty: episodes
    are not delivered twice at the next startup."""
    p = str(tmp_path / 's.jsonl')
    en = Gateway(Store(p))
    seq = [3, 5, 7, 2, 4, 6, 8, 9]
    _wake(en, seq, spike=(2,))
    en.sleep()
    en2 = Gateway(Store(p))
    # nothing pending: sleep returns only the archived replay
    assert en2._day == []


def test_wake_with_learned_gate_uses_gate_weights(tmp_path):
    """mem_gate path: what deserves the archive is decided by the
    learned gate, not by surprise. The selection must be the
    gate's own decision (weight above the sigmoid midpoint) —
    the quartile fence is the statistical surrogate for when
    nothing is learned, and on the smooth bounded distribution
    of a sigmoid it would never fire."""
    m = model(20, block_size=4, mem_gate=True).eval()
    torch.manual_seed(0)
    d = m.scratchpad.write_gate.in_features
    with torch.no_grad():
        m.scratchpad.write_gate.weight.normal_(0, 0.1)
        m.scratchpad.write_gate.bias.zero_()
        h = torch.randn(1, 12, d)
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    seq = [3, 5, 7, 9, 4, 6, 8, 2, 10, 12, 11, 13]
    ids = torch.tensor([seq])
    pad = torch.zeros_like(ids, dtype=torch.bool)
    with torch.no_grad():
        g = torch.sigmoid(
            m.scratchpad.write_gate(h)).squeeze(-1)
        # self-verification: the gate must actually open beyond
        # the boundary here — otherwise the test passes
        # vacuously on either path
        assert bool((g[0, 1:] > 0.5).any())
        # surprise is zero everywhere: the fence path would
        # select NOTHING — a positive answer can only come
        # from the gate path
        surprise = torch.zeros(1, len(seq))
        assert en.wake(ids, surprise, pad,
                       m.scratchpad, h=h) == 1


def test_wake_with_learned_gate_closed_writes_nothing(tmp_path):
    """A gate that stays closed everywhere: the window does not
    deserve the archive, whatever the surprise says."""
    m = model(20, block_size=4, mem_gate=True).eval()
    torch.manual_seed(0)
    d = m.scratchpad.write_gate.in_features
    with torch.no_grad():
        m.scratchpad.write_gate.weight.normal_(0, 0.1)
        m.scratchpad.write_gate.bias.fill_(-20.)
        h = torch.randn(1, 12, d)
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    seq = [3, 5, 7, 9, 4, 6, 8, 2, 10, 12, 11, 13]
    ids = torch.tensor([seq])
    pad = torch.zeros_like(ids, dtype=torch.bool)
    with torch.no_grad():
        g = torch.sigmoid(
            m.scratchpad.write_gate(h)).squeeze(-1)
        assert not bool((g[0, 1:] > 0.5).any())
        surprise = torch.full((1, len(seq)), 9.)
        assert en.wake(ids, surprise, pad,
                       m.scratchpad, h=h) == 0


def test_wake_learned_gate_requires_h(tmp_path):
    """With mem_gate the fence cannot run on surprise: calling
    wake without h is an error, not a silent fallback."""
    import pytest
    m = model(20, block_size=4, mem_gate=True).eval()
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    ids = torch.tensor([[3, 5, 7, 9]])
    pad = torch.zeros_like(ids, dtype=torch.bool)
    with pytest.raises(ValueError):
        en.wake(ids, torch.ones(1, 4), pad, m.scratchpad)


def test_sleep_interrogate_returns_suffixes(tmp_path):
    """Re-interrogation: every episode comes back from each of
    its entry points — all suffixes of length > 1, longest
    first, episodes in birth order. The first suffix IS the
    verbatim episode; positions no longer name the content."""
    en2 = Gateway(Store(str(tmp_path / 's2.jsonl')))
    ep1 = [3, 5, 7, 2, 4, 6, 8, 9]
    ep2 = [9, 8, 7, 6, 5, 4, 3, 2]
    for q in (ep1, ep2):
        _wake(en2, q, spike=(2,))
    replay = en2.sleep(replay='interrogate')
    assert replay == [
        ep1] + [ep1[i:] for i in range(1, 7)] + [
        ep2] + [ep2[i:] for i in range(1, 7)]
    # self-verification: suffixes shrink by one symbol each,
    # shortest keeps length 2 — nothing shorter is predictable
    assert all(len(r) >= 2 for r in replay)
    assert len(replay) == 14


def test_sleep_verbatim_is_the_default(tmp_path):
    """Backwards compatibility: no replay argument -> verbatim."""
    st = Store(str(tmp_path / 's.jsonl'))
    en = Gateway(st)
    seq = [3, 5, 7, 2, 4]
    _wake(en, seq, spike=(2,))
    assert en.sleep() == [seq]
    assert en.sleep(replay='verbatim') == [seq]


def test_sleep_rebind_preserves_structure_not_content(tmp_path):
    """Rebinding: the renaming is a bijection over the alphabet
    of the active episodes — equality structure preserved
    exactly, content scrambled, alphabet shared. The archive
    keeps the true episodes; the seed makes it reproducible."""
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    ep = [3, 5, 3, 7, 5, 3, 8, 2]
    _wake(en, ep, spike=(2,))
    out = en.sleep(replay='rebind', seed=0)
    assert len(out) == 1 and len(out[0]) == len(ep)
    r = out[0]
    # structure: equalities and inequalities are invariant
    for i in range(len(ep)):
        for j in range(len(ep)):
            assert (ep[i] == ep[j]) == (r[i] == r[j])
    # content: not the episode as lived (measure-zero accident
    # excluded by the fixed seed)
    assert r != ep
    # the alphabet is the union of the episode's symbols
    assert set(r) <= set(ep)
    # reproducibility
    en2 = Gateway(Store(str(tmp_path / 's.jsonl')))
    assert en2.sleep(replay='rebind', seed=0) == out
    # the archive keeps the TRUE episode, unscrambled
    assert en.store.active('episode')[0][
        'params']['symbols'] == ep


def test_sleep_unknown_replay_mode_rejected(tmp_path):
    import pytest
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    with pytest.raises(ValueError):
        en.sleep(replay='shuffle')


def test_real_boundary_with_annotate(tmp_path):
    """Same surprise for annotate and for the door: traces written
    in the scratchpad and the archived episode coincide."""
    m = model(20, block_size=4).eval()
    en = Gateway(Store(str(tmp_path / 's.jsonl')))
    seq = [3, 5, 7, 9, 4, 6, 8, 2, 10, 12, 11, 13]
    ids = torch.tensor([seq])
    pad = torch.zeros_like(ids, dtype=torch.bool)
    with torch.no_grad():
        _, h = m(ids, pad, causal=True)
        surprise = _surprise(len(seq), spike=(3, 6))
        mem = m.annotate(h, surprise, pad)
        assert en.wake(ids, surprise, pad,
                       m.scratchpad) == 1
    assert mem is not None and mem[0].size(0) == 3
    assert en.sleep() == [seq]

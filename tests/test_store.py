import json

import pytest

from murlen.store import Store


def _rule(st, source=9, target=1):
    return st.add('transformation', 'alternation',
                  {'from': source, 'to': target, 'n': 1}, 'test',
                  identity={'from': source, 'to': target})


def test_lifecycle(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'))
    r = _rule(st)
    assert r['state'] == 'candidate'
    st.confirm(r)
    assert st.latest(r['id'])['state'] == 'candidate'
    st.confirm(r)
    assert st.latest(r['id'])['state'] == 'consolidated'
    st.contradict(r, 'counterexample')
    u = st.latest(r['id'])
    assert u['state'] == 'demoted' and u['n_contradictions'] == 1


def test_reobserving_confirms(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'))
    _rule(st)
    _rule(st)
    r = _rule(st)
    assert r['n_confirmations'] == 2 and r['state'] == 'consolidated'


def test_identical_reload(tmp_path):
    p = str(tmp_path / 'm.jsonl')
    st = Store(p)
    r = _rule(st)
    st.confirm(r)
    _rule(st, 4, 5)
    st2 = Store(p)
    assert st2.records == st.records
    assert st2.audit() == st.audit()


def test_truncated_tail(tmp_path):
    p = tmp_path / 'm.jsonl'
    st = Store(str(p))
    _rule(st)
    with open(p, 'a') as f:
        f.write('{"id": "brok')
    st2 = Store(str(p))
    assert len(st2.records) == 1
    rows = p.read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])


def test_revise_and_active(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'))
    r = _rule(st)
    r2 = st.revise(r, 'reason', {'from': 9, 'to': 2})
    assert r2['version'] == 2 and r2['state'] == 'candidate'
    act = st.active('transformation')
    assert len(act) == 1 and act[0]['version'] == 2


def test_forget(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'))
    for i in range(6):
        _rule(st, i, i + 1)
    assert st.forget('transformation', recent=2) == 4
    assert len(st.active('transformation')) == 2


def _observe(st, times):
    for _ in range(times):
        rec = st.add('f', 'swap', {'a': 1}, 'test')
    return rec


def test_consolidation_default_three_observations(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'))
    assert _observe(st, 2)['state'] == 'candidate'
    assert _observe(st, 1)['state'] == 'consolidated'


def test_consolidation_threshold_configurable(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'), consolidation_threshold=4)
    assert _observe(st, 4)['state'] == 'candidate'
    assert _observe(st, 1)['state'] == 'consolidated'


def test_similar_only_current_state(tmp_path):
    """similar looks at current state: a demoted rule no longer
    returns through its old versions."""
    st = Store(str(tmp_path / 'm.jsonl'))
    r = _rule(st)
    st.confirm(r)
    st.contradict(r, 'counterexample')
    assert st.similar({'from': 9, 'to': 1},
                      'transformation') == []


def test_similar_no_duplicates(tmp_path):
    """Multiple versions of the same rule do not occupy multiple
    top-k slots: one rule, one entry."""
    st = Store(str(tmp_path / 'm.jsonl'))
    r = _rule(st)
    st.confirm(r)
    out = st.similar({'from': 9, 'to': 1},
                     'transformation')
    assert len(out) == 1


def test_missing_record_clear_error(tmp_path):
    """confirm/contradict/revise on a record never seen in this
    store: KeyError, not TypeError on None."""
    st = Store(str(tmp_path / 'm.jsonl'))
    other = Store(str(tmp_path / 'other.jsonl'))
    r = _rule(other)
    for op in (lambda: st.confirm(r),
               lambda: st.contradict(r, 'x'),
               lambda: st.revise(r, 'x', {})):
        with pytest.raises(KeyError):
            op()


def test_consolidation_threshold_configurable_confirm(tmp_path):
    st = Store(str(tmp_path / 'm.jsonl'), consolidation_threshold=3)
    rec = st.add('f', 'swap', {'a': 1}, 'test')
    st.confirm(rec)
    st.confirm(rec)
    assert st.latest(rec['id'])['state'] == 'candidate'
    st.confirm(rec)
    assert st.latest(rec['id'])['state'] == 'consolidated'


def test_legacy_italian_schema_is_migrated(tmp_path):
    p = tmp_path / 'legacy.jsonl'
    legacy = {
        'id': json.dumps(['episodio', 'vissuto', {'simboli': [3, 5]}],
                         sort_keys=True),
        'tipo': 'episodio',
        'famiglia': 'episodio',
        'forma': 'vissuto',
        'parametri': {'simboli': [3, 5]},
        'stato': 'candidata',
        'nato': 0,
        'n_confirm': 0,
        'n_contra': 0,
        'versione': 1,
        'provenienza': 'gateway'}
    p.write_text(json.dumps(legacy) + '\n')
    st = Store(str(p))
    rec = st.records[0]
    assert rec['kind'] == 'episode'
    assert rec['family'] == 'episode'
    assert rec['form'] == 'lived'
    assert rec['params'] == {'symbols': [3, 5]}
    assert rec['state'] == 'candidate'
    assert rec['n_confirmations'] == 0
    assert rec['n_contradictions'] == 0
    # re-observing the same episode confirms the legacy record
    # instead of creating a duplicate under a new id
    out = st.add('episode', 'lived', {'symbols': [3, 5]},
                 'gateway', kind='episode')
    assert out['id'] == legacy['id']
    assert out['n_confirmations'] == 1
    assert len(st.active('episode')) == 1

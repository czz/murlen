"""scale_store — the Store thresholds, measured.

CONSOLIDATION_THRESHOLD (how many confirmations before
believing) and forget's recent (how much oblivion) have
been declared, never measured.

Simulated world: recurrent true rules (zipf: few frequent,
many rare) + noise observed once. Measure: precision (were
the consolidated ones recurrent?) and recall (did the
recurrent ones consolidate?), plus how much oblivion it
takes to keep the latest without erasing the past.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.store import Store, _rid      # noqa: E402

N_TRUE, N_NOISE, RECURRENT = 40, 300, 3


def world(seed=0):
    """Observations: 40 true rules with zipf-like
    frequencies, 300 noise rules seen 1-2 times.
    -> list of (form, is true)."""
    import random
    r = random.Random(seed)
    freq = sorted((1 / (i + 1) for i in
                   range(N_TRUE)), reverse=True)
    tot = sum(freq)
    stream = []
    for i, f in enumerate(freq):
        for _ in range(int(f / tot * 400) + 1):
            stream.append(('v%d' % i, True))
    for i in range(N_NOISE):
        for _ in range(r.randint(1, 2)):
            stream.append(('n%d' % i, False))
    r.shuffle(stream)
    return stream


def probe_consolidate(m, seed=0):
    st = Store(os.path.join(
        tempfile.mkdtemp(), 's.jsonl'),
        consolidation_threshold=m)
    true = set()
    for form, is_true in world(seed):
        if is_true:
            true.add(form)
        st.add('f', form, {'x': form}, 'world',
               identity=[form])
    cons = {r['form'] for r in st.consolidated()}
    prec = len(cons & true) / max(len(cons), 1)
    # recurrent: seen >= RECURRENT times
    rec = true  # the true ones are all recurrent
    rec_cons = cons & rec
    return prec, len(rec_cons), len(cons)


def probe_recent(recent, n=2000, seed=0):
    """2000 never-confirmed episodes + a few confirmed
    rules. forget must keep the latest without touching
    the confirmed ones."""
    st = Store(os.path.join(
        tempfile.mkdtemp(), 's.jsonl'))
    alive = []
    for i in range(n):
        r = st.add('ep', 'e%d' % i, {'i': i},
                   'world', identity=[i])
        if i % 100 == 7:      # some confirmed
            st.confirm(r)
            alive.append('e%d' % i)
    before = len(st.active('ep'))
    st.forget('ep', recent=recent)
    after = st.active('ep')
    conf_alive = all(any(r['form'] == v
                         for r in after)
                     for v in alive)
    return before, len(after), conf_alive


if __name__ == '__main__':
    print('scale_store — Store thresholds')
    print()
    print('CONSOLIDATION_THRESHOLD: consolidated true / all '
          '(precision) and how many recurrent '
          'consolidated')
    for m in (1, 2, 3, 5):
        prec, n_rec, n_cons = probe_consolidate(m)
        print('  m=%d  prec=%.2f  recurrent '
              'consolidated=%d/%d  tot.cons=%d'
              % (m, prec, n_rec, N_TRUE, n_cons))
    print()
    print('recent (forget on 2000 episodes):')
    for r_ in (50, 500, 5000):
        before, after, ok = probe_recent(r_)
        print('  recent=%-5d active %d -> %d  '
              'confirmed preserved: %s'
              % (r_, before, after, ok))

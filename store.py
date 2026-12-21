"""store — persistent memory on disk.

Schema mem_schema_v2: append-only JSONL, never overwritten;
n_confirmations/n_contradictions; ambiguity preserved
(competing rules retained); identical reload. Rules are
candidates verified BEFORE use — NEVER implicit precedence.

States: candidate -> consolidated (>= m confirmations after
the first observation; m = consolidation_threshold) ->
demoted (counterexample recorded). Rules never confirmed
and no longer recent are forgotten. Every state remains
inspectable.
"""
import bisect
import json
import os

CONSOLIDATION_THRESHOLD = 2  # confirmations after the first
                             # observation needed to consolidate

def _rid(rec):
    """Stable id: family+form+params."""
    return json.dumps(
        [rec['family'], rec['form'],
         rec.get('params', [])],
        sort_keys=True)


def _fv(k, v):
    """Index key for a params field (same serialization as _rid)."""
    return (k, json.dumps(v, sort_keys=True))


class Store:
    def __init__(self, path,
                 consolidation_threshold=CONSOLIDATION_THRESHOLD):
        self.path = path
        self.consolidation_threshold = consolidation_threshold
        self.records = []
        self._by_id = {}
        self._inv = {}    # (field, value) -> {id}
        self._by_n = {}   # family -> [(n_confirmations, id)]
        self._f = None
        if os.path.exists(path):
            broken = None
            with open(path) as f:
                while True:
                    pos = f.tell()
                    ln = f.readline()
                    if not ln:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec = json.loads(ln)
                    except ValueError:
                        # a tail truncated by a kill during
                        # append: the incomplete record never
                        # existed
                        broken = pos
                        break
                    self._index(rec)
            if broken is not None:
                with open(path, 'r+') as f:
                    f.truncate(broken)

    def _index(self, rec):
        self.records.append(rec)
        rid = rec.get('id')
        if not rid:
            return
        old = self._by_id.get(rid)
        if old is not None:
            self._remove(old)
        self._by_id[rid] = rec
        self._add_indexes(rec)

    def _add_indexes(self, rec):
        """Recall indexes: params fields and n_confirmations order."""
        rid = rec['id']
        p = rec.get('params')
        if isinstance(p, dict):
            for k, v in p.items():
                self._inv.setdefault(
                    _fv(k, v), set()).add(rid)
        lst = self._by_n.setdefault(
            rec.get('family'), [])
        bisect.insort(lst, (
            rec.get('n_confirmations', 0), rid))

    def _remove(self, rec):
        """Remove the previous version from indexes before replacement."""
        rid = rec['id']
        p = rec.get('params')
        if isinstance(p, dict):
            for k, v in p.items():
                s = self._inv.get(_fv(k, v))
                if s is not None:
                    s.discard(rid)
                    if not s:
                        del self._inv[_fv(k, v)]
        lst = self._by_n.get(rec.get('family'))
        if lst:
            pos = bisect.bisect_left(lst, (
                rec.get('n_confirmations', 0), rid))
            if pos < len(lst) and lst[pos][1] == rid:
                lst.pop(pos)

    def _emit(self, rec):
        self._index(rec)
        if self._f is None:
            self._f = open(self.path, 'a')
        self._f.write(json.dumps(rec) + '\n')
        self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __del__(self):
        self.close()

    def add(self, family, form, params, source,
            kind='rule', identity=None):
        rid = _rid({'family': family,
                    'form': form,
                    'params': identity
                    if identity is not None
                    else params})
        st = self._by_id.get(rid)
        if st is not None:
            # a demoted or forgotten rule observed again in the
            # world is evidence for the rule, not noise: it
            # returns candidate and must re-earn consolidation —
            # the counterevidence stays in its history
            if st['state'] in ('demoted', 'forgotten'):
                self._emit({**st,
                            'params': params,
                            'state': 'candidate',
                            'n_confirmations': 0})
                return self.latest(rid)
            # the same form observed again in the world is a
            # verified episode: evidence updates, the count grows,
            # and the state evolves
            n = st['n_confirmations'] + 1
            state = st['state']
            if state == 'candidate' and \
                    n >= self.consolidation_threshold:
                state = 'consolidated'
            self._emit({**st,
                        'params': params,
                        'n_confirmations': n,
                        'state': state})
            return self.latest(rid)
        rec = {
            'id': rid,
            'kind': kind,
            'family': family,
            'form': form,
            'params': params,
            'state': 'candidate',
            'born': len(self.records),
            'n_confirmations': 0,
            'n_contradictions': 0,
            'version': 1,
            'source': source}
        self._emit(rec)
        return rec

    def latest(self, rid):
        """Latest state of a rule (O(1) index)."""
        return self._by_id.get(rid)

    def _current_state(self, rec):
        """Current state of the record. KeyError if the record is
        not in this store — not a TypeError on None."""
        st = self.latest(rec['id'])
        if st is None:
            raise KeyError(rec['id'])
        return st

    def similar(self, params, family, k=3):
        """Recall by similarity: records with the most fields equal
        to those given. Every rule counts only in its current state:
        old versions remain history, not candidates (a demoted rule
        does not return, no duplicates)."""
        def score(r):
            p = r['params']
            # matches count; Hebbian reinforcement rewards memories
            # already recalled
            return sum(1 for kk, vv in params.items()
                       if p.get(kk) == vv) + \
                r.get('n_confirmations', 0) * 0.25
        # candidates from the inverted index: those sharing at least
        # one field, plus the top-k by n_confirmations in the family
        # (they can win even with 0 matches)
        ids = set()
        for kk, vv in params.items():
            ids |= self._inv.get(_fv(kk, vv), set())
        for n, rid in self._by_n.get(family, [])[-k:]:
            ids.add(rid)
        cand = [r for rid in ids
                if (r := self._by_id.get(rid)) is not None
                and r.get('family') == family
                and r['state'] not in ('demoted', 'forgotten')]
        return sorted(cand, key=score, reverse=True)[:k]

    def confirm(self, rec):
        """Verified episode: +1; at consolidation_threshold
        confirmations -> consolidated."""
        st = self._current_state(rec)
        state = st['state']
        n = st['n_confirmations'] + 1
        if state == 'candidate' and \
                n >= self.consolidation_threshold:
            state = 'consolidated'
        self._emit({**st,
                    'n_confirmations': n,
                    'state': state})

    def contradict(self, rec, evidence):
        """Counterexample: rule outside the fast path; evidence recorded."""
        st = self._current_state(rec)
        self._emit({**st,
                    'n_contradictions':
                        st['n_contradictions'] + 1,
                    'state': 'demoted',
                    'last_counterevidence': evidence})

    def revise(self, rec, reason, new_params):
        """New version: old one inspectable, never lost."""
        st = self._current_state(rec)
        self._emit({**st,
                    'params': new_params,
                    'version': st['version'] + 1,
                    'state': 'candidate',
                    'n_confirmations': 0,
                    'reason': reason})
        return self.latest(rec['id'])

    def active(self, family=None):
        """Non-demoted rules, current state. Without a family only
        kind='rule' records; with a family all kinds — forget needs
        it to let episodes decay too."""
        out = []
        for r in self._by_id.values():
            if family is None:
                if r.get('kind') != 'rule':
                    continue
            elif r.get('family') != family:
                continue
            if r['state'] not in ('demoted', 'forgotten'):
                out.append(r)
        return out

    def forget(self, family, recent=500):
        """Forgetting: episodes never reinforced and no longer recent decay."""
        cand = self.active(family)
        if len(cand) <= recent:
            return 0
        d = 0
        for r in cand[:len(cand) - recent]:
            if r['n_confirmations'] == 0:
                self._emit({**r, 'state': 'forgotten'})
                d += 1
        return d

    def consolidated(self):
        return [r for r in self.active()
                if r['state'] == 'consolidated']

    def audit(self):
        return {
            'n_records': len(self.records),
            'active': len(self.active()),
            'consolidated': len(self.consolidated()),
            'demoted': sum(
                1 for r in self._by_id.values()
                if r.get('kind') == 'rule'
                and r['state'] == 'demoted')}

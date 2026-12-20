"""gateway — the door between the scratchpad and the archive.

Bidirectional message broker between scratchpad traces and
persistent memory (Store):

- `wake`: a lived window that leaves traces in the scratchpad
  (beyond the episode boundary, which is always traced) is
  recorded as an episode of the day — raw symbols, no
  interpretation;
- `sleep`: the day's episodes enter the archive (Store),
  forgetting runs over those never reinforced, and active
  episodes return as replay material for consolidation.

Scratchpad traces are h vectors without symbols: the
archivable episode is the window that produced them, captured
at the boundary. The choice of what deserves memory remains
the scratchpad's (its quartile fence) — here the only question
is "did this window write?". It covers the fence path; the
learned-gate variant (mem_gate) is not connected yet.

The day buffer is in RAM: a process that dies before sleep
loses episodes not yet delivered to the archive.
"""


class Gateway:
    """Gateway <-> archive (Store).

    `wake` collects the episodes of the day; `sleep` delivers
    them to the archive and returns replay material."""

    def __init__(self, store):
        self.store = store
        self._day = []   # lived episodes, not yet delivered

    def wake(self, ids, surprise, pad, scratchpad):
        """Record lived windows (B,N) that left traces beyond the
        boundary: for each batch element the choice is the
        scratchpad's own. -> number of episodes recorded."""
        s = surprise[:, 1:]
        p = pad[:, 1:]
        if not s.numel():
            return 0
        sel = scratchpad.select_values(s, p)
        n0 = 0
        for b in range(ids.size(0)):
            if not bool(sel[b].any()):
                continue
            n = int((~pad[b]).sum())
            self._day.append(ids[b, :n].tolist())
            n0 += 1
        return n0

    def sleep(self, recent=None):
        """Deliver episodes to the archive (observing the same
        episode again in the world = true confirmation, decided
        by the Store through symbol identity), decay never-
        reinforced episodes, and return replay material: active
        episodes in birth order. `recent` passes the retention
        limit to the Store's forget."""
        for ep in self._day:
            self.store.add('episode', 'lived',
                           {'symbols': ep},
                           'gateway',
                           kind='episode')
        self._day = []
        self.store.forget(
            'episode',
            **({'recent': recent}
               if recent is not None else {}))
        act = self.store.active('episode')
        act.sort(key=lambda r: r['born'])
        return [r['params']['symbols'] for r in act]

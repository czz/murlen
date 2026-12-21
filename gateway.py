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
is "did this window write?". With the fence path the answer
comes from surprise; with the learned gate (mem_gate) the
choice is the gate's own — a position counts when its weight
passes the sigmoid midpoint: the fence is the statistical
surrogate for when nothing is learned, and on the smooth
bounded distribution of a sigmoid it would never fire.

The day buffer is not only in RAM: every captured episode is
appended at once to a sidecar file (`store path + '.day'`),
one JSON row per episode. A process that dies before sleep
finds the undelivered day on disk and the next gateway on the
same store recovers it; sleep empties the file after delivery.
A row truncated by a kill mid-write is dropped at load — it
never existed, same rule as the archive.
"""
import json
import os

import torch


class Gateway:
    """Gateway <-> archive (Store).

    `wake` collects the episodes of the day; `sleep` delivers
    them to the archive and returns replay material."""

    def __init__(self, store):
        self.store = store
        self._day = []   # lived episodes, not yet delivered
        self._daypath = store.path + '.day'
        if os.path.exists(self._daypath):
            with open(self._daypath) as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        self._day.append(json.loads(ln))
                    except ValueError:
                        # tail truncated by a kill mid-write:
                        # the incomplete episode never existed
                        break

    def wake(self, ids, surprise, pad, scratchpad, h=None):
        """Record lived windows (B,N) that left traces beyond the
        boundary: for each batch element the choice is the
        scratchpad's own. With a learned write gate the choice
        is the gate's own decision — weight above the sigmoid
        midpoint, computed from `h` (required): the quartile
        fence is the statistical surrogate for when nothing is
        learned, and on the smooth bounded distribution of a
        sigmoid it would never fire. -> episodes recorded."""
        if scratchpad.write_gate is not None:
            if h is None:
                raise ValueError(
                    'learned write gate: h is required — the '
                    'choice is the gate, not surprise')
            with torch.no_grad():
                v = torch.sigmoid(
                    scratchpad.write_gate(h)).squeeze(-1)
            s = v[:, 1:]
            p = pad[:, 1:]
            if not s.numel():
                return 0
            sel = (s > 0.5) & ~p
        else:
            s = surprise[:, 1:]
            p = pad[:, 1:]
            if not s.numel():
                return 0
            sel = scratchpad.select_values(s, p)
        n0 = 0
        captured = []
        for b in range(ids.size(0)):
            if not bool(sel[b].any()):
                continue
            n = int((~pad[b]).sum())
            captured.append(ids[b, :n].tolist())
            n0 += 1
        if captured:
            # persisted at once, before being vulnerable in RAM:
            # a crash after this line loses nothing
            with open(self._daypath, 'a') as f:
                for ep in captured:
                    f.write(json.dumps(ep) + '\n')
            self._day.extend(captured)
        return n0

    def sleep(self, recent=None, replay='verbatim'):
        """Deliver episodes to the archive (observing the same
        episode again in the world = true confirmation, decided
        by the Store through symbol identity), decay never-
        reinforced episodes, and return replay material: active
        episodes in birth order. `recent` passes the retention
        limit to the Store's forget.
        `replay` chooses the shape of the material:
        - 'verbatim': every episode as it was lived. The measured
          defect (probe_replay): the same sequence in the same
          positions is learned by heart in the weights — the
          network does not need the retrieval channel, because
          position already names the content;
        - 'interrogate': every episode re-proposed from each of
          its entry points — all its suffixes of length > 1,
          longest first. The fact is the same but the position
          no longer identifies the content: what predicts the
          continuation is the content itself, which is exactly
          the question the memory channel answers. Nothing is
          added and nothing invented — the material is the
          episode, interrogated."""
        for ep in self._day:
            self.store.add('episode', 'lived',
                           {'symbols': ep},
                           'gateway',
                           kind='episode')
        self._day = []
        # delivered to the archive: the day file is emptied —
        # truncating before delivery would expose to a crash
        # mid-delivery, after it the worst case is one more
        # spurious confirmation, never a lost episode
        with open(self._daypath, 'w'):
            pass
        self.store.forget(
            'episode',
            **({'recent': recent}
               if recent is not None else {}))
        act = self.store.active('episode')
        act.sort(key=lambda r: r['born'])
        eps = [r['params']['symbols'] for r in act]
        if replay == 'verbatim':
            return eps
        if replay == 'interrogate':
            out = []
            for ep in eps:
                out.extend(ep[i:] for i in range(len(ep) - 1))
            return out
        raise ValueError('unknown replay mode: %r' % (replay,))

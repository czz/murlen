"""How many readings per fact does a WHOLE book offer?

probe_far_references (2-window pieces): far reuse ~
2.7 positions/piece, below the knee of ~4 readings per
fact that lights up the channel. But the pieces were short —
a whole book can reuse names/terms across chapters. Here
the pure statistics on the complete text, no model:

for every context of G characters repeated in the book:
- total occurrences (the "readings per fact")
- FAR readings: occurrences at distance > FIELD from the
  previous one — those where the trace is the only way
- continuation consistent with the first occurrence
  (deterministic) or not

If the contexts with >=4 far readings are many, the load
for the reader exists in the whole book and the answer is
"reading enough suffices". If they are few even on long
texts, the density of non-local reuse is rare by
nature — and the channel must be fed differently.

python murlen/tests/probe_book_density.py [per_language|FOLDER]"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from universes_book import books  # noqa: E402
from probe_book_field import FIELD  # noqa: E402

G = 16


def book_stats(t):
    """Counts per repeated context: total occurrences and
    far occurrences (>FIELD from the previous one) with
    continuation equal to the first one."""
    first = {}
    occ, lon, last = {}, {}, {}
    for q in range(G, len(t)):
        c = t[q - G:q]
        if c in first:
            occ[c] = occ.get(c, 1) + 1
            q0, sym0 = first[c]
            if q - last[c] > FIELD and t[q] == sym0:
                lon[c] = lon.get(c, 0) + 1
            last[c] = q
        else:
            first[c] = (q, t[q])
            last[c] = q
    return occ, lon


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else '60'
    if os.path.isdir(arg):
        # long books downloaded separately (outside the repo):
        # density on real novels vs wikijunior
        lib = [open(f, encoding='utf-8', errors='ignore'
                    ).read()
               for f in sorted(glob.glob(
                   os.path.join(arg, '*.txt')))]
    else:
        texts = books(per_language=int(arg))
        lib = [t for lst in texts.values() for t in lst]
    print('%d whole books' % len(lib), flush=True)

    n_occ, n_lon, occ_dist = [], [], []
    londisti, lengths = [], []
    for t in lib:
        lengths.append(len(t))
        occ, lon = book_stats(t)
        occ_dist += list(occ.values())
        n_occ.append(len(occ))
        n_lon.append(sum(lon.values()))
        londisti += list(lon.values())
    occ_dist.sort()
    londisti.sort()
    lengths.sort()

    def med(v):
        return v[len(v) // 2] if v else 0

    print('median book length: %d characters' % med(
        lengths))
    print('repeated contexts per book: median %d' % med(
        n_occ))
    print('occurrences per context: median %d, '
          '>=4: %d%%' % (
              med(occ_dist),
              100 * sum(1 for x in occ_dist if x >= 4)
              // max(1, len(occ_dist))))
    print('deterministic far readings per book: '
          'median %d, total %d' % (med(n_lon),
                                   sum(n_lon)))
    if londisti:
        print('far readings per context: median %d, '
              '>=4: %d%% (%d contexts)' % (
                  med(londisti),
                  100 * sum(1 for x in londisti if x >= 4)
                  // len(londisti), len(londisti)))

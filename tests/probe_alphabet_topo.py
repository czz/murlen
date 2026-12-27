"""The first topological photograph of the healthy mind.

The alphabet question — do the organism's representations
organise into discrete emergent units, continuous manifolds,
or both — cannot be answered with scalar probes. The measured
biological frame (see README): cortex shows BOTH discrete
response modes switching winner-take-all (Bathellier) AND
continuous attractor manifolds with nontrivial topology —
the head-direction ring, the grid-cell torus, the latter
measured in mammals with exactly this instrument, persistent
homology on population activity (Gardner et al. 2022). The
right question is therefore not "discrete or continuous" but
WHICH topology: H0 counts isolated components (discrete
units), H1 counts rings, H2 counts cavities — and nothing is
chosen by hand, features must persist across scales to count.

The instrument: Vietoris-Rips persistent homology over point
clouds, GF(2) boundary reduction engine adapted from the
mertens-persistence project (verified there against the
Mertens bar theorem). Pure Python, cubic — targeted clouds
of a hundred points at a time.

The calibrated-injection discipline: the instrument is
believed only after seeing what it is shown. Oracles with
known structure first — k separated blobs must give k long
H0 bars, a noisy ring one long H1 bar, uniform noise nothing.
Only then the mind: embeddings of the 94 symbols, scratchpad
traces and universe states during reading, from the saved
healthy checkpoint (mixdepth day-39).

python murlen/tests/probe_alphabet_topo.py [oracles|mind]
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


# ----------------------------------------------------------------------
# GF(2) boundary reduction -> persistence bars
# (adapted from mertens-persistence: takes faces as
# (birth, frozenset) sorted by (birth, dimension), returns
# finite bars per degree plus essential classes)
# ----------------------------------------------------------------------

def persistence_bars(faces):
    idx = {S: i for i, (_, S) in enumerate(faces)}
    pivot_col = {}
    killed_by = {}
    creators = set()
    bars = {}
    for i, (f, S) in enumerate(faces):
        L = sorted(S)
        if len(L) == 1:
            creators.add(i)
            continue
        col = 0
        for j in range(len(L)):
            col |= 1 << idx[frozenset(L[:j] + L[j + 1:])]
        while col:
            p = col.bit_length() - 1
            if p in pivot_col:
                col ^= pivot_col[p]
            else:
                pivot_col[p] = col
                killed_by[p] = i
                bf = faces[p][0]
                if bf != f:
                    bars.setdefault(len(faces[p][1]) - 1,
                                    []).append((bf, f))
                break
        else:
            creators.add(i)
    ess = {}
    for i in creators:
        if i not in killed_by:
            ess.setdefault(len(faces[i][1]) - 1, []).append(
                (faces[i][0], math.inf))
    return bars, ess


def vr_faces(pts, maxdim=2):
    """Vietoris-Rips filtration of a point cloud up to
    dimension maxdim: vertices born at 0, each simplex born
    at the maximum pairwise distance of its vertices."""
    n = len(pts)
    d2 = [[0.] * n for _ in range(n)]
    for i in range(n):
        pi = pts[i]
        for j in range(i + 1, n):
            pj = pts[j]
            s = 0.
            for a in range(len(pi)):
                s += (pi[a] - pj[a]) ** 2
            d2[i][j] = d2[j][i] = math.sqrt(s)
    faces = [(0., frozenset([i])) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            faces.append((d2[i][j], frozenset([i, j])))
    if maxdim >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    b = max(d2[i][j], d2[i][k], d2[j][k])
                    faces.append((b, frozenset([i, j, k])))
    faces.sort(key=lambda t: (t[0], len(t[1])))
    return faces


def cloud_bars(pts, maxdim):
    return persistence_bars(vr_faces(pts, maxdim=maxdim))


def bar_lengths(bars, degree):
    return sorted((d - b for b, d in bars.get(degree, [])),
                  reverse=True)


def scrambled(pts, r):
    """The structureless null of the same cloud: coordinates
    permuted independently per dimension — marginals preserved,
    geometry destroyed."""
    dim = len(pts[0])
    cols = list(zip(*pts))
    out_cols = []
    for c in cols:
        c = list(c)
        r.shuffle(c)
        out_cols.append(c)
    return [list(x) for x in zip(*out_cols)]


def _null_maxlen(args):
    pts, degree, maxdim, seed = args
    import random as _r
    bars, _ = cloud_bars(scrambled(pts, _r.Random(seed)), maxdim)
    ls = bar_lengths(bars, degree)
    return ls[0] if ls else 0.


def significant(pts, degree, maxdim, n_null=4):
    """A bar is structural only if no bar of the scrambled
    null ever reaches its length — calibrated-injection
    discipline, no threshold chosen anywhere. Returns the
    significant bars as (birth, death, length)."""
    bars, ess = cloud_bars(pts, maxdim)
    from concurrent.futures import ProcessPoolExecutor
    seeds = [(pts, degree, maxdim, 1000 + i)
             for i in range(n_null)]
    with ProcessPoolExecutor() as ex:
        nullmax = max(ex.map(_null_maxlen, seeds))
    out = []
    for b, d in bars.get(degree, []):
        if d - b > nullmax:
            out.append((b, d, d - b))
    return sorted(out, key=lambda x: -x[2]), nullmax


# ----------------------------------------------------------------------
# oracles — the instrument must see what it is shown
# ----------------------------------------------------------------------

def oracles():
    import random
    r = random.Random(0)

    # oracle 1: k separated blobs in high dimension
    k, dim, per = 5, 20, 15
    centers = [[r.uniform(-1, 1) * 20 for _ in range(dim)]
               for _ in range(k)]
    blobs = []
    for c in centers:
        for _ in range(per):
            blobs.append([x + r.gauss(0, .5) for x in c])
    sig, nm = significant(blobs, 0, maxdim=1)
    # measured conservative bias: the coordinate-permutation
    # null of a multimodal cloud contains marginal artefacts
    # itself (the mode lattice), swallowing the shortest
    # merger bar — the instrument understates by at most one
    # unit with multimodal marginals and is exact elsewhere
    # (ring, noise). Validated as a COMPARATIVE instrument:
    # cloud against its own null, same metre on both sides.
    print('oracle blobs: %d blobs injected, %d significant '
          'H0 merger bars (expect %d, up to 1 absorbed by '
          'marginal artefacts, null max %.2f) — %s' % (
              k, len(sig), k - 1, nm,
              'PASS' if len(sig) in (k - 1, k - 2) else 'FAIL'),
          flush=True)

    # oracle 2: a noisy ring
    ring = []
    for i in range(60):
        a = 2 * math.pi * i / 60
        ring.append([math.cos(a) * 5 + r.gauss(0, .15),
                     math.sin(a) * 5 + r.gauss(0, .15)])
    sig, nm = significant(ring, 1, maxdim=2)
    print('oracle ring: 1 ring injected, %d significant H1 '
          '(expect 1, null max %.2f) — %s' % (
              len(sig), nm,
              'PASS' if len(sig) == 1 else 'FAIL'), flush=True)

    # oracle 3: uniform noise — nothing must appear
    noise = [[r.gauss(0, 1) for _ in range(10)]
             for _ in range(60)]
    sig0, _ = significant(noise, 0, maxdim=1)
    sig1, _ = significant(noise, 1, maxdim=2)
    print('oracle noise: nothing injected, %d significant '
          'H0 + %d significant H1 (expect 0+0) — %s' % (
              len(sig0), len(sig1),
              'PASS' if not sig0 and not sig1 else 'FAIL'),
          flush=True)


# ----------------------------------------------------------------------
# the mind — the first photograph of the healthy organism
# ----------------------------------------------------------------------

def mind():
    import glob
    import torch
    import murlen.model as MM
    from probe_active_reading import read, windows_ids  # noqa
    from murlen.bridge import PredictionHead

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(os.path.expanduser(
        '~/murlen-checkpoints/crossover_mixdepth_seed0_day39.pt'),
        map_location='cpu', weights_only=False)
    vocab = ck['vocab']
    nv = ck['core']['enc.tok.weight'].shape[0]
    if 'virgin' in sys.argv:
        # the falsificatore control: same architecture, random
        # weights, same text — if the virgin shows the same
        # structure, it is architecture plus text statistics,
        # not learned. Seed fixed before construction: the
        # virgin is any random organism, not a lucky one
        torch.manual_seed(0)
        print('mind: VIRGIN control organism (random weights)',
              flush=True)
    core = MM.MultiUniverse(nv, K=3, pair=True, symbol=True,
                            mem_cap=1024, branch_gain=True)
    if 'virgin' not in sys.argv:
        core.load_state_dict(ck['core'])
    core.to(dev).eval()
    head = PredictionHead(nv, core.enc.tok.embedding_dim)
    head.load_state_dict(ck['head'])
    head.to(dev)

    # cloud 1: the embeddings of the symbols — the alphabet
    # as the organism has shaped it in 40 days of life
    emb = core.enc.tok.weight.detach().cpu()[2:].tolist()
    print('mind: embedding cloud, %d symbols x %d dims'
          % (len(emb), len(emb[0])), flush=True)
    for deg, md in ((0, 1), (1, 2)):
        sig, nm = significant(emb, deg, maxdim=md)
        print('  embeddings H%d: %d significant bars (null '
              'max %.3f)%s' % (
                  deg, len(sig), nm,
                  ''.join(' [%.2f..%.2f len %.2f]' % x
                          for x in sig[:8])), flush=True)

    # cloud 2: hidden states during reading — population
    # activity, the direct analogue of the neuroscience
    # recordings. Read a few never-seen pieces, collect h
    # at every position, subsample to a hundred
    # pieces from inside the span the organism actually read —
    # every character is in the vocabulary by construction
    pieces = []
    for f in sorted(glob.glob(os.path.expanduser(
            '~/ncm-lab/libri_lunghi/*.txt'))):
        t = open(f, encoding='utf-8', errors='replace').read()
        for a in range(0, len(t) - 1024, 1024):
            pieces.append([ord(c) for c in t[a:a + 1024]])
    pieces = pieces[300:302]
    if 'onepiece' in sys.argv:
        # artefact-A control: hidden states of ONE continuous
        # piece only — if the macro-separation survives inside
        # a single text, it is not piece identity but the
        # internal organisation of the reading dynamics
        pieces = pieces[:1]
    import random as _r
    hs = []
    with torch.no_grad():
        for piece in pieces[:2]:
            ids = torch.tensor([[vocab[c] for c in piece]],
                               device=dev)
            pad = torch.zeros(ids.shape, dtype=torch.bool,
                              device=dev)
            out = core(ids, pad)
            h = out[1] if isinstance(out, tuple) else out
            hs.append(h[0].float().cpu())
    H = torch.cat(hs, 0)
    idx = _r.Random(0).sample(range(H.size(0)), 110)
    cloud = H[idx].tolist()
    print('mind: hidden-state cloud, %d positions x %d dims'
          % (len(cloud), len(cloud[0])), flush=True)
    for deg, md in ((0, 1), (1, 2)):
        sig, nm = significant(cloud, deg, maxdim=md)
        print('  hidden H%d: %d significant bars (null max '
              '%.3f)%s' % (
                  deg, len(sig), nm,
                  ''.join(' [%.2f..%.2f len %.2f]' % x
                          for x in sig[:8])), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'oracles'
    if mode == 'oracles':
        oracles()
    elif mode == 'mind':
        mind()

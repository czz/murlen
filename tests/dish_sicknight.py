"""The sick-organism dish: screening the night-closure candidates.

The 40-day mixdecay campaign refuted allocation: WHO is rehearsed
is irrelevant to chronic corrosion, only total dose matters (see
README). The surviving candidates close the SIZE of the night, and
the sick organism is already saved — crossover_mixsel_seed0_day39.pt
(held-out 5.664, actively drifting). This dish continues that
checkpoint under six night shapes and measures the held-out
trajectory of each. Registered predictions (README, 26 Dec):

- ctrl (200 mixed steps): further corrosion, >= +0.2 by step 200
- zero (no training): frozen within +/- 0.1
- d50 (golden constant dose): less damage than ctrl
- depthstop (close at material loss ~2.2 nats): no worse than d50
- slopestop (close when descent stalls): no worse than d50
- wd1 (200 steps, weight decay 0.1 — the SHY renormalisation arm):
  corrosion arrested or reversed against ctrl at equal steps

The diet mirrors the in-vivo mixed night: the 12 pieces of day 39,
24 pieces sampled from the last three days of reading (the episodic
component — the true episodes were never persisted, read pieces of
the same span are the honest proxy) and 24 pieces from the far read
past (the cortical background). Same corpus for every arm, id space,
shuffled batches — batch 8, the continuous protocol.

Training proceeds in chunks of 25 steps so closure arms can stop at
chunk boundaries; held-out (the pinned pieces 1000-1016 of the
continuous stream) is measured at every chunk. Depth closure: the
mean loss of the last chunk has reached the measured golden
engraving depth 2.2 — the organism reads its own engraving depth,
an internal quantity. Slope closure: the improvement of the last
chunk has fallen below one fifth of the improvement of the first —
a self-referential scale, no absolute number.

python murlen/tests/dish_sicknight.py [cuda|cpu] [arm ...]
"""
import glob
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import PredictionHead  # noqa: E402
from universes_beyond_window import train  # noqa: E402
from probe_active_reading import windows_ids, heldout  # noqa: E402

L = 1024
CHUNK, CAP = 25, 400
GOLDEN_DEPTH = 2.2
ARMS = ('ctrl', 'zero', 'd50', 'depthstop', 'slopestop', 'wd1',
        'depthfine')


def stream_pieces():
    """The continuous stream exactly as probe_active_reading
    builds it: sorted long novels, pieces of L chars in book
    order — deterministic across processes."""
    pieces = []
    for f in sorted(glob.glob(os.path.expanduser(
            '~/ncm-lab/libri_lunghi/*.txt'))):
        t = open(f, encoding='utf-8', errors='replace').read()
        for a in range(0, len(t) - L, L):
            pieces.append([ord(c) for c in t[a:a + L]])
    return pieces


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    arms = [a for a in sys.argv[2:] if a in ARMS] or list(ARMS)
    pieces = stream_pieces()
    held = pieces[1000:1016]
    # the mixed-night diet of day 39: the day's pieces, the
    # recent-reading episodic proxy, the far background — fixed
    # seed, identical across arms
    rs = random.Random(1000)
    day = pieces[468:480]
    recent = rs.sample(pieces[384:468], 24)
    back = rs.sample(pieces[:384], 24)
    diet_ids = None
    ck = torch.load(os.path.expanduser(
        '~/murlen-checkpoints/crossover_mixsel_seed0_day39.pt'),
        map_location='cpu', weights_only=False)
    vocab = ck['vocab']
    # the true embedding size lives in the checkpoint weights —
    # reconstruction from the vocab mapping is an assumption
    nv = ck['core']['enc.tok.weight'].shape[0]
    diet_ids = [[vocab[c] for c in piece]
                for piece in day + recent + back]
    print('diet: %d rows (12 day + 24 recent + 24 background), '
          'held-out pinned at stream 1000-1016, chance %.3f'
          % (len(diet_ids), torch.log(torch.tensor(float(nv - 2)))),
          flush=True)

    for arm in arms:
        torch.manual_seed(0)
        core = MM.MultiUniverse(nv, K=3, pair=True, symbol=True,
                                mem_cap=1024, branch_gain=True)
        core.load_state_dict(ck['core'])
        core.to(dev).eval()
        head = PredictionHead(nv, core.enc.tok.embedding_dim)
        head.load_state_dict(ck['head'])
        head.to(dev)
        rows = windows_ids(diet_ids, dev)
        # one continuous optimizer per arm — identical protocol
        # everywhere (the reset was measured worth ~0.3 nats of
        # damping), wd 0.1 only in the SHY arm against the
        # near-inert default 0.01 of the others
        wd = 0.1 if arm == 'wd1' else 0.01
        opt = torch.optim.AdamW(
            list(core.parameters()) + list(head.parameters()),
            lr=3e-4, weight_decay=wd)
        base = heldout(core, head, held, vocab, dev)
        print('arm %s: baseline held-out %.3f' % (arm, base),
              flush=True)
        step = 0
        first_gain = None
        prev_mean = None
        while step < CAP:
            if arm == 'zero':
                break
            # depthfine: the depth closure at fine granularity —
            # the 25-step chunk straddles the golden depth (4.0
            # at step 25, 1.46 at 50), so the coarse arm could
            # not stop AT the bell minimum it was designed for
            todo = 5 if arm == 'depthfine' else CHUNK
            if arm == 'd50' and step >= 50:
                break
            hist, head = train(
                core, rows, vocab, dev, steps=todo, batch=8,
                head=head, seed=step, opt=opt)
            step += todo
            mean = sum(hist[-10:]) / len(hist[-10:])
            ho = heldout(core, head, held, vocab, dev)
            print('arm %s step %d: held-out %.3f, material %.3f'
                  % (arm, step, ho, mean), flush=True)
            if arm in ('depthstop', 'depthfine') \
                    and mean <= GOLDEN_DEPTH:
                print('arm %s: depth closure at step %d '
                      '(material %.3f <= %.1f)'
                      % (arm, step, mean, GOLDEN_DEPTH),
                      flush=True)
                break
            if arm == 'slopestop' and prev_mean is not None:
                gain = prev_mean - mean
                if first_gain is None:
                    first_gain = max(gain, 1e-9)
                elif gain < first_gain / 5:
                    print('arm %s: slope closure at step %d '
                          '(gain %.4f < %.4f/5)'
                          % (arm, step, gain, first_gain),
                          flush=True)
                    break
            prev_mean = mean
    print('dish complete', flush=True)


if __name__ == '__main__':
    main()

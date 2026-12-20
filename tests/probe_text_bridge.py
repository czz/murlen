"""Does the curriculum-formed channel survive real text?

The scratchpad reads by address on the synthetic facts
(check_decode curr: first 0.025 at N=256), but on natural
text it does not light up (book_windows: delta ~zero) —
the text does not generate the pressure that forms the
channel. Here the order is inverted: the channel is formed
FIRST by curriculum on the synthetic probes, then training
continues on the book windows — the text embeddings enter
like the new marks of the final phase.

Measured questions:
- reader on the facts after the book phase: does the
  channel survive or is it forgotten (cf. probe_replay)?
- evaluate on the books: is the carried/forgotten delta
  larger than the ~zero of the unformed channel?

The book symbols are ord() + TEXT_BASE so as not to
collide with the fact blocks (MARK=1000...).

python murlen/tests/probe_text_bridge.py [cuda|cpu]
  [steps_synth] [steps_book] [seed<N>] [anom] [trace]
  [mathsdp] [zdetach] [zdetachwin] [zclip<N>] [open]
"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import vocab_from_sequences  # noqa: E402
import universes_beyond_window as U  # noqa: E402
from universes_beyond_window import K, train  # noqa: E402
from universes_key import windows as book_windows  # noqa: E402
from universes_book_windows import (  # noqa: E402
    books, pairs, evaluate)
from universes_book import BOOKS  # noqa: E402
from probe_address_pressure import (  # noqa: E402
    make_data, windows, reader, NVAL)

NFACTS = 256
TEXT_BASE = 2000

# same disjoint blocks as check_decode n256
MARK = 1000
QRY = MARK + NFACTS + 10
ANS = QRY + NFACTS + 10
JUN = ANS + NVAL + 10
BLOCKS = (MARK, QRY, ANS, JUN)

RAMP = [NFACTS // 8, NFACTS // 4, NFACTS // 2, NFACTS]


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    numbers = [int(a) for a in sys.argv[2:] if a.isdigit()]
    steps_synth = numbers[0] if len(numbers) > 0 else 6000
    steps_book = numbers[1] if len(numbers) > 1 else 1500
    seed = next((int(a[4:]) for a in sys.argv
                 if a.startswith('seed')), 0)
    U.ANOMALY = 'anom' in sys.argv
    U.TRACE = 'trace' in sys.argv
    if 'mathsdp' in sys.argv:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    ZDETACH = 'zdetach' in sys.argv
    ZDETACHWIN = 'zdetachwin' in sys.argv
    ZCLIP = next((float(a[5:] or 1.) for a in sys.argv
                  if a.startswith('zclip')), 0.) or None

    # data: synthetic facts + pairs of book windows
    r = random.Random(1)
    texts = books()
    train_t, test_t = {}, {}
    for lg, lst in texts.items():
        nt = max(1, len(lst) // 10)
        test_t[lg], train_t[lg] = lst[:nt], lst[nt:]
    train_book = [[c + TEXT_BASE for c in s]
                  for _, s in pairs(train_t, r,
                                    per_text=64)]
    test_book = [(lg, [c + TEXT_BASE for c in s])
                 for lg, s in pairs(test_t, r,
                                    per_text=4)]
    per_language = {lg: [s for l2, s in test_book
                         if l2 == lg] for lg in BOOKS}
    test_synth = make_data(64, 2 + seed * 1000, NFACTS, BLOCKS)
    t0 = make_data(8, 9 + seed * 1000, NFACTS, BLOCKS)
    all_seqs = [list(range(0, JUN + NVAL + 2))]

    vocab, n = vocab_from_sequences(
        t0 + test_synth + all_seqs + train_book +
        [s for _, s in test_book])
    print('vocabulary: %d symbols, %d book pairs'
          % (n, len(train_book)), flush=True)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(
        n, K=K, pair=True, symbol=True, mem_cap=2048)
    core._zdetach = ZDETACH
    core._zdetach_window = ZDETACHWIN
    core._zclip = ZCLIP

    # phase A: curriculum on the facts (same ramp as
    # check_decode curr — each phase is the task at N=n_ep)
    pf = steps_synth // len(RAMP)
    hist, head = [], None
    for fi, n_ep in enumerate(RAMP):
        print('=== phase A%d/%d: n_ep=%d, %d steps ==='
              % (fi + 1, len(RAMP), n_ep, pf), flush=True)
        tr = make_data(pf * 8, 1 + seed * 1000 + fi, NFACTS,
                       BLOCKS, n_ep=n_ep, pref=True)
        h_f, head = train(
            core, windows(tr, vocab, dev), vocab, dev,
            steps=pf, batch=8, seed=seed + fi, head=head,
            lam_open=pf if 'open' in sys.argv else 0)
        hist += h_f
        del tr
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('synthetic train: %.3f -> %.3f   lam=%.3f' % (
        hist[0], sum(hist[-10:]) / 10,
        core.scratchpad.lam.item()), flush=True)
    print('--- channel after the curriculum ---', flush=True)
    reader(core, head, test_synth, vocab, dev, BLOCKS,
           nq=NFACTS)

    # phase B: continuation on the book windows
    print('=== phase B: book, %d steps ===' % steps_book,
          flush=True)
    hist_l, head = train(
        core, book_windows(train_book, vocab, dev),
        vocab, dev, steps=steps_book, batch=8,
        seed=seed + 100, head=head)
    print('book train: %.3f -> %.3f   lam=%.3f' % (
        hist_l[0], sum(hist_l[-10:]) / 10,
        core.scratchpad.lam.item()), flush=True)

    # measure 1: does the channel survive the book phase?
    print('--- channel after the book phase ---', flush=True)
    reader(core, head, test_synth, vocab, dev, BLOCKS,
           nq=NFACTS)
    # measure 2: does memory matter more on text?
    for lg in BOOKS:
        print('=== %s ===' % lg, flush=True)
        evaluate(core, head,
                 book_windows(per_language[lg][:16],
                              vocab, dev), dev)

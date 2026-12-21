"""Is the existing vigilance enough to detect the saturation of d?

E2 (probe_development) measured a gap at the plateau between
d=96 and d=384: the small mind stays above. Open question:
under that load, does the growth organ that already exists
(vigilance -> grow(), on the K axis) notice the problem?

Three measures on d=96 minds born K=1, same saturating task:

A) vigilance derived as in E1: median of the second half
   of the warmup. If the plateau sits below the warmup
   median — prediction: it NEVER fires. It measures the
   structural defect of the absolute threshold: "high
   surprise" is not "I learn little".

B) control: same mind without vigilance — the reference
   curve.

C) post-hoc candidate signal: slope of the loss over a
   sliding window. It is not an added mechanism: here we
   only measure whether the signal exists and is separable
   (slope in the learning phase vs slope at the plateau).
   If the two regimes separate, a stall vigilance is
   measurable; if not, that road dies too.

D) stall vigilance (now implemented in learn_prediction):
   same mind, same task — does growth fire where the
   absolute threshold stayed blind, and does the final
   loss actually improve over the blind control?

   python murlen/tests/probe_vigilance.py [cuda|cpu] [steps]"""
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import (vocab_from_sequences,  # noqa: E402
                           learn_prediction)
from compare_init import make_data  # noqa: E402

STEPS, WARM, BLOCK, WIN = 800, 40, 50, 40
# BLOCK must exceed the stall patience: vigilance windows live
# inside a single learn_prediction call, so a chunk smaller than
# the patience would never let the mechanism fire


def config(K, d=96):
    return dict(K=K, d=d, ctx=256, enc_layers=4, m=16,
                nhead=4, block_size=64)


def birth(n, dev, **kw):
    torch.manual_seed(0)
    return MultiUniverse(n, **config(K=1, **kw))


def in_chunks(core, seqs, vocab, dev, steps, head=None, **kw):
    """Train in blocks; returns (curve, step_hist, head)."""
    curve, hist = [], []
    done = 0
    while done < steps:
        h, head = learn_prediction(
            core, seqs, vocab, steps=BLOCK, device=dev,
            batch=1, head=head, **kw)
        hist += h
        done += BLOCK
        curve.append((done, sum(h) / len(h), core.K))
    return curve, hist, head


def show(label, curve):
    print('%-14s %s' % (label, '  '.join(
        '%.2f' % l for _, l, _ in curve)))
    print('%-14s final K %d, growths %d' % (
        '', curve[-1][2], curve[-1][2] - 1))


def slopes(hist, win):
    """Slope of the loss over sliding windows of `win` steps."""
    return [hist[i] - hist[i - win]
            for i in range(win, len(hist))]


def main(dev, steps=STEPS):
    seqs = make_data(600, 1)
    vocab, n = vocab_from_sequences(seqs)

    # --- A) absolute vigilance derived from the warmup ---
    print('=== A: absolute vigilance (threshold from warmup) ===')
    small = birth(n, dev)
    h0, head = learn_prediction(
        small, seqs, vocab, steps=WARM, device=dev, batch=1)
    vig = statistics.median(h0[-WARM // 2:])
    print('threshold: %.3f (median of last %d of warmup)' % (
        vig, WARM // 2))
    curve_a, _, head = in_chunks(
        small, seqs, vocab, dev, steps, head=head,
        vigilance=vig, patience=20, max_universes=6)
    show('vigilant', curve_a)

    # --- B) control without vigilance ---
    print('=== B: control, no vigilance ===')
    ctrl = birth(n, dev)
    curve_b, h, _ = in_chunks(ctrl, seqs, vocab, dev, steps)
    show('blind', curve_b)

    # --- D) stall vigilance: growth by slope, not level ---
    print('=== D: stall vigilance (window of patience steps) '
          '===')
    st = birth(n, dev)
    curve_d, _, _ = in_chunks(
        st, seqs, vocab, dev, steps,
        stall=True, patience=20, max_universes=6)
    show('stall', curve_d)

    # --- C) does the stall signal exist? slope per regime ---
    print('=== C: stall signal (slope over %d steps) ==='
          % WIN)
    p = slopes(h, WIN)
    # regimes: first half of training vs last quarter
    half, last = p[:len(p) // 2], p[int(len(p) * .75):]
    qa = statistics.quantiles([abs(x) for x in half], n=4)
    qb = statistics.quantiles([abs(x) for x in last], n=4)
    q1a, q3a, q1b, q3b = qa[0], qa[2], qb[0], qb[2]
    print('|slope| first half:   Q1=%.4f Q3=%.4f  (n=%d)' % (
        q1a, q3a, len(half)))
    print('|slope| last quarter: Q1=%.4f Q3=%.4f  (n=%d)' % (
        q1b, q3b, len(last)))
    print('loss last quarter: median %.3f' %
          statistics.median(h[int(len(h) * .75):]))
    if q3b < q1a:
        print('-> regimes SEPARATED: slope at the plateau below '
              'the Q1 of the learning phase — a stall '
              'detector is derivable from the distribution')
    else:
        print('-> regimes NOT separated at this window: the '
              'slope does not tell learning from plateau')

    # --- verdict ---
    print('=== verdict ===')
    gap = curve_b[-1][1] - curve_a[-1][1]
    print('absolute vigilance: growths=%d, final difference '
          'vs blind=%.3f' % (curve_a[-1][2] - 1, gap))
    if curve_a[-1][2] == 1:
        print('NEVER fired: the absolute threshold does not tell '
              '"I learn slowly" from "I am saturated" — the loss '
              'ends up below the warmup median and stays there')
    print('stall vigilance: growths=%d, final difference vs '
          'blind=%.3f (positive = better)' % (
              curve_d[-1][2] - 1, curve_b[-1][1] - curve_d[-1][1]))


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    st = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    main(dev, st)

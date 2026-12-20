"""Compare init='learned' against init='projected'.
Same data, same seeds; measures loss on never-seen sequences,
diversity among universes, weight of the universes in the
prediction, speed and memory.
python murlen/tests/compare_init.py [cuda|cpu] [lr] [--seeds 0,1,2] [--grow]
--grow: start from 1 universe and reach K with grow(),
one third of the steps for each phase.  (from the folder above murlen)"""
import os
import random
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse, param_count  # noqa: E402
from murlen.bridge import (vocab_from_sequences, learn_prediction,  # noqa: E402
                           tensorize, _flow, PAD_ID)

SEEDS, STEPS, L, K = (0, 1, 2), 200, 256, 3
LR = 3e-4


def make_data(n, seed):
    """Sentences of 'words' (3-6 symbols); a topic chosen
    at the start decides which words appear in the sequence."""
    r = random.Random(0)
    words = [[r.randrange(2, 42) for _ in range(r.randint(3, 6))]
             for _ in range(60)]
    r = random.Random(seed)
    out = []
    for _ in range(n):
        topic = r.randrange(3)
        s = [100 + topic]
        while len(s) < L:
            s += words[topic * 20 + r.randrange(20)] + [1]
        out.append(s[:L])
    return out


@torch.no_grad()
def evaluate(core, head, seqs, vocab, dev):
    core.eval()
    ids, pad = tensorize(seqs, vocab, L)
    ids, pad = ids.to(dev), pad.to(dev)
    X, Y = ids[:, :-1], ids[:, 1:]
    loss = nn.functional.cross_entropy(
        head(_flow(core, X, pad[:, :-1])).flatten(0, 1),
        Y.flatten(), ignore_index=PAD_ID).item()
    z = core(X, pad[:, :-1], causal=True)[0]           # B,K,M,d
    v = nn.functional.normalize(z.flatten(2), dim=-1)  # B,K,M*d
    sim = v @ v.transpose(1, 2)
    i, j = torch.triu_indices(K, K, 1)
    return loss, sim[:, i, j].mean().item()


def run_trial(init, seed, train_seqs, test, vocab, n, dev, grow=False):
    torch.manual_seed(seed)
    phases = K if grow else 1
    core = MultiUniverse(n, K=1 if grow else K, init=init)
    if dev == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    hist, head = [], None
    for f in range(phases):
        if f:
            core.grow()
        h, head = learn_prediction(core, train_seqs, vocab,
                                   steps=STEPS // phases, device=dev,
                                   lr=LR, batch=16, seed=seed + f,
                                   head=head)
        hist += h
    if dev == 'cuda':
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / len(hist)
    loss, sim = evaluate(core, head, test, vocab, dev)
    vram = (torch.cuda.max_memory_allocated() / 2**30
            if dev == 'cuda' else float('nan'))
    return dict(train=sum(hist[-10:]) / 10, test=loss, sim=sim,
                voice=core.zinj.weight.norm().item(),
                par=param_count(core) / 1e6, s=dt, vram=vram)


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    if len(sys.argv) > 2:
        LR = float(sys.argv[2])
    grow = '--grow' in sys.argv
    if '--seeds' in sys.argv:
        SEEDS = tuple(int(x) for x in
                      sys.argv[sys.argv.index('--seeds') + 1].split(','))
    train_seqs, test = make_data(STEPS * 16, 1), make_data(64, 2)
    vocab, n = vocab_from_sequences(train_seqs + test)
    res = {}
    for init in ('learned', 'projected'):
        for s in SEEDS:
            r = run_trial(init, s, train_seqs, test, vocab, n, dev, grow)
            res.setdefault(init, []).append(r)
            print(init, s, {k: round(v, 4) for k, v in r.items()},
                  flush=True)
    print('\nmean over %d seeds (K=%d, block_size=64, comm, %d steps, '
          'sequences of %d, lr=%g%s):' % (len(SEEDS), K, STEPS, L, LR,
                                     ', grown from 1' if grow else ''))
    print('%-10s %8s %8s %10s %8s %8s %8s %8s' % (
        'init', 'train', 'test', 'simil.', 'voice', 'Mpar',
        's/step', 'VRAM GB'))
    for init, rr in res.items():
        m = {k: sum(r[k] for r in rr) / len(rr) for k in rr[0]}
        print('%-10s %8.3f %8.3f %10.3f %8.3f %8.1f %8.2f %8.2f' % (
            init, m['train'], m['test'], m['sim'], m['voice'], m['par'],
            m['s'], m['vram']))

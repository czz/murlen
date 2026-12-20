"""Measures the time per step of learn_prediction.
python murlen/tests/bench.py [cpu|cuda]  (from the folder above murlen)"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences, learn_prediction  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(K, block_size, steps=2, **kw):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(0, 200, (int(n),), generator=g).tolist()
            for n in torch.randint(40, 200, (16,), generator=g)]
    vocab, n = vocab_from_sequences(seqs)
    core = MultiUniverse(n, K=K, comm=K > 1, block_size=block_size)
    learn_prediction(core, seqs, vocab, steps=1, **kw)  # warmup
    sync()
    t = time.perf_counter()
    hist, _ = learn_prediction(core, seqs, vocab, steps=steps, **kw)
    sync()
    dt = (time.perf_counter() - t) / steps
    print('K=%d block_size=%d %s: %.2f s/step, loss %.3f -> %.3f'
          % (K, block_size, kw or '', dt, hist[0], hist[-1]))


if __name__ == '__main__':
    torch.set_num_threads(4)
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    for K, block_size, kw in ((1, 0, {}), (3, 0, {}), (3, 64, {}),
                              (3, 0, dict(batch=4)),
                              (3, 64, dict(batch=4))):
        try:
            measure(K, block_size, device=dev, **kw)
        except torch.OutOfMemoryError:
            print('K=%d block_size=%d %s: GPU memory exhausted'
                  % (K, block_size, kw))
        torch.cuda.empty_cache()

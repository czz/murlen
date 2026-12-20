"""Do the universes diversify and talk to each other?
Trains a model (K=3, comm, block_size=64), then measures the loss on
never-seen sequences silencing communication and the voice of the universes.
python murlen/tests/universes_talk.py [cuda|cpu]"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import vocab_from_sequences, learn_prediction  # noqa: E402
from compare_init import make_data, evaluate, STEPS  # noqa: E402

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    train_seqs, test = make_data(STEPS * 16, 1), make_data(64, 2)
    vocab, n = vocab_from_sequences(train_seqs + test)
    torch.manual_seed(0)
    core = MultiUniverse(n, K=3)
    _, head = learn_prediction(core, train_seqs, vocab, steps=STEPS,
                               device=dev, batch=16, diversity=0.5)
    c = core.comm
    print('communication strength lam = %.3f (starts at 0.1)' % c.lam.item())
    # who listens to whom: (K,K) matrix averaged over the
    # test sequences — rows = slot of the listening universe,
    # columns = voice listened to
    from murlen.bridge import tensorize
    ids, pad = tensorize(test[:8], vocab)
    core.eval()
    with torch.no_grad():
        z, _ = core(ids.to(dev), pad.to(dev))
        _, w = c(z)
    w = w.mean(0).cpu()
    print('who listens to whom:')
    for k in range(core.K):
        print('  universe %d listens to' % k,
              [round(float(x), 3) for x in w[k]])
    print('voice of each universe in the prediction (zinj norm):',
          [round(x, 3) for x in core.zinj.weight.view(
              core.zinj.out_features, core.K, -1).norm(dim=(0, 2)).tolist()])

    def trial(name, f=None):
        m = copy.deepcopy(core)
        if f:
            with torch.no_grad():
                f(m)
        loss, sim = evaluate(m, head, test, vocab, dev)
        print('%-40s loss %.3f  universe similarity %.3f'
              % (name, loss, sim))

    trial('normal')
    trial('without communication (lam=0)', lambda m: m.comm.lam.zero_())
    trial('universes mute (zinj=0)', lambda m: m.zinj.weight.zero_())
    d = core.zinj.out_features
    for k in range(core.K):
        trial('universe %d mute' % k,
              lambda m, k=k: m.zinj.weight[:, k * d:(k + 1) * d].zero_())

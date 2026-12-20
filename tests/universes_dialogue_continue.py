"""Option (a): is two-fact binding just slow to be
discovered? Load the dialogue checkpoint and continue
training at mode_pos=0 (modes at full distance),
then re-evaluate. If the 1st junction of window 2 drops,
it just needed more gradient.
python murlen/tests/universes_dialogue_continue.py [cuda|cpu] [steps]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import PredictionHead  # noqa: E402
import universes_dialogue as ud  # noqa: E402
from universes_key import windows  # noqa: E402
from universes_beyond_window import train, K  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    'data')

if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    ck = torch.load(os.path.join(DATA, 'universes_dialogue.pt'),
                    map_location=dev, weights_only=False)
    vocab = ck['vocab']
    core = MultiUniverse(max(vocab.values()) + 1, K=K)
    core.load_state_dict(ck['core'])
    head = PredictionHead(max(vocab.values()) + 1,
                          core.enc.tok.embedding_dim)
    head.load_state_dict(ck['head'])
    trainset = ud.dialogue_data(steps * 8, 3, mode_pos=0)
    hist, head = train(
        core, windows(trainset, vocab, dev), vocab, dev,
        steps=steps, batch=8, head=head)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(DATA, 'universes_dialogue.pt'))
    print('continuation: %.3f -> %.3f'
          % (hist[0], sum(hist[-10:]) / 10))
    test = ud.dialogue_data(64, 2)
    ud.evaluate(core, head, windows(test, vocab, dev),
                dev, vocab)

"""Generic continuation: load the checkpoint of a
test (dialogue, chain) and continue training at
mode_pos=0, then re-evaluate. To measure whether a mechanism
(binding, chain) is just slow to be discovered.
python murlen/tests/universes_continue.py [dialogue|chain|dialogue_one] [cuda|cpu] [steps]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from murlen.model import MultiUniverse  # noqa: E402
from murlen.bridge import PredictionHead  # noqa: E402
import universes_dialogue as ud  # noqa: E402
import universes_chain as uc  # noqa: E402
from universes_key import windows  # noqa: E402
from universes_beyond_window import train, K  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    'data')
TASKS = {
    'dialogue': (ud.dialogue_data, 'universes_dialogue.pt', {}),
    'chain': (uc.chain_data, 'universes_chain.pt', {}),
    'dialogue_one': (ud.dialogue_data, 'universes_dialogue_1f.pt',
                     {'single_fact': True}),
}

if __name__ == '__main__':
    task = sys.argv[1] if len(sys.argv) > 1 else 'dialogue'
    dev = sys.argv[2] if len(sys.argv) > 2 else 'cuda'
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    data_fn, ck_name, kw = TASKS[task]
    ck = torch.load(os.path.join(DATA, ck_name),
                    map_location=dev, weights_only=False)
    vocab = ck['vocab']
    core = MultiUniverse(max(vocab.values()) + 1, K=K)
    core.load_state_dict(ck['core'])
    head = PredictionHead(max(vocab.values()) + 1,
                          core.enc.tok.embedding_dim)
    head.load_state_dict(ck['head'])
    trainset = data_fn(steps * 8, 3, mode_pos=0, **kw)
    hist, head = train(
        core, windows(trainset, vocab, dev), vocab, dev,
        steps=steps, batch=8, head=head)
    torch.save({'core': core.state_dict(),
                'head': head.state_dict(),
                'vocab': vocab},
               os.path.join(DATA, ck_name))
    print('continuation: %.3f -> %.3f'
          % (hist[0], sum(hist[-10:]) / 10))
    test = data_fn(64, 2, **kw)
    ud.evaluate(core, head, windows(test, vocab, dev),
                dev, vocab, single_fact=kw.get('single_fact', False))

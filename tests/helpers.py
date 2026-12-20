"""Small configurations and shared test data."""
import torch

from murlen.model import MultiUniverse

D_SMALL, M_SMALL = 32, 4


def model(vocab, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(K=2, comm=True, block_size=0, enc_layers=2,
               d=D_SMALL, m=M_SMALL)
    cfg.update(kw)
    return MultiUniverse(vocab, **cfg)


def repetitive_sequences():
    """Fixed, predictable pattern: loss must decrease."""
    base = [10, 20, 30, 40, 50]
    return [base * 6, base[1:] + base * 5,
            base[2:] + base * 4]


def variable_sequences():
    """Different lengths: substantial right padding."""
    return [[3, 5, 7, 9] * k for k in (2, 5, 9, 12)]

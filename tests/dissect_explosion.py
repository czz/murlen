"""Offline dissection of the batch frozen in explosion.pt.

Forward+backward replay on the exact batch of the explosion,
with the model state at the previous step. Measures for
each module: maximum magnitude of the output in forward and
of the gradients in backward — the singular explosion must
be visible as an extreme value localized in one module
(or in one precise position/batch element).

python murlen/tests/dissect_explosion.py [cuda|cpu]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.bridge import PredictionHead  # noqa: E402

VOCAB = 2993


def load(dev):
    d = torch.load(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), 'data', 'explosion.pt'),
        map_location='cpu', weights_only=False)
    core = MM.MultiUniverse(
        VOCAB, K=3, pair=True, symbol=True, mem_cap=2048)
    core.load_state_dict(d['core'])
    head = PredictionHead(VOCAB, core.enc.tok.embedding_dim)
    head.load_state_dict(d['head'])
    return core.to(dev), head.to(dev), d['batch']


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    core, head, batch = load(dev)
    core.train()
    W = [(ids.to(dev), pad.to(dev)) for ids, pad in batch]
    B = W[0][0].size(0)
    sel = torch.arange(B)

    # forward hook: magnitude and finiteness per module
    rows = []

    def mk(name):
        def hk(mod, inp, out):
            if not isinstance(out, torch.Tensor):
                return
            fin = torch.isfinite(out).all().item()
            mx = out.abs().max().item() if fin else \
                out[torch.isfinite(out)].abs().max().item() \
                if torch.isfinite(out).any() else float('nan')
            rows.append((name, mx, fin))
        return hk
    hooks = []
    for name, mod in core.named_modules():
        if name.count('.') <= 2:
            hooks.append((name, mod.register_forward_hook(
                mk(name))))

    z, mem, loss = None, None, 0.
    for wi_, (ids, pad) in enumerate(W):
        X, Y = ids[sel, :-1], ids[sel, 1:]
        z, h = core(X, pad[sel, :-1], causal=True, z0=z,
                    mem0=mem)
        print('window %d: h fin=%s max=%.3e  z fin=%s'
              ' max=%.3e' % (
                  wi_, torch.isfinite(h).all().item(),
                  h.abs().max().item(),
                  torch.isfinite(z).all().item(),
                  z.abs().max().item()), flush=True)
        lo = head(h)
        print('  logits fin=%s max=%.3e' % (
            torch.isfinite(lo).all().item(),
            lo.abs().max().item()), flush=True)
        ce = torch.nn.functional.cross_entropy(
            lo[:, :-1].flatten(0, 1), Y[:, :-1].flatten(),
            ignore_index=0)
        loss = loss + ce
        from universes_beyond_window import symbol_surprise
        mem = core.annotate(h, symbol_surprise(lo, Y),
                            pad[sel, :-1])

    print('\n-- extreme forward magnitudes --', flush=True)
    for name, mx, fin in sorted(rows, key=lambda r: -r[1])[:15]:
        print('  %-40s max=%.3e fin=%s' % (name, mx, fin),
              flush=True)

    print('\nloss: %.4f — backward...' % loss.item(), flush=True)
    loss.backward()

    print('\n-- gradient norms per parameter (top 15) --',
          flush=True)
    grads = []
    for nm, p in list(core.named_parameters()) + \
            list(head.named_parameters()):
        if p.grad is None:
            continue
        g = p.grad.detach()
        fin = torch.isfinite(g).all().item()
        nrm = g.norm().item() if fin else float('inf')
        grads.append((nrm, nm, fin))
    for nrm, nm, fin in sorted(grads, key=lambda r: -r[0])[:15]:
        print('  %-40s norm=%.3e fin=%s' % (nm, nrm, fin),
              flush=True)

    for name, hk_ in hooks:
        hk_.remove()


if __name__ == '__main__':
    main()

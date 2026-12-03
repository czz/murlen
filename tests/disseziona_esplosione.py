"""Dissezione offline del batch congelato in esplosione.pt.

Replay forward+backward sul batch esatto dell'esplosione,
con lo stato del modello al passo precedente. Misura per
ogni modulo: magnitudine massima dell'output in forward e
dei gradienti in backward — l'esplosione singolare deve
essere visibile come un valore estremo localizzato in un
modulo (o in una posizione/batch element) preciso.

python murlen/tests/disseziona_esplosione.py [cuda|cpu]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.ponte import TestaPredizione  # noqa: E402

VOCAB = 2993


def carica(dev):
    d = torch.load(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), 'dati', 'esplosione.pt'),
        map_location='cpu', weights_only=False)
    core = MM.MultiUniverse(
        VOCAB, K=3, coppia=True, simbolo=True, mem_cap=2048)
    core.load_state_dict(d['core'])
    testa = TestaPredizione(VOCAB, core.enc.tok.embedding_dim)
    testa.load_state_dict(d['testa'])
    return core.to(dev), testa.to(dev), d['batch']


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    core, testa, batch = carica(dev)
    core.train()
    W = [(ids.to(dev), pad.to(dev)) for ids, pad in batch]
    B = W[0][0].size(0)
    sel = torch.arange(B)

    # hook forward: magnitudine e finitezza per modulo
    righe = []

    def mk(nome):
        def hk(mod, inp, out):
            if not isinstance(out, torch.Tensor):
                return
            fin = torch.isfinite(out).all().item()
            mx = out.abs().max().item() if fin else \
                out[torch.isfinite(out)].abs().max().item() \
                if torch.isfinite(out).any() else float('nan')
            righe.append((nome, mx, fin))
        return hk
    hooks = []
    for nome, mod in core.named_modules():
        if nome.count('.') <= 2:
            hooks.append((nome, mod.register_forward_hook(
                mk(nome))))

    z, mem, loss = None, None, 0.
    for wi_, (ids, pad) in enumerate(W):
        X, Y = ids[sel, :-1], ids[sel, 1:]
        z, h = core(X, pad[sel, :-1], causal=True, z0=z,
                    mem0=mem)
        print('finestra %d: h fin=%s max=%.3e  z fin=%s'
              ' max=%.3e' % (
                  wi_, torch.isfinite(h).all().item(),
                  h.abs().max().item(),
                  torch.isfinite(z).all().item(),
                  z.abs().max().item()), flush=True)
        lo = testa(h)
        print('  logits fin=%s max=%.3e' % (
            torch.isfinite(lo).all().item(),
            lo.abs().max().item()), flush=True)
        ce = torch.nn.functional.cross_entropy(
            lo[:, :-1].flatten(0, 1), Y[:, :-1].flatten(),
            ignore_index=0)
        loss = loss + ce
        from universi_oltre_finestra import sorpresa_simbolo
        mem = core.annota(h, sorpresa_simbolo(lo, Y),
                          pad[sel, :-1])

    print('\n-- magnitudini forward estreme --', flush=True)
    for nome, mx, fin in sorted(righe, key=lambda r: -r[1])[:15]:
        print('  %-40s max=%.3e fin=%s' % (nome, mx, fin),
              flush=True)

    print('\nloss: %.4f — backward...' % loss.item(), flush=True)
    loss.backward()

    print('\n-- norme gradiente per parametro (top 15) --',
          flush=True)
    grads = []
    for nm, p in list(core.named_parameters()) + \
            list(testa.named_parameters()):
        if p.grad is None:
            continue
        g = p.grad.detach()
        fin = torch.isfinite(g).all().item()
        nrm = g.norm().item() if fin else float('inf')
        grads.append((nrm, nm, fin))
    for nrm, nm, fin in sorted(grads, key=lambda r: -r[0])[:15]:
        print('  %-40s norma=%.3e fin=%s' % (nm, nrm, fin),
              flush=True)

    for nome, hk_ in hooks:
        hk_.remove()


if __name__ == '__main__':
    main()

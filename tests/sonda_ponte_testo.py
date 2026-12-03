"""Il canale formato a curriculum sopravvive al testo vero?

Il foglietto legge a indirizzo sui fatti sintetici
(check_decode curr: prima 0.025 a N=256), ma sul testo
naturale non si accende (libro_finestre: delta ~nullo) —
il testo non genera la pressione che forma il canale.
Qui l'ordine si inverte: il canale viene formato PRIMA a
curriculum sulle sonde sintetiche, poi il training
continua sulle finestre di libro — le emb del testo
entrano come le marche nuove della fase finale.

Domande misurate:
- lettore sui fatti dopo la fase libro: il canale
  sopravvive o viene dimenticato (cfr. sonda_replay)?
- valuta sui libri: il delta portati/dimenticato e'
  maggiore del ~nullo del canale non formato?

I simboli del libro sono ordin() + BASE_TESTO per non
collidere coi blocchi dei fatti (MARK=1000...).

python murlen/tests/sonda_ponte_testo.py [cuda|cpu]
  [passi_sint] [passi_libro] [anom] [zstac] [zstacwin]
"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
import murlen.model as MM  # noqa: E402
from murlen.ponte import vocab_da_sequenze  # noqa: E402
import universi_oltre_finestra as U  # noqa: E402
from universi_oltre_finestra import K, allena  # noqa: E402
from universi_chiave import finestre as finestre_libro  # noqa: E402
from universi_libro_finestre import (  # noqa: E402
    libri, coppie, valuta)
from universi_libro import LIBRI  # noqa: E402
from sonda_pressione_indirizzo import (  # noqa: E402
    dati, finestre, lettore, NVAL)

NFATTI = 256
BASE_TESTO = 2000

# stessi blocchi disgiunti di check_decode n256
MARK = 1000
QRY = MARK + NFATTI + 10
ANS = QRY + NFATTI + 10
GIUN = ANS + NVAL + 10
BLOCCHI = (MARK, QRY, ANS, GIUN)

RAMP = [NFATTI // 8, NFATTI // 4, NFATTI // 2, NFATTI]


if __name__ == '__main__':
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    numeri = [int(a) for a in sys.argv[2:] if a.isdigit()]
    passi_sint = numeri[0] if len(numeri) > 0 else 6000
    passi_libro = numeri[1] if len(numeri) > 1 else 1500
    seed = next((int(a[4:]) for a in sys.argv
                 if a.startswith('seed')), 0)
    U.ANOMALIA = 'anom' in sys.argv
    U.TRACCIA = 'traccia' in sys.argv
    if 'mathsdp' in sys.argv:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    ZSTAC = 'zstac' in sys.argv
    ZSTACWIN = 'zstacwin' in sys.argv
    ZCLIP = next((float(a[5:] or 1.) for a in sys.argv
                  if a.startswith('zclip')), 0.) or None

    # dati: fatti sintetici + coppie di finestre di libro
    r = random.Random(1)
    testi = libri()
    train_t, test_t = {}, {}
    for lg, lista in testi.items():
        nt = max(1, len(lista) // 10)
        test_t[lg], train_t[lg] = lista[:nt], lista[nt:]
    train_libro = [[c + BASE_TESTO for c in s]
                   for _, s in coppie(train_t, r,
                                      per_testo=64)]
    test_libro = [(lg, [c + BASE_TESTO for c in s])
                  for lg, s in coppie(test_t, r,
                                      per_testo=4)]
    per_lingua = {lg: [s for l2, s in test_libro
                       if l2 == lg] for lg in LIBRI}
    test_sint = dati(64, 2 + seed * 1000, NFATTI, BLOCCHI)
    t0 = dati(8, 9 + seed * 1000, NFATTI, BLOCCHI)
    tutti = [list(range(0, GIUN + NVAL + 2))]

    vocab, n = vocab_da_sequenze(
        t0 + test_sint + tutti + train_libro +
        [s for _, s in test_libro])
    print('vocabolario: %d simboli, %d coppie libro'
          % (n, len(train_libro)), flush=True)
    torch.manual_seed(seed)
    core = MM.MultiUniverse(
        n, K=K, coppia=True, simbolo=True, mem_cap=2048)
    core._zstac = ZSTAC
    core._zstacwin = ZSTACWIN
    core._zclip = ZCLIP

    # fase A: curriculum sui fatti (stessa rampa di
    # check_decode curr — ogni fase e' il task a N=n_ep)
    pf = passi_sint // len(RAMP)
    hist, testa = [], None
    for fi, n_ep in enumerate(RAMP):
        print('=== fase A%d/%d: n_ep=%d, %d passi ==='
              % (fi + 1, len(RAMP), n_ep, pf), flush=True)
        tr = dati(pf * 8, 1 + seed * 1000 + fi, NFATTI,
                  BLOCCHI, n_ep=n_ep, pref=True)
        h_f, testa = allena(
            core, finestre(tr, vocab, dev), vocab, dev,
            passi=pf, batch=8, seed=seed + fi, testa=testa,
            lam_aperto=pf if 'aperto' in sys.argv else 0)
        hist += h_f
        del tr
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('train sintetico: %.3f -> %.3f   lam=%.3f' % (
        hist[0], sum(hist[-10:]) / 10,
        core.foglio.lam.item()), flush=True)
    print('--- canale dopo il curriculum ---', flush=True)
    lettore(core, testa, test_sint, vocab, dev, BLOCCHI,
            nq=NFATTI)

    # fase B: continuazione sulle finestre di libro
    print('=== fase B: libro, %d passi ===' % passi_libro,
          flush=True)
    hist_l, testa = allena(
        core, finestre_libro(train_libro, vocab, dev),
        vocab, dev, passi=passi_libro, batch=8,
        seed=seed + 100, testa=testa)
    print('train libro: %.3f -> %.3f   lam=%.3f' % (
        hist_l[0], sum(hist_l[-10:]) / 10,
        core.foglio.lam.item()), flush=True)

    # misura 1: il canale sopravvive alla fase libro?
    print('--- canale dopo la fase libro ---', flush=True)
    lettore(core, testa, test_sint, vocab, dev, BLOCCHI,
            nq=NFATTI)
    # misura 2: la memoria serve di piu' sul testo?
    for lg in LIBRI:
        print('=== %s ===' % lg, flush=True)
        valuta(core, testa,
               finestre_libro(per_lingua[lg][:16],
                              vocab, dev), dev)

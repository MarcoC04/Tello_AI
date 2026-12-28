"""Addestra la rete che prevede dove andrà il bersaglio. Circa un minuto, tutto su questo PC.

  python addestra_previsore.py

1. Crea migliaia di camminate finte (tello_ia/passeggio.py) viste da un drone, con gli errori
   di misura che avrebbe YOLO. Il "futuro" è noto, quindi la risposta giusta è gratis.
2. La rete prova a indovinare, si misura l'errore e si ritoccano i suoi numeri. Tante volte.
3. L'esame si fa su camminate MAI viste, e contro due metodi senza IA.
"""
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tello_ia.passeggio import Passeggio
from tello_ia.previsore import FILE, FUTURO, PASSATO, SCALA_GRADI, Previsore, ingressi

CAMMINATE, ESAME, DURATA, NASCOSTI = 1600, 300, 40, 96


def camminata(seme):
    """Una persona che cammina, vista da un drone. Restituisce (misure, taglie, futuro vero)."""
    c = np.random.default_rng(seme)
    largo, y0 = c.uniform(150, 350), c.uniform(60, 200)
    zona = (-largo, largo, y0, y0 + c.uniform(120, 350))
    lenta = c.uniform(15, 60)
    drone, deriva, fase = c.uniform((-100, -120), (100, 20)), c.uniform(0, 40), c.uniform(0, 6)
    ora = [0.0]
    dove = lambda t: drone + deriva * np.array([math.sin(t * 0.5 + fase), math.cos(t * 0.35)])
    p = Passeggio((c.uniform(-largo, largo), c.uniform(*zona[2:])), zona, seme,
                  (lenta, lenta + c.uniform(10, 60)), dove_drone=lambda: dove(ora[0]))
    t = np.arange(0, DURATA, 0.05)
    xy = np.empty((len(t), 2))
    for i, q in enumerate(t):
        ora[0] = q
        xy[i] = p.partenza + p.offset(q) - dove(q)
    vera = np.degrees(np.unwrap(np.arctan2(xy[:, 0], xy[:, 1])))
    taglia = np.log(np.clip(170 / np.hypot(*xy.T) * 1.28, 0.02, 1))
    # Errori di misura: tremolio del riquadro, più un errore lento (bussola e video in ritardo).
    lento = np.convolve(c.normal(0, 1, len(t) + 19), np.ones(20) / 20, "valid")
    misura = vera + c.normal(0, c.uniform(0.1, 0.6), len(t)) + lento * c.uniform(0, 3)
    vista = taglia + c.normal(0, 0.015, len(t))
    quando = c.uniform(1.5, DURATA - 2.1, 60)
    prendi = lambda serie, istanti: np.interp(quando[:, None] + istanti, t, serie)
    m = prendi(misura, PASSATO)
    return m, prendi(vista, PASSATO), prendi(vera, FUTURO) - prendi(vera, np.zeros(1)), prendi(vera, np.zeros(1))


def crea(semi):
    with ProcessPoolExecutor(6) as gruppo:
        return [np.concatenate(x) for x in zip(*gruppo.map(camminata, semi, chunksize=20))]


def addestra(x, y, giri=60):
    import torch
    from torch import nn

    torch.manual_seed(0)
    torch.set_num_threads(6)
    x, y = torch.from_numpy(x), torch.from_numpy((y / SCALA_GRADI).astype(np.float32))
    rete = nn.Sequential(nn.Linear(x.shape[1], NASCOSTI), nn.ReLU(), nn.Linear(NASCOSTI, NASCOSTI), nn.ReLU(),
                         nn.Linear(NASCOSTI, y.shape[1]))
    correttore = torch.optim.AdamW(rete.parameters(), 2e-3, weight_decay=1e-3)
    passi = giri * (len(x) // 512)
    ritmo = torch.optim.lr_scheduler.OneCycleLR(correttore, 4e-3, passi)
    for g in range(giri):
        ordine, somma = torch.randperm(len(x)), 0.0
        for k in range(len(x) // 512):
            quali = ordine[k * 512:(k + 1) * 512]
            errore = nn.functional.smooth_l1_loss(rete(x[quali]), y[quali], beta=0.2)
            correttore.zero_grad()
            errore.backward()     # di quanto ogni numero della rete ha contribuito all'errore
            correttore.step()     # e li ritocca un pochino tutti
            ritmo.step()
            somma += errore.item()
        if g % 10 == 9:
            print(f"  giro {g + 1:>2}: errore {somma / (len(x) // 512):.4f}", flush=True)
    return rete


def main():
    t0 = time.time()
    print("Creo le camminate...", flush=True)
    dirz, taglie, futuro, _ = crea(range(CAMMINATE))
    print(f"  {len(dirz)} esempi in {time.time() - t0:.0f} s. Addestro...", flush=True)
    rete = addestra(ingressi(dirz, taglie), futuro)
    strati = [rete[i] for i in (0, 2, 4)]
    np.savez(FILE, **{f"pesi{i}": s.weight.detach().numpy().T for i, s in enumerate(strati)},
             **{f"soglie{i}": s.bias.detach().numpy() for i, s in enumerate(strati)})

    dirz, taglie, futuro, adesso = crea(range(100_000, 100_000 + ESAME))
    ultimi = PASSATO[-7:]  # "velocità costante": la retta che passa meglio per gli ultimi 0,6 secondi
    pendenza = (dirz[:, -7:] * (ultimi - ultimi.mean())).sum(1) / ((ultimi - ultimi.mean()) ** 2).sum()
    metodi = {
        "resta dov'è": np.zeros_like(futuro),
        "velocità costante": pendenza[:, None] * FUTURO,
        "rete neurale": Previsore().rete(ingressi(dirz, taglie)),
    }
    print(f"\nEsame su {len(dirz)} casi mai visti: errore medio in gradi\n{'tra (secondi)':<20}" + "".join(f"{f:>7.1f}" for f in FUTURO))
    for nome, risposta in metodi.items():
        errore = np.abs(dirz[:, -1:] + risposta - adesso - futuro).mean(0)
        print(f"{nome:<20}" + "".join(f"{e:>7.1f}" for e in errore))
    print(f"\nSalvata in {FILE.name} ({FILE.stat().st_size / 1024:.0f} KB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

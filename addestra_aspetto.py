"""Fine tuning della rete che riconosce le persone dall'aspetto, con le stanze e le persone 3D.

  python addestra_aspetto.py esempi       1. fotografa le persone virtuali da tutti i lati (1-2 minuti)
  python addestra_aspetto.py esame        2. la addestra tenendo da parte 2 persone alla volta, e la prova su quelle
  python addestra_aspetto.py             3. la addestra con tutte e salva modelli/aspetto.onnx

Si parte dai primi strati di YOLO26n, che sanno già vedere forme e colori, e si ritoccano i loro
pesi con un solo scopo: due foto della STESSA persona, anche una di fronte e una di spalle,
devono dare impronte vicine; due persone diverse, impronte lontane.

Sei persone sono poche. Se ne creano molte altre cambiando i colori di maglie e pantaloni.
"""
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from tello_ia import ambiente
from tello_ia.aspetto import ALTO, FILE, LARGO, Album

ESEMPI = ambiente.MODELLI / "esempi_aspetto"
STANZE = ("soggiorno", "ufficio")
STRATO, FASCE, IMPRONTA = 6, 3, 128
VARIANTI = 40          # colorazioni diverse per ogni persona
GRUPPO, FOTO = 28, 6   # ogni passo: 28 identità, 6 foto l'una
PASSI = 700
LATI = ("fronte", "lato", "spalle")


def fotografa(stanza, quante=1500):
    """Ritagli di una persona alla volta, con la sagoma esatta e il lato da cui la si vede."""
    from tello_ia import stanza3d  # aggiunge anche terze_parti ai percorsi
    from tello_ia.grafica3d import Grafica3D
    from tellosim.camera import Camera

    nomi, zona = sorted(stanza3d.persone_pronte()), stanza3d.crea(stanza).stanza["zona"]
    g, c = Grafica3D(stanza, nomi, Camera.load()), np.random.default_rng(STANZE.index(stanza))
    foto, sagome, chi, lati = [], [], [], []
    for k in range(quante):
        n = k % len(nomi)
        px, py, verso = c.uniform(zona[0], zona[1]), c.uniform(zona[2], zona[3]), c.uniform(0, 360)
        x, y, z = c.uniform(-150, 150), c.uniform(-170, -20), c.uniform(80, 180)
        veloce, fase = c.choice([0, 60]), c.uniform(0, 1.4)
        g.dove = lambda t: [(m, px if i == n else 5000, py, verso, veloce, fase) for i, m in enumerate(nomi)]
        verso_lui = math.degrees(math.atan2(px - x, py - y))
        dove = (x, y, z, verso_lui + c.uniform(-24, 24), k * 0.7)
        f, r = g.render(*dove), g.riquadri(*dove).get(nomi[n])
        if r is None or r[4] < 0.35 or r[3] - r[1] < 120:
            continue
        x1, y1, x2, y2 = r[:4]
        numero = g.nomi.index(nomi[n]) + 1
        foto.append(cv2.resize(f[y1:y2, x1:x2], (96, 192), interpolation=cv2.INTER_AREA))
        sagome.append(cv2.resize(((g.maschera[y1:y2, x1:x2] == numero) * 255).astype(np.uint8), (96, 192)))
        a = (verso - verso_lui) % 360  # 180 = ci guarda
        chi.append(n)
        lati.append(0 if abs(a - 180) < 50 else 2 if a < 50 or a > 310 else 1)
    g.chiudi()
    ESEMPI.mkdir(exist_ok=True)
    np.savez_compressed(ESEMPI / f"{stanza}.npz", foto=foto, sagome=sagome, chi=chi, lati=lati, nomi=nomi)
    return f"{stanza}: {len(foto)} foto"


def leggi():
    d = [np.load(ESEMPI / f"{s}.npz", allow_pickle=False) for s in STANZE]
    return [np.concatenate([q[k] for q in d]) for k in ("foto", "sagome", "chi", "lati")] + [d[0]["nomi"]]


def ricolora(foto, sagoma, seme):
    """Stessa persona, altri vestiti. Con lo stesso seme la colorazione è identica in ogni foto."""
    if seme == 0:
        return foto
    c = np.random.default_rng(seme)
    hsv = cv2.cvtColor(foto, cv2.COLOR_BGR2HSV).astype(np.float32)
    sotto = np.clip((np.arange(len(foto)) / len(foto) - 0.5) * 12, 0, 1)[:, None]
    nuovi = []
    for _ in range(2):  # prima la parte alta, poi la bassa
        h = hsv.copy()
        h[..., 0] = (h[..., 0] + c.uniform(0, 180)) % 180
        h[..., 1] = np.clip(h[..., 1] * c.uniform(0.2, 1.6) + c.uniform(0, 50), 0, 255)
        h[..., 2] = np.clip(255 * (h[..., 2] / 255) ** c.uniform(0.45, 1.8), 0, 255)
        nuovi.append(cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32))
    vestita = nuovi[0] * (1 - sotto[..., None]) + nuovi[1] * sotto[..., None]
    s = sagoma[..., None] / 255
    return (vestita * s + foto * (1 - s)).astype(np.uint8)


def rovina(f, c):
    """Ciò che cambia da un'immagine all'altra e che la rete deve ignorare: ritaglio, luce, nitidezza."""
    h, w = f.shape[:2]
    sopra, sotto = (c.uniform(0, 0.3) if c.random() < 0.3 else c.uniform(0, 0.05) for _ in range(2))
    f = f[int(sopra * h):int((1 - sotto) * h), int(c.uniform(0, 0.08) * w):int((1 - c.uniform(0, 0.08)) * w)]
    if c.random() < 0.5:
        f = f[:, ::-1]
    f = cv2.resize(f, (LARGO, ALTO), interpolation=cv2.INTER_AREA)
    if c.random() < 0.3:
        f = cv2.GaussianBlur(f, (3, 3), c.uniform(0.3, 1.2))
    f = (f.astype(np.float32) / 255) ** c.uniform(0.75, 1.35) * c.uniform(0.7, 1.25, 3) ** 0.4 * c.uniform(0.75, 1.2)
    return np.clip(f + c.normal(0, 0.012, f.shape), 0, 1)[..., ::-1].transpose(2, 0, 1).astype(np.float32)


def crea_rete():
    ambiente.disattiva_statistiche()
    import torch
    from torch import nn
    from ultralytics import YOLO

    from tello_ia.rilevatore import percorso_modello

    class Impronta(nn.Module):
        def __init__(self, strati):
            super().__init__()
            self.strati = nn.Sequential(*strati)
            canali = self.strati(torch.zeros(1, 3, ALTO, LARGO)).shape[1]
            self.riassunto = nn.Linear(canali * FASCE, IMPRONTA, bias=False)

        def forward(self, x):
            x = self.strati(x).mean(3)
            passo = ALTO // 16 / FASCE
            x = torch.cat([x[:, :, round(i * passo):round((i + 1) * passo)].mean(2) for i in range(FASCE)], 1)
            x = self.riassunto(x)
            return x / x.norm(dim=1, keepdim=True)

    yolo = YOLO(str(percorso_modello("pytorch", None))).model
    rete = Impronta(list(yolo.model[:STRATO + 1]))
    for p in rete.parameters():
        p.requires_grad_(True)
    return rete.eval()  # eval: le medie interne (batch norm) restano quelle imparate da YOLO sulle foto vere


def addestra(escluse=(), passi=PASSI, thread=2, stampa=False):
    import torch
    torch.set_num_threads(thread)
    torch.manual_seed(0)
    foto, sagome, chi, _, _ = leggi()
    c = np.random.default_rng(1)
    persone = [p for p in range(chi.max() + 1) if p not in escluse]
    dove = {p: np.nonzero(chi == p)[0] for p in persone}
    rete = crea_rete()
    correttore = torch.optim.AdamW([{"params": rete.strati.parameters(), "lr": 4e-4},
                                    {"params": rete.riassunto.parameters(), "lr": 2e-3}], weight_decay=1e-3)
    ritmo = torch.optim.lr_scheduler.OneCycleLR(correttore, [4e-4, 2e-3], passi)
    somma = 0.0
    for passo in range(passi):
        gruppo = set()
        while len(gruppo) < GRUPPO:  # identità = (persona, colorazione); la 0 sono i colori veri
            gruppo.add((persone[c.integers(len(persone))], int(c.integers(VARIANTI))))
        x, chi_e = [], []
        for n, (p, colore) in enumerate(gruppo):
            for i in c.choice(dove[p], FOTO, replace=False):
                x.append(rovina(ricolora(foto[i], sagome[i], colore and 1000 * p + colore), c))
                chi_e.append(n)
        e = rete(torch.from_numpy(np.stack(x)))
        chi_e = torch.tensor(chi_e)
        # Ogni foto deve somigliare alle altre 5 della stessa persona più che alle 162 degli altri.
        vicinanza = e @ e.T / 0.1
        vicinanza.fill_diagonal_(-1e9)
        stessa = (chi_e[:, None] == chi_e) & ~torch.eye(len(chi_e), dtype=torch.bool)
        errore = -(vicinanza.log_softmax(1) * stessa).sum(1).div(FOTO - 1).mean()
        correttore.zero_grad()
        errore.backward()
        correttore.step()
        ritmo.step()
        somma += errore.item()
        if stampa and passo % 100 == 99:
            print(f"  passo {passo + 1}: errore {somma / 100:.3f}", flush=True)
            somma = 0.0
    return rete.eval()


def impronte(rete, foto):
    import torch
    x = np.stack([cv2.resize(f, (LARGO, ALTO)) for f in foto])[..., ::-1].transpose(0, 3, 1, 2)
    with torch.inference_mode():
        return rete(torch.from_numpy(np.ascontiguousarray(x, np.float32) / 255)).numpy()


def verdetti(e, chi, lati, coppie, solo_fronte, minima, distacco, seme=0):
    """Con album veri: quante volte dice "lui" al bersaglio e (sbagliando) all'altra persona."""
    c, giusti, sbagliati = np.random.default_rng(seme), [], []
    for a, b in coppie:
        ia, ib = np.nonzero(chi == a)[0], np.nonzero(chi == b)[0]
        for _ in range(6):
            ga = c.permutation(ia[lati[ia] == 0] if solo_fronte else ia)[:10]
            gb = c.permutation(ib)[:10]
            album = Album()
            album.MINIMA, album.DISTACCO = minima, distacco
            album.lui.extend(e[ga])
            album.altri.extend(e[gb])
            prova = np.setdiff1d(ia[lati[ia] != 0] if solo_fronte else ia, ga)
            giusti += [album.giudica(q) == "lui" for q in e[c.permutation(prova)[:120]]]
            sbagliati += [album.giudica(q) == "lui" for q in e[c.permutation(np.setdiff1d(ib, gb))[:120]]]
    return np.mean(giusti), np.mean(sbagliati)


def piega(escluse):
    """Una parte dell'esame: addestra senza due persone e restituisce le loro impronte."""
    foto, _, chi, lati, _ = leggi()
    quali = np.isin(chi, escluse)
    prima, dopo = crea_vecchia(), addestra(escluse)
    return escluse, impronte(prima, foto[quali]), impronte(dopo, foto[quali]), chi[quali], lati[quali]


def crea_vecchia():
    """La rete di prima: gli stessi strati di YOLO, senza ritocchi e senza riassunto."""
    import torch
    rete = crea_rete()
    rete.riassunto = torch.nn.Identity()
    return rete


def esame():
    with ProcessPoolExecutor(3) as gruppo:
        pieghe = list(gruppo.map(piega, [(0, 3), (1, 4), (2, 5)]))
    print("Riconosce persone MAI viste in addestramento (giuste / scambiate per l'altra)")
    for nome, k, minima, distacco in [("prima", 1, 0.86, 0.03)] + [
            ("dopo", 2, m, d) for m in (0.5, 0.6, 0.7) for d in (0.05, 0.1, 0.15)]:
        riga = []
        for solo_fronte in (False, True):
            r = [verdetti(q[k], q[3], q[4], [q[0], q[0][::-1]], solo_fronte, minima, distacco) for q in pieghe]
            riga.append(f"{np.mean([x[0] for x in r]):.1%} / {np.mean([x[1] for x in r]):.1%} (peggiore {min(x[0] for x in r):.0%} / {max(x[1] for x in r):.1%})")
        print(f"  {nome:<6} soglia {minima} distacco {distacco}:  vista da tutti i lati {riga[0]}   vista solo di fronte {riga[1]}")
    # Una terza persona, mai incontrata: quanto può somigliare al bersaglio?
    for q in pieghe:
        g = q[2] @ q[2].T
        uguali = q[3][:, None] == q[3]
        print("  somiglianza tra persone diverse mai viste: 95% sotto", round(float(np.quantile(g[~uguali], 0.95)), 2),
              "  stessa persona: mediana", round(float(np.median(g[uguali])), 2))


def salva():
    import torch
    rete = addestra(thread=6, stampa=True)
    torch.onnx.export(rete, torch.zeros(1, 3, ALTO, LARGO), str(FILE), dynamo=False,
                      input_names=["ritaglio"], output_names=["impronta"])
    print("Salvata:", FILE.name, f"{FILE.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    t0, che = time.time(), (sys.argv[1:] or ["salva"])[0]
    if che == "esempi":
        with ProcessPoolExecutor(2) as gruppo:
            print(*gruppo.map(fotografa, STANZE), sep="\n")
    else:
        {"esame": esame, "salva": salva}[che]()
    print(f"Finito in {time.time() - t0:.0f} s")

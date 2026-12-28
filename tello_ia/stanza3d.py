"""Le stanze realistiche. Qui c'è la parte che si tocca: pareti, mobili, persone e oggetti.

L'aspetto (forme, colori, luce) è nei file di grafica/pronte e lo disegna grafica3d.py.
Il formato dei file è spiegato in grafica/REGOLE.md.
"""
import json
from dataclasses import dataclass

import numpy as np

from .ambiente import RADICE
from .passeggio import Passeggio

from tellosim.objects import Box, SimObject, Wall
from tellosim.world import World

PRONTE = RADICE / "grafica" / "pronte"


@dataclass
class Presenza(SimObject):
    """Una persona o un oggetto: un cilindro per gli urti. A disegnarlo pensa il motore 3D."""
    figura: str = ""             # il nome del suo modello 3D
    position: tuple = (0.0, 0.0)
    altezza: float = 170.0
    base: float = 0.0
    larga: float = 50.0

    @property
    def _larga(self):
        return self.larga

    def collides(self, p, radius):
        vicino = np.linalg.norm(np.array(p[:2]) - self.position) < radius + self.larga / 2
        if vicino and self.base - radius < p[2] < self.base + self.altezza + radius:
            return f"urto contro: {self.name}"
        return None


@dataclass
class Sospeso(SimObject):
    """Un mobile che non tocca terra, per esempio una lampada: sotto ci si passa."""
    m: dict = None

    def collides(self, p, radius):
        m = self.m
        if (abs(p[0] - m["x"]) < m["largo_x"] / 2 + radius and abs(p[1] - m["y"]) < m["largo_y"] / 2 + radius
                and m["z0"] - radius < p[2] < m["z1"] + radius):
            return f"urto contro: {self.name}"
        return None


def persone_pronte():
    return json.loads((PRONTE / "persone" / "persone.json").read_text(encoding="utf-8"))


def _posto_libero(caso, zona, ostacoli, lontano_da):
    x0, x1, y0, y1 = zona
    for _ in range(500):
        p = np.array([caso.uniform(x0, x1), caso.uniform(y0, y1)])
        if all(np.linalg.norm(p - q) > 120 for q in lontano_da) and not any(
                a - 45 < p[0] < b + 45 and c - 45 < p[1] < d + 45 for a, b, c, d in ostacoli):
            return p
    raise RuntimeError("nella stanza non c'è posto per le persone")


def crea(nome, persone="libere", seme=0):
    """persone: "ferma" (una), "linea" (una, avanti e indietro) o "libere" (due, dove vogliono)."""
    file = PRONTE / f"{nome}.json"
    if not file.exists():
        raise FileNotFoundError(f"La stanza {nome!r} non esiste, manca {file.name}. Vedi grafica/REGOLE.md")
    s = json.loads(file.read_text(encoding="utf-8"))
    mx, my = s["lato_x"] / 2, s["lato_y"] / 2
    angoli = [(-mx, -my), (-mx, my), (mx, my), (mx, -my)]
    oggetti = [Wall(name=f"parete {i + 1}", start=angoli[i], end=angoli[(i + 1) % 4], height_cm=s["altezza"])
               for i in range(4)]
    oggetti += [Box(name=o["nome"], position=(o["x"], o["y"]), size=(o["largo_x"], o["largo_y"], o["z1"]))
                if o["z0"] < 40 else Sospeso(name=o["nome"], m=o) for o in s["ostacoli"]]
    rettangoli = [(o["x"] - o["largo_x"] / 2, o["x"] + o["largo_x"] / 2, o["y"] - o["largo_y"] / 2,
                   o["y"] + o["largo_y"] / 2) for o in s["ostacoli"] if o["z0"] < 170]

    if persone not in ("ferma", "linea", "libere"):
        raise ValueError(f"persone = {persone!r}: scegli tra ferma, linea, libere")
    caso, modelli = np.random.default_rng(seme), persone_pronte()
    scelti = [str(n) for n in caso.permutation(sorted(modelli))[:2 if persone == "libere" else 1]]
    x0, x1, y0, y1 = s["zona"]
    # La prima sta davanti al drone, così "seguimi" funziona appena decollato.
    davanti = (max(x0, s["partenza"][0] - 40), min(x1, s["partenza"][0] + 40), max(y0, s["partenza"][1] + 230), y1)
    posti, primo = [], None
    for i, n in enumerate(scelti):
        m = modelli[n]
        p = _posto_libero(caso, s["zona"] if i else davanti, rettangoli, posti)
        posti.append(p)
        zona = s["zona"]
        if persone == "linea":  # una striscia sottile: può solo andare avanti e indietro
            zona = (max(x0, p[0] - 110), min(x1, p[0] + 110), p[1] - 1, p[1] + 1)
        moto = Passeggio(p, zona, seme + 5000 * i, (25, 26) if persone == "linea" else (35, 70),
                         inizio=1e9 if persone == "ferma" else 0.0, ostacoli=rettangoli, altro=primo, passo=m["passo"])
        primo = primo or moto
        oggetti.append(Presenza(name=f"persona {i + 1}" if i else "persona", figura=n, position=tuple(p),
                                altezza=m["altezza"], motion=moto))
    for n, o in s["oggetti"].items():
        oggetti.append(Presenza(name=n, figura=n, position=(o["x"], o["y"]), altezza=o["altezza"], base=o["base"],
                                larga=o["largo"]))
    mondo = World(name=nome, start=tuple(map(float, s["partenza"])), objects=oggetti)
    mondo.stanza = s
    return mondo


class SenzaImmagini:
    """Al posto del motore 3D, quando conta solo la fisica."""
    _nera = np.zeros((720, 960, 3), np.uint8)

    def render(self, *_, **__):
        return self._nera

    def invalidate(self):
        pass

    def chiudi(self):
        pass


def collega(mondo, sim, disegna=True):
    persone = [o for o in mondo.objects if isinstance(o, Presenza) and isinstance(o.motion, Passeggio)]
    for o in persone:  # senza sim.pose(): prenderebbe la chiave del simulatore
        o.motion.dove_drone = lambda: (sim.drone.x, sim.drone.y)
    if not disegna:
        sim.renderer = SenzaImmagini()
        return

    def dove(t):
        elenco = []
        for i, o in enumerate(persone):
            verso, velocita, fase = o.motion.andatura(t)
            elenco.append((o.figura, *map(float, o.motion.posizione(t)), verso, velocita, fase + 0.6 * i))  # non a passo di marcia
        return elenco

    from .grafica3d import Grafica3D
    sim.renderer = Grafica3D(mondo.name, [o.figura for o in persone], sim.camera)
    sim.renderer.dove = dove
    chiudi = sim.close

    def close():
        chiudi()
        sim.renderer.chiudi()

    sim.close = close

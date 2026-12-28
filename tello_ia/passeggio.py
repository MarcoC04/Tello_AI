"""Come camminano le persone nella stanza virtuale: scelgono una meta, ci vanno, a volte si fermano.

Il percorso è casuale ma ripetibile: con lo stesso `seme` è sempre lo stesso, così due
programmi si possono confrontare sulla stessa identica camminata. La stessa camminata
serve anche per creare gli esempi con cui si addestra il Previsore.
"""
import math
import sys
import threading

import numpy as np

from .ambiente import RADICE

if str(RADICE / "terze_parti") not in sys.path:
    sys.path.insert(0, str(RADICE / "terze_parti"))
from tellosim.objects import Motion  # noqa: E402

PASSO = 0.05       # secondi tra due calcoli
LIBERO = 130       # cm: come una persona vera, non va addosso al drone
DISTANZA = 110     # cm: e nemmeno addosso a un'altra persona
CORPO = 35         # cm: quanto sta lontana dai mobili


def _attraversa(p, q, r):
    """Vero se il segmento da p a q passa dentro il rettangolo r (x0, x1, y0, y1)."""
    prima, dopo = 0.0, 1.0
    for k in (0, 1):
        basso, alto, d = r[2 * k], r[2 * k + 1], q[k] - p[k]
        if abs(d) < 1e-9:
            if not basso < p[k] < alto:
                return False
            continue
        a, b = sorted(((basso - p[k]) / d, (alto - p[k]) / d))
        prima, dopo = max(prima, a), min(dopo, b)
    return prima < dopo - 1e-9


class Passeggio(Motion):
    """Per tellosim è un `Motion` come gli altri: dice spostamento e velocità a un certo istante."""

    def __init__(self, partenza, zona, seme=0, velocita=(35, 70), inizio=0.0, dove_drone=None,
                 ostacoli=(), altro=None, passo=110.0):
        """ostacoli: rettangoli (x0, x1, y0, y1). altro: un altro Passeggio da scansare.
        passo: cm/s a cui l'animazione della camminata non fa scivolare i piedi."""
        self.partenza = np.array(partenza, float)
        self._x0, self._x1, self._y0, self._y1 = zona
        self._caso = np.random.default_rng(seme)
        self._velocita, self._inizio = velocita, inizio
        self.dove_drone, self._altro, self._passo = dove_drone, altro, passo
        self._ostacoli = [(a - CORPO, b + CORPO, c - CORPO, d + CORPO) for a, b, c, d in ostacoli]
        self._punti, self._veloci = [self.partenza.copy()], [np.zeros(2)]
        self._versi, self._fasi = [180.0], [0.0]
        self._chiave = threading.Lock()  # lo chiedono sia il volo sia chi disegna
        self._nuova_meta()

    def _nuova_meta(self):
        c, qui = self._caso, self._punti[-1]
        for prova in range(20 if not self._ostacoli else 60):  # non troppo vicina, altrimenti trotterella sul posto
            self._meta = np.array([c.uniform(self._x0, self._x1), c.uniform(self._y0, self._y1)])
            lontana = np.linalg.norm(self._meta - qui) > (120 if prova < 40 else 40)
            if lontana and not any(_attraversa(qui, self._meta, o) for o in self._ostacoli):
                break
        self._andatura = c.uniform(*self._velocita)
        self._sosta = c.uniform(0.5, 2.5) if c.random() < 0.35 else 0.0
        self._ripensa = c.uniform(1.5, 6)  # ogni tanto cambia idea a metà strada

    def _avanza(self):
        p, v = self._punti[-1], self._veloci[-1]
        if self._sosta > 0:
            self._sosta -= PASSO
            voluta = np.zeros(2)
        else:
            manca = self._meta - p
            self._ripensa -= PASSO
            if np.linalg.norm(manca) < 25 or self._ripensa < 0:
                self._nuova_meta()
                manca = self._meta - p
            voluta = manca / max(np.linalg.norm(manca), 1) * self._andatura
        if self._altro:
            via = p - self._altro.posizione(self._inizio + (len(self._punti) - 1) * PASSO)
            d = np.linalg.norm(via)
            if d < DISTANZA:
                via = via / max(d, 1)
                voluta = voluta - min(0, voluta @ via) * via + via * 2.5 * (DISTANZA - d)
        if self.dove_drone:
            via = p - np.array(self.dove_drone()[:2])
            d = np.linalg.norm(via)
            if d < LIBERO:
                via = via / max(d, 1)
                voluta = voluta - min(0, voluta @ via) * via + via * (2 if self._ostacoli else 1) * (LIBERO - d)
        v = v + (voluta - v) * PASSO / 0.4  # nessuno cambia direzione all'istante
        p = p + v * PASSO
        if self._ostacoli:
            p = self._fuori_dai_mobili(p)
            v = (p - self._punti[-1]) / PASSO
        self._veloci.append(v)
        self._punti.append(p)
        rapidita = np.linalg.norm(v)
        verso = self._versi[-1]
        if rapidita > 8:  # si gira verso dove va, ma non di scatto
            gira = (math.degrees(math.atan2(v[0], v[1])) - verso + 180) % 360 - 180
            verso += max(-240 * PASSO, min(240 * PASSO, gira))
        self._versi.append(verso)
        self._fasi.append(self._fasi[-1] + PASSO * rapidita / self._passo)

    def _fuori_dai_mobili(self, p):
        p = np.clip(p, (self._x0, self._y0), (self._x1, self._y1))
        for a, b, c, d in self._ostacoli:
            if a < p[0] < b and c < p[1] < d:  # lo si sposta sul bordo più vicino che sta nella zona
                bordi = [q for q in ((a, p[1]), (b, p[1]), (p[0], c), (p[0], d))
                         if self._x0 <= q[0] <= self._x1 and self._y0 <= q[1] <= self._y1]
                if bordi:
                    p = np.array(min(bordi, key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1])))
                    self._ripensa = min(self._ripensa, 0.5)
        return p

    def _a(self, valori, t):
        i = max(0.0, (t - self._inizio) / PASSO)
        with self._chiave:
            while len(self._punti) < i + 2:
                self._avanza()
        k = math.floor(i)
        return valori[k] + (valori[k + 1] - valori[k]) * (i - k)

    def posizione(self, t):
        return self._a(self._punti, t)

    def offset(self, t):
        return self.posizione(t) - self.partenza

    def velocity(self, t):
        return self._a(self._veloci, t)

    def andatura(self, t):
        """(direzione in cui è girata, velocità, fase della camminata) per disegnarla."""
        return float(self._a(self._versi, t)), float(np.linalg.norm(self.velocity(t))), float(self._a(self._fasi, t))

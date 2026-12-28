"""Dove sarà il bersaglio tra poco? Una piccola rete neurale, addestrata su questo PC.

Guarda l'ultimo secondo e mezzo di movimento (in che direzione si vedeva il bersaglio e quanto
appariva grande) e risponde con dieci numeri: di quanti gradi si sarà spostato tra 0,2 s,
0,4 s ... 2 s. La crea addestra_previsore.py, facendole vedere migliaia di camminate simulate.

La rete è un "MLP": tre moltiplicazioni di tabelle di numeri, scritte qui sotto per esteso.
"""
import math
from collections import deque

import numpy as np

from .ambiente import MODELLI

FILE = MODELLI / "previsore.npz"
PASSATO = np.arange(-14, 1) * 0.1        # gli istanti che guarda: da 1,4 secondi fa ad adesso
FUTURO = np.arange(1, 11) * 0.2          # gli istanti che prevede: da 0,2 a 2 secondi
SCALA_GRADI, SCALA_TAGLIA = 10.0, 0.1    # le reti imparano meglio con numeri vicini a 1


def ingressi(direzioni, taglie):
    """Dalle misure ai numeri per la rete. Le ultime colonne sono l'istante più recente."""
    d = (direzioni[..., :-1] - direzioni[..., -1:]) / SCALA_GRADI
    t = (taglie[..., :-1] - taglie[..., -1:]) / SCALA_TAGLIA
    return np.concatenate([d, t, taglie[..., -1:]], axis=-1).astype(np.float32)


class Previsore:
    def __init__(self, file=FILE):
        if not file.exists():
            raise FileNotFoundError(f"Manca {file.name}. Esegui prima addestra_previsore.py")
        with np.load(file, allow_pickle=False) as f:
            self._strati = [(f[f"pesi{i}"], f[f"soglie{i}"]) for i in range(3)]
        self._storia = deque(maxlen=120)
        self.azzera()

    def azzera(self):
        self._storia.clear()
        self._futuro = None

    def rete(self, x):
        for i, (pesi, soglie) in enumerate(self._strati):
            x = x @ pesi + soglie
            if i < 2:
                x = np.maximum(x, 0)  # "ReLU": lascia passare solo i valori positivi
        return x * SCALA_GRADI

    def osserva(self, istante, direzione, altezza):
        """direzione: gradi rispetto alla stanza, non all'immagine. altezza: del riquadro, da 0 a 1."""
        if self._storia:
            prima = self._storia[-1]
            if istante <= prima[0]:
                return
            direzione = prima[1] + (direzione - prima[1] + 180) % 360 - 180
            if istante - prima[0] > 1.0:  # buco troppo lungo: il vecchio movimento non vale più
                self._storia.clear()
        self._storia.append((istante, direzione, math.log(max(altezza, 0.02))))
        self._futuro = None

    @property
    def pronto(self):
        return len(self._storia) > 4 and self._storia[-1][0] - self._storia[0][0] > 0.6

    @property
    def ultimo(self):
        return self._storia[-1][0] if self._storia else None

    def prevedi(self, istante):
        """La direzione prevista a quell'istante, o None se non ha ancora visto abbastanza."""
        if not self.pronto:
            return None
        t, d, a = np.array(self._storia).T
        if self._futuro is None:  # per i primi istanti, prima che ci fosse la storia, vale il primo valore
            quando = t[-1] + PASSATO
            self._futuro = self.rete(ingressi(np.interp(quando, t, d), np.interp(quando, t, a)))
        return float(d[-1] + np.interp(istante - t[-1], np.r_[0, FUTURO], np.r_[0, self._futuro]))

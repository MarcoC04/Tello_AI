"""Dare un numero a ogni persona e non confonderle: ByteTrack.

YOLO guarda ogni immagine da sola e non sa che "la persona di adesso" è la
stessa di prima. ByteTrack prevede dove sarà ogni riquadro e lo abbina a quelli
nuovi. Riutilizza anche i rilevamenti incerti, utili se la persona è mezza coperta.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import ambiente  # noqa: F401  (prima di ultralytics)

SOGLIA_YOLO = 0.1  # più bassa del solito: ai rilevamenti incerti pensa ByteTrack


@dataclass
class Tracciato:
    numero: int
    x1: float
    y1: float
    x2: float
    y2: float
    sicurezza: float


class _Riquadri:
    """Il formato in cui ByteTrack vuole i rilevamenti."""

    def __init__(self, dati):
        self.dati = dati
        self.conf, self.cls = dati[:, 4], dati[:, 5]
        self.xywh = np.column_stack([
            (dati[:, 0] + dati[:, 2]) / 2, (dati[:, 1] + dati[:, 3]) / 2,
            dati[:, 2] - dati[:, 0], dati[:, 3] - dati[:, 1],
        ])

    def __len__(self):
        return len(self.dati)

    def __getitem__(self, quali):
        return _Riquadri(self.dati[quali])


class Tracciatore:
    def __init__(self, memoria_fotogrammi=60, soglia=0.4):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._bt = BYTETracker(SimpleNamespace(
            track_high_thresh=soglia, track_low_thresh=0.1, new_track_thresh=soglia + 0.1,
            track_buffer=memoria_fotogrammi, match_thresh=0.8, fuse_score=True,
        ))

    def aggiorna(self, oggetti):
        dati = np.array([[o.x1, o.y1, o.x2, o.y2, o.sicurezza, o.classe] for o in oggetti],
                        np.float32).reshape(-1, 6)
        return [Tracciato(int(r[4]), *map(float, r[:4]), float(r[5]))
                for r in self._bt.update(_Riquadri(dati))]


class Bersaglio:
    """Ricorda QUALE persona seguire. Non passa mai a un'altra da solo."""

    def __init__(self, secondi_memoria):
        self.numero = None
        self.memoria = secondi_memoria
        self._visto = 0.0

    def scegli(self, persona, ora):
        self.numero, self._visto = persona.numero, ora

    def lascia(self):
        self.numero = None

    def aspetta(self, ora):
        """Non si vede, ma si sa dov'è: il tempo per dimenticarlo non corre."""
        self._visto = ora

    def trova(self, persone, ora):
        """Restituisce la persona scelta, o None se in questo momento non si vede."""
        if self.numero is None:
            return None
        for p in persone:
            if p.numero == self.numero:
                self._visto = ora
                return p
        if ora - self._visto > self.memoria:
            self.lascia()
        return None

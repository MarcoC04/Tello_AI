"""È ancora LA STESSA persona? Il riconoscimento dall'aspetto ("re-identificazione").

Una rete neurale trasforma il ritaglio di una persona in un elenco di numeri: l'"impronta".
Due ritagli della stessa persona danno impronte simili, due persone diverse no. Guarda vestiti,
colori e forme, NON il volto. La rete è la prima parte del YOLO che usiamo già, ritoccata da
addestra_aspetto.py per riconoscere la stessa persona anche quando si gira.

Le impronte stanno solo in memoria e si cancellano quando si smette di seguire.
"""
from collections import deque

import cv2
import numpy as np

from .ambiente import MODELLI

FILE = MODELLI / "aspetto.onnx"
LARGO, ALTO = 64, 128

LUI, ALTRO, INCERTO = "lui", "altro", "incerto"


class Aspetto:
    """La rete: dai riquadri alle impronte."""

    def __init__(self):
        if not FILE.exists():
            raise FileNotFoundError(f"Manca {FILE.name}. Esegui prima addestra_aspetto.py")
        import openvino as ov

        self._rete = ov.Core().compile_model(str(FILE), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self.impronta(np.zeros((720, 960, 3), np.uint8), None)  # la prima volta è lenta

    def impronta(self, foto, r):
        h, w = foto.shape[:2]
        x1, y1, x2, y2 = (0, 0, w, h) if r is None else (
            max(0, int(r.x1)), max(0, int(r.y1)), min(w, int(r.x2) + 1), min(h, int(r.y2) + 1))
        x = cv2.resize(foto[y1:y2, x1:x2], (LARGO, ALTO))[..., ::-1].transpose(2, 0, 1)[None]
        return self._rete(np.ascontiguousarray(x, np.float32) / 255)[0][0]


class Album:
    """Le impronte recenti del bersaglio e quelle di chi di sicuro NON è lui.

    Chi si vede nella stessa immagine insieme al bersaglio è per forza un altro: così il
    programma impara da solo, durante il volo, che cosa distingue le due persone."""

    MINIMA = 0.7      # somiglianza sotto la quale non si dice mai "è lui"
    MINIMA_DA_SOLO = 0.8  # più severa, finché non si è visto nessun altro con cui confrontarlo
    DISTACCO = 0.05   # quanto deve somigliare di più a lui che agli altri, o viceversa

    def __init__(self):
        self.lui, self.altri = deque(maxlen=40), deque(maxlen=40)

    def azzera(self):
        self.lui.clear()
        self.altri.clear()

    @property
    def pronto(self):
        return len(self.lui) >= 3

    @staticmethod
    def _somiglianza(impronta, album):
        s = np.sort(np.array(album) @ impronta)
        return float(s[-3:].mean())  # le tre foto più simili: una sola potrebbe essere un caso

    def giudica(self, impronta):
        if not self.pronto:
            return INCERTO
        a_lui = self._somiglianza(impronta, self.lui)
        ad_altri = self._somiglianza(impronta, self.altri) if self.altri else 0.0
        minima = self.MINIMA if self.altri else self.MINIMA_DA_SOLO
        if a_lui >= minima and a_lui > ad_altri + self.DISTACCO:
            return LUI
        if ad_altri > a_lui + self.DISTACCO:
            return ALTRO
        return INCERTO

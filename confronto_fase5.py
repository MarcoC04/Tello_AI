"""Fase 5: quanto aiutano le due reti a seguire una persona che cammina?

  python confronto_fase5.py          tanti voli veloci (YOLO calcolato), un minuto circa
  python confronto_fase5.py yolo     pochi voli con YOLO e reti vere

Aggiungi il nome di una stanza 3D (per esempio: yolo soggiorno) per provare lì.

Ogni camminata si ripete identica con le reti accese o spente. Conta solo dov'è DAVVERO la persona scelta.
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SECONDI = 60
PRIMA = 1001   # camminate mai usate mentre si scriveva il programma
MODI = {       # nome: (previsione, riconoscimento)
    "senza reti (com'era prima)": (None, False),
    "solo previsione": ("rete", False),
    "riconoscimento + velocità costante": ("semplice", True),
    "tutte e due le reti": ("rete", True),
}


def crea_previsore(tipo):
    from tello_ia.previsore import FUTURO, PASSATO, SCALA_GRADI, Previsore

    class Semplice(Previsore):
        """Senza IA: continua alla velocità media degli ultimi 0,6 secondi."""

        def rete(self, x):
            t = PASSATO[-7:]
            d = np.r_[x[8:14], 0] * SCALA_GRADI
            return ((t - t.mean()) * d).sum() / ((t - t.mean()) ** 2).sum() * FUTURO

    return {"rete": Previsore, "semplice": Semplice}[tipo]() if tipo else None


def chi_segue(v):
    """Chi è davvero la persona nel riquadro scelto: quella la cui sagoma cade nello stesso posto."""
    from volo_accelerato import YoloCalcolato
    scelto = next(t for t in v.occhi.tracciati if t.numero == v.occhi.numero_seguito)
    metro = YoloCalcolato()
    metro.volo = v
    trovati = [o for o in metro.rileva(None)[0] if o.classe == 0]
    distanza = lambda o: abs(o.x1 - scelto.x1) + abs(o.x2 - scelto.x2) + abs(o.y2 - scelto.y2)
    vicino = min(trovati, key=distanza)
    return metro.nomi[(vicino.x1 + vicino.x2) / 2]


def vola(lavoro):
    seme, modo, vero, stanza = lavoro
    from volo_accelerato import Volo, volo_veloce
    previsione, riconoscimento = MODI[modo]
    previsore = crea_previsore(previsione)
    if vero:
        import cv2
        cv2.setNumThreads(1)
        from tello_ia.aspetto import Aspetto
        from tello_ia.occhi import Occhi
        aspetto = Aspetto() if riconoscimento else None
        v = Volo(seme, occhi=lambda d, s: Occhi(d, s, aspetto=aspetto, previsore=previsore), persone="libere", stanza3d=stanza)
    else:
        v = volo_veloce(seme, previsore, riconoscimento, persone="libere", stanza3d=stanza)
    d = v.drone
    d.decolla()

    def errore(nome):  # di quanti gradi il drone NON sta guardando questa persona
        o = v.mondo.find(nome)
        px, py = np.array(o.position) + v.mondo.offset(o, v.sim.clock.now() - v.sim.drone.t0)
        x, y, _, yaw = v.vero
        return abs((math.degrees(math.atan2(px - x, py - y)) - yaw + 180) % 360 - 180)

    nomi = ("persona", "persona 2")
    if not v.occhi.inizia_a_seguire(d.permesso):
        v.chiudi()
        return None
    lui = chi_segue(v)
    altro = nomi[1 - nomi.index(lui)]
    inizio, dati = d.ora(), []
    while d.ora() - inizio < SECONDI:
        v.avanza(0.1)
        dati.append((v.occhi.numero_seguito is not None, errore(lui), errore(altro)))
    v.chiudi()
    segue, e, a = np.array(dati, float).T
    segue = segue > 0
    return {"seme": seme, "modo": modo, "fino_in_fondo": bool(segue[-1] and e[-20:].min() < 25),
            "inquadrato": float((segue & (e < 25)).mean()), "errore": float(np.median(e[segue])),
            "sbagliato": float((segue & (a < 10) & (e > 25)).mean()), "urto": v.sim.crash, "righe": v.righe}


def main(vero, voli, modi=MODI, stanza=None):
    lavori = [(s, ia, vero, stanza) for s in range(PRIMA, PRIMA + voli) for ia in modi]
    with ProcessPoolExecutor(4 if vero else 7) as gruppo:
        esiti = [r for r in gruppo.map(vola, lavori) if r]
    for modo in modi:
        r = [q for q in esiti if q["modo"] == modo]
        m = lambda k: np.mean([q[k] for q in r])
        print(f"{modo} ({len(r)} voli)\n   la segue ancora alla fine {m('fino_in_fondo'):.0%}   "
              f"tempo con la persona inquadrata {m('inquadrato'):.0%}   errore di mira {m('errore'):.1f} gradi   "
              f"tempo sulla persona sbagliata {m('sbagliato'):.1%}   urti {sum(q['urto'] is not None for q in r)}")
    return esiti


if __name__ == "__main__":
    vero = "yolo" in sys.argv
    stanza = next((a for a in sys.argv[1:] if a != "yolo"), None)
    main(vero, 6 if vero else 30, [*MODI][::3] if vero or stanza else MODI, stanza)

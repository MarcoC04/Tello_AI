"""Voli nel simulatore più veloci del tempo vero: per i test e per regolare i movimenti.

Il drone è comandato dallo stesso codice del Tello vero. Cambia solo l'orologio: ogni
"aspetta" fa avanzare la simulazione. Si può così anche sapere dov'è DAVVERO il drone.
"""
import math

import numpy as np

from tello_ia import stanza
from tello_ia.drone_sdk import DroneSDK
from tello_ia.rilevatore import Oggetto, Tempi

from tellosim import Tello


class Volo:
    def __init__(self, seme=1, modello="lab_healthy", occhi=None, persone="ferma", stanza3d=None, disegna=True, **opzioni):
        if stanza3d:
            from tello_ia import stanza3d as s3
            self.mondo = s3.crea(stanza3d, persone, seme)
        else:
            self.mondo = stanza.crea_stanza(persone, seme)
        self.tello = Tello(world=self.mondo, model=modello, realtime=False, seed=seme, **opzioni)
        self.sim = self.tello.sim
        stanza.collega(self.mondo, self.sim, disegna)
        self.righe, self.ogni_passo = [], None
        self._dentro, self._immagine = False, 0.0
        self.drone = DroneSDK(self.tello, self.righe.append, ora=self.sim.clock.now, dormi=self.avanza, nome="test")
        if stanza3d:
            self.drone.area = stanza.area(self.mondo)
        self.sim.advance(0.3)
        self.drone.collega()
        self.occhi = occhi(self.drone, self.righe.append) if occhi else None
        self.lettore = self.tello.get_frame_read()

    def chiudi(self):
        if hasattr(self.sim.renderer, "chiudi"):
            self.sim.renderer.chiudi()

    def avanza(self, secondi):
        fine = self.sim.clock.now() + max(secondi, 0.02) - 1e-6  # almeno un passo, o il tempo si ferma
        while self.sim.clock.now() < fine:
            self.sim.advance(0.02)
            if self._dentro:
                continue
            self._dentro = True
            try:
                self.drone.sorveglia()
                ora = self.sim.clock.now()
                if self.occhi and ora - self._immagine > 0.045:  # circa 20 immagini al secondo
                    self._immagine = ora
                    self.occhi.guarda(self.lettore.frame[..., ::-1], ora)
                if self.ogni_passo:
                    self.ogni_passo()
            finally:
                self._dentro = False

    @property
    def vero(self):
        return self.sim.pose()


class YoloCalcolato:
    """Al posto di YOLO: calcola dove cadrebbe ogni sagoma nell'immagine. È cento volte più
    veloce, quindi si possono provare tanti voli lunghi. Ha un ritardo e un tremolio realistici."""
    CLASSI = {"persona": 0, "persona 2": 0, "telefono": 67, "bottiglia": 39}

    def __init__(self):
        self.nomi = {}  # riquadro -> chi è davvero
        self.volo, self._caso = None, np.random.default_rng(0)

    def rileva(self, _):
        trovati, v = [], self.volo
        if v is None:
            return trovati, Tempi(0, 0, 0)
        t = v.sim.clock.now() - v.sim.model.video_delay_s
        x, y, z, yaw = v.sim.drone.pose_at(t)
        a, giu = math.radians(yaw), math.radians(11)
        destra = np.array([math.cos(a), -math.sin(a), 0])
        avanti = np.array([math.sin(a) * math.cos(giu), math.cos(a) * math.cos(giu), -math.sin(giu)])
        basso = np.cross(avanti, destra)
        self.nomi, visti = {}, []
        for nome, classe in self.CLASSI.items():
            o = next((o for o in v.mondo.objects if o.name == nome), None)
            if o is None:
                continue
            px, py = np.array(o.position) + v.mondo.offset(o, t - v.sim.drone.t0)
            punti = [np.array([px, py, h]) + destra * lato * o._larga / 2 - (x, y, z)
                     for lato in (-1, 1) for h in (o.base, o.base + o.altezza)]
            if min(q @ avanti for q in punti) < 20:
                continue
            xs = [471 + 919 * (q @ destra) / (q @ avanti) + self._caso.normal(0, 2) for q in punti]
            ys = [386 + 911 * (q @ basso) / (q @ avanti) + self._caso.normal(0, 2) for q in punti]
            x1, y1, x2, y2 = max(0, min(xs)), max(0, min(ys)), min(960, max(xs)), min(720, max(ys))
            if x2 - x1 > 8 and y2 - y1 > 15:
                visti.append((math.hypot(px - x, py - y), nome, Oggetto(x1, y1, x2, y2, 0.85, classe)))
        for _, nome, o in sorted(visti, key=lambda q: q[0]):  # chi è dietro a un altro non si vede
            if o.classe == 0 and any(min(o.x2, p.x2) - max(o.x1, p.x1) > 0.6 * (o.x2 - o.x1) for p in trovati if p.classe == 0):
                continue
            trovati.append(o)
            self.nomi[((o.x1 + o.x2) / 2)] = nome
        return trovati, Tempi(0, 0, 0)


class AspettoCalcolato:
    """Al posto della rete dell'aspetto: conosce la risposta, con somiglianze simili a quelle misurate."""

    def __init__(self, yolo):
        self._yolo, self._caso = yolo, np.random.default_rng(0)

    def impronta(self, _, r):
        nomi = self._yolo.nomi
        nome = nomi[min(nomi, key=lambda x: abs(x - (r.x1 + r.x2) / 2))]
        v = np.array([1.0, 0.6, 0, 0]) if nome == "persona" else np.array([1.0, -0.6, 0, 0])
        v = v + self._caso.normal(0, 0.1, 4)
        return v / np.linalg.norm(v)


def volo_veloce(seme=1, previsore=None, riconosce=False, **opzioni):
    from tello_ia.occhi import Occhi

    class SenzaImmagini:
        frame = np.zeros((720, 960, 3), np.uint8)

    yolo = YoloCalcolato()
    reti = {"aspetto": AspettoCalcolato(yolo) if riconosce else None, "previsore": previsore}
    v = Volo(seme, occhi=lambda d, s: Occhi(d, s, yolo, **reti), disegna=False, **opzioni)
    yolo.volo, v.lettore = v, SenzaImmagini
    return v

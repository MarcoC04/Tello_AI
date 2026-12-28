"""La stanza "semplice" del simulatore: 9 x 9 metri, con sagome piatte da riconoscere.
Le stanze realistiche sono in stanza3d.py; qui c'è anche ciò che serve a tutte.

Le sagome sono fotografie vere ritagliate: YOLO è addestrato su foto e non
riconoscerebbe pupazzi disegnati. Sono piatte come cartelli e si girano sempre
verso il drone; le persone scorrono senza muovere le gambe. Telefono e bottiglia
sono più grandi del vero: la telecamera del Tello, da lontano, li vedrebbe piccolissimi.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .ambiente import RADICE
from .area import Area
from .passeggio import Passeggio  # aggiunge anche terze_parti ai percorsi

from tellosim.objects import Box, Motion, SimObject, TexturedQuad, Wall
from tellosim.world import Floor, World

FIGURE = RADICE / "stanza"
LATO = 900  # cm
ZONA = (-280, 280, 90, 330)  # dove camminano le persone: x minima e massima, y minima e massima


@dataclass
class Sagoma(SimObject):
    """Una foto ritagliata, in piedi, alta `altezza` cm e con la base a quota `base`."""
    figura: str = ""
    position: tuple = (0.0, 0.0)
    altezza: float = 170.0
    base: float = 0.0
    dove_drone: object = None  # funzione che dice dov'è il drone, per girarsi verso di lui
    orologio: object = None    # secondi dall'inizio della simulazione

    def __post_init__(self):
        self._foto = cv2.imread(str(FIGURE / f"{self.figura}.png"), cv2.IMREAD_UNCHANGED)
        if self._foto is None:
            raise FileNotFoundError(f"Manca stanza/{self.figura}.png")
        h, w = self._foto.shape[:2]
        self._larga = self.altezza * w / h

    def primitives(self):
        qui = np.array(self.position, float)
        verso = np.array([0.0, -1.0])
        if self.dove_drone:
            spostata = qui + (self.motion.offset(self.orologio()) if self.motion else 0)
            d = np.array(self.dove_drone()[:2]) - spostata
            if np.linalg.norm(d) > 20:
                verso = d / np.linalg.norm(d)
        n = np.array([*verso, 0.0])
        su = np.array([0.0, 0.0, 1.0])
        destra = np.cross(su, n)
        c = np.array([*qui, self.base])
        a, l = self.altezza * su, self._larga / 2 * destra
        return [TexturedQuad(np.array([c - l + a, c + l + a, c + l, c - l]), self._foto, n)]

    def collides(self, p, radius):
        vicino = np.linalg.norm(np.array(p[:2]) - self.position) < radius + self._larga / 2
        if vicino and self.base - radius < p[2] < self.base + self.altezza + radius:
            return f"urto contro: {self.name}"
        return None


def crea_stanza(persone="ferma", seme=0):
    """persone: "ferma" (una, immobile), "linea" (una, avanti e indietro), "libere" (due, dove vogliono)."""
    m = LATO / 2
    angoli = [(-m, -m), (-m, m), (m, m), (m, -m)]
    colori = [(196, 190, 178), (186, 194, 198), (200, 192, 184), (188, 196, 186)]
    pareti = [Wall(name=f"parete {i + 1}", start=angoli[i], end=angoli[(i + 1) % 4], height_cm=270, color=colori[i])
              for i in range(4)]
    cammino, altre = None, []
    if persone == "linea":
        cammino = Motion(direction_deg=90, distance_cm=200, speed_cm_s=25, back_and_forth=True, start_s=20)
    elif persone == "libere":
        cammino = Passeggio((0, 230), ZONA, seme)
        altre = [Sagoma(name="persona 2", figura="persona2", position=(-220, 280), altezza=180,
                        motion=Passeggio((-220, 280), ZONA, seme + 5000))]
    elif persone != "ferma":
        raise ValueError(f"persone = {persone!r}: scegli tra ferma, linea, libere")
    return World(
        name="stanza", start=(0.0, -60.0, 0.0), background=(205, 205, 200),
        floor=Floor(kind="lab_grid", color=(150, 125, 95), tape_color=(130, 105, 78), tape_cm=1, spacing_cm=20,
                    size_cm=(LATO, LATO)),
        objects=[
            *pareti,
            Sagoma(name="persona", figura="persona", position=(0, 230), altezza=175, motion=cammino),
            *altre,
            Box(name="tavolo del telefono", position=(150, -60), size=(50, 50, 60)),
            Sagoma(name="telefono", figura="telefono", position=(150, -60), altezza=35, base=60),
            Box(name="tavolo della bottiglia", position=(-150, -100), size=(50, 50, 60)),
            Sagoma(name="bottiglia", figura="bottiglia", position=(-150, -100), altezza=36, base=60),
        ])


def collega(mondo, sim, disegna=True):
    """Dà vita al mondo: chi si muove sa dov'è il drone, e le immagini vengono dal motore giusto.
    disegna=False: solo la fisica, per i voli in cui le immagini non servono."""
    if hasattr(mondo, "stanza"):
        from . import stanza3d
        stanza3d.collega(mondo, sim, disegna)
        return
    for o in mondo.objects:
        if isinstance(o, Sagoma):
            o.dove_drone = sim.pose
            o.orologio = lambda: sim.clock.now() - sim.drone.t0
            if isinstance(o.motion, Passeggio):  # senza sim.pose(): prenderebbe la chiave del simulatore
                o.motion.dove_drone = lambda: (sim.drone.x, sim.drone.y)
    scatta = sim.capture

    def capture(now=None):
        sim.renderer.invalidate()  # di serie il simulatore calcola le sagome una volta sola
        return scatta(now)

    sim.capture = capture


def area(mondo):
    """Dove può volare il drone in questa stanza, misurato dal decollo."""
    s = getattr(mondo, "stanza", {})
    x, y = mondo.start[:2]
    mx, my = s.get("lato_x", LATO) / 2, s.get("lato_y", LATO) / 2
    mobili = [(o["x"] - o["largo_x"] / 2 - x, o["x"] + o["largo_x"] / 2 - x, o["y"] - o["largo_y"] / 2 - y,
               o["y"] + o["largo_y"] / 2 - y, o["z0"], o["z1"]) for o in s.get("ostacoli", ())]
    mobili += [(o["x"] - o["largo"] / 2 - x, o["x"] + o["largo"] / 2 - x, o["y"] - o["largo"] / 2 - y,
                o["y"] + o["largo"] / 2 - y, o["base"], o["base"] + o["altezza"]) for o in s.get("oggetti", {}).values()]
    return Area(my - y, my + y, mx + x, mx - x, mobili)


def disegna_mappa(vista, sim, lato=170):
    """La stanza dall'alto, nell'angolo dell'immagine. Il drone vero questa mappa non ce l'ha."""
    x0, y0 = vista.shape[1] - lato - 10, 10
    lungo = max(getattr(sim.world, "stanza", {}).get(k, LATO) for k in ("lato_x", "lato_y"))
    punto = lambda x, y: (int(x0 + (x / lungo + 0.5) * lato), int(y0 + (0.5 - y / lungo) * lato))
    cv2.rectangle(vista, (x0, y0), (x0 + lato, y0 + lato), (45, 45, 45), -1)
    cv2.rectangle(vista, (x0, y0), (x0 + lato, y0 + lato), (200, 200, 200), 1)
    t = sim.clock.now() - sim.drone.t0
    for m in getattr(sim.world, "stanza", {}).get("ostacoli", ()):
        cv2.rectangle(vista, punto(m["x"] - m["largo_x"] / 2, m["y"] + m["largo_y"] / 2),
                      punto(m["x"] + m["largo_x"] / 2, m["y"] - m["largo_y"] / 2), (95, 95, 95), -1)
    for o in sim.world.objects:
        if hasattr(o, "altezza"):
            p = punto(*(np.array(o.position) + sim.world.offset(o, t)))
            cv2.circle(vista, p, 4, (60, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(vista, o.name, (p[0] - 22, p[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    x, y, _, yaw = sim.pose()
    a = np.radians(yaw)
    cv2.arrowedLine(vista, punto(x, y), punto(x + 70 * np.sin(a), y + 70 * np.cos(a)), (80, 220, 80), 2, cv2.LINE_AA, tipLength=0.4)

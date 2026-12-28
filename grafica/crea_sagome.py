"""Ritaglia dalle stanze 3D le sagome piatte della stanza "semplice" (cartella stanza).

  python grafica/crea_sagome.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

RADICE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RADICE))
from tello_ia import stanza3d
from volo_accelerato import Volo

# sagoma: (nome del modello, posizione del drone x, y, z e direzione)
VISTE = {"persona": ("camicia_rosa", (0, -165, 122, 0)), "persona2": ("felpa_scura", (0, -165, 122, 0)),
         "telefono": ("telefono", (72, -95, 87, 75)), "bottiglia": ("bottiglia", (-65, -80, 92, 273))}


def main():
    v = Volo(1, persone="libere", stanza3d="soggiorno")
    camera = v.sim.camera
    v.chiudi()
    from tello_ia.grafica3d import Grafica3D
    for sagoma, (nome, dove) in VISTE.items():
        persona = nome in stanza3d.persone_pronte()
        g = Grafica3D("soggiorno", [nome] if persona else [], camera)
        g.dove = lambda t: [(nome, 0, 140, 180, 0, 0)] if persona else []
        foto = np.mean([g.render(*dove) for _ in range(12)], axis=0)  # la media toglie la grana
        g.riquadri(*dove)
        m = (g.maschera == g.nomi.index(nome) + 1).astype(np.uint8)
        g.chiudi()
        ys, xs = np.nonzero(m)
        taglio = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        trasparenza = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3))) * 255.0, (3, 3), 0)
        cv2.imwrite(str(RADICE / "stanza" / f"{sagoma}.png"), np.dstack([foto, trasparenza])[taglio].round().astype(np.uint8))
        print(sagoma, m[taglio].shape)


if __name__ == "__main__":
    main()

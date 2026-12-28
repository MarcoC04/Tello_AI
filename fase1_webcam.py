"""Fase 1: rileva le persone dalla webcam e mostra FPS e tempi.

Esempi:
  python fase1_webcam.py
  python fase1_webcam.py --motore directml --risoluzione 416

Tasti (con la finestra in primo piano): M cambia motore, R cambia risoluzione, Q esce.
"""
import argparse
import time
from collections import deque

from tello_ia.camera import Webcam  # prima di cv2: imposta un'opzione della webcam
from tello_ia.grafica import scrivi
from tello_ia.rilevatore import DIMENSIONI, MOTORI, Rilevatore

import cv2

FINESTRA = "Fase 1 - persone"
VERDE = (80, 220, 80)


def successivo(elenco, attuale):
    elenco = list(elenco)
    return elenco[(elenco.index(attuale) + 1) % len(elenco)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--motore", choices=MOTORI, default="openvino")
    p.add_argument("--risoluzione", type=int, choices=DIMENSIONI, default=640)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--secondi", type=float, default=0, help="esce da solo dopo N secondi (per i test)")
    a = p.parse_args()

    rilevatore = Rilevatore(a.motore, a.risoluzione)
    inizio, numero, visti, saltati = time.perf_counter(), 0, 0, 0
    fine_giri, tempi, eta = deque(maxlen=30), deque(maxlen=30), deque(maxlen=30)
    persone_max = 0

    with Webcam(a.camera) as webcam:
        while True:
            arrivo = webcam.ultimo(dopo=numero)
            if arrivo is None:
                print("La webcam non manda più immagini.")
                break
            foto, nuovo, istante = arrivo
            saltati += nuovo - numero - 1 if numero else 0
            numero = nuovo

            persone, t = rilevatore.rileva(foto)
            ora = time.perf_counter()
            fine_giri.append(ora)
            tempi.append(t.totale)
            eta.append((ora - istante) * 1000)
            visti += 1
            persone_max = max(persone_max, len(persone))

            fps = (len(fine_giri) - 1) / (fine_giri[-1] - fine_giri[0]) if len(fine_giri) > 1 else 0
            media = sum(tempi) / len(tempi)
            vista = foto.copy()
            for o in persone:
                cv2.rectangle(vista, (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2)), VERDE, 2)
                cv2.putText(vista, f"persona {o.sicurezza:.0%}", (int(o.x1) + 4, int(o.y1) + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, VERDE, 2, cv2.LINE_AA)
            scrivi(vista, f"{MOTORI[rilevatore.motore]}  {rilevatore.risoluzione}", 0)
            scrivi(vista, f"FPS {fps:.0f}   elaborazione {media:.1f} ms", 1)
            scrivi(vista, f"persone: {len(persone)}", 2)
            scrivi(vista, "M motore   R risoluzione   Q esci", 3)
            cv2.imshow(FINESTRA, vista)

            tasto = cv2.waitKey(1) & 0xFF
            chiusa = cv2.getWindowProperty(FINESTRA, cv2.WND_PROP_VISIBLE) < 1
            if tasto in (ord("q"), 27) or chiusa or (a.secondi and ora - inizio > a.secondi):
                print(f"{visti} fotogrammi elaborati, {saltati} saltati, {fps:.1f} FPS, "
                      f"elaborazione {media:.1f} ms, ritardo dall'arrivo {sum(eta)/len(eta):.1f} ms, "
                      f"persone viste al massimo: {persone_max}")
                break
            if tasto in (ord("m"), ord("r")):
                motore, ris = rilevatore.motore, rilevatore.risoluzione
                if tasto == ord("m"):
                    motore = successivo(MOTORI, motore)
                else:
                    ris = successivo(DIMENSIONI, ris)
                rilevatore = Rilevatore(motore, ris)
                fine_giri.clear(); tempi.clear(); eta.clear()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

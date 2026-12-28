"""Fase 2: segue UNA persona e calcola i comandi, che vengono solo stampati.

  python fase2_inseguimento.py

Clic su una persona (o S = la più centrale) per sceglierla. SPAZIO = stop.
P passa da controllo P a PID. Q esce.
"""
import argparse
import time
from collections import deque

import impostazioni as imp
from tello_ia.camera import Webcam  # prima di cv2: imposta un'opzione della webcam
from tello_ia.controllo import ALTEZZA_IDEALE, Inseguitore
from tello_ia.drone import FERMO, DroneFinto, descrivi
from tello_ia.grafica import scrivi
from tello_ia.rilevatore import Rilevatore
from tello_ia.tracciatore import SOGLIA_YOLO, Bersaglio, Tracciatore

import cv2

FINESTRA = "Fase 2 - inseguimento"
VERDE, GRIGIO, ROSSO, BIANCO = (80, 220, 80), (170, 170, 170), (60, 60, 240), (255, 255, 255)


def disegna(foto, persone, scelto, comando, stato, info):
    vista = foto.copy()
    h, w = vista.shape[:2]
    for p in persone:
        colore = VERDE if p.numero == scelto else GRIGIO
        a, b = (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2))
        cv2.rectangle(vista, a, b, colore, 3 if p.numero == scelto else 1)
        cv2.putText(vista, f"n. {p.numero}", (a[0] + 5, max(a[1] + 25, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colore, 2, cv2.LINE_AA)
    centro = (w // 2, int(h * ALTEZZA_IDEALE))
    cv2.drawMarker(vista, centro, BIANCO, cv2.MARKER_CROSS, 24, 1)
    if comando.rotazione or comando.salita:
        punta = (centro[0] + comando.rotazione * 5, centro[1] - comando.salita * 5)
        cv2.arrowedLine(vista, centro, punta, VERDE, 3, tipLength=0.25)
    scrivi(vista, info, 0)
    scrivi(vista, stato, 1, VERDE if comando != FERMO else BIANCO)
    scrivi(vista, descrivi(comando), 2, ROSSO if comando == FERMO else VERDE)
    scrivi(vista, "clic/S scegli   SPAZIO stop   P cambia P/PID   Q esci", (h - 45) // 28)
    return vista


def al_centro(persone, w):
    return min(persone, key=lambda p: abs((p.x1 + p.x2) / 2 - w / 2), default=None)


def sotto_il_clic(persone, punto):
    dentro = [p for p in persone if p.x1 <= punto[0] <= p.x2 and p.y1 <= punto[1] <= p.y2]
    # Se i riquadri si sovrappongono, vince il più piccolo.
    return min(dentro, key=lambda p: (p.x2 - p.x1) * (p.y2 - p.y1), default=None)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--secondi", type=float, default=0, help="esce da solo dopo N secondi (per i test)")
    a = a.parse_args()

    rilevatore = Rilevatore(imp.MOTORE, imp.RISOLUZIONE, soglia=SOGLIA_YOLO)
    tracciatore = Tracciatore(memoria_fotogrammi=int(imp.SECONDI_MEMORIA * 30))
    bersaglio, inseguitore = Bersaglio(imp.SECONDI_MEMORIA), Inseguitore("P")
    drone = DroneFinto()  # sempre finto: qui non ci sono i tasti di emergenza

    clic = []
    cv2.namedWindow(FINESTRA)
    cv2.setMouseCallback(FINESTRA, lambda e, x, y, *_: clic.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    numero, inizio, prima = 0, time.perf_counter(), None
    giri, ritardi = deque(maxlen=30), deque(maxlen=300)
    try:
        with Webcam(a.camera) as webcam:
            while True:
                # Alla partenza la webcam può metterci qualche secondo.
                attesa = imp.SECONDI_SENZA_IMMAGINI if numero else 8
                arrivo = webcam.ultimo(dopo=numero, attesa=attesa)
                if arrivo is None:
                    drone.ferma()
                    inseguitore.azzera()
                    if not webcam.attiva or not numero:
                        print("La webcam non manda immagini: esco.")
                        break
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue
                foto, numero, istante = arrivo
                dimensioni = foto.shape[1], foto.shape[0]
                dt = istante - prima if prima else 1 / 30  # tempo tra le immagini, non tra i calcoli
                prima = istante

                oggetti, _ = rilevatore.rileva(foto)
                persone = tracciatore.aggiorna(oggetti)
                ora = time.perf_counter()
                visto = bersaglio.trova(persone, ora)
                comando = drone.comanda(inseguitore.calcola(visto, dimensioni, dt))
                ritardi.append((time.perf_counter() - istante) * 1000)

                giri.append(ora)
                fps = (len(giri) - 1) / (giri[-1] - giri[0]) if len(giri) > 1 else 0
                if visto:
                    stato = f"seguo la n. {bersaglio.numero}"
                elif bersaglio.numero is not None:
                    stato = f"n. {bersaglio.numero} SPARITA: comandi a zero"
                else:
                    stato = "nessun bersaglio: scegli una persona"
                info = f"{inseguitore.modo}   FPS {fps:.0f}   immagine -> comando {sum(ritardi)/len(ritardi):.0f} ms"
                cv2.imshow(FINESTRA, disegna(foto, persone, bersaglio.numero, comando, stato, info))

                tasto = cv2.waitKey(1) & 0xFF
                scelta = None
                if clic:
                    scelta = sotto_il_clic(persone, clic[-1])
                    clic.clear()
                if tasto == ord("s"):
                    scelta = al_centro(persone, dimensioni[0])
                if scelta:
                    bersaglio.scegli(scelta, ora)
                    inseguitore.nuovo_bersaglio(scelta, dimensioni)
                    print(f"--- scelta la persona n. {scelta.numero}")
                if tasto == ord(" "):
                    bersaglio.lascia()
                    drone.ferma()
                    inseguitore.azzera()
                    print("--- STOP")
                if tasto == ord("p"):
                    inseguitore.imposta("PID" if inseguitore.modo == "P" else "P")
                    print("--- controllo", inseguitore.modo)
                chiusa = cv2.getWindowProperty(FINESTRA, cv2.WND_PROP_VISIBLE) < 1
                if tasto in (ord("q"), 27) or chiusa or (a.secondi and ora - inizio > a.secondi):
                    break
    finally:  # anche in caso di errore, l'ultimo comando è sempre "fermo"
        drone.chiudi()
        cv2.destroyAllWindows()
    if ritardi:
        r = sorted(ritardi)
        print(f"Dall'arrivo dell'immagine al comando: mediana {r[len(r)//2]:.1f} ms, "
              f"5% più lento {r[int(len(r)*.95)]:.1f} ms, {fps:.0f} FPS")


if __name__ == "__main__":
    main()

"""Fasi 3, 4 e 5: comanda il drone in italiano, scrivendo o parlando.

Quale drone (finto, simulatore o Tello vero) si sceglie con DRONE in impostazioni.py.

  python fase3_assistente.py            comandi scritti nel terminale
  python fase3_assistente.py --voce     anche a voce, tenendo premuto CTRL destro (si cambia in impostazioni.py)

ESC = STOP immediato   F9 = atterra   F12 (tenuto 1 secondo) = spegne i motori
Questi tasti funzionano qualunque finestra sia in primo piano. Q nella finestra = esci.
"""
import argparse
import threading
import time
from collections import deque

import impostazioni as imp
from tello_ia import camera  # noqa: F401  prima di cv2: imposta un'opzione della webcam
from tello_ia.assistente import Assistente, Stampante
from tello_ia.azioni import NOMI, Esecutore
from tello_ia.cervello import Cervello, ErroreLLM
from tello_ia.drone import crea_drone
from tello_ia.emergenza import TASTI_PARLA, Emergenza, premuto
from tello_ia.grafica import scrivi
from tello_ia.occhi import crea_occhi

import cv2

FINESTRA = f"Assistente - drone: {imp.DRONE}"
VERDE, GRIGIO, ROSSO, GIALLO = (80, 220, 80), (170, 170, 170), (60, 60, 240), (60, 220, 255)


def leggi_terminale(assistente):
    while True:
        try:
            assistente.frase(input())
        except EOFError:
            return


def avvia_voce(assistente, stampa):
    from tello_ia.voce import Microfono, Trascrittore

    tasto = TASTI_PARLA[imp.TASTO_PARLA]
    trascrittore = Trascrittore()

    def pronto(audio):
        testo, secondi = trascrittore.trascrivi(audio)
        stampa(f'Ho sentito: "{testo}"' if testo else "Non ho capito.")
        assistente.frase(testo, secondi)

    return Microfono(lambda: premuto(tasto), pronto, stampa)


def disegna(foto, occhi, drone, assistente, fps, microfono):
    vista = foto.copy()
    for o in occhi.oggetti:
        cv2.rectangle(vista, (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2)), GRIGIO, 1)
        cv2.putText(vista, f"{NOMI[o.classe]} {o.sicurezza:.0%}", (int(o.x1) + 4, int(o.y2) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GIALLO, 2, cv2.LINE_AA)
    for p in occhi.tracciati:
        if p.numero == occhi.numero_seguito:
            cv2.rectangle(vista, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), VERDE, 3)
    if occhi.previsto is not None:  # dove la rete prevede che sarà la persona
        x = int(max(0, min(1, occhi.previsto)) * vista.shape[1])
        cv2.arrowedLine(vista, (x, vista.shape[0] - 110), (x, vista.shape[0] - 70), GIALLO, 3, cv2.LINE_AA, tipLength=0.4)
    if drone.decora:
        drone.decora(vista)
    volo = f"IN VOLO, quota {drone.quota:.0f} cm" if drone.in_volo else "a terra"
    if drone.batteria is not None:
        volo += f"   batteria {drone.batteria}%"
    scrivi(vista, f"FPS {fps:.0f}   {volo}", 0)
    stato = f"seguo la n. {occhi.numero_seguito}" if occhi.numero_seguito else assistente.stato
    stato = occhi.ricerca or stato
    giro = occhi.giro
    if giro:
        stato = f"giro intorno: {giro.fatti:.0f} gradi su {giro.gradi:.0f}" + (" (a memoria)" if occhi.ricerca else "")
    scrivi(vista, stato, 1, GIALLO if occhi.ricerca else VERDE)
    if microfono and microfono.acceso:
        scrivi(vista, "MICROFONO ACCESO", 2, ROSSO)
    scrivi(vista, "ESC stop   F9 atterra   F12 (1 s) motori   Q esci", (foto.shape[0] - 45) // 28)
    return vista


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--voce", action="store_true")
    a.add_argument("--camera", type=int, default=0)
    a = a.parse_args()

    stampa = Stampante()
    drone = crea_drone(stampa)
    emergenza = Emergenza(drone, stampa)
    occhi = crea_occhi(drone, stampa)
    cervello = Cervello()
    assistente = Assistente(drone, occhi, cervello, Esecutore(drone, occhi, stampa), stampa)
    microfono = None
    try:
        stampa("Carico l'LLM in memoria (la prima volta è lento)...")
        try:
            cervello.interpreta("ciao", attesa=180)
        except ErroreLLM as e:
            stampa(e)
        if a.voce:
            stampa("Carico il modello vocale...")
            microfono = avvia_voce(assistente, stampa)
        with drone.video(a.camera) as webcam:
            stampa("\nPRONTO. Scrivi un comando e premi Invio" + (f", o tieni premuto {imp.TASTO_PARLA.upper()} e parla." if a.voce else "."))
            threading.Thread(target=leggi_terminale, args=(assistente,), daemon=True).start()
            numero, giri = 0, deque(maxlen=30)
            while True:
                arrivo = webcam.ultimo(numero, imp.SECONDI_SENZA_IMMAGINI if numero else 8)
                if arrivo is None:
                    occhi.cieco()
                    if not webcam.attiva or not numero:
                        stampa("Non arrivano immagini: esco.")
                        break
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                foto, numero, istante = arrivo
                occhi.guarda(foto, istante)
                giri.append(time.perf_counter())
                fps = (len(giri) - 1) / (giri[-1] - giri[0]) if len(giri) > 1 else 0
                cv2.imshow(FINESTRA, disegna(foto, occhi, drone, assistente, fps, microfono))
                if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty(FINESTRA, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        drone.chiudi()
        emergenza.chiudi()
        cv2.destroyAllWindows()
        stampa.svuota()


if __name__ == "__main__":
    main()

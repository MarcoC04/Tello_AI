"""Fase 1: misura la velocità di ogni motore a 640 e 416, sulla stessa immagine.

Le prove si fanno una alla volta (insieme si ruberebbero la CPU) e in due giri
alternati, così il riscaldamento del portatile non penalizza sempre gli stessi.
"""
import csv
import statistics as st
import sys
import time

import cv2

from tello_ia import ambiente
from tello_ia.rilevatore import DIMENSIONI, MOTORI, Rilevatore

SECONDI, GIRI = 3, 2


def immagine_di_prova():
    if len(sys.argv) > 1:
        foto = cv2.imread(sys.argv[1])
        if foto is None:
            sys.exit(f"Non riesco a leggere {sys.argv[1]}")
        return foto
    # Foto di esempio compresa in Ultralytics: un autobus e alcune persone.
    from ultralytics.utils import ASSETS

    return cv2.imread(str(ASSETS / "bus.jpg"))


def main():
    foto = immagine_di_prova()
    combinazioni = [(m, r) for r in DIMENSIONI for m in MOTORI]
    misure, trovate = {c: [] for c in combinazioni}, {}
    for giro in range(GIRI):
        for c in combinazioni if giro % 2 == 0 else reversed(combinazioni):
            rilevatore = Rilevatore(*c)
            fine = time.perf_counter() + SECONDI
            while time.perf_counter() < fine:
                persone, t = rilevatore.rileva(foto)
                misure[c].append(t)
            trovate[c] = [round(o.sicurezza, 2) for o in persone]
            print(".", end="", flush=True)

    print(f"\n\n{'Motore':<33}{'Ris.':>5}{'Mediana':>10}{'Lento 5%':>10}{'di cui rete':>13}{'FPS max':>9}  Persone")
    righe = []
    for c in combinazioni:
        tot = sorted(t.totale for t in misure[c])
        mediana, p95 = st.median(tot), tot[int(len(tot) * 0.95)]
        rete = st.median(t.rete for t in misure[c])
        righe.append([c[0], c[1], round(mediana, 2), round(p95, 2), round(rete, 2), round(1000 / mediana, 1),
                      len(trovate[c]), len(tot)])
        print(f"{MOTORI[c[0]]:<33}{c[1]:>5}{mediana:>7.1f} ms{p95:>7.1f} ms{rete:>10.1f} ms{1000/mediana:>9.0f}"
              f"  {len(trovate[c])} {trovate[c]}")
    uscita = ambiente.RADICE / "risultati_fase1.csv"
    with open(uscita, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("motore risoluzione mediana_ms p95_ms rete_ms fps_max persone campioni".split())
        w.writerows(righe)
    print("\nSalvato in", uscita.name)


if __name__ == "__main__":
    main()

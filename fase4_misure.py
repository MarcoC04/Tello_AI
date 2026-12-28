"""Fase 4: FPS e latenze con tutto acceso insieme, volando davvero nel simulatore.

  python fase4_misure.py simulatore
  python fase4_misure.py tello         come col Tello vero: djitellopy e video H.264 a 30 FPS

La seconda è quella che conta: nella prima il PC deve anche disegnare la stanza virtuale.

Ogni prova dura circa un minuto. Chiudi gli altri programmi.
"""
import csv
import statistics as st
import subprocess
import sys
import threading
import time

import psutil

import impostazioni as imp
from tello_ia.ambiente import RADICE
from tello_ia.azioni import classe_di
from tello_ia.cervello import Cervello
from tello_ia.drone_sdk import crea_simulatore, crea_tello
from tello_ia.emergenza import ESC, Emergenza
from tello_ia.occhi import crea_occhi

FRASI = ["decolla", "vai avanti di un metro", "cerca il telefono e seguilo", "gira a destra di 90 gradi"]


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "simulatore"
    server = None
    if modo == "tello":
        server = subprocess.Popen([sys.executable, "tello_di_rete.py", "0", "registrato"], cwd=RADICE, stdout=subprocess.PIPE, text=True)
        server.stdout.readline()
    zitto, tasti = lambda *_: None, set()
    drone = crea_tello(zitto, "127.0.0.2") if server else crea_simulatore(zitto)
    emergenza = Emergenza(drone, zitto, premuto=lambda t: t in tasti)
    cervello, occhi = Cervello(), crea_occhi(drone, zitto)
    cervello.interpreta("ciao", attesa=180)
    dati, fase, attivo = {}, ["avvio"], [True]

    def guarda():
        with drone.video() as video:
            n = 0
            while attivo[0]:
                arrivo = video.ultimo(n)
                if arrivo is None:
                    continue
                foto, nuovo, istante = arrivo
                occhi.guarda(foto, istante)
                ora = time.perf_counter()
                dati.setdefault(fase[0], []).append((ora, (ora - istante) * 1000, nuovo - n))
                n = nuovo

    t = threading.Thread(target=guarda)
    t.start()
    righe, llm = [], []

    def prova(nome, durante):
        fase[0] = nome
        psutil.cpu_percent()
        durante()
        cpu, fase[0] = psutil.cpu_percent(), "pausa"
        d = dati[nome]
        ms = sorted(x[1] for x in d)
        fps = (len(d) - 1) / (d[-1][0] - d[0][0])
        riga = [modo, nome, round(fps, 1), round(st.median(ms)), round(ms[int(len(ms) * .95)]), round(cpu)]
        righe.append(riga)
        print(f"{nome:<34}{riga[2]:>6} FPS   mediana {riga[3]:>3} ms   5% peggiore {riga[4]:>3} ms   CPU {riga[5]}%", flush=True)

    def pensa():
        for f in FRASI:
            llm.append(cervello.interpreta(f)[2]["secondi"])

    try:
        while "avvio" not in dati or len(dati["avvio"]) < 10:
            time.sleep(0.1)
        if not drone.decolla():
            sys.exit("decollo non riuscito")
        occhi.inizia_a_seguire(drone.permesso)
        prova("segue la persona", lambda: time.sleep(10))
        prova("segue la persona + LLM", pensa)
        occhi.smetti()
        occhi.concentrati(classe_di("telefono"))
        time.sleep(0.5)
        prova("cerca un oggetto", lambda: drone.mantieni((15, 0, 0, 0), 8))
        prova("cerca un oggetto + LLM", pensa)

        stop = []
        for _ in range(5):  # dal tasto premuto al comando "fermo" spedito
            drone.comanda((20, 0, 0, 0))
            time.sleep(0.05)
            t0 = time.perf_counter()
            tasti.add(ESC)
            while drone._comando.rotazione and time.perf_counter() - t0 < 1:
                time.sleep(0.0005)
            stop.append((time.perf_counter() - t0) * 1000)
            tasti.clear()
            time.sleep(0.05)
        print(f"LLM durante il volo: mediana {st.median(llm):.1f} s, più lento {max(llm):.1f} s")
        print(f"Dal tasto ESC allo stop: massimo {max(stop):.0f} ms")
        batteria = psutil.sensors_battery()
        print(f"RAM libera {psutil.virtual_memory().available / 2**30:.1f} GB   "
              f"portatile {'a corrente' if batteria is None or batteria.power_plugged else 'a batteria'}")
        righe.append([modo, "LLM (secondi)", "", round(st.median(llm), 1), round(max(llm), 1), ""])
        righe.append([modo, "ESC (ms)", "", round(st.median(stop)), round(max(stop)), ""])
        with open(RADICE / f"risultati_fase4_{modo}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["modo", "prova", "fps", "mediana_ms", "peggiore5_ms", "cpu_percento"], *righe])
    finally:
        attivo[0] = False
        t.join()
        drone.chiudi()
        emergenza.chiudi()
        if server:
            server.kill()


if __name__ == "__main__":
    main()

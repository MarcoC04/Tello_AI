"""Un Tello finto che parla via rete come quello vero, ma solo dentro questo PC.

Serve a provare la strada del Tello vero (djitellopy, messaggi UDP, video H.264) prima di
avere il drone. Dietro c'è il simulatore. Sta su 127.0.0.2: un indirizzo interno, da fuori
non è raggiungibile. Lo avviano test_fase4.py e fase4_misure.py.

  python tello_di_rete.py [percentuale di pacchetti persi] [registrato]

Con "registrato" il video è un filmato di 2 secondi preparato prima e ripetuto a 30 FPS:
così il PC non spreca forze per disegnare la stanza e si misura solo ciò che servirà col
drone vero. Le immagini però non cambiano quando il drone si muove.
"""
import math
import random
import socket
import sys
import threading
import time
from fractions import Fraction

import av

from tello_ia import stanza
from tellosim import Tello

IO, PC = "127.0.0.2", "127.0.0.1"


def codificatore():
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = 960, 720, "yuv420p"
    codec.time_base, codec.framerate = Fraction(1, 30), Fraction(30)
    codec.bit_rate, codec.gop_size = 4_000_000, 30
    codec.options = {"preset": "ultrafast", "tune": "zerolatency"}
    return lambda foto: [bytes(p) for p in codec.encode(av.VideoFrame.from_ndarray(foto, "rgb24"))]


RETE = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def spedisci(pacchetti):
    for dati in pacchetti:
        for i in range(0, len(dati), 1460):  # come il Tello: pezzi da 1460 byte
            RETE.sendto(dati[i:i + 1460], (PC, 11111))


def registra(sim):
    """60 immagini della persona, vista da un drone che ondeggia un poco."""
    codifica = codificatore()
    foto = (sim.renderer.render(8 * math.sin(i / 9.5), -120, 140, 2 * math.sin(i / 9.5), t=0.0)[..., ::-1].copy()
            for i in range(60))
    return [codifica(f) for f in foto]


def trasmetti(filmato, acceso):
    i, prossimo = 0, time.perf_counter()
    while True:
        if acceso.is_set():
            spedisci(filmato[i % len(filmato)])
            i += 1
        prossimo += 1 / 30
        time.sleep(max(0, prossimo - time.perf_counter()))


def video(tello, acceso):
    codifica, prima = codificatore(), None
    lettore = tello.get_frame_read()
    while True:
        foto = lettore.frame
        if not acceso.is_set() or foto is prima:
            time.sleep(0.002)
            continue
        prima = foto
        spedisci(codifica(foto))


def main():
    persi = float(sys.argv[1]) / 100 if len(sys.argv) > 1 else 0
    mondo = stanza.crea_stanza()
    tello = Tello(world=mondo, seed=1)
    stanza.collega(mondo, tello.sim)
    acceso = threading.Event()
    if "registrato" in sys.argv:
        lavoro = trasmetti, (registra(tello.sim), acceso)
    else:
        tello.streamon()
        lavoro = video, (tello, acceso)
    threading.Thread(target=lavoro[0], args=lavoro[1], daemon=True).start()

    comandi = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    comandi.bind((IO, 8889))
    comandi.settimeout(0.02)
    print("PRONTO", flush=True)
    chi, ultimo = None, 0.0
    drone = tello.sim.drone
    while True:
        try:
            dati, chi = comandi.recvfrom(1024)
            testo = dati.decode()
            if random.random() >= persi:
                if testo.startswith("rc "):
                    drone.set_rc([int(n) for n in testo.split()[1:]])
                elif testo in ("streamon", "streamoff"):
                    (acceso.set if testo == "streamon" else acceso.clear)()
                    comandi.sendto(b"ok", chi)
                elif (risposta := drone.command(testo)) is not None:
                    comandi.sendto(risposta.encode(), chi)
        except (TimeoutError, ConnectionResetError):
            pass
        while drone.responses:  # le risposte che arrivano dopo, come quella del decollo
            comandi.sendto(drone.responses.pop(0).encode(), chi)
        if chi and time.perf_counter() - ultimo > 0.1 and drone.state:
            ultimo = time.perf_counter()
            stato = ";".join(f"{k}:{v}" for k, v in drone.state.items()) + ";\r\n"
            try:
                comandi.sendto(stato.encode(), (PC, 8890))
            except ConnectionResetError:
                pass


if __name__ == "__main__":
    main()

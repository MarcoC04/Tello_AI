"""Tasti di emergenza che funzionano SEMPRE, qualunque finestra sia in primo piano.

Un thread dedicato chiede a Windows 100 volte al secondo se il tasto è premuto.
Non dipende da LLM, YOLO, webcam o voce: anche se si bloccano, lui continua.
"""
import ctypes
import threading
import time

ESC, F9, F12 = 0x1B, 0x78, 0x7B
# Tasti possibili per parlare: nessuno scrive caratteri né coincide con l'emergenza.
TASTI_PARLA = {"ctrl destro": 0xA3, "maiusc destro": 0xA1, "f8": 0x77, "f10": 0x79}
SECONDI_MOTORI = 1.0  # F12 va tenuto premuto, per non far cadere il drone per sbaglio


def premuto(tasto):
    return bool(ctypes.windll.user32.GetAsyncKeyState(tasto) & 0x8000)


class Emergenza:
    def __init__(self, drone, avvisa=print, premuto=premuto):
        self._drone, self._avvisa, self._premuto = drone, avvisa, premuto
        self._attivo = True
        self._thread = threading.Thread(target=self._sorveglia, daemon=True)
        self._thread.start()

    def _sorveglia(self):
        prima = {ESC: False, F9: False}
        f12_da, f12_fatto = None, False
        while self._attivo:
            for tasto, azione, testo in ((ESC, self._drone.blocca, "ESC: STOP, fermo sul posto"),
                                         (F9, self._drone.atterra_subito, "F9: ATTERRAGGIO immediato")):
                giu = self._premuto(tasto)
                if giu and not prima[tasto]:
                    azione()  # prima si agisce, poi si scrive
                    self._avvisa(f"!!! {testo}")
                prima[tasto] = giu
            if self._premuto(F12):
                f12_da = f12_da or time.perf_counter()
                if not f12_fatto and time.perf_counter() - f12_da >= SECONDI_MOTORI:
                    self._drone.spegni_motori()
                    self._avvisa("!!! F12: MOTORI SPENTI")
                    f12_fatto = True
            else:
                f12_da, f12_fatto = None, False
            self._drone.sorveglia()
            time.sleep(0.01)

    def chiudi(self):
        self._attivo = False
        self._thread.join(timeout=1)

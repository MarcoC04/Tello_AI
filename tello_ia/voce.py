"""Dalla voce al testo con faster-whisper, tutto sul PC.

Il microfono è acceso SOLO mentre tieni premuto il tasto scelto in impostazioni.py. L'audio resta in memoria
e viene buttato subito dopo: non viene mai salvato.
"""
import threading
import time

import numpy as np

import impostazioni as imp

from . import ambiente

FREQUENZA = 16000  # campioni al secondo: quello che Whisper si aspetta
MIN_SECONDI, MAX_SECONDI = 0.4, 10


def cartella_modello():
    return ambiente.MODELLI / f"whisper-{imp.MODELLO_VOCE}"


class Trascrittore:
    def __init__(self, thread=4):
        if not (cartella_modello() / "model.bin").exists():
            raise FileNotFoundError("Manca il modello vocale. Esegui prima prepara_voce.py")
        from faster_whisper import WhisperModel

        # int8 = numeri più piccoli: più veloce e con meno RAM.
        self._modello = WhisperModel(str(cartella_modello()), device="cpu", compute_type="int8",
                                     cpu_threads=thread, local_files_only=True)
        self.trascrivi(np.zeros(FREQUENZA, np.float32))  # riscaldamento

    def trascrivi(self, audio):
        """Restituisce (testo, secondi impiegati). Testo vuoto se non sembra voce."""
        t0 = time.perf_counter()
        pezzi, _ = self._modello.transcribe(
            audio, language="it", beam_size=1, condition_on_previous_text=False,
            vad_filter=True,  # scarta i silenzi, dove Whisper tende a inventare frasi
            initial_prompt="Comandi per un drone: decolla, atterra, ruota a destra di 90 gradi, "
                           "vai avanti di 50 centimetri, sali, scendi, cerca la bottiglia, seguimi, fermati.",
        )
        testo = " ".join(p.text.strip() for p in pezzi if p.no_speech_prob < 0.6 and p.avg_logprob > -1.0)
        return testo.strip(), time.perf_counter() - t0


class Microfono:
    """Registra finché il tasto è premuto, poi consegna l'audio a `quando_pronto`."""

    def __init__(self, premuto, quando_pronto, avvisa=print):
        self._premuto, self._consegna, self._avvisa = premuto, quando_pronto, avvisa
        self.acceso = False
        threading.Thread(target=self._ciclo, daemon=True).start()

    def _ciclo(self):
        while True:
            if self._premuto():
                try:
                    audio = self._registra()
                    if len(audio) >= MIN_SECONDI * FREQUENZA:
                        self._consegna(audio)
                    else:
                        self._avvisa(f"(troppo corto: tieni premuto {imp.TASTO_PARLA.upper()} mentre parli)")
                except Exception as e:  # microfono occupato o vietato: il resto continua
                    self._avvisa(f"Problema con il microfono: {e}")
                while self._premuto():
                    time.sleep(0.02)
            time.sleep(0.02)

    def _registra(self):
        import sounddevice as sd

        pezzi = []
        try:
            with sd.InputStream(samplerate=FREQUENZA, channels=1, dtype="float32",
                                callback=lambda dati, *_: pezzi.append(dati[:, 0].copy())):
                self.acceso = True
                self._avvisa("(parla...)")
                fine = time.perf_counter() + MAX_SECONDI
                while self._premuto() and time.perf_counter() < fine:
                    time.sleep(0.01)
        finally:
            self.acceso = False
        return np.concatenate(pezzi) if pezzi else np.zeros(0, np.float32)

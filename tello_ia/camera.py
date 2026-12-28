"""Lettura della webcam che conserva SOLO l'ultimo fotogramma.

Perché un thread separato? La webcam produce immagini a ritmo fisso. Se YOLO è
più lento, le immagini si accumulano in coda e si finisce per reagire al
passato. Qui un thread legge di continuo e sovrascrive: chi elabora trova
sempre l'immagine più recente.
"""
import os
import threading
import time

# Va impostato prima di importare OpenCV: evita che la webcam impieghi molto ad aprirsi.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2


def ritaglia_4_3(foto):
    """Tiene la parte centrale in formato 4:3, come le immagini del Tello (960x720)."""
    h, w = foto.shape[:2]
    nuova = h * 4 // 3
    if w <= nuova:
        return foto
    x = (w - nuova) // 2
    return foto[:, x:x + nuova]


class Sorgente:
    """La parte comune a ogni telecamera: un thread che conserva l'ultima immagine."""

    def __init__(self):
        self._novita = threading.Condition()
        self._foto = None
        self._numero = 0       # quanti fotogrammi sono arrivati finora
        self._istante = 0.0    # quando è arrivato l'ultimo
        self._attiva = True
        self._thread = threading.Thread(target=self._leggi, daemon=True)
        self._thread.start()

    def _prossima(self):
        """Aspetta e restituisce un'immagine nuova, oppure None se per ora non c'è."""
        raise NotImplementedError

    def _leggi(self):
        ultima = time.perf_counter()
        while self._attiva:
            foto = self._prossima()
            if foto is None:
                if time.perf_counter() - ultima > self.pazienza:
                    break
                continue
            ultima = time.perf_counter()
            with self._novita:
                self._foto, self._istante = foto, ultima
                self._numero += 1
                self._novita.notify_all()
        with self._novita:
            self._attiva = False
            self._novita.notify_all()

    pazienza = 3.0  # secondi senza immagini prima di rinunciare

    def ultimo(self, dopo=0, attesa=5.0):
        """Aspetta un fotogramma più nuovo del numero `dopo`.

        Restituisce (foto, numero, istante), oppure None se non arriva niente.
        """
        with self._novita:
            arrivato = self._novita.wait_for(
                lambda: self._numero > dopo or not self._attiva, timeout=attesa
            )
            if not arrivato or self._numero <= dopo:
                return None
            return self._foto, self._numero, self._istante

    @property
    def attiva(self):
        return self._attiva

    def chiudi(self):
        self._attiva = False
        self._thread.join(timeout=2)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.chiudi()


class Webcam(Sorgente):
    def __init__(self, indice=0, larghezza=1280, altezza=720):
        # MSMF = Media Foundation. Su questo portatile dà 30 FPS a 720p;
        # con l'alternativa DirectShow (CAP_DSHOW) erano solo 10-17.
        self._cap = cv2.VideoCapture(indice, cv2.CAP_MSMF)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Non riesco ad aprire la webcam {indice}. È usata da un altro programma? "
                "Controlla anche Impostazioni > Privacy > Fotocamera."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, larghezza)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altezza)
        super().__init__()

    def _prossima(self):
        ok, foto = self._cap.read()
        if not ok:
            time.sleep(0.01)
            return None
        return ritaglia_4_3(foto)

    def chiudi(self):
        super().chiudi()
        self._cap.release()


class VideoTello(Sorgente):
    """Il video del Tello, vero o simulato: hanno la stessa interfaccia."""
    pazienza = float("inf")  # il drone è in aria: se il video manca si aspetta, non si esce

    def __init__(self, tello):
        self._lettore = tello.get_frame_read()
        self._prima = self._lettore.frame  # la prima può essere un'immagine nera provvisoria
        super().__init__()

    def _prossima(self):
        foto = self._lettore.frame
        if foto is self._prima:
            time.sleep(0.002)
            return None
        self._prima = foto
        return cv2.cvtColor(foto, cv2.COLOR_RGB2BGR)  # arriva rosso-verde-blu, OpenCV vuole il contrario

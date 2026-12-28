"""YOLO con motori intercambiabili: stesso modello, programmi diversi per eseguirlo.

Il lavoro si divide in tre passi, misurati separatamente:
  1. preparazione: ridurre l'immagine e trasformarla in numeri tra 0 e 1
  2. rete neurale: il calcolo vero e proprio
  3. lettura:      trasformare i numeri in uscita in riquadri
"""
import time
from dataclasses import dataclass

import cv2
import numpy as np

import impostazioni as imp

from . import ambiente

PERSONA = 0       # nell'elenco di oggetti di YOLO (COCO) la classe 0 è "persona"

# Ogni lato deve essere multiplo di 32. Le immagini del Tello sono 4:3, quindi
# "640" vuol dire 640x480 e "416" vuol dire 416x320.
DIMENSIONI = {640: (640, 480), 416: (416, 320)}

MOTORI = {
    "pytorch": "PyTorch, CPU",
    "openvino": "OpenVINO, CPU",
    "onnx": "ONNX Runtime, CPU",
    "directml": "ONNX Runtime, Radeon (DirectML)",
}


def percorso_modello(motore, risoluzione, nome=None):
    nome = nome or imp.MODELLO
    if motore == "pytorch":
        return ambiente.MODELLI / f"{nome}.pt"
    return ambiente.MODELLI / f"{nome}_{risoluzione}.onnx"


@dataclass
class Oggetto:
    x1: float
    y1: float
    x2: float
    y2: float
    sicurezza: float  # da 0 (per niente sicuro) a 1 (sicurissimo)
    classe: int


@dataclass
class Tempi:
    """Millisecondi spesi in ogni passo."""
    preparazione: float
    rete: float
    lettura: float

    @property
    def totale(self):
        return self.preparazione + self.rete + self.lettura


def adatta(foto, larghezza, altezza):
    """Ridimensiona senza deformare, riempiendo di grigio lo spazio che avanza."""
    h, w = foto.shape[:2]
    scala = min(larghezza / w, altezza / h)
    nw, nh = round(w * scala), round(h * scala)
    dx, dy = (larghezza - nw) // 2, (altezza - nh) // 2
    tela = np.full((altezza, larghezza, 3), 114, np.uint8)
    tela[dy:dy + nh, dx:dx + nw] = cv2.resize(foto, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return tela, scala, dx, dy


class Rilevatore:
    def __init__(self, motore="openvino", risoluzione=640, soglia=0.4, classi=(PERSONA,), nome=None):
        if motore not in MOTORI:
            raise ValueError(f"Motore sconosciuto: {motore}. Scegli tra {', '.join(MOTORI)}")
        percorso = percorso_modello(motore, risoluzione, nome)
        if not percorso.exists():
            raise FileNotFoundError(f"Manca {percorso.name}. Esegui prima prepara_modelli.py")
        self.motore, self.risoluzione = motore, risoluzione
        self.soglia, self.classi = soglia, classi
        self._larghezza, self._altezza = DIMENSIONI[risoluzione]
        self._rete = getattr(self, f"_carica_{motore}")(percorso)
        # Le prime esecuzioni sono lente perché il motore si organizza: le facciamo subito.
        vuota = np.zeros((720, 960, 3), np.uint8)
        for _ in range(3):
            self.rileva(vuota)

    # --- caricamento: ognuno restituisce una funzione "numeri dentro, numeri fuori"
    def _carica_pytorch(self, percorso):
        ambiente.disattiva_statistiche()
        import torch
        from ultralytics import YOLO

        modello = YOLO(str(percorso)).model
        modello.end2end = True  # riquadri già pronti, come nei file ONNX
        modello = modello.fuse().eval()

        def esegui(x):
            with torch.inference_mode():
                uscita = modello(torch.from_numpy(x))
            return (uscita[0] if isinstance(uscita, (tuple, list)) else uscita).numpy()

        return esegui

    def _carica_openvino(self, percorso):
        import openvino as ov

        rete = ov.Core().compile_model(str(percorso), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        return lambda x: rete(x)[0]

    def _carica_onnx(self, percorso, fornitore="CPUExecutionProvider"):
        import onnxruntime as ort

        ort.disable_telemetry_events()  # niente dati d'uso a Microsoft
        opzioni = ort.SessionOptions()
        opzioni.log_severity_level = 3  # mostra solo gli errori
        if fornitore == "DmlExecutionProvider":  # richiesto da DirectML
            opzioni.enable_mem_pattern = False
        sessione = ort.InferenceSession(str(percorso), opzioni, providers=[fornitore])
        # Se la GPU non parte, ONNX Runtime ripiega sulla CPU: meglio accorgersene.
        if sessione.get_providers()[0] != fornitore:
            raise RuntimeError(f"{fornitore} non disponibile: {sessione.get_providers()}")
        ingresso = sessione.get_inputs()[0].name
        return lambda x: sessione.run(None, {ingresso: x})[0]

    def _carica_directml(self, percorso):
        return self._carica_onnx(percorso, "DmlExecutionProvider")

    # --- uso
    def rileva(self, foto):
        """Restituisce (lista di Oggetto, Tempi). Le coordinate sono in pixel della foto."""
        t0 = time.perf_counter()
        tela, scala, dx, dy = adatta(foto, self._larghezza, self._altezza)
        # Da blu-verde-rosso (OpenCV) a rosso-verde-blu (YOLO), da 0..255 a 0..1
        x = tela[:, :, ::-1].transpose(2, 0, 1)[None]
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
        t1 = time.perf_counter()

        righe = self._rete(x)[0]  # ogni riga: x1, y1, x2, y2, sicurezza, classe
        t2 = time.perf_counter()

        h, w = foto.shape[:2]
        oggetti = []
        for x1, y1, x2, y2, sicurezza, classe in righe[righe[:, 4] >= self.soglia].tolist():
            if self.classi is not None and int(classe) not in self.classi:
                continue
            oggetti.append(Oggetto(
                min(max((x1 - dx) / scala, 0), w), min(max((y1 - dy) / scala, 0), h),
                min(max((x2 - dx) / scala, 0), w), min(max((y2 - dy) / scala, 0), h),
                sicurezza, int(classe),
            ))
        t3 = time.perf_counter()
        return oggetti, Tempi((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)

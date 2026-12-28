"""Da eseguire una volta sola, con internet: scarica YOLO (nano e small) e li esporta in ONNX."""
import hashlib
import os
import shutil

os.environ["YOLO_OFFLINE"] = "False"  # solo qui serve la rete
import impostazioni as imp
from tello_ia import ambiente
from tello_ia.rilevatore import DIMENSIONI, percorso_modello


def main():
    ambiente.disattiva_statistiche()
    from ultralytics import YOLO

    for nome in (imp.MODELLO, imp.MODELLO_OGGETTI):
        prepara(YOLO, nome)


def prepara(YOLO, nome):
    pesi = percorso_modello("pytorch", None, nome)
    YOLO(str(pesi))  # se il file manca, lo scarica dal GitHub di Ultralytics
    print("sha256 di", pesi.name, hashlib.sha256(pesi.read_bytes()).hexdigest())

    for risoluzione, (larghezza, altezza) in DIMENSIONI.items():
        destinazione = percorso_modello("onnx", risoluzione, nome)
        if destinazione.exists():
            print("Già pronto:", destinazione.name)
            continue
        # nms=False: YOLO26 consegna già riquadri senza doppioni, non serve ripulirli dopo
        creato = YOLO(str(pesi)).export(format="onnx", imgsz=(altezza, larghezza), simplify=False, nms=False)
        shutil.move(creato, destinazione)
        print("Creato:", destinazione.name)


if __name__ == "__main__":
    main()

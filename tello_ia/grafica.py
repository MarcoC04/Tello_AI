"""Scritte leggibili sopra l'immagine."""
import cv2

BIANCO = (255, 255, 255)


def scrivi(foto, testo, riga, colore=BIANCO):
    x, y = 12, 30 + riga * 28
    (largo, alto), _ = cv2.getTextSize(testo, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
    cv2.rectangle(foto, (x - 6, y - alto - 5), (x + largo + 6, y + 7), (30, 30, 30), -1)
    cv2.putText(foto, testo, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colore, 1, cv2.LINE_AA)

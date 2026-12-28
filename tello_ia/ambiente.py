"""Impostazioni da applicare PRIMA di importare ultralytics.

Va importato per primo. Serve a tenere tutto in locale e sotto controllo.
"""
import os
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent
MODELLI = RADICE / "modelli"
CONFIG = RADICE / "modelli" / "config_ultralytics"
CONFIG.mkdir(parents=True, exist_ok=True)

# Ultralytics, se manca un pacchetto, lo installa da solo: lo vietiamo.
os.environ["YOLO_AUTOINSTALL"] = "False"
# Le sue impostazioni restano nel progetto, non nel profilo utente.
os.environ["YOLO_CONFIG_DIR"] = str(CONFIG)
# Niente controlli di rete durante l'uso (lo script di preparazione fa eccezione).
os.environ.setdefault("YOLO_OFFLINE", "True")

# OpenVINO, appena importato, segnala il suo uso a Google Analytics: lo vietiamo.
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
# Il modello vocale si legge solo dal disco, senza contattare Hugging Face.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def disattiva_statistiche():
    """Spegne l'invio di statistiche anonime di Ultralytics (è attivo di serie)."""
    from ultralytics import settings

    if settings.get("sync", True):
        settings.update({"sync": False})

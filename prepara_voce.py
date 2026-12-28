"""Da eseguire una volta sola, con internet: scarica il modello che capisce la voce (circa 480 MB)."""
import os

os.environ["HF_HUB_OFFLINE"] = "0"  # solo qui serve la rete
import impostazioni as imp
from tello_ia import ambiente
from tello_ia.voce import cartella_modello


def main():
    from huggingface_hub import snapshot_download

    # Solo i file che servono; model.bin è in formato CTranslate2: numeri, non codice.
    dove = snapshot_download(f"Systran/faster-whisper-{imp.MODELLO_VOCE}", local_dir=cartella_modello(),
                             allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"])
    print("Pronto in", dove)


if __name__ == "__main__":
    main()

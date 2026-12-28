# Codice scritto da altri

**tellosim**: il simulatore, copiato da https://github.com/DroneOps/Tello-Sim-Lab, commit `0d14076d54dd130be838ce339febbac7d92cffbd`.
Licenza MIT, © 2026 DroneOps: il testo è in `tellosim/LICENSE` e deve restare qui. Il codice non è stato modificato.

Controlli fatti il 24/12/2026 prima di copiarlo: `controlla_codice.py`, Microsoft Defender, lettura del codice e
volo di prova con rete, avvio di programmi, scritture e cancellazioni bloccati (nessun tentativo registrato).
Non aggiornarlo senza rifare i controlli.

**Sagome in `../stanza`**: ritagliate dalle nostre stanze 3D con `grafica/crea_sagome.py` (persone Rocketbox, bottiglia Poly Haven,
telefono disegnato da noi).

## Grafica 3D
Scaricati e controllati il 24/12/2026 (impronte dei file uguali agli originali, Microsoft Defender, `controlla_codice.py`):

| Che cosa | Da dove | Licenza |
|---|---|---|
| Blender 5.3.1, in `../strumenti/blender` | blender.org | GPL-3.0; le immagini e i modelli che crea sono tuoi |
| Panda3D 1.10.16, panda3d-gltf 1.3.0, panda3d-simplepbr 0.13.1 | PyPI | BSD-3-Clause |
| Persone e camminate, in `../grafica/sorgenti` | github.com/microsoft/Microsoft-Rocketbox | MIT, testo in `../grafica/licenze/Microsoft-Rocketbox.md` |
| Mobili e materiali, in `../grafica/sorgenti` | polyhaven.com | CC0 |

`strumenti` e `grafica/sorgenti` servono solo per ricostruire le stanze: per volare bastano i file in `grafica/pronte`. Non sono nella repo: vanno scaricati dai siti indicati.

## Modelli
| Che cosa | Licenza |
|---|---|
| YOLO26 di Ultralytics (non incluso, lo scarica `prepara_modelli.py`) | AGPL-3.0 |
| `../modelli/aspetto.onnx`, ricavato da YOLO26n | AGPL-3.0 |
| `../modelli/previsore.npz`, addestrato da zero | come il progetto |
| Whisper small (non incluso, lo scarica `prepara_voce.py`) | MIT |
| Qwen3 4B (non incluso, lo scarica Ollama) | Apache 2.0 |

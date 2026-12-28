# Tello IA

Un drone DJI Ryze Tello che capisce ordini in italiano, scritti o a voce: "decolla e poi seguimi", "cerca il telefono e giraci intorno".
Tutto gira sul PC: niente cloud, niente API a pagamento, niente scheda NVIDIA. Per provarlo **non serve il drone**: c'è un simulatore
con due stanze 3D.

> Progetto personale per imparare. **Finora è stato provato solo nel simulatore, mai con un Tello vero.**
> Prima di usarlo con un drone leggi "Il primo volo vero" in [RAPPORTO.md](RAPPORTO.md).

## Come funziona
| Pezzo | Compito |
|---|---|
| YOLO26 + ByteTrack | trovano persone e oggetti e li seguono da un'immagine all'altra |
| Rete dell'aspetto | riconosce se è ancora la stessa persona (fine tuning di YOLO26n) |
| Rete previsore | indovina dove andrà la persona nei prossimi 2 secondi |
| Qwen3 4B con Ollama | traduce le frasi in azioni, che il codice controlla prima di eseguire |
| faster-whisper | trasforma la voce in testo |
| Panda3D + tellosim | disegnano le stanze e simulano il volo |

Spiegazione completa in [COME_FUNZIONA.md](COME_FUNZIONA.md), misure e limiti in [RAPPORTO.md](RAPPORTO.md).

## Installazione
Provato solo su Windows 11 con Python 3.14 e 16 GB di RAM. Internet serve solo qui.

1. Installa [Ollama](https://ollama.com) e scarica il modello: `ollama pull qwen3:4b`
2. Dalla cartella del progetto:
```
python -m venv .venv
.venv\Scripts\pip install --no-deps --only-binary=:all: -r requirements.txt
.venv\Scripts\python prepara_modelli.py
.venv\Scripts\python prepara_voce.py
```

## Uso
```
.venv\Scripts\python fase3_assistente.py          ordini scritti
.venv\Scripts\python fase3_assistente.py --voce   anche a voce, tenendo premuto Ctrl destro
```
Il primo avvio è più lento, perché converte la grafica. **ESC** ferma, **F9** atterra, **F12** tenuto 1 secondo spegne i motori (il drone cade).
Stanza, persone e tipo di drone si scelgono in [impostazioni.py](impostazioni.py).

## Test
```
.venv\Scripts\python -m unittest test_fase2 test_fase3 test_fase4 test_fase5 test_stanze3d test_grafica test_privacy
```

## Licenza
AGPL-3.0 ([LICENSE](LICENSE)), perché il progetto usa YOLO di Ultralytics. Le parti di altri mantengono la loro licenza:
elenco in [terze_parti/LEGGIMI.md](terze_parti/LEGGIMI.md).

# Il mio portatile va bene per il Tello?

**Sì, per volare piano in casa, seguire una persona o un oggetto e obbedire a ordini in italiano.**
Il punto debole è l'LLM: impiega da 3 a 13 secondi a capire una frase. Va bene per dare ordini, non per
reagire a un pericolo. Per questo ESC, F9, F12 e l'inseguimento non passano mai dall'LLM.

Il giudizio vale per il portatile. Con un drone vero non è ancora stato provato niente.

## Le misure (24 dicembre 2026, portatile a batteria)

### Come sarà col Tello vero
Un programma locale finge di essere il Tello: stessi messaggi di rete e video H.264 a 30 immagini al secondo.

| Situazione | FPS | Dall'arrivo dell'immagine al comando | Casi peggiori (5%) | CPU |
|---|---|---|---|---|
| Segue una persona | 30 | 18 ms | 20 ms | 26% |
| Segue una persona mentre l'LLM pensa | 27 | 43 ms | 71 ms | 66% |
| Cerca un oggetto | 30 | 31 ms | 39 ms | 45% |
| Cerca un oggetto mentre l'LLM pensa | 17 | 78 ms | 103 ms | 74% |

- Dal tasto ESC al comando di stop spedito: **al massimo 10 ms**.
- LLM: circa 3 s per un ordine semplice, 6 s di mediana, 12-13 s per frasi lunghe come "cerca il telefono, seguilo e giraci intorno".
- Voce: circa 2 s in più per trascrivere la frase.
- RAM libera con tutto acceso: 4,9 GB su 16.

A questi tempi va aggiunto il ritardo del video del Tello: gli autori del simulatore, sui loro droni, hanno
misurato 170 ms. Il totale stimato è circa un quarto di secondo. Alla velocità massima impostata
(25 cm/s) significa 6-7 cm percorsi prima di reagire.

### Nel simulatore
Nella stanza semplice si vedono 19-20 FPS, che scendono a 11 mentre l'LLM pensa. Non dipende da YOLO: il PC deve anche disegnare la stanza.
Il drone vero ti sembrerà più fluido.

### Quanto è preciso (nel simulatore, con la correzione della posizione)

| Movimento | Errore |
|---|---|
| Rotazione | al massimo 6 gradi |
| Salire e scendere | al massimo 5 cm |
| 1 metro in avanti | 9 cm in media (fino a 28) sulla distanza; 7 cm in media (fino a 27) di lato |
| Fermo in aria per 30 secondi | si sposta di 12 cm in media, fino a 22 (prima della correzione: 43 e 103) |
| Persona al centro mentre cammina | 2 gradi in media, 5 al massimo |
| Giro completo intorno a un oggetto | 356-363 gradi in circa 47 secondi, a 98-213 cm di distanza; 24 riusciti su 24 |

Il giro è riuscito anche in tutte le prove finali con YOLO vero. Il drone ricava la posizione sommando le velocità misurate
dai suoi sensori: l'errore cresce lentamente, circa 14 cm dopo un minuto. **Il limite di 3 metri dal decollo ora agisce
su ogni movimento, ma resta una stima.**

### Seguire una persona che cammina (fase 5, solo nel simulatore)
Due persone camminano a caso, a 35-70 cm/s, e si incrociano. Ogni volo dura un minuto; le camminate non sono mai state
usate mentre si scriveva il programma, e sono le stesse per ogni riga.

| 30 voli con YOLO calcolato (veloce) | La segue ancora alla fine | Tempo inquadrata |
|---|---|---|
| Senza reti, com'era prima | 40% | 56% |
| Solo la rete che prevede | 47% | 58% |
| Rete dell'aspetto + "continua alla stessa velocità" (senza IA) | 93% | 90% |
| Tutte e due le reti | 100% | 91% |

| 6 voli con YOLO e reti vere | La segue ancora alla fine | Tempo inquadrata |
|---|---|---|
| Senza reti | 67% | 61% |
| Tutte e due le reti | 100% | 99% |

**Il merito è quasi tutto della rete dell'aspetto.** Quella che prevede aggiunge poco: tra 93% e 100% ci sono
2 voli su 30, può essere un caso. Da sola però prevede meglio del metodo senza IA: a 2 secondi sbaglia di
7,2 gradi invece di 10,4.

Dal vivo, nella stanza semplice: 19 FPS, che scendono a 10 mentre l'LLM pensa.

### Nelle stanze 3D (fase 6)
Persone vere in 3D che camminano, si girano e passano dietro ai mobili. YOLO e reti veri, voli di un minuto.

| 6 voli per riga | La segue ancora alla fine | Tempo inquadrata | Urti |
|---|---|---|---|
| Soggiorno, senza reti | 67% | 70% | 0 |
| Soggiorno, con le due reti | 100% | 100% | 0 |
| Ufficio, senza reti | 50% | 77% | 0 |
| Ufficio, con le due reti | 100% | 100% | 0 |

Con 29 voli veloci nel soggiorno (YOLO calcolato) il risultato con le reti è 100% (98% del tempo inquadrata), senza 66%.

| Altro | Risultato |
|---|---|
| "Cerca, segui e giraci intorno", telefono | 6 giri completi su 6 (per circa il 60% del giro non lo riconosce e va a memoria) |
| Lo stesso, bottiglia | 6 giri completi su 6; in un caso l'ha persa subito dopo il giro |
| Distanza durante il giro | 99-144 cm |
| Riconoscere una persona mai vista dalla rete, da ogni lato | da 43% a 98% dopo il fine tuning, senza scambi |
| Velocità dal vivo (soggiorno) | 30 FPS; circa 23 mentre l'LLM pensa |
| RAM libera con tutto acceso | circa 6 GB |

**YOLO e la rete che prevede non sono stati riaddestrati**: funzionavano già. È stata riaddestrata solo la rete dell'aspetto.

### Girare intorno a chi si muove (25 dicembre 2026)

| Prova | Prima | Ora | Urti |
|---|---|---|---|
| Persona che cammina, YOLO e reti veri | non provato | 8 giri su 8 | 0 |
| Persona che cammina, YOLO calcolato | 0 su 8 | 60 su 60 | 0 (1 in una versione quasi uguale) |
| Oggetto che si sposta a 15-35 cm/s, YOLO calcolato | 0 su 12 | 15 su 20 | 0 |
| Oggetto fermo | riusciva | 12 su 12 | 0 |

Con una persona che cammina serve da 40 secondi a oltre 3 minuti: il drone va a 25 cm/s, la persona fino a 70. La distanza varia
tra 1,1 e 4,7 metri. Quando la perde di vista si ferma, la cerca e riprende da dove era arrivato.
Conta come completo un giro di almeno 350 gradi.

## Che cosa non so ancora

1. **I guadagni del tuo drone.** I numeri `TARATURA` in `impostazioni.py` vengono dai Tello di chi ha scritto il simulatore.
   Il tuo può essere più veloce o più lento.
2. **Il Wi-Fi vero.** Ho provato con il 5% dei comandi persi. Muri e reti dei vicini possono fare peggio, anche sul video.
3. **YOLO nel mondo reale.** Nel simulatore telefono e bottiglia sono più grandi del vero e ben illuminati. Con un
   telefono normale aspettati di doverti avvicinare molto.
4. **Se il PC si blocca del tutto.** I tasti di emergenza girano sul PC. Il manuale dice che il Tello atterra dopo 15 secondi
   senza comandi; che cosa faccia in quei 15 secondi non l'ho verificato.
5. **I sensori di velocità del tuo drone.** La correzione della posizione è accesa solo nel simulatore: vedi il passo 7 qui sotto.
6. **Il giro intorno a oggetti veri.** Un telefono visto di taglio quasi sparisce, e il giro si interrompe. Una bottiglia
   è più adatta. Nel simulatore il giro prosegue a memoria; sul Tello vero solo dopo il passo 7 qui sotto.
7. **Gli ostacoli.** Il Tello non vede ciò che ha dietro, ai lati o sopra, e questo programma non evita i mobili. Rallenta solo
   vicino alle persone e, seguendole, non arretra oltre 1,8 metri dal decollo. Nel simulatore
   conosce muri e mobili dalla stanza; sul Tello vero conosce solo i muri, e solo se compili `AREA_VOLO`.

8. **L'inseguimento con le reti su persone vere.** La rete dell'aspetto si è allenata su 6 persone virtuali. Luci, sfocature e
   vestiti veri sono più vari, e due persone vestite uguali potrebbero confonderlo. La rete che prevede ha imparato da camminate inventate, non vere.
   Sul Tello è spento (`INSEGUIMENTO_IA`): va acceso solo dopo i passi del primo volo.

## Vale la pena cambiare qualcosa sul PC?

Non serve per iniziare. Un secondo modulo di RAM uguale potrebbe rendere più veloce l'LLM, perché la memoria
lavorerebbe a doppio canale: non l'ho misurato. Usare il PC a corrente può aiutare; queste misure sono a batteria.

## Il primo volo vero

1. Aggiorna il drone con l'app ufficiale e fai un volo normale con quella.
2. Monta i paraeliche. Stanza grande e ben illuminata, pavimento con un disegno visibile, niente persone o animali vicini.
3. Prova prima tutto nel simulatore, tasti di emergenza compresi.
4. Accendi il drone, collega il PC al Wi-Fi `TELLO-XXXXXX`. Internet sparisce: è normale, qui funziona tutto senza.
   Se Windows chiede del firewall, permetti a Python le reti **pubbliche**: serve per ricevere il video.
5. In `impostazioni.py` scrivi `DRONE = "tello"`.
6. Primo volo: solo "decolla", poi F9. Secondo: "decolla", "gira a destra di 90 gradi", ESC, F9.
   Terzo: "sali di 30 centimetri" e "vai avanti di 50 centimetri", misurando col metro.
7. Controlla i sensori di velocità: in volo, "vai avanti di 1 metro". Se il drone si sposta in avanti e i conti tornano,
   in `impostazioni.py` metti `"tello": True` in `TIENI_POSIZIONE` e ripeti, con un dito su F9. Se invece accelera da
   solo in una direzione, atterra e rimetti `False`.
8. Solo se i conti tornano, prova "seguimi", con un dito su ESC.

F12 spegne i motori: il drone cade. Usalo solo se sta per far male a qualcuno.

## Rifare le misure

```
.venv\Scripts\python fase4_misure.py tello
.venv\Scripts\python fase4_misure.py simulatore
```

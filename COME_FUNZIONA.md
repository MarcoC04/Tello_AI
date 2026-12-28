# Che cosa ho fatto, nello specifico

Per ogni problema: che cosa succedeva, l'idea per risolverlo e dove si trova nel codice.
Per il quadro generale apri `schema.html`. Per i numeri, `RAPPORTO.md`.

## Parte 1: le correzioni al volo

### Il drone non stava fermo
**Perché.** "Comando zero" non vuol dire "fermo". Il Tello, vero o simulato, scivola un po' da solo.

**L'idea.** Il drone misura la propria velocità. Sommando velocità × tempo si ottiene di quanto si è spostato:
10 cm/s per 2 secondi fanno 20 cm. Il programma ricorda il punto in cui il drone *dovrebbe* essere e, se se ne allontana
di più di 3 cm, lo spinge indietro piano (al massimo 12 cm/s).

**Dove.** `tello_ia/drone_sdk.py`: `_leggi_sensori` fa la somma, `_correggi` dà la spinta.

**Il limite.** Anche i piccoli errori si sommano, quindi la posizione è una stima che peggiora col tempo.
Dopo ESC la correzione si spegne: uno stop deve spedire solo zeri.

### Usciva dalla stanza
**Perché.** Il simulatore, dopo il primo urto, smette di controllare le pareti. Inoltre il limite di 3 metri era verificato
solo sugli ordini "vai avanti di...", non mentre il drone seguiva qualcuno.

**L'idea.** Dopo un urto il drone riparte dal centro. Vicino ai 3 metri si toglie dal comando *solo* la parte che allontana:
può ancora muoversi di lato o tornare indietro.

**Dove.** `drone_sdk.py`: `dopo_un_urto` e `_limita_raggio`.

### Girava su se stesso invece che intorno all'oggetto
**Perché.** La funzione non esisteva. L'LLM può scegliere solo da un elenco, e la più simile era "ruota".

**L'idea.** Per girare intorno a qualcosa basta andare di lato continuando a guardarlo. Serve però la distanza, e una foto
sola non la dice. Spostandosi, l'oggetto si vede da direzioni diverse: il punto in cui le linee di vista si incrociano è l'oggetto.
Si chiama *triangolazione*. Il giro finisce quando la direzione di vista è cambiata di 360 gradi.

**Dove.** `controllo.py`: classe `Giro`. `azioni.py`: funzione `gira_intorno`, nell'elenco mostrato all'LLM.

## Parte 2: i bersagli che si muovono

### Le persone della stanza
Prima ce n'era una, che andava avanti e indietro. Ora sono due: scelgono una meta a caso, cambiano idea, si fermano e
si passano davanti. Il caso è "ripetibile": con lo stesso `SEME_PERSONE` la camminata è sempre identica, così
si possono confrontare due versioni del programma ad armi pari.

**Dove.** `tello_ia/passeggio.py` e `tello_ia/stanza.py`.

### Rete 1: "è ancora lei?" (`tello_ia/aspetto.py`)
**Il problema.** ByteTrack abbina i riquadri in base a posizione e movimento. Se due persone si incrociano può scambiarle, e se
una esce dall'immagine, al ritorno le dà un numero nuovo.

**L'idea.**
1. La rete trasforma il ritaglio di una persona in un elenco di numeri, l'*impronta*. Vestiti simili danno numeri simili.
2. Il programma tiene un album con 40 impronte recenti del bersaglio.
3. Tiene anche un album degli "altri": chi si vede insieme al bersaglio di certo non è lui.
4. A ogni immagine confronta: somiglia di più a lui o agli altri? Il verdetto può essere "lui", "altro" o "incerto".
   Per cambiare persona servono più immagini di fila d'accordo.

**Da dove viene.** È la prima parte del YOLO che usi già, che per trovare le persone ha imparato a descriverne colori e
trame. Con le persone piatte bastava così. Con quelle 3D, che si girano, no: ho fatto un *fine tuning* (vedi parte 3).

**Privacy.** Guarda l'aspetto generale, non riconosce i volti. Le impronte stanno solo in memoria e si cancellano
quando smette di seguire.

### Rete 2: "dove sta andando?" (`tello_ia/previsore.py`)
**Il problema.** L'immagine è già vecchia quando arriva, e a volte la persona non si vede proprio.

**L'idea.** La rete guarda 1,4 secondi di movimento e dice di quanti gradi si sarà spostata la persona tra 0,2 s, 0,4 s... fino a 2 s.

**Come ha imparato.** L'ho addestrata su questo PC in meno di un minuto con `addestra_previsore.py`:
1. si simulano 1.600 camminate e se ne ricavano 96.000 esempi "passato → futuro". Il futuro è noto, quindi la risposta giusta è gratis;
2. la rete parte con numeri a caso e sbaglia tutto. A ogni errore, i suoi circa 13.000 numeri si spostano un pochino nella direzione che lo riduce;
3. dopo 60 passaggi si fa l'esame, su camminate che non ha mai visto.

### Le due reti insieme (`tello_ia/occhi.py`, `_segui_con_ia`)

| Situazione | Che cosa fa il drone |
|---|---|
| La vede | Mira dove sarà tra 0,35 secondi (la freccia gialla in basso) |
| Sparita da meno di 2 s | Gira verso il punto previsto |
| Sparita da più tempo | Si guarda intorno: 90 gradi da una parte, poi dall'altra |
| Rivede qualcuno | Lo segue solo se l'aspetto dice "è lei" per 3 immagini |
| Dopo 20 s | Rinuncia e resta fermo |

**Quando non la vede, il drone ruota soltanto.** Non va mai avanti, indietro o di lato alla cieca. ESC ferma tutto come prima.

## Esperimenti per capire meglio

- In `impostazioni.py` metti `"simulatore": False` in `INSEGUIMENTO_IA` e ridai lo stesso ordine: vedi com'era prima.
- Cambia `SEME_PERSONE` per avere altre camminate.
- In `addestra_previsore.py` metti `CAMMINATE = 100` e riaddestra: guarda quanto peggiora l'esame. Poi rimetti 1600 e riaddestra.
- `python confronto_fase5.py` rifà il confronto con e senza reti.

## Parte 3: le stanze 3D

### Chi fa che cosa

| Pezzo | Compito | Quando lavora |
|---|---|---|
| **Blender** (`grafica/crea_stanze.py`, `crea_persone.py`) | Costruisce stanze e persone e calcola la luce | Una volta sola |
| **Panda3D** (`tello_ia/grafica3d.py`) | Disegna ciò che vede il drone | A ogni immagine |
| **tellosim** | Fisica del Tello | Sempre, come prima |
| `tello_ia/stanza3d.py` | Pareti, mobili e persone da urtare | Sempre |

**Perché la luce si calcola prima.** Simulare i raggi che rimbalzano richiede minuti. Blender lo fa una volta e "dipinge" il risultato
su muri e mobili (si chiama *light baking*). In volo la scheda grafica moltiplica solo colore × luce, ed è velocissima.
Le persone si muovono, quindi la loro luce si calcola al momento.

**Perché un processo separato.** Disegnare e riconoscere sono due lavori pesanti: così usano parti diverse del processore.

### Il fine tuning della rete dell'aspetto (`addestra_aspetto.py`)
**Il problema.** Di fronte e di spalle la stessa persona dà immagini molto diverse. La rete originale la riconosceva circa 4 volte su 10.

**L'idea.** *Apprendimento contrastivo*: si mostrano alla rete tante foto e la si corregge finché le foto della stessa persona hanno
impronte vicine e quelle di persone diverse le hanno lontane.
1. Circa 3.000 foto delle 6 persone virtuali, da ogni lato, nelle due stanze.
2. Da 6 persone se ne ricavano 240, cambiando i colori di maglie e pantaloni.
3. Si parte dai pesi di YOLO e si ritoccano poco, così resta ciò che ha imparato dalle foto vere.
4. L'esame si fa su persone tenute da parte, che la rete non ha mai visto.

### Non andare addosso alle persone (`occhi.py`, `_prudente`)
Se una persona occupa più del 28% della larghezza dell'immagine il drone non avanza; oltre il 36% arretra. Vale per chiunque, non solo
per chi sta seguendo, ed è attivo anche sul drone vero.

### Non arretrare alla cieca (`occhi.py`, `_non_alla_cieca`)
Se la persona gli viene incontro il drone arretra, ma dietro non vede: in una prova ha urtato una cassettiera. Ora, seguendo una
persona, non arretra oltre 1,8 metri dal decollo (`RAGGIO_INDIETRO`). Se conosce la zona di volo (qui sotto) usa quella. **Decolla quindi con almeno 2 metri liberi alle spalle.**

### Girare intorno a un telefono di spalle (`controllo.py`, `Giro.a_memoria`)
**Il problema.** Nella stanza semplice il telefono era una sagoma sempre rivolta al drone. In 3D ha un retro, che YOLO non riconosce mai.

**L'idea.** Nei primi gradi del giro il drone calcola dov'è l'oggetto, vedendolo da punti diversi. Quando non lo riconosce più continua a
girare intorno a quel punto, perché un oggetto sta fermo. Appena lo rivede *in quella direzione*, si corregge con gli occhi.
In alto a sinistra compare "(a memoria)". Per le persone non vale, perché si muovono. Sul Tello vero non vale
finché `TIENI_POSIZIONE` è spento: senza una posizione affidabile sarebbe volare alla cieca, quindi il giro si interrompe.

### Girare intorno a chi si muove (`controllo.py`, `GiroMobile` e `GiroPersona`)
**Il problema.** Il giro calcolava dov'è l'oggetto e ci volava intorno, quindi funzionava solo con un bersaglio fermo. Con una persona
seguita dalle due reti non partiva nemmeno.

**L'idea.** Nessun punto fisso. A ogni immagine il drone va di lato e corregge la distanza: se il bersaglio cammina, il cerchio si sposta con lui.
1. **Distanza di una persona:** se si vedono i piedi, dall'angolo a cui toccano terra; altrimenti da quanto è larga.
2. **Distanza di un oggetto:** si tiene costante la sua grandezza nell'immagine.
3. **Fermo o in movimento?** Le linee di vista verso un oggetto fermo si incrociano in un punto. Se lo mancano di oltre 12 cm, si sta spostando.
4. **Fine:** quando il bersaglio è stato visto da ogni lato (almeno 350 gradi). Poi il drone continua a seguirlo.
5. **Strada chiusa:** se per 20 secondi o più non avanza, per esempio perché la persona è contro un muro, prova dall'altra parte.

### La zona di volo (`area.py`)
Di lato e dietro il drone non vede. Per girare intorno a qualcuno deve sapere prima dove sono muri e mobili alti: resta a 60 cm e ci scivola
lungo. Nel simulatore lo dice la stanza. **Sul Tello vero lo devi scrivere tu** in `AREA_VOLO`, e i mobili alti non li conosce.
Ricorda anche per 30 secondi dove ha visto le altre persone, per non andarci contro volando di lato.

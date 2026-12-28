"""Tutte le impostazioni in un posto solo."""

# L'UNICA riga da cambiare per passare da un drone all'altro:
#   "finto"       stampa i comandi e guarda dalla webcam
#   "simulatore"  vola in una stanza virtuale e guarda dalla sua telecamera
#   "tello"       il drone VERO: prima collega il PC al Wi-Fi TELLO-XXXXXX
DRONE = "simulatore"

MOTORE = "openvino"
RISOLUZIONE = 640
MODELLO = "yolo26n"            # nano: velocissimo, basta per le persone

# Per cercare o seguire oggetti si usa un modello più grande: su 60 foto con
# telefoni ben visibili ne trova 47, contro i 33 di nano con la soglia di prima (0.4).
MODELLO_OGGETTI = "yolo26s"    # small
MOTORE_OGGETTI = "openvino"    # circa 28 ms; la Radeon a batteria ne impiega 56
SOGLIA_OGGETTI = 0.25

# Velocità massime, in gradi al secondo e cm al secondo. Il Tello può andare molto più forte.
MAX_ROTAZIONE = 40
MAX_SALITA = 25
MAX_DISCESA = 15
MAX_AVANZAMENTO = 25

# Dopo quanti secondi senza vedere il bersaglio bisogna sceglierlo di nuovo.
# I comandi vanno comunque a zero SUBITO, al primo fotogramma senza bersaglio.
SECONDI_MEMORIA = 2.0
# Se la webcam tace per più di così, comandi a zero.
SECONDI_SENZA_IMMAGINI = 0.5

# --- Fase 3 ---
MAX_LATERALE = 25

# Limiti per le richieste dell'LLM: fuori da qui l'azione viene RIFIUTATA.
DISTANZA_MIN, DISTANZA_MAX = 20, 200   # cm per ogni movimento (20 è il minimo del Tello)
VELOCITA_MIN, VELOCITA_MAX = 10, 25    # cm al secondo
VELOCITA_NORMALE = 20
GRADI_MAX = 360
RAGGIO_MAX = 300                       # cm dal punto di decollo (posizione stimata)
RAGGIO_INDIETRO = 180                  # cm: più lontano di così, seguendo una persona, non arretra (dietro non vede)
QUOTA_MIN, QUOTA_MAX = 30, 200         # cm da terra (stimati)
AZIONI_MAX = 5                         # per ogni frase

VELOCITA_ROTAZIONE = 30                # gradi al secondo
QUOTA_DECOLLO = 80                     # il Tello decolla a circa 80 cm
SECONDI_DECOLLO = 2.0
SECONDI_UOMO_MORTO = 0.5               # un comando non rinnovato scade dopo questo tempo

OLLAMA = "http://127.0.0.1:11434"
MODELLO_LLM = "qwen3:4b"
MODELLO_VOCE = "small"
# Tasto da tenere premuto per parlare: "ctrl destro", "maiusc destro", "f8" o "f10".
TASTO_PARLA = "ctrl destro"
THREAD_LLM = 4     # con 8 l'LLM guadagna meno di 1 s, ma YOLO scende sotto i 10 FPS

# --- Fase 4: simulatore e Tello vero ---
# Traduzione da velocità a comando "rc": (guadagno, zona morta, comando massimo).
# Sotto la zona morta il drone non reagisce. Valori misurati su un Tello di laboratorio
# dagli autori del simulatore: il TUO Tello può essere diverso, vanno ricontrollati.
TARATURA = {
    "orizzontale": (1.45, 5, 30),
    "su": (0.40, 3, 50),
    "giu": (0.15, 3, 40),
    "rotazione": (0.75, 14, 70),
}
# Correggere da soli lo scivolamento, usando i sensori di velocità. Col Tello vero è spento:
# se quei sensori avessero un verso diverso dal previsto, la correzione spingerebbe dalla
# parte sbagliata. Accendilo dopo il controllo descritto in RAPPORTO.md.
TIENI_POSIZIONE = {"simulatore": True, "tello": False}

DISTANZA_GIRO = 120     # cm: raggio del giro intorno a un oggetto
VELOCITA_GIRO = 18      # cm al secondo

# --- Fase 5: bersagli che si muovono ---
# Giro intorno a una persona, anche mentre cammina.
DISTANZA_GIRO_PERSONA = 190    # cm. Più vicino di 130 le persone si sentono addosso il drone
SECONDI_GIRO_PERSONA = 300     # chi si sposta (persona o oggetto) allunga il giro: dopo questo tempo rinuncia
SECONDI_CAMBIO_VERSO = 20      # se la persona è contro un muro, dopo un po' prova a girare dall'altra parte
# Col Tello vero: quanti cm liberi ci sono dal decollo (avanti, indietro, sinistra, destra), per
# esempio (400, 200, 200, 200). None = non si sa: non si allontana più di RAGGIO_MAX. Nel simulatore non serve.
# I mobili alti dentro questa zona il drone NON li conosce: toglili, o scegli una zona più piccola.
AREA_VOLO = None

# Rete che prevede dove va la persona + rete che la riconosce dall'aspetto. Quando la persona
# sparisce, il drone gira (senza spostarsi) dove la rete prevede che sia. Col Tello vero è
# spento: se la bussola o il ritardo del video fossero diversi, guarderebbe dalla parte sbagliata.
INSEGUIMENTO_IA = {"simulatore": True, "tello": False}
RITARDO_VIDEO = 0.15    # secondi: quanto l'immagine è più vecchia della bussola
ANTICIPO = 0.35         # secondi: mira dove la persona sarà, per compensare i ritardi
SECONDI_PREVISIONE = 2.0   # per quanto ci si fida della previsione, senza vedere la persona
PERSONA_VICINA = 0.28        # larghezza nell'immagine oltre la quale non si avanza (circa 1-1,5 m)
PERSONA_VICINISSIMA = 0.36   # e oltre la quale si arretra
SECONDI_RICERCA = 30.0     # poi si guarda intorno; dopo tutto questo tempo rinuncia

BATTERIA_DECOLLO = 20   # sotto questa percentuale non decolla
BATTERIA_ATTERRA = 12   # a questa percentuale atterra da solo
# La stanza virtuale: "soggiorno" o "ufficio" (3D realistiche), "semplice" (quella di prima).
STANZA = "soggiorno"
# Le persone nella stanza virtuale: "ferma", "linea" (una, avanti e indietro) o "libere" (due, a caso).
PERSONE = "libere"
SEME_PERSONE = 0        # cambia numero per avere camminate diverse
MODELLO_SIMULATORE = "lab_healthy"  # oppure "lab_tello1", "lab_tello7" (difettosi), "ideal"

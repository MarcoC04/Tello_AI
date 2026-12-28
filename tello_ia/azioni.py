"""Le azioni che l'LLM può chiedere, e i controlli su ogni richiesta.

L'LLM può sbagliare: inventare funzioni, distanze enormi, parametri assurdi.
Perciò propone soltanto. Decide questo codice, con regole fisse.
"""
import math
import re
import unicodedata

import impostazioni as imp

from .drone import DIREZIONI


def _funzione(nome, descrizione, parametri=None, obbligatori=()):
    return {"type": "function", "function": {
        "name": nome, "description": descrizione,
        "parameters": {"type": "object", "properties": parametri or {}, "required": list(obbligatori)}}}


# È l'elenco che viene mostrato all'LLM.
FUNZIONI = [
    _funzione("decolla", "Fa decollare il drone."),
    _funzione("atterra", "Fa atterrare il drone."),
    _funzione("ruota", "Gira il drone su se stesso.", {
        "direzione": {"type": "string", "enum": ["destra", "sinistra"]},
        "gradi": {"type": "integer", "description": f"Da 1 a {imp.GRADI_MAX}"},
    }, ["direzione", "gradi"]),
    _funzione("muovi", "Sposta il drone in linea retta, senza girarlo.", {
        "direzione": {"type": "string", "enum": list(DIREZIONI)},
        "distanza_cm": {"type": "integer", "description": "Centimetri. 1 metro = 100"},
        "velocita_cm_s": {"type": "integer", "description": "Solo se l'utente la chiede"},
    }, ["direzione", "distanza_cm"]),
    _funzione("cerca_oggetto", "Cerca un oggetto con la telecamera.", {
        "nome": {"type": "string", "description": "Nome in italiano, al singolare"},
    }, ["nome"]),
    _funzione("gira_intorno", "Vola in cerchio attorno a un oggetto, guardandolo.", {
        "nome": {"type": "string", "description": "Nome in italiano. Manca se l'utente non lo dice"},
        "gradi": {"type": "integer", "description": "360 = un giro completo"},
        "direzione": {"type": "string", "enum": ["destra", "sinistra"]},
    }),
    _funzione("segui_persona", "Segue la persona davanti al drone, finché non viene fermato."),
    _funzione("segui_oggetto", "Segue un oggetto o un animale, finché non viene fermato.", {
        "nome": {"type": "string", "description": "Nome in italiano, al singolare"},
    }, ["nome"]),
]


class Rifiutata(Exception):
    """L'azione non rispetta le regole: non viene eseguita."""


def semplifica(testo):
    """Minuscole, senza accenti né punteggiatura: "Giù!" -> "giu"."""
    testo = unicodedata.normalize("NFD", str(testo).lower())
    testo = "".join(c for c in testo if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", testo).strip()


# Parole che fermano il drone SENZA passare dall'LLM. Nel dubbio si ferma:
# anche "non fermarti" lo ferma, ed è l'errore meno pericoloso.
_STOP = re.compile(r"\b(stop|alt|basta|ferma\w*|fermo|smett\w*|emergenza|aiuto)\b")


def e_uno_stop(testo):
    return bool(_STOP.search(semplifica(testo)))


# --- oggetti: dal nome italiano al numero di classe di YOLO (dataset COCO)
_COCO = """persona,uomo,donna,bambino,ragazzo,ragazza|bicicletta,bici|auto,macchina,automobile|moto,motocicletta|aereo
autobus,bus|treno|camion|barca|semaforo|idrante|segnale di stop|parchimetro|panchina|uccello|gatto|cane|cavallo|pecora
mucca|elefante|orso|zebra|giraffa|zaino|ombrello|borsa,borsetta|cravatta|valigia|frisbee|sci|snowboard|palla,pallone
aquilone|mazza da baseball|guanto da baseball|skateboard|tavola da surf|racchetta|bottiglia|calice|tazza,bicchiere
forchetta|coltello|cucchiaio|ciotola|banana|mela|panino|arancia|broccolo|carota|hot dog|pizza|ciambella|torta|sedia
divano|pianta,vaso con pianta|letto|tavolo|gabinetto,water|televisore,tv,televisione,monitor,schermo
portatile,computer,laptop,pc|mouse|telecomando|tastiera|telefono,cellulare,smartphone,telefonino|microonde|forno
tostapane|lavandino|frigorifero,frigo|libro|orologio|vaso|forbici,forbice|orsacchiotto,peluche|asciugacapelli,phon
spazzolino"""
NOMI = [nomi.split(",")[0] for nomi in re.split(r"[|\n]", _COCO)]  # per scriverli sullo schermo
OGGETTI = {nome: n for n, nomi in enumerate(re.split(r"[|\n]", _COCO)) for nome in nomi.split(",")}


def classe_di(nome):
    testo = re.sub(r"^(il|lo|la|l|un|uno|una|i|gli|le)\s+", "", semplifica(nome))
    return OGGETTI.get(testo)


# --- controllo dei parametri
def _numero(valore, nome, minimo, massimo):
    if isinstance(valore, str) and re.fullmatch(r"\s*\d+(\.\d+)?\s*", valore):
        valore = float(valore)  # a volte l'LLM scrive "50" tra virgolette
    if isinstance(valore, bool) or not isinstance(valore, (int, float)) or not math.isfinite(valore):
        raise Rifiutata(f"{nome} non è un numero: {valore!r}")
    if not minimo <= valore <= massimo:
        raise Rifiutata(f"{nome} = {valore:g}, ma deve stare tra {minimo} e {massimo}")
    return valore


def _scelta(valore, nome, ammessi):
    testo = semplifica(valore)
    if testo not in ammessi:
        raise Rifiutata(f"{nome} = {valore!r} non esiste; possibili: {', '.join(ammessi)}")
    return testo


def controlla(nome, argomenti):
    """Verifica nome e parametri. Restituisce i parametri ripuliti o solleva Rifiutata."""
    schema = next((f["function"]["parameters"] for f in FUNZIONI if f["function"]["name"] == nome), None)
    if schema is None:
        raise Rifiutata(f"la funzione {nome!r} non esiste")
    if not isinstance(argomenti, dict):
        raise Rifiutata("parametri illeggibili")
    argomenti = {k: v for k, v in argomenti.items() if v is not None}
    if estranei := set(argomenti) - set(schema["properties"]):
        raise Rifiutata(f"parametri sconosciuti: {', '.join(sorted(estranei))}")
    if mancanti := set(schema["required"]) - set(argomenti):
        raise Rifiutata(f"mancano: {', '.join(sorted(mancanti))}")

    if nome == "ruota":
        gradi = _numero(argomenti["gradi"], "gradi", 1, imp.GRADI_MAX)
        verso = _scelta(argomenti["direzione"], "direzione", ("destra", "sinistra"))
        return {"gradi": gradi if verso == "destra" else -gradi}
    if nome == "muovi":
        return {
            "direzione": _scelta(argomenti["direzione"], "direzione", tuple(DIREZIONI)),
            "cm": _numero(argomenti["distanza_cm"], "distanza (cm)", imp.DISTANZA_MIN, imp.DISTANZA_MAX),
            "velocita": _numero(argomenti.get("velocita_cm_s", imp.VELOCITA_NORMALE),
                                "velocità (cm/s)", imp.VELOCITA_MIN, imp.VELOCITA_MAX),
        }
    if nome == "gira_intorno":
        verso = _scelta(argomenti.get("direzione", "destra"), "direzione", ("destra", "sinistra"))
        p = {"gradi": _numero(argomenti.get("gradi", 360), "gradi", 30, imp.GRADI_MAX * 2),
             "verso": 1 if verso == "destra" else -1}
        if argomenti.get("nome"):
            classe = classe_di(argomenti["nome"])
            if classe is None:
                raise Rifiutata(f"YOLO non conosce {argomenti['nome']!r}")
            p.update(nome=str(argomenti["nome"]), classe=classe)
        return p
    if nome in ("cerca_oggetto", "segui_oggetto"):
        classe = classe_di(argomenti["nome"])
        if classe is None:
            raise Rifiutata(f"YOLO non conosce {argomenti['nome']!r}")
        return {"nome": str(argomenti["nome"]), "classe": classe}
    return {}


def controlla_situazione(nome, p, drone):
    """Controlli che dipendono da dove si trova il drone ADESSO."""
    if nome == "decolla":
        if drone.in_volo:
            raise Rifiutata("è già in volo")
        return
    if not drone.in_volo:
        raise Rifiutata("il drone è a terra: prima deve decollare")
    if nome == "muovi":
        d = DIREZIONI[p["direzione"]]
        quota = drone.quota + d[1] * p["cm"]
        if d[1] and not imp.QUOTA_MIN <= quota <= imp.QUOTA_MAX:
            raise Rifiutata(f"arriverebbe a {quota:.0f} cm da terra (consentiti {imp.QUOTA_MIN}-{imp.QUOTA_MAX})")
        a = math.radians(drone.angolo)
        x = drone.x + (d[2] * math.sin(a) + d[3] * math.cos(a)) * p["cm"]
        y = drone.y + (d[2] * math.cos(a) - d[3] * math.sin(a)) * p["cm"]
        dopo = math.hypot(x, y)
        # Se è già fuori dal raggio, può solo tornare più vicino.
        if dopo > imp.RAGGIO_MAX and dopo > math.hypot(drone.x, drone.y):
            raise Rifiutata(f"arriverebbe a {dopo:.0f} cm dal decollo (massimo {imp.RAGGIO_MAX})")


class Esecutore:
    """Esegue in ordine le azioni proposte. Alla prima che non va, si ferma."""

    def __init__(self, drone, occhi, stampa=print):
        self.drone, self.occhi, self._stampa = drone, occhi, stampa
        self._ultima = None  # l'ultima cosa cercata o seguita: serve per "giraci intorno"

    @staticmethod
    def _in_ordine(azioni):
        """"Seguilo e giraci intorno": prima il giro (che già lo segue), poi resta a seguirlo."""
        azioni = list(azioni)
        for i in range(len(azioni) - 1):
            (n1, p1), (n2, p2) = azioni[i], azioni[i + 1]
            if n1.startswith("segui_") and n2 == "gira_intorno":
                classe = p1.get("classe", 0)
                if p2.get("classe", classe) == classe:
                    giro = {**p2, "classe": classe, "nome": p1.get("nome", "persona"), "continua": True}
                    azioni[i], azioni[i + 1] = (n2, giro), (n1, p1)
        return azioni

    def prosegue(self, chiamate):
        """Vero se l'ordine è girare intorno a ciò che si sta già seguendo: non bisogna lasciarlo andare."""
        if not chiamate or chiamate[0][0] != "gira_intorno" or not self.occhi.segue_classe(self._ultima):
            return False
        nome = (chiamate[0][1] or {}).get("nome")
        return not nome or classe_di(nome) == self._ultima

    def esegui(self, chiamate, permesso):
        if len(chiamate) > imp.AZIONI_MAX:
            self._stampa(f"RIFIUTATO: {len(chiamate)} azioni in una frase, massimo {imp.AZIONI_MAX}")
            return False
        try:  # prima si controllano TUTTE: se una è assurda, la frase è stata capita male
            pronte = self._in_ordine((n, controlla(n, a)) for n, a in chiamate)
            if any(n.startswith("segui_") for n, _ in pronte[:-1]):
                raise Rifiutata("seguire dura finché non la fermi: può essere solo l'ultima")
        except Rifiutata as e:
            self._stampa(f"RIFIUTATO (non eseguo niente): {e}")
            return False
        try:
            return all(self._una(nome, p, permesso) for nome, p in pronte)
        finally:
            self.occhi.riposa()

    def _una(self, nome, p, permesso):
        try:
            controlla_situazione(nome, p, self.drone)
        except Rifiutata as e:
            self._stampa(f"RIFIUTATO {nome}: {e}")
            return False
        self._stampa(f"> {nome} {p or ''}")
        if not getattr(self, f"_{nome}")(p, permesso):
            self._stampa(f"  {nome}: interrotto o non riuscito")
            return False
        return True

    def _decolla(self, p, permesso):
        return self.drone.decolla(permesso)

    def _atterra(self, p, permesso):
        return self.drone.atterra(permesso)

    def _ruota(self, p, permesso):
        return self.drone.ruota(p["gradi"], permesso)

    def _muovi(self, p, permesso):
        return self.drone.muovi(p["direzione"], p["cm"], p["velocita"], permesso)

    def _cerca_oggetto(self, p, permesso):
        """Gira lentamente su se stesso finché YOLO vede l'oggetto in 3 delle ultime 5 immagini."""
        self._ultima = p["classe"]
        self.occhi.concentrati(p["classe"])
        inizio, angolo = self.drone.ora(), self.drone.angolo
        trovato = lambda: self.occhi.visto_spesso(p["classe"], inizio) >= 3
        v = imp.VELOCITA_ROTAZIONE / 2
        fine = inizio + 1  # prima si guarda: se è già qui davanti non serve girarsi
        while not trovato() and self.drone.valido(permesso) and self.drone.ora() < fine:
            self.drone.dormi(0.02)
        continua = lambda: not trovato() and abs(self.drone.angolo - angolo) < 360
        if not self.drone.mantieni((v, 0, 0, 0), 2 * 360 / v, permesso, finche=continua):
            return False
        if trovato():
            self._stampa(f"  trovato: {p['nome']} ({self.occhi.dove(p['classe'])})")
            return True
        self._stampa(f"  {p['nome']}: non trovato dopo un giro completo")
        return False

    def _segui_persona(self, p, permesso):
        self._ultima = 0
        if self.occhi.segue_classe(0):  # dopo un giro: è ancora lei, non se ne sceglie un'altra
            return True
        return self.occhi.inizia_a_seguire(permesso)

    def _segui_oggetto(self, p, permesso):
        self._ultima = p["classe"]
        if self.occhi.segue_classe(p["classe"]):
            return True
        return self.occhi.inizia_a_seguire(permesso, p["classe"])

    def _gira_intorno(self, p, permesso):
        classe = p.get("classe", self._ultima)
        if classe is None:
            self._stampa("  intorno a che cosa? Dimmi il nome dell'oggetto")
            return False
        continua = p.get("continua")
        if self.occhi.segue_classe(classe):
            self._ultima, continua = classe, True
        elif not (self._cerca_oggetto({"nome": NOMI[classe], "classe": classe}, permesso)
                  and self.occhi.inizia_a_seguire(permesso, classe)):
            return False
        fatto = self.occhi.gira_intorno(permesso, p["gradi"], p["verso"])
        if not continua:
            self.occhi.smetti()
        return fatto

"""L'LLM: trasforma una frase in una lista di funzioni da chiamare (tool calling).

Parla con Ollama, un programma che gira su questo stesso PC (127.0.0.1).

Un trucco importante. qwen3:4b "ragiona ad alta voce" prima di rispondere, anche
se gli si chiede di non farlo: oltre 35 secondi a frase. Perciò scriviamo noi
l'inizio della sua risposta, con il ragionamento già chiuso e la prima
<tool_call> già aperta: a lui resta solo da completare la chiamata.
Per questo si usa "raw" (testo grezzo) nel formato di Qwen, invece dei "tools" di Ollama.
"""
import json
import re
import time
import urllib.error
import urllib.request

import impostazioni as imp

from .azioni import FUNZIONI, _funzione

RISPONDI = _funzione("rispondi", "Da usare SOLO se la richiesta non riguarda il drone.",
                     {"testo": {"type": "string", "description": "Risposta breve in italiano"}}, ["testo"])

ISTRUZIONI = """Sei il pilota di un piccolo drone. Traduci la richiesta dell'utente in chiamate alle funzioni.
Regole:
- Chiama solo le funzioni richieste, nell'ordine in cui l'utente le dice. Non aggiungere passi, nemmeno il decollo.
- Riporta i numeri esatti dell'utente, anche se sembrano troppo grandi. 1 metro = 100 cm, mezzo metro = 50 cm.
- "gira" o "ruota" = ruota. "vai", "spostati", "sali", "scendi" = muovi. Mezzo giro = 180 gradi.
- "gira intorno a" una cosa, "giraci intorno", "fai un giro attorno" = gira_intorno, MAI ruota. Senza nome se l'utente non lo dice.
- "cerca", "trova" o "dov'è" una cosa = cerca_oggetto.
- "seguimi" o "segui quella persona" = segui_persona. Per tutto il resto (cose, animali) = segui_oggetto.
- Se manca la distanza usa 50 cm. Se mancano i gradi usa 90.
- Se la richiesta non riguarda il drone, chiama solo rispondi con una frase breve in italiano."""

# Esempi: senza, il modello si fermava alla prima azione di una frase con più passi.
ESEMPI = [
    ("sali di 40 cm e poi fai mezzo giro a destra", [
        ("muovi", {"direzione": "su", "distanza_cm": 40}), ("ruota", {"direzione": "destra", "gradi": 180})]),
    ("chi ha vinto la partita?", [("rispondi", {"testo": "Non lo so, posso solo pilotare il drone."})]),
    ("trova lo zaino e seguilo", [("cerca_oggetto", {"nome": "zaino"}), ("segui_oggetto", {"nome": "zaino"})]),
    ("fai un giro attorno alla sedia", [("gira_intorno", {"nome": "sedia"})]),
    ("decolla", [("decolla", {})]),
]
APERTURA = "<think>\n\n</think>\n\n<tool_call>\n"


class ErroreLLM(Exception):
    pass


def _in_json(x):
    return json.dumps(x, ensure_ascii=False)


def _turno(ruolo, testo):
    return f"<|im_start|>{ruolo}\n{testo}<|im_end|>\n"


def _inizio():
    funzioni = "\n".join(map(_in_json, [*FUNZIONI, RISPONDI]))
    sistema = (
        f"{ISTRUZIONI}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{funzioni}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    testo = _turno("system", sistema)
    for frase, chiamate in ESEMPI:
        blocchi = "\n".join(f"<tool_call>\n{_in_json({'name': n, 'arguments': a})}\n</tool_call>" for n, a in chiamate)
        testo += _turno("user", frase) + _turno("assistant", f"<think>\n\n</think>\n\n{blocchi}")
    return testo


INIZIO = _inizio()  # sempre uguale: Ollama lo rilegge solo la prima volta


def leggi_chiamate(testo):
    """Dal testo dell'LLM alla lista (nome, argomenti). Se il formato non è perfetto, errore."""
    resto = re.sub(r"<tool_call>\s*(.*?)\s*</tool_call>", "", testo, flags=re.S).strip()
    if resto:
        raise ErroreLLM(f"RIFIUTATO: risposta dell'LLM illeggibile: {resto[:80]!r}")
    chiamate = []
    for blocco in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", testo, flags=re.S):
        try:
            c = json.loads(blocco)
            chiamate.append((c["name"], c["arguments"]))
        except (ValueError, KeyError, TypeError) as e:
            raise ErroreLLM(f"RIFIUTATO: chiamata dell'LLM illeggibile: {blocco[:80]!r}") from e
    return chiamate


class Cervello:
    def __init__(self, modello=None, thread=None):
        self.modello, self.thread = modello or imp.MODELLO_LLM, thread or imp.THREAD_LLM

    def _chiedi(self, dati, attesa):
        richiesta = urllib.request.Request(imp.OLLAMA + "/api/generate", json.dumps(dati).encode(),
                                           {"Content-Type": "application/json"})
        # ProxyHandler({}): mai passare da un proxy, resta tutto sul PC.
        apri = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        try:
            with apri(richiesta, timeout=attesa) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise ErroreLLM(f"Ollama: {e.read().decode(errors='replace')[:200]}") from e
        except OSError as e:
            raise ErroreLLM(f"Ollama non risponde ({e}). È avviato?") from e

    def interpreta(self, frase, attesa=60):
        """Restituisce (lista di (nome, argomenti), testo, misure)."""
        t0 = time.perf_counter()
        frase = re.sub(r"<[^>]*>", " ", frase)[:300]  # niente marcatori speciali dentro la frase
        r = self._chiedi({
            "model": self.modello, "raw": True, "stream": False,
            "prompt": INIZIO + _turno("user", frase) + "<|im_start|>assistant\n" + APERTURA,
            "keep_alive": "30m",  # resta in memoria tra una frase e l'altra
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 220, "num_thread": self.thread,
                        "stop": ["</think>", "<think>", "\n\n"]},  # finite le chiamate, a volte riprende a ragionare
        }, attesa)
        misure = {"secondi": time.perf_counter() - t0, "letti": r.get("prompt_eval_count", 0),
                  "scritti": r.get("eval_count", 0), "caricamento": r.get("load_duration", 0) / 1e9,
                  "lettura": r.get("prompt_eval_duration", 0) / 1e9, "scrittura": r.get("eval_duration", 0) / 1e9,
                  "troncata": r.get("done_reason") == "length"}
        if misure["troncata"]:
            return [], "", misure
        chiamate = leggi_chiamate("<tool_call>\n" + r.get("response", ""))
        testo = " ".join(str(a.get("testo", "")) for n, a in chiamate if n == "rispondi" and isinstance(a, dict))
        return [c for c in chiamate if c[0] != "rispondi"], testo, misure

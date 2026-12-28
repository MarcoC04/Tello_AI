"""Il percorso di una frase: parola di stop? -> LLM -> controlli -> drone."""
import queue
import threading
import time

from .azioni import e_uno_stop
from .cervello import ErroreLLM


class Stampante:
    """Scrive da un thread a parte.

    Su Windows, selezionare del testo nel terminale blocca chi sta scrivendo.
    Se scrivesse il thread di emergenza, si bloccherebbe anche lui.
    """

    def __init__(self):
        self._coda = queue.SimpleQueue()
        threading.Thread(target=self._scrivi, daemon=True).start()

    def __call__(self, testo):
        self._coda.put(str(testo))

    def _scrivi(self):
        while True:
            print(self._coda.get(), flush=True)

    def svuota(self, attesa=1.0):
        fine = time.perf_counter() + attesa
        while not self._coda.empty() and time.perf_counter() < fine:
            time.sleep(0.01)
        time.sleep(0.05)


class Assistente:
    def __init__(self, drone, occhi, cervello, esecutore, stampa=print):
        self._drone, self._occhi = drone, occhi
        self._cervello, self._esecutore, self._stampa = cervello, esecutore, stampa
        self._occupato = threading.Lock()
        self.stato = "pronto"

    def frase(self, testo, ascolto=0.0):
        """Non aspetta: il lavoro prosegue in un altro thread. `ascolto` = secondi spesi da Whisper."""
        testo = testo.strip()
        if not testo:
            return
        if e_uno_stop(testo):  # le parole di stop non passano dall'LLM
            self._drone.blocca()
            self._stampa(f'STOP (ho riconosciuto una parola di stop in "{testo}")')
            return
        if not self._occupato.acquire(blocking=False):
            self._stampa("Sto ancora lavorando: aspetta, oppure premi ESC.")
            return
        # Il permesso si prende ORA: uno stop premuto mentre l'LLM pensa lo annulla.
        permesso = self._drone.permesso
        threading.Thread(target=self._lavora, args=(testo, permesso, ascolto), daemon=True).start()

    def _lavora(self, testo, permesso, ascolto):
        try:
            self.stato = "l'LLM sta pensando"
            chiamate, risposta, m = self._cervello.interpreta(testo)
            voce = f"voce {ascolto:.1f} s + " if ascolto else ""
            self._stampa(f"[{voce}LLM {m['secondi']:.1f} s]")
            if not self._drone.valido(permesso):
                self._stampa("Risposta buttata: nel frattempo è arrivato uno stop.")
            elif m["troncata"]:
                self._stampa("RIFIUTATO: risposta dell'LLM incompleta.")
            elif not chiamate:
                self._stampa(f"LLM: {risposta or '(nessuna azione)'}")
            else:
                self.stato = "eseguo"
                if not self._esecutore.prosegue(chiamate):
                    self._occhi.smetti()
                self._esecutore.esegui(chiamate, permesso)
        except ErroreLLM as e:
            self._stampa(str(e))
        except Exception as e:  # un errore imprevisto non deve lasciare il drone in moto
            self._drone.blocca()
            self._stampa(f"ERRORE, mi fermo: {e!r}")
        finally:
            self.stato = "pronto"
            self._occupato.release()

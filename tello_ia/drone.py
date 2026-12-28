"""L'interfaccia comune a tutti i droni.

Il resto del programma conosce solo la classe Drone. Per cambiare drone si
cambia DRONE in impostazioni.py, senza toccare altro.

Il "permesso": chi vuole muovere il drone ne prende uno. Il tasto di emergenza
annulla tutti i permessi già dati, così un'azione rimasta a metà (o una risposta
dell'LLM arrivata tardi) non può far ripartire il drone dopo uno stop.
"""
import math
import threading
import time
from abc import ABC, abstractmethod
from typing import NamedTuple

import impostazioni as imp


class Comando(NamedTuple):
    """Velocità volute: gradi al secondo e cm al secondo. Ogni drone le traduce a modo suo."""
    rotazione: int = 0    # + destra (orario)   - sinistra
    salita: int = 0       # + su                - giù
    avanzamento: int = 0  # + avanti            - indietro
    laterale: int = 0     # + destra            - sinistra (senza ruotare)


FERMO = Comando()
DIREZIONI = {
    "avanti": (0, 0, 1, 0), "indietro": (0, 0, -1, 0),
    "destra": (0, 0, 0, 1), "sinistra": (0, 0, 0, -1),
    "su": (0, 1, 0, 0), "giu": (0, -1, 0, 0),
}


def limita(valori):
    """Ultimo controllo prima del drone: nessun comando può superare i limiti."""
    if not all(math.isfinite(v) for v in valori):  # calcolo andato male: fermi
        return FERMO
    massimi = (imp.MAX_ROTAZIONE, imp.MAX_SALITA, imp.MAX_AVANZAMENTO, imp.MAX_LATERALE)
    return Comando(*(round(max(-m, min(m, v))) for v, m in zip(valori, massimi)))


class Drone(ABC):
    batteria = temperatura = None  # li conoscono solo i droni con i sensori
    area = None                    # dove può volare (area.py), se si sa
    decora = None                  # il simulatore disegna una mappa sull'immagine

    def __init__(self, ora=time.perf_counter, dormi=time.sleep):
        # L'orologio si può sostituire: nei test il simulatore corre più del tempo vero.
        self.ora, self.dormi = ora, dormi
        self._chiave = threading.RLock()
        self._permesso = 0
        self.in_volo = False
        # Posizione STIMATA sommando i comandi (cm e gradi): è un'ipotesi, non una misura.
        self.x = self.y = self.quota = self.angolo = 0.0
        self._comando, self._da_quando = FERMO, self.ora()

    # --- permessi ed emergenza
    @property
    def permesso(self):
        return self._permesso

    def valido(self, permesso):
        return permesso is None or permesso == self._permesso

    def blocca(self):
        """STOP: annulla ogni azione in corso e resta fermo sul posto."""
        with self._chiave:
            self._permesso += 1
            self._applica(FERMO)

    def atterra_subito(self):
        with self._chiave:
            self.blocca()
            self._concludi_volo(self._atterra)

    def spegni_motori(self):
        """Ultima risorsa: il drone CADE."""
        with self._chiave:
            self.blocca()
            self._concludi_volo(self._spegni)

    # --- comandi di velocità
    def comanda(self, comando, permesso=None):
        with self._chiave:
            if not self.valido(permesso):
                return FERMO
            return self._applica(limita(comando))

    def ferma(self):
        with self._chiave:
            self._applica(FERMO)

    def sorveglia(self):
        """Da chiamare spesso. Se chi comanda si è bloccato, ferma il drone."""
        with self._chiave:
            vecchio = self.ora() - self._da_quando > imp.SECONDI_UOMO_MORTO
            if vecchio and self._comando != FERMO:
                self._applica(FERMO)

    def _applica(self, c):
        self._aggiorna_stima()
        if self.in_volo:  # mai oltre le quote consentite, chiunque lo chieda
            sotto, sopra = self.quote_permesse()
            if (self.quota >= sopra and c.salita > 0) or (self.quota <= sotto and c.salita < 0):
                c = c._replace(salita=0)
        self._comando = c
        self._invia(c)
        return c

    def quote_permesse(self):
        return imp.QUOTA_MIN, imp.QUOTA_MAX

    def _aggiorna_stima(self):
        ora = self.ora()
        dt, self._da_quando = ora - self._da_quando, ora
        c = self._comando
        if not self.in_volo or c == FERMO:
            return
        a = math.radians(self.angolo)
        self.x += (c.avanzamento * math.sin(a) + c.laterale * math.cos(a)) * dt
        self.y += (c.avanzamento * math.cos(a) - c.laterale * math.sin(a)) * dt
        self.quota += c.salita * dt
        self.angolo += c.rotazione * dt

    # --- azioni complete: True se finite, False se interrotte
    def decolla(self, permesso=None):
        with self._chiave:
            if not self.valido(permesso):
                return False
            self._decolla()
            self.in_volo, self.quota = True, imp.QUOTA_DECOLLO
            self.x = self.y = self.angolo = 0.0
            self._da_quando = self.ora()
        return self._aspetta(imp.SECONDI_DECOLLO, permesso)

    def atterra(self, permesso=None):
        with self._chiave:
            if not self.valido(permesso):
                return False
            self._applica(FERMO)
            self._concludi_volo(self._atterra)
        return True

    def _concludi_volo(self, come):
        come()
        self.in_volo, self.quota = False, 0.0

    def ruota(self, gradi, permesso=None):
        v = imp.VELOCITA_ROTAZIONE
        return self.mantieni((math.copysign(v, gradi), 0, 0, 0), abs(gradi) / v, permesso)

    def muovi(self, direzione, cm, velocita, permesso=None):
        return self.mantieni([k * velocita for k in DIREZIONI[direzione]], cm / velocita, permesso)

    def mantieni(self, comando, secondi, permesso=None, finche=lambda: True):
        """Tiene un comando per un certo tempo, ricontrollando lo stop 50 volte al secondo.

        Il Tello avrebbe comandi come "forward 50", ma una volta partiti sono
        difficili da interrompere. Così invece ci si può fermare in ogni momento.
        """
        fine = self.ora() + secondi
        while self.ora() < fine and finche():
            with self._chiave:
                if not self.valido(permesso):
                    return False
                self._applica(limita(comando))
            self.dormi(min(0.02, max(0, fine - self.ora())))
        self.comanda(FERMO, permesso)
        return self.valido(permesso)

    def _aspetta(self, secondi, permesso):
        fine = self.ora() + secondi
        while self.ora() < fine and self.valido(permesso):
            self.dormi(0.02)
        return self.valido(permesso)

    def chiudi(self):
        with self._chiave:
            self.blocca()
            if self.in_volo:
                self._concludi_volo(self._atterra)

    # --- ciò che ogni drone deve saper fare
    @abstractmethod
    def _invia(self, comando):
        """Manda al drone un comando di velocità già controllato."""

    @abstractmethod
    def _decolla(self): ...

    def video(self, indice=0):
        """Da dove arrivano le immagini: webcam, telecamera simulata o telecamera del Tello."""
        raise NotImplementedError

    @abstractmethod
    def _atterra(self): ...

    @abstractmethod
    def _spegni(self): ...


def descrivi(c):
    parti = []
    if c.rotazione:
        parti.append(f"ruota a {'destra' if c.rotazione > 0 else 'sinistra'} {abs(c.rotazione)}")
    if c.salita:
        parti.append(f"{'sali' if c.salita > 0 else 'scendi'} {abs(c.salita)}")
    if c.avanzamento:
        parti.append(f"{'avanti' if c.avanzamento > 0 else 'indietro'} {abs(c.avanzamento)}")
    if c.laterale:
        parti.append(f"spostati a {'destra' if c.laterale > 0 else 'sinistra'} {abs(c.laterale)}")
    return ", ".join(parti) or "FERMO (0, 0, 0)"


class DroneFinto(Drone):
    """Non vola: stampa. Al massimo 4 righe al secondo, ma ogni fermata si vede subito."""

    def __init__(self, stampa=print):
        super().__init__()
        self._stampa = lambda testo: stampa(f"[drone finto] {testo}")
        self._ultimo, self._quando = None, 0.0

    def _invia(self, comando):
        ora = self.ora()
        if comando == self._ultimo:
            return
        if comando != FERMO and self._ultimo != FERMO and ora - self._quando < 0.25:
            return
        self._stampa(descrivi(comando))
        self._ultimo, self._quando = comando, ora

    def _decolla(self):
        self._stampa("DECOLLO")

    def _atterra(self):
        self._stampa("ATTERRAGGIO")

    def _spegni(self):
        self._stampa("MOTORI SPENTI (un drone vero cadrebbe)")

    def video(self, indice=0):
        from .camera import Webcam
        return Webcam(indice)


def crea_drone(stampa=print):
    if imp.DRONE == "finto":
        return DroneFinto(stampa)
    if imp.DRONE == "simulatore":
        from .drone_sdk import crea_simulatore
        return crea_simulatore(stampa)
    if imp.DRONE == "tello":
        from .drone_sdk import crea_tello
        return crea_tello(stampa)
    raise ValueError(f'DRONE = "{imp.DRONE}" non esiste: usa finto, simulatore o tello.')

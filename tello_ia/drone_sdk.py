"""Il drone che parla la lingua del Tello: simulatore e Tello vero, STESSO codice.

tellosim (simulatore) e djitellopy (Tello vero) offrono le stesse funzioni. Qui
sotto quindi non c'è scritto quale dei due si usa: lo decide crea_drone().

Tre differenze rispetto al drone finto:
  1. le velocità richieste (cm/s e gradi/s) vanno tradotte nei comandi "rc" del Tello,
     che sotto un certo valore non fanno niente;
  2. altezza e direzione non si stimano: si leggono dai sensori;
  3. nessuna funzione aspetta con la chiave in mano: altrimenti ESC resterebbe in coda.
"""
import math
import time

import impostazioni as imp

from .drone import FERMO, Drone

ATTESA_OK = 20.0        # secondi massimi per il decollo
RINNOVO = 0.1           # ogni quanto si ripete l'ultimo comando: i pacchetti Wi-Fi si perdono
INERZIA = 0.75          # secondi che il drone impiega a raggiungere una velocità orizzontale
RITORNO = 0.6           # a 10 cm dal suo punto, il drone ci torna a 6 cm/s
RITORNO_MAX = 12        # cm/s
SENSORI_VECCHI = 1.0    # senza notizie da così tanto, il collegamento è considerato perso


def in_rc(velocita, taratura):
    """Da cm/s (o gradi/s) al comando rc: si salta la zona in cui il drone non reagisce."""
    guadagno, zona_morta, massimo = taratura
    if abs(velocita) < 1:
        return 0
    rc = min(massimo, round(zona_morta + abs(velocita) / guadagno))
    return rc if velocita > 0 else -rc


class DroneSDK(Drone):
    def __init__(self, tello, stampa=print, ora=time.perf_counter, dormi=time.sleep, nome="tello"):
        super().__init__(ora, dormi)
        self._tello, self._nome = tello, nome
        self._stampa = lambda testo: stampa(f"[{nome}] {testo}")
        self._stato, self._stato_quando = None, -1e9
        self._yaw = None             # ultimo valore del sensore, per contare i giri interi
        self._sospeso = True         # a terra, in decollo o in atterraggio: niente rc
        self._ripeti = []            # comandi importanti da rispedire: (quando, testo)
        self._inviato_quando = -1e9
        self._a_terra_da = None
        self._avvisi = set()
        # Il punto dove il drone DOVREBBE essere: si sposta con i comandi ricevuti. La
        # differenza dalla posizione misurata è lo scivolamento, e viene corretta.
        self._tiene = False
        self._meta = [0.0, 0.0]
        self._meta_v = [0.0, 0.0]
        self._meta_quando = self.ora()
        self._meta_quota = 0.0
        self._lontano_da = None
        self.prima_del_decollo = lambda: None

    # --- collegamento
    def collega(self):
        self._tello.connect()
        self._tello.streamon()
        self._leggi_sensori()
        self._stampa(f"collegato, batteria {self.batteria}%")

    def video(self, _indice=0):
        from .camera import VideoTello
        return VideoTello(self._tello)

    # --- sensori
    @property
    def batteria(self):
        return (self._stato or {}).get("bat")

    @property
    def temperatura(self):
        return (self._stato or {}).get("temph")

    @property
    def collegato(self):
        return self.ora() - self._stato_quando < SENSORI_VECCHI

    def _leggi_sensori(self):
        s = self._tello.get_current_state()
        if not s or s is self._stato:  # ogni messaggio del drone è un dizionario nuovo
            return
        dt = min(0.5, self.ora() - self._stato_quando)
        self._stato, self._stato_quando = s, self.ora()
        if self.in_volo and s.get("vgx") is not None and s.get("vgy") is not None:
            # Velocità misurate, in dm/s, rispetto alla direzione che aveva al decollo.
            self.y += s["vgx"] * 10 * dt
            self.x += s["vgy"] * 10 * dt
        yaw = s.get("yaw")
        if yaw is not None:
            if self._yaw is not None:  # da 179 a -179 sono 2 gradi, non 358
                self._angolo_vero += (yaw - self._yaw + 180) % 360 - 180
            self._yaw = yaw
        tof = s.get("tof")
        if tof is not None and tof < 400:  # oltre, il sensore non vede il pavimento
            self._quota_vera = max(0, tof - 10)  # a terra segna 10
        self.angolo = self._angolo_vero - self._angolo_decollo
        self.quota = self._quota_vera

    _angolo_vero = 0.0
    _quota_vera = 0.0
    _angolo_decollo = 0.0

    def _aggiorna_stima(self):
        # x e y: somma delle velocità misurate. Meglio dei comandi, ma l'errore cresce col tempo.
        self._da_quando = self.ora()
        self._leggi_sensori()

    def quote_permesse(self):
        # Il drone ha inerzia: si smette di salire o scendere un po' prima del limite.
        return imp.QUOTA_MIN + 5, imp.QUOTA_MAX - 12

    # --- restare al proprio posto
    def _nel_mondo(self, avanti, destra):
        a = math.radians(self.angolo)
        return avanti * math.sin(a) + destra * math.cos(a), avanti * math.cos(a) - destra * math.sin(a)

    def _limita_raggio(self, c):
        """Vicino al limite toglie solo la parte del movimento che allontana dal decollo, o che porta contro un muro."""
        if self.area and self.in_volo:
            v = self._nel_mondo(c.avanzamento, c.laterale)
            vx, vy = self.area.limita(self.x, self.y, self.quota, *v)
            if (vx, vy) == v or not (any(c) or self._tiene):
                return c
            a = math.radians(self.angolo)
            return c._replace(avanzamento=vx * math.sin(a) + vy * math.cos(a), laterale=vx * math.cos(a) - vy * math.sin(a))
        r = math.hypot(self.x, self.y)
        if r < imp.RAGGIO_MAX - 20 or not (c.avanzamento or c.laterale):
            return c
        vx, vy = self._nel_mondo(c.avanzamento, c.laterale)
        fuori = (vx * self.x + vy * self.y) / r
        if fuori <= 0:
            return c
        vx, vy = vx - fuori * self.x / r, vy - fuori * self.y / r
        a = math.radians(self.angolo)
        return c._replace(avanzamento=vx * math.sin(a) + vy * math.cos(a), laterale=vx * math.cos(a) - vy * math.sin(a))

    def _riparti_da_qui(self):
        self._meta, self._meta_v, self._meta_quando = [self.x, self.y], [0.0, 0.0], self.ora()
        self._meta_quota = self.quota

    def _correggi(self, c):
        """Aggiunge al comando la spinta per tornare dove il drone dovrebbe essere."""
        ora = self.ora()
        dt, self._meta_quando = min(0.2, ora - self._meta_quando), ora
        voluta = self._nel_mondo(c.avanzamento, c.laterale)
        for i in (0, 1):  # anche il punto si muove con l'inerzia del drone
            self._meta_v[i] += (voluta[i] - self._meta_v[i]) * min(1, dt / INERZIA)
            self._meta[i] += self._meta_v[i] * dt
        if not (self._tiene and imp.TIENI_POSIZIONE.get(imp.DRONE, True) and self.collegato):
            return c
        if c.salita:
            self._meta_quota = self.quota
        elif abs(manca := self._meta_quota - self.quota) > 4:
            c = c._replace(salita=max(-8, min(12, manca)))
        ex, ey = self._meta[0] - self.x, self._meta[1] - self.y
        distanza = math.hypot(ex, ey)
        if distanza > 60:
            self._lontano_da = self._lontano_da or ora
            if ora - self._lontano_da > 3:  # la correzione non funziona: meglio non insistere
                self._tiene = False
                self._stampa("non riesco a tenere la posizione: smetto di correggerla")
                return c
        else:
            self._lontano_da = None
        if distanza < 3:
            return c
        forza = min(RITORNO_MAX, distanza * RITORNO) / distanza
        a = math.radians(self.angolo)
        vx, vy = ex * forza, ey * forza
        avanti, destra = vx * math.sin(a) + vy * math.cos(a), vx * math.cos(a) - vy * math.sin(a)
        # Avanti e di lato insieme il Tello perde quota: si corregge un verso per volta.
        if c.laterale and not c.avanzamento:
            avanti = 0 if abs(avanti) < 6 else avanti
        elif c.avanzamento and not c.laterale:
            destra = 0 if abs(destra) < 6 else destra
        elif abs(avanti) > abs(destra):
            destra = 0
        else:
            avanti = 0
        return c._replace(avanzamento=c.avanzamento + avanti, laterale=c.laterale + destra)

    def blocca(self):
        # Dopo uno STOP si spedisce zero e basta: nessuna correzione automatica.
        with self._chiave:
            self._tiene = False
            super().blocca()

    def comanda(self, comando, permesso=None):
        with self._chiave:
            if self.in_volo and self.valido(permesso) and any(comando) and not self._tiene:
                self._riparti_da_qui()
                self._lontano_da, self._tiene = None, True
            return super().comanda(comando, permesso)

    # --- invio
    def _invia(self, c):
        if self._sospeso:
            return
        c = self._correggi(self._limita_raggio(c))
        if self.area and self.in_volo and (c.salita < 0 or any(c)):
            manca = self.area.quota_minima(self.x, self.y, self.quota) - self.quota
            if manca > 0:
                c = c._replace(salita=max(c.salita, min(15, round(manca))))
        rc = [in_rc(c.laterale, imp.TARATURA["orizzontale"]), in_rc(c.avanzamento, imp.TARATURA["orizzontale"]),
              in_rc(c.salita, imp.TARATURA["su" if c.salita > 0 else "giu"]),
              in_rc(c.rotazione, imp.TARATURA["rotazione"])]
        self._tello.send_rc_control(*rc)
        self._inviato_quando = self.ora()

    def _manda(self, testo, ripetizioni=0, ogni=0.1):
        """Spedisce senza aspettare. Se il pacchetto si perde, lo rispedisce sorveglia()."""
        self._tello.send_command_without_return(testo)
        ora = self.ora()
        self._ripeti = [(ora + ogni * (i + 1), testo) for i in range(ripetizioni)]

    def _decolla(self):
        self._sospeso = True
        self._a_terra_da = None
        self._risposte().clear()
        self._manda("takeoff")

    def _atterra(self):
        # Prima ferma il drone, poi "land"; ripetuto finché i sensori dicono "a terra".
        if not self._sospeso:
            self._invia(FERMO)
        self._sospeso = True
        self._manda("land", ripetizioni=8, ogni=1.5)

    def _spegni(self):
        self._sospeso = True
        self._manda("emergency", ripetizioni=5, ogni=0.05)

    def _risposte(self):
        return self._tello.get_own_udp_object()["responses"]

    def _prossima_risposta(self):
        r = self._risposte()
        if not r:
            return ""
        r = r.pop(0)
        return (r.decode("utf-8", "replace") if isinstance(r, bytes) else str(r)).lower()

    # --- azioni complete
    def decolla(self, permesso=None):
        if not self.in_volo:
            self.prima_del_decollo()
        with self._chiave:
            if not self.valido(permesso):
                return False
            self._leggi_sensori()
            if not self.collegato:
                self._stampa("non arrivano notizie dal drone: non decollo")
                return False
            if (self.batteria or 0) < imp.BATTERIA_DECOLLO:
                self._stampa(f"batteria al {self.batteria}%: troppo bassa per decollare")
                return False
            self._decolla()
            self.in_volo = True  # da subito: F9 e F12 devono funzionare anche durante la salita
            self.x = self.y = 0.0
            self._angolo_decollo, self.angolo = self._angolo_vero, 0.0
            self._da_quando = self.ora()
        inizio = self.ora()
        while self.ora() - inizio < ATTESA_OK:
            self.dormi(0.02)
            with self._chiave:
                if not self.in_volo:  # atterrato o spento durante la salita
                    return False
                self._aggiorna_stima()
                risposta, passati = self._prossima_risposta(), self.ora() - inizio
                if "error" in risposta and self.quota < 15:
                    self.in_volo = False
                    self._stampa("il drone ha rifiutato il decollo")
                    return False
                # Se l'"ok" si è perso nel Wi-Fi, dopo 9 secondi bastano i sensori.
                if "ok" in risposta or (passati > 9 and self.collegato and self.quota > 40):
                    self._sospeso = False
                    self._riparti_da_qui()
                    self._tiene = self.valido(permesso)
                    self._applica(FERMO)
                    return self.valido(permesso)
        self._stampa("decollo non riuscito: atterro")
        self.atterra_subito()
        return False

    def atterra(self, permesso=None):
        if not super().atterra(permesso):
            return False
        return self._aspetta_terra()

    def _aspetta_terra(self, secondi=15):
        fine, giu_da = self.ora() + secondi, None
        while self.ora() < fine:
            with self._chiave:
                self._leggi_sensori()
                giu = self.collegato and self._quota_vera < 5
                giu_da = (giu_da or self.ora()) if giu else None
                if giu and self.ora() - giu_da > 1:
                    return True
            self.dormi(0.02)
        self._stampa("non ho la conferma dell'atterraggio: controlla il drone")
        return False

    def ruota(self, gradi, permesso=None):
        """Gira guardando la bussola, e rallenta prima di arrivare."""
        partenza = self.angolo
        return self._raggiungi(
            lambda: partenza + gradi - self.angolo, tolleranza=3, frenata=0.9, minimo=5, calma=1.2,
            massimo=lambda _: imp.VELOCITA_ROTAZIONE, comando=lambda v: (v, 0, 0, 0),
            limite=abs(gradi) / imp.VELOCITA_ROTAZIONE * 2 + 10, permesso=permesso)

    def muovi(self, direzione, cm, velocita, permesso=None):
        if direzione in ("su", "giu"):
            sotto, sopra = self.quote_permesse()
            arrivo = max(sotto, min(sopra, self.quota + (cm if direzione == "su" else -cm)))
            return self._raggiungi(
                lambda: arrivo - self.quota, tolleranza=4, frenata=0.8, minimo=3, calma=0.6,
                massimo=lambda e: velocita if e > 0 else min(velocita, imp.MAX_DISCESA),
                comando=lambda v: (0, v, 0, 0), limite=cm / 2 + 10, permesso=permesso)
        # Il punto da raggiungere avanza a tempo; il drone lo insegue con la posizione stimata.
        return super().muovi(direzione, cm, velocita, permesso) and self._aspetta(2.5, permesso)

    def _raggiungi(self, manca, tolleranza, frenata, minimo, calma, massimo, comando, limite, permesso):
        """Si avvicina al valore voluto leggendo i sensori. Finisce quando ci resta per `calma` secondi."""
        fine, fermo_da = self.ora() + limite, None
        while self.ora() < fine:
            with self._chiave:
                if not self.valido(permesso):
                    return False
                self._aggiorna_stima()
                if not self.collegato:
                    self._applica(FERMO)
                    self._stampa("sensori muti: interrompo il movimento")
                    return False
                e = manca()
                if abs(e) <= tolleranza:
                    v, fermo_da = 0, fermo_da or self.ora()
                    if self.ora() - fermo_da > calma:
                        self._applica(FERMO)
                        return True
                else:
                    v, fermo_da = min(massimo(e), max(minimo, abs(e) * frenata)) * (1 if e > 0 else -1), None
                self.comanda(comando(v), permesso)
            self.dormi(0.02)
        self.comanda(FERMO, permesso)
        self._stampa("non sono riuscito a completare il movimento in tempo")
        return False

    # --- sorveglianza: 100 volte al secondo, dal thread di emergenza
    def sorveglia(self):
        super().sorveglia()
        with self._chiave:
            ora = self.ora()
            self._leggi_sensori()
            if self._ripeti and ora >= self._ripeti[0][0]:
                _, testo = self._ripeti.pop(0)
                if testo == "land" and self.collegato and self._quota_vera < 5:
                    self._ripeti = []
                else:
                    self._tello.send_command_without_return(testo)
            if not self.in_volo or self._sospeso:
                return
            # Ripetere anche "fermo" serve: dopo 15 s di silenzio il Tello atterra da solo.
            if ora - self._inviato_quando >= RINNOVO:
                self._invia(self._comando)
            if not self.collegato:
                self._avvisa_una("muto", "ATTENZIONE: non arrivano più notizie dal drone, mi fermo")
                return
            self._avvisi.discard("muto")
            if self._quota_vera >= 3:
                self._a_terra_da = None
            else:
                self._a_terra_da = self._a_terra_da or ora
                if ora - self._a_terra_da > 1.5:
                    self._stampa("il drone è a terra (urto o caduta?): motori fermi")
                    self.atterra_subito()
                    return
            if self.batteria is not None and self.batteria <= imp.BATTERIA_ATTERRA:
                self._stampa(f"batteria al {self.batteria}%: ATTERRO")
                self.atterra_subito()

    def _avvisa_una(self, quale, testo):
        if quale not in self._avvisi:
            self._avvisi.add(quale)
            self.blocca()
            self._stampa(testo)

    def chiudi(self):
        super().chiudi()
        if self._ripeti:  # stava atterrando: non chiudere il programma a metà discesa
            fine = self.ora() + 12
            while self._ripeti and self.ora() < fine:
                self.sorveglia()
                self.dormi(0.02)
        self._tello.retry_count = 1
        try:
            self._tello.end()
        except Exception as e:  # il drone può essere già spento
            self._stampa(f"chiusura del collegamento: {e}")


def crea_simulatore(stampa=print, **opzioni):
    import logging

    from . import stanza  # aggiunge terze_parti ai percorsi
    from tellosim import Tello

    logging.getLogger("tellosim").setLevel(logging.ERROR)
    if imp.STANZA == "semplice":
        mondo = stanza.crea_stanza(imp.PERSONE, imp.SEME_PERSONE)
    else:
        from . import stanza3d
        mondo = stanza3d.crea(imp.STANZA, imp.PERSONE, imp.SEME_PERSONE)
    tello = Tello(world=mondo, model=imp.MODELLO_SIMULATORE, realtime=True, **opzioni)
    stanza.collega(mondo, tello.sim)
    drone = DroneSDK(tello, stampa, nome="simulatore")
    drone.area = stanza.area(mondo)

    def dopo_un_urto():
        """Dopo un urto il simulatore non controlla più le pareti: si riparte da capo."""
        sim = tello.sim
        if not sim.crash:
            return
        with sim.drone.lock:
            sim.drone.x, sim.drone.y, sim.drone.yaw = mondo.start
            sim.drone.z, sim.drone.mode, sim.drone.crash = 0.0, "ground", None
            sim._reported_crash = False
        drone.dormi(0.3)  # il tempo di ricevere i sensori aggiornati
        stampa("[simulatore] c'era stato un urto: riporto il drone al punto di partenza")

    drone.prima_del_decollo = dopo_un_urto
    drone.decora = lambda vista: stanza.disegna_mappa(vista, tello.sim)
    drone.collega()
    return drone


def crea_tello(stampa=print, indirizzo=None):
    """Il Tello VERO. Prima bisogna collegare il PC al Wi-Fi del drone (TELLO-XXXXXX)."""
    import logging

    from djitellopy import Tello, TelloException

    Tello.LOGGER.setLevel(logging.ERROR)           # altrimenti scrive ogni comando inviato
    Tello.TIME_BTW_RC_CONTROL_COMMANDS = -1        # di serie può scartare uno STOP troppo ravvicinato
    drone = DroneSDK(Tello(indirizzo) if indirizzo else Tello(), stampa, nome="TELLO VERO")
    if imp.AREA_VOLO:
        from .area import Area
        drone.area = Area(*imp.AREA_VOLO)
    try:
        drone.collega()
    except (TelloException, OSError) as e:
        raise RuntimeError(
            "Non trovo il Tello. Controlla che sia acceso, che il PC sia collegato al Wi-Fi TELLO-XXXXXX "
            f"e che il firewall di Windows permetta a Python di ricevere dati. ({e})") from e
    return drone

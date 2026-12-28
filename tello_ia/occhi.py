"""Ciò che il drone vede: oggetti per la ricerca, e la persona da inseguire."""
import math
import threading
from collections import deque
from dataclasses import replace

import impostazioni as imp

from .aspetto import ALTRO, LUI, Album
from .azioni import NOMI
from .controllo import CENTRO, FOCALE, Giro, GiroPersona, Inseguitore, distanza_persona
from .drone import FERMO, Comando
from .rilevatore import PERSONA, Rilevatore
from .tracciatore import SOGLIA_YOLO, Bersaglio, Tracciatore


def crea_occhi(drone, stampa=print):
    """Gli occhi adatti al drone scelto in impostazioni.py."""
    if not imp.INSEGUIMENTO_IA.get(imp.DRONE, False):
        return Occhi(drone, stampa)
    from .aspetto import Aspetto
    from .previsore import Previsore
    return Occhi(drone, stampa, aspetto=Aspetto(), previsore=Previsore())


SECONDI_ALTRI = 30    # per quanto si ricorda dov'erano le altre persone
SPAZIO_ALTRI = 180    # cm da tenere da loro seguendo una persona
SPAZIO_OGGETTI = 140  # e girando intorno a un oggetto fermo, dove il cerchio è più stretto


def _coperto(r, altri):
    """Vero se qualcuno più vicino copre più di un decimo di questo riquadro: il ritaglio mostrerebbe
    due persone. Più vicino = coi piedi più in basso nell'immagine."""
    area = max(1, (r.x2 - r.x1) * (r.y2 - r.y1))
    return any(max(0, min(r.x2, o.x2) - max(r.x1, o.x1)) * max(0, min(r.y2, o.y2) - max(r.y1, o.y1)) > 0.1 * area
               for o in altri if o is not r and o.y2 >= r.y2)


class Occhi:
    """Due modelli: nano per le persone, sempre attivo; small solo quando serve un oggetto."""

    def __init__(self, drone, stampa=print, rilevatore=None, rilevatore_oggetti=None,
                 aspetto=None, previsore=None):
        self._drone, self._stampa = drone, stampa
        self._yolo = rilevatore or Rilevatore(imp.MOTORE, imp.RISOLUZIONE, SOGLIA_YOLO, classi=None)
        self._yolo_oggetti = rilevatore_oggetti or rilevatore or Rilevatore(
            imp.MOTORE_OGGETTI, imp.RISOLUZIONE, SOGLIA_YOLO, classi=None, nome=imp.MODELLO_OGGETTI)
        self._bytetrack = self._nuovo_tracciatore()
        self._classe = PERSONA           # che cosa stiamo cercando o seguendo
        self._bersaglio = Bersaglio(imp.SECONDI_MEMORIA)
        self._inseguitore = Inseguitore("PID")
        self._chiave = threading.RLock()
        self._storia = deque(maxlen=30)  # (istante, oggetti sicuri) delle ultime immagini
        self._segue = None               # il permesso con cui stiamo inseguendo, o None
        self._altezza_vista = 0.0        # del bersaglio, l'ultima volta che si è visto
        # Le due reti per i bersagli che si muovono. Senza, appena il bersaglio sparisce ci si ferma.
        self._aspetto, self._previsore = aspetto, previsore
        self._album = Album()
        self._angoli = deque(maxlen=60)  # (istante, direzione del drone)
        self._album_quando = self._visto_quando = 0.0
        self._sospetti = {}              # numero -> immagini di fila con lo stesso giudizio
        self._certo = True               # l'abbiamo visto senza interruzioni: il numero è affidabile
        self._altri_dove = []            # (quando, x, y): dove si sono viste le altre persone
        self._verso = 1                  # da che parte cercare, se la previsione è scaduta
        self._cerca_da, self._girato = None, False
        self.previsto = None             # x prevista nell'immagine, da disegnare
        self.ricerca = None              # "prevedo dov'è" o "mi guardo intorno"
        self.giro = None                 # il giro intorno al bersaglio, se è in corso
        self._dimensioni, self._istante = (960, 720), None
        self.tracciati, self.oggetti = [], []

    @staticmethod
    def _nuovo_tracciatore(soglia=0.4):
        return Tracciatore(int(imp.SECONDI_MEMORIA * 30), soglia)

    def concentrati(self, classe):
        """Da ora cerca e traccia questa classe, con il modello adatto."""
        with self._chiave:
            if classe != self._classe:
                self._classe = classe
                self._bytetrack = self._nuovo_tracciatore(0.4 if classe == PERSONA else imp.SOGLIA_OGGETTI)
                self.tracciati = []

    def riposa(self):
        """Se non stiamo seguendo niente, torna al modello veloce."""
        with self._chiave:
            if self._segue is None:
                self.concentrati(PERSONA)

    @property
    def numero_seguito(self):
        return self._bersaglio.numero if self._segue is not None else None

    def guarda(self, foto, istante):
        """Da chiamare per ogni immagine nuova."""
        classe = self._classe
        tutti, _ = (self._yolo if classe == PERSONA else self._yolo_oggetti).rileva(foto)
        with self._chiave:
            if classe != self._classe:  # richiesta cambiata mentre YOLO lavorava: immagine da saltare
                return
            tracciati = self._bytetrack.aggiorna([o for o in tutti if o.classe == classe])
            dt = istante - self._istante if self._istante else 1 / 30
            self._istante, self._dimensioni = istante, (foto.shape[1], foto.shape[0])
            self.tracciati = tracciati
            self.oggetti = [o for o in tutti if o.sicurezza >= (0.4 if o.classe != classe or classe == PERSONA else imp.SOGLIA_OGGETTI)]
            self._storia.append((istante, self.oggetti))
            if self._segue is None:
                return
            if not self._drone.valido(self._segue):  # è stato premuto lo stop
                self._dimentica()
                return
            if classe == PERSONA and self._previsore:
                self._segui_con_ia(foto, istante, dt)
                return
            visto = (self._bersaglio.trova(tracciati, self._drone.ora()) or self._ritrova_nel_giro()
                     or self._riaggancia(classe))
            if visto:
                self._altezza_vista = visto.y2 - visto.y1
            comando = self._inseguitore.calcola(visto, self._dimensioni, dt)
            if self.giro and classe != PERSONA:
                self._ricorda_altri([o for o in self.oggetti if o.classe == PERSONA], self._drone.angolo, self._drone.ora())
            if self.giro and visto:
                comando = self.giro.correggi(comando, visto, self._dimensioni)
                self.ricerca = None
            elif self.giro and classe != PERSONA and (a_memoria := self.giro.a_memoria()):
                comando = a_memoria
                self.ricerca = "non lo riconosco: giro a memoria"
                self._bersaglio.aspetta(self._drone.ora())
            else:
                self.ricerca = None
            self._drone.comanda(self._prudente(comando), self._segue)
            if self._bersaglio.numero is None:
                self._stampa(f"Non vedo più: {NOMI[classe]}. Resto fermo; dimmi di nuovo cosa seguire.")
                self._dimentica()

    def _prudente(self, comando):
        """Mai addosso a una persona, che sia quella seguita o un'altra: vicina non si avanza, vicinissima si arretra.

        Da vicino la persona non sta tutta nell'immagine, quindi conta la larghezza: una persona
        occupa il 28% dell'immagine a circa un metro e mezzo se è di fronte, a un metro se è di lato."""
        return self._scansa(self._non_alla_cieca(self._distanza_persone(comando)))

    def _ricorda_altri(self, persone, angolo, ora, lui=None):
        """Segna dove sono le altre persone: tra poco potrebbero essere di fianco, dove il drone non vede."""
        w, h = self._dimensioni
        d = self._drone

        def dove(r):
            lontana = distanza_persona(r, w, h, d.quota) or 150  # tagliata dal bordo: nel dubbio, vicina
            a = math.radians(angolo) + math.atan(((r.x1 + r.x2) / 2 / w - CENTRO) / FOCALE)
            return ora, d.x + lontana * math.sin(a), d.y + lontana * math.cos(a)

        def sparita(x, y):  # guardiamo proprio lì, da vicino, e non c'è più nessuno
            fuori = (math.degrees(math.atan2(x - d.x, y - d.y)) - angolo + 180) % 360 - 180
            px = (CENTRO + FOCALE * math.tan(math.radians(max(-60, min(60, fuori))))) * w
            occupato = any(r.x1 - 80 < px < r.x2 + 80 for r in [*persone, *([lui] if lui else [])])
            return abs(fuori) < 18 and math.hypot(x - d.x, y - d.y) < 300 and not occupato

        nuovi = [dove(r) for r in persone]
        viste = nuovi + ([dove(lui)] if lui else [])
        vecchi = [q for q in self._altri_dove if ora - q[0] < SECONDI_ALTRI
                  and all(math.hypot(q[1] - v[1], q[2] - v[2]) > 100 for v in viste)
                  and not (ora - q[0] > 0.5 and sparita(*q[1:]))]
        self._altri_dove = nuovi + vecchi

    def _scansa(self, comando):
        """Non va verso un'altra persona vista da poco, nemmeno se ormai è fuori dall'immagine."""
        d, a = self._drone, math.radians(self._drone.angolo)
        avanti, lato = comando.avanzamento, comando.laterale
        fermo = self._classe != PERSONA and not (self.giro and self.giro.mobile)
        spazio, spinta = (SPAZIO_OGGETTI, 110) if fermo else (SPAZIO_ALTRI, 130)
        for _, x, y in self._altri_dove:
            dx, dy = x - d.x, y - d.y
            lontana = max(1, math.hypot(dx, dy))
            if lontana > spazio:
                continue
            ua, ul = (dx * math.sin(a) + dy * math.cos(a)) / lontana, (dx * math.cos(a) - dy * math.sin(a)) / lontana
            troppo = avanti * ua + lato * ul + (15 if lontana < spinta else 0)
            if troppo > 0:
                avanti, lato = avanti - troppo * ua, lato - troppo * ul
        return comando if (avanti, lato) == (comando.avanzamento, comando.laterale) else comando._replace(
            avanzamento=round(avanti), laterale=round(lato))

    def _non_alla_cieca(self, comando):
        """Il drone non ha occhi dietro: seguendo una persona arretra solo vicino al punto di decollo."""
        d = self._drone
        x, y = getattr(d, "x", 0.0), getattr(d, "y", 0.0)
        a = math.radians(d.angolo)
        allontana = comando.avanzamento < 0 and -(x * math.sin(a) + y * math.cos(a)) > 0
        if d.area is None and self._classe == PERSONA and allontana and math.hypot(x, y) > imp.RAGGIO_INDIETRO - 20:
            return comando._replace(avanzamento=0)
        return comando

    def _distanza_persone(self, comando):
        w, h = self._dimensioni
        larga = max(((o.x2 - o.x1) / w for o in self.oggetti
                     if o.classe == PERSONA and (o.y1 < 0.02 * h or o.y2 > 0.98 * h)), default=0)
        if larga > imp.PERSONA_VICINISSIMA:
            return comando._replace(avanzamento=min(comando.avanzamento, -20))
        if larga > imp.PERSONA_VICINA:
            return comando._replace(avanzamento=min(comando.avanzamento, 0))
        return comando

    # --- persone che si muovono: previsione e riconoscimento
    def _segui_con_ia(self, foto, istante, dt):
        ora, w = self._drone.ora(), self._dimensioni[0]
        self._angoli.append((ora, self._drone.angolo))
        # L'immagine è un po' vecchia: conta dove guardava il drone quando è stata scattata.
        tempi, angoli = zip(*self._angoli)
        angolo = self._interpola(ora - imp.RITARDO_VIDEO, tempi, angoli)
        visto = self._riconosci(foto, self._bersaglio.trova(self.tracciati, ora), ora)
        self.previsto = None
        lui = next((t for t in self.tracciati if t.numero == self._bersaglio.numero), None)
        self._ricorda_altri([t for t in self.tracciati if t is not lui], angolo, ora, lui)
        if visto:
            vero = visto
            if ora - self._visto_quando > imp.SECONDI_PREVISIONE:
                self._previsore.azzera()  # i movimenti di prima della ricerca non dicono più niente
            self._visto_quando, self.ricerca = ora, None
            self._cerca_da, self._girato = None, False
            x = (visto.x1 + visto.x2) / 2 / w
            if visto.x1 > 2 and visto.x2 < w - 2:  # tagliata dal bordo: il centro sarebbe falso
                self._previsore.osserva(ora, angolo + math.degrees(math.atan((x - CENTRO) / FOCALE)),
                                        (visto.y2 - visto.y1) / self._dimensioni[1])
            futura = self._previsore.prevedi(ora + imp.ANTICIPO)
            if futura is not None:
                self._verso = 1 if futura > self._drone.angolo else -1
                fuori = max(-50, min(50, futura - self._drone.angolo))
                self.previsto = CENTRO + FOCALE * math.tan(math.radians(fuori))
                sposta = self.previsto * w - x * w
                visto = replace(visto, x1=visto.x1 + sposta, x2=visto.x2 + sposta)
            comando = self._inseguitore.calcola(visto, self._dimensioni, dt)
            if self.giro:
                comando = self.giro.correggi(comando, vero, self._dimensioni, angolo)
            self._drone.comanda(self._prudente(comando), self._segue)
            return
        self._inseguitore.calcola(None, self._dimensioni, dt)
        da_quanto = ora - self._visto_quando
        # Se è sparita prima che imparassimo com'è fatta, cercarla è inutile: non la riconosceremmo.
        pazienza = imp.SECONDI_RICERCA if self._album.pronto else imp.SECONDI_MEMORIA
        if self._bersaglio.numero is None or da_quanto > pazienza:
            self._stampa(f"Non ritrovo più: {NOMI[PERSONA]}. Resto fermo; dimmi di nuovo cosa seguire.")
            self._drone.comanda(FERMO, self._segue)
            self._dimentica()
            return
        # Non si vede: il drone gira e basta. Avanti, indietro e di lato MAI alla cieca.
        futura = self._previsore.prevedi(ora)
        if da_quanto < imp.SECONDI_PREVISIONE and futura is None:
            self.ricerca, rotazione = "non la vedo: aspetto", 0
        elif da_quanto < imp.SECONDI_PREVISIONE:
            self.ricerca = "non la vedo: guardo dove prevedo che sia"
            manca = futura - self._drone.angolo
            self._verso = 1 if manca > 0 else -1
            rotazione = 0 if abs(manca) < 2 else max(-imp.MAX_ROTAZIONE, min(imp.MAX_ROTAZIONE, 1.5 * manca))
        else:
            # Prima da dove è sparita, fino a 90 gradi; se non c'è, dalla parte opposta.
            if self._cerca_da is None:
                self._cerca_da = self._drone.angolo
            elif (self._drone.angolo - self._cerca_da) * self._verso > 90 and not self._girato:
                self._verso, self._girato = -self._verso, True
            self.ricerca = "non la vedo: mi guardo intorno"
            rotazione = self._verso * imp.VELOCITA_ROTAZIONE * 0.8
        self._drone.comanda(Comando(rotazione, 0, 0, 0), self._segue)

    @staticmethod
    def _interpola(t, tempi, valori):
        for i in range(len(tempi) - 1, 0, -1):
            if tempi[i - 1] <= t <= tempi[i]:
                k = (t - tempi[i - 1]) / max(tempi[i] - tempi[i - 1], 1e-6)
                return valori[i - 1] + (valori[i] - valori[i - 1]) * k
        return valori[0] if t < tempi[0] else valori[-1]

    def _riconosci(self, foto, visto, ora):
        """Controlla che il numero seguito sia ancora la stessa persona, e la ritrova se ha cambiato numero."""
        if self._aspetto is None:
            return visto
        chiari = [t for t in self.tracciati if t.y2 - t.y1 > 60 and not _coperto(t, self.tracciati)]
        if visto and visto not in chiari:
            self._certo = False  # due persone sovrapposte: il tracciatore potrebbe scambiarle
            return visto
        if visto is None and not self._album.pronto and not self._album.altri and len(self.tracciati) == 1 \
                and ora - self._visto_quando < 1:
            visto = self.tracciati[0]  # appena scelta, e c'è solo lei: ha solo cambiato numero
            self._bersaglio.scegli(visto, ora)
        impronte = {t.numero: self._aspetto.impronta(foto, t) for t in chiari}
        giudizi = {n: self._album.giudica(i) for n, i in impronte.items()}
        if visto and ora - self._visto_quando > 0.5 and self._album.pronto:
            visto = None  # ricompare dopo un po' con lo stesso numero: prima si controlla che sia lui
        if visto:
            if giudizi[visto.numero] == LUI:
                self._certo = True
            sbagliato = giudizi[visto.numero] == ALTRO
            self._sospetti = {visto.numero: self._sospetti.get(visto.numero, 0) + 1} if sbagliato else {}
            if self._sospetti.get(visto.numero, 0) >= 4:  # 4 immagini di fila: il tracciatore li ha scambiati
                self._stampa("  attenzione: quella non è più la persona di prima, la cerco")
                self._bersaglio.numero = -1
                self._sospetti = {}
                self._previsore.azzera()
                return None
            # All'inizio una foto per immagine, per conoscerlo in fretta; poi circa tre al secondo.
            if self._certo and not sbagliato and (len(self._album.lui) < 8 or ora - self._album_quando > 0.3):
                self._album_quando = ora
                self._album.lui.append(impronte.pop(visto.numero))
                self._album.altri.extend(impronte.values())
            return visto
        lui = [n for n, g in giudizi.items() if g == LUI]
        self._sospetti = {n: self._sospetti.get(n, 0) + 1 for n in lui}
        if len(lui) == 1 and self._sospetti[lui[0]] >= 3:
            ritrovato = next(t for t in chiari if t.numero == lui[0])
            self._bersaglio.scegli(ritrovato, ora)
            self._sospetti, self._certo = {}, True
            self._stampa(f"  ritrovata dopo {ora - self._visto_quando:.1f} s (ora è la n. {ritrovato.numero})")
            return ritrovato
        return None

    def _ritrova_nel_giro(self):
        """Durante il giro si sa dove deve ricomparire l'oggetto: vale solo ciò che si vede proprio lì."""
        atteso = self.giro.direzione_attesa() if self.giro and self._classe != PERSONA else None
        if atteso is None or self._bersaglio.numero is None:
            return None
        w = self._dimensioni[0]
        fuori = lambda t: abs(math.degrees(math.atan(((t.x1 + t.x2) / 2 / w - CENTRO) / FOCALE)) - atteso)
        vicini = [t for t in self.tracciati if fuori(t) < 15]
        if len(vicini) != 1:
            return None
        self._bersaglio.scegli(vicini[0], self._drone.ora())
        return vicini[0]

    def _riaggancia(self, classe):
        """Mentre il drone ruota, un oggetto sottile salta di lato più della sua larghezza e il
        tracciatore gli dà un numero nuovo. Se nell'immagine ce n'è uno solo di grandezza
        simile, è ancora lui. Per le persone NO: potrebbe essere qualcun altro."""
        if classe == PERSONA or self._bersaglio.numero is None:
            return None
        simili = [t for t in self.tracciati if 0.6 < (t.y2 - t.y1) / max(1, self._altezza_vista) < 1.7]
        if len(simili) != 1:
            return None
        self._bersaglio.scegli(simili[0], self._drone.ora())
        return simili[0]

    def cieco(self):
        """Non arrivano più immagini: chi inseguiva si ferma."""
        with self._chiave:
            if self._segue is not None:
                self._drone.comanda(FERMO, self._segue)
                self._inseguitore.azzera()

    # --- inseguimento
    def inizia_a_seguire(self, permesso, classe=PERSONA):
        self.concentrati(classe)
        fine = self._drone.ora() + 2  # il tempo di vederlo, se non l'abbiamo appena cercato
        while not (self._pronto() and self._scegliibili(classe)) and self._drone.valido(permesso) and self._drone.ora() < fine:
            self._drone.dormi(0.02)
        with self._chiave:
            if not self._drone.valido(permesso):
                return False
            if not self._pronto():
                self._stampa(f"  non vedo: {NOMI[classe]}")
                return False
            centro = self._dimensioni[0] / 2
            scelto = min(self._scegliibili(classe) or self.tracciati, key=lambda p: abs((p.x1 + p.x2) / 2 - centro))
            self._bersaglio.scegli(scelto, self._drone.ora())
            self._altezza_vista = scelto.y2 - scelto.y1
            self._inseguitore.nuovo_bersaglio(scelto, self._dimensioni, oggetto=classe != PERSONA)
            if classe == PERSONA and self._previsore:
                self._bersaglio.memoria = imp.SECONDI_RICERCA + 1  # al tempo pensa _segui_con_ia
                self._visto_quando, self._certo = self._drone.ora(), True
            else:
                self._bersaglio.memoria = imp.SECONDI_MEMORIA
            self._segue = permesso
            self._stampa(f"  seguo: {NOMI[classe]} n. {scelto.numero} (ESC per smettere)")
            return True

    def gira_intorno(self, permesso, gradi, verso):
        """Gira intorno a ciò che sta seguendo. Vero se completa il giro."""
        with self._chiave:
            if self._segue != permesso or not self._drone.valido(permesso):
                return False
            persona = self._classe == PERSONA
            self.giro = giro = (GiroPersona if persona else Giro)(self._drone, gradi, verso)
        lungo = math.radians(gradi) * (imp.DISTANZA_GIRO + 60) / imp.VELOCITA_GIRO
        inizio = self._drone.ora()
        tempo = lambda: imp.SECONDI_GIRO_PERSONA if persona or giro.mobile else 2 * lungo + 20
        while self.giro is giro and not (giro.finito or giro.problema) and self._drone.ora() - inizio < tempo():
            self._drone.dormi(0.02)
        with self._chiave:
            interrotto = self.giro is not giro
            self.giro = None
            if not interrotto and self._segue is not None:
                self._drone.comanda(FERMO, self._segue)
        if giro.problema:
            self._stampa(f"  mi fermo: {giro.problema}")
        elif not giro.finito:
            self._stampa(f"  giro non completato: {giro.fatti:.0f} gradi su {gradi:.0f}")
        return giro.finito and not interrotto

    def _scegliibili(self, classe):
        """Chi si può scegliere. Con la rete dell'aspetto serve vederlo bene: niente sovrapposizioni."""
        with self._chiave:
            if classe != PERSONA or not self._aspetto:
                return list(self.tracciati)
            return [t for t in self.tracciati if not _coperto(t, self.tracciati)]

    def _pronto(self):
        with self._chiave:
            return bool(self.tracciati) and self._drone.ora() - self._istante < 0.5

    def segue_classe(self, classe):
        with self._chiave:
            return self._segue is not None and self._drone.valido(self._segue) and self._classe == classe

    def smetti(self):
        with self._chiave:
            if self._segue is not None:
                self._drone.comanda(FERMO, self._segue)
                self._dimentica()

    def _dimentica(self):
        self._segue = self.giro = self.ricerca = self.previsto = None
        self._album.azzera()  # le impronte non si conservano
        self._sospetti, self._altri_dove = {}, []
        self._cerca_da, self._girato = None, False
        if self._previsore:
            self._previsore.azzera()
        self._bersaglio.lascia()
        self._inseguitore.azzera()
        self.concentrati(PERSONA)

    # --- ricerca
    def visto_spesso(self, classe, da):
        """In quante delle ultime 5 immagini, arrivate dopo `da`, si vede l'oggetto."""
        with self._chiave:
            ultime = list(self._storia)[-5:]
            return sum(t > da and any(o.classe == classe for o in oggetti) for t, oggetti in ultime)

    def dove(self, classe):
        with self._chiave:
            trovati = [o for o in self.oggetti if o.classe == classe]
            if not trovati:
                return "appena uscito dall'immagine"
            o = max(trovati, key=lambda o: o.sicurezza)
            x = (o.x1 + o.x2) / 2 / self._dimensioni[0]
        lato = "a sinistra" if x < 0.4 else "a destra" if x > 0.6 else "al centro"
        return f"{lato} dell'immagine, sicurezza {o.sicurezza:.0%}"

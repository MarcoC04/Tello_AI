"""Dal riquadro della persona ai comandi: controllo P e PID.

Errore = quanto siamo lontani da dove vorremmo essere.
  P  reagisce all'errore di ADESSO:      errore grande -> comando grande
  I  somma gli errori PASSATI:           corregge un ritardo che non se ne va
  D  guarda come l'errore sta CAMBIANDO: frena prima di superare il bersaglio
"""
import math
from collections import deque
from dataclasses import dataclass

import impostazioni as imp

from .drone import FERMO, Comando, limita


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, massimo=100.0, filtro=0.15):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.massimo = massimo
        self.filtro = filtro  # secondi: ammorbidisce D, che amplifica i tremolii del riquadro
        self.azzera()

    def azzera(self):
        self._somma = 0.0
        self._prima = None
        self._velocita = 0.0

    def calcola(self, errore, dt):
        dt = max(0.001, min(dt, 0.2))
        if self._prima is not None:
            grezza = (errore - self._prima) / dt
            self._velocita += (grezza - self._velocita) * dt / (self.filtro + dt)
        self._prima = errore

        # La parte I può valere al massimo metà del comando. Senza un tetto
        # crescerebbe senza fine (si chiama "windup").
        tetto = self.massimo / 2
        self._somma = max(-tetto, min(tetto, self._somma + self.ki * errore * dt))

        uscita = self.kp * errore + self._somma + self.kd * self._velocita
        return max(-self.massimo, min(self.massimo, uscita))


# (kp, ki, kd) per ogni movimento. Provati in fase2_simulazione.py: sul drone
# vero andranno ritoccati, partendo da valori più bassi.
GUADAGNI = {
    "P": {"rotazione": (35, 0, 0), "salita": (40, 0, 0), "avanzamento": (60, 0, 0)},
    "PID": {"rotazione": (45, 15, 10), "salita": (40, 8, 4), "avanzamento": (60, 8, 8)},
}

ALTEZZA_MIRA = 0.25   # puntiamo a un quarto del riquadro dall'alto: circa testa e petto
ALTEZZA_IDEALE = 0.40  # dove vogliamo quel punto nell'immagine (0 = in alto, 1 = in basso)
ZONA_MORTA = 3        # comandi più piccoli di così sono solo tremolio


@dataclass
class Errori:
    rotazione: float    # -1 persona al bordo sinistro, +1 al bordo destro
    salita: float       # + persona più in alto del punto ideale
    avanzamento: float  # + persona più lontana (più piccola) di quanto vogliamo


class Inseguitore:
    def __init__(self, modo="P"):
        self.taglia = None  # altezza desiderata del riquadro, in frazione dell'immagine
        self.errori = None
        self._oggetto = self._provvisoria = False
        self.imposta(modo)

    def imposta(self, modo):
        self.modo = modo
        g = GUADAGNI[modo]
        self._rot = PID(*g["rotazione"], imp.MAX_ROTAZIONE)
        self._sal = PID(*g["salita"], imp.MAX_SALITA)
        self._ava = PID(*g["avanzamento"], imp.MAX_AVANZAMENTO)

    def nuovo_bersaglio(self, riquadro, dimensioni, oggetto=False):
        """La distanza da mantenere è quella che c'è quando scegli la persona."""
        # Un oggetto si mira al centro e NON ci si avvicina: basta girare un
        # telefono in mano per cambiarne la grandezza, e il drone verrebbe addosso.
        self._oggetto = oggetto
        self.azzera()
        self.taglia = max(0.05, (riquadro.y2 - riquadro.y1) / dimensioni[1])
        # Testa fuori dall'immagine: l'altezza del riquadro è falsa. Il drone prima sale,
        # e la distanza si misura quando la testa compare. Fino ad allora resta dov'è.
        self._provvisoria = riquadro.y1 / dimensioni[1] < 0.01

    def azzera(self):
        for pid in (self._rot, self._sal, self._ava):
            pid.azzera()
        self.errori = None

    def calcola(self, riquadro, dimensioni, dt):
        """riquadro: posizione della persona, oppure None se non si vede."""
        if riquadro is None or self.taglia is None:
            self.azzera()  # dimentica anche I e D: alla ricomparsa si riparte puliti
            return FERMO

        w, h = dimensioni
        x = (riquadro.x1 + riquadro.x2) / 2 / w
        alto, basso = riquadro.y1 / h, riquadro.y2 / h
        taglia = max(basso - alto, 0.01)
        testa_fuori = alto < 0.01
        if self._provvisoria and not testa_fuori:
            self.taglia, self._provvisoria = max(0.05, taglia), False
            self._ava.azzera()
        self.errori = Errori(
            rotazione=(x - 0.5) * 2,
            salita=(ALTEZZA_IDEALE - (alto + taglia * (0.5 if self._oggetto else ALTEZZA_MIRA))) * 2,
            avanzamento=max(-1.0, min(1.0, 1 - taglia / self.taglia)),
        )
        rot = self._rot.calcola(self.errori.rotazione, dt)
        sal = self._sal.calcola(self.errori.salita, dt)
        ava = self._ava.calcola(self.errori.avanzamento, dt)
        if self._oggetto or self._provvisoria:
            ava = 0
        if testa_fuori:  # sembra più piccola di quanto è: mai andare avanti
            ava = min(ava, 0)
        return limita([0 if abs(v) < ZONA_MORTA else v for v in (rot, sal, ava)])


INCLINAZIONE = math.radians(11)  # la telecamera del Tello guarda un po' in basso
FOCALE_V, CENTRO_V = 911 / 720, 386 / 720  # come FOCALE e CENTRO, ma in altezze d'immagine
LARGHEZZA_PERSONA = 42           # cm, tra di fronte (50) e di lato (30)
GRANDEZZA_GIRO = 0.25            # quanto dev'essere grande un oggetto mobile nell'immagine (1 = tutta l'altezza)
QUOTA_GIRO = 135                 # cm
SCARTO_MOBILE = 12               # cm: oltre, l'oggetto si sta spostando
GRADI_A_MEMORIA = 270  # quanto giro si può fare senza riconoscere l'oggetto
FOCALE, CENTRO = 920 / 960, 0.5  # della telecamera del Tello, in larghezze d'immagine


class Giro:
    """Gira intorno a un oggetto: si sposta di lato mentre l'inseguitore lo tiene al centro.

    Quanto è lontano l'oggetto? Una foto sola non lo dice. Ma spostandosi lo si vede da
    angoli diversi, e le linee di vista si incrociano dove si trova: è la triangolazione.
    A giro finito, la direzione in cui si vede l'oggetto è cambiata di 360 gradi.
    """

    def __init__(self, drone, gradi=360, verso=1):
        self._drone, self.gradi, self._verso = drone, gradi, verso
        self._partenza = self._direzione = None
        self._viste = deque(maxlen=250)  # (x, y, direzione in cui si vedeva l'oggetto)
        self._scala = None               # distanza x altezza del riquadro: costante per ogni oggetto
        self.centro = self.distanza = self.problema = None
        self.scarto = None               # cm: di quanto le linee di vista mancano il punto trovato
        self.mobile = None               # il GiroMobile che prosegue, se l'oggetto si sposta
        self._perso_a = None             # gradi già fatti quando l'oggetto è sparito

    @property
    def fatti(self):
        if self.mobile:
            return self.mobile.fatti
        if self._partenza is None:
            return 0.0
        return max(0.0, -self._verso * math.degrees(self._direzione - self._partenza))

    @property
    def finito(self):
        return self.mobile.finito if self.mobile else self.fatti >= self.gradi

    def _triangola(self):
        direzioni = [v[2] for v in self._viste]
        if max(direzioni) - min(direzioni) < math.radians(12):
            return  # viste troppo simili: l'incrocio sarebbe a caso
        aa = ab = bb = p = q = 0.0  # minimi quadrati: il punto più vicino a tutte le linee
        for x, y, d in self._viste:
            a, b = math.cos(d), -math.sin(d)
            c = a * x + b * y
            aa, ab, bb, p, q = aa + a * a, ab + a * b, bb + b * b, p + a * c, q + b * c
        det = aa * bb - ab * ab
        if det > 1e-6:
            cx, cy = self.centro = (p * bb - q * ab) / det, (q * aa - p * ab) / det
            # Se l'oggetto è fermo le linee passano tutte vicino a quel punto. Se si muove, no.
            errori = [(math.cos(e) * (cx - x) - math.sin(e) * (cy - y)) ** 2 for x, y, e in self._viste]
            self.scarto = math.sqrt(sum(errori) / len(errori))

    # --- quando l'oggetto non si riconosce: un telefono di spalle, per esempio
    def direzione_attesa(self):
        """Dove dovrebbe essere l'oggetto, in gradi rispetto a dove guarda il drone. None se non si sa."""
        d = self._drone
        if self.mobile or not self.centro or self.fatti < 30 or not imp.TIENI_POSIZIONE.get(imp.DRONE, True):
            return None  # senza una posizione affidabile girare a memoria sarebbe girare alla cieca
        verso = math.degrees(math.atan2(self.centro[0] - d.x, self.centro[1] - d.y))
        return (verso - d.angolo + 180) % 360 - 180

    def a_memoria(self):
        """L'oggetto sta fermo e sappiamo dov'è: il giro continua anche senza vederlo. None se non si può."""
        fuori = self.direzione_attesa()
        if fuori is None:
            return None
        if self._perso_a is None:
            self._perso_a = self.fatti
        if self.fatti - self._perso_a > GRADI_A_MEMORIA:
            self.problema = "non rivedo l'oggetto da troppo tempo"
            return None
        d = self._drone
        self._direzione = math.radians(d.angolo + fuori)
        self.distanza = max(40, math.hypot(self.centro[0] - d.x, self.centro[1] - d.y))
        avanti = max(-12, min(12, (self.distanza - imp.DISTANZA_GIRO) * 0.4))
        lato = 0 if abs(fuori) > 20 else self._verso * imp.VELOCITA_GIRO
        rotazione = 1.5 * fuori - math.degrees(lato / self.distanza)
        return Comando(max(-imp.MAX_ROTAZIONE, min(imp.MAX_ROTAZIONE, rotazione)), 0, avanti if abs(avanti) >= 3 else 0, lato)

    def correggi(self, comando, riquadro, dimensioni):
        """Aggiunge al comando dell'inseguitore lo spostamento di lato e la distanza."""
        if self.mobile:
            return self.mobile.correggi(comando, riquadro, dimensioni)
        w, h = dimensioni
        d = self._drone
        self._perso_a = None
        x = (riquadro.x1 + riquadro.x2) / 2 / w
        self._direzione = math.radians(d.angolo) + math.atan((x - CENTRO) / FOCALE)
        if self._partenza is None:
            self._partenza = self._direzione
        self._viste.append((d.x, d.y, self._direzione))
        self._triangola()
        if self.scarto and self.scarto > SCARTO_MOBILE:
            self.mobile = GiroMobile(d, self.gradi, self._verso)
            self.mobile.continua(self._partenza, self._direzione)
            return self.mobile.correggi(comando, riquadro, dimensioni)
        alta = (riquadro.y2 - riquadro.y1) / h
        intera = riquadro.y1 > 0.01 * h and riquadro.y2 < 0.99 * h
        avanti = 0
        if self.centro:
            misurata = max(40, min(500, math.hypot(self.centro[0] - d.x, self.centro[1] - d.y)))
            if intera:
                nuova = misurata * alta
                self._scala = nuova if self._scala is None else self._scala + 0.05 * (nuova - self._scala)
            self.distanza = self._scala / alta if self._scala and intera else misurata
            avanti = max(-12, min(12, (self.distanza - imp.DISTANZA_GIRO) * 0.4))
            if abs(avanti) < 3:
                avanti = 0
            # Solo quando la stima è solida; intanto protegge comunque il limite del drone.
            if not d.area and self.fatti > 30 and math.hypot(*self.centro) + imp.DISTANZA_GIRO > imp.RAGGIO_MAX + 20:
                self.problema = "il giro uscirebbe dal limite di distanza dal decollo (RAGGIO_MAX)"
        # Troppo di lato: prima lo si riporta al centro, poi si riprende a girare.
        lato = 0 if abs(x - 0.5) > 0.3 else self._verso * imp.VELOCITA_GIRO
        # Si anticipa la rotazione che servirà, invece di inseguirla.
        anticipo = -math.degrees(lato / self.distanza) if self.distanza else 0
        return comando._replace(rotazione=comando.rotazione + anticipo, avanzamento=avanti, laterale=lato)


def distanza_persona(r, w, h, quota):
    """Quanto è lontana una persona, in cm. None se il riquadro è tagliato di lato."""
    fondo = r.y2 / h
    giu = INCLINAZIONE + math.atan((min(fondo, 1) - CENTRO_V) / FOCALE_V)
    ai_piedi = min(500, quota / math.tan(giu)) if giu > 0.05 else 500
    if fondo < 0.98:
        return ai_piedi
    if r.x1 < 2 or r.x2 > w - 2:
        return None
    return min(ai_piedi, FOCALE * LARGHEZZA_PERSONA * w / max(1, r.x2 - r.x1))  # piedi fuori: è più vicina di così


class GiroMobile:
    """Gira intorno a chi si sposta. La triangolazione qui non vale: suppone un bersaglio fermo.

    A ogni immagine si va di lato e intanto si corregge la distanza: se il bersaglio cammina, il
    cerchio si sposta con lui. È finito quando lo si è visto da ogni direzione.
    Qui, per un oggetto, la distanza vera non si sa: si tiene costante la sua grandezza nell'immagine.
    Conta il lato più lungo: un telefono tenuto in mano può coricarsi, ma quello non cambia.
    """

    def __init__(self, drone, gradi=360, verso=1):
        self._drone, self.gradi, self._verso = drone, gradi, verso
        self._direzione = self._quando = None
        self._minima = self._massima = 0.0
        self._ampliato = None  # (quando, gradi) dell'ultimo progresso
        self._alta = self._taglia = self.distanza = self.problema = None

    @property
    def fatti(self):
        """Quanto è ampio l'arco da cui il bersaglio è già stato visto."""
        return math.degrees(self._massima - self._minima)

    @property
    def finito(self):  # gli ultimi gradi non mostrano niente di nuovo, e con chi si sposta possono costare minuti
        return self.fatti >= self.gradi - 10

    def continua(self, partenza, direzione):
        """Riprende un giro già cominciato da fermo."""
        self._direzione = direzione
        self._minima, self._massima = min(partenza, direzione), max(partenza, direzione)

    def direzione_attesa(self):
        return None

    a_memoria = direzione_attesa  # si sposta: dove sia, senza vederlo, non si sa

    def _avvicinati(self, riquadro, w, h, dt):
        """La velocità in avanti (cm/s) che riporta alla distanza voluta. None se non si può dire."""
        if riquadro.y1 < 0.01 * h or riquadro.y2 > 0.99 * h:
            return 0
        alta = max(riquadro.y2 - riquadro.y1, riquadro.x2 - riquadro.x1) / h
        self._alta = alta if self._alta is None else self._alta + (alta - self._alta) * dt / (0.3 + dt)
        self._taglia = self._taglia or max(GRANDEZZA_GIRO, min(0.5, self._alta))
        return 80 * (1 - self._alta / self._taglia)

    def _salita(self, comando, riquadro, h):
        """Gli oggetti stanno in basso: si gira guardandoli dall'alto, sopra sedie e tavoli."""
        quota = self._drone.quota
        if riquadro.y2 > 0.85 * h or riquadro.y1 < 0.3 * h:
            return comando.salita
        return min(15, QUOTA_GIRO - quota) if quota < QUOTA_GIRO - 4 else 0

    def correggi(self, comando, riquadro, dimensioni, angolo=None):
        """angolo: dove guardava il drone quando è stata scattata l'immagine."""
        w, h = dimensioni
        d, ora = self._drone, self._drone.ora()
        x = (riquadro.x1 + riquadro.x2) / 2 / w
        direzione = math.radians(d.angolo if angolo is None else angolo) + math.atan((x - CENTRO) / FOCALE)
        if self._direzione is None:
            self._direzione = self._minima = self._massima = direzione
        # Se il drone l'ha cercata ruotando su se stesso, quei gradi non sono un giro intorno a lei.
        self._direzione += (direzione - self._direzione + math.pi) % (2 * math.pi) - math.pi
        self._minima, self._massima = min(self._minima, self._direzione), max(self._massima, self._direzione)
        if self._ampliato is None or self.fatti > self._ampliato[1] + 3:
            self._ampliato = ora, self.fatti
        # Da questa parte non si passa? Dall'altra. Ma prima di vedere un lato nuovo bisogna ripercorrere
        # tutto l'arco già fatto (3-5 gradi al secondo): più è lungo, più conviene aspettare.
        elif ora - self._ampliato[0] > max(imp.SECONDI_CAMBIO_VERSO, self.fatti / 5):
            self._verso, self._ampliato = -self._verso, (ora + self.fatti / 5, self.fatti)
        dt = min(0.2, ora - self._quando) if self._quando is not None else 0.2
        self._quando = ora
        avanti = self._avvicinati(riquadro, w, h, dt)
        if avanti is None:
            return comando._replace(avanzamento=0, laterale=0)
        # Troppo di lato: prima lo si riporta al centro, poi si gira.
        lato = 0 if abs(x - 0.5) > 0.35 else self._verso * imp.MAX_LATERALE
        return limita((comando.rotazione, self._salita(comando, riquadro, h), avanti if abs(avanti) > 5 else 0, lato))


class GiroPersona(GiroMobile):
    """Come sopra, ma di una persona la distanza si può stimare: se si vedono i piedi, dall'angolo
    a cui toccano terra; altrimenti da quanto è larga."""

    def _avvicinati(self, riquadro, w, h, dt):
        misura = distanza_persona(riquadro, w, h, self._drone.quota)
        if misura:
            self.distanza = misura if self.distanza is None else self.distanza + (misura - self.distanza) * dt / (0.4 + dt)
        return None if self.distanza is None else 0.6 * (self.distanza - imp.DISTANZA_GIRO_PERSONA)

    def _salita(self, comando, riquadro, h):
        return comando.salita  # di una persona si guarda la testa: il drone è già in alto

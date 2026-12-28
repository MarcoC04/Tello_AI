"""Test delle stanze 3D: urti, camminate tra i mobili, prudenza vicino alle persone.

  python -m unittest -v test_stanze3d
"""
import math
import unittest

import numpy as np

import impostazioni as imp
from confronto_fase5 import chi_segue, crea_previsore
from tello_ia import stanza3d
from tello_ia.area import Area
from tello_ia.azioni import Esecutore
from tello_ia.drone import Comando
from tello_ia.passeggio import Passeggio
from tello_ia.rilevatore import Oggetto
from volo_accelerato import volo_veloce

STANZE = ("soggiorno", "ufficio")


class Mondo(unittest.TestCase):
    def test_persone_tra_i_mobili(self):
        for nome in STANZE:
            for seme in range(4):
                m = stanza3d.crea(nome, "libere", seme)
                persone = [o for o in m.objects if o.name.startswith("persona")]
                self.assertEqual(len({o.figura for o in persone}), 2)  # due modelli diversi
                for t in np.arange(0, 60, 0.5):
                    for o in persone:
                        x, y = o.motion.posizione(t)
                        for s in m.stanza["ostacoli"]:
                            dentro = abs(x - s["x"]) < s["largo_x"] / 2 and abs(y - s["y"]) < s["largo_y"] / 2
                            self.assertFalse(dentro and s["z0"] < 170, (nome, seme, t, s["nome"]))

    def test_urti(self):
        m = stanza3d.crea("soggiorno", "ferma")
        x, y, _ = m.start
        for z in (30, 100, 190):
            self.assertIsNone(m.collision((x, y, z), 10))
        lampada = next(o for o in m.stanza["ostacoli"] if o["z0"] > 150)
        self.assertIsNone(m.collision((lampada["x"], lampada["y"], 100), 10))        # sotto si passa
        self.assertIsNotNone(m.collision((lampada["x"], lampada["y"], lampada["z0"] + 10), 10))
        self.assertIsNotNone(m.collision((m.stanza["lato_x"] / 2, 0, 100), 10))      # parete

    def test_stanza_inesistente(self):
        with self.assertRaisesRegex(FileNotFoundError, "non esiste"):
            stanza3d.crea("cantina")

    def test_partenza_con_una_persona_davanti(self):
        for nome in STANZE:
            v = volo_veloce(2, stanza3d=nome, persone="ferma")
            self.assertTrue(v.drone.decolla())
            self.assertTrue(v.occhi.inizia_a_seguire(v.drone.permesso), v.righe)


class Prudenza(unittest.TestCase):
    def test_vicino_a_una_persona(self):
        occhi = volo_veloce(1).occhi
        avanti = Comando(5, 0, 25, 0)
        for larga, atteso in ((150, 25), (300, 0), (400, -20)):  # pixel su 960
            occhi.oggetti = [Oggetto(300, 0, 300 + larga, 720, 0.9, 0)]
            self.assertEqual(occhi._prudente(avanti).avanzamento, atteso)
        occhi.oggetti = [Oggetto(300, 0, 700, 720, 0.9, 57)]  # un divano non è una persona
        self.assertEqual(occhi._prudente(avanti).avanzamento, 25)

    def test_nessun_urto_seguendo(self):
        for nome, seme in (("soggiorno", 1003), ("ufficio", 1004)):
            v = volo_veloce(seme, crea_previsore("rete"), True, persone="libere", stanza3d=nome)
            v.drone.decolla()
            v.occhi.inizia_a_seguire(v.drone.permesso)
            v.avanza(40)
            self.assertIsNone(v.sim.crash)

    def test_non_arretra_lontano_dal_decollo(self):
        v = volo_veloce(1)
        indietro, a = Comando(0, 0, -20, 0), v.drone
        v.occhi.oggetti = []
        a.x, a.y, a.angolo = 0.0, -170.0, 0.0           # già lontano, guardando in avanti
        self.assertEqual(v.occhi._prudente(indietro).avanzamento, 0)
        a.y = -50.0                                     # vicino al decollo: può arretrare
        self.assertEqual(v.occhi._prudente(indietro).avanzamento, -20)
        a.y = 170.0                                     # arretrando torna verso il decollo
        self.assertEqual(v.occhi._prudente(indietro).avanzamento, -20)


class GiroAMemoria(unittest.TestCase):
    """Un telefono di spalle non si riconosce: il giro deve finire lo stesso."""

    def vola(self, visibile):
        v = volo_veloce(1, stanza3d="soggiorno", persone="ferma")
        x0, y0 = v.mondo.find("telefono").position
        yolo, rileva, memoria, self.angoli = v.occhi._yolo_oggetti, v.occhi._yolo_oggetti.rileva, [], []

        def solo_davanti(foto):
            trovati, tempi = rileva(foto)
            x, y, *_ = v.vero
            lato = abs((math.degrees(math.atan2(x - x0, y - y0)) + 90 + 180) % 360 - 180)  # 0 = davanti allo schermo
            if v.occhi.giro:
                self.angoli.append(math.atan2(x - x0, y - y0))
                memoria.append(v.occhi.ricerca is not None)
                if lato > visibile:
                    trovati = [o for o in trovati if o.classe != 67]
            return trovati, tempi

        yolo.rileva = solo_davanti
        ok = Esecutore(v.drone, v.occhi, v.righe.append).esegui(
            [("decolla", {}), ("gira_intorno", {"nome": "telefono"})], v.drone.permesso)
        self.assertIsNone(v.sim.crash)
        return ok, np.mean(memoria), v

    def test_finisce_il_giro(self):
        ok, memoria, v = self.vola(70)
        self.assertTrue(ok, v.righe)
        self.assertGreater(memoria, 0.4)
        giro = np.degrees(np.unwrap(self.angoli))
        self.assertGreater(abs(giro[-1] - giro[0]), 340)

    def test_senza_posizione_affidabile_si_ferma(self):
        prima = imp.TIENI_POSIZIONE
        imp.TIENI_POSIZIONE = {**prima, imp.DRONE: False}  # come col Tello vero, finché non è controllato
        try:
            ok, _, v = self.vola(70)
            v.avanza(1)
        finally:
            imp.TIENI_POSIZIONE = prima
        self.assertFalse(ok)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))


class GiroMentreSiMuove(unittest.TestCase):
    """Il giro intorno a chi cammina, o a un oggetto che si sposta."""

    def arco(self, v, nome, azioni):
        o, angoli = v.mondo.find(nome), []

        def passo():
            if v.occhi.giro:
                px, py = np.array(o.position) + v.mondo.offset(o, v.sim.clock.now() - v.sim.drone.t0)
                angoli.append(math.atan2(v.vero[0] - px, v.vero[1] - py))
        v.ogni_passo = passo
        ok = Esecutore(v.drone, v.occhi, v.righe.append).esegui(azioni, v.drone.permesso)
        self.assertTrue(ok, v.righe)
        self.assertIsNone(v.sim.crash)
        return np.degrees(np.ptp(np.unwrap(angoli)))

    def test_persona_che_cammina(self):
        v = volo_veloce(1005, crea_previsore("rete"), True, persone="libere", stanza3d="soggiorno")
        v.drone.decolla()
        v.occhi.inizia_a_seguire(v.drone.permesso)
        lui = chi_segue(v)
        e = Esecutore(v.drone, v.occhi)
        e._ultima = 0
        self.assertTrue(e.prosegue([("gira_intorno", {})]))                     # la stava già seguendo: non la lascia
        self.assertFalse(e.prosegue([("gira_intorno", {"nome": "telefono"})]))
        self.assertGreater(self.arco(v, lui, [("gira_intorno", {"nome": "persona"})]), 330)
        self.assertEqual(v.occhi.numero_seguito is not None and chi_segue(v), lui)  # e dopo segue ancora lei

    def test_oggetto_che_si_sposta(self):
        v = volo_veloce(3, stanza3d="soggiorno", persone="ferma")
        o = v.mondo.find("bottiglia")
        o.motion = Passeggio(o.position, (-120, 120, 0, 200), 3, (15, 35))
        self.assertGreater(self.arco(v, "bottiglia", [("decolla", {}), ("gira_intorno", {"nome": "bottiglia"})]), 330)

    def test_esc_ferma_il_giro(self):
        v = volo_veloce(1005, crea_previsore("rete"), True, persone="libere", stanza3d="soggiorno")
        inizio = []

        def passo():
            if v.occhi.giro:
                inizio.append(v.sim.clock.now())
                if inizio[-1] - inizio[0] > 5:
                    v.drone.blocca()
        v.ogni_passo = passo
        ok = Esecutore(v.drone, v.occhi, v.righe.append).esegui([("decolla", {}), ("gira_intorno", {"nome": "persona"})], v.drone.permesso)
        self.assertFalse(ok)
        v.avanza(1)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))
        self.assertIsNone(v.occhi.numero_seguito)


class ZonaDiVolo(unittest.TestCase):
    def test_muri_e_mobili(self):
        a = Area(300, 100, 200, 200, [(-20, 20, 150, 190, 0, 100)])
        self.assertEqual(a.limita(0, 0, 100, 10, 10), (10, 10))
        self.assertEqual(a.limita(130, 0, 150, 25, 10), (0, 10))        # muro a destra: scivola lungo il muro
        self.assertLess(a.limita(150, 0, 150, 25, 0)[0], 0)             # già nel margine: torna indietro
        self.assertEqual(a.limita(0, 85, 100, 5, 25), (5, 0))           # mobile davanti
        self.assertEqual(a.limita(0, 85, 160, 5, 25), (5, 25))          # più in alto si passa
        self.assertEqual(a.quota_minima(0, 170, 160), 135)              # ma lì sopra non si scende
        self.assertEqual(a.quota_minima(0, 0, 160), 0)


class Impostazione(unittest.TestCase):
    def test_stanza_scelta(self):
        self.assertIn(imp.STANZA, (*STANZE, "semplice"))


if __name__ == "__main__":
    unittest.main()

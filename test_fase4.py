"""Test automatici della fase 4: simulatore e strada del Tello vero (senza drone).

  python -m unittest -v test_fase4

I voli usano la fisica del simulatore in tempo accelerato. "vero" è la posizione reale,
che il programma non conosce: così si controlla che non si inganni da solo.
"""
import math
import subprocess
import sys
import time
import unittest
from unittest import mock

import impostazioni as imp
from tello_ia.ambiente import RADICE
from tello_ia.controllo import Inseguitore
from tello_ia.drone_sdk import crea_tello, in_rc
from tello_ia.emergenza import Emergenza
from tello_ia.stanza import LATO
from tello_ia.tracciatore import Tracciato
from volo_accelerato import Volo, volo_veloce


class Traduzione(unittest.TestCase):
    def test_in_rc(self):
        for nome, taratura in imp.TARATURA.items():
            with self.subTest(nome):
                self.assertEqual(in_rc(0, taratura), 0)
                self.assertGreater(in_rc(5, taratura), taratura[1])      # supera la zona morta
                self.assertEqual(in_rc(-5, taratura), -in_rc(5, taratura))
                self.assertEqual(in_rc(9999, taratura), taratura[2])     # mai oltre il massimo
                self.assertLessEqual(taratura[2], 70)


class Movimenti(unittest.TestCase):
    def test_rotazioni_e_altezza(self):
        for seme in (1, 2):
            v = Volo(seme)
            d = v.drone
            self.assertTrue(d.decolla())
            for gradi in (90, -45, 180):  # attraversa anche il passaggio 179 -> -179
                prima = v.vero[3]
                self.assertTrue(d.ruota(gradi))
                v.avanza(1)
                self.assertLess(abs((v.vero[3] - prima - gradi + 180) % 360 - 180), 12)
            for direzione, cm in (("su", 50), ("giu", 40)):
                prima = v.vero[2]
                self.assertTrue(d.muovi(direzione, cm, 20))
                self.assertAlmostEqual(v.vero[2] - prima, cm if direzione == "su" else -cm, delta=8)
            self.assertTrue(d.atterra())
            self.assertLess(v.vero[2], 1)
            self.assertIsNone(v.sim.crash)

    def test_quota_massima(self):
        v = Volo()
        v.drone.decolla()
        v.ogni_passo = lambda: v.drone.comanda((0, 25, 0, 0))
        v.avanza(20)
        self.assertLess(v.vero[2], imp.QUOTA_MAX + 5)
        v.ogni_passo = lambda: v.drone.comanda((0, -25, 0, 0))
        v.avanza(50)
        self.assertGreater(v.vero[2], imp.QUOTA_MIN - 8)


class Distanza(unittest.TestCase):
    def test_testa_fuori_dall_immagine(self):
        """Finché la testa non si vede, l'altezza del riquadro è falsa: il drone non deve né
        avvicinarsi né arretrare (è successo: finiva contro la parete alle sue spalle)."""
        r = lambda y1, y2: Tracciato(1, 400, y1, 560, y2, 0.9)
        i = Inseguitore("PID")
        i.nuovo_bersaglio(r(0, 400), (960, 720))
        c = i.calcola(r(0, 480), (960, 720), 0.05)   # salendo se ne vede di più
        self.assertEqual(c.avanzamento, 0)
        self.assertGreater(c.salita, 0)
        i.calcola(r(60, 560), (960, 720), 0.05)      # ecco la testa: ora si misura
        self.assertEqual(i.calcola(r(60, 560), (960, 720), 0.05).avanzamento, 0)
        self.assertLess(i.calcola(r(20, 640), (960, 720), 0.05).avanzamento, 0)
        self.assertGreater(i.calcola(r(200, 450), (960, 720), 0.05).avanzamento, 0)


class Posizione(unittest.TestCase):
    def test_resta_al_suo_posto(self):
        for seme in (1, 2, 3):
            v = Volo(seme)
            v.drone.decolla()
            x, y, z, _ = v.vero
            v.avanza(40)
            self.assertLess(math.hypot(v.vero[0] - x, v.vero[1] - y), 40)
            self.assertAlmostEqual(v.vero[2], z, delta=12)

    def test_dopo_lo_stop_niente_correzioni(self):
        v = Volo()
        v.drone.decolla()
        v.drone.muovi("avanti", 50, 20)
        v.drone.blocca()
        for _ in range(50):
            v.avanza(0.2)
            self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))

    def test_limite_dal_decollo(self):
        v = Volo()
        v.drone.decolla()
        x, y, *_ = v.vero
        v.ogni_passo = lambda: v.drone.comanda((0, 0, -25, 0))
        v.avanza(40)
        self.assertLess(math.hypot(v.vero[0] - x, v.vero[1] - y), imp.RAGGIO_MAX + 40)
        self.assertGreater(math.hypot(v.vero[0] - x, v.vero[1] - y), imp.RAGGIO_MAX - 70)
        self.assertIsNone(v.sim.crash)

    def test_sensori_al_contrario(self):
        """Se le velocità avessero il verso sbagliato, il drone deve accorgersene e smettere."""
        v = Volo()
        leggi, ultimo = v.tello.get_current_state, [None, None]

        def contrario():
            s = leggi()
            if s is not ultimo[0]:
                ultimo[:] = s, {**s, "vgx": -s["vgx"], "vgy": -s["vgy"]}
            return ultimo[1]
        v.tello.get_current_state = contrario
        v.drone.decolla()
        v.drone.muovi("avanti", 150, 20)
        v.avanza(30)
        self.assertFalse(v.drone._tiene, v.righe)

    def test_dopo_un_urto_le_pareti_valgono_ancora(self):
        from tello_ia.drone_sdk import crea_simulatore
        d = crea_simulatore(lambda _: None)
        self.addCleanup(d.chiudi)
        sim = d._tello.sim
        sim.drone.crash, sim.drone.x = "urto", 999
        d.prima_del_decollo()
        self.assertIsNone(sim.crash)
        self.assertLess(abs(sim.pose()[0]), 1)


class Riaggancio(unittest.TestCase):
    def test_oggetti_si_persone_no(self):
        from tello_ia.occhi import Occhi
        from tello_ia.rilevatore import Oggetto, Tempi
        import numpy as np
        for classe, atteso in ((39, True), (0, False)):
            v = Volo()
            v.drone.decolla()
            x = [600]

            class Yolo:
                def rileva(self, _):
                    piccolo = Oggetto(800, 300, 808, 330, 0.9, classe)  # un altro, ma di grandezza diversa
                    return [Oggetto(x[0], 300, x[0] + 20, 400, 0.9, classe), piccolo], Tempi(0, 0, 0)
            occhi = Occhi(v.drone, v.righe.append, Yolo())
            occhi.concentrati(classe)

            def guarda(volte):
                for _ in range(volte):
                    v.avanza(0.05)
                    occhi.guarda(np.zeros((720, 960, 3), np.uint8), v.drone.ora())
            guarda(3)
            self.assertTrue(occhi.inizia_a_seguire(v.drone.permesso, classe))
            guarda(3)
            x[0] = 300  # salto molto più grande del riquadro: il tracciatore cambia numero
            guarda(4)
            self.assertEqual(v.drone._comando.rotazione < 0, atteso)


class GiroIntorno(unittest.TestCase):
    CERCA, SEGUI = ("cerca_oggetto", {"nome": "telefono"}), ("segui_oggetto", {"nome": "telefono"})

    def vola(self, frase, seme=1, durante=None):
        from tello_ia.azioni import Esecutore
        v = volo_veloce(seme)
        self.distanze = []

        def passo():
            if v.occhi.giro:
                x, y, *_ = v.vero
                ox, oy = v.mondo.find("telefono").position
                self.distanze.append((math.hypot(ox - x, oy - y), math.degrees(math.atan2(x - ox, y - oy))))
                if durante:
                    durante(v)
        v.ogni_passo = passo
        return v, Esecutore(v.drone, v.occhi, v.righe.append).esegui([("decolla", {}), *frase], v.drone.permesso)

    def test_cerca_segui_e_gira(self):
        v, ok = self.vola([self.CERCA, self.SEGUI, ("gira_intorno", {})])
        self.assertTrue(ok, v.righe)
        import numpy as np
        d, angoli = np.array(self.distanze).T
        giro = np.degrees(np.unwrap(np.radians(angoli)))
        self.assertGreater(abs(giro[-1] - giro[0]), 340)  # ha girato davvero intorno, non su se stesso
        self.assertGreater(d.min(), 80)
        self.assertLess(d[len(d) // 3:].max(), 200)
        self.assertIsNone(v.sim.crash)
        self.assertIsNotNone(v.occhi.numero_seguito)      # e alla fine continua a seguirlo

    def test_verso_opposto(self):
        v, ok = self.vola([("gira_intorno", {"nome": "telefono", "gradi": 90, "direzione": "sinistra"})], seme=2)
        self.assertTrue(ok, v.righe)
        self.assertGreater((self.distanze[-1][1] - self.distanze[0][1] + 180) % 360 - 180, 70)

    def test_esc_durante_il_giro(self):
        v, ok = self.vola([("gira_intorno", {"nome": "telefono"})],
                          durante=lambda v: len(self.distanze) == 300 and v.drone.blocca())
        self.assertFalse(ok)
        v.avanza(1)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))
        self.assertIsNone(v.occhi.giro)

    def test_senza_dire_intorno_a_cosa(self):
        v, ok = self.vola([("gira_intorno", {})])
        self.assertFalse(ok)


class Emergenze(unittest.TestCase):
    def durante_il_decollo(self, azione):
        v = Volo()
        inizio, fatto = v.drone.ora(), []

        def passo():
            if not fatto and v.drone.ora() - inizio > 2:
                fatto.append(1)
                azione(v.drone)
        v.ogni_passo = passo
        self.assertFalse(v.drone.decolla(v.drone.permesso))
        return v

    def test_esc_durante_il_decollo(self):
        v = self.durante_il_decollo(lambda d: d.blocca())
        x, y, z, _ = v.vero
        v.avanza(3)
        self.assertTrue(v.drone.in_volo)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))
        self.assertAlmostEqual(v.vero[2], z, delta=10)

    def test_f9_durante_il_decollo(self):
        v = self.durante_il_decollo(lambda d: d.atterra_subito())
        v.avanza(8)
        self.assertEqual((v.sim.drone.mode, v.drone.in_volo), ("ground", False))

    def test_f12(self):
        v = Volo()
        v.drone.decolla()
        v.drone.spegni_motori()
        v.avanza(1)
        self.assertEqual(v.sim.drone.mode, "ground")

    def test_esc_durante_un_movimento(self):
        for azione in (lambda d, p: d.ruota(180, p), lambda d, p: d.muovi("su", 100, 20, p),
                       lambda d, p: d.muovi("avanti", 150, 20, p)):
            v = Volo()
            v.drone.decolla()
            inizio = v.drone.ora()
            v.ogni_passo = lambda: v.drone.ora() - inizio > 1.5 and v.drone.blocca()
            self.assertFalse(azione(v.drone, v.drone.permesso))
            self.assertLess(v.drone.ora() - inizio, 1.6)
            self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))

    def test_uomo_morto(self):
        v = Volo()
        v.drone.decolla()
        v.drone.comanda((0, 0, 20, 0))
        self.assertNotEqual(v.sim.drone.rc, (0, 0, 0, 0))
        v.avanza(imp.SECONDI_UOMO_MORTO + 0.1)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))

    def test_atterraggio_se_si_perdono_i_pacchetti(self):
        v = Volo()
        v.drone.decolla()
        manda, persi = v.tello.send_command_without_return, []

        def rete_cattiva(testo):
            if len(persi) < 2:
                persi.append(testo)
            else:
                manda(testo)
        v.tello.send_command_without_return = rete_cattiva
        self.assertTrue(v.drone.atterra())
        self.assertEqual(persi, ["land", "land"])

    def test_sensori_muti(self):
        v = Volo()
        v.drone.decolla()
        ultimo = v.tello.get_current_state()
        v.tello.get_current_state = lambda: ultimo
        self.assertFalse(v.drone.ruota(180))
        v.avanza(1)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))
        self.assertTrue(any("mut" in r or "notizie" in r for r in v.righe), v.righe)

    def test_batteria(self):
        v = Volo(battery=imp.BATTERIA_DECOLLO - 5)
        self.assertFalse(v.drone.decolla())
        self.assertFalse(v.drone.in_volo)
        v = Volo(battery=50)
        v.drone.decolla()
        v.sim.drone.bat = imp.BATTERIA_ATTERRA
        v.avanza(8)
        self.assertEqual((v.sim.drone.mode, v.drone.in_volo), ("ground", False))

    def test_ok_del_decollo_perso(self):
        v = Volo(faults={"takeoff": "no_ok"})
        self.assertTrue(v.drone.decolla())
        self.assertTrue(v.drone.ruota(45))

    def test_decollo_fallito(self):
        v = Volo(faults={"takeoff": "collapse"})
        self.assertFalse(v.drone.decolla())
        self.assertFalse(v.drone.in_volo)

    def test_urto(self):
        v = Volo()
        v.drone.decolla()
        v.sim.drone.y = -LATO / 2 + 5  # contro la parete
        v.avanza(3)
        self.assertIsNotNone(v.sim.crash)
        self.assertFalse(v.drone.in_volo)


class CatenaCompleta(unittest.TestCase):
    def test_cerca_e_segue_con_yolo_vero(self):
        from tello_ia.azioni import Esecutore
        from tello_ia.occhi import Occhi
        v = Volo(3, occhi=Occhi)
        frase = [("decolla", {}), ("cerca_oggetto", {"nome": "telefono"}), ("segui_oggetto", {"nome": "telefono"})]
        self.assertTrue(Esecutore(v.drone, v.occhi, v.righe.append).esegui(frase, v.drone.permesso), v.righe)
        v.avanza(4)
        self.assertIsNotNone(v.occhi.numero_seguito, v.righe)
        t = max(v.occhi.tracciati, key=lambda t: t.sicurezza)
        self.assertAlmostEqual((t.x1 + t.x2) / 2, 480, delta=100)
        self.assertIsNone(v.sim.crash)


class StradaDelTelloVero(unittest.TestCase):
    """djitellopy contro tello_di_rete.py: stessi messaggi UDP e stesso tipo di video."""

    def test_volo(self):
        server = subprocess.Popen([sys.executable, "tello_di_rete.py", "5"], cwd=RADICE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(server.stdout.close)
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        self.assertEqual(server.stdout.readline().strip(), "PRONTO")
        righe = []
        d = crea_tello(righe.append, "127.0.0.2")
        em = Emergenza(d, righe.append, premuto=lambda _: False)
        self.addCleanup(em.chiudi)
        with d.video() as video:
            foto, n, _ = video.ultimo(attesa=10)
            self.assertEqual(foto.shape, (720, 960, 3))
            if not d.decolla():      # 5% di pacchetti persi: può perdersi proprio il decollo
                self.assertTrue(d.decolla(), righe)
            self.assertTrue(d.ruota(45), righe)
            self.assertAlmostEqual(d.angolo, 45, delta=10)
            t0 = time.perf_counter()
            d.blocca()
            self.assertLess(time.perf_counter() - t0, 0.05)
            self.assertGreater(video.ultimo(n)[1], n + 30)
            self.assertTrue(d.atterra(), righe)
        d.chiudi()


class UnaSolaImpostazione(unittest.TestCase):
    def test_crea_drone(self):
        from tello_ia.drone import DroneFinto, crea_drone
        with mock.patch.object(imp, "DRONE", "finto"):
            self.assertIsInstance(crea_drone(), DroneFinto)
        with mock.patch.object(imp, "DRONE", "simulatore"):
            d = crea_drone(lambda _: None)
            with d.video() as v:
                self.assertEqual(v.ultimo()[0].shape, (720, 960, 3))
            d.chiudi()
        for f in ("fase3_assistente.py", "tello_ia/occhi.py", "tello_ia/azioni.py"):
            testo = (RADICE / f).read_text(encoding="utf-8")
            for parola in ("tellosim", "djitellopy", "Webcam"):
                self.assertNotIn(parola, testo, f)  # il resto del programma non sa quale drone usa


if __name__ == "__main__":
    unittest.main()

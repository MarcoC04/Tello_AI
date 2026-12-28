"""Test automatici della fase 3: niente webcam, LLM o microfono.

  python -m unittest -v test_fase3
"""
import threading
import time
import unittest
from unittest import mock

import impostazioni as imp
from test_fase2 import DroneSpia
from tello_ia.assistente import Assistente
from tello_ia.azioni import Esecutore, Rifiutata, classe_di, controlla, e_uno_stop
from tello_ia.cervello import ErroreLLM, leggi_chiamate
from tello_ia.drone import FERMO
from tello_ia.emergenza import ESC, F9, F12, TASTI_PARLA, Emergenza
from tello_ia.occhi import Occhi
from tello_ia.rilevatore import Oggetto, Tempi

zitto = lambda *_: None


class OcchiFinti:
    def __init__(self, vede=False):
        self.vede = vede

    def visto_spesso(self, *_):
        return 3 if self.vede else 0

    def dove(self, _):
        return "qui"

    def inizia_a_seguire(self, *_):
        return True

    def concentrati(self, _):
        pass

    def riposa(self):
        pass

    def smetti(self):
        pass


class CervelloFinto:
    def __init__(self, chiamate, secondi=0.0):
        self.chiamate, self.secondi, self.usato = chiamate, secondi, 0

    def interpreta(self, _):
        self.usato += 1
        time.sleep(self.secondi)
        return self.chiamate, "", {"secondi": self.secondi, "troncata": False}


def aspetta(condizione, secondi=2):
    fine = time.perf_counter() + secondi
    while time.perf_counter() < fine:
        if condizione():
            return True
        time.sleep(0.005)
    return False


def in_volo():
    d = DroneSpia()
    with mock.patch.object(imp, "SECONDI_DECOLLO", 0):
        d.decolla()
    return d


class Controlli(unittest.TestCase):
    def test_accettate(self):
        self.assertEqual(controlla("muovi", {"direzione": "Giù", "distanza_cm": "50"}),
                         {"direzione": "giu", "cm": 50, "velocita": imp.VELOCITA_NORMALE})
        self.assertEqual(controlla("ruota", {"direzione": "sinistra", "gradi": 90}), {"gradi": -90})
        self.assertEqual(controlla("cerca_oggetto", {"nome": "la bottiglia"})["classe"], 39)

    def test_rifiutate(self):
        m = lambda **k: ("muovi", {"direzione": "avanti", "distanza_cm": 50, **k})
        for nome, a in [
            m(distanza_cm=5000), m(distanza_cm=-50), m(distanza_cm=0), m(distanza_cm=float("nan")),
            m(distanza_cm=float("inf")), m(distanza_cm=True), m(distanza_cm="tanto"), m(distanza_cm=[50]),
            m(velocita_cm_s=100), m(velocita_cm_s=0), m(direzione="fuori"), m(direzione=None), m(altro=1),
            ("ruota", {"direzione": "destra", "gradi": 9999}), ("ruota", {"gradi": 90}),
            ("cerca_oggetto", {"nome": "unicorno"}), ("esplodi", {}), (None, {}), ("decolla", "x"),
            ("decolla", {"quota": 500}),
        ]:
            with self.subTest(f"{nome} {a}"), self.assertRaises(Rifiutata):
                controlla(nome, a)

    def test_una_assurda_annulla_tutto(self):
        d = DroneSpia()
        buone = [("decolla", {}), ("muovi", {"direzione": "su", "distanza_cm": 9000})]
        self.assertFalse(Esecutore(d, OcchiFinti(), zitto).esegui(buone, d.permesso))
        self.assertFalse(Esecutore(d, OcchiFinti(), zitto).esegui([("decolla", {})] * 6, d.permesso))
        self.assertEqual(d.ricevuti, [])

    def test_situazione(self):
        d = DroneSpia()
        e = Esecutore(d, OcchiFinti(), zitto)
        self.assertFalse(e.esegui([("muovi", {"direzione": "avanti", "distanza_cm": 50})], d.permesso))
        self.assertEqual(d.ricevuti, [])  # a terra non si muove
        d = in_volo()
        e = Esecutore(d, OcchiFinti(), zitto)
        self.assertFalse(e.esegui([("decolla", {})], d.permesso))
        self.assertFalse(e.esegui([("muovi", {"direzione": "su", "distanza_cm": 150})], d.permesso))
        d.y = 250
        self.assertFalse(e.esegui([("muovi", {"direzione": "avanti", "distanza_cm": 100})], d.permesso))

    def test_quota_massima_sempre(self):
        d = in_volo()
        d.quota = imp.QUOTA_MAX
        self.assertEqual(d.comanda((0, 20, 0)).salita, 0)
        self.assertEqual(d.comanda((0, -20, 0)).salita, -20)

    def test_parole_di_stop(self):
        for t in ("STOP!", "fermati subito", "Fermo", "basta", "smettila di seguirmi", "emergenza"):
            self.assertTrue(e_uno_stop(t), t)
        for t in ("decolla", "vai avanti un metro", "cerca la bottiglia", "seguimi"):
            self.assertFalse(e_uno_stop(t), t)

    def test_nomi(self):
        self.assertEqual(classe_di("Il Telefono"), 67)


class RispostaLLM(unittest.TestCase):
    def test_formato(self):
        una = '<tool_call>\n{"name": "decolla", "arguments": {}}\n</tool_call>'
        self.assertEqual(leggi_chiamate(una + "\n" + una), [("decolla", {})] * 2)
        for storta in ("ciao", una + " e poi?", una[:-5], "<tool_call>{rotto}</tool_call>", '<tool_call>["x"]</tool_call>'):
            with self.subTest(storta), self.assertRaises(ErroreLLM):
                leggi_chiamate(storta)


class Movimenti(unittest.TestCase):
    def test_distanza_e_quadrato(self):
        d = in_volo()
        d.muovi("avanti", 20, 25)
        self.assertAlmostEqual(d.y, 20, delta=2)
        self.assertEqual(d.ricevuti[-1], FERMO)
        d.angolo = 90
        d.muovi("avanti", 20, 25)
        self.assertAlmostEqual(d.x, 20, delta=2)

    def test_cerca(self):
        d = in_volo()
        self.assertTrue(Esecutore(d, OcchiFinti(True), zitto).esegui([("cerca_oggetto", {"nome": "tazza"})], d.permesso))
        self.assertEqual(d.ricevuti[-1], FERMO)


class Stop(unittest.TestCase):
    def setUp(self):
        self.giu = set()
        self.drone = in_volo()
        self.em = Emergenza(self.drone, zitto, premuto=lambda t: t in self.giu)
        self.addCleanup(self.em.chiudi)

    def assistente(self, cervello):
        return Assistente(self.drone, OcchiFinti(), cervello, Esecutore(self.drone, OcchiFinti(), zitto), zitto)

    MOSSE = [("muovi", {"direzione": "avanti", "distanza_cm": 200}), ("ruota", {"direzione": "destra", "gradi": 90})]

    def test_esc_interrompe_in_fretta(self):
        self.assistente(CervelloFinto(self.MOSSE)).frase("vai")
        self.assertTrue(aspetta(lambda: self.drone._comando.avanzamento > 0))
        t0 = time.perf_counter()
        self.giu.add(ESC)
        self.assertTrue(aspetta(lambda: self.drone._comando == FERMO))
        self.assertLess(time.perf_counter() - t0, 0.1)
        time.sleep(0.3)  # né questa azione né la successiva ripartono
        n = max(i for i, c in enumerate(self.drone.ricevuti) if c != FERMO)
        self.assertEqual(set(self.drone.ricevuti[n + 1:]), {FERMO})
        self.assertFalse(any(c != FERMO and c != "decollo" and c.rotazione for c in self.drone.ricevuti))

    def test_esc_mentre_llm_pensa(self):
        self.assistente(CervelloFinto(self.MOSSE, 0.4)).frase("vai")
        time.sleep(0.1)
        self.giu.add(ESC)
        time.sleep(0.6)
        self.assertEqual(set(self.drone.ricevuti), {"decollo", FERMO})

    def test_parola_di_stop_non_usa_llm(self):
        c = CervelloFinto(self.MOSSE)
        self.assistente(c).frase("fermati!")
        self.assertEqual((c.usato, self.drone.ricevuti[-1]), (0, FERMO))

    def test_f9_e_f12(self):
        self.giu.add(F9)
        self.assertTrue(aspetta(lambda: "atterraggio" in self.drone.ricevuti))
        self.assertFalse(self.drone.in_volo)
        self.giu.add(F12)
        time.sleep(0.3)
        self.assertNotIn("motori spenti", self.drone.ricevuti)  # sfiorarlo non basta
        self.assertTrue(aspetta(lambda: "motori spenti" in self.drone.ricevuti))

    def test_tasto_per_parlare(self):
        self.assertIn(imp.TASTO_PARLA, TASTI_PARLA)
        self.assertFalse(set(TASTI_PARLA.values()) & {ESC, F9, F12})

    def test_uomo_morto(self):
        self.drone.comanda((20, 0, 0))  # poi chi comandava si blocca
        self.assertTrue(aspetta(lambda: self.drone._comando == FERMO, imp.SECONDI_UOMO_MORTO + 0.3))


class Inseguimento(unittest.TestCase):
    def test_segue_e_si_ferma(self):
        d, x = in_volo(), [700]

        class Yolo:
            def rileva(self, _):
                o = [Oggetto(x[0], 200, x[0] + 150, 600, 0.9, 0)] if x[0] else []
                return o, Tempi(0, 0, 0)

        import numpy as np
        foto = np.zeros((720, 960, 3), np.uint8)
        occhi = Occhi(d, zitto, Yolo())
        guarda = lambda: occhi.guarda(foto, time.perf_counter())
        guarda()
        p = d.permesso
        self.assertTrue(occhi.inizia_a_seguire(p))
        guarda()
        self.assertGreater(d.ricevuti[-1].rotazione, 0)
        x[0] = None
        guarda()
        self.assertEqual(d.ricevuti[-1], FERMO)
        x[0] = 700
        guarda()
        self.assertGreater(d.ricevuti[-1].rotazione, 0)
        d.blocca()
        guarda()
        self.assertEqual(d.ricevuti[-1], FERMO)
        self.assertIsNone(occhi.numero_seguito)


    def test_cerca_e_segui_un_oggetto_incerto(self):
        """Un telefono visto solo a tratti e con sicurezza bassa, con una persona accanto."""
        import numpy as np
        d, n = in_volo(), [0]

        class Piccolo:
            def rileva(self, _):
                return [Oggetto(100, 100, 300, 700, 0.9, 0)], Tempi(0, 0, 0)

        class Grande:
            def rileva(self, _):
                n[0] += 1
                o = [Oggetto(100, 100, 300, 700, 0.9, 0)]
                if n[0] % 3:  # manca in un'immagine su tre
                    o.append(Oggetto(700, 300, 760, 420, 0.36, 67))
                return o, Tempi(0, 0, 0)

        occhi = Occhi(d, zitto, Piccolo(), Grande())
        attivo = [True]

        def video():
            while attivo[0]:
                occhi.guarda(np.zeros((720, 960, 3), np.uint8), time.perf_counter())
                time.sleep(0.02)

        t = threading.Thread(target=video)
        t.start()
        try:
            frase = [("cerca_oggetto", {"nome": "telefono"}), ("segui_oggetto", {"nome": "telefono"})]
            self.assertTrue(Esecutore(d, occhi, zitto).esegui(frase, d.permesso))
            time.sleep(0.4)
            self.assertIsNotNone(occhi.numero_seguito)
            mossi = [c for c in d.ricevuti[-15:] if c != FERMO]
            self.assertTrue(mossi)
            self.assertTrue(all(c.rotazione > 0 and c.avanzamento == 0 for c in mossi), mossi)
            d.blocca()
            self.assertTrue(aspetta(lambda: occhi.numero_seguito is None))
            self.assertEqual(occhi._classe, 0)  # tornato al modello veloce
        finally:
            attivo[0] = False
            t.join()


if __name__ == "__main__":
    unittest.main()

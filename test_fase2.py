"""Test automatici della fase 2 (non servono webcam né drone).

  python -m unittest -v test_fase2
"""
import math
import unittest
from unittest import mock

import impostazioni as imp
from fase2_simulazione import PROVE, riassumi, simula
from tello_ia.controllo import GUADAGNI, PID, Inseguitore
from tello_ia.drone import FERMO, Comando, Drone, crea_drone
from tello_ia.rilevatore import Oggetto
from tello_ia.tracciatore import Bersaglio, Tracciato, Tracciatore

DIM, DT = (960, 720), 1 / 30


def persona(cx=480, cy=360, h=400, numero=1):
    return Tracciato(numero, cx - 75, cy - h / 2, cx + 75, cy + h / 2, 0.9)


class DroneSpia(Drone):
    def __init__(self):
        super().__init__()
        self.ricevuti = []

    def _invia(self, comando):
        self.ricevuti.append(comando)

    def _decolla(self):
        self.ricevuti.append("decollo")

    def _atterra(self):
        self.ricevuti.append("atterraggio")

    def _spegni(self):
        self.ricevuti.append("motori spenti")


class Direzioni(unittest.TestCase):
    def comando(self, modo="P", **k):
        i = Inseguitore(modo)
        i.nuovo_bersaglio(persona(), DIM)
        return i.calcola(persona(**k), DIM, DT)

    def test_versi(self):
        for modo in GUADAGNI:
            with self.subTest(modo):
                self.assertGreater(self.comando(modo, cx=800).rotazione, 0)
                self.assertLess(self.comando(modo, cx=160).rotazione, 0)
                self.assertGreater(self.comando(modo, cy=220).salita, 0)
                self.assertLess(self.comando(modo, cy=520).salita, 0)
                self.assertGreater(self.comando(modo, h=250).avanzamento, 0)
                self.assertLess(self.comando(modo, h=560).avanzamento, 0)

    def test_troppo_vicina_mai_avanti(self):
        i = Inseguitore("P")
        i.nuovo_bersaglio(persona(), DIM)
        i.taglia = 2.0  # forza "sembra lontana"
        self.assertLessEqual(i.calcola(persona(h=720), DIM, DT).avanzamento, 0)


class Sicurezza(unittest.TestCase):
    def test_bersaglio_sparito_zero_subito(self):
        for modo in GUADAGNI:
            with self.subTest(modo):
                i = Inseguitore(modo)
                i.nuovo_bersaglio(persona(), DIM)
                for _ in range(60):
                    c = i.calcola(persona(cx=850, cy=200, h=250), DIM, DT)
                self.assertTrue(all(c[:3]), c)
                self.assertEqual(i.calcola(None, DIM, DT), FERMO)
                # Ricompare al posto giusto: niente residui del passato.
                self.assertEqual(i.calcola(persona(), DIM, DT).rotazione, 0)

    def test_limiti(self):
        d = DroneSpia()
        massimo = Comando(imp.MAX_ROTAZIONE, imp.MAX_SALITA, imp.MAX_AVANZAMENTO)
        self.assertEqual(d.comanda((999, 999, 999)), massimo)
        self.assertEqual(d.comanda((-999, -999, -999)), Comando(*(-m for m in massimo[:3])))

    def test_numeri_impossibili(self):
        for x in (math.nan, math.inf, -math.inf):
            self.assertEqual(DroneSpia().comanda((x, 5, 5)), FERMO)

    def test_chiusura_ferma(self):
        d = DroneSpia()
        d.comanda((10, 10, 10))
        d.chiudi()
        self.assertEqual(d.ricevuti[-1], FERMO)

    def test_parte_i_ha_un_tetto(self):
        p = PID(0, ki=10, massimo=40)
        for _ in range(1000):
            u = p.calcola(1, DT)
        self.assertEqual(u, 20)

    def test_impostazione_drone(self):
        with mock.patch.object(imp, "DRONE", "boh"), self.assertRaises(ValueError):
            crea_drone()


class UnaSolaPersona(unittest.TestCase):
    def test_non_passa_a_un_altra(self):
        b = Bersaglio(2.0)
        b.scegli(persona(numero=1), 0)
        self.assertIsNone(b.trova([persona(numero=2)], 1.0))
        self.assertEqual(b.trova([persona(numero=1)], 1.5).numero, 1)
        self.assertIsNone(b.trova([persona(numero=2)], 4.0))
        self.assertIsNone(b.numero)  # memoria scaduta: va scelta di nuovo
        self.assertIsNone(b.trova([persona(numero=1)], 4.1))

    def test_bytetrack_mantiene_i_numeri(self):
        t = Tracciatore()
        o = lambda x, s=0.9: Oggetto(x, 200, x + 120, 600, s, 0)
        prima = {p.numero: p.x1 for p in t.aggiorna([o(100), o(700)])}
        a = min(prima, key=prima.get)
        for k in range(1, 30):  # A va a destra; YOLO le elenca in ordine inverso
            dopo = t.aggiorna([o(700), o(100 + 5 * k, 0.2 if k == 10 else 0.9)])
            self.assertEqual({p.numero for p in dopo}, set(prima))
        self.assertAlmostEqual({p.numero: p.x1 for p in dopo}[a], 245, delta=10)
        # Sparisce per 10 immagini: assente subito, poi torna con lo stesso numero.
        for _ in range(10):
            self.assertNotIn(a, [p.numero for p in t.aggiorna([o(700)])])
        self.assertIn(a, [p.numero for p in t.aggiorna([o(700), o(290)])])

    def test_nessuna_persona(self):
        self.assertEqual(Tracciatore().aggiorna([]), [])


class Simulazione(unittest.TestCase):
    def test_p_e_pid(self):
        ferma, cammina = PROVE.values()
        for g in GUADAGNI.values():
            self.assertLess(riassumi(simula(g["rotazione"], ferma))["finale"], 1)
        p, pid = (riassumi(simula(GUADAGNI[m]["rotazione"], cammina))["finale"] for m in ("P", "PID"))
        self.assertLess(pid, p / 4)


if __name__ == "__main__":
    unittest.main()

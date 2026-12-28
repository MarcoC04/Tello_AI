"""Test automatici della fase 5: bersagli che si muovono.

  python -m unittest -v test_fase5
"""
import unittest
from unittest import mock

import numpy as np

import impostazioni as imp
from confronto_fase5 import crea_previsore
from tello_ia.aspetto import ALTRO, INCERTO, LUI, Album, Aspetto
from tello_ia.passeggio import Passeggio
from tello_ia.previsore import Previsore
from tello_ia.rilevatore import Oggetto
from tello_ia.stanza import ZONA
from volo_accelerato import volo_veloce


class Camminate(unittest.TestCase):
    def test_ripetibile_e_nella_zona(self):
        a, b = (Passeggio((0, 200), ZONA, seme=4) for _ in range(2))
        b.offset(100)  # chiederlo in ordine diverso non cambia il percorso
        for t in np.arange(0, 100, 0.7):
            np.testing.assert_allclose(a.offset(t), b.offset(t))
            x, y = a.partenza + a.offset(t)
            self.assertTrue(ZONA[0] - 40 < x < ZONA[1] + 40 and ZONA[2] - 40 < y < ZONA[3] + 40, (x, y))
        self.assertGreater(np.ptp([a.offset(t)[0] for t in range(100)]), 100)

    def test_non_va_addosso_al_drone(self):
        p = Passeggio((0, 200), ZONA, seme=1, dove_drone=lambda: (0, 210))
        self.assertGreater(min(np.linalg.norm(p.partenza + p.offset(t) - (0, 210)) for t in np.arange(5, 120, 0.1)), 60)


class Previsione(unittest.TestCase):
    def test_moto_regolare_e_giro_di_bussola(self):
        for inizio in (0, 175):  # anche passando da 180 a -180
            p = Previsore()
            for t in np.arange(0, 1.5, 0.05):
                p.osserva(t, (inizio + 10 * t + 180) % 360 - 180, 0.6)
            self.assertAlmostEqual(p.prevedi(1.45 + 0.6) - p.prevedi(1.45), 6, delta=3)

    def test_senza_storia_non_inventa(self):
        p = Previsore()
        self.assertIsNone(p.prevedi(1))
        p.osserva(0, 10, 0.5)
        self.assertIsNone(p.prevedi(1))


class Riconoscimento(unittest.TestCase):
    def test_album(self):
        a, vario = Album(), np.random.default_rng(0)
        tipo = lambda *v: (lambda q: q / np.linalg.norm(q))(np.array(v, float) + vario.normal(0, 0.05, 3))
        self.assertEqual(a.giudica(tipo(1, 0, 0)), INCERTO)  # non lo conosce ancora
        for _ in range(8):
            a.lui.append(tipo(1, 0.4, 0))
            a.altri.append(tipo(1, -0.4, 0))
        self.assertEqual(a.giudica(tipo(1, 0.4, 0)), LUI)
        self.assertEqual(a.giudica(tipo(1, -0.4, 0)), ALTRO)
        self.assertNotEqual(a.giudica(tipo(0, 0, 1)), LUI)   # una terza persona mai vista

    def test_rete_vera_sulle_due_persone(self):
        import cv2
        from tello_ia.stanza import FIGURE
        rete, foto = Aspetto(), {}
        for nome in ("persona", "persona2"):
            f = cv2.imread(str(FIGURE / f"{nome}.png"), cv2.IMREAD_UNCHANGED)
            a = f[..., 3:] / 255
            foto[nome] = (f[..., :3] * a + 190 * (1 - a)).astype(np.uint8)

        def impronta(nome, luce, lato):
            f = cv2.resize(foto[nome], None, fx=lato, fy=lato)
            f = np.clip(f * luce, 0, 255).astype(np.uint8)
            return rete.impronta(f, Oggetto(0, 0, f.shape[1], f.shape[0], 1, 0))
        album = Album()
        for luce in (0.8, 0.9, 1.0, 1.1):
            album.lui.append(impronta("persona", luce, 0.6))
            album.altri.append(impronta("persona2", luce, 0.6))
        for luce, lato in ((0.85, 0.4), (1.05, 0.8)):
            self.assertEqual(album.giudica(impronta("persona", luce, lato)), LUI)
            self.assertEqual(album.giudica(impronta("persona2", luce, lato)), ALTRO)


class Inseguimento(unittest.TestCase):
    def vola(self, seme=3, secondi=5):
        v = volo_veloce(seme, crea_previsore("rete"), True, persone="libere")
        v.drone.decolla()
        self.assertTrue(v.occhi.inizia_a_seguire(v.drone.permesso))
        v.avanza(secondi)
        self.assertIsNotNone(v.occhi.numero_seguito)
        return v

    def acceca(self, v):
        yolo = v.occhi._yolo
        yolo.volo = None

    def test_se_sparisce_ruota_ma_non_si_sposta(self):
        v = self.vola()
        self.acceca(v)
        comandi = []
        v.ogni_passo = lambda: comandi.append(v.drone._comando)
        v.avanza(8)
        comandi = comandi[5:]
        self.assertTrue(all(c.avanzamento == c.laterale == c.salita == 0 for c in comandi))
        self.assertTrue(any(c.rotazione for c in comandi))
        self.assertLessEqual(max(abs(c.rotazione) for c in comandi), imp.MAX_ROTAZIONE)
        self.assertIsNotNone(v.occhi.ricerca)

    def test_poi_rinuncia_e_cancella_le_impronte(self):
        v = self.vola()
        self.assertTrue(v.occhi._album.lui)
        self.acceca(v)
        v.avanza(imp.SECONDI_RICERCA + 2)
        self.assertIsNone(v.occhi.numero_seguito)
        self.assertFalse(v.occhi._album.lui or v.occhi._album.altri)
        self.assertFalse(any(v.drone._comando))

    def test_esc_mentre_cerca(self):
        v = self.vola()
        self.acceca(v)
        v.avanza(4)
        v.drone.blocca()
        v.avanza(1)
        self.assertEqual(v.sim.drone.rc, (0, 0, 0, 0))
        self.assertIsNone(v.occhi.numero_seguito)

    def test_scambio_di_numero(self):
        """Il tracciatore dà il numero del bersaglio a un'altra persona: il drone non ci casca."""
        v = self.vola(secondi=8)
        altro = lambda _, r: np.array([0.0, 0, 1, 0])
        v.occhi._album.altri.extend([altro(0, 0)] * 3)
        v.occhi._aspetto.impronta = altro
        numero = v.occhi.numero_seguito
        v.avanza(1)
        self.assertNotEqual(v.occhi.numero_seguito, numero)
        self.assertTrue(any("non è più la persona" in r for r in v.righe), v.righe)


class Impostazione(unittest.TestCase):
    def test_spento_sul_tello_vero(self):
        from tello_ia.occhi import crea_occhi
        self.assertFalse(imp.INSEGUIMENTO_IA["tello"])
        v = volo_veloce(1)
        for drone, acceso in (("tello", False), ("simulatore", True)):
            with mock.patch.object(imp, "DRONE", drone):
                self.assertEqual(crea_occhi(v.drone)._previsore is not None, acceso)


if __name__ == "__main__":
    unittest.main()

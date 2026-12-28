"""Test della grafica 3D (tello_ia/grafica3d.py).

  python -m unittest -v test_grafica
"""
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import psutil

from tello_ia.ambiente import RADICE
from tello_ia.grafica3d import PRONTE, ErroreGrafica, Grafica3D

STANZA = "soggiorno"
PERSONE = ["maglia_rossa", "camicia_rosa"]
CENTRO = (0.0, 0.0)


@unittest.skipUnless((PRONTE / f"{STANZA}.glb").exists(), "la stanza 3D non è ancora stata preparata")
class Grafica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = Grafica3D(STANZA, PERSONE)

    @classmethod
    def tearDownClass(cls):
        cls.g.chiudi()

    def punto(self, p, x, y, z, direzione):
        """Dove deve cadere un punto della stanza, secondo l'ottica di tellosim."""
        assi = np.stack(self.g.cam.basis(direzione))
        return self.g.cam.project((np.array([p], float) - [x, y, z]) @ assi.T)[0]

    def test_stessa_ottica_di_tellosim(self):
        """I piedi e la testa di una persona cadono dove dice la camera di tellosim."""
        import json
        alta = json.loads((PRONTE / "persone" / "persone.json").read_text(encoding="utf-8"))[PERSONE[0]]["altezza"]
        x, y = CENTRO[0], CENTRO[1] - 100
        self.g.dove = lambda t: [(PERSONE[0], x, y + 400, 180, 0, 0)]
        for scarto in (-18, 0, 18):
            r = self.g.riquadri(x, y, 150, scarto)[PERSONE[0]]
            testa = self.punto((x, y + 400, alta), x, y, 150, scarto)
            piedi = self.punto((x, y + 382, 0), x, y, 150, scarto)  # le punte, 18 cm più avanti
            self.assertAlmostEqual((r[0] + r[2]) / 2, (testa[0] + piedi[0]) / 2, delta=20)  # la posa non è simmetrica
            self.assertAlmostEqual(r[1], testa[1], delta=6)
            self.assertAlmostEqual(r[3], piedi[1], delta=12)

    def test_ripetibile_e_cammina(self):
        self.g.dove = lambda t: [(PERSONE[0], *CENTRO, 90, 60, t)]
        maschere = []
        for t in (1.0, 1.0, 1.4):
            self.g.riquadri(CENTRO[0], CENTRO[1] - 300, 100, 0, t)
            maschere.append(self.g.maschera)
        self.assertTrue((maschere[0] == maschere[1]).all())
        self.assertTrue((maschere[0] != maschere[2]).any())

    def test_chi_sta_davanti_copre(self):
        x, y = CENTRO
        self.g.dove = lambda t: [(PERSONE[0], x, y, 180, 0, 0), (PERSONE[1], x, y + 80, 180, 0, 0)]
        r = self.g.riquadri(x, y - 300, 120, 0)
        self.assertGreater(r[PERSONE[0]][4], 0.9)
        self.assertLess(r.get(PERSONE[1], (0,) * 5)[4], 0.5)

    def test_piu_thread_insieme(self):
        errori = []

        def usa(direzione):
            try:
                for _ in range(15):
                    self.assertEqual(self.g.render(*CENTRO, 120, direzione).shape, (720, 960, 3))
            except Exception as e:
                errori.append(e)
        gruppo = [threading.Thread(target=usa, args=(90 * i,)) for i in range(4)]
        [t.start() for t in gruppo]
        [t.join() for t in gruppo]
        self.assertEqual(errori, [])

    def test_nome_sbagliato(self):
        self.g.dove = lambda t: [("nessuno", 0, 0, 0, 0, 0)]
        with self.assertRaisesRegex(ErroreGrafica, "nessuno"):
            self.g.render(0, 0, 100, 0)
        self.g.dove = lambda t: []
        self.g.render(0, 0, 100, 0)  # e poi si può continuare


class Avvio(unittest.TestCase):
    def test_file_mancante(self):
        with self.assertRaisesRegex(FileNotFoundError, "cantina.glb"):
            Grafica3D("cantina")

    @unittest.skipUnless((PRONTE / f"{STANZA}.glb").exists(), "la stanza 3D non è ancora stata preparata")
    def test_se_il_figlio_muore_si_capisce(self):
        g = Grafica3D(STANZA)
        g._figlio.kill()
        with self.assertRaisesRegex(ErroreGrafica, "si è chiuso"):
            g.render(0, 0, 100, 0)
        g.chiudi()
        g.chiudi()  # due volte non è un errore

    @unittest.skipUnless((PRONTE / f"{STANZA}.glb").exists(), "la stanza 3D non è ancora stata preparata")
    def test_se_il_programma_muore_il_figlio_si_chiude(self):
        codice = ("from tello_ia.grafica3d import Grafica3D; import time; "
                  f"g = Grafica3D({STANZA!r}); print(g._figlio.pid, flush=True); time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-c", codice], cwd=Path(RADICE), stdout=subprocess.PIPE, text=True)
        pid = int(p.stdout.readline())
        self.assertTrue(psutil.pid_exists(pid))
        # Sotto Windows il python del venv ne avvia un secondo: va chiuso anche quello.
        for q in [*psutil.Process(p.pid).children(), psutil.Process(p.pid)]:
            if q.pid != pid:
                q.kill()
        p.stdout.close()
        p.wait()
        fine = time.time() + 5
        while psutil.pid_exists(pid) and time.time() < fine:
            time.sleep(0.05)
        self.assertFalse(psutil.pid_exists(pid))


if __name__ == "__main__":
    unittest.main()

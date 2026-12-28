"""Controlla che, durante l'uso, nessuna libreria provi a collegarsi a internet.

  python -m unittest -v test_privacy

Ogni motore gira in un processo separato che elabora un'immagine vuota mentre
annotiamo ogni tentativo di rete: le chiamate di Python e le connessioni del processo.
"""
import subprocess
import sys
import unittest

from tello_ia.ambiente import RADICE
from tello_ia.rilevatore import MOTORI

PROGRAMMA = """
import sys, threading, time
tentativi = []
RETE = ("socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request")
def spia(nome, dati):
    if nome in RETE:
        tentativi.append(nome + " " + str(dati)[:200])
        raise RuntimeError("rete bloccata dal test")
sys.addaudithook(spia)

import psutil
fine = False
def guarda():
    while not fine:
        io = psutil.Process()
        for p in [io, *io.children(recursive=True)]:  # anche il processo della grafica 3D
            try:
                connessioni = p.net_connections("inet")
            except psutil.Error:
                continue
            for c in connessioni:
                if c.raddr and c.raddr.ip not in ("127.0.0.1", "::1"):
                    tentativi.append("connessione a " + str(c.raddr))
        time.sleep(0.02)
t = threading.Thread(target=guarda); t.start()
try:
    import numpy as np
    from tello_ia.rilevatore import Rilevatore
    from tello_ia.tracciatore import Tracciatore
    from tello_ia.aspetto import Aspetto
    from tello_ia.previsore import Previsore
    Aspetto(), Previsore()
    r, b = Rilevatore(sys.argv[1], 640), Tracciatore()
    for _ in range(5):
        b.aggiorna(r.rileva(np.zeros((720, 960, 3), np.uint8))[0])
    time.sleep(3)  # tempo per eventuali invii in sottofondo
finally:
    fine = True; t.join()
print("TENTATIVI", tentativi)
sys.exit(1 if tentativi else 0)
"""


PROGRAMMA_VOCE = PROGRAMMA.replace("""    import numpy as np
    from tello_ia.rilevatore import Rilevatore
    from tello_ia.tracciatore import Tracciatore
    from tello_ia.aspetto import Aspetto
    from tello_ia.previsore import Previsore
    Aspetto(), Previsore()
    r, b = Rilevatore(sys.argv[1], 640), Tracciatore()
    for _ in range(5):
        b.aggiorna(r.rileva(np.zeros((720, 960, 3), np.uint8))[0])
""", """    import numpy as np
    from tello_ia.voce import Trascrittore
    Trascrittore().trascrivi(np.random.default_rng(0).normal(0, 0.1, 32000).astype(np.float32))
""")


INIZIO = PROGRAMMA.index("    import numpy as np")
FINE = PROGRAMMA.index("    time.sleep(3)")
PROGRAMMA_SIMULATORE = PROGRAMMA[:INIZIO] + """    from tello_ia.drone_sdk import crea_simulatore
    d = crea_simulatore(lambda _: None)
    with d.video() as v:
        assert d.decolla() and v.ultimo()
    d.chiudi()
""" + PROGRAMMA[FINE:]


class NessunaConnessione(unittest.TestCase):
    def test_simulatore(self):
        p = subprocess.run([sys.executable, "-c", PROGRAMMA_SIMULATORE], cwd=RADICE, text=True, timeout=90,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:])
        self.assertIn("TENTATIVI []", p.stdout)

    def test_voce(self):
        self.assertNotEqual(PROGRAMMA, PROGRAMMA_VOCE)
        p = subprocess.run([sys.executable, "-c", PROGRAMMA_VOCE], cwd=RADICE, text=True, timeout=90,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:])

    def test_llm_solo_su_questo_pc(self):
        import impostazioni as imp
        self.assertTrue(imp.OLLAMA.startswith("http://127.0.0.1:"))

    def test_motori(self):
        processi = {m: subprocess.Popen([sys.executable, "-c", PROGRAMMA, m], cwd=RADICE, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for m in MOTORI}
        for motore, p in processi.items():
            uscita, _ = p.communicate(timeout=90)
            with self.subTest(motore):
                self.assertEqual(p.returncode, 0, uscita[-1500:])
                self.assertIn("TENTATIVI []", uscita)


if __name__ == "__main__":
    unittest.main()

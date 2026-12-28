"""Controlla una cartella di codice Python SENZA eseguirlo, cercando ciò che serve ai malware.

  python -I controlla_codice.py CARTELLA

Legge la struttura del codice (non solo il testo), quindi non si fa ingannare da commenti
o spazi. Un risultato pulito riduce il rischio, ma non è una garanzia assoluta.
"""
import ast
import math
import pathlib
import re
import sys
from collections import Counter

MODULI = {
    "rete": "socket ssl http urllib requests httpx aiohttp ftplib smtplib telnetlib paramiko websocket websockets",
    "avvia programmi": "subprocess multiprocessing pty winreg ctypes cffi _winapi win32api win32con pexpect",
    "cifratura (ransomware)": "cryptography Crypto Cryptodome nacl pyAesCrypt rsa hashlib secrets",
    "codice nascosto": "pickle marshal shelve dill base64 binascii codecs zlib bz2 lzma runpy importlib",
    "spia tastiera/schermo": "pynput keyboard mouse pyautogui mss pyperclip win32clipboard sqlite3 browser_cookie3",
}
MODULI = {m: tipo for tipo, elenco in MODULI.items() for m in elenco.split()}
CHIAMATE = {
    "eval": "esegue testo", "exec": "esegue testo", "compile": "esegue testo", "__import__": "import nascosto",
    "system": "avvia programmi", "popen": "avvia programmi", "startfile": "avvia programmi",
    "remove": "cancella", "unlink": "cancella", "rmtree": "cancella", "rmdir": "cancella",
    "rename": "rinomina file", "write_bytes": "scrive file", "write_text": "scrive file",
    "rglob": "elenca file", "walk": "elenca file", "expanduser": "cartella utente", "home": "cartella utente",
}
BINARI = {".exe", ".dll", ".pyd", ".so", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi", ".lnk", ".pyc", ".pkl", ".pt"}


def nome(n):
    parti = []
    while isinstance(n, ast.Attribute):
        parti.append(n.attr)
        n = n.value
    return ".".join([n.id if isinstance(n, ast.Name) else "?", *reversed(parti)])


def disordine(t):
    """Entropia: i dati cifrati o compressi sono molto più "disordinati" del testo."""
    return -sum(c / len(t) * math.log2(c / len(t)) for c in Counter(t).values())


def esamina(p):
    albero = ast.parse(p.read_text(encoding="utf-8"))
    for n in ast.walk(albero):
        moduli = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) and not n.level else []
        for m in moduli:
            if tipo := MODULI.get(m.split(".")[0]):
                yield n.lineno, tipo, f"import {m}"
        if isinstance(n, ast.Call):
            f = nome(n.func)
            ultimo = f.split(".")[-1]
            if ultimo in CHIAMATE and f not in ("re.compile",) and not f.startswith("self."):
                yield n.lineno, CHIAMATE[ultimo], f + "(...)"
            if f == "open":
                modo = next((k.value for k in n.keywords if k.arg == "mode"), n.args[1] if len(n.args) > 1 else None)
                if modo is not None and not (isinstance(modo, ast.Constant) and set(str(modo.value)) <= set("rbt")):
                    yield n.lineno, "scrive file", "open(..., scrittura)"
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)) and len(n.value) > 200:
            t = n.value if isinstance(n.value, str) else n.value.decode("latin1")
            if " " not in t.strip() or disordine(t) > 5.3:
                yield n.lineno, "testo sospetto", f"{len(t)} caratteri, forse dati nascosti"
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            for u in re.findall(r"(?:https?|ftp|udp|wss?)://[^\s'\"]+|\b\d{1,3}(?:\.\d{1,3}){3}\b", n.value):
                yield n.lineno, "indirizzo", u


def main():
    radice = pathlib.Path(sys.argv[1])
    file = [p for p in radice.rglob("*") if p.is_file()]
    totale = 0
    for p in sorted(file):
        trovati = [(0, "file eseguibile o binario", p.suffix)] if p.suffix.lower() in BINARI else []
        if p.suffix == ".py":
            trovati += sorted(set(esamina(p)))
        for riga, tipo, che_cosa in trovati:
            print(f"  {p.relative_to(radice)}:{riga}  [{tipo}] {che_cosa}")
        totale += len(trovati)
    print(f"{len(file)} file esaminati, {totale} punti da guardare a mano")


if __name__ == "__main__":
    main()

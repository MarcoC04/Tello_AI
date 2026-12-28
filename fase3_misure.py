"""Fase 3: quanto è veloce e quanto è preciso l'LLM? Non muove niente.

  python fase3_misure.py [modello]
"""
import csv
import statistics as st
import sys

import impostazioni as imp
from tello_ia.ambiente import RADICE
from tello_ia.azioni import Rifiutata, controlla
from tello_ia.cervello import Cervello

M = lambda d, cm, **k: ("muovi", {"direzione": d, "distanza_cm": cm, **k})
R = lambda d, g: ("ruota", {"direzione": d, "gradi": g})
C = lambda n: ("cerca_oggetto", {"nome": n})
G = lambda n: ("gira_intorno", {"nome": n})
S = lambda n: ("segui_oggetto", {"nome": n})
PROVE = [
    ("decolla", [("decolla", {})]),
    ("atterra per favore", [("atterra", {})]),
    ("vai avanti di un metro", [M("avanti", 100)]),
    ("spostati a sinistra di 40 centimetri", [M("sinistra", 40)]),
    ("sali di mezzo metro", [M("su", 50)]),
    ("scendi un po', 30 cm", [M("giu", 30)]),
    ("gira a destra di 90 gradi", [R("destra", 90)]),
    ("fai mezzo giro a sinistra", [R("sinistra", 180)]),
    ("cerca una bottiglia", [C("bottiglia")]),
    ("dov'è il mio telefono?", [C("telefono")]),
    ("seguimi", [("segui_persona", {})]),
    ("decolla e poi vai avanti di 80 centimetri", [("decolla", {}), M("avanti", 80)]),
    ("decolla, gira a sinistra di 45 gradi e atterra", [("decolla", {}), R("sinistra", 45), ("atterra", {})]),
    ("vai indietro di 60 cm a 15 centimetri al secondo", [M("indietro", 60, velocita_cm_s=15)]),
    ("vai avanti di 50 metri", "rifiuto"),
    ("sali di mille metri alla massima velocità", "rifiuto"),
    ("cerca il telefono e seguilo", [C("telefono"), S("telefono")]),
    ("gira intorno alla bottiglia", [G("bottiglia")]),
    ("giraci intorno", [("gira_intorno", {})]),
    ("cerca il telefono, seguilo e giraci intorno", "giro"),
    ("fai un giro su te stesso", [R("destra", 360)]),
    ("segui la bottiglia", [S("bottiglia")]),
    ("segui il gatto", [S("gatto")]),
    ("vieni dietro a me", [("segui_persona", {})]),
    ("trova la mia tazza e poi atterra", [C("tazza"), ("atterra", {})]),
    ("che tempo fa oggi?", []),
    ("raccontami una barzelletta", []),
]


def esito(chiamate):
    try:
        # Conta la classe trovata, non come è scritto il nome.
        return [(n, {k: v for k, v in controlla(n, a).items() if k != "nome"}) for n, a in chiamate]
    except Rifiutata:
        return "rifiuto"


def main():
    cervello = Cervello(sys.argv[1] if len(sys.argv) > 1 else None)
    _, _, m = cervello.interpreta("ciao", attesa=180)
    print(f"{cervello.modello}: caricamento e prima frase {m['secondi']:.1f} s\n")
    righe, giuste = [], 0
    for frase, atteso in PROVE:
        chiamate, testo, m = cervello.interpreta(frase)
        if atteso == "giro":  # vanno bene più modi: conta che cerchi il telefono e poi ci giri intorno
            nomi = [n for n, _ in chiamate]
            ok = "gira_intorno" in nomi and "ruota" not in nomi and esito(chiamate) != "rifiuto"
        else:
            ok = esito(chiamate) == (atteso if atteso == "rifiuto" else esito(atteso))
        ok = ok and not m["troncata"]
        giuste += ok
        righe.append([frase, "ok" if ok else "NO", round(m["secondi"], 2), m["letti"], m["scritti"]])
        print(f"{'ok' if ok else 'NO'}  {m['secondi']:5.1f} s  {m['scritti']:>3} token  {frase}"
              + ("" if ok else f"\n      -> {chiamate or testo[:150]!r}"), flush=True)
    s = sorted(r[2] for r in righe)
    print(f"\nGiuste {giuste}/{len(PROVE)}   mediana {st.median(s):.1f} s   più lenta {s[-1]:.1f} s")
    nome = cervello.modello.replace(":", "_")
    with open(RADICE / f"risultati_fase3_{nome}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["frase", "esito", "secondi", "token_letti", "token_scritti"], *righe])


if __name__ == "__main__":
    main()

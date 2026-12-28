"""Fase 2: P contro PID su un drone calcolato (solo rotazione).

Con la webcam il comando non muove niente, quindi non si vede se il controllo
funziona davvero. Qui il cerchio si chiude: il comando gira il drone, il drone
cambia ciò che vede. I numeri del drone sono IPOTESI plausibili, non misure.
"""
from tello_ia.controllo import GUADAGNI, PID
import impostazioni as imp

FPS = 30
MEZZO_CAMPO = 28.0      # gradi visibili da ogni lato (ipotesi)
GRADI_PER_COMANDO = 1.0  # comando 40 -> 40 gradi al secondo (ipotesi)
RITARDO = 0.20          # secondi tra ciò che accade e il comando: video + calcolo + radio (ipotesi)
INERZIA = 0.20          # secondi che il drone impiega a cambiare velocità (ipotesi)


def simula(guadagni, persona, secondi=12):
    """persona(t) = angolo della persona in gradi. Restituisce l'errore in gradi nel tempo."""
    pid, dt = PID(*guadagni, imp.MAX_ROTAZIONE), 1 / FPS
    angolo = velocita = 0.0
    coda = [0.0] * round(RITARDO * FPS)
    errori = []
    for i in range(int(secondi * FPS)):
        errore = persona(i * dt) - angolo
        errori.append(errore)
        coda.append(pid.calcola(max(-1, min(1, errore / MEZZO_CAMPO)), dt))
        velocita += (coda.pop(0) * GRADI_PER_COMANDO - velocita) * dt / INERZIA
        angolo += velocita * dt
    return errori


def riassumi(errori, iniziale=20):
    ultimi = errori[-2 * FPS:]
    assestato = next((i / FPS for i in range(len(errori)) if all(abs(e) < 2 for e in errori[i:])), None)
    return {
        "oltre": max(0.0, -min(errori)),
        "finale": sum(abs(e) for e in ultimi) / len(ultimi),
        "assestato": assestato,
    }


PROVE = {
    "Persona ferma, 20 gradi a destra": lambda t: 20.0,
    "Persona che cammina di lato (10 gradi/s)": lambda t: 10.0 * t,
}


def main():
    for nome, persona in PROVE.items():
        print(f"\n{nome}")
        print(f"  {'':<5}{'errore finale':>15}{'supera di':>12}{'entro 2 gradi dopo':>21}")
        for modo in GUADAGNI:
            r = riassumi(simula(GUADAGNI[modo]["rotazione"], persona))
            quando = f"{r['assestato']:.1f} s" if r["assestato"] is not None else "mai"
            print(f"  {modo:<5}{r['finale']:>11.1f} gradi{r['oltre']:>6.1f} gradi{quando:>18}")


if __name__ == "__main__":
    main()

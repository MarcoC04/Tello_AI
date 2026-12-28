"""Dove il drone può volare: un rettangolo intorno al decollo, meno i mobili alti.

Il drone non vede di lato né dietro. Per girare intorno a chi cammina deve quindi sapere PRIMA
dove sono i muri. Nel simulatore lo dice la stanza; per il Tello vero lo scrivi tu in
impostazioni.py (AREA_VOLO). Le coordinate sono in cm dal punto di decollo, y = avanti.
"""
MARGINE = 60    # cm: quanto stare lontani da muri e mobili
RIENTRO = 12    # cm/s
ANTICIPO = 1.2  # secondi: il drone ha inerzia, si guarda dove sarà tra poco


class Area:
    def __init__(self, avanti, indietro, sinistra, destra, mobili=()):
        """mobili: (x0, x1, y0, y1, z0, z1)"""
        self.x0, self.x1, self.y0, self.y1 = -sinistra + MARGINE, destra - MARGINE, -indietro + MARGINE, avanti - MARGINE
        self.mobili = [(a - MARGINE, b + MARGINE, c - MARGINE, d + MARGINE, z0, z1) for a, b, c, d, z0, z1 in mobili]

    def quota_minima(self, x, y, quota):
        """Sopra un mobile non si scende: serve restare 35 cm più in alto."""
        return max((z1 + 35 for a, b, c, d, _, z1 in self.mobili if a < x < b and c < y < d and quota > z1), default=0)

    def limita(self, x, y, quota, vx, vy):
        """Toglie dalla velocità la parte che porterebbe contro qualcosa. Il resto rimane: si scivola lungo il bordo.
        Se il drone è già finito nel margine, lo riporta fuori piano."""
        def bordi(vx, vy):
            if (x + vx * ANTICIPO > self.x1 and vx > 0) or (x + vx * ANTICIPO < self.x0 and vx < 0):
                vx = 0
            if (y + vy * ANTICIPO > self.y1 and vy > 0) or (y + vy * ANTICIPO < self.y0 and vy < 0):
                vy = 0
            if x > self.x1 or x < self.x0:
                vx = min(vx, -RIENTRO) if x > self.x1 else max(vx, RIENTRO)
            if y > self.y1 or y < self.y0:
                vy = min(vy, -RIENTRO) if y > self.y1 else max(vy, RIENTRO)
            return vx, vy

        vx, vy = bordi(vx, vy)
        for a, b, c, d, z0, z1 in self.mobili:
            px, py = x + vx * ANTICIPO, y + vy * ANTICIPO
            if not (a < px < b and c < py < d and z0 - 25 < quota < z1 + 25):
                continue
            # Da quale lato siamo? Quello da cui siamo più fuori (o meno dentro).
            lati = {(-1, 0): a - x, (1, 0): x - b, (0, -1): c - y, (0, 1): y - d}
            nx, ny = max(lati, key=lati.get)
            verso_dentro = min(0, vx * nx + vy * ny - (RIENTRO if lati[nx, ny] < 0 else 0))
            vx, vy = vx - verso_dentro * nx, vy - verso_dentro * ny
        return bordi(vx, vy)

"""Costruisce le stanze 3D del simulatore con Blender e ne calcola la luce, una volta per tutte.

  strumenti/blender/blender-5.3.1-windows-x64/blender.exe -b --factory-startup --offline-mode -t 6
      --python-exit-code 1 -P grafica/crea_stanze.py -- soggiorno finale CARTELLA_DI_LAVORO

Al posto di "soggiorno": ufficio. Al posto di "finale": bozza (veloce, per provare).

1. Mette insieme pareti, mobili (Poly Haven) e oggetti modellati qui sotto (telefono, TV, libri...).
2. Cycles calcola quanta luce arriva su ogni punto, rimbalzi compresi, e la salva in immagini ("lightmap").
3. Esporta grafica/pronte/<stanza>.glb e .json, nel formato descritto in REGOLE.md.

Misure in metri; solo il json finale è in centimetri. I mobili guardano verso -y; `giro` li ruota (gradi, antiorario).
"""
import json
import math
import os
import random
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

RADICE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORGENTI = os.path.join(RADICE, "grafica", "sorgenti")
PRONTE = os.path.join(RADICE, "grafica", "pronte")
STANZA, QUALITA, LAVORO = sys.argv[sys.argv.index("--") + 1:]
FINALE = QUALITA == "finale"
TEX = os.path.join(LAVORO, f"tex_{STANZA}")
os.makedirs(TEX, exist_ok=True)
SCALA_LUCE = 4.0
CAMPIONI = 320 if FINALE else 60
LATI = {"mura": 2048, "mobili": 2048, "piante": 1024, "telefono": 256, "bottiglia": 512}
if not FINALE:
    LATI = {k: v // 2 for k, v in LATI.items()}
T0 = time.time()

caso = random.Random(3)
materiali = {}    # nome -> che cosa serve per ricrearlo all'esportazione
gruppi = {}       # nome del gruppo -> oggetti che condividono una lightmap
ostacoli = []


def dico(*x):
    print(f"[{time.time() - T0:6.1f}s]", *x, flush=True)


# --- immagini -------------------------------------------------------------------------------------
def leggi(percorso, lato):
    im = bpy.data.images.load(percorso)
    im.scale(lato, lato)
    a = np.empty(lato * lato * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(lato, lato, 4)[..., :3]


def salva(nome, a, qualita=88):
    """a: righe dal basso, valori 0-1 già pronti per lo schermo. Restituisce l'immagine su disco."""
    h, w = a.shape[:2]
    im = bpy.data.images.new("tmp", w, h, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.dstack([np.clip(a, 0, 1), np.ones((h, w))]).astype(np.float32).ravel())
    p = os.path.join(TEX, nome + ".jpg")
    im.filepath_raw, im.file_format = p, "JPEG"
    bpy.context.scene.render.image_settings.quality = qualita
    im.save(filepath=p, quality=qualita)
    bpy.data.images.remove(im)
    im = bpy.data.images.load(p)
    im.name = nome
    return im


def sfoca(a, r):
    """Sfocatura morbida (gaussiana). In orizzontale l'immagine si richiude su se stessa, in verticale no."""
    m = min(3 * r, a.shape[0])
    q = np.pad(a, ((m, m), (0, 0)), "edge" if r < 10 else "symmetric")
    s = 2 * (math.pi * 0.8 * r) ** 2
    f = np.exp(-s * (np.fft.fftfreq(q.shape[0])[:, None] ** 2 + np.fft.rfftfreq(q.shape[1])[None] ** 2))
    return np.fft.irfft2(np.fft.rfft2(q) * f, q.shape)[m:-m]


def riempi_tutto(a, pieno):
    """Riempie ogni buco con i colori vicini, partendo da copie sempre più piccole dell'immagine."""
    if pieno.all() or min(pieno.shape) < 2:
        return a
    h, w = pieno.shape
    p = pieno.reshape(h // 2, 2, w // 2, 2)
    n = p.sum((1, 3))
    piccola = (a * pieno[..., None]).reshape(h // 2, 2, w // 2, 2, 3).sum((1, 3)) / np.maximum(n, 1)[..., None]
    sotto = riempi_tutto(piccola, n > 0).repeat(2, 0).repeat(2, 1)
    return np.where(pieno[..., None], a, sotto)


def senza_nero(a, foglia):
    """Nelle foto di foglie ed etichette il fondo da ritagliare è nero: lo si copre, così i bordi non sono neri."""
    vuoto = a.max(-1) < (0.07 if foglia else 0.05)
    if foglia:
        for _ in range(3):
            vuoto = vuoto | np.roll(vuoto, 1, 0) | np.roll(vuoto, -1, 0) | np.roll(vuoto, 1, 1) | np.roll(vuoto, -1, 1)
        return riempi_tutto(a, ~vuoto)
    fuori = np.zeros_like(vuoto)     # solo il nero attorno all'etichetta, non quello delle scritte
    fuori[[0, -1]], fuori[:, [0, -1]] = vuoto[[0, -1]], vuoto[:, [0, -1]]
    while True:
        prima = fuori.sum()
        for _ in range(20):
            q = fuori.copy()
            q[1:] |= fuori[:-1]; q[:-1] |= fuori[1:]; q[:, 1:] |= fuori[:, :-1]; q[:, :-1] |= fuori[:, 1:]
            fuori = q & vuoto
        if fuori.sum() == prima:
            break
    for _ in range(2):
        fuori = fuori | np.roll(fuori, 1, 0) | np.roll(fuori, -1, 0) | np.roll(fuori, 1, 1) | np.roll(fuori, -1, 1)
    a = a.copy()
    a[fuori] = np.array(VETRO) ** (1 / 2.2)
    return a


# --- materiali ------------------------------------------------------------------------------------
def materiale(nome, immagine=None, colore=(0.8, 0.8, 0.8), luminoso=None, emette=0.0, tinta=None):
    """luminoso: schermi e lampade, con luce fissa. emette: quanta luce mandano nella stanza."""
    if nome in materiali:
        return bpy.data.materials[nome]
    if immagine is None:  # colore lineare -> immagine piccola, così tutti i materiali sono uguali
        c = np.array(colore, float) ** (1 / 2.2)
        immagine = salva("c_" + nome, np.tile(c, (8, 8, 1)), 95)
    m = bpy.data.materials.new(nome)
    materiali[nome] = dict(img=immagine, luminoso=luminoso)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    t, d, o = n.new("ShaderNodeTexImage"), n.new("ShaderNodeBsdfDiffuse"), n.new("ShaderNodeOutputMaterial")
    uv = n.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    l.new(uv.outputs[0], t.inputs[0])
    t.image = immagine
    if emette:
        d = n.new("ShaderNodeEmission")
        d.inputs[1].default_value = emette
    l.new(t.outputs[0], d.inputs[0])
    l.new(d.outputs[0], o.inputs[0])
    return m


def da_poly(cartella, nome, lato, tinta=1.0, contrasto=1.0):
    """Materiale per pareti e pavimenti: colore per ombre dei solchi (AO), se ci sono."""
    d = os.path.join(SORGENTI, "materiali", cartella, "textures")
    f = os.listdir(d)
    a = leggi(os.path.join(d, next(x for x in f if "_diff" in x or "_col_" in x)), lato)
    # I rilievi veri non si esportano: un'ombra leggera ricavata dalle normali li fa intuire.
    q = leggi(os.path.join(d, next(x for x in f if "_nor_gl" in x)), lato)
    a = a * np.clip(1 + 0.55 * ((q[..., 1:2] - 0.5) - 0.4 * (q[..., :1] - 0.5)), 0.6, 1.35)
    media = a.mean((0, 1), keepdims=True)
    a = np.clip((media + (a - media) * contrasto) * tinta, 0, 1)
    return materiale(nome, salva("m_" + nome, a, 86))


# --- maglie ---------------------------------------------------------------------------------------
def oggetto(nome, maglia, gruppo):
    o = bpy.data.objects.new(nome, maglia)
    bpy.context.scene.collection.objects.link(o)
    gruppi.setdefault(gruppo, []).append(o)
    return o


def maglia(nome, punti, facce, mat, uv=None, liscia=False, passo=1.0):
    """uv: una coppia per ogni vertice di ogni faccia. Senza, si proiettano le coordinate: 1 giro ogni `passo` metri."""
    me = bpy.data.meshes.new(nome)
    me.from_pydata([tuple(p) for p in punti], [], facce)
    me.materials.append(mat)
    me.update()
    strato = me.uv_layers.new(name="UVMap")
    for i, f in enumerate(me.polygons):
        f.use_smooth = liscia
        k = max(range(3), key=lambda a: abs(f.normal[a]))
        assi = ((1, 2), (0, 2), (0, 1))[k]
        for j, li in enumerate(f.loop_indices):
            c = me.vertices[me.loops[li].vertex_index].co
            strato.data[li].uv = uv[i][j] if uv else (c[assi[0]] / passo, c[assi[1]] / passo)
    return me


def verso_fuori(me, centro=None):
    """Tutte le facce guardano in fuori (o, con `centro`, dalla parte opposta a quel punto)."""
    b = bmesh.new()
    b.from_mesh(me)
    if centro is None:
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
    else:
        bmesh.ops.reverse_faces(b, faces=[f for f in b.faces if f.normal.dot(f.calc_center_median() - Vector(centro)) < 0])
    b.to_mesh(me)
    b.free()
    return me


def scatola(x0, x1, y0, y1, z0, z1, mat, gruppo="mobili", smusso=0.0, passo=1.0, ostacolo=None, m=None):
    p = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    me = maglia("scatola", p, f, mat, passo=passo)
    if smusso:
        b = bmesh.new()
        b.from_mesh(me)
        bmesh.ops.bevel(b, geom=b.edges[:], offset=smusso, segments=3, affect="EDGES", profile=0.5)
        b.to_mesh(me)
        b.free()
    if m:
        me.transform(m)
    if ostacolo:
        aggiungi_ostacolo(ostacolo, [me])
    return oggetto("scatola", me, gruppo)


def tubo(profilo, mat, x=0, y=0, z=0, lati=32, gruppo="mobili", uv_giri=1.0):
    """Solido di rotazione: profilo = [(raggio, quota), ...] dal basso."""
    p, f, uv = [], [], []
    alto = max(q[1] for q in profilo) - min(q[1] for q in profilo) or 1
    for r, q in profilo:
        for i in range(lati):
            a = 2 * math.pi * i / lati
            p.append((x + r * math.cos(a), y + r * math.sin(a), z + q))
    for k in range(len(profilo) - 1):
        for i in range(lati):
            j = (i + 1) % lati
            f.append((k * lati + i, k * lati + j, (k + 1) * lati + j, (k + 1) * lati + i))
            v0, v1 = ((profilo[k + d][1] - profilo[0][1]) / alto for d in (0, 1))
            u0, u1 = i / lati * uv_giri, (i + 1) / lati * uv_giri
            uv.append(((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    return oggetto("tubo", maglia("tubo", p, f, mat, uv, liscia=True), gruppo)


def quadro(p0, dx, dy, mat, gruppo, nome="piano"):
    """Rettangolo con l'immagine del materiale distesa sopra una volta. Si vede dal lato dx × dy."""
    p0, dx, dy = Vector(p0), Vector(dx), Vector(dy)
    return oggetto(nome, maglia(nome, [p0, p0 + dx, p0 + dx + dy, p0 + dy], [(0, 1, 2, 3)], mat,
                                [((0, 0), (1, 0), (1, 1), (0, 1))]), gruppo)


def aggiungi_ostacolo(nome, maglie):
    v = np.array([tuple(q.co) for me in maglie for q in me.vertices])
    a, b = v.min(0) * 100, v.max(0) * 100
    ostacoli.append(dict(nome=nome, x=round((a[0] + b[0]) / 2, 1), y=round((a[1] + b[1]) / 2, 1),
                         largo_x=round(b[0] - a[0], 1), largo_y=round(b[1] - a[1], 1),
                         z0=round(max(0, a[2]), 1), z1=round(b[2], 1)))


# --- mobili di Poly Haven -------------------------------------------------------------------------
_modelli = {}
MASSIMO = {"potted_plant_01_leaves": 16000, "potted_plant_01_pebbles": 2500, "potted_plant_01_stem": 2500,
           "potted_plant_02_dirt": 1500, "potted_plant_02_leaves": 8000, "drawer_cabinet": 5000,
           "modern_wooden_cabinet_body": 6000, "dining_chair_02": 6000, "desk_lamp_arm_01": 6000}


TINTE = {"side_table_01": 0.80, "sofa_02": 1.35, "modern_arm_chair_01": 1.25}  # schiarire o scurire un modello


VETRO = (0.030, 0.085, 0.035)   # colore della bottiglia (cambia da stanza a stanza)


def modello(nome, lato=1024, senza=()):
    if nome in _modelli:
        return _modelli[nome]
    prima, mat_prima = set(bpy.data.objects), set(bpy.data.materials)
    bpy.ops.import_scene.gltf(filepath=os.path.join(SORGENTI, "mobili", nome, nome + ".gltf"))
    bpy.context.view_layer.update()
    nuovi = [o for o in bpy.data.objects if o not in prima]
    for m in [m for m in bpy.data.materials if m not in mat_prima]:
        immagini = [n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        diff = [i for i in immagini if "_diff" in i.name]
        arm = [i for i in immagini if "_arm" in i.name]
        chiave = f"{nome}/{m.name}"
        if diff:
            a = leggi(bpy.path.abspath(diff[0].filepath), lato)
            if arm:
                a = a * np.clip(leggi(bpy.path.abspath(arm[0].filepath), lato)[..., :1], 0.05, 1) ** 0.6
            if "leaves" in diff[0].name or "label" in diff[0].name:
                a = senza_nero(a, "leaves" in diff[0].name)
            q = materiale(chiave, salva(m.name, a * TINTE.get(nome, 1)))
        else:
            p = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            q = materiale(chiave, colore=tuple(p.inputs["Base Color"].default_value)[:3] if p else (0.5,) * 3)
        m["nuovo"] = q.name
    maglie = []
    for o in nuovi:
        if o.type == "MESH" and not any(s in o.name for s in senza):
            tri = sum(len(p.vertices) - 2 for p in o.data.polygons)
            limite = MASSIMO.get(o.name, 12000)
            if tri > limite:
                d = o.modifiers.new("d", "DECIMATE")
                d.ratio = limite / tri
            me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            me.transform(o.matrix_world)
            b = bmesh.new()
            b.from_mesh(me)
            via = [i for i, m in enumerate(me.materials) if any(s in m.name for s in senza)]
            bmesh.ops.delete(b, geom=[f for f in b.faces if f.material_index in via], context="FACES")
            b.to_mesh(me)
            b.free()
            for i, m in enumerate(me.materials):
                me.materials[i] = bpy.data.materials[m["nuovo"]]
            while len(me.uv_layers) > 1:
                me.uv_layers.remove(me.uv_layers[-1])
            me.uv_layers[0].name = "UVMap"
            maglie.append((o.name, me))
    for o in nuovi:
        bpy.data.objects.remove(o)
    _modelli[nome] = maglie
    return maglie


def metti(nome, x, y, giro=0, scala=1, z=0, gruppo="mobili", ostacolo=True, lato=1024, senza=()):
    s = scala if isinstance(scala, tuple) else (scala,) * 3
    m = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(giro), 4, "Z") @ Matrix.Diagonal((*s, 1))
    fatte = []
    for n, me in modello(nome, lato, senza):
        me = me.copy()
        me.transform(m)
        oggetto(n, me, gruppo)
        fatte.append(me)
    if ostacolo:
        aggiungi_ostacolo(ostacolo if isinstance(ostacolo, str) else nome, fatte)


# --- la scatola della stanza ----------------------------------------------------------------------
def parete(origine, asse, lungo, alto, mat, finestre=(), passo=2.0, spessore=0.22, stipite=None):
    """Parete vista da dentro. `asse`: direzione lungo la parete, con l'interno alla sua sinistra.
    finestre: [(da, a, sotto, sopra)]. I vertici sono in comune: la lightmap non ha cuciture."""
    origine, asse = Vector(origine), Vector(asse)
    tagli = sorted({0, lungo, *(v for f in finestre for v in f[:2])})
    quote = sorted({0, alto, *(v for f in finestre for v in f[2:])})
    punti = [origine + asse * a + Vector((0, 0, q)) for q in quote for a in tagli]
    n, facce, uv = len(tagli), [], []
    dentro = Vector((asse.y, -asse.x, 0)).dot(origine + asse * lungo / 2) > 0  # la faccia va verso il centro
    verso = -1 if dentro else 1
    for i in range(len(quote) - 1):
        for j in range(n - 1):
            ca, cq = (tagli[j] + tagli[j + 1]) / 2, (quote[i] + quote[i + 1]) / 2
            if any(f[0] < ca < f[1] and f[2] < cq < f[3] for f in finestre):
                continue
            facce.append((i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j)[::verso])
            uv.append([(tagli[j + a] / passo, quote[i + b] / passo) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))][::verso])
    oggetto("parete", maglia("parete", punti, facce, mat, uv), "mura")
    fuori = Vector((asse.y, -asse.x, 0))
    fuori = fuori if (origine + asse * lungo / 2 + fuori).length > (origine + asse * lungo / 2).length else -fuori
    for a0, a1, q0, q1 in finestre:  # lo spessore del muro attorno alla finestra
        p = [origine + asse * a + Vector((0, 0, q)) + fuori * s for s in (0, spessore)
             for a, q in ((a0, q0), (a1, q0), (a1, q1), (a0, q1))]
        me = maglia("stipite", p, [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)], stipite or mat, passo=passo)
        c = origine + asse * (a0 + a1) / 2 + Vector((0, 0, (q0 + q1) / 2)) + fuori * spessore / 2
        verso_fuori(me, c)
        me.flip_normals()
        oggetto("stipite", me, "mura")
    return fuori


def infisso(origine, asse, fuori, f, mat, colonne, righe, grosso=0.05):
    """Telaio e traversine di una finestra, più il panorama dietro."""
    origine, asse = Vector(origine), Vector(asse)
    a0, a1, q0, q1 = f[0] + 0.003, f[1] - 0.003, f[2] + 0.003, f[3] - 0.003  # non a filo col muro: farebbe grana

    def barra(da, a, b, c, g=grosso):
        p = [origine + asse * v + Vector((0, 0, q)) + fuori * s for s in (0.08, 0.08 + g) for v, q in
             ((da, b), (a, b), (a, c), (da, c))]
        me = maglia("infisso", p, [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], mat)
        oggetto("infisso", verso_fuori(me), "mobili")
    for i in range(colonne + 1):
        v = a0 + (a1 - a0) * i / colonne
        s = grosso if i in (0, colonne) else grosso * 0.6
        v0 = v if i == 0 else v - s if i == colonne else v - s / 2
        barra(v0, v0 + s, q0, q1)
    for i in range(righe + 1):
        v = q0 + (q1 - q0) * i / righe
        s = grosso if i in (0, righe) else grosso * 0.6
        v0 = v if i == 0 else v - s if i == righe else v - s / 2
        barra(a0, a1, v0, v0 + s)
    if "panorama" not in materiali:  # un grande anello attorno alla casa: si vede da ogni finestra
        lati, raggio, basso, cima, giri = 72, 14, -6, 10, 3
        ang = [2 * math.pi * k / lati for k in range(lati)]
        p = [(raggio * math.cos(a), raggio * math.sin(a), z) for z in (basso, cima) for a in ang]
        facce = [((k + 1) % lati, k, k + lati, (k + 1) % lati + lati) for k in range(lati)]
        uv = [[((k + d) * giri / lati, v) for d, v in ((1, 0), (0, 0), (0, 1), (1, 1))] for k in range(lati)]
        oggetto("panorama", maglia("panorama", p, facce, panorama(), uv), "luminosi").hide_render = True
    centro = origine + asse * (a0 + a1) / 2 + fuori * 0.15 + Vector((0, 0, (q0 + q1) / 2))
    portale(centro, fuori, a1 - a0, q1 - q0)
    return centro


def portale(centro, fuori, largo, alto):
    """Dice a Cycles da dove entra la luce del cielo: molta meno grana."""
    l = bpy.data.lights.new("portale", "AREA")
    l.shape, l.size, l.size_y = "RECTANGLE", largo, alto
    l.cycles.is_portal = True
    o = bpy.data.objects.new("portale", l)
    o.location = centro
    o.rotation_euler = (-fuori).to_track_quat("-Z", "Z").to_euler()
    bpy.context.scene.collection.objects.link(o)


def panorama():
    if "panorama" in materiali:
        return bpy.data.materials["panorama"]
    r = np.random.default_rng(5)
    h, w = 512, 1024
    y = np.linspace(0, 1, h)[:, None]
    rumore = sum(sfoca(r.random((h, w)), k) * k for k in (3, 7, 15, 31))
    rumore = (rumore - rumore.mean()) / rumore.std()
    nubi = sum(sfoca(r.random((h, w)), k) * k * k for k in (9, 18, 36, 60))
    nubi = np.clip((nubi - nubi.mean()) / nubi.std() * 0.22 + 0.4, 0, 1)[..., None]
    cielo = np.array([0.62, 0.78, 0.95]) * (1 - y[..., None] * 0.18) * (1 - nubi) + nubi * np.array([0.97, 0.98, 1])
    x = np.arange(w) / w * 2 * math.pi  # giri interi: i due lati dell'immagine combaciano
    chioma = 0.46 + 0.03 * np.sin(x * 2) + 0.022 * np.sin(x * 6 + 2) + 0.01 * np.abs(np.sin(x * 14))
    alberi = np.clip((chioma[None] + 0.007 * rumore - y) * 40, 0, 1)[..., None]
    verde = np.array([0.36, 0.50, 0.24]) + 0.07 * rumore[..., None] * np.array([1, 1, 0.7])
    a = cielo * (1 - alberi) + np.clip(verde, 0.08, 1) * alberi
    prato = np.clip((0.27 - y) * 30, 0, 1)[..., None]
    a = a * (1 - prato) + (np.array([0.50, 0.62, 0.32]) + 0.03 * rumore[..., None]) * prato
    a = np.dstack([sfoca(np.clip(a[..., c], 0, 1), 3) for c in range(3)])  # fuori fuoco
    return materiale("panorama", salva("panorama", np.clip(a * 1.06 + 0.04, 0, 1)), luminoso=1.35)


def tende(x, y, lungo_y, alto, mat, largo=0.55, piega=0.045):
    """Una tenda raccolta: onde verticali. lungo_y: vero se la parete corre lungo y."""
    n, m = 90, 8
    p, f = [], []
    for k in range(m + 1):
        q = k / m
        for i in range(n + 1):
            s = i / n * largo * (1 - 0.10 * math.sin(math.pi * q) ** 2)
            o = piega * math.sin(i / n * 2 * math.pi * 8) * (1.15 - 0.45 * q) + 0.01 * math.sin(i * 0.9 + k)
            p.append((x + o, y + s, 0.02 + q * alto) if lungo_y else (x + s, y + o, 0.02 + q * alto))
    for k in range(m):
        for i in range(n):
            a = k * (n + 1) + i
            f.append((a, a + n + 1, a + n + 2, a + 1) if lungo_y else (a, a + 1, a + n + 2, a + n + 1))
    oggetto("tenda", maglia("tenda", p, f, mat, liscia=True, passo=0.6), "mobili")


# --- oggetti modellati ----------------------------------------------------------------------------
def cifre(a, testo, x0, y0, k, colore=1.0):
    """Scrive numeri a sette segmenti alti 38 * k pixel."""
    segmenti = {"0": "abcdef", "1": "bc", "2": "abged", "4": "fgbc", "5": "afgcd"}
    posti = {"a": (0, 34, 20, 4), "b": (17, 19, 4, 18), "c": (17, 0, 4, 19), "d": (0, 0, 20, 4),
             "e": (0, 0, 4, 19), "f": (0, 19, 4, 18), "g": (0, 17, 20, 4)}
    for c in testo:
        for x, y, dx, dy in ([posti[s] for s in segmenti[c]] if c in segmenti else [(4, 9, 4, 4), (4, 24, 4, 4)]):
            a[int(y0 + y * k):int(y0 + (y + dy) * k), int(x0 + x * k):int(x0 + (x + dx) * k)] = colore
        x0 += (28 if c in segmenti else 16) * k


def schermo_telefono(tipo):
    w, h = 270, 560
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    r = np.random.default_rng(1)
    if tipo in ("blocco", "foto"):   # una fotografia: lago e montagne
        a = np.dstack([0.98 - 0.55 * y, 0.70 - 0.22 * y, 0.52 + 0.30 * y])
        for b, amp, c in ((0.50, 0.09, (0.50, 0.42, 0.58)), (0.42, 0.06, (0.28, 0.27, 0.42)), (0.33, 0.03, (0.12, 0.17, 0.24))):
            m = b + amp * np.abs(np.sin(x * 4.5 + b * 40)) + 0.02 * np.sin(x * 23 + b * 9)
            a[y < m] = c
        lago = y < 0.30
        a[lago] = np.dstack([0.75 - 0.9 * (0.3 - y), 0.55 - 0.7 * (0.3 - y), 0.58 - 0.2 * (0.3 - y)])[lago]
        if tipo == "blocco":
            cifre(a, "12:45", 52, 430, 1.35)
            a[405:411, 90:180] = 1
    elif tipo == "pagina":           # una pagina web con foto e testo
        a = np.full((h, w, 3), 0.97)
        a[500:, :] = (0.16, 0.36, 0.72)
        a[522:536, 20:150] = 1
        a[300:485, 14:-14] = np.dstack([0.45 + 0.4 * y, 0.62 + 0.2 * x, 0.55 + 0.35 * y])[300:485, 14:-14]
        for k in range(14):
            a[272 - k * 17:279 - k * 17, 16:int(w * r.uniform(0.6, 0.94))] = 0.35
    elif tipo == "tinta":            # sfondo sfumato
        a = np.dstack([0.15 + 0.35 * y, 0.45 + 0.3 * y, 0.80 + 0.12 * x])
    elif tipo == "spento":
        a = np.dstack([0.03 + 0.10 * np.clip(x + y - 0.9, 0, 1)] * 3) * np.array([0.9, 1.0, 1.15])
    return salva("schermo_" + tipo, a, 92)


def lastra(largo, alto, r, passi=6):
    """Contorno (x, z) di un rettangolo con gli angoli arrotondati, in senso antiorario."""
    punti = []
    for k, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for t in np.linspace(k * math.pi / 2, (k + 1) * math.pi / 2, passi + 1):
            punti.append((sx * (largo / 2 - r) + r * math.cos(t), sz * (alto / 2 - r) + r * math.sin(t)))
    return punti


def telefono(x, y, base, alto, giro, schermo="pagina", classico=True, chiaro=False, spesso=0.05, inclina=9,
             retro=(0.035, 0.037, 0.042), puntello=True, grandi=False):
    """Smartphone in piedi, con un piccolo supporto. Guarda verso -y prima del giro.
    classico: con le fasce sopra e sotto lo schermo e il tasto tondo; chiaro: corpo bianco."""
    largo, spesso, inclina = alto * (0.50 if classico else 0.475), alto * spesso, math.radians(inclina)
    fronte = materiale(f"tel_fronte{chiaro:d}", colore=(0.80, 0.80, 0.80) if chiaro else (0.010, 0.010, 0.012))
    bordo = materiale("tel_bordo", colore=(0.45, 0.46, 0.48))
    dietro = materiale("tel_dietro%02d%02d%02d" % tuple(int(99 * v) for v in retro), colore=retro)
    vetro, grigio = materiale("tel_lente", colore=(0.004, 0.004, 0.006)), materiale("tel_anello", colore=(0.25, 0.25, 0.27))
    acceso = materiale("tel_schermo_" + schermo, schermo_telefono(schermo), luminoso=1.1, emette=1.0)
    m = Matrix.Translation((x, y, base + 0.012)) @ Matrix.Rotation(math.radians(giro), 4, "Z") @ \
        Matrix.Rotation(-inclina, 4, "X") @ Matrix.Translation((0, 0, alto / 2))
    pezzi, r = [], largo * 0.15
    c = lastra(largo, alto, r)
    k = len(c)
    stretto = largo * 0.0175
    strati = [(-spesso / 2, 1), (-spesso * 0.32, 0), (spesso * 0.32, 0), (spesso / 2, 1)]
    p = [(q[0] - s * math.copysign(stretto, q[0]), v, q[1] - s * math.copysign(stretto, q[1])) for v, s in strati for q in c]
    lati = [(a * k + i, (a + 1) * k + i, (a + 1) * k + (i + 1) % k, a * k + (i + 1) % k) for a in range(3) for i in range(k)]
    pezzi.append(maglia("corpo", p, lati, bordo, liscia=True))
    pezzi.append(maglia("fronte", p[:k], [tuple(range(k))[::-1]], fronte))
    pezzi.append(maglia("retro", p[3 * k:], [tuple(range(k))], dietro))

    def disco(cx, cz, raggio, v, mat):
        q = [(cx * largo + raggio * math.cos(t), v, cz * alto + raggio * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 29)[:-1]]
        pezzi.append(maglia("disco", q, [tuple(range(28))], mat))
    davanti, sl, sa = -spesso / 2 - alto * 0.002, largo * 0.92, alto * (0.76 if classico else 0.955)
    s = lastra(sl, sa, 0.002 if classico else r * 0.75)
    pezzi.append(maglia("schermo", [(q[0], davanti, q[1]) for q in s], [tuple(range(len(s)))[::-1]], acceso,
                        [[(q[0] / sl + 0.5, q[1] / sa + 0.5) for q in s][::-1]]))
    if classico:
        disco(0, -0.437, largo * 0.075, davanti, grigio)
        disco(0, -0.437, largo * 0.062, davanti - 0.0005, fronte)
        q = lastra(largo * 0.18, alto * 0.010, alto * 0.0049)
        pezzi.append(maglia("altoparlante", [(a, davanti, b + alto * 0.44) for a, b in q], [tuple(range(len(q)))], grigio))
    fondo = spesso / 2 + 0.002
    f = 1.3 if grandi else 1.0       # fotocamere sul retro
    q = lastra(largo * 0.40 * f, alto * 0.20 * f, largo * 0.09 * f)
    pezzi.append(maglia("isola", [(a - largo * (0.44 - 0.2 * f), fondo, b + alto * (0.465 - 0.1 * f)) for a, b in q],
                        [tuple(range(len(q)))], grigio))
    for cx, cz in ((-0.07, 0.045), (-0.07, -0.045), (0.08, 0.0)):
        disco(-0.44 + 0.2 * f + cx * f, 0.465 - 0.1 * f + cz * f, largo * 0.068 * f, fondo + 0.001, vetro)
    disco(-0.44 + 0.28 * f, 0.465 - 0.045 * f, largo * 0.025 * f, fondo + 0.001, materiale("tel_flash", colore=(0.9, 0.85, 0.7)))
    for me in pezzi:
        verso_fuori(me, (0, 0, 0))
        me.transform(m)
        oggetto("telefono", me, "telefono")
    # Supporto: una base bassa e un puntello sottile dietro.
    g = Matrix.Translation((x, y, base)) @ Matrix.Rotation(math.radians(giro), 4, "Z")
    gomma = materiale("supporto", colore=(0.35, 0.35, 0.36))
    scatola(-largo * 0.2, largo * 0.2, -spesso * 0.6, alto * 0.22, 0, 0.010, gomma, "telefono", m=g)
    if puntello:
        scatola(-largo * 0.05, largo * 0.05, alto * 0.09, alto * 0.12, 0.010, alto * 0.45, gomma, "telefono", m=g)
    return dict(x=round(x * 100), y=round(y * 100), base=round(base * 100), altezza=round(alto * 100), largo=round(largo * 100))


def bottiglia(x, y, base, scala, quale="champagne", colore=(0.030, 0.085, 0.035)):
    """La bottiglia di Poly Haven, con vetro opaco scuro e riflessi verticali dipinti: il motore non calcola riflessi."""
    global VETRO
    VETRO = colore
    a = np.empty((16, 512, 3))
    u = np.arange(512) / 512
    luce = sum(f * np.exp(-((((u - c + 0.5) % 1) - 0.5) / s) ** 2) for c, s, f in
               ((0.05, 0.012, 0.55), (0.30, 0.02, 0.35), (0.55, 0.012, 0.55), (0.80, 0.02, 0.35)))
    a[:] = (np.array(colore)[None, None] + luce[None, :, None] * np.array([0.75, 0.9, 0.8])) ** (1 / 2.2)
    vetro = materiale("vetro_bottiglia", salva("vetro_bottiglia", a, 95))
    n, me = next(q for q in modello("wine_bottles_01") if quale in q[0])
    me = me.copy()
    c = [(min(v.co[i] for v in me.vertices) + max(v.co[i] for v in me.vertices)) / 2 for i in range(2)]
    me.transform(Matrix.Translation((x, y, base)) @ Matrix.Scale(scala, 4) @ Matrix.Translation((-c[0], -c[1], 0)))
    b = bmesh.new()
    b.from_mesh(me)
    dentro = [i for i, m in enumerate(me.materials) if "_wine_" in m.name]  # il vino non si vede: vetro opaco
    vetri = [i for i, m in enumerate(me.materials) if "_glass_" in m.name]
    interne = [f for f in b.faces if f.material_index in vetri and abs(f.normal.z) < 0.9
               and f.normal.x * (f.calc_center_median().x - x) + f.normal.y * (f.calc_center_median().y - y) < 0]
    bmesh.ops.delete(b, geom=[*{*[f for f in b.faces if f.material_index in dentro], *interne}], context="FACES")
    b.to_mesh(me)
    b.free()
    uv = me.uv_layers[0].data
    for i, m in enumerate(me.materials):
        if "_glass_" in m.name:
            me.materials[i] = vetro
            for f in me.polygons:
                if f.material_index == i:
                    ang = [math.atan2(me.vertices[me.loops[l].vertex_index].co.y - y,
                                      me.vertices[me.loops[l].vertex_index].co.x - x) / (2 * math.pi) for l in f.loop_indices]
                    ang = [q + 1 if max(ang) - q > 0.5 else q for q in ang]
                    for l, q in zip(f.loop_indices, ang):
                        uv[l].uv = (q, 0.5)
    oggetto("bottiglia", me, "bottiglia")
    z = max(v.co.z for v in me.vertices) - base
    lx = max(v.co.x for v in me.vertices) - min(v.co.x for v in me.vertices)
    return dict(x=round(x * 100), y=round(y * 100), base=round(base * 100), altezza=round(z * 100), largo=round(lx * 100))


def libri(x0, x1, y0, z, profondo=0.18, m=None, pieno=0.85):
    """Una fila di libri, dorso verso -y."""
    tinte = [(0.35, 0.04, 0.04), (0.04, 0.09, 0.25), (0.05, 0.18, 0.10), (0.55, 0.42, 0.22), (0.62, 0.60, 0.55),
             (0.03, 0.03, 0.04), (0.45, 0.17, 0.05), (0.10, 0.25, 0.32), (0.70, 0.52, 0.10), (0.30, 0.22, 0.30)]
    x = x0
    while x < x0 + (x1 - x0) * pieno:
        s, h, k = caso.uniform(0.018, 0.045), caso.uniform(0.17, 0.25), caso.randrange(len(tinte))
        d = caso.uniform(0, 0.02)
        q = materiale(f"libro{k}", colore=tinte[k])
        scatola(x, x + s, y0 + d, y0 + d + profondo, z, z + h, q, m=m)
        if caso.random() < 0.6:  # la fascetta del titolo
            scatola(x + 0.002, x + s - 0.002, y0 + d - 0.001, y0 + d, z + h * 0.62, z + h * 0.8,
                    materiale("titolo", colore=(0.72, 0.62, 0.38)), m=m)
        x += s + 0.001
        if caso.random() < 0.08:
            x += 0.06


def schermata(nome, tipo):
    r = np.random.default_rng(len(nome) + tipo)
    h, w = 288, 512
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    if tipo == 0:  # paesaggio al tramonto
        a = np.dstack([0.95 - 0.55 * y, 0.62 - 0.30 * y, 0.45 + 0.20 * y])
        for k, (b, c) in enumerate(((0.52, (0.42, 0.35, 0.50)), (0.42, (0.25, 0.24, 0.38)), (0.28, (0.10, 0.14, 0.18)))):
            m = b + 0.08 * np.sin(x * (6 + 5 * k) + k) + 0.03 * np.sin(x * (19 + 7 * k))
            a[y < m] = c
        a[np.hypot((x - 0.65) * w / h, y - 0.62) < 0.05] = (1, 0.93, 0.7)
    else:  # editor di testo
        a = np.full((h, w, 3), 0.11)
        a[:, :70] = 0.16
        a[-16:] = 0.24
        tinte = [(0.6, 0.75, 0.95), (0.85, 0.6, 0.45), (0.65, 0.8, 0.55), (0.8, 0.8, 0.8), (0.75, 0.55, 0.8)]
        for riga in range(26):
            q, y0 = 84 + 14 * int(r.integers(0, 4)), h - 30 - riga * 10
            for _ in range(int(r.integers(1, 6))):
                n = int(r.integers(14, 70))
                a[y0:y0 + 4, q:min(q + n, w - 90)] = tinte[r.integers(5)]
                q += n + 7
            a[y0:y0 + 3, 10:10 + int(r.integers(20, 50))] = 0.45
    return materiale(nome, salva(nome, a), luminoso=1.0, emette=0.9)


def monitor(x, y, base, largo, alto, giro, mat, piede=True, ostacolo=None):
    m = Matrix.Translation((x, y, base)) @ Matrix.Rotation(math.radians(giro), 4, "Z")
    nero = materiale("plastica_nera", colore=(0.018, 0.018, 0.02))
    q = 0.10 if piede else 0
    a = scatola(-largo / 2, largo / 2, -0.015, 0.02, q, q + alto, nero, smusso=0.004, m=m)
    o = quadro((-largo / 2 + 0.012, -0.0165, q + 0.012), (largo - 0.024, 0, 0), (0, 0, alto - 0.024), mat, "luminosi", "schermo")
    o.data.transform(m)
    if piede:
        scatola(-0.02, 0.02, 0.02, 0.05, 0, q + alto * 0.4, nero, m=m)
        scatola(-0.12, 0.12, -0.06, 0.12, 0, 0.012, nero, m=m)
    if ostacolo:
        aggiungi_ostacolo(ostacolo, [a.data])


def lampadina(x, y, z, forza, raggio=0.09, colore=(1, 0.91, 0.79)):
    l = bpy.data.lights.new("lampada", "POINT")
    l.energy, l.color, l.shadow_soft_size = forza, colore, raggio
    o = bpy.data.objects.new("lampada", l)
    o.location = (x, y, z)
    bpy.context.scene.collection.objects.link(o)
    return dict(x=round(x * 100), y=round(y * 100), z=round(z * 100), colore=list(colore), forza=forza)


def cielo_e_sole(direzione, altezza, sole, cielo):
    """direzione: da dove arriva il sole, in gradi di bussola."""
    s = bpy.context.scene
    w = bpy.data.worlds.new("cielo")
    s.world = w
    w.use_nodes = True
    b = w.node_tree.nodes["Background"]
    b.inputs[0].default_value, b.inputs[1].default_value = (0.80, 0.90, 1.0, 1), cielo
    l = bpy.data.lights.new("sole", "SUN")
    l.energy, l.angle, l.color = sole, math.radians(1.2), (1.0, 0.90, 0.76)
    o = bpy.data.objects.new("sole", l)
    a, h = math.radians(direzione), math.radians(altezza)
    da = Vector((math.sin(a) * math.cos(h), math.cos(a) * math.cos(h), math.sin(h)))
    o.rotation_euler = da.to_track_quat("Z", "Y").to_euler()
    s.collection.objects.link(o)


def battiscopa(lx, ly, mat, h=0.09, s=0.015):
    for a in ((-lx, lx, ly - s, ly), (-lx, lx, -ly, -ly + s), (-lx, -lx + s, -ly + s, ly - s), (lx - s, lx, -ly + s, ly - s)):
        scatola(*a, 0, h, mat)


def pavimento_e_soffitto(lx, ly, alto, pav, sof, passo):
    p = [(-lx, -ly, 0), (lx, -ly, 0), (lx, ly, 0), (-lx, ly, 0)]
    oggetto("pavimento", maglia("pavimento", p, [(0, 1, 2, 3)], pav, passo=passo), "mura")
    oggetto("soffitto", maglia("soffitto", [(a, b, alto) for a, b, _ in p], [(3, 2, 1, 0)], sof, passo=2.5), "mura")


# --- le due stanze --------------------------------------------------------------------------------
def soggiorno():
    lx, ly, alto = 4.5, 4.0, 2.8
    muro = da_poly("painted_plaster_wall", "muro", 1024, tinta=np.array([1.10, 1.09, 1.04]), contrasto=0.5)
    bianco = materiale("bianco", colore=(0.80, 0.79, 0.76))
    pavimento_e_soffitto(lx, ly, alto, da_poly("herringbone_parquet", "parquet", 2048, tinta=1.05),
                         da_poly("white_plaster_02", "soffitto", 512, tinta=1.1, contrasto=0.6), 2.0)
    est = [(1.1, 2.7, 0.85, 2.35), (4.5, 6.3, 0.85, 2.35)]  # lungo y, da -ly
    nord = [(6.55, 8.0, 0.85, 2.35)]                        # lungo x, da -lx
    f = parete((lx, -ly, 0), (0, 1, 0), 2 * ly, alto, muro, est, stipite=bianco)
    luci = []
    for q in est:
        infisso((lx, -ly, 0), (0, 1, 0), f, q, bianco, 2, 1)
        scatola(lx - 0.06, lx + 0.08, -ly + q[0] - 0.05, -ly + q[1] + 0.05, q[2] - 0.04, q[2], bianco, smusso=0.005)
    f = parete((-lx, ly, 0), (1, 0, 0), 2 * lx, alto, muro, nord, stipite=bianco)
    for q in nord:
        infisso((-lx, ly, 0), (1, 0, 0), f, q, bianco, 2, 1)
        scatola(-lx + q[0] - 0.05, -lx + q[1] + 0.05, ly - 0.06, ly + 0.08, q[2] - 0.04, q[2], bianco, smusso=0.005)
    parete((-lx, -ly, 0), (0, 1, 0), 2 * ly, alto, muro)
    parete((-lx, -ly, 0), (1, 0, 0), 2 * lx, alto, muro)
    battiscopa(lx, ly, bianco)
    lino = materiale("lino", colore=(0.66, 0.60, 0.50))
    ferro = materiale("ferro", colore=(0.03, 0.03, 0.03))
    for a, b in ((-3.42, -1.35), (-0.02, 2.25)):
        tende(lx - 0.13, a, True, 2.48, lino)
        tende(lx - 0.13, b, True, 2.48, lino)
        scatola(lx - 0.14, lx - 0.12, a - 0.1, b + 0.65, 2.50, 2.52, ferro)
    tende(1.55, ly - 0.13, False, 2.48, lino, largo=0.48)
    tende(3.5, ly - 0.13, False, 2.48, lino, largo=0.48)
    scatola(1.45, 4.08, ly - 0.14, ly - 0.12, 2.50, 2.52, ferro)

    # Parete davanti al drone: libreria, mobile con TV, quadri.
    metti("wooden_bookshelf_worn", -3.55, ly - 0.30, ostacolo="libreria")
    ripiani = [0.17, 0.52, 0.87, 1.21, 1.55]
    for i, z in enumerate(quote_ripiani("wooden_bookshelf_worn") or ripiani):
        libri(-4.12, -3.0, ly - 0.42, z, pieno=(0.95, 0.6, 0.9, 0.5, 0.8, 0.7)[i % 6])
    metti("modern_wooden_cabinet", -0.75, ly - 0.29, ostacolo="mobile TV")
    monitor(-0.75, ly - 0.24, 0.69, 1.45, 0.84, 0, schermata("tv", 0), ostacolo="TV")
    metti("potted_plant_04", 0.32, ly - 0.30, z=0.68, scala=1.3, ostacolo=False, gruppo="piante", lato=512)
    dipinto(-2.42, ly, 1.65, 0.62, 0.85, 0, 4)
    metti("potted_plant_01", 1.15, ly - 0.36, scala=1.15, giro=40, ostacolo="pianta alta", gruppo="piante")

    # Parete ovest: divano e poltrona. Tavolino e pianta stanno in mezzo al passaggio.
    tappeto(-1.35, 2.0, 1.25, 0.95)
    metti("sofa_03", -3.95, 0.95, giro=90, ostacolo="divano")
    metti("hanging_picture_frame_02", -lx + 0.005, 0.95, giro=90, z=1.85, scala=1.5, ostacolo=False, senza=("glass",), lato=512)
    metti("ArmChair_01", -3.55, 2.85, giro=60, ostacolo="poltrona")
    metti("modern_coffee_table_01", -1.35, 2.0, giro=90, ostacolo="tavolino")
    libri(-1.62, -1.5, 1.93, 0.39, pieno=0.9)
    metti("potted_plant_02", 1.25, 2.15, scala=1.25, ostacolo="pianta", gruppo="piante")

    # Dietro al drone.
    metti("dining_table", -2.0, -3.1, ostacolo="tavolo da pranzo")
    for x, g in ((-2.55, 180), (-1.55, 180)):
        metti("dining_chair_02", x, -2.38 - 0.10, giro=0, ostacolo="sedia")
    metti("dining_chair_02", -3.45, -3.1, giro=90, ostacolo="sedia")
    metti("drawer_cabinet", 1.1, -ly + 0.27, giro=180, ostacolo="cassettiera")
    metti("painted_wooden_cabinet", 3.0, -ly + 0.30, giro=180, ostacolo="credenza")
    dipinto(3.0, -ly, 1.85, 0.9, 0.65, 180, 9)
    metti("potted_plant_01", 4.0, 3.3, giro=100, ostacolo="pianta alta", gruppo="piante")

    metti("side_table_01", 1.5, -0.75, giro=-30, scala=(1, 1, 1.05), ostacolo="tavolino del telefono")
    metti("side_table_01", -1.5, -0.75, giro=30, scala=(1, 1, 1.05), ostacolo="tavolino della bottiglia")
    base = 0.552 * 1.05
    t, b = telefono(1.5, -0.75, base, 0.27, -75), bottiglia(-1.5, -0.75, base, 1.2, "bordeaux", (0.035, 0.014, 0.008))

    lampada_a_globo(0, 2.0, alto, 0.72)
    luci.append(lampadina(0, 2.0, alto - 0.60, 55))
    lampada_a_globo(0, -1.9, alto, 0.72)
    luci.append(lampadina(0, -1.9, alto - 0.60, 45))
    cielo_e_sole(112, 38, 16, 7)
    luci += [dict(x=430, y=-210, z=160, colore=[1, 0.96, 0.9], forza=130), dict(x=430, y=140, z=160, colore=[1, 0.96, 0.9], forza=130),
             dict(x=275, y=390, z=160, colore=[0.85, 0.93, 1], forza=70)]
    return dict(lato_x=900, lato_y=800, altezza=280, partenza=[0, -100, 0], zona=[-270, 270, 75, 335],
                oggetti=dict(telefono=t, bottiglia=b), luci=luci)


def quote_ripiani(nome):
    """Le superfici piane rivolte in su, dentro il mobile: lì si appoggiano le cose."""
    aree = {}
    for _, me in modello(nome):
        for f in me.polygons:
            if f.normal.z > 0.97:
                k = round(f.center.z / 0.02)
                aree[k] = aree.get(k, 0) + f.area
    q = sorted(k * 0.02 for k, a in aree.items() if a > 0.25)
    uniti = []
    for z in q:
        if not uniti or z - uniti[-1] > 0.15:
            uniti.append(z)
    uniti = [z + 0.012 for z in uniti]
    dico("ripiani", nome, [round(z, 2) for z in uniti])
    return uniti[:-1]


def tappeto(x, y, a, b):
    w, h = 1024, round(1024 * b / a)
    v, u = np.mgrid[0:h, 0:w] + 0.5
    u, v = u / w * 2 * a, v / h * 2 * b                      # metri dal bordo
    bordo = np.minimum(np.minimum(u, 2 * a - u), np.minimum(v, 2 * b - v))
    blu, panna, rosso = np.array([0.17, 0.23, 0.33]), np.array([0.80, 0.75, 0.65]), np.array([0.55, 0.24, 0.20])
    rombo = (np.abs((u - a) / 0.42 % 1 - 0.5) + np.abs((v - b) / 0.42 % 1 - 0.5))[..., None]
    t = np.where(rombo < 0.10, rosso, np.where((rombo > 0.40) & (rombo < 0.50), panna, np.where((rombo > 0.24) & (rombo < 0.28), panna, blu)))
    for da, fino, c in ((0, 0.05, rosso), (0.05, 0.075, panna), (0.075, 0.19, blu), (0.19, 0.215, panna)):
        t = np.where(((bordo >= da) & (bordo < fino))[..., None], c, t)
    onda = np.abs((u + v) / 0.10 % 1 - 0.5) * 2
    t = np.where(((bordo > 0.105) & (bordo < 0.16) & (onda < 0.5))[..., None], panna, t)
    r = np.random.default_rng(2)
    trama = 1 + 0.07 * (np.arange(h)[:, None, None] % 3 - 1) + 0.13 * (r.random((h, w, 1)) - 0.5)  # fili e consumo
    macchie = sfoca(r.random((h, w)), 30)[..., None]
    t = t * trama * (1 + 1.5 * (macchie - macchie.mean()))
    m = materiale("tappeto", salva("tappeto", t))
    quadro((x - a, y - b, 0.0145), (2 * a, 0, 0), (0, 2 * b, 0), m, "mobili", "tappeto")
    c = materiale("bordo_tappeto", colore=(0.10, 0.08, 0.07))
    for r in ((x - a - 0.05, x + a + 0.05, y - b - 0.05, y - b), (x - a - 0.05, x + a + 0.05, y + b, y + b + 0.05),
              (x - a - 0.05, x - a, y - b, y + b), (x + a, x + a + 0.05, y - b, y + b)):
        scatola(*r, 0.001, 0.016, c)


def dipinto(x, y, z, largo, alto, giro, seme):
    """Un quadro astratto con cornice, appeso alla parete dietro di sé."""
    r = np.random.default_rng(seme)
    w, h = 384, round(384 * alto / largo)
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    a = np.ones((h, w, 3)) * np.array([0.90, 0.87, 0.80])
    tinte = [(0.80, 0.42, 0.26), (0.22, 0.36, 0.42), (0.90, 0.70, 0.38), (0.35, 0.45, 0.36), (0.20, 0.20, 0.24)]
    for k in range(7):
        c = np.array(tinte[r.integers(len(tinte))])
        cx, cy, rx, ry = r.uniform(0.2, 0.8), r.uniform(0.2, 0.8), r.uniform(0.10, 0.35), r.uniform(0.10, 0.30)
        d = (np.hypot((u - cx) / rx, (v - cy) / ry) if k % 2 else np.maximum(abs(u - cx) / rx, abs(v - cy) / ry * 1.6))
        q = np.clip((1 - d) * 40, 0, 1)[..., None] * 0.88
        a = a * (1 - q) + c * q
    a *= 1 + 0.10 * (sfoca(r.random((h, w)), 2) - 0.5)[..., None]
    m = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(giro), 4, "Z")
    legno = materiale("cornice", colore=(0.10, 0.055, 0.03))
    scatola(-largo / 2 - 0.03, largo / 2 + 0.03, -0.03, -0.001, -alto / 2 - 0.03, alto / 2 + 0.03, legno, smusso=0.004, m=m)
    o = quadro((-largo / 2, -0.031, -alto / 2), (largo, 0, 0), (0, 0, alto), materiale(f"dipinto{seme}", salva(f"dipinto{seme}", a)), "mobili")
    o.data.transform(m)


def lampada_a_globo(x, y, alto, scala):
    vetro = materiale("globo", colore=(1.0, 0.93, 0.80), luminoso=1.7)
    ferro = materiale("ferro", colore=(0.03, 0.03, 0.03))
    r = 0.17 * scala / 0.72
    cx = [(r * math.sin(a), r * (1 - math.cos(a))) for a in np.linspace(0.02, math.pi - 0.02, 20)]
    o = tubo(cx, vetro, x, y, alto - 0.60 - r, lati=36, gruppo="luminosi")
    o.hide_render = True
    tubo([(0.055, 0), (0.055, 0.05), (0.006, 0.07), (0.006, 0.60 - r - 0.03), (0.06, 0.60 - r - 0.03), (0.06, 0.60 - r)],
         ferro, x, y, alto - 0.60 + r - 0.01, lati=20)
    ostacoli.append(dict(nome="lampadario", x=x * 100, y=y * 100, largo_x=round(200 * r), largo_y=round(200 * r),
                         z0=round((alto - 0.60 - r) * 100), z1=round(alto * 100)))


def ufficio():
    TINTE["side_table_01"] = 0.64    # qui i tavolini sono in pieno sole
    lx, ly, alto = 4.5, 4.5, 3.3
    mattoni = da_poly("red_brick_03", "mattoni", 2048, tinta=1.12)
    intonaco = da_poly("plastered_wall", "intonaco", 1024, tinta=np.array([1.06, 1.09, 1.14]), contrasto=0.7)
    nero, bianco = materiale("ferro", colore=(0.03, 0.03, 0.032)), materiale("bianco", colore=(0.75, 0.75, 0.73))
    cemento = da_poly("concrete_floor_worn_001", "cemento", 2048, tinta=1.12)
    pavimento_e_soffitto(lx, ly, alto, cemento, da_poly("white_plaster_02", "soffitto", 512, tinta=1.02, contrasto=0.8), 3.0)
    est = [(0.7, 3.5, 0.7, 2.8), (4.6, 7.9, 0.7, 2.8)]
    f = parete((lx, -ly, 0), (0, 1, 0), 2 * ly, alto, intonaco, est)
    for q in est:
        infisso((lx, -ly, 0), (0, 1, 0), f, q, nero, 4, 3, 0.045)
        scatola(lx - 0.05, lx + 0.08, -ly + q[0] - 0.04, -ly + q[1] + 0.04, q[2] - 0.05, q[2], nero)
    parete((-lx, ly, 0), (1, 0, 0), 2 * lx, alto, mattoni, passo=1.8)
    parete((-lx, -ly, 0), (0, 1, 0), 2 * ly, alto, intonaco)
    parete((-lx, -ly, 0), (1, 0, 0), 2 * lx, alto, mattoni, passo=1.8)
    battiscopa(lx, ly, nero, h=0.07)
    for y in (-2.4, 0.3, 3.0):  # travi e tubi a vista
        scatola(-lx, lx, y - 0.09, y + 0.09, alto - 0.24, alto, nero)
    for x, r in ((-3.4, 0.11), (-3.05, 0.05)):
        o = tubo([(r, -ly), (r, ly)], materiale("zinco", colore=(0.42, 0.43, 0.44)), lati=20)
        o.data.transform(Matrix.Translation((x, 0, alto - 0.40)) @ Matrix.Rotation(math.radians(90), 4, "X"))

    # Davanti al drone: due scrivanie con monitor.
    for i, x in enumerate((-1.75, 1.05)):
        metti("dining_table", x, ly - 0.45, scala=(0.95, 0.66, 0.94), ostacolo="scrivania", senza=("cloth",))
        z = 0.79 * 0.94
        monitor(x - 0.30, ly - 0.32, z, 0.60, 0.36, 8, schermata(f"schermo{i}a", 1))
        monitor(x + 0.36, ly - 0.32, z, 0.60, 0.36, -10, schermata(f"schermo{i}bb", 0 if i else 1))
        aggiungi_ostacolo("monitor", [o.data for o in gruppi["mobili"][-6:]])
        scatola(x - 0.25, x + 0.18, ly - 0.70, ly - 0.57, z, z + 0.018, nero, smusso=0.004)          # tastiera
        scatola(x + 0.27, x + 0.33, ly - 0.69, ly - 0.59, z, z + 0.03, nero, smusso=0.01)            # mouse
        libri(x - 0.88, x - 0.72, ly - 0.42, z)
        metti("dining_chair_02", x + 0.05, ly - 1.02, giro=180 + (12 if i else -8), ostacolo="sedia")
    metti("desk_lamp_arm_01", 1.80, ly - 0.45, giro=200, z=0.79 * 0.94 + 0.085, scala=0.8, ostacolo=False, lato=512)
    metti("wooden_bookshelf_worn", -3.65, ly - 0.30, ostacolo="scaffale")
    for i, z in enumerate(quote_ripiani("wooden_bookshelf_worn")):
        libri(-4.22, -3.1, ly - 0.42, z, pieno=(0.7, 0.95, 0.55, 0.9, 0.6)[i % 5])
    metti("wooden_bookshelf_worn", 3.55, ly - 0.30, ostacolo="scaffale")
    for i, z in enumerate(quote_ripiani("wooden_bookshelf_worn")):
        libri(2.98, 4.1, ly - 0.42, z, pieno=(0.9, 0.5, 0.8, 0.4, 0.9)[i % 5])
    metti("hanging_picture_frame_02", -0.35, ly - 0.005, z=2.0, scala=1.4, ostacolo=False, senza=("glass",), lato=512)
    dipinto(2.42, ly, 1.95, 0.6, 0.8, 0, 12)

    # Ovest: angolo per le riunioni. In mezzo al passaggio: una colonna sottile e un tavolino basso.
    metti("sofa_02", -4.0, 0.7, giro=90, ostacolo="divano")
    metti("modern_arm_chair_01", -3.6, 2.45, giro=65, ostacolo="poltrona")
    metti("coffee_table_round_01", -1.45, 1.95, scala=0.85, ostacolo="tavolino")
    metti("potted_plant_04", -1.45, 1.95, z=0.487 * 0.85, scala=1.2, ostacolo=False, gruppo="piante", lato=512)
    colonna = materiale("colonna", colore=(0.10, 0.12, 0.14))
    scatola(1.21, 1.39, 2.21, 2.39, 0, alto - 0.24, colonna, smusso=0.01, ostacolo="colonna")
    scatola(1.15, 1.45, 2.15, 2.45, 0, 0.02, colonna)
    metti("potted_plant_01", 4.05, 3.3, scala=1.2, ostacolo="pianta alta", gruppo="piante")
    metti("potted_plant_01", -4.1, -1.0, giro=70, scala=1.2, ostacolo="pianta alta", gruppo="piante")
    metti("potted_plant_02", 4.0, -0.4, giro=30, scala=1.3, ostacolo="pianta", gruppo="piante")

    # Dietro al drone.
    metti("round_wooden_table_01", -2.4, -3.35, scala=(1, 1, 0.78), ostacolo="tavolo riunioni")
    for x, y, g in ((-3.45, -3.4, 90), (-1.35, -3.45, -90), (-2.4, -2.45, 0)):
        metti("dining_chair_02", x, y, giro=g, ostacolo="sedia")
    metti("modern_wooden_cabinet", 1.6, -ly + 0.29, giro=180, ostacolo="mobile basso")
    metti("Television_01", 2.2, -ly + 0.30, giro=180, z=0.68, ostacolo="televisore")
    metti("potted_plant_04", 0.9, -ly + 0.3, z=0.68, scala=1.4, ostacolo=False, gruppo="piante", lato=512)
    metti("drawer_cabinet", 3.7, -ly + 0.27, giro=180, ostacolo="cassettiera")

    metti("side_table_01", 1.5, -0.75, giro=-30, scala=(1, 1, 1.05), ostacolo="tavolino del telefono")
    metti("side_table_01", -1.5, -0.75, giro=30, scala=(1, 1, 1.05), ostacolo="tavolino della bottiglia")
    base = 0.552 * 1.05
    t, b = telefono(1.5, -0.75, base, 0.27, -75), bottiglia(-1.5, -0.75, base, 1.2, "bordeaux", (0.035, 0.014, 0.008))
    luci = []
    for x, y in ((-2.0, 1.65), (2.0, 1.65), (-2.0, -1.2), (2.0, -1.2)):
        lampada_industriale(x, y, alto)
        luci.append(lampadina(x, y, alto - 0.98, 75, raggio=0.12))
    cielo_e_sole(118, 34, 13, 6)
    luci += [dict(x=430, y=-240, z=175, colore=[1, 0.96, 0.9], forza=200), dict(x=430, y=175, z=175, colore=[1, 0.96, 0.9], forza=200)]
    return dict(lato_x=900, lato_y=900, altezza=330, partenza=[0, -100, 0], zona=[-280, 280, 75, 325],
                oggetti=dict(telefono=t, bottiglia=b), luci=luci)


def lampada_industriale(x, y, alto):
    ferro = materiale("ferro", colore=(0.03, 0.03, 0.032))
    dentro = materiale("dentro_lampada", colore=(1.0, 0.90, 0.72), luminoso=1.7)
    z = alto - 1.0
    tubo([(0.19, 0), (0.17, 0.05), (0.08, 0.13), (0.035, 0.16), (0.03, 0.22), (0.005, 0.23), (0.005, 1.0)], ferro, x, y, z, lati=28)
    o = tubo([(0.18, 0.005), (0.16, 0.045), (0.07, 0.12), (0.001, 0.13)], dentro, x, y, z, lati=28, gruppo="luminosi")
    o.hide_render = True
    ostacoli.append(dict(nome="lampada", x=x * 100, y=y * 100, largo_x=38, largo_y=38, z0=round(z * 100), z1=round(alto * 100)))


# --- la luce --------------------------------------------------------------------------------------
def unisci():
    fatti = {}
    for g, oggetti in gruppi.items():
        bpy.ops.object.select_all(action="DESELECT")
        for o in oggetti:
            o.hide_set(False)
            o.select_set(True)
        # Quello che non deve fare ombra (panorama, globi) resta nascosto a Cycles.
        nascosti = [o for o in oggetti if o.hide_render]
        if nascosti and len(nascosti) < len(oggetti):
            for o in nascosti:
                o.select_set(False)
            fatti[g + "_2"] = _unisci(nascosti, g + "_2", True)
            oggetti = [o for o in oggetti if o not in nascosti]
        fatti[g] = _unisci(oggetti, g, bool(oggetti[0].hide_render))
    return fatti


def _unisci(oggetti, nome, nascosto):
    bpy.ops.object.select_all(action="DESELECT")
    for o in oggetti:
        o.hide_render = False
        o.select_set(True)
    bpy.context.view_layer.objects.active = oggetti[0]
    if len(oggetti) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = o.data.name = nome
    o.hide_render = nascosto
    o.data.uv_layers.new(name="UVLuce")
    return o


def distendi_tonda(me):
    """La bottiglia si srotola come un'etichetta: una fascia per ogni materiale (vetro, carta, tappo)."""
    v = np.array([tuple(q.co) for q in me.vertices])
    cx, cy = (v[:, :2].min(0) + v[:, :2].max(0)) / 2
    r = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
    s = v[:, 2] - 0.7 * r            # anche le parti piatte hanno così la loro altezza
    # Il fondo rientrante non si vede mai: ha una fascia sua, così non finisce sopra al vetro.
    sotto = {f.index for f in me.polygons if max(v[i][2] for i in f.vertices) < v[:, 2].min() + 0.2 * np.ptp(v[:, 2])
             and max(r[i] for i in f.vertices) < 0.9 * r.max()}
    fascia = {f.index: -1 if f.index in sotto else f.material_index for f in me.polygons}
    usati = sorted(set(fascia.values()))
    uv = me.uv_layers["UVLuce"].data
    for k, mat in enumerate(usati):
        facce = [f for f in me.polygons if fascia[f.index] == mat]
        q = s[sorted({i for f in facce for i in f.vertices})]
        for f in facce:
            ang = [math.atan2(v[i][1] - cy, v[i][0] - cx) / (2 * math.pi) + 0.5 for i in f.vertices]
            ang = [a + 1 if max(ang) - a > 0.5 else a for a in ang]
            for l, i, a in zip(f.loop_indices, f.vertices, ang):
                uv[l].uv = (0.03 + a * 0.82, (k + 0.05 + 0.9 * (s[i] - q.min()) / max(q.max() - q.min(), 1e-6)) / len(usati))


def distendi(o, lato):
    """La seconda mappa (UVLuce): ogni pezzo di superficie ha il suo posto, senza sovrapposizioni.

    I mobili di Poly Haven hanno già ritagli buoni (UVMap): si riusano, cambiando solo posto e grandezza.
    Per gli oggetti modellati qui si fanno ritagli nuovi."""
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    me = o.data
    if o.name == "bottiglia":
        return distendi_tonda(me)
    a, b = me.uv_layers["UVMap"], me.uv_layers["UVLuce"]
    v = np.empty(len(me.loops) * 2, np.float32)
    a.uv.foreach_get("vector", v)
    b.uv.foreach_set("vector", v)
    me.uv_layers.active = b
    nostri = [i for i, m in enumerate(me.materials) if "/" not in m.name]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.use_uv_select_sync = True
    b = bmesh.from_edit_mesh(me)
    bmesh.ops.dissolve_degenerate(b, dist=2e-5, edges=b.edges[:])
    # Anche nei modelli pronti ci sono facce schiacciate a una linea nei ritagli: vanno rifatte.
    strato, rapporti = b.loops.layers.uv["UVLuce"], {}
    area = lambda f: abs(sum(f.loops[k][strato].uv.cross(f.loops[k - 1][strato].uv) for k in range(len(f.loops)))) / 2
    for f in b.faces:
        rapporti.setdefault(f.material_index, []).append(area(f) / max(f.calc_area(), 1e-9))
    normale = {k: float(np.median(v)) for k, v in rapporti.items()}
    scelte = 0
    for f in b.faces:
        s = f.material_index in nostri or not 0.02 < area(f) / max(f.calc_area(), 1e-9) / max(normale[f.material_index], 1e-9) < 50
        f.select_set(s)
        scelte += s
    bmesh.update_edit_mesh(me)
    if scelte:
        bpy.ops.uv.smart_project(angle_limit=math.radians(80), island_margin=0, area_weight=0, scale_to_bounds=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    for margine in (3, 2, 1, 0.5):  # con tanti ritagli piccoli non c'è posto per bordi larghi
        bpy.ops.uv.pack_islands(margin_method="FRACTION", margin=margine / lato, rotate=True,
                                rotate_method="AXIS_ALIGNED", shape_method="AABB", merge_overlap=False)
        b = bmesh.from_edit_mesh(me)
        strato = b.loops.layers.uv["UVLuce"]
        usato = sum(map(area, b.faces))
        if usato > 0.42:
            break
    dico("mappa", o.name, "bordo", margine, "usata", round(usato, 2))
    bpy.ops.object.mode_set(mode="OBJECT")


def scheda():
    pr = bpy.context.preferences.addons["cycles"].preferences
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.threads_mode, s.render.threads = "FIXED", 6
    if not os.environ.get("SOLO_CPU"):
        try:
            pr.compute_device_type = "HIP"
            pr.get_devices()
            for d in pr.devices:
                d.use = d.type == "HIP"
            if any(d.use for d in pr.devices):
                s.cycles.device = "GPU"
        except TypeError:
            pass
    dico("calcolo con", s.cycles.device)


def cuoci(o, lato):
    im = bpy.data.images.new("luce_" + o.name, lato, lato, float_buffer=True, alpha=True)
    im.generated_color = (0, 0, 0, 0)
    for m in o.data.materials:
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.name = "cottura"
        n.image = im
        m.node_tree.nodes.active = n
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    s = bpy.context.scene
    s.cycles.samples = CAMPIONI
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.sample_clamp_indirect = 8, 6, 6
    b = s.render.bake
    b.use_pass_direct, b.use_pass_indirect, b.use_pass_color = True, True, False
    b.margin, b.margin_type, b.use_clear = 0, "EXTEND", True
    bpy.ops.object.bake(type="DIFFUSE", uv_layer="UVLuce", use_clear=True, margin=0)
    a = np.empty(lato * lato * 4, np.float32)
    im.pixels.foreach_get(a)
    for m in o.data.materials:
        for n in [n for n in m.node_tree.nodes if n.name.startswith("cottura")]:
            m.node_tree.nodes.remove(n)
    bpy.data.images.remove(im)
    a = a.reshape(lato, lato, 4)
    return a[..., :3].copy(), a[..., 3] > 0.5


def riempi(a, pieno, giri):
    """Allarga i bordi dei pezzi: così sulle cuciture non affiora il nero."""
    a, pieno = a.copy(), pieno.copy()
    for _ in range(giri):
        somma, conta = np.zeros_like(a), np.zeros(pieno.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            p = np.roll(pieno, (dy, dx), (0, 1))
            somma += np.roll(a, (dy, dx), (0, 1)) * p[..., None]
            conta += p
        nuovi = ~pieno & (conta > 0)
        a[nuovi] = somma[nuovi] / conta[nuovi][:, None]
        pieno |= nuovi
    return a, pieno


def senza_grana(a, pieno, nome):
    """Il filtro antigrana di Blender (Open Image Denoise), applicato alla mappa della luce."""
    h, w = pieno.shape
    im = bpy.data.images.new("grana", w, h, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.dstack([riempi_tutto(a, pieno), np.ones((h, w))]).astype(np.float32).ravel())
    p = os.path.join(LAVORO, f"grana_{nome}.exr")
    im.filepath_raw, im.file_format = p, "OPEN_EXR"
    im.save()
    im.source, im.filepath = "FILE", p
    s = bpy.data.scenes.new("filtro")
    s.camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    s.collection.objects.link(s.camera)
    s.view_settings.view_transform = "Raw"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.render.engine = "BLENDER_WORKBENCH"
    g = bpy.data.node_groups.new("filtro", "CompositorNodeTree")
    s.compositing_node_group = g
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    i, d, u = g.nodes.new("CompositorNodeImage"), g.nodes.new("CompositorNodeDenoise"), g.nodes.new("NodeGroupOutput")
    i.image = im
    g.links.new(i.outputs[0], d.inputs["Image"])
    g.links.new(d.outputs[0], u.inputs[0])
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "OPEN_EXR", "32"
    s.render.filepath = os.path.join(LAVORO, f"pulita_{nome}.exr")
    bpy.ops.render.render(write_still=True, scene=s.name)
    q = bpy.data.images.load(s.render.filepath)
    q.colorspace_settings.name = "Non-Color"
    b = np.empty(h * w * q.channels, np.float32)
    q.pixels.foreach_get(b)
    b = b.reshape(h, w, -1)[..., :3]
    bpy.data.scenes.remove(s)
    dico("filtro", nome, "media prima", round(float(a[pieno].mean()), 3), "dopo", round(float(b[pieno].mean()), 3))
    return np.maximum(b, 0)


def comprimi(a):
    """Le zone al sole si schiariscono con dolcezza invece di bruciare."""
    l = a.mean(-1, keepdims=True)
    e = np.maximum(l - 0.9, 0)
    return a * (np.minimum(l, 0.9) + e / (1 + e / 1.1)) / np.maximum(l, 1e-6)


def esporta(oggetti, luci):
    fissi = {}
    for o in oggetti.values():
        for i, m in enumerate(list(o.data.materials)):
            info = materiali[m.name]
            if info["luminoso"]:
                k = info["luminoso"]
                if k not in fissi:
                    fissi[k] = salva(f"luce_fissa_{k}", np.full((8, 8, 3), (k / SCALA_LUCE) ** (1 / 2.2)), 98)
                luce = fissi[k]
            else:
                luce = luci[o.name.removesuffix("_2")]
            nome = f"{m.name}@{luce.name}"
            q = bpy.data.materials.get(nome)
            if q is None:
                q = bpy.data.materials.new(nome)
                q.use_nodes = True
                n, l = q.node_tree.nodes, q.node_tree.links
                p = next(x for x in n if x.type == "BSDF_PRINCIPLED")
                p.inputs["Roughness"].default_value = 1
                p.inputs["Emission Strength"].default_value = 1
                for img, uv, ingresso in ((info["img"], "UVMap", "Base Color"), (luce, "UVLuce", "Emission Color")):
                    t, u = n.new("ShaderNodeTexImage"), n.new("ShaderNodeUVMap")
                    t.image, u.uv_map = img, uv
                    l.new(u.outputs[0], t.inputs[0])
                    l.new(t.outputs[0], p.inputs[ingresso])
            o.data.materials[i] = q
    bpy.ops.object.select_all(action="DESELECT")
    for o in oggetti.values():
        o.hide_render = False
        o.data.uv_layers.active = o.data.uv_layers["UVMap"]
        o.data.uv_layers["UVMap"].active_render = True
        o.select_set(True)
    p = os.path.join(LAVORO, f"{STANZA}_nuova.glb")
    bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", use_selection=True, export_image_format="AUTO",
                              export_yup=True, export_apply=False, export_animations=False, export_tangents=False)
    return p


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import addon_utils
    addon_utils.enable("cycles")
    addon_utils.enable("io_scene_gltf2")
    dati = {"soggiorno": soggiorno, "ufficio": ufficio}[STANZA]()
    scheda()
    oggetti = unisci()
    dico("oggetti", {k: len(o.data.polygons) for k, o in oggetti.items()}, "materiali", len(materiali))
    luci = {}
    for k, lato in LATI.items():
        distendi(oggetti[k], lato)
    dico("mappe distese")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(LAVORO, f"{STANZA}.blend"))
    grezze = {}
    for k, lato in LATI.items():
        grezze[k] = cuoci(oggetti[k], lato)
        dico("luce calcolata:", k, "usato", round(float(grezze[k][1].mean()), 2))
    np.savez(os.path.join(LAVORO, f"{STANZA}_luce_{QUALITA}.npz"), **{f"{k}_{i}": v[i] for k, v in grezze.items() for i in (0, 1)})

    # Esposizione: come una macchina fotografica, si regola sulla stanza intera.
    a, pieno = grezze["mura"]
    v = a[pieno].mean(-1)
    esposizione = 0.80 / float(np.median(v[v > 0.02]))
    for k, (a, pieno) in grezze.items():
        a = senza_grana(a, pieno, k) * esposizione
        a = riempi_tutto(*riempi(a, pieno, 6))
        a = np.clip(comprimi(np.maximum(a, 0.02)), 0, SCALA_LUCE)
        luci[k] = salva(f"luce_{k}", (a / SCALA_LUCE) ** (1 / 2.2), 95)
        a = a[grezze[k][1]]
        dico(k, "luce: mediana", round(float(np.median(a)), 2), "99%", round(float(np.quantile(a, 0.99)), 2))
    glb = esporta(oggetti, luci)
    ambiente = np.median(grezze["mura"][0][grezze["mura"][1]], 0) * esposizione
    dati = dict(nome=STANZA, scala_luce=SCALA_LUCE, ambiente=[round(float(q), 3) for q in ambiente], **dati, ostacoli=ostacoli)
    j = os.path.join(LAVORO, f"{STANZA}_nuova.json")
    with open(j, "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, indent=1)
    import shutil
    for sorgente, est in ((glb, "glb"), (j, "json")):  # prima una copia, poi il cambio di nome: mai file a metà
        fine = os.path.join(PRONTE, f"{STANZA}.{est}")
        shutil.copyfile(sorgente, fine + ".tmp")
        os.replace(fine + ".tmp", fine)
    dico("FATTO", round(os.path.getsize(glb) / 1e6, 1), "MB, esposizione", round(esposizione, 3), "ambiente", dati["ambiente"])


if not os.environ.get("SOLO_FUNZIONI"):
    main()

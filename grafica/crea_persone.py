"""Converte gli avatar Microsoft Rocketbox (licenza MIT) nelle persone animate del simulatore.

  strumenti/blender/<versione>/blender.exe -b --offline-mode -t 2 --python-exit-code 1 --python grafica/crea_persone.py
  ... --python grafica/crea_persone.py -- maglia_rossa        solo alcune persone

Per ognuna: una sola maglia, lo scheletro semplificato (senza le ossa del viso) e due animazioni
sul posto, "cammina" e "fermo". Regole dei file in REGOLE.md.
"""
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

QUI = Path(__file__).resolve().parent
SORGENTI, PRONTE = QUI / "sorgenti", QUI / "pronte" / "persone"
PERSONE = {
    "maglia_rossa": "Male_Adult_06",
    "maglione_beige": "Male_Adult_02",
    "camicia_rosa": "Female_Adult_01",
    "felpa_scura": "Male_Adult_04",
    "giacca_jeans": "Male_Adult_12",
    "maglia_viola": "Female_Adult_03",
}
CAMMINATA, FERMO = "walk_stroll_01", "idle_neutral_01"
GIRA = Matrix.Rotation(math.pi, 4, "Z")  # gli avatar guardano verso -y, noi li vogliamo verso +y
FPS = 30


def importa(file):
    """Importa un FBX e restituisce gli oggetti nuovi."""
    prima = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(file))
    return [o for o in bpy.data.objects if o not in prima]


def leggi_animazione(file, ossa):
    """Per ogni fotogramma, posizione e rotazione nel mondo di ogni osso. Poi butta tutto il resto."""
    gia = set(bpy.data.actions)
    nuovi = importa(file)
    arm = next(o for o in nuovi if o.type == "ARMATURE")
    inizio, fine = (round(v) for v in arm.animation_data.action.frame_range)
    pose = []
    for f in range(inizio, fine + 1):
        bpy.context.scene.frame_set(f)
        pose.append({n: (GIRA @ arm.matrix_world @ arm.pose.bones[n].matrix).decompose()[:2]
                     for n in ossa if n in arm.pose.bones})
    for o in nuovi:
        bpy.data.objects.remove(o)
    for a in set(bpy.data.actions) - gia:
        bpy.data.actions.remove(a)
    return pose


def sul_posto(pose, bacino):
    """Toglie l'avanzamento costante e chiude il ciclo: l'ultima posa diventa uguale alla prima.
    Restituisce (pose, velocità in cm/s)."""
    n = len(pose) - 1
    tutto = pose[-1][bacino][0] - pose[0][bacino][0]
    velocita = math.hypot(tutto.x, tutto.y) / n * FPS * 100
    storto = Matrix.Rotation(math.atan2(tutto.x, tutto.y), 3, "Z") if velocita > 5 else Matrix.Identity(3)
    storta = storto.to_quaternion()       # alcune camminate vanno un po' di sbieco
    centro = sum((p[bacino][0] - tutto * i / n for i, p in enumerate(pose[:-1])), Vector()) / n
    centro.z = 0
    scarto = {o: (pose[0][o][1] @ pose[-1][o][1].inverted()) for o in pose[0]}
    fuori = []
    for i, p in enumerate(pose):
        q = {}
        for o, (dove, giro) in p.items():
            passo = Quaternion().slerp(scarto[o] if scarto[o].w >= 0 else -scarto[o], i / n)
            q[o] = (storto @ (dove - tutto * i / n - centro), storta @ passo @ giro)
        fuori.append(q)
    return fuori, velocita, max(2 * math.degrees(math.acos(min(1, abs(s.w)))) for s in scarto.values())


def prepara_corpo(cartella):
    nuovi = importa(cartella / f"{cartella.name}.fbx")
    arm = next(o for o in nuovi if o.type == "ARMATURE")
    maglie = [o for o in nuovi if o.type == "MESH"]
    maglia = next((o for o in maglie if "hipoly" in o.name), max(maglie, key=lambda o: len(o.data.vertices)))
    for o in nuovi:
        if o not in (arm, maglia):
            bpy.data.objects.remove(o)
    arm.animation_data_clear()
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    for b in arm.pose.bones:
        b.matrix_basis = Matrix.Identity(4)

    # Occhi, bocca e guance seguono la testa: da lontano non si vedono, e lo scheletro si dimezza.
    viso = [b.name for b in arm.data.bones["Bip01 Head"].children_recursive]
    testa = maglia.vertex_groups["Bip01 Head"]
    indici = {maglia.vertex_groups[n].index for n in viso if n in maglia.vertex_groups}
    for v in maglia.data.vertices:
        peso = sum(g.weight for g in v.groups if g.group in indici or g.group == testa.index)
        if peso:
            testa.add([v.index], min(1, peso), "REPLACE")
    for n in viso:
        if n in maglia.vertex_groups:
            maglia.vertex_groups.remove(maglia.vertex_groups[n])

    # Tutto in metri, girato verso +y, senza trasformazioni nascoste negli oggetti.
    mondo = maglia.matrix_world.copy()
    maglia.parent = None
    maglia.matrix_world = GIRA @ mondo
    arm.matrix_world = GIRA @ arm.matrix_world
    bpy.ops.object.select_all(action="DESELECT")
    for o in (maglia, arm):
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    for n in viso:
        arm.data.edit_bones.remove(arm.data.edit_bones[n])
    bpy.ops.object.mode_set(mode="OBJECT")
    maglia.parent = arm
    while maglia.data.color_attributes:  # colori dei vertici: inutili
        maglia.data.color_attributes.remove(maglia.data.color_attributes[0])
    for m in list(maglia.modifiers):
        maglia.modifiers.remove(m)
    maglia.modifiers.new("scheletro", "ARMATURE").object = arm
    bpy.context.view_layer.update()
    return arm, maglia


def fai_azione(arm, nome, pose, bacino, scala):
    """Mette le rotazioni sulle ossa dell'avatar (le lunghezze restano le sue)."""
    arm.animation_data_create()
    azione = bpy.data.actions.new(nome)
    arm.animation_data.action = azione
    prima = {}
    for f, p in enumerate(pose):
        mondo = {}
        for b in arm.data.bones:  # dal bacino in giù: ogni genitore viene prima dei figli
            riposo = b.matrix_local
            if b.parent:
                attesa = mondo[b.parent.name] @ b.parent.matrix_local.inverted() @ riposo
            else:
                attesa = riposo
            giro = p[b.name][1] if b.name in p else attesa.to_quaternion()
            dove = p[bacino][0] * scala if b.name == bacino else attesa.to_translation()
            mondo[b.name] = Matrix.LocRotScale(dove, giro, None)
            pb = arm.pose.bones[b.name]
            pb.rotation_mode = "QUATERNION"
            base = attesa.inverted() @ mondo[b.name]
            q = base.to_quaternion()
            if b.name in prima and prima[b.name].dot(q) < 0:
                q.negate()
            prima[b.name] = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if b.name == bacino:
                pb.location = base.to_translation()
                pb.keyframe_insert("location", frame=f)
    return azione


def a_terra(arm, maglia, azione, ultimo, bacino):
    """Alza o abbassa tutto di una quantità fissa, perché il punto più basso del ciclo sia a z = 0."""
    scena = bpy.context.scene
    arm.animation_data.action = azione
    bassi = []
    for f in range(0, ultimo + 1, max(1, ultimo // 24)):
        scena.frame_set(f)
        m = maglia.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        bassi.append(min(v.co.z for v in m.vertices))
    giu = arm.data.bones[bacino].matrix_local.to_3x3().inverted() @ Vector((0, 0, -min(bassi)))
    for f in range(ultimo + 1):
        scena.frame_set(f)
        pb = arm.pose.bones[bacino]
        pb.location = pb.location + giu
        pb.keyframe_insert("location", frame=f)
    return min(bassi), max(bassi) - min(bassi)


def materiali(maglia, cartella, tmp):
    """Un materiale semplice per corpo, testa e parti trasparenti (capelli, ciglia)."""
    def immagine(tipo, lato, formato):
        file = next((f for f in cartella.glob("*.tga") if f.stem.endswith(tipo)), None)
        if file is None:
            return None
        img = bpy.data.images.load(str(file))
        img.scale(lato, lato)
        dove = tmp / f"{file.stem}.{'png' if formato == 'PNG' else 'jpg'}"
        scena = bpy.context.scene
        scena.render.image_settings.file_format = formato
        scena.render.image_settings.color_mode = "RGBA" if formato == "PNG" else "RGB"
        scena.render.image_settings.quality = 88
        img.file_format = formato
        img.save(filepath=str(dove), quality=88)
        bpy.data.images.remove(img)
        return bpy.data.images.load(str(dove))

    for posto in maglia.material_slots:
        parte = posto.material.name.split(".")[0].rsplit("_", 1)[-1]  # body, head, opacity
        m = bpy.data.materials.new(parte)
        nodi, legami = m.node_tree.nodes, m.node_tree.links
        base = next(n for n in nodi if n.type == "BSDF_PRINCIPLED")
        base.inputs["Roughness"].default_value = 0.6 if parte == "head" else 0.85
        base.inputs["Metallic"].default_value = 0
        colore = nodi.new("ShaderNodeTexImage")
        colore.image = immagine(f"{parte}_color", 1024, "PNG" if parte == "opacity" else "JPEG")
        legami.new(colore.outputs["Color"], base.inputs["Base Color"])
        if parte == "opacity":
            legami.new(colore.outputs["Alpha"], base.inputs["Alpha"])
        elif normali := immagine(f"{parte}_normal", 1024 if parte == "body" else 512, "JPEG"):
            normali.colorspace_settings.name = "Non-Color"
            foto, mappa = nodi.new("ShaderNodeTexImage"), nodi.new("ShaderNodeNormalMap")
            foto.image = normali
            legami.new(foto.outputs["Color"], mappa.inputs["Color"])
            legami.new(mappa.outputs["Normal"], base.inputs["Normal"])
        posto.material = m


def ritocca(file):
    """Capelli e ciglia: ogni punto c'è o non c'è (MASK). Le mezze trasparenze andrebbero disegnate in ordine."""
    dati = file.read_bytes()
    lungo = struct.unpack_from("<I", dati, 12)[0]
    j = json.loads(dati[20:20 + lungo])
    for m in j["materials"]:
        m.pop("alphaMode", None)
        m.pop("doubleSided", None)
        if m["name"] == "opacity":
            m.update(alphaMode="MASK", alphaCutoff=0.4, doubleSided=True)
    testo = json.dumps(j, separators=(",", ":")).encode()
    testo += b" " * (-len(testo) % 4)
    resto = bytearray(dati[20 + lungo:])
    # L'ultimo istante un soffio prima: per un arrotondamento Panda3D aggiungerebbe un fotogramma doppio.
    for i in {s["input"] for a in j["animations"] for s in a["samplers"]}:
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        dove = 8 + v.get("byteOffset", 0) + a.get("byteOffset", 0) + 4 * (a["count"] - 1)
        struct.pack_into("<f", resto, dove, struct.unpack_from("<f", resto, dove)[0] - 1e-4)
    file.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(testo) + len(resto))
                     + struct.pack("<I4s", len(testo), b"JSON") + testo + resto)


def crea(nome, avatar, tmp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scena = bpy.context.scene
    scena.render.fps = FPS
    cartella = SORGENTI / "persone" / avatar
    arm, maglia = prepara_corpo(cartella)
    bacino = next(b.name for b in arm.data.bones if b.parent is None)
    ossa = [b.name for b in arm.data.bones]
    sesso = "m" if avatar.startswith("Male") else "f"
    alto = arm.data.bones[bacino].matrix_local.translation.z
    dati, azioni = {}, []
    for azione, file in (("cammina", CAMMINATA), ("fermo", FERMO)):
        pose = leggi_animazione(SORGENTI / "animazioni" / f"{sesso}_{file}.max.fbx", ossa)
        pose, velocita, scatto = sul_posto(pose, bacino)
        fermo_z = max(p[bacino][0].z for p in pose)
        scala = alto / fermo_z  # gambe più lunghe o più corte dell'attore originale
        n = len(pose) - 1
        a = fai_azione(arm, azione, pose, bacino, scala)
        basso, salto = a_terra(arm, maglia, a, n, bacino)
        azioni.append((azione, a))
        dati[f"durata_{azione}"] = round(n / FPS, 4)
        if azione == "cammina":
            dati["passo"] = round(velocita * scala, 1)
        print(f"  {azione}: {n} fotogrammi, {velocita:.0f} cm/s, chiusura {scatto:.1f} gradi, scala {scala:.3f}, "
              f"corretto a terra di {basso * 100:.1f} cm, escursione {salto * 100:.1f} cm", flush=True)
    dati["altezza"] = round(max(v.co.z for v in maglia.data.vertices) * 100, 1)
    materiali(maglia, cartella, tmp)

    arm.animation_data.action = None
    for azione, a in azioni:
        pista = arm.animation_data.nla_tracks.new()
        pista.name = azione
        pista.strips.new(azione, 0, a)
        pista.mute = False
    arm.name, maglia.name = nome, f"{nome}_corpo"
    maglia.data.name = nome
    for b in arm.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
    scena.frame_set(0)
    PRONTE.mkdir(parents=True, exist_ok=True)
    provvisorio = tmp / f"{nome}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(provvisorio), export_format="GLB", export_yup=True, export_animations=True,
        export_animation_mode="NLA_TRACKS", export_force_sampling=True, export_optimize_animation_size=True,
        export_optimize_animation_keep_anim_armature=False, export_image_format="AUTO", export_def_bones=False,
        export_morph=False, export_skins=True, export_rest_position_armature=True, export_tangents=True)
    ritocca(provvisorio)
    # Prima copia accanto, poi rinomina: chi legge non trova mai un file a metà.
    accanto = PRONTE / f"{nome}.glb.nuovo"
    accanto.write_bytes(provvisorio.read_bytes())
    accanto.replace(PRONTE / f"{nome}.glb")
    elenco = PRONTE / "persone.json"
    tutte = json.loads(elenco.read_text(encoding="utf-8")) if elenco.exists() else {}
    tutte[nome] = dati
    nuovo = elenco.with_suffix(".nuovo")
    nuovo.write_text(json.dumps(tutte, indent=2, ensure_ascii=False), encoding="utf-8")
    nuovo.replace(elenco)
    print(f"PRONTA {nome}: {(PRONTE / f'{nome}.glb').stat().st_size / 1e6:.1f} MB {dati}", flush=True)


def main():
    scelte = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else list(PERSONE)
    for nome in scelte:
        with tempfile.TemporaryDirectory() as tmp:
            print(nome, flush=True)
            crea(nome, PERSONE[nome], Path(tmp))
            bpy.ops.wm.read_factory_settings(use_empty=True)  # lascia andare le immagini prima di cancellarle


main()

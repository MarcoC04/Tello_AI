"""La telecamera del drone in una stanza 3D, disegnata con Panda3D dalla scheda grafica.

Il disegno gira in un PROCESSO a parte (questo stesso file, avviato con "figlio"): così non ruba
tempo a YOLO, e la scheda grafica viene usata sempre dallo stesso thread. I due processi si
scambiano poche righe di testo; l'immagine passa da un pezzo di memoria in comune.
Se il programma principale muore, il figlio se ne accorge e si chiude.

Ogni immagine nasce in tre passi:
  1. ombre delle persone sul pavimento, viste dall'alto e sfocate;
  2. la stanza (colore x luce già calcolata da Blender) e le persone, come le vedrebbe un
     obiettivo perfetto;
  3. la deformazione dell'obiettivo vero del Tello, più sfocatura e rumore.

I file che legge sono descritti in grafica/REGOLE.md.
"""
import atexit
import json
import math
import subprocess
import sys
import threading
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent
PRONTE = RADICE / "grafica" / "pronte"
ATTESA_AVVIO, ATTESA_RISPOSTA = 180, 20  # secondi; la primissima volta converte i modelli


class ErroreGrafica(RuntimeError):
    pass


class Grafica3D:
    """Si usa come il Renderer di tellosim. Si può chiamare da più thread."""

    def __init__(self, stanza, persone=(), camera=None, cartella=PRONTE, seme=0):
        """stanza: "soggiorno"... persone: nomi dei modelli da usare (li muove `dove`)."""
        if camera is None:
            from . import passeggio  # noqa: F401  aggiunge terze_parti ai percorsi
            from tellosim.camera import Camera
            camera = Camera.load()
        cartella = Path(cartella)
        self.stanza, self.persone, self.cam = stanza, list(persone), camera
        mancano = [p for p in [cartella / f"{stanza}.glb", cartella / f"{stanza}.json",
                               *([cartella / "persone" / "persone.json"] if persone else []),
                               *(cartella / "persone" / f"{n}.glb" for n in self.persone)] if not p.exists()]
        if mancano:
            raise FileNotFoundError("Mancano i file della grafica 3D: " + ", ".join(str(p) for p in mancano))
        # Da assegnare dopo: funzione t -> [(nome, x, y, direzione, velocità, fase)] delle persone.
        self.dove = lambda t: []
        self._chiave = threading.Lock()
        self._numero = 0
        raggi = camera.rays().astype(np.float32)
        h, w = raggi.shape[:2]
        self._forma = (h, w, 4)
        self._memoria = shared_memory.SharedMemory(create=True, size=max(raggi.nbytes, h * w * 4))
        np.frombuffer(self._memoria.buf, np.float32, raggi.size)[:] = raggi.ravel()
        self._figlio = subprocess.Popen(
            [sys.executable, "-m", "tello_ia.grafica3d", "figlio"], cwd=RADICE, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._risposte, self._arrivata = [], threading.Condition()
        threading.Thread(target=self._ascolta, args=(self._figlio.stdout,), daemon=True).start()
        atexit.register(self.chiudi)
        try:
            self.scheda = self._chiedi({
                "memoria": self._memoria.name, "largo": w, "alto": h, "cartella": str(cartella), "stanza": stanza,
                "persone": self.persone, "inclinazione": camera.pitch_deg, "fuoco": float(camera.K[0, 0]),
                "rumore": camera.noise_std, "sfocatura": camera.blur_sigma, "seme": seme}, ATTESA_AVVIO)["scheda"]
        except BaseException:
            self.chiudi()
            raise

    # --- dialogo col processo figlio
    def _ascolta(self, uscita):
        for riga in uscita:
            with self._arrivata:
                self._risposte.append(json.loads(riga))
                self._arrivata.notify()
        with self._arrivata:
            self._risposte.append(None)  # il figlio è finito
            self._arrivata.notify()
        uscita.close()

    def _chiedi(self, domanda, attesa=ATTESA_RISPOSTA):
        if self._figlio is None:
            raise ErroreGrafica("la grafica 3D è già stata chiusa")
        try:
            self._figlio.stdin.write(json.dumps(domanda).encode() + b"\n")
            self._figlio.stdin.flush()
        except OSError:
            pass  # la causa arriva qui sotto
        with self._arrivata:
            if not self._arrivata.wait_for(lambda: self._risposte, attesa):
                self._figlio.kill()  # una risposta in ritardo si scambierebbe con la prossima
                raise ErroreGrafica(f"la grafica 3D non risponde da {attesa} secondi")
            r = self._risposte.pop(0)
            if r is None:
                self._risposte.append(None)
                raise ErroreGrafica("il processo della grafica 3D si è chiuso")
        if "errore" in r:
            raise ErroreGrafica(r["errore"])
        return r

    def _scena(self, x, y, z, direzione, t):
        persone = [[n, *map(float, dati)] for n, *dati in self.dove(t)]
        if estranei := {p[0] for p in persone} - set(self.persone):
            raise ErroreGrafica(f"persone non caricate: {', '.join(sorted(estranei))}")
        return {"camera": [float(x), float(y), float(z), float(direzione)], "t": float(t), "persone": persone}

    # --- uso
    def render(self, x, y, z, direzione, t=0.0):
        """L'immagine BGR vista dal drone in (x, y, z) cm, girato verso `direzione` gradi."""
        import cv2
        scena = self._scena(x, y, z, direzione, t)  # prima della chiave: `dove` può essere lenta
        with self._chiave:
            self._numero += 1
            self._chiedi({"fai": "immagine", "numero": self._numero, **scena})
            vista = np.frombuffer(self._memoria.buf, np.uint8, math.prod(self._forma)).reshape(self._forma)
            foto = cv2.cvtColor(vista, cv2.COLOR_BGRA2BGR)
        return self.cam.finish(foto)

    def riquadri(self, x, y, z, direzione, t=0.0):
        """Dove si vedono DAVVERO persone e oggetti: {nome: (x1, y1, x2, y2, frazione visibile)}.

        La frazione conta sia chi li copre sia i bordi dell'immagine. Serve per misurare, non per volare."""
        scena = self._scena(x, y, z, direzione, t)
        with self._chiave:
            r = self._chiedi({"fai": "riquadri", **scena})
            h, w, _ = self._forma
            maschera = np.frombuffer(self._memoria.buf, np.uint8, h * w * 4).reshape(h, w, 4)[..., 2].copy()
        self.maschera = maschera  # chi si vede in ogni punto: 0 = stanza, poi 1, 2... nell'ordine di self.nomi
        self.nomi = r["nomi"]
        esito = {}
        for i, (nome, intera) in enumerate(zip(r["nomi"], r["intere"]), 1):
            ys, xs = np.nonzero(maschera == i)
            if len(xs) and intera:
                esito[nome] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1,
                               min(1.0, len(xs) / intera))
        return esito

    def invalidate(self):
        """Il Renderer di tellosim ne ha bisogno; qui la stanza si ridisegna sempre."""

    def chiudi(self):
        atexit.unregister(self.chiudi)
        figlio, self._figlio = self._figlio, None
        if figlio:
            try:
                figlio.stdin.close()  # il figlio esce da solo
                figlio.wait(3)
            except (OSError, subprocess.TimeoutExpired):
                figlio.kill()
        memoria, self._memoria = self._memoria, None
        if memoria:
            try:
                memoria.close()
            except BufferError:  # qualcuno la sta ancora leggendo: la libera Windows
                pass
            memoria.unlink()


# ---------------------------------------------------------------------------------------
# Programmi per la scheda grafica (GLSL). Il "vertice" gira per ogni punto dei modelli,
# il "pixel" per ogni punto dell'immagine.

COMUNE = """#version 330
const vec3 GRIGI = vec3(0.2126, 0.7152, 0.0722);
// Dalla luce al colore dello schermo. I toni medi restano com'erano; quelli molto forti si
// comprimono invece di diventare bianchi di colpo.
vec3 schermo(vec3 c) {
    float l = max(dot(c, GRIGI), 1e-5);
    float m = l < 0.5 ? l : 0.5 + 0.5 * (1.0 - exp(-(l - 0.5) / 0.5));
    c *= m / l;
    c = mix(c, vec3(m), smoothstep(0.75, 1.0, m) * 0.5);
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
"""

VERTICE_STANZA = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix, p3d_ModelMatrix;
in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 uvcolore; in vec2 uvluce;
uniform vec4 trasforma_uv;
out vec2 uv0, uv1; out vec3 posto, normale;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    posto = (p3d_ModelMatrix * p3d_Vertex).xyz;
    normale = mat3(p3d_ModelMatrix) * p3d_Normal;
    uv0 = uvcolore * trasforma_uv.xy + trasforma_uv.zw;
    uv1 = uvluce;
}"""

PIXEL_STANZA = COMUNE + """
in vec2 uv0, uv1; in vec3 posto, normale;
uniform sampler2D colore, luce, ombre;
uniform vec4 tinta, luci[8], luci_colore[8];
uniform vec3 occhio;
uniform vec2 lato;
uniform float scala_luce, ruvido, taglio, esposizione;
uniform int quante_luci;
out vec4 fuori;
void main() {
    vec4 base = texture(colore, uv0) * tinta;
    if (base.a < taglio) discard;
    // La scheda grafica legge la tabella come sRGB; Blender l'ha scritta con la potenza 2.2.
    vec3 l = texture(luce, uv1).rgb;
    l = pow(mix(1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, l * 12.92, lessThan(l, vec3(0.0031308))), vec3(2.2)) * scala_luce;
    vec3 c = base.rgb * l;
    vec3 n = normalize(normale);
    if (posto.z < 0.06 && n.z > 0.8) {  // pavimento e tappeti: ombre delle persone e un po' di lucido
        vec2 o = texture(ombre, posto.xy / lato + 0.5).rg;
        c *= (1.0 - 0.8 * o.r) * (1.0 - 0.5 * o.g);
        vec3 v = normalize(occhio - posto);
        float lucido = (1.0 - ruvido) * (1.0 - ruvido);
        float bordo = 0.04 + 0.96 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
        for (int i = 0; i < quante_luci; i++) {
            vec3 d = normalize(luci[i].xyz - posto);
            float s = pow(max(dot(n, normalize(d + v)), 0.0), 90.0);
            c += luci_colore[i].rgb * s * bordo * lucido * 4.0;
        }
    }
    fuori = vec4(schermo(c * esposizione), base.a);
}"""

VERTICE_PERSONA = """#version 330
uniform mat4 p3d_ViewProjectionMatrix, p3d_ModelMatrix, p3d_TransformTable[120];
in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 uvcolore;
in vec4 transform_weight; in uvec4 transform_index;
uniform vec2 pendenza;
uniform int schiaccia;
out vec2 uv0; out vec3 posto, normale;
void main() {
    mat4 m = p3d_TransformTable[transform_index.x] * transform_weight.x + p3d_TransformTable[transform_index.y] * transform_weight.y
           + p3d_TransformTable[transform_index.z] * transform_weight.z + p3d_TransformTable[transform_index.w] * transform_weight.w;
    vec4 p = p3d_ModelMatrix * (m * p3d_Vertex);
    posto = p.xyz;
    normale = mat3(p3d_ModelMatrix) * (mat3(m) * p3d_Normal);
    uv0 = uvcolore;
    if (schiaccia == 1) p.xyz = vec3(p.xy + pendenza * p.z, 0.0);  // l'ombra sul pavimento
    gl_Position = p3d_ViewProjectionMatrix * p;
}"""

PIXEL_PERSONA = COMUNE + """
in vec2 uv0; in vec3 posto, normale;
uniform sampler2D colore, rilievo, luce_terra;
uniform vec4 tinta, luci[8], luci_colore[8];
uniform vec3 occhio, ambiente;
uniform vec2 lato;
uniform float taglio, esposizione, ha_rilievo;
uniform int quante_luci;
out vec4 fuori;
void main() {
    vec4 base = texture(colore, uv0) * tinta;
    if (taglio > 0.0) {  // capelli: bordi sfumati anche se la trama è lontana e quindi impastata
        base.a = clamp((base.a - taglio) / max(fwidth(base.a), 0.05) + 0.5, 0.0, 1.0);
        if (base.a < 0.05) discard;
    }
    vec3 n = normalize(normale), v = normalize(occhio - posto);
    if (!gl_FrontFacing) n = -n;
    if (ha_rilievo > 0.5) {  // le pieghe dei vestiti
        vec3 dx = dFdx(posto), dy = dFdy(posto);
        vec2 ux = dFdx(uv0), uy = dFdy(uv0);
        vec3 a = cross(dy, n), b = cross(n, dx);
        vec3 t = a * ux.x + b * uy.x, s = a * ux.y + b * uy.y;
        float q = inversesqrt(max(max(dot(t, t), dot(s, s)), 1e-20));
        vec3 r = texture(rilievo, uv0).xyz * 2.0 - 1.0;
        n = normalize(mat3(t * q, s * q, n) * vec3(r.xy, max(r.z, 0.2)));
    }
    // Luce diffusa: dall'alto quella della stanza, dal basso quella rimbalzata dal pavimento.
    vec3 l = ambiente * mix(vec3(0.42, 0.38, 0.34), vec3(0.78), n.z * 0.5 + 0.5);
    float lucido = 0.0;
    for (int i = 0; i < quante_luci; i++) {
        vec3 d = luci[i].xyz - posto;
        float vicino = 1.0 / (1.0 + dot(d, d) / 6.0);
        d = normalize(d);
        l += luci_colore[i].rgb * vicino * max(0.0, (dot(n, d) + 0.25) / 1.25);
        lucido += dot(luci_colore[i].rgb, GRIGI) * vicino * pow(max(dot(n, normalize(d + v)), 0.0), 24.0);
    }
    l *= texture(luce_terra, posto.xy / lato + 0.5).rgb;   // più chiaro vicino alle finestre
    l *= mix(0.62, 1.0, smoothstep(0.0, 0.7, posto.z));    // i piedi ricevono meno luce
    fuori = vec4(schermo((base.rgb * l + lucido * 0.03) * esposizione), base.a);
}"""

PIXEL_OMBRA = """#version 330
in vec2 uv0; in vec3 posto, normale;
uniform sampler2D colore; uniform float taglio;
out vec4 fuori;
void main() {
    if (texture(colore, uv0).a < taglio) discard;
    fuori = posto.z < 0.3 ? vec4(1, 0, 0, 1) : vec4(0, 1, 0, 1);  // piedi e corpo: sfocature diverse
}"""

PIXEL_PIATTO = """#version 330
in vec2 uv0; in vec3 posto, normale;
uniform sampler2D colore; uniform float taglio; uniform vec4 identita;
out vec4 fuori;
void main() {
    if (texture(colore, uv0).a < taglio) discard;
    fuori = identita;
}"""

PIXEL_LUCE = """#version 330
in vec2 uv0, uv1; in vec3 posto, normale;
uniform sampler2D luce;
out vec4 fuori;
void main() { fuori = vec4(pow(texture(luce, uv1).rgb, vec3(1.0 / 2.2)), 1); }"""

VERTICE_FOGLIO = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex; out vec2 uv;
void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; uv = gl_Position.xy * 0.5 + 0.5; }"""

PIXEL_SFOCA = """#version 330
in vec2 uv; uniform sampler2D sorgente; uniform vec2 passo; out vec4 fuori;
void main() {
    vec2 s = vec2(0), p = vec2(0);
    for (int i = -12; i <= 12; i++) {
        vec2 k = exp(-float(i * i) / vec2(2.0 * 3.0 * 3.0, 2.0 * 6.0 * 6.0));
        s += texture(sorgente, uv + passo * float(i)).rg * k; p += k;
    }
    fuori = vec4(s / p, 0, 1);
}"""

PIXEL_OBIETTIVO = """#version 330
in vec2 uv; uniform sampler2D sorgente, raggi; uniform vec2 mezzo; uniform vec4 taratura; out vec4 fuori;
uvec3 mescola(uvec3 v) {  // numeri "a caso" ma ripetibili (pcg3d)
    v = v * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v;
}
// Per ogni punto dell'immagine finale: in che punto di quella "perfetta" cade il suo raggio.
vec2 dove(vec2 px) { vec2 r = texture(raggi, px / vec2(textureSize(raggi, 0))).rg; return vec2(r.x, -r.y) / (2.0 * mezzo) + 0.5; }
void main() {
    // La scheda grafica parte dal basso, le immagini dall'alto: qui la riga 0 è quella in alto.
    vec2 px = gl_FragCoord.xy, q = dove(px);
    if (taratura.z > 0.5) { fuori = texelFetch(sorgente, ivec2(q * vec2(textureSize(sorgente, 0))), 0); return; }
    float d = taratura.x;  // quattro letture spostate di poco = sfocatura gaussiana 3x3
    vec2 a = dove(px + vec2(d, d)), b = q * 2.0 - a, e = dove(px + vec2(d, -d)), f = q * 2.0 - e;
    vec3 c = (texture(sorgente, a).rgb + texture(sorgente, b).rgb + texture(sorgente, e).rgb + texture(sorgente, f).rgb) * 0.25;
    vec3 u = vec3(mescola(uvec3(gl_FragCoord.xy, uint(taratura.w)))) / 4294967295.0;
    float rumore = sqrt(-2.0 * log(max(u.x, 1e-7))) * cos(6.2831853 * u.y) * taratura.y / 255.0;
    fuori = vec4(c + rumore, 1);
}"""


# ---------------------------------------------------------------------------------------
class Disegnatore:
    """Vive nel processo figlio: carica i modelli e disegna."""

    def __init__(self, k, raggi):
        import panda3d.core as p3
        self.p3, self.k = p3, k
        p3.loadPrcFileData("", "\n".join((
            "window-type offscreen", "audio-library-name null", "sync-video 0", "notify-level error",
            "hardware-animated-vertices 1", "textures-power-2 none", "model-cache-dir", "gl-version 3 3")))
        self.cartella = Path(k["cartella"])
        self.info = json.loads((self.cartella / f"{k['stanza']}.json").read_text(encoding="utf-8"))
        self.motore = p3.GraphicsEngine.getGlobalPtr()
        self.tubo = p3.GraphicsPipeSelection.getGlobalPtr().makeDefaultPipe()
        if not self.tubo:
            raise ErroreGrafica("Panda3D non riesce a usare la scheda grafica")
        self.lato = p3.LVecBase2(self.info["lato_x"] / 100, self.info["lato_y"] / 100)
        self.gsg = None

        # L'immagine "perfetta" è un po' più larga di quella finale: la deformazione non lascia bordi vuoti.
        self.mezzo = p3.LVecBase2(float(np.abs(raggi[..., 0]).max()) * 1.01, float(np.abs(raggi[..., 1]).max()) * 1.01)
        w, h = (int(2 * m * k["fuoco"] * 1.08) for m in self.mezzo)
        self.scena = p3.NodePath("scena")
        self.scena.setAntialias(p3.AntialiasAttrib.MMultisample)  # senza questo i bordi restano a scalini

        largo, alto = k["largo"], k["alto"]
        self._tela("inizio", 16, 16, -99)[0].setActive(False)  # la prima apre solo il collegamento con la scheda
        self.buf_ombra, t_ombra = self._tela("ombra", 1024, 1024, -50)
        orizz, t_orizz = self._foglio("sfoca1", 512, 512, -49, PIXEL_SFOCA, sorgente=t_ombra, passo=p3.LVecBase2(1 / 512, 0))
        vert, self.t_ombre = self._foglio("sfoca2", 512, 512, -48, PIXEL_SFOCA, sorgente=t_orizz, passo=p3.LVecBase2(0, 1 / 512))
        self.buf_scena, t_scena = self._tela("scena", w, h, -10, campioni=4)
        t_raggi = p3.Texture("raggi")
        t_raggi.setup2dTexture(largo, alto, p3.Texture.T_float, p3.Texture.F_rg32)
        t_raggi.setRamImage(raggi.tobytes())
        self._ai_bordi(t_raggi)
        self.sfoca = 0.0
        if k["sfocatura"] > 0:
            e = math.exp(-1 / (2 * k["sfocatura"] ** 2))
            self.sfoca = 2 * e / (1 + 2 * e)
        self.buf_foto, self.t_foto = self._foglio("foto", largo, alto, 0, PIXEL_OBIETTIVO, leggi=True, sorgente=t_scena,
                                                  raggi=t_raggi, mezzo=self.mezzo, taratura=p3.LVecBase4(0))
        self.buf_piatto, t_piatto = self._tela("piatto", w, h, 5)
        t_piatto.setMinfilter(p3.SamplerState.FT_nearest)
        t_piatto.setMagfilter(p3.SamplerState.FT_nearest)
        self.buf_nomi, self.t_nomi = self._foglio("nomi", largo, alto, 6, PIXEL_OBIETTIVO, leggi=True, sorgente=t_piatto,
                                                  raggi=t_raggi, mezzo=self.mezzo, taratura=p3.LVecBase4(0, 0, 1, 0))
        self.buf_intere, self.t_intere = self._tela("intere", 640, 480, 7, leggi=True)
        self.normali = [self.buf_ombra, orizz, vert, self.buf_scena, self.buf_foto]
        self.di_misura = [self.buf_piatto, self.buf_nomi]

        self._prepara_shader()
        self._luci(np.array(self.info["ambiente"], float))
        self._carica_stanza()
        self._luci(self._luce_media())
        self._carica_persone()
        self._telecamere()
        self._luce_a_terra()

    # --- tele su cui disegnare
    def _ai_bordi(self, t):
        t.setWrapU(self.p3.SamplerState.WM_clamp)
        t.setWrapV(self.p3.SamplerState.WM_clamp)

    def _tela(self, nome, w, h, ordine, campioni=0, leggi=False):
        p3 = self.p3
        fb = p3.FrameBufferProperties()
        fb.setRgbaBits(8, 8, 8, 8)
        fb.setDepthBits(24)
        if campioni:
            fb.setMultisamples(campioni)
        altro = (self.gsg, self.primo) if self.gsg else ()
        b = self.motore.makeOutput(self.tubo, nome, ordine, fb, p3.WindowProperties.size(w, h),
                                   p3.GraphicsPipe.BFRefuseWindow, *altro)
        if b is None:
            raise ErroreGrafica(f"la scheda grafica rifiuta una tela {w}x{h}")
        if not self.gsg:
            self.gsg, self.primo = b.getGsg(), b
        t = p3.Texture(nome)
        b.addRenderTexture(t, p3.GraphicsOutput.RTMCopyRam if leggi else p3.GraphicsOutput.RTMBindOrCopy)
        b.setClearColor(p3.LColor(0, 0, 0, 0))
        t.setMinfilter(p3.SamplerState.FT_linear)
        self._ai_bordi(t)
        return b, t

    def _foglio(self, nome, w, h, ordine, pixel, leggi=False, **dati):
        """Una tela riempita da uno shader che lavora su altre immagini."""
        p3 = self.p3
        b, t = self._tela(nome, w, h, ordine, leggi=leggi)
        carta = p3.CardMaker(nome)
        carta.setFrame(-1, 1, -1, 1)
        radice = p3.NodePath(nome)
        foglio = radice.attachNewNode(carta.generate())
        foglio.setShader(p3.Shader.make(p3.Shader.SL_GLSL, VERTICE_FOGLIO, pixel))
        foglio.setDepthTest(False)
        foglio.setDepthWrite(False)
        for chiave, valore in dati.items():
            foglio.setShaderInput(chiave, valore)
        lente = p3.OrthographicLens()
        lente.setFilmSize(2, 2)
        lente.setNearFar(-10, 10)
        b.makeDisplayRegion().setCamera(radice.attachNewNode(p3.Camera(nome, lente)))
        setattr(self, f"foglio_{nome}", foglio)
        return b, t

    def _prepara_shader(self):
        p3 = self.p3

        def stato(vertice, pixel, scheletro=False, **ingressi):
            a = p3.ShaderAttrib.make(p3.Shader.make(p3.Shader.SL_GLSL, vertice, pixel), 1000)
            if scheletro:
                a = a.setFlag(p3.ShaderAttrib.F_hardware_skinning, True)
            for nome, valore in ingressi.items():
                a = a.setShaderInput(p3.ShaderInput(nome, valore, 10))
            return p3.RenderState.make(a)  # senza precedenza, o cancellerebbe gli ingressi dei singoli pezzi
        self.stati = {
            "bello": {"stanza": stato(VERTICE_STANZA, PIXEL_STANZA), "persona": stato(VERTICE_PERSONA, PIXEL_PERSONA, True)},
            "piatto": {"stanza": stato(VERTICE_STANZA, PIXEL_PIATTO), "persona": stato(VERTICE_PERSONA, PIXEL_PIATTO, True)},
            "ombra": {"persona": stato(VERTICE_PERSONA, PIXEL_OMBRA, True, schiaccia=p3.LVecBase4i(1, 0, 0, 0))},
            "luce": {"stanza": stato(VERTICE_STANZA, PIXEL_LUCE)},
        }

    def _luci(self, amb):
        """Le `luci` del file danno direzione e proporzioni; quanto è chiara la stanza lo dice `amb`."""
        p3 = self.p3
        luci = sorted(self.info.get("luci", []), key=lambda q: -q["forza"])[:8]
        self.luci = np.array([[q["x"] / 100, q["y"] / 100, q["z"] / 100] for q in luci]).reshape(-1, 3)
        forze = np.array([q["forza"] for q in luci], float)
        colori = np.array([q["colore"] for q in luci], float).reshape(-1, 3)
        if len(luci):
            al_centro = (forze / (1 + ((self.luci - [0, 0, 1.2]) ** 2).sum(1) / 6)).sum()
            colori = colori * (forze / al_centro * 0.8 * amb.mean())[:, None]
        self.colori = colori
        a, b = p3.PTA_LVecBase4f.emptyArray(8), p3.PTA_LVecBase4f.emptyArray(8)
        for i in range(8):
            a[i] = p3.LVecBase4f(*(self.luci[i] if i < len(luci) else (0, 0, 9)), 1)
            b[i] = p3.LVecBase4f(*(colori[i] if i < len(luci) else (0, 0, 0)), 1)
        for chiave, valore in {
            "luci": a, "luci_colore": b, "quante_luci": len(luci), "ambiente": p3.LVecBase3(*amb), "lato": self.lato,
            "scala_luce": float(self.info["scala_luce"]), "esposizione": float(self.info.get("esposizione", 1.0)),
            "ombre": self.t_ombre, "identita": p3.LVecBase4(0, 0, 0, 1), "pendenza": p3.LVecBase2(0, 0),
            "schiaccia": 0, "occhio": p3.LVecBase3(0, 0, 1),
        }.items():
            self.scena.setShaderInput(chiave, valore)

    # --- modelli
    def _leggi(self, percorso):
        """Il .glb si converte una volta sola: la copia già convertita si carica molto più in fretta."""
        p3 = self.p3
        copia = percorso.parent / "convertiti" / (percorso.stem + ".bam")
        if copia.exists() and copia.stat().st_mtime > percorso.stat().st_mtime:
            nodo = p3.Loader.getGlobalPtr().loadSync(p3.Filename.fromOsSpecific(str(copia)))
            if nodo:
                return p3.NodePath(nodo)
        import gltf
        modello = p3.NodePath(gltf.load_model(str(percorso)))
        # Compresse come vogliono le schede grafiche (S3TC) occupano da 4 a 8 volte meno RAM.
        for t in modello.findAllTextures():
            t.generateRamMipmapImages()
            t.compressRamImage(p3.Texture.CM_dxt5 if t.getNumComponents() in (2, 4) else p3.Texture.CM_dxt1)
        copia.parent.mkdir(exist_ok=True)
        modello.writeBamFile(p3.Filename.fromOsSpecific(str(copia)))
        return modello

    def _tinta_unita(self, *colore):
        p3 = self.p3
        t = p3.Texture("tinta")
        t.setup2dTexture(1, 1, p3.Texture.T_float, p3.Texture.F_rgba32)
        r, g, b, a = colore
        t.setRamImage(np.array([b, g, r, a], np.float32).tobytes())
        return t

    def _materiali(self, modello, tipo):
        """Per ogni pezzo: le sue immagini diventano gli ingressi dello shader."""
        p3 = self.p3
        bianco, piatto = self._tinta_unita(1, 1, 1, 1), self._tinta_unita(0.5, 0.5, 1, 1)
        # Per i pezzi senza luce calcolata: quella media della stanza.
        media = self._tinta_unita(*(min(1.0, a / self.info["scala_luce"]) for a in self.info["ambiente"]), 1)
        for origine in modello.findAllMatches("**/+GeomNode"):
            nodo = origine.node()
            pezzi = [(nodo.getGeom(i).makeCopy(), nodo.getGeomState(i)) for i in range(nodo.getNumGeoms())]
            nodo.removeAllGeoms()
            for i, (geom, stato) in enumerate(pezzi):
                imm, canali, uv = {}, {}, p3.LVecBase4(1, 1, 0, 0)
                attr, mat_uv = stato.getAttrib(p3.TextureAttrib), stato.getAttrib(p3.TexMatrixAttrib)
                for s in (attr.getOnStages() if attr else ()):
                    t = attr.getOnTexture(s)
                    imm[s.name], canali[s.name] = t, s.getTexcoordName()
                    t.setMinfilter(p3.SamplerState.FT_linear_mipmap_linear)
                    t.setMagfilter(p3.SamplerState.FT_linear)
                    t.setAnisotropicDegree(8 if tipo == "stanza" else 4)
                    if s.name == "Base Color" and mat_uv and mat_uv.hasStage(s):
                        m = mat_uv.getTransform(s).getMat3()
                        uv = p3.LVecBase4(m[0][0], m[1][1], m[2][0], m[2][1])
                # I nomi delle coordinate cambiano da un pezzo all'altro: qui diventano fissi.
                self._copia_colonna(geom, canali.get("Base Color"), "uvcolore")
                if tipo == "stanza":
                    self._copia_colonna(geom, canali.get("Emissive"), "uvluce")
                    if "Emissive" in imm:
                        self._ai_bordi(imm["Emissive"])
                g = p3.GeomNode(f"{nodo.name}_{i}")
                g.addGeom(geom)
                q = origine.attachNewNode(g)
                mat = stato.getAttrib(p3.MaterialAttrib)
                mat = mat.getMaterial() if mat else None
                alfa, trasp = stato.getAttrib(p3.AlphaTestAttrib), stato.getAttrib(p3.TransparencyAttrib)
                vetro = tipo == "stanza" and bool(trasp)
                taglio = 0.0 if vetro else alfa.getReferenceAlpha() if alfa else 0.35 if trasp else 0.0
                q.setShaderInput("colore", imm.get("Base Color", bianco))
                q.setShaderInput("tinta", p3.LVecBase4(mat.getBaseColor()) if mat and mat.hasBaseColor() else p3.LVecBase4(1))
                q.setShaderInput("taglio", float(taglio))
                if tipo == "stanza":
                    q.setShaderInput("luce", imm.get("Emissive", media))
                    q.setShaderInput("trasforma_uv", uv)
                    q.setShaderInput("ruvido", float(mat.getRoughness()) if mat else 0.6)
                else:
                    q.setShaderInput("rilievo", imm.get("Normal", piatto))
                    q.setShaderInput("ha_rilievo", 1.0 if "Normal" in imm else 0.0)
                if taglio or stato.getAttrib(p3.CullFaceAttrib):
                    q.setTwoSided(True)
                if vetro:
                    q.setTransparency(p3.TransparencyAttrib.M_alpha)
                elif taglio:
                    q.setTransparency(p3.TransparencyAttrib.M_multisample)
        modello.setTag("tipo", tipo)

    def _copia_colonna(self, geom, da, a):
        p3 = self.p3
        vd = geom.modifyVertexData()
        dati = np.zeros((vd.getNumRows(), 2), np.float32)
        if da is not None and vd.hasColumn(da):
            r = p3.GeomVertexReader(vd, da)
            dati = np.array([tuple(r.getData2()) for _ in range(vd.getNumRows())], np.float32).reshape(-1, 2)
        colonna = p3.GeomVertexArrayFormat(p3.InternalName.make(a), 2, p3.Geom.NTFloat32, p3.Geom.COther)
        nuovo = p3.GeomVertexFormat(vd.getFormat())
        nuovo.addArray(colonna)
        vd.setFormat(p3.GeomVertexFormat.registerFormat(nuovo))
        memoryview(vd.modifyArray(vd.getNumArrays() - 1)).cast("B").cast("f")[:] = memoryview(dati.ravel())

    def _carica_stanza(self):
        self.stanza = m = self._leggi(self.cartella / f"{self.k['stanza']}.glb")
        self._materiali(m, "stanza")
        m.reparentTo(self.scena)
        self.nomi, self.nodi = [], []
        for nome in self.info.get("oggetti", {}):
            n = m.find(f"**/{nome}")
            if n.isEmpty():
                raise ErroreGrafica(f"nel modello {self.k['stanza']}.glb manca l'oggetto {nome!r}")
            self.nomi.append(nome)
            self.nodi.append(n)

    def _carica_persone(self):
        p3 = self.p3
        self.persone = {}
        if self.k["persone"]:
            from direct.actor.Actor import Actor
            dati = json.loads((self.cartella / "persone" / "persone.json").read_text(encoding="utf-8"))
        for nome in self.k["persone"]:
            a = Actor(self._leggi(self.cartella / "persone" / f"{nome}.glb"))
            animazioni = set(a.getAnimNames())
            if not {"cammina", "fermo"} <= animazioni:
                raise ErroreGrafica(f"{nome}.glb: servono le animazioni 'cammina' e 'fermo', ci sono {sorted(animazioni)}")
            self._materiali(a, "persona")
            a.setBlend(animBlend=True, frameBlend=True, blendType=p3.PartBundle.BTNormalizedLinear)
            a.reparentTo(self.scena)
            a.node().setBounds(p3.OmniBoundingVolume())
            a.node().setFinal(True)
            self.persone[nome] = (a, dati[nome], {q: a.getAnimControl(q) for q in ("cammina", "fermo")})
            self.nomi.append(nome)
            self.nodi.append(a)
        for i, n in enumerate(self.nodi, 1):
            n.setShaderInput("identita", p3.LVecBase4(i / 255, i / 255, i / 255, 1))

    def _telecamera(self, buf, modo, lente):
        c = self.p3.Camera(modo, lente)
        c.setTagStateKey("tipo")
        for tipo, stato in self.stati[modo].items():
            c.setTagState(tipo, stato)
        n = self.scena.attachNewNode(c)
        buf.makeDisplayRegion().setCamera(n)
        return n

    def _telecamere(self):
        p3 = self.p3

        def lente(allarga=1.0):
            q = p3.PerspectiveLens()
            q.setFilmSize(2 * self.mezzo[0] * allarga, 2 * self.mezzo[1] * allarga)
            q.setFocalLength(1)
            q.setNearFar(0.05, 60)
            return q
        self.cam = self._telecamera(self.buf_scena, "bello", lente())
        self.cam_piatta = self._telecamera(self.buf_piatto, "piatto", lente())
        self.cam_intera = self._telecamera(self.buf_intere, "piatto", lente(2.5))
        alto = p3.OrthographicLens()
        alto.setFilmSize(self.lato)
        alto.setNearFar(-5, 5)
        self.cam_ombra = self._telecamera(self.buf_ombra, "ombra", alto)
        self.cam_ombra.setHpr(0, -90, 0)
        # Nelle ombre entrano solo le persone, "schiacciate" sul pavimento.
        solo_persone = p3.BitMask32.bit(1)
        self.cam_ombra.node().setCameraMask(solo_persone)
        self.stanza.hide(solo_persone)
        self.da_solo = p3.BitMask32.bit(2)  # per riquadri(): si mostra uno per volta
        self.cam_intera.node().setCameraMask(self.da_solo)
        for n in [self.stanza, *self.nodi]:
            n.hide(self.da_solo)
        P = p3.RenderState.make(p3.DepthTestAttrib.make(p3.RenderAttrib.MNone), 1000)
        for a in (p3.ColorBlendAttrib.make(p3.ColorBlendAttrib.MAdd, p3.ColorBlendAttrib.OOne, p3.ColorBlendAttrib.OOne),
                  p3.CullFaceAttrib.make(p3.CullFaceAttrib.MCullNone), p3.TransparencyAttrib.make(p3.TransparencyAttrib.MNone)):
            P = P.addAttrib(a, 1000)
        self.cam_ombra.node().setInitialState(P)

    def _attiva(self, quali):
        for b in [*self.normali, *self.di_misura, self.buf_intere]:
            b.setActive(b in quali)

    def _guarda_luce(self, lente, posti):
        """Disegna solo la luce calcolata da Blender: [(rgb lineare, dove c'è qualcosa)] per ogni posto."""
        buf, t = self._tela("luce", 128, 128, -60, leggi=True)
        c = self._telecamera(buf, "luce", lente)
        self._attiva([])
        esito = []
        for posto in posti:
            c.setPosHpr(*posto)
            self.motore.renderFrame()
            g = np.frombuffer(t.getRamImage(), np.uint8).reshape(128, 128, 4)[..., [2, 1, 0, 3]]
            esito.append(((g[..., :3] / 255.0) ** 2.2, g[..., 3] > 0))
        self.motore.removeWindow(buf)
        c.removeNode()
        return esito

    def _luce_media(self):
        """La luce su pareti e mobili, guardando attorno dal centro: le persone ne ricevono altrettanta.
        Si misura, invece di fidarsi di `ambiente`, perché così persone e stanza vanno sempre d'accordo."""
        q = self.p3.PerspectiveLens()
        q.setFov(90, 90)
        q.setNearFar(0.05, 60)
        viste = self._guarda_luce(q, [(0, 0, 1.3, giro, 0, 0) for giro in (0, 90, 180, 270)])
        punti = np.concatenate([luce[pieno] for luce, pieno in viste])
        if not len(punti):
            return np.array(self.info["ambiente"], float)
        return np.median(punti, 0) * self.info["scala_luce"]  # mediana: TV e finestre non contano

    def _luce_a_terra(self):
        """Quanta luce arriva in ogni punto del pavimento: serve per illuminare le persone dove si trovano."""
        p3 = self.p3
        q = p3.OrthographicLens()
        q.setFilmSize(self.lato)
        q.setNearFar(0.0, 2)
        for a, *_ in self.persone.values():
            a.hide()
        [(luce, pieno)] = self._guarda_luce(q, [(0, 0, 0.12, 0, -90, 0)])  # sotto i mobili alti, sopra il pavimento
        pieno = pieno[..., None].astype(float)
        k = np.exp(-np.linspace(-2, 2, 25) ** 2 / 2)

        def sfoca(a):
            for asse in (0, 1):
                a = np.apply_along_axis(np.convolve, asse, a, k, "same")
            return a
        peso = sfoca(pieno)
        media = np.concatenate([sfoca(luce[..., i:i + 1] * pieno) for i in range(3)], 2) / np.maximum(peso, 1e-3)
        ovunque = (luce * pieno).sum((0, 1)) / max(pieno.sum(), 1)
        rapporto = np.where(peso > 0.5, media / np.maximum(ovunque, 1e-4), 1.0)
        rapporto = np.clip(1 + 0.6 * (rapporto - 1), 0.55, 1.7).astype(np.float32)
        r = p3.Texture("luce_terra")
        r.setup2dTexture(128, 128, p3.Texture.T_float, p3.Texture.F_rgb32)
        r.setRamImage(rapporto[..., ::-1].tobytes())
        self._ai_bordi(r)
        self.scena.setShaderInput("luce_terra", r)

    # --- un'immagine
    def disponi(self, r):
        p3 = self.p3
        x, y, z, direzione = r["camera"]
        posto = (x / 100, y / 100, z / 100)
        for c in (self.cam, self.cam_piatta, self.cam_intera):
            c.setPosHpr(*posto, -direzione, -self.k["inclinazione"], 0)
        self.scena.setShaderInput("occhio", p3.LVecBase3(*posto))
        presenti = {p[0]: p[1:] for p in r["persone"]}
        for i, (nome, (a, info, moti)) in enumerate(self.persone.items()):
            if nome not in presenti:
                a.hide()
                continue
            px, py, verso, veloce, fase = presenti[nome]
            a.show()
            a.setPosHpr(px / 100, py / 100, 0, -verso, 0, 0)
            quanto = min(1.0, max(0.0, (veloce - 6) / 18))  # tra 6 e 24 cm/s passa da ferma a camminare
            quanto = quanto * quanto * (3 - 2 * quanto)
            a.setControlEffect("cammina", quanto)
            a.setControlEffect("fermo", 1 - quanto)
            # Il passo segue la strada percorsa; da ferma invece conta il tempo, o sembrerebbe una statua.
            for moto, tempo in (("cammina", fase), ("fermo", r["t"] + 1.7 * i)):
                moti[moto].pose((tempo / info[f"durata_{moto}"] % 1.0) * (moti[moto].getNumFrames() - 1))
            if len(self.luci):  # l'ombra cade dalla parte opposta alla luce più forte, lì dov'è la persona
                d = self.luci - [px / 100, py / 100, 0.8]
                d = (d * (self.colori.mean(1) / (1 + (d ** 2).sum(1) / 6))[:, None]).sum(0)
                lungo = math.hypot(d[0], d[1])
                quota = max(d[2], 0.05 * lungo, 1e-6)
                corta = min(1.0, 0.7 * quota / max(lungo, 1e-6)) / quota
                a.setShaderInput("pendenza", p3.LVecBase2(-d[0] * corta, -d[1] * corta))

    def immagine(self, r):
        self.disponi(r)
        self.foglio_foto.setShaderInput("taratura", self.p3.LVecBase4(
            self.sfoca, self.k["rumore"], 0, r["numero"] % 6 + 6 * self.k["seme"]))
        self._attiva(self.normali)
        self.motore.renderFrame()
        return self.t_foto.getRamImage()

    def riquadri(self, r):
        self.disponi(r)
        self._attiva(self.di_misura)
        self.motore.renderFrame()
        foto = bytes(self.t_nomi.getRamImage())
        # Quanto sarebbe grande ciascuno, da solo e senza bordi: un disegno più largo per ognuno.
        self._attiva([self.buf_intere])
        scala = self.k["fuoco"] ** 2 * (5 * self.mezzo[0] / 640) * (5 * self.mezzo[1] / 480)
        intere = []
        for n in self.nodi:
            pixel = 0
            if not n.isHidden():
                n.showThrough(self.da_solo)
                self.motore.renderFrame()
                pixel = np.count_nonzero(np.frombuffer(self.t_intere.getRamImage(), np.uint8)[2::4])
                n.hide(self.da_solo)
            intere.append(int(pixel * scala))
        return foto, intere


def _figlio():
    """Il processo della grafica: una riga di richiesta, una di risposta."""
    import os
    risposte = os.fdopen(os.dup(1), "wb")   # le librerie possono scrivere su stdout: non deve confondersi
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)

    def rispondi(r):
        risposte.write(json.dumps(r).encode() + b"\n")
        risposte.flush()
    disegnatore = memoria = None
    for riga in iter(sys.stdin.buffer.readline, b""):  # finisce quando il programma principale chiude o muore
        r = json.loads(riga)
        try:
            if disegnatore is None:
                memoria = shared_memory.SharedMemory(name=r["memoria"])
                raggi = np.frombuffer(memoria.buf, np.float32, r["alto"] * r["largo"] * 2)
                disegnatore = Disegnatore(r, raggi.reshape(r["alto"], r["largo"], 2).copy())
                rispondi({"scheda": disegnatore.gsg.getDriverRenderer()})
            elif r["fai"] == "immagine":
                foto = memoryview(disegnatore.immagine(r)).cast("B")
                memoria.buf[:len(foto)] = foto
                rispondi({})
            else:
                foto, intere = disegnatore.riquadri(r)
                memoria.buf[:len(foto)] = foto
                rispondi({"nomi": disegnatore.nomi, "intere": intere})
        except Exception as e:
            import traceback
            rispondi({"errore": str(e) if isinstance(e, ErroreGrafica) else f"grafica 3D: {traceback.format_exc()[-1500:]}"})
            if disegnatore is None:
                break
    os._exit(0)  # niente pulizie: la scheda grafica libera tutto da sola


if __name__ == "__main__" and "figlio" in sys.argv:
    _figlio()

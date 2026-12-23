"""Modelo "do planeta ao cliente": Terra vista do espaço -> descida pelas nuvens -> drone sobre a cidade -> pino no
cliente -> trechos de vídeo reais com faixa de informação -> cartão final com a marca. Tudo vem do JSON do projeto.

  python3 compose2.py projects/<nome>.json                 vídeo completo (+ trilha e mp4 final em out/)
  python3 compose2.py projects/<nome>.json --stills 1 6 12 PNG de conferência em <projeto>/build/
  python3 compose2.py projects/<nome>.json --audio         só refaz trilha e mux (usa build/video.mp4)

Blocos do JSON usados aqui (caminhos relativos à pasta do JSON):
  globe, path               abertura (globe.py) e voo (flyover.py)
  brand   {accent, accent2, ink, gold, pin_label, logo}
  voice   {take, phrases: [[ini, fim, em], ...]}  cortes da tomada única e onde cada um entra no vídeo
  pin     {at}                                    tempo (no vídeo) em que o pino cai
  clips   [{src, from, t0, t1, zoom:[z0,z1], cx, cy, title, sub, flash}]   trechos reais, de t0 a t1 no vídeo
  texts   [{text, font, size, y, in, out, anim, color, pill, maxw, tracking}]  "in"/"out": número ou {"w": palavra, "n": ordem, "d": ajuste}
  end     {t0, bg (índice do clip que continua por trás), headline, pill, place}
  dur     duração total
"""
import json, math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mesas"))
import render as R                       # noqa: E402  type, sprites, easing, grade (tables-ad toolkit)
from flyover import Flyover              # noqa: E402
from globe import Globe                  # noqa: E402
import synth as S                        # noqa: E402

W, H, FPS = R.W, R.H, R.FPS
CFGP = os.path.abspath(sys.argv[1])
CFG = json.load(open(CFGP))
CDIR = os.path.dirname(CFGP)
PROJ = os.path.join(CDIR, CFG["name"])
BUILD = f"{PROJ}/build"; os.makedirs(BUILD, exist_ok=True)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
def P(p): return p if os.path.isabs(p) else os.path.normpath(os.path.join(CDIR, p))

BR = CFG["brand"]
ACC = tuple(BR.get("accent", (0, 140, 69))); ACC2 = tuple(BR.get("accent2", (206, 43, 55)))
INK = tuple(BR.get("ink", (16, 18, 17))); GOLD = tuple(BR.get("gold", (196, 164, 98)))
COLORS = {"white": R.WHITE, "accent": ACC, "accent2": ACC2, "gold": GOLD, "ink": INK}

G_T = CFG["globe"].get("T", 4.2); G_X = CFG["globe"].get("xfade", 0.35)
OFF = G_T - G_X                                   # flyover time 0 in the output
T_FLY, T_DIVE = CFG["path"]["t_fly"], CFG["path"]["t_dive"]
T_CUT = OFF + T_FLY + T_DIVE                       # dive ends, the real footage begins
DUR = CFG["dur"]; NF = int(round(DUR * FPS))

# ------------------------------------------------------------ narration
VO = CFG["voice"]
TAKE = P(VO["take"])
def take_words():
    cache = TAKE + ".words.json"
    if os.path.exists(cache): return json.load(open(cache))
    from faster_whisper import WhisperModel
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", TAKE, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32)
    m = WhisperModel("large-v3", device="cpu", compute_type="int8")
    segs, _ = m.transcribe(a, language="pt", beam_size=5, word_timestamps=True, initial_prompt=VO.get("prompt"))
    words = [[w.start, w.end, w.word.strip()] for s in segs for w in s.words]
    json.dump(words, open(cache, "w"), ensure_ascii=False); return words
WORDS = take_words()

def out_words():
    """[(out_start, out_end, word)] after the phrase cuts."""
    res = []
    for a, b, at in VO["phrases"]:
        for s, e, w in WORDS:
            m = (s + e) / 2
            if a <= m < b: res.append((at + s - a, at + e - a, w))
    return res
OW = out_words()

def wt(word, n=0, d=0.0):
    k = 0
    for s, e, w in OW:
        if w.lower().strip(".,!?…") == word.lower():
            if k == n: return s + d
            k += 1
    raise KeyError(word)

def tval(v):
    if isinstance(v, (int, float)): return float(v)
    return wt(v["w"], v.get("n", 0), v.get("d", 0.0))

# ------------------------------------------------------------ text elements
def build_texts():
    els = []
    for x in CFG.get("texts", []):
        col = COLORS.get(x.get("color", "white"), R.WHITE)
        if x.get("pill"):
            fill = COLORS.get(x.get("fill", "accent"), ACC)
            spr = R.pill(x["text"], x.get("size", 90), fill=fill, color=col if x.get("color") else R.WHITE,
                         font=x.get("font", "black"), tracking=x.get("tracking", 0))
        else:
            spr = R.sprite_text(x["text"], x.get("font", "black"), x.get("size", 100), col, tracking=x.get("tracking", 0),
                                maxw=x.get("maxw", 980), shadow=x.get("shadow", 0.6))
        els.append(R.El(spr, x.get("x", W / 2), x["y"], tval(x["in"]), tval(x["out"]), x.get("anim", "pop"),
                        x.get("dur_in", 0.22), dur_out=x.get("dur_out", 0.12)))
    cr = R.sprite_text(CFG.get("credit", "Imagens: NASA Blue Marble • Copernicus Sentinel-2 (2026) • Relevo: Copernicus DEM"),
                       "med", 22, (235, 235, 235), shadow=0.8)
    els.append(R.El(cr, 40 + cr.shape[1] / 2, 1500, -1.0, T_CUT - 0.1, "fade", 0.01, dur_out=0.2))
    return els

# ------------------------------------------------------------ pin
def make_pin(r=60, label="VV"):
    k = 4; Rr = r * k; pad = 26 * k
    tip_y = Rr * 2.75
    cw, ch = int(2 * Rr + 2 * pad), int(tip_y + Rr + 2 * pad)
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx, cy = cw / 2, pad + Rr
    ty = cy + tip_y - Rr * 0.05
    def drop(grow, fill):
        Rg = Rr + grow; D = ty + grow * 1.3 - cy
        a = math.acos(min(0.999, Rg / D))
        pl = (cx - Rg * math.sin(a), cy + Rg * math.cos(a)); pr = (cx + Rg * math.sin(a), cy + Rg * math.cos(a))
        d.polygon([pl, pr, (cx, ty + grow * 1.3)], fill=fill)
        d.ellipse([cx - Rg, cy - Rg, cx + Rg, cy + Rg], fill=fill)
    drop(6 * k, (255, 255, 255, 255))
    drop(0, INK + (255,))
    ri = Rr * 0.74
    d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=ACC + (255,))
    # a thin Italian-flag ring
    for i, c in enumerate((ACC, (255, 255, 255), ACC2)):
        d.arc([cx - ri, cy - ri, cx + ri, cy + ri], 200 + 47 * i, 247 + 47 * i, fill=c + (255,), width=int(Rr * 0.07))
    f = ImageFont.truetype(R.FONTS["black"], int(Rr * 0.56))
    d.text((cx, cy + Rr * 0.02), label, font=f, fill=(255, 255, 255, 255), anchor="mm")
    a = np.asarray(im).astype(np.float32) / 255
    a = cv2.resize(a, (cw // k, ch // k), interpolation=cv2.INTER_AREA)
    al = a[..., 3:]
    pm = np.concatenate([a[..., :3] * al, al], axis=2)
    sh = cv2.GaussianBlur(al[..., 0], (0, 0), 6); sh = np.roll(sh, 6, axis=0)[..., None] * 0.5
    pm = np.concatenate([pm[..., :3], pm[..., 3:] + sh * (1 - pm[..., 3:])], axis=2)
    return pm.astype(np.float32), ((ty + 6 * k * 1.3) / k, cw / 2 / k)

PIN = None
T_PIN = CFG.get("pin", {}).get("at", OFF + 2.2)
def draw_pin(canvas, fly, tf, t):
    global PIN
    if t < T_PIN: return None
    if PIN is None: PIN = make_pin(label=BR.get("pin_label", "VV"))
    spr, (tip_y, tip_x) = PIN
    tx, ty = fly.target_xy
    tz = float(fly.height(np.array([tx]), np.array([ty]))[0])
    xy, _ = fly.project([[tx, ty, tz]], tf)
    px, py = float(xy[0, 0]), float(xy[0, 1])
    eye = fly.camera(tf)[0]
    dist = float(np.linalg.norm(eye - np.array([tx, ty, tz])))
    elev = math.asin(max(0.05, min(1.0, (eye[2] - tz) / dist)))
    grow = min(4.5, max(1.0, (CFG["path"]["d1"] / dist) ** 0.7))
    p = (t - T_PIN) / 0.5
    drop = (1 - R.ease_out_back(p, 2.0)) * 300
    alpha = R.smooth(p * 3)
    layer = np.zeros((H, W), np.uint8)
    for k in range(6):
        t0 = T_PIN + 0.35 + 0.75 * k
        u = (t - t0) / 1.05
        if 0 <= u < 1:
            rx = (18 + 170 * R.ease_out_cubic(u)) * grow
            cv2.ellipse(layer, (int(px * 4), int(py * 4)), (int(rx * 4), int(rx * math.sin(elev) * 4)), 0, 0, 360,
                        int(255 * (1 - u) ** 1.5), 28, cv2.LINE_AA, shift=2)
    if layer.any():
        ra = layer.astype(np.float32)[..., None] / 255 * 0.85 * alpha
        canvas[:] = canvas * (1 - ra) + np.array((255, 255, 255), np.float32) / 255 * ra
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(px), int(py)), (int(26 * grow), int(26 * grow * math.sin(elev))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 6 * grow)[..., None] * 0.45 * alpha
    canvas[:] = canvas * (1 - sh)
    sc = grow * (1 + 0.25 * max(0.0, 1 - p))
    sh_, sw_ = spr.shape[:2]
    R.blit(canvas, spr, px + (sw_ / 2 - tip_x) * sc, py - drop + (sh_ / 2 - tip_y) * sc, sc, alpha)
    return px, py

def zoom_blur(img, cx, cy, amount, n=9):
    if amount <= 0.002: return img
    acc = np.zeros_like(img)
    for k in range(n):
        s = 1 + amount * k / (n - 1)
        M = np.array([[s, 0, cx - s * cx], [0, s, cy - s * cy]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n

# ------------------------------------------------------------ real footage
CLIPS = CFG.get("clips", [])
SRC_CACHE = {}
def clip_frames(c):
    key = (c["src"], c["from"], round(c["t1"] - c["t0"] + 0.6, 2))
    if key in SRC_CACHE: return SRC_CACHE[key]
    dur = c["t1"] - c["t0"] + 0.6
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(c["from"]), "-i", P(c["src"]), "-t", f"{dur:.3f}",
                          "-vf", "scale=720:1280,fps=30", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 1280, 720, 3)
    SRC_CACHE.clear(); SRC_CACHE[key] = fr
    return fr

def clip_view(c, t):
    fr = clip_frames(c)
    u = (t - c["t0"]) / max(c["t1"] - c["t0"], 1e-3)
    i = min(int((t - c["t0"]) * FPS * c.get("speed", 1.0)), len(fr) - 1)
    img = fr[i].astype(np.float32) / 255
    z0, z1 = c.get("zoom", (1.02, 1.10))
    z = (z0 + (z1 - z0) * R.ease_in_out(u)) * 1.5
    # punch-in on the cut
    z *= 1 + 0.05 * max(0.0, 1 - (t - c["t0"]) / 0.22) ** 2
    cx, cy = c.get("cx", 360), c.get("cy", 560)
    M = np.array([[z, 0, W / 2 - z * cx], [0, z, H * c.get("fy", 0.36) - z * cy]], np.float32)
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return R.grade(out)

PANEL_Y = CFG.get("panel_y", 1262)
def make_panel():
    yy = np.arange(H, dtype=np.float32)[:, None]
    a = np.clip((yy - (PANEL_Y - 70)) / 70, 0, 1) ** 1.6 * 0.97
    col = np.array(INK, np.float32) / 255
    grad = 1 - 0.10 * np.clip((yy - PANEL_Y) / (H - PANEL_Y), 0, 1)
    rgb = np.ones((H, W, 3), np.float32) * col * grad[..., None]
    pm = np.concatenate([rgb * a[..., None] * np.ones((1, W, 1)), a[..., None] * np.ones((1, W, 1))], 2).astype(np.float32)
    # tricolour hairline at the panel's top edge
    third = W // 3
    for i, c in enumerate((ACC, (245, 245, 245), ACC2)):
        pm[PANEL_Y:PANEL_Y + 7, i * third:(i + 1) * third if i < 2 else W, :3] = np.array(c, np.float32) / 255
        pm[PANEL_Y:PANEL_Y + 7, i * third:(i + 1) * third if i < 2 else W, 3] = 1
    return pm
PANEL = None

def panel_els():
    els = []
    for c in CLIPS:
        if c.get("title"):
            spr = R.sprite_text(c["title"], "black", c.get("tsize", 96), R.WHITE, maxw=960, shadow=0)
            els.append(R.El(spr, W / 2, PANEL_Y + 150, c["t0"] + 0.02, c.get("title_t1", c["t1"]), "rise", 0.2, dur_out=0.06))
        if c.get("sub"):
            spr = R.sprite_text(c["sub"], "bold", 40, GOLD, tracking=10, maxw=960, shadow=0)
            els.append(R.El(spr, W / 2, PANEL_Y + 262, c["t0"] + 0.08, c.get("title_t1", c["t1"]), "rise", 0.22, dur_out=0.06))
        if c.get("tag"):
            spr = R.pill(c["tag"], 30, fill=(255, 255, 255), color=INK, font="bold", tracking=4)
            els.append(R.El(spr, W - 40 - spr.shape[1] / 2, PANEL_Y - 50, c["t0"] + 0.05, c["t1"], "fade", 0.12, dur_out=0.05))
    note = CFG.get("footage_note")
    if note and CLIPS:
        spr = R.sprite_text(note, "med", 24, (190, 190, 190), tracking=3, shadow=0)
        els.append(R.El(spr, W / 2, PANEL_Y + 352, CLIPS[0]["t0"], CFG["end"]["t0"], "fade", 0.2, dur_out=0.1))
    return els

# ------------------------------------------------------------ end card
END = CFG["end"]
def make_card():
    logo = np.asarray(Image.open(P(BR["logo"])).convert("RGB")).astype(np.float32) / 255
    cw = 860; s = (cw - 120) / logo.shape[1]
    lw, lh = int(logo.shape[1] * s), int(logo.shape[0] * s)
    logo = cv2.resize(logo, (lw, lh), interpolation=cv2.INTER_AREA)
    ch = lh + 120
    k = 2
    m = Image.new("L", (cw * k, ch * k), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, cw * k - 1, ch * k - 1], radius=36 * k, fill=255)
    al = cv2.resize(np.asarray(m).astype(np.float32) / 255, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
    rgb = np.ones((ch, cw, 3), np.float32)
    rgb[60:60 + lh, 60:60 + lw] = logo
    pm = np.concatenate([rgb * al, al], 2)
    pad = 40; big = np.zeros((ch + 2 * pad, cw + 2 * pad, 4), np.float32)
    sh = cv2.GaussianBlur(np.pad(al[..., 0], pad), (0, 0), 16)[..., None] * 0.55
    big[..., 3:] = sh; big[pad:pad + ch, pad:pad + cw] = pm + big[pad:pad + ch, pad:pad + cw] * (1 - al)
    return big
CARD = None

def end_els():
    t0 = END["t0"]; els = []
    def at(k, d): return tval(END[k]) if k in END else t0 + d
    if END.get("pill"):
        els.append(R.El(R.pill(END["pill"], END.get("pill_size", 56), fill=ACC, color=R.WHITE, padx=34), W / 2,
                        END.get("pill_y", 1330), at("pill_in", 0.30), DUR + 1, "pop", 0.24))
    if END.get("headline"):
        els.append(R.El(R.sprite_text(END["headline"], "black", END.get("headline_size", 100), R.WHITE, maxw=980), W / 2,
                        END.get("headline_y", 1460), at("headline_in", 0.42), DUR + 1, "pop", 0.24))
    if END.get("place"):
        els.append(R.El(R.sprite_text(END["place"], "bold", 34, GOLD, tracking=8, maxw=980), W / 2,
                        END.get("place_y", 1565), at("place_in", 0.55), DUR + 1, "rise", 0.24))
    return els

# ------------------------------------------------------------ frames
def grain(canvas, t):
    rng = np.random.RandomState(int(t * FPS) + 101)
    g = cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return R.clamp01(canvas + g * 0.008)

ELS = None
def overlay(canvas, t):
    for el in ELS: el.draw(canvas, t)
    return canvas

def flight_frame(fly, glob, t):
    if t < OFF:
        img = glob.frame(t)
        # motion blur of the descent: a radial blur sized by how much the view scales during the shutter
        h1 = np.linalg.norm(glob.camera(t)["eye"]) - glob.Rg
        h0 = np.linalg.norm(glob.camera(max(t - 0.6 / FPS, 0))["eye"]) - glob.Rg
        img = zoom_blur(img, W / 2, H / 2, float(np.clip((h0 / max(h1, 1) - 1) * 0.7, 0, 0.09)))
    else:
        tf = t - OFF
        img = fly.frame(tf, shutter=(0.5 if tf < T_FLY else 0.9) / FPS, subs=2 if tf < T_FLY else 5)
        if t < G_T:
            u = R.smooth((t - OFF) / G_X)
            img = glob.frame(t) * (1 - u) + img * u
    img = R.grade(img)
    canvas = np.ascontiguousarray(img * R.VIGN * (1 - 0.58 * R.TOP_G) * 0.98, dtype=np.float32)
    if t >= OFF:
        tf = t - OFF
        pin = draw_pin(canvas, fly, tf, t)
        if tf >= T_FLY and pin:
            canvas = zoom_blur(canvas, pin[0], pin[1], 0.22 * ((tf - T_FLY) / T_DIVE) ** 2.0)
    canvas = overlay(canvas, t)
    w0 = T_CUT - 0.2
    if t > w0: canvas = canvas + ((t - w0) / 0.2) ** 2 * 0.9 * (1 - canvas)
    return grain(canvas, t)

def footage_frame(t):
    global PANEL, CARD
    c = next((c for c in CLIPS if c["t0"] <= t < c["t1"] + 1e-9), CLIPS[-1])
    img = clip_view(c, t)
    canvas = np.ascontiguousarray(img * R.VIGN * (1 - 0.40 * R.TOP_G), dtype=np.float32)
    if t >= END["t0"]:
        u = R.smooth((t - END["t0"]) / 0.35)
        bl = cv2.GaussianBlur(canvas, (0, 0), 18)
        canvas = canvas * (1 - u) + bl * 0.55 * u
    if PANEL is None: PANEL = make_panel()
    pa = 1 - R.smooth((t - END["t0"]) / 0.3) if t >= END["t0"] else 1.0
    canvas[:] = canvas * (1 - PANEL[..., 3:] * pa) + PANEL[..., :3] * pa
    if t >= END["t0"]:
        if CARD is None: CARD = make_card()
        p = (t - END["t0"]) / 0.45
        R.blit(canvas, CARD, W / 2, END.get("card_y", 760) + (1 - R.ease_out_cubic(p)) * 120, 0.92 + 0.08 * R.ease_out_back(p, 1.6), R.smooth(p * 2))
    d = t - c["t0"]
    if c.get("flash") and 0 <= d < 0.35: canvas = canvas + c["flash"] * math.exp(-d / 0.08) * (1 - canvas)
    canvas = overlay(canvas, t)
    return grain(canvas, t)

def frame(fly, glob, i):
    global ELS
    if ELS is None: ELS = build_texts() + panel_els() + end_els()
    t = i / FPS
    return flight_frame(fly, glob, t) if t < T_CUT else footage_frame(t)

# ------------------------------------------------------------ soundtrack
SR = S.SR
VCHAIN = ("highpass=f=70,equalizer=f=120:t=q:w=1:g=2.5,equalizer=f=350:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.2:g=3,"
          "equalizer=f=8000:t=q:w=1:g=1.5,acompressor=threshold=-22dB:ratio=4:attack=5:release=100:makeup=3")

def make_audio():
    N = int(round(DUR * SR)); t = np.arange(N) / SR
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", TAKE, "-af", VCHAIN, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(dec, np.float32).astype(np.float64)
    x = np.tanh(1.6 * x / (np.max(np.abs(x)) + 1e-9)) / np.tanh(1.6)
    voice = np.zeros(N)
    for a, b, at in VO["phrases"]:
        seg = x[int(a * SR):int(b * SR)].copy()
        f = int(0.012 * SR); seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
        S.place(voice, seg, at)
    voice += 0.04 * S.ss.fftconvolve(voice, S.reverb_ir(0.5, 0.7, 0.006)[0])[:N]

    pad, fx, air, drums, kicks, bass, plk = (np.zeros(N) for _ in range(7))
    kick_times = []
    # space + descent: wide D-major pad, a shimmer, air rising, the cloud whoosh, the pin blip, whoosh into the dive
    for m in (50, 57, 62, 66, 69): S.place(pad, S.pad_note(m, T_CUT + 0.3, att=0.8, rel=0.5), 0.0, 0.8 if m < 60 else 0.42)
    S.place(fx, S.impact(0.7, 2.6), 0.0)
    S.place(air, S.wind(T_CUT + 0.2, 1.0), 0.0)
    S.place(fx, S.whoosh(1.6, 1.6), OFF - 1.3)
    S.place(fx, S.riser(1.2, 0.5), OFF - 1.2)
    for k in range(int((T_FLY - 0.5) / 0.5) + 1):
        bt = OFF + 0.5 + k * 0.5
        S.place(kicks, S.kick(0.35 + 0.5 * k / ((T_FLY - 0.5) / 0.5)), bt); kick_times.append(bt)
        if bt >= OFF + 2.0: S.place(drums, S.hat(False, 0.12), bt + 0.25)
    S.place(fx, S.pop(0.5), T_PIN + 0.05)
    S.place(fx, S.riser(T_FLY - 2.0, 0.65), OFF + 2.0)
    S.place(fx, S.whoosh(T_DIVE + 0.15, 2.4), OFF + T_FLY - 0.15)
    S.place(fx, S.impact(1.1, 2.0), T_CUT)
    # footage: 120 BPM groove, D - Bm - G - A, then the end chord
    CH = {"D": (38, [62, 66, 69, 74]), "Bm": (35, [62, 66, 71, 74]), "G": (43, [62, 67, 71, 74]), "A": (45, [61, 64, 69, 73])}
    prog = ["D", "Bm", "G", "A"]
    T_END = END["t0"]
    b0 = T_CUT; bi = 0
    while b0 < T_END - 0.01:
        b1 = min(b0 + 2.0, T_END)
        root, tones = CH[prog[bi % 4]]
        for m in tones: S.place(pad, S.pad_note(m, b1 - b0 + 0.5, att=0.12, rel=0.4), b0, 0.9)
        for k in range(int(round((b1 - b0) / 0.5))):
            bt = b0 + k * 0.5
            S.place(kicks, S.kick(1.0), bt); kick_times.append(bt)
            if k % 2 == 1: S.place(drums, S.clap(0.55), bt)
            S.place(drums, S.hat(False, 0.20), bt + 0.25); S.place(drums, S.hat(False, 0.10), bt + 0.375)
            S.place(bass, S.bass_note(root, 0.23, 0.9), bt + 0.25)
            pat = [0, 2, 1, 3, 2, 1, 3, 2]
            for s_ in range(4):
                S.place(plk, S.pluck(tones[pat[(k * 4 + s_) % 8] % 4] + 12, 0.4, 0.9 if s_ == 0 else 0.6), bt + s_ * 0.125)
        b0 = b1; bi += 1
    S.place(fx, S.riser(1.0, 0.42), T_END - 1.0)
    S.place(fx, S.impact(0.9, 2.4), T_END)
    for m in (50, 57, 62, 66, 69, 74): S.place(pad, S.pad_note(m, DUR - T_END + 0.2, att=0.05, rel=1.0), T_END, 0.8)
    S.place(kicks, S.kick(1.0), T_END)
    for c in CLIPS[1:]:
        if c.get("flash"): S.place(fx, S.impact(0.25 + 0.3 * c["flash"]), c["t0"])

    plk = S.ss.sosfilt(S.sos("lowpass", 4200), plk)
    pad = S.ss.sosfilt(S.sos("lowpass", 2600), pad)
    bass = S.ss.sosfilt(S.sos("lowpass", 420), bass)
    pump = np.ones(N)
    for kt in kick_times:
        i = int(kt * SR); n = int(0.22 * SR); j = min(N, i + n)
        pump[i:j] = np.minimum(pump[i:j], 0.45 + 0.55 * (np.arange(j - i) / n) ** 0.7)
    dly = int(0.375 * SR); plk_d = plk.copy(); plk_d[dly:] += 0.32 * plk[:-dly]; plk_d[2 * dly:] += 0.12 * plk[:-2 * dly]
    dry = kicks * 0.95 + drums * 0.55 + bass * 0.55 * pump + air * 0.28
    send = plk_d * 0.38 * pump + pad * 0.30 * pump + fx * 0.5
    irL, irR = S.reverb_ir()
    wetL = S.ss.fftconvolve(send, irL)[:N]; wetR = S.ss.fftconvolve(send, irR)[:N]
    L = dry + plk_d * 0.38 * pump + pad * 0.30 * pump + fx * 0.6 + 0.35 * wetL
    Rr = dry + np.roll(plk_d, int(0.007 * SR)) * 0.38 * pump + pad * 0.30 * pump + fx * 0.6 + 0.35 * wetR
    music = np.stack([L, Rr], 1)
    music *= np.minimum(1, t / 0.01)[:, None] * np.clip((DUR - t) / 0.6, 0, 1)[:, None]
    seg = slice(int(T_CUT * SR), int(T_END * SR))
    speech = np.abs(voice) > 0.02
    vrms = np.sqrt(np.mean(voice[speech] ** 2)); mrms = np.sqrt(np.mean(music[seg] ** 2))
    music *= (vrms / mrms) * 10 ** (-12 / 20)
    lift = 1 + (10 ** (6 / 20) - 1) * np.clip((T_CUT - 0.02 - t) / 0.05, 0, 1)
    music *= lift[:, None]
    env = S.ss.sosfiltfilt(S.sos("lowpass", 4, 1), np.abs(voice))
    duck = 1 - 0.38 * np.clip(env / (np.percentile(env[speech], 60) + 1e-9), 0, 1)
    mix = np.stack([voice, voice], 1) + music * duck[:, None]
    mix /= np.max(np.abs(mix)) / 0.89
    from scipy.io import wavfile
    wavfile.write(f"{BUILD}/mix.wav", SR, mix.astype(np.float32))
    print(f"mix {len(mix) / SR:.3f}s")

def mux():
    meas = subprocess.run(["ffmpeg", "-hide_banner", "-i", f"{BUILD}/mix.wav", "-af",
                           "loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    j = json.loads(meas[meas.rindex("{"):meas.rindex("}") + 1])
    ln = (f"loudnorm=I=-14:TP=-1.5:LRA=9:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
          f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    out = f"{OUT}/{CFG['name']}_9x16.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{BUILD}/video.mp4", "-i", f"{BUILD}/mix.wav", "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-af", ln + ",aresample=48000", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", "-movflags", "+faststart", out], check=True)
    print("wrote", out)

def main():
    if "--audio" in sys.argv:
        make_audio(); mux(); return
    fly = Flyover(CFGP)
    glob = Globe(fly, CFG.get("globe"))
    if "--stills" in sys.argv:
        for ts in sys.argv[sys.argv.index("--stills") + 1:]:
            i = int(round(float(ts) * FPS))
            Image.fromarray(R.to8(frame(fly, glob, i))).save(f"{BUILD}/still_{float(ts):05.2f}.png"); print("still", ts, flush=True)
        return
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-tune", "film", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", f"{BUILD}/video.mp4"], stdin=subprocess.PIPE)
    for i in range(NF):
        ff.stdin.write(R.to8(frame(fly, glob, i)).tobytes())
        if i % 30 == 0: print(f"frame {i}/{NF}", flush=True)
    ff.stdin.close(); ff.wait()
    make_audio(); mux()

if __name__ == "__main__":
    main()

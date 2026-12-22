"""Fly-in ad: drone flight over the real city -> pin on the store -> dive -> store shots
-> the tables ad (v3) from its 25% drop to the end.

  python3 compose.py projects/<name>.json                 full render + soundtrack + final mp4
  python3 compose.py projects/<name>.json --stills 0 3 5.3  PNG stills to the project's build/
  python3 compose.py projects/<name>.json --audio            soundtrack + mux only (reuses build/video.mp4)

The store section and the tail reuse mesas/render.py (shots, tag removal, type, caution
tapes, grade); the tail is rendered by it frame for frame, so it matches the v3 ad exactly.
"""
import json, math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CFGP = sys.argv[1]
CFG = json.load(open(CFGP))
# narration map of the tables ad used for the tail (lets the tail carry the same voice as the intro)
os.environ.setdefault("MESAS_VO", CFG.get("tail_vo", "vo_chunks.json"))
sys.path.insert(0, os.path.join(HERE, "..", "mesas"))
import render as R                       # noqa: E402  the tables-ad renderer
from flyover import Flyover              # noqa: E402
import synth as S                        # noqa: E402

W, H, FPS = R.W, R.H, R.FPS
PROJ = os.path.join(os.path.dirname(os.path.abspath(CFGP)), CFG["name"])
BUILD = f"{PROJ}/build"; os.makedirs(BUILD, exist_ok=True)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

T_FLY, T_DIVE = CFG["path"]["t_fly"], CFG["path"]["t_dive"]
T_CUT = T_FLY + T_DIVE           # dive ends, the store begins
T_S2 = CFG.get("t_s2", 7.0)       # store cuts
T_S3 = T_S2 + 1.3
T_PIN = 2.80                     # the store pin drops in (after the city headline)
INTRO = CFG.get("intro", 9.6)     # join with the tables ad at its 25% drop
T_BRK = INTRO - 0.6              # E-chord break with ticks before the join
TAIL_F0 = 377                    # first frame of the 25% shot in the tables ad (12.567 s)
NF_INTRO = int(round(INTRO * FPS))
NF = NF_INTRO + (R.NF - TAIL_F0)

# ------------------------------------------------------------ narration timing
LINES = json.load(open(f"{PROJ}/{CFG.get('lines', 'vo/lines.json')}"))
VO = CFG["vo"]                   # [{"file": "vo/l1.mp3", "at": speech onset in the output}]

def wt(i, word, nth=0):
    """Output time of a word of narration line i."""
    v = VO[i]; L = LINES[os.path.basename(v["file"])]
    k = 0
    for s, e, w in L["words"]:
        if w.lower().strip(".,!?") == word.lower():
            if k == nth: return v["at"] + max(s, L["onset"]) - L["onset"]
            k += 1
    raise KeyError(word)

# ------------------------------------------------------------ store shots
STORE = [
    dict(t0=T_CUT, t1=T_S2, kind="video", src=("b", 12.70, 14.11), z=(1.0, 1.15), c0=(360, 700), c1=(360, 685), tags=R.TAGS_B6),
    dict(t0=T_S2, t1=T_S3, kind="video", src=("a", 2.25, 3.75), z=(1.05, 1.11), c0=(360, 660), c1=(360, 660), tags=R.TAGS_A2),
    dict(t0=T_S3, t1=INTRO, kind="video", src=("a", 5.10, 6.40), z=(1.11, 1.17), c0=(328, 660), c1=(318, 660)),
]

# ------------------------------------------------------------ text
def build_elements():
    T, E, El, st = wt, [], R.El, R.sprite_text
    # flight: on screen from frame 0
    E.append(El(st("VOCÊ DE", "bold", 64, tracking=12), W / 2, 395, 0.0, 2.78, "slam0", 0.3))
    E.append(El(st("CATANDUVA", "black", 178, maxw=850), W / 2, 545, 0.0, 2.78, "slam0", 0.3))
    E.append(El(st("E REGIÃO", "black", 96, R.YEL, tracking=6), W / 2, 700, T(0, "região"), 2.78, "pop", 0.22))
    E.append(El(st("JÁ TÁ", "black", 170), W / 2, 470, T(1, "já"), 4.55, "pop", 0.2))
    E.append(El(st("SABENDO?", "black", 170, R.YEL, maxw=1000), W / 2, 655, T(1, "sabendo"), 4.55, "pop", 0.2))
    # store
    E.append(El(st("É A ÚLTIMA", "black", 150), W / 2, 500, max(VO[2]["at"], T_CUT + 0.03), T_S2 - 0.04, "slam", 0.18, dur_out=0.08))
    E.append(El(st("SEMANA!", "black", 240, R.YEL, maxw=1000), W / 2, 715, T(2, "semana"), T_S2 - 0.04, "slam", 0.18, dur_out=0.08))
    o = INTRO - 0.12
    E.append(El(st("ÚLTIMA", "black", 200), W / 2, 500, max(T(3, "última"), T_S2 + 0.03), o, "slam", 0.18))
    E.append(El(R.pill("CHAMADA", 130), W / 2, 712, T(3, "chamada"), o, "pop", 0.22))
    E.append(El(st("PROS MÓVEIS DA", "bold", 60, tracking=8), W / 2, 872, T(3, "móveis"), o, "rise", 0.22))
    E.append(El(st(CFG.get("store_name", CFG["store"]), "black", 112, R.YEL, maxw=920), W / 2, 975, T(3, "md"), o, "pop", 0.2))
    # data credit required by the Copernicus licence, small, bottom-left, while the map is on screen
    cr = st(CFG.get("credit", "Imagem: Copernicus Sentinel-2 (2026) • Relevo: Copernicus DEM"), "med", 22,
            (235, 235, 235), shadow=0.8)
    E.append(El(cr, 40 + cr.shape[1] / 2, 1500, -1.0, T_FLY + 0.3, "fade", 0.01, dur_out=0.2))
    return E

# ------------------------------------------------------------ store pin
def make_pin(r=60, label="MD"):
    """Map pin sprite (premultiplied RGBA) and the pixel of its tip."""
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
    drop(0, R.BLK + (255,))
    ri = Rr * 0.74
    d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=R.YEL + (255,))
    f = ImageFont.truetype(R.FONTS["black"], int(Rr * 0.62))
    d.text((cx, cy + Rr * 0.02), label, font=f, fill=R.BLK + (255,), anchor="mm")
    a = np.asarray(im).astype(np.float32) / 255
    a = cv2.resize(a, (cw // k, ch // k), interpolation=cv2.INTER_AREA)
    al = a[..., 3:]
    pm = np.concatenate([a[..., :3] * al, al], axis=2)
    sh = cv2.GaussianBlur(al[..., 0], (0, 0), 6); sh = np.roll(sh, 6, axis=0)[..., None] * 0.5
    pm = np.concatenate([pm[..., :3], pm[..., 3:] + sh * (1 - pm[..., 3:])], axis=2)
    return pm.astype(np.float32), ((ty + 6 * k * 1.3) / k, cw / 2 / k)

PIN = None

def draw_pin(canvas, fly, t):
    global PIN
    if t < T_PIN: return
    if PIN is None: PIN = make_pin()
    spr, (tip_y, tip_x) = PIN
    tx, ty = fly.target_xy
    tz = float(fly.height(np.array([tx]), np.array([ty]))[0])
    xy, _ = fly.project([[tx, ty, tz]], t)
    px, py = float(xy[0, 0]), float(xy[0, 1])
    eye = fly.camera(t)[0]
    dist = float(np.linalg.norm(eye - np.array([tx, ty, tz])))
    elev = math.asin(max(0.05, min(1.0, (eye[2] - tz) / dist)))
    grow = min(4.5, max(1.0, (CFG["path"]["d1"] / dist) ** 0.7))
    p = (t - T_PIN) / 0.5
    drop = (1 - R.ease_out_back(p, 2.0)) * 300
    alpha = R.smooth(p * 3)
    # pulse rings on the ground around the tip
    layer = np.zeros((H, W), np.uint8)
    for k in range(6):
        t0 = T_PIN + 0.35 + 0.75 * k
        u = (t - t0) / 1.05
        if 0 <= u < 1:
            rx = (18 + 170 * R.ease_out_cubic(u)) * grow
            a8 = int(255 * (1 - u) ** 1.5)
            cv2.ellipse(layer, (int(px * 4), int(py * 4)), (int(rx * 4), int(rx * math.sin(elev) * 4)), 0, 0, 360,
                        a8, int(7 * 4), cv2.LINE_AA, shift=2)
    if layer.any():
        ra = layer.astype(np.float32)[..., None] / 255 * 0.85 * alpha
        canvas[:] = canvas * (1 - ra) + np.array(R.YEL, np.float32) / 255 * ra
    # contact shadow, then the pin standing on the target
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(px), int(py)), (int(26 * grow), int(26 * grow * math.sin(elev))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 6 * grow)[..., None] * 0.45 * alpha
    canvas[:] = canvas * (1 - sh)
    sc = grow * (1 + 0.25 * max(0.0, 1 - p))
    sh_, sw_ = spr.shape[:2]
    cx = px + (sw_ / 2 - tip_x) * sc
    cy = py - drop + (sh_ / 2 - tip_y) * sc
    R.blit(canvas, spr, cx, cy, sc, alpha)
    return px, py

def zoom_blur(img, cx, cy, amount, n=9):
    if amount <= 0.002: return img
    acc = np.zeros_like(img)
    for k in range(n):
        s = 1 + amount * k / (n - 1)
        M = np.array([[s, 0, cx - s * cx], [0, s, cy - s * cy]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n

# ------------------------------------------------------------ tapes (continuous with the tail)
TEX = None
def tape_offset_b(t): return -(t - INTRO + TAIL_F0 / FPS) * 150 + 700
def tape_offset_a(t): return (t - INTRO + TAIL_F0 / FPS) * 150 + 300

def draw_tapes(canvas, t):
    global TEX
    if t < T_CUT: return
    if TEX is None: TEX = R.tape_texture("ÚLTIMA CHAMADA   ■   ATÉ 25% OFF   ■   18X SEM JUROS   ■   ")
    tex, P = TEX
    T_SPLIT, T_DONE = T_S2 - 0.22, T_S2 + 0.18
    intro = 1 - R.ease_out_cubic((t - T_CUT) / 0.16)
    u = R.ease_in_out_cubic((t - T_SPLIT) / (T_DONE - T_SPLIT)) if t > T_SPLIT else 0.0
    if t < T_DONE:
        d = 1900 * u; ang = math.radians(14.0)
        cx, cy = 540 + d * math.cos(ang), 1010 + d * math.sin(ang)
        R.blit(canvas, R.tape_window(tex, P, tape_offset_a(t)), cx - 90 * intro, cy, 1.0 + 0.06 * intro, 1.0, 14.0)
    ang = R.lerp(-14.0, -3.0, u)
    R.blit(canvas, R.tape_window(tex, P, tape_offset_b(t)), 540 + 90 * intro, R.lerp(1010, 250, u), 1.0 + 0.06 * intro, 1.0, ang)

# ------------------------------------------------------------ frames
HITS = {T_CUT: 0.85, T_S2: 0.30, T_S3: 0.15}
SHAKES = (T_CUT, T_S2)
def hit_fx(t):
    flash, shake = 0.0, (0.0, 0.0)
    for th, s in HITS.items():
        d = t - th
        if 0 <= d < 0.4: flash = max(flash, s * math.exp(-d / 0.085))
    for th in SHAKES:
        d = t - th
        if 0 <= d < 0.2:
            amp = 16 * (1 - d / 0.2); rng = np.random.RandomState(int(th * 100) + int(d * FPS))
            shake = (rng.uniform(-amp, amp), rng.uniform(-amp, amp))
    return flash, shake

ELS = None
def grain(canvas, t):
    rng = np.random.RandomState(int(t * FPS) + 101)
    g = cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return R.clamp01(canvas + g * 0.008)

def flight_frame(fly, t):
    if t < T_FLY: img = fly.frame(t, shutter=0.5 / FPS, subs=2)
    else: img = fly.frame(t, shutter=0.9 / FPS, subs=5)
    img = R.grade(img)
    top = 0.55 if t < 4.6 else 0.55 * max(0.0, 1 - (t - 4.6) / 0.3)
    canvas = np.ascontiguousarray(img * R.VIGN * (1 - top * R.TOP_G) * 0.97, dtype=np.float32)
    pin = draw_pin(canvas, fly, t)
    if t >= T_FLY and pin:
        u = (t - T_FLY) / T_DIVE
        canvas = zoom_blur(canvas, pin[0], pin[1], 0.22 * u ** 2.0)
    for el in ELS: el.draw(canvas, t)
    w0 = T_CUT - 0.2
    if t > w0: canvas = canvas + ((t - w0) / 0.2) ** 2 * 0.9 * (1 - canvas)
    return grain(canvas, t)

def store_frame(t):
    shot = next(s for s in STORE if s["t0"] <= t < s["t1"] + 1e-9)
    R.prepare(shot)
    img = R.render_view(shot, t, W, H)
    dim = 0.28 if t < T_S2 else (0.22 if t < T_BRK else 0.10)
    img = img * R.VIGN * (1 - 0.55 * R.TOP_G) * (1 - dim)
    flash, (sx, sy) = hit_fx(t)
    if sx or sy:
        M = np.array([[1.03, 0, -W * 0.015 + sx], [0, 1.03, -H * 0.015 + sy]], np.float32)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    canvas = np.ascontiguousarray(img, dtype=np.float32)
    for el in ELS: el.draw(canvas, t)
    draw_tapes(canvas, t)
    if flash: canvas = canvas + flash * (1 - canvas) * 0.9
    return grain(canvas, t)

def frame(fly, i):
    global ELS
    if ELS is None: ELS = build_elements()
    if i < NF_INTRO:
        t = i / FPS
        return flight_frame(fly, t) if t < T_CUT else store_frame(t)
    canvas = R.frame_at((TAIL_F0 + i - NF_INTRO) / FPS)
    for el in END_ELS: el.draw(canvas, i / FPS)
    return canvas

def tail_to_out(t_tail): return t_tail - TAIL_F0 / FPS + INTRO

def build_end():
    """Store sign-off under the offer panel of the end card."""
    t0 = tail_to_out(R.word_time("Garanta")) + 0.55
    name = R.pill(CFG.get("store_name", CFG["store"]), 70, padx=40)
    where = R.sprite_text(CFG.get("store_place", CFG["city"].upper()), "bold", 34, (255, 255, 255), tracking=10, shadow=0.8)
    return [R.El(name, W / 2, 1560, t0, NF / FPS + 1, "pop", 0.24),
            R.El(where, W / 2, 1650, t0 + 0.12, NF / FPS + 1, "rise", 0.24)]
END_ELS = build_end() if CFG.get("store_name") else []

def free_shots(t_intro, t_tail):
    for s in STORE:
        if s.get("_ready") is True and s["t1"] < t_intro - 0.1:
            s.pop("frames", None); s.pop("flows", None); s["_ready"] = "done"
    for s in R.SHOTS + R.COLLAGE:
        end = s.get("_t1", s.get("t1", 0))
        if s.get("_ready") is True and end < t_tail - 0.1 and s.get("kind") == "video":
            s.pop("frames", None); s.pop("flows", None); s["_ready"] = "done"

# ------------------------------------------------------------ soundtrack
SR = S.SR
VCHAIN = ("highpass=f=70,equalizer=f=120:t=q:w=1:g=2.5,equalizer=f=350:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.2:g=3,"
          "equalizer=f=8000:t=q:w=1:g=1.5,acompressor=threshold=-22dB:ratio=4:attack=5:release=100:makeup=3")

def make_audio():
    N = int(round(INTRO * SR)); t = np.arange(N) / SR
    voice = np.zeros(N)
    for v in VO:
        L = LINES[os.path.basename(v["file"])]
        dec = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{PROJ}/{v['file']}", "-af", VCHAIN, "-ac", "1",
                              "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(dec, np.float32).astype(np.float64)
        x = np.tanh(1.6 * x / (np.max(np.abs(x)) + 1e-9)) / np.tanh(1.6)
        S.place(voice, x, v["at"] - L["onset"])
    voice += 0.04 * S.ss.fftconvolve(voice, S.reverb_ir(0.5, 0.7, 0.006)[0])[:N]

    pad, fx, air, drums, kicks, bass, plk, ticks = (np.zeros(N) for _ in range(8))
    kick_times = []
    # flight: low A-minor drone, high-altitude air, a pulse that builds, pin blip, whoosh into the dive
    S.place(fx, S.impact(1.0, 2.2), 0.0)
    for m in (45, 52, 57, 64): S.place(pad, S.pad_note(m, T_CUT + 0.3, att=0.05, rel=0.4), 0.0, 0.8 if m < 60 else 0.4)
    S.place(air, S.wind(T_CUT + 0.2, 1.0), 0.0)
    for k in range(int((T_FLY - 0.5) / 0.5) + 1):
        bt = 0.5 + k * 0.5
        S.place(kicks, S.kick(0.35 + 0.5 * k / ((T_FLY - 0.5) / 0.5)), bt); kick_times.append(bt)
        if bt >= 2.5: S.place(drums, S.hat(False, 0.12), bt + 0.25)
    S.place(fx, S.pop(0.5), T_PIN + 0.05)
    S.place(fx, S.riser(T_FLY - 2.6, 0.65), 2.6)
    S.place(fx, S.whoosh(T_DIVE + 0.15, 2.4), T_FLY - 0.15)
    S.place(fx, S.impact(1.1, 2.0), T_CUT)
    # store: the tables-ad groove (120 BPM, A minor) -> E break -> the ad's 25% drop
    CH = {"Am": (45, [57, 60, 64, 69]), "F": (41, [57, 60, 65, 69]), "E": (40, [56, 59, 64, 68])}
    bars = [(T_CUT, "Am", "full"), (T_CUT + 2.0, "F", "full"), (T_BRK, "E", "break")]
    for bi, (b0, ch, kind) in enumerate(bars):
        b1 = bars[bi + 1][0] if bi + 1 < len(bars) else INTRO
        root, tones = CH[ch]
        for m in tones: S.place(pad, S.pad_note(m, b1 - b0 + 0.5, att=0.12 if kind != "break" else 0.4, rel=0.4), b0, 0.9)
        for k in range(int(round((b1 - b0) / 0.5))):
            bt = b0 + k * 0.5
            if kind == "full":
                S.place(kicks, S.kick(1.0), bt); kick_times.append(bt)
                if k % 2 == 1: S.place(drums, S.clap(0.55), bt)
                S.place(drums, S.hat(False, 0.20), bt + 0.25); S.place(drums, S.hat(False, 0.10), bt + 0.375)
                if k % 4 == 3: S.place(drums, S.hat(True, 0.12), bt + 0.25)
                S.place(bass, S.bass_note(root, 0.23, 0.9), bt + 0.25)
                pat = [0, 2, 1, 3, 2, 1, 3, 2]
                for s_ in range(4):
                    S.place(plk, S.pluck(tones[pat[(k * 4 + s_) % 8] % 4] + 12, 0.4, 0.9 if s_ == 0 else 0.6), bt + s_ * 0.125)
            else:
                S.place(ticks, S.tick(k % 2 == 0, 0.55), bt); S.place(ticks, S.tick(False, 0.35), bt + 0.25)
    S.place(fx, S.riser(1.0, 0.42), INTRO - 1.0)
    S.place(fx, S.impact(0.30), T_S2)

    plk = S.ss.sosfilt(S.sos("lowpass", 4200), plk)
    plk[int(T_BRK * SR):] = S.ss.sosfilt(S.sos("lowpass", 1200), plk[int(T_BRK * SR):])
    pad = S.ss.sosfilt(S.sos("lowpass", 2600), pad)
    bass = S.ss.sosfilt(S.sos("lowpass", 420), bass)
    pump = np.ones(N)
    for kt in kick_times:
        i = int(kt * SR); n = int(0.22 * SR); j = min(N, i + n)
        pump[i:j] = np.minimum(pump[i:j], 0.45 + 0.55 * (np.arange(j - i) / n) ** 0.7)
    dly = int(0.375 * SR); plk_d = plk.copy(); plk_d[dly:] += 0.32 * plk[:-dly]; plk_d[2 * dly:] += 0.12 * plk[:-2 * dly]
    dry = kicks * 0.95 + drums * 0.55 + bass * 0.55 * pump + air * 0.28
    send = plk_d * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.5
    irL, irR = S.reverb_ir()
    wetL = S.ss.fftconvolve(send, irL)[:N]; wetR = S.ss.fftconvolve(send, irR)[:N]
    L = dry + plk_d * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.6 + 0.35 * wetL
    Rr = dry + np.roll(plk_d, int(0.007 * SR)) * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.6 + 0.35 * wetR
    music = np.stack([L, Rr], 1)
    music *= np.minimum(1, t / 0.01)[:, None]
    seg = slice(int(T_CUT * SR), int(T_BRK * SR))
    speech = np.abs(voice) > 0.02
    vrms = np.sqrt(np.mean(voice[speech] ** 2)); mrms = np.sqrt(np.mean(music[seg] ** 2))
    music *= (vrms / mrms) * 10 ** (-12 / 20)
    # the flight has no drums to carry it: lift its bed (+6 dB) and push the dive whoosh further
    lift = 1 + (10 ** (6 / 20) - 1) * np.clip((T_CUT - 0.02 - t) / 0.05, 0, 1)
    music *= lift[:, None]
    wh = np.zeros(N); S.place(wh, S.whoosh(T_DIVE + 0.15, 1.0), T_FLY - 0.15)
    music += (wh * (vrms / 0.9) * 10 ** (-9 / 20))[:, None]
    env = S.ss.sosfiltfilt(S.sos("lowpass", 4, 1), np.abs(voice))
    duck = 1 - 0.38 * np.clip(env / (np.percentile(env[speech], 60) + 1e-9), 0, 1)
    intro = np.stack([voice, voice], 1) + music * duck[:, None]

    from scipy.io import wavfile
    sr, tail = wavfile.read(os.path.join(HERE, "..", "mesas", CFG.get("tail_mix", "build/mix.wav")))
    tail = tail.astype(np.float64)[int(round(TAIL_F0 / FPS * sr)):]
    a = np.sqrt(np.mean(intro[seg] ** 2)); b = np.sqrt(np.mean(tail[: int(3.5 * sr)] ** 2))
    intro *= b / a
    x = int(0.004 * SR)                   # tiny crossfade at the join
    tail[:x] *= np.linspace(0, 1, x)[:, None]; intro[-x:] *= np.linspace(1, 0, x)[:, None]
    mix = np.concatenate([intro, tail])
    mix /= np.max(np.abs(mix)) / 0.89
    wavfile.write(f"{BUILD}/mix.wav", SR, mix.astype(np.float32))
    print(f"mix {len(mix) / SR:.3f}s (intro gain {20 * np.log10(b / a):+.1f} dB)")

def mux():
    meas = subprocess.run(["ffmpeg", "-hide_banner", "-i", f"{BUILD}/mix.wav", "-af",
                           "loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    j = json.loads(meas[meas.rindex("{"):meas.rindex("}") + 1])
    ln = (f"loudnorm=I=-14:TP=-1.5:LRA=9:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
          f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    out = f"{OUT}/{CFG['name']}_drone_9x16.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{BUILD}/video.mp4", "-i", f"{BUILD}/mix.wav", "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-af", ln + ",aresample=48000", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", "-movflags", "+faststart", out], check=True)
    print("wrote", out)

def main():
    if "--audio" in sys.argv:
        make_audio(); mux(); return
    fly = Flyover(CFGP)
    if "--stills" in sys.argv:
        for ts in sys.argv[sys.argv.index("--stills") + 1:]:
            i = int(round(float(ts) * FPS))
            Image.fromarray(R.to8(frame(fly, i))).save(f"{BUILD}/still_{float(ts):05.2f}.png"); print("still", ts, flush=True)
        return
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-tune", "film", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", f"{BUILD}/video.mp4"], stdin=subprocess.PIPE)
    for i in range(NF):
        ff.stdin.write(R.to8(frame(fly, i)).tobytes())
        if i % 30 == 0: print(f"frame {i}/{NF}", flush=True)
        free_shots(i / FPS, (TAIL_F0 + i - NF_INTRO) / FPS)
    ff.stdin.close(); ff.wait()
    make_audio(); mux()

if __name__ == "__main__":
    main()

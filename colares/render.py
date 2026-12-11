import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).parent
OUT = Path(sys.argv[1])
PREVIEW_TIMES = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None

WO, HO = 1080, 1920
FPS = 30
DUR = 15.0
SUBSAMPLES = 3
SHUTTER = 0.5
rng = np.random.default_rng(5)

# World: 2x2 grid of 9:16 cards on an ivory backdrop. A card at world zoom 1 fills the frame.
M, G, R = 150, 110, 40
CW, CH = 1080, 1920
ORIGINS = [(M, M), (M + CW + G, M), (M, M + CH + G), (M + CW + G, M + CH + G)]
WORLD_C = ((2 * M + 2 * CW + G) / 2, (2 * M + 2 * CH + G) / 2)


def load(name):
    return cv2.imread(str(ROOT / "src" / name)).astype(np.float32) / 255.0


def silhouette(img, exclude=None):
    u8 = (img * 255).astype(np.uint8)
    near_white = (u8.min(axis=2) >= 250).astype(np.uint8)
    h, w = near_white.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    bg = near_white.copy()
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if bg[y, x] == 1:
            cv2.floodFill(bg, ff, (x, y), 2)
    m = (bg != 2).astype(np.float32)
    if exclude is not None:
        m *= 1 - exclude
    return cv2.GaussianBlur(m, (0, 0), 0.8)


p4 = load("p4_silver_round.webp")
photo_circle = np.zeros(p4.shape[:2], np.float32)
cv2.circle(photo_circle, (558, 530), 182, 1.0, -1)

p3 = load("p3_gold_amor.webp")
hsv3 = cv2.cvtColor((p3 * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int32)
gold3 = ((hsv3[..., 0] >= 10) & (hsv3[..., 0] <= 32) & (hsv3[..., 1] >= 100) & (hsv3[..., 2] >= 100)).astype(np.float32)
gold3 = cv2.GaussianBlur(gold3, (0, 0), 0.8)

SILVER = np.array([0.97, 0.97, 0.98], np.float32)
GOLD = np.array([0.78, 0.93, 1.0], np.float32)

# card content: source image, base framing (source centre, zoom), border mode, metal mask, sheen colour, sweeps
CARDS = []
for name, sc, zc, border, mask, color, sweeps in [
    ("p1_dogtag.png", (271.5, 600), 1.6, "white", None, SILVER, [(3.0, 4.9, -520, 280, 0.42)]),
    ("p2_keychain.png", (262, 600), 1.6, "white", None, SILVER, [(6.1, 8.0, -560, 300, 0.42)]),
    ("p3_gold_amor.webp", (470, 576), 1920 / 1152, "replicate", gold3, GOLD, [(9.0, 10.9, -220, 330, 0.48)]),
    ("p4_silver_round.webp", (548.5, 569.5), min(1080 / 1097, 1920 / 1139), "white", None, SILVER, [(11.4, 13.6, -560, 800, 0.40)]),
]:
    img = p3 if name.startswith("p3") else p4 if name.startswith("p4") else load(name)
    if mask is None:
        mask = silhouette(img, exclude=photo_circle if name.startswith("p4") else None)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    CARDS.append(dict(img=img, sc=sc, zc=zc, border=border, mask=mask[..., None], color=color,
                      sweeps=sweeps, proj=xx - 0.5 * yy))


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def lit(card, t):
    inten = None
    for t0, t1, p0, p1, core in card["sweeps"]:
        if t0 - 0.3 <= t <= t1 + 0.3:
            c = p0 + (p1 - p0) * ease((t - t0) / (t1 - t0))
            fade = ease((t - (t0 - 0.3)) / 0.6) * ease(((t1 + 0.3) - t) / 0.6)
            d = card["proj"] - c
            i = (core * np.exp(-0.5 * (d / 14) ** 2) + 0.25 * core * np.exp(-0.5 * (d / 60) ** 2)) * fade
            inten = i if inten is None else inten + i
    if inten is None:
        return card["img"]
    h = inten[..., None] * card["mask"] * card["color"]
    return 1 - (1 - card["img"]) * (1 - h)


def inner_to_world(k, cx, cy, zoom):
    c = CARDS[k]
    ox, oy = ORIGINS[k]
    return (ox + CW / 2 + c["zc"] * (cx - c["sc"][0]), oy + CH / 2 + c["zc"] * (cy - c["sc"][1]), zoom / c["zc"])


def pchip_cam(knots):
    ts = np.array([k[0] for k in knots])
    cx = PchipInterpolator(ts, [k[1] for k in knots])
    cy = PchipInterpolator(ts, [k[2] for k in knots])
    lz = PchipInterpolator(ts, np.log([k[3] for k in knots]))
    return lambda t: (float(cx(t)), float(cy(t)), float(np.exp(lz(t))))


def hermite_cam(t0, t1, a, b, m0=0.6, m1=0.3):
    def f(t):
        u = np.clip((t - t0) / (t1 - t0), 0, 1)
        h = (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) + (u ** 3 - u ** 2) * m1
        x = a[0] + (b[0] - a[0]) * h
        y = a[1] + (b[1] - a[1]) * h
        z = np.exp(np.log(a[2]) + (np.log(b[2]) - np.log(a[2])) * h)
        return (x, y, z)
    return f


# Shot 1: grid overview, swoop into the dog tag, slow push toward the engraving
cam_a = pchip_cam([
    (0.0, *WORLD_C, 0.402),
    (1.0, *WORLD_C, 0.44),
    (2.35, *inner_to_world(0, 271.5, 600, 1.6)),
    (5.6, *inner_to_world(0, 272, 818, 2.55)),
])
# Shot 2: keychain, tilt down from the bail to the framed photo
cam_b = hermite_cam(5.05, 8.6, inner_to_world(1, 262, 540, 2.3), inner_to_world(1, 262, 800, 2.45))
# Shot 3: gold disc + "Amor" tag, push-in
cam_c = hermite_cam(8.05, 11.6, inner_to_world(2, 470, 600, 1.75), inner_to_world(2, 470, 805, 2.9))
# Shot 4: silver round, front -> colour photo -> engraved back, then pull out to all four
cam_d = pchip_cam([
    (11.05, *inner_to_world(3, 290, 800, 1.9)),
    (11.45, *inner_to_world(3, 296, 800, 1.92)),
    (13.15, *inner_to_world(3, 804, 800, 1.95)),
    (13.3, *inner_to_world(3, 810, 800, 1.95)),
    (14.2, *WORLD_C, 0.415),
    (15.0, *WORLD_C, 0.405),
])
SHOTS = [(cam_a, 0.0, 5.55), (cam_b, 5.05, 8.55), (cam_c, 8.05, 11.55), (cam_d, 11.05, 15.0)]
XFADE = 0.55
IVORY = np.array([235, 242, 247], np.float32) / 255

yv, xv = np.mgrid[0:HO, 0:WO].astype(np.float32)


def rrect_sdf(px, py, cx, cy, hw, hh, r):
    qx = np.abs(px - cx) - hw + r
    qy = np.abs(py - cy) - hh + r
    return np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r


def render_world(cam, t):
    cx, cy, z = cam
    wx = (xv - WO / 2) / z + cx
    wy = (yv - HO / 2) / z + cy
    vx0, vx1 = cx - WO / 2 / z, cx + WO / 2 / z
    vy0, vy1 = cy - HO / 2 / z, cy + HO / 2 / z
    inside = None
    for k, (ox, oy) in enumerate(ORIGINS):
        if ox <= vx0 and vx1 <= ox + CW and oy <= vy0 and vy1 <= oy + CH:
            inside = k
    if inside is not None:
        bg = None
    else:
        nx = (wx - WORLD_C[0]) / 1500
        ny = (wy - WORLD_C[1]) / 2600
        light = 1 - 0.07 * nx ** 2 - 0.05 * ny ** 2 + 0.02 * np.clip(-ny, 0, 1)
        bg = np.array([233, 241, 247], np.float32)[None, None] / 255 * light[..., None]
    frame = bg if bg is not None else np.ones((HO, WO, 3), np.float32)
    for k, (ox, oy) in enumerate(ORIGINS):
        if inside is not None and k != inside:
            continue
        if vx1 < ox - 200 or vx0 > ox + CW + 200 or vy1 < oy - 200 or vy0 > oy + CH + 200:
            continue
        appear = ease((t - 0.08 - 0.12 * k) / 0.7) if t < 1.2 else 1.0
        if appear <= 0:
            continue
        rise = 50 * (1 - appear)
        c = CARDS[k]
        s = z * c["zc"]
        tx = (ox + CW / 2 - c["zc"] * c["sc"][0] - cx) * z + WO / 2
        ty = (oy + rise + CH / 2 - c["zc"] * c["sc"][1] - cy) * z + HO / 2
        A = np.array([[s, 0, tx], [0, s, ty]], np.float32)
        if c["border"] == "white":
            content = cv2.warpAffine(lit(c, t), A, (WO, HO), flags=cv2.INTER_LANCZOS4,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
        else:
            content = cv2.warpAffine(lit(c, t), A, (WO, HO), flags=cv2.INTER_LANCZOS4,
                                     borderMode=cv2.BORDER_REPLICATE)
        if inside is not None:
            frame = content
            continue
        ccx, ccy = ox + CW / 2, oy + rise + CH / 2
        sdf = rrect_sdf(wx, wy, ccx, ccy, CW / 2, CH / 2, R)
        alpha = (np.clip(0.5 - sdf * z, 0, 1) * appear)[..., None]
        sh = rrect_sdf(wx, wy, ccx, ccy + 26, CW / 2, CH / 2, R)
        shadow = (0.20 * appear * (1 - ease((sh + 50) / 100)))[..., None]
        frame = frame * (1 - shadow)
        frame = frame * (1 - alpha) + content * alpha
    return frame


def composite(t):
    layers = []
    dip = 0.0
    for i, (cam, a, b) in enumerate(SHOTS):
        if a <= t <= b:
            w = 1.0
            if i > 0 and t < a + XFADE:
                u = (t - a) / XFADE
                w = ease(u)
                dip = 0.72 * np.sin(np.pi * u) ** 1.5
            layers.append((cam, w))
    out = None
    for cam, w in layers:
        img = render_world(cam(t), t)
        out = img if out is None else out * (1 - w) + img * w
    if dip > 0:
        out = out + (IVORY - out) * dip
    return out


r = np.sqrt(((xv - WO / 2) / (WO / 2)) ** 2 + ((yv - HO / 2) / (HO / 2)) ** 2)
vignette = (1 - 0.10 * np.clip(r - 0.45, 0, None) ** 1.6)[..., None]


def frame(t):
    acc = np.zeros((HO, WO, 3), np.float32)
    for k in range(SUBSAMPLES):
        ts = min(max(t + (k - (SUBSAMPLES - 1) / 2) * (SHUTTER / FPS) / SUBSAMPLES, 0.0), DUR)
        acc += composite(ts)
    img = acc / SUBSAMPLES
    img = img + 0.18 * (img - cv2.GaussianBlur(img, (0, 0), 1.1))
    img *= vignette
    img += rng.standard_normal((HO, WO, 1)).astype(np.float32) * 0.004
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


if PREVIEW_TIMES:
    OUT.mkdir(parents=True, exist_ok=True)
    for t in PREVIEW_TIMES:
        cv2.imwrite(str(OUT / f"t{t:05.2f}.jpg"), frame(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
    sys.exit(0)

enc = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WO}x{HO}", "-r", str(FPS),
     "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-tune", "film", "-pix_fmt", "yuv420p",
     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(OUT)],
    stdin=subprocess.PIPE)
n = int(round(DUR * FPS))
for i in range(n):
    enc.stdin.write(frame(i / FPS).tobytes())
    if i % 45 == 0:
        print(f"frame {i}/{n}", flush=True)
enc.stdin.close()
enc.wait()
print("done", OUT)

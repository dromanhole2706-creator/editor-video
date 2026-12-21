#!/usr/bin/env python3
"""Soundtrack + narration mix for the "ultima chamada" tables ad (v2).

Music is synthesised here (no samples): an alarm stab + impact on the frame-0
"PARA TUDO!" hook, a 120 BPM A-minor groove dropping on "Ultima chamada"
(0.89 s), thuds as each collage tile lands, a break + riser before the 25%
reveal (12.55 s), a ticking clock under "so ate o fim do ano" and an end hit.
Narration chunks are placed from vo_chunks.json (same map the video uses).

Usage: python3 audio.py out.wav [chunks.json]   (default: vo_chunks.json)
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import scipy.signal as ss
from scipy.io import wavfile

SR = 48000
here = Path(__file__).parent
cfg = json.load(open(sys.argv[2] if len(sys.argv) > 2 else here / "vo_chunks.json"))
DUR = cfg["dur"]
N = int(SR * DUR)
rng = np.random.default_rng(11)
t = np.arange(N) / SR

def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def sos(kind, f, order=2): return ss.butter(order, f, kind, fs=SR, output="sos")
def place(buf, sig, at, gain=1.0):
    i = int(round(at * SR)); j = min(len(buf), i + len(sig))
    if i < 0: sig = sig[-i:]; i = 0
    if j > i: buf[i:j] += gain * sig[: j - i]

# ------------------------------------------------------------ instruments
def kick(level=1.0):
    n = int(0.45 * SR); tt = np.arange(n) / SR
    f = 46 + 90 * np.exp(-tt * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-tt * 7.5)
    click = ss.sosfilt(sos("highpass", 2500), rng.standard_normal(n)) * np.exp(-tt * 300) * 0.25
    return level * (body + click)

def clap(level=1.0):
    n = int(0.3 * SR); tt = np.arange(n) / SR
    env = np.zeros(n)
    for d in (0.0, 0.011, 0.022):
        env += np.where(tt >= d, np.exp(-(tt - d) * (180 if d < 0.02 else 22)), 0)
    x = ss.sosfilt(sos("bandpass", [900, 3200]), rng.standard_normal(n)) * env
    return level * x / np.max(np.abs(x))

def hat(open_=False, level=1.0):
    n = int((0.22 if open_ else 0.06) * SR); tt = np.arange(n) / SR
    x = ss.sosfilt(sos("highpass", 7500), rng.standard_normal(n)) * np.exp(-tt * (16 if open_ else 75))
    return level * x / np.max(np.abs(x))

def saw(f, n, harm=10):
    tt = np.arange(n) / SR; ph0 = rng.uniform(0, 6.28)
    return sum(((-1) ** (k + 1)) * np.sin(2 * np.pi * k * f * tt + ph0 * k) / k for k in range(1, harm + 1) if k * f < 12000)

def bass_note(m, dur, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    x = saw(hz(m), n, 8) * 0.6 + np.sin(2 * np.pi * hz(m) * tt) * 0.8
    env = np.minimum(1, tt / 0.004) * np.exp(-tt * 3.0) * np.clip((dur - tt) / 0.02, 0, 1)
    return level * x * env

def pluck(m, dur, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = hz(m); out = np.zeros(n)
    for k in range(1, 9):
        out += np.sin(2 * np.pi * k * f * tt + rng.uniform(0, 6)) / k ** 1.3 * np.exp(-tt * (9 + 4 * k))
    return level * out * np.minimum(1, tt / 0.002)

def pad_note(m, dur, att=0.6, rel=0.9):
    n = int(dur * SR); tt = np.arange(n) / SR; out = np.zeros(n)
    for c in (-8, 0, 8):
        f = hz(m) * 2 ** (c / 1200); ph = rng.uniform(0, 6.28)
        out += np.sin(2 * np.pi * f * tt + ph) + 0.3 * np.sin(4 * np.pi * f * tt + ph) + 0.12 * np.sin(6 * np.pi * f * tt + ph)
    env = np.minimum(1, tt / att) * np.clip((dur - tt) / rel, 0, 1)
    return out * env / 3

def riser(dur, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR; u = tt / dur
    noise = rng.standard_normal(n)
    out = np.zeros(n); blk = 2048
    for i in range(0, n, blk):
        fc = 300 * (6500 / 300) ** u[i]
        out[i:i + blk] = ss.sosfilt(ss.butter(2, [fc * 0.7, min(fc * 1.4, 20000)], "bandpass", fs=SR, output="sos"), noise[i:i + blk])
    tone = np.sin(2 * np.pi * np.cumsum(220 * 2 ** (2 * u)) / SR) * 0.25
    return level * (out / np.max(np.abs(out)) + tone) * u ** 2.2

def impact(level=1.0, tail=1.6):
    n = int(tail * SR); tt = np.arange(n) / SR
    boom = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-tt * 18)) / SR) * np.exp(-tt * 2.6)
    crash = ss.sosfilt(sos("bandpass", [3000, 9000]), rng.standard_normal(n)) * np.exp(-tt * 2.8) * 0.30
    return level * (boom + crash)

def tick(hi=True, level=1.0):
    n = int(0.05 * SR); tt = np.arange(n) / SR
    f = 2400 if hi else 1800
    return level * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 140)

def reverb_ir(rt60=1.6, length=2.0, predelay=0.018):
    n = int(length * SR); tt = np.arange(n) / SR
    irs = []
    for _ in range(2):
        x = rng.standard_normal(n) * np.exp(-6.91 * tt / rt60)
        x = ss.sosfilt(sos("lowpass", 6000, 1), x)
        x = np.concatenate([np.zeros(int(predelay * SR)), x])
        irs.append(x / np.sqrt(np.sum(x ** 2)))
    return irs

# ------------------------------------------------------------ arrangement
BEAT = 0.5
CH = {"Am": (45, [57, 60, 64, 69]), "F": (41, [57, 60, 65, 69]), "C": (48, [55, 60, 64, 67]),
      "G": (43, [55, 59, 62, 67]), "E": (40, [56, 59, 64, 68])}
# (bar start, chord, kind, bar end)
bars = [(0.89, "Am", "full"), (2.89, "F", "full"), (4.89, "C", "full"), (6.89, "G", "full"),
        (8.89, "Am", "full"), (10.89, "F", "full"), (11.95, "E", "break"),
        (12.55, "Am", "full"), (14.55, "F", "full"), (16.55, "C", "full"), (18.55, "G", "full"),
        (20.55, "Am", "outro")]

def alarm(dur=0.62, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = np.where((tt // 0.155) % 2 == 0, 932.0, 698.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.tanh(2.5 * (np.sin(ph) + 0.3 * np.sin(3 * ph)))
    x = ss.sosfilt(sos("bandpass", [400, 5000]), x)
    env = np.minimum(1, tt / 0.004) * np.clip((dur - tt) / 0.08, 0, 1)
    return level * x * env / np.max(np.abs(x))

def thud(level=1.0):
    n = int(0.28 * SR); tt = np.arange(n) / SR
    body = np.sin(2 * np.pi * np.cumsum(70 + 110 * np.exp(-tt * 30)) / SR) * np.exp(-tt * 14)
    snap = ss.sosfilt(sos("bandpass", [1500, 6000]), rng.standard_normal(n)) * np.exp(-tt * 90) * 0.3
    return level * (body + snap)

drums = np.zeros(N); kicks = np.zeros(N); bass = np.zeros(N); plk = np.zeros(N); pad = np.zeros(N)
fx = np.zeros(N); ticks = np.zeros(N)
kick_times = []
# frame-0 hook: alarm + low drone under "PARA TUDO!"
place(fx, alarm(0.62, 0.55), 0.0)
for m in (45, 57): place(pad, pad_note(m, 1.1, att=0.02, rel=0.3), 0.0, 0.9)
for bi, (b0, ch, kind) in enumerate(bars):
    b1 = bars[bi + 1][0] if bi + 1 < len(bars) else DUR
    root, tones = CH[ch]
    blen = b1 - b0
    for m in tones: place(pad, pad_note(m, blen + 0.5, att=0.12 if kind != "break" else 0.4, rel=0.4), b0, 0.9)
    nbeats = int(round(blen / BEAT))
    for k in range(nbeats):
        bt = b0 + k * BEAT
        if bt >= b1 - 1e-6: break
        if kind == "full":
            place(kicks, kick(1.0), bt); kick_times.append(bt)
            if k % 2 == 1: place(drums, clap(0.55), bt)
            place(drums, hat(False, 0.20), bt + BEAT / 2)
            place(drums, hat(False, 0.10), bt + BEAT / 4 * 3)
            if k % 4 == 3: place(drums, hat(True, 0.12), bt + BEAT / 2)
            place(bass, bass_note(root, BEAT / 2 * 0.92, 0.9), bt + BEAT / 2)
            if k % 4 == 3: place(bass, bass_note(root + 12, BEAT / 4 * 0.9, 0.6), bt + BEAT * 0.75)
        if kind == "outro" and k == 0:
            place(kicks, kick(1.0), bt); kick_times.append(bt)
            place(bass, bass_note(root, 1.6, 0.9), bt)
        if kind in ("full", "outro"):
            pat = [0, 2, 1, 3, 2, 1, 3, 2]
            for s_ in range(4):
                st = bt + s_ * BEAT / 4
                if kind == "outro" and st > 21.6: break
                m = tones[pat[(k * 4 + s_) % 8] % len(tones)] + 12
                place(plk, pluck(m, 0.4, 0.9 if s_ == 0 else 0.6), st)
        if kind == "break":
            place(ticks, tick(k % 2 == 0, 0.55), bt); place(ticks, tick(False, 0.35), bt + BEAT / 2)

# ticking clock under "so ate o fim do ano"
for k in range(int((20.21 - 18.95) / (BEAT / 2))):
    place(ticks, tick(k % 2 == 0, 0.45 if k % 2 == 0 else 0.3), 18.95 + k * BEAT / 2)
# collage tiles landing
for k in range(5): place(fx, thud(0.55), 8.39 + 0.09 * k)

# risers and impacts
place(fx, impact(0.9), 0.0)
place(fx, riser(0.55, 0.30), 0.89 - 0.55)
place(fx, impact(1.0), 0.89)
place(fx, impact(0.45), 6.20)
place(fx, riser(1.0, 0.42), 12.55 - 1.0)
place(fx, impact(1.15, 2.2), 12.55)
place(fx, impact(0.7), 17.86)
place(fx, impact(0.8, 2.0), 20.21)

# filters: pluck closes down during the pre-drop break
plk_f = np.zeros(N); blk = 1024
z = None; cut_prev = None
for i in range(0, N, blk):
    tt0 = i / SR
    if 11.95 <= tt0 < 12.55: fc = 1200
    else: fc = 4200
    sec = ss.butter(2, fc, "low", fs=SR, output="sos")
    if z is None: z = ss.sosfilt_zi(sec) * 0
    plk_f[i:i + blk], z = ss.sosfilt(sec, plk[i:i + blk], zi=z)
pad = ss.sosfilt(sos("lowpass", 2600), pad)
bass = ss.sosfilt(sos("lowpass", 420), bass)

# sidechain pump from the kicks
pump = np.ones(N)
for kt in kick_times:
    i = int(kt * SR); n = int(0.22 * SR); j = min(N, i + n)
    pump[i:j] = np.minimum(pump[i:j], 0.45 + 0.55 * (np.arange(j - i) / n) ** 0.7)
# dotted-8th delay on the plucks
dly = int(0.375 * SR)
plk_d = plk_f.copy(); plk_d[dly:] += 0.32 * plk_f[:-dly]; plk_d[2 * dly:] += 0.12 * plk_f[:-2 * dly]

dry_c = kicks * 0.95 + drums * 0.55 + bass * 0.55 * pump
send = plk_d * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.5
irL, irR = reverb_ir()
wetL = ss.fftconvolve(send, irL)[:N]; wetR = ss.fftconvolve(send, irR)[:N]
# light stereo width on hats/plucks
hatsL = np.roll(drums, int(0.004 * SR)); plkR = np.roll(plk_d, int(0.007 * SR))
L = dry_c + plk_d * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.6 + 0.35 * wetL + 0.05 * hatsL
R = dry_c + plkR * 0.38 * pump + pad * 0.30 * pump + ticks * 0.5 + fx * 0.6 + 0.35 * wetR
music = np.stack([L, R], axis=1)
music *= np.clip((DUR - t) / 1.2, 0, 1)[:, None] ** 1.3
music *= np.minimum(1, t / 0.03)[:, None]
music /= np.max(np.abs(music)) + 1e-9

# ------------------------------------------------------------ narration
dec = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", str(here / cfg["voice"]), "-af",
     "highpass=f=70,equalizer=f=120:t=q:w=1:g=2.5,equalizer=f=350:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.2:g=3,"
     "equalizer=f=8000:t=q:w=1:g=1.5,acompressor=threshold=-22dB:ratio=4:attack=5:release=100:makeup=3",
     "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
v = np.frombuffer(dec.stdout, dtype=np.float32).astype(np.float64)
v = np.tanh(1.6 * v / (np.max(np.abs(v)) + 1e-9)) / np.tanh(1.6)   # gentle saturation for punch
voice = np.zeros(N)
for s0, s1, at in cfg["chunks"]:
    seg = v[int(s0 * SR):int(s1 * SR)].copy()
    f = int(0.010 * SR); seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
    place(voice, seg, at)
room = ss.fftconvolve(voice, reverb_ir(0.5, 0.7, 0.006)[0])[:N]
voice = voice + 0.04 * room

speech = np.abs(voice) > 0.02
vrms = np.sqrt(np.mean(voice[speech] ** 2)); mrms = np.sqrt(np.mean(music ** 2))
music *= (vrms / mrms) * 10 ** (-12 / 20)
env = ss.sosfiltfilt(sos("lowpass", 4, 1), np.abs(voice))
duck = 1 - 0.38 * np.clip(env / (np.percentile(env[speech], 60) + 1e-9), 0, 1)
voice_end = max(at + (s1 - s0) for s0, s1, at in cfg["chunks"])
swell = 1 + (10 ** (4.0 / 20) - 1) * np.clip((t - voice_end + 0.05) / 0.5, 0, 1)
mix = np.stack([voice, voice], axis=1) + music * (duck * swell)[:, None]
mix /= np.max(np.abs(mix)) / 0.89
out = Path(sys.argv[1])
wavfile.write(out, SR, mix.astype(np.float32))
wavfile.write(out.with_name("music_only.wav"), SR, (music / np.max(np.abs(music)) * 0.5).astype(np.float32))
print(f"wrote {out} ({N / SR:.3f}s), voice ends {voice_end:.2f}s")

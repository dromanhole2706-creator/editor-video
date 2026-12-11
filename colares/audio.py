import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss
from scipy.io import wavfile

SR = 48000
DUR = 15.0
# (start, end) of each phrase in the TTS file -> where it lands on the timeline
VOICE_CHUNKS = [((0.12, 2.93), 0.55), ((3.36, 5.58), 5.30), ((5.79, 8.12), 7.82)]
rng = np.random.default_rng(7)

here = Path(__file__).parent
voice_mp3 = Path(sys.argv[1])
out_wav = Path(sys.argv[2])


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def piano(m, dur, vel):
    f0 = midi_hz(m)
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for n in range(1, 12):
        fn = n * f0 * np.sqrt(1 + 0.00025 * n * n)
        if fn > 14000:
            break
        amp = (1 / n ** 1.4) * (0.7 if n == 1 else 1.0)
        env = np.exp(-t * (0.9 + 0.55 * n) * (0.45 + f0 / 900))
        out += amp * env * np.sin(2 * np.pi * fn * t + rng.uniform(0, 2 * np.pi))
    out *= np.minimum(1, t / 0.006)
    hammer = rng.standard_normal(len(t)) * np.exp(-t * 70) * 0.03
    hammer = ss.sosfilt(ss.butter(2, [900, 5000], "band", fs=SR, output="sos"), hammer)
    tail = np.ones_like(t)
    r = int(0.25 * SR)
    tail[-r:] = np.linspace(1, 0, r)
    return vel * (out + hammer) * tail


def pad_note(m, dur, att=1.0, rel=1.3):
    f0 = midi_hz(m)
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for cents in (-6, 0, 6):
        f = f0 * 2 ** (cents / 1200)
        ph = rng.uniform(0, 2 * np.pi)
        out += np.sin(2 * np.pi * f * t + ph) + 0.25 * np.sin(4 * np.pi * f * t + ph) + 0.08 * np.sin(6 * np.pi * f * t + ph)
    env = np.minimum(1, t / att) * np.minimum(1, (dur - t) / rel).clip(0, 1)
    lfo = 1 + 0.06 * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 6))
    return out * env * lfo / 3


def place(buf, sig, start):
    i = int(start * SR)
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]


def reverb_ir(rt60=2.6, length=3.2, predelay=0.022):
    n = int(length * SR)
    t = np.arange(n) / SR
    decay = np.exp(-6.91 * t / rt60)
    irs = []
    for _ in range(2):
        noise = rng.standard_normal(n) * decay
        noise = ss.sosfilt(ss.butter(1, 5500, "low", fs=SR, output="sos"), noise)
        noise = np.concatenate([np.zeros(int(predelay * SR)), noise])
        irs.append(noise / np.sqrt(np.sum(noise ** 2)))
    return irs


N = int(SR * DUR)

# F major, 6 chords x 2.5 s, resolving home on the final group shot
chords = [
    (41, [57, 60, 64, 67], [69, 72, 76, 79, 76]),  # Fmaj9
    (40, [55, 60, 62, 67], [67, 72, 74, 79, 76]),  # C/E
    (38, [53, 57, 60, 64], [69, 72, 76, 77, 76]),  # Dm9
    (34, [57, 60, 62, 65], [70, 74, 77, 81, 77]),  # Bbmaj9
    (36, [58, 62, 65, 67], [70, 74, 77, 79, 77]),  # C9sus4
    (41, [57, 60, 62, 67], [69, 72, 74, 79]),      # F6/9
]
beat = 0.625
arp_times = [0.0, 1.0, 1.5, 2.0, 3.0]

pad = np.zeros(N)
keys = np.zeros(N)
bass = np.zeros(N)
for ci, (root, voicing, arp) in enumerate(chords):
    t0 = ci * 2.5
    last = ci == len(chords) - 1
    pd = (DUR - t0) if last else 3.4
    for m in voicing:
        place(pad, pad_note(m, pd, att=0.9 if ci else 0.5, rel=1.4), t0)
    place(bass, pad_note(root, pd, att=0.6, rel=1.4) * 0.9, t0)
    for k, m in enumerate(arp):
        nt = t0 + arp_times[k] * beat
        nd = (DUR - nt) if (last and k == len(arp) - 1) else 2.2
        vel = 0.34 if k == 0 else 0.24 + 0.04 * rng.random()
        place(keys, piano(m, nd, vel), nt)

pad = ss.sosfilt(ss.butter(2, 2200, "low", fs=SR, output="sos"), pad)
bass = ss.sosfilt(ss.butter(2, 160, "low", fs=SR, output="sos"), bass)
dry = 0.30 * pad + 1.0 * keys + 0.35 * bass

irL, irR = reverb_ir()
wetL = ss.fftconvolve(dry, irL)[:N]
wetR = ss.fftconvolve(dry, irR)[:N]
music = np.stack([0.68 * dry + 0.42 * wetL, 0.68 * dry + 0.42 * wetR], axis=1)
t = np.arange(N) / SR
music *= np.minimum(1, t / 0.5)[:, None]
music *= np.clip((DUR - t) / 1.4, 0, 1)[:, None] ** 1.5
music /= np.max(np.abs(music)) + 1e-9

# voice: decode, light clean-up, small room
dec = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", str(voice_mp3), "-af",
     "highpass=f=75,equalizer=f=250:t=q:w=1:g=-1.5,equalizer=f=3800:t=q:w=1.2:g=2,"
     "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=140:makeup=2",
     "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
    capture_output=True, check=True)
v = np.frombuffer(dec.stdout, dtype=np.float32).astype(np.float64)
voice = np.zeros(N)
for (a, b), at in VOICE_CHUNKS:
    seg = v[int(a * SR):int(b * SR)].copy()
    f = int(0.012 * SR)
    seg[:f] *= np.linspace(0, 1, f)
    seg[-f:] *= np.linspace(1, 0, f)
    place(voice, seg, at)
room = ss.fftconvolve(voice, reverb_ir(rt60=0.6, length=0.8, predelay=0.008)[0])[:N]
voice = voice + 0.05 * room
voice_st = np.stack([voice, voice], axis=1)

# music sits ~16 dB under the voice and ducks a little more while she speaks
speech = np.abs(voice) > 0.02
vrms = np.sqrt(np.mean(voice[speech] ** 2))
mrms = np.sqrt(np.mean(music ** 2))
music *= (vrms / mrms) * 10 ** (-16 / 20)
env = ss.sosfiltfilt(ss.butter(1, 3, "low", fs=SR, output="sos"), np.abs(voice))
duck = 1 - 0.30 * np.clip(env / (np.percentile(env[speech], 60) + 1e-9), 0, 1)
voice_end = max(at + (b - a) for (a, b), at in VOICE_CHUNKS)
swell = 1 + (10 ** (4.5 / 20) - 1) * np.clip((t - voice_end - 0.1) / 0.8, 0, 1)
mix = voice_st + music * (duck * swell)[:, None]
mix /= np.max(np.abs(mix)) / 0.89
wavfile.write(out_wav, SR, mix.astype(np.float32))
wavfile.write(out_wav.with_name("music_only.wav"), SR, (music / np.max(np.abs(music)) * 0.5).astype(np.float32))
print(f"wrote {out_wav} ({N / SR:.3f}s)")

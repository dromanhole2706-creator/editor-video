"""Corta UMA tomada contínua de locução (voice.py design) nas falas do vídeo e prepara tudo para compose.py.

  python3 assemble_voice.py projects/<nome>.json voice_spec.json

voice_spec.json:
  {"take": "caminho/tomada.wav",
   "intro": [[s, e], [s, e], [s, e], [s, e]],      # trechos da tomada (s) das falas 1-4
   "tail":  [[s, e, tempo], [s, e, tempo], [s, e, tempo]]}   # falas do final: 25%/10%, "Mas corre...", "Garanta a sua"

Grava:
  projects/<nome>/vo/q1..q4.wav + lines_q.json       (falas da abertura, com início e palavras)
  ../mesas/vo/narracao_drone.flac, words_drone.json, ../mesas/vo_chunks_drone.json   (final com a mesma voz)
e atualiza no projeto os instantes das falas (vo[].at), o fim da abertura (intro) e o corte da loja (t_s2).
Depois rode: (cd ../mesas && python3 audio.py build/mix_drone.wav vo_chunks_drone.json) e compose.py.
"""
import json, os, subprocess, sys
import numpy as np, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
MESAS = os.path.join(HERE, "..", "mesas")
SR = 48000
cfgp, specp = sys.argv[1], sys.argv[2]
CFG = json.load(open(cfgp)); SPEC = json.load(open(specp))
PROJ = os.path.join(os.path.dirname(os.path.abspath(cfgp)), CFG["name"])
VO = f"{PROJ}/vo"


def load(f, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def onset_end(x, floor_db=-30):
    env = np.sqrt(np.convolve(x ** 2, np.ones(240) / 240, "same"))
    idx = np.where(env > env.max() * 10 ** (floor_db / 20))[0]
    return idx[0] / SR, idx[-1] / SR


def cut(x, s, e, fade=0.012):
    y = x[int(s * SR):int(e * SR)].copy(); n = int(fade * SR)
    y[:n] *= np.linspace(0, 1, n); y[-n:] *= np.linspace(1, 0, n)
    return y


def stretch(y, tempo):
    if abs(tempo - 1) < 1e-3: return y
    src, dst = f"{VO}/_s.wav", f"{VO}/_d.wav"
    sf.write(src, y.astype(np.float32), SR)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", f"rubberband=tempo={tempo}:formant=preserved:pitchq=quality",
                    dst], check=True)
    out = load(dst); os.remove(src); os.remove(dst)
    return out


take = load(SPEC["take"])
from faster_whisper import WhisperModel  # noqa: E402
wm = WhisperModel("large-v3", device="cpu", compute_type="int8")
def words_of(y):
    """Word times of a cut line (transcribed on its own: the take-wide pass misplaces words that follow a pause)."""
    a16 = y[::3].astype(np.float32)
    segs, _ = wm.transcribe(a16, language="pt", word_timestamps=True, beam_size=5, vad_filter=False)
    return [[w.start, w.end, w.word.strip()] for sg in segs for w in sg.words]

# ---------------- intro lines
lines, durs = {}, []
for k, (s, e) in enumerate(SPEC["intro"], 1):
    y = cut(take, s, e); on, end = onset_end(y)
    sf.write(f"{VO}/q{k}.wav", y.astype(np.float32), SR)
    ws = [[round(max(w[0], on), 3), round(w[1], 3), w[2]] for w in words_of(y)]
    lines[f"q{k}.wav"] = dict(onset=round(on, 3), end=round(end, 3), words=ws)
    durs.append(end - on)
    print(f"q{k}: {end - on:.2f}s  ", " ".join(w[2] for w in ws))
json.dump(lines, open(f"{VO}/lines_q.json", "w"), ensure_ascii=False, indent=1)

# where each intro line starts in the output (the flight and the store cut are fixed by the camera path)
T_CUT = CFG["path"]["t_fly"] + CFG["path"]["t_dive"]
at = [0.15, None, T_CUT + 0.12, None]
at[1] = max(2.95, at[0] + durs[0] + 0.30)
at[3] = max(T_CUT + 1.45, at[2] + durs[2] + 0.22)
end4 = at[3] + durs[3]
# join on the beat grid of the store groove (beats every 0.5 s from T_CUT; the tail's drop sits 0.017 s before the join)
k = max(int(np.ceil((end4 + 0.28 - T_CUT - 0.1) / 0.5)), 8)
intro = round(T_CUT + 0.1 + 0.5 * k, 3)
CFG["vo"] = [{"file": f"vo/q{i + 1}.wav", "at": round(a, 3)} for i, a in enumerate(at)]
CFG["intro"], CFG["t_s2"], CFG["lines"] = intro, round(at[3] - 0.05, 3), "vo/lines_q.json"
open(cfgp, "w").write(json.dumps(CFG, ensure_ascii=False, indent=1))
print("vo at", [round(a, 2) for a in at], "line 4 ends", round(end4, 2), "intro", intro)

# ---------------- tail phrases -> tables-ad narration map
v3c = json.load(open(f"{MESAS}/vo_chunks.json"))
head = load(f"{MESAS}/vo/{os.path.basename(v3c['voice'])}")[:int(13.0 * SR)]
buf = [head, np.zeros(int(1.0 * SR))]; pos = 14.0
chunks, words = list(v3c["chunks"][:4]), [w for w in json.load(open(f"{MESAS}/{v3c['words']}")) if w[0] < 13.0]
lvl = lambda x: np.sqrt(np.mean(x[np.abs(x) > 0.1 * np.abs(x).max()] ** 2))
gain = lvl(head[int(0.2 * SR):]) / lvl(take)
slot_starts = [12.55, None, 20.21]
for i, (s, e, tempo) in enumerate(SPEC["tail"]):
    y = stretch(cut(take, s, e), tempo) * gain; on, end = onset_end(y)
    rel = words_of(y)
    if i == 1:   # "Mas corre, que é SÓ ATÉ O FIM DO ANO": put "só" on its text (18.97), inside 17.88..20.15
        t_so = next(r[0] for r in rel if r[2].lower().strip(",.!") == "só")
        out = float(np.clip(18.97 - (t_so - on) - 0.02, 17.86, 20.13 - (end - on)))
    else:
        out = slot_starts[i]
    buf.append(y); buf.append(np.zeros(int(0.5 * SR)))
    chunks.append([round(pos + on - 0.02, 3), round(pos + end + 0.06, 3), round(out, 3)])
    words += [[round(pos + max(r[0], on), 3), round(pos + r[1], 3), r[2]] for r in rel]
    print(f"tail {i + 5}: {end - on:.2f}s at {out:.2f} (tempo {tempo})  ", " ".join(r[2] for r in rel))
    pos += len(y) / SR + 0.5
sf.write(f"{MESAS}/vo/narracao_drone.flac", np.concatenate(buf).astype(np.float32), SR)
json.dump(words, open(f"{MESAS}/vo/words_drone.json", "w"), ensure_ascii=False)
cfg = dict(v3c); cfg.update(voice="vo/narracao_drone.flac", words="vo/words_drone.json", chunks=chunks)
json.dump(cfg, open(f"{MESAS}/vo_chunks_drone.json", "w"), ensure_ascii=False, indent=1)
print("chunks", chunks[4:])

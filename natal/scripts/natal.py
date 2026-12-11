#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Montador do vídeo de Natal: junta clipes de IA e takes da câmera (DJI)
com fusões suaves, mesma "cara" de cor e grão, em 4K 16:9.

Uso (a partir da pasta natal/):
  python scripts/natal.py inventario         # mostra o material disponível
  python scripts/natal.py qc                 # folhas de contato dos clipes de IA (clipes_ia/_qc)
  python scripts/natal.py plano              # cria edicao/plano.csv com a ordem dos takes
  python scripts/natal.py render --previa    # prévia rápida em 720p
  python scripts/natal.py render             # vídeo final (sem áudio) em edicao/
  python scripts/natal.py trilha             # música + sininhos, e junta tudo no vídeo final
  python scripts/natal.py tudo               # plano + render + trilha

Requisitos: Python 3.11+ e ffmpeg/ffprobe no PATH. PyYAML é opcional.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
EDICAO = ROOT / "edicao"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".mts", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
PREFIX_CAP = {"ny": "nova_york", "noel": "papai_noel"}
PLAN_FIELDS = ["ordem", "capitulo", "tipo", "arquivo", "inicio_s", "duracao_s", "velocidade", "titulo"]

DEFAULTS = {
    "saida": {"largura": 3840, "altura": 2160, "fps": "auto", "codec": "libx264", "crf": 17,
              "preset": "medium", "duracao_alvo_min": 50, "crossfade_s": 1.5,
              "fade_inicio_s": 2.0, "fade_fim_s": 4.0, "comecar_com": "camera"},
    "mistura": {"max_ia_percent": 40, "max_ia_seguidos": 2, "capitulos": []},
    "ia": {"pasta": "clipes_ia", "nitidez": 0.35, "grao": 4, "interpolar": True},
    "camera": {"pastas": ["footage"], "lut": "", "trecho_min_s": 7, "trecho_max_s": 16,
               "max_trechos_por_arquivo": 4, "pular_inicio_s": 1.0, "pular_fim_s": 1.0, "grao": 2},
    "look": {"saturacao": 1.05, "contraste": 1.03, "brilho": 0.0, "quente": 0.03, "vinheta": False},
    "audio": {"pasta_musicas": "musicas", "crossfade_musica_s": 4, "sinos": True,
              "volume_sinos_db": -16, "lufs": -14},
}


# --------------------------------------------------------------------------- util

def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> None:
    print(f"ERRO: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config() -> dict:
    path = ROOT / "config.toml"
    cfg = DEFAULTS
    if path.exists():
        if tomllib is None:
            die("Python 3.11 ou mais novo é necessário para ler config.toml.")
        with open(path, "rb") as fh:
            cfg = deep_merge(DEFAULTS, tomllib.load(fh))
    return cfg


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def run(cmd: list[str], what: str = "") -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-25:])
        raise RuntimeError(f"ffmpeg falhou {what}:\n{tail}\nComando: {' '.join(cmd)}")


def check_tools() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            die(f"'{tool}' não encontrado no PATH. Instale o ffmpeg (veja o LEIA-ME).")


def filter_path(p: Path) -> str:
    """Escapa um caminho para usar dentro de um filtro do ffmpeg (inclusive no Windows)."""
    s = p.resolve().as_posix().replace("\\", "/")
    s = s.replace(":", r"\:").replace("'", r"\'")
    return f"'{s}'"


def concat_line(p: Path) -> str:
    s = p.resolve().as_posix().replace("'", "'\\''")
    return f"file '{s}'"


def fmt_time(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fps_str(fr: Fraction) -> str:
    return f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator)


# --------------------------------------------------------------------------- probe

_probe_lock = threading.Lock()
_probe_cache: dict | None = None


def _cache_file() -> Path:
    return EDICAO / "probe_cache.json"


def probe(path: Path) -> dict | None:
    global _probe_cache
    st = path.stat()
    key = f"{path.resolve().as_posix()}|{st.st_size}|{int(st.st_mtime)}"
    with _probe_lock:
        if _probe_cache is None:
            try:
                _probe_cache = json.loads(_cache_file().read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _probe_cache = {}
        if key in _probe_cache:
            return _probe_cache[key]
    proc = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                           "-show_format", str(path)], capture_output=True, text=True, errors="replace")
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        return None
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    info = None
    if v:
        def frac(s: str) -> Fraction:
            try:
                n, d = s.split("/")
                return Fraction(int(n), int(d)) if int(d) else Fraction(0)
            except (ValueError, ZeroDivisionError):
                return Fraction(0)
        fa, fr = frac(v.get("avg_frame_rate", "0/1")), frac(v.get("r_frame_rate", "0/1"))
        fps = fa if 0 < fa < 1000 else fr
        rot = 0
        for sd in v.get("side_data_list") or []:
            if "rotation" in sd:
                rot = int(round(float(sd["rotation"])))
        if "rotate" in (v.get("tags") or {}):
            rot = int(v["tags"]["rotate"])
        dur = float(v.get("duration") or (data.get("format") or {}).get("duration") or 0)
        info = {"w": int(v.get("width", 0)), "h": int(v.get("height", 0)),
                "fps": [fps.numerator, fps.denominator], "dur": dur,
                "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
                "trc": v.get("color_transfer"), "prim": v.get("color_primaries"),
                "rot": rot, "audio": any(s.get("codec_type") == "audio" for s in streams)}
    with _probe_lock:
        _probe_cache[key] = info
        EDICAO.mkdir(parents=True, exist_ok=True)
        _cache_file().write_text(json.dumps(_probe_cache), encoding="utf-8")
    return info


def probe_fps(info: dict) -> Fraction:
    n, d = info["fps"]
    return Fraction(n, d) if d else Fraction(30)


def audio_duration(path: Path) -> float:
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                           "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


# --------------------------------------------------------------------------- material

@dataclass
class Item:
    tipo: str            # "ia" ou "camera"
    capitulo: str
    arquivo: str         # relativo a natal/ quando possível
    inicio_s: float      # ponto de entrada na origem
    duracao_s: float     # duração na linha do tempo (já com a velocidade)
    velocidade: float = 1.0
    titulo: str = ""
    prioridade: int = 2
    origem: str = ""     # capítulo de origem (para câmera: pasta) - não vai para o CSV


def chapter_list(cfg: dict) -> list[dict]:
    caps = cfg["mistura"].get("capitulos") or []
    return [c for c in caps if c.get("id")]


def load_roteiro() -> dict:
    """Lê roteiro/cenas.yaml se o PyYAML estiver instalado (opcional)."""
    path = ROOT / "roteiro" / "cenas.yaml"
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {c["id"]: c for c in data.get("cenas", [])}


def ai_folder(cfg: dict) -> Path:
    return resolve(cfg["ia"]["pasta"])


def load_manifest(cfg: dict) -> dict:
    path = ai_folder(cfg) / "manifest.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def list_videos(base: Path) -> list[Path]:
    out = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        parts = p.relative_to(base).parts
        if any(x.startswith((".", "_")) for x in parts):
            continue
        out.append(p)
    return out


def load_ai(cfg: dict) -> list[Item]:
    folder = ai_folder(cfg)
    if not folder.exists():
        return []
    manifest, shots = load_manifest(cfg), load_roteiro()
    order = {sid: i for i, sid in enumerate(shots)}
    items = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS or p.name.startswith((".", "_")):
            continue
        sid = p.stem
        m, s = manifest.get(sid, {}), shots.get(sid, {})
        if m.get("rejeitado"):
            continue
        prefix = sid.split("_")[0]
        cap = m.get("cap") or s.get("cap") or PREFIX_CAP.get(prefix, prefix)
        vel = float(m.get("vel") or s.get("vel") or 1.0)
        info = probe(p)
        if not info or info["dur"] < 2:
            log(f"  aviso: não consegui ler {p.name}, ignorando")
            continue
        dur = (info["dur"] - 0.1) / vel
        it = Item("ia", cap, rel(p), 0.0, round(dur, 3), vel, m.get("titulo") or s.get("titulo", ""),
                  int(m.get("p") or s.get("p") or 2), cap)
        it._ordem = order.get(sid, 10_000)  # type: ignore[attr-defined]
        items.append(it)
    items.sort(key=lambda it: (getattr(it, "_ordem", 10_000), it.arquivo))
    return items


def norm_id(s: str) -> str:
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def load_camera(cfg: dict) -> tuple[list[Item], dict]:
    c = cfg["camera"]
    chapter_ids = {norm_id(ch["id"]) for ch in chapter_list(cfg)}
    items: list[Item] = []
    stats = Counter()
    for folder in c["pastas"]:
        base = resolve(folder)
        if not base.exists():
            continue
        for p in list_videos(base):
            if p.suffix.upper() == ".LRF":
                continue
            parts = p.relative_to(base).parts
            cap = norm_id(parts[0]) if len(parts) > 1 and norm_id(parts[0]) in chapter_ids else "geral"
            info = probe(p)
            if not info:
                stats["ilegiveis"] += 1
                continue
            w, h = info["w"], info["h"]
            if abs(info["rot"]) in (90, 270):
                w, h = h, w
            if h > w:
                stats["verticais"] += 1
                continue
            start = float(c["pular_inicio_s"])
            end = info["dur"] - float(c["pular_fim_s"])
            usable = end - start
            if usable < float(c["trecho_min_s"]):
                stats["curtos"] += 1
                continue
            seg = min(float(c["trecho_max_s"]), usable)
            k = max(1, min(int(c["max_trechos_por_arquivo"]), int(usable // seg)))
            if k == 1:
                starts = [start]
            else:
                gap = (usable - k * seg) / (k - 1)
                starts = [start + i * (seg + gap) for i in range(k)]
            for st in starts:
                items.append(Item("camera", cap, rel(p), round(st, 3), round(seg, 3), 1.0, p.name, 2, cap))
            stats["arquivos"] += 1
    return items, dict(stats)


# --------------------------------------------------------------------------- plano

def select_ai(ai: list[Item], budget: float, D: float, caps_order: list[str]) -> list[Item]:
    total = sum(it.duracao_s - D for it in ai)
    if total <= budget + 1e-6:
        return list(ai)
    by_cap: dict[str, list[Item]] = defaultdict(list)
    for it in ai:
        by_cap[it.capitulo].append(it)
    order = [c for c in caps_order if c in by_cap] + [c for c in by_cap if c not in caps_order]
    chosen, acc = [], 0.0
    for prio in sorted({it.prioridade for it in ai}):
        queues = {c: [it for it in by_cap[c] if it.prioridade == prio] for c in order}
        while any(queues.values()):
            for c in order:
                if not queues[c]:
                    continue
                it = queues[c].pop(0)
                if acc + it.duracao_s - D <= budget + 2.0:
                    chosen.append(it)
                    acc += it.duracao_s - D
    keep = {id(it) for it in chosen}
    return [it for it in ai if id(it) in keep]


def select_camera(cam: list[Item], budget: float, D: float) -> list[Item]:
    sel = list(cam)
    total = sum(it.duracao_s - D for it in sel)
    step = 0
    while sel and total > budget + 1e-6:
        per_file = Counter(it.arquivo for it in sel)
        top, n = per_file.most_common(1)[0]
        if n > 1:
            idxs = [i for i, it in enumerate(sel) if it.arquivo == top]
            victim = idxs[len(idxs) // 2]
        else:
            # todos os arquivos com 1 trecho: remove de forma espaçada
            victim = (2 * step + 1) % len(sel)
            step += 1
        total -= sel[victim].duracao_s - D
        sel.pop(victim)
    return sel


def interleave(ai: list[Item], cam: list[Item], start_with_ai: bool) -> list[Item]:
    if not cam:
        return list(ai)
    if not ai:
        return list(cam)
    q, r = divmod(len(ai), len(cam))
    sizes = [q + 1] * r + [q] * (len(cam) - r)
    seq, k = [], 0
    for i, c in enumerate(cam):
        seq.append(c)
        seq.extend(ai[k:k + sizes[i]])
        k += sizes[i]
    if start_with_ai and seq[0].tipo == "camera":
        first_ai = next(i for i, it in enumerate(seq) if it.tipo == "ia")
        seq.insert(0, seq.pop(first_ai))
    return seq


def max_run(seq: list[Item]) -> int:
    best = cur = 0
    for it in seq:
        cur = cur + 1 if it.tipo == "ia" else 0
        best = max(best, cur)
    return best


def build_plan(cfg: dict) -> list[Item]:
    s, m = cfg["saida"], cfg["mistura"]
    D = float(s["crossfade_s"])
    T = float(s["duracao_alvo_min"]) * 60
    p = max(0.0, min(0.95, float(m["max_ia_percent"]) / 100))
    k = max(1, int(m["max_ia_seguidos"]))
    caps = chapter_list(cfg)
    caps_order = [norm_id(c["id"]) for c in caps]

    ai = load_ai(cfg)
    cam, stats = load_camera(cfg)
    log(f"Material: {len(ai)} clipes de IA, {len(cam)} trechos de câmera "
        f"({stats.get('arquivos', 0)} arquivos; ignorados: {stats.get('verticais', 0)} verticais, "
        f"{stats.get('curtos', 0)} curtos, {stats.get('ilegiveis', 0)} ilegíveis)")
    if not ai and not cam:
        die("nenhum vídeo encontrado. Coloque os clipes em clipes_ia/ e/ou footage/.")

    ai_total = sum(it.duracao_s - D for it in ai)
    cam_total = sum(it.duracao_s - D for it in cam)
    if cam_total <= 0:
        log("  aviso: ainda não há vídeos da câmera; o plano fica só com IA (serve como prévia).")
        ai_budget, cam_budget = min(ai_total, T), 0.0
    else:
        ai_cap = cam_total * p / (1 - p)
        if cam_total + min(ai_total, ai_cap) <= T:
            ai_budget, cam_budget = min(ai_total, ai_cap), cam_total
        else:
            ai_budget = min(ai_total, T * p)
            cam_budget = min(cam_total, T - ai_budget)
    ai_sel = select_ai(ai, ai_budget, D, caps_order)
    cam_sel = select_camera(cam, cam_budget, D)

    # agrupa por capítulo
    ai_by: dict[str, list[Item]] = defaultdict(list)
    for it in ai_sel:
        ai_by[norm_id(it.capitulo)].append(it)
    cam_by: dict[str, list[Item]] = defaultdict(list)
    for it in cam_sel:
        cam_by[norm_id(it.capitulo)].append(it)
    geral = cam_by.pop("geral", [])
    extra_caps = [c for c in list(ai_by) + list(cam_by) if c not in caps_order]
    order = caps_order + sorted(set(extra_caps))
    active = [c for c in order if ai_by.get(c) or cam_by.get(c)]
    if not active and geral:
        active = ["geral"]
        cam_by["geral"] = []

    # distribui os trechos "geral" da câmera: primeiro o mínimo para não juntar IA demais,
    # depois o resto proporcional ao tamanho de cada capítulo (em blocos, mantendo a ordem)
    need = {c: max(0, math.ceil(len(ai_by.get(c, [])) / k) - len(cam_by.get(c, []))) for c in active}
    pool = len(geral)

    def split_by(weights: dict, amount: int) -> dict:
        wsum = sum(weights.values())
        if amount <= 0 or wsum <= 0:
            return {c: 0 for c in weights}
        shares = {c: amount * w / wsum for c, w in weights.items()}
        out = {c: int(v) for c, v in shares.items()}
        for c in sorted(shares, key=lambda c: shares[c] - out[c], reverse=True)[:amount - sum(out.values())]:
            out[c] += 1
        return out

    total_need = sum(need.values())
    if pool <= total_need:
        give = split_by(need, pool)
    else:
        give = dict(need)
        weights = {c: len(ai_by.get(c, [])) + len(cam_by.get(c, [])) + 1 for c in active}
        for c, g in split_by(weights, pool - total_need).items():
            give[c] += g
    idx = 0
    for c in active:
        chunk = geral[idx: idx + give[c]]
        idx += give[c]
        cam_by[c] = cam_by.get(c, []) + chunk

    titles = {norm_id(c["id"]): c.get("titulo", c["id"]) for c in caps}
    plan: list[Item] = []
    first = s.get("comecar_com", "camera") == "ia"
    for ci, c in enumerate(active):
        seq = interleave(ai_by.get(c, []), cam_by.get(c, []), start_with_ai=(first and ci == 0))
        for it in seq:
            it.capitulo = c
        if max_run(seq) > k and cam_sel:
            log(f"  aviso: no capítulo '{titles.get(c, c)}' há {max_run(seq)} clipes de IA seguidos "
                f"(faltam vídeos da câmera para intercalar)")
        plan.extend(seq)
    if max_run(plan) > k and cam_sel:
        log(f"  aviso: há {max_run(plan)} clipes de IA seguidos em algum ponto (limite {k}); "
            f"com mais vídeos da câmera isso se resolve sozinho")
    return plan


def write_plan(cfg: dict, plan: list[Item]) -> Path:
    EDICAO.mkdir(parents=True, exist_ok=True)
    path = EDICAO / "plano.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PLAN_FIELDS)
        w.writeheader()
        for i, it in enumerate(plan, 1):
            w.writerow({"ordem": i, "capitulo": it.capitulo, "tipo": it.tipo, "arquivo": it.arquivo,
                        "inicio_s": f"{it.inicio_s:.3f}", "duracao_s": f"{it.duracao_s:.3f}",
                        "velocidade": f"{it.velocidade:g}", "titulo": it.titulo})
    summarize(cfg, plan, write=True)
    return path


def read_plan() -> list[Item]:
    path = EDICAO / "plano.csv"
    if not path.exists():
        die("edicao/plano.csv não existe. Rode primeiro: python scripts/natal.py plano")
    items = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("arquivo"):
                continue
            items.append(Item(row["tipo"].strip(), row["capitulo"].strip(), row["arquivo"].strip(),
                              float(row["inicio_s"]), float(row["duracao_s"]),
                              float(row.get("velocidade") or 1), row.get("titulo", "")))
    return items


def timeline(cfg: dict, plan: list[Item]) -> tuple[float, list[tuple[str, float]]]:
    D = float(cfg["saida"]["crossfade_s"])
    titles = {norm_id(c["id"]): c.get("titulo", c["id"]) for c in chapter_list(cfg)}
    t, chapters, last = 0.0, [], None
    for i, it in enumerate(plan):
        start = t
        if it.capitulo != last:
            chapters.append((titles.get(it.capitulo, it.capitulo), start))
            last = it.capitulo
        t += it.duracao_s - (D if i < len(plan) - 1 else 0)
    return t, chapters


def summarize(cfg: dict, plan: list[Item], write: bool = False) -> str:
    total, chapters = timeline(cfg, plan)
    D = float(cfg["saida"]["crossfade_s"])
    ai_t = sum(it.duracao_s - D for it in plan if it.tipo == "ia")
    cam_t = sum(it.duracao_s - D for it in plan if it.tipo == "camera")
    pct = 100 * ai_t / max(1e-6, ai_t + cam_t)
    lines = [f"Duração total: {fmt_time(total)}  |  takes: {len(plan)}  |  "
             f"IA: {fmt_time(ai_t)} ({pct:.0f}%)  |  câmera: {fmt_time(cam_t)}  |  "
             f"máx. IA seguidos: {max_run(plan)}", "", "Capítulos (para a descrição do YouTube):"]
    lines += [f"{fmt_time(t)} {name}" for name, t in chapters]
    target = float(cfg["saida"]["duracao_alvo_min"]) * 60
    if total < target - 60:
        lines += ["", f"Faltam ~{fmt_time(target - total)} de material para chegar em "
                      f"{fmt_time(target)} (gere mais clipes de IA ou adicione vídeos da câmera)."]
    text = "\n".join(lines)
    log(text)
    if write:
        (EDICAO / "plano_resumo.txt").write_text(text + "\n", encoding="utf-8")
    return text


# --------------------------------------------------------------------------- render

def output_fps(cfg: dict) -> Fraction:
    val = str(cfg["saida"]["fps"]).strip().lower()
    if val != "auto":
        named = {"23.976": Fraction(24000, 1001), "29.97": Fraction(30000, 1001),
                 "59.94": Fraction(60000, 1001)}
        return named.get(val) or Fraction(val).limit_denominator(1001)
    cam, _ = load_camera(cfg)
    rates = Counter()
    for it in cam:
        info = probe(resolve(it.arquivo))
        if info:
            rates[fps_str(probe_fps(info))] += 1
    if not rates:
        return Fraction(30)
    fr = Fraction(rates.most_common(1)[0][0])
    if fr > 32:  # 50/60 fps da câmera -> 25/30 no vídeo (câmera lenta não é o objetivo aqui)
        fr = fr / 2
    if fr < 20:
        fr = Fraction(30)
    return fr


def encoder_args(cfg: dict, previa: bool, fps: Fraction) -> list[str]:
    s = cfg["saida"]
    codec, crf, preset = s["codec"], int(s["crf"]), s["preset"]
    if previa:
        codec, crf, preset = "libx264", 23, "veryfast"
    if codec == "libx264":
        a = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high"]
    elif codec == "libx265":
        a = ["-c:v", "libx265", "-preset", preset, "-crf", str(crf), "-tag:v", "hvc1",
             "-x265-params", "log-level=error"]
    elif codec in ("h264_nvenc", "hevc_nvenc"):
        a = ["-c:v", codec, "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        a += ["-tag:v", "hvc1"] if codec == "hevc_nvenc" else ["-profile:v", "high"]
    else:
        a = ["-c:v", codec]
    timescale = fps.numerator * 1000 if fps.denominator == 1 else fps.numerator
    return a + ["-r", fps_str(fps), "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-video_track_timescale", str(timescale), "-an"]


def look_filters(cfg: dict, tipo: str, previa: bool) -> list[str]:
    lk = cfg["look"]
    f = []
    sat, con, bri = float(lk["saturacao"]), float(lk["contraste"]), float(lk["brilho"])
    if (sat, con, bri) != (1.0, 1.0, 0.0):
        f.append(f"eq=contrast={con}:saturation={sat}:brightness={bri}")
    w = float(lk["quente"])
    if w:
        f.append(f"colorbalance=rm={w/2:.4f}:bm={-w/2:.4f}:rh={w:.4f}:gh={w/3:.4f}:bh={-w:.4f}")
    if tipo == "ia" and float(cfg["ia"]["nitidez"]) > 0:
        f.append(f"unsharp=lx=5:ly=5:la={float(cfg['ia']['nitidez']):.2f}:cx=5:cy=5:ca=0")
    grain = float(cfg["ia"]["grao"] if tipo == "ia" else cfg["camera"]["grao"])
    if grain > 0:
        f.append(f"noise=c0s={grain:g}:c0f=t")
    if lk.get("vinheta"):
        f.append("vignette=angle=PI/7")
    return f


@dataclass
class Seg:
    item: Item
    src: Path
    info: dict
    n: int           # quadros no total
    nd: int          # quadros da fusão
    fade_in: bool
    fade_out: bool
    key: str
    dir: Path

    @property
    def head(self) -> Path:
        return self.dir / "head.mp4"

    @property
    def body(self) -> Path:
        return self.dir / "body.mp4"

    @property
    def tail(self) -> Path:
        return self.dir / "tail.mp4"


def segment_chain(cfg: dict, seg: Seg, W: int, H: int, fps: Fraction, previa: bool) -> str:
    it, info = seg.item, seg.info
    f = ["setpts=PTS-STARTPTS"]
    trc = info.get("trc")
    if trc in ("arib-std-b67", "smpte2084"):  # HLG/HDR da DJI -> SDR Rec.709
        f.append(f"zscale=tin={trc}:min=bt2020nc:pin=bt2020:t=linear:npl=100,format=gbrpf32le,"
                 "zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
    lut = str(cfg["camera"].get("lut") or "").strip()
    if it.tipo == "camera" and lut:
        lut_path = resolve(lut)
        if not lut_path.exists():
            die(f"LUT não encontrado: {lut_path}")
        f.append(f"lut3d=file={filter_path(lut_path)}:interp=tetrahedral")
    vel = it.velocidade
    if abs(vel - 1) > 1e-3:
        f.append(f"setpts=PTS/{vel:g}")
    src_fps = probe_fps(info) * Fraction(vel).limit_denominator(1000)
    need_interp = abs(float(src_fps) - float(fps)) > 0.01
    if need_interp and it.tipo == "ia" and cfg["ia"]["interpolar"] and not previa:
        f.append(f"minterpolate=fps={fps_str(fps)}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    else:
        f.append(f"fps={fps_str(fps)}")
    f.append(f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1")
    f += look_filters(cfg, it.tipo, previa)
    total_s = seg.n / float(fps)
    if seg.fade_in:
        f.append(f"fade=t=in:st=0:d={float(cfg['saida']['fade_inicio_s']):g}")
    if seg.fade_out:
        fo = float(cfg["saida"]["fade_fim_s"])
        f.append(f"fade=t=out:st={max(0.0, total_s - fo):.3f}:d={fo:g}")
    f.append("format=yuv420p")
    return ",".join(f)


def render_segment(cfg: dict, seg: Seg, W: int, H: int, fps: Fraction, previa: bool, enc: list[str]) -> None:
    if seg.head.exists() and seg.body.exists() and seg.tail.exists():
        return
    seg.dir.mkdir(parents=True, exist_ok=True)
    it = seg.item
    src_needed = seg.n / float(fps) * it.velocidade
    src_t = min(src_needed + 0.5, max(0.1, seg.info["dur"] - it.inicio_s))
    chain = segment_chain(cfg, seg, W, H, fps, previa)
    n, nd = seg.n, seg.nd
    fc = (f"[0:v]{chain},split=3[a][b][c];"
          f"[a]trim=start_frame=0:end_frame={nd},setpts=PTS-STARTPTS[h];"
          f"[b]trim=start_frame={nd}:end_frame={n - nd},setpts=PTS-STARTPTS[m];"
          f"[c]trim=start_frame={n - nd}:end_frame={n},setpts=PTS-STARTPTS[t]")
    tmp = [p.with_suffix(".tmp.mp4") for p in (seg.head, seg.body, seg.tail)]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{it.inicio_s:.3f}",
           "-t", f"{src_t:.3f}", "-i", str(seg.src), "-filter_complex", fc,
           "-map", "[h]", *enc, str(tmp[0]), "-map", "[m]", *enc, str(tmp[1]),
           "-map", "[t]", *enc, str(tmp[2])]
    run(cmd, f"no trecho {it.arquivo} @ {it.inicio_s:.1f}s")
    for t, final in zip(tmp, (seg.head, seg.body, seg.tail)):
        os.replace(t, final)


def render_transition(a: Seg, b: Seg, out: Path, fps: Fraction, enc: list[str]) -> None:
    if out.exists():
        return
    d = a.nd / float(fps)
    fc = (f"[0:v]settb=AVTB,fps={fps_str(fps)}[a];[1:v]settb=AVTB,fps={fps_str(fps)}[b];"
          f"[a][b]xfade=transition=fade:duration={d:.6f}:offset=0,"
          f"trim=end_frame={a.nd},setpts=PTS-STARTPTS,format=yuv420p[v]")
    tmp = out.with_suffix(".tmp.mp4")
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(a.tail), "-i", str(b.head),
         "-filter_complex", fc, "-map", "[v]", *enc, str(tmp)], "na transição")
    os.replace(tmp, out)


def count_frames(path: Path) -> int:
    proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                           "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True)
    try:
        return int(proc.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def render(cfg: dict, previa: bool, jobs: int) -> Path:
    check_tools()
    plan = read_plan()
    if not plan:
        die("o plano está vazio.")
    fps = output_fps(cfg)
    W, H = (1280, 720) if previa else (int(cfg["saida"]["largura"]), int(cfg["saida"]["altura"]))
    D = float(cfg["saida"]["crossfade_s"])
    nd = max(1, round(D * float(fps)))
    enc = encoder_args(cfg, previa, fps)
    tag = "previa" if previa else "final"
    cache = EDICAO / "cache" / tag
    s_cfg = cfg["saida"]
    cfg_sig = json.dumps([cfg["look"], cfg["ia"], cfg["camera"].get("lut"), cfg["camera"].get("grao"),
                          [s_cfg.get(k) for k in ("codec", "crf", "preset", "fade_inicio_s", "fade_fim_s")],
                          W, H, fps_str(fps), enc], sort_keys=True, default=str)

    segs: list[Seg] = []
    for i, it in enumerate(plan):
        src = resolve(it.arquivo)
        if not src.exists():
            die(f"arquivo do plano não existe: {it.arquivo}")
        info = probe(src)
        if not info:
            die(f"não consegui ler: {it.arquivo}")
        n = int(math.floor(it.duracao_s * float(fps) + 1e-6))
        if n < 2 * nd + 2:
            log(f"  aviso: take muito curto ignorado ({it.arquivo}, {it.duracao_s:.1f}s)")
            continue
        segs.append(Seg(it, src, info, n, nd, False, False, "", cache))
    if not segs:
        die("nenhum take utilizável no plano.")
    segs[0].fade_in = True
    segs[-1].fade_out = True
    for s in segs:
        st = s.src.stat()
        raw = json.dumps([asdict(s.item), st.st_size, int(st.st_mtime), s.n, s.nd, s.fade_in,
                          s.fade_out, cfg_sig], sort_keys=True, default=str)
        s.key = hashlib.sha1(raw.encode()).hexdigest()[:16]
        s.dir = cache / s.key

    total_frames = sum(s.n for s in segs) - nd * (len(segs) - 1)
    log(f"Renderizando {len(segs)} takes em {W}x{H} a {float(fps):.3f} fps "
        f"({fmt_time(total_frames / float(fps))}) com {jobs} processo(s) em paralelo...")
    done = [0]
    lock = threading.Lock()

    def work(s: Seg) -> None:
        render_segment(cfg, s, W, H, fps, previa, enc)
        with lock:
            done[0] += 1
            if done[0] % 5 == 0 or done[0] == len(segs):
                log(f"  takes prontos: {done[0]}/{len(segs)}")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(work, segs))

    trans = []
    for a, b in zip(segs, segs[1:]):
        trans.append((a, b, cache / "x" / f"{a.key}_{b.key}.mp4"))
    (cache / "x").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(lambda t: render_transition(t[0], t[1], t[2], fps, enc), trans))
    log("  transições prontas")

    parts = [segs[0].head]
    for i, s in enumerate(segs):
        parts.append(s.body)
        parts.append(trans[i][2] if i < len(trans) else s.tail)
    lst = cache / "concat.txt"
    lst.write_text("\n".join(concat_line(p) for p in parts) + "\n", encoding="utf-8")
    out = EDICAO / f"natal_video_{tag}.mp4"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)], "ao juntar as partes")

    total_s = total_frames / float(fps)
    total_t, chapters = timeline(cfg, [s.item for s in segs])
    info = {"arquivo": rel(out), "duracao_s": round(total_s, 3), "fps": fps_str(fps),
            "resolucao": f"{W}x{H}", "takes": len(segs),
            "capitulos": [{"titulo": n, "inicio_s": round(t, 3)} for n, t in chapters]}
    (EDICAO / f"render_{tag}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    got = count_frames(out)
    if got > 0 and abs(got - total_frames) > 2:
        log(f"  aviso: esperava {total_frames} quadros e o arquivo tem {got}")
    log(f"Vídeo pronto: {out} ({fmt_time(total_s)})")
    return out


# --------------------------------------------------------------------------- áudio

def build_audio(cfg: dict, previa: bool) -> Path | None:
    check_tools()
    tag = "previa" if previa else "final"
    info_path = EDICAO / f"render_{tag}.json"
    if not info_path.exists():
        die(f"rode antes: python scripts/natal.py render{' --previa' if previa else ''}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    video = resolve(info["arquivo"])
    T = float(info["duracao_s"])
    a = cfg["audio"]
    mus_dir = resolve(a["pasta_musicas"])
    tracks = sorted(p for p in mus_dir.glob("*") if p.suffix.lower() in AUDIO_EXTS) if mus_dir.exists() else []
    bells_dir = ROOT / "audio" / "sinos"
    bells = sorted(bells_dir.glob("*.wav")) if a.get("sinos") else []
    if not tracks and not bells:
        log("Sem músicas em musicas/ e sem sinos: o vídeo fica sem áudio.")
        return None

    inputs: list[str] = []
    fc: list[str] = []
    mix_inputs: list[str] = []
    xf = float(a["crossfade_musica_s"])
    if tracks:
        durs = [audio_duration(t) for t in tracks]
        seq, acc, i = [], 0.0, 0
        while acc < T + 5 and i < 2000:
            j = i % len(tracks)
            if durs[j] > 2 * xf:
                seq.append(tracks[j])
                acc += durs[j] - xf
            i += 1
        for t in seq:
            inputs += ["-i", str(t)]
        labels = [f"[{k}:a]aformat=sample_rates=48000:channel_layouts=stereo[m{k}]" for k in range(len(seq))]
        fc += labels
        cur = "m0"
        for k in range(1, len(seq)):
            fc.append(f"[{cur}][m{k}]acrossfade=d={xf:g}:c1=tri:c2=tri[mx{k}]")
            cur = f"mx{k}"
        fc.append(f"[{cur}]atrim=start=0:end={T:.3f},afade=t=in:d=2,"
                  f"afade=t=out:st={max(0, T - 6):.3f}:d=6[music]")
        mix_inputs.append("[music]")
        log(f"Trilha: {len(tracks)} música(s), em sequência até cobrir {fmt_time(T)}")
    if bells:
        times = [0.8] + [c["inicio_s"] + 0.3 for c in info["capitulos"][1:]]
        base = len(inputs) // 2
        for n, t in enumerate(times):
            inputs += ["-i", str(bells[n % len(bells)])]
            ms = int(t * 1000)
            fc.append(f"[{base + n}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                      f"adelay={ms}|{ms},volume={float(a['volume_sinos_db']):g}dB[b{n}]")
        bl = "".join(f"[b{n}]" for n in range(len(times)))
        fc.append(f"{bl}amix=inputs={len(times)}:normalize=0:duration=longest,"
                  f"apad=whole_dur={T:.3f},atrim=start=0:end={T:.3f}[bells]")
        mix_inputs.append("[bells]")
        log(f"Sininhos: {len(times)} (um no início e um em cada virada de capítulo)")
    if len(mix_inputs) == 2:
        fc.append(f"[music][bells]amix=inputs=2:normalize=0:duration=first[pre]")
    else:
        fc.append(f"{mix_inputs[0]}anull[pre]")
    if tracks:
        fc.append(f"[pre]loudnorm=I={float(a['lufs']):g}:TP=-1.5:LRA=11,aresample=48000[out]")
    else:
        fc.append("[pre]alimiter=limit=0.89,aresample=48000[out]")
    stem = EDICAO / ("trilha.wav" if tracks else "sinos_stem.wav")
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", ";".join(fc),
         "-map", "[out]", "-c:a", "pcm_s16le", str(stem)], "ao montar a trilha")
    log(f"Áudio pronto: {stem}")
    if not tracks:
        log("Sem músicas: salvei só os sininhos (sinos_stem.wav) para você colocar no editor junto da música.")
        return None
    out = EDICAO / f"natal_{tag}_com_audio.mp4"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-i", str(stem),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-shortest",
         "-movflags", "+faststart", str(out)], "ao juntar vídeo e áudio")
    log(f"Vídeo com áudio: {out}")
    return out


# --------------------------------------------------------------------------- qc / inventário

def contact_sheets(cfg: dict) -> None:
    check_tools()
    folder = ai_folder(cfg)
    outdir = folder / "_qc"
    outdir.mkdir(parents=True, exist_ok=True)
    clips = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS
             and not p.name.startswith((".", "_"))] if folder.exists() else []
    for p in clips:
        out = outdir / f"{p.stem}.jpg"
        if out.exists() and out.stat().st_mtime >= p.stat().st_mtime:
            continue
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(p), "-vf",
             "fps=1/2,scale=640:-2,tile=4x1:padding=4:color=black", "-frames:v", "1", "-q:v", "3", str(out)],
            f"na folha de contato de {p.name}")
    log(f"{len(clips)} folhas de contato em {outdir}")


def inventory(cfg: dict) -> None:
    check_tools()
    D = float(cfg["saida"]["crossfade_s"])
    ai = load_ai(cfg)
    cam, stats = load_camera(cfg)
    by = defaultdict(lambda: [0, 0.0, 0, 0.0])
    for it in ai:
        by[it.capitulo][0] += 1
        by[it.capitulo][1] += it.duracao_s - D
    for it in cam:
        by[it.capitulo][2] += 1
        by[it.capitulo][3] += it.duracao_s - D
    log(f"{'capítulo':<14} {'IA':>4} {'tempo IA':>9} {'câmera':>7} {'tempo câm.':>10}")
    for c, (na, ta, nc, tc) in sorted(by.items()):
        log(f"{c:<14} {na:>4} {fmt_time(ta):>9} {nc:>7} {fmt_time(tc):>10}")
    ta = sum(v[1] for v in by.values())
    tc = sum(v[3] for v in by.values())
    log(f"{'TOTAL':<14} {len(ai):>4} {fmt_time(ta):>9} {len(cam):>7} {fmt_time(tc):>10}")
    if stats:
        log(f"Câmera: {stats}")


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="Montador do vídeo de Natal (IA + câmera)")
    ap.add_argument("comando", choices=["inventario", "qc", "plano", "render", "trilha", "tudo"])
    ap.add_argument("--previa", action="store_true", help="versão rápida em 720p para conferir")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="quantos takes renderizar ao mesmo tempo")
    args = ap.parse_args()
    cfg = load_config()
    if args.comando == "inventario":
        inventory(cfg)
    elif args.comando == "qc":
        contact_sheets(cfg)
    elif args.comando == "plano":
        check_tools()
        path = write_plan(cfg, build_plan(cfg))
        log(f"\nPlano salvo em {path} (pode reordenar/apagar linhas antes do render).")
    elif args.comando == "render":
        render(cfg, args.previa, args.jobs)
    elif args.comando == "trilha":
        build_audio(cfg, args.previa)
    elif args.comando == "tudo":
        check_tools()
        write_plan(cfg, build_plan(cfg))
        render(cfg, args.previa, args.jobs)
        build_audio(cfg, args.previa)


if __name__ == "__main__":
    main()

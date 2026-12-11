#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera os clipes de IA do roteiro (roteiro/cenas.yaml) com o Google Veo.

Exemplos (a partir da pasta natal/):
  python scripts/gerar_veo.py --estimar                 # só calcula quantos clipes e o custo aproximado
  python scripts/gerar_veo.py --prioridade 1            # piloto (1 cena por capítulo)
  python scripts/gerar_veo.py --prioridade 2 --limite 40
  python scripts/gerar_veo.py --ids alpes_03,ny_02      # cenas específicas
  python scripts/gerar_veo.py --ids mercado_07 --refazer  # gera de novo (outra semente)
  python scripts/gerar_veo.py --rejeitar mercado_07     # marca como reprovado (sai da montagem)
  python scripts/gerar_veo.py --listar-modelos

Chave: variável de ambiente GOOGLE_API_KEY (chave do Google Cloud com a API Vertex AI ativa).
Na sessão de nuvem do Claude a chave é injetada pela rede e não precisa estar no ambiente.

Backends:
  vertex  (padrão) Google Cloud / Vertex AI (aiplatform.googleapis.com) com chave de API
  gemini  API do Google AI Studio (generativelanguage.googleapis.com), se a sua conta ainda tiver Veo
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_KEY = "AIzaSy-chave-injetada-pela-rede-0000000"
_lock = threading.Lock()


def log(msg: str) -> None:
    print(msg, flush=True)


def load_config() -> dict:
    path = ROOT / "config.toml"
    if tomllib is None or not path.exists():
        return {}
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_roteiro() -> dict:
    try:
        import yaml  # type: ignore
    except ImportError:
        sys.exit("Instale o PyYAML: pip install pyyaml")
    return yaml.safe_load((ROOT / "roteiro" / "cenas.yaml").read_text(encoding="utf-8"))


def out_dir(cfg: dict) -> Path:
    p = Path((cfg.get("ia") or {}).get("pasta", "clipes_ia"))
    return p if p.is_absolute() else ROOT / p


def manifest_path(cfg: dict) -> Path:
    return out_dir(cfg) / "manifest.json"


def load_manifest(cfg: dict) -> dict:
    try:
        return json.loads(manifest_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_manifest(cfg: dict, data: dict) -> None:
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def update_manifest(cfg: dict, sid: str, **fields) -> None:
    with _lock:
        data = load_manifest(cfg)
        entry = data.get(sid, {})
        entry.update(fields)
        data[sid] = entry
        save_manifest(cfg, data)


def api_key() -> str:
    for var in ("GOOGLE_API_KEY", "VEO_API_KEY", "GEMINI_API_KEY"):
        if os.environ.get(var):
            return os.environ[var].strip()
    return PLACEHOLDER_KEY  # sessão de nuvem: a rede substitui pela chave real


def seed_for(sid: str, attempt: int) -> int:
    return int(hashlib.sha1(f"{sid}#{attempt}".encode()).hexdigest()[:8], 16) % 2_000_000_000


# --------------------------------------------------------------------------- backends

def gen_vertex(model: str, prompt: str, negative: str, res: str, dur: int, seed: int,
               lossless: bool) -> bytes:
    from google import genai  # pip install google-genai
    from google.genai import types

    client = genai.Client(enterprise=True, api_key=api_key())
    cfg = dict(number_of_videos=1, duration_seconds=dur, aspect_ratio="16:9", resolution=res,
               negative_prompt=negative, generate_audio=False, person_generation="allow_adult",
               seed=seed)
    if lossless:
        cfg["compression_quality"] = types.VideoCompressionQuality.LOSSLESS
    op = client.models.generate_videos(model=model, source=types.GenerateVideosSource(prompt=prompt),
                                       config=types.GenerateVideosConfig(**cfg))
    t0 = time.time()
    while not op.done:
        if time.time() - t0 > 900:
            raise TimeoutError("geração passou de 15 minutos")
        time.sleep(12)
        op = client.operations.get(op)
    if op.error:
        raise RuntimeError(f"erro da API: {op.error}")
    resp = op.response or op.result
    vids = getattr(resp, "generated_videos", None) or []
    if not vids:
        reasons = getattr(resp, "rai_media_filtered_reasons", None)
        raise RuntimeError(f"vídeo bloqueado pelo filtro de segurança: {reasons}")
    video = vids[0].video
    if getattr(video, "video_bytes", None):
        return video.video_bytes
    if getattr(video, "uri", None) and video.uri.startswith("http"):
        req = urllib.request.Request(video.uri, headers={"x-goog-api-key": api_key()})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()
    raise RuntimeError(f"resposta sem o arquivo do vídeo (uri={getattr(video, 'uri', None)})")


def _http(method: str, url: str, body: dict | None = None, raw: bool = False, timeout: int = 120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "x-goog-api-key": api_key(), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = r.read()
    return payload if raw else json.loads(payload or b"{}")


def gen_gemini(model: str, prompt: str, negative: str, res: str, dur: int, seed: int,
               lossless: bool) -> bytes:
    base = "https://generativelanguage.googleapis.com/v1beta"
    params = {"aspectRatio": "16:9", "resolution": res, "durationSeconds": dur,
              "negativePrompt": negative, "personGeneration": "allow_all", "seed": seed}
    op = _http("POST", f"{base}/models/{model}:predictLongRunning",
               {"instances": [{"prompt": prompt}], "parameters": params})
    name = op["name"]
    t0 = time.time()
    while not op.get("done"):
        if time.time() - t0 > 900:
            raise TimeoutError("geração passou de 15 minutos")
        time.sleep(12)
        op = _http("GET", f"{base}/{name}")
    if "error" in op:
        raise RuntimeError(f"erro da API: {op['error']}")
    resp = op.get("response", {})
    gvr = resp.get("generateVideoResponse", resp)
    samples = gvr.get("generatedSamples") or gvr.get("generatedVideos") or []
    if not samples:
        raise RuntimeError(f"vídeo bloqueado ou vazio: {json.dumps(gvr)[:400]}")
    video = samples[0].get("video", {})
    if video.get("bytesBase64Encoded"):
        return base64.b64decode(video["bytesBase64Encoded"])
    return _http("GET", video["uri"], raw=True, timeout=300)


BACKENDS = {"vertex": gen_vertex, "gemini": gen_gemini}


# --------------------------------------------------------------------------- trabalho

def contact_sheet(clip: Path) -> None:
    if not shutil.which("ffmpeg"):
        return
    qc = clip.parent / "_qc"
    qc.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip), "-vf",
                    "fps=1/2,scale=640:-2,tile=4x1:padding=4:color=black", "-frames:v", "1",
                    "-q:v", "3", str(qc / f"{clip.stem}.jpg")], check=False)


def generate_one(cfg: dict, args, scene: dict, base_style: str, negative: str) -> str:
    sid = scene["id"]
    folder = out_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(cfg)
    attempt = int(manifest.get(sid, {}).get("tentativas", 0)) + 1
    seed = seed_for(sid, attempt)
    prompt = " ".join(scene["prompt"].split()) + " " + " ".join(base_style.split())
    fn = BACKENDS[args.backend]
    last_err = None
    for retry in range(4):
        try:
            t0 = time.time()
            data = fn(args.modelo, prompt, " ".join(negative.split()), args.resolucao,
                      args.duracao, seed, args.lossless)
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    msg = f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}"
                except Exception:  # noqa: BLE001
                    msg = f"HTTP {exc.code}"
            transient = any(x in msg for x in ("429", "RESOURCE_EXHAUSTED", "503", "500", "UNAVAILABLE",
                                                "timed out", "Timeout", "Connection"))
            if "filtro de segurança" in msg or not transient:
                update_manifest(cfg, sid, status="erro", erro=msg[:600], tentativas=attempt)
                return f"ERRO {sid}: {msg[:300]}"
            wait = 30 * (retry + 1)
            log(f"  {sid}: falha temporária ({msg[:120]}), tentando de novo em {wait}s")
            time.sleep(wait)
    else:
        update_manifest(cfg, sid, status="erro", erro=str(last_err)[:600], tentativas=attempt)
        return f"ERRO {sid}: {last_err}"

    clip = folder / f"{sid}.mp4"
    if clip.exists():
        old = folder / "_anteriores"
        old.mkdir(exist_ok=True)
        os.replace(clip, old / f"{sid}__t{attempt - 1}.mp4")
    clip.write_bytes(data)
    contact_sheet(clip)
    update_manifest(cfg, sid, status="ok", rejeitado=False, cap=scene["cap"], p=scene.get("p", 2),
                    vel=scene.get("vel", 1.0), titulo=scene.get("titulo", ""), modelo=args.modelo,
                    resolucao=args.resolucao, duracao_s=args.duracao, seed=seed, tentativas=attempt,
                    backend=args.backend, gerado_em=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    segundos_gerando=round(time.time() - t0), erro="")
    return f"ok  {sid} ({len(data) / 1e6:.1f} MB, {time.time() - t0:.0f}s)"


def main() -> None:
    cfg = load_config()
    g = cfg.get("geracao") or {}
    ap = argparse.ArgumentParser(description="Gera os clipes de IA do roteiro com o Google Veo")
    ap.add_argument("--prioridade", type=int, default=1, help="gera cenas com prioridade até este número")
    ap.add_argument("--capitulos", default="", help="lista separada por vírgula (ex.: mercado,alpes)")
    ap.add_argument("--ids", default="", help="cenas específicas, separadas por vírgula")
    ap.add_argument("--limite", type=int, default=0, help="no máximo N clipes nesta rodada")
    ap.add_argument("--refazer", action="store_true", help="gera de novo mesmo se já existir")
    ap.add_argument("--rejeitar", default="", help="marca cenas como reprovadas (saem da montagem)")
    ap.add_argument("--aprovar", default="", help="desfaz a reprovação")
    ap.add_argument("--estimar", action="store_true", help="só mostra quantidade e custo aproximado")
    ap.add_argument("--listar-modelos", action="store_true")
    ap.add_argument("--modelo", default=g.get("modelo", "veo-3.1-fast-generate-001"))
    ap.add_argument("--resolucao", default=g.get("resolucao", "1080p"), choices=["720p", "1080p", "4k"])
    ap.add_argument("--duracao", type=int, default=int(g.get("duracao_s", 8)))
    ap.add_argument("--paralelo", type=int, default=int(g.get("paralelo", 2)))
    ap.add_argument("--backend", default="vertex", choices=sorted(BACKENDS))
    ap.add_argument("--lossless", action="store_true", help="pede o arquivo sem compressão (maior)")
    args = ap.parse_args()

    for flag, value in (("rejeitar", True), ("aprovar", False)):
        ids = [x.strip() for x in getattr(args, flag).split(",") if x.strip()]
        for sid in ids:
            update_manifest(cfg, sid, rejeitado=value)
            log(f"{sid}: {'reprovado' if value else 'aprovado'}")
        if ids:
            return

    if args.listar_modelos:
        from google import genai
        client = genai.Client(enterprise=(args.backend == "vertex"), api_key=api_key())
        for m in client.models.list():
            if "veo" in (m.name or "").lower():
                log(m.name)
        return

    data = load_roteiro()
    scenes = data["cenas"]
    manifest = load_manifest(cfg)
    ids = {x.strip() for x in args.ids.split(",") if x.strip()}
    caps = {x.strip() for x in args.capitulos.split(",") if x.strip()}
    todo = []
    for sc in scenes:
        if ids and sc["id"] not in ids:
            continue
        if not ids and int(sc.get("p", 2)) > args.prioridade:
            continue
        if caps and sc["cap"] not in caps:
            continue
        done = manifest.get(sc["id"], {}).get("status") == "ok" and (out_dir(cfg) / f"{sc['id']}.mp4").exists()
        if done and not args.refazer:
            continue
        todo.append(sc)
    if args.limite:
        todo = todo[: args.limite]

    price = float((g.get("precos") or {}).get(args.modelo, 0) or 0)
    secs = len(todo) * args.duracao
    log(f"{len(todo)} clipe(s) para gerar = {secs} s de vídeo com {args.modelo} em {args.resolucao}"
        + (f" (~US$ {secs * price:.2f}, preço aproximado)" if price else ""))
    if args.estimar or not todo:
        return

    with ThreadPoolExecutor(max_workers=max(1, args.paralelo)) as ex:
        futures = [ex.submit(generate_one, cfg, args, sc, data["estilo_base"], data["negativo"]) for sc in todo]
        for f in futures:
            log(f.result())


if __name__ == "__main__":
    main()

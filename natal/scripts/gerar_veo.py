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

Chave: variável de ambiente GOOGLE_API_KEY (ou GEMINI_API_KEY).
Na sessão de nuvem do Claude a chave é injetada pela rede e não precisa estar no ambiente.

Backends (config.toml, [geracao] backend, ou --backend):
  gemini  (padrão) chave do Google AI Studio (generativelanguage.googleapis.com), conta com faturamento
  vertex  chave do Google Cloud com a Vertex AI ativada (aiplatform.googleapis.com), usa: pip install google-genai

Modelo: "veo-3.1", "veo-3.1-fast" ou "veo-3.1-lite"; o script procura o nome exato disponível na chave.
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
GEMINI_BASE = os.environ.get("VEO_GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")
FAMILIAS = ("veo-3.1-lite", "veo-3.1-fast", "veo-3.1")
PRECO_CHAVE = {"veo-3.1-lite": "lite", "veo-3.1-fast": "fast", "veo-3.1": "standard"}
_lock = threading.Lock()
_AJUSTES: dict = {}   # parâmetros que a API recusou uma vez (vale para os próximos pedidos)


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


class ApiError(RuntimeError):
    def __init__(self, code: int, text: str):
        super().__init__(f"HTTP {code}: {text[:500]}")
        self.code, self.text = code, text


def _http(method: str, url: str, body: dict | None = None, raw: bool = False, timeout: int = 120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "x-goog-api-key": api_key(), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
    except urllib.error.HTTPError as exc:
        try:
            text = exc.read().decode(errors="replace")
        except Exception:  # noqa: BLE001
            text = ""
        raise ApiError(exc.code, text) from None
    return payload if raw else json.loads(payload or b"{}")


def familia(model: str) -> str:
    name = model.split("/")[-1]
    for fam in FAMILIAS:
        if name == fam or name.startswith(fam + "-generate"):
            return fam
    return name


def preco_por_segundo(g: dict, model: str, res: str) -> float:
    entry = (g.get("precos") or {}).get(PRECO_CHAVE.get(familia(model), model))
    if isinstance(entry, dict):
        return float(entry.get(res) or 0)
    return float(entry or 0)


def listar_modelos_gemini() -> list[str]:
    names, token = [], ""
    while True:
        r = _http("GET", f"{GEMINI_BASE}/models?pageSize=1000" + (f"&pageToken={token}" if token else ""))
        names += [m.get("name", "").split("/", 1)[-1] for m in r.get("models", [])]
        token = r.get("nextPageToken") or ""
        if not token:
            return names


def resolver_modelo(backend: str, model: str) -> str:
    """Troca a família (ex.: veo-3.1-fast) pelo nome exato que a chave oferece."""
    fam = familia(model)
    if backend == "vertex":
        return model if "-generate" in model else f"{fam}-generate-001"
    try:
        names = listar_modelos_gemini()
    except Exception as exc:  # noqa: BLE001
        log(f"(não consegui listar os modelos: {str(exc)[:200]})")
        return model if "-generate" in model else f"{fam}-generate-preview"
    if model in names:
        return model
    cands = [n for n in names if n.startswith(fam + "-generate")]
    if not cands:
        veo = ", ".join(n for n in names if "veo" in n) or "nenhum"
        sys.exit(f"A chave não oferece o modelo {fam}. Modelos Veo disponíveis: {veo}")
    ga = sorted((n for n in cands if "preview" not in n), reverse=True)
    pv = sorted((n for n in cands if "preview" in n), reverse=True)
    return (ga or pv)[0]


def gen_gemini(model: str, prompt: str, negative: str, res: str, dur: int, seed: int,
               lossless: bool) -> bytes:
    base = GEMINI_BASE
    params = {"aspectRatio": "16:9", "resolution": res, "durationSeconds": dur,
              "negativePrompt": negative, "personGeneration": "allow_all", "seed": seed}
    params.update(_AJUSTES)
    for key, value in list(params.items()):
        if value is None:
            params.pop(key)
    body = {"instances": [{"prompt": prompt}], "parameters": params}
    for _ in range(3):
        try:
            op = _http("POST", f"{base}/models/{model}:predictLongRunning", body)
            break
        except ApiError as exc:
            low = exc.text.lower()
            if exc.code == 400 and "person" in low and params.get("personGeneration") == "allow_all":
                params["personGeneration"] = _AJUSTES["personGeneration"] = "allow_adult"
            elif exc.code == 400 and "seed" in low and "seed" in params:
                params.pop("seed")
                _AJUSTES["seed"] = None
            else:
                raise
    else:
        raise RuntimeError("a API recusou os parâmetros do pedido")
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
    ap.add_argument("--modelo", default=g.get("modelo", "veo-3.1-fast"),
                    help="veo-3.1 | veo-3.1-fast | veo-3.1-lite (ou o nome completo)")
    ap.add_argument("--resolucao", default=g.get("resolucao", "1080p"), choices=["720p", "1080p", "4k"])
    ap.add_argument("--duracao", type=int, default=int(g.get("duracao_s", 8)))
    ap.add_argument("--paralelo", type=int, default=int(g.get("paralelo", 2)))
    ap.add_argument("--backend", default=g.get("backend", "gemini"), choices=sorted(BACKENDS))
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
        if args.backend == "gemini":
            names = listar_modelos_gemini()
        else:
            from google import genai
            names = [m.name or "" for m in genai.Client(enterprise=True, api_key=api_key()).models.list()]
        for n in names:
            if "veo" in n.lower():
                log(n)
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

    price = preco_por_segundo(g, args.modelo, args.resolucao)
    secs = len(todo) * args.duracao
    log(f"{len(todo)} clipe(s) para gerar = {secs} s de vídeo com {args.modelo} em {args.resolucao}"
        + (f" (~US$ {secs * price:.2f}, preço aproximado)" if price else ""))
    if args.estimar or not todo:
        return
    args.modelo = resolver_modelo(args.backend, args.modelo)
    log(f"Modelo: {args.modelo} (backend {args.backend})")

    with ThreadPoolExecutor(max_workers=max(1, args.paralelo)) as ex:
        futures = [ex.submit(generate_one, cfg, args, sc, data["estilo_base"], data["negativo"]) for sc in todo]
        for f in futures:
            log(f.result())


if __name__ == "__main__":
    main()

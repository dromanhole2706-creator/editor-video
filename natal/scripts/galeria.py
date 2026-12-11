#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monta uma galeria leve dos clipes de IA para revisar pelo celular.

  python scripts/galeria.py            # cria edicao/galeria/ (index.html + prévias 540p + capas)

Cada clipe vira uma prévia MP4 pequena (sem áudio) e uma capa JPG. A página mostra os clipes
por capítulo; quem revisa marca "reprovar" e copia a lista para mandar no chat.
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import natal  # noqa: E402  (reaproveita leitura de config, manifesto e roteiro)

OUT = ROOT / "edicao" / "galeria"


def build() -> Path:
    cfg = natal.load_config()
    folder = natal.ai_folder(cfg)
    manifest = natal.load_manifest(cfg)
    shots = natal.load_roteiro()
    titles = {natal.norm_id(c["id"]): c.get("titulo", c["id"]) for c in natal.chapter_list(cfg)}
    order = [natal.norm_id(c["id"]) for c in natal.chapter_list(cfg)]
    (OUT / "v").mkdir(parents=True, exist_ok=True)
    (OUT / "c").mkdir(parents=True, exist_ok=True)
    items = []
    clips = sorted(p for p in folder.glob("*.mp4") if not p.name.startswith((".", "_")))
    for p in clips:
        sid = p.stem
        m, s = manifest.get(sid, {}), shots.get(sid, {})
        prefix = sid.split("_")[0]
        cap = m.get("cap") or s.get("cap") or natal.PREFIX_CAP.get(prefix, prefix)
        prev, cover = OUT / "v" / f"{sid}.mp4", OUT / "c" / f"{sid}.jpg"
        if not prev.exists() or prev.stat().st_mtime < p.stat().st_mtime:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(p), "-an",
                            "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "slow", "-crf", "27",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(prev)], check=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "3", "-i", str(p),
                            "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "4", str(cover)], check=True)
        items.append({"id": sid, "cap": cap, "capt": titles.get(cap, cap),
                      "titulo": m.get("titulo") or s.get("titulo", ""), "prompt": " ".join(s.get("prompt", "").split()),
                      "vel": m.get("vel") or s.get("vel") or 1, "rej": bool(m.get("rejeitado"))})
    items.sort(key=lambda it: (order.index(it["cap"]) if it["cap"] in order else 99, it["id"]))
    page = TEMPLATE.replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    page = page.replace("__COUNT__", str(len(items)))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Galeria: {len(items)} clipes, {size / 1e6:.1f} MB em {OUT}")
    return OUT


TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clipes de IA do vídeo de Natal</title>
<meta name="claude:search" content="Galeria para revisar clipes de vídeo de Natal gerados por IA, organizados por capítulo: mercados de Natal, Alpes, Noruega, Nova York e outros. Cada clipe toca em loop com o título da cena; quem revisa marca os reprovados e copia a lista. Visual noturno com dourado e vermelho, como uma vitrine de Natal.">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#10141c;--card:#18202c;--ink:#f3ecdf;--mut:#b9b0a2;--gold:#e8b65a;--red:#c8323c}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Figtree,system-ui,sans-serif;overflow-x:clip}
header{padding:28px 16px 18px;background:radial-gradient(120% 140% at 20% 0%,#3a1a1e 0%,#10141c 60%);border-bottom:1px solid #2a3240}
.w{max-width:1240px;margin:0 auto}
h1{font:600 clamp(30px,5vw,48px)/1.05 Fraunces,Georgia,serif;margin:0 0 8px;color:var(--gold)}
p{margin:0;color:var(--mut);max-width:70ch}
nav{display:flex;gap:8px;overflow-x:auto;padding:14px 16px;position:sticky;top:0;background:var(--bg);z-index:2;border-bottom:1px solid #222a36}
nav button{flex:none;min-height:44px;padding:0 16px;border-radius:22px;border:1px solid #3a4352;background:#1b2330;color:var(--ink);font:600 15px Figtree,sans-serif;cursor:pointer}
nav button[aria-pressed=true]{background:var(--gold);color:#1a1206;border-color:var(--gold)}
main{padding:16px}
section h2{font:600 24px/1.1 Fraunces,Georgia,serif;margin:22px 0 12px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,320px),1fr));gap:14px}
.c{background:var(--card);border-radius:12px;overflow:hidden;border:1px solid #263041}
.c.rej{outline:2px solid var(--red);opacity:.72}
video{display:block;width:100%;aspect-ratio:16/9;background:#000;object-fit:cover}
.b{padding:10px 12px 12px}
.t{font-weight:600}
.m{font-size:13px;color:var(--mut)}
details{margin-top:6px;font-size:13px;color:var(--mut)}
label{display:flex;align-items:center;gap:8px;min-height:44px;margin-top:4px;cursor:pointer;font-weight:600}
input[type=checkbox]{width:22px;height:22px;accent-color:var(--red)}
.bar{position:sticky;bottom:0;display:flex;gap:10px;align-items:center;justify-content:space-between;padding:12px 16px;background:#0b0e14;border-top:1px solid #2a3240}
.bar button{min-height:44px;padding:0 18px;border-radius:8px;border:0;background:var(--red);color:#fff;font:600 15px Figtree,sans-serif;cursor:pointer}
:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
</style></head><body>
<header><div class="w"><h1>Clipes de IA do vídeo de Natal</h1>
<p>__COUNT__ clipes. Toque para assistir. Marque "reprovar" nos que não ficaram bons e use o botão de copiar para mandar a lista no chat; eu gero de novo.</p></div></header>
<nav id="nav" aria-label="Capítulos"></nav>
<main class="w" id="list"></main>
<div class="bar"><span id="n">Nenhum reprovado</span><button id="copy" type="button">Copiar lista</button></div>
<script>
{
const data=__DATA__;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let rej=new Set(data.filter(d=>d.rej).map(d=>d.id));
try{JSON.parse(localStorage.getItem('rej')||'[]').forEach(i=>rej.add(i))}catch(e){}
const caps=[...new Map(data.map(d=>[d.cap,d.capt])).entries()];
let cur='todos';
const nav=document.getElementById('nav'),list=document.getElementById('list');
function drawNav(){nav.innerHTML=[['todos','Todos'],...caps].map(([k,v])=>`<button type="button" data-k="${esc(k)}" aria-pressed="${k===cur}">${esc(v)}</button>`).join('')}
function card(d){return `<article class="c${rej.has(d.id)?' rej':''}" data-id="${esc(d.id)}"><video src="v/${esc(d.id)}.mp4" poster="c/${esc(d.id)}.jpg" controls loop muted playsinline preload="none"></video><div class="b"><div class="t">${esc(d.titulo)}</div><div class="m">${esc(d.id)} · velocidade ${esc(d.vel)}x</div><details><summary>Descrição usada</summary>${esc(d.prompt)}</details><label><input type="checkbox" ${rej.has(d.id)?'checked':''} data-id="${esc(d.id)}"> Reprovar</label></div></article>`}
function draw(){const show=caps.filter(([k])=>cur==='todos'||k===cur);list.innerHTML=show.map(([k,v])=>`<section><h2>${esc(v)}</h2><div class="g">${data.filter(d=>d.cap===k).map(card).join('')}</div></section>`).join('');count()}
function count(){document.getElementById('n').textContent=rej.size?`${rej.size} reprovado(s)`:'Nenhum reprovado'}
nav.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;cur=b.dataset.k;drawNav();draw()});
list.addEventListener('change',e=>{const id=e.target.dataset.id;if(!id)return;e.target.checked?rej.add(id):rej.delete(id);e.target.closest('.c').classList.toggle('rej',e.target.checked);try{localStorage.setItem('rej',JSON.stringify([...rej]))}catch(x){}count()});
document.getElementById('copy').addEventListener('click',async()=>{const txt=rej.size?'Reprovar: '+[...rej].join(', '):'Todos aprovados';try{await navigator.clipboard.writeText(txt);document.getElementById('n').textContent='Copiado: '+txt}catch(x){document.getElementById('n').textContent=txt}});
drawNav();draw();
}
</script></body></html>
"""

if __name__ == "__main__":
    build()

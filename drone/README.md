# Voo de drone até a loja (formato "você que é de [cidade]")

O vídeo abre com um voo em 3D sobre a cidade real do cliente, usando imagem de satélite e relevo
verdadeiros. Um pin com a marca cai sobre a loja e a câmera mergulha nele. Depois do flash, o vídeo
entra na loja e segue com a oferta.

Primeiro teste: Catanduva / MD (`projects/catanduva_md.json`). O resultado sai em
`out/catanduva_md_drone_9x16.mp4`.

## Dados (abertos, liberados para anúncio pago, com crédito)
- **Imagem:** Copernicus Sentinel-2 L2A, cor natural, 10 m, via Earth Search (AWS).
  - Crédito: "Contains modified Copernicus Sentinel data 2026".
- **Relevo:** Copernicus DEM GLO-30 (AWS Open Data), com exagero vertical de 2,5x para o relevo aparecer.
  - Crédito: "Copernicus DEM".

O satélite tem 10 m por pixel, então a imagem fica nítida até uns 3 km de altura. Por isso a parte
mais baixa do voo é um mergulho rápido com borrão de movimento e flash, que leva direto para as
imagens da loja.

## Como fazer para outro cliente
1. Copie `projects/catanduva_md.json` e troque estes campos:
   - `name`;
   - `center`: centro da cidade, em lat/lon;
   - `target`: a loja, em lat/lon (o ponto exato do Google Maps);
   - `epsg`: o fuso UTM da cidade, por exemplo 32722 para o 22S e 32723 para o 23S;
   - `date` e `fill_date`: datas sem nuvem no catálogo do Sentinel-2;
   - `script`.
2. Baixe os dados: `python3 fetch_data.py projects/<nome>.json`.
3. Gere as falas em `projects/<nome>/vo/` com `voice.py` (voz aberta Qwen3-TTS, Apache 2.0, bem mais
   natural que a voz da Microsoft):
   - use `design` com o roteiro inteiro, em tom de conversa (veja a descrição em `voice.py`);
   - anote em `projects/<nome>/voice_spec.json` os trechos de cada fala, cortando nas pausas;
   - rode `python3 assemble_voice.py projects/<nome>.json projects/<nome>/voice_spec.json`. Ele corta a
     tomada, transcreve cada fala, calcula os instantes no vídeo e monta o final com a mesma voz;
   - remixe o final: `(cd ../mesas && python3 audio.py build/mix_drone.wav vo_chunks_drone.json)`.

   Escreva a marca do jeito que se fala ("Eme Dê Móveis Store") e os números por extenso.
   Se um dia houver uma gravação humana, é só trocar os arquivos q1..q4.
4. Ajuste os textos e as cenas da loja em `compose.py`:
   - `build_elements`, para os textos;
   - `STORE`, para as cenas.

   O final de 10 s reaproveita o anúncio das mesas a partir do "25%". Para outro cliente, troque
   esse trecho pela oferta dele.
5. Confira alguns quadros com `python3 compose.py projects/<nome>.json --stills 0 3 5 6.2`.
   Depois rode sem `--stills` para gerar o vídeo completo.

O voo leva cerca de 1,5 s por quadro com 4 núcleos. O vídeo inteiro de 20 s sai em uns 15 minutos.

## Arquivos
- `fetch_data.py`: busca as cenas, monta o mosaico, reprojeta e grava as texturas e o relevo.
- `flyover.py`: renderizador OpenGL sem tela (EGL/llvmpipe). Cuida do terreno, da névoa, do céu, da
  curvatura da Terra e do caminho da câmera. O caminho é configurado pelos parâmetros `path` do projeto.
- `compose.py`:
  - textos, pin, anéis, mergulho e flash;
  - cenas da loja com as fitas;
  - emenda com o anúncio das mesas;
  - trilha e mixagem final.
- `synth.py`: instrumentos da trilha, com o mesmo timbre do anúncio das mesas.
- `voice.py`: locução com voz aberta. Pode desenhar uma voz nova por descrição ou clonar essa voz para outras frases.
- `assemble_voice.py`: corta uma tomada contínua nas falas do vídeo e prepara as falas da abertura e do final.

## Modelo 2: "do planeta ao cliente" (`compose2.py`)
Primeiro uso: Villaggio Veneto, Pindorama (`projects/pindorama_vv.json`). Sai em `out/pindorama_vv_9x16.mp4`.

O vídeo segue esta ordem:
1. A Terra vista do espaço (NASA Blue Marble).
2. A câmera desce até a cidade (mosaico regional Sentinel-2) e entrega para o voo 3D de drone.
3. O pino cai no cliente.
4. Entram os trechos reais do cliente, com uma faixa de informação embaixo. A faixa também esconde
   legenda queimada nos vídeos de Instagram.
5. Cartão final com o logo.

Tudo é configurado pelo JSON do projeto, sem mexer em código:
- `globe`: duração da abertura (`T`), ponto inicial e intensidade das nuvens.
- `path`: o voo de drone, como no modelo 1. `lin` controla a velocidade no começo.
- `brand`: cores, sigla do pino e logo (PNG com fundo branco).
- `voice`: a tomada única da locução e onde cada trecho dela entra no vídeo (`[início, fim, em]`).
- `clips`: os trechos reais. Para cada um: arquivo, segundo de início, tempo no vídeo, zoom, enquadramento,
  título e subtítulo da faixa, e `tag` (ex.: "MAQUETE").
- `texts`: os letreiros. Os tempos podem ser números ou uma palavra da locução, ex.
  `{"w": "especial"}`; o letreiro entra quando a palavra é dita.
- `end`: o cartão final.

Passos para um cliente novo:
1. Copie o JSON e troque `name`, `center` e `target` (lat/lon do Google Maps) e `epsg`.
2. Baixe os dados: `python3 fetch_data.py projects/<nome>.json`, depois
   `python3 fetch_region.py projects/<nome>.json 3.0 <de> <até>` (o mosaico regional, uns 5 min).
3. Gere a locução numa tomada só com `../veneto/gen_takes.py roteiro.txt pasta sementes...`, escolha a melhor
   e marque os cortes em `voice.phrases`. Os tempos de cada palavra são calculados e guardados ao lado da
   tomada (`.words.json`).
4. Confira com `--stills` e rode o vídeo inteiro. São uns 25 min para 23 s.

A Blue Marble é de domínio público (crédito em `assets/CREDITS.md`). Credite no vídeo: "Imagens: NASA Blue
Marble • Copernicus Sentinel-2 (2026) • Relevo: Copernicus DEM". O `compose2.py` já põe esse crédito.

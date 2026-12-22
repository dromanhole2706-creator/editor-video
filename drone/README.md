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

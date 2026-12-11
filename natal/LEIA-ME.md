# Vídeo de Natal para TV (clipes de IA + gravações da DJI)

Vídeo longo (meta: 50 min, 4K, 16:9) no estilo "ambiente de Natal" para deixar passando na TV:
luzes amarelas, decoração vermelha, neve, mercados de Natal da Europa, Papai Noel, paisagens.
Cerca de 40% é gerado por IA e pelo menos 60% vem das gravações de vocês com a DJI,
intercalados com fusões suaves, sem narração e sem efeitos sonoros.

## Como esse formato é feito (o modelo que seguimos)

Não deu para abrir o vídeo de referência do YouTube daqui (o acesso ao YouTube é bloqueado
neste ambiente). O modelo abaixo segue a sua descrição e o padrão desse tipo de vídeo:

- **Proporção**: ~1 hora, dos quais 20 a 25 min de IA e o resto gravado de verdade.
- **Takes longos e calmos**: cada plano fica de 8 a 16 s na tela, câmera lenta e estável
  (gimbal, drone, tripé). Nada de cortes rápidos.
- **Transição sempre suave**: fusão (dissolve) de 1,5 s entre um take e outro.
- **Sem voz e sem efeitos sonoros**: só música instrumental de Natal sem copyright, contínua,
  e no máximo um sininho discreto na virada de cada bloco.
- **Paleta fixa**: vermelho, dourado das luzes, branco da neve, azul da "hora azul".
- **Blocos por lugar** (capítulos): mercado de Natal, vila nos Alpes, Noruega, etc. Dentro de
  cada bloco, IA e câmera se alternam, nunca mais de 2 clipes de IA seguidos.
- **Mesma "cara" em tudo**: a montagem aplica a mesma cor, nitidez e grão de filme na IA e
  na câmera, para tudo parecer filmado pelo mesmo equipamento.

## Estrutura do vídeo

| Bloco | Conteúdo | Origem |
|---|---|---|
| Mercados de Natal da Europa | barracas, vinho quente, carrossel, enfeites | câmera de vocês + IA |
| Vila nos Alpes | chalés na neve, trenzinho, trenó a cavalo | IA + takes de neve de vocês |
| Papai Noel e tradições | Papai Noel no mercado, renas, presentes | IA |
| Cidades antigas iluminadas | catedrais, bondinhos, pontes | IA + câmera |
| Noruega e aurora boreal | fiordes, cabanas vermelhas, aurora | IA |
| Canais da Holanda | canais com luzes, moinhos, patinação | IA |
| Natal em Nova York | árvore gigante, táxis na neve, brownstones | IA |
| Natal na Serra | estilo Gramado e Campos do Jordão (sem neve: em dezembro é verão), hortênsias, araucárias | IA |
| Natureza na neve | floresta, lagos congelados, raposa, cervo | IA + câmera |
| Aconchego | lareira, chocolate quente, janela com neve | IA |

A ordem e os nomes ficam em `config.toml` (lista `capitulos`). O roteiro completo das 147 cenas
de IA, com a descrição de cada uma, está em `roteiro/cenas.yaml`.

## O que tem nesta pasta

| Arquivo | Para que serve |
|---|---|
| `roteiro/cenas.yaml` | as 147 cenas de IA (prioridade 1 = piloto, 2 = principal, 3 = extra) |
| `scripts/gerar_veo.py` | gera os clipes no Google Veo, retoma de onde parou, faz folha de contato de cada clipe |
| `scripts/natal.py` | monta o vídeo: plano, prévia, render 4K, música e sininhos |
| `scripts/sinos.py` | cria os sininhos (som sintetizado aqui, sem direitos autorais) |
| `audio/sinos/` | os sininhos prontos: sino de mão, sino de igreja, guizos, brilho, carrilhão |
| `config.toml` | todos os ajustes (duração, % de IA, resolução, cor, grão, fusão) |

Pastas criadas durante o trabalho (não vão para o GitHub, que é público):
`clipes_ia/` (clipes gerados), `footage/` (vídeos da DJI), `musicas/`, `edicao/` (plano e renders).

## Passo a passo

### 1. Clipes de IA

Gerados com o Google Veo 3.1 em 1080p e depois ampliados para 4K na montagem.

Precisa de uma chave de API do Google com faturamento ativo (o Veo é pago por segundo gerado):

- **Mais simples, Google AI Studio:** entre em aistudio.google.com com a conta Google, clique em
  "Get API key" e crie a chave; em seguida ative o faturamento do projeto (nível pago).
  No `config.toml`: `backend = "gemini"` (já é o padrão).
- **Alternativa, Google Cloud:** console.cloud.google.com, crie um projeto, ative o faturamento e a
  API "Vertex AI", e crie a chave em APIs e serviços, Credenciais, restrita à Vertex AI.
  No `config.toml`: `backend = "vertex"` (e `pip install google-genai`).

Nunca cole a chave em chat, e-mail ou no GitHub. Na sessão do Claude ela é guardada num formulário
seguro; no seu PC, coloque na variável de ambiente `GOOGLE_API_KEY`.

```bash
python scripts/gerar_veo.py --estimar          # quantidade e custo aproximado
python scripts/gerar_veo.py --prioridade 1     # piloto: ~1 cena por capítulo
python scripts/gerar_veo.py --prioridade 2     # o grosso
python scripts/natal.py qc                     # folhas de contato em clipes_ia/_qc
python scripts/gerar_veo.py --rejeitar ny_05   # tira um clipe ruim da montagem
python scripts/gerar_veo.py --ids ny_05 --refazer
```

### 2. Quando voltarem: vídeos da DJI

1. Copie os `.MP4` da DJI para `natal/footage/`. Os `.LRF` não precisam (são prévias).
2. Opcional, mas ajuda: crie subpastas com o nome do bloco (`footage/mercado/`,
   `footage/alpes/`, `footage/natureza/`...). O que ficar solto vira "geral" e é distribuído
   entre os blocos que precisam de takes reais.
3. Se gravaram em **D-Log M**, baixe o LUT oficial da DJI para o modelo de vocês e coloque o
   caminho em `config.toml` → `[camera] lut = "luts/arquivo.cube"`. HLG é convertido sozinho.
   Vídeos verticais são ignorados.

### 3. Montagem

```bash
python scripts/natal.py inventario        # quanto material tem por bloco
python scripts/natal.py plano             # cria edicao/plano.csv (a ordem dos takes)
python scripts/natal.py render --previa   # prévia rápida 720p para assistir
python scripts/natal.py render            # versão final 4K (sem áudio)
```

O `edicao/plano.csv` pode ser editado antes do render: mudar a ordem, apagar linhas ou mudar
o trecho (`inicio_s`, `duracao_s`) de um vídeo da câmera. O render guarda cache: mudar uma
linha só refaz aquele take e as fusões em volta.

### 4. Música e sininhos

Coloque as músicas sem copyright em `natal/musicas/` (a ordem é alfabética; elas se repetem
até cobrir o vídeo, com fusão de 4 s entre faixas). Depois:

```bash
python scripts/natal.py trilha
```

Sai `edicao/natal_final_com_audio.mp4`, com volume final no padrão do YouTube (-14 LUFS) e um
sininho discreto em cada virada de bloco. Sem músicas na pasta, ele grava só
`edicao/sinos_stem.wav` para vocês colocarem no editor junto com a música.

### 5. Antes de subir no YouTube

- **Marque "Conteúdo alterado ou sintético: Sim"** no upload. Os clipes de IA são realistas
  e o YouTube pede esse aviso para cenas realistas geradas por IA. Pela política do YouTube,
  o aviso não tira a monetização; o que tira é conteúdo repetitivo ou "produzido em massa",
  e é justamente isso que as gravações de vocês resolvem. Se não marcar, o próprio YouTube
  pode colocar o rótulo e penalizar o canal.
- Título e descrição: não diga "filmado em Nova York/Noruega" se aquele trecho é IA. Algo como
  "Natal na Europa 4K: mercados de Natal, neve e luzes, música de Natal relaxante".
- Cole os capítulos que saem em `edicao/plano_resumo.txt` na descrição.
- Use só música sem copyright (ex.: Biblioteca de Áudio do YouTube). O áudio ambiente da
  câmera é descartado de propósito: mercados costumam tocar músicas com direitos, e isso gera
  reivindicação de Content ID.
- Miniatura: um frame real da câmera de vocês.

## Instalar no PC (Windows)

1. Python 3.12 em python.org (marque "Add python.exe to PATH" na instalação).
2. ffmpeg: no PowerShell, `winget install Gyan.FFmpeg` (feche e abra o terminal depois).
3. `pip install pyyaml numpy` (e `google-genai` só se for usar `backend = "vertex"`).
4. Abra o terminal na pasta `natal/` e rode os comandos acima.

Com placa NVIDIA, troque em `config.toml` → `codec = "h264_nvenc"`: o render fica bem mais rápido.

## Ajustes úteis no `config.toml`

- `duracao_alvo_min`: duração do vídeo final.
- `max_ia_percent` e `max_ia_seguidos`: quanto de IA entra e quantos clipes de IA podem ficar seguidos.
- `crossfade_s`: duração das fusões (1,5 s é discreto; 2,5 s fica mais "sonhador").
- `[look]`: saturação, contraste e o quanto puxar para o dourado.
- `[ia] grao` e `nitidez`: aproximam a IA da textura da câmera.
- `[geracao]`: tipo de chave (`backend`), modelo (`veo-3.1`, `veo-3.1-fast` ou `veo-3.1-lite`),
  resolução, quantos clipes gerar ao mesmo tempo e preço aproximado por segundo.

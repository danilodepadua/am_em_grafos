# am_em_grafos — Previsão e reconstrução de cavernas em grafos

Dado um trecho conhecido de uma caverna, prevê e reconstrói o restante.

* TopTri (relações TV/VT/TT, Figueiredo & Rodrigues): malha 3D → grafo de
  adjacências da superfície;
* nuvem de pontos (amostragem, FPS, PCA, k-d tree, Chamfer): descrição das
  regiões e reconstrução final;
* GNN (MPNN) condicionada ao ambiente (latitude, altitude, temperatura,
  precipitação, Köppen, litologia, gênese), treinada com 41 cavernas reais da
  planetcaver.net e 400 sintéticas.

```
STL/GLB ─► TopTri ─► patches geodésicos + nuvem de pontos ─► grafo
                                                              │  + clima/geologia
                         grafo parcial (trecho conhecido) ────┤
                                                              ▼
                     GNN: fronteira? vizinhos ocultos (posição, forma)? quanto falta?
                                                              │
                crescimento iterativo do grafo ─► nuvem de pontos completa ─► mapas
```

Resumo: nas cavernas reais de teste, F1 de nós de 0,61 reconstruindo 50% e
0,73 reconstruindo 20% com o modelo especializado.

## Sumário

* [Início rápido](#início-rápido)
* [Uso](#uso)
* [Método](#método)
* [Resultados](#resultados)
* [Estrutura](#estrutura)
* [Referências](#referências)

## Início rápido

```bash
python -m venv .venv && .venv\Scripts\activate      # opcional
pip install -r requirements.txt
python -m unittest discover -s tests                 # 13 testes
python run.py pipeline                               # download → grafos → treino (com e sem ambiente) → avaliação
```

Python ≥ 3.10, CPU (GPU não é necessária), ~1 GB de disco. Pipeline completo:
~1h30 em CPU de 4 núcleos. Teste rápido (~3 min):
`python run.py --config configs/quick.yaml pipeline --skip-ablation`.

Dependências: `numpy scipy torch matplotlib pyyaml requests`. Sem PyTorch
Geometric nem Open3D.

## Uso

### Etapas

```bash
python run.py download                 # STLs do catálogo (até 90 MB cada)
python run.py download --max-mb 200    # inclui os modelos grandes
python run.py refresh-catalog          # acrescenta cavernas novas da planetcaver
python run.py sketchfab                # coleção Sketchfab (requer SKETCHFAB_API_TOKEN)
python run.py climate --keep-elevation # clima ERA5 1991–2020 via Open-Meteo (~15 min, limite da API)
python run.py build                    # grafos sintéticos e reais (--only real, --overwrite)
python run.py train                    # modelo com ambiente
python run.py train --no-env           # ablação
python run.py evaluate                 # cavernas de teste -> outputs/reports, maps, clouds
python run.py evaluate --splits val    # validação (sintéticas + 2 reais)
python run.py evaluate --observed-frac 0.8   # reconstruindo 20% (eval_test_obs80.md)
```

### Reconstrução parcial (20%)

Ver [Reconstrução parcial (20% a reconstruir)](#reconstrução-parcial-20-a-reconstruir).
[configs/reconstrucao20.yaml](configs/reconstrucao20.yaml) reaproveita os
grafos do cenário padrão e grava em `outputs/reconstrucao20/`.

```bash
python run.py --config configs/reconstrucao20.yaml train          # modelo especializado (70–90% observado)
python run.py --config configs/reconstrucao20.yaml evaluate       # teste com 80% observado
python run.py --config configs/reconstrucao20.yaml compare-fracs  # 50/60/70/80% observado, geral x especializado
python run.py --config configs/reconstrucao20.yaml compare-fracs --splits val --no-maps   # idem na validação
```

`compare-fracs` usa as mesmas cavernas e máscaras para todos os métodos e
gera `reports/comparacao_fracoes_<split>.md`, `.json` e `.png`.

### Reconstruir uma caverna

#### a) Mapeamento parcial simulado

```bash
python run.py reconstruct --graph data/processed/graphs/real/tischoferhohle.npz --observed-frac 0.4 --strategy cut
```

#### b) Escaneamento parcial próprio

```bash
python run.py reconstruct --mesh meu_trecho.stl --assumed-frac 0.5 ^
    --lat -9.8 --lon -40.5 --lithology limestone --genesis karst --fetch-climate
```

* `--assumed-frac`: fração estimada da caverna que o trecho representa; define
  a densidade de nós. Se falta ~20%, use `--assumed-frac 0.8 --checkpoint
  outputs/reconstrucao20/checkpoints/model.pt`.
* Ambiente: `--catalog-id <id>` ou argumentos explícitos (`--lat --lon
  --elevation-m --mean-temp-c --annual-precip-mm --koppen --lithology
  --genesis`). `--fetch-climate` busca o clima no ERA5.

Saídas em `outputs/reconstructions/`: `<nome>_map.png`,
`<nome>_reconstruida.ply`, `<nome>_grafo.npz`.

### Inspecionar uma malha

```bash
python run.py inspect data/raw/planetcaver/tischoferhohle.stl
```

Imprime as estatísticas TopTri e salva a figura do grafo em
`outputs/inspect/`. Arestas: azul = TopTri, laranja = proximidade,
vermelho = ponte.

### Como biblioteca

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from cavegraph.io_mesh import load_mesh, weld
from cavegraph.toptri import TopTri

m = weld(load_mesh("data/raw/planetcaver/krka-a-frame.stl"))
tt = TopTri(m.vertices, m.faces)
print(tt.stats())                                   # gênero, bordas, componentes...
vizinhos = tt.tt(0)                                 # relação TT
tris_do_vertice = tt.vt(10)                         # relação VT
sel = tt.select_sphere(tt.face_centroids[0], 1.5, seed=0)   # seleção por crescimento de região
```

## Método

### Decisões de projeto

* Grafo de patches de superfície, não esqueleto volumétrico: os modelos reais
  são superfícies com furos; o esqueleto exigiria malhas estanques.
* Escala adaptativa `s = sqrt(área/256)`: cavernas de 1 m e de centenas de
  metros no mesmo modelo.
* Dados sintéticos + reais: ~40 modelos reais não bastam para a GNN. O gerador
  procedural fornece centenas de cavernas; as reais têm peso 3× na amostragem.
  Avaliação só em cavernas reais não vistas no treino.
* PyTorch puro (sem PyTorch Geometric, Open3D ou trimesh); roda em CPU.
* Linha de base geométrica e ablação sem ambiente para medir a contribuição
  de cada componente.

### Dados

#### planetcaver.net

<https://planetcaver.net/modellist.html>: cavernas modeladas por LiDAR de
celular e fotogrametria (Jari Arkko e colaboradores), com download em STL,
GLB e Blender em `arkko.com`.

[data/catalog/caves.csv](data/catalog/caves.csv): 46 cavernas, com URL,
localização e ambiente. Download (nov/2026, limite de 90 MB):

| Situação | Quantidade | Observação |
|---|---|---|
| Baixadas (STL) | 35 | |
| Baixadas via GLB (STL com erro 404) | 6 | Ermitage, Cyclops, Srebrna, Diable, Bärenhöhle, Usminkallio |
| Grandes demais (> 90 MB) | 2 | Schneefleckhöhle (150 MB), Malvecino (130 MB) |
| Fora do ar (404 em STL e GLB) | 3 | Ape Cave, Lummelunda, Trou de Fée |

Para incluir as grandes: `python run.py download --max-mb 200`.

Tipos: cársticas (Croácia, Áustria, Montenegro, Grécia, França, Andorra),
blocos e fendas em granito (Finlândia, Mongólia), pseudocarste em arenito
(Rep. Tcheca), marinhas (Estônia, Dinamarca, Irlanda, Chipre, Croácia),
erosivas (Grécia, Croácia, Alemanha) e antrópicas (Itália). Desenvolvimento
de 1 m a 400 m.

#### Sketchfab (opcional)

Coleção <https://sketchfab.com/apo11o/collections/caves-07ee4f88db6a433b95f505477bbc9c23>.
Requer token da API; só baixa modelos liberados pelo autor.

```bash
set SKETCHFAB_API_TOKEN=seu_token     # Windows (PowerShell: $env:SKETCHFAB_API_TOKEN="...")
python run.py sketchfab
```

Entram com `source = sketchfab` e ambiente desconhecido (`known = 0`). Com a
localização, preencha `lat`, `lon`, `lithology`, `genesis` e rode
`python run.py climate`.

#### Modelos próprios

Coloque `data/raw/custom/<id>.stl` (ou `.ply`, `.obj`, `.glb`, `.zip`) e
adicione uma linha ao catálogo com `id=<id>` e `source=custom`.

* Formatos: STL binário/ASCII, PLY ASCII/binário, OBJ, GLB (glTF 2.0 sem
  Draco), ZIP com esses formatos.
* Z para cima; GLB (Y para cima) é convertido.
* Metros recomendados; o modelo é invariante à escala.

#### Catálogo

| Coluna | Descrição |
|---|---|
| `id` | identificador (nome do arquivo em `data/raw/<source>/`) |
| `name`, `location`, `country`, `length_m` | metadados da planetcaver |
| `url`, `url_alt` | download principal e alternativo (GLB) |
| `source` | `planetcaver`, `sketchfab`, `custom` |
| `lat`, `lon`, `elevation_m` | coordenadas aproximadas da localidade (não da entrada) |
| `mean_temp_c`, `annual_precip_mm`, `koppen` | normais 1991–2020 do ERA5 (Open-Meteo) |
| `lithology` | rocha encaixante (limestone, marble, dolomite, chalk, calcarenite, gypsum, granite, gneiss, sandstone, conglomerate, basalt, tuff, ...) |
| `genesis` | karst, lava_tube, boulder, crevice, sea, erosion, anthropogenic |
| `split` | `train`, `val` ou `test` |
| `env_source` | `estimado` ou `open-meteo` |

Coordenadas, litologia e gênese foram atribuídas pelo nome e pela região e
são aproximações; revisar com literatura espeleológica antes de publicar.

Clima: o catálogo traz valores estimados (`env_source = estimado`).
`python run.py climate` os substitui pelas normais 1991–2020 do ERA5 via
Open-Meteo (sem chave de API): temperatura média diária e precipitação, das
quais se calcula o Köppen. O ERA5 tem resolução de ~25 km, por isso
`climate` aceita `--keep-elevation`. `data/catalog/climate_cache.json` guarda
as respostas da API, incluindo médias mensais.

Divisão das cavernas reais:

* teste: `krka-a-frame` (cárstica, Croácia), `lippukallio-kiipeily` (fenda em
  granito, Finlândia), `afrodites` (erosiva em conglomerado, Grécia),
  `tischoferhohle` (cárstica, Áustria), `viimsi-koobas` (marinha, Estônia);
* validação: `kakaraukionlippaluolanen`, `hyanenhohle`;
* treino: as demais.

#### Cavernas sintéticas

[src/cavegraph/synthetic.py](src/cavegraph/synthetic.py):

1. gênese: cárstica 34%, blocos 16%, fenda 12%, marinha 12%, tubo de lava 10%,
   erosiva 10%, antrópica 6%;
2. latitude e altitude → temperatura (gradiente latitudinal, lapse rate de
   6,5 °C/km); precipitação log-normal; Köppen aproximado;
3. litologia compatível com a gênese;
4. caminhos (passeios aleatórios com persistência, sinuosidade e inclinação),
   ramificações, laços e salões;
5. seções transversais (superelipses com piso achatado e ruído senoidal 3D)
   varridas ao longo dos caminhos; elipsoides ruidosos para os salões.

Relações clima → morfologia (heurísticas, ver cabeçalho do módulo):

| Fator | Efeito no gerador |
|---|---|
| precipitação ↑ (cárstica) | mais ramos e laços, condutos mais largos e longos |
| temperatura ↑ (cárstica) | condutos mais largos (maior pCO₂ do solo) |
| congelamento (T < 3 °C) | paredes mais rugosas, mais salões de abatimento |
| rocha não solúvel | condutos ~30% menores |
| tubo de lava | longo, pouco sinuoso, levemente descendente, seção achatada |
| blocos | 4–10 câmaras ligadas por árvore geradora mínima, paredes muito rugosas |
| fenda | passagens estreitas (0,3–0,7 m) e altas (2–5 m) ao longo de um plano |
| marinha | horizontal, ao nível do mar, estreitando para o interior |

Padrão: 400 cavernas (360 treino, 40 validação), semente fixa.

### TopTri

Estrutura topológica de Figueiredo, Rodrigues et al. (Univ. do Algarve) para
consultas em modelos 3D de cavernas e varreduras TLS ([referências](#referências)).
Guarda as relações de adjacência da malha, de modo que consultas de
vizinhança, bordas e seleção espacial dependem só da região local.

Relações ([src/cavegraph/toptri.py](src/cavegraph/toptri.py)):

| Relação | Significado | Implementação |
|---|---|---|
| TV | triângulo → 3 vértices | `T[t] = (v0, v1, v2)` |
| VT | vértice → triângulos incidentes | CSR (`vt_offsets`, `vt_index`), por ordenação |
| TT | triângulo → 3 vizinhos pelas arestas | `TT[t,k]` = vizinho pela aresta `(T[t,k], T[t,k+1])`, `-1` = borda |
| EV | arestas únicas | chave `min(v)·|V| + max(v)`, ordenada |

TT em `O(F log F)`: 3 meias-arestas por triângulo com chave canônica,
ordenação e pareamento de chaves iguais. Arestas com 3 ou mais triângulos são
contadas como não-manifold.

Consultas:

* Componentes conexas (grafo dual via TT).
* Arestas e laços de borda (aberturas: entrada, falhas de escaneamento).
* Característica de Euler `χ = V − E + F` e gênero `g = (2C − χ − b)/2`,
  `b` = nº de laços de borda. O gênero aproxima o número de laços de galeria.
  Teste unitário: `g = 1` para um toro.
* k-anel de um triângulo.
* Seleção espacial por crescimento de região (artigo IEEE): expansão pela TT
  a partir de uma semente enquanto um predicado (esfera, caixa, desvio de
  normal) for verdadeiro. Custo proporcional à seleção.
* Segmentação geodésica em patches: Dijkstra multi-fonte no grafo dual,
  ponderado pela distância entre centróides.

### Malha → grafo

Código: [src/cavegraph/graph_builder.py](src/cavegraph/graph_builder.py).
Parâmetros: seção `graph:` de [configs/default.yaml](configs/default.yaml).

1. Leitura (`io_mesh.load_mesh`).
2. Solda (`weld`): une vértices a menos de `1e-7 × diagonal`; remove faces
   degeneradas e duplicadas. Necessária para STL (triângulos sem vértices
   compartilhados).
3. Decimação (`decimate_vertex_clustering`): malhas acima de
   `max_faces = 60 000` (Sopot Pećina: 1,37 milhão) são reduzidas por
   agrupamento em voxels; a célula cresce até respeitar o limite.
4. Limpeza: descarta componentes com menos de 30 triângulos (via TopTri).
5. TopTri e estatísticas: componentes, laços de borda, arestas não-manifold,
   χ e gênero, em `meta["topology"]`.
6. Espaçamento `s = sqrt(área / N_alvo)`, `N_alvo = 256`.
7. 256 sementes por FPS sobre os centróides dos triângulos.
8. Patches: Dijkstra multi-fonte no grafo dual TT. Componentes sem semente vão
   para a semente euclidiana mais próxima.
9. Nuvem: 256 × 48 ≈ 12 300 pontos por área; cada ponto herda o patch do
   triângulo.
10. PCA por patch: centróide, normal (autovetor do menor autovalor, orientado
    pela média das normais), `σ = sqrt(λ)`, área e descritores de Weinmann et
    al. (2015): linearidade `(λ1−λ2)/λ1`, planaridade `(λ2−λ3)/λ1`, variação
    de superfície `λ3/(λ1+λ2+λ3)`.
11. Arestas:
    * tipo 0 (TopTri): patches separados por uma aresta de triângulo;
    * tipo 1 (proximidade): pontos de patches distintos a menos de `0,35·s`,
      centróides a menos de `2,5·s`;
    * tipo 2 (ponte): liga a maior componente à mais próxima até o grafo ser conexo.
12. Saída `.npz` em `data/processed/graphs/{real,synthetic}/<id>.npz`: nós,
    arestas, nuvem, rótulos, vetor ambiental, metadados.

Espaçamento `s`: o catálogo vai de 1 m a mais de 4 km (Ape Cave). Com número
fixo de nós e grandezas em unidades de `s`, os grafos ficam comparáveis entre
escalas; a escala absoluta é recuperada multiplicando por `s`.

Arestas de proximidade: cobrem furos, malhas desconexas, primitivas sintéticas
sobrepostas e paredes próximas sem triângulo em comum. O tipo da aresta é
feature de entrada.

Tempos (CPU, 4 threads):

| Caverna | Faces originais | Tempo |
|---|---|---|
| Kollinluola | 1 304 | 0,1 s |
| Krka A-Frame | 15 724 | 0,3 s |
| Postojna (Kozákov) | 453 938 | 4,4 s |
| Sopot Pećina | 1 371 472 | 9,8 s |
| sintética (média) | ~10 000 | 0,3 s |

Dataset completo (41 reais, 400 sintéticas): ~4 min.

### Algoritmos de nuvem de pontos

Em numpy/scipy ([src/cavegraph/pointcloud.py](src/cavegraph/pointcloud.py)):

| Algoritmo | Uso |
|---|---|
| Amostragem uniforme por área (baricêntricas `√r1`) | nuvem de pontos da caverna |
| Voxel grid downsampling | redução de densidade (utilitário) |
| Decimação por vertex clustering (Rossignac & Borrel, 1993) | reduzir malhas antes da TopTri |
| Farthest Point Sampling | sementes dos patches |
| Remoção estatística de outliers (SOR) | limpeza de nuvens TLS (utilitário) |
| PCA local (normais e autovalores) | normal, forma e descritores dos patches |
| Grafos k-NN e por raio (k-d tree) | arestas de proximidade |
| Distância de Chamfer e F-score (Tatarchenko et al., 2019) | avaliação |
| Patch gaussiano anisotrópico | pontos dos nós previstos (grafo → nuvem) |
| ROC-AUC (Mann–Whitney) e F1 | métricas de fronteira |

### Fatores geográficos e climáticos

Vetor ambiental (`ENV_DIM = 28`, [src/cavegraph/environment.py](src/cavegraph/environment.py)):

| Grupo | Variáveis |
|---|---|
| Geografia | sen/cos da latitude e longitude, altitude (km) |
| Clima | temperatura média anual, log da precipitação anual, aridez de De Martonne `P/(T+10)`, congelamento (T < 3 °C) |
| Köppen | grupo A/B/C/D/E (one-hot), critérios de Peel et al. (2007) sobre normais mensais |
| Litologia | carbonática, evaporito, cristalina, clástica, vulcânica |
| Gênese | cárstica, tubo de lava, blocos, fenda, marinha, erosiva, antrópica |
| Máscara | `known` = 1 se o ambiente é conhecido |

Relações espeleogenéticas assumidas:

* carbonatos e evaporitos se dissolvem; mais precipitação e CO₂ do solo
  (clima quente e úmido) → condutos maiores, redes mais ramificadas;
* clima frio → gelifração, salões de abatimento, paredes irregulares;
* tubos de lava → longos, pouco sinuosos, seção achatada;
* granito/gnaisse → cavernas de blocos ou fendas tectônicas;
* marinhas → ao nível do mar, estreitando para o interior.

O vetor entra somado a cada nó na entrada e no contexto global. Efeito medido
pela ablação sem ambiente ([Resultados](#resultados)).

### Modelo

#### Problema

Entrada: subgrafo conexo observado + vetor ambiental.
Saída: nós e arestas faltantes, com posição e forma.

Formulação como expansão de fronteira. Para cada nó observado `i`:

1. `P(fronteira_i)`: probabilidade de `i` ter vizinhos não observados;
2. K = 4 slots, cada um com `P(existe)`, deslocamento `Δ ∈ R³` e forma do
   novo patch (normal, `σ1, σ2, σ3`);
3. por grafo, `log((N_ocultos+1)/N_obs)`, usado como orçamento de crescimento.

Slots treinados com casamento húngaro (DETR, Carion et al., 2020). Com K = 4
há 24 permutações; o casamento é exaustivo e vetorizado em PyTorch.

#### Features

Nó (13 dimensões, `dataset.encode_graph`):

| # | Feature | Observação |
|---|---|---|
| 0–2 | normal `(nx, ny, nz)` | rotacionada no aumento de dados |
| 3 | `|nz|` | piso/teto vs. parede, independe do sinal |
| 4–6 | `σ1, σ2, σ3` / s | extensão nos eixos principais |
| 7–9 | linearidade, planaridade, variação de superfície | descritores PCA |
| 10 | área / s² | |
| 11 | `z` relativo (em s) | em relação ao centróide observado |
| 12 | grau / 10 | no grafo atual (observado + previsto) |

Aresta (8 dimensões): `Δp = p_src − p_dst` (3), `|Δp|`, tipo one-hot
(TopTri / proximidade / ponte), `n_src·n_dst`.

Ambiente (28 dimensões): [Fatores geográficos e climáticos](#fatores-geográficos-e-climáticos).

Features invariantes à translação (sem posição absoluta; só `z` relativo e
deslocamentos das arestas). O eixo Z (gravidade) é preservado: aumento de dados
apenas com rotações em torno de Z e reflexões.

#### Arquitetura (`model.CaveCompletionNet`)

MPNN com atualização de arestas, `hidden = 128`, `layers = 6`, ~1,4 M parâmetros:

```
h_i⁰ = MLP_nó(x_i) + MLP_amb(env)
e_ij⁰ = MLP_aresta([Δp_ij, |Δp_ij|, tipo_ij, n_i·n_j])
para l = 1..L:
    m_ij = MLP([h_i, h_j, e_ij])
    h_i  = LN(h_i + MLP([h_i, média_j m_ij, máx_j m_ij]))
    e_ij = LN(e_ij + MLP([h_i, h_j, e_ij]))
g = MLP([média_i h_i, máx_i h_i, MLP_amb(env)])
cabeças sobre [h_i, g]: fronteira, K = 4 slots (existência, Δ, forma), contagem
```

#### Perda

`L = BCE(fronteira; pos_weight) + BCE(existência dos slots) + 2·SmoothL1(Δ)
+ 0,5·(1 − |cos(normal)|) + SmoothL1(σ) + 0,5·MSE(contagem)`.

`|cos|` porque o sinal da normal é ambíguo.

### Treino

`train.train`:

| Hiperparâmetro | Valor | Onde |
|---|---|---|
| Épocas | 40 | `train.epochs` |
| Grafos por lote | 8 | `train.batch_graphs` |
| Máscaras por grafo por época | 2 | `train.masks_per_graph` |
| Otimizador | AdamW, lr 1e-3, wd 1e-4, OneCycle | |
| Peso de amostragem das reais | 3× | `train.real_weight` |
| Fração observada | U(0,25; 0,85) | `train.observed_frac` |
| Aumento de dados | rotação em Z e reflexão em X | |
| Recorte de gradiente | 1,0 | |

Observação parcial simulada: fração `r` e uma estratégia:

* `bfs`: avanço a partir de um ponto;
* `eden`: crescimento aleatório pela fronteira;
* `cut`: um lado de um plano, maior componente.

Máscaras de treino novas a cada época. Validação com máscaras fixas (fração
0,5; bfs/eden/cut) em 40 sintéticas e 2 reais. Melhor checkpoint (perda de
validação): `outputs/checkpoints/model.pt`; histórico: `model_history.json`.

Ablação: `python run.py train --no-env` (vetor ambiental zerado) → `model_noenv.pt`.

### Reconstrução

`reconstruct.grow`:

1. A rede gera candidatos `p_i + Δ` com score `P_f · P_e`.
2. Supressão de não-máximos: candidato a menos de `merge_radius` de um nó
   existente vira só aresta (fecha laço).
3. Candidatos restantes viram nós, ligados ao pai e a nós a menos de `link_radius`.
4. Repete até não haver candidatos, esgotar o orçamento (`N_obs · exp(ĉ)` nós
   novos, da cabeça de contagem) ou `max_steps`.
5. Grafo → nuvem: nós observados mantêm seus pontos; nós previstos são
   amostrados de gaussianas orientadas pela normal e pelos `σ` previstos.

Parâmetros (`reconstruct:` no YAML):

| Parâmetro | Padrão | Significado |
|---|---|---|
| `frontier_threshold` | 0,5 | P mínima de fronteira para propor vizinhos |
| `slot_threshold` | 0,5 | P mínima de existência do slot |
| `merge_radius` | 0,6·s | candidato próximo a nó existente vira só aresta |
| `link_radius` | 1,1·s | novo nó é ligado aos nós dentro desse raio |
| `max_steps` | 25 | iterações de crescimento |
| `max_growth` | 3,0 | máximo de 3× o nº de nós observados |
| `points_per_new_node` | 48 | pontos gerados por nó previsto |

Saídas:

* `*_grafo.npz`: posições, normais, σ, origem (0 observado, 1 previsto),
  confiança e arestas;
* `*.ply`: pontos observados em cinza, previstos em vermelho (CloudCompare,
  MeshLab, Blender);
* `*.png`: planta, perfil e 3D.

Nuvem → malha (opcional): reconstrução de Poisson no CloudCompare ou MeshLab
(*Filters → Remeshing → Screened Poisson*), usando as normais. Fora do código
para evitar dependência de Open3D.

## Resultados

### Cenário padrão (50% observado)

Execução de referência: 25/11/2026, CPU de 4 núcleos,
[configs/default.yaml](configs/default.yaml), semente 42. Pequenas variações
são esperadas em outra máquina ou versão do PyTorch.
Relatórios: `outputs/reports/eval_test.md`/`.json`, `outputs/reports/eval_val.md`/`.json`.

#### Dados e treino

| | |
|---|---|
| Cavernas reais com grafo | 41 (34 treino, 2 validação, 5 teste) |
| Cavernas sintéticas | 400 (360 treino, 40 validação) |
| Clima ERA5 (Open-Meteo) | 38 das 46 linhas do catálogo; 8 com valores estimados (limite da API). Completar com `python run.py climate` |
| Parâmetros | 1,40 M |
| Tempo de treino | ~40 min por modelo (40 épocas × ~60 s) |

![curvas de treino](docs/img/training_curves.png)

Validação: perda 2,49 → 1,07; AUC de fronteira 0,71 → 0,994; erro de
deslocamento (smooth-L1, em s) 0,34 → 0,14. Perdas de treino e validação
acompanham-se (sem sobreajuste aparente).

#### Cavernas reais de teste

5 cavernas × 3 máscaras (bfs, eden, cut), 50% observado, raio de casamento 1·s.

| Método | F1 nós ↑ | Precisão ↑ | Revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | Erro contagem ↓ | AUC fronteira ↑ |
|---|---|---|---|---|---|---|---|
| Modelo + ambiente | **0,598** | 0,761 | **0,507** | 1,068 | **0,697** | **0,255** | **0,991** |
| Modelo sem ambiente (ablação) | 0,577 | **0,774** | 0,477 | **1,045** | 0,690 | 0,308 | **0,991** |
| Linha de base geométrica | 0,126 | 0,077 | 0,363 | 4,360 | 0,162 | 1,902 | 0,748 |

Por caverna (modelo + ambiente, média das 3 máscaras):

| Caverna | Tipo | F1 nós | Chamfer (s) | AUC fronteira |
|---|---|---|---|---|
| Tischofer Höhle (Áustria) | cárstica | 0,705 | 0,726 | 0,997 |
| Lippukallio kiipeily (Finlândia) | fenda em granito | 0,622 | 0,793 | 0,974 |
| Krka A-Frame (Croácia) | cárstica | 0,621 | 0,692 | 0,997 |
| Aphrodite's cave (Grécia) | erosiva em conglomerado | 0,523 | 2,030 | 0,992 |
| Viimsi Koobas (Estônia) | marinha | 0,521 | 1,097 | 0,995 |

#### Validação

| Conjunto | Método | F1 nós | Chamfer (s) | AUC fronteira |
|---|---|---|---|---|
| reais (2 cavernas, 6 máscaras) | modelo + ambiente | 0,548 | 1,071 | 0,994 |
| | sem ambiente | 0,540 | 1,113 | 0,993 |
| | base geométrica | 0,121 | 4,030 | 0,740 |
| sintéticas (40 cavernas, 120 máscaras) | modelo + ambiente | 0,505 | 1,790 | 0,990 |
| | sem ambiente | 0,490 | 1,842 | 0,990 |
| | base geométrica | 0,096 | 4,751 | 0,760 |

1. Contra a linha de base geométrica (continuação na direção oposta aos
   vizinhos): F1 de nós ~5× maior, Chamfer de ~4,4·s para ~1,1·s. O ganho se
   mantém nas cavernas reais de teste, com treino majoritariamente sintético.
2. Localização da fronteira: AUC 0,99. Extensão e forma da continuação:
   revocação ≈ 0,5 (problema ambíguo: o trecho pode terminar, bifurcar ou virar).
3. Efeito do ambiente: F1 maior em 12 de 15 pares (caverna, máscara) de teste
   e na validação real e sintética; Chamfer pior em 11 de 15. O modelo com
   ambiente prevê mais nós (mais revocação, menor erro de contagem, menos
   precisão). Com 5 cavernas de teste, a diferença não é estatisticamente
   conclusiva. Causas prováveis: (a) a geometria observada já concentra a
   informação; (b) ambiente das reais aproximado e pouco variado (maioria
   europeia, climas C/D); (c) no gerador, o ambiente afeta mais propriedades
   globais (ramos, laços) que a continuação local. No protocolo de 6 máscaras
   da reconstrução parcial (`outputs/ablacao_ambiente/`), não há efeito
   mensurável: F1 0,607 com ambiente e 0,600 sem a 50% observado (com ambiente
   vence em 18 de 30 casos); 0,707 e 0,712 a 80% observado (11 de 30).
4. Piores casos: Afrodite (salão erosivo amplo e irregular) e Viimsi (cavidade
   marinha), onde a continuação depende pouco do trecho visto.

#### Mapas

3 cavernas reais de teste, máscara `bfs`, 50% observado. Cinza: observado;
azul: parte real oculta; vermelho: previsão. Planta (X–Y), perfil (X–Z) e 3D.

##### Krka A-Frame (cárstica, Croácia)

![Krka](docs/img/krka-a-frame_modelo_ambiente.png)

Linha de base geométrica, mesma máscara:

![Krka base](docs/img/krka-a-frame_base_geometrica.png)

##### Lippukallio kiipeilyhalkeamaluola (fenda em granito, Finlândia)

![Lippukallio](docs/img/lippukallio-kiipeily_modelo_ambiente.png)

##### Aphrodite's cave (erosiva, Grécia)

![Afrodites](docs/img/afrodites_modelo_ambiente.png)

##### Grafo TopTri de uma caverna de teste

![Grafo](docs/img/krka-a-frame_grafo.png)

##### Reconstrução a partir de malha parcial (`--mesh`)

Metade de Viimsi Koobas recortada por seleção TopTri (`grow_region` a partir
de um triângulo semente, predicado `x < mediana`), salva como PLY e completada
com `python run.py reconstruct --mesh viimsi_parcial.ply --catalog-id viimsi-koobas`.
Sem verdade de campo na figura.

![Viimsi parcial](docs/img/viimsi_parcial_map.png)

#### Arquivos gerados

* `outputs/maps/*.png`: mapas de teste e validação, 3 métodos;
* `outputs/clouds/*.ply`: nuvens reconstruídas (cinza observado, vermelho
  previsto) e `*_ground_truth.ply` (cinza observado, azul oculto);
* `outputs/reconstructions/`: saídas de `reconstruct`;
* `outputs/checkpoints/`: `model.pt`, `model_noenv.pt` e históricos.

### Reconstrução parcial (20% a reconstruir)

No cenário padrão ([seção 1](#cenário-padrão-50-observado)) o modelo observa 50%
e reconstrói 50%, com revocação ~0,5. Aqui observa 80% e reconstrói 20%.

#### Desenho

| | |
|---|---|
| Config | [configs/reconstrucao20.yaml](configs/reconstrucao20.yaml) (herda de `default.yaml`; saídas em `outputs/reconstrucao20/`) |
| Modelo geral | `outputs/checkpoints/model.pt`, treinado com 25–85% observado |
| Modelo especializado | mesma arquitetura e dados, com ambiente; treino com 70–90% observado; checkpoint escolhido na validação a 80%. 40 épocas, ~55 min |
| Linha de base | extrapolação geométrica (a do cenário padrão) |
| Frações observadas | 50%, 60%, 70%, 80% (50%, 40%, 30%, 20% a reconstruir) |
| Teste | 5 cavernas reais × 6 máscaras (bfs, eden, cut, 2 de cada) = 30 casos por fração |
| Validação | 42 cavernas (2 reais + 40 sintéticas) × 6 máscaras = 252 casos por fração |

Máscaras determinadas por semente, caverna e índice: todos os métodos veem as
mesmas partes (comparação pareada). Para mesma estratégia e semente, a máscara
de 80% estende a de 50%. Métricas e raio de casamento (1·s) iguais ao cenário
padrão.

Reprodução:

```bash
python run.py --config configs/reconstrucao20.yaml train
python run.py --config configs/reconstrucao20.yaml compare-fracs
python run.py --config configs/reconstrucao20.yaml compare-fracs --splits val --no-maps
```

#### Teste (cavernas reais)

Média ± erro-padrão sobre 30 casos.

| Observado | A reconstruir | Método | F1 nós ↑ | Precisão ↑ | Revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | Erro contagem ↓ |
|---|---|---|---|---|---|---|---|---|
| 50% | 50% | modelo geral | **0,607 ± 0,021** | 0,771 | **0,517** | **1,031** | **0,698** | **0,286** |
| | | especializado | 0,502 ± 0,023 | **0,934** | 0,352 | 1,183 | 0,627 | 0,697 |
| | | base geométrica | 0,133 | 0,081 | 0,379 | 3,952 | 0,170 | 1,885 |
| 60% | 40% | modelo geral | **0,660** | 0,813 | **0,568** | **0,907** | **0,759** | **0,271** |
| | | especializado | 0,605 | **0,922** | 0,459 | 0,961 | 0,719 | 0,570 |
| 70% | 30% | modelo geral | **0,678** | 0,779 | **0,614** | 0,918 | **0,773** | **0,242** |
| | | especializado | 0,663 | **0,869** | 0,547 | **0,882** | 0,769 | 0,392 |
| 80% | 20% | modelo geral | 0,707 ± 0,031 | 0,747 | **0,683** | 0,983 | 0,790 | 0,246 |
| | | especializado | **0,728 ± 0,030** | **0,797** | 0,680 | **0,865** | **0,814** | **0,095** |
| | | base geométrica | 0,057 | 0,030 | 0,505 | 5,567 | 0,074 | 10,897 |

![qualidade × fração a reconstruir (teste)](docs/img/comparacao_fracoes_test.png)

F1 de nós por caverna (média das 6 máscaras):

| Caverna | Geral @ 50% obs. | Geral @ 80% obs. | Especializado @ 80% obs. |
|---|---|---|---|
| Krka A-Frame | 0,633 | 0,888 | **0,898** |
| Tischofer Höhle | 0,691 | 0,779 | **0,788** |
| Viimsi Koobas | 0,583 | 0,713 | **0,742** |
| Lippukallio kiipeily | 0,614 | 0,635 | **0,657** |
| Aphrodite's cave | 0,515 | 0,519 | **0,557** |

#### Validação (42 cavernas)

| Observado | Método | F1 nós ↑ | Precisão ↑ | Revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | Erro contagem ↓ |
|---|---|---|---|---|---|---|---|
| 50% | modelo geral | **0,512 ± 0,011** | 0,621 | **0,447** | **1,726** | **0,593** | **0,201** |
| | especializado | 0,451 ± 0,010 | **0,886** | 0,313 | 1,890 | 0,545 | 0,704 |
| 80% | modelo geral | 0,642 ± 0,012 | 0,671 | **0,636** | 1,131 | 0,717 | 0,310 |
| | especializado | **0,653 ± 0,013** | **0,730** | 0,605 | **1,093** | **0,723** | **0,095** |

![qualidade × fração a reconstruir (validação)](docs/img/comparacao_fracoes_val.png)

Comparações pareadas (mesma caverna e máscara):

| Comparação | Teste (30 casos) | Validação (252 casos) |
|---|---|---|
| Modelo geral: F1 a 80% obs. > F1 a 50% obs. | 24 / 30 | 201 / 252 |
| Especializado: F1 a 80% obs. > F1 a 50% obs. | 28 / 30 | 224 / 252 |
| Especializado a 80% obs. > geral a 50% obs. (F1) | 26 / 30 | 206 / 252 |
| A 80% obs.: especializado > geral (F1) | 21 / 30 (Δ = +0,022 ± 0,007) | 146 / 252 (Δ = +0,011 ± 0,005) |
| A 50% obs.: especializado > geral (F1) | 0 / 30 (Δ = −0,105 ± 0,008) | 54 / 252 (Δ = −0,061 ± 0,006) |

1. A precisão aumenta com a parte a reconstruir menor. Teste: F1 de nós 0,61
   (50%) → 0,73 (20%); F-score de pontos 0,70 → 0,81. Monotônico em
   50 → 40 → 30 → 20% e presente nas 5 cavernas. Validação: 0,51 → 0,65. A
   maior melhora é na revocação (0,52 → 0,68): as lacunas ficam próximas de
   bordas observadas.
2. O ganho vem principalmente da tarefa. O modelo geral sobe de 0,61 para
   0,71 sem retreino; o especializado acrescenta +0,02 de F1 (melhor em 21/30
   casos de teste e 146/252 de validação). Sua principal vantagem é a
   contagem: erro relativo 0,25 → 0,10, com precisão 0,80 contra 0,75 e
   Chamfer 0,87·s contra 0,98·s.
3. O especializado é pior fora do seu cenário. A 50% observado: F1 0,50
   contra 0,61; subestima o que falta, revocação 0,35, precisão 0,93.
4. A linha de base geométrica piora a 20%: não estima quanto falta e erra a
   contagem em ~11×. O ganho do modelo não decorre apenas de a métrica ficar
   mais fácil.
5. Afrodite (salão erosivo amplo) praticamente não melhora (0,52 → 0,56);
   Lippukallio melhora pouco (0,61 → 0,66). Em galerias cársticas (Krka,
   Tischofer), F1 de 0,79–0,90 a 20%.

Recomenda-se para levantamentos quase completos, modelo especializado
(`outputs/reconstrucao20/checkpoints/model.pt`). Para fração conhecida
incerta ou ≤ 60%, modelo geral.

#### Exemplo

Krka A-Frame (Croácia). Cinza: observado; azul: real oculto; vermelho: previsto.

Modelo geral, 50% observado:

![Krka 50% observado](docs/img/krka_50obs_geral.png)

Modelo especializado, 80% observado (F1 0,91, Chamfer 0,31·s, 56 nós previstos
para 51 ocultos):

![Krka 80% observado](docs/img/krka_80obs_especializado.png)

#### Ressalvas

* 5 cavernas reais de teste. As diferenças entre frações (≈ 0,1 de F1) são
  várias vezes o erro-padrão e se repetem na validação. A diferença entre
  geral e especializado a 80% (≈ 0,01–0,02) é pequena, mas consistente nos
  dois conjuntos.
* "20% a reconstruir" refere-se aos nós do grafo, não a volume ou comprimento
  de galeria. Com `bfs`, os 20% ocultos tendem a ser as extremidades; com
  `eden` e `cut`, podem ser vários trechos.
* Métricas absolutas não são totalmente comparáveis entre frações: a 20% há
  ~51 nós a prever (contra ~131) e cada lacuna é adjacente à parte observada.
  A linha de base geométrica mostra que isso, sozinho, não explica o ganho.

## Estrutura

```
run.py                  CLI (python run.py -h)
configs/                default.yaml (completo), quick.yaml (teste rápido),
                        reconstrucao20.yaml (cenário: reconstruir só 20%)
src/cavegraph/
  io_mesh.py            leitura STL/PLY/OBJ/GLB, solda, decimação, PLY de saída
  toptri.py             estrutura TopTri e consultas topológicas
  pointcloud.py         algoritmos de nuvem de pontos e métricas
  graph_builder.py      malha → grafo de patches
  environment.py        vetor ambiental, catálogo, clima Open-Meteo, Köppen
  synthetic.py          gerador procedural de cavernas condicionado ao ambiente
  dataset.py            máscaras de observação parcial, features, lotes
  model.py              GNN (PyTorch puro) e perda com casamento húngaro
  train.py              construção do dataset e treino
  reconstruct.py        crescimento iterativo e nuvem reconstruída
  evaluate.py           métricas, linha de base, ablação e mapas
  visualize.py          mapas e figuras
  download.py           planetcaver/arkko e Sketchfab
tests/                  testes unitários
data/
  catalog/caves.csv     46 cavernas com URL, coordenadas, clima, litologia e gênese
  catalog/climate_cache.json   respostas da API Open-Meteo
  raw/                  modelos baixados (planetcaver/, sketchfab/, custom/)
  processed/graphs/     grafos .npz (real/, synthetic/)
outputs/
  checkpoints/          model.pt, model_noenv.pt, históricos
  reports/              eval_test/eval_val (.md/.json), curvas de treino
  maps/                 mapas das cavernas de teste
  clouds/               nuvens .ply reconstruídas e verdade de campo
  reconstructions/      saídas de reconstruct
  reconstrucao20/       cenário de 20% a reconstruir
docs/img/               figuras deste README
```

`data/raw/` e `data/processed/` são gerados por `python run.py download` e
`python run.py build` e não fazem parte do repositório.

## Referências

### Estrutura topológica

* Figueiredo, M.; Rodrigues, J. I.; Silvestre, I.; Veiga-Pires, C. (2014).
  **A Topological Framework for Interactive Queries on 3D Models in the Web.**
  *The Scientific World Journal*. <https://pmc.ncbi.nlm.nih.gov/articles/PMC3997994/>
  — estrutura TopTri e consultas topológicas em modelos 3D de cavernas na Web.
* Rodrigues, J. I.; Figueiredo, M.; Silvestre, I.; Veiga-Pires, C. (2015).
  **Geometrical and Topological Modelling: A Fast Computation of Spatial 3D TLS
  Data Selections.** IEEE International Congress on Big Data (BigData Congress).
  <https://ieeexplore.ieee.org/document/7207197> — seleção espacial rápida
  sobre dados de varredura laser terrestre usando adjacência topológica.

### Dados

* Arkko, J. et al. **Planetcaver 3D cave model list.** <https://planetcaver.net/modellist.html>
* apo11o. **Caves (coleção Sketchfab).** <https://sketchfab.com/apo11o/collections/caves-07ee4f88db6a433b95f505477bbc9c23>
* Hersbach, H. et al. (2020). **The ERA5 global reanalysis.** *Q. J. R. Meteorol. Soc.* 146:1999–2049.
* Open-Meteo Historical Weather API. <https://open-meteo.com/en/docs/historical-weather-api>
* Peel, M. C.; Finlayson, B. L.; McMahon, T. A. (2007). **Updated world map of the
  Köppen–Geiger climate classification.** *HESS* 11:1633–1644.

### Nuvens de pontos e malhas

* Rossignac, J.; Borrel, P. (1993). **Multi-resolution 3D approximations for
  rendering complex scenes.** *Modeling in Computer Graphics* — decimação por vertex clustering.
* Eldar, Y. et al. (1997). **The farthest point strategy for progressive image sampling.** *IEEE TIP* — FPS.
* Hoppe, H. et al. (1992). **Surface reconstruction from unorganized points.** *SIGGRAPH* — normais por PCA.
* Weinmann, M.; Jutzi, B.; Mallet, C. (2015). **Semantic point cloud interpretation based on optimal
  neighborhoods, relevant features and efficient classifiers.** *ISPRS J.* — descritores de forma.
* Fan, H.; Su, H.; Guibas, L. (2017). **A point set generation network for 3D object reconstruction.** *CVPR* — distância de Chamfer.
* Tatarchenko, M. et al. (2019). **What do single-view 3D reconstruction networks learn?** *CVPR* — F-score.

### Aprendizado em grafos

* Gilmer, J. et al. (2017). **Neural message passing for quantum chemistry.** *ICML* — MPNN.
* Wang, Y. et al. (2019). **Dynamic graph CNN for learning on point clouds.** *ACM TOG* — EdgeConv.
* Battaglia, P. et al. (2018). **Relational inductive biases, deep learning, and graph networks.** — atualização de arestas.
* Carion, N. et al. (2020). **End-to-end object detection with transformers.** *ECCV* — predição de conjunto com casamento húngaro.

### Espeleogênese (base das heurísticas do gerador sintético)

* Palmer, A. N. (1991). **Origin and morphology of limestone caves.** *GSA Bulletin* 103:1–21.
* Ford, D.; Williams, P. (2007). **Karst Hydrogeology and Geomorphology.** Wiley.
* Klimchouk, A. (2007). **Hypogene speleogenesis.** NCKRI.
* Kempe, S. (2019). **Volcanic rock caves.** In *Encyclopedia of Caves* (3ª ed.).

## Uso de inteligência artificial

Este projeto foi desenvolvido com o auxílio de ferramentas de inteligência
artificial, especificamente o Claude Code. Todo o conteúdo produzido ou
modificado com o auxílio de IA, seja código, documentação ou figuras, foi
revisado.

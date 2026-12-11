# linux-game-perf

**Compatibilidade de jogos no Linux — prevista antes de você abrir o jogo.**

Você informa o appid (ou nome) do jogo na Steam; a ferramenta cruza **o seu hardware real** (detectado na máquina), **o sumário da comunidade no ProtonDB** e um **modelo preditivo** para responder:

- esse jogo roda bem nesta máquina?
- qual Proton usar (padrão, Experimental ou GE-Proton)?
- quais opções de inicialização da Steam (`MANGOHUD=1 gamemoderun %command%` etc.)?
- qual preset gráfico sugerido e **qual FPS estimado** em cada nível?

Depois que você joga, a telemetria real (CPU/GPU/RAM/temps + log CSV do MangoHud) fecha o ciclo: o FPS medido vira a verdade contra a estimativa pré-jogo.

> Nada de Titanic/Kaggle: os dados são coletados de fontes vivas, sujas e mutáveis — e é exatamente isso que torna o projeto difícil de verdade.

## Arquitetura

```mermaid
flowchart LR
    PDB["ProtonDB<br/>sumário oficial por appid"] -->|GET /api/v1/reports/summaries/{appid}.json| COLLECT
    DUMP["Dump público de relatórios<br/>(JSON/JSONL)"] --> COLLECT
    COLLECT["collect + normalize<br/>dataset.py / protondb.py"] -->|linhas deduplicadas| TRAIN
    HW["Seu hardware<br/>/proc, lspci, glxinfo, nvidia-smi"] --> PRED
    TRAIN["train<br/>sklearn RF ou heurística"] -->|"model.json"| PRED["predict<br/>model.py"]
    PDB --> PRED
    PRED --> REC["recommend<br/>recommend.py"] --> CLI["CLI / API FastAPI"]
    MH["MangoHud (durante o jogo)"] --> TEL["telemetry<br/>parse + resumo"] --> CLI
```

| Módulo | Responsabilidade |
|---|---|
| `src/linux_game_perf/hardware.py` | Detecta CPU/RAM/GPU/kernel/driver/distro só com stdlib (`/proc`, `lspci`, `glxinfo`, `nvidia-smi` quando existem). Score heurístico de GPU 0–1 como feature. |
| `src/linux_game_perf/protondb.py` | Cliente do endpoint oficial de sumário + normalização tolerante de relatórios (dump ProtonDB, formato max-p.me, VMDB). `pending` cai para `provisionalTier`; 404 = jogo sem reports, não erro. |
| `src/linux_game_perf/dataset.py` | Linhas de treino deduplicadas e **split agrupado por appid** (anti-vazamento). |
| `src/linux_game_perf/model.py` | RandomForest (sklearn) ou heurística linear interpretável. Prevê o rank de compatibilidade; FPS é estimativa transparente calibrada por `gpu_score × tier`. |
| `src/linux_game_perf/recommend.py` | Proton sugerido, launch options, variáveis de ambiente por vendor (NVIDIA/AMD), preset gráfico, notas e riscos. |
| `src/linux_game_perf/telemetry.py` | Snapshot ao vivo (psutil opcional, senão `/proc` + loadavg; GPU% / VRAM via sysfs do amdgpu ou `nvidia-smi`) e parser de CSV do MangoHud com aliases de coluna; resumo com FPS médio e 1% low. FPS só existe no log do MangoHud durante o jogo — fora dele o campo fica `null` de propósito. |
| `src/linux_game_perf/cli.py` / `api.py` | CLI (`recommend/collect/train/telemetry/serve`) e API FastAPI (`/health`, `/hardware`, `/games/{id}/summary`, `/predict`, `/telemetry/summary`). |

## Anti-vazamento (o detalhe que separa ML sério de notebook)

- As **features são só hardware + ambiente**: núcleos, RAM, score da GPU, GE-Proton, driver conhecido, kernel major.
- `appid`, o rating-alvo e o **tier agregado do ProtonDB ficam fora das features** — o sumário é um *prior* separado, aplicado só na inferência. Usar o tier agregado para "prever" o rating de um relatório dele mesmo seria vazamento clássico.
- O split treino/teste é **agrupado por appid**: o mesmo jogo nunca aparece dos dois lados, então a métrica (`mae_group_split`) mede generalização para jogos novos, não memorização.

## Instalação

Núcleo 100% stdlib — funciona sem instalar nada além de Python ≥ 3.10:

```bash
git clone https://github.com/Diogoprogramador/linux-game-perf
cd linux-game-perf
PYTHONPATH=src python3 -m linux_game_perf --help
```

Extras opcionais (venv recomendado):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install '.[ml,api,telemetry]'   # sklearn + FastAPI/uvicorn + psutil
# ou: pip install -e '.[all]'
```

## Uso

### 1. Recomendar antes de jogar (com rede: busca o sumário ao vivo)

```bash
PYTHONPATH=src python3 -m linux_game_perf recommend --appid 1245620 --name "Elden Ring"
PYTHONPATH=src python3 -m linux_game_perf recommend --appid 730 --name "Counter-Strike 2" --json
```

Sem rede, com arquivos locais:

```bash
echo '{"tier":"gold","score":0.79,"confidence":"strong","total":2115}' > /tmp/summary.json
PYTHONPATH=src python3 -m linux_game_perf recommend \
  --appid 1245620 --name "Elden Ring" --offline-summary /tmp/summary.json
```

### 2. Coletar dados e treinar

```bash
# Sumários ao vivo (sempre funciona) + relatórios de um dump público:
PYTHONPATH=src python3 -m linux_game_perf collect \
  --appid 1245620 --appid 730 \
  --reports-file examples/sample_reports.json --out data/rows.jsonl

PYTHONPATH=src python3 -m linux_game_perf train \
  --data data/rows.jsonl --out model.json

PYTHONPATH=src python3 -m linux_game_perf recommend \
  --appid 1245620 --model model.json --json
```

### 3. Telemetria real (durante o jogo)

O MangoHud precisa estar instalado e com log ativado na sessão de jogo. Ao vivo:

```bash
PYTHONPATH=src python3 -m linux_game_perf telemetry --duration 10 --interval 1 --out samples.json
```

A partir de um log CSV exportado pelo MangoHud:

```bash
PYTHONPATH=src python3 -m linux_game_perf telemetry \
  --mangohud-log examples/mangohud_log.csv --json
```

Saída inclui `fps_avg`, `fps_1pct_low`, uso/temps de CPU e GPU. É esse FPS medido que, jogo a jogo, calibra a estimativa heurística do passo 1.

### 4. API

```bash
pip install '.[api]'
PYTHONPATH=src python3 -m linux_game_perf serve --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"appid":730,"name":"CS2","hardware":{"cpu_cores":8,"ram_gb":32,"gpu_model":"NVIDIA GeForce RTX 4070","gpu_vendor":"nvidia"},"summary":{"tier":"gold","score":0.8,"confidence":"strong","total":100}}'
```

## Fontes de dados e limites honestos

- **Sumário do ProtonDB (verificado ao vivo):** `GET https://protondb.com/api/v1/reports/summaries/{appid}.json` → `{tier, provisionalTier, score, confidence, total, trendingTier, bestReportedTier}`. Sem reports, retorna 404 HTML — o código trata como "sem dados", nunca como crash.
- **Relatórios individuais:** o endpoint antigo `/api/v1/reports/app/{id}` foi descontinuado (404). Os relatórios hoje são servidos por URLs internas com hash e mudam sem aviso; por isso o coletor recebe relatórios via arquivo (`--reports-file`: dump público JSON/JSONL) e normaliza os formatos conhecidos. Não dependemos de scraping frágil da página web.
- **FPS:** o ProtonDB não publica FPS por relatório. A estimativa pré-jogo é uma heurística explícita (`gpu_score × fator do tier`, base 1080p) — rotulada como estimativa nas explicações da predição. O número sério vem da sua telemetria com MangoHud.
- **Hardware desconhecido** vira feature conservadora documentada, nunca chute silencioso.

## Testes

```bash
# Com todas as dependências (API testada de verdade, sem skips):
.venv/bin/python -m unittest discover -s tests -v
# Com o python do sistema (sem fastapi/sklearn/psutil): os testes da API são pulados.
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Cobrem parsers de hardware/MangoHud, cliente com fetcher injetado (sem rede), normalização dos três formatos de relatório, split anti-vazamento, ordem das predições (hardware forte > fraco), regras de recomendação (borked avisa, RAM baixa gera nota) e a CLI offline. Testes da API são pulados se o FastAPI não estiver instalado.

## Roadmap

- [ ] Calibração FPS: regressão das suas sessões MangoHud (medido vs. estimado) por jogo/GPU
- [ ] Descobrir appids instalados via `appmanifest` do Steam automaticamente
- [ ] Suporte a dumps grandes do ProtonDB em streaming (sem carregar 2 GB na RAM)
- [ ] XGBoost como backend alternativo com comparação de MAE no split agrupado
- [ ] Página simples (Streamlit) consumindo a API

## Licença

MIT

# GRPO CodeForge

**RL-дообучение языковой модели решать алгоритмические задачи с проверкой кода в изолированной Docker-песочнице.**

Проект берёт `Qwen2.5-Coder-1.5B-Instruct`, дообучает её методом **GRPO** (Group Relative Policy Optimization) на датасете **APPS** и награждает не за «красивые рассуждения», а за **реально проходящие тесты**. Каждое сгенерированное решение компилируется и запускается в sandbox-контейнере, а число пройденных тестов превращается в reward-сигнал.

> Курсовая работа: audited-эксперимент с воспроизводимыми артефактами, бенчмарками APPS-200 / HumanEval-164 и веб-стендом для демонстрации модели.

---

## Результаты

### APPS-200 (holdout, 200 задач)

| Метрика | Base (zero-shot) | **GRPO v4.2-1** | Δ |
|---|---:|---:|---:|
| pass@1 | 24.0% (48/200) | **27.5%** (55/200) | **+3.5 п.п.** |
| mean test pass rate | 0.3717 | **0.3909** | +1.9 п.п. |
| code extracted | 100% | **100%** | — |
| корректный формат ответа | 5% | **96%** | **+91 п.п.** |

### HumanEval-164

| Метрика | Base (plain) | **GRPO v4.2-1** (think) |
|---|---:|---:|
| pass@1 | 62.2% (102/164) | **62.2%** (102/164) |
| корректный формат ответа | — | **100%** |

### Качество кода (radon, APPS-200)

| Показатель | Значение |
|---|---:|
| средняя цикломатическая сложность | 3.66 |
| средний maintainability index | 80.3 |
| средний SLOC | 10.9 |
| средняя длина ответа | 220 токенов |
| среднее время генерации | 38.6 с |

**Главный вывод:** RL не «взламывает» метрику и не раздувает рассуждения — модель учится прежде всего **дисциплине формата** (`<think>…</think><answer>…</answer>`), из-за чего растёт доля решений, которые вообще доходят до проверки тестами. Прирост pass@1 на APPS скромный, но устойчивый; на HumanEval изменений нет.

---

## Как это работает

```
APPS (train)                GRPO rollout                    Reward
┌──────────────┐   ┌──────────────────────────┐   ┌────────────────────────┐
│ 2553 задачи  │──▶│ Qwen2.5-Coder-1.5B + LoRA│──▶│ извлечение кода        │
│ intro +      │   │ 6 генераций на промпт    │   │   ↓                    │
│ interview    │   │ T=0.7, top_p=0.95        │   │ Docker sandbox (5050)  │
└──────────────┘   └──────────────────────────┘   │ прогон юнит-тестов     │
                                                  │   ↓                    │
                                                  │ correctness + format   │
                                                  └────────────────────────┘
                                                            │
                                            ┌───────────────▼──────────────┐
                                            │ GRPO update (LoRA, QLoRA 4bit)│
                                            └──────────────────────────────┘
```

1. **Данные.** APPS: 2838 задач → очистка и анти-утечка → **train 2638 / test 200**. Для финального прогона (`v4.2-1`) используется подмножество **2553** задачи (introductory + interview, без competition).
2. **Rollout.** На каждый промпт — 6 completions, обязательный формат `<think>` + `<answer>` с python-блоком.
3. **Sandbox.** Из ответа извлекается последний python-блок, отправляется по HTTP на `127.0.0.1:5050/evaluate`. Сервер запускает решение против тестов APPS (fn / stdin / starter-only) с таймаутами и лимитами.
4. **Reward.**
   - `correctness` — доля пройденных тестов (0…1);
   - `format` — структура ответа, ровно один code-block, чистые границы, вес **0.02** (format gate, чтобы не было reward hacking);
   - жёсткий отсев placeholder-ответов (`# Your valid python code here`).
5. **Обучение.** QLoRA 4-bit NF4, LoRA `r=8`, `alpha=16`, `dropout=0.05`, lr `1e-5` (cosine), batch `1 × grad_accum 12 × 6 generations`, `max_completion_length=1024`, всего **400 шагов** (resume с checkpoint-50 предыдущей версии). NaN/inf за прогон — 0.

---

## Структура репозитория

```
GRPO_CodeForge/
├── src/
│   ├── core/                  # пути, загрузка модели и токенизатора
│   ├── data/                  # скачивание APPS, подготовка промптов, сплиты
│   ├── sandbox/               # клиент Docker-sandbox (HTTP)
│   ├── training/              # GRPO v4.2-1, reward-функции
│   └── compare_banch/         # бенчмарк APPS-200 + отчёты
├── docker/sandbox/server.py   # HTTP-сервер исполнения кода (порт 5050)
├── docker-compose.yaml        # sandbox-контейнер с лимитами CPU/RAM
├── benchmarks/humaneval/      # HumanEval-164: данные, запуск, отчёты
├── dataset/
│   ├── processed/             # train_filtered.jsonl, train_v4_2_1.jsonl
│   └── test_dataset/          # APPS-200 holdout + split_manifest.json
├── dataset_cleaning/          # анализ битых задач и очистка датасета
├── results/                   # summary.json / predictions / отчёты прогонов
├── experiments/grpo_v4.2-1/   # train.log, solve_log.csv, графики
├── audit/                     # аудит эксперимента, REVISION_REPORT.md
├── web_stand/                 # FastAPI + HTML демо-стенд
└── configs/                   # описания конфигов SFT / GRPO
```

---

## Быстрый старт

### 1. Окружение

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Sandbox

```bash
docker compose up -d sandbox
curl http://127.0.0.1:5050/health
```

### 3. Данные

```bash
python src/data/download.py     # скачать APPS
python src/data/prepare.py      # собрать train_filtered.jsonl
```

### 4. Обучение

```bash
python src/training/train_grpo_v4_2_1.py
```

### 5. Оценка на APPS-200

```bash
python src/compare_banch/benchmark.py ^
  --adapter-path experiments/grpo_v4.2-1/final_adapter ^
  --dataset-path dataset/test_dataset/test_tasks.jsonl ^
  --run-name grpo_v4.2-1_final
```

### 6. HumanEval

```bash
python benchmarks/humaneval/download_humaneval.py
python benchmarks/humaneval/run_humaneval_benchmark.py --adapter-path experiments/grpo_v4.2-1/final_adapter --think-mode normal
```

### 7. Веб-стенд

```bash
run_web_stand.bat
# или
python web_stand/app.py
```

Стенд поднимается на `http://0.0.0.0:8000`, грузит base-модель + LoRA-адаптер в 4-bit и показывает ответ модели вместе с прогоном тестов.

---

## Что не попало в репозиторий

Веса и сырые данные слишком тяжёлые для git (полный проект — ~27 ГБ) и исключены через `.gitignore`:

| Путь | Размер | Почему |
|---|---:|---|
| `models/` | ~24.6 ГБ | базовые модели Qwen2.5-Coder / SmolLM2 |
| `experiments/*/checkpoints/` | ~2.7 ГБ | чекпоинты GRPO |
| `experiments/*/final_adapter/` | 46 МБ | LoRA-адаптер (воспроизводится обучением) |
| `dataset/raw/` | 102 МБ | сырой APPS, скачивается скриптом |
| `.venv/` | — | локальное окружение |

В репозитории остаются **все конфиги, код, логи финального прогона, предикции и отчёты**, необходимые для проверки результатов.

---

## Артефакты аудита

- [`audit/REVISION_REPORT.md`](audit/REVISION_REPORT.md) — полный разбор эксперимента: сверка промптов train/bench, утечки train↔test, пересчёт метрик, reward hacking, воспроизводимость.
- [`results/full_comparison/`](results/full_comparison) — сводное сравнение base vs GRPO.
- [`benchmarks/humaneval/COMPARISON.md`](benchmarks/humaneval/COMPARISON.md) — разбор HumanEval-прогонов.

## Стек

`PyTorch` · `Transformers` · `TRL (GRPO)` · `PEFT / bitsandbytes (QLoRA)` · `Docker` · `FastAPI` · `radon`

## Автор

**Timofey Radkevich** — БГУ, курсовая работа №2.

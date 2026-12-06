# Benchmark Report: `grpo_v4.2_ckpt100`

## 1. Конфигурация запуска

- **Дата:** 2026-11-27 20:58:44
- **Базовая модель:** `models\base\Qwen2.5-Coder-1.5B-Instruct`
- **Адаптер (LoRA):** `experiments\grpo_v4.2\checkpoints\checkpoint-100`
- **Датасет:** `D:\BSU\course_Work_2\dataset\test_dataset\test_tasks.jsonl` (200 задач × 1 попыток)
- **Режим `<think>`:** `normal`
- **Параметры генерации:** `temperature=0.0`, `top_p=0.95`, `max_new_tokens=1024`
- **Общее время прогона:** 9711.7 сек

## 2. Основные метрики

| Метрика                          | Значение   |
|----------------------------------|------------|
| pass@1                           | 25.50%     |
| Mean Test Pass Rate              | 38.65%     |
| Syntax Valid Rate (AST)          | 97.00%     |
| Code Extracted Rate              | 97.00%     |
| Structure OK (<think>/<answer>)  | 73.00%     |
| Markdown Code Block OK           | 72.00%     |
| Clean End OK                     | 73.00%     |
| Truncation Rate (hit max_tokens) | 0.50%      |

## 3. Качество кода (Radon) и эффективность генерации

| Показатель                                       |   Значение |
|--------------------------------------------------|------------|
| Avg Cyclomatic Complexity (все валидные)         |       3.69 |
| Avg Maintainability Index (все валидные, 0..100) |      83.49 |
| Avg SLOC (все валидные)                          |      11.4  |
| Avg Cyclomatic Complexity (только решённые)      |       3.48 |
| Avg Maintainability Index (только решённые)      |      83.75 |
| Avg SLOC (только решённые)                       |       9.57 |
| Средняя длина генерации (токены)                 |     288.8  |
| Средняя длина <think> (символы)                  |     426    |
| Среднее время генерации (сек/ответ)              |      48.19 |
| Среднее время тестов в Docker (сек/ответ)        |       0.36 |

## 4. Разбивка по сложности (`difficulty`)

| Difficulty   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| competition  |       7 | 0.00%    | 21.66%           | 0.00%          |
| interview    |      60 | 23.33%   | 25.83%           | 58.33%         |
| introductory |     133 | 27.82%   | 45.33%           | 83.46%         |

## 5. Разбивка по типу ввода (`mode`)

| Mode         |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| fn           |     152 | 25.66%   | 41.97%           | 86.18%         |
| starter_only |       5 | 40.00%   | 40.00%           | 80.00%         |
| stdin        |      43 | 23.26%   | 26.78%           | 25.58%         |

## 6. Причины завершения / ошибок (`failure_reasons`)

| Статус               |   Количество | Доля   |
|----------------------|--------------|--------|
| no_code              |            1 | 0.50%  |
| passed               |           51 | 25.50% |
| placeholder_rejected |            5 | 2.50%  |
| runtime_error        |           37 | 18.50% |
| timeout              |            5 | 2.50%  |
| wrong_answer         |          101 | 50.50% |

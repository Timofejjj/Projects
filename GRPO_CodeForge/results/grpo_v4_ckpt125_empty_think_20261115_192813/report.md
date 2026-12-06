# Benchmark Report: `grpo_v4_ckpt125_empty_think`

## 1. Конфигурация запуска

- **Дата:** 2026-11-15 20:44:13
- **Базовая модель:** `models\base\Qwen2.5-Coder-1.5B-Instruct`
- **Адаптер (LoRA):** `experiments\grpo_v4\checkpoints\checkpoint-125`
- **Датасет:** `D:\BSU\course_Work_2\dataset\test_dataset\test_tasks.jsonl` (200 задач × 1 попыток)
- **Режим `<think>`:** `empty`
- **Параметры генерации:** `temperature=0.0`, `top_p=0.95`, `max_new_tokens=1024`
- **Общее время прогона:** 4553.39 сек

## 2. Основные метрики

| Метрика                          | Значение   |
|----------------------------------|------------|
| pass@1                           | 27.50%     |
| Mean Test Pass Rate              | 40.64%     |
| Syntax Valid Rate (AST)          | 99.00%     |
| Code Extracted Rate              | 99.00%     |
| Structure OK (<think>/<answer>)  | 0.00%      |
| Markdown Code Block OK           | 0.00%      |
| Clean End OK                     | 0.00%      |
| Truncation Rate (hit max_tokens) | 1.00%      |

## 3. Качество кода (Radon) и эффективность генерации

| Показатель                                       |   Значение |
|--------------------------------------------------|------------|
| Avg Cyclomatic Complexity (все валидные)         |      3.75  |
| Avg Maintainability Index (все валидные, 0..100) |     80.7   |
| Avg SLOC (все валидные)                          |      9.99  |
| Avg Cyclomatic Complexity (только решённые)      |      3.64  |
| Avg Maintainability Index (только решённые)      |     81.03  |
| Avg SLOC (только решённые)                       |      8.6   |
| Средняя длина генерации (токены)                 |    125.5   |
| Средняя длина <think> (символы)                  |      0     |
| Среднее время генерации (сек/ответ)              |     22.45  |
| Среднее время тестов в Docker (сек/ответ)        |      0.313 |

## 4. Разбивка по сложности (`difficulty`)

| Difficulty   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| competition  |       7 | 0.00%    | 17.52%           | 0.00%          |
| interview    |      60 | 21.67%   | 24.17%           | 0.00%          |
| introductory |     133 | 31.58%   | 49.28%           | 0.00%          |

## 5. Разбивка по типу ввода (`mode`)

| Mode         |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| fn           |     152 | 28.95%   | 45.42%           | 0.00%          |
| starter_only |       5 | 40.00%   | 40.00%           | 0.00%          |
| stdin        |      43 | 20.93%   | 23.78%           | 0.00%          |

## 6. Причины завершения / ошибок (`failure_reasons`)

| Статус        |   Количество | Доля   |
|---------------|--------------|--------|
| no_code       |            2 | 1.00%  |
| passed        |           55 | 27.50% |
| runtime_error |           29 | 14.50% |
| timeout       |            2 | 1.00%  |
| wrong_answer  |          112 | 56.00% |

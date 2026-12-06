# Benchmark Report: `grpo_v4.2-1_ckpt325`

## 1. Конфигурация запуска

- **Дата:** 2026-12-04 03:32:46
- **Базовая модель:** `models\base\Qwen2.5-Coder-1.5B-Instruct`
- **Адаптер (LoRA):** `D:\BSU\course_Work_2\experiments\grpo_v4.2-1\checkpoints\checkpoint-325`
- **Датасет:** `D:\BSU\course_Work_2\dataset\test_dataset\test_tasks.jsonl` (200 задач × 1 попыток)
- **Режим `<think>`:** `normal`
- **Параметры генерации:** `temperature=0.0`, `top_p=0.95`, `max_new_tokens=1024`
- **Общее время прогона:** 8293.7 сек

## 2. Основные метрики

| Метрика                          | Значение   |
|----------------------------------|------------|
| pass@1                           | 27.50%     |
| Mean Test Pass Rate              | 40.03%     |
| Syntax Valid Rate (AST)          | 100.00%    |
| Code Extracted Rate              | 100.00%    |
| Structure OK (<think>/<answer>)  | 96.00%     |
| Markdown Code Block OK           | 96.00%     |
| Clean End OK                     | 96.00%     |
| Truncation Rate (hit max_tokens) | 0.00%      |

## 3. Качество кода (Radon) и эффективность генерации

| Показатель                                       |   Значение |
|--------------------------------------------------|------------|
| Avg Cyclomatic Complexity (все валидные)         |      3.78  |
| Avg Maintainability Index (все валидные, 0..100) |     80.15  |
| Avg SLOC (все валидные)                          |     11.01  |
| Avg Cyclomatic Complexity (только решённые)      |      3.49  |
| Avg Maintainability Index (только решённые)      |     81.66  |
| Avg SLOC (только решённые)                       |      9.53  |
| Средняя длина генерации (токены)                 |    222.8   |
| Средняя длина <think> (символы)                  |    388.7   |
| Среднее время генерации (сек/ответ)              |     41.2   |
| Среднее время тестов в Docker (сек/ответ)        |      0.263 |

## 4. Разбивка по сложности (`difficulty`)

| Difficulty   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| competition  |       7 | 0.00%    | 15.42%           | 71.43%         |
| interview    |      60 | 23.33%   | 25.42%           | 91.67%         |
| introductory |     133 | 30.83%   | 47.92%           | 99.25%         |

## 5. Разбивка по типу ввода (`mode`)

| Mode         |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| fn           |     152 | 27.63%   | 43.41%           | 99.34%         |
| starter_only |       5 | 60.00%   | 60.00%           | 100.00%        |
| stdin        |      43 | 23.26%   | 25.77%           | 83.72%         |

## 6. Причины завершения / ошибок (`failure_reasons`)

| Статус        |   Количество | Доля   |
|---------------|--------------|--------|
| passed        |           55 | 27.50% |
| runtime_error |           34 | 17.00% |
| timeout       |            4 | 2.00%  |
| wrong_answer  |          107 | 53.50% |

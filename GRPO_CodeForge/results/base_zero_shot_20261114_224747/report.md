# Benchmark Report: `base_zero_shot`

## 1. Конфигурация запуска

- **Дата:** 2026-11-15 01:04:37
- **Базовая модель:** `models\base\Qwen2.5-Coder-1.5B-Instruct`
- **Адаптер (LoRA):** `Нет (Zero-Shot Base)`
- **Датасет:** `D:\BSU\course_Work_2\dataset\test_dataset\test_tasks.jsonl` (200 задач × 1 попыток)
- **Режим `<think>`:** `normal`
- **Параметры генерации:** `temperature=0.0`, `top_p=0.95`, `max_new_tokens=1024`
- **Общее время прогона:** 8200.35 сек

## 2. Основные метрики

| Метрика                          | Значение   |
|----------------------------------|------------|
| pass@1                           | 24.00%     |
| Mean Test Pass Rate              | 37.17%     |
| Syntax Valid Rate (AST)          | 94.50%     |
| Code Extracted Rate              | 95.00%     |
| Structure OK (<think>/<answer>)  | 5.00%      |
| Markdown Code Block OK           | 5.00%      |
| Clean End OK                     | 5.00%      |
| Truncation Rate (hit max_tokens) | 1.00%      |

## 3. Качество кода (Radon) и эффективность генерации

| Показатель                                       |   Значение |
|--------------------------------------------------|------------|
| Avg Cyclomatic Complexity (все валидные)         |      3.69  |
| Avg Maintainability Index (все валидные, 0..100) |     87.87  |
| Avg SLOC (все валидные)                          |     12.16  |
| Avg Cyclomatic Complexity (только решённые)      |      3.34  |
| Avg Maintainability Index (только решённые)      |     89.67  |
| Avg SLOC (только решённые)                       |      9.98  |
| Средняя длина генерации (токены)                 |    429.2   |
| Средняя длина <think> (символы)                  |     63.2   |
| Среднее время генерации (сек/ответ)              |     40.61  |
| Среднее время тестов в Docker (сек/ответ)        |      0.391 |

## 4. Разбивка по сложности (`difficulty`)

| Difficulty   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| competition  |       7 | 0.00%    | 21.79%           | 0.00%          |
| interview    |      60 | 23.33%   | 25.42%           | 0.00%          |
| introductory |     133 | 25.56%   | 43.28%           | 7.52%          |

## 5. Разбивка по типу ввода (`mode`)

| Mode         |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| fn           |     152 | 23.68%   | 40.01%           | 6.58%          |
| starter_only |       5 | 40.00%   | 40.00%           | 0.00%          |
| stdin        |      43 | 23.26%   | 26.80%           | 0.00%          |

## 6. Причины завершения / ошибок (`failure_reasons`)

| Статус               |   Количество | Доля   |
|----------------------|--------------|--------|
| no_code              |            1 | 0.50%  |
| passed               |           48 | 24.00% |
| placeholder_rejected |            9 | 4.50%  |
| runtime_error        |           38 | 19.00% |
| syntax_error         |            1 | 0.50%  |
| timeout              |            4 | 2.00%  |
| wrong_answer         |           99 | 49.50% |

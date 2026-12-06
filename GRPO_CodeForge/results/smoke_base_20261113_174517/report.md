# Benchmark Report: `smoke_base`

## 1. Конфигурация запуска

- **Дата:** 2026-11-13 17:48:40
- **Базовая модель:** `models\base\Qwen2.5-Coder-1.5B-Instruct`
- **Адаптер (LoRA):** `Нет (Zero-Shot Base)`
- **Датасет:** `D:\BSU\course_Work_2\dataset\test_dataset\test_tasks.jsonl` (5 задач × 1 попыток)
- **Профиль промпта:** `grpo_v4` | **Режим `<think>`:** `normal`
- **Параметры генерации:** `temperature=0.0`, `top_p=0.95`, `max_new_tokens=1024`
- **Общее время прогона:** 196.02 сек

## 2. Основные метрики

| Метрика                          | Значение   |
|----------------------------------|------------|
| pass@1                           | 40.00%     |
| Mean Test Pass Rate              | 67.98%     |
| Syntax Valid Rate (AST)          | 100.00%    |
| Code Extracted Rate              | 100.00%    |
| Structure OK (<think>/<answer>)  | 0.00%      |
| Markdown Code Block OK           | 0.00%      |
| Clean End OK                     | 0.00%      |
| Truncation Rate (hit max_tokens) | 0.00%      |

## 3. Качество кода (Radon) и эффективность генерации

| Показатель                                       |   Значение |
|--------------------------------------------------|------------|
| Avg Cyclomatic Complexity (все валидные)         |      5.6   |
| Avg Maintainability Index (все валидные, 0..100) |     89.59  |
| Avg SLOC (все валидные)                          |     15     |
| Avg Cyclomatic Complexity (только решённые)      |      4     |
| Avg Maintainability Index (только решённые)      |     89.88  |
| Avg SLOC (только решённые)                       |     10.5   |
| Средняя длина генерации (токены)                 |    393.2   |
| Средняя длина <think> (символы)                  |      0     |
| Среднее время генерации (сек/ответ)              |     38.97  |
| Среднее время тестов в Docker (сек/ответ)        |      0.216 |

## 4. Разбивка по сложности (`difficulty`)

| Difficulty   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------------|---------|----------|------------------|----------------|
| introductory |       5 | 40.00%   | 67.98%           | 0.00%          |

## 5. Разбивка по типу ввода (`mode`)

| Mode   |   Задач | pass@1   | Test Pass Rate   | Structure OK   |
|--------|---------|----------|------------------|----------------|
| fn     |       5 | 40.00%   | 67.98%           | 0.00%          |

## 6. Причины завершения / ошибок (`failure_reasons`)

| Статус       |   Количество | Доля   |
|--------------|--------------|--------|
| passed       |            2 | 40.00% |
| wrong_answer |            3 | 60.00% |

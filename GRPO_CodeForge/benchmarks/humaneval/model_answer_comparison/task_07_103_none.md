# Задача 7/15: HumanEval/103

- функция: **`rounded_avg`**
- категория: **Обе не решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ❌ НЕ решено |
| Причина (если провал) | тест check() провален: AssertionError | тест check() провален: AssertionError |
| Токенов | 43 | 132 |

**Вывод:** Ни одна модель не справилась: база — тест check() провален: AssertionError, дообученная — тест check() провален: AssertionError.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def rounded_avg(n, m):
    """You are given two positive integers n and m, and your task is to compute the
    average of the integers from n through m (including n and m). 
    Round the answer to the nearest integer and convert that to binary.
    If n is greater than m, return -1.
    Example:
    rounded_avg(1, 5) => "0b11"
    rounded_avg(7, 5) => -1
    rounded_avg(10, 20) => "0b1111"
    rounded_avg(20, 33) => "0b11010"
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 43 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 5.875 с, проверка 0.283 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def rounded_avg(n, m):
    if n > m:
        return -1
    avg = round((n + m) / 2)
    return bin(avg)[2:]
````

<details><summary>Полный сырой ответ модели (43 токенов)</summary>

````
```python
def rounded_avg(n, m):
    if n > m:
        return -1
    avg = round((n + m) / 2)
    return bin(avg)[2:]
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 132 · извлечение: answer_tag_markdown · think: 303 симв. · truncated: False
- Время: генерация 24.88 с, проверка 0.312 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def rounded_avg(n, m):
    if n > m:
        return -1
    avg = round((n + m) / 2)
    return bin(avg)[2:]
````

<details><summary>Полный сырой ответ модели (132 токенов)</summary>

````
<think>
To solve this problem, we need to follow these steps:
1. Check if `n` is greater than `m`. If true, return -1.
2. Calculate the average of the integers from `n` to `m`.
3. Round the average to the nearest integer.
4. Convert the rounded integer to its binary representation.
5. Return the binary string.
</think>
<answer>
```python
def rounded_avg(n, m):
    if n > m:
        return -1
    avg = round((n + m) / 2)
    return bin(avg)[2:]
```
</answer>
````

</details>

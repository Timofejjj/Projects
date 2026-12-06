# Задача 4/15: HumanEval/100

- функция: **`make_a_pile`**
- категория: **База решила -> дообученная НЕ решила**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ❌ НЕ решено |
| Причина (если провал) | — | код упал при выполнении:  |
| Токенов | 27 | 170 |

**Вывод:** Откат после дообучения: база дала верное решение, дообученная модель — код упал при выполнении: .

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def make_a_pile(n):
    """
    Given a positive integer n, you have to make a pile of n levels of stones.
    The first level has n stones.
    The number of stones in the next level is:
        - the next odd number if n is odd.
        - the next even number if n is even.
    Return the number of stones in each level in a list, where element at index
    i represents the number of stones in the level (i+1).

    Examples:
    >>> make_a_pile(3)
    [3, 5, 7]
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 27 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 4.305 с, проверка 0.284 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def make_a_pile(n):
    return [n + 2 * i for i in range(n)]
````

<details><summary>Полный сырой ответ модели (27 токенов)</summary>

````
```python
def make_a_pile(n):
    return [n + 2 * i for i in range(n)]
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — код упал при выполнении: 
- Токенов: 170 · извлечение: answer_tag_markdown · think: 377 симв. · truncated: False
- Время: генерация 29.35 с, проверка 8.182 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def make_a_pile(n):
    result = []
    current_stones = n
    while current_stones > 0:
        result.append(current_stones)
        if current_stones % 2 == 0:
            current_stones += 1
        else:
            current_stones += 2
    return result
````

<details><summary>Полный сырой ответ модели (170 токенов)</summary>

````
<think>
To solve this problem, we need to create a list where each element represents the number of stones in each level of the pile. We start with the given number of stones and then generate the next level based on whether the current number of stones is odd or even. If it's odd, the next level will be the next odd number; if it's even, the next level will be the next even number.
</think>
<answer>
```python
def make_a_pile(n):
    result = []
    current_stones = n
    while current_stones > 0:
        result.append(current_stones)
        if current_stones % 2 == 0:
            current_stones += 1
        else:
            current_stones += 2
    return result
```
</answer>
````

</details>

# Задача 6/15: HumanEval/102

- функция: **`choose_num`**
- категория: **База НЕ решила -> дообученная РЕШИЛА**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ✅ РЕШЕНО |
| Причина (если провал) | тест check() провален: AssertionError | — |
| Токенов | 43 | 132 |

**Вывод:** Прямой эффект дообучения: база не справилась (тест check() провален: AssertionError), дообученная модель — все тесты пройдены.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.

    For example:
    choose_num(12, 15) = 14
    choose_num(13, 12) = -1
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 43 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 5.549 с, проверка 0.289 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def choose_num(x, y):
    if x % 2 != 0:
        x += 1
    if x > y:
        return -1
    return x
````

<details><summary>Полный сырой ответ модели (43 токенов)</summary>

````
```python
def choose_num(x, y):
    if x % 2 != 0:
        x += 1
    if x > y:
        return -1
    return x
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 132 · извлечение: answer_tag_markdown · think: 241 симв. · truncated: False
- Время: генерация 23.18 с, проверка 0.294 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def choose_num(x, y):
    if x % 2 != 0:
        x += 1
    for i in range(y, x-1, -1):
        if i % 2 == 0:
            return i
    return -1
````

<details><summary>Полный сырой ответ модели (132 токенов)</summary>

````
<think>
To solve this problem, we need to iterate through the range from `x` to `y` (inclusive) and check for the largest even number. We can do this by starting from `y` and decrementing until we find an even number or reach the start of the range.
</think>
<answer>
```python
def choose_num(x, y):
    if x % 2 != 0:
        x += 1
    for i in range(y, x-1, -1):
        if i % 2 == 0:
            return i
    return -1
```
</answer>
````

</details>

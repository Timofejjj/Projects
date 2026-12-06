# Задача 8/15: HumanEval/104

- функция: **`unique_digits`**
- категория: **База НЕ решила -> дообученная РЕШИЛА**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ✅ РЕШЕНО |
| Причина (если провал) | тест check() провален: AssertionError | — |
| Токенов | 60 | 146 |

**Вывод:** Прямой эффект дообучения: база не справилась (тест check() провален: AssertionError), дообученная модель — все тесты пройдены.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def unique_digits(x):
    """Given a list of positive integers x. return a sorted list of all 
    elements that hasn't any even digit.

    Note: Returned list should be sorted in increasing order.
    
    For example:
    >>> unique_digits([15, 33, 1422, 1])
    [1, 15, 33]
    >>> unique_digits([152, 323, 1422, 10])
    []
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 60 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 7.233 с, проверка 0.279 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def unique_digits(x):
    def has_even_digit(n):
        while n > 0:
            if n % 2 == 0:
                return True
            n //= 10
        return False

    return sorted(set(filter(has_even_digit, x)))
````

<details><summary>Полный сырой ответ модели (60 токенов)</summary>

````
```python
def unique_digits(x):
    def has_even_digit(n):
        while n > 0:
            if n % 2 == 0:
                return True
            n //= 10
        return False

    return sorted(set(filter(has_even_digit, x)))
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 146 · извлечение: answer_tag_markdown · think: 243 симв. · truncated: False
- Время: генерация 25.51 с, проверка 0.275 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def unique_digits(x):
    def has_even_digit(n):
        while n > 0:
            digit = n % 10
            if digit % 2 == 0:
                return True
            n //= 10
        return False

    result = [num for num in x if not has_even_digit(num)]
    result.sort()
    return result
````

<details><summary>Полный сырой ответ модели (146 токенов)</summary>

````
<think>
To solve this problem, we need to iterate through each number in the input list, check if it contains any even digits, and then collect those numbers that do not have any even digits into a new list. We will sort this list before returning it.
</think>
<answer>
```python
def unique_digits(x):
    def has_even_digit(n):
        while n > 0:
            digit = n % 10
            if digit % 2 == 0:
                return True
            n //= 10
        return False

    result = [num for num in x if not has_even_digit(num)]
    result.sort()
    return result
```
</answer>
````

</details>

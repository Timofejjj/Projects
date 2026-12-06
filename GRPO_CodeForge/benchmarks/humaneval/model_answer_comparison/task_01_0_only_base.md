# Задача 1/15: HumanEval/0

- функция: **`has_close_elements`**
- категория: **База решила -> дообученная НЕ решила**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ❌ НЕ решено |
| Причина (если провал) | — | тест check() провален: AssertionError |
| Токенов | 68 | 110 |

**Вывод:** Откат после дообучения: база дала верное решение, дообученная модель — тест check() провален: AssertionError.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 68 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 8.882 с, проверка 0.343 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
from typing import List

def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
````

<details><summary>Полный сырой ответ модели (68 токенов)</summary>

````
```python
from typing import List

def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 110 · извлечение: answer_tag_markdown · think: 201 симв. · truncated: False
- Время: генерация 20.36 с, проверка 0.382 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers) - 1):
        if abs(numbers[i] - numbers[i + 1]) < threshold:
            return True
    return False
````

<details><summary>Полный сырой ответ модели (110 токенов)</summary>

````
<think>
To solve this problem, we need to iterate through the list of numbers and check if any two consecutive numbers have a difference less than the given threshold. We can use a simple loop to achieve this.
</think>
<answer>
```python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers) - 1):
        if abs(numbers[i] - numbers[i + 1]) < threshold:
            return True
    return False
```
</answer>
````

</details>

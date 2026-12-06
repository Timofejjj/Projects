# Задача 11/15: HumanEval/11

- функция: **`string_xor`**
- категория: **Обе модели решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ✅ РЕШЕНО |
| Причина (если провал) | — | — |
| Токенов | 46 | 143 |

**Вывод:** Обе модели дали верное решение (оба check() прошли).

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
from typing import List


def string_xor(a: str, b: str) -> str:
    """ Input are two strings a and b consisting only of 1s and 0s.
    Perform binary XOR on these inputs and return result also as a string.
    >>> string_xor('010', '110')
    '100'
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 46 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 5.848 с, проверка 0.294 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
from typing import List

def string_xor(a: str, b: str) -> str:
    return ''.join(str(int(x) ^ int(y)) for x, y in zip(a, b))
````

<details><summary>Полный сырой ответ модели (46 токенов)</summary>

````
```python
from typing import List

def string_xor(a: str, b: str) -> str:
    return ''.join(str(int(x) ^ int(y)) for x, y in zip(a, b))
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 143 · извлечение: answer_tag_markdown · think: 354 симв. · truncated: False
- Время: генерация 27.033 с, проверка 0.297 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def string_xor(a: str, b: str) -> str:
    result = ""
    for i in range(len(a)):
        if a[i] == b[i]:
            result += "0"
        else:
            result += "1"
    return result
````

<details><summary>Полный сырой ответ модели (143 токенов)</summary>

````
<think>
The XOR operation between two binary strings is performed by comparing each bit of the first string with the corresponding bit of the second string. If the bits are different, the result is 1; if they are the same, the result is 0. This can be achieved by iterating through both strings simultaneously and applying the XOR operation to each pair of bits.
</think>
<answer>
```python
def string_xor(a: str, b: str) -> str:
    result = ""
    for i in range(len(a)):
        if a[i] == b[i]:
            result += "0"
        else:
            result += "1"
    return result
```
</answer>
````

</details>

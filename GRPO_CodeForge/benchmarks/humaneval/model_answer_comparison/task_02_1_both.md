# Задача 2/15: HumanEval/1

- функция: **`separate_paren_groups`**
- категория: **Обе модели решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ✅ РЕШЕНО |
| Причина (если провал) | — | — |
| Токенов | 108 | 176 |

**Вывод:** Обе модели дали верное решение (оба check() прошли).

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
from typing import List


def separate_paren_groups(paren_string: str) -> List[str]:
    """ Input to this function is a string containing multiple groups of nested parentheses. Your goal is to
    separate those group into separate strings and return the list of those.
    Separate groups are balanced (each open brace is properly closed) and not nested within each other
    Ignore any spaces in the input string.
    >>> separate_paren_groups('( ) (( )) (( )( ))')
    ['()', '(())', '(()())']
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 108 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 11.708 с, проверка 0.312 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
from typing import List

def separate_paren_groups(paren_string: str) -> List[str]:
    result = []
    current_group = ''
    depth = 0

    for char in paren_string.replace(' ', ''):
        if char == '(':
            depth += 1
            current_group += char
        elif char == ')':
            depth -= 1
            current_group += char
            if depth == 0:
                result.append(current_group)
                current_group = ''

    return result
````

<details><summary>Полный сырой ответ модели (108 токенов)</summary>

````
```python
from typing import List

def separate_paren_groups(paren_string: str) -> List[str]:
    result = []
    current_group = ''
    depth = 0

    for char in paren_string.replace(' ', ''):
        if char == '(':
            depth += 1
            current_group += char
        elif char == ')':
            depth -= 1
            current_group += char
            if depth == 0:
                result.append(current_group)
                current_group = ''

    return result
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 176 · извлечение: answer_tag_markdown · think: 276 симв. · truncated: False
- Время: генерация 30.225 с, проверка 0.295 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def separate_paren_groups(paren_string: str) -> List[str]:
    paren_string = paren_string.replace(" ", "")  # Remove spaces
    result = []
    depth = 0
    current_group = ""
    
    for char in paren_string:
        if char == "(":
            depth += 1
            current_group += char
        elif char == ")":
            depth -= 1
            current_group += char
            if depth == 0:
                result.append(current_group)
                current_group = ""
    
    return result
````

<details><summary>Полный сырой ответ модели (176 токенов)</summary>

````
<think>
The problem requires separating groups of nested parentheses from a given string, ignoring spaces. We can achieve this by iterating through the string, tracking the depth of nesting, and collecting groups when we encounter a closing parenthesis that matches the current depth.
</think>
<answer>
```python
def separate_paren_groups(paren_string: str) -> List[str]:
    paren_string = paren_string.replace(" ", "")  # Remove spaces
    result = []
    depth = 0
    current_group = ""
    
    for char in paren_string:
        if char == "(":
            depth += 1
            current_group += char
        elif char == ")":
            depth -= 1
            current_group += char
            if depth == 0:
                result.append(current_group)
                current_group = ""
    
    return result
```
</answer>
````

</details>

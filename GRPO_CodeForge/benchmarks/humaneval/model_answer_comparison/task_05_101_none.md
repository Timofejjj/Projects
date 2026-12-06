# Задача 5/15: HumanEval/101

- функция: **`words_string`**
- категория: **Обе не решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ❌ НЕ решено |
| Причина (если провал) | тест check() провален: AssertionError | тест check() провален: AssertionError |
| Токенов | 24 | 164 |

**Вывод:** Ни одна модель не справилась: база — тест check() провален: AssertionError, дообученная — тест check() провален: AssertionError.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def words_string(s):
    """
    You will be given a string of words separated by commas or spaces. Your task is
    to split the string into words and return an array of the words.
    
    For example:
    words_string("Hi, my name is John") == ["Hi", "my", "name", "is", "John"]
    words_string("One, two, three, four, five, six") == ["One", "two", "three", "four", "five", "six"]
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 24 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 3.973 с, проверка 0.273 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def words_string(s):
    return s.split(', ') if ',' in s else s.split()
````

<details><summary>Полный сырой ответ модели (24 токенов)</summary>

````
```python
def words_string(s):
    return s.split(', ') if ',' in s else s.split()
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 164 · извлечение: answer_tag_markdown · think: 157 симв. · truncated: False
- Время: генерация 29.01 с, проверка 0.302 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def words_string(s):
    """
    You will be given a string of words separated by commas or spaces. Your task is
    to split the string into words and return an array of the words.
    
    For example:
    words_string("Hi, my name is John") == ["Hi", "my", "name", "is", "John"]
    words_string("One, two, three, four, five, six") == ["One", "two", "three", "four", "five", "six"]
    """
    return s.split()
````

<details><summary>Полный сырой ответ модели (164 токенов)</summary>

````
<think>
The task requires splitting a string of words separated by commas or spaces into individual words. We can use the `split()` method in Python to achieve this.
</think>
<answer>
```python
def words_string(s):
    """
    You will be given a string of words separated by commas or spaces. Your task is
    to split the string into words and return an array of the words.
    
    For example:
    words_string("Hi, my name is John") == ["Hi", "my", "name", "is", "John"]
    words_string("One, two, three, four, five, six") == ["One", "two", "three", "four", "five", "six"]
    """
    return s.split()
```
</answer>
````

</details>

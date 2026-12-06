# Задача 13/15: HumanEval/117

- функция: **`select_words`**
- категория: **База НЕ решила -> дообученная РЕШИЛА**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ✅ РЕШЕНО |
| Причина (если провал) | тест check() провален: AssertionError: First test error: ['Mary', 'lamb'] | — |
| Токенов | 46 | 181 |

**Вывод:** Прямой эффект дообучения: база не справилась (тест check() провален: AssertionError: First test error: ['Mary', 'lamb']), дообученная модель — все тесты пройдены.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def select_words(s, n):
    """Given a string s and a natural number n, you have been tasked to implement 
    a function that returns a list of all words from string s that contain exactly 
    n consonants, in order these words appear in the string s.
    If the string s is empty then the function should return an empty list.
    Note: you may assume the input string contains only letters and spaces.
    Examples:
    select_words("Mary had a little lamb", 4) ==> ["little"]
    select_words("Mary had a little lamb", 3) ==> ["Mary", "lamb"]
    select_words("simple white space", 2) ==> []
    select_words("Hello world", 4) ==> ["world"]
    select_words("Uncle sam", 3) ==> ["Uncle"]
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError: First test error: ['Mary', 'lamb']
- Токенов: 46 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 6.168 с, проверка 0.309 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def select_words(s, n):
    import re
    words = re.findall(r'\b\w+\b', s)
    return [word for word in words if len(word) == n]
````

<details><summary>Полный сырой ответ модели (46 токенов)</summary>

````
```python
def select_words(s, n):
    import re
    words = re.findall(r'\b\w+\b', s)
    return [word for word in words if len(word) == n]
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 181 · извлечение: answer_tag_markdown · think: 333 симв. · truncated: False
- Время: генерация 32.471 с, проверка 0.28 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def is_consonant(char):
    vowels = 'aeiouAEIOU'
    return char.isalpha() and char not in vowels

def select_words(s, n):
    words = s.split()
    selected_words = []
    for word in words:
        consonant_count = sum(is_consonant(c) for c in word)
        if consonant_count == n:
            selected_words.append(word)
    return selected_words
````

<details><summary>Полный сырой ответ модели (181 токенов)</summary>

````
<think>
To solve this problem, we need to iterate through each word in the given string `s` and count the number of consonants it contains. We will then check if this count matches the given natural number `n`. If it does, we will include the word in our result list. We will use a helper function to determine if a character is a consonant.
</think>
<answer>
```python
def is_consonant(char):
    vowels = 'aeiouAEIOU'
    return char.isalpha() and char not in vowels

def select_words(s, n):
    words = s.split()
    selected_words = []
    for word in words:
        consonant_count = sum(is_consonant(c) for c in word)
        if consonant_count == n:
            selected_words.append(word)
    return selected_words
```
</answer>
````

</details>

# Задача 14/15: HumanEval/118

- функция: **`get_closest_vowel`**
- категория: **База НЕ решила -> дообученная РЕШИЛА**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ✅ РЕШЕНО |
| Причина (если провал) | тест check() провален: AssertionError | — |
| Токенов | 67 | 173 |

**Вывод:** Прямой эффект дообучения: база не справилась (тест check() провален: AssertionError), дообученная модель — все тесты пройдены.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def get_closest_vowel(word):
    """You are given a word. Your task is to find the closest vowel that stands between 
    two consonants from the right side of the word (case sensitive).
    
    Vowels in the beginning and ending doesn't count. Return empty string if you didn't
    find any vowel met the above condition. 

    You may assume that the given string contains English letter only.

    Example:
    get_closest_vowel("yogurt") ==> "u"
    get_closest_vowel("FULL") ==> "U"
    get_closest_vowel("quick") ==> ""
    get_closest_vowel("ab") ==> ""
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 67 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 8.161 с, проверка 0.284 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def get_closest_vowel(word):
    vowels = 'aeiouAEIOU'
    for i in range(len(word) - 2, -1, -1):
        if word[i] not in vowels and word[i + 1] in vowels:
            return word[i]
    return ''
````

<details><summary>Полный сырой ответ модели (67 токенов)</summary>

````
```python
def get_closest_vowel(word):
    vowels = 'aeiouAEIOU'
    for i in range(len(word) - 2, -1, -1):
        if word[i] not in vowels and word[i + 1] in vowels:
            return word[i]
    return ''
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 173 · извлечение: answer_tag_markdown · think: 403 симв. · truncated: False
- Время: генерация 29.998 с, проверка 0.272 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def get_closest_vowel(word):
    vowels = 'aeiouAEIOU'
    for i in range(len(word) - 2, 0, -1):
        if word[i] in vowels and word[i-1] not in vowels and word[i+1] not in vowels:
            return word[i]
    return ''
````

<details><summary>Полный сырой ответ модели (173 токенов)</summary>

````
<think>
The goal is to find the closest vowel that stands between two consonants from the right side of the word. We need to consider vowels at the beginning and end of the word, so we exclude them. We iterate through the word from the second last character to the first character, checking for vowels that are between two consonants. If we find such a vowel, we return it; otherwise, we return an empty string.
</think>
<answer>
```python
def get_closest_vowel(word):
    vowels = 'aeiouAEIOU'
    for i in range(len(word) - 2, 0, -1):
        if word[i] in vowels and word[i-1] not in vowels and word[i+1] not in vowels:
            return word[i]
    return ''
```
</answer>
````

</details>

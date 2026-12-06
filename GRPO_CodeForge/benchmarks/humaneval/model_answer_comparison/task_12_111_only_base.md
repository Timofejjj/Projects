# Задача 12/15: HumanEval/111

- функция: **`histogram`**
- категория: **База решила -> дообученная НЕ решила**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ❌ НЕ решено |
| Причина (если провал) | — | тест check() провален: AssertionError: This prints if this assert fails 1 (good for debugging!) |
| Токенов | 55 | 181 |

**Вывод:** Откат после дообучения: база дала верное решение, дообученная модель — тест check() провален: AssertionError: This prints if this assert fails 1 (good for debugging!).

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def histogram(test):
    """Given a string representing a space separated lowercase letters, return a dictionary
    of the letter with the most repetition and containing the corresponding count.
    If several letters have the same occurrence, return all of them.
    
    Example:
    histogram('a b c') == {'a': 1, 'b': 1, 'c': 1}
    histogram('a b b a') == {'a': 2, 'b': 2}
    histogram('a b c a b') == {'a': 2, 'b': 2}
    histogram('b b b b a') == {'b': 4}
    histogram('') == {}

    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 55 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 6.988 с, проверка 0.305 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def histogram(test):
    from collections import Counter
    counts = Counter(test.split())
    max_count = max(counts.values(), default=0)
    return {letter: count for letter, count in counts.items() if count == max_count}
````

<details><summary>Полный сырой ответ модели (55 токенов)</summary>

````
```python
def histogram(test):
    from collections import Counter
    counts = Counter(test.split())
    max_count = max(counts.values(), default=0)
    return {letter: count for letter, count in counts.items() if count == max_count}
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError: This prints if this assert fails 1 (good for debugging!)
- Токенов: 181 · извлечение: answer_tag_markdown · think: 304 симв. · truncated: False
- Время: генерация 31.654 с, проверка 0.279 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def histogram(test):
    if test == '':
        return {}
    
    char_count = {}
    max_count = 0
    
    for char in test:
        if char in char_count:
            char_count[char] += 1
        else:
            char_count[char] = 1
        
        if char_count[char] > max_count:
            max_count = char_count[char]
    
    result = {char: count for char, count in char_count.items() if count == max_count}
    return result
````

<details><summary>Полный сырой ответ модели (181 токенов)</summary>

````
<think>
To solve this problem, we need to iterate through each character in the input string, count its occurrences, and keep track of the maximum occurrence. We can use a dictionary to store the counts for each character. If two characters have the same maximum occurrence, we should include both in the result.
</think>
<answer>
```python
def histogram(test):
    if test == '':
        return {}
    
    char_count = {}
    max_count = 0
    
    for char in test:
        if char in char_count:
            char_count[char] += 1
        else:
            char_count[char] = 1
        
        if char_count[char] > max_count:
            max_count = char_count[char]
    
    result = {char: count for char, count in char_count.items() if count == max_count}
    return result
```
</answer>
````

</details>

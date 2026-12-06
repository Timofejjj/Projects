# Задача 3/15: HumanEval/10

- функция: **`make_palindrome`**
- категория: **Обе не решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ❌ НЕ решено | ❌ НЕ решено |
| Причина (если провал) | тест check() провален: AssertionError | тест check() провален: AssertionError |
| Токенов | 58 | 329 |

**Вывод:** Ни одна модель не справилась: база — тест check() провален: AssertionError, дообученная — тест check() провален: AssertionError.

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def is_palindrome(string: str) -> bool:
    """ Test if given string is a palindrome """
    return string == string[::-1]


def make_palindrome(string: str) -> str:
    """ Find the shortest palindrome that begins with a supplied string.
    Algorithm idea is simple:
    - Find the longest postfix of supplied string that is a palindrome.
    - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
    >>> make_palindrome('')
    ''
    >>> make_palindrome('cat')
    'catac'
    >>> make_palindrome('cata')
    'catac'
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 58 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 7.388 с, проверка 0.488 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def make_palindrome(string: str) -> str:
    for i in range(len(string), 0, -1):
        if string[:i] == string[:i][::-1]:
            return string + string[i-1::-1]
    return ""
````

<details><summary>Полный сырой ответ модели (58 токенов)</summary>

````
```python
def make_palindrome(string: str) -> str:
    for i in range(len(string), 0, -1):
        if string[:i] == string[:i][::-1]:
            return string + string[i-1::-1]
    return ""
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ❌ **НЕ решено** — тест check() провален: AssertionError
- Токенов: 329 · извлечение: answer_tag_markdown · think: 416 симв. · truncated: False
- Время: генерация 56.331 с, проверка 0.304 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def is_palindrome(string: str) -> bool:
    """ Test if given string is a palindrome """
    return string == string[::-1]

def make_palindrome(string: str) -> str:
    """ Find the shortest palindrome that begins with a supplied string.
    Algorithm idea is simple:
    - Find the longest postfix of supplied string that is a palindrome.
    - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
    >>> make_palindrome('')
    ''
    >>> make_palindrome('cat')
    'catac'
    >>> make_palindrome('cata')
    'catac'
    """
    for i in range(len(string), 0, -1):
        if is_palindrome(string[:i]):
            return string + string[i-1::-1]
    return string

# Example usage
print(make_palindrome(""))  # Output: ""
print(make_palindrome("cat"))  # Output: "catac"
print(make_palindrome("cata"))  # Output: "catac"
````

<details><summary>Полный сырой ответ модели (329 токенов)</summary>

````
<think>
To solve this problem, we need to create two functions: `is_palindrome` to check if a given string is a palindrome and `make_palindrome` to find the shortest palindrome that starts with a given string. The `make_palindrome` function will use the `is_palindrome` function to find the longest palindromic suffix and then append the reverse of the prefix that comes before this suffix to the end of the original string.
</think>
<answer>
```python
def is_palindrome(string: str) -> bool:
    """ Test if given string is a palindrome """
    return string == string[::-1]

def make_palindrome(string: str) -> str:
    """ Find the shortest palindrome that begins with a supplied string.
    Algorithm idea is simple:
    - Find the longest postfix of supplied string that is a palindrome.
    - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
    >>> make_palindrome('')
    ''
    >>> make_palindrome('cat')
    'catac'
    >>> make_palindrome('cata')
    'catac'
    """
    for i in range(len(string), 0, -1):
        if is_palindrome(string[:i]):
            return string + string[i-1::-1]
    return string

# Example usage
print(make_palindrome(""))  # Output: ""
print(make_palindrome("cat"))  # Output: "catac"
print(make_palindrome("cata"))  # Output: "catac"
```
</answer>
````

</details>

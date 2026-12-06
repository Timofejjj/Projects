# Задача 9/15: HumanEval/105

- функция: **`by_length`**
- категория: **Обе модели решили**

## Вердикт

| | База (plain) | Дообученная (think) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ✅ РЕШЕНО |
| Причина (если провал) | — | — |
| Токенов | 145 | 284 |

**Вывод:** Обе модели дали верное решение (оба check() прошли).

---

## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)
````python
def by_length(arr):
    """
    Given an array of integers, sort the integers that are between 1 and 9 inclusive,
    reverse the resulting array, and then replace each digit by its corresponding name from
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".

    For example:
      arr = [2, 1, 1, 4, 5, 8, 2, 3]   
            -> sort arr -> [1, 1, 2, 2, 3, 4, 5, 8] 
            -> reverse arr -> [8, 5, 4, 3, 2, 2, 1, 1]
      return ["Eight", "Five", "Four", "Three", "Two", "Two", "One", "One"]
    
      If the array is empty, return an empty array:
      arr = []
      return []
    
      If the array has any strange number ignore it:
      arr = [1, -1 , 55] 
            -> sort arr -> [-1, 1, 55]
            -> reverse arr -> [55, 1, -1]
      return = ['One']
    """
````

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 145 · извлечение: markdown_block_first · think: 0 симв. · truncated: False
- Время: генерация 16.636 с, проверка 0.319 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def by_length(arr):
    def num_to_word(n):
        return {
            1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five',
            6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'
        }.get(n, '')

    # Filter and sort the array
    filtered_sorted_arr = sorted([num for num in arr if 1 <= num <= 9], reverse=True)
    
    # Convert numbers to words
    word_arr = [num_to_word(num) for num in filtered_sorted_arr]
    
    return word_arr
````

<details><summary>Полный сырой ответ модели (145 токенов)</summary>

````
```python
def by_length(arr):
    def num_to_word(n):
        return {
            1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five',
            6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'
        }.get(n, '')

    # Filter and sort the array
    filtered_sorted_arr = sorted([num for num in arr if 1 <= num <= 9], reverse=True)
    
    # Convert numbers to words
    word_arr = [num_to_word(num) for num in filtered_sorted_arr]
    
    return word_arr
```
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)

- **Итог:** ✅ **РЕШЕНО** — все тесты check() пройдены
- Токенов: 284 · извлечение: answer_tag_markdown · think: 327 симв. · truncated: False
- Время: генерация 48.84 с, проверка 0.276 с

**Извлечённый код (то, что реально проверил sandbox):**

````python
def by_length(arr):
    if not arr:
        return []

    # Step 1: Filter out numbers outside the range 1-9
    filtered_arr = [num for num in arr if 1 <= num <= 9]

    # Step 2: Sort the remaining numbers in ascending order
    sorted_arr = sorted(filtered_arr)

    # Step 3: Reverse the sorted list
    reversed_arr = sorted_arr[::-1]

    # Step 4: Replace each number with its corresponding name
    name_map = {
        1: 'One',
        2: 'Two',
        3: 'Three',
        4: 'Four',
        5: 'Five',
        6: 'Six',
        7: 'Seven',
        8: 'Eight',
        9: 'Nine'
    }
    result = [name_map[num] for num in reversed_arr]

    return result
````

<details><summary>Полный сырой ответ модели (284 токенов)</summary>

````
<think>
To solve this problem, we need to follow these steps:
1. Filter out numbers outside the range 1-9.
2. Sort the remaining numbers in ascending order.
3. Reverse the sorted list.
4. Replace each number with its corresponding name from the given list.
5. Handle cases where the input array contains non-numeric values or is empty.
</think>
<answer>
```python
def by_length(arr):
    if not arr:
        return []

    # Step 1: Filter out numbers outside the range 1-9
    filtered_arr = [num for num in arr if 1 <= num <= 9]

    # Step 2: Sort the remaining numbers in ascending order
    sorted_arr = sorted(filtered_arr)

    # Step 3: Reverse the sorted list
    reversed_arr = sorted_arr[::-1]

    # Step 4: Replace each number with its corresponding name
    name_map = {
        1: 'One',
        2: 'Two',
        3: 'Three',
        4: 'Four',
        5: 'Five',
        6: 'Six',
        7: 'Seven',
        8: 'Eight',
        9: 'Nine'
    }
    result = [name_map[num] for num in reversed_arr]

    return result
```
</answer>
````

</details>

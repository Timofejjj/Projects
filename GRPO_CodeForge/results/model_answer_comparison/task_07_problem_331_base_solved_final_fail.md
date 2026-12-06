# Задача 7/15: problem_id=331

- сложность: **interview**, режим: **fn**
- категория: **База решила → дообученная НЕ решила (откат)**

## Вердикт

| | База (zero-shot) | Дообученная (v4.2-1) |
|---|---|---|
| Итог | ✅ РЕШЕНО | ❌ НЕ решено |
| Тесты | 1/1 | 0/1 |
| Причина (если провал) | — | код упал при выполнении: IndexError: li |
| Токенов | 457 | 292 |
| Формат (structure_ok) | False | True |

**Вывод:** Откат после дообучения: база дала верное решение, дообученная модель — код упал при выполнении: IndexError: li.

---

## Условие задачи (одинаковое для обеих моделей)

Validate if a given string is numeric.

Some examples:
"0" => true
" 0.1 " => true
"abc" => false
"1 a" => false
"2e10" => true

Note: It is intended for the problem statement to be ambiguous. You should gather all requirements up front before implementing one.

Update (2015-02-10):
The signature of the C++ function had been updated. If you still see your function signature accepts a const char * argument, please click the reload button to reset your code definition.

Starter code:
class Solution:
    def isNumber(self, s: str) -> bool:

> Полный промпт (с ANSWER_FORMAT) — в конце файла, свёрнут.

## Ответы моделей

### БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, zero-shot)

- **Итог:** ✅ **РЕШЕНО** — все тесты пройдены (1/1)
- Тесты: 1/1 · токенов: 457 · think: 0 симв. · формат: structure_ok=False, code_ok=False, truncated=False
- Время: генерация 43.1 с, проверка 0.02 с · извлечение: markdown_fallback

**Извлечённый код (то, что реально проверил sandbox):**

```python
import re

class Solution:
    def isNumber(self, s: str) -> bool:
        # Trim the input string
        s = s.strip()
        
        # Check if the string is empty
        if not s:
            return False
        
        # Define the regex pattern for a numeric string
        pattern = r'^\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*$'
        
        # Match the pattern against the string
        if re.match(pattern, s):
            return True
        else:
            return False
```

<details><summary>Полный сырой ответ модели (457 токенов)</summary>

````
<think>
To validate if a given string is numeric, we need to check if the string contains only digits, optionally followed by a decimal point and more digits, or followed by 'e' or 'E' with an optional sign and more digits. We also need to handle leading and trailing spaces.

Here's a step-by-step approach:
1. Trim the input string to remove leading and trailing spaces.
2. Check if the trimmed string is empty.
3. Use regular expressions to match the pattern of a numeric string.
4. Return True if the string matches the pattern, otherwise False.

Here's the implementation:

```python
import re

class Solution:
    def isNumber(self, s: str) -> bool:
        # Trim the input string
        s = s.strip()
        
        # Check if the string is empty
        if not s:
            return False
        
        # Define the regex pattern for a numeric string
        pattern = r'^\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*$'
        
        # Match the pattern against the string
        if re.match(pattern, s):
            return True
        else:
            return False
```

This solution works as follows:
1. The `strip()` method removes any leading or trailing whitespace from the input string.
2. The `re.match()` function checks if the trimmed string matches the specified pattern.
   - `\s*`: Matches zero or more whitespace characters at the beginning.
   - `[+-]?`: Matches an optional '+' or '-' sign.
   - `(\d+(\.\d*)?|\.\d+)`: Matches either a sequence of digits followed by an optional decimal point and more digits, or just a single digit with a decimal point.
   - `(?:[eE][+-]?\d+)?`: Matches an optional 'e' or 'E', followed by an optional sign and more digits.
   - `\s*`: Matches zero or more whitespace characters at the end.
3. If the string matches the pattern, the function returns True; otherwise, it returns False.

This approach ensures that the function correctly identifies numeric strings according to the given criteria.
````

</details>

---

### ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, GRPO)

- **Итог:** ❌ **НЕ решено** — код упал при выполнении: IndexError: li
- Тесты: 0/1 · токенов: 292 · think: 215 симв. · формат: structure_ok=True, code_ok=True, truncated=False
- Время: генерация 50.2 с, проверка 0.03 с · извлечение: answer_tag_markdown

**Извлечённый код (то, что реально проверил sandbox):**

```python
class Solution:
    def isNumber(self, s: str) -> bool:
        # Remove leading and trailing spaces
        s = s.strip()
        
        # Check if the string is empty after stripping
        if not s:
            return False
        
        # Split the string into three parts: integer part, decimal part, and exponent part
        parts = s.split('.')
        
        # Check if there is more than one dot in the string
        if len(parts) > 2:
            return False
        
        # Check if the integer part is numeric
        if parts[0] and not parts[0].isdigit():
            return False
        
        # Check if the decimal part is numeric
        if parts[1] and not parts[1].isdigit():
            return False
        
        # Check if the exponent part is numeric
        if len(parts) == 3 and parts[2]:
            if parts[2][0] != '+' and parts[2][0] != '-':
                return False
            if not parts[2][1:].isdigit():
                return False
        
        return True
```

<details><summary>Полный сырой ответ модели (292 токенов)</summary>

````
<think>
To validate if a given string is numeric, we need to check if the string contains only digits, optionally followed by a decimal point and more digits, or followed by 'e' or 'E' with an optional sign and more digits.
</think>
<answer>
```python
class Solution:
    def isNumber(self, s: str) -> bool:
        # Remove leading and trailing spaces
        s = s.strip()
        
        # Check if the string is empty after stripping
        if not s:
            return False
        
        # Split the string into three parts: integer part, decimal part, and exponent part
        parts = s.split('.')
        
        # Check if there is more than one dot in the string
        if len(parts) > 2:
            return False
        
        # Check if the integer part is numeric
        if parts[0] and not parts[0].isdigit():
            return False
        
        # Check if the decimal part is numeric
        if parts[1] and not parts[1].isdigit():
            return False
        
        # Check if the exponent part is numeric
        if len(parts) == 3 and parts[2]:
            if parts[2][0] != '+' and parts[2][0] != '-':
                return False
            if not parts[2][1:].isdigit():
                return False
        
        return True
```
</answer>
````

</details>

---

## Полный промпт (идентичный для обеих моделей)

<details><summary>Развернуть полный промпт</summary>
````
Solve the following Python programming task.

Task:
Validate if a given string is numeric.

Some examples:
"0" => true
" 0.1 " => true
"abc" => false
"1 a" => false
"2e10" => true

Note: It is intended for the problem statement to be ambiguous. You should gather all requirements up front before implementing one.

Update (2015-02-10):
The signature of the C++ function had been updated. If you still see your function signature accepts a const char * argument, please click the reload button to reset your code definition.

Starter code:
class Solution:
    def isNumber(self, s: str) -> bool:

Execution mode: Implement the function `isNumber`. Keep the exact function signature. Return the complete code, including the class (e.g., `class Solution`) if it is provided in the starter code.

You MUST respond using the EXACT format below. Do not add any extra text.

Format:
<think>
Your step-by-step reasoning here.
</think>
<answer>
```python
# Your valid python code here
```
</answer>
````

</details>

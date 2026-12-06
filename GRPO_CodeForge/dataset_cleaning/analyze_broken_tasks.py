"""Анализ битых задач: сверить «заведённый» тест с эталонным решением.

Для каждой из 13 задач, в тестах которых есть артефакты (лишние кавычки,
повреждённые эталоны), скрипт:
  1. берёт текущие inputs/outputs из test_tasks.jsonl;
  2. применяет «механическое» раскавычивание (строка вида '"abc"' -> 'abc');
  3. самопроверяет эталонное (референсное) решение на примерах из условия;
  4. прогоняет эталонное решение на очищенных входах;
  5. присваивает вердикт и фиксирует целевое состояние задачи:
     - ALREADY_OK         — ничего чинить не нужно;
     - UNWRAP_OK          — достаточно убрать лишние кавычки;
     - FIX_OUTPUT         — вход чиним раскавычиванием, эталон — референсом;
     - REF_BROKEN         — эталонное решение не прошло самопроверку (ручной разбор);
     - REF_ERROR_ON_INPUT — эталонное решение упало на заведённом входе (ручной разбор).

Скрипт НЕ изменяет датасет — только печатает и сохраняет отчёт
reports/clean_analysis.json (его потом использует clean_test_dataset.py).

Запуск: .venv/Scripts/python.exe dataset_cleaning/analyze_broken_tasks.py
"""

import json
import re
import sys
from bisect import bisect_left
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
REPORT_FILE = Path(__file__).resolve().parent / "reports" / "clean_analysis.json"

BROKEN_IDS = [421, 2522, 2442, 327, 331, 2425, 237, 150, 231, 505, 165, 501, 2437]


def unwrap(s: str) -> str:
    """Снять одну пару внешних кавычек, если строка ими обрамлена."""
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def unwrap_list(x):
    """Рекурсивно раскавычивает строковые значения внутри списка."""
    if isinstance(x, str):
        return unwrap(x)
    if isinstance(x, list):
        return [unwrap_list(v) for v in x]
    return x


# ---------------------------------------------------------------------------
# Эталонные решения (каждое самопроверяется на примерах из условия)
# ---------------------------------------------------------------------------

def ref_findTheLongestSubstring(s: str) -> int:
    """LC 1358: каждая гласная (a,e,i,o,u) — чётное число раз (маска из 5 бит)."""
    idx = {"a": 0, "e": 1, "i": 2, "o": 3, "u": 4}
    first: dict[int, int] = {0: -1}
    best = mask = 0
    for i, ch in enumerate(s):
        if ch in idx:
            mask ^= 1 << idx[ch]
        if mask in first:
            best = max(best, i - first[mask])
        else:
            first[mask] = i
    return best


def ref_reformat(s: str) -> str:
    """LC 1543: чередование букв и цифр (при равенстве начинаем с цифры)."""
    letters = [c for c in s if c.isalpha()]
    digits = [c for c in s if c.isdigit()]
    if abs(len(letters) - len(digits)) > 1:
        return ""
    big = digits if len(digits) >= len(letters) else letters
    small = letters if len(digits) >= len(letters) else digits
    out: list[str] = []
    for i in range(len(big)):
        out.append(big[i])
        if i < len(small):
            out.append(small[i])
    return "".join(out)


def ref_makeGood(s: str) -> str:
    """LC 1544: удалить соседние одинаковые буквы разного регистра."""
    stack: list[str] = []
    for c in s:
        if stack and stack[-1].swapcase() == c:
            stack.pop()
        else:
            stack.append(c)
    return "".join(stack)


def ref_convert(s: str, num_rows: int) -> str:
    """LC 6: зигзаг."""
    if num_rows == 1 or num_rows >= len(s):
        return s
    rows = [""] * num_rows
    i, step = 0, 1
    for ch in s:
        rows[i] += ch
        if i == 0:
            step = 1
        elif i == num_rows - 1:
            step = -1
        i += step
    return "".join(rows)


def ref_isNumber(s: str) -> bool:
    """LC 65: числовая строка (пробелы, знак, точка, e/E)."""
    return bool(re.fullmatch(r"\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*", s))


def ref_addStrings(num1: str, num2: str) -> str:
    """LC 415: сумма в столбик."""
    carry = 0
    i, j = len(num1) - 1, len(num2) - 1
    out = []
    while i >= 0 or j >= 0 or carry:
        a = int(num1[i]) if i >= 0 else 0
        b = int(num2[j]) if j >= 0 else 0
        out.append(str((a + b + carry) % 10))
        carry = (a + b + carry) // 10
        i -= 1
        j -= 1
    return "".join(reversed(out)) or "0"


def ref_minFlipsMonoIncr(s: str) -> int:
    """LC 926: минимум флипов до вида 000..111.. (DP: dp0 — префикс все нули,
    dp1 — префикс монотонный, завершающийся единицами)."""
    dp0 = dp1 = 0
    for c in s:
        if c == "0":
            # ноль свободно попадает в «нолевую» зону; в «единичной» — флип
            dp1 = min(dp0, dp1 + 1)
        else:
            dp1 = min(dp0, dp1)
            dp0 += 1
    return min(dp0, dp1)


def ref_removeDuplicates(s: str, k: int) -> str:
    """LC 1209: удалять k подряд идущих одинаковых букв."""
    stack: list[tuple[str, int]] = []
    for c in s:
        if stack and stack[-1][0] == c:
            stack[-1] = (c, stack[-1][1] + 1)
        else:
            stack.append((c, 1))
        if stack[-1][1] == k:
            stack.pop()
    return "".join(ch * cnt for ch, cnt in stack)


def ref_removeKdigits(num: str, k: int) -> str:
    """LC 402: удалить k цифр, оставив минимум."""
    stack: list[str] = []
    for c in num:
        while k and stack and stack[-1] > c:
            stack.pop()
            k -= 1
        stack.append(c)
    res = "".join(stack[: len(num) - k])
    return res.lstrip("0") or "0"


def ref_reverseParentheses(s: str) -> str:
    """LC 1249: разворот в каждой паре скобок, начиная с самой вложенной."""
    stack: list[list[str]] = [[]]
    for ch in s:
        if ch == "(":
            stack.append([])
        elif ch == ")":
            stack[-2].extend(reversed(stack.pop()))
        else:
            stack[-1].append(ch)
    return "".join(stack[0])


def ref_minInteger(num: str, k: int) -> str:
    """LC 1585: минимум после <= k соседних перестановок."""
    pos: list[list[int]] = [[] for _ in range(10)]
    for i, c in enumerate(num):
        pos[int(c)].append(i)
    used = [0] * len(num)
    out = []
    for _ in range(len(num)):
        for d in range(10):
            bucket = pos[d]
            lo, hi = 0, len(bucket)
            while lo < hi:
                mid = (lo + hi) // 2
                if bucket[mid] < 0:
                    lo = mid + 1
                else:
                    hi = mid
            if lo >= len(bucket):
                continue
            real_idx = bucket[lo]
            cost = real_idx - sum(used[:real_idx])
            if cost <= k:
                k -= cost
                used[real_idx] = 1
                bucket[lo] = -1
                out.append(str(d))
                break
    return "".join(out)


def ref_calculate(s: str) -> int:
    """LC 39: + - * / без eval, целочисленное деление к нулю."""
    vals: list[int] = []
    ops: list[str] = []
    num = 0
    has_num = False
    for ch in s.replace(" ", "") + "+":
        if ch.isdigit():
            num = num * 10 + int(ch)
            has_num = True
            continue
        if has_num:
            vals.append(num)
            num, has_num = 0, False
        while ops and ops[-1] in "*/":
            b, op, a = vals.pop(), ops.pop(), vals.pop()
            vals.append(a * b if op == "*" else int(a / b))
        ops.append(ch)
    return sum(vals)


def ref_isPalindrome(s: str) -> bool:
    """LC 125: палиндром по буквенно-цифровым символам без учёта регистра."""
    t = [c.lower() for c in s if c.isalnum()]
    return t == t[::-1]


# ---------------------------------------------------------------------------
# Пакет эталонных решений: problem_id -> (callable, args_of_input)
# ---------------------------------------------------------------------------

REFS = {
    421: (ref_findTheLongestSubstring, lambda a: (a[0],)),
    2522: (ref_reformat, lambda a: (a[0],)),
    2442: (ref_makeGood, lambda a: (a[0],)),
    327: (ref_convert, lambda a: (a[0], a[1])),
    331: (ref_isNumber, lambda a: (a[0],)),
    2425: (ref_addStrings, lambda a: (a[0], a[1])),
    237: (ref_minFlipsMonoIncr, lambda a: (a[0],)),
    150: (ref_removeDuplicates, lambda a: (a[0], a[1])),
    231: (ref_removeKdigits, lambda a: (a[0], a[1])),
    505: (ref_reverseParentheses, lambda a: (a[0],)),
    165: (ref_minInteger, lambda a: (a[0], a[1])),
    501: (ref_calculate, lambda a: (a[0],)),
    2437: (ref_isPalindrome, lambda a: (a[0],)),
}

# ---------------------------------------------------------------------------
# Примеры из условий задач: (вход, ожидаемый результат).
# Служат самопроверке эталонных решений.
# ---------------------------------------------------------------------------

EXAMPLES = {
    421: [((["eleetminicoworoep"]), 13)],
    2522: [((["a0b1c2"]), "0a1b2c"), ((["leetcode"]), ""), ((["covid2019"]), "c2o0v1i9d"), ((["ab123"]), "1a2b3")],
    2442: [((["leEeetcode"]), "leetcode"), ((["abBAcC"]), ""), ((["s"]), "s")],
    327: [((["PAYPALISHIRING", 3]), "PAHNAPLSIIGYIR"), ((["PAYPALISHIRING", 4]), "PINALSIGYAHRPI")],
    331: [((["0"]), True), (([" 0.1 "]), True), ((["abc"]), False), ((["1 a"]), False), ((["2e10"]), True)],
    2425: [((["0", "0"]), "0"), ((["123", "456"]), "579")],
    237: [((["00110"]), 1), ((["010110"]), 2), ((["00011000"]), 2)],
    150: [((["abcd", 2]), "abcd"), ((["deeedbbcccbdaa", 3]), "aa"), ((["pbbcggttciiippooaais", 2]), "ps")],
    231: [((["1432219", 3]), "1219"), ((["10200", 1]), "200"), ((["10", 2]), "0")],
    505: [((["(abcd)"]), "dcba"), ((["(u(love)i)"]), "iloveu"), ((["(ed(et(oc))el)"]), "leetcode")],
    165: [((["4321", 4]), "1342"), ((["100", 1]), "010"), ((["36789", 1000]), "36789")],
    501: [((["3+2*2"]), 7), (([" 3/2 "]), 1), (([" 3+5 / 2 "]), 5)],
    2437: [((["A man, a plan, a canal: Panama"]), True), ((["race a car"]), False)],
}


def _norm(x):
    """Нормализация для сравнения эталонов."""
    return x


def main() -> None:
    rows = {
        r["problem_id"]: r
        for r in (json.loads(l) for l in TEST_FILE.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    results = []
    for pid in BROKEN_IDS:
        r = rows[pid]
        io = json.loads(r["input_output"])
        fn_name = io["fn_name"]
        raw_inputs, raw_outputs = io["inputs"], io["outputs"]
        clean_inputs = [unwrap_list(x) for x in raw_inputs]
        clean_outputs = [unwrap_list(x) for x in raw_outputs]

        ref, args_of = REFS[pid]

        # 1. Самопроверка эталонного решения на примерах из условия
        example_ref = []
        self_check_ok = True
        for example_in, example_expected in EXAMPLES[pid]:
            try:
                got = ref(*args_of(example_in))
            except Exception as e:
                self_check_ok = False
                example_ref.append(f"REF_ERROR: {e}")
                continue
            example_ref.append(got)
            if _norm(got) != _norm(example_expected):
                self_check_ok = False

        # 2. Результат эталонного решения на (очищенных) заведённых входах
        try:
            ref_on_stored = [ref(*args_of(a)) for a in clean_inputs]
            ref_error = None
        except Exception as e:
            ref_on_stored = None
            ref_error = f"{type(e).__name__}: {e}"

        # 3. Вердикт и целевое состояние задачи
        if not self_check_ok:
            verdict = "REF_BROKEN"
            new_inputs, new_outputs = clean_inputs, clean_outputs
        elif ref_on_stored is None:
            verdict = "REF_ERROR_ON_INPUT"
            new_inputs, new_outputs = clean_inputs, clean_outputs
        elif all(_norm(o) == _norm(e) for o, e in zip(clean_outputs, ref_on_stored)):
            if clean_inputs == raw_inputs and clean_outputs == raw_outputs:
                verdict = "ALREADY_OK"
            else:
                verdict = "UNWRAP_OK"
            new_inputs, new_outputs = clean_inputs, clean_outputs
        else:
            verdict = "FIX_OUTPUT"
            new_inputs, new_outputs = clean_inputs, ref_on_stored

        results.append({
            "problem_id": pid,
            "fn_name": fn_name,
            "difficulty": r["difficulty"],
            "raw_inputs": raw_inputs,
            "raw_outputs": raw_outputs,
            "clean_inputs": clean_inputs,
            "clean_outputs": clean_outputs,
            "example_selfcheck": {
                "ok": self_check_ok,
                "ref_results_on_examples": example_ref,
            },
            "ref_error": ref_error,
            "verdict": verdict,
            "new_inputs": new_inputs,
            "new_outputs": new_outputs,
        })
        print(
            f"{pid:5d} {fn_name:24s} selfcheck={'OK' if self_check_ok else 'FAIL':4s} "
            f"{verdict:20s} "
            f"stored_clean_out={json.dumps(clean_outputs, ensure_ascii=False)[:36]:40s} "
            f"new_out={json.dumps(new_outputs, ensure_ascii=False)[:36]}"
        )

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nОтчёт сохранён: {REPORT_FILE}")


if __name__ == "__main__":
    main()

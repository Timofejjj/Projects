# -*- coding: utf-8 -*-
"""Собирает сравнительную подборку РЕАЛЬНЫХ ответов двух моделей
(base Qwen2.5-Coder-1.5B zero-shot и дообученная grpo_v4.2-1 final)
на одни и те же APPS-задачи.

Источник — полные сырые ответы из predictions.jsonl двух прогонов
(оба прогона: 200 задач, greedy, seed 42, одинаковый датасет):
  - results/base_zero_shot_20261114_224747/predictions.jsonl
  - results/grpo_v4.2-1_final_20261203_223437/predictions.jsonl

Вывод в results/model_answer_comparison/:
  README.md               — описание подборки, общая картина по 200 задачам, таблица
  task_XX_problem_PID.md  — вердикт → что произошло → код → (свёрнуто) сырые ответы и промпт
  comparison.csv          — сводка: задача | сложность | base | final

Читаемость (v2):
  - сырые ответы и промпты вложенными ```python НЕ ломают markdown:
    длина фенса подбирается автоматически (> самого длинного ряда бэкктиков);
  - громоздкие части (сырой completion, полный промпт) — в <details>;
  - на вершине каждого файла — вердикт-таблица и «что произошло».
"""

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

BASE_PRED = PROJECT_ROOT / "results" / "base_zero_shot_20261114_224747" / "predictions.jsonl"
FINAL_PRED = PROJECT_ROOT / "results" / "grpo_v4.2-1_final_20261203_223437" / "predictions.jsonl"
TEST_TASKS = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
OUT_DIR = PROJECT_ROOT / "results" / "model_answer_comparison"

N_TASKS = 15

BASE_TAG = "БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, zero-shot)"
FINAL_TAG = "ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, GRPO)"

LABEL_RU = {
    "both_solved": "Обе модели решили",
    "base_fail_final_solved": "База НЕ решила → дообученная РЕШИЛА (улучшение)",
    "base_solved_final_fail": "База решила → дообученная НЕ решила (откат)",
    "both_failed": "Обе модели не решили",
}


def load_jsonl_map(path: Path, key: str) -> dict:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[int(row[key])] = row
    return out


def fence(content: str) -> str:
    """Markdown-фенс, длиннее любого ряда бэкктиков внутри контента."""
    maxrun = cur = 0
    for ch in content:
        cur = cur + 1 if ch == "`" else 0
        maxrun = max(maxrun, cur)
    return "`" * max(maxrun + 1, 3)


def _exception_line(msg: str) -> str:
    """Последняя строка trace-ка с фактическим исключением (Error/Exception)."""
    lines = [l.strip() for l in (msg or "").strip().splitlines() if l.strip()]
    exc = [l for l in lines if "Error" in l or "Exception" in l]
    if exc:
        return exc[-1][:140]
    return ""


def why(r: dict) -> str:
    """Короткое факто-объяснение исхода одной модели."""
    if r["solved"]:
        return f"все тесты пройдены ({r['passed_tests']}/{r['total_tests']})"
    p, t = r["passed_tests"], r["total_tests"]
    reason = r["failure_reason"]
    if reason == "wrong_answer":
        return f"пройдено только {p} из {t} тестов — результат не сошёлся с ожидаемым"
    tail = _exception_line(r.get("error_message") or "")
    if reason == "runtime_error":
        return f"код упал при выполнении: {tail}" if tail else "код упал при выполнении (runtime_error)"
    if reason == "syntax_error":
        return f"код не скомпилировался: {tail}" if tail else "код не скомпилировался (syntax_error)"
    if reason == "timeout":
        return "проверка не уложилась в лимит времени"
    if reason == "placeholder_rejected":
        return "из ответа не удалось извлечь реальный код (извлечён placeholder)"
    return reason


def task_text(prob: dict) -> str:
    """Человеческая часть промпта: условие задачи без boilerplate ANSWER_FORMAT."""
    p = prob["prompt"]
    i = p.find("Task:\n")
    j = p.find("\nExecution mode:")
    if i != -1 and j != -1 and j > i:
        return p[i + 6: j].strip()
    return p.strip()


def model_block(tag: str, r: dict) -> str:
    icon = "✅" if r["solved"] else "❌"
    lines = [
        f"### {tag}",
        "",
        f"- **Итог:** {icon} **{'РЕШЕНО' if r['solved'] else 'НЕ решено'}** — {why(r)}",
        f"- Тесты: {r['passed_tests']}/{r['total_tests']} · токенов: {r['generated_tokens']} · "
        f"think: {r['think_chars']} симв. · формат: structure_ok={r['structure_ok']}, "
        f"code_ok={r['code_ok']}, truncated={r['was_truncated']}",
        f"- Время: генерация {r['generation_time_sec']:.1f} с, проверка {r['execution_time_sec']:.2f} с · "
        f"извлечение: {r['extraction_method']}",
        "",
    ]
    code = r.get("extracted_code")
    if code:
        f = fence(code)
        lines += ["**Извлечённый код (то, что реально проверил sandbox):**", "", f + "python", code, f, ""]
    else:
        lines += ["**Код из ответа извлечь не удалось** (placeholder rejected).", ""]
    c = r["completion"].strip()
    f2 = fence(c)
    lines += [
        f"<details><summary>Полный сырой ответ модели ({r['generated_tokens']} токенов)</summary>",
        "",
        f2,
        c,
        f2,
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def conclusion_line(cls: str, b: dict, fl: dict) -> str:
    if cls == "base_fail_final_solved":
        return f"Прямой эффект дообучения: база не справилась ({why(b)}), дообученная модель — все тесты пройдены."
    if cls == "base_solved_final_fail":
        return f"Откат после дообучения: база дала верное решение, дообученная модель — {why(fl)}."
    if cls == "both_solved":
        return (f"Обе модели дали верное решение; дообученная — на {fl['generated_tokens']} токенов "
                f"против {b['generated_tokens']} у базы.")
    return f"Ни одна модель не справилась: база — {why(b)}, дообученная — {why(fl)}."


def main() -> None:
    base = load_jsonl_map(BASE_PRED, "problem_id")
    final = load_jsonl_map(FINAL_PRED, "problem_id")
    problems = load_jsonl_map(TEST_TASKS, "problem_id")

    common = sorted(set(base) & set(final))
    print(f"задач в base: {len(base)}, в final: {len(final)}, общих: {len(common)}")

    def classify(pid):
        b, fl = base[pid], final[pid]
        if b["solved"] and fl["solved"]:
            return "both_solved"
        if not b["solved"] and fl["solved"]:
            return "base_fail_final_solved"
        if b["solved"] and not fl["solved"]:
            return "base_solved_final_fail"
        return "both_failed"

    pairs = {k: [] for k in LABEL_RU}
    for pid in common:
        pairs[classify(pid)].append(pid)
    for k, v in pairs.items():
        print(f"{k}: {len(v)}")

    # Подбор 15 задач: 4 + 4 + 3 + 4 (как в v1, та же выборка)
    quota = {"both_solved": 4, "base_fail_final_solved": 4, "base_solved_final_fail": 3, "both_failed": 4}
    chosen = sorted(pid for k, q in quota.items() for pid in pairs[k][:q])
    assert len(chosen) == N_TASKS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # удаляем старые md, чтобы файлы из v1 не оставались
    for old in OUT_DIR.glob("task_*.md"):
        old.unlink()

    csv_rows = []
    for i, pid in enumerate(chosen, start=1):
        cls = classify(pid)
        b, fl = base[pid], final[pid]
        prob = problems[pid]
        fn = OUT_DIR / f"task_{i:02d}_problem_{pid}_{cls}.md"

        b_icon, f_icon = "✅" if b["solved"] else "❌", "✅" if fl["solved"] else "❌"
        text = "\n".join([
            f"# Задача {i}/15: problem_id={pid}",
            "",
            f"- сложность: **{prob['difficulty']}**, режим: **{prob['mode']}**",
            f"- категория: **{LABEL_RU[cls]}**",
            "",
            "## Вердикт",
            "",
            "| | База (zero-shot) | Дообученная (v4.2-1) |",
            "|---|---|---|",
            f"| Итог | {b_icon} {'РЕШЕНО' if b['solved'] else 'НЕ решено'} | {f_icon} {'РЕШЕНО' if fl['solved'] else 'НЕ решено'} |",
            f"| Тесты | {b['passed_tests']}/{b['total_tests']} | {fl['passed_tests']}/{fl['total_tests']} |",
            f"| Причина (если провал) | {why(b) if not b['solved'] else '—'} | {why(fl) if not fl['solved'] else '—'} |",
            f"| Токенов | {b['generated_tokens']} | {fl['generated_tokens']} |",
            f"| Формат (structure_ok) | {b['structure_ok']} | {fl['structure_ok']} |",
            "",
            "**Вывод:** " + conclusion_line(cls, b, fl),
            "",
            "---",
            "",
            "## Условие задачи (одинаковое для обеих моделей)",
            "",
            task_text(prob),
            "",
            "> Полный промпт (с ANSWER_FORMAT) — в конце файла, свёрнут.",
            "",
            "## Ответы моделей",
            "",
            model_block(BASE_TAG, b),
            "---",
            "",
            model_block(FINAL_TAG, fl),
            "---",
            "",
            "## Полный промпт (идентичный для обеих моделей)",
            "",
            "<details><summary>Развернуть полный промпт</summary>",
            "",
        ])
        c = prob["prompt"].strip()
        text += fence(c) + "\n" + c + "\n" + fence(c) + "\n\n</details>\n"
        fn.write_text(text, encoding="utf-8")
        csv_rows.append([
            i, pid, prob["difficulty"], prob["mode"], cls,
            "РЕШЕНО" if b["solved"] else "нет", b["failure_reason"],
            "РЕШЕНО" if fl["solved"] else "нет", fl["failure_reason"],
            b["generated_tokens"], fl["generated_tokens"],
        ])
        print(f"  task_{i:02d}: problem {pid} [{cls}] -> {fn.name}")

    with (OUT_DIR / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "num", "problem_id", "difficulty", "mode", "category",
            "base_solved", "base_failure_reason",
            "final_solved", "final_failure_reason",
            "base_tokens", "final_tokens",
        ])
        w.writerows(csv_rows)

    solved_b = sum(1 for pid in common if base[pid]["solved"])
    solved_f = sum(1 for pid in common if final[pid]["solved"])
    readme = "\n".join([
        "# Сравнение реальных ответов: base vs grpo_v4.2-1 final (APPS-200)",
        "",
        "Подборка из **15 задач** APPS-тестового бенчмарка (200 задач, greedy, seed 42).",
        "Обе модели получали **один и тот же промпт**; ответы — полные, сырые, как сгенерированы.",
        "",
        "**Как читать каждый файл задачи:**",
        "",
        "1. **Вердикт** — таблица: итог, тесты, причина провала, токены, формат;",
        "2. **Условие** — задача в человечески-читаемом виде (без boilerplate формата);",
        "3. **Ответы моделей** — извлечённый код, который реально проверял sandbox; "
        "полный сырой ответ свёрнут; полный промпт — в конце файла (свёрнут).",
        "",
        "## Общая картина (все 200 задач)",
        "",
        "| Категория | Число задач |",
        "|---|---|",
        f"| ✅ обе решили | {len(pairs['both_solved'])} |",
        f"| 🆕 база не решила → дообученная решила | {len(pairs['base_fail_final_solved'])} |",
        f"| ⬇️ база решила → дообученная не решила | {len(pairs['base_solved_final_fail'])} |",
        f"| ❌ обе не решили | {len(pairs['both_failed'])} |",
        "",
        f"- Базовая (Qwen2.5-Coder-1.5B-Instruct, zero-shot): **{solved_b}/200 = {solved_b/2:.1f}%**",
        f"- Дообученная (grpo_v4.2-1 final, GRPO): **{solved_f}/200 = {solved_f/2:.1f}%**",
        f"- Чистый прирост: **{solved_f - solved_b:+d} задач**",
        "",
        "## Состав подборки (15 задач)",
        "",
        "| # | Файл | problem_id | Категория | base | final |",
        "|---|---|---|---|---|---|",
    ])
    for row in csv_rows:
        icon_b = "✅" if row[5] == "РЕШЕНО" else "❌"
        icon_f = "✅" if row[7] == "РЕШЕНО" else "❌"
        readme += (
            f"\n| {row[0]} | [task_{row[0]:02d}_problem_{row[1]}_{row[4]}.md]"
            f"(task_{row[0]:02d}_problem_{row[1]}_{row[4]}.md) | {row[1]} | "
            f"{LABEL_RU[row[4]]} | {icon_b} | {icon_f} |"
        )
    readme += (
        "\n\nИсточники (сырые ответы):\n"
        f"- `{BASE_PRED}`\n"
        f"- `{FINAL_PRED}`\n"
    )
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"\nСохранено в: {OUT_DIR}")


if __name__ == "__main__":
    main()

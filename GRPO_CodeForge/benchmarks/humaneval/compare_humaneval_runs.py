# -*- coding: utf-8 -*-
"""Сравнительный анализ двух прогонов HumanEval:
  - grpo_v4.2-1_final_think_*  (дообученная, think-режим)
  - base_qwen2.5_coder_1.5b_plain_*  (base, обычный режим)

Делает:
  1. Сводку summary.json обоих прогонов (pass@1, формат, качество).
  2. Per-problem пересечение: обе решили / только final / только base / обе нет.
  3. Разбивку по exec_status.
  4. Подборку из 15 задач с ПОЛНЫМИ реальными ответами обеих моделей
     в model_answer_comparison/ (README.md + comparison.csv + md на задачу).
"""

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "model_answer_comparison"

N_TASKS = 15


def fence(content: str) -> str:
    """Markdown-фенс, длиннее любого ряда бэкктиков внутри контента."""
    maxrun = cur = 0
    for ch in content:
        cur = cur + 1 if ch == "`" else 0
        maxrun = max(maxrun, cur)
    return "`" * max(maxrun + 1, 4)


def _exception_line(msg: str) -> str:
    """Последняя строка trace-ка с фактическим исключением (Error/Exception)."""
    lines = [l.strip() for l in (msg or "").strip().splitlines() if l.strip()]
    exc = [l for l in lines if "Error" in l or "Exception" in l or "assert" in l]
    if exc:
        return exc[-1][:140]
    return ""


def why(r: dict) -> str:
    """Короткое факто-объяснение исхода одной модели."""
    if r["passed"]:
        return "все тесты check() пройдены"
    st = r["exec_status"]
    if st == "assertion_failed":
        return f"тест check() провален: {_exception_line(r.get('error_message') or '')}" \
               or "тест check() провален (assertion_failed)"
    if st == "runtime_error":
        return f"код упал при выполнении: {_exception_line(r.get('error_message') or '')}" \
               or "код упал при выполнении (runtime_error)"
    if st == "syntax_error":
        return f"код не скомпилировался: {_exception_line(r.get('error_message') or '')}" \
               or "код не скомпилировался (syntax_error)"
    if st == "timeout":
        return "проверка не уложилась в лимит времени"
    return st


def find_run(prefix: str) -> Path:
    cands = sorted(RESULTS.glob(f"{prefix}_*"))
    cands = [c for c in cands if (c / "summary.json").exists()]
    if not cands:
        raise FileNotFoundError(f"не найден прогон {prefix}_* с summary.json")
    return cands[-1]


def load_run(run_dir: Path) -> dict:
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    by_task = {}
    for r in rows:
        by_task[r["task_id"]] = r
    with (run_dir / "summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    return {"dir": run_dir, "rows": rows, "by_task": by_task, "summary": summary}


def main() -> None:
    final_dir = find_run("grpo_v4.2-1_final_think")
    base_dir = find_run("base_qwen2.5_coder_1.5b_plain")
    F = load_run(final_dir)
    B = load_run(base_dir)

    print("=== ПРОГОН final_think ===", final_dir.name)
    print("=== ПРОГОН base_plain ===", base_dir.name)

    common = sorted(set(F["by_task"]) & set(B["by_task"]))
    print(f"\nобщих задач: {len(common)}\n")

    # Пересечение
    pairs = {"both": [], "only_final": [], "only_base": [], "none": []}
    for tid in common:
        b, fl = B["by_task"][tid], F["by_task"][tid]
        if b["passed"] and fl["passed"]:
            pairs["both"].append(tid)
        elif not b["passed"] and fl["passed"]:
            pairs["only_final"].append(tid)
        elif b["passed"] and not fl["passed"]:
            pairs["only_base"].append(tid)
        else:
            pairs["none"].append(tid)

    for k in ("both", "only_final", "only_base", "none"):
        print(f"{k}: {len(pairs[k])}")

    # Разбивка по exec_status
    for name, R in (("final_think", F), ("base_plain", B)):
        c = Counter(r["exec_status"] for r in R["rows"])
        print(f"\nexec_status [{name}]: {dict(c)}")

    # Сводка summary
    print("\n=== summary.json ===")
    for name, R in (("final_think", F), ("base_plain", B)):
        o = R["summary"]["overall"]
        c = o["correctness"]
        f = o["format_compliance"]
        eff = o.get("efficiency", {})
        print(
            f"\n[{name}] pass@1={c['pass@1']:.3f} syntax={c['syntax_valid_rate']:.3f} "
            f"extracted={c['code_extracted_rate']:.3f} trunc={f['truncation_rate']:.3f} "
            f"structure={f['structure_ok_rate']} wall={R['summary']['wall_time_sec']:.0f}s "
            f"avg_gen_tokens={eff.get('avg_generated_tokens')}"
        )

    # ---------- Подборка из 15 задач ----------
    quota = {"both": 4, "only_final": 4, "only_base": 4, "none": 3}
    label_ru = {
        "both": "Обе модели решили",
        "only_final": "База НЕ решила -> дообученная РЕШИЛА",
        "only_base": "База решила -> дообученная НЕ решила",
        "none": "Обе не решили",
    }
    chosen = []
    for k, q in quota.items():
        chosen.extend(pairs[k][:q])
    chosen = sorted(chosen)

    OUT.mkdir(parents=True, exist_ok=True)
    # удаляем старые md, чтобы файлы из прошлой версии не оставались
    for old in OUT.glob("task_*.md"):
        old.unlink()
    # данные задач (prompt/entry_point)
    problems = {}
    with (HERE / "data" / "humaneval.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                problems[p["task_id"]] = p

    def model_block(tag: str, r: dict) -> str:
        icon = "✅" if r["passed"] else "❌"
        lines = [
            f"### {tag}",
            "",
            f"- **Итог:** {icon} **{'РЕШЕНО' if r['passed'] else 'НЕ решено'}** — {why(r)}",
            f"- Токенов: {r['generated_tokens']} · извлечение: {r['extraction_method']} · "
            f"think: {r.get('think_chars', 0)} симв. · truncated: {r.get('was_truncated', False)}",
            f"- Время: генерация {r['generation_time_sec']} с, проверка {r['execution_time_sec']} с",
            "",
        ]
        code = r.get("extracted_code")
        if code:
            f = fence(code)
            lines += ["**Извлечённый код (то, что реально проверил sandbox):**", "", f + "python", code, f, ""]
        else:
            lines += ["**Код из ответа извлечь не удалось.**", ""]
        c = (r.get("completion") or "").strip()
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
        if cls == "only_final":
            return f"Прямой эффект дообучения: база не справилась ({why(b)}), дообученная модель — все тесты пройдены."
        if cls == "only_base":
            return f"Откат после дообучения: база дала верное решение, дообученная модель — {why(fl)}."
        if cls == "both":
            return f"Обе модели дали верное решение (оба check() прошли)."
        return f"Ни одна модель не справилась: база — {why(b)}, дообученная — {why(fl)}."

    csv_rows = []
    for i, tid in enumerate(chosen, start=1):
        cls = (
            "both" if B["by_task"][tid]["passed"] and F["by_task"][tid]["passed"]
            else "only_final" if not B["by_task"][tid]["passed"] and F["by_task"][tid]["passed"]
            else "only_base" if B["by_task"][tid]["passed"] and not F["by_task"][tid]["passed"]
            else "none"
        )
        b, fl = B["by_task"][tid], F["by_task"][tid]
        prob = problems[tid]
        fn = OUT / f"task_{i:02d}_{tid.split('/')[-1]}_{cls}.md"
        b_icon, f_icon = "✅" if b["passed"] else "❌", "✅" if fl["passed"] else "❌"
        text = "\n".join([
            f"# Задача {i}/15: {tid}",
            "",
            f"- функция: **`{prob['entry_point']}`**",
            f"- категория: **{label_ru[cls]}**",
            "",
            "## Вердикт",
            "",
            "| | База (plain) | Дообученная (think) |",
            "|---|---|---|",
            f"| Итог | {b_icon} {'РЕШЕНО' if b['passed'] else 'НЕ решено'} | {f_icon} {'РЕШЕНО' if fl['passed'] else 'НЕ решено'} |",
            f"| Причина (если провал) | {why(b) if not b['passed'] else '—'} | {why(fl) if not fl['passed'] else '—'} |",
            f"| Токенов | {b['generated_tokens']} | {fl['generated_tokens']} |",
            "",
            "**Вывод:** " + conclusion_line(cls, b, fl),
            "",
            "---",
            "",
            "## Промпт задачи (заголовок функции с docstring, одинаковый для обеих моделей)",
            "",
        ])
        f = fence(prob["prompt"].strip())
        text += f + "python\n" + prob["prompt"].strip() + "\n" + f + "\n\n"
        text += "\n".join([
            "## Ответы моделей",
            "",
            model_block("БАЗОВАЯ модель (Qwen2.5-Coder-1.5B-Instruct, plain-режим без think)", b),
            "---",
            "",
            model_block("ДООБУЧЕННАЯ модель (grpo_v4.2-1 final, think-режим)", fl),
        ])
        fn.write_text(text, encoding="utf-8")
        csv_rows.append([
            i, tid, cls,
            "РЕШЕНО" if b["passed"] else "нет", b["exec_status"], b["generated_tokens"],
            "РЕШЕНО" if fl["passed"] else "нет", fl["exec_status"], fl["generated_tokens"],
        ])
        print(f"  task_{i:02d}: {tid} [{cls}] -> {fn.name}")

    with (OUT / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "num", "task_id", "category",
            "base_passed", "base_exec_status", "base_tokens",
            "final_passed", "final_exec_status", "final_tokens",
        ])
        w.writerows(csv_rows)

    n_b = sum(1 for t in common if B["by_task"][t]["passed"])
    n_f = sum(1 for t in common if F["by_task"][t]["passed"])
    readme = "\n".join([
        "# Сравнение реальных ответов на HumanEval: base vs grpo_v4.2-1 final",
        "",
        f"Подборка из **{len(chosen)} задач** официального HumanEval-бенчмарка (164 задачи, seed 42, greedy, n=1).",
        "Обе модели решали **одни и те же задачи**; ниже — полные сырые ответы.",
        "",
        "**Как читать каждый файл задачи:**",
        "",
        "1. **Вердикт** — таблица: итог, причина провала, токены;",
        "2. **Промпт** — заголовок функции с docstring (то, что модель должна была дополнить);",
        "3. **Ответы моделей** — извлечённый код, который реально проверял check(); "
        "полный сырой ответ свёрнут.",
        "",
        f"- Базовая: Qwen2.5-Coder-1.5B-Instruct (plain-режим, без think-требования) — решило **{n_b}/164**",
        f"- Дообученная: grpo_v4.2-1 final (GRPO, think-режим) — решило **{n_f}/164**",
        "",
        "Пересечение решений:",
        "",
        f"- обе решили: **{len(pairs['both'])}**",
        f"- только дообученная: **{len(pairs['only_final'])}**",
        f"- только база: **{len(pairs['only_base'])}**",
        f"- обе не решили: **{len(pairs['none'])}**",
        "",
        "Состав подборки:",
        "",
        "| Файл | task_id | Категория | base | final |",
        "|---|---|---|---|---|",
    ])
    for row in csv_rows:
        icon_b = "✅" if row[3] == "РЕШЕНО" else "❌"
        icon_f = "✅" if row[6] == "РЕШЕНО" else "❌"
        readme += (
            f"\n| [task_{row[0]:02d}_{row[1].split('/')[-1]}_{row[2]}.md]"
            f"(task_{row[0]:02d}_{row[1].split('/')[-1]}_{row[2]}.md) | {row[1]} | "
            f"{label_ru[row[2]]} | {icon_b} | {icon_f} |"
        )
    readme += (
        "\n\nИсточники:\n"
        f"- {F['dir']} (summary.json, predictions.jsonl, per_problem.csv)\n"
        f"- {B['dir']} (summary.json, predictions.jsonl, per_problem.csv)\n"
    )
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"\nПодборка сохранена в: {OUT}")


if __name__ == "__main__":
    main()

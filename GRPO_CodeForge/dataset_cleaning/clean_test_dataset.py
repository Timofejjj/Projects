"""Очистка test_tasks.jsonl: починить 13 задач с артефактами кавычек.

Действия:
  1. Делает резервную копию dataset/test_dataset/test_tasks.jsonl.bak
     (только если бэкапа ещё нет — повторный запуск не затирает оригинал).
  2. Читает отчёт reports/clean_analysis.json (генерируется
     analyze_broken_tasks.py) — там целевое состояние каждой задачи:
     поля new_inputs / new_outputs.
  3. Для каждой из 13 задач подменяет inputs/outputs внутри поля
     input_output (строка-JSON) на целевые значения.
  4. Сохраняет файл, проверяя: 200 строк, все problem_id на месте,
     остальные поля не изменились, input_output валидный JSON.
  5. Пишет итоговый отчёт reports/cleaning_report.json.

Запуск: .venv/Scripts/python.exe dataset_cleaning/clean_test_dataset.py
"""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
BACKUP_FILE = TEST_FILE.with_suffix(".jsonl.bak")
ANALYSIS_FILE = Path(__file__).resolve().parent / "reports" / "clean_analysis.json"
REPORT_FILE = Path(__file__).resolve().parent / "reports" / "cleaning_report.json"


def main() -> None:
    analysis = json.loads(ANALYSIS_FILE.read_text(encoding="utf-8"))
    assert all(a["example_selfcheck"]["ok"] for a in analysis), (
        "Есть задачи, у которых эталонное решение не прошло самопроверку — "
        "сначала разберись вручную, потом запускай очистку."
    )
    fixes = {a["problem_id"]: a for a in analysis}

    lines = TEST_FILE.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines]
    assert len(rows) == 200, f"Ожидалось 200 задач, а не {len(rows)}"
    by_id = {r["problem_id"]: r for r in rows}

    # Резервная копия оригинала
    if BACKUP_FILE.exists():
        print(f"Бэкап уже существует, не трогаю: {BACKUP_FILE.name}")
    else:
        BACKUP_FILE.write_bytes(TEST_FILE.read_bytes())
        print(f"Создан бэкап: {BACKUP_FILE.name}")

    fixed_ids = []
    new_lines = []
    for r in rows:
        pid = r["problem_id"]
        if pid not in fixes:
            new_lines.append(json.dumps(r, ensure_ascii=False))
            continue

        a = fixes[pid]
        io = json.loads(r["input_output"])
        old_inputs, old_outputs = io["inputs"], io["outputs"]
        io["inputs"] = a["new_inputs"]
        io["outputs"] = a["new_outputs"]
        r["input_output"] = json.dumps(io, ensure_ascii=False)

        # Самопроверка: после записи input_output — валидный JSON с нужными ключами
        re_parsed = json.loads(r["input_output"])
        assert set(re_parsed) == {"fn_name", "inputs", "outputs"}
        assert re_parsed["fn_name"] == io["fn_name"]

        fixed_ids.append(pid)
        new_lines.append(json.dumps(r, ensure_ascii=False))
        print(
            f"{pid:5d} {io['fn_name']:24s} {a['verdict']:<10s} "
            f"outputs: {json.dumps(old_outputs, ensure_ascii=False)[:40]:42s} -> "
            f"{json.dumps(a['new_outputs'], ensure_ascii=False)[:40]}"
        )

    # Финальная проверка: всё на месте, ничего не потеряли
    assert len(fixed_ids) == 13, f"Исправлено {len(fixed_ids)} задач, ожидалось 13"
    re_rows = [json.loads(l) for l in new_lines]
    assert len(re_rows) == 200
    assert [r["problem_id"] for r in re_rows] == [r["problem_id"] for r in rows]
    # Неповреждённые строки побайтово совпадают с оригиналом
    orig_by_id = {r["problem_id"]: json.loads(l) for r, l in zip(rows, lines)}
    for r in re_rows:
        orig = orig_by_id[r["problem_id"]]
        if r["problem_id"] not in fixes:
            assert r == orig, f"Строка задачи {r['problem_id']} изменилась без причины"
        else:
            for k in ("prompt", "difficulty", "token_count", "mode"):
                assert r[k] == orig[k], f"Поле {k} задачи {r['problem_id']} изменилось"

    TEST_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"\nГотово: {len(fixed_ids)} задач исправлено, 200 строк сохранено -> {TEST_FILE}")

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(
            {
                "dataset": str(TEST_FILE),
                "backup": str(BACKUP_FILE),
                "fixed_problem_ids": fixed_ids,
                "verdicts": {str(a["problem_id"]): a["verdict"] for a in analysis},
                "note": "inputs/outputs заменены значениями из new_inputs/new_outputs "
                        "в reports/clean_analysis.json; остальные поля не тронуты.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Отчёт: {REPORT_FILE}")


if __name__ == "__main__":
    main()

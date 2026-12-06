"""Финальная проверка: нет ли в датасете кавычковых артефактов, и какие строки изменились."""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TEST_FILE = Path(__file__).resolve().parents[1] / "dataset" / "test_dataset" / "test_tasks.jsonl"
BACKUP_FILE = TEST_FILE.with_suffix(".jsonl.bak")


def has_quote_artifact(x) -> bool:
    """Рекурсивный поиск строковых значений, обрамлённых лишними кавычками."""
    if isinstance(x, str):
        return len(x) >= 2 and x[0] == '"' and x[-1] == '"'
    if isinstance(x, list):
        return any(has_quote_artifact(v) for v in x)
    return False


def main() -> None:
    rows = [json.loads(l) for l in TEST_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"строк в датасете: {len(rows)}")
    assert len(rows) == 200

    bad = []
    for r in rows:
        io = json.loads(r["input_output"])
        if any(has_quote_artifact(i) for i in io["inputs"]) or any(
            has_quote_artifact(o) for o in io["outputs"]
        ):
            bad.append(r["problem_id"])
    print(f"строк с кавычковыми артефактами: {bad if bad else 'НЕТ'}")

    bak = [json.loads(l) for l in BACKUP_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(bak) == 200
    diff = [r["problem_id"] for r, b in zip(rows, bak) if r["input_output"] != b["input_output"]]
    print(f"задач, отличных от бэкапа: {len(diff)} -> {sorted(diff)}")

    # Все problem_id уникальны и те же самые
    ids = [r["problem_id"] for r in rows]
    bak_ids = [r["problem_id"] for r in bak]
    assert len(set(ids)) == 200
    assert ids == bak_ids
    print("problem_id: 200 уникальных, порядок сохранён")

    # Прочие поля совпадают с бэкапом
    for r, b in zip(rows, bak):
        for k in ("prompt", "difficulty", "token_count", "mode"):
            assert r[k] == b[k], f"поле {k} задачи {r['problem_id']} изменилось"
    print("остальные поля (prompt/difficulty/token_count/mode) не изменены")


if __name__ == "__main__":
    main()

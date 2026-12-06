"""Отбор датасета для дообучения grpo_v4.2-1.

Вход: dataset/processed/train_filtered.jsonl (2638 задач, датасет v4.2).
Фильтр: difficulty in {introductory, interview}; режимы fn/stdin/starter_only не трогаем.
Исключаем holdout-200 (dataset/test_dataset/test_tasks.jsonl) и проверяем, что пересечение = 0.
Вывод: dataset/processed/train_v4_2_1.jsonl в том же формате и с теми же промптами.
"""

import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_FILE = PROJECT_ROOT / "dataset" / "processed" / "train_filtered.jsonl"
HOLDOUT_FILE = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
OUT_FILE = PROJECT_ROOT / "dataset" / "processed" / "train_v4_2_1.jsonl"

KEEP_DIFFICULTIES = {"introductory", "interview"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    rows = load_jsonl(SRC_FILE)
    holdout = load_jsonl(HOLDOUT_FILE)
    holdout_ids = {r["problem_id"] for r in holdout}

    selected = [r for r in rows if r["difficulty"] in KEEP_DIFFICULTIES]

    # Убедимся, что в отобранном наборе нет ни одной holdout-задачи.
    sel_ids = {r["problem_id"] for r in selected}
    overlap = sel_ids & holdout_ids
    if overlap:
        raise SystemExit(f"Пересечение с holdout: {len(overlap)} -> {sorted(overlap)[:10]}")

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def dist(rows: list[dict]) -> tuple[dict, dict]:
        return (
            dict(Counter(r["difficulty"] for r in rows)),
            dict(Counter(r["mode"] for r in rows)),
        )

    src_diff, src_mode = dist(rows)
    sel_diff, sel_mode = dist(selected)
    print(f"Вход (train_filtered.jsonl):            {len(rows)}")
    print(f"Вышло (train_v4_2_1.jsonl):             {len(selected)}")
    print(f"Пересечение с holdout-200:              {len(overlap)}")
    print(f"difficulty: было {src_diff} -> стало {sel_diff}")
    print(f"mode:       было {src_mode} -> стало {sel_mode}")
    print(f"Файл сохранён: {OUT_FILE}")
    if len(selected) < 800:
        print(f"ВНИМАНИЕ: осталось {len(selected)} < 800 (на 400 шагов × 2 задач нужно 800)")


if __name__ == "__main__":
    main()

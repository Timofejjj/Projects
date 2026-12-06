"""Служебный дамп: показать полные задания 13 битых задач (с кавычками в тестах).

Запуск: .venv\\Scripts\\python.exe dataset_cleaning\\dump_broken_tasks.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"

BROKEN_IDS = [421, 2522, 2442, 327, 331, 2425, 237, 150, 231, 505, 165, 501, 2437]


def main() -> None:
    rows = [json.loads(l) for l in TEST_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir = Path(__file__).resolve().parent / "reports"
    out_dir.mkdir(exist_ok=True)

    # Сначала пишем полный дамп в файл (консоль может уронить юникод)
    with (out_dir / "broken_tasks_dump.json").open("w", encoding="utf-8") as f:
        for r in rows:
            if r["problem_id"] in BROKEN_IDS:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for r in rows:
        if r["problem_id"] not in BROKEN_IDS:
            continue
        io_data = json.loads(r["input_output"])
        print(f"=== problem_id={r['problem_id']}  difficulty={r['difficulty']}  mode={r['mode']}")
        print(f"fn_name: {io_data.get('fn_name')}")
        print(f"inputs:  {json.dumps(io_data.get('inputs'), ensure_ascii=False)}")
        print(f"outputs: {json.dumps(io_data.get('outputs'), ensure_ascii=False)}")
        prompt = r["prompt"]
        print(f"--- prompt (first 1500 chars) ---")
        print(prompt[:1500])
        print()

    print(f"Полный дамп: {out_dir / 'broken_tasks_dump.json'}")


if __name__ == "__main__":
    main()

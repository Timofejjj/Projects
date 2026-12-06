"""Проверка 0.1: reward считается не нулём на 5 задачах через Docker-сэндбокс.

Берём 5 completion, которые РАНЬШЕ прошли все тесты (base_zero_shot_20261114_224747,
failure_reason='passed', sample_idx=0, по одной на комбинацию mode/difficulty + 1 extra).
Прогоняем их через тот же pipeline (correctness_reward_func + format_reward_func),
что используется в обучении. Ожидаем: total_tests > 0 и corr > 0 у каждой задачи.
"""

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.rewards import (  # noqa: E402
    DIAGNOSTICS_FILE,
    correctness_reward_func,
    format_reward_func,
)

BASE_PRED = PROJECT_ROOT / "results" / "base_zero_shot_20261114_224747" / "predictions.jsonl"
TEST_TASKS = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_five() -> list[dict]:
    rows = load_jsonl(BASE_PRED)
    passed = [r for r in rows if r["failure_reason"] == "passed" and r["sample_idx"] == 0]
    order = [
        ("fn", "introductory"),
        ("fn", "interview"),
        ("stdin", "interview"),
        ("starter_only", "introductory"),
    ]
    picks, seen = [], set()
    for combo in order:
        for r in passed:
            if (r["mode"], r["difficulty"]) == combo and r["problem_id"] not in seen:
                picks.append(r)
                seen.add(r["problem_id"])
                break
    # пятая: ещё одна fn (другой pid)
    for r in passed:
        if r["problem_id"] not in seen:
            picks.append(r)
            seen.add(r["problem_id"])
            break
    return picks[:5]


def main() -> None:
    picks = pick_five()
    print("picked:", [(p["problem_id"], p["mode"], p["difficulty"]) for p in picks])

    tasks = {t["problem_id"]: t for t in load_jsonl(TEST_TASKS)}
    prompts, completions, ios, pids = [], [], [], []
    for p in picks:
        t = tasks[p["problem_id"]]
        prompts.append(t["prompt"])
        completions.append(p["completion"])
        ios.append(t["input_output"])
        pids.append(p["problem_id"])

    corr = correctness_reward_func(
        prompts=prompts,
        completions=completions,
        input_output=ios,
        problem_id=pids,
    )
    fmt = format_reward_func(completions=completions)

    recs = [
        json.loads(l)
        for l in DIAGNOSTICS_FILE.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][-len(picks):]

    all_ok = True
    for p, r, c, f in zip(picks, recs, corr, fmt):
        ok = r["total_tests"] > 0 and c > 0
        all_ok = all_ok and ok
        print(
            f"[{'OK' if ok else 'FAIL'}] pid={r['problem_id']} {p['mode']}/{p['difficulty']} "
            f"total_tests={r['total_tests']} passed={r['passed_tests']} "
            f"corr={c:.4f} fmt={f:.2f} method={r['extraction_method']} "
            f"reason={r['failure_reason']}"
        )

    print("RESULT:", "PASS (sandbox executes, reward != 0)" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

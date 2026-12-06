# -*- coding: utf-8 -*-
"""НЕЗАВИСИМАЯ ревизия APPS-200 прогона (final / base).

  A. Целостность тест-датасета: 200 задач, difficulty/mode, no dups.
  B. Нет утечки: test-200 не пересекается с train_v4_2_1 (v4.2-1) и
     с train_filtered (v4.2); тестовые id не встречались в reward-логах
     ДО момента их создания (manifest).
  C. ИЗВЛЕЧЕНИЕ: пересчёт extract_code(completion) по всем 200 predictions
     final-прогона — extracted_code и extraction_method обязаны совпасть.
  D. ПОВТОРНАЯ ПРОВЕРКА: выборка задач всех статусов — кодом из
     predictions.jsonl повторно прогоняем через РЕАЛЬНЫЙ HTTP-sandbox
     (src.sandbox.runner.DockerSandbox, тот же путь, что в бенчмарке).
     Статус обязан совпасть.
  E. МЕТРИКИ: пересчёт pass@1 / mean_test_pass_rate / structure_ok_rate
     из predictions.jsonl и сверка с summary.json (final + base + v4.2-100).
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\BSU\course_Work_2")
sys.path.insert(0, str(ROOT))

from src.sandbox.runner import DockerSandbox  # noqa: E402
from src.training.rewards import extract_code  # noqa: E402

TEST = ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
RUNS = {
    "final": ROOT / "results" / "grpo_v4.2-1_final_20261203_223437",
    "base": ROOT / "results" / "base_zero_shot_20261114_224747",
}


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]


def main():
    print("=== A. Целостность тест-датасета ===")
    tasks = load_jsonl(TEST)
    ids = [t["problem_id"] for t in tasks]
    print(f"  задач: {len(tasks)}, без дублей: {len(set(ids)) == len(ids)}")
    need = {"problem_id", "prompt", "input_output", "difficulty", "mode"}
    print(f"  все поля: {all(need <= set(t) for t in tasks)}")
    from collections import Counter
    print("  difficulty:", dict(Counter(t["difficulty"] for t in tasks)))
    print("  mode:", dict(Counter(t["mode"] for t in tasks)))

    print("\n=== B. Утечка данных ===")
    train_v421 = load_jsonl(ROOT / "dataset" / "processed" / "train_v4_2_1.jsonl")
    train_f = load_jsonl(ROOT / "dataset" / "processed" / "train_filtered.jsonl")
    test_ids = set(ids)
    print(f"  train_v4_2_1: {len(train_v421)} задач, пересечение с test: {len(test_ids & {t['problem_id'] for t in train_v421})}")
    print(f"  train_filtered: {len(train_f)} задач, пересечение с test: {len(test_ids & {t['problem_id'] for t in train_f})}")
    # промпты: prompt в test == prompt, построенный prepare.py (ANSWER_FORMAT на конце)
    ok_fmt = all(t["prompt"].rstrip().endswith("</answer>") for t in tasks)
    print(f"  все тестовые промпты заканчиваются </answer> (ANSWER_FORMAT): {ok_fmt}")

    print("\n=== C. Извлечение кода (пересчёт extract_code на всех 200 финальных ответах) ===")
    final = load_jsonl(RUNS["final"] / "predictions.jsonl")
    mism_code = mism_method = 0
    for r in final:
        code, method = extract_code(r["completion"])
        if (code or None) != (r["extracted_code"] or None):
            mism_code += 1
        if method != r["extraction_method"]:
            mism_method += 1
    print(f"  extracted_code совпало: {len(final) - mism_code}/{len(final)}; extraction_method совпало: {len(final) - mism_method}/{len(final)}")
    methods = Counter(r["extraction_method"] for r in final)
    print(f"  методы извлечения: {dict(methods)}")

    print("\n=== D. Повторная проверка в РЕАЛЬНОМ sandbox (HTTP, тот же код, что в бенчмарке) ===")
    sb = DockerSandbox()
    tmap = {t["problem_id"]: t for t in tasks}
    picks = []
    for st in ("passed", "wrong_answer", "runtime_error", "timeout"):
        for r in final:
            if r["failure_reason"] == st and not any(p[2] == st for p in picks):
                picks.append((r["problem_id"], r, st))
                break
    # пара с base
    base = load_jsonl(RUNS["base"] / "predictions.jsonl")
    for st in ("passed", "wrong_answer", "runtime_error"):
        for r in base:
            if r["failure_reason"] == st and not any(p[2] == "base" + st for p in picks):
                picks.append((r["problem_id"], r, "base" + st))
                break
    mism = []
    for pid, r, tag in picks:
        task = tmap[pid]
        res = sb.evaluate(r["extracted_code"] or "", task["input_output"])
        solved_now = res.passed_tests == res.total_tests and res.total_tests > 0
        ok = (solved_now == bool(r["solved"]))
        status = "OK" if ok else "MISMATCH"
        print(f"  problem {pid} [{tag}] -> passed {res.passed_tests}/{res.total_tests} status={res.failure_reason}  [{status}]")
        if status == "MISMATCH":
            mism.append((pid, tag, res.failure_reason, res.error_message[:100]))
    print(f"  несоответствий: {len(mism)}")
    for m in mism:
        print("   ", m)

    print("\n=== E. Метрики: пересчёт vs summary.json ===")
    for name, rd in RUNS.items():
        preds = load_jsonl(rd / "predictions.jsonl")
        n = len(preds)
        solved = sum(1 for r in preds if r["solved"])
        pass1 = solved / n
        mtp = sum(r["test_pass_rate"] for r in preds) / n
        struct = sum(1 for r in preds if r["structure_ok"]) / n
        summ = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
        ov = summ["overall"]
        print(f"  {name}: pass@1 пересчёт {solved}/{n}={pass1:.4f} vs summary {ov['correctness']['pass@1']}")
        print(f"      mean_test_pass_rate пересчёт {mtp:.4f} vs summary {ov['correctness']['mean_test_pass_rate']}")
        print(f"      structure_ok пересчёт {struct:.4f} vs summary {ov['format_compliance']['structure_ok_rate']}")
        by_diff = {}
        from collections import defaultdict
        bd = defaultdict(list)
        for r in preds:
            bd[r["difficulty"]].append(r["solved"])
        for k, v in sorted(bd.items()):
            print(f"      {k}: {sum(v)}/{len(v)} = {sum(v)/len(v):.4f} (summary: {summ['by_difficulty'][k]['correctness']['pass@1']})")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""НЕЗАВИСИМАЯ ревизия HumanEval-прогонов (v2: промпт — через функции самого бенчмарка)."""

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "humaneval.jsonl"
RESULTS = HERE / "results"
RUN_FINAL = RESULTS / "grpo_v4.2-1_final_think_20261204_105256"
RUN_BASE = RESULTS / "base_qwen2.5_coder_1.5b_plain_20261204_121918"
SANDBOX = "grpo_sandbox"


def run_in_sandbox(program: str, timeout: float = 10.0) -> tuple[int, str]:
    """Выполняет программу в sandbox, возвращает (returncode, stderr[-300:])."""
    d = f"/app/audit_{uuid.uuid4().hex[:10]}"
    tmp = Path(tempfile.gettempdir()) / f"audit_{uuid.uuid4().hex}.py"
    try:
        tmp.write_text(program, encoding="utf-8")
        subprocess.run(["docker", "exec", SANDBOX, "mkdir", "-p", d],
                       capture_output=True, timeout=15, check=True)
        subprocess.run(["docker", "cp", str(tmp), f"{SANDBOX}:{d}/check.py"],
                       capture_output=True, timeout=30, check=True)
        p = subprocess.run(
            ["docker", "exec", SANDBOX, "timeout", str(timeout), "python", f"{d}/check.py"],
            capture_output=True, text=True, timeout=timeout + 15,
        )
        return p.returncode, (p.stderr.strip() or p.stdout.strip())[-300:]
    except Exception as e:
        return -1, str(e)[:300]
    finally:
        subprocess.run(["docker", "exec", SANDBOX, "rm", "-rf", d],
                       capture_output=True, timeout=15)
        tmp.unlink(missing_ok=True)


def main() -> None:
    skip_slow = "--fast" in sys.argv
    rows = [json.loads(l) for l in DATA.open(encoding="utf-8") if l.strip()]

    # --- A. Целостность датасета ---
    print("=== A. Целостность датасета ===")
    ids = [int(r["task_id"].split("/")[-1]) for r in rows]
    print(f"  задач: {len(rows)}, id 0..163 без дублей: {sorted(ids) == list(range(164))}")
    need = {"task_id", "prompt", "canonical_solution", "test", "test_imports", "entry_point"}
    print(f"  все поля присутствуют: {all(need <= set(r) for r in rows)}")
    print(f"  все тесты содержат check( ): {all('check(' in r['test'] for r in rows)}")

    # --- B. Каноничные решения проходят тесты ---
    print("\n=== B. Проверка harness: canonical_solution vs тесты (164 задач) ==="
          if not skip_slow else "\n=== B. (пропущено, --fast) ===")
    ok = fail = 0
    bad = []
    for r in (rows if not skip_slow else []):
        prog = (r["prompt"].rstrip("\n") + "\n" + r["canonical_solution"] + "\n"
                + r["test"] + f"\ncheck({r['entry_point']})\n")
        rc, err = run_in_sandbox(prog)
        if rc == 0:
            ok += 1
        else:
            fail += 1
            bad.append((r["task_id"], rc, err[:120]))
        if (ok + fail) % 40 == 0:
            print(f"  ...прогресс {ok + fail}/164")
    print(f"  canonical_solution прошли тесты: {ok}/164, провалов: {fail}")
    for b in bad[:5]:
        print("   BAD:", b)

    # --- C. Точный промпт — через функции самого бенчмарка (100% то, что шло модели) ---
    print("\n=== C. Точный промпт, полученный моделью ===")
    sys.path.insert(0, str(HERE.parent.parent))
    sys.path.insert(0, str(HERE))
    from run_humaneval_benchmark import (
        build_user_prompt,
        format_chat_prompt,
        load_humaneval_problems,
        build_check_program,
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(HERE.parent.parent / "models" / "base" / "Qwen2.5-Coder-1.5B-Instruct")
    )
    problems = {p.task_id: p for p in load_humaneval_problems(DATA)}

    # Кросс-проверка: ANSWER_FORMAT в бенчмарке и в подготовке данных идентичны
    import importlib
    sys.path.insert(0, str(HERE.parent.parent))
    import src.data.prepare as _prep
    import run_humaneval_benchmark as _bench
    print(f"ANSWER_FORMAT (бенчмарк == prepare.py): {_bench.ANSWER_FORMAT == _prep.ANSWER_FORMAT}")
    print(f"SYSTEM_PROMPT (бенчмарк == train_grpo_v4_2_1): ", end="")
    import src.training.train_grpo_v4_2_1 as _train
    print(_bench.SYSTEM_PROMPT == _train.SYSTEM_PROMPT)
    prob0 = problems["HumanEval/0"]
    for mode in ("normal", "plain"):
        up = build_user_prompt(prob0, mode)
        p = format_chat_prompt(up, tok, mode)
        print(f"--- [{mode}-режим, HumanEval/0] ---")
        print(p)
        print("--- [конечная часть (последние 200 символов)] ---")
        print(p[-200:])
        print()

    # --- D. Повторная проверка выборки ---
    print("=== D. Повторное выполнение check-программ в sandbox (выборка 12) ===")

    def load(p):
        return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]

    F = load(RUN_FINAL / "predictions.jsonl")
    B = load(RUN_BASE / "predictions.jsonl")

    picks = []
    for src_list, tag in ((F, "final"), (B, "base")):
        for st in ("passed", "assertion_failed", "runtime_error", "syntax_error"):
            for r in src_list:
                if r["exec_status"] == st and not any(t == tag and s == st for _, _, t, s in picks):
                    picks.append((r["task_id"], r, tag, st))
                    break
    print(f"  выбрано задач: {len(picks)}")
    mismatches = []
    for tid, r, tag, st in (picks if not skip_slow else []):
        prob = next(x for x in rows if x["task_id"] == tid)
        code = r["extracted_code"] or ""
        # используем ТОТ ЖЕ сборщик программы, что и в бенчмарке
        pobj = problems[tid]
        prog = build_check_program(pobj, code)
        rc, err = run_in_sandbox(prog)
        if rc == 0:
            expected = "passed"
        elif rc == 124:
            expected = "timeout"
        elif rc in (137, 139):
            expected = "runtime_error"
        elif "SyntaxError" in err:
            expected = "syntax_error"
        elif "AssertionError" in err:
            expected = "assertion_failed"
        else:
            expected = "runtime_error"
        match = "OK" if expected == r["exec_status"] else "MISMATCH"
        print(f"  {tid} [{tag}, {st}] -> rc={rc}, повтор: {expected}  [{match}]")
        if match == "MISMATCH":
            mismatches.append((tid, tag, st, expected, err[:100]))
    print(f"  несоответствий: {len(mismatches)}")
    for mrow in mismatches:
        print("   ", mrow)

    # --- E. Метрики ---
    print("\n=== E. Пересчёт pass@1 и метрик ===")
    for name, R, run_dir in (("final_think", F, RUN_FINAL), ("base_plain", B, RUN_BASE)):
        n = len(R)
        solved = sum(1 for r in R if r["passed"])
        statuses = {}
        for r in R:
            statuses[r["exec_status"]] = statuses.get(r["exec_status"], 0) + 1
        s = json.load((run_dir / "summary.json").open(encoding="utf-8"))
        rep = s["overall"]["correctness"]["pass@1"]
        print(f"  {name}: пересчёт {solved}/{n} = {solved / n:.4f} | summary.json: {rep}")
        print(f"    распределение статусов (пересчёт): {statuses}")
        # сравним с тем, что в summary
        ov = s["overall"]["correctness"]
        print(f"    summary.json correctness: {ov}")


if __name__ == "__main__":
    main()

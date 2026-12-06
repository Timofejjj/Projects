# -*- coding: utf-8 -*-
"""Пересчёт extract_code_plain на всех HumanEval predictions (final + base)."""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\BSU\course_Work_2")
sys.path.insert(0, str(ROOT / "benchmarks" / "humaneval"))
from run_humaneval_benchmark import extract_code_plain  # noqa: E402

RUNS = {
    "final_think": ROOT / "benchmarks" / "humaneval" / "results" / "grpo_v4.2-1_final_think_20261204_105256",
    "base_plain": ROOT / "benchmarks" / "humaneval" / "results" / "base_qwen2.5_coder_1.5b_plain_20261204_121918",
}

for name, rd in RUNS.items():
    rows = [json.loads(l) for l in (rd / "predictions.jsonl").open(encoding="utf-8") if l.strip()]
    mism_code = mism_status = 0
    no_code = 0
    for r in rows:
        code, reason = extract_code_plain(r["completion"])
        if (code or None) != (r["extracted_code"] or None):
            mism_code += 1
        if (reason or None) != (r.get("extraction_method") or None):
            mism_status += 1
        if not code:
            no_code += 1
    print(f"{name}: {len(rows)} rows; extracted_code совпало {len(rows)-mism_code}/{len(rows)}; "
          f"reason совпал {len(rows)-mism_status}/{len(rows)}; без кода: {no_code}")

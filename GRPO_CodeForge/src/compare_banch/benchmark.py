"""Скрипт оценки (бенчмарка) одной модели на отложенном тестовом наборе задач.

При каждом запуске создаёт новую папку в `results/<run_name>_<timestamp>/`
и сохраняет:
- `summary.json`      — полные агрегированные метрики и конфигурацию прогона;
- `report.md`         — человекочитаемый отчёт с таблицами для курсовой работы;
- `per_problem.csv`   — сводная таблица по каждой задаче;
- `predictions.jsonl` — детальные сгенерированные ответы, код, ошибки и метрики.

Оценка исполнения кода выполняется безопасно через локальный Docker-сервис
`src.sandbox.runner.DockerSandbox`. Статические метрики качества кода
(Cyclomatic Complexity, Maintainability Index, SLOC) вычисляются библиотекой `radon`.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from radon.complexity import cc_visit
from radon.metrics import mi_visit
from radon.raw import analyze as radon_raw_analyze
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from tabulate import tabulate
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Добавляем корень проекта в sys.path, чтобы скрипт работал при любом способе запуска
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.loader import BASE_MODEL_PATH
from src.sandbox.runner import DockerSandbox, ExecutionResult
from src.training.rewards import extract_code, validate_format_components

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
console = Console()

DEFAULT_DATASET_PATH: Path = PROJECT_ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
RESULTS_ROOT_DIR: Path = PROJECT_ROOT / "results"
SYSTEM_PROMPT: str = (
    "You are an expert Python programmer. Follow the required output format exactly."
)
EMPTY_THINK_PREFIX: str = "<think>\n\n</think>\n<answer>\n"


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchmarkProblem:
    """Одна тестовая задача из test_tasks.jsonl."""

    problem_id: int
    prompt: str
    input_output: str
    difficulty: str
    mode: str


@dataclass(frozen=True, slots=True)
class StaticCodeMetrics:
    """Статические метрики качества кода (библиотека radon + AST)."""

    syntax_valid: bool
    sloc: int | None
    lloc: int | None
    comments: int | None
    avg_cyclomatic_complexity: float | None
    max_cyclomatic_complexity: int | None
    maintainability_index: float | None


@dataclass(frozen=True, slots=True)
class SampleEvaluation:
    """Полный результат одной попытки генерации для конкретной задачи."""

    problem_id: int
    sample_idx: int
    difficulty: str
    mode: str
    prompt_tokens: int
    generated_tokens: int
    was_truncated: bool
    generation_time_sec: float
    completion: str
    think_chars: int
    extracted_code: str | None
    extraction_method: str
    structure_ok: bool
    code_ok: bool
    clean_end_ok: bool
    passed_tests: int
    total_tests: int
    test_pass_rate: float
    solved: bool
    failure_reason: str
    error_message: str
    execution_time_sec: float
    static_metrics: StaticCodeMetrics


# ---------------------------------------------------------------------------
# Вспомогательные функции: CLI, датасет, промпты, статический анализ, pass@k
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Бенчмарк модели генерации кода (Base или LoRA-адаптер) на тестовом наборе."
    )
    parser.add_argument(
        "--base-model-path",
        type=Path,
        default=BASE_MODEL_PATH,
        help="Путь к базовой модели (по умолчанию из src.core.loader).",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Путь к LoRA-адаптеру или чекпоинту. Если не указан — тестируется базовая модель.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Путь к тестовому JSONL-файлу.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Имя запуска для папки в results/ (если не указано, формируется автоматически).",
    )
    parser.add_argument(
        "--num-samples",
        "-n",
        type=int,
        default=1,
        help="Число генераций на одну задачу (1 для быстрого pass@1; >=4 для pass@1 и pass@k).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Температура сэмплирования (0.0 = детерминированный greedy decoding для n=1).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p (применяется при temperature > 0).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Максимальное число новых токенов в ответе.",
    )
    parser.add_argument(
        "--think-mode",
        choices=["normal", "empty"],
        default="normal",
        help=(
            "Режим рассуждения: 'normal' — обычная генерация; "
            "'empty' — принудительно пустой блок <think></think> для проверки пользы рассуждений."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить прогон первыми N задачами (удобно для быстрого теста).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed генератора случайных чисел PyTorch.",
    )
    return parser.parse_args()


def load_test_problems(dataset_path: Path, limit: int | None = None) -> list[BenchmarkProblem]:
    """Загружает тестовые задачи из JSONL-файла."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Тестовый датасет не найден: {dataset_path}\n"
            "Сначала запустите prepare_test_dataset_for_bench.py."
        )

    problems: list[BenchmarkProblem] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item: dict[str, Any] = json.loads(stripped)
            problems.append(
                BenchmarkProblem(
                    problem_id=int(item["problem_id"]),
                    prompt=str(item["prompt"]),
                    input_output=str(item["input_output"]),
                    difficulty=str(item.get("difficulty", "unknown")),
                    mode=str(item.get("mode", "unknown")),
                )
            )
            if limit is not None and len(problems) >= limit:
                break

    if not problems:
        raise ValueError(f"Тестовый датасет пуст: {dataset_path}")
    return problems


def format_chat_prompt(
    raw_prompt: str,
    tokenizer: AutoTokenizer,
    think_mode: str,
) -> str:
    """Форматирует промпт из датасета как есть в ChatML-шаблон Qwen2.5-Instruct."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": raw_prompt},
    ]
    formatted: str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if think_mode == "empty":
        formatted += EMPTY_THINK_PREFIX
    return formatted


def extract_think_length(completion: str) -> int:
    """Возвращает длину текста внутри тегов <think>...</think> в символах."""
    start = completion.find("<think>")
    end = completion.find("</think>")
    if start != -1 and end != -1 and start < end:
        return len(completion[start + 7 : end].strip())
    return 0


def analyze_static_code_quality(code: str | None) -> StaticCodeMetrics:
    """Вычисляет статические метрики Python-кода с помощью AST и библиотеки `radon`."""
    if not code or not code.strip():
        return StaticCodeMetrics(False, None, None, None, None, None, None)

    try:
        ast.parse(code)
    except SyntaxError:
        return StaticCodeMetrics(False, None, None, None, None, None, None)

    try:
        raw = radon_raw_analyze(code)
        blocks = cc_visit(code)
        if blocks:
            complexities = [b.complexity for b in blocks]
            avg_cc = round(sum(complexities) / len(complexities), 3)
            max_cc = max(complexities)
        else:
            # Линейный скрипт без функций/классов (stdin-режим) имеет сложность 1
            avg_cc = 1.0
            max_cc = 1

        mi_score = round(float(mi_visit(code, multi=True)), 2)
        return StaticCodeMetrics(
            syntax_valid=True,
            sloc=int(raw.sloc),
            lloc=int(raw.lloc),
            comments=int(raw.comments),
            avg_cyclomatic_complexity=avg_cc,
            max_cyclomatic_complexity=max_cc,
            maintainability_index=mi_score,
        )
    except Exception:
        return StaticCodeMetrics(True, None, None, None, None, None, None)


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Точная несмещённая оценка pass@k (Chen et al., 2021)."""
    if num_samples < k:
        raise ValueError(f"num_samples ({num_samples}) должно быть >= k ({k})")
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)


def safe_mean(values: list[float | int]) -> float | None:
    """Безопасное среднее (возвращает None для пустых списков)."""
    if not values:
        return None
    return round(sum(values) / len(values), 4)


# ---------------------------------------------------------------------------
# Загрузка модели и генерация
# ---------------------------------------------------------------------------


def load_model_for_eval(
    base_model_path: Path,
    adapter_path: Path | None,
) -> tuple[Any, AutoTokenizer]:
    """Загружает базовую модель в 4-bit NF4 и (опционально) подключает LoRA-адаптер."""
    if not base_model_path.exists():
        raise FileNotFoundError(f"Базовая модель не найдена: {base_model_path}")
    if adapter_path is not None and not adapter_path.exists():
        raise FileNotFoundError(f"Адаптер не найден: {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model, tokenizer


def generate_single_completion(
    model: Any,
    tokenizer: AutoTokenizer,
    formatted_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, int, int, bool, float]:
    """Генерирует один ответ и возвращает текст, числа токенов, флаг обрезки и время."""
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    prompt_len = int(inputs.input_ids.shape[1])

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    elapsed = round(time.perf_counter() - start_time, 3)

    generated_ids = outputs[0][prompt_len:]
    gen_len = int(generated_ids.shape[0])
    was_truncated = gen_len >= max_new_tokens
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text, prompt_len, gen_len, was_truncated, elapsed


# ---------------------------------------------------------------------------
# Агрегация метрик и сохранение отчётов
# ---------------------------------------------------------------------------


def compute_group_metrics(
    samples: list[SampleEvaluation],
    num_samples_per_problem: int,
) -> dict[str, Any]:
    """Считает полный набор агрегированных метрик для заданного подмножества ответов."""
    if not samples:
        return {}

    by_problem: dict[int, list[SampleEvaluation]] = defaultdict(list)
    for s in samples:
        by_problem[s.problem_id].append(s)

    n_problems = len(by_problem)
    n_samples = len(samples)

    # Определяем k для pass@k (всегда pass@1, плюс pass@N если N > 1)
    k_values = [1]
    if num_samples_per_problem > 1:
        k_values.append(num_samples_per_problem)

    pass_at_k: dict[str, float] = {}
    for k in k_values:
        scores = [
            estimate_pass_at_k(
                num_samples=len(prob_samples),
                num_correct=sum(1 for x in prob_samples if x.solved),
                k=k,
            )
            for prob_samples in by_problem.values()
        ]
        pass_at_k[f"pass@{k}"] = round(sum(scores) / len(scores), 4)

    solved_samples = [s for s in samples if s.solved]
    valid_static = [s.static_metrics for s in samples if s.static_metrics.syntax_valid]
    solved_static = [s.static_metrics for s in solved_samples if s.static_metrics.syntax_valid]

    return {
        "num_problems": n_problems,
        "num_total_samples": n_samples,
        "correctness": {
            **pass_at_k,
            "mean_test_pass_rate": safe_mean([s.test_pass_rate for s in samples]),
            "syntax_valid_rate": safe_mean([1 if s.static_metrics.syntax_valid else 0 for s in samples]),
            "code_extracted_rate": safe_mean([1 if s.extracted_code is not None else 0 for s in samples]),
        },
        "format_compliance": {
            "structure_ok_rate": safe_mean([1 if s.structure_ok else 0 for s in samples]),
            "code_block_ok_rate": safe_mean([1 if s.code_ok else 0 for s in samples]),
            "clean_end_ok_rate": safe_mean([1 if s.clean_end_ok else 0 for s in samples]),
            "truncation_rate": safe_mean([1 if s.was_truncated else 0 for s in samples]),
        },
        "code_quality_radon_all_valid": {
            "avg_cyclomatic_complexity": safe_mean(
                [m.avg_cyclomatic_complexity for m in valid_static if m.avg_cyclomatic_complexity is not None]
            ),
            "max_cyclomatic_complexity_mean": safe_mean(
                [m.max_cyclomatic_complexity for m in valid_static if m.max_cyclomatic_complexity is not None]
            ),
            "avg_maintainability_index": safe_mean(
                [m.maintainability_index for m in valid_static if m.maintainability_index is not None]
            ),
            "avg_sloc": safe_mean([m.sloc for m in valid_static if m.sloc is not None]),
        },
        "code_quality_radon_solved_only": {
            "avg_cyclomatic_complexity": safe_mean(
                [m.avg_cyclomatic_complexity for m in solved_static if m.avg_cyclomatic_complexity is not None]
            ),
            "avg_maintainability_index": safe_mean(
                [m.maintainability_index for m in solved_static if m.maintainability_index is not None]
            ),
            "avg_sloc": safe_mean([m.sloc for m in solved_static if m.sloc is not None]),
        },
        "efficiency": {
            "avg_generated_tokens": safe_mean([s.generated_tokens for s in samples]),
            "avg_think_chars": safe_mean([s.think_chars for s in samples]),
            "avg_generation_time_sec": safe_mean([s.generation_time_sec for s in samples]),
            "avg_execution_time_sec": safe_mean([s.execution_time_sec for s in samples]),
        },
        "failure_reasons": dict(sorted(Counter(s.failure_reason for s in samples).items())),
    }


def build_summary_payload(
    config: dict[str, Any],
    samples: list[SampleEvaluation],
    num_samples: int,
    total_wall_time_sec: float,
) -> dict[str, Any]:
    """Формирует полный итоговый JSON с общей и стратифицированной статистикой."""
    by_difficulty: dict[str, list[SampleEvaluation]] = defaultdict(list)
    by_mode: dict[str, list[SampleEvaluation]] = defaultdict(list)
    for s in samples:
        by_difficulty[s.difficulty].append(s)
        by_mode[s.mode].append(s)

    return {
        "config": config,
        "total_wall_time_sec": round(total_wall_time_sec, 2),
        "overall": compute_group_metrics(samples, num_samples),
        "by_difficulty": {
            diff: compute_group_metrics(group, num_samples)
            for diff, group in sorted(by_difficulty.items())
        },
        "by_mode": {
            mode: compute_group_metrics(group, num_samples)
            for mode, group in sorted(by_mode.items())
        },
    }


def _pct(val: float | None) -> str:
    """Форматирует долю 0..1 в проценты для таблиц."""
    return f"{val * 100:.2f}%" if val is not None else "-"


def _num(val: float | None, digits: int = 2) -> str:
    """Форматирует число или возвращает '-'."""
    return f"{val:.{digits}f}" if val is not None else "-"


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Генерирует красивый читаемый Markdown-отчёт (`report.md`)."""
    cfg = summary["config"]
    ov = summary["overall"]
    corr = ov["correctness"]
    fmt = ov["format_compliance"]
    rad_all = ov["code_quality_radon_all_valid"]
    rad_ok = ov["code_quality_radon_solved_only"]
    eff = ov["efficiency"]

    lines: list[str] = [
        f"# Benchmark Report: `{cfg['run_name']}`",
        "",
        "## 1. Конфигурация запуска",
        "",
        f"- **Дата:** {cfg['timestamp']}",
        f"- **Базовая модель:** `{cfg['base_model_path']}`",
        f"- **Адаптер (LoRA):** `{cfg['adapter_path'] or 'Нет (Zero-Shot Base)'}`",
        f"- **Датасет:** `{cfg['dataset_path']}` ({ov['num_problems']} задач × {cfg['num_samples']} попыток)",
        f"- **Режим `<think>`:** `{cfg['think_mode']}`",
        f"- **Параметры генерации:** `temperature={cfg['temperature']}`, `top_p={cfg['top_p']}`, `max_new_tokens={cfg['max_new_tokens']}`",
        f"- **Общее время прогона:** {summary['total_wall_time_sec']} сек",
        "",
        "## 2. Основные метрики",
        "",
    ]

    main_rows = [[k, _pct(v)] for k, v in corr.items() if k.startswith("pass@")]
    main_rows.extend([
        ["Mean Test Pass Rate", _pct(corr["mean_test_pass_rate"])],
        ["Syntax Valid Rate (AST)", _pct(corr["syntax_valid_rate"])],
        ["Code Extracted Rate", _pct(corr["code_extracted_rate"])],
        ["Structure OK (<think>/<answer>)", _pct(fmt["structure_ok_rate"])],
        ["Markdown Code Block OK", _pct(fmt["code_block_ok_rate"])],
        ["Clean End OK", _pct(fmt["clean_end_ok_rate"])],
        ["Truncation Rate (hit max_tokens)", _pct(fmt["truncation_rate"])],
    ])
    lines.append(tabulate(main_rows, headers=["Метрика", "Значение"], tablefmt="github"))

    lines.extend([
        "",
        "## 3. Качество кода (Radon) и эффективность генерации",
        "",
    ])
    quality_rows = [
        ["Avg Cyclomatic Complexity (все валидные)", _num(rad_all["avg_cyclomatic_complexity"])],
        ["Avg Maintainability Index (все валидные, 0..100)", _num(rad_all["avg_maintainability_index"])],
        ["Avg SLOC (все валидные)", _num(rad_all["avg_sloc"])],
        ["Avg Cyclomatic Complexity (только решённые)", _num(rad_ok["avg_cyclomatic_complexity"])],
        ["Avg Maintainability Index (только решённые)", _num(rad_ok["avg_maintainability_index"])],
        ["Avg SLOC (только решённые)", _num(rad_ok["avg_sloc"])],
        ["Средняя длина генерации (токены)", _num(eff["avg_generated_tokens"], 1)],
        ["Средняя длина <think> (символы)", _num(eff["avg_think_chars"], 1)],
        ["Среднее время генерации (сек/ответ)", _num(eff["avg_generation_time_sec"], 2)],
        ["Среднее время тестов в Docker (сек/ответ)", _num(eff["avg_execution_time_sec"], 3)],
    ]
    lines.append(tabulate(quality_rows, headers=["Показатель", "Значение"], tablefmt="github"))

    lines.extend(["", "## 4. Разбивка по сложности (`difficulty`)", ""])
    diff_rows = []
    for diff, data in summary["by_difficulty"].items():
        c = data["correctness"]
        f_m = data["format_compliance"]
        diff_rows.append([
            diff,
            data["num_problems"],
            _pct(c.get("pass@1")),
            _pct(c["mean_test_pass_rate"]),
            _pct(f_m["structure_ok_rate"]),
        ])
    lines.append(
        tabulate(
            diff_rows,
            headers=["Difficulty", "Задач", "pass@1", "Test Pass Rate", "Structure OK"],
            tablefmt="github",
        )
    )

    lines.extend(["", "## 5. Разбивка по типу ввода (`mode`)", ""])
    mode_rows = []
    for mode, data in summary["by_mode"].items():
        c = data["correctness"]
        f_m = data["format_compliance"]
        mode_rows.append([
            mode,
            data["num_problems"],
            _pct(c.get("pass@1")),
            _pct(c["mean_test_pass_rate"]),
            _pct(f_m["structure_ok_rate"]),
        ])
    lines.append(
        tabulate(
            mode_rows,
            headers=["Mode", "Задач", "pass@1", "Test Pass Rate", "Structure OK"],
            tablefmt="github",
        )
    )

    lines.extend(["", "## 6. Причины завершения / ошибок (`failure_reasons`)", ""])
    fail_rows = [
        [reason, count, _pct(count / ov["num_total_samples"])]
        for reason, count in ov["failure_reasons"].items()
    ]
    lines.append(tabulate(fail_rows, headers=["Статус", "Количество", "Доля"], tablefmt="github"))
    lines.append("")
    return "\n".join(lines)


def save_outputs(
    run_dir: Path,
    summary: dict[str, Any],
    samples: list[SampleEvaluation],
) -> None:
    """Сохраняет все артефакты бенчмарка в уникальную папку в results/."""
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Итоговый JSON
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 2. Красивый Markdown-отчёт
    report_md = build_markdown_report(summary)
    with (run_dir / "report.md").open("w", encoding="utf-8") as f:
        f.write(report_md)

    # 3. Полные детальные предсказания в JSONL
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    # 4. Плоская таблица CSV для анализа в Excel / pandas
    fieldnames = [
        "problem_id",
        "sample_idx",
        "difficulty",
        "mode",
        "solved",
        "passed_tests",
        "total_tests",
        "test_pass_rate",
        "failure_reason",
        "structure_ok",
        "code_ok",
        "clean_end_ok",
        "was_truncated",
        "syntax_valid",
        "avg_cyclomatic_complexity",
        "maintainability_index",
        "sloc",
        "generated_tokens",
        "think_chars",
        "generation_time_sec",
        "execution_time_sec",
    ]
    with (run_dir / "per_problem.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            writer.writerow({
                "problem_id": s.problem_id,
                "sample_idx": s.sample_idx,
                "difficulty": s.difficulty,
                "mode": s.mode,
                "solved": s.solved,
                "passed_tests": s.passed_tests,
                "total_tests": s.total_tests,
                "test_pass_rate": s.test_pass_rate,
                "failure_reason": s.failure_reason,
                "structure_ok": s.structure_ok,
                "code_ok": s.code_ok,
                "clean_end_ok": s.clean_end_ok,
                "was_truncated": s.was_truncated,
                "syntax_valid": s.static_metrics.syntax_valid,
                "avg_cyclomatic_complexity": s.static_metrics.avg_cyclomatic_complexity,
                "maintainability_index": s.static_metrics.maintainability_index,
                "sloc": s.static_metrics.sloc,
                "generated_tokens": s.generated_tokens,
                "think_chars": s.think_chars,
                "generation_time_sec": s.generation_time_sec,
                "execution_time_sec": s.execution_time_sec,
            })


def print_console_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    """Выводит красивую итоговую таблицу в терминал через rich."""
    ov = summary["overall"]
    corr = ov["correctness"]
    fmt = ov["format_compliance"]
    rad = ov["code_quality_radon_all_valid"]

    table = Table(title=f"Результаты бенчмарка: {summary['config']['run_name']}", show_lines=True)
    table.add_column("Метрика", style="cyan", no_wrap=True)
    table.add_column("Значение", style="bold green", justify="right")

    for k, v in corr.items():
        if k.startswith("pass@"):
            table.add_row(k, _pct(v))
    table.add_row("Mean Test Pass Rate", _pct(corr["mean_test_pass_rate"]))
    table.add_row("Syntax Valid (AST)", _pct(corr["syntax_valid_rate"]))
    table.add_row("Format: Structure OK", _pct(fmt["structure_ok_rate"]))
    table.add_row("Format: Code Block OK", _pct(fmt["code_block_ok_rate"]))
    table.add_row("Format: Clean End OK", _pct(fmt["clean_end_ok_rate"]))
    table.add_row("Truncated Rate", _pct(fmt["truncation_rate"]))
    table.add_row("Radon Avg CC (valid)", _num(rad["avg_cyclomatic_complexity"]))
    table.add_row("Radon Avg MI (valid)", _num(rad["avg_maintainability_index"]))
    table.add_row("Avg Gen Tokens", _num(ov["efficiency"]["avg_generated_tokens"], 1))

    console.print()
    console.print(table)
    console.print(
        Panel.fit(
            f"[bold]Отчёты сохранены в папку:[/bold]\n{run_dir}",
            border_style="green",
        )
    )


def resolve_run_name(args: argparse.Namespace) -> str:
    """Формирует понятное имя запуска, если пользователь не задал --run-name."""
    if args.run_name:
        return args.run_name.strip().replace(" ", "_")

    if args.adapter_path is None:
        base_name = "base_model"
    else:
        parts = args.adapter_path.resolve().parts
        tail = [p for p in parts[-2:] if p != "checkpoints"]
        base_name = "_".join(tail)

    if args.think_mode == "empty":
        base_name += "_empty_think"
    return base_name


def main() -> None:
    args = parse_args()

    if args.num_samples > 1 and args.temperature <= 0.0:
        raise ValueError(
            "При --num-samples > 1 необходима ненулевая температура (например, --temperature 0.7), "
            "иначе все попытки будут идентичными."
        )

    torch.manual_seed(args.seed)

    # 1. Сразу проверяем Docker-песочницу до долгой загрузки весов модели в VRAM
    console.print("[cyan]⏳ Проверка Docker-песочницы...[/cyan]")
    sandbox = DockerSandbox()

    # 2. Загружаем тестовый датасет
    problems = load_test_problems(args.dataset_path, limit=args.limit)

    # 3. Создаём уникальную папку запуска в results/
    run_name = resolve_run_name(args)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_ROOT_DIR / f"{run_name}_{timestamp}"

    console.print(
        Panel.fit(
            f"[bold]Запуск бенчмарка:[/bold] {run_name}\n"
            f"[bold]Модель:[/bold] {args.base_model_path.name}\n"
            f"[bold]Адаптер:[/bold] {args.adapter_path or 'Нет (Base Zero-Shot)'}\n"
            f"[bold]Задач:[/bold] {len(problems)} × {args.num_samples} попыток\n"
            f"[bold]Режим think:[/bold] {args.think_mode}\n"
            f"[bold]Папка результатов:[/bold] {run_dir}",
            title="Benchmark Config",
            border_style="blue",
        )
    )

    # 4. Загружаем модель в 4-bit
    console.print("[cyan]⏳ Загрузка модели в VRAM (4-bit)...[/cyan]")
    model, tokenizer = load_model_for_eval(args.base_model_path, args.adapter_path)

    # 5. Основной цикл оценки
    all_samples: list[SampleEvaluation] = []
    wall_start = time.perf_counter()
    total_iterations = len(problems) * args.num_samples

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        task_id = progress.add_task("Оценка модели...", total=total_iterations)

        for prob in problems:
            formatted_prompt = format_chat_prompt(
                raw_prompt=prob.prompt,
                tokenizer=tokenizer,
                think_mode=args.think_mode,
            )

            for sample_idx in range(args.num_samples):
                raw_text, prompt_len, gen_len, was_truncated, gen_time = generate_single_completion(
                    model=model,
                    tokenizer=tokenizer,
                    formatted_prompt=formatted_prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )

                # Если режим пустого <think>, восстанавливаем полный текст ответа для парсера
                full_completion = (
                    EMPTY_THINK_PREFIX + raw_text if args.think_mode == "empty" else raw_text
                )

                code, method = extract_code(full_completion)
                structure_ok, code_ok, clean_end_ok = validate_format_components(full_completion)
                static_metrics = analyze_static_code_quality(code)

                if not code:
                    exec_res = ExecutionResult(
                        passed_tests=0,
                        total_tests=0,
                        success_rate=0.0,
                        failure_reason=method,
                        error_message=f"Code extraction failed ({method})",
                        execution_time_sec=0.0,
                    )
                else:
                    exec_res = sandbox.evaluate(code, prob.input_output)

                solved = exec_res.total_tests > 0 and exec_res.passed_tests == exec_res.total_tests

                all_samples.append(
                    SampleEvaluation(
                        problem_id=prob.problem_id,
                        sample_idx=sample_idx,
                        difficulty=prob.difficulty,
                        mode=prob.mode,
                        prompt_tokens=prompt_len,
                        generated_tokens=gen_len,
                        was_truncated=was_truncated,
                        generation_time_sec=gen_time,
                        completion=full_completion,
                        think_chars=extract_think_length(full_completion),
                        extracted_code=code,
                        extraction_method=method,
                        structure_ok=structure_ok,
                        code_ok=code_ok,
                        clean_end_ok=clean_end_ok,
                        passed_tests=exec_res.passed_tests,
                        total_tests=exec_res.total_tests,
                        test_pass_rate=exec_res.success_rate,
                        solved=solved,
                        failure_reason=exec_res.failure_reason,
                        error_message=exec_res.error_message,
                        execution_time_sec=exec_res.execution_time_sec,
                        static_metrics=static_metrics,
                    )
                )
                progress.advance(task_id)

    total_wall_time = time.perf_counter() - wall_start

    config_dict = {
        "run_name": run_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model_path": str(args.base_model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "dataset_path": str(args.dataset_path),
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "think_mode": args.think_mode,
        "seed": args.seed,
        "limit": args.limit,
    }

    summary = build_summary_payload(
        config=config_dict,
        samples=all_samples,
        num_samples=args.num_samples,
        total_wall_time_sec=total_wall_time,
    )
    save_outputs(run_dir, summary, all_samples)
    print_console_summary(run_dir, summary)


if __name__ == "__main__":
    main()
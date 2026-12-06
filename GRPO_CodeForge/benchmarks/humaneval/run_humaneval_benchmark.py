"""Бенчмарк OpenAI HumanEval (164 задачи) для любой модели: base или LoRA-адаптер.

Часть второго бенчмарка курсовой работы (первый — APPS-тест из
`src/compare_banch/benchmark.py`). Позволяет сравнить качество кода
до/после GRPO-обучения на независимом внешнем наборе.

Протокол выполнения — официальный протокол HumanEval (Chen et al., 2021):
склейка `prompt + completion + test + check(entry_point)` и запуск в изоляции.
Изоляция: Docker-контейнер `grpo_sandbox` (python:3.11-slim) через
`docker cp` + `docker exec timeout ...`; если Docker недоступен —
локальный subprocess (с предупреждением, изоляция слабее).

Формат ответа модели тот же, что в обучении: think-теги + answer-тег
с markdown-блоком python (ANSWER_FORMAT из `src/data/prepare.py`).

Режимы think (аргумент --think-mode):
- ``normal`` (по умолчанию) — в промпте требование ANSWER_FORMAT,
  модель отвечает в формате <tool_call> + <answer>;
- ``empty`` — принудительно пустой блок think;
- ``plain`` — режим для необученной (base) модели: промпт БЕЗ
  требования think/answer-формата, код извлекается как первый
  markdown-блок ```python (или весь ответ, если блоков нет);
  format-метрики (structure/code_block/clean_end) не считаются.

При каждом запуске создаёт папку `results/<run_name>_<timestamp>/` и сохраняет:
- `summary.json`      — агрегированные метрики и конфигурация прогона;
- `report.md`         — человекочитаемый отчёт (таблицы, русский язык);
- `per_problem.csv`   — сводка по каждой задаче/попытке;
- `predictions.jsonl` — полные сгенерированные ответы, код, статусы.

Запуск (из корня проекта):
    .venv/Scripts/python.exe benchmarks/humaneval/run_humaneval_benchmark.py
    .venv/Scripts/python.exe benchmarks/humaneval/run_humaneval_benchmark.py --adapter-path experiments/grpo_v4.2/checkpoints/checkpoint-100
    .venv/Scripts/python.exe benchmarks/humaneval/run_humaneval_benchmark.py --adapter-path experiments/grpo_v4.2/checkpoints/checkpoint-100 --num-samples 4 --temperature 0.7
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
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

# Добавляем корень проекта в sys.path (скрипт работает из любого cwd)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.loader import BASE_MODEL_PATH
from src.training.rewards import extract_code, validate_format_components

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
console = Console()

BENCH_DIR: Path = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH: Path = BENCH_DIR / "data" / "humaneval.jsonl"
RESULTS_ROOT_DIR: Path = BENCH_DIR / "results"
SANDBOX_CONTAINER: str = "grpo_sandbox"
SYSTEM_PROMPT: str = (
    "You are an expert Python programmer. Follow the required output format exactly."
)
EMPTY_THINK_PREFIX: str = "<think>\n\n</think>\n<answer>\n"

# Тот же формат ответа, что при обучении (src/data/prepare.py)
ANSWER_FORMAT: str = (
    "You MUST respond using the EXACT format below. Do not add any extra text.\n\n"
    "Format:\n"
    "<think>\n"
    "Your step-by-step reasoning here.\n"
    "</think>\n"
    "<answer>\n"
    "```python\n"
    "# Your valid python code here\n"
    "```\n"
    "</answer>"
)


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HumanEvalProblem:
    """Одна задача HumanEval."""

    task_id: str
    prompt: str
    test: str
    test_imports: str
    entry_point: str


@dataclass(frozen=True, slots=True)
class StaticCodeMetrics:
    """Статические метрики качества кода (radon + AST)."""

    syntax_valid: bool
    sloc: int | None
    avg_cyclomatic_complexity: float | None
    maintainability_index: float | None


@dataclass(frozen=True, slots=True)
class SampleEvaluation:
    """Полный результат одной попытки генерации для конкретной задачи."""

    task_id: str
    sample_idx: int
    prompt_tokens: int
    generated_tokens: int
    was_truncated: bool
    generation_time_sec: float
    completion: str
    think_chars: int
    extracted_code: str | None
    extraction_method: str
    # В режиме 'plain' (base-модель без think-формата) метрики формата
    # не имеют смысла — для них записывается None.
    structure_ok: bool | None
    code_ok: bool | None
    clean_end_ok: bool | None
    passed: bool
    exec_status: str
    error_message: str
    execution_time_sec: float
    static_metrics: StaticCodeMetrics


# ---------------------------------------------------------------------------
# CLI, датасет, промпты
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Бенчмарк OpenAI HumanEval для Base-модели или LoRA-адаптера."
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
        help="Путь к LoRA-адаптеру/чекпоинту. Если не указан — базовая модель.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Путь к humaneval.jsonl (по умолчанию benchmarks/humaneval/data/humaneval.jsonl).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Имя запуска для папки в results/ (если не указано — формируется автоматически).",
    )
    parser.add_argument(
        "--num-samples",
        "-n",
        type=int,
        default=1,
        help="Число генераций на задачу (1 = pass@1; >=4 — можно считать pass@4).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Температура (0.0 = greedy, для n=1).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p (при temperature > 0).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Максимум новых токенов (по умолчанию 1024).",
    )
    parser.add_argument(
        "--think-mode",
        choices=["normal", "empty", "plain"],
        default="normal",
        help=(
            "Режим рассуждения: 'normal' — think/answer-формат как в обучении; "
            "'empty' — принудительно пустой блок think; "
            "'plain' — обычный промпт без think-тегов (для необученной base-модели)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить прогон первыми N задачами (быстрый smoke-тест).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed PyTorch (по умолчанию 42).",
    )
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=10.0,
        help="Таймаут проверки одного сгенерированного решения, сек (по умолчанию 10).",
    )
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="Выполнять тесты локальным subprocess без Docker (только для отладки).",
    )
    return parser.parse_args()


def load_humaneval_problems(dataset_path: Path, limit: int | None = None) -> list[HumanEvalProblem]:
    """Загружает задачи HumanEval из JSONL-файла."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Датасет HumanEval не найден: {dataset_path}\n"
            "Сначала запустите: .venv/Scripts/python.exe benchmarks/humaneval/download_humaneval.py"
        )

    problems: list[HumanEvalProblem] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item: dict[str, Any] = json.loads(stripped)
            problems.append(
                HumanEvalProblem(
                    task_id=str(item["task_id"]),
                    prompt=str(item["prompt"]),
                    test=str(item["test"]),
                    test_imports=str(item.get("test_imports", "")),
                    entry_point=str(item["entry_point"]),
                )
            )
            if limit is not None and len(problems) >= limit:
                break

    if not problems:
        raise ValueError(f"Датасет HumanEval пуст: {dataset_path}")
    return problems


def build_user_prompt(problem: HumanEvalProblem, think_mode: str = "normal") -> str:
    """Формирует пользовательскую часть промпта.

    В режимах 'normal'/'empty' — в стиле ANSWER_FORMAT из prepare.py
    (как при обучении). В режиме 'plain' — обычный промпт без требования
    think/answer-формата, для необученной base-модели.
    """
    if think_mode == "plain":
        # ВАЖНО: не включать в инструкцию литерал ```python — small
        # Instruct-модели «цитируют» его дословно (см. smoke-тест),
        # из-за чего генерация обрывается на 7-8 токенах.
        parts = [
            "Solve the following Python programming task.",
            f"Task:\n{problem.prompt.strip()}",
            "Complete the function. Keep the exact function signature. "
            "Your answer should contain the complete function code only, "
            "with no explanations.",
        ]
        return "\n\n".join(parts)

    parts = [
        "Solve the following Python programming task.",
        f"Task:\n{problem.prompt.strip()}",
        "Execution mode: Complete the function. Keep the exact function signature. "
        "Return ONLY the completed function code inside the answer block.",
        ANSWER_FORMAT,
    ]
    return "\n\n".join(parts)


def format_chat_prompt(
    user_prompt: str,
    tokenizer: AutoTokenizer,
    think_mode: str,
) -> str:
    """Форматирует промпт в ChatML-шаблон Qwen2.5-Instruct (как в benchmark.py)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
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
    """Длина текста внутри тегов think (символы)."""
    open_tag = "<" + "think>"
    close_tag = "<" + "/think>"
    start = completion.find(open_tag)
    end = completion.find(close_tag)
    if start != -1 and end != -1 and start < end:
        return len(completion[start + len(open_tag) : end].strip())
    return 0


def extract_code_plain(completion: str) -> tuple[str | None, str]:
    """Извлечение кода в режиме 'plain' (без think/answer-формата).

    1. Первый markdown-блок ```python (в ответах base-модели решение —
       первый блок; примеры из docstring — строки внутри кода, а не блоки).
    2. Если markdown-блоков нет — считаем весь ответ чистым кодом
       (официальный протокол HumanEval использует completion целиком).
    """
    text = completion.strip()
    if not text:
        return None, "no_code"

    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.IGNORECASE | re.DOTALL)
    for block in blocks:
        block = block.strip()
        if block:
            return block, "markdown_block_first"
    return text, "raw_completion"


def analyze_static_code_quality(code: str | None) -> StaticCodeMetrics:
    """Статические метрики кода через radon (как в benchmark.py)."""
    if not code or not code.strip():
        return StaticCodeMetrics(False, None, None, None)
    try:
        ast.parse(code)
    except SyntaxError:
        return StaticCodeMetrics(False, None, None, None)
    try:
        raw = radon_raw_analyze(code)
        blocks = cc_visit(code)
        avg_cc = round(sum(b.complexity for b in blocks) / len(blocks), 3) if blocks else 1.0
        mi_score = round(float(mi_visit(code, multi=True)), 2)
        return StaticCodeMetrics(
            syntax_valid=True,
            sloc=int(raw.sloc),
            avg_cyclomatic_complexity=avg_cc,
            maintainability_index=mi_score,
        )
    except Exception:
        # radon упал на синтаксически валидном коде — метрики частично
        return StaticCodeMetrics(True, None, None, None)


def load_model_for_eval(
    base_model_path: Path,
    adapter_path: Path | None,
) -> tuple[Any, AutoTokenizer]:
    """Загружает модель в 4-bit NF4 (+ LoRA-адаптер, если указан)."""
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
    """Одна генерация: (текст, prompt_tokens, gen_tokens, was_truncated, сек)."""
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
# Выполнение сгенерированного кода: официальный протокол HumanEval
# ---------------------------------------------------------------------------


def classify_execution_error(stderr: str) -> str:
    """Классифицирует ошибку выполнения по тексту stderr."""
    if "SyntaxError" in stderr:
        return "syntax_error"
    if "AssertionError" in stderr:
        return "assertion_failed"
    runtime_markers = (
        "NameError",
        "TypeError",
        "IndexError",
        "ValueError",
        "KeyError",
        "AttributeError",
        "ZeroDivisionError",
        "RecursionError",
        "UnboundLocalError",
        "OverflowError",
        "NotImplementedError",
    )
    if any(marker in stderr for marker in runtime_markers):
        return "runtime_error"
    return "error"


def build_check_program(problem: HumanEvalProblem, code: str) -> str:
    """Собирает официальную программу-проверку (Chen et al., 2021):

    prompt + completion + test + check(entry_point).
    Промпт HumanEval уже содержит `from typing import ...`, если задача
    в этом нуждается, поэтому дополнительно импорты не добавляем.
    """
    return (
        problem.prompt.rstrip("\n")
        + "\n"
        + code
        + "\n"
        + problem.test
        + f"\ncheck({problem.entry_point})\n"
    )


def _classify_returncode(returncode: int, elapsed: float) -> tuple[str, str, float] | None:
    """Особые коды возврата (kill-сигналы), не описываемые stderr.

    Возвращает тот же трёхэлементный кортеж, что и evaluate():
    (статус, сообщение, время).
    """
    if returncode in (137, 139):
        return "runtime_error", "Process killed (likely OOM or segfault)", elapsed
    return None


class HumanEvalSandbox:
    """Выполнение программы-проверки в существующем контейнере grpo_sandbox."""

    def __init__(self, container: str = SANDBOX_CONTAINER) -> None:
        self.container = container
        self._check_docker()

    def _check_docker(self) -> None:
        """Проверяет, что контейнер запущен и исполняет python."""
        try:
            r = subprocess.run(
                ["docker", "exec", self.container, "python", "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip() or f"rc={r.returncode}")
        except FileNotFoundError:
            raise ConnectionError("Docker CLI не найден в системе.")
        except Exception as e:
            raise ConnectionError(
                f"Контейнер песочницы {self.container} недоступен ({e}). "
                "Запустите: docker compose up -d. "
                "Или используйте --no-docker для локального выполнения."
            ) from e

    def evaluate(self, check_program: str, timeout: float) -> tuple[str, str, float]:
        """Возвращает (статус, сообщение об ошибке, время выполнения, сек).

        Временный файл кладём в /app: /tmp в контейнере — tmpfs-монтировка,
        и `docker cp` (filesystem API) её не видит.
        """
        start = time.perf_counter()
        prog_dir = f"/app/he_{uuid.uuid4().hex}"
        local_tmp: Path | None = None
        try:
            local_tmp = Path(tempfile.gettempdir()) / f"he_{uuid.uuid4().hex}.py"
            local_tmp.write_text(check_program, encoding="utf-8")

            subprocess.run(
                ["docker", "exec", self.container, "mkdir", "-p", prog_dir],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            subprocess.run(
                ["docker", "cp", str(local_tmp), f"{self.container}:{prog_dir}/check.py"],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )

            p = subprocess.run(
                [
                    "docker",
                    "exec",
                    self.container,
                    "timeout",
                    str(timeout),
                    "python",
                    f"{prog_dir}/check.py",
                ],
                capture_output=True,
                text=True,
                timeout=timeout + 15,
            )
            elapsed = round(time.perf_counter() - start, 3)

            if p.returncode == 0:
                return "passed", "", elapsed
            if p.returncode == 124:
                return "timeout", "Execution timed out", elapsed
            special = _classify_returncode(p.returncode, elapsed)
            if special is not None:
                return special
            err = (p.stderr.strip() or p.stdout.strip())
            return classify_execution_error(err), err[-300:], elapsed
        except subprocess.TimeoutExpired:
            return "timeout", "docker exec timed out", round(time.perf_counter() - start, 3)
        except subprocess.CalledProcessError as e:
            return "system_error", f"docker command failed: {e.stderr if hasattr(e, 'stderr') else e}"[:300], round(
                time.perf_counter() - start, 3
            )
        except Exception as e:
            return "system_error", str(e)[:300], round(time.perf_counter() - start, 3)
        finally:
            subprocess.run(
                ["docker", "exec", self.container, "rm", "-rf", prog_dir],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if local_tmp is not None:
                local_tmp.unlink(missing_ok=True)


class LocalSandbox:
    """Локальный subprocess без изоляции (только для отладки)."""

    def evaluate(self, check_program: str, timeout: float) -> tuple[str, str, float]:
        start = time.perf_counter()
        tmp = Path(tempfile.gettempdir()) / f"he_{uuid.uuid4().hex}.py"
        try:
            tmp.write_text(check_program, encoding="utf-8")
            p = subprocess.run(
                [sys.executable, str(tmp)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(tmp.parent),
            )
            elapsed = round(time.perf_counter() - start, 3)
            if p.returncode == 0:
                return "passed", "", elapsed
            special = _classify_returncode(p.returncode, elapsed)
            if special is not None:
                return special
            err = p.stderr.strip() or p.stdout.strip()
            return classify_execution_error(err), err[-300:], elapsed
        except subprocess.TimeoutExpired:
            return "timeout", "Execution timed out", round(time.perf_counter() - start, 3)
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Метрики и агрегация
# ---------------------------------------------------------------------------


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Точная несмещённая оценка pass@k (Chen et al., 2021)."""
    if num_samples < k:
        raise ValueError(f"num_samples ({num_samples}) должен быть >= k ({k})")
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)


def safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def compute_overall_metrics(
    samples: list[SampleEvaluation],
    num_samples_per_problem: int,
) -> dict[str, Any]:
    """Полный набор агрегированных метрик прогона."""
    by_problem: dict[str, list[SampleEvaluation]] = defaultdict(list)
    for s in samples:
        by_problem[s.task_id].append(s)

    n_problems = len(by_problem)
    n_samples = len(samples)

    k_values = [1]
    if num_samples_per_problem > 1:
        k_values.append(num_samples_per_problem)

    pass_at_k: dict[str, float] = {}
    for k in k_values:
        scores = [
            estimate_pass_at_k(
                len(ps),
                sum(1 for x in ps if x.passed),
                k,
            )
            for ps in by_problem.values()
        ]
        pass_at_k[f"pass@{k}"] = round(sum(scores) / len(scores), 4)

    valid_static = [s.static_metrics for s in samples if s.static_metrics.syntax_valid]
    solved_static = [s.static_metrics for s in samples if s.passed and s.static_metrics.syntax_valid]

    def _radon_block(items: list[StaticCodeMetrics]) -> dict[str, Any]:
        if not items:
            return {
                "count": 0,
                "avg_sloc": None,
                "avg_cyclomatic_complexity": None,
                "avg_maintainability_index": None,
            }
        return {
            "count": len(items),
            "avg_sloc": safe_mean([i.sloc for i in items if i.sloc is not None]),
            "avg_cyclomatic_complexity": safe_mean(
                [i.avg_cyclomatic_complexity for i in items if i.avg_cyclomatic_complexity is not None]
            ),
            "avg_maintainability_index": safe_mean(
                [i.maintainability_index for i in items if i.maintainability_index is not None]
            ),
        }

    failure_reasons = dict(Counter(s.exec_status for s in samples).most_common())

    return {
        "num_problems": n_problems,
        "num_total_samples": n_samples,
        "correctness": {
            **pass_at_k,
            "syntax_valid_rate": safe_mean([1 if s.static_metrics.syntax_valid else 0 for s in samples]),
            "code_extracted_rate": safe_mean([1 if s.extracted_code is not None else 0 for s in samples]),
        },
        "format_compliance": {
            # В режиме 'plain' поля структуры равны None — метрики не считаются
            # (safe_mean пустого списка вернёт None -> в отчёте "—").
            "structure_ok_rate": safe_mean(
                [1 if s.structure_ok else 0 for s in samples if s.structure_ok is not None]
            ),
            "code_block_ok_rate": safe_mean(
                [1 if s.code_ok else 0 for s in samples if s.code_ok is not None]
            ),
            "clean_end_ok_rate": safe_mean(
                [1 if s.clean_end_ok else 0 for s in samples if s.clean_end_ok is not None]
            ),
            "truncation_rate": safe_mean([1 if s.was_truncated else 0 for s in samples]),
        },
        "code_quality_radon_all_valid": _radon_block(valid_static),
        "code_quality_radon_solved_only": _radon_block(solved_static),
        "efficiency": {
            "avg_prompt_tokens": safe_mean([float(s.prompt_tokens) for s in samples]),
            "avg_generated_tokens": safe_mean([float(s.generated_tokens) for s in samples]),
            "avg_generation_time_sec": safe_mean([s.generation_time_sec for s in samples]),
            "avg_execution_time_sec": safe_mean(
                [s.execution_time_sec for s in samples if s.exec_status != "extraction_failed"]
            ),
            "avg_think_chars": safe_mean([float(s.think_chars) for s in samples]),
        },
        "failure_reasons": failure_reasons,
        "solved_task_ids": sorted(t for t, ps in by_problem.items() if all(x.passed for x in ps)),
        "failed_task_ids": sorted(t for t, ps in by_problem.items() if not any(x.passed for x in ps)),
    }


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------


def save_outputs(
    run_dir: Path,
    config: dict[str, Any],
    samples: list[SampleEvaluation],
    overall: dict[str, Any],
    wall_time_sec: float,
) -> None:
    """Сохраняет summary.json, per_problem.csv, predictions.jsonl и report.md."""
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "benchmark": "OpenAI HumanEval",
        "protocol": "official (prompt + completion + test + check(entry_point))",
        "dataset": "github:openai/human-eval:data/HumanEval.jsonl.gz",
        "config": config,
        "wall_time_sec": round(wall_time_sec, 2),
        "overall": overall,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # per_problem.csv — сводка по каждой попытке
    with (run_dir / "per_problem.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task_id",
                "sample_idx",
                "solved",
                "exec_status",
                "error_message",
                "structure_ok",
                "code_block_ok",
                "clean_end_ok",
                "syntax_valid",
                "was_truncated",
                "extraction_method",
                "avg_cyclomatic_complexity",
                "maintainability_index",
                "sloc",
                "generated_tokens",
                "think_chars",
                "generation_time_sec",
                "execution_time_sec",
            ]
        )
        for s in samples:
            sm = s.static_metrics
            writer.writerow(
                [
                    s.task_id,
                    s.sample_idx,
                    int(s.passed),
                    s.exec_status,
                    s.error_message,
                    int(s.structure_ok) if s.structure_ok is not None else "",
                    int(s.code_ok) if s.code_ok is not None else "",
                    int(s.clean_end_ok) if s.clean_end_ok is not None else "",
                    int(sm.syntax_valid),
                    int(s.was_truncated),
                    s.extraction_method,
                    sm.avg_cyclomatic_complexity,
                    sm.maintainability_index,
                    sm.sloc,
                    s.generated_tokens,
                    s.think_chars,
                    s.generation_time_sec,
                    s.execution_time_sec,
                ]
            )

    # predictions.jsonl — полные ответы
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for s in samples:
            record = asdict(s)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # report.md — человекочитаемый отчёт
    (run_dir / "report.md").write_text(build_markdown_report(summary), encoding="utf-8")


def _task_num(task_id: str) -> str:
    return task_id.split("/")[-1]


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Формирует человекочитаемый отчёт в markdown (русская нотация, как в benchmark.py)."""
    cfg = summary["config"]
    ov = summary["overall"]
    corr = ov["correctness"]
    fmt = ov["format_compliance"]
    eff = ov["efficiency"]
    rad_all = ov["code_quality_radon_all_valid"]
    rad_ok = ov["code_quality_radon_solved_only"]

    def fmt_pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def fmt_num(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    solved = ov["solved_task_ids"]
    failed = ov["failed_task_ids"]

    lines = [
        f"# Отчёт HumanEval: `{cfg['run_name']}`",
        "",
        f"Сгенерировано: {time.strftime('%d.%m.%Y %H:%M:%S')}",
        "",
        "Внешний бенчмарк OpenAI HumanEval (164 задачи). Протокол — официальный "
        "(Chen et al., 2021): склейка `prompt + completion + test + check(entry_point)` "
        "и запуск в изолированной среде. Источник датасета: "
        "`github:openai/human-eval:data/HumanEval.jsonl.gz`.",
        "",
        "## 1. Конфигурация запуска",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Базовая модель | `{cfg['base_model_path']}` |",
        f"| Адаптер (LoRA) | `{cfg['adapter_path'] or 'нет (base)'}` |",
        f"| Задач в прогоне | {ov['num_problems']} |",
        f"| Ответов на задачу | {cfg['num_samples']} |",
        f"| Температура | {cfg['temperature']} |",
        f"| Top-p | {cfg['top_p']} |",
        f"| Макс. новых токенов | {cfg['max_new_tokens']} |",
        f"| Режим think | {cfg['think_mode']} |",
        f"| Изоляция | {cfg['sandbox']} |",
        f"| Таймаут проверки, сек | {cfg['exec_timeout']} |",
        f"| Общее время прогона | {summary['wall_time_sec']:.0f} сек |",
        "",
        "## 2. Основные метрики корректности",
        "",
        "| Метрика | Значение |",
        "|---|---|",
    ]
    for key in sorted(corr.keys()):
        val = corr[key]
        if key.startswith("pass@"):
            lines.append(f"| **{key}** | **{fmt_pct(val)}** |")
        else:
            lines.append(f"| {key} | {fmt_pct(val)} |")

    lines += [
        "",
        "## 3. Соблюдение формата ответа",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| структура (think + answer) | {fmt_pct(fmt['structure_ok_rate'])} |",
        f"| корректный блок кода | {fmt_pct(fmt['code_block_ok_rate'])} |",
        f"| чистый конец ответа | {fmt_pct(fmt['clean_end_ok_rate'])} |",
        f"| обрезание (truncation) | {fmt_pct(fmt['truncation_rate'])} |",
    ]
    if cfg.get("think_mode") == "plain":
        lines.append(
            "\n> Режим `plain`: модель отвечала в обычном формате без think/answer-тегов, "
            "поэтому метрики структуры не рассчитываются (показаны как «—»)."
        )
    lines += [
        "",
        "## 4. Качество сгенерированного кода (radon)",
        "",
        "| Метрика | Все валидные | Решившие |",
        "|---|---|---|",
        f"| Валидных (синтаксис) | {rad_all['count']} | {rad_ok['count']} |",
        f"| Средняя длина (SLOC) | {fmt_num(rad_all['avg_sloc'])} | {fmt_num(rad_ok['avg_sloc'])} |",
        f"| Средняя цикломатическая сложность | {fmt_num(rad_all['avg_cyclomatic_complexity'])} | {fmt_num(rad_ok['avg_cyclomatic_complexity'])} |",
        f"| Индекс поддерживаемости (MI) | {fmt_num(rad_all['avg_maintainability_index'])} | {fmt_num(rad_ok['avg_maintainability_index'])} |",
        "",
        "## 5. Эффективность генерации",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Средних токенов промпта | {fmt_num(eff['avg_prompt_tokens'])} |",
        f"| Средних сгенерированных токенов | {fmt_num(eff['avg_generated_tokens'])} |",
        f"| Среднее время генерации, сек | {fmt_num(eff['avg_generation_time_sec'])} |",
        f"| Среднее время проверки, сек | {fmt_num(eff['avg_execution_time_sec'])} |",
        f"| Средняя длина think, символов | {fmt_num(eff['avg_think_chars'])} |",
        "",
        "## 6. Причины некорректных ответов",
        "",
        "| Статус | Число попыток |",
        "|---|---|",
    ]
    for status, count in ov["failure_reasons"].items():
        lines.append(f"| {status} | {count} |")

    lines += [
        "",
        "## 7. Решённые и нерешённые задачи",
        "",
        f"Решено (все попытки прошли): **{len(solved)} / {ov['num_problems']}**",
        "",
    ]
    if solved:
        lines.append("Решённые: " + ", ".join(_task_num(t) for t in solved))
    else:
        lines.append("Решённых задач нет.")
    lines.append("")
    if failed:
        lines.append("Нерешённые: " + ", ".join(_task_num(t) for t in failed))
    else:
        lines.append("Все задачи решены.")

    lines += [
        "",
        "---",
        "*Отчёт сгенерирован автоматически скриптом `benchmarks/humaneval/run_humaneval_benchmark.py`.*",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Имя запуска и итоговая сводка в консоли
# ---------------------------------------------------------------------------


def resolve_run_name(args: argparse.Namespace) -> str:
    """Формирует имя папки запуска (как в benchmark.py)."""
    if args.run_name:
        return args.run_name
    if args.adapter_path is not None:
        return args.adapter_path.name
    return "base_model"


def print_console_summary(
    config: dict[str, Any],
    overall: dict[str, Any],
    wall_time_sec: float,
    run_dir: Path,
) -> None:
    """Печатает итоговую таблицу в консоль (rich)."""
    corr = overall["correctness"]
    fmt = overall["format_compliance"]

    table = Table(title="Итоги HumanEval", title_justify="center")
    table.add_column("Метрика", style="cyan")
    table.add_column("Значение", style="bold")

    for key in sorted(corr.keys()):
        val = corr[key]
        style = "bold green" if key.startswith("pass@") else "white"
        table.add_row(key, f"{val * 100:.1f}%" if val is not None else "—", style=style)
    if fmt["structure_ok_rate"] is not None:
        table.add_row("structure_ok", f"{fmt['structure_ok_rate'] * 100:.1f}%")
    table.add_row("truncation", f"{fmt['truncation_rate'] * 100:.1f}%")

    console.print()
    console.print(table)
    console.print(
        f"[green]Решено задач: {len(overall['solved_task_ids'])} / {overall['num_problems']}[/green]  "
        f"(стена: {wall_time_sec:.0f} сек)"
    )
    console.print(f"[cyan]Результаты сохранены: {run_dir}[/cyan]")


# ---------------------------------------------------------------------------
# Главный цикл
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    if args.num_samples > 1 and args.temperature <= 0.0:
        raise ValueError(
            "Для num_samples > 1 обязательно задайте --temperature > 0 "
            "(иначе все N попыток будут идентичны)."
        )

    torch.manual_seed(args.seed)

    # 1. Среда выполнения — до долгой загрузки модели
    console.print("[cyan]Проверка среды выполнения...[/cyan]")
    if args.no_docker:
        console.print("[yellow]--no-docker: локальный subprocess, слабая изоляция[/yellow]")
        executor: HumanEvalSandbox | LocalSandbox = LocalSandbox()
        sandbox_name = "local-subprocess"
    else:
        executor = HumanEvalSandbox()
        sandbox_name = f"docker:{executor.container}"
    console.print(f"[green]Изоляция: {sandbox_name}[/green]")

    # 2. Датасет
    problems = load_humaneval_problems(args.dataset_path, limit=args.limit)
    run_name = resolve_run_name(args)
    run_dir = RESULTS_ROOT_DIR / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"

    config = {
        "run_name": run_name,
        "base_model_path": str(args.base_model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "think_mode": args.think_mode,
        "seed": args.seed,
        "exec_timeout": args.exec_timeout,
        "sandbox": sandbox_name,
        "limit": args.limit,
    }

    console.print(
        Panel.fit(
            f"[b]HumanEval-бенчмарк[/b]\n"
            f"Модель: [cyan]{config['base_model_path']}[/cyan]\n"
            f"Адаптер: [cyan]{config['adapter_path'] or 'нет (base)'}[/cyan]\n"
            f"Задач: [cyan]{len(problems)}[/cyan]  |  Ответов на задачу: [cyan]{args.num_samples}[/cyan]  |  "
            f"temp: [cyan]{args.temperature}[/cyan]\n"
            f"Папка результатов: [cyan]{run_dir}[/cyan]",
            title="Конфигурация",
            border_style="cyan",
        )
    )

    # 3. Модель (4-bit NF4)
    console.print("[cyan]Загрузка модели в VRAM (4-bit NF4)...[/cyan]")
    model, tokenizer = load_model_for_eval(args.base_model_path, args.adapter_path)

    # 4. Основной цикл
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
        transient=False,
    )
    with progress:
        task = progress.add_task("Эксперимент на HumanEval", total=total_iterations)
        for prob in problems:
            user_prompt = build_user_prompt(prob, args.think_mode)
            formatted_prompt = format_chat_prompt(user_prompt, tokenizer, args.think_mode)
            for sample_idx in range(args.num_samples):
                (
                    raw_text,
                    prompt_len,
                    gen_len,
                    was_truncated,
                    gen_time,
                ) = generate_single_completion(
                    model,
                    tokenizer,
                    formatted_prompt,
                    args.max_new_tokens,
                    args.temperature,
                    args.top_p,
                )
                # В режиме 'empty' модель дописывает только ответ; в полном
                # виде фиксируем склейку префикса и сгенерированного текста
                full_completion = (
                    EMPTY_THINK_PREFIX + raw_text if args.think_mode == "empty" else raw_text
                )
                # Режим 'plain' (base-модель): промпт без think-формата,
                # извлекаем первый markdown-блок (или весь ответ),
                # метрики think/answer-структуры не применяются.
                if args.think_mode == "plain":
                    code, method = extract_code_plain(raw_text)
                    structure_ok = code_ok = clean_end_ok = None
                else:
                    code, method = extract_code(full_completion)
                    structure_ok, code_ok, clean_end_ok = validate_format_components(full_completion)
                static_metrics = analyze_static_code_quality(code)

                if code:
                    check_program = build_check_program(prob, code)
                    exec_status, error_message, exec_time = executor.evaluate(
                        check_program, args.exec_timeout
                    )
                    passed = exec_status == "passed"
                else:
                    exec_status = "extraction_failed"
                    error_message = f"Код не извлечён из ответа ({method})"
                    exec_time = 0.0
                    passed = False

                all_samples.append(
                    SampleEvaluation(
                        task_id=prob.task_id,
                        sample_idx=sample_idx,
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
                        passed=passed,
                        exec_status=exec_status,
                        error_message=error_message,
                        execution_time_sec=exec_time,
                        static_metrics=static_metrics,
                    )
                )
                progress.advance(task)

    wall_time_sec = round(time.perf_counter() - wall_start, 2)

    # 5. Метрики и сохранение
    overall = compute_overall_metrics(all_samples, args.num_samples)
    save_outputs(run_dir, config, all_samples, overall, wall_time_sec)
    print_console_summary(config, overall, wall_time_sec, run_dir)


if __name__ == "__main__":
    main()

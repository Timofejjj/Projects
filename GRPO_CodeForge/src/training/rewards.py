"""Модуль независимых наград GRPO v4.2: сглаженный Correctness + мягкий Format Gate."""

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core.paths import PROJECT_ROOT
from src.sandbox.runner import DockerSandbox, ExecutionResult

logger = logging.getLogger(__name__)

# Изолированная директория логов для этапа v4.2
RUN_ID: str = time.strftime("%Y%m%d_%H%M%S")
LOGS_DIR: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2" / "logs"
DIAGNOSTICS_FILE: Path = LOGS_DIR / f"reward_details_{RUN_ID}.jsonl"

PLACEHOLDERS: tuple[str, ...] = (
    "# Your valid python code here",
    "# put your complete solution code here",
)

# Веса и коэффициенты наград
FORMAT_WEIGHT: float = 0.1             # вес формата в общем лоссе
PARTIAL_CREDIT_WEIGHT: float = 0.4     # макс. шкала за частичное прохождение тестов
GATE_FACTOR_BROKEN_FORMAT: float = 0.4 # множитель за тесты, если нарушен формат (вместо 0.0)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.IGNORECASE | re.DOTALL)

_SANDBOX_INSTANCE: DockerSandbox | None = None


def get_sandbox() -> DockerSandbox:
    """Ленивая инициализация песочницы при первом обращении."""
    global _SANDBOX_INSTANCE
    if _SANDBOX_INSTANCE is None:
        _SANDBOX_INSTANCE = DockerSandbox()
    return _SANDBOX_INSTANCE


@dataclass(frozen=True, slots=True)
class CompletionDiagnostic:
    problem_id: int
    prompt: str
    completion: str
    extracted_code: str | None
    extraction_method: str
    structure_ok: bool
    code_ok: bool
    clean_end_ok: bool
    failure_reason: str
    error_message: str
    passed_tests: int
    total_tests: int
    execution_time_sec: float
    format_reward: float
    correctness_reward: float
    total_reward: float
    run_id: str = RUN_ID


def _to_text(item: Any) -> str:
    """Строка или chat-формат [{'role':..., 'content':...}] -> текст."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item and isinstance(item[-1], dict):
        return str(item[-1].get("content", ""))
    return str(item)


def extract_code(completion: str) -> tuple[str | None, str]:
    """Строгое извлечение последнего блока кода.

    1. Отсекаем рассуждения (всё до последнего </think>).
    2. Берем ПОСЛЕДНИЙ тег <answer>, если их несколько.
    3. Берем ПОСЛЕДНИЙ markdown-блок внутри, без эвристик на 'def'.
    """
    search_area = completion
    if "</think>" in completion:
        search_area = completion.rsplit("</think>", 1)[-1]

    raw_candidate: str | None = None
    method = "no_code"

    answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", search_area, re.DOTALL))

    if answer_matches:
        content = answer_matches[-1].group(1).strip()
        md_blocks = re.findall(
            r"```(?:python|py)?[ \t]*\n(.*?)```", content, re.IGNORECASE | re.DOTALL
        )
        if md_blocks:
            raw_candidate = md_blocks[-1]
            method = "answer_tag_markdown"
        elif content:
            raw_candidate = content
            method = "answer_tag_raw"

    if not raw_candidate:
        md_blocks = re.findall(
            r"```(?:python|py)?[ \t]*\n(.*?)```", search_area, re.IGNORECASE | re.DOTALL
        )
        if md_blocks:
            raw_candidate = md_blocks[-1]
            method = "markdown_fallback"

    if not raw_candidate:
        return None, "no_code"

    code = raw_candidate.strip()

    # Защита от тупого копирования заглушек
    if any(p in code for p in PLACEHOLDERS):
        code_without_placeholder = code
        for p in PLACEHOLDERS:
            code_without_placeholder = code_without_placeholder.replace(p, "")
        code_without_placeholder = code_without_placeholder.strip()

        if len(code_without_placeholder) < 10:
            return None, "placeholder_rejected"

    return code, method


def validate_format_components(completion: str) -> tuple[bool, bool, bool]:
    """Возвращает (structure_ok, code_ok, clean_end_ok)."""
    text = completion.strip()
    tags = ("<think>", "</think>", "<answer>", "</answer>")
    if any(text.count(t) != 1 for t in tags):
        return False, False, False

    i_to, i_tc = text.find("<think>"), text.find("</think>")
    i_ao, i_ac = text.find("<answer>"), text.find("</answer>")
    if not (0 <= i_to < i_tc < i_ao < i_ac):
        return False, False, False

    think_body = text[i_to + 7 : i_tc].strip()
    answer_body = text[i_ao + 8 : i_ac]
    structure_ok = bool(think_body) and bool(answer_body.strip())

    blocks = CODE_BLOCK_RE.findall(answer_body)
    code_ok = (
        structure_ok
        and len(blocks) == 1
        and bool(blocks[0].strip())
        and not any(p in blocks[0] for p in PLACEHOLDERS)
    )
    clean_end_ok = structure_ok and text.startswith("<think>") and text.endswith("</answer>")
    return structure_ok, code_ok, clean_end_ok


def format_reward_value(structure_ok: bool, code_ok: bool, clean_end_ok: bool) -> float:
    """Плотная награда формата в диапазоне 0..1."""
    return round(0.4 * structure_ok + 0.3 * code_ok + 0.3 * clean_end_ok, 4)


def compute_correctness_reward(
    passed_tests: int,
    total_tests: int,
    success_rate: float,
    full_format_ok: bool,
) -> float:
    """Нелинейная награда за тесты с мягким формат-гейтом.

    - 100% тестов + полный формат -> 1.0
    - 100% тестов + сломанный формат -> 0.4 (сохраняет градиент за решение!)
    - Частичный успех -> квадратичная шкала от PARTIAL_CREDIT_WEIGHT (0.4)
    """
    if total_tests <= 0 or passed_tests <= 0:
        return 0.0

    if passed_tests == total_tests:
        base_reward = 1.0
    else:
        # Квадратичная шкала: 5/10 тестов = 0.4 * 0.25 = 0.1; 9/10 тестов = 0.4 * 0.81 = 0.324
        base_reward = round(PARTIAL_CREDIT_WEIGHT * (success_rate ** 2), 4)

    # Применяем мягкий гейт
    return base_reward if full_format_ok else round(base_reward * GATE_FACTOR_BROKEN_FORMAT, 4)


def log_diagnostic_record(record: CompletionDiagnostic) -> None:
    """Атомарная запись строки диагностики."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with DIAGNOSTICS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


# ------------------ ФУНКЦИИ НАГРАД ДЛЯ TRL ------------------
def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    """Награда за формат (0..1, в trainer умножается на FORMAT_WEIGHT)."""
    return [
        format_reward_value(*validate_format_components(_to_text(c)))
        for c in completions
    ]


def correctness_reward_func(
    prompts: list[Any],
    completions: list[Any],
    input_output: list[str],
    problem_id: list[int] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Награда за тесты (0..1) с мягким гейтом формата."""
    ids: list[int] = problem_id if problem_id is not None else [0] * len(prompts)
    rewards: list[float] = []
    sandbox = get_sandbox()

    for p_id, prompt, completion, io_data in zip(
        ids, prompts, completions, input_output, strict=True
    ):
        prompt_text = _to_text(prompt)
        completion_text = _to_text(completion)

        code, method = extract_code(completion_text)
        structure_ok, code_ok, clean_end_ok = validate_format_components(completion_text)
        full_format_ok = structure_ok and code_ok and clean_end_ok

        passed_tests = 0
        total_tests = 0
        duration = 0.0
        success_rate = 0.0

        if not code:
            failure_reason = method
            error_message = f"Code extraction failed ({method})"
        else:
            exec_res: ExecutionResult = sandbox.evaluate(code, io_data)
            passed_tests = exec_res.passed_tests
            total_tests = exec_res.total_tests
            duration = exec_res.execution_time_sec
            failure_reason = exec_res.failure_reason
            error_message = exec_res.error_message
            success_rate = exec_res.success_rate

        exec_reward = compute_correctness_reward(
            passed_tests=passed_tests,
            total_tests=total_tests,
            success_rate=success_rate,
            full_format_ok=full_format_ok,
        )
        rewards.append(exec_reward)

        f_reward = format_reward_value(structure_ok, code_ok, clean_end_ok)

        log_diagnostic_record(
            CompletionDiagnostic(
                problem_id=p_id,
                prompt=prompt_text,
                completion=completion_text,
                extracted_code=code,
                extraction_method=method,
                structure_ok=structure_ok,
                code_ok=code_ok,
                clean_end_ok=clean_end_ok,
                failure_reason=failure_reason,
                error_message=error_message,
                passed_tests=passed_tests,
                total_tests=total_tests,
                execution_time_sec=duration,
                format_reward=f_reward,
                correctness_reward=exec_reward,
                total_reward=round(exec_reward + FORMAT_WEIGHT * f_reward, 4),
            )
        )

    return rewards
"""Фильтрация APPS по длине промпта перед обучением GRPO.

Отбор делается только по длине промпта. Корректность тестов проверяется
позже, в среде исполнения (раннере), где есть возможность запускать код.

ВАЖНО: токены считаются по "сырой" строке промпта (без chat template).
Это верно, только если GRPO-тренер получает промпт строкой как есть.
Если тренер применяет chat template, реальная длина будет больше.

problem_id = номер строки (с 1) в исходном train.jsonl.
"""

import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.core.loader import BASE_MODEL_PATH
from src.core.paths import PROCESSED_FILE, RAW_FILE

SEED: int = 42
MAX_PROMPT_TOKENS: int = 500

MODE_FN: str = "fn"
MODE_STARTER_ONLY: str = "starter_only"
MODE_STDIN: str = "stdin"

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



@dataclass(frozen=True, slots=True)
class ProblemRecord:
    """Запись задачи для последующей подготовки к обучению GRPO."""

    problem_id: int
    prompt: str
    difficulty: str
    input_output: str
    token_count: int
    mode: str


def count_tokens(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    """Подсчитать число токенов в текстовом промпте."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def parse_tests(raw: object) -> dict[str, object] | None:
    """Разобрать тесты; вернуть None, если структура непригодна.

    parse_int=str позволяет читать числа любой длины без обращения
    к лимиту Python на преобразование строки в int.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None

    try:
        data = json.loads(raw, parse_int=str)
    except (ValueError, TypeError):
        return None

    if not isinstance(data, dict):
        return None

    inputs = data.get("inputs")
    outputs = data.get("outputs")

    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return None

    # Рассинхрон длин даёт тихо неверный reward (zip обрежет лишнее).
    if not inputs or len(inputs) != len(outputs):
        return None

    return data


def detect_mode(fn_name: str | None, starter_code: str) -> str:
    """Определить режим проверки решения."""
    if fn_name:
        return MODE_FN
    if starter_code:
        return MODE_STARTER_ONLY
    return MODE_STDIN


def build_prompt(
    question: str,
    starter_code: str,
    fn_name: str | None,
    mode: str,
) -> str:
    """Сформировать полностью англоязычный промпт."""
    parts = ["Solve the following Python programming task.", f"Task:\n{question.strip()}"]

    if starter_code:
        parts.append(f"Starter code:\n{starter_code}")

    if mode == MODE_FN:
        parts.append(
            f"Execution mode: Implement the function `{fn_name}`. "
            "Keep the exact function signature. Return the complete code, including "
            "the class (e.g., `class Solution`) if it is provided in the starter code."
        )
    elif mode == MODE_STARTER_ONLY:
        parts.append(
            "Complete the starter code while preserving its interfaces and signatures. "
            "Return the entire complete code."
        )
    else:
        parts.append(
            "Execution mode: Your program should read from stdin and print the result to stdout."
        )

    parts.append(ANSWER_FORMAT)
    return "\n\n".join(parts)

def process_local_dataset(
    input_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int,
) -> tuple[list[ProblemRecord], Counter[str]]:
    """Отобрать задачи, промпт которых укладывается в max_tokens."""
    if not input_path.exists():
        raise FileNotFoundError(f"Файл не найден: {input_path}")
    if max_tokens < 1:
        raise ValueError("max_tokens должен быть положительным.")

    stats: Counter[str] = Counter()
    records: list[ProblemRecord] = []

    with input_path.open("r", encoding="utf-8") as file:
        for line_idx, line in enumerate(file, start=1):
            if not line.strip():
                continue
            stats["total"] += 1

            try:
                row = json.loads(line)
            except ValueError:
                stats["dropped_bad_json"] += 1
                continue

            if not isinstance(row, dict):
                stats["dropped_not_dict"] += 1
                continue

            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                stats["dropped_no_question"] += 1
                continue

            # Тесты парсим один раз; дальше используем результат.
            raw_io = row.get("input_output")
            tests = parse_tests(raw_io)
            if tests is None:
                stats["dropped_bad_tests"] += 1
                continue

            fn_name_raw = tests.get("fn_name")
            fn_name = (
                fn_name_raw.strip()
                if isinstance(fn_name_raw, str) and fn_name_raw.strip()
                else None
            )

            starter_raw = row.get("starter_code")
            starter_code = (
                starter_raw.strip() if isinstance(starter_raw, str) else ""
            )

            mode = detect_mode(fn_name, starter_code)
            prompt = build_prompt(question, starter_code, fn_name, mode)
            token_count = count_tokens(tokenizer, prompt)

            if token_count > max_tokens:
                stats["dropped_too_long"] += 1
                continue

            stats["kept_by_length"] += 1
            stats[f"mode_{mode}"] += 1

            records.append(
                ProblemRecord(
                    problem_id=line_idx,
                    prompt=prompt,
                    difficulty=str(row.get("difficulty") or "unknown"),
                    input_output=str(raw_io),
                    token_count=token_count,
                    mode=mode,
                )
            )

    random.Random(SEED).shuffle(records)
    return records, stats


def save_records(records: list[ProblemRecord], output_path: Path) -> None:
    """Атомарно сохранить результат в формате JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    tmp_path.replace(output_path)


def log_summary(
    logger: logging.Logger,
    records: list[ProblemRecord],
    stats: Counter[str],
) -> None:
    """Вывести статистику потерь, режимов, сложности и длины промптов."""
    logger.info("Статистика фильтрации: %s", dict(stats))
    logger.info("Сложность: %s", dict(Counter(r.difficulty for r in records)))
    logger.info("Режимы: %s", dict(Counter(r.mode for r in records)))

    counts = [r.token_count for r in records]
    logger.info(
        "Токены: min=%d, mean=%.0f, max=%d",
        min(counts),
        sum(counts) / len(counts),
        max(counts),
    )


def main() -> None:
    """Точка входа фильтрации."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    logger.info("Загрузка токенизатора...")
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(BASE_MODEL_PATH)
    )

    records, stats = process_local_dataset(
        input_path=RAW_FILE,
        tokenizer=tokenizer,
        max_tokens=MAX_PROMPT_TOKENS,
    )

    if not records:
        logger.error("Статистика фильтрации: %s", dict(stats))
        raise RuntimeError(
            "После фильтрации не осталось задач. "
            "Проверь датасет и ограничение длины промпта."
        )

    log_summary(logger, records, stats)
    save_records(records, PROCESSED_FILE)
    logger.info("Сохранено %d задач в %s", len(records), PROCESSED_FILE)


if __name__ == "__main__":
    main()
"""Формирование отложенного тестового набора для бенчмарка.

Что делает скрипт:
1. Читает тренировочный датасет `dataset/processed/train_filtered.jsonl`.
2. (Опционально) собирает `problem_id` задач, которые модели уже видели
   во время прошлых прогонов (из `experiments/*/logs/*.jsonl`), чтобы
   исключить утечку данных (data leakage) в тестовую выборку.
3. Стратифицированно (с сохранением пропорций `difficulty` и `mode`)
   отбирает `test_size` задач и сохраняет их в
   `dataset/test_dataset/test_tasks.jsonl` без изменения структуры JSON.
4. Сохраняет резервную копию `train_filtered.jsonl`, после чего атомарно
   перезаписывает `train_filtered.jsonl`, удаляя задачи, ушедшие в тест.
5. Записывает подробный манифест `dataset/test_dataset/split_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Добавляем корень проекта в sys.path, чтобы скрипт работал при любом способе запуска
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.paths import PROCESSED_FILE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

TEST_DATASET_DIR: Path = PROJECT_ROOT / "dataset" / "test_dataset"
DEFAULT_TEST_FILE: Path = TEST_DATASET_DIR / "test_tasks.jsonl"
DEFAULT_MANIFEST_FILE: Path = TEST_DATASET_DIR / "split_manifest.json"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"


@dataclass(frozen=True, slots=True)
class DatasetRow:
    """Одна запись исходного датасета с сохранением оригинальной строки JSONL."""

    index: int
    problem_id: int
    difficulty: str
    mode: str
    raw_line: str


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Выделение стратифицированного test-сплита из train_filtered.jsonl."
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=PROCESSED_FILE,
        help="Путь к исходному train_filtered.jsonl.",
    )
    parser.add_argument(
        "--output-test-file",
        type=Path,
        default=DEFAULT_TEST_FILE,
        help="Куда сохранить тестовые задачи (.jsonl).",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=200,
        help="Количество задач, переносимых в тест (по умолчанию 200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Фиксированный seed для воспроизводимости выборки.",
    )
    parser.add_argument(
        "--exclude-seen-logs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Исключить из кандидатов в тест задачи, уже встречавшиеся в логах экспериментов.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезаписать существующий test_tasks.jsonl (по умолчанию скрипт остановится во избежание двойного сплита).",
    )
    return parser.parse_args()


def load_jsonl_rows(file_path: Path) -> list[DatasetRow]:
    """Читает JSONL построчно, сохраняя оригинальный JSON без малейших изменений."""
    if not file_path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {file_path}")

    rows: list[DatasetRow] = []
    with file_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            record: dict[str, Any] = json.loads(stripped)
            rows.append(
                DatasetRow(
                    index=idx,
                    problem_id=int(record["problem_id"]),
                    difficulty=str(record.get("difficulty", "unknown")),
                    mode=str(record.get("mode", "unknown")),
                    raw_line=stripped,
                )
            )
    return rows


def collect_seen_problem_ids(experiments_dir: Path) -> set[int]:
    """Собирает все problem_id из reward-логов прошлых обучений (для защиты от data leakage)."""
    seen_ids: set[int] = set()
    if not experiments_dir.exists():
        return seen_ids

    for log_file in experiments_dir.glob("*/logs/*.jsonl"):
        try:
            with log_file.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    data = json.loads(stripped)
                    if "problem_id" in data:
                        seen_ids.add(int(data["problem_id"]))
        except Exception as exc:
            logger.warning("Не удалось прочитать лог %s: %s", log_file, exc)

    return seen_ids


def allocate_stratified_counts(
    strata: dict[tuple[str, str], list[DatasetRow]],
    total_target: int,
) -> dict[tuple[str, str], int]:
    """Пропорционально распределяет квоты по стратам методом наибольшего остатка."""
    total_available = sum(len(items) for items in strata.values())
    if total_target <= 0 or total_target >= total_available:
        raise ValueError(
            f"test_size={total_target} некорректен: доступно кандидатов {total_available}."
        )

    exact_quotas = {
        key: (len(items) / total_available) * total_target
        for key, items in strata.items()
    }
    allocated = {key: int(val) for key, val in exact_quotas.items()}
    remainder = total_target - sum(allocated.values())

    # Добираем оставшиеся места по наибольшим дробным остаткам
    sorted_by_fraction = sorted(
        strata.keys(),
        key=lambda k: exact_quotas[k] - allocated[k],
        reverse=True,
    )
    for key in sorted_by_fraction:
        if remainder == 0:
            break
        if allocated[key] < len(strata[key]):
            allocated[key] += 1
            remainder -= 1

    return allocated


def stratified_sample(
    candidates: list[DatasetRow],
    test_size: int,
    seed: int,
) -> list[DatasetRow]:
    """Выбирает `test_size` задач с сохранением пропорций (difficulty, mode)."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[DatasetRow]] = defaultdict(list)
    for row in candidates:
        strata[(row.difficulty, row.mode)].append(row)

    quotas = allocate_stratified_counts(strata, test_size)

    selected: list[DatasetRow] = []
    for key in sorted(strata.keys()):
        pool = list(strata[key])
        rng.shuffle(pool)
        selected.extend(pool[: quotas[key]])

    # Сохраняем исходный порядок следования строк для аккуратности
    selected.sort(key=lambda r: r.index)
    return selected


def atomic_write_lines(target_path: Path, lines: list[str]) -> None:
    """Атомарная запись списка строк в файл через временный файл."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
    tmp_path.replace(target_path)


def summarize_distribution(rows: list[DatasetRow]) -> dict[str, dict[str, int]]:
    """Подсчитывает статистику по difficulty и mode."""
    return {
        "by_difficulty": dict(sorted(Counter(r.difficulty for r in rows).items())),
        "by_mode": dict(sorted(Counter(r.mode for r in rows).items())),
    }


def main() -> None:
    args = parse_args()

    if args.output_test_file.exists() and not args.force:
        raise FileExistsError(
            f"Тестовый файл уже существует: {args.output_test_file}\n"
            "Остановка для защиты train_filtered.jsonl от повторного обрезания.\n"
            "Если нужно пересоздать сплит заново (из бэкапа или с добавлением новых данных), "
            "передайте флаг --force."
        )

    logger.info("Чтение исходного датасета: %s", args.train_file)
    all_rows = load_jsonl_rows(args.train_file)
    logger.info("Всего задач в файле: %d", len(all_rows))

    seen_ids: set[int] = set()
    if args.exclude_seen_logs:
        seen_ids = collect_seen_problem_ids(EXPERIMENTS_DIR)
        logger.info("Найдено задач в логах прошлых обучений (исключаются из теста): %d", len(seen_ids))

    candidates = [r for r in all_rows if r.problem_id not in seen_ids]
    logger.info("Доступно неиспользованных задач для выбора в тест: %d", len(candidates))

    if len(candidates) <= args.test_size:
        raise RuntimeError(
            f"Недостаточно неиспользованных задач ({len(candidates)}) для test_size={args.test_size}."
        )

    test_rows = stratified_sample(candidates, test_size=args.test_size, seed=args.seed)
    test_indices = {r.index for r in test_rows}
    test_problem_ids = {r.problem_id for r in test_rows}

    remaining_train_rows = [r for r in all_rows if r.index not in test_indices]

    # Страховочная проверка на отсутствие пересечений
    overlap = test_problem_ids.intersection({r.problem_id for r in remaining_train_rows})
    if overlap:
        raise RuntimeError(
            f"Обнаружено пересечение problem_id между train и test (дубликаты в датасете): {sorted(overlap)[:10]}"
        )
    assert len(remaining_train_rows) + len(test_rows) == len(all_rows)

    # Создаём резервную копию исходного train_filtered.jsonl перед модификацией
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = args.train_file.with_name(f"{args.train_file.stem}.backup_{timestamp}.jsonl")
    shutil.copy2(args.train_file, backup_path)
    logger.info("Резервная копия train сохранена: %s", backup_path)

    # Сохраняем тестовый и обновлённый тренировочный файлы
    atomic_write_lines(args.output_test_file, [r.raw_line for r in test_rows])
    atomic_write_lines(args.train_file, [r.raw_line for r in remaining_train_rows])

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "source_train_file": str(args.train_file),
        "backup_train_file": str(backup_path),
        "output_test_file": str(args.output_test_file),
        "excluded_seen_from_logs": args.exclude_seen_logs,
        "seen_problem_ids_count": len(seen_ids),
        "counts": {
            "total_before": len(all_rows),
            "test_size": len(test_rows),
            "remaining_train_size": len(remaining_train_rows),
        },
        "test_distribution": summarize_distribution(test_rows),
        "train_distribution": summarize_distribution(remaining_train_rows),
        "test_problem_ids": [r.problem_id for r in test_rows],
    }

    manifest_path = args.output_test_file.parent / DEFAULT_MANIFEST_FILE.name
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.info("Готово!")
    logger.info("  -> Тестовый датасет: %s (%d задач)", args.output_test_file, len(test_rows))
    logger.info("  -> Обновлённый train:  %s (%d задач)", args.train_file, len(remaining_train_rows))
    logger.info("  -> Манифест:          %s", manifest_path)
    logger.info("  -> Распределение теста: %s", manifest["test_distribution"])


if __name__ == "__main__":
    main()
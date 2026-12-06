"""Модуль централизованного управления путями проекта."""

from pathlib import Path

# Корень проекта (3 уровня вверх от этого файла)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

# Директории датасета
DATA_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# Конкретные файлы
RAW_FILE: Path = RAW_DIR / "apps_train_raw.jsonl"
PROCESSED_FILE: Path = PROCESSED_DIR / "train_filtered.jsonl"
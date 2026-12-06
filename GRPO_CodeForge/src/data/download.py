"""Модуль скачивания сырого файла train.jsonl из Hugging Face Hub."""

import json
import logging
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.core.paths import RAW_FILE

REPO_ID: str = "codeparrot/apps"
FILENAME: str = "train.jsonl"

# В сыром файле проверяем только реально существующие поля
REQUIRED_COLUMNS: set[str] = {
    "question",
    "input_output",
    "difficulty",
}


def validate_schema(file_path: Path) -> None:
    """Проверить наличие обязательных колонок в первой строке."""
    with file_path.open("r", encoding="utf-8") as file:
        first_line: str = file.readline()
        if not first_line.strip():
            raise ValueError(f"Скачанный файл пуст: {file_path}")
        data: dict[str, object] = json.loads(first_line)

    missing_cols: set[str] = REQUIRED_COLUMNS - set(data.keys())
    if missing_cols:
        raise ValueError(f"В данных отсутствуют колонки: {missing_cols}")


def download_raw_data(output_path: Path) -> None:
    """Скачать train.jsonl напрямую и атомарно сохранить на диск."""
    logger = logging.getLogger(__name__)

    if output_path.exists():
        logger.info("Файл %s уже существует. Загрузка пропущена.", output_path)
        return

    logger.info("Скачивание %s из %s...", FILENAME, REPO_ID)
    cached_path_str: str = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
    )
    cached_path: Path = Path(cached_path_str)

    logger.info("Проверка структуры данных...")
    validate_schema(cached_path)

    logger.info("Сохранение в целевую директорию...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path = output_path.with_name(output_path.name + ".tmp")
    shutil.copyfile(cached_path, tmp_path)
    tmp_path.replace(output_path)

    logger.info("Сырые данные успешно сохранены в: %s", output_path)


def main() -> None:
    """Точка входа скрипта загрузки."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    download_raw_data(RAW_FILE)


if __name__ == "__main__":
    main()
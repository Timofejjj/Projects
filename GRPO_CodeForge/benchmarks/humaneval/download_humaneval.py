"""Скачивание официального набора OpenAI HumanEval (164 задачи) в локальную папку.

Источники (по порядку надёжности):
  1. GitHub `openai/human-eval` — data/HumanEval.jsonl.gz (официальный, gzip);
  2. Hugging Face Hub — кандидаты-зеркала на случай, если GitHub недоступен.

Примечание: в официальном файле поля test_imports нет — мы сами
восстанавливаем его из строки `from typing import ...` в prompt'е.

Запуск:
    .venv\Scripts\python.exe benchmarks\humaneval\download_humaneval.py

Результат:
    benchmarks\humaneval\data\humaneval.jsonl — 164 задачи (task_id, prompt, test, test_imports)
    benchmarks\humaneval\data\sources.txt     — откуда скачали (для отчёта)
"""

import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
TARGET_FILE = DATA_DIR / "humaneval.jsonl"

REQUIRED_FIELDS = {"task_id", "prompt", "test"}


def _derive_test_imports(prompt: str) -> str:
    """test_imports из строки `from typing import ...` в prompt'е."""
    m = re.search(r"^from typing import (.+)$", prompt, re.MULTILINE)
    return f"from typing import {m.group(1)}" if m else ""

GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)

HF_REPO_ID = "openai/openai_humaneval"
HF_CANDIDATE_PATHS = [
    "data/humaneval.jsonl",
    "humaneval.jsonl",
]


def _save_rows(rows: list[dict]) -> Path:
    """Сохраняет список задач во временный файл и возвращает путь."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DATA_DIR / "humaneval_downloaded.jsonl"
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return tmp


def fetch_from_github() -> tuple[Path, str] | None:
    """Официальный источник: GitHub openai/human-eval (HumanEval.jsonl.gz)."""
    print(f"  скачиваю {GITHUB_RAW_URL}")
    req = urllib.request.Request(GITHUB_RAW_URL, headers={"User-Agent": "course-work-benchmarker"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except Exception as e:
        print(f"  GitHub недоступен: {e}")
        return None

    text = gzip.decompress(raw).decode("utf-8")
    rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    if len(rows) != 164 or not all(REQUIRED_FIELDS <= set(r) for r in rows):
        print(f"  GitHub: некорректная структура ({len(rows)} задач)")
        return None
    for r in rows:
        r.setdefault("test_imports", _derive_test_imports(r["prompt"]))
    return _save_rows(rows), "github:openai/human-eval:data/HumanEval.jsonl.gz"


def _check_jsonl(path: Path) -> bool:
    """Проверка, что JSONL — это HumanEval (164 задачи с нужными полями)."""
    try:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) != 164:
            print(f"  {path.name}: ожидалось 164 задач, получено {len(rows)}")
            return False
        if not all(REQUIRED_FIELDS <= set(r) for r in rows):
            print(f"  {path.name}: отсутствуют обязательные поля")
            return False
        return True
    except Exception as e:
        print(f"  {path.name}: не читается ({e})")
        return False


def fetch_from_huggingface() -> tuple[Path, str] | None:
    """Запасной источник: зеркала на Hugging Face Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    # Сначала смотрим реальный список файлов, чтобы не гадать
    try:
        files = api.list_repo_tree(repo_id=HF_REPO_ID, repo_type="dataset", recursive=True)
        available = [f.path for f in files if str(f.path).endswith(".jsonl")]
        print(f"  файлы в {HF_REPO_ID}: {available}")
        for path in sorted(available, key=lambda p: 0 if "humaneval" in p.lower() else 1):
            local = Path(hf_hub_download(repo_id=HF_REPO_ID, filename=path, repo_type="dataset"))
            if _check_jsonl(local):
                return local, f"huggingface:{HF_REPO_ID}:{path}"
    except Exception as e:
        print(f"  HF list_repo_tree: {e}")

    # Запасной вариант: перебираем известные пути вслепую
    for path in HF_CANDIDATE_PATHS:
        try:
            local = Path(hf_hub_download(repo_id=HF_REPO_ID, filename=path, repo_type="dataset"))
            if _check_jsonl(local):
                return local, f"huggingface:{HF_REPO_ID}:{path}"
        except Exception:
            continue
    return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Поиск источника OpenAI HumanEval (164 задачи) ...")

    source: tuple[Path, str] | None = None
    source = fetch_from_github()

    if source is None:
        print("GitHub не сработал, пробую Hugging Face ...")
        try:
            source = fetch_from_huggingface()
        except Exception as e:
            print(f"  HF: {e}")

    if source is None:
        raise SystemExit(
            "Не удалось скачать HumanEval ни из GitHub, ни из HF. "
            "Проверьте интернет и запустите скрипт повторно."
        )

    local_path, source_desc = source
    # Нормализуем схему: гарантируем поле test_imports
    rows = [
        json.loads(l)
        for l in local_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    for r in rows:
        r.setdefault("test_imports", _derive_test_imports(r["prompt"]))
    with TARGET_FILE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (DATA_DIR / "sources.txt").write_text(
        f"source: {source_desc}\n"
        "note: official OpenAI HumanEval dataset "
        "(Chen et al., 2021, 'Evaluating Large Language Models Trained on Code')\n",
        encoding="utf-8",
    )

    rows = [json.loads(l) for l in TARGET_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Готово: {len(rows)} задач -> {TARGET_FILE}")
    print(f"Источник: {source_desc}")


if __name__ == "__main__":
    main()

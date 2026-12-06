"""Главный модуль дообучения GRPO v4.2-1 поверх checkpoint-100 из v4.2."""

import csv
import json
import logging
import os
from pathlib import Path

from datasets import load_dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from src.core.loader import BASE_MODEL_PATH, load_model_and_tokenizer
from src.core.paths import PROJECT_ROOT
from src.training.rewards import (
    DIAGNOSTICS_FILE,
    correctness_reward_func,
    format_reward_func,
)

# Вес формата в v4.2-1 (в reward_weights; формула format_reward_func не меняется)
FORMAT_WEIGHT_V4_2_1: float = 0.02

# Датасет v4.2-1 (introductory + interview из train_filtered.jsonl)
DATASET_FILE: Path = PROJECT_ROOT / "dataset" / "processed" / "train_v4_2_1.jsonl"

# CSV со скользящей статистикой solve (вне TensorBoard)
SOLVE_LOG_CSV: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "solve_log.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Стартовый адаптер от этапа v4.2 (checkpoint-100): только веса, без optimizer/scheduler state
INIT_ADAPTER_DIR: Path = (
    PROJECT_ROOT / "experiments" / "grpo_v4.2" / "checkpoints" / "checkpoint-100"
)

# Изолированная директория для этапа v4.2-1 (TensorBoard создаст отдельный run в checkpoints/runs)
OUTPUT_DIR: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "checkpoints"
FINAL_ADAPTER_DIR: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "final_adapter"

SYSTEM_PROMPT: str = (
    "You are an expert Python programmer. Follow the required output format exactly."
)


def to_chat(example: dict) -> dict:
    """Подаём промпт из датасета как есть, без искусственных замен."""
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
    }


class SolveStatsCallback(TrainerCallback):
    """Логирование solve_rate / mean_pass_ratio / frac_group_has_success.

    Считается по DIAGNOSTICS_FILE (reward_details_*.jsonl) между вызовами:
    solve = (passed_tests == total_tests and total_tests > 0), независимо от формата.
    Группы = блоки по num_generations записей (последовательность 2 промпта × G за шаг).
    """

    def __init__(self, num_generations: int = 6, csv_path: Path | None = None) -> None:
        self.num_generations = num_generations
        self.csv_path = csv_path or SOLVE_LOG_CSV
        # Поставщик tb_writer (заполняется в main после создания trainer'а):
        # TensorBoardCallback — дефолтный колбэк и срабатывает ДО нас, поэтому
        # logs.update() до него не доходит; пишем скаляры напрямую в его writer.
        self._tb_writer_provider = None
        # offset фиксируется лениво при ПЕРВОМ on_log: trainer создаётся до генераций,
        # и если offset взять в __init__, записи первого шага окажутся "до" него и
        # потеряются. Файл диагностики новый (RUN_ID на import), поэтому стартуем с 0.
        self._offset = 0
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        # При рестарте из чекпоинта: строки с шагов >= checkpoint не сохраняем —
        # они будут воспроизведены заново (те же веса + тот же rng -> тот же
        # порядок данных, подтверждено совпадением pids run 1 / рестарта).
        # Строки до checkpoint (чистые, sandbox был жив) сохраняются.
        resume_from = os.environ.get("RESUME_CHECKPOINT", "").strip()
        if resume_from and self.csv_path.exists():
            resume_step = int(Path(resume_from).name.replace("checkpoint-", ""))
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                rows = [row for row in reader if row and int(float(row[0])) < resume_step]
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["step", "solve_rate", "mean_pass_ratio", "frac_group_has_success"] if header is None else header)
                w.writerows(rows)
            return
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["step", "solve_rate", "mean_pass_ratio", "frac_group_has_success"])

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if not state.is_local_process_zero or not logs:
            return
        try:
            size = DIAGNOSTICS_FILE.stat().st_size
        except OSError:
            return
        if size <= self._offset:
            return
        records: list[dict] = []
        with DIAGNOSTICS_FILE.open("r", encoding="utf-8") as f:
            f.seek(self._offset)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        self._offset = size
        if not records:
            return

        solves = [
            (r["passed_tests"] == r["total_tests"] and r["total_tests"] > 0)
            for r in records
        ]
        pass_ratios = [
            r["passed_tests"] / r["total_tests"] if r["total_tests"] > 0 else 0.0
            for r in records
        ]
        groups = [
            records[i : i + self.num_generations]
            for i in range(0, len(records) - self.num_generations + 1, self.num_generations)
        ]
        frac_group = (
            sum(
                1
                for g in groups
                if any(
                    r["passed_tests"] == r["total_tests"] and r["total_tests"] > 0
                    for r in g
                )
            )
            / len(groups)
            if groups
            else 0.0
        )

        step = state.global_step
        metrics = {
            "train/solve_rate": sum(solves) / len(solves),
            "train/mean_pass_ratio": sum(pass_ratios) / len(pass_ratios),
            "train/frac_group_has_success": frac_group,
        }
        logs.update(metrics)

        # Пишем скаляры напрямую в TB-writer (дефолтный TensorBoardCallback
        # уже отработал на этом on_log — его записей в наших тегах нет).
        try:
            writer = self._tb_writer_provider()
            if writer is not None:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
        except Exception as e:  # метрики не должны ронять обучение
            logger.warning("Не удалось записать solve-метрики в TB: %s", e)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([step, f"{metrics['train/solve_rate']:.6f}",
                                    f"{metrics['train/mean_pass_ratio']:.6f}",
                                    f"{metrics['train/frac_group_has_success']:.6f}"])


def main() -> None:
    # Dry-run: DRY_RUN_STEPS=2 python src/training/train_grpo_v4_2_1.py
    # (2 шага, чекпоинт каждые 2 шага, отдельная папка output)
    dry_run = int(os.environ.get("DRY_RUN_STEPS", "0")) > 0
    max_steps = 2 if dry_run else 400
    save_steps = 2 if dry_run else 25
    output_dir = (
        PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "dry_run"
        if dry_run
        else OUTPUT_DIR
    )

    # Рестарт из чекпоинта (веса + optimizer + scheduler + rng + global_step):
    # RESUME_CHECKPOINT=experiments/grpo_v4.2-1/checkpoints/checkpoint-50
    resume_from = os.environ.get("RESUME_CHECKPOINT", "").strip()
    resume_path = Path(resume_from)
    if not resume_path.is_absolute():
        resume_path = PROJECT_ROOT / resume_path
    if resume_from and not (resume_path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"CHECKPOINT_DIR не найден: {resume_path}")

    if not resume_from and not INIT_ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Стартовый адаптер v4 не найден по пути: {INIT_ADAPTER_DIR}"
        )
    logger.info("Режим: %s (max_steps=%d, save_steps=%d%s)",
                "DRY-RUN" if dry_run else "full run", max_steps, save_steps,
                f", resume={resume_path}" if resume_from else "")

    logger.info("Загрузка 4-битной базовой модели и токенизатора...")
    base_model, tokenizer = load_model_and_tokenizer(BASE_MODEL_PATH)

    # Обязательно для корректной работы gradient_checkpointing поверх 4-bit + LoRA
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
    )

    if resume_from:
        logger.info("Рестарт: подключение LoRA-адаптера из чекпоинта: %s", resume_path)
    else:
        logger.info("Подключение обучаемого LoRA-адаптера из: %s", INIT_ADAPTER_DIR)
    model = PeftModel.from_pretrained(
        base_model,
        str(resume_path if resume_from else INIT_ADAPTER_DIR),
        is_trainable=True,
    )
    model.print_trainable_parameters()

    logger.info("Загрузка датасета: %s", DATASET_FILE)
    dataset = load_dataset("json", data_files=str(DATASET_FILE), split="train")
    dataset = dataset.map(to_chat)  # остальные колонки (input_output, problem_id) сохраняются
    logger.info("В обучении участвует %d задач.", len(dataset))

    logger.info("Конфигурация гиперпараметров GRPO v4.2-1...")
    training_args = GRPOConfig(
        output_dir=str(output_dir),
        run_name="grpo-run-v4.2-1-dry" if dry_run else "grpo-run-v4.2-1",
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=1,
        save_steps=save_steps,
        max_steps=max_steps,

        per_device_train_batch_size=1,
        gradient_accumulation_steps=12,
        num_generations=6,
        max_completion_length=1024,
        temperature=0.7,
        top_p=0.95,
        mask_truncated_completions=True,  # обрезанный мусор не участвует в loss
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to=["tensorboard"],
        bf16=False,
        fp16=False,
        reward_weights=[1.0, FORMAT_WEIGHT_V4_2_1],
        multi_objective_aggregation="sum_then_normalize",
        scale_rewards=False,
    )

    logger.info("Инициализация GRPOTrainer поверх существующего LoRA-адаптера...")
    solve_csv = SOLVE_LOG_CSV if not dry_run else output_dir / "solve_log.csv"
    solve_cb = SolveStatsCallback(num_generations=6, csv_path=solve_csv)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[correctness_reward_func, format_reward_func],
        args=training_args,
        train_dataset=dataset,
        peft_config=None,  # адаптер уже подключён через PeftModel.from_pretrained
        callbacks=[solve_cb],
    )
    # Дефолтный TensorBoardCallback пишет логи ДО наших callbacks, поэтому
    # solve-метрики отдаём его writer'у напрямую (наш on_log идёт после него).
    def _tb_writer():
        for cb in trainer.callback_handler.callbacks:
            if cb.__class__.__name__ == "TensorBoardCallback":
                return getattr(cb, "tb_writer", None)
        return None

    solve_cb._tb_writer_provider = _tb_writer

    logger.info(">>> СТАРТ ДООБУЧЕНИЯ GRPO v4.2-1 <<<")
    # resume_from_checkpoint: восстанавливает optimizer/scheduler/rng/global_step
    # (адаптер уже загружен выше; trainer находит checkpoint-XXX в output_dir)
    trainer.train(resume_from_checkpoint=str(resume_path) if resume_from else None)

    if dry_run:
        logger.info("DRY-RUN завершён. Финальный адаптер не сохраняется.")
        return

    logger.info("Сохранение финального LoRA-адаптера v4.2-1...")
    trainer.save_model(str(FINAL_ADAPTER_DIR))
    tokenizer.save_pretrained(str(FINAL_ADAPTER_DIR))
    logger.info("Обучение завершено! Адаптер сохранён в: %s", FINAL_ADAPTER_DIR)


if __name__ == "__main__":
    main()
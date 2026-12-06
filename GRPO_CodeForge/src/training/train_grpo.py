"""Главный модуль дообучения GRPO v4.2 поверх checkpoint-125 из v4."""

import logging
from pathlib import Path

from datasets import load_dataset
from peft import PeftModel, prepare_model_for_kbit_training
from trl import GRPOConfig, GRPOTrainer

from src.core.loader import BASE_MODEL_PATH, load_model_and_tokenizer
from src.core.paths import PROCESSED_FILE, PROJECT_ROOT
from src.training.rewards import (
    FORMAT_WEIGHT,
    correctness_reward_func,
    format_reward_func,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Стартовый адаптер от этапа v4
INIT_ADAPTER_DIR: Path = (
    PROJECT_ROOT / "experiments" / "grpo_v4" / "checkpoints" / "checkpoint-125"
)

# Изолированная директория для этапа v4.2 (TensorBoard создаст отдельный run в checkpoints/runs)
OUTPUT_DIR: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2" / "checkpoints"
FINAL_ADAPTER_DIR: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2" / "final_adapter"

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


def main() -> None:
    if not INIT_ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Стартовый адаптер v4 не найден по пути: {INIT_ADAPTER_DIR}"
        )

    logger.info("Загрузка 4-битной базовой модели и токенизатора...")
    base_model, tokenizer = load_model_and_tokenizer(BASE_MODEL_PATH)

    # Обязательно для корректной работы gradient_checkpointing поверх 4-bit + LoRA
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
    )

    logger.info("Подключение обучаемого LoRA-адаптера из: %s", INIT_ADAPTER_DIR)
    model = PeftModel.from_pretrained(
        base_model,
        str(INIT_ADAPTER_DIR),
        is_trainable=True,
    )
    model.print_trainable_parameters()

    logger.info("Загрузка датасета: %s", PROCESSED_FILE)
    dataset = load_dataset("json", data_files=str(PROCESSED_FILE), split="train")
    dataset = dataset.map(to_chat)  # остальные колонки (input_output, problem_id) сохраняются
    logger.info("В обучении участвует %d задач.", len(dataset))

    logger.info("Конфигурация гиперпараметров GRPO v4.2...")
    training_args = GRPOConfig(
        output_dir=str(OUTPUT_DIR),
        run_name="grpo-run-v4.2",
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        weight_decay=0.01,
        logging_steps=1,
        save_steps=25,
        max_steps=125,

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
        reward_weights=[1.0, FORMAT_WEIGHT],
        multi_objective_aggregation="sum_then_normalize",
        scale_rewards=False,
    )

    logger.info("Инициализация GRPOTrainer поверх существующего LoRA-адаптера...")
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[correctness_reward_func, format_reward_func],
        args=training_args,
        train_dataset=dataset,
        peft_config=None,  # адаптер уже подключён через PeftModel.from_pretrained
    )

    logger.info(">>> СТАРТ ДООБУЧЕНИЯ GRPO v4.2 <<<")
    trainer.train()

    logger.info("Сохранение финального LoRA-адаптера v4.2...")
    trainer.save_model(str(FINAL_ADAPTER_DIR))
    tokenizer.save_pretrained(str(FINAL_ADAPTER_DIR))
    logger.info("Обучение завершено! Адаптер сохранён в: %s", FINAL_ADAPTER_DIR)


if __name__ == "__main__":
    main()
"""Модуль запуска RL-обучения методом GRPO для Qwen-Coder."""

from pathlib import Path
import torch
from peft import LoraConfig, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

# Путь к локально скачанным весам модели
BASE_MODEL_PATH: Path = (
    Path("models") / "base" / "Qwen2.5-Coder-1.5B-Instruct"
)


def build_quantization_config() -> BitsAndBytesConfig:
    """Создать конфигурацию 4-битного квантования NF4 для QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config() -> LoraConfig:
    """Создать конфигурацию адаптера LoRA для линейных проекций."""
    return LoraConfig(

        #Параметр разложения матрицы delta[W]
        r=8,

        # Множитель для масштабирования
        lora_alpha=16,

        # Параметр Dropout от переобучения
        lora_dropout=0.05,

        # Слои на которые навещиваем алгоритм LoRa
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )


def load_model_and_tokenizer(
    model_path: Path,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Загрузить токенизатор и сжатую в 4 бита модель с явным типом float16."""
    if not model_path.exists():
        raise FileNotFoundError(f"Файлы модели не найдены: {model_path}")

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # для генерации батчем padding должен быть слева

    bnb_config: BitsAndBytesConfig = build_quantization_config()

    # ЯВНО фиксируем torch_dtype=torch.float16 для GTX 1650
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    return model, tokenizer


def main() -> None:
    """Точка входа: проверка корректности загрузки модели в VRAM."""
    print(f"Загрузка модели из: {BASE_MODEL_PATH}")
    model, tokenizer = load_model_and_tokenizer(BASE_MODEL_PATH)
    lora_config: LoraConfig = build_lora_config()

    print("Модель успешно загружена в 4-битном представлении.")
    print(f"Конфигурация LoRA подготовлена: r={lora_config.r}")


if __name__ == "__main__":
    main()
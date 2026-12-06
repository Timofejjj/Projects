import sys
from pathlib import Path

# Корень проекта: D:\BSU\course_Work_2
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# --- ТОЧНЫЕ АБСОЛЮТНЫЕ ПУТИ ---
BASE_MODEL_PATH = PROJECT_ROOT / "models" / "base" / "Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH = PROJECT_ROOT / "experiments" / "grpo_v4" / "checkpoints" / "checkpoint-125"

# Проверка наличия папок перед стартом
if not BASE_MODEL_PATH.exists():
    raise FileNotFoundError(f"❌ Базовая модель не найдена по пути: {BASE_MODEL_PATH}")
if not ADAPTER_PATH.exists():
    raise FileNotFoundError(f"❌ Адаптер GRPO v2 не найден по пути: {ADAPTER_PATH}")

# Твой тестовый промпт
TEST_PROMPT = (
    "Solve the following Python programming task.\n\n"
    "Task:\n"
    "Write a function sum_even_numbers(numbers) that takes a list of integers "
    "and returns the sum of all even numbers in the list. If there are no even numbers, return 0.\n\n"
    "Starter code:\n"
    "def sum_even_numbers(numbers):\n\n"
    "Execution mode: Implement the function sum_even_numbers. Keep the exact function signature.\n\n"
    "You MUST respond using the EXACT format below. Do not add any extra text.\n\n"
    "Format:\n"
    "<think>\n"
    "Your step-by-step reasoning here.\n"
    "</think>\n"
    "<answer>\n"
    "python\n" "# Your valid python code here\n" "\n"
    "</answer>"
)


def generate_response(model, tokenizer, prompt: str) -> str:
    """Генерация ответа моделью в chat-формате."""
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.6,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_tokens = outputs[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def main():
    print("=" * 80)
    print(f"📁 Базовая модель: {BASE_MODEL_PATH}")
    print(f"📁 Адаптер GRPO v4: {ADAPTER_PATH}")
    print("=" * 80)

    # 1. Загрузка токенизатора
    print("\n⏳ Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_PATH), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Конфиг квантования в 4-bit (для экономии VRAM на GTX 1650)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 3. Загрузка базовой модели
    print("⏳ Загрузка базовой модели в VRAM (4-bit)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_PATH),
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    base_model.eval()

    # 4. Запрос к базовой модели
    print("\n🚀 [1/2] Генерация ответа БАЗОВОЙ моделью...")
    base_response = generate_response(base_model, tokenizer, TEST_PROMPT)

    # 5. Подключение LoRA-адаптера
    print("\n⏳ Навешивание LoRA-адаптера поверх базы...")
    grpo_model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
    grpo_model.eval()

    # 6. Запрос к дообученной модели
    print("🚀 [2/2] Генерация ответа ДООБУЧЕННОЙ моделью (GRPO v4)...")
    grpo_response = generate_response(grpo_model, tokenizer, TEST_PROMPT)

    # 7. Вывод результатов
    print("\n\n" + "#" * 80)
    print("### СРАВНЕНИЕ РЕЗУЛЬТАТОВ: БАЗОВАЯ МОДЕЛЬ VS ДООБУЧЕННАЯ GRPO v2 ###")
    print("#" * 80 + "\n")

    print("┌" + "─" * 78 + "┐")
    print("│ 🔵 1. ОТВЕТ БАЗОВОЙ МОДЕЛИ (Zero-Shot, до GRPO):".ljust(79) + "│")
    print("└" + "─" * 78 + "┘")
    print(base_response)
    print("-" * 80)

    print("\n")
    print("┌" + "─" * 78 + "┐")
    print("│ 🟢 2. ОТВЕТ ДООБУЧЕННОЙ МОДЕЛИ (После 100 шагов GRPO v2):".ljust(79) + "│")
    print("└" + "─" * 78 + "┘")
    print(grpo_response)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = r"D:\BSU\course_Work_2\models\base\Qwen2.5-Coder-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="cpu",
    local_files_only=True,
)

model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "Ты полезный ассистент и опытный программист. "
            "Отвечай по-русски, объясняй технические решения."
        ),
    }
]

print("Qwen запущен. Для выхода введи /exit.")

while True:
    user_input = input("\nТы: ").strip()

    if user_input.lower() in {"/exit", "/quit"}:
        break

    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(
        outputs[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    print(f"\nQwen: {answer}")

    messages.append({"role": "assistant", "content": answer})

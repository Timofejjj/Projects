"""Веб-стенд для дообученной модели grpo_v4.2-1 final.

Модель: Qwen2.5-Coder-1.5B-Instruct + LoRA-адаптер (4-bit NF4 QLoRA),
загрузка и генерация — как в бенчмарках APPS-200 и HumanEval.

Запуск:
    .venv/Scripts/python.exe web_stand/app.py

Сервер слушает 0.0.0.0:8000. Для шаринга:
    tailscale funnel --bg 8000
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

STAND_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = STAND_DIR.parent
BASE_MODEL_PATH: Path = PROJECT_ROOT / "models" / "base" / "Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH: Path = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "final_adapter"
LOGS_DIR: Path = STAND_DIR / "logs"
LOG_FILE: Path = LOGS_DIR / "messages.jsonl"

# Теги собираются из частей: исходник не содержит цельных тегов.
LT: str = chr(60)
GT: str = chr(62)
NL: str = chr(10)
THINK_OPEN: str = f"{LT}think{GT}" + NL
THINK_CLOSE: str = f"{LT}/think{GT}"
ANSWER_OPEN: str = f"{LT}answer{GT}"
ANSWER_CLOSE: str = f"{LT}/answer{GT}"

# Бюджет контекста для GTX 1650 4 GB: вход <= 3072 + вывод <= 1024 = 4096.
MAX_NEW_TOKENS: int = 1024
MAX_TOTAL_TOKENS: int = 4096
MAX_INPUT_TOKENS: int = MAX_TOTAL_TOKENS - MAX_NEW_TOKENS

PREFILL: str = THINK_OPEN
TEMPERATURE: float = 0.7
TOP_P: float = 0.95

MODEL: PeftModel | None = None
TOKENIZER: AutoTokenizer | None = None
DEVICE: torch.device | None = None
GEN_LOCK: threading.Lock = threading.Lock()
LOG_LOCK: threading.Lock = threading.Lock()

# Родной system prompt — с ним модель дообучалась (APPS/GRPO) и проходила бенчмарки.
TRAINING_PROMPT: str = f"""You are an expert Python programmer. Follow the required output format exactly.

You MUST respond using the EXACT format below. Do not add any extra text.

Format:
{THINK_OPEN}Your step-by-step reasoning here.
{THINK_CLOSE}
{ANSWER_OPEN}
Your answer here. Put any code inside a ```python block.
{ANSWER_CLOSE}"""

# Разговорный system prompt — универсальный, для любых тем.
CHAT_PROMPT: str = f"""You are a helpful assistant. Follow the required output format exactly.

You MUST respond using the EXACT format below. Do not add any extra text.

Format:
{THINK_OPEN}Your step-by-step reasoning here.
{THINK_CLOSE}
{ANSWER_OPEN}
Your answer here. If your answer includes code, put it inside a markdown code block.
{ANSWER_CLOSE}"""

PROMPTS: dict[str, str] = {
    "training": TRAINING_PROMPT,
    "chat": CHAT_PROMPT,
}
DEFAULT_PROMPT_MODE: str = "chat"


def load_model() -> None:
    """Загрузить базу (4-bit NF4, fp16) и LoRA-адаптер — как в бенчмарках."""
    global MODEL, TOKENIZER, DEVICE
    print(f"[stand] Загрузка базы: {BASE_MODEL_PATH}", flush=True)
    TOKENIZER = AutoTokenizer.from_pretrained(str(BASE_MODEL_PATH), trust_remote_code=True)
    if TOKENIZER.pad_token is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    # Грузим на CPU и переносим на GPU: на Windows CUDA-путь safetensors
    # падает с WinError 1455 (нехватка commit), а CPU-путь стабилен.
    base = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_PATH),
        quantization_config=bnb,
        device_map="cpu",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    base.to("cuda")
    print(f"[stand] Подключение адаптера: {ADAPTER_PATH}", flush=True)
    MODEL = PeftModel.from_pretrained(base, str(ADAPTER_PATH))
    MODEL.eval()
    DEVICE = next(MODEL.parameters()).device
    print(f"[stand] Модель готова, устройство: {DEVICE}", flush=True)


def strip_think_block(text: str) -> str:
    """Оставить от ответа ассистента только содержимое answer (для истории)."""
    text = text.strip()
    if text.startswith(THINK_OPEN):
        text = text[len(THINK_OPEN):]
        i = text.find(THINK_CLOSE)
        text = text[i + len(THINK_CLOSE):] if i != -1 else ""
    a = text.find(ANSWER_OPEN)
    if a != -1:
        text = text[a + len(ANSWER_OPEN):]
        c = text.find(ANSWER_CLOSE)
        if c != -1:
            text = text[:c]
    return text.strip()


def parse_completion(full: str) -> tuple[str, str]:
    """Разобрать полный текст модели на (think, answer), терпимо к незакрытым тегам.

    Фолбэки:
    - блок размышлений открыт, но не закрыт: всё после него (до answer или до конца);
    - answer открыт, но не закрыт: всё после него;
    - answer нет, но блок размышлений закрыт: всё после закрывающего тега;
    - тегов нет совсем: весь текст целиком идёт в answer.
    """
    text = full.strip()
    think = ""
    after_think = text

    i = text.find(THINK_OPEN)
    if i != -1:
        rest = text[i + len(THINK_OPEN):]
        close = rest.find(THINK_CLOSE)
        ans = rest.find(ANSWER_OPEN)
        if close != -1 and (ans == -1 or close < ans):
            think = rest[:close].strip()
            after_think = rest[close + len(THINK_CLOSE):]
        elif ans != -1:
            think = rest[:ans].strip()
            after_think = rest[ans:]
        else:
            think = rest.strip()
            after_think = ""

    a = after_think.find(ANSWER_OPEN)
    if a != -1:
        inner = after_think[a + len(ANSWER_OPEN):]
        c = inner.find(ANSWER_CLOSE)
        answer = (inner[:c] if c != -1 else inner).strip()
    else:
        answer = after_think.strip()
    return think, answer


def _append_log(record: dict[str, Any]) -> None:
    """Дописать запись в logs/messages.jsonl."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with LOG_LOCK:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + NL)


class ChatRequest(BaseModel):
    session_id: str = Field(default="local", max_length=128)
    messages: list[dict[str, str]] = Field(min_length=1)
    prompt_mode: str = Field(default="chat", max_length=20)


print("[stand] Инициализация модели (4-bit NF4 + LoRA), ~30-60 с...", flush=True)
_t0 = time.time()
load_model()
print(f"[stand] Инициализация заняла {time.time() - _t0:.1f} с", flush=True)

app = FastAPI(title="GRPO v4.2-1 web stand")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STAND_DIR / "index.html")


@app.get("/api/ping")
def ping() -> dict[str, Any]:
    return {
        "ok": True,
        "max_context_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "device": str(DEVICE),
        "prompt_modes": sorted(PROMPTS.keys()),
        "default_prompt_mode": DEFAULT_PROMPT_MODE,
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> Any:
    started = time.time()
    msgs: list[dict[str, str]] = []
    for m in req.messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        if role == "assistant":
            content = strip_think_block(content)
        if content:
            msgs.append({"role": role, "content": content})

    if not msgs or msgs[-1]["role"] != "user":
        return JSONResponse(
            {"error": "История должна заканчиваться сообщением пользователя."},
            status_code=400,
        )

    user_message = msgs[-1]["content"]
    mode = req.prompt_mode if req.prompt_mode in PROMPTS else DEFAULT_PROMPT_MODE
    prompt_messages = [{"role": "system", "content": PROMPTS[mode]}, *msgs]
    prompt = TOKENIZER.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    ) + PREFILL
    input_ids = TOKENIZER(prompt, add_special_tokens=False)["input_ids"]
    prompt_tokens = len(input_ids)

    base_record: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": req.session_id,
        "user_message": user_message,
        "prompt_mode": mode,
        "prompt_tokens": prompt_tokens,
        "max_context_tokens": MAX_INPUT_TOKENS,
    }

    if prompt_tokens > MAX_INPUT_TOKENS:
        elapsed = round(time.time() - started, 3)
        error = (
            f"Контекст переполнен: {prompt_tokens} > {MAX_INPUT_TOKENS} токенов. "
            "Начните новый чат."
        )
        _append_log({
            **base_record, "raw_output": "", "think": "", "answer": "",
            "completion_tokens": 0, "elapsed_sec": elapsed,
            "context_full": True, "error": error,
        })
        return {
            "think": "", "answer": "", "raw": "",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 0,
            "max_context_tokens": MAX_INPUT_TOKENS,
            "context_full": True,
            "elapsed_sec": elapsed,
            "error": error,
        }

    try:
        with GEN_LOCK:
            inputs = torch.tensor([input_ids], device=DEVICE)
            with torch.inference_mode():
                output = MODEL.generate(
                    inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    pad_token_id=TOKENIZER.eos_token_id,
                )
            new_ids = output[0, prompt_tokens:]
            raw_text = TOKENIZER.decode(new_ids, skip_special_tokens=True)
            completion_tokens = int(new_ids.shape[0])
    except Exception as exc:
        elapsed = round(time.time() - started, 3)
        error = f"Ошибка генерации: {exc}"
        _append_log({
            **base_record, "raw_output": "", "think": "", "answer": "",
            "completion_tokens": 0, "elapsed_sec": elapsed,
            "context_full": False, "error": error,
        })
        return JSONResponse({"error": error}, status_code=500)

    full_completion = PREFILL + raw_text
    think, answer = parse_completion(full_completion)
    elapsed = round(time.time() - started, 3)

    _append_log({
        **base_record, "raw_output": full_completion, "think": think,
        "answer": answer, "completion_tokens": completion_tokens,
        "elapsed_sec": elapsed, "context_full": False, "error": None,
    })

    return {
        "think": think,
        "answer": answer,
        "raw": full_completion,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "max_context_tokens": MAX_INPUT_TOKENS,
        "context_full": False,
        "elapsed_sec": elapsed,
        "error": None,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)

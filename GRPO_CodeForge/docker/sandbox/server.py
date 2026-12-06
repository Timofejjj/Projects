"""HTTP-сервер изолированного выполнения задач APPS внутри Docker."""

import importlib.util
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("sandbox_server")

sys.set_int_max_str_digits(50_000)


def normalize_val(val: object) -> str:
    """Безопасная строковая нормализация для stdin/stdout."""
    if isinstance(val, (list, tuple)):
        return "\n".join(str(x) for x in val).strip()
    return str(val).strip()


def compare_outputs(actual: object, expected: object) -> bool:
    """Сравнение фактического вывода с эталоном с учётом специфики APPS."""
    if actual == expected:
        return True
    if isinstance(expected, list) and len(expected) == 1 and actual == expected[0]:
        return True
    if normalize_val(actual) == normalize_val(expected):
        return True
    try:
        if abs(float(actual) - float(expected)) < 1e-5:
            return True
    except (ValueError, TypeError):
        pass
    return False


# Общий дедлайн одного /evaluate-запроса (чуть меньше клиентских 30 с,
# чтобы сервер не оставался дольше, чем клиент ждёт ответ).
REQUEST_DEADLINE_SEC = 28.0

# Один /evaluate-запрос за раз. GRPO-клиент сериализует запросы своим
# threading.Lock, но при обрыве клиентского таймаута поток-орфан
# ThreadingHTTPServer продолжал бы работу (накопление → деградация
# WSL-VM, дедлайн ~шаг 53 каждого рана). Семафор + дедлайн гарантируют,
# что нагрузка на VM всегда предсказуема, а /health остаётся живым.
_EVALUATE_SEMAPHORE = threading.BoundedSemaphore(1)


def evaluate_task(task_data: dict[str, Any]) -> dict[str, Any]:
    """Выполнить тестирование одного решения задачи."""
    code: str = task_data.get("code", "")
    inputs: list[Any] = task_data.get("inputs", [])
    expected_outputs: list[Any] = task_data.get("outputs", [])
    fn_name: str | None = task_data.get("fn_name")
    total: int = len(inputs)
    deadline = time.monotonic() + REQUEST_DEADLINE_SEC

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        user_script_path = f.name

    passed = 0
    first_failure = "passed"
    first_err = ""

    try:
        # Режим 1: Вызовы функций (fn_name)
        if fn_name:
            for inp, exp in zip(inputs, expected_outputs):
                if time.monotonic() > deadline:
                    if first_failure == "passed":
                        first_failure, first_err = "timeout", f"Request deadline exceeded ({REQUEST_DEADLINE_SEC:.0f}s)"
                    break
                worker_cmd = [
                    sys.executable, "-c",
                    (
                        "import sys, json, importlib.util\n"
                        "spec = importlib.util.spec_from_file_location('u', '" + user_script_path + "')\n"
                        "m = importlib.util.module_from_spec(spec)\n"
                        "spec.loader.exec_module(m)\n"
                        "fn = getattr(m, sys.argv[1], None)\n"
                        "if not fn and hasattr(m, 'Solution'):\n"
                        "    fn = getattr(m.Solution(), sys.argv[1], None)\n"
                        "if not fn:\n"
                        "    print('__NOT_FOUND__')\n"
                        "    sys.exit(0)\n"
                        "arg = json.loads(sys.argv[2])\n"
                        "res = fn(*arg) if isinstance(arg, list) else fn(arg)\n"
                        "print('__OUT__' + json.dumps(res))\n"
                    ),
                    fn_name,
                    json.dumps(inp),
                ]
                try:
                    p = subprocess.run(worker_cmd, capture_output=True, text=True, timeout=2.0)
                    if p.returncode != 0:
                        err = p.stderr.strip()[:200]
                        status = "syntax_error" if "syntaxerror" in err.lower() else "runtime_error"
                        if first_failure == "passed":
                            first_failure, first_err = status, err
                        continue

                    out = p.stdout.strip()
                    if "__NOT_FOUND__" in out:
                        if first_failure == "passed":
                            first_failure, first_err = "runtime_error", f"Function {fn_name} not found"
                        continue

                    if "__OUT__" in out:
                        actual = json.loads(out.split("__OUT__")[-1].strip())
                        if compare_outputs(actual, exp):
                            passed += 1
                        else:
                            if first_failure == "passed":
                                first_failure, first_err = "wrong_answer", f"Expected {exp}, got {actual}"
                    else:
                        if first_failure == "passed":
                            first_failure, first_err = "runtime_error", "No output emitted"
                except subprocess.TimeoutExpired:
                    if first_failure == "passed":
                        first_failure, first_err = "timeout", "Execution timed out (2s)"
                except Exception as e:
                    if first_failure == "passed":
                        first_failure, first_err = "runtime_error", str(e)

        # Режим 2: Консольный ввод/вывод (stdin / stdout)
        else:
            for inp, exp in zip(inputs, expected_outputs):
                if time.monotonic() > deadline:
                    if first_failure == "passed":
                        first_failure, first_err = "timeout", f"Request deadline exceeded ({REQUEST_DEADLINE_SEC:.0f}s)"
                    break
                stdin_str = inp if isinstance(inp, str) else "\n".join(map(str, inp)) + "\n"
                exp_norm = normalize_val(exp)
                try:
                    p = subprocess.run(
                        [sys.executable, user_script_path],
                        input=stdin_str,
                        text=True,
                        capture_output=True,
                        timeout=2.0,
                    )
                    if p.returncode != 0:
                        err = p.stderr.strip()[:200]
                        status = "syntax_error" if "syntaxerror" in err.lower() else "runtime_error"
                        if first_failure == "passed":
                            first_failure, first_err = status, err
                        continue

                    actual_out = p.stdout.strip()
                    if len(actual_out) > 50_000:
                        if first_failure == "passed":
                            first_failure, first_err = "output_limit", "Output exceeded 50KB"
                        continue

                    if actual_out == exp_norm:
                        passed += 1
                    else:
                        if first_failure == "passed":
                            first_failure, first_err = "wrong_answer", f"Expected '{exp_norm[:40]}', got '{actual_out[:40]}'"
                except subprocess.TimeoutExpired:
                    if first_failure == "passed":
                        first_failure, first_err = "timeout", "Execution timed out (2s)"
                except Exception as e:
                    if first_failure == "passed":
                        first_failure, first_err = "runtime_error", str(e)

    finally:
        Path(user_script_path).unlink(missing_ok=True)

    final_status = "passed" if (passed == total and total > 0) else first_failure
    return {"passed": passed, "total": total, "status": final_status, "err": first_err}


class SandboxHTTPHandler(BaseHTTPRequestHandler):
    """Обработчик HTTP-запросов от Python-клиента."""

    def do_GET(self) -> None:
        """Health-check эндпоинт."""
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "healthy"}')
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        """Эндпоинт выполнения тестов /evaluate (один за раз)."""
        if self.path == "/evaluate":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            with _EVALUATE_SEMAPHORE:
                try:
                    task_data = json.loads(body)
                    result = evaluate_task(task_data)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(result).encode("utf-8"))
                except Exception as e:
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"passed": 0, "total": 1, "status": "system_error", "err": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        """Отключаем избыточные логи каждого запроса."""
        pass


def run_server(port: int = 5050) -> None:
    """Запустить сервер на 0.0.0.0:5050.

    ThreadingHTTPServer + семафор на /evaluate (один запрос за раз). Клиент
    тоже сериализует (threading.Lock в runner.py). Защита от накопления
    орфанных потоков, деградировавших WSL-VM в ранних ранах (дедлайн ~шаг
    53: 100% timeout/30с, затем system_error), — дедлайн REQUEST_DEADLINE_SEC
    внутри evaluate_task.
    """
    server = ThreadingHTTPServer(("0.0.0.0", port), SandboxHTTPHandler)
    logger.info("Sandbox HTTP daemon listening on port %d...", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
        server.server_close()


if __name__ == "__main__":
    run_server()
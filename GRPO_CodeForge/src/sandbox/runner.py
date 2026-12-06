"""Модуль клиента для общения с постоянным Docker-сервисом песочницы."""

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
import warnings

logger = logging.getLogger(__name__)

SANDBOX_URL: str = "http://127.0.0.1:5050/evaluate"
HEALTH_URL: str = "http://127.0.0.1:5050/health"

# Сериализация запросов: на сервере один поток на запрос, и при накоплении
# параллельных evaluate() (GRPO генерирует 72/шаг, worker-потоки) WSL-VM
# деградирует (дедлайн ~шаг 53/ран). Один запрос за раз держит нагрузку
# на предсказуемом уровне (24 тест-процесса подряд, без пиков).
_EVALUATE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Полный результат тестирования сгенерированного кода."""
    passed_tests: int
    total_tests: int
    success_rate: float
    failure_reason: str
    error_message: str
    execution_time_sec: float


class DockerSandbox:
    """Клиент долгоживущего сервиса песочницы."""

    def __init__(self, endpoint_url: str = SANDBOX_URL) -> None:
        self.endpoint_url = endpoint_url
        self._check_health()

    def _check_health(self) -> None:
        """Проверить, что Docker-контейнер запущен и слушает порт 5050."""
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=2.0) as resp:
                if resp.status != 200:
                    raise ConnectionError()
        except Exception:
            raise ConnectionError(
                "\n[ОШИБКА]: Сервис песочницы Docker не запущен!\n"
                "Запусти контейнер в терминале командой: docker compose up -d\n"
            ) from None

    def evaluate(self, code: str, raw_input_output: str) -> ExecutionResult:
        """Отправить решение на тестирование в постоянный Docker-сервис."""
        start_time = time.perf_counter()

        # 1. Валидация схемы данных на клиенте
        try:
            io_data: dict[str, Any] = json.loads(raw_input_output)
            inputs = io_data.get("inputs", [])
            outputs = io_data.get("outputs", [])
            fn_name = io_data.get("fn_name")
            total_tests = len(inputs)

            if not inputs or not outputs or len(inputs) != len(outputs):
                duration = round(time.perf_counter() - start_time, 3)
                return ExecutionResult(0, total_tests, 0.0, "invalid_test_data", "Bad test schema", duration)
        except Exception as e:
            return ExecutionResult(0, 1, 0.0, "invalid_test_data", str(e), 0.0)

        # 2. Быстрый синтаксический фильтр до отправки по сети
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # глушим SyntaxWarning от кода модели
                compile(code, "<string>", "exec")
        except SyntaxError as e:
            duration = round(time.perf_counter() - start_time, 3)
            return ExecutionResult(0, total_tests, 0.0, "syntax_error", str(e), duration)

        # 3. Отправка POST-запроса в локальный Docker-сервис
        payload = json.dumps({
            "code": code,
            "inputs": inputs,
            "outputs": outputs,
            "fn_name": fn_name,
        }).encode("utf-8")

        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            # Сериализация: только один /evaluate на сервер за раз
            with _EVALUATE_LOCK:
                with urllib.request.urlopen(req, timeout=30.0) as response:
                    duration = round(time.perf_counter() - start_time, 3)
                    res_data = json.loads(response.read().decode("utf-8"))

                    passed = int(res_data.get("passed", 0))
                    tot = int(res_data.get("total", total_tests))
                    rate = round(passed / tot, 4) if tot > 0 else 0.0
                    return ExecutionResult(
                        passed, tot, rate,
                        res_data.get("status", "unknown"),
                        res_data.get("err", ""),
                        duration,
                    )
        except Exception as e:
            duration = round(time.perf_counter() - start_time, 3)
            reason = "timeout" if "timed out" in str(e).lower() else "system_error"
            return ExecutionResult(0, total_tests, 0.0, reason, str(e), duration)

def main() -> None:
    """Проверка доступности и сценариев работы постоянного сервиса."""
    logging.basicConfig(level=logging.INFO)
    print("Подключение к постоянному сервису Docker-песочницы...")
    sandbox = DockerSandbox()

    print("=== ТЕСТИРОВАНИЕ СЕРВИСА ЧЕРЕЗ HTTP ===")

    # 1. Валидный stdin
    io_stdin = json.dumps({"inputs": ["2\n3", "10\n20"], "outputs": [5, 30]})
    res = sandbox.evaluate("import sys\nprint(sum(map(int, sys.stdin.read().split())))", io_stdin)
    assert res.passed_tests == 2 and res.failure_reason == "passed", f"Fail 1: {res}"
    print(f"1. [stdin] Пройдено: 2/2 за {res.execution_time_sec} сек")

    # 2. Частичный успех
    io_part = json.dumps({"inputs": ["2\n3", "10\n20"], "outputs": [5, 999]})
    res = sandbox.evaluate("import sys\nprint(sum(map(int, sys.stdin.read().split())))", io_part)
    assert res.passed_tests == 1 and res.failure_reason == "wrong_answer", f"Fail 2: {res}"
    print(f"2. [Частичный успех] Пройдено: 1/2 за {res.execution_time_sec} сек")

    # 3. Валидная функция (fn_name)
    io_fn = json.dumps({"fn_name": "add", "inputs": [[2, 3], [10, 20]], "outputs": [5, 30]})
    res = sandbox.evaluate("def add(a, b):\n    return a + b", io_fn)
    assert res.passed_tests == 2 and res.failure_reason == "passed", f"Fail 3: {res}"
    print(f"3. [fn_name] Пройдено: 2/2 за {res.execution_time_sec} сек")

    # 4. Валидный Solution
    res = sandbox.evaluate("class Solution:\n    def add(self, a, b):\n        return a + b", io_fn)
    assert res.passed_tests == 2 and res.failure_reason == "passed", f"Fail 4: {res}"
    print(f"4. [Solution] Пройдено: 2/2 за {res.execution_time_sec} сек")

    # 5. Синтаксис
    res = sandbox.evaluate("def def add: pass", io_fn)
    assert res.passed_tests == 0 and res.failure_reason == "syntax_error", f"Fail 5: {res}"
    print(f"5. [Синтаксис] Пройдено: 0/2 за {res.execution_time_sec} сек")

    # 6. Таймаут
    res = sandbox.evaluate("while True: pass", io_stdin)
    assert res.passed_tests == 0 and res.failure_reason == "timeout", f"Fail 6: {res}"
    print(f"6. [Таймаут] Пройдено: 0/2 за {res.execution_time_sec} сек")

    print("\nСЕРВИС ПЕСОЧНИЦЫ РАБОТАЕТ БЕЗУПРЕЧНО!")


if __name__ == "__main__":
    main()
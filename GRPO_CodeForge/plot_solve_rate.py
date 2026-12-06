"""График solve_rate для grpo_v4.2-1.

Читает solve_log.csv (train/solve_rate, train/mean_pass_ratio,
train/frac_group_has_success) и рисует скользящее среднее по 25 шагов.
Для сравнения — solve rate ранa v4.2 (reward_details_20261122_231743.jsonl,
12 записей/шаг = 2 промпта x G6) пунктирной линией.

Сохраняет: experiments/grpo_v4.2-1/solve_rate.png
Запуск: python plot_solve_rate.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
SOLVE_CSV = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "solve_log.csv"
V42_LOG = PROJECT_ROOT / "experiments" / "grpo_v4.2" / "logs" / "reward_details_20261122_231743.jsonl"
OUT_PNG = PROJECT_ROOT / "experiments" / "grpo_v4.2-1" / "solve_rate.png"
WINDOW = 25
V42_PER_STEP = 12  # 2 промпта/шаг * G=6


def load_solve_csv(path: Path) -> tuple[list[int], dict[str, list[float]]]:
    steps: list[int] = []
    metrics: dict[str, list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            for k in ("solve_rate", "mean_pass_ratio", "frac_group_has_success"):
                metrics[k].append(float(row[k]))
    return steps, metrics


def load_v42_solve_rate(path: Path) -> tuple[list[int], list[float]]:
    """Solve rate ранa v4.2: по 12 записей на шаг."""
    if not path.exists():
        return [], []
    by_step: dict[int, list[bool]] = defaultdict(list)
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            solve = r["passed_tests"] == r["total_tests"] and r["total_tests"] > 0
            by_step[(n - 1) // V42_PER_STEP + 1].append(solve)  # 1-based шаг
    steps = sorted(by_step)
    rates = [sum(v) / len(v) for v in (by_step[s] for s in steps)]
    return steps, rates


def moving_avg(values: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        seg = values[lo : i + 1]
        out.append(sum(seg) / len(seg))
    return out


def main() -> None:
    if not SOLVE_CSV.exists():
        raise SystemExit(f"Не найден {SOLVE_CSV} — обучение ещё не писало solve_log.csv")

    steps, metrics = load_solve_csv(SOLVE_CSV)
    v42_steps, v42_rates = load_v42_solve_rate(V42_LOG)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    if v42_rates:
        ax1.plot(v42_steps, moving_avg(v42_rates, WINDOW), "--", color="tab:blue",
                 label=f"v4.2 (reward_details, window {WINDOW})", alpha=0.8)
        ax1.plot(v42_steps, v42_rates, "--", color="tab:blue", alpha=0.25, label="v4.2 per step")
    ax1.plot(steps, moving_avg(metrics["solve_rate"], WINDOW), "-", color="tab:red",
             linewidth=2, label=f"v4.2-1 solve_rate (window {WINDOW})")
    ax1.plot(steps, metrics["solve_rate"], "-", color="tab:red", alpha=0.25, label="v4.2-1 per step")
    ax1.set_ylabel("solve_rate (passed==total)")
    ax1.set_title("GRPO v4.2-1: solve rate during training")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(steps, moving_avg(metrics["mean_pass_ratio"], WINDOW), "-",
             color="tab:green", linewidth=2, label=f"mean_pass_ratio (window {WINDOW})")
    ax2.plot(steps, moving_avg(metrics["frac_group_has_success"], WINDOW), "-",
             color="tab:orange", linewidth=2, label=f"frac_group_has_success (window {WINDOW})")
    ax2.set_ylabel("ratio")
    ax2.set_xlabel("step")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    print(f"Сохранено: {OUT_PNG}")
    print(f"v4.2-1: {len(steps)} шагов (solve_rate пер. среднее = {moving_avg(metrics['solve_rate'], WINDOW)[-1]:.3f})")
    if v42_rates:
        print(f"v4.2: {len(v42_rates)} шагов (solve_rate per step, last = {v42_rates[-1]:.3f})")


if __name__ == "__main__":
    main()

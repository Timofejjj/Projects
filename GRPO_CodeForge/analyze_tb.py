"""Анализ графиков TensorBoard: текущий ран v4.2-1 (Dec01_01-52) vs база v4.2 (Nov22_23-17)."""
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load(d):
    ea = EventAccumulator(d)
    ea.Reload()
    data = {}
    for t in ea.Tags()["scalars"]:
        data[t] = [(e.step, e.value) for e in ea.Scalars(t)]
    return data


cur = load(r"D:\BSU\course_Work_2\experiments\grpo_v4.2-1\checkpoints\runs\Dec01_01-52-24_Lenovo")
base = load(r"D:\BSU\course_Work_2\experiments\grpo_v4.2\checkpoints\runs\Nov22_23-17-56_Lenovo")

steps_cur = sorted({s for s, v in cur["train/loss"]})
steps_base = sorted({s for s, v in base.get("train/loss", [])})
print(f"CUR  steps: {steps_cur[0]}..{steps_cur[-1]}  (n={len(steps_cur)})")
print(f"BASE steps: {steps_base[0]}..{steps_base[-1]}  (n={len(steps_base)})")
print()


def phases(d, tag, a, b):
    recs = [v for s, v in d.get(tag, []) if a <= s <= b]
    if not recs:
        return None
    return sum(recs) / len(recs), min(recs), max(recs), len(recs)


def show(label, w):
    if w is None:
        print(f"  {label:28s}: -")
        return
    print(f"  {label:28s}: mean={w[0]:.3f}  min={w[1]:.3f}  max={w[2]:.3f}  [n={w[3]}]")


KEY = [
    "train/reward",
    "train/rewards/correctness_reward_func/mean",
    "train/solve_rate",
    "train/mean_pass_ratio",
    "train/frac_group_has_success",
    "train/loss",
    "train/entropy",
    "train/grad_norm",
    "train/completions/mean_length",
    "train/step_time",
    "train/frac_reward_zero_std",
]

a0, b0 = steps_cur[0], steps_cur[-1]
mid = (a0 + b0) // 2
third = a0 + (b0 - a0) // 3
twothird = a0 + 2 * (b0 - a0) // 3

print("=" * 78)
print("ТЕКУЩИЙ РАН v4.2-1 (Dec01_01-52) — по фазам (mean/min/max)")
print("=" * 78)
for tag in KEY:
    print(f"\n{tag}")
    show(f"start  {a0}-{third}", phases(cur, tag, a0, third))
    show(f"mid    {third + 1}-{twothird}", phases(cur, tag, third + 1, twothird))
    show(f"end    {twothird + 1}-{b0}", phases(cur, tag, twothird + 1, b0))

b_a, b_b = steps_base[0], steps_base[-1]
b_third = b_a + (b_b - b_a) // 3
print()
print("=" * 78)
print("БАЗА v4.2 (Nov22_23-17) — по фазам")
print("=" * 78)
for tag in ["train/reward", "train/solve_rate", "train/mean_pass_ratio",
            "train/entropy", "train/completions/mean_length"]:
    print(f"\n{tag}")
    show(f"start  {b_a}-{b_third}", phases(base, tag, b_a, b_third))
    show(f"end    {b_third + 1}-{b_b}", phases(base, tag, b_third + 1, b_b))

# линейный тренд solve_rate текущего рана
import numpy as np
pts = [(s, v) for s, v in cur.get("train/solve_rate", [])]
if pts:
    xs = np.array([s for s, _ in pts], dtype=float)
    ys = np.array([v for _, v in pts], dtype=float)
    slope = np.polyfit(xs, ys, 1)[0]
    r = np.corrcoef(xs, ys)[0, 1]
    print(f"\n=== ТРЕНД train/solve_rate (текущий ран) ===")
    print(f"  slope = {slope:.5f} /step  ({100 * slope * 100:+.2f} п.п. на 100 шагов)  corr={r:+.3f}")
pts = [(s, v) for s, v in cur.get("train/mean_pass_ratio", [])]
if pts:
    xs = np.array([s for s, _ in pts], dtype=float)
    ys = np.array([v for _, v in pts], dtype=float)
    slope = np.polyfit(xs, ys, 1)[0]
    r = np.corrcoef(xs, ys)[0, 1]
    print(f"=== ТРЕНД train/mean_pass_ratio ===")
    print(f"  slope = {slope:.5f} /step  ({100 * slope * 100:+.2f} п.п. на 100 шагов)  corr={r:+.3f}")
pts = [(s, v) for s, v in cur.get("train/entropy", [])]
if pts:
    xs = np.array([s for s, _ in pts], dtype=float)
    ys = np.array([v for _, v in pts], dtype=float)
    slope = np.polyfit(xs, ys, 1)[0]
    r = np.corrcoef(xs, ys)[0, 1]
    print(f"=== ТРЕНД train/entropy ===")
    print(f"  slope = {slope:.5f} /step  corr={r:+.3f}")
print("DONE")

# -*- coding: utf-8 -*-
"""Сверка: (1) total reward == correctness + 0.02*format по всем step-строкам train.log;
(2) epoch-арифметика: 2 промпта/шаг (12 компл. / 6 генераций), N=2553;
(3) строка с размером датасета в train.log, если есть."""
import ast
import re

LOG = r"D:\BSU\course_Work_2\experiments\grpo_v4.2-1\train.log"
lines = [l.strip() for l in open(LOG, encoding="utf-8", errors="replace") if l.strip()]

steps = []
for l in lines:
    if l.startswith("{"):
        try:
            d = ast.literal_eval(l)
        except Exception:
            continue
        if isinstance(d, dict) and "loss" in d and "epoch" in d:
            steps.append(d)

print("step-строк:", len(steps))
print("первая:", steps[0].get("step"), "epoch=", steps[0]["epoch"])
print("последняя:", steps[-1].get("step"), "epoch=", steps[-1]["epoch"])

# (1) reward math
bad = 0
worst = 0.0
for d in steps:
    try:
        c = float(d["rewards/correctness_reward_func/mean"])
        f = float(d["rewards/format_reward_func/mean"])
        t = float(d["reward"])
        diff = abs(t - (c + 0.02 * f))
        worst = max(worst, diff)
        if diff > 0.005:
            bad += 1
            if bad <= 5:
                print(f"  RASHE: step {d.get('step')}: corr={c:.4f} fmt={f:.4f} -> {c+0.02*f:.4f} vs logged {t:.4f}")
    except (KeyError, ValueError):
        pass
print(f"(1) reward-math: расхождений >0.005: {bad}/{len(steps)}, max diff = {worst:.5f}")

# (2) epoch: N=2553, 2 промпта на оптимизационный шаг;
# resume из checkpoint-50 => первая строка = шаг 50
N = 2553
n = len(steps)
# resume из checkpoint-50: первая лог-строка = шаг 51, последняя = шаг 51+n-1
sf, sl = 51, 51 + n - 1
print(f"(2) step-строк: {n} (шаги {sf}..{sl})")
print(f"    начало: шаг {sf} -> epoch {sf*2/N:.4f} (лог: {float(steps[0]['epoch']):.4f})")
print(f"    конец:  шаг {sl} -> epoch {sl*2/N:.4f} (лог: {float(steps[-1]['epoch']):.4f})")

# (3) строка про размер датасета
for l in lines:
    if not l.startswith("{") and ("участвует" in l or "tasks" in l.lower() or "dataset" in l.lower() or "2553" in l):
        print("(3)", l[:200])

# (4) NaN/inf
txt = "\n".join(lines)
print("(4) nan/inf в логе:", txt.lower().count("nan"), txt.lower().count("inf"))

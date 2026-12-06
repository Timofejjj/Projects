"""Сравнение solve-метрик: v4.2-1 (текущий дообуч) vs база v4.2.

Фильтр «честных» шагов: считаем только записи, где total_tests>0
и execution_time_sec < 5с (исключаем dead-sandbox: timeout 30с,
system_error, no_code, placeholder_rejected).
"""
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"D:\BSU\course_Work_2\experiments\grpo_v4.2\logs")
PER = 12


def load(name, step_offset=0):
    f = ROOT / name
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_step = defaultdict(list)
    for i, r in enumerate(rows):
        by_step[(i // PER) + 1 + step_offset].append(r)
    return by_step


def is_solved(r):
    return r["passed_tests"] == r["total_tests"] and r["total_tests"] > 0


def is_honest(r):
    """Честная запись: тесты реально исполнялись (не dead-sandbox)."""
    et = r.get("execution_time_sec")
    if r["total_tests"] <= 0:
        return False
    if et is not None and et > 5:  # 30с timeout / hang
        return False
    if r["failure_reason"] == "system_error":
        return False
    return True


def win(by, a, b, honest_only=True):
    sr, pr, fg, n_steps = [], [], [], 0
    for s in range(a, b + 1):
        recs = [r for r in by.get(s, []) if (is_honest(r) if honest_only else True)]
        if not recs:
            continue
        n_steps += 1
        sr.append(sum(1 for r in recs if is_solved(r)) / len(recs))
        pr.append(sum((r["passed_tests"] / r["total_tests"] if r["total_tests"] > 0 else 0.0)
                      for r in recs) / len(recs))
        groups = [recs[i:i + 6] for i in range(0, len(recs) - 5, 6)]
        if groups:
            fg.append(sum(1 for g in groups if any(is_solved(x) for x in g)) / len(groups))
    if n_steps == 0:
        return None
    return (sum(sr) / n_steps, sum(pr) / n_steps, sum(fg) / len(fg), n_steps)


v42 = load("reward_details_20261122_231743.jsonl", 0)
r1 = load("reward_details_20261129_165313.jsonl", 0)
cur = load("reward_details_20261201_015213.jsonl", 50)  # первый шаг = global 51

merged = dict(r1)
for s, recs in cur.items():
    merged[s] = recs
merged_max = max(merged)
cur_max = max(cur)


def show(label, w):
    if w is None:
        print(f"  {label:30s}: - (нет честных шагов)")
        return
    print(f"  {label:30s}: sr={w[0]:.3f}  pr={w[1]:.3f}  fg={w[2]:.3f}   [шагов={w[3]}]")


print("=" * 76)
print("SOLVE-МЕТРИКИ по ЧЕСТНЫМ записям (исполнение < 5с, total_tests>0)")
print("=" * 76)

print("\n--- База v4.2 (121 шаг) ---")
show("steps 1-40", win(v42, 1, 40))
show("steps 41-80", win(v42, 41, 80))
show("steps 81-121", win(v42, 81, 121))
show("steps 101-121", win(v42, 101, 121))

print("\n--- v4.2-1 = run1(1-52) + текущий(51-%d) ---" % cur_max)
show("steps 1-40", win(merged, 1, 40))
show("steps 41-52 (run1, живые)", win(merged, 41, 52))
show("steps 53-%d (текущий ран)" % cur_max, win(cur, 53, cur_max))
show("steps 75-%d (последние)" % cur_max, win(cur, 75, cur_max))

print("\n--- Тренд v4.2-1 ВНУТРИ текущего рана (по 10 шагов) ---")
for a in range(51, cur_max, 10):
    b = min(a + 9, cur_max)
    show(f"steps {a}-{b}", win(cur, a, b))

# ---- Уровень отдельных задач ----
print("\n" + "=" * 76)
print("УНИКАЛЬНЫЕ ЗАДАЧИ, РЕШЁННЫЕ ХОТЯ БЫ ОДИН РАЗ (честные записи)")
print("=" * 76)


def solved_set(by, step_filter=None):
    seen, solved = set(), set()
    for s, recs in by.items():
        if step_filter is not None and not step_filter(s):
            continue
        for r in recs:
            if not is_honest(r):
                continue
            pid = r["problem_id"]
            seen.add(pid)
            if is_solved(r):
                solved.add(pid)
    return seen, solved


v42_seen, v42_solved = solved_set(v42)
m_seen, m_solved = solved_set(merged)
cur_seen, cur_solved = solved_set(cur)
r1_seen, r1_solved = solved_set(r1, lambda s: s <= 52)

p = lambda s, a: "seen=%3d  solved=%3d (%.1f%%)" % (s, a, 100 * a / s if s else 0)
print(f"  база v4.2        : {p(len(v42_seen), len(v42_solved))}")
print(f"  v4.2-1 run1 1-52 : {p(len(r1_seen), len(r1_solved))}")
print(f"  v4.2-1 текущий   : {p(len(cur_seen), len(cur_solved))}")
print(f"  v4.2-1 ВСЕГО     : {p(len(m_seen), len(m_solved))}")

inter = m_seen & v42_seen
print(f"\n  пересечение датасетов (общие problem_id): {len(inter)}")
print(f"  на общих: v4.2 solved={len(v42_solved & inter)}  v4.2-1 solved={len(m_solved & inter)}")
print(f"  решено обеими: {len(v42_solved & m_solved)} | только v4.2: {len(v42_solved - m_solved)} | только v4.2-1: {len(m_solved - v42_solved)}")

# ---- Прогресс по фазам текущего рана: впервые решённые ----
print("\n" + "=" * 76)
print("ЗАДАЧИ, ВПЕРВЫЕ РЕШЁННЫЕ ПО ФАЗАМ ТЕКУЩЕГО РАНА (51+%d)" % (cur_max - 51))
print("=" * 76)
phases = [(51, 60, "51-60"), (61, 70, "61-70"), (71, 80, "71-80"),
          (81, min(90, cur_max), "81-90"), (91, cur_max, "91-%d" % cur_max)]
acc = set()
for a, b, name in phases:
    new = set()
    for s in range(a, b + 1):
        for r in cur.get(s, []):
            if is_honest(r) and is_solved(r):
                new.add(r["problem_id"])
    fresh = new - acc
    acc |= new
    print(f"  {name:8s}: решено={len(new):2d}  впервые={len(fresh):2d}  накоплено={len(acc)}")

# ---- Сравнение с baseline v4.2 на общих задачах: по шагам ----
print("\n" + "=" * 76)
print("БАЗА v4.2 vs v4.2-1 на ОДНОМ ГORIZONTE (честные записи)")
print("=" * 76)
b1 = win(v42, 1, 40)
b2 = win(merged, 1, 40)
b3 = win(v42, 41, 80)
b4 = win(merged, 41, 52)
print(f"  v4.2   steps 1-40  : sr={b1[0]:.3f} pr={b1[1]:.3f}")
print(f"  v4.2-1 steps 1-40  : sr={b2[0]:.3f} pr={b2[1]:.3f}   (DELTA sr: {100*(b2[0]-b1[0]):+.1f} п.п.)")
print(f"  v4.2   steps 41-80 : sr={b3[0]:.3f} pr={b3[1]:.3f}")
print(f"  v4.2-1 steps 41-52 : sr={b4[0]:.3f} pr={b4[1]:.3f}   (DELTA sr: {100*(b4[0]-b3[0]):+.1f} п.п.)")
print("\nDONE")

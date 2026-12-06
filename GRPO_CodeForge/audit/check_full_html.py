# -*- coding: utf-8 -*-
"""Санити-чек full_comparison HTML."""
import io

p = r"D:\BSU\course_Work_2\benchmarks\humaneval\full_comparison\comparison_all.html"
t = io.open(p, encoding="utf-8").read()
print("размер:", round(len(t) / 1024), "KB")
print("карточек:", t.count('class="card"'))
print("details:", t.count("<details"))
print("pre:", t.count("<pre>"))
print("кнопок фильтра:", t.count("data-f="))
print("JS:", "addEventListener" in t)
i = t.find('<details class="card"')
print("\n--- первая карточка (начало) ---")
print(t[i:i + 1000])

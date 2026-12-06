# -*- coding: utf-8 -*-
"""Санити-чек сгенерированного HTML."""
import io

p = r"D:\BSU\course_Work_2\benchmarks\humaneval\model_answer_comparison\comparison.html"
t = io.open(p, encoding="utf-8").read()
print("размер:", len(t), "символов")
print("sections:", t.count("<section id="), "| details:", t.count("<details>"),
      "| pre:", t.count("<pre>"), "| таблиц:", t.count("<table>"))
print("битые .md-ссылки остались:", t.count('href="task_'))
print("якорные ссылки:", t.count('href="#task_'))

i = t.find('<section id="task_05')
print("\n--- фрагмент task_05 (начало) ---")
print(t[i:i + 1200])

j = t.find('<details>')
print("\n--- первый <details> ---")
print(t[j:j + 500])

# -*- coding: utf-8 -*-
"""Полное сравнение по ВСЕМ 200 задачам APPS (не только подборка 15).

Вход:  results/base_zero_shot_*/predictions.jsonl
       results/grpo_v4.2-1_final_*/predictions.jsonl
       dataset/test_dataset/test_tasks.jsonl
Выход: results/full_comparison/
         comparison_all.html  — фильтры по категории/сложности + поиск, карточка на задачу
         comparison_all.csv   — плоская таблица всех 200 задач
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

ROOT = Path(r"D:\BSU\course_Work_2")
OUT = ROOT / "results" / "full_comparison"
TEST = ROOT / "dataset" / "test_dataset" / "test_tasks.jsonl"
BASE_DIR = ROOT / "results" / "base_zero_shot_20261114_224747"
FINAL_DIR = ROOT / "results" / "grpo_v4.2-1_final_20261203_223437"

CAT_RU = {
    "both_solved": "Обе решили",
    "base_fail_final_solved": "Только дообученная",
    "base_solved_final_fail": "Только база",
    "both_failed": "Обе не прошли",
}

CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#57606a;--border:#d0d7de;--code-bg:#f6f8fa;--accent:#0969da;--ok:#1a7f37;--okbg:#dafbe1;--bad:#cf222e;--badbg:#ffebe9}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#8b949e;--border:#30363d;--code-bg:#161b22;--accent:#58a6ff;--ok:#3fb950;--okbg:#12261e;--bad:#f85149;--badbg:#2d1214}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 -apple-system,"Segoe UI",Roboto,Arial,sans-serif;background:var(--bg);color:var(--fg)}
.wrap{max-width:1100px;margin:0 auto;padding:22px}
h1{font-size:1.6em;margin:.2em 0}
.meta{color:var(--muted);margin:.2em 0 1em}
a{color:var(--accent);text-decoration:none}
table{border-collapse:collapse;font-size:.93em}
th,td{border:1px solid var(--border);padding:5px 9px;text-align:left;vertical-align:top}
th{background:var(--code-bg)}
pre{background:var(--code-bg);border:1px solid var(--border);border-radius:8px;padding:11px 13px;overflow:auto;font-size:.86em;line-height:1.45;margin:.35em 0}
code{font-family:ui-monospace,Consolas,"Cascadia Mono",monospace}
.toolbar{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--border);display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.toolbar button{font:inherit;font-size:.92em;padding:6px 12px;border:1px solid var(--border);border-radius:999px;background:var(--code-bg);color:var(--fg);cursor:pointer}
.toolbar button.active{background:var(--accent);border-color:var(--accent);color:#fff}
.toolbar input{font:inherit;font-size:.92em;padding:6px 11px;border:1px solid var(--border);border-radius:999px;background:var(--bg);color:var(--fg);min-width:220px}
.count{color:var(--muted);font-size:.9em;margin-left:auto}
.card{border:1px solid var(--border);border-radius:10px;margin:.55em 0;padding:0 13px}
.card>summary{cursor:pointer;padding:9px 0;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.tid{font-weight:700;font-family:ui-monospace,Consolas,monospace}
.fn{font-family:ui-monospace,Consolas,monospace;color:var(--muted)}
.tags{margin-left:auto;display:flex;gap:6px;align-items:center}
.badge{font-size:.82em;font-weight:600;border-radius:999px;padding:2px 9px;white-space:nowrap}
.badge.ok{background:var(--okbg);color:var(--ok)}
.badge.bad{background:var(--badbg);color:var(--bad)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:820px){.grid{grid-template-columns:1fr}}
.col h4{margin:.3em 0 .2em;font-size:1em}
.col .st{color:var(--muted);font-size:.88em;margin:.1em 0 .5em}
details.raw,details.block{border:1px solid var(--border);border-radius:8px;padding:5px 11px;margin:.45em 0}
details.raw summary,details.block summary{cursor:pointer;font-weight:600;font-size:.9em}
.hint{color:var(--muted);font-size:.86em}
"""

JS = """
const cards=[...document.querySelectorAll('.card')];
const btns=[...document.querySelectorAll('.toolbar button[data-f]')];
const search=document.getElementById('q');
const count=document.getElementById('count');
let cur='all';
function apply(){
  const q=(search.value||'').trim().toLowerCase();
  let shown=0;
  for(const c of cards){
    const okCat=(cur==='all'||c.dataset.cat===cur);
    const okQ=(!q||c.dataset.search.includes(q));
    const show=okCat&&okQ;
    c.style.display=show?'':'none';
    if(show)shown++;
  }
  count.textContent='показано: '+shown+' из '+cards.length;
}
btns.forEach(b=>b.addEventListener('click',()=>{
  cur=b.dataset.f;
  btns.forEach(x=>x.classList.toggle('active',x===b));
  apply();
}));
search.addEventListener('input',apply);
apply();
"""


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def esc(s) -> str:
    return html.escape(str(s) if s is not None else "")


def badge(ok: bool, label: str) -> str:
    return f'<span class="badge {"ok" if ok else "bad"}">{label} {"✅" if ok else "❌"}</span>'


def main() -> None:
    base = {r["problem_id"]: r for r in load(BASE_DIR / "predictions.jsonl")}
    final = {r["problem_id"]: r for r in load(FINAL_DIR / "predictions.jsonl")}
    problems = {p["problem_id"]: p for p in load(TEST)}

    ids = sorted(set(base) & set(final))

    def cat(pid: int) -> str:
        b, f = base[pid], final[pid]
        if b["solved"] and f["solved"]:
            return "both_solved"
        if not b["solved"] and f["solved"]:
            return "base_fail_final_solved"
        if b["solved"] and not f["solved"]:
            return "base_solved_final_fail"
        return "both_failed"

    counts = {k: 0 for k in CAT_RU}
    for pid in ids:
        counts[cat(pid)] += 1
    n_b = sum(1 for p in ids if base[p]["solved"])
    n_f = sum(1 for p in ids if final[p]["solved"])

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "comparison_all.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "problem_id", "difficulty", "mode", "category",
            "base_solved", "base_failure_reason", "base_tests", "base_tokens",
            "final_solved", "final_failure_reason", "final_tests", "final_tokens",
        ])
        for pid in ids:
            b, f = base[pid], final[pid]
            p = problems[pid]
            w.writerow([
                pid, p["difficulty"], p["mode"], cat(pid),
                b["solved"], b["failure_reason"], f"{b['passed_tests']}/{b['total_tests']}", b["generated_tokens"],
                f["solved"], f["failure_reason"], f"{f['passed_tests']}/{f['total_tests']}", f["generated_tokens"],
            ])

    def status_text(r: dict) -> str:
        if r["solved"]:
            return f"решено ({r['passed_tests']}/{r['total_tests']})"
        return f"не решено ({r['failure_reason']}, {r['passed_tests']}/{r['total_tests']})"

    def column(title: str, r: dict) -> str:
        code = r.get("extracted_code") or ""
        raw = (r.get("completion") or "").strip()
        err = (r.get("error_message") or "").strip()
        err_html = f'<pre>{esc(err[:900])}</pre>' if err else ""
        return f"""
        <div class="col">
          <h4>{title}</h4>
          <div class="st">{badge(r['solved'], status_text(r))} · токенов: {r['generated_tokens']} ·
            извлечение: {esc(r['extraction_method'])} · think: {r.get('think_chars', 0)} симв. ·
            structure_ok: {r.get('structure_ok')}</div>
          {err_html}
          <details class="block"><summary>Извлечённый код (что проверял sandbox)</summary>
            <pre>{esc(code) if code else '— код не извлечён —'}</pre></details>
          <details class="raw"><summary>Полный сырой ответ ({r['generated_tokens']} токенов)</summary>
            <pre>{esc(raw)}</pre></details>
        </div>"""

    cards: list[str] = []
    for i, pid in enumerate(ids, start=1):
        b, f = base[pid], final[pid]
        c = cat(pid)
        p = problems[pid]
        blob = esc(f"{pid} {p['difficulty']} {p['mode']} {CAT_RU[c]}".lower())
        cards.append(f"""
<details class="card" data-cat="{c}" data-search="{blob}">
  <summary>
    <span class="tid">{i}. problem {pid}</span>
    <span class="fn">{esc(p['difficulty'])} · {esc(p['mode'])}</span>
    <span class="tags">{badge(b['solved'], 'base')}{badge(f['solved'], 'final')}</span>
  </summary>
  <div class="card-body">
    <p class="hint">Категория: <b>{CAT_RU[c]}</b></p>
    <div class="grid">
      {column('База (Qwen2.5-Coder-1.5B, zero-shot)', b)}
      {column('Дообученная (grpo_v4.2-1 final)', f)}
    </div>
    <details class="block"><summary>Промпт задачи</summary>
      <pre>{esc(p['prompt'].strip())}</pre></details>
  </div>
</details>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>APPS-200 — все {len(ids)} задач: base vs final</title>
<style>{CSS}</style></head><body>
<div class="wrap">
<h1>APPS-200: все {len(ids)} задач — base vs grpo_v4.2-1 final</h1>
<p class="meta">pass@1: база {n_b}/200 = {n_b/200:.1%}, дообученная {n_f}/200 = {n_f/200:.1%} ·
средний test pass rate: {sum(r['test_pass_rate'] for r in base.values())/len(base):.4f} → {sum(r['test_pass_rate'] for r in final.values())/len(final):.4f}</p>
<table><tr><th>Обе решили</th><th>Только дообученная</th><th>Только база</th><th>Обе не прошли</th></tr>
<tr><td>{counts['both_solved']}</td><td>{counts['base_fail_final_solved']}</td><td>{counts['base_solved_final_fail']}</td><td>{counts['both_failed']}</td></tr></table>
<div class="toolbar">
  <button data-f="all" class="active">Все ({len(ids)})</button>
  <button data-f="both_solved">Обе решили ({counts['both_solved']})</button>
  <button data-f="base_fail_final_solved">Только дообученная ({counts['base_fail_final_solved']})</button>
  <button data-f="base_solved_final_fail">Только база ({counts['base_solved_final_fail']})</button>
  <button data-f="both_failed">Обе не прошли ({counts['both_failed']})</button>
  <input id="q" placeholder="поиск: problem_id, сложность, режим">
  <span class="count" id="count"></span>
</div>
{''.join(cards)}
</div>
<script>{JS}</script>
</body></html>"""

    (OUT / "comparison_all.html").write_text(html_doc, encoding="utf-8")
    print(f"задач: {len(ids)} | база {n_b}, final {n_f}")
    print(f"категории: {counts}")
    print(f"CSV:  {OUT / 'comparison_all.csv'}")
    print(f"HTML: {OUT / 'comparison_all.html'} ({(OUT / 'comparison_all.html').stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()

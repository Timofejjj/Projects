# -*- coding: utf-8 -*-
"""Полное сравнение по ВСЕМ задачам HumanEval (не только подборка 15).

Вход:  benchmarks/humaneval/results/<run>/predictions.jsonl  (164 строки на прогон)
       benchmarks/humaneval/data/humaneval.jsonl             (условия задач)
Выход: benchmarks/humaneval/full_comparison/
         comparison_all.html  — одна страница: фильтры по категории + поиск,
                                карточка на каждую задачу (код, ответы, промпт)
         comparison_all.csv   — плоская таблица всех 164 задач
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "full_comparison"

BASE_PREFIX = "base_qwen2.5_coder_1.5b_plain"
FINAL_PREFIX = "grpo_v4.2-1_final_think"

CAT_RU = {
    "both": "Обе решили",
    "only_final": "Только дообученная",
    "only_base": "Только база",
    "none": "Обе не прошли",
}

CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#57606a;--border:#d0d7de;--code-bg:#f6f8fa;--accent:#0969da;--ok:#1a7f37;--okbg:#dafbe1;--bad:#cf222e;--badbg:#ffebe9}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#8b949e;--border:#30363d;--code-bg:#161b22;--accent:#58a6ff;--ok:#3fb950;--okbg:#12261e;--bad:#f85149;--badbg:#2d1214}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 -apple-system,"Segoe UI",Roboto,Arial,sans-serif;background:var(--bg);color:var(--fg)}
.wrap{max-width:1100px;margin:0 auto;padding:22px}
h1{font-size:1.6em;margin:.2em 0}
h2{font-size:1.2em;margin:1.4em 0 .5em;padding-bottom:.25em;border-bottom:1px solid var(--border)}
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
.card>summary::marker{color:var(--muted)}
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


def find_run(prefix: str) -> Path:
    cands = sorted(c for c in RESULTS.glob(f"{prefix}_*") if (c / "summary.json").exists())
    if not cands:
        raise FileNotFoundError(prefix)
    return cands[-1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def esc(s: str | None) -> str:
    return html.escape(s or "")


def badge(ok: bool, label: str) -> str:
    return f'<span class="badge {"ok" if ok else "bad"}">{label} {"✅" if ok else "❌"}</span>'


def main() -> None:
    base_dir = find_run(BASE_PREFIX)
    final_dir = find_run(FINAL_PREFIX)
    base = {r["task_id"]: r for r in load_jsonl(base_dir / "predictions.jsonl")}
    final = {r["task_id"]: r for r in load_jsonl(final_dir / "predictions.jsonl")}
    problems = {p["task_id"]: p for p in load_jsonl(HERE / "data" / "humaneval.jsonl")}

    def order(tid: str) -> int:
        return int(tid.split("/")[-1])

    tasks = sorted(set(base) & set(final), key=order)

    def cat(tid: str) -> str:
        b, f = base[tid], final[tid]
        if b["passed"] and f["passed"]:
            return "both"
        if not b["passed"] and f["passed"]:
            return "only_final"
        if b["passed"] and not f["passed"]:
            return "only_base"
        return "none"

    counts = {k: 0 for k in CAT_RU}
    for tid in tasks:
        counts[cat(tid)] += 1
    n_b = sum(1 for t in tasks if base[t]["passed"])
    n_f = sum(1 for t in tasks if final[t]["passed"])

    OUT.mkdir(parents=True, exist_ok=True)

    # ---------- CSV ----------
    with (OUT / "comparison_all.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "task_id", "entry_point", "category",
            "base_passed", "base_exec_status", "base_tokens", "base_extraction",
            "final_passed", "final_exec_status", "final_tokens", "final_extraction",
        ])
        for tid in tasks:
            b, f = base[tid], final[tid]
            w.writerow([
                tid, problems[tid]["entry_point"], cat(tid),
                b["passed"], b["exec_status"], b["generated_tokens"], b["extraction_method"],
                f["passed"], f["exec_status"], f["generated_tokens"], f["extraction_method"],
            ])

    # ---------- Карточки ----------
    def status_text(r: dict) -> str:
        return "решено" if r["passed"] else f"не решено ({r['exec_status']})"

    def column(title: str, r: dict) -> str:
        code = r.get("extracted_code") or ""
        raw = (r.get("completion") or "").strip()
        err = (r.get("error_message") or "").strip()
        err_html = f'<pre>{esc(err[:900])}</pre>' if err else ""
        return f"""
        <div class="col">
          <h4>{title}</h4>
          <div class="st">{badge(r['passed'], status_text(r))} · токенов: {r['generated_tokens']} ·
            извлечение: {esc(r['extraction_method'])} · think: {r.get('think_chars', 0)} симв.</div>
          {err_html}
          <details class="block"><summary>Извлечённый код (что проверял sandbox)</summary>
            <pre>{esc(code) if code else '— код не извлечён —'}</pre></details>
          <details class="raw"><summary>Полный сырой ответ ({r['generated_tokens']} токенов)</summary>
            <pre>{esc(raw)}</pre></details>
        </div>"""

    cards: list[str] = []
    for i, tid in enumerate(tasks, start=1):
        b, f = base[tid], final[tid]
        c = cat(tid)
        p = problems[tid]
        search_blob = esc(f"{tid} {p['entry_point']} {CAT_RU[c]}".lower())
        cards.append(f"""
<details class="card" data-cat="{c}" data-search="{search_blob}">
  <summary>
    <span class="tid">{i}. {esc(tid)}</span>
    <span class="fn">{esc(p['entry_point'])}</span>
    <span class="tags">{badge(b['passed'], 'base')}{badge(f['passed'], 'final')}</span>
  </summary>
  <div class="card-body">
    <p class="hint">Категория: <b>{CAT_RU[c]}</b></p>
    <div class="grid">
      {column('База (Qwen2.5-Coder-1.5B, plain)', b)}
      {column('Дообученная (grpo_v4.2-1 final, think)', f)}
    </div>
    <details class="block"><summary>Промпт задачи (функция + docstring)</summary>
      <pre>{esc(p['prompt'].strip())}</pre></details>
  </div>
</details>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HumanEval — все {len(tasks)} задач: base vs final</title>
<style>{CSS}</style></head><body>
<div class="wrap">
<h1>HumanEval: все {len(tasks)} задач — base vs grpo_v4.2-1 final</h1>
<p class="meta">Прогоны: <code>{esc(final_dir.name)}</code> и <code>{esc(base_dir.name)}</code> ·
pass@1: база {n_b}/{len(tasks)} = {n_b/len(tasks):.1%}, дообученная {n_f}/{len(tasks)} = {n_f/len(tasks):.1%}</p>
<table><tr><th>Обе решили</th><th>Только дообученная</th><th>Только база</th><th>Обе не прошли</th></tr>
<tr><td>{counts['both']}</td><td>{counts['only_final']}</td><td>{counts['only_base']}</td><td>{counts['none']}</td></tr></table>
<div class="toolbar">
  <button data-f="all" class="active">Все ({len(tasks)})</button>
  <button data-f="both">Обе решили ({counts['both']})</button>
  <button data-f="only_final">Только дообученная ({counts['only_final']})</button>
  <button data-f="only_base">Только база ({counts['only_base']})</button>
  <button data-f="none">Обе не прошли ({counts['none']})</button>
  <input id="q" placeholder="поиск: номер задачи или имя функции">
  <span class="count" id="count"></span>
</div>
{''.join(cards)}
</div>
<script>{JS}</script>
</body></html>"""

    (OUT / "comparison_all.html").write_text(html_doc, encoding="utf-8")
    print(f"задач: {len(tasks)} | база {n_b}, final {n_f}")
    print(f"категории: {counts}")
    print(f"CSV:  {OUT / 'comparison_all.csv'}")
    print(f"HTML: {OUT / 'comparison_all.html'} ({((OUT / 'comparison_all.html').stat().st_size/1024):.0f} KB)")


if __name__ == "__main__":
    main()

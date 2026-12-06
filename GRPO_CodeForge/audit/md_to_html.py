# -*- coding: utf-8 -*-
"""Собирает один красивый HTML из папки с markdown-отчётами (или из одного файла).

Зачем: в IDE .md часто открывается как исходный текст. HTML открывается в браузере
и рендерится всегда, без настроек редактора.

Использование:
    python audit/md_to_html.py <папка-или-файл> [<папка-или-файл> ...] [--out имя.html]

Для папки: README.md первым, затем task_*.md по порядку; локальные ссылки на .md
переписываются в якоря внутри страницы. Для файла: просто конвертация.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import markdown

TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#ffffff;--fg:#1f2328;--muted:#57606a;--border:#d0d7de;--code-bg:#f6f8fa;--accent:#0969da}}
@media (prefers-color-scheme: dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--muted:#8b949e;--border:#30363d;--code-bg:#161b22;--accent:#58a6ff}}}}
*{{box-sizing:border-box}}
body{{margin:0;font:16px/1.55 -apple-system,"Segoe UI",Roboto,Arial,sans-serif;background:var(--bg);color:var(--fg)}}
header,nav,main,footer{{max-width:1020px;margin:0 auto;padding-left:22px;padding-right:22px}}
header{{padding-top:26px}}
main{{padding-bottom:70px}}
nav{{padding-top:4px;padding-bottom:4px}}
nav h2{{font-size:.95em;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);border:0;margin:.6em 0 .2em}}
nav ul{{margin:.2em 0;padding-left:1.3em}}
h1,h2,h3{{line-height:1.25}}
h1{{font-size:1.7em;margin:.4em 0 .2em}}
.meta{{color:var(--muted);margin:.2em 0 1em}}
h2{{font-size:1.28em;margin:1.8em 0 .55em;padding-bottom:.25em;border-bottom:1px solid var(--border)}}
h3{{font-size:1.08em;margin:1.3em 0 .45em}}
a{{color:var(--accent);text-decoration:none}}
a:hover{{text-decoration:underline}}
table{{border-collapse:collapse;margin:.8em 0;font-size:.95em;display:block;overflow-x:auto}}
th,td{{border:1px solid var(--border);padding:6px 10px;text-align:left;vertical-align:top}}
th{{background:var(--code-bg);white-space:nowrap}}
pre{{background:var(--code-bg);border:1px solid var(--border);border-radius:8px;padding:12px 14px;overflow:auto;font-size:.88em;line-height:1.45}}
code{{font-family:ui-monospace,Consolas,"Cascadia Mono",monospace}}
p code,li code{{background:var(--code-bg);padding:.12em .35em;border-radius:4px;font-size:.9em}}
details{{border:1px solid var(--border);border-radius:8px;padding:6px 14px;margin:.9em 0}}
details summary{{cursor:pointer;font-weight:600;color:var(--fg)}}
details[open]{{padding-bottom:10px}}
blockquote{{margin:.8em 0;padding:.2em 1em;border-left:4px solid var(--border);color:var(--muted)}}
hr{{border:0;border-top:1px solid var(--border);margin:2em 0}}
section{{scroll-margin-top:12px}}
.tasknav{{font-size:.9em;color:var(--muted)}}
</style>
</head>
<body>
<header>
<h1>{title}</h1>
<div class="meta">{subtitle}</div>
</header>
{toc}
<main>
{content}
</main>
<footer class="tasknav">Сгенерировано из markdown-отчётов · {date}</footer>
</body>
</html>
"""


def md_file_to_html(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return markdown.markdown(
        text,
        extensions=["fenced_code", "tables", "sane_lists", "md_in_html"],
        output_format="html5",
    )


def first_heading(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def rewrite_local_links(html: str, known_ids: set[str]) -> str:
    """Ссылки вида href="task_XX.md" -> href="#task_XX" (якорь на секцию)."""
    def repl(m: re.Match) -> str:
        target = m.group(1)
        if target.endswith(".md"):
            stem = target[:-3]
            if stem in known_ids:
                return f'href="#{stem}"'
        return m.group(0)

    return re.sub(r'href="([^"]+)"', repl, html)


def build(folder: Path, out: Path, title: str, subtitle: str) -> None:
    files = sorted(folder.glob("task_*.md"))
    readme = folder / "README.md"
    ordered = ([readme] if readme.exists() else []) + files

    known_ids = {f.stem for f in ordered}
    parts: list[str] = []
    toc_items: list[str] = []
    for f in ordered:
        body = rewrite_local_links(md_file_to_html(f), known_ids)
        sec_id = f.stem
        parts.append(f'<section id="{sec_id}">\n{body}\n</section>')
        toc_items.append(f'<li><a href="#{sec_id}">{first_heading(f)}</a></li>')

    toc = "<nav><h2>Содержание</h2><ul>\n" + "\n".join(toc_items) + "\n</ul></nav>"
    html = TEMPLATE.format(
        title=title,
        subtitle=subtitle,
        toc=toc,
        content="\n<hr>\n".join(parts),
        date="2026-12-05",
    )
    out.write_text(html, encoding="utf-8")
    print(f"HTML: {out}  ({out.stat().st_size / 1024:.0f} KB)")


def build_single(src: Path, out: Path, title: str) -> None:
    body = md_file_to_html(src)
    html = TEMPLATE.format(title=title, subtitle=src.name, toc="", content=body, date="2026-12-05")
    out.write_text(html, encoding="utf-8")
    print(f"HTML: {out}  ({out.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit("нет аргументов: папка или .md")
    for raw in args:
        p = Path(raw).resolve()
        if p.is_dir():
            build(
                p,
                p / "comparison.html",
                title=p.name,
                subtitle="Реальные ответы base vs grpo_v4.2-1 final · читаемая HTML-версия",
            )
        elif p.suffix.lower() == ".md":
            build_single(p, p.with_suffix(".html"), title=first_heading(p))
        else:
            print(f"пропущено: {p}")


if __name__ == "__main__":
    main()

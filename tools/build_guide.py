"""Build a portable reader from saved notebooks. Never run the cells.

    uv run python tools/build_guide.py [destination.html]
"""

import argparse
import re
from base64 import b64encode
from html import escape
from pathlib import Path

import mistune
import nbformat
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
LESSONS = ROOT / "lectures"
CHAPTERS = ["Question", "Index", "Retrieve", "Answer", "Maintain", "Files", "Review"]
MATERIALS = {
    "student-borrowing": ROOT / "data/student-borrowing.md",
    "renewals": ROOT / "data/renewals-and-reservations.md",
    "library-guide": ROOT / "data/library-guide.pdf",
    "lab": LESSONS / "lab.py",
    "live": LESSONS / "live.py",
    "live-setup": ROOT / "README.md",
}


def data_url(path, mime):
    return f"data:{mime};base64,{b64encode(path.read_bytes()).decode('ascii')}"


def python_code(source):
    code = highlight(source, PythonLexer(), HtmlFormatter(nowrap=True))
    return f'<pre class="python"><code>{code}</code></pre>'


def figure(src, alt):
    return (
        '<button class="figure" type="button" aria-pressed="false" title="Toggle full size">'
        f'<img alt="{alt}" src="{src}"></button>'
    )


class Reader(mistune.HTMLRenderer):
    def link(self, text, url, title=None):
        name = Path(url.split("#")[0]).name
        if match := re.fullmatch(r"lecture_([1-7])_.*\.ipynb", name):
            return f'<a href="#chapter-{match[1]}">{text}</a>'
        for anchor, path in MATERIALS.items():
            if name == path.name:
                return f'<a href="#{anchor}">{text}</a>'
        if url.startswith(("https://", "#")):
            return super().link(text, url, title)
        return text  # Project-only files outside the portable edition.

    def image(self, text, url, title=None):
        path = (LESSONS / url).resolve()
        if path.parent != LESSONS / "figures" or path.suffix != ".svg":
            raise ValueError(f"Expected a local lesson diagram, got {url}")
        return figure(data_url(path, "image/svg+xml"), text)

    def block_code(self, code, info=None):
        return python_code(code) if info == "python" else super().block_code(code, info)


render = mistune.create_markdown(renderer=Reader(escape=True), plugins=["table"])


def markdown(source):
    # Preserve the notebook's disclosure widgets while parsing their contents
    # as Markdown. All other raw HTML stays escaped, including model responses.
    parts = re.split(r"(<details>|</details>|<summary>.*?</summary>)", source, flags=re.S)
    for i, part in enumerate(parts):
        if i % 2 == 0:
            parts[i] = render(part)
        elif part.startswith("<summary>"):
            title = render(part[9:-10].strip()).strip().removeprefix("<p>").removesuffix("</p>")
            parts[i] = f"<summary>{title}</summary>"
    return "".join(parts)


def output(item):
    if item.output_type == "error":
        raise ValueError(f"Notebook contains an error: {item.ename}: {item.evalue}")
    data = item.get("data", {})
    if "image/png" in data:
        image = "".join(data["image/png"].split())
        return figure(f"data:image/png;base64,{image}", "Figure 1. Renewal steps")
    if "text/markdown" in data:
        return markdown(data["text/markdown"])
    text = item["text"] if item.output_type == "stream" else data["text/plain"]
    return f"<pre>{escape(text.rstrip())}</pre>"


def chapter(number):
    path, = LESSONS.glob(f"lecture_{number}_*.ipynb")
    notebook = nbformat.read(path, as_version=4)
    parts = [f'<section id="chapter-{number}">']
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            parts.append(markdown(cell.source))
        elif cell.cell_type == "code":
            title = escape(cell.metadata.get("caption", "Python"))
            parts.append(f'<details class="cell"><summary>{title}</summary>')
            parts.append(python_code(cell.source) + "</details>")
            # Live replies belong to the notebook session, never the portable reader.
            tags = cell.metadata.get("tags", [])
            if cell.outputs and "live-widget" not in tags:
                result = "".join(output(item) for item in cell.outputs)
                compare = "compare-passages" in tags
                style = "result comparison" if compare else "result"
                parts.append(f'<div class="{style}">{result}</div>')
    return "\n".join(parts) + "</section>"


def appendix():
    yield '<section id="materials"><h1>Source materials</h1>'
    for anchor, path in MATERIALS.items():
        label = path.name
        if path.suffix == ".pdf":
            url = data_url(path, "application/pdf")
            body = f'<a href="{url}" download="{label}">Download the original PDF</a>'
        elif path.suffix == ".py":
            body = python_code(path.read_text(encoding="utf-8"))
        elif anchor == "live-setup":
            label = "Live setup"
            readme = path.read_text(encoding="utf-8")
            setup = re.split(r"^## Live setup\s*$", readme, maxsplit=1, flags=re.I | re.M)
            body = markdown(setup[1].split("\n## ", 1)[0] if len(setup) == 2 else readme)
        else:
            body = markdown(path.read_text(encoding="utf-8"))
        yield f'<details id="{anchor}"><summary>{label}</summary>{body}</details>'
    yield "</section>"


CSS = """
:root { --ink:#132C40; --muted:#465F73; --teal:#08766F; --tint:#F7F9FC; --line:#d8e2eb }
* { box-sizing:border-box }
body { margin:0; color:var(--ink); font:17px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif }
.book { max-width:1220px; margin:auto; padding:0 4%; display:grid; grid-template-columns:192px minmax(0,1fr); gap:6% }
aside { position:sticky; top:0; align-self:start; padding:3rem 0 1rem; max-height:100vh; overflow:auto }
header { font-size:1.45rem; font-weight:750; letter-spacing:-.04em; line-height:1.18 }
header span { display:block; color:var(--teal) }
nav { margin:1.8rem 0; font-size:.92rem }
nav a { display:flex; align-items:center; gap:.8rem; color:var(--muted); padding:.48rem .7rem; border-radius:6px;
        text-decoration:none; font-weight:550; white-space:nowrap }
nav b { font:inherit; font-variant-numeric:tabular-nums; opacity:.85 }
nav small { color:var(--muted); margin-left:auto; font-size:.73rem }
nav a:hover,button:hover { background:var(--tint) }
nav a[aria-current] { background:#e5f5f1; color:#065f5b; font-weight:700 }
button { cursor:pointer; color:var(--ink); border:1px solid #bbcad6; background:white; border-radius:6px;
         font:inherit; font-weight:600; font-size:.85rem; line-height:1.4; padding:.55rem .8rem }
main { min-width:0; overflow-wrap:anywhere; padding-bottom:20vh }
section { padding:3rem 0; border-bottom:1px solid var(--line) }
h1,h2,h3 { line-height:1.23; letter-spacing:-.026em; text-wrap:balance }
h1 { font-size:clamp(1.85rem,3vw,2.4rem); margin:0 0 1.5rem }
h2 { font-size:1.45rem; margin:2.25rem 0 .75rem }
h3 { font-size:1.15rem; margin:1.6rem 0 .7rem }
p,ul,ol { margin:.8rem 0 }
li + li { margin-top:.35rem }
a { color:var(--teal); text-underline-offset:.18em }
.figure { display:block; width:100%; padding:0; margin:1.35rem auto; border:none; overflow:auto; cursor:zoom-in }
.figure img { display:block; max-width:100%; height:auto; margin:auto }
.figure[aria-pressed=true] { cursor:zoom-out }
.figure[aria-pressed=true] img { max-width:none }
blockquote { margin:1.25rem 0; border-left:3px solid var(--teal); padding:.3rem 1.1rem;
             background:#f0f9f7; font-weight:550; font-size:1.08em }
table { width:100%; border-collapse:collapse; margin:1.25rem 0; font-size:.93em; line-height:1.5 }
th,td { padding:.55rem .75rem; text-align:left; border-bottom:1px solid var(--line); vertical-align:top }
th { background:var(--tint); color:var(--muted) }
details { margin:1rem 0; border:1px solid var(--line); border-radius:8px; padding:0 1rem; scroll-margin-top:2rem }
summary { cursor:pointer; color:#4F50AE; font-weight:600; padding:.7rem 0 }
summary::marker { font-size:.8em }
details[open] > summary { border-bottom:1px solid var(--line) }
details[open] { padding-bottom:.5rem }
details h1 { font-size:1.45rem; margin-top:1.5rem }
pre,code { font-family:ui-monospace,SFMono-Regular,Consolas,monospace }
code { background:#eef3f7; padding:.1em .25em; border-radius:4px; font-size:.88em }
pre { margin:.8rem 0; font-size:.86rem; line-height:1.6; white-space:pre-wrap; tab-size:4 }
pre code { padding:0; background:none; font-size:inherit }
pre.python { white-space:pre; overflow-x:auto; background:var(--tint); padding:1rem; border-radius:6px }
.python :is(.k,.kn,.kd,.kc,.ow) { color:#4F50AE; font-weight:600 }
.python :is(.s,.s1,.s2,.sa,.sd,.se) { color:#08766F }
.python :is(.nf,.nc,.mi,.mf) { color:#A85416 }
.python .c1 { color:var(--muted); font-style:italic }
.cell { border:none; background:var(--tint); padding:0 .9rem; margin:.9rem 0 }
.cell summary { padding:.38rem 0; font-size:.85rem; color:var(--muted) }
.cell pre { padding:.25rem 0 }
.cell:has(+ .result) { margin-bottom:0; border-radius:8px 8px 0 0 }
.result { border:1px solid var(--line); border-radius:0 0 8px 8px; padding:.15rem .9rem; margin-bottom:1.4rem }
.result h3 { font-size:.95rem; margin-top:1rem }
.comparison .switch { display:flex; align-items:center; flex-wrap:wrap; gap:.5rem; margin-top:.9rem }
.comparison button[aria-pressed=true] { background:var(--ink); color:white; border-color:var(--ink) }
.comparison output { margin-left:auto; color:var(--teal); font-size:.94rem; font-weight:600 }
.comparison .chosen { background:#e5f5f1 }
.comparison strong { color:#954110 }
@media (max-width:820px) {
  body { font-size:16px }
  .book { display:block; padding:0 5% }
  aside { z-index:1; background:white; display:grid; grid-template-columns:1fr auto; align-items:center;
          margin:0 -5.55%; padding:.7rem 5.55% .4rem; border-bottom:1px solid var(--line) }
  header { font-size:1.15rem }
  header span { display:inline }
  nav { grid-area:2/1/3/3; display:flex; overflow-x:auto; margin:.45rem 0 0; font-size:.85rem }
  nav a { padding:.4rem .6rem; gap:.35rem }
  nav small { display:none }
  section,details { scroll-margin-top:7rem }
  section { padding:1.8rem 0 }
  table { display:block; overflow-x:auto; overflow-wrap:normal }
  th,td { min-width:7rem }
}
@media print {
  aside, .cell:not([open]) { display:none }
  .book { display:block; padding:0 }
  section { break-before:page; padding:0 }
  pre.python { white-space:pre-wrap }
}
"""


JS = """
// Highlight the selected limit in the saved experiment. Keep both columns
// visible so readers can still compare individual rows without JavaScript.
document.querySelectorAll(".comparison table").forEach(table => {
  const switches = document.createElement("div");
  switches.className = "switch";
  const count = document.createElement("output");
  const rows = [...table.tBodies[0].rows];
  const buttons = [...table.tHead.rows[0].cells].slice(-2).map(header => {
    const choice = document.createElement("button");
    choice.textContent = header.textContent;
    choice.onclick = () => {
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === choice)));
      const column = header.cellIndex;
      for (const row of table.rows) {
        for (const cell of row.cells) cell.classList.toggle("chosen", cell.cellIndex === column);
      }
      const hits = rows.filter(row => row.cells[column].textContent.includes("R0")).length;
      count.textContent = hits + " of " + rows.length + " modes kept R0";
    };
    return choice;
  });
  switches.append(...buttons, count);
  table.before(switches);
  buttons[0].click();
});
document.querySelectorAll(".figure").forEach(figure => {
  figure.onclick = () => figure.setAttribute("aria-pressed", figure.getAttribute("aria-pressed") !== "true");
});
const button = document.querySelector("aside button");
const cells = [...document.querySelectorAll(".cell")];
function label() {
  button.textContent = cells.every(cell => cell.open) ? "Hide all code" : "Show all code";
}
button.onclick = () => {
  const show = !cells.every(cell => cell.open);
  cells.forEach(cell => cell.open = show);
};
cells.forEach(cell => cell.ontoggle = label);
const links = [...document.querySelectorAll("nav a")];
const sections = links.map(link => document.querySelector(link.hash));
function markChapter() {
  const current = sections.findLastIndex(section => section.getBoundingClientRect().top <= 130);
  const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 1;
  const active = atEnd ? links.at(-1) : links[Math.max(0, current)];
  if (active.hasAttribute("aria-current")) return;
  links.forEach(link => link.removeAttribute("aria-current"));
  active.setAttribute("aria-current", "location");
  const nav = active.parentElement;
  if (nav.scrollWidth > nav.clientWidth) nav.scrollLeft = active.offsetLeft - nav.offsetLeft;
}
function reveal() {
  const item = document.getElementById(location.hash.slice(1));
  if (item?.matches("details")) {
    item.open = true;
    item.scrollIntoView();
  }
  markChapter();
}
addEventListener("hashchange", reveal);
addEventListener("scroll", markChapter, {passive:true});
addEventListener("resize", markChapter);
reveal();
"""


def build():
    links, parts = [], []
    for number, name in enumerate(CHAPTERS, start=1):
        extra = "<small>Optional</small>" if number in (5, 6) else ""
        links.append(f'<a href="#chapter-{number}"><b>{number:02}</b>{name}{extra}</a>')
        parts.append(chapter(number))
    links.append('<a href="#materials">Source materials</a>')
    parts.extend(appendix())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LightRAG by example</title><style>{CSS}</style></head>
<body><div class="book"><aside>
<header>LightRAG <span>by example</span></header>
<nav aria-label="Chapters">{"".join(links)}</nav>
<button type="button">Show all code</button></aside>
<main>{"".join(parts)}</main></div><script>{JS}</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=ROOT / "outputs/LightRAG.html")
    destination = parser.parse_args().destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(build(), encoding="utf-8")

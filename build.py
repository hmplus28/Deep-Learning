#!/usr/bin/env python3
"""Build index.html (self-contained course reader), notebooks/*.ipynb and CURRICULUM.md
from lessons/*.md.

Usage:  python3 build.py
Code-fence conventions inside lessons:
  ```python            -> shared code (goes in both notebooks)
  ```python pytorch    -> PyTorch only      (tabbed in the HTML)
  ```python tf         -> TensorFlow only   (tabbed in the HTML)
  ```text agent        -> prompt for an AI tutor/agent (copy button)
  ```quiz              -> interactive multiple choice question
"""
import json, re, pathlib

ROOT = pathlib.Path(__file__).parent
REPO = "hmplus28/Deep-Learning"
BRANCH = "main"

fence_re = re.compile(r"^```(\w+)?[ \t]*([\w-]*)[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


FIG_RE = re.compile(r"^\{\{fig:([\w-]+)\|(.*?)\}\}\s*$", re.M)


def inline_figs(text):
    """{{fig:name|caption}} -> <figure> with the SVG from figures/name.svg inlined
    (so it follows the light/dark theme through CSS variables)."""
    def rep(m):
        svg = (ROOT / "figures" / f"{m.group(1)}.svg").read_text(encoding="utf-8")
        svg = "\n".join(l for l in svg.split("\n") if l.strip())   # no blank lines (markdown HTML block)
        return f'\n<figure class="fig" tabindex="0">\n{svg}\n<figcaption>{m.group(2)}</figcaption>\n</figure>\n'
    return FIG_RE.sub(rep, text)


IMG_RE = re.compile(r"^\{\{img:([\w.-]+)\|(.*?)\|(\w+)\}\}\s*$", re.M)
CREDITS = json.loads((ROOT / "assets" / "images" / "credits.json").read_text(encoding="utf-8"))
USED_IMAGES = {}


def inline_imgs(text):
    """{{img:file.svg|caption|creditkey}} -> responsive <figure> with attribution (source + licence)."""
    def rep(m):
        f, cap, key = m.groups()
        c = CREDITS[key]
        USED_IMAGES[f] = key
        src = c["repo_path"] + f
        return (f'\n<figure class="fig ext" tabindex="0">\n<img src="assets/images/{f}" alt="{cap}" loading="lazy">\n'
                f'<figcaption>{cap}<br><small class="credit">منبع: <a href="{src}" target="_blank" rel="noopener">{c["work"]}</a> — '
                f'{c["author"]} · مجوز <a href="{c["license_url"]}" target="_blank" rel="noopener">{c["license"]}</a></small></figcaption>\n</figure>\n')
    return IMG_RE.sub(rep, text)


def parse_front(text):
    meta = {}
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if m:
        for line in m.group(1).split("\n"):
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        text = text[m.end():]
    return meta, text


def load_lessons():
    out = []
    for p in sorted((ROOT / "lessons").glob("*.md")):
        meta, text = parse_front(p.read_text(encoding="utf-8"))
        m = re.match(r"#\s*(.+)", text)
        title = m.group(1).strip() if m else p.stem
        out.append({"id": p.stem, "title": title, "meta": meta, "md": text,
                    "html_md": inline_imgs(inline_figs(text))})
    return out


def nb_cell(kind, src):
    lines = src.rstrip("\n").split("\n")
    src_l = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    if kind == "code":
        return {"cell_type": "code", "metadata": {}, "execution_count": None,
                "outputs": [], "source": src_l}
    return {"cell_type": "markdown", "metadata": {}, "source": src_l}


def make_notebook(lesson, flavor):
    cells = [nb_cell("md", f"# {lesson['title']}\n\nنسخه‌ی {'PyTorch' if flavor=='pytorch' else 'TensorFlow/Keras'} — "
                           "کدهای درس را سلول‌به‌سلول اجرا کن. توضیحات کامل در خواننده‌ی HTML است.")]
    md = lesson["md"]
    pos = 0
    for m in fence_re.finditer(md):
        before = md[pos:m.start()]
        pos = m.end()
        heads = [l for l in before.split("\n") if l.startswith("## ") or l.startswith("### ")]
        if heads:
            cells.append(nb_cell("md", "\n".join(heads[-2:])))
        lang, tag, body = m.group(1), m.group(2), m.group(3)
        if lang != "python":
            continue
        if tag in ("pytorch", "tf") and tag != flavor:
            continue
        cells.append(nb_cell("code", body))
    return {"cells": cells, "metadata": {"colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    lessons = load_lessons()
    for l in lessons:
        l["notebooks"] = []
        for flavor in ("pytorch", "tf"):
            has = any(m.group(1) == "python" and m.group(2) == flavor for m in fence_re.finditer(l["md"]))
            shared = any(m.group(1) == "python" and m.group(2) in ("", "exercise") for m in fence_re.finditer(l["md"]))
            if not (has or shared):
                continue
            name = f"{l['id']}-{flavor}.ipynb"
            (ROOT / "notebooks" / name).write_text(
                json.dumps(make_notebook(l, flavor), ensure_ascii=False, indent=1), encoding="utf-8")
            l["notebooks"].append({"flavor": flavor, "file": f"notebooks/{name}",
                "colab": f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/notebooks/{name}"})

    tpl = (ROOT / "template.html").read_text(encoding="utf-8")
    reader = [{**l, "md": l["html_md"]} for l in lessons]
    for r in reader:
        r.pop("html_md")
    data = json.dumps(reader, ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "index.html").write_text(tpl.replace("/*__DATA__*/[]", data), encoding="utf-8")

    cur = ["# سرفصل‌های دوره‌ی یادگیری عمیق (PyTorch + TensorFlow)\n",
           "> این فایل به‌صورت خودکار از `lessons/*.md` ساخته می‌شود (`python3 build.py`).\n"]
    for l in lessons:
        cur.append(f"\n## {l['title']}\n")
        for line in l["md"].split("\n"):
            if line.startswith("## "):
                cur.append(f"- **{line[3:].strip()}**")
            elif line.startswith("### "):
                cur.append(f"  - {line[4:].strip()}")
    (ROOT / "CURRICULUM.md").write_text("\n".join(cur) + "\n", encoding="utf-8")
    lines = ["# منابع و مجوز تصاویر\n", "تصاویر خارجی زیر بدون تغییر و با ذکر منبع در درس‌ها استفاده شده‌اند؛ شکل‌های پوشه‌ی `figures/` اختصاصی این دوره‌اند.\n"]
    for f, k in sorted(USED_IMAGES.items()):
        c = CREDITS[k]
        lines.append(f"- `assets/images/{f}` — [{c['work']}]({c['repo_path']}{f}) — {c['author']} — [{c['license']}]({c['license_url']})")
    (ROOT / "IMAGES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"built {len(lessons)} lessons")


if __name__ == "__main__":
    main()

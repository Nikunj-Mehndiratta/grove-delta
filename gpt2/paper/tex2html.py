"""
tex2html.py - renders main.tex (+ refs.bib) as a typeset HTML page and, with --pdf, prints it to PDF through headless
Chrome or Edge. Written for this paper's LaTeX (sections, paragraphs, lists, booktabs tables, one algorithm, natbib
citations, inline math via MathJax), not a general converter. For the official NeurIPS layout compile main.tex with
pdflatex + bibtex (e.g. on Overleaf).

    python gdelta/gpt2/paper/tex2html.py [--pdf]
"""
from __future__ import annotations

import html, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_group(s: str, i: int) -> tuple[str, int]:
    """s[i] == '{' -> (contents, index after the closing brace)."""
    assert s[i] == "{", s[i:i + 30]
    depth, j = 0, i
    while True:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def replace_cmd(s: str, name: str, fn, nargs: int = 1, optional: bool = False) -> str:
    out, i = [], 0
    pat = re.compile(r"\\" + name + r"(?![a-zA-Z])")
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:m.start()])
        j = m.end()
        opt = None
        if optional and j < len(s) and s[j] == "[":
            k = s.index("]", j)
            opt, j = s[j + 1:k], k + 1
        args = []
        for _ in range(nargs):
            while j < len(s) and s[j] == " ":
                j += 1
            if j < len(s) and s[j] == "{":
                a, j = find_group(s, j)
                args.append(a)
            else:
                args.append("")
        out.append(fn(opt, *args) if optional else fn(*args))
        i = j


# --------------------------------------------------------------------------------------------- bibliography

ACCENTS = {r"\'a": "á", r"\'e": "é", r'\"u': "ü", r'\"a': "ä", r"\u{g}": "ğ", r"\'o": "ó"}


def detex_bib(s: str) -> str:
    s = s.replace("{\\'a}", "á").replace("{\\'e}", "é").replace('{\\"u}', "ü").replace('{\\"a}', "ä")
    s = s.replace("{\\u{g}}", "ğ").replace("\\u{g}", "ğ")
    for k, v in ACCENTS.items():
        s = s.replace(k, v)
    s = replace_cmd(s, "url", lambda a: a)
    return s.replace("{", "").replace("}", "").replace("--", "–").replace("\\&", "&")


def parse_bib(text: str) -> dict:
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),", text):
        kind, key = m.group(1), m.group(2).strip()
        body, _ = find_group(text, m.end() - len(m.group(0)) + m.group(0).index("{"))
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{", body):
            val, _ = find_group(body, fm.end() - 1)
            fields[fm.group(1).lower()] = detex_bib(val)
        entries[key] = (kind, fields)
    return entries


def fmt_authors(a: str) -> str:
    names = []
    for n in [x.strip() for x in a.split(" and ")]:
        if n == "others":
            names.append("et al.")
        elif "," in n:
            last, first = [p.strip() for p in n.split(",", 1)]
            names.append(f"{first} {last}")
        else:
            names.append(n)
    if len(names) > 6:
        names = names[:6] + ["et al."]
    if len(names) == 1:
        return names[0]
    if names[-1] == "et al.":
        return ", ".join(names[:-1]) + " et al."
    return ", ".join(names[:-1]) + " and " + names[-1]


def fmt_entry(kind, f) -> str:
    au = html.escape(fmt_authors(f.get("author", "")))
    parts = [au if au.endswith(".") else au + ".", f"<i>{html.escape(f.get('title', ''))}</i>."]
    venue = f.get("booktitle") or f.get("journal") or f.get("institution") or f.get("howpublished") or ""
    if venue:
        parts.append(("In " if "booktitle" in f else "") + html.escape(venue) + ".")
    if f.get("number") and kind == "techreport":
        parts.append(f"Technical report {html.escape(f['number'])}.")
    if f.get("pages"):
        parts.append(f"Pages {html.escape(f['pages'])}.")
    if f.get("note"):
        parts.append(html.escape(f["note"]) + ".")
    parts.append(f.get("year", "") + ".")
    return " ".join(parts)


# --------------------------------------------------------------------------------------------- main conversion

def main(argv):
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    bib = parse_bib((HERE / "refs.bib").read_text(encoding="utf-8"))
    tex = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())
    title, _ = find_group(tex, tex.index("\\title{") + 6)
    abstract = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    body = tex.split("\\maketitle")[1].split("\\end{abstract}")[1]
    main_part, rest = body.split("\\bibliographystyle")
    appendix = rest.split("\\appendix")[1].split("\\end{document}")[0]

    # numbering: sections, tables, algorithms
    labels, cites = {}, []
    sec = [0, 0]
    appx = {"on": False, "n": 0}

    def number_pass(text, appendix_mode):
        nonlocal sec
        counters = {"table": 0, "algorithm": 0}
        for m in re.finditer(r"\\(section|subsection)\{|\\begin\{(table|algorithm)\}|\\label\{([^}]*)\}", text):
            if m.group(1) == "section":
                if appendix_mode:
                    appx["n"] += 1
                    cur = chr(64 + appx["n"])
                else:
                    sec = [sec[0] + 1, 0]
                    cur = str(sec[0])
                last = ("sec", cur)
            elif m.group(1) == "subsection":
                sec[1] += 1
                last = ("sec", f"{sec[0]}.{sec[1]}")
            elif m.group(2):
                kind = m.group(2)
                number_pass.tab[kind] += 1
                last = (kind, str(number_pass.tab[kind]))
            elif m.group(3):
                labels[m.group(3)] = last[1]
        return
    number_pass.tab = {"table": 0, "algorithm": 0}
    number_pass(main_part, False)
    number_pass(appendix, True)
    for m in re.finditer(r"\\cite[pt]?\{([^}]*)\}", tex):
        for k in m.group(1).split(","):
            if k.strip() not in cites:
                cites.append(k.strip())

    def inline(s: str) -> str:
        """Text parts get the LaTeX -> HTML rewrites; $...$ math is left for MathJax (only \\textsc is mapped)."""
        parts = re.split(r"(\$[^$]*\$)", s)
        for i in range(len(parts)):
            if i % 2:
                parts[i] = replace_cmd(parts[i], "textsc", lambda a: "\\textsf{" + a.upper() + "}")
            else:
                parts[i] = text_part(parts[i])
        return "".join(parts)

    def text_part(s: str) -> str:
        s = s.replace("\\bpb{}", "bits per byte")
        s = re.sub(r"\\S(?![a-zA-Z])", "§", s).replace("\\,", "&thinsp;")
        s = replace_cmd(s, "pending", lambda opt, a="": f'<span class="pending">{opt or "pending"}</span>', 0, True)
        s = replace_cmd(s, "citep", lambda a: "[" + ", ".join(
            f'<a href="#ref-{k.strip()}">{cites.index(k.strip()) + 1}</a>' for k in a.split(",")) + "]")
        s = replace_cmd(s, "citet", lambda a: ", ".join(
            f'{html.escape(fmt_authors(bib[k.strip()][1].get("author", "")).split(" and ")[0])} '
            f'[<a href="#ref-{k.strip()}">{cites.index(k.strip()) + 1}</a>]' for k in a.split(",")))
        s = replace_cmd(s, "ref", lambda a: labels.get(a, "??"))
        s = replace_cmd(s, "label", lambda a: "")
        s = replace_cmd(s, "emph", lambda a: f"<em>{a}</em>")
        s = replace_cmd(s, "textit", lambda a: f"<em>{a}</em>")
        s = replace_cmd(s, "textbf", lambda a: f"<b>{a}</b>")
        s = replace_cmd(s, "texttt", lambda a: f"<code>{a}</code>")
        s = replace_cmd(s, "textsc", lambda a: f'<span style="font-variant:small-caps">{a}</span>')
        s = replace_cmd(s, "url", lambda a: f"<code>{a}</code>")
        for a, b in [("\\%", "%"), ("\\&", "&amp;"), ("\\_", "_"), ("``", "“"), ("''", "”"), ("---", "—"),
                     ("--", "–"), ("{,}", ","), ("\\quad", " "), ("\\small", ""), ("\\centering", ""),
                     ("\\ldots", "…"), ("\\\\", "<br>")]:
            s = s.replace(a, b)
        return s.replace("~", "&nbsp;").replace("\\ ", " ")

    def tabular_html(spec_body: str) -> str:
        rows = [r.strip() for r in re.split(r"\\\\", spec_body) if r.strip()]
        out, rule_next = ["<table>"], ""
        span_left = 0
        for r in rows:
            cls = []
            while True:
                m = re.match(r"\\(toprule|midrule|bottomrule)\s*", r)
                if not m:
                    break
                cls.append(m.group(1))
                r = r[m.end():]
            if not r.strip():
                if out[-1].startswith("<tr"):
                    out[-1] = out[-1].replace("<tr", f'<tr class="{" ".join(cls)}-after"', 1)
                else:
                    rule_next = " ".join(cls)
                continue
            cells = re.split(r"(?<!\\)&", r)
            tds = []
            for ci, c in enumerate(cells):
                c = c.strip()
                mm = re.match(r"\\multirow\{(\d+)\}\{\*\}\{(.*)\}$", c)
                if mm:
                    tds.append(f'<td rowspan="{mm.group(1)}">{inline(mm.group(2))}</td>')
                    span_left = int(mm.group(1)) - 1
                    continue
                if ci == 0 and not c and span_left > 0:
                    span_left -= 1
                    continue
                tds.append(f"<td>{inline(c)}</td>")
            klass = " ".join(cls + ([rule_next] if rule_next else []))
            rule_next = ""
            out.append(f'<tr class="{klass}">' + "".join(tds) + "</tr>")
        out.append("</table>")
        return "\n".join(out)

    def block(text: str, appendix_mode=False) -> str:
        out = []
        # tables
        def table_repl(m):
            t = m.group(1)
            cap = ""
            ci = t.find("\\caption{")
            if ci >= 0:
                cap, _ = find_group(t, ci + 8)
            lab = re.search(r"\\label\{([^}]*)\}", t)
            num = labels.get(lab.group(1), "") if lab else ""
            tabs = []
            for tm in re.finditer(r"\\begin\{tabular\}", t):
                j = tm.end()
                _, j = find_group(t, j)
                end = t.index("\\end{tabular}", j)
                tabs.append(tabular_html(t[j:end]))
            return (f'\n\n<figure class="tab"><figcaption><b>Table {num}:</b> {inline(cap)}</figcaption>'
                    f'<div class="tabs">{"".join(tabs)}</div></figure>\n\n')
        text = re.sub(r"\\begin\{table\}(?:\[[^\]]*\])?(.*?)\\end\{table\}", table_repl, text, flags=re.S)

        def algo_repl(m):
            t = m.group(1)
            cap, _ = find_group(t, t.index("\\caption{") + 8)
            lab = re.search(r"\\label\{([^}]*)\}", t)
            lines, depth = [], 0
            body = t.split("\\begin{algorithmic}")[1].split("\\end{algorithmic}")[0]
            for tok in re.finditer(r"\\(STATE|FORALL|ENDFOR|IF|ENDIF)\s*", body):
                kind = tok.group(1)
                nxt = re.search(r"\\(STATE|FORALL|ENDFOR|IF|ENDIF)", body[tok.end():])
                seg = body[tok.end(): tok.end() + nxt.start()] if nxt else body[tok.end():]
                if kind in ("ENDFOR", "ENDIF"):
                    depth -= 1
                    lines.append((depth, "<b>end</b>"))
                    continue
                if kind in ("FORALL", "IF"):
                    cond, after = find_group(seg, seg.index("{"))
                    word = "for all" if kind == "FORALL" else "if"
                    lines.append((depth, f"<b>{word}</b> {inline(cond)} <b>{'do' if kind == 'FORALL' else 'then'}</b>"))
                    depth += 1
                    rest_ = seg[after:].strip()
                    if rest_:
                        lines.append((depth, inline(rest_.replace("\\STATE", ""))))
                    continue
                lines.append((depth, inline(seg.strip())))
            rows = "".join(f'<div style="padding-left:{1.4 * d}em">{l}</div>' for d, l in lines if l.strip())
            return (f'\n\n<figure class="algo"><figcaption><b>Algorithm {labels.get(lab.group(1), "")}:</b> '
                    f'{inline(cap)}</figcaption>{rows}</figure>\n\n')
        text = re.sub(r"\\begin\{algorithm\}(?:\[[^\]]*\])?(.*?)\\end\{algorithm\}", algo_repl, text, flags=re.S)

        def items_repl(m):
            its = [x.strip() for x in m.group(1).split("\\item") if x.strip()]
            return "\n\n<ul>" + "".join(f"<li>{inline(x)}</li>" for x in its) + "</ul>\n\n"
        text = re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", items_repl, text, flags=re.S)

        def sec_repl(m):
            kind, ttl = m.group(1), m.group(2)
            lab = re.match(r"\s*\\label\{([^}]*)\}", text[m.end():])
            return f"\n\n<h{2 if kind == 'section' else 3}>{{SEC}}{inline(ttl)}</h{2 if kind == 'section' else 3}>\n\n"
        text = re.sub(r"\\(section|subsection)\{([^}]*)\}", sec_repl, text)
        # number headings in order
        nums = iter([v for v in []])
        sec_nums = []
        s1, s2, ap = 0, 0, 0
        for m in re.finditer(r"<h([23])>\{SEC\}", text):
            if m.group(1) == "2":
                if appendix_mode:
                    ap += 1
                    sec_nums.append(chr(64 + ap) + "&ensp;")
                else:
                    s1, s2 = s1 + 1, 0
                    sec_nums.append(f"{s1}&ensp;")
            else:
                s2 += 1
                sec_nums.append(f"{s1}.{s2}&ensp;")
        it = iter(sec_nums)
        text = re.sub(r"\{SEC\}", lambda _: next(it), text)
        text = replace_cmd(text, "paragraph", lambda a: f"\n\n@@PARA@@<b>{inline(a)}</b>&ensp;")
        for para in re.split(r"\n\s*\n", text):
            p = para.strip()
            if not p:
                continue
            if p.startswith(("<h2", "<h3", "<figure", "<ul")):
                out.append(p)
                continue
            p = p.replace("@@PARA@@", "")
            long_math = any(len(mm) > 40 for mm in re.findall(r"\$[^$]*\$", p))   # unbreakable: avoid stretched gaps
            out.append(f'<p{" class=\"ragged\"" if long_math else ""}>{inline(p)}</p>')
        return "\n".join(out)

    main_html = block(main_part)
    appendix_html = block(appendix, appendix_mode=True)
    refs_html = "".join(f'<li id="ref-{k}">{fmt_entry(*bib[k])}</li>' for k in cites if k in bib)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Grove-Delta paper draft</title>
<script>window.MathJax = {{tex: {{inlineMath: [['$','$']], displayMath: [['\\\\[','\\\\]']]}},
  startup: {{pageReady: () => MathJax.startup.defaultPageReady().then(() => {{document.body.dataset.ready = '1';}})}}}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
<style>
@page {{ size: Letter; margin: 1in 1.5in; }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 10pt; line-height: 1.32; color: #000; margin: 0; }}
h1 {{ font-size: 17pt; text-align: center; margin: 0.2in 0 0.15in; line-height: 1.25; border-top: 4px solid #000;
      border-bottom: 1px solid #000; padding: 0.12in 0; }}
.author {{ text-align: center; margin-bottom: 0.25in; }}
.draft {{ text-align: center; color: #666; font-style: italic; margin-bottom: 0.2in; }}
.abstract {{ margin: 0 0.5in 0.2in; }} .abstract h2 {{ text-align: center; font-size: 12pt; margin: 0 0 6px; }}
h2 {{ font-size: 12pt; margin: 16px 0 6px; }} h3 {{ font-size: 10.5pt; margin: 12px 0 4px; }}
p {{ margin: 0 0 7px; text-align: justify; hyphens: auto; }} p.ragged {{ text-align: left; }}
ul {{ margin: 4px 0 8px 1.2em; padding: 0; }} li {{ margin-bottom: 3px; text-align: justify; }}
code {{ font-family: "Courier New", monospace; font-size: 9pt; }}
.pending {{ color: #888; font-style: italic; }}
figure {{ margin: 12px 0; break-inside: avoid; }} figcaption {{ font-size: 9pt; margin-bottom: 5px; }}
.tabs {{ display: flex; gap: 18px; justify-content: center; flex-wrap: wrap; }}
table {{ border-collapse: collapse; font-size: 8.6pt; }} td {{ padding: 2px 6px; vertical-align: top; }}
tr.toprule td {{ border-top: 1.4px solid #000; }} tr.midrule td {{ border-top: 0.6px solid #000; }}
tr.bottomrule-after td {{ border-bottom: 1.4px solid #000; }} tr.midrule-after td {{ border-bottom: 0.6px solid #000; }}
tr.toprule-after td {{ border-bottom: 0.6px solid #000; }}
.algo {{ border-top: 1px solid #000; border-bottom: 1px solid #000; padding: 4px 0; font-size: 9pt; }}
.algo figcaption {{ border-bottom: 0.6px solid #000; padding-bottom: 3px; }}
.refs li {{ font-size: 9pt; margin-bottom: 4px; text-align: left; overflow-wrap: anywhere; }} .refs {{ padding-left: 1.6em; }}
.appendix {{ break-before: page; }}
</style></head><body>
<h1>{inline(title).replace("<br>", " ")}</h1>
<div class="author">Anonymous Author(s)</div>
<div class="draft">Draft: experiments in progress. Values marked <span class="pending">pending</span> are not yet measured.</div>
<div class="abstract"><h2>Abstract</h2><p>{inline(abstract.strip())}</p></div>
{main_html}
<h2>References</h2><ol class="refs">{refs_html}</ol>
<div class="appendix">{appendix_html}</div>
</body></html>"""
    out = HERE / "grove_delta_paper.html"
    out.write_text(page, encoding="utf-8")
    print("wrote", out)
    if "--pdf" in argv:
        browser = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                                    shutil.which("chrome") or "", shutil.which("msedge") or ""] if p and Path(p).exists()),
                       None)
        if not browser:
            raise SystemExit("no Chrome or Edge found")
        pdf = HERE / "grove_delta_paper.pdf"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=20000", "--run-all-compositor-stages-before-draw",
                        f"--print-to-pdf={pdf}", out.as_uri()], check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("wrote", pdf, pdf.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1:])

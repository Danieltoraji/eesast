#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build article/7_articlev5.tex (and optionally the PDF) from 7_articlev5.md.

Only the Python standard library is used.  The layout lives in
latex_template.tex; the generated TeX is checked in, so readers can compile it
without running this script.  Re-run it after editing the Markdown source:

    python sast_weekly1/article/build_tex.py
    python sast_weekly1/article/build_tex.py --pdf
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "7_articlev5.md"
TEX = HERE / "7_articlev5.tex"
PDF = HERE / "7_articlev5.pdf"
BUILD = HERE / "build_tex"
TEMPLATE_FILE = HERE / "latex_template.tex"

QUOTE_PREFIX = re.compile(r"^(?:[ \t]*>[ \t]?)+")
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$")
DM_PLACEHOLDER = re.compile(r"^@@DMATH(\d{3})@@$")
LIST_RE = re.compile(r"^(?:([-+*])|(\d+)\.)[ \t]+(.+)$")
IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")


class BuildError(RuntimeError):
    pass


def fail(message: str) -> "NoReturn":
    raise BuildError(message)


def strip_quote_markers(line: str) -> str:
    return QUOTE_PREFIX.sub("", line, count=1)


def protect_display_math(text: str) -> tuple[str, list[str]]:
    """Replace every $$...$$ block with a line-level placeholder.

    Quoted display math in the source has a few interior lines without a
    leading >.  If the opening line is quoted, strip a quote prefix from
    interior lines too and keep the placeholder quoted, so that blockquote
    grouping happens only after the math block has become atomic.
    """
    lines = text.split("\n")
    displays: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        qm = QUOTE_PREFIX.match(line)
        quoted = bool(qm)
        bodyline = line[qm.end():] if qm else line
        if bodyline.strip() != "$$":
            out.append(line)
            i += 1
            continue
        prefix = line[:qm.end()] if qm else ""
        j = i + 1
        body: list[str] = []
        while j < len(lines):
            lj = lines[j]
            qmj = QUOTE_PREFIX.match(lj)
            content = lj[qmj.end():] if qmj else lj
            if content.strip() == "$$":
                break
            body.append(content if quoted else lj)
            j += 1
        if j >= len(lines):
            fail(f"unclosed display math near source line {i + 1}")
        tex = "\n".join(body).strip()
        if not tex:
            fail(f"empty display math near source line {i + 1}")
        idx = len(displays)
        displays.append(tex)
        out.append(prefix + f"@@DMATH{idx:03d}@@")
        i = j + 1
    return "\n".join(out), displays


def split_table_row(line: str) -> list[str]:
    t = line.strip()
    if not (t.startswith("|") and t.endswith("|")):
        fail(f"not a pipe-table row: {line!r}")
    cells = re.split(r"(?<!\\)\|", t[1:-1])
    return [c.strip().replace("\\|", "|") for c in cells]


def is_list_line(line: str) -> bool:
    return LIST_RE.match(line) is not None


def is_special_start(line: str) -> bool:
    s = line.strip()
    return (
        s == ""
        or s == "---"
        or s.startswith("```")
        or s.startswith("|")
        or s.startswith(">")
        or HEADING_RE.match(line) is not None
        or DM_PLACEHOLDER.match(s) is not None
        or IMAGE_RE.match(s) is not None
        or is_list_line(line)
    )


def parse_table(lines: list[str], i: int) -> tuple[tuple, int]:
    start = i
    raw = []
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        raw.append(lines[i])
        i += 1
    if len(raw) < 2:
        fail(f"table at source line {start + 1} has fewer than two rows")
    header = split_table_row(raw[0])
    separators = split_table_row(raw[1])
    if len(separators) != len(header):
        fail(f"table separator column mismatch at source line {start + 2}")
    aligns = []
    for cell in separators:
        if not re.fullmatch(r":?-{3,}:?", cell):
            fail(f"bad table separator {cell!r} at source line {start + 2}")
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("c")
        elif cell.endswith(":"):
            aligns.append("r")
        elif cell.startswith(":"):
            aligns.append("l")
        else:
            aligns.append("l")
    rows = []
    for rawline in raw[2:]:
        row = split_table_row(rawline)
        if len(row) != len(header):
            fail(f"table row column mismatch near source line {start + 1}: {rawline!r}")
        rows.append(row)
    return ("table", header, aligns, rows), i


def parse_blocks(lines: list[str]) -> list[tuple]:
    blocks: list[tuple] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        hm = HEADING_RE.match(line)
        if hm:
            blocks.append(("heading", len(hm.group(1)), hm.group(2).strip()))
            i += 1
            continue

        dm = DM_PLACEHOLDER.match(line.strip())
        if dm:
            blocks.append(("dmath", int(dm.group(1))))
            i += 1
            continue

        if line.lstrip().startswith("```"):
            fence = line.strip()
            lang = fence[3:].strip() or ""
            i += 1
            code = []
            while i < n and not lines[i].lstrip().startswith("```"):
                code.append(lines[i])
                i += 1
            if i >= n:
                fail("unclosed fenced code block")
            i += 1
            blocks.append(("code", lang, "\n".join(code)))
            continue

        if line.lstrip().startswith("|"):
            tb, i = parse_table(lines, i)
            blocks.append(tb)
            continue

        if line.lstrip().startswith(">"):
            inner = []
            while i < n and lines[i].lstrip().startswith(">"):
                inner.append(strip_quote_markers(lines[i]))
                i += 1
            blocks.append(("quote", parse_blocks(inner)))
            continue

        if is_list_line(line):
            lm = LIST_RE.match(line)
            assert lm is not None
            ordered = lm.group(2) is not None
            start = int(lm.group(2)) if ordered else 1
            items: list[list[tuple]] = []
            while i < n:
                mm = LIST_RE.match(lines[i])
                if mm is None or (mm.group(2) is not None) != ordered:
                    break
                item_text = mm.group(3).strip()
                items.append(parse_blocks([item_text]))
                i += 1
            blocks.append(("ol" if ordered else "ul", start, items))
            continue

        if line.strip() == "---":
            blocks.append(("hr",))
            i += 1
            continue

        im = IMAGE_RE.match(line.strip())
        if im:
            blocks.append(("image", im.group(1), im.group(2).strip()))
            i += 1
            continue

        # Paragraph: consome ordinary continuation lines until a blank line or
        # the start of another block.  All paragraphs in this source are
        # one-line paragraphs, but joining here makes the parser reusable.
        para = [line.strip()]
        i += 1
        while i < n and not is_special_start(lines[i]):
            para.append(lines[i].strip())
            i += 1
        blocks.append(("p", join_wrapped_lines(para)))
    return blocks


def join_wrapped_lines(parts: list[str]) -> str:
    "Join Markdown soft line breaks without adding a space between CJK."
    out = parts[0]
    for part in parts[1:]:
        if not part:
            continue
        if re.search(r"[\u4e00-\u9fff]$", out) or re.match(r"[\u4e00-\u9fff]", part):
            out += part
        else:
            out += " " + part
    return out


def merge_ordered_lists(blocks: list[tuple]) -> list[tuple]:
    """Merge a numbered item, its explanatory blocks, and the next number.

    The author writes number 1, a paragraph and a boxed derivation, then
    number 2.  CommonMark would end the list at the first unindented block,
    but the article clearly intends one continuous numbered list.  Merge only
    while the next ordered list starts at the exact expected number and no
    heading occurs in between.
    """
    out: list[tuple] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b[0] != "ol":
            out.append(b)
            i += 1
            continue
        start = b[1]
        items = [list(it) for it in b[2]]
        expected = start + len(items)
        pending: list[tuple] = []
        j = i + 1
        while j < len(blocks):
            nb = blocks[j]
            if nb[0] == "heading":
                break
            if nb[0] == "ol":
                if nb[1] != expected:
                    break
                if pending:
                    items[-1].extend(pending)
                    pending = []
                items.extend(list(it) for it in nb[2])
                expected += len(nb[2])
                j += 1
                continue
            pending.append(nb)
            j += 1
        out.append(("ol", start, items))
        out.extend(pending)
        i = j
    return out


def ast_signature(blocks: list[tuple]) -> str:
    counts: dict[str, int] = {}

    def walk(bs: list[tuple]) -> None:
        for b in bs:
            counts[b[0]] = counts.get(b[0], 0) + 1
            if b[0] == "quote":
                walk(b[1])
            elif b[0] in ("ol", "ul"):
                for it in b[2]:
                    walk(it)

    walk(blocks)
    return " ".join(f"{k}={counts[k]}" for k in sorted(counts))






GREEK_PLAIN = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "vartheta": "ϑ", "lambda": "λ", "mu": "μ",
    "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
COMMAND_PLAIN = {
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
    "to": "→", "rightarrow": "→", "times": "×", "cdot": "·",
    "pm": "±", "approx": "≈", "sim": "∼", "infty": "∞",
}


def math_to_plain(tex: str) -> str:
    """A small lossy plain-text rendering used for PDF bookmarks only."""
    t = tex
    t = re.sub(r"\\(?:text|mathrm|mathbf|mathsf|operatorname)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:mathbf|mathrm|mathsf)\s+([A-Za-z0-9])", r"\1", t)
    t = t.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
    t = t.replace(r"\quad", " ").replace(r"\qquad", " ")
    t = re.sub(
        r"\\([A-Za-z]+)",
        lambda m: GREEK_PLAIN.get(m.group(1), COMMAND_PLAIN.get(m.group(1), "")),
        t,
    )
    t = t.replace("{", "").replace("}", "").replace("$", "")
    t = t.replace("^", "").replace("_", "").replace("\\", "")
    return re.sub(r"\s+", " ", t).strip()


def heading_to_plain(text: str) -> str:
    t = re.sub(r"\$([^$]+)\$", lambda m: math_to_plain(m.group(1)), text)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = t.replace("**", "").replace("*", "").replace("~~", "")
    t = t.replace("\\", "")
    return re.sub(r"\s+", " ", t).strip()


# Inline TeX escaping for characters that must stay literal in running text.
_TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{", "}": r"\}",
    "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    "<": r"\textless{}", ">": r"\textgreater{}",
}


def tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


def url_for_href(url: str) -> str:
    """Escape characters that TeX would otherwise consume in an href."""
    return (
        url.replace("\\", "%5C")
        .replace("{", "%7B")
        .replace("}", "%7D")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("&", r"\&")
    )


BARE_URL_RE = re.compile(r"https?://[^\s<>]+")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^()\s]+)\)")


class InlineRenderer:
    def __init__(self) -> None:
        self.math = 0
        self.code = 0
        self.links = 0
        self.emphasis = 0
        self.strike = 0

    def render(self, text: str) -> str:
        return self._render(text)

    def _render(self, s: str) -> str:
        out: list[str] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                out.append(tex_escape("".join(buf)))
                buf.clear()

        i = 0
        n = len(s)
        while i < n:
            if s[i] == "$":
                j = i + 1
                while j < n:
                    if s[j] == "$" and s[j - 1] != "\\":
                        break
                    j += 1
                if j >= n:
                    fail(f"unmatched inline math: {s[i:i + 60]!r}")
                tex = s[i + 1:j].strip()
                if not tex:
                    fail("empty inline math")
                flush()
                out.append("$" + tex + "$")
                self.math += 1
                i = j + 1
                continue

            if s[i] == "`":
                j = s.find("`", i + 1)
                if j < 0:
                    fail(f"unmatched inline code: {s[i:i + 60]!r}")
                code = s[i + 1:j]
                if "{" in code or "}" in code:
                    fail(f"brace in inline code needs special handling: {code!r}")
                flush()
                out.append(r"\textcolor{codeFg}{\texttt{\detokenize{" + code + "}}}")
                self.code += 1
                i = j + 1
                continue

            if s.startswith("**", i):
                j = s.find("**", i + 2)
                if j < 0:
                    fail(f"unmatched bold: {s[i:i + 60]!r}")
                flush()
                out.append(r"\textbf{" + self._render(s[i + 2:j]) + "}")
                self.emphasis += 1
                i = j + 2
                continue

            if s.startswith("~~", i):
                j = s.find("~~", i + 2)
                if j < 0:
                    fail(f"unmatched strike-through: {s[i:i + 60]!r}")
                flush()
                out.append(r"\sout{" + self._render(s[i + 2:j]) + "}")
                self.strike += 1
                i = j + 2
                continue

            if s[i] == "*":
                j = s.find("*", i + 1)
                if j < 0:
                    fail(f"unmatched emphasis: {s[i:i + 60]!r}")
                flush()
                out.append(r"\emph{" + self._render(s[i + 1:j]) + "}")
                self.emphasis += 1
                i = j + 1
                continue

            if s[i] == "[":
                m = MD_LINK_RE.match(s, i)
                if m:
                    flush()
                    label = self._render(m.group(1))
                    url = m.group(2)
                    out.append(r"\href{" + url_for_href(url) + "}{" + label + "}")
                    self.links += 1
                    i = m.end()
                    continue

            if s.startswith("http://", i) or s.startswith("https://", i):
                m = BARE_URL_RE.match(s, i)
                assert m is not None
                raw = m.group(0)
                tail = ""
                while raw and raw[-1] in ".,;:":
                    tail = raw[-1] + tail
                    raw = raw[:-1]
                flush()
                out.append(r"\url{" + raw + "}")
                if tail:
                    out.append(tex_escape(tail))
                self.links += 1
                i = m.end()
                continue

            if s.startswith("![", i):
                fail("inline image inside a paragraph: " + s[i:i + 80])

            buf.append(s[i])
            i += 1
        flush()
        return "".join(out)


def check_inline_balance(raw_text: str) -> None:
    """Catch a few Markdown features that this small builder does not support."""
    if "<details" in raw_text or "<summary" in raw_text:
        fail("raw HTML <details> is not supported by this builder")


TAG_RE = re.compile(r"\\qquad\s*\((\d+\.\d+)\)\s*$")

FIGURE_WIDTHS = {
    "ch0_level_map.png": 0.83,
    "fig1_1_normalized_plane.png": 0.86,
    "fig1_2_intrinsics_mapping.png": 0.60,
    "ch2_pnp.jpg": 0.66,
    "ch4_within_basin_profile.png": 0.80,
    "ch5_dual_solution_camera.png": 0.91,
    "ch5_dual_camera_world.png": 0.68,
    "ch5_branch_evolution.png": 0.98,
    "ch5_wrong_branch_probability.png": 0.86,
    "ch5_wrong_branch_position_offset.png": 0.86,
}

# (column specification, table font) for the four Markdown tables, in order.
TABLE_SPECS = [
    (r"@{}>{\raggedright\arraybackslash}p{0.235\linewidth} >{\centering\arraybackslash}p{0.065\linewidth} >{\centering\arraybackslash}p{0.155\linewidth} >{\centering\arraybackslash}p{0.10\linewidth} >{\centering\arraybackslash}p{0.065\linewidth} >{\raggedright\arraybackslash}X@{}", r"\small"),
    (r"@{}>{\raggedright\arraybackslash}p{0.07\linewidth} >{\raggedright\arraybackslash}p{0.255\linewidth} >{\raggedright\arraybackslash}p{0.255\linewidth} >{\raggedright\arraybackslash}X@{}", r"\footnotesize"),
    (r"@{}>{\raggedright\arraybackslash}p{0.235\linewidth} >{\centering\arraybackslash}p{0.155\linewidth} >{\centering\arraybackslash}p{0.26\linewidth} >{\centering\arraybackslash}p{0.095\linewidth} >{\raggedright\arraybackslash}X@{}", r"\footnotesize"),
    (r"@{}>{\raggedright\arraybackslash}p{0.10\linewidth} c c >{\raggedright\arraybackslash}X@{}", r"\small"),
]


def first_paragraph(blocks: list[tuple]) -> str:
    for b in blocks:
        if b[0] == "p":
            return b[1]
    return ""


def classify_quote(blocks: list[tuple]) -> str:
    text = first_paragraph(blocks).lstrip()
    if "写在前面" in text:
        return "prefacebox"
    if text.startswith("**结论") or text.startswith("**引理"):
        return "resultbox"
    if text.startswith("**单应矩阵**"):
        return "definitionbox"
    if text.startswith("**已知"):
        return "questionbox"
    return "notebox"


def display_to_tex(tex: str) -> str:
    m = TAG_RE.search(tex)
    if m:
        tag = m.group(1)
        body = tex[:m.start()].rstrip()
        return (
            "\\begin{equation*}\n"
            + body
            + "\n\\tag{" + tag + "}\\label{eq:" + tag + "}\n"
            + "\\end{equation*}"
        )
    return "\\[\n" + tex + "\n\\]"


class Renderer:
    def __init__(self) -> None:
        self.inline = InlineRenderer()
        self.tables = 0
        self.figures = 0
        self.dmath_used: list[int] = []

    def render_blocks(self, blocks: list[tuple]) -> str:
        return "\n\n".join(self.render_block(b) for b in blocks)

    def render_block(self, b: tuple) -> str:
        kind = b[0]
        if kind == "p":
            return self.inline.render(b[1])
        if kind == "heading":
            return self.render_heading(b[1], b[2])
        if kind == "dmath":
            self.dmath_used.append(b[1])
            return display_to_tex(DISPLAYS[b[1]])
        if kind == "quote":
            env = classify_quote(b[1])
            return "\\begin{" + env + "}\n" + self.render_blocks(b[1]) + "\n\\end{" + env + "}"
        if kind == "ol":
            start = b[1]
            env_start = "\\begin{enumerate}" if start == 1 else "\\begin{enumerate}[start=" + str(start) + "]"
            body = [env_start]
            for item in b[2]:
                body.append("\\item " + self.render_blocks(item))
            body.append("\\end{enumerate}")
            return "\n".join(body)
        if kind == "ul":
            body = ["\\begin{itemize}"]
            for item in b[2]:
                body.append("\\item " + self.render_blocks(item))
            body.append("\\end{itemize}")
            return "\n".join(body)
        if kind == "table":
            result = self.render_table(b)
            self.tables += 1
            return result
        if kind == "image":
            result = self.render_image(b[1], b[2])
            self.figures += 1
            return result
        if kind == "code":
            return "\\begin{lstlisting}\n" + b[2] + "\n\\end{lstlisting}"
        if kind == "hr":
            return "\\par\\addvspace{0.4\\baselineskip}\\noindent\\begin{center}\\textcolor{tealLine}{\\rule{0.42\\linewidth}{0.7pt}}\\end{center}\\addvspace{0.3\\baselineskip}"
        fail(f"unknown block kind: {kind}")

    def render_heading(self, level: int, raw: str) -> str:
        rendered = self.inline.render(raw)
        plain = heading_to_plain(raw)
        if level == 2:
            # Appendix starts on a fresh page; this also gives the long
            # reference list a natural visual break.
            if raw.startswith("附录"):
                return "\\clearpage\n\\HTwo{" + rendered + "}{" + plain + "}"
            return "\\HTwo{" + rendered + "}{" + plain + "}"
        if level == 3:
            return "\\HThree{" + rendered + "}{" + plain + "}"
        if level == 4:
            return "\\HFour{" + rendered + "}{" + plain + "}"
        if level == 5:
            return "\\HFive{" + rendered + "}"
        fail(f"unsupported heading level {level}: {raw!r}")

    def render_table(self, b: tuple) -> str:
        header, aligns, rows = b[1], b[2], b[3]
        if self.tables >= len(TABLE_SPECS):
            fail("more Markdown tables than configured table layouts")
        spec, font = TABLE_SPECS[self.tables]

        def row_tex(cells: list[str], is_header: bool, stripe: bool = False) -> str:
            made = [self.inline.render(cell) for cell in cells]
            if is_header:
                made = [r"\textbf{" + x + "}" for x in made]
            prefix = ""
            if is_header:
                prefix = r"\rowcolor{tableHead} "
            elif stripe:
                prefix = r"\rowcolor{tableStripe} "
            return prefix + " & ".join(made) + r" \\"

        out = [
            r"\begin{center}",
            font,
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{1.22}",
            r"\arrayrulecolor{tealLine}",
            r"\begin{tabularx}{\linewidth}{" + spec + "}",
            r"\toprule",
            row_tex(header, True),
            r"\midrule",
        ]
        for idx, row in enumerate(rows):
            out.append(row_tex(row, False, stripe=(idx % 2 == 1)))
        out.extend([r"\bottomrule", r"\end{tabularx}", r"\end{center}"])
        return "\n".join(out)

    def render_image(self, alt: str, raw_path: str) -> str:
        target = image_target(raw_path)
        name = Path(target).name
        if name not in FIGURE_WIDTHS:
            fail(f"no configured width for figure {name!r}")
        width = FIGURE_WIDTHS[name]
        lead = ""
        rest = alt
        m = re.match(r"^(图\s*\d+-\d+)\s*(.*)$", alt)
        if m:
            lead = m.group(1)
            rest = m.group(2)
        if lead:
            cap = r"\textcolor{tealDark}{\sffamily\bfseries " + lead + r"}\quad " + self.inline.render(rest)
        else:
            cap = self.inline.render(alt)
        return "\n".join([
            r"\begin{figure}[H]",
            r"\centering",
            r"\includegraphics[width=" + f"{width:.2f}" + r"\linewidth]{" + target + "}",
            r"\caption*{" + cap + "}",
            r"\end{figure}",
        ])


def image_target(raw_path: str) -> str:
    path = HERE / raw_path
    if path.suffix.lower() == ".svg":
        # XeLaTeX cannot include SVG directly.  These two figures have a
        # high-resolution PNG counterpart prepared from the same source.
        path = HERE / "figures" / "v5" / (path.stem + ".png")
    if not path.is_file():
        fail(f"figure not found: {path}")
    return path.relative_to(HERE).as_posix()


def build_tex() -> str:
    global DISPLAYS
    raw_source = SRC.read_bytes()
    source_text = raw_source.decode("utf-8-sig")
    source_text = re.sub(r"<!--.*?-->", "", source_text, flags=re.S)
    check_inline_balance(source_text)
    protected, DISPLAYS = protect_display_math(source_text)
    blocks = merge_ordered_lists(parse_blocks(protected.split("\n")))
    if not blocks or blocks[0][0] != "heading" or blocks[0][1] != 1:
        fail("expected the Markdown source to start with a level-1 title")
    title = blocks[0][2]
    if title != "机器人定位老不好？快试试这个":
        fail(f"unexpected source title: {title!r}")
    if sum(1 for b in blocks if b[0] == "heading" and b[1] == 1) != 1:
        fail("expected exactly one level-1 heading")
    blocks = blocks[1:]
    renderer = Renderer()
    body = renderer.render_blocks(blocks)
    if sorted(renderer.dmath_used) != list(range(len(DISPLAYS))):
        fail("some display math placeholders were not rendered exactly once")
    if "**" in body or "@@DMATH" in body:
        fail("unconverted Markdown marker or math placeholder remains in body")
    digest = hashlib.sha256(raw_source).hexdigest()
    template = TEMPLATE_FILE.read_text(encoding="utf-8")
    out = template.replace("@@SOURCE_SHA@@", digest).replace("@@BODY@@", body)
    return out


def compile_pdf() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    engine = shutil.which("xelatex")
    if not engine:
        fail("xelatex was not found on PATH (install a TeX distribution with XeLaTeX)")
    # Run XeLaTeX directly: MiKTeX's latexmk wrapper needs Perl, which is not
    # guaranteed to be installed.  Three passes stabilise TOC, bookmarks and
    # the page-positioned cover art.
    for _ in range(3):
        subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error",
                        "-file-line-error", "-output-directory=" + str(BUILD), TEX.name],
                       cwd=str(HERE), check=True)
    produced = BUILD / "7_articlev5.pdf"
    if not produced.is_file():
        fail("compilation finished without producing build_tex/7_articlev5.pdf")
    shutil.copyfile(produced, PDF)
    print(f"PDF written: {PDF} ({PDF.stat().st_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also compile the generated TeX with XeLaTeX")
    args = parser.parse_args()
    output = build_tex()
    TEX.write_text(output, encoding="utf-8", newline="\n")
    print(f"TeX written: {TEX} ({len(output):,} chars)")
    if args.pdf:
        compile_pdf()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


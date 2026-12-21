"""Markdown -> inline-styled HTML sections for the Xiumi editor model.

The converter deliberately emits a small, predictable subset of HTML: every
logical block becomes exactly one top-level <section>; inner markup is limited
to p/span/strong/em/a/br/img.  The pinned reference adapter accepts this shape
without flattening or turning nested section/div elements into paragraphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import re
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

import theme


class MarkdownRenderError(ValueError):
    """The Markdown cannot be represented safely in the first-version layout."""


@dataclass(frozen=True)
class RenderedArticle:
    html: str
    title: str
    title_source: str
    block_count: int
    block_kinds: tuple[str, ...]
    image_urls: tuple[str, ...]
    plain_text: str
    warnings: tuple[str, ...]


@dataclass
class _Item:
    kind: str
    inner_html: str
    plain: str = ""


def _line_hint(token) -> str:
    line = (token.map or [None])[0]
    if line is None:
        return ""
    return "（第 %d 行）" % (line + 1)


def _iter_tokens(tokens):
    for token in tokens:
        yield token
        for child in token.children or []:
            yield child


def _check_supported(tokens) -> None:
    for token in _iter_tokens(tokens):
        if token.type in {"html_block", "html_inline"}:
            raise MarkdownRenderError(
                "第一版不支持原始 HTML" + _line_hint(token) + "；请删掉标签或改用 Markdown 语法。"
            )
        if token.type.startswith("table_"):
            raise MarkdownRenderError(
                "第一版不支持 GFM 表格" + _line_hint(token) + "；请在导入前拆成段落或删除表格。"
            )


def _safe_href(value: str) -> str:
    value = (value or "").strip()
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise MarkdownRenderError("链接不是合法 URL：%s" % value) from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "mailto"}:
        raise MarkdownRenderError("第一版链接只允许 http、https 或 mailto：" + value)
    if scheme in {"http", "https"} and not parsed.netloc:
        raise MarkdownRenderError("链接缺少主机名：" + value)
    return value


def _safe_image_src(value: str) -> str:
    value = (value or "").strip()
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise MarkdownRenderError("图片不是合法 URL：%s" % value) from exc
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise MarkdownRenderError(
            "第一版图片只接受 https URL；本地图、data: 和 http 图不会自动上传：" + value
        )
    return value


def _plain_inline(children) -> str:
    out: list[str] = []
    for child in children or []:
        if child.type in {"text", "text_special", "code_inline"}:
            out.append(child.content)
        elif child.type == "softbreak":
            out.append(" ")
        elif child.type == "hardbreak":
            out.append("\n")
        elif child.type == "image":
            out.append(_plain_inline(child.children or []) or child.content)
    return "".join(out)


class _BlockRenderer:
    def __init__(self) -> None:
        self.image_urls: list[str] = []

    def inline(self, token) -> tuple[str, str]:
        children = token.children or []
        out: list[str] = []
        plain: list[str] = []
        for child in children:
            kind = child.type
            if kind in {"text", "text_special"}:
                out.append(escape(child.content, quote=False))
                plain.append(child.content)
            elif kind == "softbreak":
                out.append(" ")
                plain.append(" ")
            elif kind == "hardbreak":
                out.append("<br>")
                plain.append("\n")
            elif kind == "strong_open":
                out.append("<strong>")
            elif kind == "strong_close":
                out.append("</strong>")
            elif kind == "em_open":
                out.append("<em>")
            elif kind == "em_close":
                out.append("</em>")
            elif kind == "link_open":
                href = _safe_href((child.attrs or {}).get("href", ""))
                out.append('<a href="%s" style="%s">' % (escape(href, quote=True), theme.LINK_STYLE))
            elif kind == "link_close":
                out.append("</a>")
            elif kind == "image":
                out.append(self.image(child))
                alt = _plain_inline(child.children or []) or child.content
                plain.append(alt)
            elif kind == "code_inline":
                out.append('<span style="%s">%s</span>' % (theme.INLINE_CODE_STYLE, escape(child.content, quote=False)))
                plain.append(child.content)
            else:
                raise MarkdownRenderError("不支持的 Markdown 行内语法：" + kind)
        return "".join(out), "".join(plain)

    def image(self, token) -> str:
        attrs = token.attrs or {}
        src = _safe_image_src(attrs.get("src", ""))
        self.image_urls.append(src)
        alt = _plain_inline(token.children or []) or token.content or attrs.get("alt", "")
        bits = [
            '<img src="%s"' % escape(src, quote=True),
            ' alt="%s"' % escape(alt, quote=True),
        ]
        title = attrs.get("title")
        if title:
            bits.append(' title="%s"' % escape(str(title), quote=True))
        bits.append(' style="%s">' % theme.IMAGE_STYLE)
        return "".join(bits)

    def render(self, tokens, start: int = 0, end: int | None = None, *, in_quote: bool = False, list_depth: int | None = None) -> list[_Item]:
        if end is None:
            end = len(tokens)
        items: list[_Item] = []
        i = start
        while i < end:
            token = tokens[i]
            kind = token.type
            if kind == "paragraph_open":
                inline = tokens[i + 1]
                close = tokens[i + 2]
                if inline.type != "inline" or close.type != "paragraph_close":
                    raise MarkdownRenderError("段落 token 结构异常" + _line_hint(token))
                fragment, plain = self.inline(inline)
                if list_depth is not None:
                    style = theme.list_item_text(list_depth)
                else:
                    style = theme.QUOTE_TEXT if in_quote else theme.PARAGRAPH_TEXT
                items.append(_Item("paragraph", '<p style="%s">%s</p>' % (style, fragment), plain))
                i += 3
            elif kind == "heading_open":
                inline = tokens[i + 1]
                close = tokens[i + 2]
                if inline.type != "inline" or close.type != "heading_close":
                    raise MarkdownRenderError("标题 token 结构异常" + _line_hint(token))
                level = int(token.tag[1])
                fragment, plain = self.inline(inline)
                text_style = theme.HEADING_STYLES.get(level, theme.HEADING_STYLES[4])[1]
                items.append(_Item("h%d" % level, '<p style="%s">%s</p>' % (text_style, fragment), plain))
                i += 3
            elif kind == "blockquote_open":
                close_at = self._matching_close(tokens, i)
                children = self.render(tokens, i + 1, close_at, in_quote=True)
                inner = "".join(child.inner_html for child in children)
                inner_plain = "".join(child.plain for child in children)
                if inner:
                    items.append(_Item("quote", inner, inner_plain))
                i = close_at + 1
            elif kind in {"bullet_list_open", "ordered_list_open"}:
                close_at = self._matching_close(tokens, i)
                list_depth_here = 0 if list_depth is None else list_depth + 1
                html, plain, next_i = self._render_list(tokens, i, close_at, depth=list_depth_here, in_quote=in_quote)
                if html:
                    items.append(_Item("list", html, plain))
                i = next_i
            elif kind in {"fence", "code_block"}:
                content = token.content[:-1] if token.content.endswith("\n") else token.content
                fragment = escape(content, quote=False).replace("\n", "<br>")
                items.append(_Item("code", '<p style="%s">%s</p>' % (theme.CODE_TEXT, fragment), content))
                i += 1
            elif kind == "hr":
                items.append(_Item("hr", '<p style="%s">· · ·</p>' % theme.RULE_TEXT, "· · ·"))
                i += 1
            else:
                raise MarkdownRenderError("不支持的 Markdown 块：" + kind + _line_hint(token))
        return items

    def _matching_close(self, tokens, start: int) -> int:
        open_type = tokens[start].type
        if not open_type.endswith("_open"):
            raise MarkdownRenderError("内部错误：缺少可匹配的起始 token " + open_type)
        close_type = open_type[:-5] + "_close"
        depth = 0
        for j in range(start, len(tokens)):
            if tokens[j].type == open_type:
                depth += 1
            elif tokens[j].type == close_type:
                depth -= 1
                if depth == 0:
                    return j
        raise MarkdownRenderError("Markdown 块未闭合：" + open_type)

    def _render_list(self, tokens, start: int, close_at: int, *, depth: int, in_quote: bool):
        opening = tokens[start]
        ordered = opening.type == "ordered_list_open"
        marker = "•" if depth == 0 else ("◦" if depth == 1 else "–")
        next_number = 1
        if ordered:
            try:
                next_number = int((opening.attrs or {}).get("start", 1))
            except (TypeError, ValueError):
                next_number = 1
        i = start + 1
        html_parts: list[str] = []
        plain_parts: list[str] = []
        while i < close_at:
            item = tokens[i]
            if item.type != "list_item_open":
                raise MarkdownRenderError("列表项 token 结构异常" + _line_hint(item))
            item_close = self._matching_close(tokens, i)
            blocks = self.render(tokens, i + 1, item_close, in_quote=in_quote, list_depth=depth)
            this_marker = ("%d." % next_number) if ordered else marker
            if blocks:
                self._prefix_marker(blocks[0], this_marker, depth)
                html_parts.append("".join(block.inner_html for block in blocks))
                plain_parts.append("".join(block.plain for block in blocks))
            else:
                html_parts.append('<p style="%s">%s</p>' % (theme.list_item_text(depth), escape(this_marker)))
                plain_parts.append(this_marker)
            if ordered:
                next_number += 1
            i = item_close + 1
        return "".join(html_parts), "".join(plain_parts), close_at + 1

    def _prefix_marker(self, block: _Item, marker: str, depth: int) -> None:
        # Markdown list blocks normally start with a paragraph.  Keep the
        # paragraph style but insert the visible marker after its opening tag.
        if block.kind == "paragraph" and block.inner_html.startswith("<p "):
            gt = block.inner_html.find(">")
            if gt >= 0:
                block.inner_html = block.inner_html[:gt + 1] + escape(marker) + " " + block.inner_html[gt + 1:]
                block.plain = marker + " " + block.plain
                return
        block.inner_html = ('<p style="%s">%s</p>' % (theme.list_item_text(depth), escape(marker))) + block.inner_html
        block.plain = marker + " " + block.plain


SECTION_STYLES = {
    "paragraph": theme.PARAGRAPH_SECTION,
    "quote": theme.QUOTE_SECTION,
    "list": theme.LIST_SECTION,
    "code": theme.CODE_SECTION,
    "hr": theme.RULE_SECTION,
}


def _section_style(kind: str) -> str:
    if kind.startswith("h") and kind[1:].isdigit():
        return theme.HEADING_STYLES.get(int(kind[1:]), theme.HEADING_STYLES[4])[0]
    try:
        return SECTION_STYLES[kind]
    except KeyError as exc:
        raise MarkdownRenderError("未知块类型：" + kind) from exc


def render_markdown(source: str, *, title: str | None = None) -> RenderedArticle:
    """Render CommonMark to a complete preview document plus metadata."""
    source = source.lstrip("\ufeff")
    if not source.strip():
        raise MarkdownRenderError("Markdown 是空文档。")

    md = MarkdownIt("commonmark", {"html": True, "linkify": False, "breaks": False, "typographer": False})
    md.enable("table")  # recognized only so it can be rejected explicitly
    tokens = md.parse(source)
    _check_supported(tokens)

    renderer = _BlockRenderer()
    items = renderer.render(tokens)
    if not items:
        raise MarkdownRenderError("Markdown 没有可渲染的正文。")

    title_index = next((idx for idx, item in enumerate(items) if item.kind == "h1"), None)
    h1_title = ""
    if title_index is not None:
        h1_title = re.sub(r"\s+", " ", items[title_index].plain).strip()
        items.pop(title_index)
    if not items:
        raise MarkdownRenderError("文档只有作为标题的一级标题，没有可分块的正文。")

    supplied = (title or "").strip()
    final_title = supplied or h1_title
    title_source = "override" if supplied else ("h1" if h1_title else "none")
    warnings: list[str] = []
    if not final_title:
        warnings.append("缺少标题：请提供一个一级标题或使用 --title。")

    sections: list[str] = []
    for item in items:
        if "<section" in item.inner_html or "<div" in item.inner_html:
            raise MarkdownRenderError("内部错误：生成的 section 内部含有嵌套布局标签。")
        style = _section_style(item.kind)
        if any(ch in style for ch in "\"'&"):
            raise MarkdownRenderError("内部错误：section 样式含参考解析器无法接受的引号或 & 字符。")
        sections.append('<section style="%s">%s</section>' % (style, item.inner_html))

    doc_title = escape(final_title or "秀米图文", quote=False)
    body_style = "margin:0;padding:0;background-color:#e9eeed;"
    main_style = (
        "box-sizing:border-box;max-width:480px;margin:0 auto;padding:24px 20px 32px;"
        "background-color:#ffffff;"
    )
    document = "\n".join([
        "<!doctype html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>%s</title>" % doc_title,
        "</head>",
        '<body style="%s">' % body_style,
        '<main class="page" style="%s">' % main_style,
        "\n".join(sections),
        "</main>",
        "</body>",
        "</html>",
        "",
    ])

    plain_text = "\n".join(item.plain for item in items)
    return RenderedArticle(
        html=document,
        title=final_title,
        title_source=title_source,
        block_count=len(items),
        block_kinds=tuple(item.kind for item in items),
        image_urls=tuple(renderer.image_urls),
        plain_text=plain_text,
        warnings=tuple(warnings),
    )

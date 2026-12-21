from __future__ import annotations

import html
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from md_render import MarkdownRenderError, render_markdown  # noqa: E402
import theme  # noqa: E402


FENCE = chr(96) * 3
COMPLEX = "\n".join([
    "# 演示文章",
    "",
    "## 第一节",
    "",
    "甲 **粗体**、*斜体*、`code`、[官方](https://example.com/a?x=1&y=2)。",
    "",
    "> 引用第一段。",
    ">",
    "> - 引用项目",
    "",
    "- 外层",
    "  - 内层",
    "- 第二项",
    "",
    "3. 第三",
    "4. 第四",
    "",
    FENCE,
    "<script>alert(1)</script>",
    FENCE,
    "",
    "![图片 *说明*](https://example.com/img.png)",
    "",
    "---",
    "",
    "尾段。",
    "",
])


def main_inner(document: str) -> str:
    match = re.search(r"<main\b[^>]*>(.*?)</main>", document, flags=re.S)
    if not match:
        raise AssertionError("generated document has no main.page")
    return match.group(1)


def visible_text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def squash(value: str) -> str:
    return re.sub(r"\s+", "", value)


class RenderCommonMarkTests(unittest.TestCase):
    def test_complex_document_maps_to_top_level_sections(self):
        article = render_markdown(COMPLEX)
        body = main_inner(article.html)
        self.assertEqual(article.title, "演示文章")
        self.assertEqual(article.title_source, "h1")
        self.assertEqual(article.block_count, 9)
        self.assertEqual(
            article.block_kinds,
            ("h2", "paragraph", "quote", "list", "list", "code", "paragraph", "hr", "paragraph"),
        )
        self.assertEqual(body.count("<section "), article.block_count)
        self.assertNotIn("演示文章", body)
        self.assertIn("第一节", body)
        self.assertIn("<strong>粗体</strong>", body)
        self.assertIn("<em>斜体</em>", body)
        self.assertIn("href=\"https://example.com/a?x=1&amp;y=2\"", body)
        self.assertIn("https://example.com/img.png", body)
        self.assertEqual(article.image_urls, ("https://example.com/img.png",))

    def test_flattens_quote_and_list_to_known_inline_markup(self):
        article = render_markdown(COMPLEX)
        body = main_inner(article.html)
        for tag in ("<blockquote", "<ul", "<ol", "<li", "<table", "<div", "<style", "<script"):
            self.assertNotIn(tag, body.lower())
        self.assertIn("◦ 内层", body)
        self.assertIn("• 外层", body)
        self.assertIn("3. 第三", body)
        self.assertIn("4. 第四", body)
        self.assertIn("• 引用项目", body)
        self.assertIn("padding-left:2.8em", body)

    def test_code_is_escaped_and_keeps_line_breaks(self):
        article = render_markdown(COMPLEX)
        body = main_inner(article.html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", body)
        self.assertNotIn("<script>alert", body)

    def test_title_override_and_missing_title_warning(self):
        article = render_markdown("# 原标题\n\n正文。", title="指定标题")
        self.assertEqual(article.title, "指定标题")
        self.assertEqual(article.title_source, "override")
        self.assertNotIn("原标题", main_inner(article.html))
        untitled = render_markdown("没有标题的正文。")
        self.assertEqual(untitled.title, "")
        self.assertEqual(untitled.title_source, "none")
        self.assertEqual(len(untitled.warnings), 1)

    def test_only_title_or_empty_is_rejected(self):
        with self.assertRaises(MarkdownRenderError):
            render_markdown("# 只有标题")
        with self.assertRaises(MarkdownRenderError):
            render_markdown("   \n\n  ")

    def test_section_styles_are_parser_safe(self):
        article = render_markdown(COMPLEX)
        body = main_inner(article.html)
        starts = re.findall(r'<section\s+style="([^"]*)"', body)
        self.assertEqual(len(starts), article.block_count)
        for style in starts:
            self.assertNotIn("'", style)
            self.assertNotIn("&", style)
        self.assertIn(theme.PARAGRAPH_SECTION, starts)

    def test_lists_support_start_number_and_explicit_breaks(self):
        article = render_markdown("3. 第三\n4. 第四\n\n第一行\n第二行\n\n第三行  \n第四行\n")
        body = main_inner(article.html)
        self.assertIn("3. 第三", body)
        self.assertIn("4. 第四", body)
        self.assertIn("第一行 第二行", visible_text(body))
        self.assertIn("第三行<br>第四行", body)

    def test_text_entities_and_plain_text(self):
        article = render_markdown("A &amp; B &lt;b&gt; C\n")
        body = main_inner(article.html)
        self.assertIn("A &amp; B &lt;b&gt; C", body)
        self.assertIn("A & B <b> C", visible_text(body))
        pieces = squash(render_markdown(COMPLEX).plain_text)
        for expected in ("粗体", "斜体", "引用第一段", "外层", "内层", "尾段"):
            self.assertIn(expected, pieces)

    def test_nested_quote_collapses_without_nested_layout_tags(self):
        article = render_markdown("> 外层\n>\n> > 内层\n>\n> - 项目\n")
        body = main_inner(article.html)
        self.assertEqual(article.block_count, 1)
        self.assertEqual(article.block_kinds, ("quote",))
        self.assertNotIn("<blockquote", body)
        self.assertEqual(body.count("<section "), 1)
        self.assertIn("外层", visible_text(body))
        self.assertIn("内层", visible_text(body))
        self.assertIn("项目", visible_text(body))


class RenderRejectionTests(unittest.TestCase):
    def test_raw_html_is_rejected(self):
        for source in ("<div>块</div>\n", "正文 <span>x</span>\n", "<!-- comment -->\n正文\n"):
            with self.subTest(source=source):
                with self.assertRaises(MarkdownRenderError):
                    render_markdown(source)

    def test_gfm_table_is_rejected(self):
        table = "| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        with self.assertRaises(MarkdownRenderError) as caught:
            render_markdown(table)
        self.assertIn("表格", str(caught.exception))

    def test_images_must_be_https(self):
        valid = render_markdown("![图 *说明*](https://example.com/p.png)\n")
        self.assertEqual(valid.image_urls, ("https://example.com/p.png",))
        self.assertIn('alt="图 说明"', valid.html)
        for src in ("http://example.com/p.png", "data:image/png;base64,AA==", "img/p.png"):
            with self.subTest(src=src):
                with self.assertRaises(MarkdownRenderError):
                    render_markdown("![图](%s)\n" % src)

    def test_links_are_limited_to_safe_schemes(self):
        self.assertIn('href="mailto:a@example.com"', render_markdown("[写信](mailto:a@example.com)\n").html)
        for src in ("docs/local.md", "ftp://example.com/x", "/rooted"):
            with self.subTest(src=src):
                with self.assertRaises(MarkdownRenderError):
                    render_markdown("[链接](%s)\n" % src)
        # markdown-it refuses unsafe protocols before they become links.
        unsafe = render_markdown("[点我](javascript:alert(1))\n")
        self.assertNotIn('href="javascript', unsafe.html)


if __name__ == "__main__":
    unittest.main()

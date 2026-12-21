"""The single built-in visual theme for Markdown -> Xiumi HTML.

All values are inline CSS declarations.  Top-level section styles deliberately
avoid quotes and ampersands: the pinned reference HTML preflight rejects those
in section[style] values.
"""

from __future__ import annotations

# Unquoted family names keep the generated attributes simple and predictable.
FONT_STACK = "-apple-system,BlinkMacSystemFont,Segoe UI,PingFang SC,Microsoft YaHei,sans-serif"
MONO_FONT = "Consolas,Menlo,Monaco,monospace"

PARAGRAPH_SECTION = "margin:0 0 18px;padding:0;"
PARAGRAPH_TEXT = (
    "margin:0;color:#2e3533;font-size:16px;line-height:1.85;letter-spacing:0.02em;"
    "text-align:justify;word-break:break-word;font-family:" + FONT_STACK + ";"
)

# A small type scale.  The first H1 is removed as the draft title; any later
# H1 is rendered with the same visual treatment as H2.
HEADING_STYLES = {
    1: (
        "margin:32px 0 14px;padding:0 0 0 12px;border-left:4px solid #0f766e;",
        "margin:0;color:#153f39;font-size:22px;font-weight:700;line-height:1.45;"
        "letter-spacing:0.02em;font-family:" + FONT_STACK + ";",
    ),
    2: (
        "margin:32px 0 14px;padding:0 0 0 12px;border-left:4px solid #0f766e;",
        "margin:0;color:#153f39;font-size:22px;font-weight:700;line-height:1.45;"
        "letter-spacing:0.02em;font-family:" + FONT_STACK + ";",
    ),
    3: (
        "margin:26px 0 12px;padding:0 0 0 10px;border-left:3px solid #89bcb2;",
        "margin:0;color:#1b4a42;font-size:18px;font-weight:700;line-height:1.5;"
        "letter-spacing:0.02em;font-family:" + FONT_STACK + ";",
    ),
    4: (
        "margin:22px 0 10px;padding:0;",
        "margin:0;color:#24554c;font-size:17px;font-weight:700;line-height:1.55;"
        "font-family:" + FONT_STACK + ";",
    ),
    5: (
        "margin:20px 0 8px;padding:0;",
        "margin:0;color:#0f766e;font-size:16px;font-weight:700;line-height:1.55;"
        "font-family:" + FONT_STACK + ";",
    ),
    6: (
        "margin:20px 0 8px;padding:0;",
        "margin:0;color:#356b62;font-size:16px;font-weight:700;line-height:1.55;"
        "font-family:" + FONT_STACK + ";",
    ),
}

QUOTE_SECTION = (
    "margin:18px 0 20px;padding:12px 16px;background-color:#f0f8f6;"
    "border-left:4px solid #0f766e;border-radius:0 6px 6px 0;"
)
QUOTE_TEXT = (
    "margin:0 0 8px;color:#3a504c;font-size:15px;line-height:1.8;"
    "letter-spacing:0.01em;text-align:justify;word-break:break-word;"
    "font-family:" + FONT_STACK + ";"
)

LIST_SECTION = "margin:0 0 18px;padding:0;"


def list_item_text(depth: int) -> str:
    """Return a hanging-indent paragraph style for a list item at this depth."""
    indent = 1.4 + max(0, depth) * 1.4
    return (
        "margin:0 0 8px;padding-left:%.1fem;text-indent:-1.4em;" % indent
        + "color:#2e3533;font-size:16px;line-height:1.8;letter-spacing:0.01em;"
        + "text-align:left;word-break:break-word;font-family:" + FONT_STACK + ";"
    )


CODE_SECTION = "margin:0 0 18px;padding:12px 14px;background-color:#f3f5f5;border-radius:6px;"
CODE_TEXT = (
    "margin:0;color:#33413e;font-size:13px;line-height:1.65;"
    "font-family:" + MONO_FONT + ";white-space:pre-wrap;word-break:break-word;text-align:left;"
)

RULE_SECTION = "margin:28px 0;padding:0;"
RULE_TEXT = "margin:0;text-align:center;color:#95b5ad;font-size:14px;line-height:1;letter-spacing:8px;"

IMAGE_STYLE = (
    "display:block;width:100%;max-width:100%;height:auto;margin:0 auto;"
    "border-radius:6px;"
)
LINK_STYLE = "color:#0f766e;text-decoration:underline;word-break:break-all;"
INLINE_CODE_STYLE = (
    "font-family:" + MONO_FONT + ";font-size:14px;background-color:#eef5f3;"
    "color:#0f5f56;padding:1px 4px;border-radius:3px;"
)

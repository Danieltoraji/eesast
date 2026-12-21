from __future__ import annotations

import html
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from md_render import render_markdown  # noqa: E402

UPSTREAM = ROOT / "upstream" / "html-to-xiumi"
UPSTREAM_CLI = UPSTREAM / "scripts" / "codex_xiumi.py"
TEMP_ROOT = ROOT / ".state" / "tmp"

DOC = "\n".join([
    "# 契约测试标题",
    "",
    "## 章节",
    "",
    "正文 **强调**、[链接](https://example.com/) 和 `行内`。",
    "",
    "> 引用",
    "",
    "- 一项",
    "  - 二项",
    "- 三项",
    "",
    "![图](https://example.com/a.png)",
    "",
    "尾段。",
    "",
])


def _squash(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _block_text(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value))


class UpstreamContractTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="contract-", dir=str(TEMP_ROOT))
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_generated_html_passes_reference_prepare(self):
        article = render_markdown(DOC)
        html_path = self.tmp / "article.xiumi.html"
        html_path.write_text(article.html, encoding="utf-8")
        report_path = self.tmp / "prepare.json"
        env = {**os.environ,
               "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
               "TEMP": str(TEMP_ROOT), "TMP": str(TEMP_ROOT),
               "SE_CACHE_PATH": str(ROOT / ".state" / "selenium-cache")}
        completed = subprocess.run(
            [sys.executable, str(UPSTREAM_CLI), "prepare", str(html_path), "--report", str(report_path)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "prepared", report.get("error"))
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["local_images"], {})
        self.assertEqual(len(report["blocks"]), article.block_count)
        self.assertEqual(article.block_count, 6)
        texts = _squash(html.unescape(re.sub(r"<[^>]+>", "", "".join(block["text"] for block in report["blocks"]))))
        for phrase in ("章节", "正文强调、链接和行内", "引用", "一项", "二项", "三项", "尾段"):
            self.assertIn(phrase, texts)
        self.assertEqual(sum("https://example.com/a.png" in block["text"] for block in report["blocks"]), 1)


if __name__ == "__main__":
    unittest.main()

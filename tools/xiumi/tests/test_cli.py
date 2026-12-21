from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "xiumi.py"
TEMP_ROOT = ROOT / ".state" / "tmp"


class CliRenderTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="cli-", dir=str(TEMP_ROOT))
        self.tmp = Path(self._tmp.name)
        self.md = self.tmp / "sample.md"
        self.md.write_text("# 原始标题\n\n## 第一节\n\n正文 **加粗**。\n\n![图](https://example.com/a.png)\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, *arguments):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["TEMP"] = str(TEMP_ROOT)
        env["TMP"] = str(TEMP_ROOT)
        env["SE_CACHE_PATH"] = str(ROOT / ".state" / "selenium-cache")
        return subprocess.run(
            [sys.executable, str(CLI), *arguments], cwd=str(ROOT), env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    def test_render_writes_html_and_manifest_under_tools(self):
        out = self.tmp / "out"
        done = self._run("render", str(self.md), "--out", str(out), "--title", "命令行标题", "--author", "作者")
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout)
        self.assertEqual(summary["status"], "rendered")
        self.assertEqual(summary["title"], "命令行标题")
        self.assertEqual(summary["block_count"], 3)
        html_path = out / "article.xiumi.html"
        manifest_path = out / "manifest.json"
        self.assertTrue(html_path.is_file())
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "xiumi-markdown/v1")
        self.assertEqual(manifest["title"], "命令行标题")
        self.assertEqual(manifest["title_source"], "override")
        self.assertEqual(manifest["author"], "作者")
        self.assertEqual(manifest["source"]["sha256"], hashlib.sha256(self.md.read_bytes()).hexdigest())
        self.assertEqual(manifest["block_kinds"], ["h2", "paragraph", "paragraph"])
        self.assertNotIn("原始标题", html_path.read_text(encoding="utf-8").split("<main", 1)[1])

    def test_out_outside_tool_root_is_rejected_without_writing(self):
        outside = ROOT.parent / ("xiumi-outside-probe-%d" % os.getpid())
        self.assertFalse(outside.exists())
        done = self._run("render", str(self.md), "--out", str(outside))
        try:
            self.assertEqual(done.returncode, 2)
            self.assertIn("必须位于", done.stderr)
            self.assertFalse(outside.exists())
        finally:
            if outside.exists():
                shutil.rmtree(outside)

    def test_nonempty_out_is_refused(self):
        out = self.tmp / "occupied"
        out.mkdir()
        (out / "keep.txt").write_text("keep", encoding="utf-8")
        done = self._run("render", str(self.md), "--out", str(out))
        self.assertEqual(done.returncode, 2)
        self.assertIn("非空", done.stderr)
        self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()

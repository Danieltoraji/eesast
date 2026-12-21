#!/usr/bin/env python3
"""Small CLI around the pinned html-to-xiumi adapter.

Commands:
  render  Markdown -> an inline-styled preview/import HTML (offline)
  doctor  About:blank browser/driver check (never touches Xiumi)
  publish Render, preflight, create ONE new draft, reopen and verify
  verify  Read-only verification of an already saved draft URL

Everything this tool writes stays under the xiumi/ directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from md_render import MarkdownRenderError, RenderedArticle, render_markdown


VERSION = "0.1.0"
TOOL_ROOT = Path(__file__).resolve().parent
UPSTREAM_DIR = TOOL_ROOT / "upstream" / "html-to-xiumi"
UPSTREAM_CLI = UPSTREAM_DIR / "scripts" / "codex_xiumi.py"
RUNS_DIR = TOOL_ROOT / "runs"
STATE_DIR = TOOL_ROOT / ".state"
TEMP_DIR = STATE_DIR / "tmp"
DEFAULT_PROFILE = STATE_DIR / "profile"
DEFAULT_DOCTOR_PROFILE = STATE_DIR / "doctor-profile"
DRAFT_URL_RE = re.compile(r"^https://xiumi\.us/studio/v5.*#/paper/for/\d+/")


class CliError(RuntimeError):
    """A user-facing error that should not require a Python traceback."""


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _within_tool(path: Path, what: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(TOOL_ROOT)
    except ValueError as exc:
        raise CliError("%s 必须位于 %s 内：%s" % (what, TOOL_ROOT, resolved)) from exc
    return resolved


def _tool_path(value: str, what: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = TOOL_ROOT / candidate
    return _within_tool(candidate, what)


def _slug(value: str) -> str:
    clean = re.sub(r"[^\w-]+", "-", value, flags=re.UNICODE).strip("-")
    return (clean[:24] or "article")


def _new_run_dir(slug: str) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = RUNS_DIR / ("%s-%s" % (stamp, _slug(slug)))
    candidate = base
    n = 2
    while candidate.exists():
        candidate = Path("%s-%d" % (base, n))
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _out_dir(value: str | None, slug: str) -> Path:
    if not value:
        return _new_run_dir(slug)
    directory = _tool_path(value, "--out")
    if directory.exists() and any(directory.iterdir()):
        raise CliError("--out 目录非空；请换一个新目录，避免覆盖已有产物：%s" % directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _atomic_write_text(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def _write_json(path: Path, value: object) -> None:
    _atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CliError("未找到参考实现生成的报告：%s" % path) from exc
    except (OSError, ValueError) as exc:
        raise CliError("无法读取报告 %s：%s" % (path, exc)) from exc


def _child_env() -> dict[str, str]:
    """Keep driver cache and temporary files inside this tool directory."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["SE_CACHE_PATH"] = str(STATE_DIR / "selenium-cache")
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    env["TMPDIR"] = str(TEMP_DIR)
    return env


def _run_upstream(arguments: list[str]) -> int:
    if not UPSTREAM_CLI.is_file():
        raise CliError("找不到参考实现入口：%s" % UPSTREAM_CLI)
    completed = subprocess.run(
        [sys.executable, str(UPSTREAM_CLI), *arguments],
        cwd=str(TOOL_ROOT),
        env=_child_env(),
    )
    return completed.returncode


def _source_and_render(markdown: Path, title: str | None):
    if not markdown.is_file():
        raise CliError("Markdown 文件不存在：%s" % markdown)
    raw = markdown.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CliError("Markdown 不是有效的 UTF-8：%s" % markdown) from exc
    rendered = render_markdown(text, title=title)
    return raw, rendered


def _manifest(markdown: Path, raw: bytes, rendered: RenderedArticle, author: str) -> dict:
    return {
        "schema": "xiumi-markdown/v1",
        "tool_version": VERSION,
        "created_at": _now_utc(),
        "source": {
            "path": str(markdown.resolve()),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        },
        "title": rendered.title,
        "title_source": rendered.title_source,
        "author": author,
        "block_count": rendered.block_count,
        "block_kinds": list(rendered.block_kinds),
        "image_urls": list(rendered.image_urls),
        "warnings": list(rendered.warnings),
        "last_status": "rendered",
        "last_report": None,
        "draft_url": "",
        "artifacts": {"html": "article.xiumi.html", "manifest": "manifest.json"},
    }


def _record_manifest(run_dir: Path, report_path: Path, report: dict) -> None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    manifest = _read_json(manifest_path)
    manifest["last_status"] = report.get("status", "unknown")
    manifest["last_report"] = report_path.name
    if report.get("draft_url"):
        manifest["draft_url"] = report["draft_url"]
    _write_json(manifest_path, manifest)


def _summary(report: dict) -> dict:
    keys = ("status", "stage", "draft_url", "error", "scope", "verification", "before_save")
    return {key: report[key] for key in keys if key in report}


def _print_summary(status: str, path: Path) -> None:
    print(json.dumps({"status": status, "run_dir": str(path)}, ensure_ascii=False, indent=2))


def cmd_render(args) -> int:
    markdown = Path(args.markdown)
    raw, rendered = _source_and_render(markdown, args.title)
    run_dir = _out_dir(args.out, markdown.stem)
    html_path = run_dir / "article.xiumi.html"
    _atomic_write_text(html_path, rendered.html)
    manifest = _manifest(markdown, raw, rendered, args.author)
    _write_json(run_dir / "manifest.json", manifest)
    print(json.dumps({
        "status": "rendered",
        "html": str(html_path),
        "manifest": str(run_dir / "manifest.json"),
        "title": rendered.title,
        "block_count": rendered.block_count,
        "warnings": list(rendered.warnings),
    }, ensure_ascii=False, indent=2))
    return 0


def _profile(args, default: Path) -> Path:
    value = getattr(args, "profile", None)
    chosen = _tool_path(value, "--profile") if value else default
    chosen.mkdir(parents=True, exist_ok=True)
    return chosen


def _upstream_common(args, profile: Path) -> list[str]:
    bits = ["--browser", args.browser, "--profile", str(profile)]
    driver = getattr(args, "driver", None)
    if driver:
        bits.extend(["--driver", str(Path(driver).resolve())])
    return bits


def cmd_doctor(args) -> int:
    run_dir = _new_run_dir("doctor")
    report_path = run_dir / "doctor.json"
    profile = _profile(args, DEFAULT_DOCTOR_PROFILE)
    arguments = ["doctor", "--report", str(report_path), *_upstream_common(args, profile)]
    if not args.headed:
        arguments.append("--headless")
    rc = _run_upstream(arguments)
    if not report_path.is_file():
        raise CliError("浏览器检查未生成报告（退出码 %d）：%s" % (rc, report_path))
    report = _read_json(report_path)
    print(json.dumps(_summary(report), ensure_ascii=False, indent=2))
    print("run_dir: %s" % run_dir)
    return 0 if report.get("status") == "browser_ready" else 1


def cmd_publish(args) -> int:
    markdown = Path(args.markdown)
    raw, rendered = _source_and_render(markdown, args.title)
    if not rendered.title:
        raise CliError("没有标题；请在 Markdown 开头放一个一级标题，或使用 --title。")
    if args.author is None:
        args.author = ""
    run_dir = _out_dir(args.out, markdown.stem)
    html_path = run_dir / "article.xiumi.html"
    _atomic_write_text(html_path, rendered.html)
    _write_json(run_dir / "manifest.json", _manifest(markdown, raw, rendered, args.author.strip()))

    preflight_path = run_dir / "prepare.json"
    print("离线预检（参考实现 prepare）…", flush=True)
    _run_upstream(["prepare", str(html_path), "--report", str(preflight_path)])
    preflight = _read_json(preflight_path)
    if preflight.get("status") != "prepared":
        _record_manifest(run_dir, preflight_path, preflight)
        print(json.dumps(_summary(preflight), ensure_ascii=False, indent=2))
        print("预检未通过；没有打开浏览器，也没有创建草稿。")
        return 1
    if preflight.get("local_images"):
        raise CliError("预检发现本地图片，但第一版只支持 HTTPS 图片。")

    profile = _profile(args, DEFAULT_PROFILE)
    report_path = run_dir / "publish.json"
    arguments = [
        "publish", str(html_path),
        "--title", rendered.title,
        "--author", args.author.strip(),
        "--report", str(report_path),
        "--save-timeout", str(args.save_timeout),
        "--login-timeout", str(args.login_timeout),
        *_upstream_common(args, profile),
    ]
    print("将打开可见的独立浏览器窗口；登录请在窗口中人工完成。", flush=True)
    rc = _run_upstream(arguments)
    if not report_path.is_file():
        print("没有生成 publish 报告（退出码 %d）。检查 run_dir：%s" % (rc, run_dir))
        return 1
    report = _read_json(report_path)
    _record_manifest(run_dir, report_path, report)
    print(json.dumps(_summary(report), ensure_ascii=False, indent=2))
    print("run_dir: %s" % run_dir)
    return 0 if report.get("status") == "verified" else 1


def cmd_verify(args) -> int:
    if not DRAFT_URL_RE.match(args.draft_url):
        raise CliError("draft-url 必须是 https://xiumi.us/studio/v5…/paper/for/<数字>/ 的草稿地址。")
    run_dir = _tool_path(args.run_dir, "run_dir")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise CliError("缺少 manifest.json：%s" % manifest_path)
    manifest = _read_json(manifest_path)
    title = str(manifest.get("title") or "").strip()
    if not title:
        raise CliError("manifest 没有标题，无法重验。")
    html_path = run_dir / "article.xiumi.html"
    if not html_path.is_file():
        raise CliError("缺少已渲染 HTML：%s" % html_path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = run_dir / ("verify-%s.json" % stamp)
    n = 2
    while report_path.exists():
        report_path = run_dir / ("verify-%s-%d.json" % (stamp, n))
        n += 1
    profile = _profile(args, DEFAULT_PROFILE)
    arguments = [
        "verify", str(html_path),
        "--title", title,
        "--draft-url", args.draft_url,
        "--report", str(report_path),
        *_upstream_common(args, profile),
    ]
    print("只读重验同一草稿，不创建新稿：%s" % args.draft_url, flush=True)
    rc = _run_upstream(arguments)
    if not report_path.is_file():
        print("没有生成 verify 报告（退出码 %d）。" % rc)
        return 1
    report = _read_json(report_path)
    _record_manifest(run_dir, report_path, report)
    print(json.dumps(_summary(report), ensure_ascii=False, indent=2))
    print("run_dir: %s" % run_dir)
    return 0 if report.get("status") == "verified" else 1


def _add_browser_args(parser: argparse.ArgumentParser, *, doctor: bool = False) -> None:
    parser.add_argument("--browser", choices=("edge", "chrome"), default="edge", help="浏览器，默认 edge")
    parser.add_argument("--profile", default=None, help="独立浏览器 profile 目录（必须位于 tools/xiumi 内）")
    parser.add_argument("--driver", default=None, help="可选的浏览器驱动路径；默认由 Selenium Manager 解析")
    if doctor:
        parser.add_argument("--headed", action="store_true", help="用可见窗口做 about:blank 检查")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Markdown → 秀米 section HTML 与新建草稿小工具")
    parser.add_argument("--version", action="version", version=VERSION)
    subs = parser.add_subparsers(dest="command", required=True)

    render = subs.add_parser("render", help="只做本地 Markdown → HTML 转换")
    render.add_argument("markdown")
    render.add_argument("--out", default=None, help="输出目录，必须是 tools/xiumi 内的新目录")
    render.add_argument("--title", default=None)
    render.add_argument("--author", default="")
    render.set_defaults(func=cmd_render)

    doctor = subs.add_parser("doctor", help="只用 about:blank 检查浏览器和驱动")
    _add_browser_args(doctor, doctor=True)
    doctor.set_defaults(func=cmd_doctor)

    publish = subs.add_parser("publish", help="渲染、预检、人工登录、新建秀米草稿并重开核验")
    publish.add_argument("markdown")
    publish.add_argument("--title", default=None)
    publish.add_argument("--author", default="")
    publish.add_argument("--out", default=None, help="输出目录，必须是 tools/xiumi 内的新目录")
    publish.add_argument("--login-timeout", type=int, default=300)
    publish.add_argument("--save-timeout", type=int, default=45)
    _add_browser_args(publish)
    publish.set_defaults(func=cmd_publish)

    verify = subs.add_parser("verify", help="只读重验已有草稿 URL，不创建新稿")
    verify.add_argument("run_dir")
    verify.add_argument("--draft-url", required=True)
    _add_browser_args(verify)
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "driver", None):
            args.driver = str(Path(args.driver).resolve())
        return int(args.func(args))
    except (CliError, MarkdownRenderError) as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

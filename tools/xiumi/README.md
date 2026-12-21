# xiumi：Markdown → 秀米排版小工具

这是一个放在 `tools/xiumi/` 下的本地命令行工具。它把 Markdown 排成带内联样式的 HTML，再复用固定版本的
[taizichenyinke/html-to-xiumi](https://github.com/taizichenyinke/html-to-xiumi)（commit `80cea099bf14cbdcf3c6a50f9c5493854a5daf57`）
创建一个 **新的** 秀米图文草稿，保存后用新标签重开并核验。它不是秀米或公众号的官方 API。

## 快速开始

```powershell
cd F:\working\eesast\tools\xiumi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt

# 1) 只渲染，不打开浏览器
.\.venv\Scripts\python.exe xiumi.py render examples\sample.md

# 2) 可选：只用 about:blank 检查 Edge + 驱动
.\.venv\Scripts\python.exe xiumi.py doctor

# 3) 会打开可见浏览器、人工登录、新建一份草稿；先阅读下面“操作”
.\.venv\Scripts\python.exe xiumi.py publish examples\sample.md --author "作者"
```

第一条 H1 会作为默认标题并从正文移除（在样例中是“示例文章”）。没有 H1 时用 `--title`。
`--author` 可省略。`--out` 若指定，必须是本工具目录内的新目录。

每次运行的产物在 `runs/<时间>-<名字>/`：

| 文件 | 含义 |
|---|---|
| `article.xiumi.html` | 移动端预览；`<main class="page">` 的每个顶层 `<section>` 是一个秀米文字组件 |
| `manifest.json` | 源路径和 sha256、标题/作者、块数、块类型、图片、警告、最后状态 |
| `prepare.json` | 参考实现的离线预检报告（发布前） |
| `publish.json` / `publish.png` | 发布报告和重开后的截图 |
| `verify-*.json` | 以后用同一草稿 URL 只读重验的报告 |
| `*.events.jsonl` / `*.webdriver.log` | 诊断日志，含正文/本机路径，勿公开提交 |

`verify` 不创建新稿：

```powershell
.\.venv\Scripts\python.exe xiumi.py verify runs\<运行目录> --draft-url "https://xiumi.us/studio/v5...#/paper/for/<数字>/..."
```

## 操作流程与安全边界

1. `render` 完全离线。它不读取 `<style>`，不接受原始 HTML 或 GFM 表格，图片只接受 HTTPS URL、链接只允许 http/https/mailto。
2. `publish` 先调用参考实现的 `prepare` 做离线检查；不通过就不启动浏览器。
3. 它启动一个独立的 Edge profile（`.state/profile`），不会使用你的日常浏览器 profile。需要登录时请在可见窗口中人工完成。
4. 只接受 `/paper/for/new` 的新稿，写入并只在保存前快照通过后才点一次保存。保存后 URL 变成草稿地址，再在新标签重开，核对标题、组件数、文字、行内/章节样式、图片加载和横向溢出。
5. **只有报告 `status == "verified"` 才算通过。** 其他状态（更常见的是 `error` / `verification_failed`）不会被称为成功。若报告已给出 `draft_url`，用 `verify` 复查同一稿，别重新 `publish` 去制造第二份稿件。
6. 登录超时、保存结果不确定、出现“上次没有保存到服务器，是否恢复”、或页面内部结构变化时：停下并阅读报告/截图，不用样式会被剥掉的普通粘贴路径来代替。

没有自动发布到微信公众号；没有读取或保存账号密码。

## 支持的 Markdown 与默认主题

- CommonMark：标题、段落、粗体、斜体、链接、引用、有序/无序列表（含嵌套）、围栏/缩进代码块、分隔线、图片。第一条 H1 是标题（不进入正文）。
- 不支持：GFM 表格、原始 HTML、front matter、脚注、任务列表、本地/HTTP/data 图片。遇到表格或原始 HTML 会在启动浏览器前报错。
- 每个 Markdown 顶层块映射为一个顶层 `<section>`，内部只生成 `p / span / strong / em / a / br / img`。引用和列表会展平成段落，不生成嵌套 section/div/table。
- 默认主题在 `theme.py`：16px 正文、1.85 行高、青绿色强调、左竖线标题、浅色引用块和代码块、圆角全宽图。无外部字体、无主题系统。
- section 级内联样式刻意不含引号或 `&`，因为参考实现会拒绝这种 section 样式。

## 从参考实现学到的秀米操作要点

- 编辑器位于 `xiumi.us/studio/v5` 的 Angular 页面。正文渲染层是 Angular scope 里的 `_$.pages[0].layers[0].comps.items`（下称 `comps.items`）。
- 直接 DOM/innerHTML 或旧 `_qiBlock` 的内容可能“保存成功但打开是空的”。参考的做法是先用可信的 Ctrl+V 粘贴一个种子块初始化 `comps.items`，再给每个顶层 section 写 `{txt1: {text, style}}`，清 `_qiBlock`、`$apply` 并标记待保存。
- 普通粘贴会剥掉绝大多数行内样式，所以本工具不靠粘贴排版：只借用参考实现做种子初始化，然后直接写模型。
- 保存成功的标志是 URL 离开 `/paper/for/new` 到草稿 URL；必须新标签重开验证。秀米在“编辑后再保存”时会规范化部分 CSS，故初次导入通过不等于编辑后样式完全不变。
- 正文里的 `data:` 图片保存后会被清空；图片需要秀米 CDN 地址。参考仓库也明确标注本地图片上传分支未端到端验收，因此第一版只接 HTTPS 图片。
- 独立的持久化 profile、人工登录、恢复上次未保存内容的弹窗和保存结果不确定，都需要显式处理。这是对站内私有实现的依赖，不是稳定 API；站点升级后可能失效。

`upstream/html-to-xiumi/` 是上述 commit 的原样快照（没有改它的代码）。参考实现文档见它的 `README.md` 与 `docs/codex.md`。

## 验证状态

- 离线：本目录 17 个单元/CLI/上游 prepare 契约测试已通过；固定参考快照自己的 13 个离线测试也通过。
- 浏览器：2026-12-22 的 `doctor` 只访问 about:blank，通过并报告 `browser_ready`；Edge 159.0.4402.72，驱动缓存落在 `.state/selenium-cache/`。
- 线上验收：2026-12-22 用 `examples/sample.md` 创建了一份测试稿，标题为“秀米 Markdown 线上冒烟测试”。`runs/20261222-034103-sample/` 的首次保存重开报告为 `status: verified`，11 项检查全过；随后同一草稿的 `verify` 只读重验也通过。该测试稿有 7 个文字/样式组件、没有图片，也未覆盖真实手机预览或“改字后重存”。草稿地址与全部证据保留在该 run 的 manifest、JSON 报告和截图中。

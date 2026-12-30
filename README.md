# The Book of QKV

An interactive guide to language models, from a first neural network to training and serving a Transformer.

## 阅读和构建

首页 `#/zh/home` 和 `#/en/home` 提供分篇目录、问题索引和按章参考文献。点书名或「全书目录」返回首页。「继续阅读」只在当前浏览器本地保存最近打开的章节编号。

直接打开 `output/The-Book-of-QKV.html` 即可离线阅读。正文、公式、字形、程序、图形和检索数据都在同一份 HTML 中。外部参考资料的原站需要联网。交互图使用本地 JavaScript 计算或读取注明来源的运行记录。完整 Python 程序和测试可下载后在自己的环境执行。

使用 Node.js 24 和 npm，从本目录执行以下命令。

```sh
npm ci
npm run build
npm test
```

线上版需通过 HTTP 提供整个 `dist/` 目录。首页内含前言和第一章，后续章节按需加载，首次全文检索读取全书数据。`npm run dev` 启动本地开发，修改正文、数据、图解或静态脚本后重新运行开发命令或构建。仓库不需要提交 node_modules、dist 和 output。

全书共有 47 章理论和 109 个工程节点。阅读时按 ← / → 翻到上一章或下一章，按 / 或 Ctrl+K 检索，按 Esc 退出。目录按教学顺序编排。示例链接为 `#/zh/T12/fig-nine-4`、`#/en/E14/implementation`。锚点在仓库子路径下仍然有效。每章的配套下载包含代码、测试和适用的署名。浏览器中的实验结果不会修改原始记录。

工程题按目录顺序使用 E01–E109。正文、图解、示例目录和权重使用同一个编号。旧链接和旧权重文件在读取时通过 `data/legacy-ids.json` 转换。出处与历史记录保留原编号。

## 项目结构

| 位置 | 用途 |
| --- | --- |
| `content/en`、`content/zh` | 独立 Markdown 节点。为保留精确公式与折叠交互，正文混排原生 HTML 和 MathML。两种语言使用相同锚点。 |
| `data/catalog.json`、`data/topics.json` | 主目录和 277 个编号追问。卷首语、符号说明及署名另计。 |
| `examples/` | 完整 Python 源文件、测试、运行所需数据和署名。正文通过 data-source 引用，只有这一份可执行源。 |
| `lab/`、`plates/` | 补充实验与 Transformer 样章原始图版，供维护时复核。 |
| `src/components/`、`src/pages/index.astro` | 页头、目录、图标、右侧关系图和 Astro 入口。 |
| `src/figures/` | 首章五个定制交互、Transformer 九幅联动图、54 个专题实验和 174 个参数图。 |
| `src/read.js`、`src/graph.js` | 双语路由、搜索、阅读位置和章节关系图。每次只挂载当前章。 |
| `tools/pack.mjs`、`tools/offline.mjs` | 资源打包、内容完整性检查、离线导出与关系图连通性验证。 |
| `verification/` | 验证记录。manuscript-original.sha256 只适用于原书稿，根目录 SHA256SUMS.txt 对应优化前的原始 v4 压缩包。 |

## 章节之间的关系

关系图只连接完整章节和独立工程题。每页都与其余 155 页比较，默认显示前 5 条。在图下用加减键或输入整数，把 Top-K 调到 1 至 10。达到门槛的条目不足 K 条时，只显示实际匹配的条目。翻页或切换语言时保留 K，刷新后回到 5。跳转到同一页的小节或滚动正文不会换一组推荐。

在「关系图 → 权重」中下载默认 JSON，保留完整结构，改动后导入即可在当前标签页试用。文件只在本地读取，刷新或点「恢复默认」即可撤销。维护者在 `data/Q.json` 和 `data/K.json` 中修改默认值。`npm run matrix` 导出四张方阵供复核，阅读器直接使用 `data/QKV-weights.json`。详见[关系图说明](GRAPH.md)。

构建后可用 `node tools/browser-check.mjs` 生成 `output/check.html`。用浏览器打开这份临时页面即可复测双语章节、图解、代码、链接和本地权重切换、Top-K 上下限和分数明细。部署只需 dist。

复核记录见 [逐章变动与依据](verification/topic-review.json)、[新旧排名对照](verification/ranking-comparison.csv)、[四张矩阵快照](verification/reading-matrix.json)与[浏览器检查](verification/WEB.md)。在网页中请导入 `data/QKV-weights.json`。矩阵快照只供核算。

## Python

原始运行环境见 `examples/environment.txt`。按所选示例安装依赖，CPU 版 PyTorch 使用对应的 wheel 源。以下命令在临时目录执行，不会写回章节源文件。

```sh
python verify.py E14 E82 F02 T12
python verify.py --all
```

完整运行耗时较长。E32 默认排除 8192 长度的大内存用例，单个稠密张量约需 8 GiB，另有计算中间量。仅在内存足够时运行 `python verify.py E32 --include-8192`。按章节下载的压缩包只含该章涉及的运行目录。

## Pages 与贡献

将源码目录的内容放在 GitHub 仓库根目录，选择 Settings → Pages → GitHub Actions。合并至 main 或手动运行工作流后构建并发布，Pull Request 只构建和检查。工作流还会保存单文件下载件。无需配置站点域名、API 密钥或服务器。默认分支若不是 main，请同步修改工作流的分支名。

新增节点请看 [CONTRIBUTING.md](CONTRIBUTING.md)。公开分发前请阅读 [RIGHTS.md](RIGHTS.md)。保留已有署名、许可、改写说明与每页的资料出处。原创建作部分尚未统一指定许可证。

## English

Open `output/The-Book-of-QKV.html` in a JavaScript-enabled browser for the complete bilingual edition. No server or CDN is needed. Only links to external sources require a connection. The figures run locally. Python examples run separately on your machine.

With Node 24, run `npm ci`, `npm run build` and `npm test`. Serve all of `dist/` over HTTP. The web reader loads chapters on demand and fetches the full corpus for search. The standalone file in `output/` embeds all data and fonts. Use ← and → to move between chapters while reading. The reader uses language-aware fragment routes, so deployment under a GitHub Pages project path requires no URL rewrite. Set Pages to GitHub Actions. Pull requests build and validate the book. The main branch deploys to Pages.

Open the map and choose **Weights → Download defaults** to save the Q and K vectors. Edit a copy, then choose **Load JSON**. The data stays in this tab until you reset or reload. The map compares whole chapters and problems. It stays fixed as you scroll. Set Top-K to any integer from 1 to 10. The reader shows up to that many qualifying links, defaults to 5, and retains the setting across pages and languages until reload.

Edit the paired chapters, code and concept weights together. See [contribution guidelines](CONTRIBUTING.md), [graph design](GRAPH.md) and [rights and attribution](RIGHTS.md). Python run logs and historical review records are kept separate from web build checks in `verification/`.


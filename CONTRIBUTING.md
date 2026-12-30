# Contributing to The Book of QKV

## Add a chapter in a pull request

1. Choose a stable ID. Add a row to `data/catalog.json` with the bilingual titles, group names and source IDs. Use an existing chapter of the same kind as the model. IDs persist even when the reading order changes.
2. Create `content/en/ID.md` and `content/zh/ID.md`. Start with a single Markdown heading. Use Markdown for ordinary paragraphs and native HTML blocks for structured questions, equations and experiments. Keep heading, question, citation and figure IDs identical between languages. A readable page ends at a references section with the anchor `refs`.
3. Introduce the problem before naming the technique. Explain the mechanism and why the obvious alternative fails. Use a concrete input, trace its output, then show the boundary where behavior changes. Keep each question visible and its answer in a closed `details.answer`.
4. Add any new sources to the register and credit authors on both pages. Put a citation next to specific attributed claims, with a return link from the matching reference. General reading can stay in the references. Supply rights and changes for adapted material. Do not submit unlicensed text, copied diagrams or private datasets.
5. Put Python under `examples/ID/`. Register an F exercise in `data/topics.json` and use `examples/F…/` for that exercise. Each program must appear exactly once per language. A short explanation should say what each test varies and what failure it can detect. The code and the test come from the same files that the reader downloads.
6. Copy the structure of an existing `figure` from a related chapter. Give it a unique anchor, number, label and control state. Add its implementation and caption to the registry in `src/figures/special/` or `src/figures/plots/`. Verify a small input independently and test controls, reset, keyboard navigation and phone widths. Keep assets local.
7. Add the node's two topic vectors, short labels and translations for new concepts as described in [GRAPH.md](GRAPH.md). Run `node tools/rank.mjs` and commit the derived `data/ranked.json` and `data/QKV-weights.json`. Link notes are optional and have no effect on ranking. Check the directional links from the new chapter and its neighbors.
8. Run `npm run build`, `npm test` and `python verify.py ID` for affected examples. For changes to stored experiment outputs include enough information to repeat the run. Review both versions of the affected page offline. PRs never publish to Pages.

## Code listings

The following block is a template. Set its path to a real file in the examples directory. The packer validates that each Python source is present in both languages. The reader fills the empty code element from that source. Do not paste a second version into the chapter.

```html
<details class="file" data-source="Q15/solution.py"><summary>Full implementation</summary><button type="button" class="copier">Copy code</button><pre><code></code></pre></details>
```

For a test, put `<span class="badge">Test</span>` inside the summary before the test title. Where a filename in a Python string needs a reader-friendly label, the optional records in `data/alias-en.json` and `data/alias-zh.json` contain the Unicode code-point offset, literal string and display label. Editing those strings can change their offsets. Update both alias files when the build reports a mismatch. Copy and download always use the actual Python.

## 维护约定

每次提交同时修改两种语言，保留可定位的标题和图号。理论章要解释技术动机、机制和适用边界。工程题先说明问题、输入、预期行为和错误处理，再提供完整实现与测试。先让读者看到问题，解答默认收起。将实验记录与现场计算分开标注。新增资料按实际使用方式在文内或页末署名。合并前检查双语跳转、引用返回、图形控件和复制代码。请在 Pull Request 中写明改了哪几章、做了哪些复核、哪些实验未运行。


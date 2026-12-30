# Reader v4 verification · 2026-12-30

The reader contains 47 theory chapters and 109 engineering problems in two languages. In the embedded data, only the vectors, topic names and ranked links changed from v3. The bilingual articles, catalog, exercise registry, figures, examples and tests match the v3 delivery.

The tested offline HTML has SHA-256 `0e0dc9d7713df565585f5d8d280f5ecced8b5a651d3428d25f5bfb706b6c9b31`. A local build with Node 24.24.0 produced identical web and offline files. The site does not load runtime assets from a CDN.

## Browser verification

After running `npm run build`, use `node tools/browser-check.mjs` and open `output/check.html`. The diagnostic code runs on a separate copy of the built reader. We exercised both widths in Chrome using a local preview of the same files. No diagnostic code is present in the shipped HTML.

| Layout width in CSS pixels | Routes passed | Errors | Warnings |
| --- | ---: | ---: | ---: |
| 1348 | 312 / 312 | 0 | 0 |
| 375 | 312 / 312 | 0 | 0 |

Per language, the reader mounted 241 figures and matched 1,118 listings to their underlying files. The checks counted 452 test labels, 265 checks files, 302 inline citations and 457 answers initially collapsed. The browser run checked the control range on every page, the first 1, 5 and 10 results where available, the target and score of each visible suggestion, source text, figure mounts, references and horizontal overflow. Numerical figure tests covered 2,868 parameter cases and 28 reference assertions, with 348 mounts or resets and 1,242 simulated control events. These checks do not exhaust all possible interactions or verify each cited claim.

For the limit control, an input of 1,000 was clamped to 10, zero was clamped to one and fractions were rejected. Q15 displayed ten of 27 qualifying entries at K=10. Q87 displayed all six of its eligible entries at the same setting. The limit survived a language change, navigation to another chapter and a weight reset. Reloading restored five. A synthetic import first removed all Q15 matches and then created a single match to Q87. Invalid JSON and missing IDs preserved the last valid map. The shipped defaults were also reimported successfully.

## Concept review and ranking

The four review groups covered all 156 nodes. Across the two vectors there were 599 additions, 19 removals and 65 nonzero weight changes. See [per-page evidence and edits](topic-review.json), [v3 and v4 ranks](ranking-comparison.csv), [matrix snapshot](reading-matrix.json) and [scoring rules](../GRAPH.md). The 314 active concepts are shared across both languages. Topic assignments remain editorial judgments.

An independent Python calculation reproduced all 97,344 entries of the four matrices, including their diagonals. There were 24,180 non-self directions and 2,034 qualified links. The verification used the same norm precision as JavaScript. Simple unscaled sums of squares swapped two effectively tied Q86 links beyond rank ten. Both methods agreed on the first ten results. The six Node tests also checked the score explanations for all qualified links, the unused topic case, validation and the frequency adjustment.

| Limit | Shown links | Pages with suggestions | Distinct destinations | Pages showing the full requested count |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 771 | 156 | 155 | 150 |
| 10 | 1,384 | 156 | 156 | 107 |

Q21 has outgoing suggestions but no incoming top-five link. It is reachable from the catalog and appears in the top ten. There are no reserved places or manually promoted pairs.

Python examples and their tests are unchanged. Their previous execution reports have been retained. This release checked listing equality without rerunning the book's Python suite. No remote deployment was performed.


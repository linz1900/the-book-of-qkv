# Website verification · 2026-12-30

The same HTML was built twice, including one clean dependency installation with npm ci and Node 24.24.0. Both SHA-256 values were 387ae287cecb84348cc28f27f3fea2f097ae469fbf20eea4b9d4ab9055a0b7d6. The source contains one Astro entry point, with 156 chapter routes for each language. Supplementary routes cover notation and attribution, and the one-line preface appears above T01.

## Browser coverage

Tested the production script with a diagnostic script appended to an isolated copy. The script navigated to each node via its language-specific fragment, counted mounted figures, compared code.textContent with the corresponding Python source, checked for missing sources, test badges, inline citations, answer panels initially closed, exceptions and page-level horizontal overflow.

| Layout width in CSS pixels | Pages | Errors | Warnings |
| --- | ---: | ---: | ---: |
| 1348 | 312 | 0 | 0 |
| 610 | 312 | 0 | 0 |
| 375 | 312 | 0 | 0 |
| 305 | 312 | 0 | 0 |

Per language, 241 interactive figures were mounted, 1,118 code blocks matched their files, 452 test listings and 302 inline citations were counted, and all 457 answers were initially closed. The test checks presence, controls and width, not every possible UI state. Recreate the local QA page with \`node tools/browser-check.mjs\` after building. Open \`output/check.html\` in a browser. Do not publish the instrumented copy.

Manually checked chapter and section maps, the Transformer block controls, the jump from T12 to Q15, an expanded implementation across language changes, figure 12.6 read position, a search for RoPE, and a chapter ZIP download. No public site was deployed. No GitHub workflow was run remotely.

## Programs and figures

The web release reran 289 isolated Python directories, including all 277 F exercises, the tiny Transformer and interventions, T34, Q15, Q34, Q35, Q87, Q98, K01–K04 and V01. The selected pytest suites reported 109 passing cases. Other runs are script checks. No selected directory failed. See web-python-rerun.txt for the command log.

The 391-directory manuscript run and skip records are historical. Its program files were compared with this edition. Its logs include environment-specific skips and one large-memory deselection. This release did not rerun every historical test, the largest Q32 allocation, training jobs, or verify external websites.

The numerical plot tests exercised 2,868 parameter cases, 28 reference assertions, 348 mounts or resets and 1,242 simulated control events. The specialist figures were also mounted separately in a simulated DOM, in both languages. The ranking script produced 610 directed recommendations from 428 chapter pairs. All nodes are reachable from every other node.
